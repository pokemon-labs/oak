"""Bayesian Replicator Dynamics (from ~/bayes-nash) test-time search for rby5.

Implements two search modes over `oak_env.Rby5Rollouts` and `Rby5Net` so they
can be compared head-to-head against Joint MMD (`oak.search.mmd.rby5.Rby5Search`):

1. `mode="matrix"` (empirical-Q replicator dynamics):
   Uses the same multi-round cell table `(total, count)` + `cell_means(..., shrink)`
   as Joint MMD, then runs `bayes_nash_rd` on the empirical payoff matrix `Q`,
   initialized from the raw network logits (instead of uniform 0s).
   Setting `rounds=1, floor=1.0` gives a single uniform pass over all cells;
   default `rounds=4, floor=0.25` matches Joint MMD's adaptive cell sampling.

2. `mode="sample"` (sample-based / stochastic bandit replicator dynamics):
   Skips solving a full matrix; each round draws rollouts `(a, b, i, j)` from
   `(1 - floor) * p + floor * uniform`, forms EXP3-IX importance-weighted
   advantage estimates per type, updates the logits directly, and accumulates
   the time-averaged policy across rounds.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from oak import env as oak_env
from oak.nn.rby5 import ACTIONS, Rby5Net, safe_policy_probs
from oak.search.mmd.rby5 import win_minus_loss
from oak.search.mmd.solver import cell_means

MOVE, SWITCH = 1, 2


@dataclass
class RdConfig:
    mode: str = "matrix"  # "matrix" (empirical Q) or "sample" (bandit/stochastic)
    types_a: int = 3
    types_b: int = 3
    depth: int = 10
    budget: int = 512  # total rollouts per root (matches SearchConfig.joint_budget)
    rounds: int = 4  # 4 for matrix (matches MMD); e.g. 16 for sample
    floor: float = 0.25  # uniform exploration mix when sampling cells
    shrink: float = 1.0  # cell_means pseudo-count shrinkage (matrix mode)
    # Replicator dynamics hyperparameters (~/bayes-nash)
    rd_iters: int = 500  # inner RD iterations per solve (matrix mode)
    lr: float = 1.0  # logit step size
    lr_decay: float = 1.0  # per-iteration lr multiplier
    ix_gamma: float = 0.05  # EXP3-IX denominator bias (sample mode)
    init_from_net: bool = True  # start logits at raw net log-probs (else uniform 0)
    use_avg: bool = True  # return time-averaged policy (True) vs last-iterate (False)
    act_rows: int = 1024


def _softmax_masked(logits: np.ndarray, legal: np.ndarray) -> np.ndarray:
    x = np.where(legal, logits, -np.inf)
    m = np.max(x, axis=-1, keepdims=True)
    e = np.where(legal, np.exp(x - m), 0.0)
    return e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-300)


def bayes_nash_rd(
    Q: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    legal1: np.ndarray,
    legal2: np.ndarray,
    *,
    init_logits1: np.ndarray | None = None,
    init_logits2: np.ndarray | None = None,
    iterations: int = 500,
    lr: float = 1.0,
    lr_decay: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bayesian replicator dynamics from `~/bayes-nash/bayes_nash.py`, extended
    to accept initial logits (e.g. raw network logits) and arbitrary legal masks.

    Args:
        Q: Payoff tensor `[A, B, N, M]` (Player 1's payoff).
        w1: Player 1 type weights `[A]`.
        w2: Player 2 type weights `[B]`.
        legal1: Bool mask `[A, N]`.
        legal2: Bool mask `[B, M]`.
        init_logits1, init_logits2: Optional initial logits `[A, N]`, `[B, M]`.
        iterations: Number of replicator dynamics steps (>= 1).
        lr, lr_decay: Step size and multiplicative decay per iteration.

    Returns:
        `(p1_avg, p2_avg, p1_last, p2_last, q1_avg, q2_avg)` where `q1_avg` and
        `q2_avg` are the expected action values against the opponent's average
        policy.
    """
    if iterations < 1:
        raise ValueError("iterations must be positive")
    omega = np.outer(w1, w2)[..., None]  # [A, B, 1]
    l1 = (
        np.where(legal1, 0.0, -np.inf)
        if init_logits1 is None
        else np.where(legal1, init_logits1.astype(np.float64), -np.inf)
    )
    l2 = (
        np.where(legal2, 0.0, -np.inf)
        if init_logits2 is None
        else np.where(legal2, init_logits2.astype(np.float64), -np.inf)
    )
    p1_total = np.zeros_like(l1)
    p2_total = np.zeros_like(l2)
    step_lr = float(lr)

    for _ in range(iterations):
        p1 = _softmax_masked(l1, legal1)
        p2 = _softmax_masked(l2, legal2)
        p1_total += p1
        p2_total += p2
        p1_ret = np.einsum("abij,bj->abi", Q, p2)
        p2_ret = -np.einsum("ai,abij->abj", p1, Q)
        p1_val = np.einsum("ai,abi->ab", p1, p1_ret)[..., None]
        p1_adv = p1_ret - p1_val
        p2_adv = p2_ret + p1_val
        l1 = np.where(legal1, l1 + step_lr * np.sum(p1_adv * omega, axis=1), -np.inf)
        l2 = np.where(legal2, l2 + step_lr * np.sum(p2_adv * omega, axis=0), -np.inf)
        step_lr *= lr_decay

    p1_avg = p1_total / iterations
    p2_avg = p2_total / iterations
    q1_avg = np.einsum("abij,b,bj->ai", Q, w2, p2_avg)
    q2_avg = -np.einsum("abij,a,ai->bj", Q, w1, p1_avg)
    return p1_avg, p2_avg, p1, p2, q1_avg, q2_avg


class Rby5RdSearch:
    """Bayesian Replicator Dynamics search (`matrix` or `sample`) over `Rby5Rollouts`."""

    def __init__(
        self,
        net: Rby5Net,
        teams,
        device,
        cfg: RdConfig = RdConfig(),
        shards: int = 64,
        threads: int = 8,
        amp: bool = True,
        ratio: float = 0.1,
        seed: int = 0,
    ):
        if cfg.mode not in ("matrix", "sample"):
            raise ValueError(f"Unknown RdConfig.mode: {cfg.mode!r}")
        self.net = net
        self.device = torch.device(device)
        self.cfg = cfg
        self.amp = amp
        self.r = oak_env.Rby5Rollouts(
            list(teams), shards=shards, threads=threads, ratio=ratio
        )
        self.rng = np.random.default_rng(seed)
        self.stats = {"roots": 0, "rollouts": 0, "steps": 0, "differs": 0}
        self.times = {"sample": 0.0, "root_eval": 0.0, "rollouts": 0.0, "update": 0.0}

    def _lap(self, tic: float, what: str) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        now = time.perf_counter()
        self.times[what] = self.times.get(what, 0.0) + (now - tic)
        return now

    @torch.no_grad()
    def _eval_policy_and_logits(
        self, u8: np.ndarray, i16: np.ndarray, legal: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        D = len(u8)
        dev = self.device
        rows = self.cfg.act_rows
        lps, ps = [], []
        self.net.eval()
        for i in range(0, D, rows):
            sl = slice(i, min(i + rows, D))
            u = torch.from_numpy(np.ascontiguousarray(u8[sl])).to(dev)
            x = torch.from_numpy(np.ascontiguousarray(i16[sl])).to(dev)
            m = torch.from_numpy(np.ascontiguousarray(legal[sl])).to(dev)
            with torch.autocast(
                dev.type, torch.bfloat16, enabled=self.amp and dev.type == "cuda"
            ):
                logits, _ = self.net(u, x, m, with_q=False)
            _, safe_lp, p = safe_policy_probs(logits, m)
            lps.append(safe_lp)
            ps.append(p)
        return torch.cat(lps, dim=0), torch.cat(ps, dim=0)

    @torch.no_grad()
    def _eval_value(
        self, u8: np.ndarray, i16: np.ndarray, legal: np.ndarray
    ) -> torch.Tensor:
        D = len(u8)
        dev = self.device
        rows = self.cfg.act_rows
        vals = []
        self.net.eval()
        for i in range(0, D, rows):
            sl = slice(i, min(i + rows, D))
            u = torch.from_numpy(np.ascontiguousarray(u8[sl])).to(dev)
            x = torch.from_numpy(np.ascontiguousarray(i16[sl])).to(dev)
            m = torch.from_numpy(np.ascontiguousarray(legal[sl])).to(dev)
            with torch.autocast(
                dev.type, torch.bfloat16, enabled=self.amp and dev.type == "cuda"
            ):
                v_logits = self.net(u, x, m, value_only=True)
            vals.append(win_minus_loss(v_logits))
        return torch.cat(vals, dim=0)

    @torch.no_grad()
    def _rollout_loop(self, seed: int) -> int:
        out = self.r.start(seed)
        steps = 0
        while len(out["leaf"]):
            D = len(out["leaf"])
            picks = np.zeros(D, np.uint8)
            values = np.zeros(D, np.float32)
            leaf_idx = np.flatnonzero(out["leaf"] != 0)
            act_idx = np.flatnonzero(out["leaf"] == 0)
            if len(leaf_idx):
                v = self._eval_value(
                    out["u8"][leaf_idx],
                    out["i16"][leaf_idx],
                    out["legal"][leaf_idx],
                )
                values[leaf_idx] = v.cpu().numpy().astype(np.float32)
            if len(act_idx):
                _, p = self._eval_policy_and_logits(
                    out["u8"][act_idx],
                    out["i16"][act_idx],
                    out["legal"][act_idx],
                )
                a = torch.multinomial(p, 1).squeeze(-1).cpu().numpy().astype(np.uint8)
                picks[act_idx] = a
            out = self.r.step(picks, values)
            steps += 1
        return steps

    def run_selfplay(
        self,
        env,
        obs: dict[str, np.ndarray],
        rows: np.ndarray,
        *,
        seed: int | None = None,
        greedy: bool = False,
    ):
        rows = np.asarray(rows, np.int64)
        o = env.rby5_obs()
        root_obs = {
            "u8": np.ascontiguousarray(o["u8"][rows]),
            "i16": np.ascontiguousarray(o["i16"][rows]),
            "legal": np.ascontiguousarray(o["legal"][rows]),
        }
        bt = obs["battle"][rows].astype(np.int64)
        pl = obs["player"][rows].astype(np.int64)
        c = self.cfg

        def add_joint(r, i, s):
            r.add_joint_selfplay(
                env, int(bt[i]), int(pl[i]), c.types_a, c.types_b, c.depth, s
            )

        return self.search_joint(add_joint, root_obs, seed=seed, greedy=greedy)

    @torch.no_grad()
    def search_joint(
        self,
        add_joint,
        root_obs: dict[str, np.ndarray],
        *,
        seed: int | None = None,
        greedy: bool = False,
    ):
        c = self.cfg
        D = len(root_obs["u8"])
        seed = int(self.rng.integers(1 << 62)) if seed is None else seed
        r, dev = self.r, self.device
        tic = time.perf_counter()

        r.clear()
        for i in range(D):
            add_joint(r, i, seed + i)
        lay = r.joint_layout()
        tic = self._lap(tic, "sample")

        Y = len(lay["n_actions"])
        first = lay["first"].astype(np.int64)
        na = lay["a"].astype(np.int64)
        nb = lay["b"].astype(np.int64)

        legal_np = lay["legal"].astype(bool).copy()
        waits = lay["waits"].astype(bool)
        if waits.any():
            legal_np[waits, :] = False
            legal_np[waits, 0] = True

        # Root log-probs (raw logits up to constant shift) for all types
        lp_t = torch.zeros((Y, ACTIONS), dtype=torch.float32, device=dev)
        dec = np.flatnonzero(lay["decides"] > 0)
        if len(dec):
            dec_lp, _ = self._eval_policy_and_logits(
                lay["u8"][dec], lay["i16"][dec], lay["legal"][dec]
            )
            lp_t[torch.from_numpy(dec).to(dev)] = dec_lp
        lp_np = np.where(legal_np, lp_t.cpu().numpy().astype(np.float64), -np.inf)
        tic = self._lap(tic, "root_eval")

        roots = []
        for i in range(D):
            A, B = int(na[i]), int(nb[i])
            ya = first[i] + np.arange(A)
            yb = first[i] + A + np.arange(B)
            g1, g2 = legal_np[ya], legal_np[yb]
            init1 = lp_np[ya] if c.init_from_net else np.where(g1, 0.0, -np.inf)
            init2 = lp_np[yb] if c.init_from_net else np.where(g2, 0.0, -np.inf)
            p1_init = _softmax_masked(init1, g1)
            p2_init = _softmax_masked(init2, g2)
            roots.append(
                dict(
                    A=A,
                    B=B,
                    g1=g1,
                    g2=g2,
                    init1=init1,
                    init2=init2,
                    # matrix mode buffers
                    total=np.zeros((A, B, ACTIONS, ACTIONS)),
                    count=np.zeros((A, B, ACTIONS, ACTIONS)),
                    # sample mode state (and current policy for adaptive sampling)
                    l1=init1.copy(),
                    l2=init2.copy(),
                    p1=p1_init.copy(),
                    p2=p2_init.copy(),
                    p1_sum=np.zeros_like(p1_init),
                    p2_sum=np.zeros_like(p2_init),
                    q1=np.zeros(ACTIONS, dtype=np.float64),
                )
            )

        rounds = max(1, c.rounds)
        per_round = max(1, c.budget // rounds)
        steps = 0
        rng = np.random.default_rng(seed)
        step_lr = float(c.lr)

        for rd in range(rounds):
            cells = []
            samp_s1, samp_s2 = [], []
            for i, x in enumerate(roots):
                u1 = x["g1"] / np.maximum(x["g1"].sum(-1, keepdims=True), 1.0)
                u2 = x["g2"] / np.maximum(x["g2"].sum(-1, keepdims=True), 1.0)
                s1 = (1.0 - c.floor) * x["p1"] + c.floor * u1
                s2 = (1.0 - c.floor) * x["p2"] + c.floor * u2
                samp_s1.append(s1)
                samp_s2.append(s2)
                prob = (s1[:, None, :, None] * s2[None, :, None, :]) / (x["A"] * x["B"])
                counts = rng.multinomial(
                    per_round, prob.reshape(-1) / prob.sum()
                ).reshape(prob.shape)
                for a, b, ci, cj in zip(*np.nonzero(counts)):
                    cells.append((i, a, b, ci, cj, counts[a, b, ci, cj]))
            r.clear_rollouts()
            r.schedule(np.array(cells, np.int64).reshape(-1, 6))
            steps += self._rollout_loop(seed + 1 + rd)
            tic = self._lap(tic, "rollouts")

            vals = r.joint_values()
            self.stats["differs"] += int(vals["differs"].sum())
            self.stats["rollouts"] += len(vals["root"])

            for i, x in enumerate(roots):
                m = vals["root"] == i
                a_idx = vals["a"][m]
                b_idx = vals["b"][m]
                ci_idx = vals["action"][m]
                cj_idx = vals["foe_action"][m]
                v_arr = vals["value"][m].astype(np.float64)

                if c.mode == "matrix":
                    np.add.at(x["total"], (a_idx, b_idx, ci_idx, cj_idx), v_arr)
                    np.add.at(x["count"], (a_idx, b_idx, ci_idx, cj_idx), 1)
                    legal = x["g1"][:, None, :, None] & x["g2"][None, :, None, :]
                    Q = cell_means(x["total"], x["count"], legal, c.shrink)
                    w1 = np.full(x["A"], 1.0 / x["A"])
                    w2 = np.full(x["B"], 1.0 / x["B"])
                    p1_avg, p2_avg, p1_last, p2_last, q1_avg, _ = bayes_nash_rd(
                        Q,
                        w1,
                        w2,
                        x["g1"],
                        x["g2"],
                        init_logits1=x["init1"],
                        init_logits2=x["init2"],
                        iterations=c.rd_iters,
                        lr=c.lr,
                        lr_decay=c.lr_decay,
                    )
                    x["p1"] = p1_avg if c.use_avg else p1_last
                    x["p2"] = p2_avg if c.use_avg else p2_last
                    x["q1"] = q1_avg[0]
                else:
                    # Sample-based (EXP3-IX bandit) replicator dynamics directly on logits.
                    # Rollouts were drawn from (s1, s2), so importance-weighting by
                    # (s1 + ix_gamma) gives a low-variance action-value estimate per type.
                    A, B = x["A"], x["B"]
                    s1, s2 = samp_s1[i], samp_s2[i]
                    p1 = _softmax_masked(x["l1"], x["g1"])
                    p2 = _softmax_masked(x["l2"], x["g2"])
                    x["p1_sum"] += p1
                    x["p2_sum"] += p2

                    q1_hat = np.zeros((A, ACTIONS), dtype=np.float64)
                    n1_type = np.zeros(A, dtype=np.float64)
                    # Reweight opponent sampling distribution s2 -> p2 when estimating q1
                    w_opp = p2[b_idx, cj_idx] / np.maximum(s2[b_idx, cj_idx], 1e-12)
                    iw1 = (v_arr * w_opp) / (s1[a_idx, ci_idx] + c.ix_gamma)
                    np.add.at(q1_hat, (a_idx, ci_idx), iw1)
                    np.add.at(n1_type, a_idx, 1.0)
                    q1_hat /= np.maximum(n1_type[:, None], 1.0)

                    q2_hat = np.zeros((B, ACTIONS), dtype=np.float64)
                    n2_type = np.zeros(B, dtype=np.float64)
                    w_own = p1[a_idx, ci_idx] / np.maximum(s1[a_idx, ci_idx], 1e-12)
                    iw2 = (-v_arr * w_own) / (s2[b_idx, cj_idx] + c.ix_gamma)
                    np.add.at(q2_hat, (b_idx, cj_idx), iw2)
                    np.add.at(n2_type, b_idx, 1.0)
                    q2_hat /= np.maximum(n2_type[:, None], 1.0)

                    adv1 = q1_hat - (p1 * q1_hat).sum(axis=-1, keepdims=True)
                    adv2 = q2_hat - (p2 * q2_hat).sum(axis=-1, keepdims=True)
                    x["l1"] = np.where(x["g1"], x["l1"] + step_lr * adv1, -np.inf)
                    x["l2"] = np.where(x["g2"], x["l2"] + step_lr * adv2, -np.inf)
                    x["p1"] = _softmax_masked(x["l1"], x["g1"])
                    x["p2"] = _softmax_masked(x["l2"], x["g2"])
                    x["q1"] = q1_hat[0]

            step_lr *= c.lr_decay
            tic = self._lap(tic, "update")

        picks = np.zeros(D, np.uint8)
        qs = []
        lps = torch.zeros((D, ACTIONS), dtype=torch.float32, device=dev)
        root_legal = torch.from_numpy(root_obs["legal"]).to(dev)
        for i, x in enumerate(roots):
            if c.mode == "sample" and c.use_avg:
                p_out = x["p1_sum"][0] / rounds
            else:
                p_out = x["p1"][0]
            logp = np.log(np.maximum(p_out, 1e-300))
            logits = torch.from_numpy(logp).to(dev, torch.float32)
            logits = logits.masked_fill(~root_legal[i], float("-inf"))
            _, safe_lp, p = safe_policy_probs(logits, root_legal[i])
            if greedy:
                act = int(logits.argmax().item())
            else:
                act = int(torch.multinomial(p, 1).item())
            picks[i] = act
            qs.append(x["q1"].copy())
            lps[i] = safe_lp

        self.stats["roots"] += D
        self.stats["steps"] += steps
        return picks, qs, lps


class Rby5RdSearchAgent:
    """Wraps `Rby5RdSearch` to match the `(env, obs, rows)` `match_pi4` interface."""

    def __init__(self, search: Rby5RdSearch, greedy: bool = False):
        self.search = search
        self.greedy = greedy

    def start(self, battles: int):
        pass

    def act(self, env, obs, rows) -> np.ndarray:
        a, _, _ = self.search.run_selfplay(env, obs, rows, greedy=self.greedy)
        a_np = a.astype(np.int64)
        ch = np.where(
            a_np < 4, ((a_np + 1) << 2) | MOVE, ((a_np - 2) << 2) | SWITCH
        ).astype(np.uint8)
        matches = obs["choices"][rows] == ch[:, None]
        if not matches.any(axis=1).all():
            raise RuntimeError(
                "Rby5RdSearchAgent picked an action absent from obs['choices']"
            )
        return matches.argmax(axis=1).astype(np.uint8)
