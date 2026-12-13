"""Stateless MMD test-time search for rby5 (docs/rby5-spec.md):
uses `oak_env.Rby5Rollouts` and `Rby5Net` with zero history replay / zero
KV-cache prefill, `value_only=True` leaf evaluation, fixed 9-slot actions,
and NaN-safe `-inf` masking.

Supports both Vanilla MMD (`cfg.joint=False`) and Joint Bayesian MMD
(`cfg.joint=True`, `per_type` or `per_pair`), plus `Rby5SearchAgent` for
head-to-head evaluation via `oak.eval.agents.match_pi4`.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from oak import env as oak_env
from oak.nn.rby5 import (
    ACTIONS,
    Rby5Net,
    magnet_safe_logp,
    safe_policy_probs,
)
from oak.search.mmd.solver import SearchConfig, cell_means, mmd
from oak.search.rby5_gpu import (
    Rby5Evaluator,
    round_budgets,
    solve_mmd_roots,
)

MOVE, SWITCH = 1, 2


def win_minus_loss(value_logits: torch.Tensor) -> torch.Tensor:
    """`P(win) - P(loss)` in `[-1, 1]` from `(loss, draw, win)` logits."""
    p = torch.softmax(value_logits.float(), dim=-1)
    return p[:, 2] - p[:, 0]


def update_rby5(
    q: np.ndarray | torch.Tensor,
    safe_logp: torch.Tensor,
    legal: torch.Tensor,
    cfg: SearchConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form vanilla MMD policy update over fixed 9-slot `legal`:

        pi_search ∝ [exp(q) * rho^alpha * pi^beta]^(1 / (alpha + beta))

    Returns NaN-safe `(safe_logp [9], p [9])`.
    """
    dev = safe_logp.device
    qq = torch.as_tensor(q, dtype=torch.float32, device=dev)
    rho = magnet_safe_logp(legal[None], cfg.magnet)[0]
    lam = cfg.alpha + cfg.beta
    x = (qq + cfg.alpha * rho + cfg.beta * safe_logp) / lam
    logits = x.masked_fill(~legal, float("-inf"))
    _, safe_lp, p = safe_policy_probs(logits, legal)
    return safe_lp, p


class Rby5Search:
    """Stateless MMD search over `oak_env.Rby5Rollouts` for `Rby5Net`."""

    def __init__(
        self,
        net: Rby5Net,
        teams,
        device,
        cfg: SearchConfig = SearchConfig(),
        shards: int = 64,
        threads: int = 8,
        amp: bool = True,
        ratio: float = 0.1,
        seed: int = 0,
        *,
        compile: bool | None = None,
        evaluator: Rby5Evaluator | None = None,
    ):
        self.net = net
        self.device = torch.device(device)
        self.cfg = cfg
        self.amp = amp
        self.eval = (
            evaluator
            if evaluator is not None
            else Rby5Evaluator(
                net,
                self.device,
                amp=amp,
                act_rows=(
                    max(cfg.act_rows, 4096) if cfg.act_rows == 1024 else cfg.act_rows
                ),
                compile=compile,
                graphs=cfg.graphs,
            )
        )
        self.r = oak_env.Rby5Rollouts(
            list(teams), shards=shards, threads=threads, ratio=ratio
        )
        self.rng = np.random.default_rng(seed)
        self.stats = {"roots": 0, "rollouts": 0, "steps": 0, "differs": 0}
        self.times = {"sample": 0.0, "root_eval": 0.0, "rollouts": 0.0, "update": 0.0}

    def worlds(self, n_actions: int) -> int:
        c = self.cfg
        return c.worlds or max(1, c.budget // max(1, c.reps * n_actions))

    def _lap(self, tic: float, what: str) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        now = time.perf_counter()
        self.times[what] = self.times.get(what, 0.0) + (now - tic)
        return now

    @torch.no_grad()
    def _eval_policy(
        self, u8: np.ndarray, i16: np.ndarray, legal: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        safe_lp_np = self.eval.eval_policy_logp(u8, i16, legal)
        safe_lp = torch.from_numpy(safe_lp_np).to(self.device)
        m = torch.from_numpy(np.ascontiguousarray(legal)).to(self.device)
        p = torch.where(m, safe_lp.exp(), 0.0)
        return safe_lp, p

    @torch.no_grad()
    def _eval_value(
        self, u8: np.ndarray, i16: np.ndarray, legal: np.ndarray
    ) -> torch.Tensor:
        vals_np = self.eval.eval_values(u8, i16, legal)
        return torch.from_numpy(vals_np).to(self.device)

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
                values[leaf_idx] = self.eval.eval_values(
                    out["u8"][leaf_idx],
                    out["i16"][leaf_idx],
                    out["legal"][leaf_idx],
                )
            if len(act_idx):
                picks[act_idx] = self.eval.sample_actions(
                    out["u8"][act_idx],
                    out["i16"][act_idx],
                    out["legal"][act_idx],
                )
            out = self.r.step(picks, values)
            steps += 1
        assert self.r.done
        return steps

    def run_selfplay(
        self,
        env,
        obs: dict[str, np.ndarray],
        rows: np.ndarray | None = None,
        *,
        seed: int | None = None,
        truth: bool = False,
        greedy: bool = False,
        check: dict | None = None,
    ):
        """Search `rows` (default all) of a `SelfPlay(..., state=True)` step."""
        r5 = env.rby5_obs()
        if rows is None:
            rows = np.arange(len(obs["battle"]), dtype=np.int64)
        root_obs = {
            "u8": np.ascontiguousarray(r5["u8"][rows]),
            "i16": np.ascontiguousarray(r5["i16"][rows]),
            "legal": np.ascontiguousarray(r5["legal"][rows]),
        }
        battles = obs["battle"][rows]
        players = obs["player"][rows]
        c = self.cfg
        if c.joint:

            def add_joint(r, i, s):
                r.add_joint_selfplay(
                    env,
                    int(battles[i]),
                    int(players[i]),
                    c.types_a,
                    c.types_b,
                    c.depth,
                    s,
                    truth,
                )

            return self.search_joint(
                add_joint, root_obs, seed=seed, greedy=greedy, check=check
            )

        n_acts = root_obs["legal"].sum(axis=1)

        def add(r, i, s):
            r.add_selfplay(
                env,
                int(battles[i]),
                int(players[i]),
                self.worlds(int(n_acts[i])),
                c.reps,
                c.depth,
                s,
                truth,
            )

        return self.search(add, root_obs, seed=seed, greedy=greedy)

    def run_rby5_selfplay(
        self,
        env,
        obs: dict[str, np.ndarray],
        rows: np.ndarray | None = None,
        *,
        seed: int | None = None,
        truth: bool = False,
        greedy: bool = False,
        check: dict | None = None,
    ):
        """Search `rows` (default all) of an `Rby5SelfPlay` step."""
        if rows is None:
            rows = np.arange(len(obs["battle"]), dtype=np.int64)
        root_obs = {
            "u8": np.ascontiguousarray(obs["u8"][rows]),
            "i16": np.ascontiguousarray(obs["i16"][rows]),
            "legal": np.ascontiguousarray(obs["legal"][rows]),
        }
        battles = obs["battle"][rows]
        players = obs["player"][rows]
        c = self.cfg
        if c.joint:

            def add_joint(r, i, s):
                r.add_joint_rby5_selfplay(
                    env,
                    int(battles[i]),
                    int(players[i]),
                    c.types_a,
                    c.types_b,
                    c.depth,
                    s,
                    truth,
                )

            return self.search_joint(
                add_joint, root_obs, seed=seed, greedy=greedy, check=check
            )

        n_acts = root_obs["legal"].sum(axis=1)

        def add(r, i, s):
            r.add_rby5_selfplay(
                env,
                int(battles[i]),
                int(players[i]),
                self.worlds(int(n_acts[i])),
                c.reps,
                c.depth,
                s,
                truth,
            )

        return self.search(add, root_obs, seed=seed, greedy=greedy)

    def run_client(
        self,
        client,
        *,
        seed: int | None = None,
        greedy: bool = False,
        check: dict | None = None,
    ):
        """Search a live Showdown `Client` decision; returns fixed action in 0..8."""
        root_obs = client.rby5_obs()
        c = self.cfg
        if c.joint:

            def add_joint(r, _i, s):
                r.add_joint_client(client, c.types_a, c.types_b, c.depth, s)

            return self.search_joint(
                add_joint, root_obs, seed=seed, greedy=greedy, check=check
            )

        n_act = int(root_obs["legal"][0].sum())

        def add(r, _i, s):
            r.add_client(client, self.worlds(n_act), c.reps, c.depth, s)

        return self.search(add, root_obs, seed=seed, greedy=greedy)

    @torch.no_grad()
    def search(
        self,
        add,
        root_obs: dict[str, np.ndarray],
        *,
        seed: int | None = None,
        greedy: bool = False,
    ):
        """Vanilla MMD search across `D` roots.

        Returns `(picks u8[D] in 0..8, qs list[f64[9]], safe_logp f32[D, 9])`.
        """
        D = len(root_obs["u8"])
        seed = int(self.rng.integers(1 << 62)) if seed is None else seed
        r = self.r
        tic = time.perf_counter()

        r.clear()
        for i in range(D):
            add(r, i, seed + i)
        N = r.rollouts
        tic = self._lap(tic, "sample")

        root_lp, _ = self._eval_policy(
            root_obs["u8"], root_obs["i16"], root_obs["legal"]
        )
        root_legal = torch.from_numpy(root_obs["legal"]).to(self.device)
        tic = self._lap(tic, "root_eval")

        steps = self._rollout_loop(seed)
        lay = r.layout()
        tic = self._lap(tic, "rollouts")

        picks = np.zeros(D, np.uint8)
        qs = []
        lps = torch.zeros((D, ACTIONS), dtype=torch.float32, device=self.device)
        for i in range(D):
            q = r.q(i)
            safe_lp, p = update_rby5(q, root_lp[i], root_legal[i], self.cfg)
            if greedy:
                act = int(
                    safe_lp.masked_fill(~root_legal[i], float("-inf")).argmax().item()
                )
            else:
                act = int(torch.multinomial(p, 1).item())
            picks[i] = act
            qs.append(q)
            lps[i] = safe_lp
        self._lap(tic, "update")

        self.stats["roots"] += D
        self.stats["rollouts"] += N
        self.stats["steps"] += steps
        self.stats["differs"] += int(lay["differs"].sum())
        return picks, qs, lps

    @torch.no_grad()
    def search_joint(
        self,
        add_joint,
        root_obs: dict[str, np.ndarray],
        *,
        seed: int | None = None,
        greedy: bool = False,
        check: dict | None = None,
    ):
        """Joint Bayesian MMD search across `D` roots (`per_type` or `per_pair`).

        Returns `(picks u8[D] in 0..8, qs list[f64[9]], safe_logp f32[D, 9])`.
        """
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

        # Effective legal mask for the game solver: waiting foe types get dummy
        # action slot 0 so the 9x9 matrix game is well-defined.
        legal_np = lay["legal"].astype(bool).copy()
        waits = lay["waits"].astype(bool)
        if waits.any():
            legal_np[waits, :] = False
            legal_np[waits, 0] = True

        # Root policy log-probs and magnet log-probs for every type in one pass.
        legal_t = torch.from_numpy(legal_np).to(dev)
        lp_t = torch.zeros((Y, ACTIONS), dtype=torch.float32, device=dev)
        dec = np.flatnonzero(lay["decides"] > 0)
        if len(dec):
            dec_lp, _ = self._eval_policy(
                lay["u8"][dec], lay["i16"][dec], lay["legal"][dec]
            )
            lp_t[torch.from_numpy(dec).to(dev)] = dec_lp
        rho_t = magnet_safe_logp(legal_t, c.magnet)
        lp_np = np.where(legal_np, lp_t.cpu().numpy().astype(np.float64), -1e9)
        rho_np = np.where(legal_np, rho_t.cpu().numpy().astype(np.float64), -1e9)
        tic = self._lap(tic, "root_eval")

        beta2 = c.beta if c.foe_beta < 0 else c.foe_beta
        lam1, lam2 = c.alpha + c.beta, c.alpha + beta2
        roots = []
        for i in range(D):
            A, B = int(na[i]), int(nb[i])
            ya = first[i] + np.arange(A)
            yb = first[i] + A + np.arange(B)
            mag1 = (c.alpha * rho_np[ya] + c.beta * lp_np[ya]) / lam1
            mag2 = (c.alpha * rho_np[yb] + beta2 * lp_np[yb]) / lam2
            roots.append(
                dict(
                    A=A,
                    B=B,
                    ya=ya,
                    yb=yb,
                    m1=mag1,
                    m2=mag2,
                    g1=legal_np[ya],
                    g2=legal_np[yb],
                    total=np.zeros((A, B, ACTIONS, ACTIONS)),
                    count=np.zeros((A, B, ACTIONS, ACTIONS)),
                    l1=None,
                    l2=None,
                )
            )

        rd_budgets = round_budgets(c.joint_budget, c.rounds)
        iters = []
        steps = 0
        rng = np.random.default_rng(seed)
        for rd, per_round in enumerate(rd_budgets):
            cells = []
            for i, x in enumerate(roots):
                p1 = np.exp(self._marginal(x, "l1", "m1", "g1"))
                p2 = np.exp(self._marginal(x, "l2", "m2", "g2"))
                u1 = x["g1"] / np.maximum(x["g1"].sum(-1, keepdims=True), 1.0)
                u2 = x["g2"] / np.maximum(x["g2"].sum(-1, keepdims=True), 1.0)
                s1 = (1.0 - c.floor) * p1 + c.floor * u1
                s2 = (1.0 - c.floor) * p2 + c.floor * u2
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
                at = (
                    vals["a"][m],
                    vals["b"][m],
                    vals["action"][m],
                    vals["foe_action"][m],
                )
                np.add.at(x["total"], at, vals["value"][m])
                np.add.at(x["count"], at, 1)
            iters.extend(
                solve_mmd_roots(
                    roots,
                    lam1,
                    lam2,
                    joint_mode=c.joint_mode,
                    shrink=c.shrink,
                    eta=c.eta,
                    mmd_iters=c.mmd_iters,
                    mmd_tol=c.mmd_tol,
                    extra=c.extra,
                )
            )
            tic = self._lap(tic, "update")

        picks = np.zeros(D, np.uint8)
        qs = []
        lps = torch.zeros((D, ACTIONS), dtype=torch.float32, device=dev)
        root_legal = torch.from_numpy(root_obs["legal"]).to(dev)
        for i, x in enumerate(roots):
            l1 = self._marginal(x, "l1", "m1", "g1")[0]  # A0
            logits = torch.from_numpy(l1).to(dev, torch.float32)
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
        if check is not None:
            check["types"] = lp_np
            check["layout"] = lay
            check["Q"] = [
                cell_means(
                    x["total"],
                    x["count"],
                    x["g1"][:, None, :, None] & x["g2"][None, :, None, :],
                    c.shrink,
                )
                for x in roots
            ]
            check["count"] = [x["count"] for x in roots]
            check["iters"] = iters
            check["pol"] = [(x["l1"], x["l2"]) for x in roots]
        return picks, qs, lps

    def _marginal(self, x, l, m, g):
        if x[l] is None:
            return np.where(
                x[g],
                x[m]
                - np.logaddexp.reduce(np.where(x[g], x[m], -1e9), -1, keepdims=True),
                -1e9,
            )
        if self.cfg.joint_mode == "per_type":
            return x[l][0]
        A, B = x["A"], x["B"]
        p = np.exp(x[l]).reshape(A, B, -1)
        p = p.mean(1) if l == "l1" else p.mean(0)
        return np.log(np.maximum(p, 1e-300))

    def _solve(self, x, lam1, lam2):
        c = self.cfg
        A, B = x["A"], x["B"]
        legal = x["g1"][:, None, :, None] & x["g2"][None, :, None, :]
        Q = cell_means(x["total"], x["count"], legal, c.shrink)
        if c.joint_mode == "per_type":
            l1, l2, q1, _, it = mmd(
                Q[None],
                np.full(A, 1 / A),
                np.full(B, 1 / B),
                x["m1"][None],
                x["m2"][None],
                lam1,
                lam2,
                x["g1"][None],
                x["g2"][None],
                x["l1"],
                x["l2"],
                c.eta,
                c.mmd_iters,
                c.mmd_tol,
                c.extra,
            )
            x["q1"] = q1[0, 0]
        elif c.joint_mode == "per_pair":
            G = A * B
            m1 = np.repeat(x["m1"], B, 0)[:, None]
            m2 = np.tile(x["m2"], (A, 1))[:, None]
            g1 = np.repeat(x["g1"], B, 0)[:, None]
            g2 = np.tile(x["g2"], (A, 1))[:, None]
            l1, l2, q1, _, it = mmd(
                Q.reshape(G, 1, 1, *Q.shape[2:]),
                np.ones(1),
                np.ones(1),
                m1,
                m2,
                lam1,
                lam2,
                g1,
                g2,
                x["l1"],
                x["l2"],
                c.eta,
                c.mmd_iters,
                c.mmd_tol,
                c.extra,
            )
            x["q1"] = q1[:B, 0].mean(0)
        else:
            raise ValueError(c.joint_mode)
        x["l1"], x["l2"] = l1, l2
        return it


class Rby5SearchAgent:
    """Wraps `Rby5Search` to match the `(env, obs, rows)` `match_pi4` interface."""

    def __init__(self, search: Rby5Search, greedy: bool = False):
        self.search = search
        self.greedy = greedy

    def start(self, battles: int):
        pass

    def act(self, env, obs, rows) -> np.ndarray:
        rows = np.asarray(rows, np.int64)
        a_np = np.zeros(len(rows), dtype=np.int64)
        if "game" in obs:
            live = np.flatnonzero(obs["game"][rows] == 0)
            dead = np.flatnonzero(obs["game"][rows] != 0)
        else:
            live = np.arange(len(rows), dtype=np.int64)
            dead = np.zeros(0, dtype=np.int64)
        if len(live):
            a, _, _ = self.search.run_selfplay(env, obs, rows[live], greedy=self.greedy)
            a_np[live] = a.astype(np.int64)
        if len(dead):
            r5 = env.rby5_obs()
            drows = rows[dead]
            a_np[dead] = self.search.eval.sample_actions(
                r5["u8"][drows],
                r5["i16"][drows],
                r5["legal"][drows],
                greedy=self.greedy,
            ).astype(np.int64)
        ch = np.where(
            a_np < 4, ((a_np + 1) << 2) | MOVE, ((a_np - 2) << 2) | SWITCH
        ).astype(np.uint8)
        matches = obs["choices"][rows] == ch[:, None]
        if not matches.any(axis=1).all():
            raise RuntimeError(
                "Rby5SearchAgent picked an action absent from obs['choices']"
            )
        return matches.argmax(axis=1).astype(np.uint8)
