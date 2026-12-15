"""Torch-free rby5 search over `oak.env.Rby5Rollouts` supporting all algos:

- `mmd_team`: Joint Bayesian MMD (`per_type`)
- `mmd_pair`: Joint Bayesian MMD (`per_pair`)
- `rd_mat`:   Bayesian Replicator Dynamics on empirical payoff matrix
- `rd_samp`:  Sample-based EXP3-IX Bayesian Replicator Dynamics
- `vanilla`:  One-sided closed-form MMD (Ataraxos paper baseline)
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from oak import env as oak_env
from oak.nn.rby5_native import (
    ACTIONS,
    Rby5NativeEvaluator,
    clip_policy_np,
    magnet_safe_logp_np,
    safe_log_softmax_np,
)
from oak.search.mmd.solver import cell_means, mmd

ALGOS = ("mmd_team", "mmd_pair", "rd_mat", "rd_samp", "vanilla")


@dataclass
class NativeSearchConfig:
    algo: str = "mmd_team"  # mmd_team | mmd_pair | rd_mat | rd_samp | vanilla
    budget: int = 512
    rounds: int = 4
    depth: int = 4
    types_a: int = 3
    types_b: int = 3
    floor: float = 0.25
    shrink: float = 1.0
    # Vanilla-only
    worlds: int = 0
    reps: int = 2
    # MMD params
    alpha: float = 0.002
    beta: float = 0.02
    foe_beta: float = -1.0
    magnet: str = "attack_switch"
    eta: float = 0.0
    extra: bool = True
    mmd_iters: int = 2000
    mmd_tol: float = 1e-5
    # RD params
    rd_iters: int = 500
    rd_lr: float = 1.0
    rd_lr_decay: float = 1.0
    ix_gamma: float = 0.05
    init_from_net: bool = True
    use_avg: bool = True
    # Action selection (temp applied before clip)
    temp: float = 1.0
    clip: float = 1.0
    rollout_temp: float = 1.0
    rollout_clip: float = 0.0
    greedy: bool = False
    act_rows: int = 2048


def round_budgets(budget: int, rounds: int) -> list[int]:
    r = max(1, int(rounds))
    b = max(r, int(budget))
    base, rem = divmod(b, r)
    return [base + (1 if i < rem else 0) for i in range(r)]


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
    """Pure-NumPy Bayesian Replicator Dynamics (matches `oak.search.rd_rby5`)."""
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


class Rby5NativeSearch:
    """Torch-free search for `oak.arena.main` using `Rby5NativeEvaluator`."""

    def __init__(
        self,
        evaluator: Rby5NativeEvaluator,
        teams: list[str],
        cfg: NativeSearchConfig = NativeSearchConfig(),
        *,
        shards: int = 16,
        threads: int = 4,
        ratio: float = 0.1,
        seed: int = 0,
    ):
        if cfg.algo not in ALGOS:
            raise ValueError(f"unknown algo: {cfg.algo!r} (expected {ALGOS})")
        self.eval = evaluator
        self.cfg = cfg
        self.r = oak_env.Rby5Rollouts(
            list(teams), shards=shards, threads=threads, ratio=ratio
        )
        self.rng = np.random.default_rng(seed)
        self.last_timing: dict[str, float] = {}
        self.last_rollouts: int = 0
        self.last_evals: int = 0

    def _rollout_loop(self, seed: int) -> tuple[int, int]:
        r = self.r
        obs = r.start(seed)
        steps = 0
        evals = 0
        while not r.done:
            u8, i16, legal = obs["u8"], obs["i16"], obs["legal"]
            leaf = np.asarray(obs["leaf"], dtype=bool)
            D = len(u8)
            picks = np.zeros((D,), dtype=np.uint8)
            vals = np.zeros((D,), dtype=np.float32)
            non_leaf = np.flatnonzero(~leaf)
            is_leaf = np.flatnonzero(leaf)
            if len(non_leaf):
                picks[non_leaf] = self.eval.sample_actions(
                    u8[non_leaf],
                    i16[non_leaf],
                    legal[non_leaf],
                    seed + steps * 997,
                    clip=self.cfg.rollout_clip,
                    temp=self.cfg.rollout_temp,
                )
                evals += len(non_leaf)
            if len(is_leaf):
                vals[is_leaf] = self.eval.eval_values(
                    u8[is_leaf], i16[is_leaf], legal[is_leaf]
                )
                evals += len(is_leaf)
            obs = r.step(picks, vals)
            steps += 1
        return steps, evals

    @staticmethod
    def _marginal_mmd(x: dict, lk: str, mk: str, gk: str) -> np.ndarray:
        """Marginal log-policy `[types, ACTIONS]` for `per_type` or `per_pair`."""
        l = x[mk] if x[lk] is None else x[lk]
        if l.ndim == 3:
            # per_pair: l has shape [A*B, 1, ACTIONS] -> reshape [A, B, ACTIONS]
            A, B = x["A"], x["B"]
            p = np.exp(l.reshape(A, B, ACTIONS))
            m = p.mean(axis=1) if lk == "l1" else p.mean(axis=0)
            return np.where(x[gk], np.log(np.maximum(m, 1e-300)), -1e9)
        g = x[gk]
        x0 = np.where(g, l, -1e9)
        mx = np.max(x0, axis=-1, keepdims=True)
        e = np.where(g, np.exp(x0 - mx), 0.0)
        return np.where(
            g, x0 - mx - np.log(np.maximum(e.sum(-1, keepdims=True), 1e-300)), -1e9
        )

    def _pick_action(self, p: np.ndarray, rng: np.random.Generator) -> int:
        if self.cfg.greedy:
            return int(np.argmax(p))
        ps = float(p.sum())
        if ps <= 0.0 or not np.isfinite(ps):
            return int(np.argmax(p))
        return int(rng.choice(ACTIONS, p=p / ps))

    def search_client(
        self, client, *, budget: int | None = None, seed: int | None = None
    ) -> tuple[int, np.ndarray, np.ndarray, float]:
        """Run search for a single `oak_env.Client` decision.

        Returns `(action_slot, probs [9], q [9], root_value_win_minus_loss)`.
        """
        c = self.cfg
        eff_budget = int(c.budget if budget is None else budget)
        seed = int(self.rng.integers(1 << 62)) if seed is None else int(seed)
        t0 = time.perf_counter()

        obs = client.rby5_obs()
        u8 = obs["u8"]
        i16 = obs["i16"]
        legal = obs["legal"].astype(bool)

        if c.algo == "vanilla":
            return self._search_vanilla(client, u8, i16, legal, eff_budget, seed, t0)
        if c.algo in ("mmd_team", "mmd_pair"):
            return self._search_mmd(client, eff_budget, seed, t0)
        return self._search_rd(client, eff_budget, seed, t0)

    def _search_vanilla(self, client, u8, i16, legal, budget, seed, t0):
        c = self.cfg
        r = self.r
        n_leg = int(legal[0].sum())
        worlds = c.worlds if c.worlds > 0 else max(1, budget // max(1, c.reps * n_leg))

        r.clear()
        r.add_client(client, worlds, c.reps, c.depth, seed)
        t1 = time.perf_counter()
        _, evals = self._rollout_loop(seed + 1)
        t2 = time.perf_counter()

        lp, _, _ = self.eval.eval_policy_value(u8, i16, legal)
        evals += len(u8)
        rho = magnet_safe_logp_np(legal, c.magnet)[0]
        q = np.asarray(r.q(0), dtype=np.float64)
        lam = c.alpha + c.beta
        logits = (q + c.alpha * rho + c.beta * lp[0]) / lam
        _, p = safe_log_softmax_np(logits[None].astype(np.float32), legal)
        p = clip_policy_np(p[0], legal[0], c.clip, temp=c.temp)
        pick = self._pick_action(p, self.rng)
        v = float(np.sum(p * q))
        t3 = time.perf_counter()
        self.last_rollouts = int(r.rollouts)
        self.last_evals = evals
        self.last_timing = {
            "sample": t1 - t0,
            "rollouts": t2 - t1,
            "solve": t3 - t2,
            "total": t3 - t0,
        }
        return pick, p.astype(np.float32), q, v

    def _search_mmd(self, client, budget, seed, t0):
        c = self.cfg
        r = self.r
        r.clear()
        r.add_joint_client(client, c.types_a, c.types_b, c.depth, seed)
        lay = r.joint_layout()
        t_sample = time.perf_counter()

        Y = len(lay["n_actions"])
        A = int(lay["a"][0])
        B = int(lay["b"][0])
        legal_np = lay["legal"].astype(bool).copy()
        waits = lay["waits"].astype(bool)
        if waits.any():
            legal_np[waits, :] = False
            legal_np[waits, 0] = True

        lp_np = np.zeros((Y, ACTIONS), dtype=np.float64)
        dec = np.flatnonzero(lay["decides"] > 0)
        evals = 0
        if len(dec):
            dec_lp = self.eval.eval_policy_logp(
                lay["u8"][dec], lay["i16"][dec], lay["legal"][dec]
            )
            lp_np[dec] = dec_lp
            evals += len(dec)
        rho_np = magnet_safe_logp_np(legal_np, c.magnet)
        lp_np = np.where(legal_np, lp_np, -1e9)
        rho_np = np.where(legal_np, rho_np, -1e9)
        t_root = time.perf_counter()

        beta2 = c.beta if c.foe_beta < 0 else c.foe_beta
        lam1, lam2 = c.alpha + c.beta, c.alpha + beta2
        ya = np.arange(A)
        yb = A + np.arange(B)
        x = dict(
            A=A,
            B=B,
            m1=(c.alpha * rho_np[ya] + c.beta * lp_np[ya]) / lam1,
            m2=(c.alpha * rho_np[yb] + beta2 * lp_np[yb]) / lam2,
            g1=legal_np[ya],
            g2=legal_np[yb],
            total=np.zeros((A, B, ACTIONS, ACTIONS)),
            count=np.zeros((A, B, ACTIONS, ACTIONS)),
            l1=None,
            l2=None,
        )

        rd_budgets = round_budgets(budget, c.rounds)
        rng = np.random.default_rng(seed)
        t_roll = 0.0
        t_solve = 0.0
        total_rollouts = 0
        q1_a0 = np.zeros(ACTIONS, dtype=np.float64)
        per_pair = c.algo == "mmd_pair"

        for rd, per_round in enumerate(rd_budgets):
            tr0 = time.perf_counter()
            p1 = np.exp(self._marginal_mmd(x, "l1", "m1", "g1"))
            p2 = np.exp(self._marginal_mmd(x, "l2", "m2", "g2"))
            u1 = x["g1"] / np.maximum(x["g1"].sum(-1, keepdims=True), 1.0)
            u2 = x["g2"] / np.maximum(x["g2"].sum(-1, keepdims=True), 1.0)
            s1 = (1.0 - c.floor) * p1 + c.floor * u1
            s2 = (1.0 - c.floor) * p2 + c.floor * u2
            prob = (s1[:, None, :, None] * s2[None, :, None, :]) / (A * B)
            counts = rng.multinomial(per_round, prob.reshape(-1) / prob.sum()).reshape(
                prob.shape
            )
            cells = [
                (0, a, b, ci, cj, int(counts[a, b, ci, cj]))
                for a, b, ci, cj in zip(*np.nonzero(counts))
            ]
            r.clear_rollouts()
            r.schedule(np.array(cells, np.int64).reshape(-1, 6))
            _, rd_evals = self._rollout_loop(seed + 1 + rd)
            evals += rd_evals
            vals = r.joint_values()
            total_rollouts += len(vals["root"])
            at = (vals["a"], vals["b"], vals["action"], vals["foe_action"])
            np.add.at(x["total"], at, vals["value"])
            np.add.at(x["count"], at, 1)
            tr1 = time.perf_counter()
            t_roll += tr1 - tr0

            g12 = x["g1"][:, None, :, None] & x["g2"][None, :, None, :]
            Q = cell_means(x["total"], x["count"], g12, c.shrink)[None]
            eta = c.eta if c.eta > 0 else (1.0 if c.extra else min(lam1, lam2) / 4.0)
            if not per_pair:
                l1, l2, q1, _, _ = mmd(
                    Q,
                    np.full(A, 1.0 / A),
                    np.full(B, 1.0 / B),
                    x["m1"][None],
                    x["m2"][None],
                    lam1,
                    lam2,
                    x["g1"][None],
                    x["g2"][None],
                    l1=None if x["l1"] is None else x["l1"][None],
                    l2=None if x["l2"] is None else x["l2"][None],
                    eta=eta,
                    iters=c.mmd_iters,
                    tol=c.mmd_tol,
                    extra=c.extra,
                )
                x["l1"], x["l2"] = l1[0], l2[0]
                q1_a0 = q1[0, 0]
            else:
                AB = A * B
                m1_p = np.repeat(x["m1"], B, axis=0).reshape(AB, 1, ACTIONS)
                m2_p = np.tile(x["m2"], (A, 1)).reshape(AB, 1, ACTIONS)
                g1_p = np.repeat(x["g1"], B, axis=0).reshape(AB, 1, ACTIONS)
                g2_p = np.tile(x["g2"], (A, 1)).reshape(AB, 1, ACTIONS)
                Q_p = Q.reshape(AB, 1, 1, ACTIONS, ACTIONS)
                l1, l2, q1, _, _ = mmd(
                    Q_p,
                    np.ones(1),
                    np.ones(1),
                    m1_p,
                    m2_p,
                    lam1,
                    lam2,
                    g1_p,
                    g2_p,
                    l1=x["l1"],
                    l2=x["l2"],
                    eta=eta,
                    iters=c.mmd_iters,
                    tol=c.mmd_tol,
                    extra=c.extra,
                )
                x["l1"], x["l2"] = l1, l2
                q1_a0 = q1[:B, 0].mean(0)
            t_solve += time.perf_counter() - tr1

        l0 = self._marginal_mmd(x, "l1", "m1", "g1")[0]
        l0 = np.where(x["g1"][0], l0, -1e9)
        l0 -= l0.max()
        p = np.where(x["g1"][0], np.exp(l0), 0.0)
        p = clip_policy_np(p, x["g1"][0], c.clip, temp=c.temp)
        pick = self._pick_action(p, rng)
        v = float(np.sum(p * q1_a0))
        t_end = time.perf_counter()
        self.last_rollouts = total_rollouts
        self.last_evals = evals
        self.last_timing = {
            "sample": t_sample - t0,
            "root_eval": t_root - t_sample,
            "rollouts": t_roll,
            "solve": t_solve,
            "total": t_end - t0,
        }
        return pick, p.astype(np.float32), q1_a0, v

    def _search_rd(self, client, budget, seed, t0):
        c = self.cfg
        r = self.r
        r.clear()
        r.add_joint_client(client, c.types_a, c.types_b, c.depth, seed)
        lay = r.joint_layout()
        t_sample = time.perf_counter()

        Y = len(lay["n_actions"])
        A = int(lay["a"][0])
        B = int(lay["b"][0])
        legal_np = lay["legal"].astype(bool).copy()
        waits = lay["waits"].astype(bool)
        if waits.any():
            legal_np[waits, :] = False
            legal_np[waits, 0] = True

        lp_np = np.zeros((Y, ACTIONS), dtype=np.float64)
        dec = np.flatnonzero(lay["decides"] > 0)
        evals = 0
        if len(dec):
            dec_lp = self.eval.eval_policy_logp(
                lay["u8"][dec], lay["i16"][dec], lay["legal"][dec]
            )
            lp_np[dec] = dec_lp
            evals += len(dec)
        lp_np = np.where(legal_np, lp_np, -np.inf)
        t_root = time.perf_counter()

        ya = np.arange(A)
        yb = A + np.arange(B)
        g1, g2 = legal_np[ya], legal_np[yb]
        init1 = lp_np[ya] if c.init_from_net else np.where(g1, 0.0, -np.inf)
        init2 = lp_np[yb] if c.init_from_net else np.where(g2, 0.0, -np.inf)
        p1 = _softmax_masked(init1, g1)
        p2 = _softmax_masked(init2, g2)
        l1, l2 = init1.copy(), init2.copy()
        p1_sum = np.zeros_like(p1)
        total = np.zeros((A, B, ACTIONS, ACTIONS))
        count = np.zeros((A, B, ACTIONS, ACTIONS))
        q1_a0 = np.zeros(ACTIONS, dtype=np.float64)

        rd_budgets = round_budgets(budget, c.rounds)
        rng = np.random.default_rng(seed)
        step_lr = float(c.rd_lr)
        t_roll = 0.0
        t_solve = 0.0
        total_rollouts = 0
        w1 = np.full(A, 1.0 / A)
        w2 = np.full(B, 1.0 / B)
        is_matrix = c.algo == "rd_mat"

        for rd, per_round in enumerate(rd_budgets):
            tr0 = time.perf_counter()
            u1 = g1 / np.maximum(g1.sum(-1, keepdims=True), 1.0)
            u2 = g2 / np.maximum(g2.sum(-1, keepdims=True), 1.0)
            s1 = (1.0 - c.floor) * p1 + c.floor * u1
            s2 = (1.0 - c.floor) * p2 + c.floor * u2
            prob = (s1[:, None, :, None] * s2[None, :, None, :]) / (A * B)
            counts = rng.multinomial(per_round, prob.reshape(-1) / prob.sum()).reshape(
                prob.shape
            )
            cells = [
                (0, a, b, ci, cj, int(counts[a, b, ci, cj]))
                for a, b, ci, cj in zip(*np.nonzero(counts))
            ]
            r.clear_rollouts()
            r.schedule(np.array(cells, np.int64).reshape(-1, 6))
            _, rd_evals = self._rollout_loop(seed + 1 + rd)
            evals += rd_evals
            vals = r.joint_values()
            total_rollouts += len(vals["root"])
            tr1 = time.perf_counter()
            t_roll += tr1 - tr0

            a_idx = vals["a"]
            b_idx = vals["b"]
            ci_idx = vals["action"]
            cj_idx = vals["foe_action"]
            v_arr = vals["value"].astype(np.float64)

            if is_matrix:
                np.add.at(total, (a_idx, b_idx, ci_idx, cj_idx), v_arr)
                np.add.at(count, (a_idx, b_idx, ci_idx, cj_idx), 1)
                g12 = g1[:, None, :, None] & g2[None, :, None, :]
                Q = cell_means(total, count, g12, c.shrink)
                p1_avg, p2_avg, p1_last, p2_last, q1_avg, _ = bayes_nash_rd(
                    Q,
                    w1,
                    w2,
                    g1,
                    g2,
                    init_logits1=init1,
                    init_logits2=init2,
                    iterations=c.rd_iters,
                    lr=c.rd_lr,
                    lr_decay=c.rd_lr_decay,
                )
                p1 = p1_avg if c.use_avg else p1_last
                p2 = p2_avg if c.use_avg else p2_last
                q1_a0 = q1_avg[0]
            else:
                p1_cur = _softmax_masked(l1, g1)
                p2_cur = _softmax_masked(l2, g2)
                p1_sum += p1_cur

                q1_hat = np.zeros((A, ACTIONS), dtype=np.float64)
                n1_type = np.zeros(A, dtype=np.float64)
                w_opp = p2_cur[b_idx, cj_idx] / np.maximum(s2[b_idx, cj_idx], 1e-12)
                iw1 = (v_arr * w_opp) / (s1[a_idx, ci_idx] + c.ix_gamma)
                np.add.at(q1_hat, (a_idx, ci_idx), iw1)
                np.add.at(n1_type, a_idx, 1.0)
                q1_hat /= np.maximum(n1_type[:, None], 1.0)

                q2_hat = np.zeros((B, ACTIONS), dtype=np.float64)
                n2_type = np.zeros(B, dtype=np.float64)
                w_own = p1_cur[a_idx, ci_idx] / np.maximum(s1[a_idx, ci_idx], 1e-12)
                iw2 = (-v_arr * w_own) / (s2[b_idx, cj_idx] + c.ix_gamma)
                np.add.at(q2_hat, (b_idx, cj_idx), iw2)
                np.add.at(n2_type, b_idx, 1.0)
                q2_hat /= np.maximum(n2_type[:, None], 1.0)

                adv1 = q1_hat - (p1_cur * q1_hat).sum(axis=-1, keepdims=True)
                adv2 = q2_hat - (p2_cur * q2_hat).sum(axis=-1, keepdims=True)
                l1 = np.where(g1, l1 + step_lr * adv1, -np.inf)
                l2 = np.where(g2, l2 + step_lr * adv2, -np.inf)
                p1 = _softmax_masked(l1, g1)
                p2 = _softmax_masked(l2, g2)
                q1_a0 = q1_hat[0]
                step_lr *= c.rd_lr_decay
            t_solve += time.perf_counter() - tr1

        p_out = (
            (p1_sum[0] / len(rd_budgets)) if (not is_matrix and c.use_avg) else p1[0]
        )
        p_out = clip_policy_np(p_out, g1[0], c.clip, temp=c.temp)
        pick = self._pick_action(p_out, rng)
        v = float(np.sum(p_out * q1_a0))
        t_end = time.perf_counter()
        self.last_rollouts = total_rollouts
        self.last_evals = evals
        self.last_timing = {
            "sample": t_sample - t0,
            "root_eval": t_root - t_sample,
            "rollouts": t_roll,
            "solve": t_solve,
            "total": t_end - t0,
        }
        return pick, p_out.astype(np.float32), q1_a0, v
