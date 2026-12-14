"""Torch-free Joint/Vanilla MMD search for rby5 over `oak.env.Rby5Rollouts`."""

from __future__ import annotations

import time

import numpy as np

from oak import env as oak_env
from oak.nn.rby5_native import (
    ACTIONS,
    Rby5NativeEvaluator,
    magnet_safe_logp_np,
    safe_log_softmax_np,
)
from oak.search.mmd.solver import SearchConfig, cell_means, mmd


def round_budgets(budget: int, rounds: int) -> list[int]:
    r = max(1, int(rounds))
    b = max(r, int(budget))
    base, rem = divmod(b, r)
    return [base + (1 if i < rem else 0) for i in range(r)]


class Rby5NativeSearch:
    """Torch-free MMD search for `oak.arena.main` using `Rby5NativeEvaluator`."""

    def __init__(
        self,
        evaluator: Rby5NativeEvaluator,
        teams: list[str],
        cfg: SearchConfig = SearchConfig(),
        *,
        shards: int = 16,
        threads: int = 4,
        ratio: float = 0.1,
        seed: int = 0,
    ):
        self.eval = evaluator
        self.cfg = cfg
        self.r = oak_env.Rby5Rollouts(
            list(teams), shards=shards, threads=threads, ratio=ratio
        )
        self.rng = np.random.default_rng(seed)
        self.last_timing: dict[str, float] = {}
        self.last_rollouts: int = 0

    def _rollout_loop(self, seed: int) -> int:
        r = self.r
        obs = r.start(seed)
        steps = 0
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
                )
            if len(is_leaf):
                vals[is_leaf] = self.eval.eval_values(
                    u8[is_leaf], i16[is_leaf], legal[is_leaf]
                )
            obs = r.step(picks, vals)
            steps += 1
        return steps

    @staticmethod
    def _marginal(x: dict, lk: str, mk: str, gk: str) -> np.ndarray:
        l = x[mk] if x[lk] is None else x[lk]
        if l.ndim == 3:
            l = l.mean(axis=1 if lk == "l1" else 0)
        g = x[gk]
        x0 = np.where(g, l, -1e9)
        mx = np.max(x0, axis=-1, keepdims=True)
        e = np.where(g, np.exp(x0 - mx), 0.0)
        return np.where(
            g, x0 - mx - np.log(np.maximum(e.sum(-1, keepdims=True), 1e-300)), -1e9
        )

    def search_client(
        self, client, *, seed: int | None = None
    ) -> tuple[int, np.ndarray, np.ndarray, float]:
        """Run search for a single `oak_env.Client` decision.

        Returns `(action_slot, probs [9], q [9], root_value_win_minus_loss)`.
        """
        c = self.cfg
        seed = int(self.rng.integers(1 << 62)) if seed is None else int(seed)
        t0 = time.perf_counter()

        obs = client.rby5_obs()
        u8 = obs["u8"]
        i16 = obs["i16"]
        legal = obs["legal"].astype(bool)

        if not c.joint:
            return self._search_vanilla(client, u8, i16, legal, seed, t0)
        return self._search_joint(client, u8, i16, legal, seed, t0)

    def _search_vanilla(self, client, u8, i16, legal, seed, t0):
        c = self.cfg
        r = self.r
        n_leg = int(legal[0].sum())
        worlds = (
            c.worlds if c.worlds > 0 else max(1, c.budget // max(1, c.reps * n_leg))
        )

        r.clear()
        r.add_client(client, worlds, c.reps, c.depth, seed)
        t1 = time.perf_counter()
        self._rollout_loop(seed + 1)
        t2 = time.perf_counter()

        lp, _, _ = self.eval.eval_policy_value(u8, i16, legal)
        rho = magnet_safe_logp_np(legal, c.magnet)[0]
        q = np.asarray(r.q(0), dtype=np.float64)
        lam = c.alpha + c.beta
        logits = (q + c.alpha * rho + c.beta * lp[0]) / lam
        _, p = safe_log_softmax_np(logits[None].astype(np.float32), legal)
        p = p[0]
        pick = int(self.rng.choice(ACTIONS, p=p / p.sum()))
        v = float(np.sum(p * q))
        t3 = time.perf_counter()
        self.last_rollouts = int(r.rollouts)
        self.last_timing = {
            "sample": t1 - t0,
            "rollouts": t2 - t1,
            "solve": t3 - t2,
            "total": t3 - t0,
        }
        return pick, p, q, v

    def _search_joint(self, client, u8, i16, legal, seed, t0):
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
        if len(dec):
            dec_lp = self.eval.eval_policy_logp(
                lay["u8"][dec], lay["i16"][dec], lay["legal"][dec]
            )
            lp_np[dec] = dec_lp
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

        rd_budgets = round_budgets(c.joint_budget, c.rounds)
        rng = np.random.default_rng(seed)
        t_roll = 0.0
        t_solve = 0.0
        total_rollouts = 0
        q1_last = np.zeros((A, ACTIONS), dtype=np.float64)

        for rd, per_round in enumerate(rd_budgets):
            tr0 = time.perf_counter()
            p1 = np.exp(self._marginal(x, "l1", "m1", "g1"))
            p2 = np.exp(self._marginal(x, "l2", "m2", "g2"))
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
            self._rollout_loop(seed + 1 + rd)
            vals = r.joint_values()
            total_rollouts += len(vals["root"])
            at = (vals["a"], vals["b"], vals["action"], vals["foe_action"])
            np.add.at(x["total"], at, vals["value"])
            np.add.at(x["count"], at, 1)
            tr1 = time.perf_counter()
            t_roll += tr1 - tr0

            g12 = x["g1"][:, None, :, None] & x["g2"][None, :, None, :]
            Q = cell_means(x["total"], x["count"], g12, c.shrink)[None]
            w1 = np.full(A, 1.0 / A)
            w2 = np.full(B, 1.0 / B)
            eta = c.eta if c.eta > 0 else (1.0 if c.extra else min(lam1, lam2) / 4.0)
            l1, l2, q1, _, _ = mmd(
                Q,
                w1,
                w2,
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
            x["l1"] = l1[0]
            x["l2"] = l2[0]
            q1_last = q1[0]
            t_solve += time.perf_counter() - tr1

        # A0 is our real team
        l0 = np.where(x["g1"][0], x["l1"][0], -1e9)
        l0 -= l0.max()
        p = np.where(x["g1"][0], np.exp(l0), 0.0)
        p /= p.sum()
        q = q1_last[0]
        pick = int(rng.choice(ACTIONS, p=p))
        v = float(np.sum(p * q))
        t_end = time.perf_counter()
        self.last_rollouts = total_rollouts
        self.last_timing = {
            "sample": t_sample - t0,
            "root_eval": t_root - t_sample,
            "rollouts": t_roll,
            "solve": t_solve,
            "total": t_end - t0,
        }
        return pick, p.astype(np.float32), q, v
