"""Tests that `oak.search.mmd.solver.mmd` converges to Bayesian Nash Equilibrium
on zero-sum Bayesian matrix games.

Covers:
1. Exact analytical Bayesian bluffing game (2 P1 types with non-uniform prior
   vs 1 blind P2 type; unique interior BNE pi1(High)=[1,0], pi1(Low)=[1/6,5/6],
   pi2=[2/3,1/3], value=-1/9).
2. Regularization-limit convergence: as lam -> 0 on a batch of random 3x4-type
   Bayesian matrix games with non-uniform priors, ragged legal action counts,
   and arbitrary magnets, Bayesian NashConv (exploitability) decreases
   monotonically to ~0.
3. Exact KL-regularized (magnet) Nash KKT optimality at finite lam and
   zero-sum value duality / legal-action support invariants.
"""

from __future__ import annotations

import importlib.util
import os
import unittest

import numpy as np

try:
    from oak.search.mmd.solver import mmd
except ModuleNotFoundError:
    _SPEC = importlib.util.spec_from_file_location(
        "oak_mmd_solver",
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "..",
            "src",
            "oak",
            "search",
            "mmd",
            "solver.py",
        ),
    )
    _MOD = importlib.util.module_from_spec(_SPEC)
    _SPEC.loader.exec_module(_MOD)
    mmd = _MOD.mmd


def bayesian_nash_conv(Q, w1, w2, l1, l2, legal1, legal2):
    """Bayesian NashConv (exploit1 + exploit2) per game in a batch [G].

    For zero-sum Bayesian game Q [G, a, b, N, M] with type priors w1 [a], w2 [b]:
      q1[g, a, i] = sum_b w2[b] sum_j Q[g, a, b, i, j] p2[g, b, j]
      q2[g, b, j] = -sum_a w1[a] sum_i Q[g, a, b, i, j] p1[g, a, i]
      exploit1[g] = sum_a w1[a] (max_{i legal} q1[g, a, i] - p1[g, a] . q1[g, a])
      exploit2[g] = sum_b w2[b] (max_{j legal} q2[g, b, j] - p2[g, b] . q2[g, b])
    """
    p1 = np.exp(l1)
    p2 = np.exp(l2)
    q1 = np.einsum("gabij,b,gbj->gai", Q, w2, p2)
    q2 = -np.einsum("gabij,a,gai->gbj", Q, w1, p1)

    v1 = (p1 * q1).sum(axis=-1)
    v2 = (p2 * q2).sum(axis=-1)
    br1 = np.where(legal1, q1, -np.inf).max(axis=-1)
    br2 = np.where(legal2, q2, -np.inf).max(axis=-1)

    exp1 = ((br1 - v1) * w1[None, :]).sum(axis=-1)
    exp2 = ((br2 - v2) * w2[None, :]).sum(axis=-1)
    return (
        exp1 + exp2,
        exp1,
        exp2,
        (v1 * w1[None, :]).sum(axis=-1),
        (v2 * w2[None, :]).sum(axis=-1),
    )


def _uniform_log_magnet(legal):
    n = legal.sum(axis=-1, keepdims=True)
    return np.where(legal, -np.log(np.maximum(n, 1)), -1e9)


class TestMmdBayesianNash(unittest.TestCase):
    def test_analytical_bayesian_bluffing_game(self):
        """2-type P1 (High p=1/3, Low p=2/3) vs 1-type P2; unique BNE."""
        w1 = np.array([1.0 / 3.0, 2.0 / 3.0], dtype=np.float64)
        w2 = np.array([1.0], dtype=np.float64)

        # Actions: P1=(Bet, Check), P2=(Call, Fold)
        Q = np.zeros((1, 2, 1, 2, 2), dtype=np.float64)
        Q[0, 0, 0] = [[2.0, 1.0], [1.0, 1.0]]  # High
        Q[0, 1, 0] = [[-2.0, 1.0], [-1.0, -1.0]]  # Low

        legal1 = np.ones((1, 2, 2), dtype=bool)
        legal2 = np.ones((1, 1, 2), dtype=bool)
        m1 = _uniform_log_magnet(legal1)
        m2 = _uniform_log_magnet(legal2)

        # Solve at small lambda with extragradient MMD (eta < 1 / L, L ~ 2)
        l1, l2, _, _, _ = mmd(
            Q,
            w1,
            w2,
            m1,
            m2,
            lam1=1e-4,
            lam2=1e-4,
            legal1=legal1,
            legal2=legal2,
            eta=0.25,
            iters=30000,
            tol=1e-9,
            extra=True,
        )
        p1, p2 = np.exp(l1[0]), np.exp(l2[0])
        nash_conv, _, _, v1, v2 = bayesian_nash_conv(Q, w1, w2, l1, l2, legal1, legal2)

        np.testing.assert_allclose(p1[0], [1.0, 0.0], atol=1e-3)
        np.testing.assert_allclose(p1[1], [1.0 / 6.0, 5.0 / 6.0], atol=2e-3)
        np.testing.assert_allclose(p2[0], [2.0 / 3.0, 1.0 / 3.0], atol=2e-3)
        self.assertAlmostEqual(float(v1[0]), -1.0 / 9.0, places=3)
        self.assertAlmostEqual(float(v1[0] + v2[0]), 0.0, places=12)
        self.assertLess(float(nash_conv[0]), 1e-3)

    def test_random_bayesian_games_converge_to_nash_as_lambda_shrinks(self):
        """Batch of 20 random 3x4 Bayesian matrix games with non-uniform priors
        and ragged legal action counts: NashConv -> 0 as lam -> 0."""
        rng = np.random.default_rng(42)
        G, A, B, N, M = 12, 3, 4, 6, 5
        w1 = rng.dirichlet(np.ones(A))
        w2 = rng.dirichlet(np.ones(B))

        n1 = rng.integers(2, N + 1, size=(G, A))
        n2 = rng.integers(2, M + 1, size=(G, B))
        legal1 = np.arange(N)[None, None, :] < n1[:, :, None]
        legal2 = np.arange(M)[None, None, :] < n2[:, :, None]

        Q = rng.uniform(-1.0, 1.0, size=(G, A, B, N, M))
        Q *= legal1[:, :, None, :, None] & legal2[:, None, :, None, :]

        # Arbitrary non-uniform magnets (should still vanish as lam -> 0)
        m1 = np.log(rng.dirichlet(np.ones(N), size=(G, A)))
        m2 = np.log(rng.dirichlet(np.ones(M), size=(G, B)))

        mean_convs = []
        l1_init, l2_init = None, None
        for lam, iters, tol in (
            (1e-1, 5000, 1e-7),
            (1e-2, 10000, 1e-7),
            (1e-3, 15000, 1e-7),
            (1e-4, 25000, 1e-7),
        ):
            l1, l2, q1, q2, _ = mmd(
                Q,
                w1,
                w2,
                m1,
                m2,
                lam1=lam,
                lam2=lam,
                legal1=legal1,
                legal2=legal2,
                l1=l1_init,
                l2=l2_init,
                eta=0.5,
                iters=iters,
                tol=tol,
                extra=True,
            )
            l1_init, l2_init = l1, l2  # warm-start homotopy across lambdas
            nash_conv, _, _, v1, v2 = bayesian_nash_conv(
                Q, w1, w2, l1, l2, legal1, legal2
            )
            mean_convs.append(float(nash_conv.mean()))

            # Zero-sum duality and illegal-action support invariants
            np.testing.assert_allclose(v1 + v2, 0.0, atol=1e-12)
            self.assertEqual(float(np.exp(l1)[~legal1].max()), 0.0)
            self.assertEqual(float(np.exp(l2)[~legal2].max()), 0.0)

        # Monotone decrease in Bayesian NashConv as lam shrinks
        for prev, curr in zip(mean_convs, mean_convs[1:]):
            self.assertLess(curr, prev)

        # Tight BNE at lam=1e-4 across all 20 games
        self.assertLess(float(nash_conv.max()), 2e-3)
        self.assertLess(float(nash_conv.mean()), 5e-4)

    def test_finite_lambda_kkt_fixed_point(self):
        """At finite (lam1, lam2) with asymmetric regularization, extragradient
        and plain MMD both hit the exact KL-regularized Bayesian equilibrium."""
        rng = np.random.default_rng(7)
        G, A, B, N, M = 5, 3, 3, 5, 5
        w1 = np.array([0.2, 0.5, 0.3])
        w2 = np.array([0.1, 0.3, 0.6])
        legal1 = np.ones((G, A, N), dtype=bool)
        legal2 = np.ones((G, B, M), dtype=bool)
        Q = rng.uniform(-1.0, 1.0, size=(G, A, B, N, M))
        m1 = np.log(rng.dirichlet(np.ones(N), size=(G, A)))
        m2 = np.log(rng.dirichlet(np.ones(M), size=(G, B)))
        lam1, lam2 = 0.1, 0.05

        def kkt_residual(l, q, lam, m, legal):
            x = np.where(legal, q / lam + m, -1e9)
            x = x - np.logaddexp.reduce(x, axis=-1, keepdims=True)
            return float(np.abs(np.exp(l) - np.exp(x)).max())

        l1_e, l2_e, q1_e, q2_e, it_e = mmd(
            Q,
            w1,
            w2,
            m1,
            m2,
            lam1,
            lam2,
            legal1,
            legal2,
            eta=0.5,
            iters=10000,
            tol=1e-8,
            extra=True,
        )
        l1_p, l2_p, q1_p, q2_p, it_p = mmd(
            Q,
            w1,
            w2,
            m1,
            m2,
            lam1,
            lam2,
            legal1,
            legal2,
            eta=0.02,
            iters=20000,
            tol=1e-9,
            extra=False,
        )

        self.assertLess(it_e, 10000)
        self.assertLess(it_p, 20000)
        self.assertLess(kkt_residual(l1_e, q1_e, lam1, m1, legal1), 1e-6)
        self.assertLess(kkt_residual(l2_e, q2_e, lam2, m2, legal2), 1e-6)
        self.assertLess(kkt_residual(l1_p, q1_p, lam1, m1, legal1), 1e-6)
        self.assertLess(kkt_residual(l2_p, q2_p, lam2, m2, legal2), 1e-6)
        np.testing.assert_allclose(np.exp(l1_e), np.exp(l1_p), atol=1e-5)
        np.testing.assert_allclose(np.exp(l2_e), np.exp(l2_p), atol=1e-5)

    def test_simultaneous_cycling_vanilla_and_plain_vs_extragradient(self):
        """In a simultaneous-move zero-sum game at Ataraxos's lam=0.022,
        skew-symmetric coupling makes BOTH:
          (1) iterated vanilla Ataraxos closed-form update softmax(q/lam + m), and
          (2) plain simultaneous MMD (`extra=False`) at eta=1.0
        cycle without converging, whereas extragradient MMD (`extra=True`, eta=1.0)
        converges cleanly to the exact regularized equilibrium."""
        lam = 0.022  # Ataraxos alpha=0.002 + beta=0.02
        w1 = np.array([1.0 / 3.0, 2.0 / 3.0], dtype=np.float64)
        w2 = np.array([1.0], dtype=np.float64)
        # Scale payoffs to [-1, 1] (like oak values)
        Q = np.zeros((1, 2, 1, 2, 2), dtype=np.float64)
        Q[0, 0, 0] = [[1.0, 0.5], [0.5, 0.5]]
        Q[0, 1, 0] = [[-1.0, 0.5], [-0.5, -0.5]]
        legal1 = np.ones((1, 2, 2), dtype=bool)
        legal2 = np.ones((1, 1, 2), dtype=bool)
        m1 = _uniform_log_magnet(legal1)
        m2 = _uniform_log_magnet(legal2)

        def kkt_residual(l, q, m, legal):
            x = np.where(legal, q / lam + m, -1e9)
            x = x - np.logaddexp.reduce(x, axis=-1, keepdims=True)
            return float(np.abs(np.exp(l) - np.exp(x)).max())

        # 1. Iterated vanilla Ataraxos closed-form update: l <- norm(q/lam + m)
        l1_v, l2_v = m1.copy(), m2.copy()
        last_step_v = 0.0
        for _ in range(500):
            p1, p2 = np.exp(l1_v), np.exp(l2_v)
            q1 = np.einsum("gabij,b,gbj->gai", Q, w2, p2)
            q2 = -np.einsum("gabij,a,gai->gbj", Q, w1, p1)
            n1 = q1 / lam + m1
            n1 = n1 - np.logaddexp.reduce(n1, axis=-1, keepdims=True)
            n2 = q2 / lam + m2
            n2 = n2 - np.logaddexp.reduce(n2, axis=-1, keepdims=True)
            last_step_v = max(
                float(np.abs(np.exp(n1) - p1).max()),
                float(np.abs(np.exp(n2) - p2).max()),
            )
            l1_v, l2_v = n1, n2
        # Cycles violently (step size stays O(1), never settles)
        self.assertGreater(last_step_v, 0.1)

        # 2. Plain simultaneous MMD (extra=False) at eta=1.0: also cycles
        l1_p, l2_p, q1_p, q2_p, it_p = mmd(
            Q,
            w1,
            w2,
            m1,
            m2,
            lam,
            lam,
            legal1,
            legal2,
            eta=1.0,
            iters=2000,
            tol=1e-6,
            extra=False,
        )
        res_p = max(
            kkt_residual(l1_p, q1_p, m1, legal1),
            kkt_residual(l2_p, q2_p, m2, legal2),
        )
        self.assertEqual(it_p, 2000)
        self.assertGreater(res_p, 0.1)

        # 3. Extragradient MMD (extra=True) at eta=1.0: converges cleanly
        l1_e, l2_e, q1_e, q2_e, it_e = mmd(
            Q,
            w1,
            w2,
            m1,
            m2,
            lam,
            lam,
            legal1,
            legal2,
            eta=1.0,
            iters=2000,
            tol=1e-6,
            extra=True,
        )
        res_e = max(
            kkt_residual(l1_e, q1_e, m1, legal1),
            kkt_residual(l2_e, q2_e, m2, legal2),
        )
        self.assertLess(it_e, 2000)
        self.assertLess(res_e, 1e-4)


if __name__ == "__main__":
    unittest.main()
