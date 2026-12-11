"""Unit tests for `oak.search.rd_rby5.bayes_nash_rd`."""

from __future__ import annotations

import importlib.util
import os
import unittest

import numpy as np

# Load pure-numpy `bayes_nash_rd` without requiring compiled native extensions.
_SRC_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "src",
    "oak",
    "search",
    "rd_rby5.py",
)


def _load_bayes_nash_rd():
    try:
        from oak.search.rd_rby5 import bayes_nash_rd

        return bayes_nash_rd
    except ModuleNotFoundError:
        import ast

        with open(_SRC_PATH) as f:
            src = f.read()
        tree = ast.parse(src, filename=_SRC_PATH)
        keep = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name in ("_softmax_masked", "bayes_nash_rd")
        ]
        mod_ast = ast.Module(body=keep, type_ignores=[])
        ns = {"np": np}
        exec(compile(mod_ast, _SRC_PATH, "exec"), ns)
        return ns["bayes_nash_rd"]


bayes_nash_rd = _load_bayes_nash_rd()


def _bayesian_nash_conv(Q, w1, w2, p1, p2, legal1, legal2):
    q1 = np.einsum("abij,b,bj->ai", Q, w2, p2)
    q2 = -np.einsum("abij,a,ai->bj", Q, w1, p1)
    v1 = (p1 * q1).sum(axis=-1)
    v2 = (p2 * q2).sum(axis=-1)
    br1 = np.where(legal1, q1, -np.inf).max(axis=-1)
    br2 = np.where(legal2, q2, -np.inf).max(axis=-1)
    return float(((br1 - v1) * w1).sum() + ((br2 - v2) * w2).sum())


class TestBayesNashRd(unittest.TestCase):
    def test_analytical_bluffing_game_from_net_logits(self):
        """Time-averaged replicator dynamics converges to exact BNE even when
        initialized from non-uniform (wrong) raw network logits."""
        w1 = np.array([1.0 / 3.0, 2.0 / 3.0])
        w2 = np.array([1.0])
        Q = np.zeros((2, 1, 2, 2))
        Q[0, 0] = [[2.0, 1.0], [1.0, 1.0]]
        Q[1, 0] = [[-2.0, 1.0], [-1.0, -1.0]]
        legal1 = np.ones((2, 2), dtype=bool)
        legal2 = np.ones((1, 2), dtype=bool)

        init1 = np.array([[-1.5, 1.5], [1.2, -0.8]])  # wrong prior logits
        init2 = np.array([[-1.0, 1.0]])

        p1_avg, p2_avg, _, _, _, _ = bayes_nash_rd(
            Q,
            w1,
            w2,
            legal1,
            legal2,
            init_logits1=init1,
            init_logits2=init2,
            iterations=4000,
            lr=0.5,
        )
        nc = _bayesian_nash_conv(Q, w1, w2, p1_avg, p2_avg, legal1, legal2)
        np.testing.assert_allclose(p1_avg[0], [1.0, 0.0], atol=1e-2)
        np.testing.assert_allclose(p1_avg[1], [1.0 / 6.0, 5.0 / 6.0], atol=2e-2)
        np.testing.assert_allclose(p2_avg[0], [2.0 / 3.0, 1.0 / 3.0], atol=2e-2)
        self.assertLess(nc, 1e-2)

    def test_random_bayesian_games_ragged_legal_masks(self):
        rng = np.random.default_rng(123)
        A, B, N, M = 3, 4, 6, 5
        w1 = rng.dirichlet(np.ones(A))
        w2 = rng.dirichlet(np.ones(B))
        legal1 = np.arange(N)[None, :] < rng.integers(2, N + 1, size=(A, 1))
        legal2 = np.arange(M)[None, :] < rng.integers(2, M + 1, size=(B, 1))
        Q = rng.uniform(-1.0, 1.0, size=(A, B, N, M))
        Q *= legal1[:, None, :, None] & legal2[None, :, None, :]

        init1 = np.where(legal1, rng.normal(size=(A, N)), -np.inf)
        init2 = np.where(legal2, rng.normal(size=(B, M)), -np.inf)

        p1_avg, p2_avg, _, _, _, _ = bayes_nash_rd(
            Q,
            w1,
            w2,
            legal1,
            legal2,
            init_logits1=init1,
            init_logits2=init2,
            iterations=3000,
            lr=1.0,
        )
        nc = _bayesian_nash_conv(Q, w1, w2, p1_avg, p2_avg, legal1, legal2)
        self.assertLess(nc, 2e-2)
        self.assertEqual(float(p1_avg[~legal1].max()), 0.0)
        self.assertEqual(float(p2_avg[~legal2].max()), 0.0)


if __name__ == "__main__":
    unittest.main()
