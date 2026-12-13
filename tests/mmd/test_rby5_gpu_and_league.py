"""Tests for rby5 compiled GPU evaluator, batched NumPy MMD/RD solvers,
exact budget parity, paired mixture-SPRT, and the tiered evolutionary league."""

from __future__ import annotations

import math
import os

import numpy as np
import torch

from oak import env as oak_env
from oak.eval.rby5_league import (
    TieredLeague,
    build_parser,
    mixture_sprt_llr,
    mutate_spec,
    paired_scores,
    rate_tiered,
    run_league,
    seed_tier_specs,
)
from oak.nn import rby5 as rby5net
from oak.search.mmd.rby5 import Rby5Search
from oak.search.mmd.solver import SearchConfig, cell_means, mmd
from oak.search.rby5_gpu import (
    Rby5Evaluator,
    SearchBatchState,
    SearchSpec,
    bayes_nash_rd_batch,
    budget_for_tier,
    cell_means_batch,
    round_budgets,
    run_pooled_gpu_tick,
    solve_mmd_roots,
    solve_rd_matrix_roots,
)
from oak.search.rd_rby5 import Rby5RdSearch, RdConfig, bayes_nash_rd

TEAMS = "src/oak/arena/oak1500.txt"


def test_round_budgets_exact():
    for budget in (1, 7, 16, 100, 127, 512, 1000):
        for rounds in (1, 2, 3, 4, 7, 12, 16):
            rb = round_budgets(budget, rounds)
            assert len(rb) == rounds
            assert sum(rb) == max(budget, rounds)
            assert max(rb) - min(rb) <= 1


def test_cell_means_batch_matches_scalar():
    rng = np.random.default_rng(0)
    G, A, B, N, M = 6, 3, 3, 9, 9
    legal = rng.random((G, A, B, N, M)) > 0.3
    count = np.where(legal, rng.integers(0, 5, size=(G, A, B, N, M)), 0).astype(
        np.float64
    )
    total = np.where(count > 0, rng.uniform(-1, 1, size=(G, A, B, N, M)) * count, 0.0)

    Q_batch = cell_means_batch(total, count, legal, shrink=1.0)
    for g in range(G):
        Q_ref = cell_means(total[g], count[g], legal[g], shrink=1.0)
        np.testing.assert_allclose(Q_batch[g], Q_ref, atol=1e-12, rtol=1e-12)


def test_bayes_nash_rd_batch_matches_scalar():
    rng = np.random.default_rng(1)
    G, A, B, N, M = 5, 3, 3, 9, 9
    g1 = rng.random((G, A, N)) > 0.35
    g2 = rng.random((G, B, M)) > 0.35
    g1[..., 0] = True
    g2[..., 0] = True
    Q = rng.uniform(-1.0, 1.0, size=(G, A, B, N, M))
    init1 = rng.normal(0.0, 0.5, size=(G, A, N))
    init2 = rng.normal(0.0, 0.5, size=(G, B, M))
    w1 = np.full(A, 1.0 / A)
    w2 = np.full(B, 1.0 / B)

    p1a, p2a, p1l, p2l, q1a, q2a = bayes_nash_rd_batch(
        Q,
        w1,
        w2,
        g1,
        g2,
        init_logits1=init1,
        init_logits2=init2,
        iterations=80,
        lr=0.8,
        lr_decay=0.99,
    )
    for g in range(G):
        r1a, r2a, r1l, r2l, rq1a, rq2a = bayes_nash_rd(
            Q[g],
            w1,
            w2,
            g1[g],
            g2[g],
            init_logits1=init1[g],
            init_logits2=init2[g],
            iterations=80,
            lr=0.8,
            lr_decay=0.99,
        )
        np.testing.assert_allclose(p1a[g], r1a, atol=1e-12)
        np.testing.assert_allclose(p2a[g], r2a, atol=1e-12)
        np.testing.assert_allclose(p1l[g], r1l, atol=1e-12)
        np.testing.assert_allclose(p2l[g], r2l, atol=1e-12)
        np.testing.assert_allclose(q1a[g], rq1a, atol=1e-12)
        np.testing.assert_allclose(q2a[g], rq2a, atol=1e-12)


def test_solve_mmd_roots_batch_matches_single():
    rng = np.random.default_rng(2)
    for mode in ("per_type", "per_pair"):
        roots_b = []
        roots_s = []
        for _ in range(4):
            A, B = 3, 3
            g1 = rng.random((A, 9)) > 0.4
            g2 = rng.random((B, 9)) > 0.4
            g1[:, 0] = True
            g2[:, 0] = True
            m1 = np.where(g1, rng.normal(0, 0.3, (A, 9)), -1e9)
            m2 = np.where(g2, rng.normal(0, 0.3, (B, 9)), -1e9)
            count = rng.integers(0, 4, (A, B, 9, 9)).astype(np.float64)
            total = rng.uniform(-1, 1, (A, B, 9, 9)) * count
            d = dict(
                A=A,
                B=B,
                m1=m1,
                m2=m2,
                g1=g1,
                g2=g2,
                total=total,
                count=count,
                l1=None,
                l2=None,
            )
            roots_b.append(
                {
                    k: (v.copy() if isinstance(v, np.ndarray) else v)
                    for k, v in d.items()
                }
            )
            roots_s.append(
                {
                    k: (v.copy() if isinstance(v, np.ndarray) else v)
                    for k, v in d.items()
                }
            )

        solve_mmd_roots(
            roots_b,
            0.022,
            0.022,
            joint_mode=mode,
            shrink=1.0,
            mmd_iters=400,
            mmd_tol=1e-6,
        )
        for rs in roots_s:
            solve_mmd_roots(
                [rs],
                0.022,
                0.022,
                joint_mode=mode,
                shrink=1.0,
                mmd_iters=400,
                mmd_tol=1e-6,
            )

        for rb, rs in zip(roots_b, roots_s):
            np.testing.assert_allclose(rb["q1"], rs["q1"], atol=1e-5)
            np.testing.assert_allclose(np.exp(rb["l1"]), np.exp(rs["l1"]), atol=1e-5)


def test_mixture_sprt_retires_dud_fast_and_keeps_equal():
    thresh = math.log(0.05 / 0.95)
    elo_map = {"leader": 100.0, "dud": -150.0, "equal": 100.0}

    # 6 pairs of 0-2 losses (0-12 games) against leader => retire immediately
    dud_pairs = [("dud", "leader", 0.0)] * 6
    llr_dud, n_dud = mixture_sprt_llr("dud", 100.0, elo_map, dud_pairs)
    assert n_dud == 6
    assert llr_dud <= thresh, f"expected dud to cross SPRT thresh, got {llr_dud}"

    # 20 pairs of 1-1 splits (0.5) against leader => never retire
    eq_pairs = [("equal", "leader", 0.5)] * 20
    llr_eq, n_eq = mixture_sprt_llr("equal", 100.0, elo_map, eq_pairs)
    assert n_eq == 20
    assert llr_eq > 0.0, f"expected equal player LLR > 0, got {llr_eq}"


def test_seed_and_mutate_respect_tier_budget():
    rng = np.random.default_rng(7)
    methods = ["mmd_team", "mmd_pair", "rd_mat", "rd_samp"]
    for tier in (2000, 4000, 8000):
        seeds = seed_tier_specs(tier, methods, pop=6)
        assert len(seeds) == 6
        seen = {s.short_name() for s in seeds}
        for s in seeds:
            assert s.tier == tier
            assert s.budget >= s.rounds
            nom = s.nominal_infs()
            assert 0.7 * tier <= nom <= 1.4 * tier, (tier, s, nom)
        for _ in range(15):
            p = seeds[int(rng.integers(len(seeds)))]
            child = mutate_spec(p, methods, seen, rng)
            assert child is not None
            assert child.tier == tier
            assert child.short_name() not in seen
            assert child.budget // child.rounds >= 4
            seen.add(child.short_name())


def test_heterogeneous_pooled_search_and_league_smoke(tmp_path):
    """End-to-end CPU smoke test: heterogeneous methods/depths/rounds pooled
    together on one evaluator, paired games, rating, evolution, and resume."""
    net = rby5net.make_net("rby5_tiny", q_head=False).eval()
    ckpt_path = str(tmp_path / "tiny.pt")
    torch.save(
        {
            "config": {"size": "rby5_tiny", "expected_sarsa": False},
            "ema": net.state_dict(),
        },
        ckpt_path,
    )

    # 1. Verify upgraded Rby5Search & Rby5RdSearch with Rby5SelfPlay
    ev = Rby5Evaluator(net, "cpu", amp=False, act_rows=128, compile=False)
    env = oak_env.Rby5SelfPlay(
        2, seed=11, teams=[TEAMS], max_turns=50, shards=2, threads=1
    )
    obs = env.reset()
    s_mmd = Rby5Search(
        net,
        [TEAMS],
        "cpu",
        SearchConfig(
            joint=True, types_a=2, types_b=2, depth=2, joint_budget=16, rounds=2
        ),
        shards=4,
        threads=1,
        amp=False,
        compile=False,
        evaluator=ev,
    )
    picks_m, _, _ = s_mmd.run_rby5_selfplay(env, obs)
    assert len(picks_m) == len(obs["player"])
    assert all(obs["legal"][i, picks_m[i]] for i in range(len(picks_m)))

    s_rd = Rby5RdSearch(
        net,
        [TEAMS],
        "cpu",
        RdConfig(
            mode="matrix",
            types_a=2,
            types_b=2,
            depth=2,
            budget=16,
            rounds=2,
            rd_iters=20,
        ),
        shards=4,
        threads=1,
        amp=False,
        compile=False,
        evaluator=ev,
    )
    picks_r, _, _ = s_rd.run_rby5_selfplay(env, obs)
    assert len(picks_r) == len(obs["player"])
    assert all(obs["legal"][i, picks_r[i]] for i in range(len(picks_r)))

    # 2. Run rby5_league end-to-end across 2 tiny tiers + plain anchor
    league_dir = str(tmp_path / "league")
    ap = build_parser()
    args = ap.parse_args(
        [
            ckpt_path,
            league_dir,
            "--teams",
            TEAMS,
            "--tiers",
            "80,160",
            "--pop_per_tier",
            "3,2",
            "--methods",
            "mmd_team,rd_mat,rd_samp",
            "--pods",
            "2",
            "--pod_battles",
            "2",
            "--games_per_slot",
            "1",
            "--max_turns",
            "40",
            "--act_rows",
            "128",
            "--no_compile",
            "--no_amp",
            "--device",
            "cpu",
            "--threads",
            "1",
            "--torch_threads",
            "1",
            "--max_games",
            "8",
            "--report_every",
            "999",
        ]
    )
    run_league(args)

    assert os.path.exists(os.path.join(league_dir, "configs.json"))
    assert os.path.exists(os.path.join(league_dir, "games.jsonl"))
    assert os.path.exists(os.path.join(league_dir, "standings.txt"))
    assert os.path.exists(os.path.join(league_dir, "pool_teams.txt"))
    assert os.path.exists(os.path.join(league_dir, "game_teams.txt"))

    lg = TieredLeague(
        league_dir,
        tiers=[80, 160],
        pop_per_tier=[3, 2],
        methods=["mmd_team", "rd_mat", "rd_samp"],
    )
    assert len(lg.games) >= 8
    pairs = paired_scores(lg.games)
    assert len(pairs) >= 4  # every finished pod produces exact matched pairs
