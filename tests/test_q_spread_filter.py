"""Unit and smoke tests for pre-transition Q-spread advantage filtering."""

import json
import math
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
)

from oak.nn import rby5 as rby5net  # noqa: E402
from oak.rl.rby5_fast import (  # noqa: E402
    FlatBuffer,
    Rby5Actor,
    Rby5AsyncActor,
    Rby5Data,
)
from oak.rl.train_rby5 import Config, Learner, main as train_main  # noqa: E402


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def test_rollout_q_stats():
    # Row 0: 60% on 0.55 winrate, 40% on 0.42 winrate -> q_exp=0.498,
    # q_spread = 2 * (0.6*|0.55-0.498| + 0.4*|0.42-0.498|) = 0.1248.
    # Illegal slots have extreme logits to ensure p=0 masks them cleanly.
    # Row 1: uniform Q across legal moves -> q_spread == 0.
    # Row 2: one-hot policy -> q_spread == 0.
    p = torch.zeros((3, rby5net.ACTIONS), dtype=torch.float32)
    p[0, 0], p[0, 1] = 0.6, 0.4
    p[1, 0], p[1, 1], p[1, 4] = 0.2, 0.5, 0.3
    p[2, 2] = 1.0

    q_all = torch.zeros((3, rby5net.ACTIONS), dtype=torch.float32)
    q_all[0, 0] = _logit(0.55)
    q_all[0, 1] = _logit(0.42)
    q_all[0, 2:] = torch.tensor([1e4, -1e4, 1e4, -1e4, 50.0, -50.0, 0.0])
    q_all[1, :] = _logit(0.7)
    q_all[2, 0], q_all[2, 2] = _logit(0.9), _logit(0.3)

    pick = torch.tensor([0, 4, 2], dtype=torch.long)
    q_exp, q_pick, q_spread = rby5net.rollout_q_stats(p, q_all, pick)

    assert torch.isfinite(q_spread).all()
    assert abs(float(q_exp[0]) - 0.498) < 1e-5
    assert abs(float(q_pick[0]) - 0.55) < 1e-5
    assert abs(float(q_spread[0]) - 0.1248) < 1e-5
    assert abs(float(q_spread[1])) < 1e-6
    assert abs(float(q_spread[2])) < 1e-6


def _make_obs(D: int, rng: np.random.Generator, battle_ids=None, game_ids=None):
    legal = np.zeros((D, rby5net.ACTIONS), dtype=bool)
    for i in range(D):
        legal[i, [0, 1, 4]] = True
    return {
        "u8": np.zeros((D, rby5net.U8_FIELDS), dtype=np.uint8),
        "i16": np.zeros((D, rby5net.I16_FIELDS), dtype=np.int16),
        "legal": legal,
        "battle": (
            np.arange(D, dtype=np.uint32)
            if battle_ids is None
            else np.asarray(battle_ids, dtype=np.uint32)
        ),
        "game": (
            np.zeros(D, dtype=np.uint32)
            if game_ids is None
            else np.asarray(game_ids, dtype=np.uint32)
        ),
        "player": (np.arange(D) % 2).astype(np.uint8),
        "end_battle": np.zeros(0, dtype=np.uint32),
        "end_game": np.zeros(0, dtype=np.uint32),
        "end_result": np.zeros(0, dtype=np.int8),
        "end_capped": np.zeros(0, dtype=np.uint8),
    }


def test_actor_and_buffer_q_spread():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = rby5net.make_net("rby5_tiny", q_head=True).eval()

    eager = Rby5Actor(net, "cpu", amp=False, q=True)
    async_actor = Rby5AsyncActor(net, "cpu", amp=False, capacity=16, q=True)

    # Empty batch (D == 0)
    empty_obs = _make_obs(0, rng)
    for actor in (eager, async_actor):
        picks, logp, val, qx = actor.act(empty_obs)
        assert len(picks) == 0 and qx is not None
        assert qx["q_spread"].shape == (0,) and qx["q_spread"].dtype == np.float32

    # Non-empty batch: eager and async should produce identical q_spread
    obs = _make_obs(6, rng)
    obs["i16"][:, 0] = np.arange(6, dtype=np.int16) * 10
    _, _, _, qx_e = eager.act(obs)
    _, _, _, qx_a = async_actor.act(obs)
    assert qx_e["q_spread"].shape == (6,)
    assert np.all(np.isfinite(qx_e["q_spread"]))
    assert np.all(qx_e["q_spread"] >= 0.0) and np.all(qx_e["q_spread"] <= 1.0 + 1e-6)
    assert np.allclose(qx_e["q_spread"], qx_a["q_spread"], atol=1e-5)

    # FlatBuffer alignment with both gather=False and gather=True
    for gather in (False, True):
        buf = FlatBuffer(at_cap="draw", gather=gather)
        # Step 1: 4 decisions across battles 0 (finishes) and 1 (stays open)
        o1 = _make_obs(4, rng, battle_ids=[0, 0, 1, 1], game_ids=[0, 0, 0, 0])
        q1 = {
            "q_exp": np.array([0.1, 0.2, 0.3, 0.4], np.float32),
            "q_pick": np.array([0.15, 0.25, 0.35, 0.45], np.float32),
            "q_spread": np.array([0.01, 0.02, 0.03, 0.04], np.float32),
        }
        buf.add(
            o1,
            np.zeros(4, np.uint8),
            np.zeros((4, rby5net.ACTIONS), np.float32),
            np.zeros((4, 3), np.float32),
            q1,
        )
        # Step 2: 2 more decisions for battle 0, then battle 0 ends
        o2 = _make_obs(2, rng, battle_ids=[0, 0], game_ids=[0, 0])
        q2 = {
            "q_exp": np.array([0.5, 0.6], np.float32),
            "q_pick": np.array([0.55, 0.65], np.float32),
            "q_spread": np.array([0.05, 0.06], np.float32),
        }
        buf.add(
            o2,
            np.zeros(2, np.uint8),
            np.zeros((2, rby5net.ACTIONS), np.float32),
            np.zeros((2, 3), np.float32),
            q2,
        )
        buf.end(
            {
                "end_battle": np.array([0], np.uint32),
                "end_game": np.array([0], np.uint32),
                "end_result": np.array([1], np.int8),
                "end_capped": np.array([0], np.uint8),
            }
        )
        data = buf.take()
        assert data.q_spread is not None
        assert len(data.q_spread) == 4
        # Every kept row's q_spread == 0.1 * q_exp by construction
        assert np.allclose(data.q_spread, 0.1 * data.q_exp, atol=1e-6)
        # Unfinished battle 1 remains in buffer with q_spread intact
        buf.end(
            {
                "end_battle": np.array([1], np.uint32),
                "end_game": np.array([0], np.uint32),
                "end_result": np.array([-1], np.int8),
                "end_capped": np.array([0], np.uint8),
            }
        )
        data2 = buf.take()
        assert data2.q_spread is not None and len(data2.q_spread) == 2
        assert np.allclose(data2.q_spread, 0.1 * data2.q_exp, atol=1e-6)


def test_config_validation():
    base = dict(size="rby5_tiny", device="cpu", amp=False)

    def _expect_err(**kw):
        try:
            Learner(Config(**{**base, **kw}))
        except ValueError:
            return
        raise AssertionError(f"Expected ValueError for {kw}")

    _expect_err(adv_filt_mode="bogus")
    _expect_err(adv_filt_mode="q_spread", expected_sarsa=False)
    _expect_err(adv_filt_mode="q_spread", adv_filt_rate=0.5, adv_filt_floor=-0.01)
    _expect_err(adv_filt_mode="q_spread", adv_filt_rate=0.5, adv_filt_floor=0.51)
    _expect_err(adv_filt_mode="q_spread", adv_filt_rate=0.95, adv_filt_floor=0.1)
    _expect_err(adv_filt_mode="q_spread", adv_filt_warmup=-1)


def _synthetic_data(N: int, q_spread: np.ndarray) -> Rby5Data:
    legal = np.zeros((N, rby5net.ACTIONS), dtype=bool)
    legal[:, :2] = True
    safe_logp = np.zeros((N, rby5net.ACTIONS), dtype=np.float32)
    safe_logp[:, :2] = math.log(0.5)
    return Rby5Data(
        u8=np.zeros((N, rby5net.U8_FIELDS), dtype=np.uint8),
        i16=np.zeros((N, rby5net.I16_FIELDS), dtype=np.int16),
        legal=legal,
        pick=np.zeros(N, dtype=np.uint8),
        safe_logp=safe_logp,
        value=np.zeros((N, 3), dtype=np.float32),
        start=np.array([0], dtype=np.int64),
        length=np.array([N], dtype=np.int64),
        reward=np.array([1], dtype=np.int64),
        player=np.array([0], dtype=np.int64),
        truncated=np.array([False], dtype=bool),
        q_exp=np.full(N, 0.5, dtype=np.float32),
        q_pick=np.full(N, 0.5, dtype=np.float32),
        q_spread=q_spread.astype(np.float32),
    )


def _train_and_capture_ids(learner: Learner, data: Rby5Data, rng):
    seen = []
    orig_loss = learner.loss

    def wrapped_loss(dd, idx, temperature):
        seen.append(idx.cpu().numpy().copy())
        return orig_loss(dd, idx, temperature)

    learner.loss = wrapped_loss
    learner.loss_fn = wrapped_loss
    try:
        stats = learner.train(data, rng)
    finally:
        learner.loss = orig_loss
        learner.loss_fn = orig_loss
    ids = np.concatenate(seen) if seen else np.zeros(0, np.int64)
    return stats, ids


def test_q_spread_selection_logic():
    torch.manual_seed(0)
    rng = np.random.default_rng(42)
    N = 100
    spread = np.linspace(0.0, 0.99, N, dtype=np.float32)
    data = _synthetic_data(N, spread)

    # r_keep = 0.5 (n_keep = 50), floor = 0.1 -> n_top = 40, n_rand = 10
    cfg = Config(
        size="rby5_tiny",
        device="cpu",
        amp=False,
        minibatch=32,
        adv_filt_mode="q_spread",
        adv_filt_rate=0.5,
        adv_filt_floor=0.1,
        adv_filt_warmup=1,
    )
    learner = Learner(cfg)

    # Iter 0: warmup -> uniform random keep of 50, threshold == 0.0
    st0, ids0 = _train_and_capture_ids(learner, data, rng)
    assert st0["kept"] == 50 and len(ids0) == 50
    assert len(set(ids0.tolist())) == 50
    assert st0["adv_threshold"] == 0.0
    assert abs(st0["q_spread_mean"] - float(spread.mean())) < 1e-5
    assert abs(st0["q_spread_std"] - float(spread.std())) < 1e-5
    # Very unlikely that uniform random of 50 from 100 contains all top 40
    top40 = set(range(N - 40, N))
    assert not top40.issubset(set(ids0.tolist()))

    # Iter 1: steady state -> all top 40 kept + 10 random from bottom 60
    st1, ids1 = _train_and_capture_ids(learner, data, rng)
    assert st1["kept"] == 50 and len(ids1) == 50
    id_set = set(ids1.tolist())
    assert len(id_set) == 50
    assert top40.issubset(id_set)
    rest_picked = id_set - top40
    assert len(rest_picked) == 10
    assert rest_picked.issubset(set(range(0, N - 40)))
    assert abs(st1["adv_threshold"] - float(spread[N - 40])) < 1e-6

    # Boundary: floor == 0.0 -> exact top 50
    cfg0 = Config(
        size="rby5_tiny",
        device="cpu",
        amp=False,
        minibatch=64,
        adv_filt_mode="q_spread",
        adv_filt_rate=0.5,
        adv_filt_floor=0.0,
        adv_filt_warmup=0,
    )
    st_f0, ids_f0 = _train_and_capture_ids(Learner(cfg0), data, rng)
    assert set(ids_f0.tolist()) == set(range(50, 100))
    assert abs(st_f0["adv_threshold"] - float(spread[50])) < 1e-6

    # Boundary: floor == r_keep -> pure uniform random, threshold == 0.0
    cfg_all_rand = Config(
        size="rby5_tiny",
        device="cpu",
        amp=False,
        minibatch=64,
        adv_filt_mode="q_spread",
        adv_filt_rate=0.5,
        adv_filt_floor=0.5,
        adv_filt_warmup=0,
    )
    st_ar, ids_ar = _train_and_capture_ids(Learner(cfg_all_rand), data, rng)
    assert st_ar["kept"] == 50 and len(set(ids_ar.tolist())) == 50
    assert st_ar["adv_threshold"] == 0.0

    # Boundary: N == 1 and all-tied spreads
    st_one, ids_one = _train_and_capture_ids(
        Learner(cfg0), _synthetic_data(1, np.array([0.25], np.float32)), rng
    )
    assert ids_one.tolist() == [0] and st_one["kept"] == 1

    tied = _synthetic_data(N, np.full(N, 0.2, np.float32))
    st_tied, ids_tied = _train_and_capture_ids(Learner(cfg0), tied, rng)
    assert st_tied["kept"] == 50 and len(set(ids_tied.tolist())) == 50
    assert abs(st_tied["adv_threshold"] - 0.2) < 1e-6


def test_e2e_rby5_tiny_q_spread():
    for actor_mode in ("eager", "async"):
        with tempfile.TemporaryDirectory() as d:
            train_main(
                [
                    "--run",
                    d,
                    "--size",
                    "rby5_tiny",
                    "--device",
                    "cpu",
                    "--amp",
                    "false",
                    "--actor",
                    actor_mode,
                    "--take_gather",
                    "true" if actor_mode == "async" else "false",
                    "--battles",
                    "4",
                    "--shards",
                    "1",
                    "--threads",
                    "1",
                    "--games_per_iter",
                    "4",
                    "--minibatch",
                    "64",
                    "--iters",
                    "2",
                    "--adv_filt_mode",
                    "q_spread",
                    "--adv_filt_rate",
                    "0.5",
                    "--adv_filt_floor",
                    "0.1",
                    "--adv_filt_warmup",
                    "1",
                    "--eval_every",
                    "0",
                    "--save_every",
                    "0",
                    "--gpu_log",
                    "0",
                    "--seed",
                    "7",
                ]
            )
            with open(os.path.join(d, "log.jsonl")) as f:
                rows = [json.loads(line) for line in f if line.strip()]
            assert len(rows) == 2
            assert rows[0]["adv_threshold"] == 0.0
            assert "q_spread_mean" in rows[0] and "q_spread_std" in rows[0]
            assert rows[1]["adv_threshold"] >= 0.0
            assert rows[1]["kept"] == max(1, int(round(rows[1]["decisions"] * 0.5)))


if __name__ == "__main__":
    for fn in (
        test_rollout_q_stats,
        test_actor_and_buffer_q_spread,
        test_config_validation,
        test_q_spread_selection_logic,
        test_e2e_rby5_tiny_q_spread,
    ):
        fn()
        print(f"PASS {fn.__name__}")
