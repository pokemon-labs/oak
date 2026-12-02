"""Unit and smoke tests for Python CLI replacement (generate.py, vs.py, pybind additions)."""

from __future__ import annotations

import contextlib
import glob
import io
import os
import tempfile
import unittest

import numpy as np

import oak
import oak.search
import oak.train
from oak.scripts import generate as generate_cli
from oak.scripts import vs as vs_cli


class TestNewBindings(unittest.TestCase):
    def test_teams_and_battle_init_equivalence(self):
        """parse_battle matches oak.battle + update(0, 0) on order, result, and replay."""
        teams = oak.ou_sample_teams()
        self.assertEqual(len(teams), 16)
        for t in teams:
            self.assertEqual(len(t), 6)

        rb_team = oak.random_team(seed=12345)
        self.assertEqual(len(rb_team), 6)
        self.assertEqual(rb_team, oak.random_team(seed=12345))

        seed = 0xDEADBEEF12345678
        b_init = oak.battle(teams[0], teams[1], seed)
        d_init = oak.Durations()
        r_init = oak.update(b_init, d_init, 0, 0)

        p1_str = ";".join(
            f"{oak.species_id(s.species)} "
            + " ".join(oak.move_id(m) for m in s.moves if m != 0)
            for s in teams[0]
        )
        p2_str = ";".join(
            f"{oak.species_id(s.species)} "
            + " ".join(oak.move_id(m) for m in s.moves if m != 0)
            for s in teams[1]
        )
        b_parse, d_parse, r_parse = oak.parse_battle(f"{p1_str}|{p2_str}", seed)

        self.assertEqual(b_init.turn, b_parse.turn)
        self.assertEqual(b_init.rng, b_parse.rng)
        self.assertEqual(b_init.side(0).order, b_parse.side(0).order)
        self.assertEqual(b_init.side(1).order, b_parse.side(1).order)
        self.assertEqual(r_init, r_parse)
        self.assertEqual(d_init.bytes(), d_parse.bytes())

        # Only last_moves[0..1].index differs (1 after turn-0 update vs 0 in parse_battle).
        raw_init = bytearray(b_init.bytes())
        raw_parse = bytearray(b_parse.bytes())
        diffs = [i for i in range(len(raw_init)) if raw_init[i] != raw_parse[i]]
        self.assertEqual(diffs, [372, 374])

        # Replay compatibility with pyoaktrain.sample():
        c1, c2 = oak.choices(b_parse, r_parse)
        frames = oak.train.CompressedFrames(b_parse)
        frames.add_skipped_update(c1, c2, c1[0], c2[0])
        frames.set_result(oak.make_result(oak.RESULT_WIN))
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "0.battle.data")
            buf = oak.train.BattleFrameBuffer(4096)
            buf.write(frames)
            buf.flush(path)
            indexer = oak.train.SampleIndexer()
            indexer.get(path)
            sampled = oak.train.BattleFrames(2)
            # min_iterations=0 so the skipped turn (iterations=0) is sampleable.
            n = oak.train.sample(sampled, indexer, 1, 1000, 0)
            self.assertEqual(n, 2)

    def test_perfunctory_search_and_result_bindings(self):
        rm = oak.search.RegretMatching(0.05)
        self.assertIsInstance(rm, oak.search.Bandit)

        bandit = oak.search.parse_bandit("rm-0.05")
        mucb = oak.search.parse_matrix_ucb(bandit, "1.0-1-1")
        self.assertIsInstance(mucb, oak.search.MatrixUCB)

        heap_node = oak.search.parse_heap(bandit)
        self.assertIsInstance(heap_node, oak.search.Heap)
        heap_mucb = oak.search.parse_heap(mucb)
        self.assertIsInstance(heap_mucb, oak.search.Heap)

        opts = oak.search.parse_options("10-2-0.5")
        self.assertIsInstance(opts, oak.search.Options)
        opts_empty = oak.search.parse_options("")
        self.assertIsInstance(opts_empty, oak.search.Options)

        teams = oak.ou_sample_teams()
        b = oak.battle(teams[0], teams[1], 11)
        d = oak.Durations()
        oak.update(b, d, 0, 0)
        budget = oak.search.parse_budget("4")
        ev = oak.search.parse_eval("fp", False)
        out_rm = oak.search.run(
            b, d, budget, bandit, heap_node, ev, options=opts_empty, seed=5
        )
        self.assertEqual(out_rm.iterations, 4)
        heap_node.reset()
        out_mucb = oak.search.run(
            b, d, budget, mucb, heap_mucb, ev, options=opts_empty, seed=5
        )
        self.assertEqual(out_mucb.iterations, 4)
        heap_mucb.reset()

        res_win = oak.make_result(oak.RESULT_WIN)
        self.assertEqual(oak.result_type(res_win), oak.RESULT_WIN)
        res_lose = oak.make_result(oak.RESULT_LOSE)
        self.assertEqual(oak.result_type(res_lose), oak.RESULT_LOSE)
        res_tie = oak.make_result(oak.RESULT_TIE)
        self.assertEqual(oak.result_type(res_tie), oak.RESULT_TIE)

    def test_search_run_seed_determinism(self):
        teams = oak.ou_sample_teams()
        b = oak.battle(teams[0], teams[1], 99)
        d = oak.Durations()
        oak.update(b, d, 0, 0)
        budget = oak.search.parse_budget("16")
        bandit = oak.search.parse_bandit("ucb-1.0")
        ev = oak.search.parse_eval("fp", False)

        h1 = oak.search.parse_heap(bandit)
        out1 = oak.search.run(b, d, budget, bandit, h1, ev, seed=777)
        h1.reset()

        h2 = oak.search.parse_heap(bandit)
        out2 = oak.search.run(b, d, budget, bandit, h2, ev, seed=777)
        h2.reset()

        self.assertEqual(out1.iterations, out2.iterations)
        self.assertEqual(out1.empirical_value, out2.empirical_value)
        self.assertEqual(list(out1.p1.empirical), list(out2.p1.empirical))
        self.assertEqual(list(out1.p2.empirical), list(out2.p2.empirical))


class TestCompressedFramesRoundTrip(unittest.TestCase):
    def test_roundtrip_with_skipped_turns(self):
        """CompressedFrames + BattleFrameBuffer -> read_battle_data + sample/sample_encoded."""
        teams = oak.ou_sample_teams()
        battle = oak.battle(teams[0], teams[1], 1234)
        durations = oak.Durations()
        result = oak.update(battle, durations, 0, 0)

        budget = oak.search.parse_budget("4")
        bandit = oak.search.parse_bandit("ucb-1.0")
        ev = oak.search.parse_eval("fp", False)
        heap = oak.search.parse_heap(bandit)

        frames = oak.train.CompressedFrames(battle)
        self.assertEqual(len(frames), 0)

        # Turn 0: normal searched update
        c1, c2 = oak.choices(battle, result)
        out = oak.search.run(battle, durations, budget, bandit, heap, ev, seed=1)
        frames.add_update(out, c1[0], c2[0])
        heap.reset()
        result = oak.update(battle, durations, c1[0], c2[0])

        # Turn 1: simulate a 1-choice skipped turn (output=None)
        if oak.result_type(result) == oak.RESULT_NONE:
            c1, c2 = oak.choices(battle, result)
            frames.add_skipped_update(c1, c2, c1[0], c2[0], None)
            result = oak.update(battle, durations, c1[0], c2[0])

        # Turn 2: simulate partial output (p1 searched, p2 k==0 via simulated 1-choice)
        if oak.result_type(result) == oak.RESULT_NONE:
            c1, c2 = oak.choices(battle, result)
            out2 = oak.search.run(battle, durations, budget, bandit, heap, ev, seed=2)
            frames.add_skipped_update(c1, c2, c1[0], c2[0], out2)
            heap.reset()

        frames.set_result(oak.make_result(oak.RESULT_WIN))
        self.assertEqual(frames.result, oak.make_result(oak.RESULT_WIN))
        self.assertGreaterEqual(len(frames), 2)
        self.assertGreater(frames.n_bytes(), 384)

        buf = oak.train.BattleFrameBuffer(
            16
        )  # intentionally tiny to exercise auto-resize
        buf.write(frames)
        self.assertEqual(buf.size, frames.n_bytes())

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "0.battle.data")
            buf.flush(path)
            self.assertEqual(buf.size, 0)
            # Second flush on empty buffer must be a no-op.
            empty_path = os.path.join(tmpdir, "should_not_exist.battle.data")
            buf.flush(empty_path)
            self.assertFalse(os.path.exists(empty_path))

            records = oak.train.read_battle_data(path)
            self.assertEqual(len(records), 1)
            raw_bytes, frame_count = records[0]
            self.assertEqual(frame_count, len(frames))

            bf = oak.train.BattleFrames.from_bytes(raw_bytes, frame_count)
            self.assertEqual(bf.size, frame_count)
            # Check skipped frame (index 1) has uniform empirical/nash over legal choices.
            k1_p1 = int(bf.k[1, 0, 0])
            k1_p2 = int(bf.k[1, 1, 0])
            self.assertGreaterEqual(k1_p1, 1)
            self.assertGreaterEqual(k1_p2, 1)
            np.testing.assert_allclose(
                bf.empirical_policies[1, 0, :k1_p1], 1.0 / k1_p1, atol=1e-4
            )
            np.testing.assert_allclose(
                bf.nash_policies[1, 1, :k1_p2], 1.0 / k1_p2, atol=1e-4
            )

            indexer = oak.train.SampleIndexer()
            indexer.get(path)
            sampled = oak.train.BattleFrames(8)
            self.assertEqual(oak.train.sample(sampled, indexer, 1, 1000, 1), 8)
            enc = oak.train.EncodedBattleFrames(8)
            self.assertEqual(oak.train.sample_encoded(enc, indexer, 1, 1000, 1), 8)


class TestPythonCLISmoke(unittest.TestCase):
    def test_generate_determinism_and_data(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d1 = os.path.join(tmpdir, "g1")
            d2 = os.path.join(tmpdir, "g2")
            common = [
                "--max-battles",
                "2",
                "--threads",
                "1",
                "--budget",
                "2",
                "--bandit",
                "ucb-1.0",
                "--eval",
                "fp",
                "--policy-mode",
                "e",
                "--seed",
                "42",
                "--print-interval",
                "60",
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                rc1 = generate_cli.main([*common, "--dir", d1])
                rc2 = generate_cli.main([*common, "--dir", d2])
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)

            f1 = sorted(glob.glob(os.path.join(d1, "*.battle.data")))
            f2 = sorted(glob.glob(os.path.join(d2, "*.battle.data")))
            self.assertTrue(f1)
            self.assertEqual(len(f1), len(f2))
            for a, b in zip(f1, f2):
                with open(a, "rb") as fa, open(b, "rb") as fb:
                    self.assertEqual(fa.read(), fb.read())

            records = oak.train.read_battle_data(f1[0])
            self.assertEqual(len(records), 2)
            indexer = oak.train.SampleIndexer()
            indexer.get(f1[0])
            enc = oak.train.EncodedBattleFrames(4)
            self.assertEqual(oak.train.sample_encoded(enc, indexer, 1, 1000, 1), 4)

    def test_vs_determinism_and_save_dirs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d1 = os.path.join(tmpdir, "v1")
            d2 = os.path.join(tmpdir, "v2")
            common = [
                "--max-games",
                "1",
                "--threads",
                "1",
                "--budget",
                "2",
                "--bandit",
                "ucb-1.0",
                "--eval",
                "fp",
                "--policy-mode",
                "e",
                "--seed",
                "123",
                "--print-interval",
                "60",
            ]
            out1 = io.StringIO()
            out2 = io.StringIO()
            with contextlib.redirect_stdout(out1):
                rc1 = vs_cli.main([*common, "--dir", d1])
            with contextlib.redirect_stdout(out2):
                rc2 = vs_cli.main([*common, "--dir", d2])
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            self.assertIn("over 2 games.", out1.getvalue())
            self.assertEqual(
                out1.getvalue().replace(d1, "<DIR>"),
                out2.getvalue().replace(d2, "<DIR>"),
            )

            for sub in ("p1", "p2"):
                f1 = sorted(glob.glob(os.path.join(d1, sub, "*.battle.data")))
                f2 = sorted(glob.glob(os.path.join(d2, sub, "*.battle.data")))
                self.assertEqual(len(f1), 1)
                self.assertEqual(len(f2), 1)
                with open(f1[0], "rb") as a, open(f2[0], "rb") as b:
                    self.assertEqual(a.read(), b.read())
                self.assertEqual(len(oak.train.read_battle_data(f1[0])), 2)

    def test_vs_sprt_smoke_and_randbats(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = vs_cli.sprt_main(
                [
                    "--max-games",
                    "2",
                    "--threads",
                    "1",
                    "--budget",
                    "2",
                    "--bandit",
                    "ucb-1.0",
                    "--eval",
                    "fp",
                    "--policy-mode",
                    "e",
                    "--teams",
                    "randbats",
                    "--reuse",
                    "--seed",
                    "99",
                    "--print-interval",
                    "60",
                ]
            )
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("sprt: LLR", text)
        self.assertIn("sprt: penta [0 1/4 1/2 3/4 1]:", text)
        self.assertIn("SPRT: inconclusive (max-games reached)", text)

    def test_sprt_stopping_and_teams_file(self):
        # Verify SPRT early-stopping decision (H1 / H0) and custom --teams file.
        stats_h1 = vs_cli.MatchStats(
            sprt=True,
            use_pairs=True,
            s0=vs_cli.elo_to_score(0.0),
            s1=vs_cli.elo_to_score(100.0),
            lower=-2.94,
            upper=2.94,
            min_samples=4,
        )
        term = vs_cli.threading.Event()
        susp = vs_cli.threading.Event()
        for _ in range(15):
            stats_h1.record_match(2, 2, False, term, susp)
        self.assertEqual(stats_h1.verdict, "H1")
        self.assertTrue(term.is_set())

        with tempfile.TemporaryDirectory() as tmpdir:
            teams_file = os.path.join(tmpdir, "teams.txt")
            with open(teams_file, "w") as f:
                f.write("Tauros BodySlam HyperBeam Blizzard Earthquake\n")
                f.write("Snorlax BodySlam Reflect HyperBeam Rest\n")
            gdir = os.path.join(tmpdir, "g")
            with contextlib.redirect_stdout(io.StringIO()):
                rc = generate_cli.main(
                    [
                        "--dir",
                        gdir,
                        "--teams",
                        teams_file,
                        "--max-battles",
                        "1",
                        "--threads",
                        "1",
                        "--budget",
                        "2",
                        "--bandit",
                        "ucb-1.0",
                        "--eval",
                        "fp",
                        "--policy-mode",
                        "e",
                        "--forfeit-value",
                        "2.0",
                        "--forfeit-n",
                        "2",
                        "--seed",
                        "7",
                        "--print-interval",
                        "60",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(os.path.join(gdir, "0.battle.data")))


if __name__ == "__main__":
    unittest.main()
