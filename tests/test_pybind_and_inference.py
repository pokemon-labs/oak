"""Tests for pybind11 bindings (Group E) and C++ vs PyTorch inference parity."""

import gc
import glob
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

import oak
import oak.search
import oak.torch
import oak.train


def _generate_sample_games(
    workdir: str, max_battles: int = 3
) -> list[tuple[bytes, int]]:
    out_dir = os.path.join(workdir, "gen")
    cmd = [
        sys.executable,
        "-m",
        "oak.scripts.generate",
        "--dir",
        out_dir,
        "--max-battles",
        str(max_battles),
        "--threads",
        "1",
        "--budget",
        "1",
        "--bandit",
        "ucb-1.0",
        "--eval",
        "fp",
        "--policy-mode",
        "e",
        "--seed",
        "42",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"oak.scripts.generate failed (rc={proc.returncode}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    data_files = sorted(
        glob.glob(os.path.join(workdir, "**", "*.battle.data"), recursive=True)
    )
    assert data_files, f"No .battle.data files generated in {workdir}"
    buffers = []
    for path in data_files:
        buffers.extend(oak.train.read_battle_data(path))
    return buffers


class TestPybindBindings(unittest.TestCase):
    def test_proxy_keep_alive(self):
        """#62: Proxy objects must keep their owning parent alive."""
        b = oak.Battle()
        b.side(0).order = [1, 2, 3, 4, 5, 6]
        b.side(0).pokemon(0).hp = 123
        b.side(0).pokemon(0).stats().hp = 234
        b.side(0).active.volatiles().bide = True

        # Drop all references to Battle, keeping only deep proxies.
        stats = b.side(0).pokemon(0).stats()
        volatiles = b.side(0).active.volatiles()
        last_move = b.last_move(0)
        last_move.index = 3

        d = oak.Durations()
        dur0 = d.get(0)
        dur0.confusion = 3

        a = oak.Actions()
        act0 = a.get(0)
        act0.damage = 236

        del b, d, a
        gc.collect()

        self.assertEqual(stats.hp, 234)
        self.assertTrue(volatiles.bide)
        self.assertEqual(last_move.index, 3)
        self.assertEqual(dur0.confusion, 3)
        self.assertEqual(act0.damage, 236)

    def test_removed_network_view_methods(self):
        """#67: Unused zero-copy view methods should be removed."""
        net = oak.search.Network()
        self.assertFalse(hasattr(net, "named_parameters"))
        self.assertFalse(hasattr(net, "weights"))
        self.assertFalse(hasattr(net, "biases"))

    def test_pokemon_set_level_comparison(self):
        """#72: PokemonSet.__lt__ must check level."""
        a = oak.Set()
        a.species = 1
        a.level = 50
        a.moves = [1, 0, 0, 0]

        b = oak.Set()
        b.species = 1
        b.level = 100
        b.moves = [1, 2, 0, 0]

        self.assertFalse(a < b)
        a.level = 100
        self.assertTrue(a < b)

    def test_complete_move_set_overflow_throws(self):
        """#73: complete_move_set must throw instead of writing OOB."""
        b = oak.Battle()
        p = b.side(0).pokemon(0)
        for i, mid in enumerate((1, 2, 3, 4)):
            p.move(i).id = mid

        s = oak.Set()
        s.species = 1
        s.level = 100
        s.moves = [1, 2, 3, 5]

        with self.assertRaises(RuntimeError):
            oak.complete_pokemon_moves(p, s)

    def test_side_proxy_and_cache_bounds(self):
        """#74: SideProxy.slot/stored and SideCache.precompute validate indices."""
        b = oak.Battle()  # order is all zeros
        with self.assertRaises(IndexError):
            b.side(0).slot(1)
        with self.assertRaises(IndexError):
            b.side(0).stored()

        b.side(0).order = [1, 0, 0, 0, 0, 0]
        self.assertIsNotNone(b.side(0).slot(1))
        self.assertIsNotNone(b.side(0).stored())

        cache = oak.search.SideCache()
        net = oak.search.Network()
        with self.assertRaises(IndexError):
            cache.precompute(net, b.side(0), -1)
        with self.assertRaises(IndexError):
            cache.precompute(net, b.side(0), 6)

    def test_output_buffer_moves_out_dim(self):
        """#71: OutputBuffer binds moves_out_dim and side_out_dim."""
        buf = oak.train.OutputBuffer(4, 16, 12, 8)
        self.assertEqual(buf.pokemon_out_dim, 16)
        self.assertEqual(buf.active_out_dim, 12)
        self.assertEqual(buf.moves_out_dim, 8)
        self.assertEqual(buf.side_out_dim, 12 + 6 * (16 + 8))
        self.assertEqual(buf.moves.shape, (4, 2, 6, 8))
        self.assertEqual(buf.sides.shape, (4, 2, 1, buf.side_out_dim))

    def test_sample_empty_indexer(self):
        """#70: Empty indexer returns 0 instead of underflowing."""
        indexer = oak.train.SampleIndexer()
        frames = oak.train.BattleFrames(4)
        self.assertEqual(oak.train.sample(frames, indexer, 1, 200, 1), 0)
        enc = oak.train.EncodedBattleFrames(4)
        self.assertEqual(oak.train.sample_encoded(enc, indexer, 1, 200, 1), 0)


class TestInferenceConsistency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.games = _generate_sample_games(cls._tmpdir.name, max_battles=2)

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def _run_parity(
        self,
        torch_net,
        quantize: bool = False,
        use_cache: bool = False,
        eps: float = 1e-4,
    ):
        torch_net.eval()
        if quantize:
            torch_net.clamp_parameters()

        net_path = os.path.join(self._tmpdir.name, "test_net.bin")
        with open(net_path, "wb") as f:
            torch_net.write_parameters(f)

        cpp_net = oak.search.Network()
        cpp_net.read_parameters(net_path)
        self.assertEqual(cpp_net.activation(), torch_net.activation)

        if quantize:
            cpp_net.quantize()

        # Empty input check (#66)
        empty_frames = oak.train.BattleFrames(0)
        empty_out = oak.search.cpp_inference(empty_frames, cpp_net, None, None)
        self.assertEqual(empty_out.size, 0)
        self.assertEqual(empty_out.moves_out_dim, torch_net.moves_out_dim)

        for raw_buf, n_frames in self.games:
            # Bounds check (#69)
            if n_frames > 1:
                with self.assertRaises(IndexError):
                    oak.train.BattleFrames.from_bytes(raw_buf, n_frames - 1)
                with self.assertRaises(IndexError):
                    oak.train.EncodedBattleFrames.from_bytes(raw_buf, n_frames - 1)

            battle_frames = oak.train.BattleFrames.from_bytes(raw_buf, n_frames)
            # #68: BattleFrames.choices must be populated (not all zeros)
            self.assertGreater(int(np.count_nonzero(battle_frames.choices)), 0)

            encoded_frames = oak.train.EncodedBattleFrames.from_bytes(raw_buf, n_frames)
            encoded_torch = oak.torch.EncodedBattleFrames(encoded_frames)
            py_buf = oak.train.OutputBuffer(
                encoded_frames.size,
                torch_net.pokemon_out_dim,
                torch_net.active_out_dim,
                torch_net.moves_out_dim,
            )
            py_out = oak.torch.OutputBuffer(py_buf)
            with torch.no_grad():
                torch_net.inference(encoded_torch, py_out)
            py_out.policy_logit[torch.isneginf(py_out.policy_logit)] = 0.0

            p1_cache, p2_cache = None, None
            if use_cache:
                battle = oak.Battle(battle_frames.battle[0].tobytes())
                p1_cache = oak.search.SideCache()
                p2_cache = oak.search.SideCache()
                for i in range(6):
                    p1_cache.precompute(cpp_net, battle.side(0), i)
                    p2_cache.precompute(cpp_net, battle.side(1), i)
                if quantize:
                    p1_cache.quantize(cpp_net)
                    p2_cache.quantize(cpp_net)

            cpp_out = oak.torch.OutputBuffer(
                oak.search.cpp_inference(battle_frames, cpp_net, p1_cache, p2_cache)
            )

            # #66: buffer.sides stride parity (all frames, both sides)
            sides_diff = torch.abs(py_out.sides - cpp_out.sides).max().item()
            self.assertLess(sides_diff, 1e-4)

            val_diff = torch.abs(py_out.value - cpp_out.value).max().item()
            logit_diff = (
                torch.abs(py_out.policy_logit - cpp_out.policy_logit).max().item()
            )
            self.assertLess(val_diff, eps)
            self.assertLess(logit_diff, eps)

    def test_float_relu(self):
        torch.manual_seed(0)
        net = oak.torch.BattleNetwork(activation=oak.torch.Activation.relu)
        self._run_parity(net, quantize=False, use_cache=False, eps=1e-4)

    def test_float_clamp_with_cache(self):
        torch.manual_seed(1)
        net = oak.torch.BattleNetwork(activation=oak.torch.Activation.clamp)
        self._run_parity(net, quantize=False, use_cache=True, eps=1e-4)

    def test_quantized_with_cache(self):
        torch.manual_seed(2)
        net = oak.torch.BattleNetwork(
            hd=256, vhd=64, pohd=64, activation=oak.torch.Activation.clamp
        )
        self._run_parity(net, quantize=True, use_cache=True, eps=0.08)

    def test_non_default_dims(self):
        torch.manual_seed(3)
        net = oak.torch.BattleNetwork(
            phd=32,
            ahd=16,
            mhd=16,
            pod=16,
            aod=16,
            mod=16,
            hd=64,
            vhd=16,
            pohd=16,
            activation=oak.torch.Activation.relu,
        )
        self._run_parity(net, quantize=False, use_cache=False, eps=1e-4)


if __name__ == "__main__":
    unittest.main()
