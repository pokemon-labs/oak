"""Parity (KL div / value MAE) and multi-setup Metal benchmark for rby5net.

Usage:
    # Parity + benchmark on an exported net.bin:
    OAK_MINIMAL=1 PYTHONPATH=src python3 tests/mmd/check_rby5_net.py dist/net.bin --bench

    # Synthetic weights (no checkpoint needed, e.g. quick GA Metal benchmark):
    OAK_MINIMAL=1 PYTHONPATH=src python3 tests/mmd/check_rby5_net.py --synthetic --bench

    # Optional PyTorch parity check (when torch is installed):
    PYTHONPATH=src python3 tests/mmd/check_rby5_net.py dist/net.bin --ckpt runs/rby5c/ckpt4550.pt
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time

import numpy as np

from oak.nn.rby5_export import SIZES, write_rby5_bin
from oak.nn.rby5_native import (
    kl_divergence_np,
    load,
    make_synthetic_obs,
    safe_log_softmax_np,
    win_minus_loss_np,
)


def make_synthetic_bin(path: str, size: str = "rby5", dtype: str = "f32") -> None:
    d, depth, heads, ff, rms_eps = SIZES[size]
    rng = np.random.default_rng(12345)

    def w(shape, scale=0.05):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    state: dict[str, np.ndarray] = {
        "species_emb.weight": w((152, 64), 0.2),
        "move_emb.weight": w((167, 64), 0.2),
        "status_emb.weight": w((15, 16), 0.2),
        "type_emb.weight": w((16, 16), 0.2),
        "moveset_proj.weight": w((64, 69), 0.1),
        "moveset_proj.bias": w((64,), 0.02),
        "field_mlp.0.weight": w((d, 273), 0.05),
        "field_mlp.0.bias": w((d,), 0.02),
        "field_mlp.2.weight": w((d, d), 0.04),
        "field_mlp.2.bias": w((d,), 0.02),
        "move_mlp.0.weight": w((d, 87), 0.08),
        "move_mlp.0.bias": w((d,), 0.02),
        "move_mlp.2.weight": w((d, d), 0.04),
        "move_mlp.2.bias": w((d,), 0.02),
        "mon_mlp.0.weight": w((d, 163), 0.06),
        "mon_mlp.0.bias": w((d,), 0.02),
        "mon_mlp.2.weight": w((d, d), 0.04),
        "mon_mlp.2.bias": w((d,), 0.02),
        "active_mlp.0.weight": w((d, 277), 0.05),
        "active_mlp.0.bias": w((d,), 0.02),
        "active_mlp.2.weight": w((d, d), 0.04),
        "active_mlp.2.bias": w((d,), 0.02),
        "cls_token": w((d,), 0.02),
        "role_field": w((d,), 0.02),
        "role_our_move": w((d,), 0.02),
        "role_our_active": w((d,), 0.02),
        "role_our_bench": w((d,), 0.02),
        "role_foe_active": w((d,), 0.02),
        "role_foe_bench": w((d,), 0.02),
        "final_norm.weight": np.ones((d,), dtype=np.float32),
        "value_head.weight": w((3, d), 0.04),
        "value_head.bias": w((3,), 0.01),
        "policy_q.weight": w((d, 3 * d), 0.03),
        "key_move.weight": w((d, d), 0.04),
        "key_switch.weight": w((d, d), 0.04),
    }
    for l in range(depth):
        p = f"blocks.{l}."
        state[p + "norm1.weight"] = np.ones((d,), dtype=np.float32)
        state[p + "norm2.weight"] = np.ones((d,), dtype=np.float32)
        state[p + "qkv.weight"] = w((3 * d, d), 0.04)
        state[p + "proj.weight"] = w((d, d), 0.04)
        state[p + "w12.weight"] = w((2 * ff, d), 0.04)
        state[p + "w3.weight"] = w((d, ff), 0.03)

    cfg = {"d": d, "depth": depth, "heads": heads, "ff": ff, "rms_eps": rms_eps}
    write_rby5_bin(state, cfg, path, dtype=dtype)


def check_torch_parity(net, ckpt_path: str, B: int = 16) -> None:
    import torch
    from oak.nn.rby5 import load_net as load_torch_net, safe_policy_probs

    tnet = load_torch_net(ckpt_path, torch.device("cpu"))
    u8, i16, legal = make_synthetic_obs(B, seed=7)
    leg_u8 = legal.astype(np.uint8)

    with torch.no_grad():
        tu8 = torch.from_numpy(u8)
        ti16 = torch.from_numpy(i16)
        tleg = torch.from_numpy(legal)
        t_logits, t_vlogits = tnet(tu8, ti16, tleg, with_q=False)
        t_vo = tnet(tu8, ti16, tleg, value_only=True)
        _, t_lp, t_p = safe_policy_probs(t_logits, tleg)
        t_v = win_minus_loss_np(t_vlogits.numpy())
        t_vo_v = win_minus_loss_np(t_vo.numpy())

    net.set_gpu("off")
    c_logits, c_vlogits = net.forward_policy_value(u8, i16, leg_u8)
    c_vo = net.forward_value_only(u8, i16, leg_u8)
    c_lp, _ = safe_log_softmax_np(c_logits, legal)
    c_v = win_minus_loss_np(c_vlogits)

    kl = kl_divergence_np(t_p.numpy(), t_lp.numpy(), c_lp, legal)
    print(
        f"[torch vs cpu] B={B}: mean_kl={kl.mean():.3e} max_kl={kl.max():.3e} "
        f"val_max={np.abs(t_v - c_v).max():.3e} vo_max={np.abs(t_vo_v - c_vo).max():.3e}"
    )
    assert kl.max() < 1e-4, f"CPU vs torch KL too high: {kl.max()}"
    assert np.abs(t_v - c_v).max() < 1e-4, "CPU vs torch value mismatch"
    assert np.abs(t_vo_v - c_vo).max() < 1e-4, "CPU vs torch value_only mismatch"


def check_metal_modes(net, modes: list[str], batches: list[int]) -> bool:
    for B in batches:
        u8, i16, legal = make_synthetic_obs(B, seed=100 + B)
        leg_u8 = legal.astype(np.uint8)
        net.set_gpu("off")
        c_logits, c_vlogits = net.forward_policy_value(u8, i16, leg_u8)
        c_vo = net.forward_value_only(u8, i16, leg_u8)
        c_lp, c_p = safe_log_softmax_np(c_logits, legal)
        c_v = win_minus_loss_np(c_vlogits)

        for mode in modes:
            err = net.set_gpu(mode)
            if err:
                print(f"[metal unavailable] mode={mode}: {err}")
                return False
            g_logits, g_vlogits = net.forward_policy_value(u8, i16, leg_u8)
            g_vo = net.forward_value_only(u8, i16, leg_u8)
            g_picks = net.sample_actions(u8, i16, leg_u8, seed=1234)
            # Every sampled pick must be legal
            assert np.all(legal[np.arange(B), g_picks]), f"illegal pick in {mode}"

            g_lp, _ = safe_log_softmax_np(g_logits, legal)
            g_v = win_minus_loss_np(g_vlogits)
            kl = kl_divergence_np(c_p, c_lp, g_lp, legal)
            val_mae = float(np.mean(np.abs(c_v - g_v)))
            val_max = float(np.max(np.abs(c_v - g_v)))
            vo_max = float(np.max(np.abs(c_vo - g_vo)))
            vo_cons = float(np.max(np.abs(g_v - g_vo)))
            print(
                f"[parity {mode:9s} vs cpu] B={B:4d}: "
                f"mean_kl={kl.mean():.3e} max_kl={kl.max():.3e} "
                f"val_mae={val_mae:.3e} val_max={val_max:.3e} "
                f"vo_max={vo_max:.3e} vo_vs_full={vo_cons:.3e}"
            )
            kl_lim = 1e-4 if mode == "fp32" else 1e-2
            val_lim = 1e-4 if mode == "fp32" else 1e-2
            assert (
                np.isfinite(kl.max()) and kl.max() <= kl_lim
            ), f"{mode} B={B} max_kl={kl.max()} > {kl_lim}"
            assert (
                np.isfinite(val_max) and val_max <= val_lim
            ), f"{mode} B={B} val_max={val_max} > {val_lim}"
            assert (
                np.isfinite(vo_max) and vo_max <= val_lim
            ), f"{mode} B={B} vo_max={vo_max} > {val_lim}"
    return True


def run_benchmark(
    net,
    modes: list[str],
    batches: list[int],
    *,
    warmup: int = 2,
    iters: int = 8,
) -> None:
    print("\n=== Benchmark (wall ms / GPU ms / rows per sec) ===")
    print(
        f"{'mode':10s} {'op':10s} {'B':>5s} {'wall_ms':>9s} {'gpu_ms':>9s} {'rows/s':>10s}"
    )
    print("-" * 60)

    for mode in modes:
        if mode == "cpu":
            net.set_gpu("off")
        else:
            err = net.set_gpu(mode)
            if err:
                print(f"{mode:10s} SKIPPED ({err})")
                continue

        for B in batches:
            # Skip huge CPU / fp32 batches so CI stays fast
            if mode in ("cpu", "fp32") and B > 256:
                continue
            u8, i16, legal = make_synthetic_obs(B, seed=200 + B)
            leg_u8 = legal.astype(np.uint8)
            n_it = max(3, iters // 2) if B >= 512 else iters

            for op_name, fn in (
                ("policy", lambda: net.forward_policy_value(u8, i16, leg_u8)),
                ("sample", lambda: net.sample_actions(u8, i16, leg_u8, 42)),
                ("value_only", lambda: net.forward_value_only(u8, i16, leg_u8)),
            ):
                for _ in range(warmup):
                    fn()
                net.reset_timing()
                t0 = time.perf_counter()
                for _ in range(n_it):
                    fn()
                wall_ms = (time.perf_counter() - t0) * 1000.0 / n_it
                gpu_ms = net.timing["gpu_s"] * 1000.0 / n_it
                rps = B / (wall_ms / 1000.0)
                print(
                    f"{mode:10s} {op_name:10s} {B:5d} {wall_ms:9.2f} {gpu_ms:9.2f} {rps:10.0f}"
                )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Check & benchmark rby5net (CPU + Metal)")
    p.add_argument("bin", nargs="?", help="Path to RBY5NET1 .bin file")
    p.add_argument(
        "--synthetic", action="store_true", help="Generate synthetic net.bin"
    )
    p.add_argument("--size", default="rby5", choices=tuple(SIZES.keys()))
    p.add_argument("--dtype", default="f32", choices=("f32", "f16"))
    p.add_argument("--ckpt", default="", help="Optional PyTorch .pt for CPU parity")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--bench", action="store_true")
    p.add_argument("--modes", default="fp32,fp16,fp16_fast,fp16_hacc")
    p.add_argument("--bench-batches", default="1,8,64,256,1024")
    args = p.parse_args(argv)

    tmp = None
    bin_path = args.bin
    if args.synthetic or not bin_path:
        fd, tmp = tempfile.mkstemp(prefix="rby5_synth_", suffix=".bin")
        os.close(fd)
        make_synthetic_bin(tmp, size=args.size, dtype=args.dtype)
        bin_path = tmp

    try:
        net, _ = load(bin_path, gpu="off", threads=args.threads)
        print(f"loaded {bin_path}: cfg={net.config}")
        if args.ckpt:
            check_torch_parity(net, args.ckpt)

        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        has_metal = check_metal_modes(net, modes, batches=[1, 16, 64])
        if not has_metal:
            return 2

        print(f"Metal device: {net.device_name}")
        if args.bench:
            batches = [int(x) for x in args.bench_batches.split(",") if x.strip()]
            run_benchmark(net, ["cpu"] + modes, batches)
        return 0
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)


if __name__ == "__main__":
    raise SystemExit(main())
