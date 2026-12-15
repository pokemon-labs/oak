"""Torch-free Rby5Net wrapper over the native `rby5net` extension (CPU + Metal)."""

from __future__ import annotations

import os

import numpy as np

if ("OAK_DEBUG" in os.environ) and (os.environ["OAK_DEBUG"] != "0"):
    from oak._native.Debug import rby5net as _ext
else:
    from oak._native.Release import rby5net as _ext

ACTIONS = _ext.ACTIONS
U8_FIELDS = _ext.U8_FIELDS
I16_FIELDS = _ext.I16_FIELDS


def set_threads(n: int) -> None:
    _ext.set_threads(int(n))


def load(path: str, *, gpu: str | bool = "off", threads: int | None = None):
    if threads is not None:
        set_threads(threads)
    net = _ext.Net(str(path))
    err = ""
    if gpu not in (False, "off", "cpu", "0"):
        err = net.set_gpu(gpu)
    return net, err


def safe_log_softmax_np(
    logits: np.ndarray, legal: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """NaN-safe masked log-softmax and probs `[B, 9]` in float32."""
    leg = np.asarray(legal, dtype=bool)
    x = np.where(leg, logits.astype(np.float64), -np.inf)
    mx = np.max(x, axis=-1, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    shifted = np.where(leg, x - mx, -np.inf)
    lse = np.log(
        np.maximum(
            np.sum(np.where(leg, np.exp(shifted), 0.0), axis=-1, keepdims=True), 1e-300
        )
    )
    lp = np.where(leg, shifted - lse, 0.0)
    p = np.where(leg, np.exp(lp), 0.0)
    return lp.astype(np.float32), p.astype(np.float32)


def clip_policy_np(
    p: np.ndarray, legal: np.ndarray, clip: float, temp: float = 1.0
) -> np.ndarray:
    """Apply temperature `temp`, then zero legal actions with `p < clip / k` and renormalize."""
    leg = np.asarray(legal, dtype=bool)
    out = np.where(leg, np.maximum(np.asarray(p, dtype=np.float64), 0.0), 0.0)
    s = out.sum(axis=-1, keepdims=True)
    out = np.where(s > 0.0, out / np.maximum(s, 1e-300), 0.0)
    t = float(temp)
    if t <= 0.0:
        mx = np.max(np.where(leg, out, -1.0), axis=-1, keepdims=True)
        out = np.where(leg & (out >= mx), 1.0, 0.0)
        s = out.sum(axis=-1, keepdims=True)
        out = np.where(s > 0.0, out / np.maximum(s, 1e-300), 0.0)
    elif t != 1.0:
        pos = leg & (out > 0.0)
        lp = np.where(pos, np.log(np.maximum(out, 1e-300)) / t, -np.inf)
        mx = np.max(lp, axis=-1, keepdims=True)
        mx = np.where(np.isfinite(mx), mx, 0.0)
        e = np.where(pos, np.exp(lp - mx), 0.0)
        s = e.sum(axis=-1, keepdims=True)
        out = np.where(s > 0.0, e / np.maximum(s, 1e-300), 0.0)
    c = float(clip)
    if c > 0.0:
        k = np.maximum(leg.sum(axis=-1, keepdims=True), 1)
        mx = np.max(out, axis=-1, keepdims=True)
        thr = np.minimum(c / k, mx)
        out = np.where(leg & (out >= thr), out, 0.0)
        s = out.sum(axis=-1, keepdims=True)
        out = np.where(s > 0.0, out / np.maximum(s, 1e-300), 0.0)
    return out


def win_minus_loss_np(vlogits: np.ndarray) -> np.ndarray:
    """`P(win) - P(loss)` in `[-1, 1]` from `(loss, draw, win)` logits `[B, 3]`."""
    x = vlogits.astype(np.float64)
    mx = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - mx)
    p = e / np.sum(e, axis=-1, keepdims=True)
    return (p[:, 2] - p[:, 0]).astype(np.float32)


def magnet_safe_logp_np(legal: np.ndarray, kind: str = "attack_switch") -> np.ndarray:
    """Pure-NumPy magnet log-probs `[B, 9]` with `0.0` on illegal slots."""
    leg = np.asarray(legal, dtype=bool)
    if kind == "uniform":
        p = leg.astype(np.float64) / np.maximum(leg.sum(axis=-1, keepdims=True), 1.0)
    elif kind == "attack_switch":
        move = leg[:, :4]
        swap = leg[:, 4:]
        nm = move.sum(axis=-1, keepdims=True).astype(np.float64)
        ns = swap.sum(axis=-1, keepdims=True).astype(np.float64)
        groups = np.maximum(
            (nm > 0).astype(np.float64) + (ns > 0).astype(np.float64), 1.0
        )
        pm = move.astype(np.float64) / np.maximum(nm, 1.0)
        ps = swap.astype(np.float64) / np.maximum(ns, 1.0)
        p = np.concatenate([pm, ps], axis=-1) / groups
    else:
        raise ValueError(f"unknown magnet kind: {kind!r}")
    return np.where(leg, np.log(np.maximum(p, 1e-30)), 0.0)


def kl_divergence_np(
    p_ref: np.ndarray, lp_ref: np.ndarray, lp_test: np.ndarray, legal: np.ndarray
) -> np.ndarray:
    """Per-row KL(p_ref || p_test) over legal actions."""
    leg = np.asarray(legal, dtype=bool)
    diff = np.where(leg, p_ref * (lp_ref - lp_test), 0.0)
    return np.maximum(diff.sum(axis=-1), 0.0)


def make_synthetic_obs(
    B: int, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic, in-range synthetic `(u8, i16, legal)` batch for probes/benchmarks."""
    rng = np.random.default_rng(seed)
    u8 = np.zeros((B, U8_FIELDS), dtype=np.uint8)
    i16 = np.zeros((B, I16_FIELDS), dtype=np.int16)
    legal = np.zeros((B, ACTIONS), dtype=np.bool_)

    # Field
    u8[:, 0:4] = rng.integers(0, 166, size=(B, 4), dtype=np.uint8)
    u8[:, 4] = rng.integers(0, 256, size=B, dtype=np.uint8)
    u8[:, 5] = rng.integers(0, 4, size=B, dtype=np.uint8)
    u8[:, 6] = rng.integers(0, 25, size=B, dtype=np.uint8)
    i16[:, 0] = rng.integers(1, 200, size=B, dtype=np.int16)
    i16[:, 1] = rng.integers(0, 400, size=B, dtype=np.int16)
    i16[:, 2:6] = rng.integers(0, 256, size=(B, 4), dtype=np.int16)

    # Moves
    for j in range(4):
        off = 7 + j * 4
        u8[:, off + 0] = rng.integers(1, 166, size=B, dtype=np.uint8)
        u8[:, off + 1] = rng.integers(0, 40, size=B, dtype=np.uint8)
        u8[:, off + 2] = rng.integers(5, 65, size=B, dtype=np.uint8)
        u8[:, off + 3] = rng.integers(0, 32, size=B, dtype=np.uint8)
        ioff = 6 + j * 11
        i16[:, ioff : ioff + 3] = rng.integers(0, 1500, size=(B, 3), dtype=np.int16)
        i16[:, ioff + 3 : ioff + 7] = rng.integers(0, 257, size=(B, 4), dtype=np.int16)
        i16[:, ioff + 7] = rng.integers(0, 17, size=B, dtype=np.int16)
        i16[:, ioff + 8] = rng.integers(-1, 2, size=B, dtype=np.int16)
        i16[:, ioff + 9 : ioff + 11] = rng.integers(
            0, 1500, size=(B, 2), dtype=np.int16
        )

    # Mons (12)
    for k in range(12):
        off = 23 + k * 16
        u8[:, off + 0] = rng.integers(1, 152, size=B, dtype=np.uint8)
        u8[:, off + 1] = rng.integers(0, 15, size=B, dtype=np.uint8)
        u8[:, off + 2] = 100
        # exists=1, on_field=(k in {0,6}), pub_seen=1, is_alive=1, has_atk=1
        fl = 1 | ((2 if k in (0, 6) else 0)) | 4 | 8 | 16
        u8[:, off + 3] = fl
        u8[:, off + 4 : off + 8] = rng.integers(1, 166, size=(B, 4), dtype=np.uint8)
        u8[:, off + 8 : off + 12] = rng.integers(0, 40, size=(B, 4), dtype=np.uint8)
        u8[:, off + 12 : off + 16] = (
            rng.integers(8, 65, size=(B, 4), dtype=np.uint8) | 0x80
        )
        hoff = 50 + k * 2
        mhp = rng.integers(200, 704, size=B, dtype=np.int16)
        i16[:, hoff + 0] = rng.integers(1, 200, size=B, dtype=np.int16)
        i16[:, hoff + 1] = mhp
        if k < 6:
            poff = 74 + k * 10
            i16[:, poff + 0] = i16[:, hoff + 0]
            i16[:, poff + 1 : poff + 5] = rng.integers(
                100, 400, size=(B, 4), dtype=np.int16
            )
            i16[:, poff + 5] = rng.integers(0, 1000, size=B, dtype=np.int16)
            i16[:, poff + 6] = rng.integers(0, 257, size=B, dtype=np.int16)
            i16[:, poff + 7] = rng.integers(0, 1000, size=B, dtype=np.int16)
            i16[:, poff + 8] = rng.integers(0, 257, size=B, dtype=np.int16)
            i16[:, poff + 9] = rng.integers(-1, 2, size=B, dtype=np.int16)

    # Active (2)
    for s in range(2):
        off = 215 + s * 20
        u8[:, off + 0] = rng.integers(1, 152, size=B, dtype=np.uint8)
        u8[:, off + 1] = rng.integers(1, 16, size=B, dtype=np.uint8)
        u8[:, off + 2] = rng.integers(1, 16, size=B, dtype=np.uint8)
        u8[:, off + 3] = rng.integers(0, 166, size=B, dtype=np.uint8)
        u8[:, off + 4 : off + 8] = rng.integers(1, 166, size=(B, 4), dtype=np.uint8)
        u8[:, off + 8 : off + 12] = rng.integers(0, 40, size=(B, 4), dtype=np.uint8)
        u8[:, off + 12 : off + 16] = rng.integers(8, 65, size=(B, 4), dtype=np.uint8)
        u8[:, off + 16] = rng.integers(0, 5, size=B, dtype=np.uint8)
        u8[:, off + 17] = rng.integers(0, 6, size=B, dtype=np.uint8)
        u8[:, off + 18] = rng.integers(0, 4, size=B, dtype=np.uint8)
        u8[:, off + 19] = rng.integers(0, 9, size=B, dtype=np.uint8)
        aoff = 134 + s * 14
        i16[:, aoff : aoff + 4] = rng.integers(100, 450, size=(B, 4), dtype=np.int16)
        i16[:, aoff + 4 : aoff + 10] = rng.integers(-6, 7, size=(B, 6), dtype=np.int16)
        i16[:, aoff + 10] = rng.integers(-32768, 32768, size=B, dtype=np.int16)
        i16[:, aoff + 11] = rng.integers(0, 180, size=B, dtype=np.int16)
        i16[:, aoff + 12] = rng.integers(0, 16, size=B, dtype=np.int16)
        i16[:, aoff + 13] = rng.integers(0, 500, size=B, dtype=np.int16)

    # Legal mask: at least 2 legal actions per row
    legal[:, :4] = rng.random((B, 4)) > 0.25
    legal[:, 4:] = rng.random((B, 5)) > 0.35
    legal[:, 0] = True
    legal[:, 4] = True
    return u8, i16, legal


def check_gpu(
    net,
    *,
    mode: str = "fp16_fast",
    B: int = 8,
    max_kl: float = 1e-2,
    max_val_diff: float = 1e-2,
) -> tuple[bool, dict[str, float | str]]:
    """Verify Metal GPU output vs CPU reference via policy KL divergence and value diff."""
    u8, i16, legal = make_synthetic_obs(B, seed=42)
    leg_u8 = legal.astype(np.uint8)

    net.set_gpu("off")
    c_logits, c_vlogits = net.forward_policy_value(u8, i16, leg_u8)
    c_val = net.forward_value_only(u8, i16, leg_u8)
    c_lp, c_p = safe_log_softmax_np(c_logits, legal)
    c_v = win_minus_loss_np(c_vlogits)

    err = net.set_gpu(mode)
    if err:
        return False, {"error": err}

    g_logits, g_vlogits = net.forward_policy_value(u8, i16, leg_u8)
    g_val = net.forward_value_only(u8, i16, leg_u8)
    g_lp, _ = safe_log_softmax_np(g_logits, legal)
    g_v = win_minus_loss_np(g_vlogits)

    kl = kl_divergence_np(c_p, c_lp, g_lp, legal)
    mean_kl = float(np.mean(kl))
    peak_kl = float(np.max(kl))
    val_mae = float(np.mean(np.abs(c_v - g_v)))
    val_max = float(np.max(np.abs(c_v - g_v)))
    vo_max = float(np.max(np.abs(c_val - g_val)))
    vo_vs_full = float(np.max(np.abs(g_v - g_val)))

    ok = (
        np.isfinite(peak_kl)
        and np.isfinite(val_max)
        and np.isfinite(vo_max)
        and peak_kl <= max_kl
        and val_max <= max_val_diff
        and vo_max <= max_val_diff
    )
    info = {
        "device": net.device_name,
        "mode": net.gpu_mode,
        "mean_kl": mean_kl,
        "max_kl": peak_kl,
        "val_mae": val_mae,
        "val_max": val_max,
        "vo_max": vo_max,
        "vo_vs_full": vo_vs_full,
    }
    if not ok:
        net.set_gpu("off")
    return ok, info


class Rby5NativeEvaluator:
    """Batched torch-free evaluator wrapping `rby5net.Net` for test-time search."""

    def __init__(self, net, *, act_rows: int = 2048):
        self.net = net
        self.act_rows = max(64, int(act_rows))
        self.stats = {
            "policy_infs": 0,
            "value_infs": 0,
            "policy_batches": 0,
            "value_batches": 0,
        }

    def eval_policy_value(
        self, u8: np.ndarray, i16: np.ndarray, legal: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns `(safe_logp [D, 9], probs [D, 9], win_minus_loss [D])` float32."""
        D = len(u8)
        if D == 0:
            return (
                np.empty((0, ACTIONS), np.float32),
                np.empty((0, ACTIONS), np.float32),
                np.empty((0,), np.float32),
            )
        leg_u8 = np.ascontiguousarray(legal, dtype=np.uint8)
        lp_out = np.empty((D, ACTIONS), dtype=np.float32)
        p_out = np.empty((D, ACTIONS), dtype=np.float32)
        v_out = np.empty((D,), dtype=np.float32)
        for i in range(0, D, self.act_rows):
            j = min(D, i + self.act_rows)
            logits, vlogits = self.net.forward_policy_value(
                u8[i:j], i16[i:j], leg_u8[i:j]
            )
            lp_out[i:j], p_out[i:j] = safe_log_softmax_np(logits, legal[i:j])
            v_out[i:j] = win_minus_loss_np(vlogits)
            self.stats["policy_batches"] += 1
        self.stats["policy_infs"] += D
        return lp_out, p_out, v_out

    def eval_policy_logp(
        self, u8: np.ndarray, i16: np.ndarray, legal: np.ndarray
    ) -> np.ndarray:
        lp, _, _ = self.eval_policy_value(u8, i16, legal)
        return lp

    def sample_actions(
        self,
        u8: np.ndarray,
        i16: np.ndarray,
        legal: np.ndarray,
        seed: int,
        clip: float = 0.0,
        temp: float = 1.0,
    ) -> np.ndarray:
        D = len(u8)
        if D == 0:
            return np.empty((0,), dtype=np.uint8)
        leg_u8 = np.ascontiguousarray(legal, dtype=np.uint8)
        out = np.empty((D,), dtype=np.uint8)
        c = float(clip)
        t = float(temp)
        for i in range(0, D, self.act_rows):
            j = min(D, i + self.act_rows)
            if c > 0.0 or t != 1.0:
                out[i:j] = self.net.sample_actions(
                    u8[i:j],
                    i16[i:j],
                    leg_u8[i:j],
                    int(seed + i) & 0xFFFFFFFFFFFFFFFF,
                    c,
                    t,
                )
            else:
                out[i:j] = self.net.sample_actions(
                    u8[i:j],
                    i16[i:j],
                    leg_u8[i:j],
                    int(seed + i) & 0xFFFFFFFFFFFFFFFF,
                )
            self.stats["policy_batches"] += 1
        self.stats["policy_infs"] += D
        return out

    def eval_values(
        self, u8: np.ndarray, i16: np.ndarray, legal: np.ndarray
    ) -> np.ndarray:
        D = len(u8)
        if D == 0:
            return np.empty((0,), dtype=np.float32)
        leg_u8 = np.ascontiguousarray(legal, dtype=np.uint8)
        out = np.empty((D,), dtype=np.float32)
        for i in range(0, D, self.act_rows):
            j = min(D, i + self.act_rows)
            out[i:j] = self.net.forward_value_only(u8[i:j], i16[i:j], leg_u8[i:j])
            self.stats["value_batches"] += 1
        self.stats["value_infs"] += D
        return out
