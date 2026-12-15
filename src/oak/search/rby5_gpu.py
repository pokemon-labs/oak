"""Shared compiled/pinned GPU evaluator, batched NumPy MMD/RD solvers, and
step-based heterogeneous-budget joint search engine for rby5.

Used by:
  - `oak.search.mmd.rby5.Rby5Search`
  - `oak.search.rd_rby5.Rby5RdSearch`
  - `oak.eval.rby5_league` (single-process GPU-pooled tiered evolutionary league)
"""

from __future__ import annotations

import time
import warnings
from dataclasses import asdict, dataclass

import numpy as np
import torch

from oak.nn.rby5 import (
    ACTIONS,
    I16_FIELDS,
    U8_FIELDS,
    Rby5Net,
    magnet_safe_logp,
    safe_policy_probs,
)
from oak.search.mmd.solver import mmd


def win_minus_loss(value_logits: torch.Tensor) -> torch.Tensor:
    """`P(win) - P(loss)` in `[-1, 1]` from `(loss, draw, win)` logits."""
    p = torch.softmax(value_logits.float(), dim=-1)
    return p[:, 2] - p[:, 0]


def round_budgets(budget: int, rounds: int) -> list[int]:
    """Splits `budget` across `rounds` so `sum(out) == budget` exactly."""
    r = max(1, int(rounds))
    b = max(r, int(budget))
    base, rem = divmod(b, r)
    return [base + (1 if i < rem else 0) for i in range(r)]


def cell_means_batch(
    total: np.ndarray,
    count: np.ndarray,
    legal: np.ndarray,
    shrink: float,
) -> np.ndarray:
    """Vectorized `cell_means` over `[G, A, B, N, M]` (matches `solver.cell_means`)."""
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rs, rc = total.sum(4, keepdims=True), count.sum(4, keepdims=True)
        cs, cc = total.sum(3, keepdims=True), count.sum(3, keepdims=True)
        bs, bc = total.sum((3, 4), keepdims=True), count.sum((3, 4), keepdims=True)
        block = np.where(bc > 0, bs / bc, 0.0)
        row = np.where(rc > 0, rs / rc, np.nan)
        col = np.where(cc > 0, cs / cc, np.nan)
        prior = np.nanmean(np.stack(np.broadcast_arrays(row, col)), 0)
        prior = np.where(np.isnan(prior), block, prior)
        q = (
            (total + shrink * prior) / (count + shrink)
            if shrink > 0
            else np.where(count > 0, total / count, prior)
        )
    return np.where(legal, q, 0.0)


def _softmax_masked(logits: np.ndarray, legal: np.ndarray) -> np.ndarray:
    x = np.where(legal, logits, -np.inf)
    m = np.max(x, axis=-1, keepdims=True)
    e = np.where(legal, np.exp(x - m), 0.0)
    return e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-300)


def apply_temp_clip_np(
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


def bayes_nash_rd_batch(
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
    """Batched Bayesian Replicator Dynamics across `G` games sharing `(A, B)`.

    Args:
        Q: `[G, A, B, N, M]` payoff tensor (Player 1's payoff).
        w1: `[A]` Player 1 type weights.
        w2: `[B]` Player 2 type weights.
        legal1: `[G, A, N]` bool mask.
        legal2: `[G, B, M]` bool mask.
        init_logits1, init_logits2: optional `[G, A, N]`, `[G, B, M]` initial logits.
    Returns:
        `(p1_avg, p2_avg, p1_last, p2_last, q1_avg, q2_avg)` with leading dim `G`.
    """
    if iterations < 1:
        raise ValueError("iterations must be positive")
    omega = np.outer(w1, w2)[None, ..., None]  # [1, A, B, 1]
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
        p1_ret = np.einsum("gabij,gbj->gabi", Q, p2)
        p2_ret = -np.einsum("gai,gabij->gabj", p1, Q)
        p1_val = np.einsum("gai,gabi->gab", p1, p1_ret)[..., None]
        p1_adv = p1_ret - p1_val
        p2_adv = p2_ret + p1_val
        l1 = np.where(legal1, l1 + step_lr * np.sum(p1_adv * omega, axis=2), -np.inf)
        l2 = np.where(legal2, l2 + step_lr * np.sum(p2_adv * omega, axis=1), -np.inf)
        step_lr *= lr_decay

    p1_avg = p1_total / iterations
    p2_avg = p2_total / iterations
    q1_avg = np.einsum("gabij,b,gbj->gai", Q, w2, p2_avg)
    q2_avg = -np.einsum("gabij,a,gai->gbj", Q, w1, p1_avg)
    return p1_avg, p2_avg, p1, p2, q1_avg, q2_avg


def solve_mmd_roots(
    roots: list[dict],
    lam1: float,
    lam2: float,
    *,
    joint_mode: str = "per_type",
    shrink: float = 1.0,
    eta: float = 0.0,
    mmd_iters: int = 2000,
    mmd_tol: float = 1e-5,
    extra: bool = True,
) -> list[int]:
    """Batched MMD solve across `roots`, grouping by `(A, B)` shape."""
    groups: dict[tuple[int, int], list[int]] = {}
    for idx, x in enumerate(roots):
        groups.setdefault((x["A"], x["B"]), []).append(idx)

    iters_out = [0] * len(roots)
    for (A, B), idxs in groups.items():
        G = len(idxs)
        total = np.stack([roots[i]["total"] for i in idxs], axis=0)
        count = np.stack([roots[i]["count"] for i in idxs], axis=0)
        g1 = np.stack([roots[i]["g1"] for i in idxs], axis=0)
        g2 = np.stack([roots[i]["g2"] for i in idxs], axis=0)
        m1 = np.stack([roots[i]["m1"] for i in idxs], axis=0)
        m2 = np.stack([roots[i]["m2"] for i in idxs], axis=0)
        legal = g1[:, :, None, :, None] & g2[:, None, :, None, :]
        Q = cell_means_batch(total, count, legal, shrink)

        have_warm = all(roots[i]["l1"] is not None for i in idxs)
        if joint_mode == "per_type":
            l1_in = (
                np.concatenate([roots[i]["l1"] for i in idxs], axis=0)
                if have_warm
                else None
            )
            l2_in = (
                np.concatenate([roots[i]["l2"] for i in idxs], axis=0)
                if have_warm
                else None
            )
            l1, l2, q1, _, it = mmd(
                Q,
                np.full(A, 1.0 / A),
                np.full(B, 1.0 / B),
                m1,
                m2,
                lam1,
                lam2,
                g1,
                g2,
                l1_in,
                l2_in,
                eta,
                mmd_iters,
                mmd_tol,
                extra,
            )
            for j, i in enumerate(idxs):
                roots[i]["l1"] = l1[j : j + 1]
                roots[i]["l2"] = l2[j : j + 1]
                roots[i]["q1"] = q1[j, 0]
                iters_out[i] = it
        elif joint_mode == "per_pair":
            AB = A * B
            m1_p = np.repeat(m1, B, axis=1).reshape(G * AB, 1, ACTIONS)
            m2_p = np.tile(m2, (1, A, 1)).reshape(G * AB, 1, ACTIONS)
            g1_p = np.repeat(g1, B, axis=1).reshape(G * AB, 1, ACTIONS)
            g2_p = np.tile(g2, (1, A, 1)).reshape(G * AB, 1, ACTIONS)
            Q_p = Q.reshape(G * AB, 1, 1, ACTIONS, ACTIONS)
            l1_in = (
                np.concatenate([roots[i]["l1"] for i in idxs], axis=0)
                if have_warm
                else None
            )
            l2_in = (
                np.concatenate([roots[i]["l2"] for i in idxs], axis=0)
                if have_warm
                else None
            )
            l1, l2, q1, _, it = mmd(
                Q_p,
                np.ones(1),
                np.ones(1),
                m1_p,
                m2_p,
                lam1,
                lam2,
                g1_p,
                g2_p,
                l1_in,
                l2_in,
                eta,
                mmd_iters,
                mmd_tol,
                extra,
            )
            for j, i in enumerate(idxs):
                s = slice(j * AB, (j + 1) * AB)
                roots[i]["l1"] = l1[s]
                roots[i]["l2"] = l2[s]
                roots[i]["q1"] = q1[j * AB : j * AB + B, 0].mean(0)
                iters_out[i] = it
        else:
            raise ValueError(f"unknown joint_mode: {joint_mode!r}")
    return iters_out


def solve_rd_matrix_roots(
    roots: list[dict],
    *,
    shrink: float = 1.0,
    rd_iters: int = 500,
    lr: float = 1.0,
    lr_decay: float = 1.0,
    use_avg: bool = True,
) -> None:
    """Batched empirical-matrix RD solve across `roots`, grouping by `(A, B)`."""
    groups: dict[tuple[int, int], list[int]] = {}
    for idx, x in enumerate(roots):
        groups.setdefault((x["A"], x["B"]), []).append(idx)

    for (A, B), idxs in groups.items():
        total = np.stack([roots[i]["total"] for i in idxs], axis=0)
        count = np.stack([roots[i]["count"] for i in idxs], axis=0)
        g1 = np.stack([roots[i]["g1"] for i in idxs], axis=0)
        g2 = np.stack([roots[i]["g2"] for i in idxs], axis=0)
        init1 = np.stack([roots[i]["init1"] for i in idxs], axis=0)
        init2 = np.stack([roots[i]["init2"] for i in idxs], axis=0)
        legal = g1[:, :, None, :, None] & g2[:, None, :, None, :]
        Q = cell_means_batch(total, count, legal, shrink)
        w1 = np.full(A, 1.0 / A)
        w2 = np.full(B, 1.0 / B)
        p1_avg, p2_avg, p1_last, p2_last, q1_avg, _ = bayes_nash_rd_batch(
            Q,
            w1,
            w2,
            g1,
            g2,
            init_logits1=init1,
            init_logits2=init2,
            iterations=rd_iters,
            lr=lr,
            lr_decay=lr_decay,
        )
        p1_sel = p1_avg if use_avg else p1_last
        p2_sel = p2_avg if use_avg else p2_last
        for j, i in enumerate(idxs):
            roots[i]["p1"] = p1_sel[j]
            roots[i]["p2"] = p2_sel[j]
            roots[i]["q1"] = q1_avg[j, 0]


class Rby5Evaluator:
    """Compiled, pinned-memory GPU evaluator for `Rby5Net` test-time search.

    Provides three batched inference paths with zero per-step GPU buffer
    allocations and optional `torch.compile` + bucketed CUDA graphs:
      - `eval_policy_logp`: root policy `safe_logp` `[D, 9]` float32
      - `sample_actions`: rollout / plain-net action picks `[D]` uint8 (Gumbel-max on GPU)
      - `eval_values`: leaf `value_only=True` `P(win) - P(loss)` `[D]` float32
    """

    def __init__(
        self,
        net: Rby5Net,
        device,
        *,
        amp: bool = True,
        act_rows: int = 4096,
        compile: bool | None = None,
        graphs: bool = False,
        gumbel: bool | None = None,
    ):
        self.dev = torch.device(device)
        self.cuda = self.dev.type == "cuda"
        self.amp = amp and self.cuda
        self.net = net.eval().to(torch.bfloat16) if self.amp else net.eval()
        self.act_rows = max(64, int(act_rows))
        self.use_compile = self.cuda if compile is None else bool(compile)
        self.graphs = bool(graphs) and self.cuda
        self.gumbel = self.cuda if gumbel is None else (bool(gumbel) or self.graphs)

        if self.cuda:
            torch.backends.cuda.matmul.allow_tf32 = True

        self._policy_fn = self._policy_eager
        self._sample_fn = self._sample_eager
        self._value_fn = self._value_eager
        if self.use_compile:
            dyn = not self.graphs
            self._policy_fn = torch.compile(
                self._policy_eager, mode="default", dynamic=dyn
            )
            self._sample_fn = torch.compile(
                self._sample_eager, mode="default", dynamic=dyn
            )
            self._value_fn = torch.compile(
                self._value_eager, mode="default", dynamic=dyn
            )

        C = self.act_rows
        self._pin_u8 = torch.empty(
            (C, U8_FIELDS), dtype=torch.uint8, pin_memory=self.cuda
        )
        self._pin_i16 = torch.empty(
            (C, I16_FIELDS), dtype=torch.int16, pin_memory=self.cuda
        )
        self._pin_legal = torch.empty(
            (C, ACTIONS), dtype=torch.bool, pin_memory=self.cuda
        )
        self._pin_pick = torch.empty((C,), dtype=torch.uint8, pin_memory=self.cuda)
        self._pin_val = torch.empty((C,), dtype=torch.float32, pin_memory=self.cuda)
        self._pin_lp = torch.empty(
            (C, ACTIONS), dtype=torch.float32, pin_memory=self.cuda
        )
        self._pin_temp = torch.ones((C, 1), dtype=torch.float32, pin_memory=self.cuda)
        self._pin_clip = torch.zeros((C, 1), dtype=torch.float32, pin_memory=self.cuda)

        self._dev_u8 = torch.empty((C, U8_FIELDS), dtype=torch.uint8, device=self.dev)
        self._dev_i16 = torch.empty((C, I16_FIELDS), dtype=torch.int16, device=self.dev)
        self._dev_legal = torch.empty((C, ACTIONS), dtype=torch.bool, device=self.dev)
        self._dev_temp = torch.ones((C, 1), dtype=torch.float32, device=self.dev)
        self._dev_clip = torch.zeros((C, 1), dtype=torch.float32, device=self.dev)

        self._graph_pool = torch.cuda.graph_pool_handle() if self.graphs else None
        self._sample_graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        self._value_graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        self._bucket_step = max(256, (C + 7) // 8)

        self.stats = {
            "policy_infs": 0,
            "value_infs": 0,
            "policy_batches": 0,
            "value_batches": 0,
        }
        self.times = {"gpu_policy": 0.0, "gpu_value": 0.0}

    def _policy_eager(
        self, u8: torch.Tensor, i16: torch.Tensor, legal: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(
            self.dev.type,
            dtype=torch.bfloat16,
            enabled=self.amp,
            cache_enabled=False,
        ):
            logits = self.net(u8, i16, legal, policy_only=True)
        _, safe_lp, p = safe_policy_probs(logits, legal)
        return safe_lp, p

    def _sample_eager(
        self,
        u8: torch.Tensor,
        i16: torch.Tensor,
        legal: torch.Tensor,
        temp: torch.Tensor,
        clip: torch.Tensor,
    ) -> torch.Tensor:
        safe_lp, _ = self._policy_eager(u8, i16, legal)
        inv_t = torch.where(
            temp > 0.0, 1.0 / temp.clamp(min=1e-6), torch.zeros_like(temp)
        )
        scaled_lp = torch.where(legal, safe_lp * inv_t, float("-inf"))
        mx = scaled_lp.max(dim=-1, keepdim=True).values
        mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
        shifted = torch.where(legal, scaled_lp - mx, float("-inf"))
        e = torch.where(legal, torch.exp(shifted), torch.zeros_like(shifted))
        p = e / e.sum(dim=-1, keepdim=True).clamp(min=1e-30)
        k = legal.sum(dim=-1, keepdim=True).to(p.dtype).clamp(min=1.0)
        p_max = p.max(dim=-1, keepdim=True).values
        thr = torch.minimum(clip / k, p_max)
        keep = legal & (p >= thr)
        if self.gumbel:
            u = torch.rand_like(safe_lp).clamp_(1e-10, 1.0 - 1e-7)
            gumbel = -torch.log(-torch.log(u))
            scores = torch.where(
                temp <= 0.0,
                torch.where(legal, safe_lp, float("-inf")),
                torch.where(keep, shifted + gumbel, float("-inf")),
            )
            return scores.argmax(dim=-1).to(torch.uint8)
        p_clip = torch.where(keep, p, torch.zeros_like(p))
        p_clip = p_clip / p_clip.sum(dim=-1, keepdim=True).clamp(min=1e-30)
        picks = torch.multinomial(p_clip, 1).squeeze(-1).to(torch.uint8)
        greedy_picks = (
            torch.where(legal, safe_lp, float("-inf")).argmax(dim=-1).to(torch.uint8)
        )
        return torch.where(temp.squeeze(-1) <= 0.0, greedy_picks, picks)

    def _value_eager(
        self, u8: torch.Tensor, i16: torch.Tensor, legal: torch.Tensor
    ) -> torch.Tensor:
        with torch.autocast(
            self.dev.type,
            dtype=torch.bfloat16,
            enabled=self.amp,
            cache_enabled=False,
        ):
            v_logits = self.net(u8, i16, legal, value_only=True)
        return win_minus_loss(v_logits)

    def _bucket(self, n: int) -> int:
        step = self._bucket_step
        return min(self.act_rows, ((n + step - 1) // step) * step)

    def _stage_inputs(
        self,
        u8: np.ndarray,
        i16: np.ndarray,
        legal: np.ndarray,
        pad_to: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = len(u8)
        rows = pad_to if (pad_to is not None and pad_to > n) else n
        self._pin_u8[:n].copy_(torch.from_numpy(np.ascontiguousarray(u8)))
        self._pin_i16[:n].copy_(torch.from_numpy(np.ascontiguousarray(i16)))
        self._pin_legal[:n].copy_(torch.from_numpy(np.ascontiguousarray(legal)))
        if rows > n:
            self._pin_u8[n:rows] = self._pin_u8[:1]
            self._pin_i16[n:rows] = self._pin_i16[:1]
            self._pin_legal[n:rows] = self._pin_legal[:1]
        self._dev_u8[:rows].copy_(self._pin_u8[:rows], non_blocking=self.cuda)
        self._dev_i16[:rows].copy_(self._pin_i16[:rows], non_blocking=self.cuda)
        self._dev_legal[:rows].copy_(self._pin_legal[:rows], non_blocking=self.cuda)
        return self._dev_u8[:rows], self._dev_i16[:rows], self._dev_legal[:rows]

    def _stage_sample_params(
        self,
        temp: float | np.ndarray,
        clip: float | np.ndarray,
        n: int,
        pad_to: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = pad_to if (pad_to is not None and pad_to > n) else n
        if np.ndim(temp) == 0:
            self._pin_temp[:rows].fill_(float(temp))
        else:
            self._pin_temp[:n, 0].copy_(
                torch.from_numpy(np.ascontiguousarray(temp, dtype=np.float32))
            )
            if rows > n:
                self._pin_temp[n:rows] = self._pin_temp[:1]
        if np.ndim(clip) == 0:
            self._pin_clip[:rows].fill_(float(clip))
        else:
            self._pin_clip[:n, 0].copy_(
                torch.from_numpy(np.ascontiguousarray(clip, dtype=np.float32))
            )
            if rows > n:
                self._pin_clip[n:rows] = self._pin_clip[:1]
        self._dev_temp[:rows].copy_(self._pin_temp[:rows], non_blocking=self.cuda)
        self._dev_clip[:rows].copy_(self._pin_clip[:rows], non_blocking=self.cuda)
        return self._dev_temp[:rows], self._dev_clip[:rows]

    def _run_sample_graph(self, rows: int) -> torch.Tensor:
        entry = self._sample_graphs.get(rows)
        if entry is None:
            out_buf = torch.empty((rows,), dtype=torch.uint8, device=self.dev)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(3):
                    self._sample_fn(
                        self._dev_u8[:rows],
                        self._dev_i16[:rows],
                        self._dev_legal[:rows],
                        self._dev_temp[:rows],
                        self._dev_clip[:rows],
                    )
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with (
                torch.cuda.graph(
                    g, pool=self._graph_pool, capture_error_mode="thread_local"
                ),
                torch.no_grad(),
            ):
                out_buf.copy_(
                    self._sample_fn(
                        self._dev_u8[:rows],
                        self._dev_i16[:rows],
                        self._dev_legal[:rows],
                        self._dev_temp[:rows],
                        self._dev_clip[:rows],
                    )
                )
            self._sample_graphs[rows] = (g, out_buf)
            entry = (g, out_buf)
        g, out_buf = entry
        g.replay()
        return out_buf

    def _run_value_graph(self, rows: int) -> torch.Tensor:
        entry = self._value_graphs.get(rows)
        if entry is None:
            out_buf = torch.empty((rows,), dtype=torch.float32, device=self.dev)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(3):
                    self._value_fn(
                        self._dev_u8[:rows],
                        self._dev_i16[:rows],
                        self._dev_legal[:rows],
                    )
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with (
                torch.cuda.graph(
                    g, pool=self._graph_pool, capture_error_mode="thread_local"
                ),
                torch.no_grad(),
            ):
                out_buf.copy_(
                    self._value_fn(
                        self._dev_u8[:rows],
                        self._dev_i16[:rows],
                        self._dev_legal[:rows],
                    )
                )
            self._value_graphs[rows] = (g, out_buf)
            entry = (g, out_buf)
        g, out_buf = entry
        g.replay()
        return out_buf

    @torch.no_grad()
    def eval_policy_logp(
        self, u8: np.ndarray, i16: np.ndarray, legal: np.ndarray
    ) -> np.ndarray:
        """Returns NaN-safe `safe_logp` `[D, 9]` float32 numpy array."""
        D = len(u8)
        if D == 0:
            return np.zeros((0, ACTIONS), dtype=np.float32)
        t0 = time.perf_counter()
        out = np.empty((D, ACTIONS), dtype=np.float32)
        step = self.act_rows
        for i in range(0, D, step):
            sl = slice(i, min(i + step, D))
            n = sl.stop - sl.start
            u, x, m = self._stage_inputs(u8[sl], i16[sl], legal[sl])
            safe_lp, _ = self._policy_fn(u, x, m)
            self._pin_lp[:n].copy_(safe_lp, non_blocking=self.cuda)
            if self.cuda:
                torch.cuda.current_stream().synchronize()
            out[sl] = self._pin_lp[:n].numpy()
            self.stats["policy_batches"] += 1
        self.stats["policy_infs"] += D
        self.times["gpu_policy"] += time.perf_counter() - t0
        return out

    @torch.no_grad()
    def sample_actions(
        self,
        u8: np.ndarray,
        i16: np.ndarray,
        legal: np.ndarray,
        *,
        greedy: bool = False,
        clip: float | np.ndarray = 0.0,
        temp: float | np.ndarray = 1.0,
    ) -> np.ndarray:
        """Returns sampled (or greedy) fixed action indices `[D]` uint8 in `0..8`.

        `temp` is applied before `clip`; both may be scalars or `[D]` float arrays.
        """
        D = len(u8)
        if D == 0:
            return np.zeros((0,), dtype=np.uint8)
        t0 = time.perf_counter()
        out = np.empty((D,), dtype=np.uint8)
        step = self.act_rows
        temp_arr = None if np.ndim(temp) == 0 else np.asarray(temp, dtype=np.float32)
        clip_arr = None if np.ndim(clip) == 0 else np.asarray(clip, dtype=np.float32)
        for i in range(0, D, step):
            sl = slice(i, min(i + step, D))
            n = sl.stop - sl.start
            t_sl = temp if temp_arr is None else temp_arr[sl]
            c_sl = clip if clip_arr is None else clip_arr[sl]
            if greedy:
                u, x, m = self._stage_inputs(u8[sl], i16[sl], legal[sl])
                safe_lp, _ = self._policy_fn(u, x, m)
                picks = (
                    safe_lp.masked_fill(~m, float("-inf"))
                    .argmax(dim=-1)
                    .to(torch.uint8)
                )
            elif self.graphs:
                rows = self._bucket(n)
                self._stage_inputs(u8[sl], i16[sl], legal[sl], pad_to=rows)
                self._stage_sample_params(t_sl, c_sl, n, pad_to=rows)
                picks = self._run_sample_graph(rows)[:n]
            else:
                u, x, m = self._stage_inputs(u8[sl], i16[sl], legal[sl])
                t_dev, c_dev = self._stage_sample_params(t_sl, c_sl, n)
                picks = self._sample_fn(u, x, m, t_dev, c_dev)
            self._pin_pick[:n].copy_(picks, non_blocking=self.cuda)
            if self.cuda:
                torch.cuda.current_stream().synchronize()
            out[sl] = self._pin_pick[:n].numpy()
            self.stats["policy_batches"] += 1
        self.stats["policy_infs"] += D
        self.times["gpu_policy"] += time.perf_counter() - t0
        return out

    @torch.no_grad()
    def eval_values(
        self, u8: np.ndarray, i16: np.ndarray, legal: np.ndarray
    ) -> np.ndarray:
        """Returns `P(win) - P(loss)` `[D]` float32 numpy array using `value_only=True`."""
        D = len(u8)
        if D == 0:
            return np.zeros((0,), dtype=np.float32)
        t0 = time.perf_counter()
        out = np.empty((D,), dtype=np.float32)
        step = self.act_rows
        for i in range(0, D, step):
            sl = slice(i, min(i + step, D))
            n = sl.stop - sl.start
            if self.graphs:
                rows = self._bucket(n)
                self._stage_inputs(u8[sl], i16[sl], legal[sl], pad_to=rows)
                vals = self._run_value_graph(rows)[:n]
            else:
                u, x, m = self._stage_inputs(u8[sl], i16[sl], legal[sl])
                vals = self._value_fn(u, x, m)
            self._pin_val[:n].copy_(vals, non_blocking=self.cuda)
            if self.cuda:
                torch.cuda.current_stream().synchronize()
            out[sl] = self._pin_val[:n].numpy()
            self.stats["value_batches"] += 1
        self.stats["value_infs"] += D
        self.times["gpu_value"] += time.perf_counter() - t0
        return out


# ---------------------------------------------------------------------------
# Unified SearchSpec & step-based SearchState for heterogeneous GPU pooling
# ---------------------------------------------------------------------------

VALID_METHODS = ("plain", "mmd_team", "mmd_pair", "rd_mat", "rd_samp", "mmd_vanilla")


@dataclass(frozen=True)
class SearchSpec:
    """Canonical parameter specification for any rby5 agent (plain / MMD / RD)."""

    method: str = "mmd_team"
    tier: int = 4000  # nominal inference tier (0 for plain)
    depth: int = 4
    budget: int = 444
    rounds: int = 4
    types_a: int = 3
    types_b: int = 3
    floor: float = 0.25
    shrink: float = 1.0
    # MMD params
    alpha: float = 0.002
    beta: float = 0.02
    foe_beta: float = -1.0  # < 0 => equal to beta
    magnet: str = "attack_switch"
    eta: float = 0.0
    mmd_iters: int = 2000
    mmd_tol: float = 1e-5
    extra: bool = True
    # RD params
    rd_iters: int = 500
    lr: float = 1.0
    lr_decay: float = 1.0
    ix_gamma: float = 0.05
    init_from_net: bool = True
    use_avg: bool = True
    # Vanilla MMD params
    reps: int = 2
    # Sampling shaping (temp applied before clip)
    temp: float = 1.0
    clip: float = 0.0
    rollout_temp: float = 1.0
    rollout_clip: float = 0.0

    def nominal_infs(self) -> int:
        if self.method == "plain":
            return 1
        if self.method == "mmd_vanilla":
            return 1 + self.budget * (2 * self.depth + 1)
        return (self.types_a + self.types_b) + self.budget * (2 * self.depth + 1)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> SearchSpec:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def short_name(self) -> str:
        suf = ""
        if self.temp != 1.0:
            suf += f"_T{self.temp:g}"
        if self.clip > 0.0:
            suf += f"_cl{self.clip:g}"
        if self.method != "plain":
            if self.rollout_temp != 1.0:
                suf += f"_rT{self.rollout_temp:g}"
            if self.rollout_clip > 0.0:
                suf += f"_rcl{self.rollout_clip:g}"
        if self.method == "plain":
            return f"plain{suf}"
        t_str = f"t{self.tier // 1000}k" if self.tier % 1000 == 0 else f"t{self.tier}"
        if self.method == "mmd_vanilla":
            return (
                f"{t_str}_van_d{self.depth}b{self.budget}"
                f"_a{self.alpha:g}_bt{self.beta:g}{suf}"
            )
        base = (
            f"{t_str}_{self.method}_d{self.depth}r{self.rounds}b{self.budget}"
            f"_{self.types_a}x{self.types_b}_fl{self.floor:g}"
        )
        if self.method in ("mmd_team", "mmd_pair"):
            fb = "" if self.foe_beta < 0 else f"_fb{self.foe_beta:g}"
            return f"{base}_sh{self.shrink:g}_a{self.alpha:g}_bt{self.beta:g}{fb}{suf}"
        if self.method == "rd_mat":
            dec = "" if self.lr_decay == 1.0 else f"_dc{self.lr_decay:g}"
            avg = "" if self.use_avg else "_last"
            ini = "" if self.init_from_net else "_unif"
            return (
                f"{base}_sh{self.shrink:g}_it{self.rd_iters}"
                f"_lr{self.lr:g}{dec}{avg}{ini}{suf}"
            )
        # rd_samp
        dec = "" if self.lr_decay == 1.0 else f"_dc{self.lr_decay:g}"
        avg = "" if self.use_avg else "_last"
        return f"{base}_lr{self.lr:g}_ix{self.ix_gamma:g}{dec}{avg}{suf}"


def budget_for_tier(
    tier: int, depth: int, types_a: int = 3, types_b: int = 3, rounds: int = 4
) -> int:
    """Computes `budget` so nominal `(types_a + types_b) + budget * (2 * depth + 1) ≈ tier`."""
    per_rollout = 2 * max(1, depth) + 1
    rem = max(per_rollout, int(tier) - (types_a + types_b))
    b = max(1, round(rem / per_rollout))
    return max(b, max(rounds, 8))


def _magnet_logp_np(legal: np.ndarray, kind: str = "attack_switch") -> np.ndarray:
    t = torch.from_numpy(np.ascontiguousarray(legal.astype(bool)))
    return magnet_safe_logp(t, kind).numpy().astype(np.float64)


def _sample_from_probs(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Vectorized categorical sampling from `[D, 9]` probabilities."""
    cdf = np.cumsum(probs, axis=-1)
    cdf[:, -1] = 1.0
    u = rng.random((len(probs), 1))
    return np.argmax(u < cdf, axis=-1).astype(np.uint8)


class SearchBatchState:
    """Step-based state machine for one search call (plain, joint MMD/RD, or vanilla MMD).

    Decouples C++ rollout stepping & NumPy solving from GPU inference so a
    central loop can batch many heterogeneous `SearchBatchState`s together on
    one compiled `Rby5Evaluator`.
    """

    def __init__(
        self,
        spec: SearchSpec,
        rollouts_engine,
        seed: int = 0,
        greedy: bool = False,
    ):
        self.spec = spec
        self.r = rollouts_engine
        self.rng = np.random.default_rng(seed)
        self.greedy = greedy

        self.phase: str = "IDLE"  # IDLE | PLAIN | ROOT_EVAL | ROLLOUT | DONE
        self.D: int = 0
        self.picks: np.ndarray | None = None
        self.root_legal: np.ndarray | None = None
        self.infs_policy: int = 0
        self.infs_value: int = 0
        self.t_sample: float = 0.0
        self.t_rollout_cpp: float = 0.0
        self.t_solve: float = 0.0

        # Active state
        self._plain_obs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._root_dec: np.ndarray | None = None
        self._root_lay: dict | None = None
        self._roots: list[dict] = []
        self._round_budgets: list[int] = []
        self._rd: int = 0
        self._step_lr: float = 1.0
        self._samp_s1: list[np.ndarray] = []
        self._samp_s2: list[np.ndarray] = []
        self._roll_out: dict | None = None
        self._seed: int = 0
        self._vanilla_root_obs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._vanilla_root_lp: np.ndarray | None = None

    def start_rby5_selfplay(
        self,
        env,
        obs: dict[str, np.ndarray],
        rows: np.ndarray,
        seed: int | None = None,
    ) -> None:
        rows = np.asarray(rows, np.int64)
        self.D = len(rows)
        self.infs_policy = 0
        self.infs_value = 0
        self.t_sample = 0.0
        self.t_rollout_cpp = 0.0
        self.t_solve = 0.0
        self.picks = None
        if self.D == 0:
            self.picks = np.zeros(0, dtype=np.uint8)
            self.phase = "DONE"
            return

        u8 = np.ascontiguousarray(obs["u8"][rows])
        i16 = np.ascontiguousarray(obs["i16"][rows])
        legal = np.ascontiguousarray(obs["legal"][rows])
        self.root_legal = legal
        s = self.spec
        self._seed = int(self.rng.integers(1 << 62)) if seed is None else int(seed)

        if s.method == "plain":
            self._plain_obs = (u8, i16, legal)
            self.phase = "PLAIN"
            return

        bt = obs["battle"][rows].astype(np.int64)
        pl = obs["player"][rows].astype(np.int64)
        t0 = time.perf_counter()
        self.r.clear()
        if s.method == "mmd_vanilla":
            n_acts = legal.sum(axis=1)
            for i in range(self.D):
                worlds = max(1, s.budget // max(1, s.reps * int(n_acts[i])))
                self.r.add_rby5_selfplay(
                    env,
                    int(bt[i]),
                    int(pl[i]),
                    worlds,
                    s.reps,
                    s.depth,
                    self._seed + i,
                    False,
                )
            self.t_sample += time.perf_counter() - t0
            self._vanilla_root_obs = (u8, i16, legal)
            self.phase = "ROOT_EVAL"
            return

        for i in range(self.D):
            self.r.add_joint_rby5_selfplay(
                env,
                int(bt[i]),
                int(pl[i]),
                s.types_a,
                s.types_b,
                s.depth,
                self._seed + i,
                False,
            )
        self._root_lay = self.r.joint_layout()
        self.t_sample += time.perf_counter() - t0
        self._root_dec = np.flatnonzero(self._root_lay["decides"] > 0)
        if len(self._root_dec):
            self.phase = "ROOT_EVAL"
        else:
            self._finish_root_eval(np.zeros((0, ACTIONS), dtype=np.float32))

    # --- Pending GPU requests ---

    def wants_policy_logp(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if self.phase != "ROOT_EVAL":
            return None
        if self.spec.method == "mmd_vanilla":
            return self._vanilla_root_obs
        dec = self._root_dec
        lay = self._root_lay
        return (
            np.ascontiguousarray(lay["u8"][dec]),
            np.ascontiguousarray(lay["i16"][dec]),
            np.ascontiguousarray(lay["legal"][dec]),
        )

    def wants_policy_sample(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if self.phase == "PLAIN":
            return self._plain_obs
        if self.phase == "ROLLOUT" and self._roll_out is not None:
            act_idx = np.flatnonzero(self._roll_out["leaf"] == 0)
            if len(act_idx):
                return (
                    np.ascontiguousarray(self._roll_out["u8"][act_idx]),
                    np.ascontiguousarray(self._roll_out["i16"][act_idx]),
                    np.ascontiguousarray(self._roll_out["legal"][act_idx]),
                )
        return None

    def wants_leaf_value(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if self.phase == "ROLLOUT" and self._roll_out is not None:
            leaf_idx = np.flatnonzero(self._roll_out["leaf"] != 0)
            if len(leaf_idx):
                return (
                    np.ascontiguousarray(self._roll_out["u8"][leaf_idx]),
                    np.ascontiguousarray(self._roll_out["i16"][leaf_idx]),
                    np.ascontiguousarray(self._roll_out["legal"][leaf_idx]),
                )
        return None

    # --- Feed GPU results & advance C++ / NumPy ---

    def feed_policy_logp(self, safe_lp: np.ndarray) -> None:
        assert self.phase == "ROOT_EVAL"
        self.infs_policy += len(safe_lp)
        if self.spec.method == "mmd_vanilla":
            self._vanilla_root_lp = safe_lp.astype(np.float64)
            t0 = time.perf_counter()
            self._roll_out = self.r.start(self._seed)
            self.t_rollout_cpp += time.perf_counter() - t0
            if len(self._roll_out["leaf"]):
                self.phase = "ROLLOUT"
            else:
                self._finish_vanilla()
            return
        self._finish_root_eval(safe_lp)

    def feed_plain_picks(self, picks: np.ndarray) -> None:
        assert self.phase == "PLAIN"
        self.infs_policy += len(picks)
        self.picks = picks.astype(np.uint8)
        self._plain_obs = None
        self.phase = "DONE"

    def feed_rollout(
        self, act_picks: np.ndarray | None, leaf_vals: np.ndarray | None
    ) -> None:
        assert self.phase == "ROLLOUT" and self._roll_out is not None
        out = self._roll_out
        n = len(out["leaf"])
        picks = np.zeros(n, dtype=np.uint8)
        values = np.zeros(n, dtype=np.float32)
        leaf_idx = np.flatnonzero(out["leaf"] != 0)
        act_idx = np.flatnonzero(out["leaf"] == 0)
        if len(leaf_idx):
            assert leaf_vals is not None
            self.infs_value += len(leaf_idx)
            values[leaf_idx] = leaf_vals.astype(np.float32)
        if len(act_idx):
            assert act_picks is not None
            self.infs_policy += len(act_idx)
            picks[act_idx] = act_picks.astype(np.uint8)

        t0 = time.perf_counter()
        self._roll_out = self.r.step(picks, values)
        self.t_rollout_cpp += time.perf_counter() - t0

        if len(self._roll_out["leaf"]) == 0:
            if self.spec.method == "mmd_vanilla":
                self._finish_vanilla()
            else:
                self._finish_joint_round()

    # --- Internal transitions ---

    def _finish_vanilla(self) -> None:
        t0 = time.perf_counter()
        s = self.spec
        lam = s.alpha + s.beta
        rho = _magnet_logp_np(self.root_legal, s.magnet)
        picks = np.zeros(self.D, dtype=np.uint8)
        for i in range(self.D):
            q = self.r.q(i)
            x = (q + s.alpha * rho[i] + s.beta * self._vanilla_root_lp[i]) / lam
            p = _softmax_masked(x, self.root_legal[i])
            p = apply_temp_clip_np(p, self.root_legal[i], s.clip, temp=s.temp)
            if self.greedy:
                picks[i] = int(np.where(self.root_legal[i], x, -np.inf).argmax())
            else:
                picks[i] = int(_sample_from_probs(p[None], self.rng)[0])
        self.t_solve += time.perf_counter() - t0
        self.picks = picks
        self.phase = "DONE"

    def _finish_root_eval(self, dec_lp: np.ndarray) -> None:
        t0 = time.perf_counter()
        s = self.spec
        lay = self._root_lay
        Y = len(lay["n_actions"])
        first = lay["first"].astype(np.int64)
        na = lay["a"].astype(np.int64)
        nb = lay["b"].astype(np.int64)

        legal_np = lay["legal"].astype(bool).copy()
        waits = lay["waits"].astype(bool)
        if waits.any():
            legal_np[waits, :] = False
            legal_np[waits, 0] = True

        lp_full = np.zeros((Y, ACTIONS), dtype=np.float64)
        if len(self._root_dec):
            lp_full[self._root_dec] = dec_lp.astype(np.float64)

        is_mmd = s.method in ("mmd_team", "mmd_pair")
        if is_mmd:
            lp_np = np.where(legal_np, lp_full, -1e9)
            rho_np = np.where(legal_np, _magnet_logp_np(legal_np, s.magnet), -1e9)
            beta2 = s.beta if s.foe_beta < 0 else s.foe_beta
            lam1, lam2 = s.alpha + s.beta, s.alpha + beta2
        else:
            lp_np = np.where(legal_np, lp_full, -np.inf)

        self._roots = []
        for i in range(self.D):
            A, B = int(na[i]), int(nb[i])
            ya = first[i] + np.arange(A)
            yb = first[i] + A + np.arange(B)
            g1, g2 = legal_np[ya], legal_np[yb]
            if is_mmd:
                m1 = (s.alpha * rho_np[ya] + s.beta * lp_np[ya]) / lam1
                m2 = (s.alpha * rho_np[yb] + beta2 * lp_np[yb]) / lam2
                self._roots.append(
                    dict(
                        A=A,
                        B=B,
                        m1=m1,
                        m2=m2,
                        g1=g1,
                        g2=g2,
                        total=np.zeros((A, B, ACTIONS, ACTIONS)),
                        count=np.zeros((A, B, ACTIONS, ACTIONS)),
                        l1=None,
                        l2=None,
                        q1=np.zeros(ACTIONS, dtype=np.float64),
                    )
                )
            else:
                init1 = lp_np[ya] if s.init_from_net else np.where(g1, 0.0, -np.inf)
                init2 = lp_np[yb] if s.init_from_net else np.where(g2, 0.0, -np.inf)
                p1_init = _softmax_masked(init1, g1)
                p2_init = _softmax_masked(init2, g2)
                self._roots.append(
                    dict(
                        A=A,
                        B=B,
                        g1=g1,
                        g2=g2,
                        init1=init1,
                        init2=init2,
                        total=np.zeros((A, B, ACTIONS, ACTIONS)),
                        count=np.zeros((A, B, ACTIONS, ACTIONS)),
                        l1=init1.copy(),
                        l2=init2.copy(),
                        p1=p1_init.copy(),
                        p2=p2_init.copy(),
                        p1_sum=np.zeros_like(p1_init),
                        p2_sum=np.zeros_like(p2_init),
                        q1=np.zeros(ACTIONS, dtype=np.float64),
                    )
                )

        self._round_budgets = round_budgets(s.budget, s.rounds)
        self._rd = 0
        self._step_lr = float(s.lr)
        self.t_solve += time.perf_counter() - t0
        self._schedule_next_round()

    def _mmd_marginal_probs(self, x: dict, side: int) -> np.ndarray:
        l_key, m_key, g_key = ("l1", "m1", "g1") if side == 0 else ("l2", "m2", "g2")
        if x[l_key] is None:
            return _softmax_masked(x[m_key], x[g_key])
        if self.spec.method == "mmd_team":
            return np.exp(x[l_key][0])
        A, B = x["A"], x["B"]
        p = np.exp(x[l_key]).reshape(A, B, ACTIONS)
        return p.mean(1) if side == 0 else p.mean(0)

    def _schedule_next_round(self) -> None:
        t0 = time.perf_counter()
        s = self.spec
        per_round = self._round_budgets[self._rd]
        is_mmd = s.method in ("mmd_team", "mmd_pair")
        cells = []
        self._samp_s1 = []
        self._samp_s2 = []
        for i, x in enumerate(self._roots):
            if is_mmd:
                p1 = self._mmd_marginal_probs(x, 0)
                p2 = self._mmd_marginal_probs(x, 1)
            else:
                p1, p2 = x["p1"], x["p2"]
            u1 = x["g1"] / np.maximum(x["g1"].sum(-1, keepdims=True), 1.0)
            u2 = x["g2"] / np.maximum(x["g2"].sum(-1, keepdims=True), 1.0)
            s1 = (1.0 - s.floor) * p1 + s.floor * u1
            s2 = (1.0 - s.floor) * p2 + s.floor * u2
            self._samp_s1.append(s1)
            self._samp_s2.append(s2)
            prob = (s1[:, None, :, None] * s2[None, :, None, :]) / (x["A"] * x["B"])
            counts = self.rng.multinomial(
                per_round, prob.reshape(-1) / prob.sum()
            ).reshape(prob.shape)
            for a, b, ci, cj in zip(*np.nonzero(counts)):
                cells.append((i, a, b, ci, cj, int(counts[a, b, ci, cj])))
        self.t_solve += time.perf_counter() - t0

        t1 = time.perf_counter()
        self.r.clear_rollouts()
        self.r.schedule(np.array(cells, np.int64).reshape(-1, 6))
        self._roll_out = self.r.start(self._seed + 1 + self._rd)
        self.t_rollout_cpp += time.perf_counter() - t1

        if len(self._roll_out["leaf"]):
            self.phase = "ROLLOUT"
        else:
            self._finish_joint_round()

    def _finish_joint_round(self) -> None:
        t0 = time.perf_counter()
        s = self.spec
        vals = self.r.joint_values()
        is_mmd = s.method in ("mmd_team", "mmd_pair")

        for i, x in enumerate(self._roots):
            m = vals["root"] == i
            a_idx = vals["a"][m]
            b_idx = vals["b"][m]
            ci_idx = vals["action"][m]
            cj_idx = vals["foe_action"][m]
            v_arr = vals["value"][m].astype(np.float64)

            if is_mmd or s.method == "rd_mat":
                np.add.at(x["total"], (a_idx, b_idx, ci_idx, cj_idx), v_arr)
                np.add.at(x["count"], (a_idx, b_idx, ci_idx, cj_idx), 1)
            else:
                A, B = x["A"], x["B"]
                s1, s2 = self._samp_s1[i], self._samp_s2[i]
                p1 = _softmax_masked(x["l1"], x["g1"])
                p2 = _softmax_masked(x["l2"], x["g2"])
                x["p1_sum"] += p1
                x["p2_sum"] += p2

                q1_hat = np.zeros((A, ACTIONS), dtype=np.float64)
                n1_type = np.zeros(A, dtype=np.float64)
                w_opp = p2[b_idx, cj_idx] / np.maximum(s2[b_idx, cj_idx], 1e-12)
                iw1 = (v_arr * w_opp) / (s1[a_idx, ci_idx] + s.ix_gamma)
                np.add.at(q1_hat, (a_idx, ci_idx), iw1)
                np.add.at(n1_type, a_idx, 1.0)
                q1_hat /= np.maximum(n1_type[:, None], 1.0)

                q2_hat = np.zeros((B, ACTIONS), dtype=np.float64)
                n2_type = np.zeros(B, dtype=np.float64)
                w_own = p1[a_idx, ci_idx] / np.maximum(s1[a_idx, ci_idx], 1e-12)
                iw2 = (-v_arr * w_own) / (s2[b_idx, cj_idx] + s.ix_gamma)
                np.add.at(q2_hat, (b_idx, cj_idx), iw2)
                np.add.at(n2_type, b_idx, 1.0)
                q2_hat /= np.maximum(n2_type[:, None], 1.0)

                adv1 = q1_hat - (p1 * q1_hat).sum(axis=-1, keepdims=True)
                adv2 = q2_hat - (p2 * q2_hat).sum(axis=-1, keepdims=True)
                x["l1"] = np.where(x["g1"], x["l1"] + self._step_lr * adv1, -np.inf)
                x["l2"] = np.where(x["g2"], x["l2"] + self._step_lr * adv2, -np.inf)
                x["p1"] = _softmax_masked(x["l1"], x["g1"])
                x["p2"] = _softmax_masked(x["l2"], x["g2"])
                x["q1"] = q1_hat[0]

        if is_mmd:
            beta2 = s.beta if s.foe_beta < 0 else s.foe_beta
            solve_mmd_roots(
                self._roots,
                s.alpha + s.beta,
                s.alpha + beta2,
                joint_mode="per_type" if s.method == "mmd_team" else "per_pair",
                shrink=s.shrink,
                eta=s.eta,
                mmd_iters=s.mmd_iters,
                mmd_tol=s.mmd_tol,
                extra=s.extra,
            )
        elif s.method == "rd_mat":
            solve_rd_matrix_roots(
                self._roots,
                shrink=s.shrink,
                rd_iters=s.rd_iters,
                lr=s.lr,
                lr_decay=s.lr_decay,
                use_avg=s.use_avg,
            )

        self._step_lr *= s.lr_decay
        self._rd += 1
        self.t_solve += time.perf_counter() - t0

        if self._rd < len(self._round_budgets):
            self._schedule_next_round()
            return

        # Final picks for A0
        t2 = time.perf_counter()
        probs = np.zeros((self.D, ACTIONS), dtype=np.float64)
        for i, x in enumerate(self._roots):
            if is_mmd:
                p_out = self._mmd_marginal_probs(x, 0)[0]
            elif s.method == "rd_samp" and s.use_avg:
                p_out = x["p1_sum"][0] / len(self._round_budgets)
            else:
                p_out = x["p1"][0]
            p_out = np.where(self.root_legal[i], np.maximum(p_out, 0.0), 0.0)
            tot = p_out.sum()
            if tot > 0:
                probs[i] = p_out / tot
            else:
                probs[i] = self.root_legal[i] / np.maximum(
                    self.root_legal[i].sum(), 1.0
                )
        probs = apply_temp_clip_np(probs, self.root_legal, s.clip, temp=s.temp)
        if self.greedy:
            self.picks = (
                np.where(self.root_legal, probs, -1.0).argmax(axis=-1).astype(np.uint8)
            )
        else:
            self.picks = _sample_from_probs(probs, self.rng)
        self.t_solve += time.perf_counter() - t2
        self.phase = "DONE"


def run_pooled_gpu_eval(
    states: list[SearchBatchState], evaluator: Rby5Evaluator
) -> dict | None:
    """Runs ONLY the GPU forward passes for all pending `states` (no CPU stepping).

    Pair with `apply_pooled_gpu_results` on a worker thread to overlap CPU
    rollout stepping / NumPy RD solves with the next group's GPU batch.
    """
    logp_items: list[tuple[SearchBatchState, np.ndarray, np.ndarray, np.ndarray]] = []
    samp_items: list[
        tuple[SearchBatchState, str, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    leaf_items: list[tuple[SearchBatchState, np.ndarray, np.ndarray, np.ndarray]] = []

    for st in states:
        if st.phase in ("IDLE", "DONE"):
            continue
        req_lp = st.wants_policy_logp()
        if req_lp is not None:
            logp_items.append((st, *req_lp))
            continue
        req_s = st.wants_policy_sample()
        if req_s is not None:
            samp_items.append((st, st.phase, *req_s))
        req_v = st.wants_leaf_value()
        if req_v is not None:
            leaf_items.append((st, *req_v))

    if not logp_items and not samp_items and not leaf_items:
        return None

    logp_out: list[tuple[SearchBatchState, np.ndarray]] = []
    if logp_items:
        u8 = np.concatenate([x[1] for x in logp_items], axis=0)
        i16 = np.concatenate([x[2] for x in logp_items], axis=0)
        leg = np.concatenate([x[3] for x in logp_items], axis=0)
        lps = evaluator.eval_policy_logp(u8, i16, leg)
        off = 0
        for st, u, _, _ in logp_items:
            n = len(u)
            logp_out.append((st, lps[off : off + n]))
            off += n

    plain_out: list[tuple[SearchBatchState, np.ndarray]] = []
    roll_picks: dict[int, np.ndarray] = {}
    if samp_items:
        u8 = np.concatenate([x[2] for x in samp_items], axis=0)
        i16 = np.concatenate([x[3] for x in samp_items], axis=0)
        leg = np.concatenate([x[4] for x in samp_items], axis=0)
        temps = np.concatenate(
            [
                np.full(
                    len(u),
                    (
                        (0.0 if st.greedy else st.spec.temp)
                        if ph == "PLAIN"
                        else st.spec.rollout_temp
                    ),
                    dtype=np.float32,
                )
                for st, ph, u, _, _ in samp_items
            ],
            axis=0,
        )
        clips = np.concatenate(
            [
                np.full(
                    len(u),
                    st.spec.clip if ph == "PLAIN" else st.spec.rollout_clip,
                    dtype=np.float32,
                )
                for st, ph, u, _, _ in samp_items
            ],
            axis=0,
        )
        picks = evaluator.sample_actions(
            u8, i16, leg, greedy=False, clip=clips, temp=temps
        )
        off = 0
        for st, ph, u, _, _ in samp_items:
            n = len(u)
            sl = picks[off : off + n]
            off += n
            if ph == "PLAIN":
                plain_out.append((st, sl))
            else:
                roll_picks[id(st)] = sl

    roll_vals: dict[int, np.ndarray] = {}
    if leaf_items:
        u8 = np.concatenate([x[1] for x in leaf_items], axis=0)
        i16 = np.concatenate([x[2] for x in leaf_items], axis=0)
        leg = np.concatenate([x[3] for x in leaf_items], axis=0)
        vals = evaluator.eval_values(u8, i16, leg)
        off = 0
        for st, u, _, _ in leaf_items:
            n = len(u)
            roll_vals[id(st)] = vals[off : off + n]
            off += n

    return {
        "states": states,
        "logp_out": logp_out,
        "plain_out": plain_out,
        "roll_picks": roll_picks,
        "roll_vals": roll_vals,
    }


def apply_pooled_gpu_results(res: dict | None) -> bool:
    """Applies GPU outputs to `SearchBatchState`s (CPU-only: C++ rollouts + RD/MMD solve)."""
    if res is None:
        return False
    for st, lp in res["logp_out"]:
        st.feed_policy_logp(lp)
    for st, sl in res["plain_out"]:
        st.feed_plain_picks(sl)
    roll_picks = res["roll_picks"]
    roll_vals = res["roll_vals"]
    fed_ids = set(roll_picks) | set(roll_vals)
    if fed_ids:
        seen = set()
        for st in res["states"]:
            sid = id(st)
            if sid in fed_ids and sid not in seen:
                seen.add(sid)
                st.feed_rollout(roll_picks.get(sid), roll_vals.get(sid))
    return True


def run_pooled_gpu_tick(
    states: list[SearchBatchState], evaluator: Rby5Evaluator
) -> bool:
    """Executes ONE unified GPU batch across all active `SearchBatchState`s.

    Merges all pending root policy evals, all pending rollout/plain policy
    samples, and all pending leaf value evals across heterogeneous configs into
    at most one batched GPU call per kind. Returns True if any work was done.
    """
    return apply_pooled_gpu_results(run_pooled_gpu_eval(states, evaluator))
