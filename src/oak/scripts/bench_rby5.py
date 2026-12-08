"""Pre-train benchmark & invariant verifier for rby5 (docs/rby5-spec.md).

Runs on the 4090 box (or CPU for quick smoke checks):
  python -m oak.scripts.bench_rby5
  python -m oak.scripts.bench_rby5 --sizes rby5,rby5_alt --batches 1,64,2048,8192
  python -m oak.scripts.bench_rby5 --device cpu --sizes rby5_tiny --batches 1,8 --no-compile
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F

from oak.nn.rby5 import (
    ACTIONS,
    I16_ACTIVE,
    I16_ACTIVE_STRIDE,
    I16_FIELDS,
    I16_MON_HP,
    I16_MON_HP_STRIDE,
    I16_MOVES,
    I16_MOVE_STRIDE,
    I16_OUR_PRIV,
    I16_OUR_PRIV_STRIDE,
    MOVES_N,
    SPECIES_N,
    STATUS_N,
    TYPES_N,
    U8_ACTIVE,
    U8_ACTIVE_STRIDE,
    U8_FIELD,
    U8_FIELDS,
    U8_MONS,
    U8_MON_STRIDE,
    U8_MOVES,
    U8_MOVE_STRIDE,
    Rby5Net,
    magnet_safe_logp,
    make_net,
    param_breakdown,
    rollout_q_stats,
    safe_policy_probs,
)


def make_synthetic_batch(
    batch_size: int, device: torch.device, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Valid in-range synthetic `(u8, i16, legal_mask)` inputs for benchmarking."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    u8 = torch.zeros((batch_size, U8_FIELDS), dtype=torch.uint8)
    i16 = torch.zeros((batch_size, I16_FIELDS), dtype=torch.int16)

    # [FIELD]
    u8[:, U8_FIELD : U8_FIELD + 4] = torch.randint(
        0, MOVES_N - 1, (batch_size, 4), generator=g, dtype=torch.uint8
    )
    u8[:, U8_FIELD + 4] = torch.randint(
        0, 256, (batch_size,), generator=g, dtype=torch.uint8
    )
    u8[:, U8_FIELD + 5] = torch.randint(
        0, 4, (batch_size,), generator=g, dtype=torch.uint8
    )
    u8[:, U8_FIELD + 6] = torch.randint(
        0, 25, (batch_size,), generator=g, dtype=torch.uint8
    )
    i16[:, 0] = torch.randint(1, 300, (batch_size,), generator=g, dtype=torch.int16)
    i16[:, 1] = torch.randint(0, 400, (batch_size,), generator=g, dtype=torch.int16)
    i16[:, 2:6] = torch.randint(0, 500, (batch_size, 4), generator=g, dtype=torch.int16)

    # our_moves[0..3]
    for s in range(4):
        off = U8_MOVES + s * U8_MOVE_STRIDE
        u8[:, off] = torch.randint(
            1, MOVES_N - 1, (batch_size,), generator=g, dtype=torch.uint8
        )
        u8[:, off + 1] = torch.randint(
            0, 33, (batch_size,), generator=g, dtype=torch.uint8
        )
        u8[:, off + 2] = 32
        u8[:, off + 3] = torch.randint(
            0, 32, (batch_size,), generator=g, dtype=torch.uint8
        )
        ioff = I16_MOVES + s * I16_MOVE_STRIDE
        i16[:, ioff : ioff + 3] = torch.randint(
            0, 1200, (batch_size, 3), generator=g, dtype=torch.int16
        )
        i16[:, ioff + 3 : ioff + 7] = torch.randint(
            0, 257, (batch_size, 4), generator=g, dtype=torch.int16
        )
        i16[:, ioff + 7] = torch.randint(
            0, 17, (batch_size,), generator=g, dtype=torch.int16
        )
        i16[:, ioff + 8] = torch.randint(
            -1, 2, (batch_size,), generator=g, dtype=torch.int16
        )
        i16[:, ioff + 9 : ioff + 11] = torch.randint(
            0, 1000, (batch_size, 2), generator=g, dtype=torch.int16
        )

    # our_mons[0..5] & foe_mons[0..5]
    for m in range(12):
        off = U8_MONS + m * U8_MON_STRIDE
        u8[:, off] = torch.randint(
            1, SPECIES_N, (batch_size,), generator=g, dtype=torch.uint8
        )
        u8[:, off + 1] = torch.randint(
            0, STATUS_N, (batch_size,), generator=g, dtype=torch.uint8
        )
        u8[:, off + 2] = 100
        on_field = 1 if m in (0, 6) else 0
        u8[:, off + 3] = 1 | (on_field << 1) | (1 << 2) | (1 << 3) | (1 << 4)
        u8[:, off + 4 : off + 8] = torch.randint(
            1, MOVES_N - 1, (batch_size, 4), generator=g, dtype=torch.uint8
        )
        u8[:, off + 8 : off + 12] = torch.randint(
            0, 33, (batch_size, 4), generator=g, dtype=torch.uint8
        )
        u8[:, off + 12 : off + 16] = 32 | 0x80
        hoff = I16_MON_HP + m * I16_MON_HP_STRIDE
        i16[:, hoff] = torch.randint(
            1, 400, (batch_size,), generator=g, dtype=torch.int16
        )
        i16[:, hoff + 1] = 400

    for m in range(6):
        poff = I16_OUR_PRIV + m * I16_OUR_PRIV_STRIDE
        i16[:, poff] = torch.randint(
            1, 400, (batch_size,), generator=g, dtype=torch.int16
        )
        i16[:, poff + 1 : poff + 5] = torch.randint(
            100, 400, (batch_size, 4), generator=g, dtype=torch.int16
        )
        i16[:, poff + 5] = torch.randint(
            0, 1000, (batch_size,), generator=g, dtype=torch.int16
        )
        i16[:, poff + 6] = torch.randint(
            0, 257, (batch_size,), generator=g, dtype=torch.int16
        )
        i16[:, poff + 7] = torch.randint(
            0, 1000, (batch_size,), generator=g, dtype=torch.int16
        )
        i16[:, poff + 8] = torch.randint(
            0, 257, (batch_size,), generator=g, dtype=torch.int16
        )
        i16[:, poff + 9] = torch.randint(
            -1, 2, (batch_size,), generator=g, dtype=torch.int16
        )

    # active_part[0..1]
    for s in range(2):
        off = U8_ACTIVE + s * U8_ACTIVE_STRIDE
        u8[:, off] = torch.randint(
            1, SPECIES_N, (batch_size,), generator=g, dtype=torch.uint8
        )
        u8[:, off + 1 : off + 3] = torch.randint(
            1, TYPES_N, (batch_size, 2), generator=g, dtype=torch.uint8
        )
        u8[:, off + 3] = torch.randint(
            0, MOVES_N - 1, (batch_size,), generator=g, dtype=torch.uint8
        )
        u8[:, off + 4 : off + 8] = torch.randint(
            1, MOVES_N - 1, (batch_size, 4), generator=g, dtype=torch.uint8
        )
        u8[:, off + 8 : off + 12] = torch.randint(
            0, 33, (batch_size, 4), generator=g, dtype=torch.uint8
        )
        u8[:, off + 12 : off + 16] = 32
        u8[:, off + 16] = torch.randint(
            0, 5, (batch_size,), generator=g, dtype=torch.uint8
        )
        u8[:, off + 17] = torch.randint(
            0, 6, (batch_size,), generator=g, dtype=torch.uint8
        )
        u8[:, off + 18] = torch.randint(
            0, 4, (batch_size,), generator=g, dtype=torch.uint8
        )
        u8[:, off + 19] = torch.randint(
            0, 9, (batch_size,), generator=g, dtype=torch.uint8
        )

        ioff = I16_ACTIVE + s * I16_ACTIVE_STRIDE
        i16[:, ioff : ioff + 4] = torch.randint(
            100, 500, (batch_size, 4), generator=g, dtype=torch.int16
        )
        i16[:, ioff + 4 : ioff + 10] = torch.randint(
            -6, 7, (batch_size, 6), generator=g, dtype=torch.int16
        )
        i16[:, ioff + 10] = torch.randint(
            -32768, 32768, (batch_size,), generator=g, dtype=torch.int16
        )
        i16[:, ioff + 11] = torch.randint(
            0, 180, (batch_size,), generator=g, dtype=torch.int16
        )
        i16[:, ioff + 12] = torch.randint(
            0, 16, (batch_size,), generator=g, dtype=torch.int16
        )
        i16[:, ioff + 13] = torch.randint(
            0, 500, (batch_size,), generator=g, dtype=torch.int16
        )

    # Legal masks: mix of normal move+switch, forceSwitch, and single-action rows
    legal = torch.rand((batch_size, ACTIONS), generator=g) > 0.35
    if batch_size >= 3:
        legal[0] = torch.tensor(
            [True, False, False, False, False, False, False, False, False]
        )
        legal[1] = torch.tensor(
            [False, False, False, False, True, True, False, True, False]
        )
    empty = ~legal.any(dim=-1)
    legal[empty, 0] = True

    return u8.to(device), i16.to(device), legal.to(device)


def verify_invariants(net: Rby5Net, device: torch.device) -> None:
    """Checks value_only equivalence, permutation equivariance, Q-gather, NaN-safety."""
    net.eval()
    u8, i16, legal = make_synthetic_batch(8, device, seed=123)
    with torch.no_grad():
        pol, val, q_all = net(u8, i16, legal, with_q=True)
        val_fast = net(u8, i16, legal, value_only=True)
        diff_v = (val - val_fast).abs().max().item()
        assert diff_v < 1e-4, f"value_only mismatch: {diff_v}"

        a_t = legal.float().multinomial(1).squeeze(-1)
        _, _, q_taken = net(u8, i16, legal, with_q=True, taken_action=a_t)
        q_ref = q_all[torch.arange(8, device=device), a_t]
        diff_q = (q_taken - q_ref).abs().max().item()
        assert diff_q < 1e-5, f"taken_action Q mismatch: {diff_q}"

        # Permutation equivariance across our_moves[0..3], our_mons[1..5], foe_mons[1..5]
        u8_p, i16_p, legal_p = u8.clone(), i16.clone(), legal.clone()
        pm = torch.tensor([2, 0, 3, 1], device=device)
        pb = torch.tensor([3, 0, 4, 1, 2], device=device)
        pf = torch.tensor([4, 2, 0, 3, 1], device=device)

        # Permute our_moves (clear is_locked_slot so request is unlocked)
        u8[:, U8_MOVES + 3 : U8_MOVES + 16 : U8_MOVE_STRIDE] &= 0xFE
        u8_p[:, U8_MOVES + 3 : U8_MOVES + 16 : U8_MOVE_STRIDE] &= 0xFE
        pol0, val0, q0 = net(u8, i16, legal, with_q=True)

        u8_p[:, U8_MOVES : U8_MOVES + 16] = (
            u8[:, U8_MOVES : U8_MOVES + 16]
            .view(8, 4, U8_MOVE_STRIDE)[:, pm]
            .reshape(8, 16)
        )
        i16_p[:, I16_MOVES : I16_MOVES + 44] = (
            i16[:, I16_MOVES : I16_MOVES + 44]
            .view(8, 4, I16_MOVE_STRIDE)[:, pm]
            .reshape(8, 44)
        )
        legal_p[:, :4] = legal[:, :4][:, pm]

        # Permute our_mons[1..5]
        b_idx = 1 + pb
        u8_p[:, U8_MONS + U8_MON_STRIDE : U8_MONS + 6 * U8_MON_STRIDE] = (
            u8[:, U8_MONS : U8_MONS + 6 * U8_MON_STRIDE]
            .view(8, 6, U8_MON_STRIDE)[:, b_idx]
            .reshape(8, 5 * U8_MON_STRIDE)
        )
        i16_p[
            :, I16_MON_HP + I16_MON_HP_STRIDE : I16_MON_HP + 6 * I16_MON_HP_STRIDE
        ] = (
            i16[:, I16_MON_HP : I16_MON_HP + 6 * I16_MON_HP_STRIDE]
            .view(8, 6, I16_MON_HP_STRIDE)[:, b_idx]
            .reshape(8, 5 * I16_MON_HP_STRIDE)
        )
        i16_p[
            :,
            I16_OUR_PRIV + I16_OUR_PRIV_STRIDE : I16_OUR_PRIV + 6 * I16_OUR_PRIV_STRIDE,
        ] = (
            i16[:, I16_OUR_PRIV : I16_OUR_PRIV + 6 * I16_OUR_PRIV_STRIDE]
            .view(8, 6, I16_OUR_PRIV_STRIDE)[:, b_idx]
            .reshape(8, 5 * I16_OUR_PRIV_STRIDE)
        )
        legal_p[:, 4:] = legal[:, 4:][:, pb]

        # Permute foe_mons[1..5]
        f_idx = 1 + pf
        foe_u8_start = U8_MONS + 6 * U8_MON_STRIDE
        u8_p[:, foe_u8_start + U8_MON_STRIDE : foe_u8_start + 6 * U8_MON_STRIDE] = (
            u8[:, foe_u8_start : foe_u8_start + 6 * U8_MON_STRIDE]
            .view(8, 6, U8_MON_STRIDE)[:, f_idx]
            .reshape(8, 5 * U8_MON_STRIDE)
        )
        foe_hp_start = I16_MON_HP + 6 * I16_MON_HP_STRIDE
        i16_p[
            :, foe_hp_start + I16_MON_HP_STRIDE : foe_hp_start + 6 * I16_MON_HP_STRIDE
        ] = (
            i16[:, foe_hp_start : foe_hp_start + 6 * I16_MON_HP_STRIDE]
            .view(8, 6, I16_MON_HP_STRIDE)[:, f_idx]
            .reshape(8, 5 * I16_MON_HP_STRIDE)
        )

        pol_p, val_p, q_p = net(u8_p, i16_p, legal_p, with_q=True)
        act_perm = torch.cat([pm, 4 + pb])
        pol_exp = pol0[:, act_perm]
        q_exp_perm = q0[:, act_perm]
        assert (val0 - val_p).abs().max().item() < 1e-4, "value not perm-invariant"
        finite_m = legal_p
        assert (
            pol_p[finite_m] - pol_exp[finite_m]
        ).abs().max().item() < 1e-4, "policy not perm-equivariant"
        assert (q_p - q_exp_perm).abs().max().item() < 1e-4, "Q not perm-equivariant"

    # NaN-safety check in full forward + backward (with -inf masking)
    net.train()
    net.zero_grad(set_to_none=True)
    pol, val, q_taken = net(u8, i16, legal, with_q=True, taken_action=a_t)
    logp, safe_logp, p = safe_policy_probs(pol, legal)
    safe_old = safe_logp.detach()
    safe_mag = magnet_safe_logp(legal, "attack_switch")
    ent = -(p * safe_logp).sum(dim=-1).mean()
    kl_data = (p * (safe_logp - safe_old)).sum(dim=-1).mean()
    kl_mag = (p * (safe_logp - safe_mag)).sum(dim=-1).mean()
    ret = torch.full((8, 3), 1 / 3, device=device)
    v_loss = -(ret * F.log_softmax(val, dim=-1)).sum(dim=-1).mean()
    q_loss = F.binary_cross_entropy_with_logits(
        q_taken, torch.full((8,), 0.5, device=device)
    )
    loss = v_loss + q_loss + 0.1 * kl_data + 0.05 * kl_mag - 0.01 * ent
    assert torch.isfinite(loss).all(), f"non-finite loss: {loss}"
    loss.backward()
    for name, param in net.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"non-finite grad in {name}"
    net.zero_grad(set_to_none=True)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_fn(fn, device: torch.device, warmup: int, iters: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    mb = (
        torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        if device.type == "cuda"
        else 0.0
    )
    return ms, mb


def bench_inference(
    size: str,
    batches: list[int],
    device: torch.device,
    amp: bool,
    use_compile: bool,
    warmup: int,
    iters: int,
) -> None:
    print(f"\n=== Inference: {size} ({'compiled' if use_compile else 'eager'}) ===")
    for mode_name, q_head, kwargs in (
        ("actor(noQ)", False, dict(with_q=False)),
        ("actor(+Q)", True, dict(with_q=True)),
        ("value_only", False, dict(value_only=True)),
    ):
        net = make_net(size, q_head=q_head).to(device).eval()
        fn_net = (
            torch.compile(net, mode="max-autotune-no-cudagraphs")
            if use_compile
            else net
        )
        for b in batches:
            u8, i16, legal = make_synthetic_batch(b, device)
            pick = legal.float().multinomial(1).squeeze(-1)

            @torch.no_grad()
            def run():
                with torch.autocast(
                    device.type,
                    dtype=torch.bfloat16,
                    enabled=amp and device.type == "cuda",
                ):
                    out = fn_net(u8, i16, legal, **kwargs)
                if kwargs.get("with_q"):
                    pol, _, q_all = out
                    _, _, p = safe_policy_probs(pol, legal)
                    rollout_q_stats(p, q_all, pick)
                return out

            cur_iters = iters if b <= 2048 else max(10, iters // 2)
            ms, mb = _time_fn(run, device, warmup, cur_iters)
            dec_s = b / (ms / 1000.0)
            print(
                f"  {mode_name:11s} b={b:5d} | {ms:7.3f} ms | {dec_s:10.0f} dec/s | peak={mb:6.1f} MB"
            )


def bench_train(
    size: str,
    batches: list[int],
    device: torch.device,
    amp: bool,
    use_compile: bool,
    warmup: int,
    iters: int,
) -> None:
    print(f"\n=== Train Step: {size} ({'compiled' if use_compile else 'eager'}) ===")
    for with_q in (False, True):
        tag = "train(+Q)" if with_q else "train(noQ)"
        net = make_net(size, q_head=with_q).to(device).train()
        optim = torch.optim.AdamW(
            net.parameters(),
            lr=1e-4,
            **({"fused": True} if device.type == "cuda" else {}),
        )
        for b in batches:
            u8, i16, legal = make_synthetic_batch(b, device)
            a_t = legal.float().multinomial(1).squeeze(-1)
            adv = torch.randn(b, device=device)
            ret = F.softmax(torch.randn(b, 3, device=device), dim=-1)
            q_tgt = torch.rand(b, device=device)
            with torch.no_grad():
                pol0, _ = net(u8, i16, legal)
                _, safe_old, _ = safe_policy_probs(pol0, legal)
            safe_mag = magnet_safe_logp(legal, "attack_switch")

            def step_body(
                u8_, i16_, legal_, a_t_, adv_, ret_, q_tgt_, safe_old_, safe_mag_
            ):
                with torch.autocast(
                    device.type,
                    dtype=torch.bfloat16,
                    enabled=amp and device.type == "cuda",
                ):
                    out = net(
                        u8_,
                        i16_,
                        legal_,
                        with_q=with_q,
                        taken_action=a_t_ if with_q else None,
                    )
                pol, val = out[0], out[1]
                _, safe_logp, p = safe_policy_probs(pol, legal_)
                idx = torch.arange(b, device=device)
                ratio = torch.exp(safe_logp[idx, a_t_] - safe_old_[idx, a_t_])
                clipped = torch.clamp(ratio, 0.8, 1.2)
                pol_loss = -torch.min(adv_ * ratio, adv_ * clipped).mean()
                kl_data = (p * (safe_logp - safe_old_)).sum(dim=-1).mean()
                kl_mag = (p * (safe_logp - safe_mag_)).sum(dim=-1).mean()
                val_loss = -(ret_ * F.log_softmax(val, dim=-1)).sum(dim=-1).mean()
                loss = pol_loss + val_loss + 0.1 * kl_data + 0.05 * kl_mag
                if with_q:
                    loss = loss + F.binary_cross_entropy_with_logits(out[2], q_tgt_)
                return loss

            loss_fn = torch.compile(step_body) if use_compile else step_body

            def run():
                optim.zero_grad(set_to_none=True)
                loss = loss_fn(u8, i16, legal, a_t, adv, ret, q_tgt, safe_old, safe_mag)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.267)
                optim.step()

            ms, mb = _time_fn(run, device, warmup, iters)
            dec_s = b / (ms / 1000.0)
            print(
                f"  {tag:11s} b={b:5d} | {ms:7.3f} ms | {dec_s:10.0f} dec/s | peak={mb:6.1f} MB"
            )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sizes", default="rby5,rby5_alt")
    ap.add_argument("--batches", default="1,64,2048,8192")
    ap.add_argument("--train-batches", default="2048,6144")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    amp = not args.no_amp
    sizes = [s for s in args.sizes.split(",") if s]
    batches = [int(x) for x in args.batches.split(",") if x]
    train_batches = [int(x) for x in args.train_batches.split(",") if x]

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        print(
            f"Device: {torch.cuda.get_device_name(device)} | torch {torch.__version__}"
        )
    else:
        print(f"Device: cpu | torch {torch.__version__}")

    for size in sizes:
        net = make_net(size, q_head=True).to(device)
        pb = param_breakdown(net)
        print(
            f"{size:10s} params: total={pb['total']/1e6:.2f}M "
            f"(trunk={pb['trunk']/1e6:.2f}M, inputs={pb['inputs']/1e6:.2f}M "
            f"[emb={pb['embeddings']}], heads={pb['heads']/1e6:.2f}M)"
        )
        verify_invariants(net, device)
        print(
            f"{size:10s} invariants: OK (value_only, perm-equivariance, Q-gather, NaN-safe)"
        )

    for size in sizes:
        bench_inference(size, batches, device, amp, False, args.warmup, args.iters)
        if not args.no_compile:
            bench_inference(size, batches, device, amp, True, args.warmup, args.iters)
        bench_train(
            size,
            train_batches,
            device,
            amp,
            False,
            args.warmup,
            max(10, args.iters // 2),
        )
        if not args.no_compile:
            bench_train(
                size,
                train_batches,
                device,
                amp,
                True,
                args.warmup,
                max(10, args.iters // 2),
            )


if __name__ == "__main__":
    main()
