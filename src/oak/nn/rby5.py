"""rby5 stateless bidirectional Transformer for RBY OU (docs/rby5-spec.md).

Unpacks the compact 588-byte wire format produced by
`cpp/include/encode/tokens/rby5.h`:
  - u8:         uint8[B, 255]  categoricals, PP, maxpp, flags, durations
  - i16:        int16[B, 162]  HP, stats, boosts, volatiles, PP sums, matchup
  - legal_mask: bool[B, 9]     0..3 = move(1..4), 4..8 = switch(2..6)

Fixed 18-token bidirectional Pre-LN SwiGLU Transformer with RMSNorm(eps=1e-6),
3-class W/D/L Value head, matchup-query split-key Q.K Policy head, and
single-logit Expected SARSA Q-head. Strictly permutation-equivariant across
`our_moves[0..3]`, `our_mons[1..5]`, and `foe_mons[1..5]`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

_CUDA_SDPA_BACKENDS = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]

# --- Wire format constants (must match cpp/include/encode/tokens/rby5.h) ---
ACTIONS = 9
MOVE_FIGHT_RECHARGE = 166

U8_FIELD = 0
U8_FIELD_N = 7
U8_MOVES = 7
U8_MOVE_STRIDE = 4
U8_MOVES_N = 4 * U8_MOVE_STRIDE  # 16
U8_MONS = 23
U8_MON_STRIDE = 16
U8_MONS_N = 12 * U8_MON_STRIDE  # 192
U8_ACTIVE = 215
U8_ACTIVE_STRIDE = 20
U8_ACTIVE_N = 2 * U8_ACTIVE_STRIDE  # 40
U8_FIELDS = 255

I16_FIELD = 0
I16_FIELD_N = 6
I16_MOVES = 6
I16_MOVE_STRIDE = 11
I16_MOVES_N = 4 * I16_MOVE_STRIDE  # 44
I16_MON_HP = 50
I16_MON_HP_STRIDE = 2
I16_MON_HP_N = 12 * I16_MON_HP_STRIDE  # 24
I16_OUR_PRIV = 74
I16_OUR_PRIV_STRIDE = 10
I16_OUR_PRIV_N = 6 * I16_OUR_PRIV_STRIDE  # 60
I16_ACTIVE = 134
I16_ACTIVE_STRIDE = 14
I16_ACTIVE_N = 2 * I16_ACTIVE_STRIDE  # 28
I16_FIELDS = 162

# --- Vocab & P2 MLP input dims ---
SPECIES_N = 152  # 0 none/unseen, 1..151 species
MOVES_N = 167  # 0 none, 1..165 moves, 166 Fight/Recharge
STATUS_N = 15  # NONE, PSN, BRN, FRZ, PAR, TOX, SLP_1..7, REST_1..2
TYPES_N = 16  # 0 none, 1..15 Gen 1 types

MOVESET_IN = 64 + 5  # 69
MOVESET_OUT = 64
FIELD_IN = 4 * 64 + 17  # 273
MOVE_IN = 64 + 9 + 14  # 87
MON_IN = (64 + 16 + 64) + 9 + 10  # 163
ACTIVE_IN = (64 + 16 + 16 + 64 + 64) + (5 + 6 + 4 + 9) + 29  # 277

MOVE_FEAT_SCALE = (
    1 / 1000,
    1 / 1000,
    1 / 1000,
    1 / 256,
    1 / 256,
    1 / 256,
    1 / 256,
    1 / 4,
    1.0,
    1 / 1000,
    1 / 1000,
)
SWITCH_FEAT_SCALE = (1 / 1000, 1 / 256, 1 / 1000, 1 / 256, 1.0)


@dataclass
class Rby5Config:
    d: int = 512
    depth: int = 6
    heads: int = 8
    ff: int = 1024
    rms_eps: float = 1e-6
    role_std: float = 0.02
    q_head: bool = True


SIZES: dict[str, Rby5Config] = {
    "rby5": Rby5Config(d=512, depth=6, heads=8, ff=1024),  # Primary: 18.80M
    "rby5_alt": Rby5Config(d=384, depth=8, heads=6, ff=1024),  # Alternative: 15.98M
    "rby5_tiny": Rby5Config(d=64, depth=2, heads=2, ff=128),  # CPU smoke tests
}


def _p2_mlp(in_dim: int, d: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, d), nn.SiLU(), nn.Linear(d, d))


class SwiGLUBlock(nn.Module):
    """Pre-LN bidirectional SwiGLU Transformer encoder block (bias-free)."""

    def __init__(self, d: int, heads: int, ff: int, rms_eps: float = 1e-6):
        super().__init__()
        if d % heads != 0:
            raise ValueError(f"d={d} must be divisible by heads={heads}")
        self.heads = heads
        self.d_head = d // heads
        self.norm1 = nn.RMSNorm(d, eps=rms_eps)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = nn.RMSNorm(d, eps=rms_eps)
        self.w12 = nn.Linear(d, 2 * ff, bias=False)
        self.w3 = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.heads, self.d_head).transpose(1, 2)
        if q.is_cuda:
            with sdpa_kernel(_CUDA_SDPA_BACKENDS):
                attn = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False
                )
        else:
            attn = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False
            )
        x = x + self.proj(attn.transpose(1, 2).reshape(B, T, D))
        a, b = self.w12(self.norm2(x)).chunk(2, dim=-1)
        return x + self.w3(F.silu(a) * b)

    def forward_cls_only(self, x: torch.Tensor) -> torch.Tensor:
        """Final-layer fast path for `value_only=True`: computes token 0 only."""
        B, T, D = x.shape
        h = self.norm1(x)
        q0 = F.linear(h[:, :1], self.qkv.weight[:D])
        k, v = F.linear(h, self.qkv.weight[D:]).chunk(2, dim=-1)
        q0 = q0.view(B, 1, self.heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.heads, self.d_head).transpose(1, 2)
        if q0.is_cuda:
            with sdpa_kernel(_CUDA_SDPA_BACKENDS):
                attn = F.scaled_dot_product_attention(
                    q0, k, v, attn_mask=None, dropout_p=0.0, is_causal=False
                )
        else:
            attn = F.scaled_dot_product_attention(
                q0, k, v, attn_mask=None, dropout_p=0.0, is_causal=False
            )
        c = x[:, :1] + self.proj(attn.transpose(1, 2).reshape(B, 1, D))
        a, b = self.w12(self.norm2(c)).chunk(2, dim=-1)
        return (c + self.w3(F.silu(a) * b))[:, 0]

    def forward_policy_only(self, x: torch.Tensor) -> torch.Tensor:
        """Final-layer fast path for `policy_only=True`: computes tokens 1..12 only."""
        B, T, D = x.shape
        h = self.norm1(x)
        q = F.linear(h[:, 1:13], self.qkv.weight[:D])
        k, v = F.linear(h, self.qkv.weight[D:]).chunk(2, dim=-1)
        q = q.view(B, 12, self.heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.heads, self.d_head).transpose(1, 2)
        if q.is_cuda:
            with sdpa_kernel(_CUDA_SDPA_BACKENDS):
                attn = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False
                )
        else:
            attn = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False
            )
        p = x[:, 1:13] + self.proj(attn.transpose(1, 2).reshape(B, 12, D))
        a, b = self.w12(self.norm2(p)).chunk(2, dim=-1)
        return p + self.w3(F.silu(a) * b)


class Rby5Net(nn.Module):
    def __init__(self, c: Rby5Config = Rby5Config()):
        super().__init__()
        self.c = c
        d = c.d
        self.inv_sqrt_d = d**-0.5

        # Shared embedding tables (20,912 params)
        self.species_emb = nn.Embedding(SPECIES_N, 64)
        self.move_emb = nn.Embedding(MOVES_N, 64)
        self.status_emb = nn.Embedding(STATUS_N, 16)
        self.type_emb = nn.Embedding(TYPES_N, 16)

        # Shared 4-move set encoder
        self.moveset_proj = nn.Linear(MOVESET_IN, MOVESET_OUT)

        # Per-token P2 projections
        self.field_mlp = _p2_mlp(FIELD_IN, d)
        self.move_mlp = _p2_mlp(MOVE_IN, d)
        self.mon_mlp = _p2_mlp(MON_IN, d)
        self.active_mlp = _p2_mlp(ACTIVE_IN, d)

        # Role embeddings (7 total; permutation-equivariant across repeated roles)
        self.cls_token = nn.Parameter(torch.randn(d) * c.role_std)
        self.role_field = nn.Parameter(torch.randn(d) * c.role_std)
        self.role_our_move = nn.Parameter(torch.randn(d) * c.role_std)
        self.role_our_active = nn.Parameter(torch.randn(d) * c.role_std)
        self.role_our_bench = nn.Parameter(torch.randn(d) * c.role_std)
        self.role_foe_active = nn.Parameter(torch.randn(d) * c.role_std)
        self.role_foe_bench = nn.Parameter(torch.randn(d) * c.role_std)

        # Bidirectional Transformer trunk
        self.blocks = nn.ModuleList(
            SwiGLUBlock(d, c.heads, c.ff, c.rms_eps) for _ in range(c.depth)
        )
        self.final_norm = nn.RMSNorm(d, eps=c.rms_eps)

        # Output heads
        self.value_head = nn.Linear(d, 3)  # (loss, draw, win)
        self.policy_q = nn.Linear(3 * d, d, bias=False)
        self.key_move = nn.Linear(d, d, bias=False)
        self.key_switch = nn.Linear(d, d, bias=False)

        if c.q_head:
            d_q = d // 2
            self.q_move = nn.Sequential(nn.Linear(d, d_q), nn.SiLU(), nn.Linear(d_q, 1))
            self.q_switch = nn.Sequential(
                nn.Linear(d, d_q), nn.SiLU(), nn.Linear(d_q, 1)
            )

        # Non-persistent constants for zero-allocation GPU unpacking
        self.register_buffer(
            "_bits2", torch.arange(2, dtype=torch.int32), persistent=False
        )
        self.register_buffer(
            "_bits5", torch.arange(5, dtype=torch.int32), persistent=False
        )
        self.register_buffer(
            "_bits8", torch.arange(8, dtype=torch.int32), persistent=False
        )
        self.register_buffer(
            "_bits16", torch.arange(16, dtype=torch.int32), persistent=False
        )
        self.register_buffer(
            "_move_scale",
            torch.tensor(MOVE_FEAT_SCALE, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_switch_scale",
            torch.tensor(SWITCH_FEAT_SCALE, dtype=torch.float32),
            persistent=False,
        )

    def encode_moveset(
        self,
        ids: torch.Tensor,
        pp: torch.Tensor,
        maxpp: torch.Tensor,
        revealed: torch.Tensor,
    ) -> torch.Tensor:
        """ids/pp/maxpp/revealed [..., 4] -> [..., 64] permutation-invariant set."""
        valid = ids > 0
        has_pp = valid & (maxpp > 0)
        pp_f = pp.float()
        maxpp_f = maxpp.float()
        pp_is_0 = (has_pp & (pp == 0)).float()
        pp_is_1 = (has_pp & (pp == 1)).float()
        pp_ratio = torch.where(has_pp, pp_f / maxpp_f.clamp(min=1.0), 0.0)
        x = torch.cat(
            [
                self.move_emb(ids.long()),
                pp_is_0.unsqueeze(-1),
                pp_is_1.unsqueeze(-1),
                pp_ratio.unsqueeze(-1),
                (pp_f / 64.0).unsqueeze(-1),
                revealed.unsqueeze(-1),
            ],
            dim=-1,
        )
        h = F.silu(self.moveset_proj(x))
        return (h * valid.unsqueeze(-1).to(h.dtype)).sum(dim=-2)

    def embed(
        self, u8: torch.Tensor, i16: torch.Tensor, legal_mask: torch.Tensor
    ) -> torch.Tensor:
        """Unpacks (u8 [B, 255], i16 [B, 162], legal_mask [B, 9]) -> [B, 18, d]."""
        B = u8.shape[0]

        # --- [FIELD] (in_dim = 273) ---
        fu8 = u8[:, U8_FIELD : U8_FIELD + U8_FIELD_N]
        fi16 = i16[:, I16_FIELD : I16_FIELD + I16_FIELD_N].float()
        f_moves = self.move_emb(fu8[:, :4].long()).reshape(B, 256)
        f_lo = ((fu8[:, 4:5].to(torch.int32) >> self._bits8) & 1).float()
        f_hi = ((fu8[:, 5:6].to(torch.int32) >> self._bits2) & 1).float()
        field_in = torch.cat(
            [
                f_moves,
                fi16[:, 0:1] / 100.0,  # turn
                fi16[:, 1:2] / 512.0,  # last_damage
                f_lo[:, 0:2],  # is_force_switch, maybe_locked
                f_lo[:, 2:6],  # our/foe counterable & unshown
                f_lo[:, 6:8],  # our sleep/freeze clause
                f_hi[:, 0:2],  # foe sleep/freeze clause
                fi16[:, 2:3] / 256.0,  # our_alive_pp
                fi16[:, 3:4] / 64.0,  # our_recovery_pp
                fi16[:, 4:5] / 256.0,  # foe_revealed_alive_pp
                fi16[:, 5:6] / 64.0,  # foe_recovery_pp
                fu8[:, 6:7].float() / 24.0,  # foe_unrevealed_moves
            ],
            dim=-1,
        )
        f_out = self.field_mlp(field_in)
        field_tok = (f_out + self.role_field.to(f_out.dtype)).unsqueeze(1)

        # --- our_moves[0..3] (in_dim = 87) ---
        mu8 = u8[:, U8_MOVES : U8_MOVES + U8_MOVES_N].view(B, 4, U8_MOVE_STRIDE)
        mi16 = (
            i16[:, I16_MOVES : I16_MOVES + I16_MOVES_N]
            .view(B, 4, I16_MOVE_STRIDE)
            .float()
        )
        m_id = mu8[..., 0]
        m_pp = mu8[..., 1]
        m_maxpp = mu8[..., 2]
        m_flags = ((mu8[..., 3:4].to(torch.int32) >> self._bits5) & 1).float()
        m_exists = (m_id > 0).float()
        m_legal = legal_mask[:, :4].float()
        m_has_pp = (m_id > 0) & (m_maxpp > 0)
        m_pp_f = m_pp.float()
        m_maxpp_f = m_maxpp.float()
        m_pp_is_0 = (m_has_pp & (m_pp == 0)).float()
        m_pp_is_1 = (m_has_pp & (m_pp == 1)).float()
        m_pp_ratio = torch.where(m_has_pp, m_pp_f / m_maxpp_f.clamp(min=1.0), 0.0)
        moves_in = torch.cat(
            [
                self.move_emb(m_id.long()),
                m_exists.unsqueeze(-1),
                m_legal.unsqueeze(-1),
                m_flags[..., 0:2],  # is_locked_slot, revealed
                m_pp_is_0.unsqueeze(-1),
                m_pp_is_1.unsqueeze(-1),
                m_pp_ratio.unsqueeze(-1),
                (m_pp_f / 64.0).unsqueeze(-1),
                (m_maxpp_f / 64.0).unsqueeze(-1),
                mi16 * self._move_scale,
                m_flags[..., 2:5],  # breaks_50pct_min, two_hko_min, two_hko_max
            ],
            dim=-1,
        )
        m_out = self.move_mlp(moves_in)
        moves_tok = m_out + self.role_our_move.to(m_out.dtype)

        # --- our_mons[0..5] & foe_mons[0..5] (in_dim = 163) ---
        mon_u8 = u8[:, U8_MONS : U8_MONS + U8_MONS_N].view(B, 12, U8_MON_STRIDE)
        mon_hp = (
            i16[:, I16_MON_HP : I16_MON_HP + I16_MON_HP_N]
            .view(B, 12, I16_MON_HP_STRIDE)
            .float()
        )
        our_priv = (
            i16[:, I16_OUR_PRIV : I16_OUR_PRIV + I16_OUR_PRIV_N]
            .view(B, 6, I16_OUR_PRIV_STRIDE)
            .float()
        )
        mon_flags = (mon_u8[..., 3:4].to(torch.int32) >> self._bits5) & 1
        exists = mon_flags[..., 0]
        is_on_field = mon_flags[..., 1]
        pub_seen = mon_flags[..., 2]
        is_alive = mon_flags[..., 3]
        has_atk_pp = mon_flags[..., 4]

        mm_ids = mon_u8[..., 4:8]
        mm_pp = mon_u8[..., 8:12]
        mm_mr = mon_u8[..., 12:16]
        mm_maxpp = mm_mr & 0x7F
        mm_rev = ((mm_mr >> 7) & 1).float()
        mm_emb = self.encode_moveset(mm_ids, mm_pp, mm_maxpp, mm_rev)

        pub_hp = mon_hp[..., 0]
        max_hp = mon_hp[..., 1]
        unseen_exists = (exists > 0) & (pub_seen == 0)
        pub_hp_frac = torch.where(
            unseen_exists,
            1.0,
            torch.where(
                (is_alive > 0) & (max_hp > 0), pub_hp / max_hp.clamp(min=1.0), 0.0
            ),
        )
        mon_total_pp = (
            (mm_pp.float() * (mm_ids > 0).float()).sum(dim=-1) * is_alive.float()
        ) / 128.0

        our_max_hp = max_hp[:, :6]
        exact_hp_frac = torch.where(
            our_max_hp > 0, our_priv[..., 0] / our_max_hp.clamp(min=1.0), 0.0
        )
        our_priv_vec = torch.cat(
            [
                exact_hp_frac.unsqueeze(-1),
                our_priv[..., 1:5] / 512.0,
                our_priv[..., 5:10] * self._switch_scale,
            ],
            dim=-1,
        )
        priv_vec = torch.cat([our_priv_vec, our_priv_vec.new_zeros(B, 6, 10)], dim=1)
        mons_in = torch.cat(
            [
                self.species_emb(mon_u8[..., 0].long()),
                self.status_emb(mon_u8[..., 1].long()),
                mm_emb,
                exists.float().unsqueeze(-1),
                is_on_field.float().unsqueeze(-1),
                pub_seen.float().unsqueeze(-1),
                (mon_u8[..., 2].float() / 100.0).unsqueeze(-1),
                pub_hp_frac.unsqueeze(-1),
                (max_hp / 512.0).unsqueeze(-1),
                is_alive.float().unsqueeze(-1),
                has_atk_pp.float().unsqueeze(-1),
                mon_total_pp.unsqueeze(-1),
                priv_vec,
            ],
            dim=-1,
        )
        mons_tok = self.mon_mlp(mons_in)

        # --- Shared Active Overlay (in_dim = 277) ---
        au8 = u8[:, U8_ACTIVE : U8_ACTIVE + U8_ACTIVE_N].view(B, 2, U8_ACTIVE_STRIDE)
        ai16 = i16[:, I16_ACTIVE : I16_ACTIVE + I16_ACTIVE_N].view(
            B, 2, I16_ACTIVE_STRIDE
        )
        a_ids = au8[..., 4:8]
        a_pp = au8[..., 8:12]
        a_maxpp = au8[..., 12:16]
        a_ms = self.encode_moveset(a_ids, a_pp, a_maxpp, (a_ids > 0).float())
        vol_bits = ((ai16[..., 10:11].to(torch.int32) >> self._bits16) & 1).float()
        act_in = torch.cat(
            [
                self.species_emb(au8[..., 0].long()),
                self.type_emb(au8[..., 1].long()),
                self.type_emb(au8[..., 2].long()),
                self.move_emb(au8[..., 3].long()),
                a_ms,
                F.one_hot(au8[..., 16].long().clamp(0, 4), 5).float(),
                F.one_hot(au8[..., 17].long().clamp(0, 5), 6).float(),
                F.one_hot(au8[..., 18].long().clamp(0, 3), 4).float(),
                F.one_hot(au8[..., 19].long().clamp(0, 8), 9).float(),
                ai16[..., 0:4].float() / 512.0,  # eff_stats
                ai16[..., 4:10].float() / 6.0,  # boosts
                vol_bits,  # 16 persistent volatiles
                ai16[..., 11:12].float() / 256.0,  # substitute_hp
                ai16[..., 12:13].float() / 15.0,  # toxic_counter
                ai16[..., 13:14].float() / 512.0,  # volatile_state
            ],
            dim=-1,
        )
        act_out = self.active_mlp(act_in)
        act_gate = (
            torch.stack([is_on_field[:, 0], is_on_field[:, 6]], dim=1)
            .unsqueeze(-1)
            .to(act_out.dtype)
        )
        act_overlay = act_gate * act_out

        dt = mons_tok.dtype
        our_active = (
            mons_tok[:, 0:1] + act_overlay[:, 0:1] + self.role_our_active.to(dt)
        )
        our_bench = mons_tok[:, 1:6] + self.role_our_bench.to(dt)
        foe_active = (
            mons_tok[:, 6:7] + act_overlay[:, 1:2] + self.role_foe_active.to(dt)
        )
        foe_bench = mons_tok[:, 7:12] + self.role_foe_bench.to(dt)

        cls = self.cls_token.to(dt).view(1, 1, -1).expand(B, 1, -1)
        return torch.cat(
            [cls, field_tok, moves_tok, our_active, our_bench, foe_active, foe_bench],
            dim=1,
        )

    def forward(
        self,
        u8: torch.Tensor,
        i16: torch.Tensor,
        legal_mask: torch.Tensor,
        *,
        with_q: bool = False,
        taken_action: torch.Tensor | None = None,
        value_only: bool = False,
        policy_only: bool = False,
    ):
        """Forward pass over `[B, 18, d]`.

        - `value_only=True`: returns `value_logits` `[B, 3]` (float32), skipping
          both Policy and Q heads and computing only token 0 in the last block.
        - `policy_only=True`: returns `policy_logits` `[B, 9]` (float32), skipping
          Value and Q heads and computing only tokens 1..12 in the last block.
        - `with_q=False`: returns `(policy_logits [B, 9], value_logits [B, 3])`.
        - `with_q=True, taken_action=None` (rollout): returns
          `(policy_logits [B, 9], value_logits [B, 3], q_all [B, 9])`.
        - `with_q=True, taken_action=a_t` (learner, static shape): returns
          `(policy_logits [B, 9], value_logits [B, 3], q_taken [B])`.
        """
        x = self.embed(u8, i16, legal_mask)
        if value_only:
            for block in self.blocks[:-1]:
                x = block(x)
            cls = self.final_norm(self.blocks[-1].forward_cls_only(x))
            return self.value_head(cls).float()

        if policy_only:
            for block in self.blocks[:-1]:
                x = block(x)
            hp = self.final_norm(self.blocks[-1].forward_policy_only(x))
            field = hp[:, 0]
            our_moves = hp[:, 1:5]
            our_active = hp[:, 5]
            our_bench = hp[:, 6:11]
            foe_active = hp[:, 11]
            q = self.policy_q(torch.cat([our_active, foe_active, field], dim=-1))
            K = torch.cat([self.key_move(our_moves), self.key_switch(our_bench)], dim=1)
            return (
                torch.einsum("bd,bad->ba", q, K).float() * self.inv_sqrt_d
            ).masked_fill(~legal_mask, float("-inf"))

        for block in self.blocks:
            x = block(x)
        h = self.final_norm(x)

        cls = h[:, 0]
        field = h[:, 1]
        our_moves = h[:, 2:6]
        our_active = h[:, 6]
        our_bench = h[:, 7:12]
        foe_active = h[:, 12]

        value_logits = self.value_head(cls).float()

        q = self.policy_q(torch.cat([our_active, foe_active, field], dim=-1))
        K = torch.cat([self.key_move(our_moves), self.key_switch(our_bench)], dim=1)
        policy_logits = (
            torch.einsum("bd,bad->ba", q, K).float() * self.inv_sqrt_d
        ).masked_fill(~legal_mask, float("-inf"))

        if not with_q:
            return policy_logits, value_logits
        if not self.c.q_head:
            raise ValueError("with_q=True requested on Rby5Net with q_head=False")

        if taken_action is not None:
            # Static-shape, torch.compile-safe single-action Q evaluation.
            actions = torch.cat([our_moves, our_bench], dim=1)  # [B, 9, d]
            idx = torch.arange(actions.shape[0], device=actions.device)
            inp = cls + actions[idx, taken_action]
            qm = self.q_move(inp).squeeze(-1)
            qs = self.q_switch(inp).squeeze(-1)
            q_taken = torch.where(taken_action < 4, qm, qs).float()
            return policy_logits, value_logits, q_taken

        qm = self.q_move(cls.unsqueeze(1) + our_moves).squeeze(-1)
        qs = self.q_switch(cls.unsqueeze(1) + our_bench).squeeze(-1)
        q_all = torch.cat([qm, qs], dim=1).float()
        return policy_logits, value_logits, q_all


def safe_policy_probs(
    logits: torch.Tensor, legal_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """NaN-safe log-softmax and probs for `-inf`-masked logits.

    Zeroing `logp` on `~legal_mask` *before* any `p * logp` / `p * (logp - old)`
    product prevents `0.0 * (-inf) = NaN` in both forward and backward passes.
    Returns `(logp, safe_logp, p)`.
    """
    logp = F.log_softmax(logits.float(), dim=-1)
    safe_logp = torch.where(legal_mask, logp, 0.0)
    p = torch.where(legal_mask, safe_logp.exp(), 0.0)
    return logp, safe_logp, p


def magnet_safe_logp(
    legal_mask: torch.Tensor, kind: str = "attack_switch"
) -> torch.Tensor:
    """Magnet log-probs `[B, 9]` with `0.0` on illegal slots (for `p * (safe_logp - m)`)."""
    legal_f = legal_mask.float()
    if kind == "uniform":
        p = legal_f / legal_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    elif kind == "attack_switch":
        move = legal_mask[:, :4]
        swap = legal_mask[:, 4:]
        nm = move.float().sum(dim=-1, keepdim=True)
        ns = swap.float().sum(dim=-1, keepdim=True)
        groups = ((nm > 0).float() + (ns > 0).float()).clamp(min=1.0)
        pm = move.float() / nm.clamp(min=1.0)
        ps = swap.float() / ns.clamp(min=1.0)
        p = torch.cat([pm, ps], dim=-1) / groups
    else:
        raise ValueError(f"unknown magnet kind: {kind!r}")
    return torch.where(legal_mask, torch.log(p.clamp(min=1e-30)), 0.0)


def rollout_q_stats(
    p: torch.Tensor, q_all: torch.Tensor, pick: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expected SARSA rollout statistics `(q_exp [B], q_pick [B], q_spread [B])`.

    `q_exp` and `q_pick` are in `(0, 1)`; `q_spread` is the policy-weighted L1
    spread on the `[-1, 1]` value scale (`2 * sum_a p(a) |Q_prob(a) - q_exp|`).
    """
    probs_q = torch.sigmoid(q_all.float())
    q_exp = (p * probs_q).sum(dim=-1)
    idx = torch.arange(p.shape[0], device=p.device)
    q_pick = probs_q[idx, pick.long()]
    q_spread = 2.0 * (p * (probs_q - q_exp.unsqueeze(-1)).abs()).sum(dim=-1)
    return q_exp, q_pick, q_spread


@torch.no_grad()
def sarsa_targets_scalar(
    q_exp: torch.Tensor,
    q_pick: torch.Tensor,
    start: torch.Tensor,
    length: torch.Tensor,
    reward: torch.Tensor,
    truncated: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-step Expected SARSA targets in `[0, 1]` and advantages in `[-2, 2]`.

    `target[t] = q_exp[t + 1]` on non-terminal steps, `(reward + 1) / 2` at
    terminal steps, and `q_exp[t]` at truncated (`at_cap == "bootstrap"`) ends.
    `q_adv = 2 * (q_pick - q_exp)` matches GAE on `V = P(win) - P(loss) ∈ [-1, 1]`.
    """
    q_exp = q_exp.float()
    q_pick = q_pick.float()
    N = q_exp.shape[0]
    if N == 0:
        return q_exp.new_empty(0), q_exp.new_empty(0)
    last = start + length - 1
    target = torch.empty_like(q_exp)
    if N > 1:
        target[:-1] = q_exp[1:]
    end = (reward.float() + 1.0) * 0.5
    if truncated is not None and truncated.any():
        end = torch.where(truncated, q_exp[last], end)
    target[last] = end
    q_adv = 2.0 * (q_pick - q_exp)
    return target, q_adv


Q_PARAMS = ("q_move.", "q_switch.")


def is_rby5(size: str) -> bool:
    return size in SIZES


def make_net(size: str = "rby5", *, q_head: bool = True) -> Rby5Net:
    c = SIZES[size]
    return Rby5Net(
        Rby5Config(
            d=c.d,
            depth=c.depth,
            heads=c.heads,
            ff=c.ff,
            rms_eps=c.rms_eps,
            role_std=c.role_std,
            q_head=q_head,
        )
    )


def load_net(path: str, device, weights: str = "ema") -> Rby5Net:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    state = ck[weights]
    q_head = (
        bool(cfg["expected_sarsa"])
        if "expected_sarsa" in cfg
        else any(k.startswith(Q_PARAMS) for k in state)
    )
    net = make_net(cfg["size"], q_head=q_head).to(device).eval()
    net.load_state_dict(state)
    return net


def param_breakdown(net: Rby5Net) -> dict[str, int]:
    """Exact parameter counts split by embeddings/inputs, trunk, and heads."""
    emb_names = {"species_emb", "move_emb", "status_emb", "type_emb"}
    input_names = emb_names | {
        "moveset_proj",
        "field_mlp",
        "move_mlp",
        "mon_mlp",
        "active_mlp",
        "cls_token",
        "role_field",
        "role_our_move",
        "role_our_active",
        "role_our_bench",
        "role_foe_active",
        "role_foe_bench",
    }
    trunk_names = {"blocks", "final_norm"}
    head_names = {
        "value_head",
        "policy_q",
        "key_move",
        "key_switch",
        "q_move",
        "q_switch",
    }
    out = {"embeddings": 0, "inputs": 0, "trunk": 0, "heads": 0, "total": 0}
    for name, p in net.named_parameters():
        root = name.split(".", 1)[0]
        n = p.numel()
        out["total"] += n
        if root in emb_names:
            out["embeddings"] += n
        if root in input_names:
            out["inputs"] += n
        elif root in trunk_names:
            out["trunk"] += n
        elif root in head_names:
            out["heads"] += n
    return out
