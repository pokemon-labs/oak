// Custom Metal compute kernels for Rby5Net (docs/rby5-spec.md).
// Embedded into the native extension by CMake and compiled at load time via
// newLibraryWithSource (and checked offline in CI with `metal -Werror`).
//
// Assumes 32-wide SIMD-groups (Apple Silicon; checked in net-metal.mm).
// Supports both FP32 (`fp32`) and FP16-storage / FP32-accum (`fp16`,
// `fp16_fast`) pipelines, including:
//   - 100% GPU-side unpacking of the compact 588-byte rby5 wire format
//   - Padded-K vectorized GEMMs (simdgroup_float8x8 and simdgroup_half8x8->f32)
//   - Small-M slim GEMM / GEMV specialization (M <= 8 and 8 < M <= 32)
//   - Register-resident online-softmax bidirectional T=18 SDPA (zero barriers)
//   - value_only last-block CLS-only fast path
//   - GPU-side policy Q.K dot product + Gumbel-max action sampling

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant constexpr uint SG = 4;
constant constexpr uint TOKENS = 18;
constant constexpr uint ACTIONS = 9;

constant constexpr uint U8_FIELD = 0;
constant constexpr uint U8_MOVES = 7;
constant constexpr uint U8_MOVE_STRIDE = 4;
constant constexpr uint U8_MONS = 23;
constant constexpr uint U8_MON_STRIDE = 16;
constant constexpr uint U8_ACTIVE = 215;
constant constexpr uint U8_ACTIVE_STRIDE = 20;
constant constexpr uint U8_FIELDS = 255;

constant constexpr uint I16_FIELD = 0;
constant constexpr uint I16_MOVES = 6;
constant constexpr uint I16_MOVE_STRIDE = 11;
constant constexpr uint I16_MON_HP = 50;
constant constexpr uint I16_MON_HP_STRIDE = 2;
constant constexpr uint I16_OUR_PRIV = 74;
constant constexpr uint I16_OUR_PRIV_STRIDE = 10;
constant constexpr uint I16_ACTIVE = 134;
constant constexpr uint I16_ACTIVE_STRIDE = 14;
constant constexpr uint I16_FIELDS = 162;

constant constexpr uint SPECIES_N = 152;
constant constexpr uint MOVES_N = 167;
constant constexpr uint STATUS_N = 15;
constant constexpr uint TYPES_N = 16;
constant constexpr uint MOVESET_IN = 69;

// Padded P2 MLP input widths (multiples of 16 for aligned float4/half4 GEMM)
constant constexpr uint FIELD_IN_PAD = 288;   // 273 padded to 288
constant constexpr uint MOVE_IN_PAD = 96;     // 87  padded to 96
constant constexpr uint MON_IN_PAD = 176;     // 163 padded to 176
constant constexpr uint ACTIVE_IN_PAD = 288;  // 277 padded to 288

inline float silu_f(float x) { return x / (1.0f + exp(-x)); }

// ============================================================================
// 1. GPU-side rby5 wire format unpacking (writes fp32 or fp16 directly)
// ============================================================================

struct UnpackArgs {
  uint B;
  uint as_fp16;
};

inline void store_val(device float* dst_f, device half* dst_h, uint idx, float v, uint as_fp16) {
  if (as_fp16)
    dst_h[idx] = half(v);
  else
    dst_f[idx] = v;
}

// 1 thread per battle (B threads total)
kernel void unpack_field(device const uchar* u8 [[buffer(0)]],
                         device const short* i16 [[buffer(1)]],
                         device const float* move_emb [[buffer(2)]],
                         device float* out_f [[buffer(3)]],
                         device half* out_h [[buffer(4)]],
                         constant UnpackArgs& a [[buffer(5)]],
                         uint b [[thread_position_in_grid]]) {
  if (b >= a.B) return;
  device const uchar* bu = u8 + b * U8_FIELDS;
  device const short* bi = i16 + b * I16_FIELDS;
  uint base = b * FIELD_IN_PAD;

  for (uint j = 0; j < 4; j++) {
    uint mid = bu[U8_FIELD + j];
    if (mid >= MOVES_N) mid = 0;
    device const float* emb = move_emb + mid * 64;
    for (uint k = 0; k < 64; k++)
      store_val(out_f, out_h, base + j * 64 + k, emb[k], a.as_fp16);
  }
  uchar flo = bu[U8_FIELD + 4];
  uchar fhi = bu[U8_FIELD + 5];
  store_val(out_f, out_h, base + 256, float(bi[I16_FIELD + 0]) * 0.01f, a.as_fp16);
  store_val(out_f, out_h, base + 257, float(bi[I16_FIELD + 1]) * (1.0f / 512.0f), a.as_fp16);
  for (uint k = 0; k < 8; k++)
    store_val(out_f, out_h, base + 258 + k, float((flo >> k) & 1u), a.as_fp16);
  store_val(out_f, out_h, base + 266, float((fhi >> 0) & 1u), a.as_fp16);
  store_val(out_f, out_h, base + 267, float((fhi >> 1) & 1u), a.as_fp16);
  store_val(out_f, out_h, base + 268, float(bi[I16_FIELD + 2]) * (1.0f / 256.0f), a.as_fp16);
  store_val(out_f, out_h, base + 269, float(bi[I16_FIELD + 3]) * (1.0f / 64.0f), a.as_fp16);
  store_val(out_f, out_h, base + 270, float(bi[I16_FIELD + 4]) * (1.0f / 256.0f), a.as_fp16);
  store_val(out_f, out_h, base + 271, float(bi[I16_FIELD + 5]) * (1.0f / 64.0f), a.as_fp16);
  store_val(out_f, out_h, base + 272, float(bu[U8_FIELD + 6]) * (1.0f / 24.0f), a.as_fp16);
  for (uint k = 273; k < FIELD_IN_PAD; k++)
    store_val(out_f, out_h, base + k, 0.0f, a.as_fp16);
}

// 1 thread per (battle, move slot 0..3) = 4*B threads
kernel void unpack_moves(device const uchar* u8 [[buffer(0)]],
                         device const short* i16 [[buffer(1)]],
                         device const uchar* legal [[buffer(2)]],
                         device const float* move_emb [[buffer(3)]],
                         device float* out_f [[buffer(4)]],
                         device half* out_h [[buffer(5)]],
                         constant UnpackArgs& a [[buffer(6)]],
                         uint idx [[thread_position_in_grid]]) {
  if (idx >= a.B * 4) return;
  uint b = idx >> 2;
  uint j = idx & 3u;
  device const uchar* mu = u8 + b * U8_FIELDS + U8_MOVES + j * U8_MOVE_STRIDE;
  device const short* mi = i16 + b * I16_FIELDS + I16_MOVES + j * I16_MOVE_STRIDE;
  uchar is_leg = legal[b * ACTIONS + j];
  uint base = idx * MOVE_IN_PAD;

  uint mid = mu[0];
  uchar mpp = mu[1];
  uchar mmax = mu[2];
  uchar mfl = mu[3];
  uint mid_c = mid < MOVES_N ? mid : 0;
  device const float* emb = move_emb + mid_c * 64;
  for (uint k = 0; k < 64; k++)
    store_val(out_f, out_h, base + k, emb[k], a.as_fp16);

  bool exists = mid > 0;
  bool has_pp = exists && (mmax > 0);
  store_val(out_f, out_h, base + 64, exists ? 1.0f : 0.0f, a.as_fp16);
  store_val(out_f, out_h, base + 65, is_leg ? 1.0f : 0.0f, a.as_fp16);
  store_val(out_f, out_h, base + 66, float((mfl >> 0) & 1u), a.as_fp16);
  store_val(out_f, out_h, base + 67, float((mfl >> 1) & 1u), a.as_fp16);
  store_val(out_f, out_h, base + 68, (has_pp && mpp == 0) ? 1.0f : 0.0f, a.as_fp16);
  store_val(out_f, out_h, base + 69, (has_pp && mpp == 1) ? 1.0f : 0.0f, a.as_fp16);
  store_val(out_f, out_h, base + 70, has_pp ? (float(mpp) / float(mmax)) : 0.0f, a.as_fp16);
  store_val(out_f, out_h, base + 71, float(mpp) * (1.0f / 64.0f), a.as_fp16);
  store_val(out_f, out_h, base + 72, float(mmax) * (1.0f / 64.0f), a.as_fp16);

  const float mscale[11] = {0.001f, 0.001f, 0.001f, 1.0f / 256.0f, 1.0f / 256.0f,
                            1.0f / 256.0f, 1.0f / 256.0f, 0.25f, 1.0f, 0.001f, 0.001f};
  for (uint k = 0; k < 11; k++)
    store_val(out_f, out_h, base + 73 + k, float(mi[k]) * mscale[k], a.as_fp16);
  store_val(out_f, out_h, base + 84, float((mfl >> 2) & 1u), a.as_fp16);
  store_val(out_f, out_h, base + 85, float((mfl >> 3) & 1u), a.as_fp16);
  store_val(out_f, out_h, base + 86, float((mfl >> 4) & 1u), a.as_fp16);
  for (uint k = 87; k < MOVE_IN_PAD; k++)
    store_val(out_f, out_h, base + k, 0.0f, a.as_fp16);
}

// 1 SIMD-group (32 threads) per mon (12*B threadgroups of 32 threads).
// Each lane computes 2 channels of the 64-dim moveset_proj + copies its slice.
kernel void unpack_mons(device const uchar* u8 [[buffer(0)]],
                        device const short* i16 [[buffer(1)]],
                        device const float* species_emb [[buffer(2)]],
                        device const float* status_emb [[buffer(3)]],
                        device const float* move_emb [[buffer(4)]],
                        device const float* ms_w [[buffer(5)]],
                        device const float* ms_b [[buffer(6)]],
                        device float* out_f [[buffer(7)]],
                        device half* out_h [[buffer(8)]],
                        device uchar* act_gate [[buffer(9)]],
                        constant UnpackArgs& a [[buffer(10)]],
                        uint idx [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]]) {
  if (idx >= a.B * 12) return;
  uint b = idx / 12;
  uint k = idx % 12;
  device const uchar* mu = u8 + b * U8_FIELDS + U8_MONS + k * U8_MON_STRIDE;
  device const short* mhp = i16 + b * I16_FIELDS + I16_MON_HP + k * I16_MON_HP_STRIDE;
  uint base = idx * MON_IN_PAD;

  uint sp = mu[0] < SPECIES_N ? mu[0] : 0;
  uint st = mu[1] < STATUS_N ? mu[1] : 0;
  uchar lv = mu[2];
  uchar fl = mu[3];
  uchar exists = (fl >> 0) & 1u;
  uchar on_field = (fl >> 1) & 1u;
  uchar pub_seen = (fl >> 2) & 1u;
  uchar is_alive = (fl >> 3) & 1u;
  uchar has_atk = (fl >> 4) & 1u;

  // species_emb (64): 2 floats per lane
  store_val(out_f, out_h, base + lane, species_emb[sp * 64 + lane], a.as_fp16);
  store_val(out_f, out_h, base + 32 + lane, species_emb[sp * 64 + 32 + lane], a.as_fp16);
  // status_emb (16)
  if (lane < 16)
    store_val(out_f, out_h, base + 64 + lane, status_emb[st * 16 + lane], a.as_fp16);

  // encode_moveset (64): 2 output dims per lane (lane, lane + 32)
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint s = 0; s < 4; s++) {
    uchar mid = mu[4 + s];
    if (mid == 0) continue;
    uint mid_c = mid < MOVES_N ? mid : 0;
    uchar mpp = mu[8 + s];
    uchar mr = mu[12 + s];
    uchar mmax = mr & 0x7Fu;
    uchar mrev = (mr >> 7) & 1u;
    bool has_pp = mmax > 0;
    float s0 = (has_pp && mpp == 0) ? 1.0f : 0.0f;
    float s1 = (has_pp && mpp == 1) ? 1.0f : 0.0f;
    float s2 = has_pp ? (float(mpp) / float(mmax)) : 0.0f;
    float s3 = float(mpp) * (1.0f / 64.0f);
    float s4 = mrev ? 1.0f : 0.0f;

    device const float* me = move_emb + mid_c * 64;
    device const float* w0 = ms_w + lane * MOVESET_IN;
    device const float* w1 = ms_w + (lane + 32) * MOVESET_IN;
    float z0 = ms_b[lane];
    float z1 = ms_b[lane + 32];
    for (uint i = 0; i < 64; i++) {
      float mv = me[i];
      z0 += w0[i] * mv;
      z1 += w1[i] * mv;
    }
    z0 += w0[64] * s0 + w0[65] * s1 + w0[66] * s2 + w0[67] * s3 + w0[68] * s4;
    z1 += w1[64] * s0 + w1[65] * s1 + w1[66] * s2 + w1[67] * s3 + w1[68] * s4;
    acc0 += silu_f(z0);
    acc1 += silu_f(z1);
  }
  store_val(out_f, out_h, base + 80 + lane, acc0, a.as_fp16);
  store_val(out_f, out_h, base + 80 + 32 + lane, acc1, a.as_fp16);

  if (lane == 0) {
    if (k == 0) act_gate[b * 2 + 0] = on_field;
    if (k == 6) act_gate[b * 2 + 1] = on_field;

    float pub_hp = float(mhp[0]);
    float max_hp = float(mhp[1]);
    float pub_hp_frac = 0.0f;
    if (exists && !pub_seen)
      pub_hp_frac = 1.0f;
    else if (is_alive && max_hp > 0.0f)
      pub_hp_frac = pub_hp / max_hp;

    uint total_pp = 0;
    for (uint s = 0; s < 4; s++)
      if (mu[4 + s] > 0) total_pp += uint(mu[8 + s]);

    store_val(out_f, out_h, base + 144, float(exists), a.as_fp16);
    store_val(out_f, out_h, base + 145, float(on_field), a.as_fp16);
    store_val(out_f, out_h, base + 146, float(pub_seen), a.as_fp16);
    store_val(out_f, out_h, base + 147, float(lv) * 0.01f, a.as_fp16);
    store_val(out_f, out_h, base + 148, pub_hp_frac, a.as_fp16);
    store_val(out_f, out_h, base + 149, max_hp * (1.0f / 512.0f), a.as_fp16);
    store_val(out_f, out_h, base + 150, float(is_alive), a.as_fp16);
    store_val(out_f, out_h, base + 151, float(has_atk), a.as_fp16);
    store_val(out_f, out_h, base + 152, (float(total_pp) * float(is_alive)) * (1.0f / 128.0f), a.as_fp16);

    if (k < 6) {
      device const short* pr = i16 + b * I16_FIELDS + I16_OUR_PRIV + k * I16_OUR_PRIV_STRIDE;
      store_val(out_f, out_h, base + 153, max_hp > 0.0f ? (float(pr[0]) / max_hp) : 0.0f, a.as_fp16);
      for (uint j = 0; j < 4; j++)
        store_val(out_f, out_h, base + 154 + j, float(pr[1 + j]) * (1.0f / 512.0f), a.as_fp16);
      const float sscale[5] = {0.001f, 1.0f / 256.0f, 0.001f, 1.0f / 256.0f, 1.0f};
      for (uint j = 0; j < 5; j++)
        store_val(out_f, out_h, base + 158 + j, float(pr[5 + j]) * sscale[j], a.as_fp16);
    } else {
      for (uint j = 0; j < 10; j++)
        store_val(out_f, out_h, base + 153 + j, 0.0f, a.as_fp16);
    }
    for (uint j = 163; j < MON_IN_PAD; j++)
      store_val(out_f, out_h, base + j, 0.0f, a.as_fp16);
  }
}

// 1 SIMD-group (32 threads) per active side (2*B threadgroups of 32 threads)
kernel void unpack_active(device const uchar* u8 [[buffer(0)]],
                          device const short* i16 [[buffer(1)]],
                          device const float* species_emb [[buffer(2)]],
                          device const float* type_emb [[buffer(3)]],
                          device const float* move_emb [[buffer(4)]],
                          device const float* ms_w [[buffer(5)]],
                          device const float* ms_b [[buffer(6)]],
                          device float* out_f [[buffer(7)]],
                          device half* out_h [[buffer(8)]],
                          constant UnpackArgs& a [[buffer(9)]],
                          uint idx [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
  if (idx >= a.B * 2) return;
  uint b = idx >> 1;
  uint s = idx & 1u;
  device const uchar* au = u8 + b * U8_FIELDS + U8_ACTIVE + s * U8_ACTIVE_STRIDE;
  device const short* ai = i16 + b * I16_FIELDS + I16_ACTIVE + s * I16_ACTIVE_STRIDE;
  uint base = idx * ACTIVE_IN_PAD;

  uint sp = au[0] < SPECIES_N ? au[0] : 0;
  uint t1 = au[1] < TYPES_N ? au[1] : 0;
  uint t2 = au[2] < TYPES_N ? au[2] : 0;
  uint dm = au[3] < MOVES_N ? au[3] : 0;

  store_val(out_f, out_h, base + lane, species_emb[sp * 64 + lane], a.as_fp16);
  store_val(out_f, out_h, base + 32 + lane, species_emb[sp * 64 + 32 + lane], a.as_fp16);
  if (lane < 16) {
    store_val(out_f, out_h, base + 64 + lane, type_emb[t1 * 16 + lane], a.as_fp16);
    store_val(out_f, out_h, base + 80 + lane, type_emb[t2 * 16 + lane], a.as_fp16);
  }
  store_val(out_f, out_h, base + 96 + lane, move_emb[dm * 64 + lane], a.as_fp16);
  store_val(out_f, out_h, base + 96 + 32 + lane, move_emb[dm * 64 + 32 + lane], a.as_fp16);

  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint j = 0; j < 4; j++) {
    uchar mid = au[4 + j];
    if (mid == 0) continue;
    uint mid_c = mid < MOVES_N ? mid : 0;
    uchar mpp = au[8 + j];
    uchar mmax = au[12 + j];
    bool has_pp = mmax > 0;
    float s0 = (has_pp && mpp == 0) ? 1.0f : 0.0f;
    float s1 = (has_pp && mpp == 1) ? 1.0f : 0.0f;
    float s2 = has_pp ? (float(mpp) / float(mmax)) : 0.0f;
    float s3 = float(mpp) * (1.0f / 64.0f);
    float s4 = 1.0f;

    device const float* me = move_emb + mid_c * 64;
    device const float* w0 = ms_w + lane * MOVESET_IN;
    device const float* w1 = ms_w + (lane + 32) * MOVESET_IN;
    float z0 = ms_b[lane];
    float z1 = ms_b[lane + 32];
    for (uint i = 0; i < 64; i++) {
      float mv = me[i];
      z0 += w0[i] * mv;
      z1 += w1[i] * mv;
    }
    z0 += w0[64] * s0 + w0[65] * s1 + w0[66] * s2 + w0[67] * s3 + w0[68] * s4;
    z1 += w1[64] * s0 + w1[65] * s1 + w1[66] * s2 + w1[67] * s3 + w1[68] * s4;
    acc0 += silu_f(z0);
    acc1 += silu_f(z1);
  }
  store_val(out_f, out_h, base + 160 + lane, acc0, a.as_fp16);
  store_val(out_f, out_h, base + 160 + 32 + lane, acc1, a.as_fp16);

  if (lane == 0) {
    for (uint j = 224; j < 248; j++)
      store_val(out_f, out_h, base + j, 0.0f, a.as_fp16);
    store_val(out_f, out_h, base + 224 + min(uint(au[16]), 4u), 1.0f, a.as_fp16);
    store_val(out_f, out_h, base + 229 + min(uint(au[17]), 5u), 1.0f, a.as_fp16);
    store_val(out_f, out_h, base + 235 + min(uint(au[18]), 3u), 1.0f, a.as_fp16);
    store_val(out_f, out_h, base + 239 + min(uint(au[19]), 8u), 1.0f, a.as_fp16);

    for (uint j = 0; j < 4; j++)
      store_val(out_f, out_h, base + 248 + j, float(ai[j]) * (1.0f / 512.0f), a.as_fp16);
    for (uint j = 0; j < 6; j++)
      store_val(out_f, out_h, base + 252 + j, float(ai[4 + j]) * (1.0f / 6.0f), a.as_fp16);
    uint vb = uint(ushort(ai[10]));
    for (uint j = 0; j < 16; j++)
      store_val(out_f, out_h, base + 258 + j, float((vb >> j) & 1u), a.as_fp16);
    store_val(out_f, out_h, base + 274, float(ai[11]) * (1.0f / 256.0f), a.as_fp16);
    store_val(out_f, out_h, base + 275, float(ai[12]) * (1.0f / 15.0f), a.as_fp16);
    store_val(out_f, out_h, base + 276, float(ai[13]) * (1.0f / 512.0f), a.as_fp16);
    for (uint j = 277; j < ACTIVE_IN_PAD; j++)
      store_val(out_f, out_h, base + j, 0.0f, a.as_fp16);
  }
}

// Assemble [B, 18, d] from P2 MLP outputs + role embeddings
struct AssembleArgs {
  uint B, d;
};

kernel void assemble_f32(device const float* field_out [[buffer(0)]],
                         device const float* move_out [[buffer(1)]],
                         device const float* mon_out [[buffer(2)]],
                         device const float* act_out [[buffer(3)]],
                         device const uchar* act_gate [[buffer(4)]],
                         device const float* roles [[buffer(5)]], // 7 * d: cls,field,our_move,our_act,our_bench,foe_act,foe_bench
                         device float* x [[buffer(6)]],
                         constant AssembleArgs& a [[buffer(7)]],
                         uint2 gid [[thread_position_in_grid]]) {
  uint i = gid.x;
  uint bt = gid.y;
  if (i >= a.d || bt >= a.B * TOKENS) return;
  uint b = bt / TOKENS;
  uint t = bt % TOKENS;
  float v = 0.0f;
  if (t == 0) {
    v = roles[0 * a.d + i];
  } else if (t == 1) {
    v = field_out[b * a.d + i] + roles[1 * a.d + i];
  } else if (t < 6) {
    v = move_out[(b * 4 + (t - 2)) * a.d + i] + roles[2 * a.d + i];
  } else if (t == 6) {
    float g = act_gate[b * 2 + 0] ? 1.0f : 0.0f;
    v = mon_out[(b * 12 + 0) * a.d + i] + g * act_out[(b * 2 + 0) * a.d + i] + roles[3 * a.d + i];
  } else if (t < 12) {
    v = mon_out[(b * 12 + (t - 6)) * a.d + i] + roles[4 * a.d + i];
  } else if (t == 12) {
    float g = act_gate[b * 2 + 1] ? 1.0f : 0.0f;
    v = mon_out[(b * 12 + 6) * a.d + i] + g * act_out[(b * 2 + 1) * a.d + i] + roles[5 * a.d + i];
  } else {
    v = mon_out[(b * 12 + (t - 6)) * a.d + i] + roles[6 * a.d + i];
  }
  x[bt * a.d + i] = v;
}

kernel void assemble_f16(device const half* field_out [[buffer(0)]],
                         device const half* move_out [[buffer(1)]],
                         device const half* mon_out [[buffer(2)]],
                         device const half* act_out [[buffer(3)]],
                         device const uchar* act_gate [[buffer(4)]],
                         device const float* roles [[buffer(5)]],
                         device half* x [[buffer(6)]],
                         constant AssembleArgs& a [[buffer(7)]],
                         uint2 gid [[thread_position_in_grid]]) {
  uint i = gid.x;
  uint bt = gid.y;
  if (i >= a.d || bt >= a.B * TOKENS) return;
  uint b = bt / TOKENS;
  uint t = bt % TOKENS;
  float v = 0.0f;
  if (t == 0) {
    v = roles[0 * a.d + i];
  } else if (t == 1) {
    v = float(field_out[b * a.d + i]) + roles[1 * a.d + i];
  } else if (t < 6) {
    v = float(move_out[(b * 4 + (t - 2)) * a.d + i]) + roles[2 * a.d + i];
  } else if (t == 6) {
    float g = act_gate[b * 2 + 0] ? 1.0f : 0.0f;
    v = float(mon_out[(b * 12 + 0) * a.d + i]) + g * float(act_out[(b * 2 + 0) * a.d + i]) + roles[3 * a.d + i];
  } else if (t < 12) {
    v = float(mon_out[(b * 12 + (t - 6)) * a.d + i]) + roles[4 * a.d + i];
  } else if (t == 12) {
    float g = act_gate[b * 2 + 1] ? 1.0f : 0.0f;
    v = float(mon_out[(b * 12 + 6) * a.d + i]) + g * float(act_out[(b * 2 + 1) * a.d + i]) + roles[5 * a.d + i];
  } else {
    v = float(mon_out[(b * 12 + (t - 6)) * a.d + i]) + roles[6 * a.d + i];
  }
  x[bt * a.d + i] = half(v);
}

// ============================================================================
// 2. GEMM Kernels: y[M, N] (+)= f(x[M, K] * W[N, K]^T + b)
//    All K are multiples of 16.
// ============================================================================

struct GemmArgs {
  uint M, N, K;
  uint has_bias, silu, accumulate;
};

constant constexpr uint BM = 64, BN = 64, BK = 32, LDS_F32 = BK + 4, LDS_F16 = BK + 8;

kernel void gemm_f32(device const float* x [[buffer(0)]],
                     device const float* W [[buffer(1)]],
                     device const float* bias [[buffer(2)]],
                     device float* y [[buffer(3)]],
                     constant GemmArgs& a [[buffer(4)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float smem[(BM + BN) * LDS_F32];
  threadgroup float* As = smem;
  threadgroup float* Bs = smem + BM * LDS_F32;
  const uint m0 = tg.y * BM, n0 = tg.x * BN;
  const uint sm = sg >> 1, sn = sg & 1u;

  simdgroup_float8x8 acc[4][4];
  for (uint i = 0; i < 4; i++)
    for (uint j = 0; j < 4; j++)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);

  for (uint k0 = 0; k0 < a.K; k0 += BK) {
    for (uint e = tid; e < BM * BK / 4; e += SG * 32) {
      const uint r = e / (BK / 4), c = (e % (BK / 4)) * 4, k = k0 + c;
      float4 va = 0.0f, vb = 0.0f;
      const uint m = m0 + r, n = n0 + r;
      if (m < a.M && k < a.K) va = *(device const float4*)(x + m * a.K + k);
      if (n < a.N && k < a.K) vb = *(device const float4*)(W + n * a.K + k);
      *(threadgroup float4*)(As + r * LDS_F32 + c) = va;
      *(threadgroup float4*)(Bs + r * LDS_F32 + c) = vb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < BK; kk += 8) {
      simdgroup_float8x8 af[4], bf[4];
      for (uint i = 0; i < 4; i++) simdgroup_load(af[i], As + (sm * 32 + i * 8) * LDS_F32 + kk, LDS_F32);
      for (uint j = 0; j < 4; j++) simdgroup_load(bf[j], Bs + (sn * 32 + j * 8) * LDS_F32 + kk, LDS_F32, ulong2(0, 0), true);
      for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++)
          simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* Cs = smem;
  for (uint i = 0; i < 4; i++)
    for (uint j = 0; j < 4; j++)
      simdgroup_store(acc[i][j], Cs + (sm * 32 + i * 8) * BN + sn * 32 + j * 8, BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < BM * BN; e += SG * 32) {
    const uint m = m0 + e / BN, n = n0 + e % BN;
    if (m >= a.M || n >= a.N) continue;
    float v = Cs[e];
    if (a.has_bias) v += bias[n];
    if (a.silu) v = silu_f(v);
    device float* o = y + m * a.N + n;
    *o = a.accumulate ? (*o + v) : v;
  }
}

// FP16 weights & activations with FP32 accumulation (simdgroup_half8x8 -> simdgroup_float8x8)
kernel void gemm_f16(device const half* x [[buffer(0)]],
                     device const half* W [[buffer(1)]],
                     device const float* bias [[buffer(2)]],
                     device half* y [[buffer(3)]],
                     constant GemmArgs& a [[buffer(4)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
  // Reuse threadgroup memory: first for half tiles As/Bs, then float Cs [64*64].
  threadgroup float smem[BM * BN];
  threadgroup half* As = (threadgroup half*)smem;
  threadgroup half* Bs = As + BM * LDS_F16;
  const uint m0 = tg.y * BM, n0 = tg.x * BN;
  const uint sm = sg >> 1, sn = sg & 1u;

  simdgroup_float8x8 acc[4][4];
  for (uint i = 0; i < 4; i++)
    for (uint j = 0; j < 4; j++)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);

  for (uint k0 = 0; k0 < a.K; k0 += BK) {
    for (uint e = tid; e < BM * BK / 4; e += SG * 32) {
      const uint r = e / (BK / 4), c = (e % (BK / 4)) * 4, k = k0 + c;
      half4 va = half4(0.0h), vb = half4(0.0h);
      const uint m = m0 + r, n = n0 + r;
      if (m < a.M && k < a.K) va = *(device const half4*)(x + m * a.K + k);
      if (n < a.N && k < a.K) vb = *(device const half4*)(W + n * a.K + k);
      *(threadgroup half4*)(As + r * LDS_F16 + c) = va;
      *(threadgroup half4*)(Bs + r * LDS_F16 + c) = vb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < BK; kk += 8) {
      simdgroup_half8x8 af[4], bf[4];
      for (uint i = 0; i < 4; i++) simdgroup_load(af[i], As + (sm * 32 + i * 8) * LDS_F16 + kk, LDS_F16);
      for (uint j = 0; j < 4; j++) simdgroup_load(bf[j], Bs + (sn * 32 + j * 8) * LDS_F16 + kk, LDS_F16, ulong2(0, 0), true);
      for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++)
          simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* Cs = smem;
  for (uint i = 0; i < 4; i++)
    for (uint j = 0; j < 4; j++)
      simdgroup_store(acc[i][j], Cs + (sm * 32 + i * 8) * BN + sn * 32 + j * 8, BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < BM * BN; e += SG * 32) {
    const uint m = m0 + e / BN, n = n0 + e % BN;
    if (m >= a.M || n >= a.N) continue;
    float v = Cs[e];
    if (a.has_bias) v += bias[n];
    if (a.silu) v = silu_f(v);
    device half* o = y + m * a.N + n;
    *o = a.accumulate ? half(float(*o) + v) : half(v);
  }
}

// Optimized FP16 GEMM (FP32 accum + vectorized half4 epilogue; N % 4 == 0).
kernel void gemm_f16_opt(device const half* x [[buffer(0)]],
                         device const half* W [[buffer(1)]],
                         device const float* bias [[buffer(2)]],
                         device half* y [[buffer(3)]],
                         constant GemmArgs& a [[buffer(4)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float smem[BM * BN];
  threadgroup half* As = (threadgroup half*)smem;
  threadgroup half* Bs = As + BM * LDS_F16;
  const uint m0 = tg.y * BM, n0 = tg.x * BN;
  const uint sm = sg >> 1, sn = sg & 1u;

  simdgroup_float8x8 acc[4][4];
  for (uint i = 0; i < 4; i++)
    for (uint j = 0; j < 4; j++)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);

  for (uint k0 = 0; k0 < a.K; k0 += BK) {
    for (uint e = tid; e < BM * BK / 4; e += SG * 32) {
      const uint r = e / (BK / 4), c = (e % (BK / 4)) * 4, k = k0 + c;
      half4 va = half4(0.0h), vb = half4(0.0h);
      const uint m = m0 + r, n = n0 + r;
      if (m < a.M && k < a.K) va = *(device const half4*)(x + m * a.K + k);
      if (n < a.N && k < a.K) vb = *(device const half4*)(W + n * a.K + k);
      *(threadgroup half4*)(As + r * LDS_F16 + c) = va;
      *(threadgroup half4*)(Bs + r * LDS_F16 + c) = vb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < BK; kk += 8) {
      simdgroup_half8x8 af[4], bf[4];
      for (uint i = 0; i < 4; i++) simdgroup_load(af[i], As + (sm * 32 + i * 8) * LDS_F16 + kk, LDS_F16);
      for (uint j = 0; j < 4; j++) simdgroup_load(bf[j], Bs + (sn * 32 + j * 8) * LDS_F16 + kk, LDS_F16, ulong2(0, 0), true);
      for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++)
          simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* Cs = smem;
  for (uint i = 0; i < 4; i++)
    for (uint j = 0; j < 4; j++)
      simdgroup_store(acc[i][j], Cs + (sm * 32 + i * 8) * BN + sn * 32 + j * 8, BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < (BM * BN) / 4; e += SG * 32) {
    const uint r = e / (BN / 4), c = (e % (BN / 4)) * 4;
    const uint m = m0 + r, n = n0 + c;
    if (m >= a.M || n >= a.N) continue;
    float4 v = *(threadgroup float4*)(Cs + r * BN + c);
    if (a.has_bias) v += *(device const float4*)(bias + n);
    if (a.silu) v = float4(silu_f(v.x), silu_f(v.y), silu_f(v.z), silu_f(v.w));
    device half4* o = (device half4*)(y + m * a.N + n);
    *o = a.accumulate ? half4(float4(*o) + v) : half4(v);
  }
}

// Pure FP16-accumulating GEMM (simdgroup_half8x8 accum + direct simdgroup_store
// when no epilogue fusion is needed and tile is in-bounds).
kernel void gemm_f16_hacc(device const half* x [[buffer(0)]],
                          device const half* W [[buffer(1)]],
                          device const float* bias [[buffer(2)]],
                          device half* y [[buffer(3)]],
                          constant GemmArgs& a [[buffer(4)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half smem[(BM + BN) * LDS_F16]; // 10240 bytes (also >= BM*BN*2 = 8192)
  threadgroup half* As = smem;
  threadgroup half* Bs = smem + BM * LDS_F16;
  const uint m0 = tg.y * BM, n0 = tg.x * BN;
  const uint sm = sg >> 1, sn = sg & 1u;

  simdgroup_half8x8 acc[4][4];
  for (uint i = 0; i < 4; i++)
    for (uint j = 0; j < 4; j++)
      acc[i][j] = make_filled_simdgroup_matrix<half, 8>(0.0h);

  for (uint k0 = 0; k0 < a.K; k0 += BK) {
    for (uint e = tid; e < BM * BK / 4; e += SG * 32) {
      const uint r = e / (BK / 4), c = (e % (BK / 4)) * 4, k = k0 + c;
      half4 va = half4(0.0h), vb = half4(0.0h);
      const uint m = m0 + r, n = n0 + r;
      if (m < a.M && k < a.K) va = *(device const half4*)(x + m * a.K + k);
      if (n < a.N && k < a.K) vb = *(device const half4*)(W + n * a.K + k);
      *(threadgroup half4*)(As + r * LDS_F16 + c) = va;
      *(threadgroup half4*)(Bs + r * LDS_F16 + c) = vb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < BK; kk += 8) {
      simdgroup_half8x8 af[4], bf[4];
      for (uint i = 0; i < 4; i++) simdgroup_load(af[i], As + (sm * 32 + i * 8) * LDS_F16 + kk, LDS_F16);
      for (uint j = 0; j < 4; j++) simdgroup_load(bf[j], Bs + (sn * 32 + j * 8) * LDS_F16 + kk, LDS_F16, ulong2(0, 0), true);
      for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++)
          simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!a.has_bias && !a.silu && !a.accumulate && (m0 + BM <= a.M) && (n0 + BN <= a.N)) {
    for (uint i = 0; i < 4; i++)
      for (uint j = 0; j < 4; j++)
        simdgroup_store(acc[i][j], y + (m0 + sm * 32 + i * 8) * a.N + (n0 + sn * 32 + j * 8), a.N);
    return;
  }
  threadgroup half* Cs = smem;
  for (uint i = 0; i < 4; i++)
    for (uint j = 0; j < 4; j++)
      simdgroup_store(acc[i][j], Cs + (sm * 32 + i * 8) * BN + sn * 32 + j * 8, BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < (BM * BN) / 4; e += SG * 32) {
    const uint r = e / (BN / 4), c = (e % (BN / 4)) * 4;
    const uint m = m0 + r, n = n0 + c;
    if (m >= a.M || n >= a.N) continue;
    float4 v = float4(*(threadgroup half4*)(Cs + r * BN + c));
    if (a.has_bias) v += *(device const float4*)(bias + n);
    if (a.silu) v = float4(silu_f(v.x), silu_f(v.y), silu_f(v.z), silu_f(v.w));
    device half4* o = (device half4*)(y + m * a.N + n);
    *o = a.accumulate ? half4(float4(*o) + v) : half4(v);
  }
}

// Fused w12 + SwiGLU: y[M, ff] = silu(x[M, K] * W1[ff, K]^T) * (x[M, K] * W2[ff, K]^T)
// Reads x tile once for both W1 and W2, eliminating the [M, 2*ff] intermediate.
// BM_SW = 32, BN = 64, BK = 32 -> 4 SGs, each SG owns 16x32 = 2x4 tiles for a and b.
constant constexpr uint BM_SW = 32;
kernel void gemm_f16_swiglu(device const half* x [[buffer(0)]],
                            device const half* W12 [[buffer(1)]],
                            device half* y [[buffer(2)]],
                            constant GemmArgs& a [[buffer(3)]], // N = ff, K = d
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float smem[BM_SW * BN * 2]; // 16384 bytes (As+Bs1+Bs2 = 12800 bytes)
  threadgroup half* As = (threadgroup half*)smem;
  threadgroup half* Bs1 = As + BM_SW * LDS_F16;
  threadgroup half* Bs2 = Bs1 + BN * LDS_F16;
  const uint m0 = tg.y * BM_SW, n0 = tg.x * BN;
  const uint sm = sg >> 1, sn = sg & 1u;
  device const half* W1 = W12;
  device const half* W2 = W12 + a.N * a.K;

  simdgroup_float8x8 acc_a[2][4], acc_b[2][4];
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 4; j++) {
      acc_a[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
      acc_b[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

  for (uint k0 = 0; k0 < a.K; k0 += BK) {
    for (uint e = tid; e < BM_SW * BK / 4; e += SG * 32) {
      const uint r = e / (BK / 4), c = (e % (BK / 4)) * 4, k = k0 + c;
      half4 va = half4(0.0h);
      const uint m = m0 + r;
      if (m < a.M && k < a.K) va = *(device const half4*)(x + m * a.K + k);
      *(threadgroup half4*)(As + r * LDS_F16 + c) = va;
    }
    for (uint e = tid; e < BN * BK / 4; e += SG * 32) {
      const uint r = e / (BK / 4), c = (e % (BK / 4)) * 4, k = k0 + c;
      half4 vb1 = half4(0.0h), vb2 = half4(0.0h);
      const uint n = n0 + r;
      if (n < a.N && k < a.K) {
        vb1 = *(device const half4*)(W1 + n * a.K + k);
        vb2 = *(device const half4*)(W2 + n * a.K + k);
      }
      *(threadgroup half4*)(Bs1 + r * LDS_F16 + c) = vb1;
      *(threadgroup half4*)(Bs2 + r * LDS_F16 + c) = vb2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < BK; kk += 8) {
      simdgroup_half8x8 af[2], bf1[4], bf2[4];
      for (uint i = 0; i < 2; i++) simdgroup_load(af[i], As + (sm * 16 + i * 8) * LDS_F16 + kk, LDS_F16);
      for (uint j = 0; j < 4; j++) {
        simdgroup_load(bf1[j], Bs1 + (sn * 32 + j * 8) * LDS_F16 + kk, LDS_F16, ulong2(0, 0), true);
        simdgroup_load(bf2[j], Bs2 + (sn * 32 + j * 8) * LDS_F16 + kk, LDS_F16, ulong2(0, 0), true);
      }
      for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 4; j++) {
          simdgroup_multiply_accumulate(acc_a[i][j], af[i], bf1[j], acc_a[i][j]);
          simdgroup_multiply_accumulate(acc_b[i][j], af[i], bf2[j], acc_b[i][j]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* Cs_a = smem;
  threadgroup float* Cs_b = smem + BM_SW * BN;
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 4; j++) {
      simdgroup_store(acc_a[i][j], Cs_a + (sm * 16 + i * 8) * BN + sn * 32 + j * 8, BN);
      simdgroup_store(acc_b[i][j], Cs_b + (sm * 16 + i * 8) * BN + sn * 32 + j * 8, BN);
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < (BM_SW * BN) / 4; e += SG * 32) {
    const uint r = e / (BN / 4), c = (e % (BN / 4)) * 4;
    const uint m = m0 + r, n = n0 + c;
    if (m >= a.M || n >= a.N) continue;
    float4 va = *(threadgroup float4*)(Cs_a + r * BN + c);
    float4 vb = *(threadgroup float4*)(Cs_b + r * BN + c);
    float4 res = float4(silu_f(va.x) * vb.x, silu_f(va.y) * vb.y, silu_f(va.z) * vb.z, silu_f(va.w) * vb.w);
    *(device half4*)(y + m * a.N + n) = half4(res);
  }
}

// Fused w12 + SwiGLU with pure FP16 accumulation (simdgroup_half8x8)
kernel void gemm_f16_swiglu_hacc(device const half* x [[buffer(0)]],
                                 device const half* W12 [[buffer(1)]],
                                 device half* y [[buffer(2)]],
                                 constant GemmArgs& a [[buffer(3)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half smem[(BM_SW + 2 * BN) * LDS_F16]; // 12800 bytes (>= BM_SW*BN*2*2 = 8192)
  threadgroup half* As = smem;
  threadgroup half* Bs1 = As + BM_SW * LDS_F16;
  threadgroup half* Bs2 = Bs1 + BN * LDS_F16;
  const uint m0 = tg.y * BM_SW, n0 = tg.x * BN;
  const uint sm = sg >> 1, sn = sg & 1u;
  device const half* W1 = W12;
  device const half* W2 = W12 + a.N * a.K;

  simdgroup_half8x8 acc_a[2][4], acc_b[2][4];
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 4; j++) {
      acc_a[i][j] = make_filled_simdgroup_matrix<half, 8>(0.0h);
      acc_b[i][j] = make_filled_simdgroup_matrix<half, 8>(0.0h);
    }

  for (uint k0 = 0; k0 < a.K; k0 += BK) {
    for (uint e = tid; e < BM_SW * BK / 4; e += SG * 32) {
      const uint r = e / (BK / 4), c = (e % (BK / 4)) * 4, k = k0 + c;
      half4 va = half4(0.0h);
      const uint m = m0 + r;
      if (m < a.M && k < a.K) va = *(device const half4*)(x + m * a.K + k);
      *(threadgroup half4*)(As + r * LDS_F16 + c) = va;
    }
    for (uint e = tid; e < BN * BK / 4; e += SG * 32) {
      const uint r = e / (BK / 4), c = (e % (BK / 4)) * 4, k = k0 + c;
      half4 vb1 = half4(0.0h), vb2 = half4(0.0h);
      const uint n = n0 + r;
      if (n < a.N && k < a.K) {
        vb1 = *(device const half4*)(W1 + n * a.K + k);
        vb2 = *(device const half4*)(W2 + n * a.K + k);
      }
      *(threadgroup half4*)(Bs1 + r * LDS_F16 + c) = vb1;
      *(threadgroup half4*)(Bs2 + r * LDS_F16 + c) = vb2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < BK; kk += 8) {
      simdgroup_half8x8 af[2], bf1[4], bf2[4];
      for (uint i = 0; i < 2; i++) simdgroup_load(af[i], As + (sm * 16 + i * 8) * LDS_F16 + kk, LDS_F16);
      for (uint j = 0; j < 4; j++) {
        simdgroup_load(bf1[j], Bs1 + (sn * 32 + j * 8) * LDS_F16 + kk, LDS_F16, ulong2(0, 0), true);
        simdgroup_load(bf2[j], Bs2 + (sn * 32 + j * 8) * LDS_F16 + kk, LDS_F16, ulong2(0, 0), true);
      }
      for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 4; j++) {
          simdgroup_multiply_accumulate(acc_a[i][j], af[i], bf1[j], acc_a[i][j]);
          simdgroup_multiply_accumulate(acc_b[i][j], af[i], bf2[j], acc_b[i][j]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup half* Cs_a = smem;
  threadgroup half* Cs_b = smem + BM_SW * BN;
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 4; j++) {
      simdgroup_store(acc_a[i][j], Cs_a + (sm * 16 + i * 8) * BN + sn * 32 + j * 8, BN);
      simdgroup_store(acc_b[i][j], Cs_b + (sm * 16 + i * 8) * BN + sn * 32 + j * 8, BN);
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < (BM_SW * BN) / 4; e += SG * 32) {
    const uint r = e / (BN / 4), c = (e % (BN / 4)) * 4;
    const uint m = m0 + r, n = n0 + c;
    if (m >= a.M || n >= a.N) continue;
    float4 va = float4(*(threadgroup half4*)(Cs_a + r * BN + c));
    float4 vb = float4(*(threadgroup half4*)(Cs_b + r * BN + c));
    float4 res = float4(silu_f(va.x) * vb.x, silu_f(va.y) * vb.y, silu_f(va.z) * vb.z, silu_f(va.w) * vb.w);
    *(device half4*)(y + m * a.N + n) = half4(res);
  }
}

// Small-M FP16 GEMM (8 < M <= 32, e.g. B=1 with BT=18): BM=16, BN=64, BK=32.
// 4 SIMD-groups split N (each SG owns 16x16 = 2x2 simdgroup_float8x8).
constant constexpr uint BM16 = 16;
kernel void gemm_f16_m16(device const half* x [[buffer(0)]],
                         device const half* W [[buffer(1)]],
                         device const float* bias [[buffer(2)]],
                         device half* y [[buffer(3)]],
                         constant GemmArgs& a [[buffer(4)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float smem[(BM16 + BN) * LDS_F16]; // enough for As+Bs and Cs[16*64]
  threadgroup half* As = (threadgroup half*)smem;
  threadgroup half* Bs = As + BM16 * LDS_F16;
  const uint m0 = tg.y * BM16, n0 = tg.x * BN;

  simdgroup_float8x8 acc[2][2];
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 2; j++)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);

  for (uint k0 = 0; k0 < a.K; k0 += BK) {
    for (uint e = tid; e < BM16 * BK / 4; e += SG * 32) {
      const uint r = e / (BK / 4), c = (e % (BK / 4)) * 4, k = k0 + c;
      half4 va = half4(0.0h);
      const uint m = m0 + r;
      if (m < a.M && k < a.K) va = *(device const half4*)(x + m * a.K + k);
      *(threadgroup half4*)(As + r * LDS_F16 + c) = va;
    }
    for (uint e = tid; e < BN * BK / 4; e += SG * 32) {
      const uint r = e / (BK / 4), c = (e % (BK / 4)) * 4, k = k0 + c;
      half4 vb = half4(0.0h);
      const uint n = n0 + r;
      if (n < a.N && k < a.K) vb = *(device const half4*)(W + n * a.K + k);
      *(threadgroup half4*)(Bs + r * LDS_F16 + c) = vb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < BK; kk += 8) {
      simdgroup_half8x8 af[2], bf[2];
      for (uint i = 0; i < 2; i++) simdgroup_load(af[i], As + (i * 8) * LDS_F16 + kk, LDS_F16);
      for (uint j = 0; j < 2; j++) simdgroup_load(bf[j], Bs + (sg * 16 + j * 8) * LDS_F16 + kk, LDS_F16, ulong2(0, 0), true);
      for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++)
          simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* Cs = smem;
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 2; j++)
      simdgroup_store(acc[i][j], Cs + (i * 8) * BN + sg * 16 + j * 8, BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < BM16 * BN; e += SG * 32) {
    const uint m = m0 + e / BN, n = n0 + e % BN;
    if (m >= a.M || n >= a.N) continue;
    float v = Cs[e];
    if (a.has_bias) v += bias[n];
    if (a.silu) v = silu_f(v);
    device half* o = y + m * a.N + n;
    *o = a.accumulate ? half(float(*o) + v) : half(v);
  }
}

// Slim FP16 GEMM / multi-row GEMV for M <= 8 (e.g., B=1 field/active/policy_q/value_only):
// 1 SIMD-group (32 lanes) per output column n; reads W[n, :] once and accumulates
// all M rows in registers with simd_sum. Grid: (N, 1, 1) threadgroups of 32 threads.
kernel void gemm_f16_slim(device const half* x [[buffer(0)]],
                          device const half* W [[buffer(1)]],
                          device const float* bias [[buffer(2)]],
                          device half* y [[buffer(3)]],
                          constant GemmArgs& a [[buffer(4)]],
                          uint n [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
  if (n >= a.N) return;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  device const half* Wn = W + n * a.K;
  uint k4 = a.K >> 2;
  for (uint idx = lane; idx < k4; idx += 32) {
    float4 wv = float4(*(device const half4*)(Wn + (idx << 2)));
    for (uint m = 0; m < a.M; m++) {
      float4 xv = float4(*(device const half4*)(x + m * a.K + (idx << 2)));
      acc[m] += dot(xv, wv);
    }
  }
  float bval = a.has_bias ? bias[n] : 0.0f;
  for (uint m = 0; m < a.M; m++) {
    float v = simd_sum(acc[m]);
    if (lane == 0) {
      v += bval;
      if (a.silu) v = silu_f(v);
      device half* o = y + m * a.N + n;
      *o = a.accumulate ? half(float(*o) + v) : half(v);
    }
  }
}

// ============================================================================
// 3. RMSNorm (FP32 accumulation, 1 SIMD-group per row, zero barriers)
// ============================================================================

struct RmsArgs {
  uint rows, d;
  float eps;
};

kernel void rms_norm_f32(device const float* x [[buffer(0)]],
                         device const float* w [[buffer(1)]],
                         device float* y [[buffer(2)]],
                         constant RmsArgs& a [[buffer(3)]],
                         uint r [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
  if (r >= a.rows) return;
  device const float* xr = x + r * a.d;
  device float* yr = y + r * a.d;
  float ss = 0.0f;
  for (uint i = lane; i < a.d; i += 32) {
    float v = xr[i];
    ss += v * v;
  }
  float inv = rsqrt(simd_sum(ss) / float(a.d) + a.eps);
  for (uint i = lane; i < a.d; i += 32)
    yr[i] = xr[i] * inv * w[i];
}

kernel void rms_norm_f16(device const half* x [[buffer(0)]],
                         device const float* w [[buffer(1)]],
                         device half* y [[buffer(2)]],
                         constant RmsArgs& a [[buffer(3)]],
                         uint r [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
  if (r >= a.rows) return;
  device const half* xr = x + r * a.d;
  device half* yr = y + r * a.d;
  float ss = 0.0f;
  for (uint i = lane; i < a.d; i += 32) {
    float v = float(xr[i]);
    ss += v * v;
  }
  float inv = rsqrt(simd_sum(ss) / float(a.d) + a.eps);
  for (uint i = lane; i < a.d; i += 32)
    yr[i] = half(float(xr[i]) * inv * w[i]);
}

// ============================================================================
// 4. Bidirectional T=18 SDPA (register-resident online softmax, zero barriers)
//    Supports Dh <= 64 (rby5: 64, rby5_alt: 64, rby5_tiny: 32).
// ============================================================================

struct SdpaArgs {
  uint B, d, heads, d_head;
  float scale;
};

// Full T=18 bidirectional attention: 1 SIMD-group per (b, head, tq)
kernel void sdpa_t18_f32(device const float* qkv [[buffer(0)]],
                         device float* attn [[buffer(1)]],
                         constant SdpaArgs& a [[buffer(2)]],
                         uint idx [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
  uint total = a.B * a.heads * TOKENS;
  if (idx >= total) return;
  uint tq = idx % TOKENS;
  uint tmp = idx / TOKENS;
  uint head = tmp % a.heads;
  uint b = tmp / a.heads;

  uint c0 = lane;
  uint c1 = lane + 32;
  bool has0 = c0 < a.d_head;
  bool has1 = c1 < a.d_head;

  device const float* qb = qkv + b * TOKENS * 3 * a.d;
  device const float* q = qb + tq * 3 * a.d + head * a.d_head;
  float q0 = has0 ? q[c0] : 0.0f;
  float q1 = has1 ? q[c1] : 0.0f;

  float m = -INFINITY;
  float l = 0.0f;
  float o0 = 0.0f, o1 = 0.0f;

  for (uint tk = 0; tk < TOKENS; tk++) {
    device const float* k = qb + tk * 3 * a.d + a.d + head * a.d_head;
    device const float* v = qb + tk * 3 * a.d + 2 * a.d + head * a.d_head;
    float k0 = has0 ? k[c0] : 0.0f;
    float k1 = has1 ? k[c1] : 0.0f;
    float s = simd_sum(q0 * k0 + q1 * k1) * a.scale;
    float m_new = max(m, s);
    float alpha = exp(m - m_new);
    float p = exp(s - m_new);
    l = l * alpha + p;
    o0 = o0 * alpha + p * (has0 ? v[c0] : 0.0f);
    o1 = o1 * alpha + p * (has1 ? v[c1] : 0.0f);
    m = m_new;
  }
  float inv = 1.0f / l;
  device float* out = attn + (b * TOKENS + tq) * a.d + head * a.d_head;
  if (has0) out[c0] = o0 * inv;
  if (has1) out[c1] = o1 * inv;
}

kernel void sdpa_t18_f16(device const half* qkv [[buffer(0)]],
                         device half* attn [[buffer(1)]],
                         constant SdpaArgs& a [[buffer(2)]],
                         uint idx [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
  uint total = a.B * a.heads * TOKENS;
  if (idx >= total) return;
  uint tq = idx % TOKENS;
  uint tmp = idx / TOKENS;
  uint head = tmp % a.heads;
  uint b = tmp / a.heads;

  uint c0 = lane;
  uint c1 = lane + 32;
  bool has0 = c0 < a.d_head;
  bool has1 = c1 < a.d_head;

  device const half* qb = qkv + b * TOKENS * 3 * a.d;
  device const half* q = qb + tq * 3 * a.d + head * a.d_head;
  float q0 = has0 ? float(q[c0]) : 0.0f;
  float q1 = has1 ? float(q[c1]) : 0.0f;

  float m = -INFINITY;
  float l = 0.0f;
  float o0 = 0.0f, o1 = 0.0f;

  for (uint tk = 0; tk < TOKENS; tk++) {
    device const half* k = qb + tk * 3 * a.d + a.d + head * a.d_head;
    device const half* v = qb + tk * 3 * a.d + 2 * a.d + head * a.d_head;
    float k0 = has0 ? float(k[c0]) : 0.0f;
    float k1 = has1 ? float(k[c1]) : 0.0f;
    float s = simd_sum(q0 * k0 + q1 * k1) * a.scale;
    float m_new = max(m, s);
    float alpha = exp(m - m_new);
    float p = exp(s - m_new);
    l = l * alpha + p;
    o0 = o0 * alpha + p * (has0 ? float(v[c0]) : 0.0f);
    o1 = o1 * alpha + p * (has1 ? float(v[c1]) : 0.0f);
    m = m_new;
  }
  float inv = 1.0f / l;
  device half* out = attn + (b * TOKENS + tq) * a.d + head * a.d_head;
  if (has0) out[c0] = half(o0 * inv);
  if (has1) out[c1] = half(o1 * inv);
}

// Last-layer CLS-only SDPA for value_only: q0 [B, d], kv [B*18, 2*d] -> attn0 [B, d]
kernel void sdpa_cls_f32(device const float* q0_buf [[buffer(0)]],
                         device const float* kv_buf [[buffer(1)]],
                         device float* attn0 [[buffer(2)]],
                         constant SdpaArgs& a [[buffer(3)]],
                         uint idx [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
  if (idx >= a.B * a.heads) return;
  uint head = idx % a.heads;
  uint b = idx / a.heads;

  uint c0 = lane, c1 = lane + 32;
  bool has0 = c0 < a.d_head, has1 = c1 < a.d_head;
  device const float* q = q0_buf + b * a.d + head * a.d_head;
  float q0 = has0 ? q[c0] : 0.0f;
  float q1 = has1 ? q[c1] : 0.0f;

  device const float* kvb = kv_buf + b * TOKENS * 2 * a.d;
  float m = -INFINITY, l = 0.0f, o0 = 0.0f, o1 = 0.0f;
  for (uint tk = 0; tk < TOKENS; tk++) {
    device const float* k = kvb + tk * 2 * a.d + head * a.d_head;
    device const float* v = kvb + tk * 2 * a.d + a.d + head * a.d_head;
    float s = simd_sum(q0 * (has0 ? k[c0] : 0.0f) + q1 * (has1 ? k[c1] : 0.0f)) * a.scale;
    float m_new = max(m, s);
    float alpha = exp(m - m_new);
    float p = exp(s - m_new);
    l = l * alpha + p;
    o0 = o0 * alpha + p * (has0 ? v[c0] : 0.0f);
    o1 = o1 * alpha + p * (has1 ? v[c1] : 0.0f);
    m = m_new;
  }
  float inv = 1.0f / l;
  device float* out = attn0 + b * a.d + head * a.d_head;
  if (has0) out[c0] = o0 * inv;
  if (has1) out[c1] = o1 * inv;
}

kernel void sdpa_cls_f16(device const half* q0_buf [[buffer(0)]],
                         device const half* kv_buf [[buffer(1)]],
                         device half* attn0 [[buffer(2)]],
                         constant SdpaArgs& a [[buffer(3)]],
                         uint idx [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
  if (idx >= a.B * a.heads) return;
  uint head = idx % a.heads;
  uint b = idx / a.heads;

  uint c0 = lane, c1 = lane + 32;
  bool has0 = c0 < a.d_head, has1 = c1 < a.d_head;
  device const half* q = q0_buf + b * a.d + head * a.d_head;
  float q0 = has0 ? float(q[c0]) : 0.0f;
  float q1 = has1 ? float(q[c1]) : 0.0f;

  device const half* kvb = kv_buf + b * TOKENS * 2 * a.d;
  float m = -INFINITY, l = 0.0f, o0 = 0.0f, o1 = 0.0f;
  for (uint tk = 0; tk < TOKENS; tk++) {
    device const half* k = kvb + tk * 2 * a.d + head * a.d_head;
    device const half* v = kvb + tk * 2 * a.d + a.d + head * a.d_head;
    float s = simd_sum(q0 * (has0 ? float(k[c0]) : 0.0f) + q1 * (has1 ? float(k[c1]) : 0.0f)) * a.scale;
    float m_new = max(m, s);
    float alpha = exp(m - m_new);
    float p = exp(s - m_new);
    l = l * alpha + p;
    o0 = o0 * alpha + p * (has0 ? float(v[c0]) : 0.0f);
    o1 = o1 * alpha + p * (has1 ? float(v[c1]) : 0.0f);
    m = m_new;
  }
  float inv = 1.0f / l;
  device half* out = attn0 + b * a.d + head * a.d_head;
  if (has0) out[c0] = half(o0 * inv);
  if (has1) out[c1] = half(o1 * inv);
}

// ============================================================================
// 5. SwiGLU activation: out[r, i] = silu(in[r, i]) * in[r, ff + i]
// ============================================================================

struct SwigluArgs {
  uint rows, ff;
};

kernel void swiglu_f32(device const float* inp [[buffer(0)]],
                       device float* out [[buffer(1)]],
                       constant SwigluArgs& a [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]]) {
  uint i = gid.x;
  uint r = gid.y;
  if (i >= a.ff || r >= a.rows) return;
  float av = inp[r * 2 * a.ff + i];
  float bv = inp[r * 2 * a.ff + a.ff + i];
  out[r * a.ff + i] = silu_f(av) * bv;
}

kernel void swiglu_f16(device const half* inp [[buffer(0)]],
                       device half* out [[buffer(1)]],
                       constant SwigluArgs& a [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]]) {
  uint i = gid.x;
  uint r = gid.y;
  if (i >= a.ff || r >= a.rows) return;
  float av = float(inp[r * 2 * a.ff + i]);
  float bv = float(inp[r * 2 * a.ff + a.ff + i]);
  out[r * a.ff + i] = half(silu_f(av) * bv);
}

// ============================================================================
// 6. Gather helpers + Heads (Value head, Policy Q.K, Gumbel-max sampling)
// ============================================================================

struct GatherArgs {
  uint B, d;
};

// Copy token 0 from [B, 18, d] -> [B, d]
kernel void gather_cls_f32(device const float* x [[buffer(0)]],
                           device float* out [[buffer(1)]],
                           constant GatherArgs& a [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= a.d || gid.y >= a.B) return;
  out[gid.y * a.d + gid.x] = x[gid.y * TOKENS * a.d + gid.x];
}

kernel void gather_cls_f16(device const half* x [[buffer(0)]],
                           device half* out [[buffer(1)]],
                           constant GatherArgs& a [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= a.d || gid.y >= a.B) return;
  out[gid.y * a.d + gid.x] = x[gid.y * TOKENS * a.d + gid.x];
}

// Gather policy head inputs from final_norm output h [B, 18, d]:
//   q_in [B, 3*d] = [our_active(6), foe_active(12), field(1)]
//   m_in [B*4, d] = our_moves(2..5)
//   s_in [B*5, d] = our_bench(7..11)
kernel void gather_policy_f32(device const float* h [[buffer(0)]],
                              device float* q_in [[buffer(1)]],
                              device float* m_in [[buffer(2)]],
                              device float* s_in [[buffer(3)]],
                              constant GatherArgs& a [[buffer(4)]],
                              uint2 gid [[thread_position_in_grid]]) {
  uint i = gid.x, b = gid.y;
  if (i >= a.d || b >= a.B) return;
  device const float* hb = h + b * TOKENS * a.d;
  q_in[(b * 3 + 0) * a.d + i] = hb[6 * a.d + i];
  q_in[(b * 3 + 1) * a.d + i] = hb[12 * a.d + i];
  q_in[(b * 3 + 2) * a.d + i] = hb[1 * a.d + i];
  for (uint j = 0; j < 4; j++) m_in[(b * 4 + j) * a.d + i] = hb[(2 + j) * a.d + i];
  for (uint j = 0; j < 5; j++) s_in[(b * 5 + j) * a.d + i] = hb[(7 + j) * a.d + i];
}

kernel void gather_policy_f16(device const half* h [[buffer(0)]],
                              device half* q_in [[buffer(1)]],
                              device half* m_in [[buffer(2)]],
                              device half* s_in [[buffer(3)]],
                              constant GatherArgs& a [[buffer(4)]],
                              uint2 gid [[thread_position_in_grid]]) {
  uint i = gid.x, b = gid.y;
  if (i >= a.d || b >= a.B) return;
  device const half* hb = h + b * TOKENS * a.d;
  q_in[(b * 3 + 0) * a.d + i] = hb[6 * a.d + i];
  q_in[(b * 3 + 1) * a.d + i] = hb[12 * a.d + i];
  q_in[(b * 3 + 2) * a.d + i] = hb[1 * a.d + i];
  for (uint j = 0; j < 4; j++) m_in[(b * 4 + j) * a.d + i] = hb[(2 + j) * a.d + i];
  for (uint j = 0; j < 5; j++) s_in[(b * 5 + j) * a.d + i] = hb[(7 + j) * a.d + i];
}

// Value head: 1 SIMD-group per battle. Computes 3 logits in FP32.
// If scalar_out == 1, writes P(win) - P(loss) to out[b]; else writes 3 logits to out[b*3..b*3+2].
struct ValueHeadArgs {
  uint B, d, stride_tokens, scalar_out, is_fp16;
};

kernel void value_head_kernel(device const float* cls_f [[buffer(0)]],
                              device const half* cls_h [[buffer(1)]],
                              device const float* W [[buffer(2)]],
                              device const float* bias [[buffer(3)]],
                              device float* out [[buffer(4)]],
                              constant ValueHeadArgs& a [[buffer(5)]],
                              uint b [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]]) {
  if (b >= a.B) return;
  uint row_off = b * a.stride_tokens * a.d;
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
  for (uint i = lane; i < a.d; i += 32) {
    float x = a.is_fp16 ? float(cls_h[row_off + i]) : cls_f[row_off + i];
    s0 += x * W[0 * a.d + i];
    s1 += x * W[1 * a.d + i];
    s2 += x * W[2 * a.d + i];
  }
  s0 = simd_sum(s0) + bias[0];
  s1 = simd_sum(s1) + bias[1];
  s2 = simd_sum(s2) + bias[2];
  if (lane == 0) {
    if (a.scalar_out) {
      float mx = max(s0, max(s1, s2));
      float e0 = exp(s0 - mx), e1 = exp(s1 - mx), e2 = exp(s2 - mx);
      out[b] = (e2 - e0) / (e0 + e1 + e2);
    } else {
      out[b * 3 + 0] = s0;
      out[b * 3 + 1] = s1;
      out[b * 3 + 2] = s2;
    }
  }
}

// Policy Q.K logits + optional Gumbel-max sampling.
// 1 SIMD-group per battle b.
struct PolicyDotArgs {
  uint B, d, is_fp16, do_sample;
  float inv_sqrt_d;
  uint seed_lo, seed_hi;
};

inline ulong splitmix64_gpu(ulong x) {
  x += 0x9E3779B97F4A7C15UL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9UL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBUL;
  return x ^ (x >> 31);
}

kernel void policy_dot_kernel(device const float* q_f [[buffer(0)]],
                              device const half* q_h [[buffer(1)]],
                              device const float* km_f [[buffer(2)]],
                              device const half* km_h [[buffer(3)]],
                              device const float* ks_f [[buffer(4)]],
                              device const half* ks_h [[buffer(5)]],
                              device const uchar* legal [[buffer(6)]],
                              device float* out_logits [[buffer(7)]],
                              device uchar* out_picks [[buffer(8)]],
                              constant PolicyDotArgs& a [[buffer(9)]],
                              uint b [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]]) {
  if (b >= a.B) return;
  device const uchar* bl = legal + b * ACTIONS;
  float logits[ACTIONS];
  for (uint act = 0; act < ACTIONS; act++) {
    if (!bl[act]) {
      logits[act] = -INFINITY;
      continue;
    }
    float acc = 0.0f;
    if (act < 4) {
      uint koff = (b * 4 + act) * a.d;
      for (uint i = lane; i < a.d; i += 32) {
        float qv = a.is_fp16 ? float(q_h[b * a.d + i]) : q_f[b * a.d + i];
        float kv = a.is_fp16 ? float(km_h[koff + i]) : km_f[koff + i];
        acc += qv * kv;
      }
    } else {
      uint koff = (b * 5 + (act - 4)) * a.d;
      for (uint i = lane; i < a.d; i += 32) {
        float qv = a.is_fp16 ? float(q_h[b * a.d + i]) : q_f[b * a.d + i];
        float kv = a.is_fp16 ? float(ks_h[koff + i]) : ks_f[koff + i];
        acc += qv * kv;
      }
    }
    logits[act] = simd_sum(acc) * a.inv_sqrt_d;
  }
  if (lane == 0) {
    if (a.do_sample) {
      ulong seed = ulong(a.seed_lo) | (ulong(a.seed_hi) << 32);
      float best = -INFINITY;
      uchar pick = 0;
      for (uint act = 0; act < ACTIONS; act++) {
        if (!bl[act]) continue;
        ulong h = splitmix64_gpu(seed ^ (ulong(b) * 0x9E3779B97F4A7C15UL + ulong(act) * 0xBF58476D1CE4E5B9UL));
        float u = clamp(float((h >> 40) + 1UL) * (1.0f / 16777217.0f), 1e-7f, 1.0f - 1e-7f);
        float g = -log(-log(u));
        float s = logits[act] + g;
        if (s > best) {
          best = s;
          pick = uchar(act);
        }
      }
      out_picks[b] = pick;
    } else {
      for (uint act = 0; act < ACTIONS; act++)
        out_logits[b * ACTIONS + act] = logits[act];
    }
  }
}
