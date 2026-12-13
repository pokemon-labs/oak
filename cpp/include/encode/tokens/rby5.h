// Compact raw encoder for the rby5 stateless bidirectional Transformer
// (docs/rby5-spec.md). Packs one viewer's decision from shared
// PublicBookkeeping
// + viewer-private RequestData + req_slot->pub_slot mapping into three fixed
// arrays:
//   - u8[U8_FIELDS]     (255 bytes): categoricals, PP, maxpp, flags, durations
//   - i16[I16_FIELDS]   (162 int16s = 324 bytes): HP, stats, boosts, volatiles,
//                        PP totals, and integer-scaled matchup features
//   - legal[ACTIONS]    (9 bools): fixed action slots 0..3 = move(1..4),
//                        4..8 = switch(2..6)
// Total: 588 bytes/decision. Derived floats (`pp_is_0`, `pp_is_1`, `pp/maxpp`,
// `hp/max_hp`, one-hot durations, scalings) are unpacked on GPU in
// `src/oak/nn/rby5.py`.

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <climits>
#include <cstdint>
#include <cstring>
#include <span>

#include <encode/tokens/features.h>
#include <libpkmn/data.h>
#include <showdown/bookkeeping.h>
#include <showdown/request-data.h>

namespace Encode::Rby5 {

namespace D = PKMN::Data;
namespace bk = Showdown::bk;
namespace feat = Encode::Tokens::features;

inline constexpr size_t ACTIONS = 9; // 0..3: move(1..4), 4..8: switch(2..6)
inline constexpr uint8_t MOVE_FIGHT_RECHARGE = 166;
inline constexpr uint16_t MAX_TURN = 1000;

// --- u8 layout (255 bytes) ---
inline constexpr size_t U8_FIELD = 0;
inline constexpr size_t U8_FIELD_N = 7; // 4 moves + 2 flag bytes + foe_unrev

inline constexpr size_t U8_MOVES = U8_FIELD + U8_FIELD_N; // 7
inline constexpr size_t U8_MOVE_STRIDE = 4;              // id, pp, maxpp, flags
inline constexpr size_t U8_MOVES_N = 4 * U8_MOVE_STRIDE; // 16

inline constexpr size_t U8_MONS = U8_MOVES + U8_MOVES_N; // 23
// species, status_15, level, flags, move_id[4], move_pp[4], move_maxpp_rev[4]
inline constexpr size_t U8_MON_STRIDE = 16;
inline constexpr size_t U8_MONS_N = 12 * U8_MON_STRIDE; // 192

inline constexpr size_t U8_ACTIVE = U8_MONS + U8_MONS_N; // 215
// species, type1, type2, disable_move, move_id[4], move_pp[4], move_maxpp[4],
// dur_binding, dur_confusion, dur_attacking, dur_disable
inline constexpr size_t U8_ACTIVE_STRIDE = 20;
inline constexpr size_t U8_ACTIVE_N = 2 * U8_ACTIVE_STRIDE; // 40

inline constexpr size_t U8_FIELDS = U8_ACTIVE + U8_ACTIVE_N; // 255
static_assert(U8_FIELDS == 255);

// --- i16 layout (162 int16s = 324 bytes) ---
inline constexpr size_t I16_FIELD = 0;
// turn, last_damage, our_alive_pp, our_recovery_pp,
// foe_revealed_alive_pp, foe_recovery_pp
inline constexpr size_t I16_FIELD_N = 6;

inline constexpr size_t I16_MOVES = I16_FIELD + I16_FIELD_N; // 6
inline constexpr size_t I16_MOVE_STRIDE = 11;              // MoveFeatRby5::i16
inline constexpr size_t I16_MOVES_N = 4 * I16_MOVE_STRIDE; // 44

inline constexpr size_t I16_MON_HP = I16_MOVES + I16_MOVES_N; // 50
inline constexpr size_t I16_MON_HP_STRIDE = 2; // public_hp, max_hp
inline constexpr size_t I16_MON_HP_N = 12 * I16_MON_HP_STRIDE; // 24

inline constexpr size_t I16_OUR_PRIV = I16_MON_HP + I16_MON_HP_N; // 74
// exact_hp, stored_stats[4], switch_feat[5]
inline constexpr size_t I16_OUR_PRIV_STRIDE = 10;
inline constexpr size_t I16_OUR_PRIV_N = 6 * I16_OUR_PRIV_STRIDE; // 60

inline constexpr size_t I16_ACTIVE = I16_OUR_PRIV + I16_OUR_PRIV_N; // 134
// eff_stats[4], boosts[6], volatiles_bits, sub_hp, toxic_counter, vol_state
inline constexpr size_t I16_ACTIVE_STRIDE = 14;
inline constexpr size_t I16_ACTIVE_N = 2 * I16_ACTIVE_STRIDE; // 28

inline constexpr size_t I16_FIELDS = I16_ACTIVE + I16_ACTIVE_N; // 162
static_assert(I16_FIELDS == 162);

// Fixed 9-slot action index <-> libpkmn choice byte.
inline constexpr pkmn_choice action_to_choice(uint8_t a) noexcept {
  assert(a < ACTIONS);
  return a < 4 ? pkmn_choice(PKMN_CHOICE_MOVE | ((a + 1) << 2))
               : pkmn_choice(PKMN_CHOICE_SWITCH | ((a - 2) << 2));
}

inline constexpr uint8_t choice_to_action(pkmn_choice c) noexcept {
  const uint8_t t = Showdown::choice_type(c);
  const uint8_t d = Showdown::choice_data(c);
  if (t == PKMN_CHOICE_MOVE) {
    assert(d >= 1 && d <= 4);
    return uint8_t(d - 1);
  }
  assert(t == PKMN_CHOICE_SWITCH && d >= 2 && d <= 6);
  return uint8_t(d + 2);
}

namespace detail {

inline bool is_damaging(D::Move m) noexcept {
  if (m == D::Move::None)
    return false;
  const D::MoveData md = D::move_data(m);
  return md.bp > 0 || md.effect == D::Effect::OHKO ||
         md.effect == D::Effect::Bide;
}

inline bool is_recovery(D::Move m) noexcept {
  return m == D::Move::Recover || m == D::Move::SoftBoiled ||
         m == D::Move::Rest;
}

inline uint8_t encode_status_15(D::Status st, uint8_t sleep_dur) noexcept {
  const uint8_t s = uint8_t(st);
  if (s == 0)
    return 0; // NONE
  if (bk::is_sleep(s)) {
    if (s & 0x80) {
      const uint8_t d = std::clamp<uint8_t>(sleep_dur, 1, 2);
      return uint8_t(12 + d); // 13: REST_1, 14: REST_2
    }
    const uint8_t d = std::clamp<uint8_t>(sleep_dur, 1, 7);
    return uint8_t(5 + d); // 6..12: SLP_1..SLP_7
  }
  if (s == bk::TOX)
    return 5;
  if (s == bk::PSN)
    return 1;
  if (s == bk::BRN)
    return 2;
  if (s == uint8_t(D::Status::Freeze))
    return 3;
  if (s == bk::PAR)
    return 4;
  return 0;
}

inline uint8_t sleep_dur_for_pub(const PKMN::Side &bk_side,
                                 const PKMN::Duration &dur,
                                 uint8_t pub_k) noexcept {
  if (pub_k == 0)
    return 0;
  for (uint8_t pos = 0; pos < 6; pos++) {
    if (bk_side.order[pos] == pub_k)
      return dur.sleep(pos);
  }
  return 0;
}

inline const PKMN::MoveSlot *find_move(const std::array<PKMN::MoveSlot, 4> &ms,
                                       D::Move id) noexcept {
  if (id == D::Move::None)
    return nullptr;
  for (const PKMN::MoveSlot &m : ms) {
    if (m.id == id)
      return &m;
  }
  return nullptr;
}

inline uint8_t species_types_byte(D::Species sp) noexcept {
  if (sp == D::Species::None)
    return 0;
  const auto types = D::get_types(sp);
  return uint8_t(uint8_t(types[0]) | (uint8_t(types[1]) << 4));
}

inline void encode_active(const PKMN::Side &bk_side, const PKMN::Duration &dur,
                          bool is_on_field, uint8_t *u8,
                          int16_t *i16) noexcept {
  if (!is_on_field)
    return;
  const PKMN::ActivePokemon &a = bk_side.active;
  const PKMN::Volatiles &v = a.volatiles;
  const bool none = a.species == D::Species::None;
  u8[0] = uint8_t(a.species);
  u8[1] = none ? 0 : uint8_t((a.types & 0xF) + 1);
  u8[2] = none ? 0 : uint8_t(((a.types >> 4) & 0xF) + 1);
  const uint8_t dm = v.disable_move();
  u8[3] = (dm >= 1 && dm <= 4) ? uint8_t(a.moves[dm - 1].id) : 0;
  const bool transformed = v.transform();
  for (uint8_t j = 0; j < 4; j++) {
    const PKMN::MoveSlot &ms = a.moves[j];
    if (ms.id == D::Move::None)
      continue;
    u8[4 + j] = uint8_t(ms.id);
    u8[8 + j] = ms.pp;
    u8[12 + j] = transformed ? uint8_t(5) : D::max_pp(ms.id);
  }
  u8[16] = std::min<uint8_t>(dur.binding(), 4);
  u8[17] = std::min<uint8_t>(dur.confusion(), 5);
  u8[18] = std::min<uint8_t>(dur.attacking(), 3);
  u8[19] = std::min<uint8_t>(dur.disable(), 8);

  i16[0] = int16_t(a.stats.atk);
  i16[1] = int16_t(a.stats.def);
  i16[2] = int16_t(a.stats.spe);
  i16[3] = int16_t(a.stats.spc);
  const PKMN::Boosts &b = a.boosts;
  i16[4] = b.atk();
  i16[5] = b.def();
  i16[6] = b.spe();
  i16[7] = b.spc();
  i16[8] = b.acc();
  i16[9] = b.eva();
  const bool flags[16] = {
      v.bide(),         v.thrashing(),    v.charging(), v.binding(),
      v.invulnerable(), v.confusion(),    v.mist(),     v.focus_energy(),
      v.substitute(),   v.recharging(),   v.rage(),     v.leech_seed(),
      v.toxic(),        v.light_screen(), v.reflect(),  v.transform()};
  uint16_t bits = 0;
  for (size_t k = 0; k < 16; k++)
    bits |= uint16_t(flags[k]) << k;
  i16[10] = int16_t(bits);
  i16[11] = int16_t(v.substitute_hp());
  i16[12] = int16_t(v.toxic_counter());
  i16[13] = int16_t(std::min<uint16_t>(v.state(), INT16_MAX));
}

} // namespace detail

// Encodes one decision for `viewer` (0 P1, 1 P2) from shared PublicBookkeeping
// `bk`, viewer-private `req`, and `pub_slots` (mapping req_slot 0..req.size-1
// to 1..6 in `bk.battle.sides[viewer]`, 0 if unseen).
inline void encode(const Showdown::Bookkeeping &bk,
                   const Showdown::RequestData &req,
                   std::span<const uint8_t, 6> pub_slots, uint8_t viewer,
                   uint8_t *u8, int16_t *i16, bool *legal) {
  std::memset(u8, 0, U8_FIELDS);
  std::memset(i16, 0, I16_FIELDS * sizeof(int16_t));
  std::memset(legal, 0, ACTIONS * sizeof(bool));

  const uint8_t foe = uint8_t(1 - viewer);
  const PKMN::Battle &battle = bk.battle;
  const PKMN::Side &bk_us = battle.sides[viewer];
  const PKMN::Side &bk_foe = battle.sides[foe];
  const PKMN::Duration &dur_us = bk.durations.get(viewer);
  const PKMN::Duration &dur_foe = bk.durations.get(foe);

  const bool is_move_req = req.kind == Showdown::RequestData::Move_;
  const bool is_force_switch = req.kind == Showdown::RequestData::Switch;
  const bool is_wait = req.kind == Showdown::RequestData::Wait;

  // --- Legal action mask (fixed 9 slots: 0..3 moves, 4..8 switches) ---
  if (is_move_req) {
    if (req.active.locked) {
      legal[0] = true;
    } else {
      for (uint8_t i = 0; i < 4; i++) {
        const auto &m = req.active.moves[i];
        legal[i] = m.id != D::Move::None && !m.disabled;
      }
    }
  }
  if (!is_wait && !(is_move_req && req.active.trapped)) {
    for (uint8_t s = 1; s < 6; s++) {
      if (s < req.size && req.side[s].hp > 0)
        legal[3 + s] = true;
    }
  }

  // --- Our 6 mons (our_mons[0..5], Showdown slot order) ---
  bool our_sleep_clause = false;
  bool our_freeze_clause = false;
  int16_t our_alive_pp = 0;
  int16_t our_recovery_pp = 0;
  PKMN::Side our_active_side{};
  const bool our_transformed = bk_us.active.volatiles.transform();
  const bool our_active_alive = req.size > 0 &&
                                req.side[0].species != D::Species::None &&
                                req.side[0].hp > 0;
  const bool foe_active_alive = bk_foe.order[0] != 0 &&
                                bk_foe.active.species != D::Species::None &&
                                bk_foe.stored().hp > 0;

  for (uint8_t i = 0; i < 6; i++) {
    uint8_t *mu = u8 + U8_MONS + i * U8_MON_STRIDE;
    int16_t *mh = i16 + I16_MON_HP + i * I16_MON_HP_STRIDE;
    int16_t *mp = i16 + I16_OUR_PRIV + i * I16_OUR_PRIV_STRIDE;

    if (i >= req.size || req.side[i].species == D::Species::None)
      continue;
    const Showdown::RequestData::Pokemon &rp = req.side[i];
    const uint8_t pub_k = pub_slots[i];
    const bool seen = pub_k >= 1 && pub_k <= 6 &&
                      bk_us.pokemon[pub_k - 1].species != D::Species::None;
    const bool alive = rp.hp > 0;
    const bool on_field = i == 0 && alive;

    uint8_t status_15 = 0;
    uint16_t pub_hp = 0;
    if (seen) {
      const PKMN::Pokemon &bp = bk_us.pokemon[pub_k - 1];
      const uint8_t slp = detail::sleep_dur_for_pub(bk_us, dur_us, pub_k);
      status_15 = alive ? detail::encode_status_15(bp.status, slp) : 0;
      pub_hp = alive ? bp.hp : 0;
    } else if (alive && rp.status != 0) {
      status_15 = detail::encode_status_15(D::Status(rp.status), 1);
    }

    if (alive) {
      if (status_15 >= 6 && status_15 <= 12)
        our_sleep_clause = true;
      if (status_15 == 3)
        our_freeze_clause = true;
    }

    // Resolve moves, PP, maxPP, revealed for this mon.
    std::array<PKMN::MoveSlot, 4> resolved{};
    bool has_atk_pp = false;
    for (uint8_t j = 0; j < 4; j++) {
      D::Move id = D::Move::None;
      uint8_t pp = 0, maxpp = 0;
      bool rev = false;

      if (i == 0 && is_move_req && !req.active.locked) {
        id = req.active.moves[j].id;
        if (id != D::Move::None) {
          pp = req.active.moves[j].pp;
          maxpp = req.active.moves[j].maxpp;
          rev = seen && detail::find_move(bk_us.active.moves, id) != nullptr;
        }
      } else {
        id = rp.moves[j];
        if (id != D::Move::None) {
          const bool use_active_pool = i == 0 && on_field;
          maxpp =
              (use_active_pool && our_transformed) ? uint8_t(5) : D::max_pp(id);
          const PKMN::MoveSlot *found = nullptr;
          if (seen) {
            found = use_active_pool
                        ? detail::find_move(bk_us.active.moves, id)
                        : detail::find_move(bk_us.pokemon[pub_k - 1].moves, id);
          }
          if (found) {
            rev = true;
            pp = found->pp;
          } else {
            rev = false;
            pp = maxpp;
          }
        }
      }

      resolved[j] = {id, pp};
      mu[4 + j] = uint8_t(id);
      mu[8 + j] = pp;
      mu[12 + j] = uint8_t((maxpp & 0x7Fu) | (uint8_t(rev) << 7));
      if (alive && id != D::Move::None) {
        our_alive_pp = int16_t(our_alive_pp + pp);
        if (detail::is_recovery(id))
          our_recovery_pp = int16_t(our_recovery_pp + pp);
        if (pp > 0 && detail::is_damaging(id))
          has_atk_pp = true;
      }
    }

    mu[0] = uint8_t(rp.species);
    mu[1] = status_15;
    mu[2] = rp.level;
    mu[3] = uint8_t(1u | (uint8_t(on_field) << 1) | (uint8_t(seen) << 2) |
                    (uint8_t(alive) << 3) | (uint8_t(has_atk_pp) << 4));

    mh[0] = int16_t(pub_hp);
    mh[1] = int16_t(rp.max_hp);

    mp[0] = int16_t(rp.hp);
    mp[1] = int16_t(rp.stats.atk);
    mp[2] = int16_t(rp.stats.def);
    mp[3] = int16_t(rp.stats.spe);
    mp[4] = int16_t(rp.stats.spc);

    // Build candidate PKMN::Side for matchup features (active on slot 0,
    // simulated switch-in on bench slots 1..5).
    if (alive) {
      PKMN::Side cand{};
      cand.order[0] = 1;
      PKMN::Pokemon &cp = cand.pokemon[0];
      cp.species = rp.species;
      cp.level = rp.level;
      cp.stats = rp.stats;
      cp.hp = rp.hp;
      cp.status = seen ? bk_us.pokemon[pub_k - 1].status : D::Status(rp.status);
      cp.types = detail::species_types_byte(rp.species);
      cp.moves = resolved;
      if (i == 0) {
        cand.active = bk_us.active;
        if (cand.active.species == D::Species::None) {
          cand.active = PKMN::switch_in(cp);
          bk::status_modify(uint8_t(cp.status), cand.active.stats);
        }
        cand.active.moves = resolved;
        our_active_side = cand;
      } else {
        cand.active = PKMN::switch_in(cp);
        bk::status_modify(uint8_t(cp.status), cand.active.stats);
      }
      if (foe_active_alive)
        feat::incoming_side(cand, bk_foe, mp + 5);
    }
  }

  // --- Our 4 move slots (our_moves[0..3]) ---
  if (is_move_req && our_active_alive) {
    if (req.active.locked) {
      uint8_t *mu = u8 + U8_MOVES;
      int16_t *mi = i16 + I16_MOVES;
      const bool synthetic =
          req.active.recharge || req.active.moves[0].id == D::Move::None;
      const uint8_t move_id =
          synthetic ? MOVE_FIGHT_RECHARGE : uint8_t(req.active.moves[0].id);
      const D::Move m = synthetic ? D::Move::None : req.active.moves[0].id;
      const bool rev =
          !synthetic && (m == D::Move::Struggle ||
                         detail::find_move(bk_us.active.moves, m) != nullptr);
      feat::MoveFeatRby5 mf{};
      if (!synthetic && foe_active_alive)
        mf = feat::move_rby5(our_active_side, bk_foe, m);
      mu[0] = move_id;
      mu[1] = 0; // !has_pp on one-entry locked requests
      mu[2] = 0;
      mu[3] = uint8_t(
          1u | (uint8_t(rev) << 1) | (uint8_t(mf.breaks_50pct_min) << 2) |
          (uint8_t(mf.two_hko_min) << 3) | (uint8_t(mf.two_hko_max) << 4));
      std::memcpy(mi, mf.i16, sizeof(mf.i16));
    } else {
      for (uint8_t i = 0; i < 4; i++) {
        const auto &am = req.active.moves[i];
        if (am.id == D::Move::None)
          continue;
        uint8_t *mu = u8 + U8_MOVES + i * U8_MOVE_STRIDE;
        int16_t *mi = i16 + I16_MOVES + i * I16_MOVE_STRIDE;
        const bool rev =
            detail::find_move(bk_us.active.moves, am.id) != nullptr;
        feat::MoveFeatRby5 mf{};
        if (foe_active_alive)
          mf = feat::move_rby5(our_active_side, bk_foe, am.id);
        mu[0] = uint8_t(am.id);
        mu[1] = am.pp;
        mu[2] = am.maxpp;
        mu[3] = uint8_t(
            (uint8_t(rev) << 1) | (uint8_t(mf.breaks_50pct_min) << 2) |
            (uint8_t(mf.two_hko_min) << 3) | (uint8_t(mf.two_hko_max) << 4));
        std::memcpy(mi, mf.i16, sizeof(mf.i16));
      }
    }
  }

  // --- Foe's 6 mons (foe_mons[0..5], bk_foe.order[0..5] + unseen slots) ---
  bool foe_sleep_clause = false;
  bool foe_freeze_clause = false;
  int16_t foe_revealed_alive_pp = 0;
  int16_t foe_recovery_pp = 0;
  uint8_t foe_unrevealed_moves = 0;
  const uint8_t foe_size = std::min<uint8_t>(bk.teamsize[foe], 6);

  for (uint8_t i = 0; i < 6; i++) {
    uint8_t *mu = u8 + U8_MONS + (6 + i) * U8_MON_STRIDE;
    int16_t *mh = i16 + I16_MON_HP + (6 + i) * I16_MON_HP_STRIDE;

    const uint8_t k = bk_foe.order[i];
    const bool seen =
        k >= 1 && k <= 6 && bk_foe.pokemon[k - 1].species != D::Species::None;
    const bool exists = seen || i < foe_size;
    if (!exists)
      continue;

    if (!seen) {
      // Unseen living foe slot.
      mu[3] = uint8_t(1u | (1u << 3) | (1u << 4)); // exists, alive, has_atk_pp
      foe_unrevealed_moves = uint8_t(foe_unrevealed_moves + 4);
      continue;
    }

    const PKMN::Pokemon &fp = bk_foe.pokemon[k - 1];
    const bool alive = fp.hp > 0;
    const bool on_field = i == 0 && alive;
    const uint8_t status_15 =
        alive ? detail::encode_status_15(fp.status, dur_foe.sleep(i)) : 0;

    if (alive) {
      if (status_15 >= 6 && status_15 <= 12)
        foe_sleep_clause = true;
      if (status_15 == 3)
        foe_freeze_clause = true;
    }

    uint8_t n_rev = 0;
    bool has_rev_atk_pp = false;
    bool ditto_has_transform = false;
    for (uint8_t j = 0; j < 4; j++) {
      const PKMN::MoveSlot &ms = fp.moves[j];
      if (ms.id == D::Move::None)
        continue;
      n_rev++;
      const uint8_t maxpp = D::max_pp(ms.id);
      mu[4 + j] = uint8_t(ms.id);
      mu[8 + j] = ms.pp;
      mu[12 + j] = uint8_t((maxpp & 0x7Fu) | 0x80u); // revealed = 1
      if (alive) {
        foe_revealed_alive_pp = int16_t(foe_revealed_alive_pp + ms.pp);
        if (detail::is_recovery(ms.id))
          foe_recovery_pp = int16_t(foe_recovery_pp + ms.pp);
        if (ms.pp > 0 && detail::is_damaging(ms.id))
          has_rev_atk_pp = true;
        if (fp.species == D::Species::Ditto && ms.id == D::Move::Transform)
          ditto_has_transform = true;
      }
    }

    const bool has_unrev_slots = !ditto_has_transform && n_rev < 4;
    const bool has_atk_pp = alive && (has_rev_atk_pp || has_unrev_slots);
    if (alive && has_unrev_slots)
      foe_unrevealed_moves = uint8_t(foe_unrevealed_moves + (4 - n_rev));

    mu[0] = uint8_t(fp.species);
    mu[1] = status_15;
    mu[2] = fp.level;
    mu[3] = uint8_t(1u | (uint8_t(on_field) << 1) | (1u << 2) |
                    (uint8_t(alive) << 3) | (uint8_t(has_atk_pp) << 4));

    mh[0] = int16_t(alive ? fp.hp : 0);
    mh[1] = int16_t(fp.stats.hp);
  }

  // --- Shared Active Overlays (our_mons[0], foe_mons[0]) ---
  detail::encode_active(bk_us, dur_us, our_active_alive, u8 + U8_ACTIVE,
                        i16 + I16_ACTIVE);
  detail::encode_active(bk_foe, dur_foe, foe_active_alive,
                        u8 + U8_ACTIVE + U8_ACTIVE_STRIDE,
                        i16 + I16_ACTIVE + I16_ACTIVE_STRIDE);

  // --- [FIELD] ---
  u8[U8_FIELD + 0] = uint8_t(bk_us.last_selected_move);
  u8[U8_FIELD + 1] = uint8_t(bk_us.last_used_move);
  u8[U8_FIELD + 2] = uint8_t(bk_foe.last_selected_move);
  u8[U8_FIELD + 3] = uint8_t(bk_foe.last_used_move);

  const bool our_counterable = battle.last_moves[viewer].counterable() &&
                               !battle.last_moves[viewer].counter();
  const bool our_unshown = bk.unshown[viewer] && our_counterable;
  const bool foe_counterable =
      battle.last_moves[foe].counterable() && !battle.last_moves[foe].counter();
  const bool foe_unshown = bk.unshown[foe] && foe_counterable;
  const bool maybe_locked = is_move_req && req.active.maybe_locked;

  u8[U8_FIELD + 4] = uint8_t(
      (uint8_t(is_force_switch) << 0) | (uint8_t(maybe_locked) << 1) |
      (uint8_t(our_counterable) << 2) | (uint8_t(our_unshown) << 3) |
      (uint8_t(foe_counterable) << 4) | (uint8_t(foe_unshown) << 5) |
      (uint8_t(our_sleep_clause) << 6) | (uint8_t(our_freeze_clause) << 7));
  u8[U8_FIELD + 5] = uint8_t((uint8_t(foe_sleep_clause) << 0) |
                             (uint8_t(foe_freeze_clause) << 1));
  u8[U8_FIELD + 6] = foe_unrevealed_moves;

  i16[I16_FIELD + 0] = int16_t(std::min(battle.turn, MAX_TURN));
  i16[I16_FIELD + 1] =
      int16_t(std::min<uint16_t>(battle.last_damage, INT16_MAX));
  i16[I16_FIELD + 2] = our_alive_pp;
  i16[I16_FIELD + 3] = our_recovery_pp;
  i16[I16_FIELD + 4] = foe_revealed_alive_pp;
  i16[I16_FIELD + 5] = foe_recovery_pp;
}

} // namespace Encode::Rby5
