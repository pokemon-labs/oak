// Bookkeeping state as network input: what one player's Showdown::Bookkeeping
// holds at a decision, flattened to STATE_FIELDS int16s. Sides are relative to
// the viewer: "ours" is the viewer's, "foe" the other.

#pragma once

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstdint>

#include <encode/tokens/features.h>
#include <showdown/bookkeeping.h>

namespace Encode::Tokens {

inline constexpr uint16_t MAX_TURN = 1000;
inline constexpr size_t ACTIVE_FLAGS = 16;
inline constexpr size_t ACTIVE_FIELDS = 1 + 2 + 6 + 4 + 8 + 1 + 4 + 3 + 1;
inline constexpr size_t MON_FIELDS = 3 + 5 + 1 + 8;
inline constexpr size_t BASE_STATE_FIELDS =
    1 + 2 * ACTIVE_FIELDS + 12 * MON_FIELDS;
inline constexpr size_t STATE_FIELDS = BASE_STATE_FIELDS + FEATURE_FIELDS;

namespace state_detail {

namespace D = PKMN::Data;

inline int16_t *active(const PKMN::Side &side, const PKMN::Duration &d,
                       int16_t *o) {
  const PKMN::ActivePokemon &a = side.active;
  const PKMN::Volatiles &v = a.volatiles;
  const bool none = a.species == D::Species::None;
  *o++ = int16_t(a.species);
  *o++ = none ? 0 : (a.types & 0xF) + 1;
  *o++ = none ? 0 : (a.types >> 4) + 1;
  const PKMN::Boosts &b = a.boosts;
  for (int8_t x : {b.atk(), b.def(), b.spe(), b.spc(), b.acc(), b.eva()})
    *o++ = x;
  for (uint16_t x : {a.stats.atk, a.stats.def, a.stats.spe, a.stats.spc})
    *o++ = int16_t(x);
  for (const PKMN::MoveSlot &m : a.moves)
    *o++ = int16_t(m.id);
  for (const PKMN::MoveSlot &m : a.moves)
    *o++ = m.pp;
  const uint8_t dm = v.disable_move();
  *o++ = dm ? int16_t(a.moves[dm - 1].id) : 0;
  for (uint8_t x : {d.confusion(), d.disable(), d.attacking(), d.binding()})
    *o++ = x;
  *o++ = v.substitute_hp();
  *o++ = v.toxic_counter();
  *o++ = int16_t(std::min<uint16_t>(v.state(), INT16_MAX));
  const bool flags[ACTIVE_FLAGS] = {
      v.bide(),         v.thrashing(),    v.charging(), v.binding(),
      v.invulnerable(), v.confusion(),    v.mist(),     v.focus_energy(),
      v.substitute(),   v.recharging(),   v.rage(),     v.leech_seed(),
      v.toxic(),        v.light_screen(), v.reflect(),  v.transform()};
  uint16_t bits = 0;
  for (size_t i = 0; i < ACTIVE_FLAGS; i++)
    bits |= uint16_t(flags[i]) << i;
  *o++ = int16_t(bits);
  return o;
}

inline int16_t *mons(const PKMN::Side &side, const PKMN::Duration &d,
                     uint8_t teamsize, int16_t *o) {
  for (uint8_t k = 1; k <= 6; k++) {
    const PKMN::Pokemon &p = side.pokemon[k - 1];
    const bool seen = p.species != D::Species::None;
    uint8_t pos = 6;
    for (uint8_t j = 0; j < 6; j++) {
      if (side.order[j] == k)
        pos = j;
    }
    *o++ = k <= teamsize;
    *o++ = seen;
    *o++ = seen && pos == 0;
    if (!seen) {
      for (size_t j = 3; j < MON_FIELDS; j++)
        *o++ = 0;
      continue;
    }
    *o++ = int16_t(p.species);
    *o++ = p.level;
    *o++ = int16_t(p.hp);
    *o++ = int16_t(p.stats.hp);
    *o++ = int16_t(uint8_t(p.status));
    *o++ = pos < 6 ? d.sleep(pos) : 0;
    for (const PKMN::MoveSlot &m : p.moves)
      *o++ = int16_t(m.id);
    for (const PKMN::MoveSlot &m : p.moves)
      *o++ = m.pp;
  }
  return o;
}

} // namespace state_detail

// `out` gets STATE_FIELDS int16s, from `viewer`'s perspective.
inline void encode_state(const Showdown::Bookkeeping &bk, uint8_t viewer,
                         int16_t *out) {
  const PKMN::Battle &b = bk.battle;
  const uint8_t us = viewer, foe = 1 - us;
  int16_t *o = out;
  *o++ = int16_t(std::min(b.turn, MAX_TURN));
  o = state_detail::active(b.sides[us], bk.durations.get(us), o);
  o = state_detail::active(b.sides[foe], bk.durations.get(foe), o);
  o = state_detail::mons(b.sides[us], bk.durations.get(us), bk.teamsize[us], o);
  o = state_detail::mons(b.sides[foe], bk.durations.get(foe), bk.teamsize[foe],
                         o);
  encode_features(bk, viewer, o);
}

// The last-move state (pi4): LAST_FIELDS int16s after STATE_FIELDS.
inline constexpr size_t LAST_SIDE_FIELDS = 4;
inline constexpr size_t LAST_FIELDS = 1 + 2 * LAST_SIDE_FIELDS;

inline void encode_last(const Showdown::Bookkeeping &bk, uint8_t viewer,
                        int16_t *out) {
  const PKMN::Battle &b = bk.battle;
  *out++ = int16_t(std::min<uint16_t>(b.last_damage, INT16_MAX));
  for (const uint8_t s : {viewer, uint8_t(1 - viewer)}) {
    const PKMN::Side &side = b.sides[s];
    const bool counterable =
        b.last_moves[s].counterable() && !b.last_moves[s].counter();
    *out++ = int16_t(side.last_selected_move);
    *out++ = int16_t(side.last_used_move);
    *out++ = counterable;
    *out++ = bk.unshown[s] && counterable;
  }
}

} // namespace Encode::Tokens
