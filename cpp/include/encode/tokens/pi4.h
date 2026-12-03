// pi4's perfect-info input: rby4's state (state-tokens.h, features.h) filled
// with perfect information, plus the last-move state (encode_last), from each
// player's side. Never leaks hidden counters: chance durations count up and
// last-move / unshown fields come from the opponent's Showdown::Bookkeeping.

#pragma once

#include <array>
#include <cstdint>

#include <encode/tokens/state-tokens.h>
#include <libpkmn/pkmn.h>
#include <showdown/self-play.h>

namespace Encode::Tokens {

inline constexpr size_t PI4_FIELDS = STATE_FIELDS + LAST_FIELDS;

// The foe's party slot -> the viewer's number (1-6): the seen ones as the
// view numbered them, then the unseen in party order. 0 stays 0.
inline std::array<uint8_t, 7> pi4_numbers(const Showdown::View &view) {
  std::array<uint8_t, 7> num{};
  uint8_t next = view.seen;
  for (uint8_t slot = 1; slot <= 6; slot++)
    num[slot] = view.number[slot] ? view.number[slot] : ++next;
  return num;
}

inline Showdown::Bookkeeping pi4_bookkeeping(const Showdown::SelfPlay &d,
                                             uint8_t viewer) {
  const uint8_t foe = 1 - viewer;
  const PKMN::Battle &truth = d.state();
  Showdown::Bookkeeping pk;
  pk.player = viewer;
  pk.teamsize = d.bk[viewer].teamsize;
  pk.battle = truth;
  pk.durations = PKMN::view(PKMN::durations(d.options));
  const std::array<uint8_t, 7> num = pi4_numbers(d.view[viewer]);
  const PKMN::Side &ts = truth.sides[foe];
  PKMN::Side &fs = pk.battle.sides[foe];
  for (uint8_t slot = 1; slot <= 6; slot++)
    fs.pokemon[num[slot] - 1] = ts.pokemon[slot - 1];
  for (size_t i = 0; i < 6; i++)
    fs.order[i] = num[ts.order[i]];
  // a Transform's target names a party slot
  for (uint8_t s = 0; s < 2; s++) {
    PKMN::Volatiles &v = pk.battle.sides[s].active.volatiles;
    const uint8_t t = v.transform_species();
    if (v.transform() && t && ((t >> 3) & 1) == foe)
      v.set_transform_species(uint8_t((t & 8) | num[t & 7]));
  }
  for (uint8_t s = 0; s < 2; s++) {
    const Showdown::Bookkeeping &other = d.bk[1 - s]; // s is its foe
    pk.battle.sides[s].last_selected_move =
        other.battle.sides[s].last_selected_move;
    pk.battle.sides[s].last_used_move = other.battle.sides[s].last_used_move;
    pk.battle.last_moves[s] = other.battle.last_moves[s];
    pk.unshown[s] = other.unshown[s];
  }
  return pk;
}

// `out` gets 2 * PI4_FIELDS int16s: viewer 0's, then viewer 1's.
inline void encode_pi4(const Showdown::SelfPlay &d, int16_t *out) {
  for (uint8_t v = 0; v < 2; v++) {
    const Showdown::Bookkeeping pk = pi4_bookkeeping(d, v);
    int16_t *o = out + v * PI4_FIELDS;
    encode_state(pk, o);
    encode_last(pk, o + STATE_FIELDS);
  }
}

} // namespace Encode::Tokens
