// Determinization: builds a complete perfect-information world from shared
// purely-public Showdown::Bookkeeping + viewer-private (RequestData,
// pub_slots) + a guess at the foe's team. No log replay is required for
// world construction; optional history walking (`walk`) is retained for
// legacy causal-net (rby4) prefill and tests.
//
// The guess (safari's TeamPredictor), strongest first:
// - a pool team every revealed Pokémon fits (species, level, its revealed
//   moves among the set's; one set each, maximum matching), drawn by the
//   pool's prior: revealed Pokémon take their sets, unseen slots take the
//   leftover sets;
// - no team fits: SetDict. Each pool set weighs sum(prior / |team|) over
//   the teams with it; revealed Pokémon draw a fitting set of its species,
//   unseen slots any set of an unused species;
// - no set of its species fits: revealed moves + random OU learnset moves.
//
// Numbering invariant (both sides):
// Every publicly seen Pokémon on side `s` stays in its exact first-appearance
// storage slot `pokemon[pub_slot - 1]` (matching `PublicBookkeeping` and
// `transform_species()`). On our side (`us`), `order[i]` stores the slot of
// `our_req.side[i]` so Showdown choice indices match `our_req`, while
// `durations.get(us).sleep(i)` is remapped from `pub_bk`'s order and
// `disable_move()` is remapped to `our_req`'s move slot.

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <random>
#include <span>
#include <type_traits>
#include <vector>

#include <format/ou/data.h>
#include <libpkmn/data.h>
#include <libpkmn/init.h>
#include <libpkmn/pkmn.h>
#include <search/mcts/durations.h>

#include <showdown/bookkeeping.h>
#include <showdown/obs.h>
#include <showdown/request-data.h>
#include <showdown/teams.h>
#include <showdown/view.h>

namespace Determinize {

using Showdown::ArgType;
using Showdown::Bind;
using Showdown::Bookkeeping;
using Showdown::ident_player;
using Showdown::ident_slot;
using Showdown::Obs;
using Showdown::request_data;
using Showdown::RequestData;
using Showdown::Set;
using Showdown::Team;
using Showdown::view_percent;
namespace bk = Showdown::bk;

namespace sampler {

using D = PKMN::Data::Move;

inline bool has(const std::array<D, 4> &moves, D m) {
  return std::find(moves.begin(), moves.end(), m) != moves.end();
}

inline const PKMN::MoveSlot *find_move(const std::array<PKMN::MoveSlot, 4> &ms,
                                       D m) {
  if (m == D::None)
    return nullptr;
  for (const PKMN::MoveSlot &slot : ms) {
    if (slot.id == m)
      return &slot;
  }
  return nullptr;
}

inline uint8_t species_types_byte(PKMN::Data::Species sp) {
  if (sp == PKMN::Data::Species::None)
    return 0;
  const auto types = PKMN::Data::get_types(sp);
  return uint8_t(uint8_t(types[0]) | (uint8_t(types[1]) << 4));
}

// Whether set `s` can be revealed Pokémon `p` (bookkeeping's stored one).
inline bool fits(const Set &s, const PKMN::Pokemon &p) {
  if (s.species != p.species || s.level != p.level)
    return false;
  for (const PKMN::MoveSlot &m : p.moves) {
    if (m.id != D::None && m.id != D::Struggle && !has(s.moves, m.id))
      return false;
  }
  return true;
}

// Kuhn's augmenting path from revealed Pokémon i; `owner[j]` is the
// Pokémon set j is matched to, or -1.
inline bool augment(uint8_t i, const std::array<uint8_t, 6> &fit,
                    uint8_t &tried, std::array<int8_t, 6> &owner) {
  for (uint8_t j = 0; j < 6; ++j) {
    if (!(fit[i] >> j & 1) || (tried >> j & 1))
      continue;
    tried |= uint8_t(1 << j);
    if (owner[j] < 0 || augment(uint8_t(owner[j]), fit, tried, owner)) {
      owner[j] = int8_t(i);
      return true;
    }
  }
  return false;
}

// `p`'s moves with the empty slots filled from set `s`, in its order.
inline std::array<D, 4> complete(const PKMN::Pokemon &p, const Set &s) {
  std::array<D, 4> out{};
  for (uint8_t i = 0; i < 4; i++)
    out[i] = p.moves[i].id;
  size_t next = 0;
  for (D &m : out) {
    if (m != D::None)
      continue;
    while (next < 4 && (s.moves[next] == D::None || has(out, s.moves[next])))
      next++;
    if (next == 4)
      break;
    m = s.moves[next++];
  }
  return out;
}

// Random OU moves in `moves`' empty slots (oak's fill_random_moveset).
template <class RNG>
void fill_random(PKMN::Data::Species species, std::array<D, 4> &moves,
                 RNG &rng) {
  using OU = Format::OU;
  std::vector<D> rest;
  for (size_t i = 0; i < OU::move_pool_size(species); i++) {
    const D m = OU::move_pool(species)[i];
    if (!has(moves, m))
      rest.push_back(m);
  }
  std::shuffle(rest.begin(), rest.end(), rng);
  for (D &m : moves) {
    if (m != D::None || rest.empty())
      continue;
    m = rest.back();
    rest.pop_back();
  }
}

} // namespace sampler

// Builds viewer `us`'s complete private `PKMN::Side` and `PKMN::Duration` from
// purely-public `pub_bk` + viewer-private `(req, pub_slots)`, preserving
// first-appearance storage slots for seen mons and Showdown slot order in
// `out_side.order`.
inline void build_private_side(const Bookkeeping &pub_bk,
                               const RequestData &req,
                               std::span<const uint8_t, 6> pub_slots,
                               uint8_t us, PKMN::Side &out_side,
                               PKMN::Duration &out_dur) {
  namespace D = PKMN::Data;
  const PKMN::Side &pub_side = pub_bk.battle.sides[us];
  const PKMN::Duration &pub_dur = pub_bk.durations.get(us);
  out_side = pub_side;
  out_dur = pub_dur;
  out_side.order = {};
  for (uint8_t pos = 0; pos < 6; pos++)
    out_dur.set_sleep(pos, 0);

  std::array<bool, 7> used_slot{};
  for (uint8_t k = 1; k <= 6; k++) {
    if (pub_side.pokemon[k - 1].species != D::Species::None)
      used_slot[k] = true;
  }
  for (uint8_t i = 0; i < req.size && i < 6; i++) {
    if (pub_slots[i] >= 1 && pub_slots[i] <= 6)
      used_slot[pub_slots[i]] = true;
  }

  for (uint8_t i = 0; i < req.size && i < 6; i++) {
    const RequestData::Pokemon &rp = req.side[i];
    if (rp.species == D::Species::None)
      continue;
    const uint8_t pub_k = pub_slots[i];
    const bool seen = pub_k >= 1 && pub_k <= 6 &&
                      pub_side.pokemon[pub_k - 1].species != D::Species::None;
    uint8_t slot = pub_k;
    if (!seen) {
      slot = 0;
      for (uint8_t k = 1; k <= 6; k++) {
        if (!used_slot[k]) {
          used_slot[k] = true;
          slot = k;
          break;
        }
      }
      assert(slot >= 1 && slot <= 6);
    }

    out_side.order[i] = slot;
    if (seen) {
      for (uint8_t pos = 0; pos < 6; pos++) {
        if (pub_side.order[pos] == slot) {
          out_dur.set_sleep(i, pub_dur.sleep(pos));
          break;
        }
      }
    }

    PKMN::Pokemon &p = out_side.pokemon[slot - 1];
    const bool transformed = i == 0 && out_side.active.volatiles.transform();
    if (transformed) {
      // Stored species/stats/moves stay our original (e.g. Ditto/Transform);
      // update exact HP and clear status if fainted.
      p.hp = rp.hp;
      p.stats.hp = rp.max_hp;
      if (rp.hp == 0)
        p.status = D::Status::None;
      continue;
    }

    p.species = rp.species;
    p.level = rp.level;
    p.stats = rp.stats;
    p.stats.hp = rp.max_hp;
    p.hp = rp.hp;
    p.types = sampler::species_types_byte(rp.species);
    if (rp.hp == 0) {
      p.status = D::Status::None;
    } else if (seen) {
      p.status = pub_side.pokemon[slot - 1].status;
    } else {
      p.status = D::Status(rp.status);
    }

    const PKMN::MoveSlot *mimic_stored =
        (i == 0 && seen) ? sampler::find_move(pub_side.pokemon[slot - 1].moves,
                                              D::Move::Mimic)
                         : nullptr;
    for (uint8_t j = 0; j < 4; j++) {
      const D::Move id = rp.moves[j];
      if (id == D::Move::None) {
        p.moves[j] = {};
        continue;
      }
      const PKMN::MoveSlot *found =
          seen ? sampler::find_move(pub_side.pokemon[slot - 1].moves, id)
               : nullptr;
      if (found) {
        p.moves[j] = *found;
      } else if (i == 0 && mimic_stored &&
                 sampler::find_move(pub_side.active.moves, id)) {
        // Active slot `j` holds a Mimic-copied move; stored slot keeps Mimic.
        p.moves[j] = *mimic_stored;
      } else if (i == 0 && req.kind == RequestData::Move_ &&
                 !req.active.locked && req.active.moves[j].id == id) {
        p.moves[j] = {id, req.active.moves[j].pp};
      } else {
        p.moves[j] = {id, D::max_pp(id)};
      }
    }
  }

  // Sync active moves in Showdown slot order and remap Disable's 1..4 slot.
  if (req.size > 0 && req.side[0].species != D::Species::None &&
      req.side[0].hp > 0) {
    if (out_side.active.species == D::Species::None) {
      out_side.active = PKMN::switch_in(out_side.stored());
      bk::status_modify(uint8_t(out_side.stored().status),
                        out_side.active.stats);
    }
    const uint8_t dm = out_side.active.volatiles.disable_move();
    const D::Move disabled_id =
        (dm >= 1 && dm <= 4) ? pub_side.active.moves[dm - 1].id : D::Move::None;

    const bool transformed = out_side.active.volatiles.transform();
    if (req.kind == RequestData::Move_ && !req.active.locked) {
      for (uint8_t j = 0; j < 4; j++) {
        const auto &am = req.active.moves[j];
        out_side.active.moves[j] = am.id == D::Move::None
                                       ? PKMN::MoveSlot{}
                                       : PKMN::MoveSlot{am.id, am.pp};
      }
    } else {
      for (uint8_t j = 0; j < 4; j++) {
        const D::Move id = req.side[0].moves[j];
        if (id == D::Move::None) {
          out_side.active.moves[j] = {};
          continue;
        }
        const PKMN::MoveSlot *found =
            sampler::find_move(pub_side.active.moves, id);
        const uint8_t pp =
            found ? found->pp : (transformed ? uint8_t(5) : D::max_pp(id));
        out_side.active.moves[j] = {id, pp};
      }
    }

    if (disabled_id != D::Move::None) {
      uint8_t new_dm = 0;
      if (req.kind == RequestData::Move_ && !req.active.locked) {
        for (uint8_t j = 0; j < 4; j++) {
          if (out_side.active.moves[j].id == disabled_id &&
              req.active.moves[j].disabled && req.active.moves[j].pp > 0) {
            new_dm = uint8_t(j + 1);
            break;
          }
        }
      }
      if (new_dm == 0) {
        for (uint8_t j = 0; j < 4; j++) {
          if (out_side.active.moves[j].id == disabled_id) {
            new_dm = uint8_t(j + 1);
            break;
          }
        }
      }
      out_side.active.volatiles.set_disable_move(new_dm);
    }
  }
}

// The pool and its prior.
struct Pool {
  std::vector<Team> teams;
  std::vector<double> prior; // sums to 1
  // Each distinct pool set and its weight, sum(prior / |team|) over the
  // teams with it (safari's SetDict).
  std::vector<Set> sets;
  std::vector<double> set_weight;

  // `ratio` is the last team's prior over the first's, geometric between
  // (safari's first_to_last_ratio; 1 is uniform).
  explicit Pool(std::vector<Team> t, double ratio = 0.1) : teams(std::move(t)) {
    assert(!teams.empty() && ratio > 0 && ratio <= 1);
    std::vector<double> w(teams.size());
    const double step =
        teams.size() > 1 ? std::log(ratio) / double(teams.size() - 1) : 0;
    for (size_t i = 0; i < w.size(); i++)
      w[i] = std::exp(step * double(i));
    set_prior(w);
  }

  // Any non-negative weights, one per team.
  void set_prior(std::span<const double> w) {
    assert(w.size() == teams.size());
    double total = 0;
    for (double x : w)
      total += x;
    assert(total > 0);
    prior.assign(w.begin(), w.end());
    for (double &x : prior)
      x /= total;
    sets.clear();
    set_weight.clear();
    for (size_t t = 0; t < teams.size(); t++) {
      for (const Set &s : teams[t]) {
        size_t j = 0;
        while (j < sets.size() && !(sets[j].species == s.species &&
                                    sets[j].level == s.level && sets[j] == s))
          j++;
        if (j == sets.size()) {
          sets.push_back(s);
          set_weight.push_back(0);
        }
        set_weight[j] += prior[t] / double(teams[t].size());
      }
    }
  }
};

// A guess at a side's sets, by bookkeeping's numbering (the k-th Pokémon
// to appear in sets[k - 1]); past the team, species None.
struct Guess {
  enum Source : uint8_t { FromTeam, FromSets, Random };
  std::array<Set, 6> sets{};
  Source source = FromTeam;   // the weakest step any Pokémon took
  uint32_t team = UINT32_MAX; // the pool team, when every set is one team's
};

// Side `target`'s true sets by bookkeeping's first-appearance numbering, from
// the real battle's side `real` (for tests): each revealed Pokémon takes the
// set of its species, unseen slots take the rest in party order.
inline Guess true_guess(const Bookkeeping &now, uint8_t target,
                        const PKMN::Side &real) {
  Guess g;
  std::array<Set, 6> team{};
  size_t n = 0;
  for (const PKMN::Pokemon &p : real.pokemon) {
    if (p.species == PKMN::Data::Species::None)
      continue;
    Set &s = team[n++];
    s.species = p.species;
    s.level = p.level;
    for (uint8_t i = 0; i < 4; i++)
      s.moves[i] = p.moves[i].id;
  }
  std::array<bool, 6> used{};
  const PKMN::Side &side = now.battle.sides[target];
  for (uint8_t k = 0; k < 6; k++) {
    for (size_t j = 0; j < n; j++) {
      if (!used[j] && side.pokemon[k].species != PKMN::Data::Species::None &&
          side.pokemon[k].species == team[j].species) {
        g.sets[k] = team[j];
        used[j] = true;
        break;
      }
    }
  }
  uint8_t k = 0;
  for (size_t j = 0; j < n; j++) {
    if (used[j])
      continue;
    while (k < 6 && side.pokemon[k].species != PKMN::Data::Species::None)
      k++;
    if (k < 6)
      g.sets[k++] = team[j];
  }
  return g;
}

// One determinized world: the complete battle + durations to search from.
struct World {
  Guess guess;
  pkmn_gen1_battle battle;
  PKMN::Durations durations;
};

// Optional history visitor (for legacy causal rby4 prefill / tests):
// `update` gets each public update rewritten to `target`'s HP view, `request`
// gets `target`'s reconstructed RequestData after each non-Wait update.
struct NoVisit {
  void update(std::span<const uint8_t>) {}
  void update(std::span<const Obs>) {}
  void request(const RequestData &) {}
};

// Guesses side `target` (0 P1, 1 P2) from purely-public Bookkeeping `now`:
// pool teams that fit `now.battle.sides[target]` are matched once.
// Holds `pool` and `now` by reference.
class Sampler {
public:
  Sampler(const Pool &pool, const Bookkeeping &now, uint8_t target)
      : pool_(pool), now_(now), target_(target) {
    const PKMN::Side &side = now.battle.sides[target_];
    teamsize_ = now.teamsize[target_];
    for (uint8_t k = 0; k < 6; k++) {
      if (side.pokemon[k].species != PKMN::Data::Species::None)
        seen_ |= uint8_t(1 << k);
    }
    for (uint32_t t = 0; t < pool.teams.size(); t++) {
      const Team &team = pool.teams[t];
      const size_t n = std::min<size_t>(team.size(), 6);
      std::array<uint8_t, 6> fit{};
      for (uint8_t k = 0; k < 6; k++) {
        if (!seen(k))
          continue;
        for (uint8_t j = 0; j < n; j++)
          fit[k] |= uint8_t(sampler::fits(team[j], side.pokemon[k]) << j);
      }
      std::array<int8_t, 6> owner{-1, -1, -1, -1, -1, -1};
      bool all = true;
      for (uint8_t k = 0; k < 6 && all; k++) {
        if (!seen(k))
          continue;
        uint8_t tried = 0;
        all = fit[k] && sampler::augment(k, fit, tried, owner);
      }
      if (!all)
        continue;
      matches_.push_back({t, owner});
      cdf_.push_back((cdf_.empty() ? 0 : cdf_.back()) + pool.prior[t]);
    }
  }

  size_t matches() const { return matches_.size(); }
  bool matches(uint32_t team) const {
    return std::any_of(matches_.begin(), matches_.end(),
                       [&](const Match &m) { return m.team == team; });
  }

  template <class RNG> Guess guess(RNG &rng) {
    Guess g;
    if (!matches_.empty() && cdf_.back() > 0) {
      const double u =
          std::uniform_real_distribution<double>(0, cdf_.back())(rng);
      const size_t i = std::min<size_t>(
          std::upper_bound(cdf_.begin(), cdf_.end(), u) - cdf_.begin(),
          cdf_.size() - 1);
      return from_team(matches_[i], rng);
    }
    g.source = Guess::FromSets;
    const PKMN::Side &side = now_.battle.sides[target_];
    for (uint8_t k = 0; k < 6; k++) {
      if (!seen(k))
        continue;
      const PKMN::Pokemon &p = side.pokemon[k];
      const int j =
          draw_set(rng, [&](const Set &s) { return sampler::fits(s, p); });
      if (j >= 0) {
        g.sets[k] = pool_.sets[size_t(j)];
        continue;
      }
      g.source = Guess::Random;
      Set &s = g.sets[k];
      s.species = p.species;
      s.level = p.level;
      for (uint8_t i = 0; i < 4; i++)
        s.moves[i] = p.moves[i].id == sampler::D::Struggle ? sampler::D::None
                                                           : p.moves[i].id;
      sampler::fill_random(s.species, s.moves, rng);
    }
    fill_unseen(g, rng);
    return g;
  }

  // Stateless world construction (no log replay): builds viewer `us = 1 -
  // target_` from `(now_, our_req, our_pub_slots)` and fills `target_` with
  // `g`. Hidden counters are randomized when `randomize` is true.
  World world(const Guess &g, const RequestData &our_req,
              std::span<const uint8_t, 6> our_pub_slots, uint64_t seed,
              bool randomize = true) const {
    const uint8_t us = uint8_t(1 - target_);
    World out;
    out.guess = g;
    PKMN::Battle b = now_.battle;
    out.durations = now_.durations;
    build_private_side(now_, our_req, our_pub_slots, us, b.sides[us],
                       out.durations.get(us));
    fill(b, g);
    clear_fainted_status(b.sides[target_]);
    b.rng = seed;
    out.battle = std::bit_cast<pkmn_gen1_battle>(b);
    if (randomize) {
      auto durations = std::bit_cast<pkmn_gen1_chance_durations>(out.durations);
      MCTS::randomize_hidden_variables(out.battle, durations);
    }
    return out;
  }

  // World construction with optional legacy causal history walk: builds the
  // same world and, if `Visit` is not `NoVisit`, walks public `updates` +
  // `after` for side `target_`.
  template <class Visit = NoVisit>
  World world(const Guess &g, const RequestData &our_req,
              std::span<const uint8_t, 6> our_pub_slots,
              std::span<const std::vector<Obs>> updates,
              std::span<const Bookkeeping> after, uint64_t seed,
              bool randomize = true, Visit &&visit = {}) const {
    World out = world(g, our_req, our_pub_slots, seed, randomize);
    if constexpr (!std::is_same_v<std::remove_cvref_t<Visit>, NoVisit>)
      walk(g, updates, after, visit);
    return out;
  }

  // Builds a complete `PKMN::Side` for `target_` from
  // `now_.battle.sides[target_]` filled with `g` (e.g. a counterfactual own
  // type `A_k` in joint search). If `align_to` is provided (our real private
  // side from `build_private_side`), places seen slots at the exact same
  // `order` positions (keeping shared `durations.sleep` aligned) and copies
  // seen mons' exact HP.
  PKMN::Side own_side(const Guess &g,
                      const PKMN::Side *align_to = nullptr) const {
    PKMN::Battle b = now_.battle;
    fill(b, g);
    PKMN::Side &side = b.sides[target_];
    if (align_to) {
      std::array<uint8_t, 6> new_order{};
      std::array<bool, 7> placed{};
      for (uint8_t pos = 0; pos < 6; pos++) {
        const uint8_t s = align_to->order[pos];
        if (s >= 1 && s <= 6 && seen(uint8_t(s - 1))) {
          new_order[pos] = s;
          placed[s] = true;
          side.pokemon[s - 1].hp = align_to->pokemon[s - 1].hp;
        }
      }
      uint8_t pos = 0;
      for (uint8_t s = 1; s <= 6; s++) {
        if (placed[s] ||
            side.pokemon[s - 1].species == PKMN::Data::Species::None)
          continue;
        while (pos < 6 && new_order[pos] != 0)
          pos++;
        if (pos < 6)
          new_order[pos++] = s;
      }
      side.order = new_order;
    }
    clear_fainted_status(side);
    return side;
  }

  // Walks public `updates` and public `after` snapshots from side `target_`'s
  // perspective under guess `g`: rewrites `target_`'s HP lines from `% / 100`
  // to its running `est / max_hp` estimate and emits each non-Wait request of
  // `target_` to `visit`.
  template <class Visit = NoVisit>
  void walk(const Guess &g, std::span<const std::vector<Obs>> updates,
            std::span<const Bookkeeping> after, Visit &&visit = {}) const {
    constexpr bool visiting =
        !std::is_same_v<std::remove_cvref_t<Visit>, NoVisit>;
    if constexpr (!visiting)
      return;
    assert(updates.size() == after.size());
    const uint8_t opp = uint8_t(1 - target_);
    PKMN::Battle ref = now_.battle;
    fill(ref, g);
    std::array<uint16_t, 7> max{};
    for (uint8_t k = 1; k <= 6; k++)
      max[k] = ref.sides[target_].pokemon[k - 1].stats.hp;
    std::array<uint16_t, 7> est{};

    constexpr bool obs_visitor =
        requires(Visit &v, std::span<const Obs> s) { v.update(s); };
    std::vector<uint8_t> bytes;
    std::vector<Obs> rewritten;
    for (size_t t = 0; t < updates.size(); t++) {
      if constexpr (obs_visitor) {
        rewritten.clear();
      } else {
        bytes.clear();
      }
      bool over = false;
      for (const Obs &o : updates[t]) {
        Obs x = o;
        rewrite_target(x, max, est);
        over |= x.type == ArgType::Win || x.type == ArgType::Tie;
        if constexpr (obs_visitor) {
          rewritten.push_back(x);
        } else {
          bytes.push_back(uint8_t(x.type));
          bytes.insert(bytes.end(), x.data, x.data + x.size());
        }
      }
      if constexpr (obs_visitor) {
        visit.update(std::span<const Obs>(rewritten));
      } else {
        bytes.push_back(0);
        visit.update(bytes);
      }
      if (over)
        break;
      PKMN::Battle b = after[t].battle;
      fill(b, g);
      set_hp(b.sides[target_], est);
      const pkmn_choice_kind kind =
          b.sides[target_].stored().hp == 0 ? PKMN_CHOICE_SWITCH
          : b.sides[opp].stored().hp == 0   ? PKMN_CHOICE_PASS
                                            : PKMN_CHOICE_MOVE;
      if (kind != PKMN_CHOICE_PASS)
        visit.request(request_data(b, target_, kind, Bind{}));
    }
  }

  const Bookkeeping &now() const { return now_; }
  uint8_t target() const { return target_; }
  uint8_t foe() const { return target_; }

  // Fills side `target_` of `b` (a public bookkeeping battle) with `g`:
  // revealed Pokémon get empty move slots filled at full PP; unseen Pokémon
  // are initialized at full HP and appended to empty `order` slots.
  void fill(PKMN::Battle &b, const Guess &g) const {
    PKMN::Side &side = b.sides[target_];
    for (uint8_t k = 0; k < 6; k++) {
      PKMN::Pokemon &p = side.pokemon[k];
      const Set &s = g.sets[k];
      if (s.species == PKMN::Data::Species::None)
        continue;
      if (p.species != PKMN::Data::Species::None) {
        Set full = s;
        full.species = p.species;
        full.level = p.level;
        full.moves = sampler::complete(p, s);
        const PKMN::Pokemon ref = PKMN::Init::init_pokemon(full);
        for (uint8_t i = 0; i < 4; i++) {
          if (p.moves[i].id == sampler::D::None)
            p.moves[i] = ref.moves[i];
        }
        continue;
      }
      if (k >= teamsize_)
        continue;
      p = PKMN::Init::init_pokemon(s);
      for (uint8_t &o : side.order) {
        if (o == 0) {
          o = uint8_t(k + 1);
          break;
        }
      }
    }
    if (side.order[0] && !side.active.volatiles.transform()) {
      const PKMN::Pokemon &p = side.stored();
      for (uint8_t i = 0; i < 4; i++) {
        if (side.active.moves[i].id == sampler::D::None)
          side.active.moves[i] = p.moves[i];
      }
    }
  }

private:
  struct Match {
    uint32_t team;
    std::array<int8_t, 6> owner; // set j -> revealed Pokémon, or -1
  };

  const Pool &pool_;
  const Bookkeeping &now_;
  uint8_t target_;
  uint8_t teamsize_ = 6;
  uint8_t seen_ = 0;

  bool seen(uint8_t k) const { return seen_ >> k & 1; }
  std::vector<Match> matches_;
  std::vector<double> cdf_;

  template <class RNG> Guess from_team(const Match &m, RNG &rng) const {
    Guess g;
    g.team = m.team;
    const Team &team = pool_.teams[m.team];
    const size_t n = std::min<size_t>(team.size(), 6);
    for (uint8_t j = 0; j < n; j++) {
      if (m.owner[j] >= 0)
        g.sets[size_t(m.owner[j])] = team[j];
    }
    uint8_t k = 0;
    for (uint8_t j = 0; j < n; j++) {
      if (m.owner[j] >= 0)
        continue;
      while (k < teamsize_ && seen(k))
        k++;
      if (k == teamsize_)
        break;
      g.sets[k++] = team[j];
    }
    while (k < teamsize_ && seen(k))
      k++;
    if (k < teamsize_) {
      g.source = Guess::FromSets;
      g.team = UINT32_MAX;
      fill_unseen(g, rng);
    }
    return g;
  }

  template <class RNG> void fill_unseen(Guess &g, RNG &rng) const {
    for (uint8_t k = 0; k < teamsize_; k++) {
      if (seen(k) || g.sets[k].species != PKMN::Data::Species::None)
        continue;
      const int j = draw_set(rng, [&](const Set &s) {
        return std::none_of(g.sets.begin(), g.sets.end(), [&](const Set &t) {
          return t.species == s.species;
        });
      });
      if (j < 0)
        break;
      g.sets[k] = pool_.sets[size_t(j)];
    }
  }

  template <class RNG, class F> int draw_set(RNG &rng, F ok) const {
    double total = 0;
    for (size_t j = 0; j < pool_.sets.size(); j++)
      total += ok(pool_.sets[j]) ? pool_.set_weight[j] : 0;
    if (total <= 0)
      return -1;
    double u = std::uniform_real_distribution<double>(0, total)(rng);
    int last = -1;
    for (size_t j = 0; j < pool_.sets.size(); j++) {
      if (!ok(pool_.sets[j]))
        continue;
      last = int(j);
      u -= pool_.set_weight[j];
      if (u < 0)
        return int(j);
    }
    return last;
  }

  static void clear_fainted_status(PKMN::Side &side) {
    for (PKMN::Pokemon &p : side.pokemon) {
      if (p.species != PKMN::Data::Species::None && p.hp == 0)
        p.status = PKMN::Data::Status(0);
    }
  }

  static void set_hp(PKMN::Side &side, const std::array<uint16_t, 7> &est) {
    for (uint8_t k = 1; k <= 6; k++) {
      PKMN::Pokemon &p = side.pokemon[k - 1];
      if (p.species != PKMN::Data::Species::None && (est[k] || p.hp == 0))
        p.hp = est[k];
      if (p.hp == 0)
        p.status = PKMN::Data::Status(0);
    }
  }

  // Rewrites side `target_`'s public `% / 100` health messages to running
  // `est / max_hp` estimates (opponent's messages are already `% / 100`).
  void rewrite_target(Obs &o, const std::array<uint16_t, 7> &max,
                      std::array<uint16_t, 7> &est) const {
    uint8_t *d = nullptr;
    if (o.type == ArgType::Faint) {
      if (ident_player(o.data[0]) == target_)
        est[ident_slot(o.data[0])] = 0;
      return;
    }
    switch (o.type) {
    case ArgType::Switch:
      d = o.data + 3;
      break;
    case ArgType::Damage:
    case ArgType::Heal:
    case ArgType::SetHP:
      d = o.data + 1;
      break;
    default:
      return;
    }
    const uint8_t id = o.data[0], s = ident_player(id), k = ident_slot(id);
    if (s != target_)
      return;
    const uint16_t hp = uint16_t(d[0] | d[1] << 8),
                   m = uint16_t(d[2] | d[3] << 8);
    const uint16_t full = max[k];
    const uint16_t prev = est[k] ? est[k] : full;
    const uint16_t nhp = m ? bk::hp_from_percent(prev, full, hp, m) : hp;
    est[k] = nhp;
    d[0] = uint8_t(nhp), d[1] = uint8_t(nhp >> 8), d[2] = uint8_t(full),
    d[3] = uint8_t(full >> 8);
  }
};

} // namespace Determinize
