// One battle as a Showdown server runs it, on libpkmn (main2's BattleData
// without the net's inputs): each player chooses on its own (`choose`,
// Showdown's side.choose), and the update runs once both have a choice. The
// request and its choices are Showdown's (request-data.h's
// `showdown_choices`); each choice is played as libpkmn's `engine_choice`.
// Gen 1 has no hidden-illegal choice, so every one is accepted. Showdown's
// request shows a bind's turns, which `binds` tracks (request-data.h).
//
// Each player reads its own view of the log (view.h, Showdown's stream for
// that player): each update's bytes are rewritten per player (`viewed`).
// With `track` set (off by default), each player's view also updates its
// Bookkeeping (bookkeeping.h) and `history`; with `keep_after` too, `after`
// keeps each player's Bookkeeping after each update, before the request
// that follows it (determinize/sampler.h's `after`).

#pragma once

#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include <libpkmn/data.h>

#include <showdown/bookkeeping.h>
#include <showdown/obs.h>
#include <showdown/request-data.h>
#include <showdown/view.h>

namespace Showdown {

struct SelfPlay {
  enum Chosen : uint8_t { Held, Advanced, Ended };

  pkmn_gen1_battle battle;
  std::array<uint8_t, LOG_SIZE> buffer;
  size_t used = 0; // the last update's bytes in `buffer`, before its null
  pkmn_gen1_battle_options options;
  View view[2];
  PublicView public_view;
  pkmn_result result;
  RequestData request[2];
  // Showdown's choices for each player's request, and libpkmn's.
  std::array<pkmn_choice, MAX_CHOICES> option[2];
  uint8_t n_option[2];
  std::array<pkmn_choice, MAX_CHOICES> legal[2];
  uint8_t n_legal[2];
  Binds binds;
  pkmn_choice pending[2];
  bool chosen[2];
  // The last update as each player's view shows it (with its null).
  std::vector<uint8_t> viewed[2];
  std::vector<uint8_t> public_viewed;
  bool track = false;
  Bookkeeping bk;
  std::vector<std::vector<Obs>> history;
  bool keep_after = false;
  std::vector<Bookkeeping> after;

  SelfPlay() = default;
  // `options` points at `buffer`.
  SelfPlay(const SelfPlay &) = delete;
  SelfPlay &operator=(const SelfPlay &) = delete;

  const PKMN::Battle &state() const { return PKMN::view(battle); }
  const PKMN::Durations &durations() const { return PKMN::view(durations_); }
  uint16_t turn() const { return state().turn; }

  // Maps each slot i of `request[p].side[i]` (0..request[p].size-1) to its
  // 1..6 first-appearance slot in `bk.battle.sides[p]` (0 if unseen).
  std::array<uint8_t, 6> pub_slots(uint8_t p) const {
    std::array<uint8_t, 6> out{};
    const PKMN::Side &side = state().sides[p];
    uint8_t n = 0;
    for (uint8_t s = 1; s <= 6; s++) {
      if (side.order[s - 1] == 0)
        continue;
      const PKMN::Pokemon &pk = side.get(s);
      if (pk.species == PKMN::Data::Species::None)
        continue;
      out[n++] = public_view.number[p][side.order[s - 1]];
    }
    return out;
  }

  struct NoHook {
    void before_advance() const noexcept {}
    void on_raw(std::span<const uint8_t>) const noexcept {}
    void on_view(uint8_t, std::span<const uint8_t>) const noexcept {}
  };

  // Starts `b`: the leads come in and the first requests go out.
  template <class Hook = NoHook>
  void reset_with(const pkmn_gen1_battle &b, Hook &&hook = {}) {
    battle = b;
    view[0] = View{0};
    view[1] = View{1};
    public_view = PublicView{};
    if (track) {
      std::array<uint8_t, 2> teamsize{};
      for (size_t s = 0; s < 2; s++) {
        for (const PKMN::Pokemon &p : state().sides[s].pokemon) {
          teamsize[s] += p.species != PKMN::Data::Species::None;
        }
      }
      bk = Bookkeeping(teamsize);
      history.clear();
      after.clear();
    }
    binds = Binds{};
    // libpkmn keeps the chance durations across updates; a new game starts
    // on fresh ones.
    chance_ = {};
    first_ = true;
    advance_with(0, 0, hook);
  }

  void reset(const pkmn_gen1_battle &b) { reset_with(b, NoHook{}); }

  // Starts from world `b` mid-game (a determinized sample's), each player's
  // request of kind `kinds[p]`, with the shared public Bookkeeping `pub_bk`
  // (with `track`); `durations` go to the first update as libpkmn's chance
  // durations. `public_view` maps already-seen slots `1..6` in `pub_bk` to
  // themselves and leaves unseen slots at `0` so first-appearance numbering
  // continues cleanly as unseen Pokémon switch in during rollouts.
  void resume(const pkmn_gen1_battle &b,
              const pkmn_gen1_chance_durations &durations,
              const std::array<pkmn_choice_kind, 2> &kinds, const Binds &bd,
              const Bookkeeping *pub_bk) {
    battle = b;
    public_view = PublicView{};
    for (uint8_t p = 0; p < 2; p++) {
      view[p] = identity_view(p);
      if (pub_bk) {
        uint8_t max_seen = 0;
        for (uint8_t s = 1; s <= 6; s++) {
          if (pub_bk->battle.sides[p].pokemon[s - 1].species !=
              PKMN::Data::Species::None) {
            public_view.number[p][s] = s;
            max_seen = s;
          }
        }
        public_view.seen[p] = max_seen;
      } else {
        for (uint8_t s = 1; s <= 6; s++)
          public_view.number[p][s] = s;
        public_view.seen[p] = 6;
      }
    }
    if (track && pub_bk) {
      bk = *pub_bk;
      history.clear();
      after.clear();
    }
    binds = bd;
    result = 0;
    chance_.durations = durations;
    durations_ = durations;
    first_ = true;
    for (uint8_t p = 0; p < 2; p++) {
      ask(p, kinds[p]);
    }
    chosen[0] = chosen[1] = false;
  }

  bool over() const { return pkmn_result_type(result) != PKMN_RESULT_NONE; }

  // Whether `p` has a request to answer: not Wait, and no choice held.
  bool needs_choice(uint8_t p) const {
    return !over() && !chosen[p] && request[p].kind != RequestData::Wait;
  }

  // Showdown's side.choose: `c` must be one of option[p].
  template <class Hook = NoHook>
  Chosen choose_with(uint8_t p, pkmn_choice c, Hook &&hook = {}) {
    assert(needs_choice(p));
    pending[p] = engine_choice(c, {legal[p].data(), n_legal[p]});
    chosen[p] = true;
    const uint8_t q = 1 - p;
    if (request[q].kind == RequestData::Wait) {
      pending[q] = 0;
      chosen[q] = true;
    }
    if (!chosen[q]) {
      return Held;
    }
    hook.before_advance();
    advance_with(pending[0], pending[1], hook);
    return over() ? Ended : Advanced;
  }

  Chosen choose(uint8_t p, pkmn_choice c) {
    return choose_with(p, c, NoHook{});
  }

protected:
  template <class Hook>
  void advance_with(pkmn_choice c1, pkmn_choice c2, Hook &&hook) {
    pkmn_gen1_log_options log{buffer.data(), buffer.size()};
    pkmn_gen1_battle_options_set(&options, &log, first_ ? &chance_ : nullptr,
                                 nullptr);
    first_ = false;
    const PKMN::Battle before = state();
    result = pkmn_gen1_battle_update(&battle, c1, c2, &options);
    durations_ = *pkmn_gen1_battle_options_chance_durations(&options);
    binds.update(before, state());
    assert(pkmn_result_type(result) != PKMN_RESULT_ERROR);
    used = 0;
    while (buffer[used] != 0) {
      used += 1 + message_size(ArgType(buffer[used]), &buffer[used + 1]);
    }
    hook.on_raw({buffer.data(), used});
    if (track) {
      public_viewed.assign(buffer.begin(),
                           buffer.begin() + std::ptrdiff_t(used + 1));
      public_viewed[used] = 0;
      const size_t pn = public_view.apply(public_viewed);
      public_viewed.resize(pn);
      public_viewed.push_back(0);
      std::vector<Obs> obs = split({public_viewed.data(), pn});
      bk.update(obs);
      history.push_back(std::move(obs));
      if (keep_after) {
        after.push_back(bk);
      }
    }
    for (uint8_t p = 0; p < 2; p++) {
      std::vector<uint8_t> &copy = viewed[p];
      copy.assign(buffer.begin(), buffer.begin() + std::ptrdiff_t(used + 1));
      copy[used] = 0;
      const size_t n = view[p].apply(copy);
      copy.resize(n);
      copy.push_back(0);
      hook.on_view(p, {copy.data(), n});
      if (over()) {
        request[p] = RequestData{};
        request[p].kind = RequestData::Wait;
        n_legal[p] = n_option[p] = 0;
        continue;
      }
      ask(p, p == 0 ? pkmn_result_p1(result) : pkmn_result_p2(result));
    }
    chosen[0] = chosen[1] = false;
  }

  // p's request of `kind` on the battle now, its choices and libpkmn's.
  void ask(uint8_t p, pkmn_choice_kind kind) {
    n_legal[p] = uint8_t(pkmn_gen1_battle_choices(
        &battle, p == 0 ? PKMN_PLAYER_P1 : PKMN_PLAYER_P2, kind,
        legal[p].data(), legal[p].size()));
    request[p] = request_data(state(), p, kind, binds.of(state(), p));
    n_option[p] = showdown_choices(request[p], option[p].data());
  }

  pkmn_gen1_chance_options chance_{};
  pkmn_gen1_chance_durations durations_{};
  bool first_ = false;
};

} // namespace Showdown
