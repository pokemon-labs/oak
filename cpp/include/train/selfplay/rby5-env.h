// Stateless single-POV Gen 1 self-play environment for rby5
// (docs/rby5-spec.md).
//
// Leaner than Train::SelfPlay::Env:
//   - One shared PublicBookkeeping + one in-place PublicView pass per turn
//     (no per-player View/viewed copies, no history vector, no log
//     tokenization).
//   - Direct fixed 9-slot action space (0..3 = move(1..4), 4..8 =
//   switch(2..6)).
//   - Direct parallel encoding into contiguous (u8[D, 255], i16[D, 162],
//     legal[D, 9]) arrays (588 bytes/decision).

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <deque>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <encode/tokens/rby5.h>
#include <showdown/bookkeeping.h>
#include <showdown/obs.h>
#include <showdown/request-data.h>
#include <showdown/teams.h>
#include <showdown/view.h>
#include <train/selfplay/env.h>

namespace Train::SelfPlay {

struct Rby5Battle {
  enum Chosen : uint8_t { Held, Advanced, Ended };

  pkmn_gen1_battle battle{};
  std::array<uint8_t, Showdown::LOG_SIZE> buffer{};
  pkmn_gen1_battle_options options{};
  Showdown::PublicView public_view{};
  Showdown::Bookkeeping bk{};
  std::vector<Showdown::Obs> obs_scratch;
  pkmn_result result = 0;
  Showdown::RequestData request[2]{};
  std::array<bool, Encode::Rby5::ACTIONS> legal_mask[2]{};
  uint8_t n_actions[2]{0, 0};
  std::array<pkmn_choice, Showdown::MAX_CHOICES> engine_legal[2]{};
  uint8_t n_engine_legal[2]{0, 0};
  Showdown::Binds binds{};
  pkmn_choice pending[2]{0, 0};
  bool chosen[2]{false, false};
  bool asked[2]{false, false};

  Rby5Battle() = default;
  Rby5Battle(const Rby5Battle &) = delete;
  Rby5Battle &operator=(const Rby5Battle &) = delete;

  const PKMN::Battle &state() const { return PKMN::view(battle); }
  uint16_t turn() const { return state().turn; }
  bool over() const { return pkmn_result_type(result) != PKMN_RESULT_NONE; }

  bool needs_choice(uint8_t p) const {
    return !over() && !chosen[p] &&
           request[p].kind != Showdown::RequestData::Wait;
  }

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

  void reset(const pkmn_gen1_battle &b) {
    battle = b;
    public_view = Showdown::PublicView{};
    std::array<uint8_t, 2> teamsize{};
    for (size_t s = 0; s < 2; s++) {
      for (const PKMN::Pokemon &p : state().sides[s].pokemon)
        teamsize[s] += p.species != PKMN::Data::Species::None;
    }
    bk = Showdown::Bookkeeping(teamsize);
    binds = Showdown::Binds{};
    chance_ = {};
    first_ = true;
    asked[0] = asked[1] = false;
    advance(0, 0);
  }

  // Resume mid-game from a determinized world (for stateless rby5 MMD
  // rollouts). Maps already-seen slots `1..6` in `pub_bk` to themselves in
  // `public_view` and leaves unseen slots at `0` so first-appearance numbering
  // continues cleanly when unseen Pokémon switch in.
  void resume(const pkmn_gen1_battle &b,
              const pkmn_gen1_chance_durations &durations,
              const std::array<pkmn_choice_kind, 2> &kinds,
              const Showdown::Binds &bd, const Showdown::Bookkeeping &pub_bk) {
    battle = b;
    public_view = Showdown::PublicView{};
    for (uint8_t p = 0; p < 2; p++) {
      uint8_t max_seen = 0;
      for (uint8_t s = 1; s <= 6; s++) {
        if (pub_bk.battle.sides[p].pokemon[s - 1].species !=
            PKMN::Data::Species::None) {
          public_view.number[p][s] = s;
          max_seen = s;
        }
      }
      public_view.seen[p] = max_seen;
    }
    bk = pub_bk;
    binds = bd;
    result = 0;
    chance_ = {};
    chance_.durations = durations;
    first_ = true;
    asked[0] = asked[1] = false;
    for (uint8_t p = 0; p < 2; p++)
      ask(p, kinds[p]);
    chosen[0] = chosen[1] = false;
  }

  // Answer player `p` with fixed action slot `a` (0..8), or pass when `a == 9`
  // (only if no legal move/switch exists).
  Chosen choose_action(uint8_t p, uint8_t a) {
    assert(needs_choice(p));
    pkmn_choice opt = 0;
    if (a < Encode::Rby5::ACTIONS) {
      assert(legal_mask[p][a]);
      opt = Encode::Rby5::action_to_choice(a);
    }
    pending[p] = opt ? Showdown::engine_choice(
                           opt, {engine_legal[p].data(), n_engine_legal[p]})
                     : pkmn_choice(0);
    chosen[p] = true;
    const uint8_t q = uint8_t(1 - p);
    if (request[q].kind == Showdown::RequestData::Wait) {
      pending[q] = 0;
      chosen[q] = true;
    }
    if (!chosen[q])
      return Held;
    advance(pending[0], pending[1]);
    return over() ? Ended : Advanced;
  }

  uint8_t single_action(uint8_t p) const {
    for (uint8_t a = 0; a < Encode::Rby5::ACTIONS; a++) {
      if (legal_mask[p][a])
        return a;
    }
    return Encode::Rby5::ACTIONS; // pass
  }

private:
  pkmn_gen1_chance_options chance_{};
  bool first_ = false;

  void advance(pkmn_choice c1, pkmn_choice c2) {
    pkmn_gen1_log_options log{buffer.data(), buffer.size()};
    pkmn_gen1_battle_options_set(&options, &log, first_ ? &chance_ : nullptr,
                                 nullptr);
    first_ = false;
    const PKMN::Battle before = state();
    result = pkmn_gen1_battle_update(&battle, c1, c2, &options);
    binds.update(before, state());
    assert(pkmn_result_type(result) != PKMN_RESULT_ERROR);

    const size_t pn = public_view.apply({buffer.data(), buffer.size()});
    obs_scratch.clear();
    Showdown::split({buffer.data(), pn}, obs_scratch);
    bk.update(obs_scratch);

    for (uint8_t p = 0; p < 2; p++) {
      if (over()) {
        request[p] = Showdown::RequestData{};
        request[p].kind = Showdown::RequestData::Wait;
        legal_mask[p] = {};
        n_actions[p] = n_engine_legal[p] = 0;
        continue;
      }
      ask(p, p == 0 ? pkmn_result_p1(result) : pkmn_result_p2(result));
    }
    chosen[0] = chosen[1] = false;
  }

  void ask(uint8_t p, pkmn_choice_kind kind) {
    n_engine_legal[p] = uint8_t(pkmn_gen1_battle_choices(
        &battle, p == 0 ? PKMN_PLAYER_P1 : PKMN_PLAYER_P2, kind,
        engine_legal[p].data(), engine_legal[p].size()));
    request[p] = Showdown::request_data(state(), p, kind, binds.of(state(), p));
    legal_mask[p] = {};
    uint8_t cnt = 0;
    const auto &r = request[p];
    if (r.kind == Showdown::RequestData::Move_) {
      if (r.active.locked) {
        legal_mask[p][0] = true;
        cnt++;
      } else {
        for (uint8_t i = 0; i < 4; i++) {
          if (r.active.moves[i].id != PKMN::Data::Move::None &&
              !r.active.moves[i].disabled) {
            legal_mask[p][i] = true;
            cnt++;
          }
        }
      }
    }
    if (r.kind != Showdown::RequestData::Wait &&
        !(r.kind == Showdown::RequestData::Move_ && r.active.trapped)) {
      for (uint8_t s = 1; s < r.size && s < 6; s++) {
        if (r.side[s].hp > 0) {
          legal_mask[p][3 + s] = true;
          cnt++;
        }
      }
    }
    n_actions[p] = cnt;
  }
};

struct Rby5Decision {
  uint32_t battle;
  uint32_t game;
  uint8_t player;
};

struct Rby5Shard {
  size_t begin = 0, end = 0;
  std::mt19937_64 rng;
  std::vector<Rby5Decision> decisions;
  std::vector<uint8_t> u8;    // D * U8_FIELDS
  std::vector<int16_t> i16;   // D * I16_FIELDS
  std::vector<uint8_t> legal; // D * ACTIONS (0/1 bools)
  std::vector<End> ends;
  std::vector<uint64_t> team_counts;
  std::deque<Queued> queue;
  uint64_t forced = 0, games = 0, capped = 0;
};

class Rby5Env {
public:
  Rby5Env(size_t battles, uint64_t seed, size_t shards, int threads,
          std::vector<Showdown::Team> teams, uint16_t max_turns)
      : battles_(new Rby5Battle[battles]), size_(battles), games_(battles, 0),
        teams_of_(battles), shards_(std::min(shards, battles)),
        threads_(threads), teams_(std::move(teams)),
        max_turns_(max_turns ? max_turns : MAX_TURNS) {
    assert(battles > 0 && shards > 0);
    for (const Showdown::Team &t : teams_) {
      if (t.empty() || t.size() > 6)
        throw std::invalid_argument("a team has 1-6 Pokémon");
    }
    set_team_weights(std::vector<double>(teams_.size(), 1.0));
    const size_t k = shards_.size();
    for (size_t s = 0; s < k; s++) {
      Rby5Shard &sh = shards_[s];
      sh.begin = battles * s / k;
      sh.end = battles * (s + 1) / k;
      std::seed_seq seq{seed, uint64_t(s)};
      sh.rng.seed(seq);
      sh.team_counts.assign(teams_.size(), 0);
    }
  }

  void set_team_weights(const std::vector<double> &w, int role = -1) {
    if (w.size() != teams_.size())
      throw std::invalid_argument("one weight per team");
    if (role < -1 || role > 1)
      throw std::invalid_argument("role is -1, 0 or 1");
    double total = 0;
    for (double x : w) {
      if (!(x >= 0))
        throw std::invalid_argument("weights must be nonnegative");
      total += x;
    }
    if (!teams_.empty() && !(total > 0))
      throw std::invalid_argument("weights sum to 0");
    for (int r = 0; r < 2; r++) {
      if (role != -1 && role != r)
        continue;
      prob_[r].resize(w.size());
      cdf_[r].resize(w.size());
      double acc = 0;
      for (size_t i = 0; i < w.size(); i++) {
        prob_[r][i] = w[i] / total;
        acc += prob_[r][i];
        cdf_[r][i] = acc;
      }
    }
  }

  void set_alternate(bool on) { alternate_ = on; }
  void set_idle(bool on) { idle_when_empty_ = on; }

  const std::vector<double> &team_probs(int role = 0) const {
    return prob_[role];
  }
  size_t pool_size() const { return teams_.size(); }
  size_t size() const { return size_; }
  int threads() const { return threads_; }
  const Rby5Battle &battle(size_t b) const { return battles_[b]; }
  const std::vector<Rby5Shard> &shards() const { return shards_; }

  size_t decisions() const {
    size_t n = 0;
    for (const Rby5Shard &sh : shards_)
      n += sh.decisions.size();
    return n;
  }

  size_t first(size_t s) const {
    size_t n = 0;
    for (size_t t = 0; t < s; t++)
      n += shards_[t].decisions.size();
    return n;
  }

  void reset() {
#pragma omp parallel for schedule(dynamic) num_threads(threads_)
    for (size_t s = 0; s < shards_.size(); s++) {
      Rby5Shard &sh = shards_[s];
      sh.ends.clear();
      for (size_t b = sh.begin; b < sh.end; b++) {
        games_[b] = 0;
        start(sh, b);
      }
      gather(sh);
    }
  }

  void step(std::span<const uint8_t> actions) {
    assert(actions.size() == decisions());
    std::vector<size_t> at(shards_.size());
    for (size_t s = 0; s < shards_.size(); s++)
      at[s] = first(s);
#pragma omp parallel for schedule(dynamic) num_threads(threads_)
    for (size_t s = 0; s < shards_.size(); s++) {
      Rby5Shard &sh = shards_[s];
      sh.ends.clear();
      const uint8_t *act = actions.data() + at[s];
      for (size_t k = 0; k < sh.decisions.size(); k++) {
        const Rby5Decision &d = sh.decisions[k];
        assert(games_[d.battle] == d.game);
        battles_[d.battle].asked[d.player] = false;
        answer(sh, d.battle, d.player, act[k]);
      }
      gather(sh);
    }
  }

private:
  std::unique_ptr<Rby5Battle[]> battles_;
  size_t size_;
  std::vector<uint32_t> games_;
  std::vector<Teams> teams_of_;
  std::vector<Rby5Shard> shards_;
  int threads_;
  std::vector<Showdown::Team> teams_;
  uint16_t max_turns_;
  std::array<std::vector<double>, 2> prob_, cdf_;
  bool alternate_ = false;
  bool idle_when_empty_ = false;
  std::vector<uint8_t> idle_ = std::vector<uint8_t>(size_, 0);

  size_t draw(Rby5Shard &sh, int role) {
    const std::vector<double> &prob = prob_[role];
    const std::vector<double> &cdf = cdf_[role];
    const double u =
        std::uniform_real_distribution<double>(0, cdf.back())(sh.rng);
    size_t i =
        size_t(std::upper_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
    if (i == cdf.size()) {
      for (i--; prob[i] == 0; i--) {
      }
    }
    sh.team_counts[i]++;
    return i;
  }

  void start(Rby5Shard &sh, size_t b) {
    Teams &t = teams_of_[b];
    idle_[b] = 0;
    if (!sh.queue.empty()) {
      const Queued q = std::move(sh.queue.front());
      sh.queue.pop_front();
      t = q.teams;
      const Showdown::Team &t1 = q.own ? (*q.own)[0] : teams_[t.index[0]];
      const Showdown::Team &t2 = q.own ? (*q.own)[1] : teams_[t.index[1]];
      battles_[b].reset(Showdown::init_battle(sh.rng(), t1, t2));
      return;
    }
    if (idle_when_empty_) {
      idle_[b] = 1;
      return;
    }
    if (teams_.empty()) {
      t = Teams{};
      const Showdown::Team t1 = Showdown::random_team(sh.rng);
      const Showdown::Team t2 = Showdown::random_team(sh.rng);
      battles_[b].reset(Showdown::init_battle(sh.rng(), t1, t2));
      return;
    }
    for (size_t s = 0; s < 2; s++) {
      const int role = int(s ^ (alternate_ ? b & 1 : 0));
      const size_t i = draw(sh, role);
      t.index[s] = int32_t(i);
      t.prob[s] = prob_[role][i];
    }
    battles_[b].reset(Showdown::init_battle(sh.rng(), teams_[t.index[0]],
                                            teams_[t.index[1]]));
  }

  void end(Rby5Shard &sh, size_t b, Outcome outcome, bool capped = false) {
    sh.ends.push_back({uint32_t(b), games_[b], outcome, teams_of_[b], capped});
    sh.games++;
    games_[b]++;
    start(sh, b);
  }

  static Outcome outcome(pkmn_result r) {
    switch (pkmn_result_type(r)) {
    case PKMN_RESULT_WIN:
      return Outcome::Win;
    case PKMN_RESULT_LOSE:
      return Outcome::Lose;
    default:
      return Outcome::Tie;
    }
  }

  void answer(Rby5Shard &sh, size_t b, uint8_t p, uint8_t action) {
    Rby5Battle &d = battles_[b];
    switch (d.choose_action(p, action)) {
    case Rby5Battle::Held:
      break;
    case Rby5Battle::Advanced:
      if (d.turn() > max_turns_) {
        sh.capped++;
        end(sh, b, Outcome::Tie, true);
      }
      break;
    case Rby5Battle::Ended:
      assert(pkmn_result_type(d.result) != PKMN_RESULT_ERROR);
      end(sh, b, outcome(d.result));
      break;
    }
  }

  void gather(Rby5Shard &sh) {
    sh.decisions.clear();
    sh.u8.clear();
    sh.i16.clear();
    sh.legal.clear();
    for (size_t b = sh.begin; b < sh.end; b++) {
      if (idle_[b]) {
        if (sh.queue.empty())
          continue;
        start(sh, b);
      }
      Rby5Battle &d = battles_[b];
      for (bool again = true; again && !idle_[b];) {
        again = false;
        for (uint8_t p = 0; p < 2; p++) {
          if (d.asked[p] || !d.needs_choice(p))
            continue;
          if (d.n_actions[p] <= 1) {
            sh.forced++;
            answer(sh, b, p, d.single_action(p));
            again = true;
            break;
          }
          const size_t u0 = sh.u8.size();
          const size_t i0 = sh.i16.size();
          const size_t l0 = sh.legal.size();
          sh.u8.resize(u0 + Encode::Rby5::U8_FIELDS);
          sh.i16.resize(i0 + Encode::Rby5::I16_FIELDS);
          sh.legal.resize(l0 + Encode::Rby5::ACTIONS);
          bool legal_tmp[Encode::Rby5::ACTIONS]{};
          const auto ps = d.pub_slots(p);
          Encode::Rby5::encode(d.bk, d.request[p], ps, p, sh.u8.data() + u0,
                               sh.i16.data() + i0, legal_tmp);
          for (size_t a = 0; a < Encode::Rby5::ACTIONS; a++)
            sh.legal[l0 + a] = uint8_t(legal_tmp[a]);
          d.asked[p] = true;
          sh.decisions.push_back({uint32_t(b), games_[b], p});
        }
      }
    }
  }
};

} // namespace Train::SelfPlay
