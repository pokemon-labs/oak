// Test-time rollout engine for Ataraxos vanilla and Joint Bayesian MMD search:
// samples determinized type worlds (history-sampler.h), builds prefill history
// summaries, runs batched forced-root rollouts to a target depth, and gathers
// decisions/leaves for the neural actor.

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <memory>
#include <random>
#include <span>
#include <vector>

#include <search/mcts/durations.h>
#include <search/mmd/history-sampler.h>
#include <train/selfplay/env.h>

namespace Search::MMD {

using Determinize::Guess;
using Determinize::Pool;
using Encode::Tokens::encode;
using Encode::Tokens::encode_state;
using Encode::Tokens::REQUEST_FIELDS;
using Encode::Tokens::STATE_FIELDS;
using Encode::Tokens::Token;
using Showdown::Binds;
using Showdown::Bookkeeping;
using Showdown::MAX_CHOICES;
using Showdown::Obs;
using Showdown::request_data;
using Showdown::RequestData;
using Showdown::showdown_choices;
using Showdown::Team;
using Train::SelfPlay::BattleData;
using Train::SelfPlay::Decision;
using Train::SelfPlay::Shard;

struct Root {
  uint8_t player;
  uint8_t n; // our choices
  std::array<pkmn_choice, MAX_CHOICES> options;
  uint32_t first_world, worlds;
  uint32_t first_rollout, rollouts;
};

struct World {
  uint32_t root;
  Guess::Source source;
  pkmn_choice_kind foe_kind;
  // the foe's prefill summaries: summary i is tokens [ends[i - 1], ends[i])
  std::vector<Token> tokens;
  std::vector<uint32_t> ends;
  std::vector<int16_t> requests; // REQUEST_FIELDS per summary
  uint32_t t0 = 0;
};

struct Rollout {
  uint32_t root, world;
  uint8_t action;
  uint16_t until; // the leaf's turn
  bool done = false;
  bool differs = false; // the world's choices for us aren't the root's
  float value = 0;
  // joint: `root` a joint root, the cell's types and the foe's root choice
  bool joint = false;
  uint8_t a = 0, b = 0, foe_action = 0;
};

// One type of one side at a joint root.
struct JointType {
  uint32_t root;
  uint8_t side;      // 0 ours, 1 the foe's
  uint8_t viewer;    // absolute player id (0 P1, 1 P2)
  bool real = false; // A0: our real team, the real actor's cache
  Guess guess;
  // its summaries before the root decision (none for A0)
  World prefill;
  // its choices at the root (1 when it waits)
  uint8_t n = 1;
  std::array<pkmn_choice, MAX_CHOICES> options{};
  // n >= 2: the root decision, run on its cache (not for A0): its tokens and
  // request; else its tokens join its first rollout decision (`first`)
  bool decides = false;
  std::vector<Token> chunk, first;
  RequestData request{};
  // the rollouts': its Bookkeeping, our side / foe's world, durations and kind
  Bookkeeping bk;
  PKMN::Side ours{};
  PKMN::Battle world{};
  PKMN::Durations durations{};
  pkmn_choice_kind kind = PKMN_CHOICE_PASS;
};

struct JointRoot {
  uint8_t player;
  uint8_t a, b;
  uint32_t first;        // types [first, first + a) ours, the next b the foe's
  pkmn_choice_kind kind; // ours
  Binds binds;
  uint16_t turn, depth;
};

inline pkmn_choice_kind choice_kind(const RequestData &r) {
  return r.kind == RequestData::Move_    ? PKMN_CHOICE_MOVE
         : r.kind == RequestData::Switch ? PKMN_CHOICE_SWITCH
                                         : PKMN_CHOICE_PASS;
}

class Rollouts {
public:
  // `keep`: the foe's prefill summaries kept (the net's window - 1).
  Rollouts(std::vector<Team> pool, size_t keep, size_t shards = 64,
           int threads = 8, bool state = true)
      : pool_(std::move(pool)), keep_(keep), shards_(shards), threads_(threads),
        state_(state) {}

  Pool &pool() { return pool_; }

  void clear() {
    roots_.clear();
    worlds_.clear();
    rollouts_.clear();
    nows_.clear();
    joints_.clear();
    types_.clear();
    release();
  }

  // The rollouts only (between joint rounds).
  void clear_rollouts() { rollouts_.clear(); }

  size_t add(uint8_t p, const Bookkeeping &now,
             std::span<const uint8_t, 6> our_pub_slots,
             std::span<const std::vector<Obs>> updates,
             std::span<const Bookkeeping> after, const RequestData &request,
             std::span<const pkmn_choice> options, const Binds &binds,
             uint32_t worlds, uint32_t reps, uint16_t depth, uint64_t seed,
             const Guess *fixed = nullptr) {
    assert(options.size() >= 1 && options.size() <= MAX_CHOICES);
    Root r{p,
           uint8_t(options.size()),
           {},
           uint32_t(worlds_.size()),
           worlds,
           uint32_t(rollouts_.size()),
           worlds * reps * uint32_t(options.size())};
    std::copy(options.begin(), options.end(), r.options.begin());
    const size_t root = roots_.size();
    roots_.push_back(r);
    nows_.push_back(now);
    std::mt19937_64 rng(seed);
    const uint8_t foe = uint8_t(1 - p);
    Sampler sampler(pool_, now, foe);
    std::vector<Guess> guesses(worlds);
    std::vector<uint64_t> seeds(worlds);
    for (uint32_t w = 0; w < worlds; w++) {
      guesses[w] = fixed ? *fixed : sampler.guess(rng);
      seeds[w] = rng();
    }
    std::vector<Sample> samples(worlds);
#pragma omp parallel for schedule(dynamic) num_threads(threads_)
    for (uint32_t w = 0; w < worlds; w++)
      samples[w] = sampler.sample(guesses[w], request, our_pub_slots, updates,
                                  after, seeds[w]);

    const pkmn_choice_kind ours = choice_kind(request);
    const uint16_t turn = now.battle.turn;
    for (uint32_t w = 0; w < worlds; w++) {
      Sample &s = samples[w];
      World &x = worlds_.emplace_back();
      x.root = uint32_t(root);
      x.source = s.guess.source;
      const PKMN::Battle &b = PKMN::view(s.battle);
      x.foe_kind = b.sides[foe].stored().hp == 0 ? PKMN_CHOICE_SWITCH
                   : b.sides[p].stored().hp == 0 ? PKMN_CHOICE_PASS
                                                 : PKMN_CHOICE_MOVE;
      prefill(s,
              s.ends.size() -
                  (x.foe_kind != PKMN_CHOICE_PASS && !s.ends.empty() ? 1 : 0),
              x, first_chunk_.emplace_back());
      samples_.push_back(std::move(s));
      for (uint8_t a = 0; a < r.n; a++) {
        for (uint32_t k = 0; k < reps; k++)
          rollouts_.push_back({uint32_t(root), uint32_t(worlds_.size() - 1), a,
                               uint16_t(turn + depth)});
      }
      kinds_.push_back(
          {p == 0 ? ours : x.foe_kind, p == 0 ? x.foe_kind : ours});
      binds_.push_back(binds);
    }
    return root;
  }

  size_t add_joint(uint8_t p, const Bookkeeping &now,
                   std::span<const uint8_t, 6> our_pub_slots,
                   std::span<const std::vector<Obs>> updates,
                   std::span<const Bookkeeping> after,
                   const RequestData &request,
                   std::span<const pkmn_choice> options, const Binds &binds,
                   uint8_t a, uint8_t b, uint16_t depth, uint64_t seed,
                   const Guess *fixed = nullptr) {
    assert(a >= 1 && b >= 1 && options.size() >= 1 &&
           options.size() <= MAX_CHOICES);
    const uint8_t foe = uint8_t(1 - p);
    const size_t root = joints_.size();
    joints_.push_back({p, a, b, uint32_t(types_.size()), choice_kind(request),
                       binds, now.battle.turn, depth});
    std::mt19937_64 rng(seed);
    Sampler foes(pool_, now, foe);
    std::vector<Guess> gb(b);
    std::vector<uint64_t> seeds(b);
    for (uint8_t k = 0; k < b; k++) {
      gb[k] = fixed ? *fixed : foes.guess(rng);
      seeds[k] = rng();
    }
    std::vector<Sample> samples(b);
#pragma omp parallel for schedule(dynamic) num_threads(threads_)
    for (uint8_t k = 0; k < b; k++)
      samples[k] = foes.sample(gb[k], request, our_pub_slots, updates, after,
                               seeds[k], false);
    // our side as the foe has seen it is already in purely-public `now`
    Sampler ours(pool_, now, p);
    std::vector<Guess> ga(a);
    for (uint8_t k = 1; k < a; k++)
      ga[k] = ours.guess(rng);
    std::vector<History> histories(a);
#pragma omp parallel for schedule(dynamic) num_threads(threads_)
    for (uint8_t k = 1; k < a; k++)
      histories[k] = ours.own(ga[k], updates, after);

    const PKMN::Battle &w0 = PKMN::view(samples[0].battle);
    const PKMN::Side &real_ours = w0.sides[p];
    for (uint8_t k = 0; k < a; k++) {
      JointType &t = types_.emplace_back();
      t.root = uint32_t(root);
      t.side = 0;
      t.viewer = p;
      t.real = k == 0;
      t.guess = ga[k];
      t.ours = k == 0 ? real_ours : ours.own_side(ga[k], &real_ours);
      t.bk = now;
      t.kind = joints_[root].kind;
      t.prefill.root = uint32_t(root);
      t.prefill.source = t.guess.source;
      t.prefill.foe_kind = t.kind;
      if (k == 0) {
        t.request = request;
        t.n = uint8_t(options.size());
        std::copy(options.begin(), options.end(), t.options.begin());
        continue;
      }
      PKMN::Battle w = w0;
      w.sides[p] = t.ours;
      t.request = request_data(w, p, t.kind, binds.of(w, p));
      t.n = showdown_choices(t.request, t.options.data());
      t.decides = t.n >= 2;
      const History &h = histories[k];
      prefill(h, h.ends.size() - (t.decides && !h.ends.empty() ? 1 : 0),
              t.prefill, t.decides ? t.chunk : t.first);
    }
    for (uint8_t k = 0; k < b; k++) {
      Sample &s = samples[k];
      JointType &t = types_.emplace_back();
      t.root = uint32_t(root);
      t.side = 1;
      t.viewer = foe;
      t.guess = s.guess;
      t.world = PKMN::view(s.battle);
      t.durations = s.durations;
      t.bk = now;
      const PKMN::Battle &w = t.world;
      t.kind = w.sides[foe].stored().hp == 0 ? PKMN_CHOICE_SWITCH
               : w.sides[p].stored().hp == 0 ? PKMN_CHOICE_PASS
                                             : PKMN_CHOICE_MOVE;
      t.prefill.root = uint32_t(root);
      t.prefill.source = t.guess.source;
      t.prefill.foe_kind = t.kind;
      if (t.kind != PKMN_CHOICE_PASS) {
        t.request = request_data(w, foe, t.kind, binds.of(w, foe));
        t.n = showdown_choices(t.request, t.options.data());
      } else {
        t.request.kind = RequestData::Wait;
      }
      t.decides = t.n >= 2;
      prefill(s,
              s.ends.size() -
                  (t.kind != PKMN_CHOICE_PASS && !s.ends.empty() ? 1 : 0),
              t.prefill, t.decides ? t.chunk : t.first);
    }
    return root;
  }

  void schedule(size_t root, uint8_t a, uint8_t b, uint8_t i, uint8_t j,
                uint32_t count) {
    const JointRoot &J = joints_[root];
    assert(a < J.a && b < J.b && i < types_[J.first + a].n &&
           j < types_[J.first + J.a + b].n);
    Rollout r{uint32_t(root), 0, i, uint16_t(J.turn + J.depth)};
    r.joint = true;
    r.a = a;
    r.b = b;
    r.foe_action = j;
    rollouts_.insert(rollouts_.end(), count, r);
  }

  void start(uint64_t seed) {
    if (battles_size_ < rollouts_.size()) {
      battles_ = std::make_unique<BattleData[]>(rollouts_.size());
      battles_size_ = rollouts_.size();
    }
    const size_t n = std::max<size_t>(1, std::min(shards_, rollouts_.size()));
    shards_v_.assign(n, Shard{});
    leaf_.assign(n, {});
    for (size_t s = 0; s < n; s++) {
      shards_v_[s].begin = rollouts_.size() * s / n;
      shards_v_[s].end = rollouts_.size() * (s + 1) / n;
      shards_v_[s].rng.seed(seed + s);
    }
#pragma omp parallel for schedule(dynamic) num_threads(threads_)
    for (size_t s = 0; s < n; s++) {
      Shard &sh = shards_v_[s];
      for (size_t i = sh.begin; i < sh.end; i++) {
        Rollout &r = rollouts_[i];
        if (r.joint) {
          start_joint(i, seed);
          continue;
        }
        const Root &root = roots_[r.root];
        const Sample &w = samples_[r.world];
        BattleData &d = battles_[i];
        d.track = state_;
        auto durations = std::bit_cast<pkmn_gen1_chance_durations>(w.durations);
        pkmn_gen1_battle b = w.battle;
        PKMN::view(b).rng =
            PKMN::view(w.battle).rng + i * 0x9E3779B97F4A7C15ull;
        d.resume(b, durations, kinds_[r.world], binds_[r.world], &now_of(r));
        d.chunk[1 - root.player] = first_chunk_[r.world];
        const uint8_t p = root.player;
        const pkmn_choice c = root.options[r.action];
        r.differs =
            d.n_option[p] != root.n ||
            !std::equal(root.options.begin(), root.options.begin() + root.n,
                        d.option[p].begin());
        assert(d.needs_choice(p));
        answer(r, d, p, c);
      }
      gather(s);
    }
  }

  void step(std::span<const uint8_t> picks, std::span<const float> values) {
    std::vector<size_t> at(shards_v_.size());
    size_t total = 0;
    for (size_t s = 0; s < shards_v_.size(); s++)
      at[s] = total, total += shards_v_[s].decisions.size();
    assert(picks.size() == total && values.size() == total);
#pragma omp parallel for schedule(dynamic) num_threads(threads_)
    for (size_t s = 0; s < shards_v_.size(); s++) {
      Shard &sh = shards_v_[s];
      for (size_t k = 0; k < sh.decisions.size(); k++) {
        const Decision &x = sh.decisions[k];
        Rollout &r = rollouts_[x.battle];
        BattleData &d = battles_[x.battle];
        d.asked[x.player] = false;
        if (leaf_[s][k]) {
          r.value = values[at[s] + k];
          r.done = true;
          continue;
        }
        assert(picks[at[s] + k] < x.n);
        answer(r, d, x.player, x.options[picks[at[s] + k]]);
      }
      gather(s);
    }
  }

  bool done() const {
    for (const Shard &sh : shards_v_) {
      if (!sh.decisions.empty())
        return false;
    }
    return true;
  }

  std::vector<double> q(size_t root) const {
    const Root &r = roots_[root];
    std::vector<double> sum(r.n, 0);
    std::vector<uint32_t> count(r.n, 0);
    for (uint32_t i = r.first_rollout; i < r.first_rollout + r.rollouts; i++) {
      const Rollout &x = rollouts_[i];
      assert(x.done);
      sum[x.action] += x.value;
      count[x.action]++;
    }
    for (uint8_t a = 0; a < r.n; a++)
      sum[a] /= std::max<uint32_t>(1, count[a]);
    return sum;
  }

  const std::vector<Root> &roots() const { return roots_; }
  const std::vector<World> &worlds() const { return worlds_; }
  const std::vector<Rollout> &rollouts() const { return rollouts_; }
  const std::vector<JointRoot> &joints() const { return joints_; }
  const std::vector<JointType> &types() const { return types_; }
  const std::vector<Shard> &shards() const { return shards_v_; }
  const std::vector<std::vector<uint8_t>> &leaves() const { return leaf_; }
  const BattleData &battle(size_t i) const { return battles_[i]; }
  int threads() const { return threads_; }
  bool state() const { return state_; }

  void release() {
    samples_.clear();
    first_chunk_.clear();
    kinds_.clear();
    binds_.clear();
  }

private:
  Pool pool_;
  size_t keep_, shards_;
  int threads_;
  bool state_;
  std::vector<Root> roots_;
  std::vector<World> worlds_;
  std::vector<Rollout> rollouts_;
  std::vector<Sample> samples_;
  std::vector<std::vector<Token>> first_chunk_;
  std::vector<std::array<pkmn_choice_kind, 2>> kinds_;
  std::vector<Binds> binds_;
  std::vector<Bookkeeping> nows_;
  std::vector<JointRoot> joints_;
  std::vector<JointType> types_;
  std::unique_ptr<BattleData[]> battles_;
  size_t battles_size_ = 0;
  std::vector<Shard> shards_v_;
  std::vector<std::vector<uint8_t>> leaf_;

  const Bookkeeping &now_of(const Rollout &r) const { return nows_[r.root]; }

  uint8_t us_of(const Rollout &r) const {
    return r.joint ? joints_[r.root].player : roots_[r.root].player;
  }

  void start_joint(size_t i, uint64_t seed) {
    Rollout &r = rollouts_[i];
    const JointRoot &J = joints_[r.root];
    const JointType &A = types_[J.first + r.a];
    const JointType &B = types_[J.first + J.a + r.b];
    const uint8_t p = J.player, foe = 1 - p;
    BattleData &d = battles_[i];
    d.track = state_;
    PKMN::Battle w = B.world;
    w.sides[p] = A.ours;
    w.rng = B.world.rng + (seed * 0x100000001B3ull + i) * 0x9E3779B97F4A7C15ull;
    pkmn_gen1_battle b = std::bit_cast<pkmn_gen1_battle>(w);
    auto durations = std::bit_cast<pkmn_gen1_chance_durations>(B.durations);
    MCTS::randomize_hidden_variables(b, durations);
    std::array<pkmn_choice_kind, 2> kinds;
    kinds[p] = J.kind;
    kinds[foe] = B.kind;
    d.resume(b, durations, kinds, J.binds, &A.bk);
    d.chunk[p] = A.first;
    d.chunk[foe] = B.first;
    const auto same = [&](const JointType &t, uint8_t q) {
      if (!d.needs_choice(q))
        return t.kind == PKMN_CHOICE_PASS;
      return d.n_option[q] == t.n &&
             std::equal(t.options.begin(), t.options.begin() + t.n,
                        d.option[q].begin());
    };
    r.differs = !same(A, p) || !same(B, foe);
    assert(d.needs_choice(p));
    answer(r, d, p,
           d.option[p][std::min<uint8_t>(r.action, d.n_option[p] - 1)]);
    if (!r.done && d.needs_choice(foe))
      answer(
          r, d, foe,
          d.option[foe][std::min<uint8_t>(r.foe_action, d.n_option[foe] - 1)]);
  }

  void prefill(const History &s, size_t m, World &x,
               std::vector<Token> &first) const {
    struct Merged {
      uint32_t begin, end;
      size_t request;
    };
    std::vector<Merged> merged;
    uint32_t begin = 0;
    for (size_t i = 0; i < m; i++) {
      std::array<pkmn_choice, MAX_CHOICES> o;
      if (showdown_choices(s.requests[i], o.data()) < 2)
        continue;
      merged.push_back({begin, s.ends[i], i});
      begin = s.ends[i];
    }
    first.assign(s.tokens.begin() + begin, s.tokens.end());
    const size_t from = merged.size() > keep_ ? merged.size() - keep_ : 0;
    x.t0 = uint32_t(from);
    for (size_t i = from; i < merged.size(); i++) {
      x.tokens.insert(x.tokens.end(), s.tokens.begin() + merged[i].begin,
                      s.tokens.begin() + merged[i].end);
      x.ends.push_back(uint32_t(x.tokens.size()));
      const size_t at = x.requests.size();
      x.requests.resize(at + REQUEST_FIELDS);
      encode(s.requests[merged[i].request], &x.requests[at]);
    }
  }

  void answer(Rollout &r, BattleData &d, uint8_t p, pkmn_choice c) {
    if (d.choose(p, c) == BattleData::Ended) {
      const uint8_t us = us_of(r);
      const pkmn_result_kind t = pkmn_result_type(d.result);
      r.value = t == PKMN_RESULT_WIN    ? (us == 0 ? 1.f : -1.f)
                : t == PKMN_RESULT_LOSE ? (us == 0 ? -1.f : 1.f)
                                        : 0.f;
      r.done = true;
    }
  }

  void gather(size_t s) {
    Shard &sh = shards_v_[s];
    std::vector<uint8_t> &leaf = leaf_[s];
    sh.decisions.clear();
    sh.tokens.clear();
    sh.lengths.clear();
    sh.requests.clear();
    sh.states.clear();
    leaf.clear();
    for (size_t i = sh.begin; i < sh.end; i++) {
      Rollout &r = rollouts_[i];
      BattleData &d = battles_[i];
      const uint8_t us = us_of(r);
      for (bool again = true; again && !r.done;) {
        again = false;
        for (uint8_t p = 0; p < 2; p++) {
          if (d.asked[p] || !d.needs_choice(p))
            continue;
          const bool is_leaf = p == us && d.turn() >= r.until;
          Decision x{uint32_t(i), 0, p, d.n_option[p], {}};
          std::copy_n(d.option[p].begin(), x.n, x.options.begin());
          assert(x.n >= 1);
          if (x.n == 1 && !is_leaf) {
            answer(r, d, p, x.options[0]);
            again = true;
            break;
          }
          sh.tokens.insert(sh.tokens.end(), d.chunk[p].begin(),
                           d.chunk[p].end());
          sh.lengths.push_back(uint32_t(d.chunk[p].size()));
          d.chunk[p].clear();
          const size_t at = sh.requests.size();
          sh.requests.resize(at + REQUEST_FIELDS);
          encode(d.request[p], &sh.requests[at]);
          if (state_) {
            const size_t st = sh.states.size();
            sh.states.resize(st + STATE_FIELDS);
            encode_state(d.bk, p, &sh.states[st]);
          }
          d.asked[p] = true;
          sh.decisions.push_back(x);
          leaf.push_back(is_leaf);
          if (is_leaf)
            break;
        }
      }
    }
  }
};

} // namespace Search::MMD
