// Stateless test-time MMD rollout engine for rby5 (docs/rby5-spec.md):
//
// - Zero history replay / zero KV-cache prefill: builds determinized worlds
//   directly from shared PublicBookkeeping + viewer-private (RequestData,
//   pub_slots) via Determinize::Sampler::world().
// - Uses lean Rby5Battle (no View[2], no log tokens, no history vectors).
// - Native fixed 9-slot action space (0..3 = move 1..4, 4..8 = switch 2..6).
// - Advances forced single-choice steps (`n_actions <= 1`, e.g. Hyper Beam
//   recharge, Thrash/Rage lock, single forced switch) past leaf depth so leaf
//   `value_only=True` evaluation is strictly in-distribution (`n_actions >=
//   2`).
// - Supports both Vanilla MMD (`add`) and Joint Bayesian MMD (`add_joint` +
//   `schedule`).

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <memory>
#include <random>
#include <span>
#include <vector>

#include <determinize/sampler.h>
#include <encode/tokens/rby5.h>
#include <search/mcts/durations.h>
#include <train/selfplay/rby5-env.h>

namespace Search::MMD {

namespace R5 = Encode::Rby5;

inline pkmn_choice_kind rby5_choice_kind(const Showdown::RequestData &r) {
  return r.kind == Showdown::RequestData::Move_    ? PKMN_CHOICE_MOVE
         : r.kind == Showdown::RequestData::Switch ? PKMN_CHOICE_SWITCH
                                                   : PKMN_CHOICE_PASS;
}

inline std::array<uint8_t, 6>
pub_slots_from_side(const Showdown::Bookkeeping &pub_bk,
                    const PKMN::Side &world_side, uint8_t side_idx,
                    uint8_t req_size) {
  std::array<uint8_t, 6> ps{};
  const PKMN::Side &bk_side = pub_bk.battle.sides[side_idx];
  for (uint8_t i = 0; i < req_size && i < 6; i++) {
    const uint8_t slot = world_side.order[i];
    if (slot >= 1 && slot <= 6 &&
        bk_side.pokemon[slot - 1].species != PKMN::Data::Species::None) {
      ps[i] = slot;
    }
  }
  return ps;
}

inline std::array<bool, R5::ACTIONS>
legal_mask_of(const Showdown::RequestData &r, uint8_t &out_count) {
  std::array<bool, R5::ACTIONS> mask{};
  uint8_t cnt = 0;
  if (r.kind == Showdown::RequestData::Move_) {
    if (r.active.locked) {
      mask[0] = true;
      cnt++;
    } else {
      for (uint8_t i = 0; i < 4; i++) {
        if (r.active.moves[i].id != PKMN::Data::Move::None &&
            !r.active.moves[i].disabled) {
          mask[i] = true;
          cnt++;
        }
      }
    }
  }
  if (r.kind != Showdown::RequestData::Wait &&
      !(r.kind == Showdown::RequestData::Move_ && r.active.trapped)) {
    for (uint8_t s = 1; s < r.size && s < 6; s++) {
      if (r.side[s].hp > 0) {
        mask[3 + s] = true;
        cnt++;
      }
    }
  }
  out_count = cnt;
  return mask;
}

struct Rby5Root {
  uint8_t player;
  uint8_t n_actions;
  std::array<bool, R5::ACTIONS> legal{};
  uint32_t first_world, worlds;
  uint32_t first_rollout, rollouts;
};

struct Rby5World {
  uint32_t root;
  Determinize::Guess::Source source;
  pkmn_gen1_battle battle;
  PKMN::Durations durations;
  std::array<pkmn_choice_kind, 2> kinds;
  Showdown::Binds binds;
};

struct Rby5Rollout {
  uint32_t root, world;
  uint8_t action; // fixed 0..8
  uint16_t until; // target leaf turn
  uint16_t max_turn;
  bool done = false;
  bool differs = false;
  float value = 0.f;
  // Joint Bayesian MMD cell metadata.
  bool joint = false;
  uint8_t a = 0, b = 0, foe_action = 0;
};

struct Rby5JointType {
  uint32_t root;
  uint8_t side;   // 0 ours, 1 foe
  uint8_t viewer; // absolute player id (0 P1, 1 P2)
  bool real = false;
  bool waits = false;   // foe PKMN_CHOICE_PASS on our single forceSwitch
  bool decides = false; // n_actions >= 2
  uint8_t n_actions = 0;
  Determinize::Guess guess;
  std::array<bool, R5::ACTIONS> legal{};
  std::array<uint8_t, R5::U8_FIELDS> u8{};
  std::array<int16_t, R5::I16_FIELDS> i16{};
  PKMN::Side ours{};
  PKMN::Battle world{};
  PKMN::Durations durations{};
  pkmn_choice_kind kind = PKMN_CHOICE_PASS;
};

struct Rby5JointRoot {
  uint8_t player;
  uint8_t a, b;
  uint32_t first; // types [first, first + a) ours, next b foe
  pkmn_choice_kind kind;
  Showdown::Binds binds;
  Showdown::Bookkeeping bk;
  uint16_t turn, depth;
};

struct Rby5RolloutDecision {
  uint32_t rollout;
  uint32_t root;
  uint8_t player;
  uint8_t leaf; // 1 => evaluate value_only=True; 0 => sample action 0..8
};

struct Rby5RolloutShard {
  size_t begin = 0, end = 0;
  std::vector<Rby5RolloutDecision> decisions;
  std::vector<uint8_t> u8;    // D * R5::U8_FIELDS
  std::vector<int16_t> i16;   // D * R5::I16_FIELDS
  std::vector<uint8_t> legal; // D * R5::ACTIONS (0/1)
};

class Rby5Rollouts {
public:
  static constexpr uint16_t MAX_EXTRA_TURNS = 64;

  Rby5Rollouts(std::vector<Showdown::Team> pool, size_t shards = 64,
               int threads = 8)
      : pool_(std::move(pool)), shards_(shards), threads_(threads) {}

  Determinize::Pool &pool() { return pool_; }

  void clear() {
    roots_.clear();
    worlds_.clear();
    rollouts_.clear();
    nows_.clear();
    joints_.clear();
    types_.clear();
    shards_v_.clear();
  }

  void clear_rollouts() { rollouts_.clear(); }

  // Adds a vanilla MMD search root: `worlds` determinized worlds, `reps`
  // rollouts per legal fixed action slot in `0..8`.
  size_t add(uint8_t p, const Showdown::Bookkeeping &now,
             std::span<const uint8_t, 6> our_pub_slots,
             const Showdown::RequestData &request, const Showdown::Binds &binds,
             uint32_t worlds, uint32_t reps, uint16_t depth, uint64_t seed,
             const Determinize::Guess *fixed = nullptr) {
    uint8_t n_act = 0;
    const auto legal = legal_mask_of(request, n_act);
    assert(n_act >= 1);
    Rby5Root r{p,
               n_act,
               legal,
               uint32_t(worlds_.size()),
               worlds,
               uint32_t(rollouts_.size()),
               worlds * reps * uint32_t(n_act)};
    const size_t root = roots_.size();
    roots_.push_back(r);
    nows_.push_back(now);

    std::mt19937_64 rng(seed);
    const uint8_t foe = uint8_t(1 - p);
    Determinize::Sampler sampler(pool_, now, foe);
    std::vector<Determinize::Guess> guesses(worlds);
    std::vector<uint64_t> seeds(worlds);
    for (uint32_t w = 0; w < worlds; w++) {
      guesses[w] = fixed ? *fixed : sampler.guess(rng);
      seeds[w] = rng();
    }

    const pkmn_choice_kind ours_kind = rby5_choice_kind(request);
    const uint16_t turn = now.battle.turn;
    const uint16_t until = uint16_t(turn + depth);
    const uint16_t max_turn = uint16_t(until + MAX_EXTRA_TURNS);

    std::vector<Determinize::World> built(worlds);
#pragma omp parallel for schedule(dynamic) num_threads(threads_)
    for (uint32_t w = 0; w < worlds; w++) {
      built[w] =
          sampler.world(guesses[w], request, our_pub_slots, seeds[w], false);
    }

    for (uint32_t w = 0; w < worlds; w++) {
      const PKMN::Battle &b = PKMN::view(built[w].battle);
      const pkmn_choice_kind foe_kind =
          b.sides[foe].stored().hp == 0 ? PKMN_CHOICE_SWITCH
          : b.sides[p].stored().hp == 0 ? PKMN_CHOICE_PASS
                                        : PKMN_CHOICE_MOVE;
      const uint32_t wid = uint32_t(worlds_.size());
      worlds_.push_back(
          {uint32_t(root),
           built[w].guess.source,
           built[w].battle,
           built[w].durations,
           {p == 0 ? ours_kind : foe_kind, p == 0 ? foe_kind : ours_kind},
           binds});
      for (uint8_t a = 0; a < R5::ACTIONS; a++) {
        if (!legal[a])
          continue;
        for (uint32_t k = 0; k < reps; k++) {
          rollouts_.push_back({uint32_t(root), wid, a, until, max_turn});
        }
      }
    }
    return root;
  }

  // Adds a Joint Bayesian MMD search root: `a` of our types (A0 our real
  // private team, A1..A_{a-1} guessed from `now.battle.sides[p]`) and `b` of
  // the foe's types. Encodes each type's stateless root observation directly.
  size_t add_joint(uint8_t p, const Showdown::Bookkeeping &now,
                   std::span<const uint8_t, 6> our_pub_slots,
                   const Showdown::RequestData &request,
                   const Showdown::Binds &binds, uint8_t a, uint8_t b,
                   uint16_t depth, uint64_t seed,
                   const Determinize::Guess *fixed = nullptr) {
    assert(a >= 1 && b >= 1);
    const uint8_t foe = uint8_t(1 - p);
    const size_t root = joints_.size();
    joints_.push_back({p, a, b, uint32_t(types_.size()),
                       rby5_choice_kind(request), binds, now, now.battle.turn,
                       depth});

    std::mt19937_64 rng(seed);
    Determinize::Sampler foes(pool_, now, foe);
    std::vector<Determinize::Guess> gb(b);
    std::vector<uint64_t> seeds(b);
    for (uint8_t k = 0; k < b; k++) {
      gb[k] = fixed ? *fixed : foes.guess(rng);
      seeds[k] = rng();
    }
    std::vector<Determinize::World> worlds_b(b);
#pragma omp parallel for schedule(dynamic) num_threads(threads_)
    for (uint8_t k = 0; k < b; k++) {
      worlds_b[k] = foes.world(gb[k], request, our_pub_slots, seeds[k], false);
    }

    Determinize::Sampler ours(pool_, now, p);
    std::vector<Determinize::Guess> ga(a);
    for (uint8_t k = 1; k < a; k++)
      ga[k] = ours.guess(rng);

    const PKMN::Battle &w0 = PKMN::view(worlds_b[0].battle);
    const PKMN::Side &real_ours = w0.sides[p];

    for (uint8_t k = 0; k < a; k++) {
      Rby5JointType &t = types_.emplace_back();
      t.root = uint32_t(root);
      t.side = 0;
      t.viewer = p;
      t.real = k == 0;
      t.guess = ga[k];
      t.ours = k == 0 ? real_ours : ours.own_side(ga[k], &real_ours);
      t.kind = joints_[root].kind;
      Showdown::RequestData req_k{};
      std::array<uint8_t, 6> ps{};
      if (k == 0) {
        req_k = request;
        std::copy(our_pub_slots.begin(), our_pub_slots.end(), ps.begin());
      } else {
        PKMN::Battle w = w0;
        w.sides[p] = t.ours;
        req_k = Showdown::request_data(w, p, t.kind, binds.of(w, p));
        ps = pub_slots_from_side(now, t.ours, p, req_k.size);
      }
      bool legal_tmp[R5::ACTIONS]{};
      R5::encode(now, req_k, ps, p, t.u8.data(), t.i16.data(), legal_tmp);
      uint8_t cnt = 0;
      for (size_t act = 0; act < R5::ACTIONS; act++) {
        t.legal[act] = legal_tmp[act];
        cnt += legal_tmp[act];
      }
      t.n_actions = cnt;
      t.waits = cnt == 0;
      t.decides = cnt >= 2;
    }

    for (uint8_t k = 0; k < b; k++) {
      Rby5JointType &t = types_.emplace_back();
      t.root = uint32_t(root);
      t.side = 1;
      t.viewer = foe;
      t.guess = worlds_b[k].guess;
      t.world = PKMN::view(worlds_b[k].battle);
      t.durations = worlds_b[k].durations;
      t.kind = t.world.sides[foe].stored().hp == 0 ? PKMN_CHOICE_SWITCH
               : t.world.sides[p].stored().hp == 0 ? PKMN_CHOICE_PASS
                                                   : PKMN_CHOICE_MOVE;
      if (t.kind != PKMN_CHOICE_PASS) {
        const Showdown::RequestData req_k = Showdown::request_data(
            t.world, foe, t.kind, binds.of(t.world, foe));
        const auto ps =
            pub_slots_from_side(now, t.world.sides[foe], foe, req_k.size);
        bool legal_tmp[R5::ACTIONS]{};
        R5::encode(now, req_k, ps, foe, t.u8.data(), t.i16.data(), legal_tmp);
        uint8_t cnt = 0;
        for (size_t act = 0; act < R5::ACTIONS; act++) {
          t.legal[act] = legal_tmp[act];
          cnt += legal_tmp[act];
        }
        t.n_actions = cnt;
        t.waits = cnt == 0;
        t.decides = cnt >= 2;
      } else {
        t.waits = true;
        t.n_actions = 0;
        t.decides = false;
      }
    }
    return root;
  }

  void schedule(size_t root, uint8_t a, uint8_t b, uint8_t action_i,
                uint8_t foe_action_j, uint32_t count) {
    const Rby5JointRoot &J = joints_[root];
    const Rby5JointType &A = types_[J.first + a];
    const Rby5JointType &B = types_[J.first + J.a + b];
    assert(a < J.a && b < J.b);
    assert(action_i < R5::ACTIONS && A.legal[action_i]);
    assert((B.waits && foe_action_j == 0) ||
           (foe_action_j < R5::ACTIONS && B.legal[foe_action_j]));
    const uint16_t until = uint16_t(J.turn + J.depth);
    Rby5Rollout r{uint32_t(root), 0, action_i, until,
                  uint16_t(until + MAX_EXTRA_TURNS)};
    r.joint = true;
    r.a = a;
    r.b = b;
    r.foe_action = foe_action_j;
    rollouts_.insert(rollouts_.end(), count, r);
  }

  void start(uint64_t seed) {
    if (battles_size_ < rollouts_.size()) {
      battles_ =
          std::make_unique<Train::SelfPlay::Rby5Battle[]>(rollouts_.size());
      battles_size_ = rollouts_.size();
    }
    const size_t n = std::max<size_t>(1, std::min(shards_, rollouts_.size()));
    shards_v_.assign(n, Rby5RolloutShard{});
    for (size_t s = 0; s < n; s++) {
      shards_v_[s].begin = rollouts_.size() * s / n;
      shards_v_[s].end = rollouts_.size() * (s + 1) / n;
    }
#pragma omp parallel for schedule(dynamic) num_threads(threads_)
    for (size_t s = 0; s < n; s++) {
      const Rby5RolloutShard &sh = shards_v_[s];
      for (size_t i = sh.begin; i < sh.end; i++) {
        Rby5Rollout &r = rollouts_[i];
        if (r.joint) {
          start_joint(i, seed);
          continue;
        }
        const Rby5Root &root = roots_[r.root];
        const Rby5World &w = worlds_[r.world];
        auto &d = battles_[i];
        pkmn_gen1_battle b = w.battle;
        PKMN::view(b).rng =
            PKMN::view(w.battle).rng +
            (seed * 0x100000001B3ull + i) * 0x9E3779B97F4A7C15ull;
        auto durations = std::bit_cast<pkmn_gen1_chance_durations>(w.durations);
        MCTS::randomize_hidden_variables(b, durations);
        d.resume(b, durations, w.kinds, w.binds, nows_[r.root]);
        const uint8_t p = root.player;
        r.differs = d.legal_mask[p] != root.legal;
        assert(d.needs_choice(p));
        const uint8_t act =
            (r.action < R5::ACTIONS && d.legal_mask[p][r.action])
                ? r.action
                : d.single_action(p);
        answer(r, d, p, act);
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
      Rby5RolloutShard &sh = shards_v_[s];
      for (size_t k = 0; k < sh.decisions.size(); k++) {
        const Rby5RolloutDecision &x = sh.decisions[k];
        Rby5Rollout &r = rollouts_[x.rollout];
        auto &d = battles_[x.rollout];
        d.asked[x.player] = false;
        if (x.leaf) {
          r.value = values[at[s] + k];
          r.done = true;
          continue;
        }
        const uint8_t act = picks[at[s] + k];
        assert(act < R5::ACTIONS && d.legal_mask[x.player][act]);
        answer(r, d, x.player, act);
      }
      gather(s);
    }
  }

  bool done() const {
    for (const Rby5RolloutShard &sh : shards_v_) {
      if (!sh.decisions.empty())
        return false;
    }
    return true;
  }

  // Mean rollout value per fixed action slot 0..8 (`0.0` on illegal slots).
  std::array<double, R5::ACTIONS> q(size_t root) const {
    const Rby5Root &r = roots_[root];
    std::array<double, R5::ACTIONS> sum{};
    std::array<uint32_t, R5::ACTIONS> count{};
    for (uint32_t i = r.first_rollout; i < r.first_rollout + r.rollouts; i++) {
      const Rby5Rollout &x = rollouts_[i];
      assert(x.done);
      sum[x.action] += x.value;
      count[x.action]++;
    }
    for (uint8_t a = 0; a < R5::ACTIONS; a++) {
      if (count[a] > 0)
        sum[a] /= double(count[a]);
    }
    return sum;
  }

  const std::vector<Rby5Root> &roots() const { return roots_; }
  const std::vector<Rby5World> &worlds() const { return worlds_; }
  const std::vector<Rby5Rollout> &rollouts() const { return rollouts_; }
  const std::vector<Rby5JointRoot> &joints() const { return joints_; }
  const std::vector<Rby5JointType> &types() const { return types_; }
  const std::vector<Rby5RolloutShard> &shards() const { return shards_v_; }
  const Train::SelfPlay::Rby5Battle &battle(size_t i) const {
    return battles_[i];
  }
  int threads() const { return threads_; }

private:
  Determinize::Pool pool_;
  size_t shards_;
  int threads_;
  std::vector<Rby5Root> roots_;
  std::vector<Rby5World> worlds_;
  std::vector<Rby5Rollout> rollouts_;
  std::vector<Showdown::Bookkeeping> nows_;
  std::vector<Rby5JointRoot> joints_;
  std::vector<Rby5JointType> types_;
  std::unique_ptr<Train::SelfPlay::Rby5Battle[]> battles_;
  size_t battles_size_ = 0;
  std::vector<Rby5RolloutShard> shards_v_;

  uint8_t us_of(const Rby5Rollout &r) const {
    return r.joint ? joints_[r.root].player : roots_[r.root].player;
  }

  void start_joint(size_t i, uint64_t seed) {
    Rby5Rollout &r = rollouts_[i];
    const Rby5JointRoot &J = joints_[r.root];
    const Rby5JointType &A = types_[J.first + r.a];
    const Rby5JointType &B = types_[J.first + J.a + r.b];
    const uint8_t p = J.player, foe = uint8_t(1 - p);
    auto &d = battles_[i];
    PKMN::Battle w = B.world;
    w.sides[p] = A.ours;
    w.rng = B.world.rng + (seed * 0x100000001B3ull + i) * 0x9E3779B97F4A7C15ull;
    pkmn_gen1_battle b = std::bit_cast<pkmn_gen1_battle>(w);
    auto durations = std::bit_cast<pkmn_gen1_chance_durations>(B.durations);
    MCTS::randomize_hidden_variables(b, durations);
    std::array<pkmn_choice_kind, 2> kinds;
    kinds[p] = J.kind;
    kinds[foe] = B.kind;
    d.resume(b, durations, kinds, J.binds, J.bk);

    const bool same_a = d.needs_choice(p) && d.legal_mask[p] == A.legal;
    const bool same_b =
        B.waits ? !d.needs_choice(foe)
                : (d.needs_choice(foe) && d.legal_mask[foe] == B.legal);
    r.differs = !same_a || !same_b;
    assert(d.needs_choice(p));
    const uint8_t act_a = (r.action < R5::ACTIONS && d.legal_mask[p][r.action])
                              ? r.action
                              : d.single_action(p);
    answer(r, d, p, act_a);
    if (!r.done && d.needs_choice(foe)) {
      const uint8_t act_b =
          (r.foe_action < R5::ACTIONS && d.legal_mask[foe][r.foe_action])
              ? r.foe_action
              : d.single_action(foe);
      answer(r, d, foe, act_b);
    }
  }

  void answer(Rby5Rollout &r, Train::SelfPlay::Rby5Battle &d, uint8_t p,
              uint8_t action) {
    const auto res = d.choose_action(p, action);
    if (res == Train::SelfPlay::Rby5Battle::Ended) {
      const uint8_t us = us_of(r);
      const pkmn_result_kind t = pkmn_result_type(d.result);
      r.value = t == PKMN_RESULT_WIN    ? (us == 0 ? 1.f : -1.f)
                : t == PKMN_RESULT_LOSE ? (us == 0 ? -1.f : 1.f)
                                        : 0.f;
      r.done = true;
    } else if (res == Train::SelfPlay::Rby5Battle::Advanced &&
               d.turn() >= r.max_turn) {
      r.value = 0.f;
      r.done = true;
    }
  }

  void gather(size_t s) {
    Rby5RolloutShard &sh = shards_v_[s];
    sh.decisions.clear();
    sh.u8.clear();
    sh.i16.clear();
    sh.legal.clear();
    for (size_t i = sh.begin; i < sh.end; i++) {
      Rby5Rollout &r = rollouts_[i];
      auto &d = battles_[i];
      const uint8_t us = us_of(r);
      for (bool again = true; again && !r.done;) {
        again = false;
        // Visit `us` first so a leaf on `us` never wastes a foe decision.
        for (uint8_t idx = 0; idx < 2; idx++) {
          const uint8_t p = idx == 0 ? us : uint8_t(1 - us);
          if (d.asked[p] || !d.needs_choice(p))
            continue;
          // Always advance forced `n <= 1` steps even past `r.until` so leaf
          // evaluation (`value_only=True`) only sees in-distribution `n >= 2`
          // states.
          if (d.n_actions[p] <= 1) {
            answer(r, d, p, d.single_action(p));
            again = true;
            break;
          }
          const bool is_leaf = p == us && d.turn() >= r.until;
          const size_t u0 = sh.u8.size();
          const size_t i0 = sh.i16.size();
          const size_t l0 = sh.legal.size();
          sh.u8.resize(u0 + R5::U8_FIELDS);
          sh.i16.resize(i0 + R5::I16_FIELDS);
          sh.legal.resize(l0 + R5::ACTIONS);
          bool legal_tmp[R5::ACTIONS]{};
          const auto ps = d.pub_slots(p);
          R5::encode(d.bk, d.request[p], ps, p, sh.u8.data() + u0,
                     sh.i16.data() + i0, legal_tmp);
          for (size_t a = 0; a < R5::ACTIONS; a++)
            sh.legal[l0 + a] = uint8_t(legal_tmp[a]);
          d.asked[p] = true;
          sh.decisions.push_back({uint32_t(i), r.root, p, uint8_t(is_leaf)});
          if (is_leaf)
            break;
        }
      }
    }
  }
};

} // namespace Search::MMD
