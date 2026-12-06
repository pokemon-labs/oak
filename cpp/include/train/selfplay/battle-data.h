// One battle for neural self-play training/rollouts: extends Showdown::SelfPlay
// with per-player tokenized log chunks (encode/tokens/tokens.h), optional raw
// log tracing, and optional Oak CompressedFrames recording for distillation.

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include <encode/tokens/tokens.h>
#include <showdown/self-play.h>
#include <train/battle/compressed-frames.h>

namespace Train::SelfPlay {

struct BattleData : public Showdown::SelfPlay {
  // The server's: a request handed out and not yet answered.
  bool asked[2]{false, false};
  std::vector<Encode::Tokens::Token> chunk[2];

  // With `trace`, the game's omniscient log bytes, update after update
  // (trace_ends[i] is update i's end), for printing one game.
  bool trace = false;
  std::vector<uint8_t> trace_log;
  std::vector<size_t> trace_ends;

  // With `oak` (off by default), records the game as Oak's CompressedFrames
  // (.battle.data) for teacher -> Oak battle-net distillation.
  struct OakTarget {
    bool set = false;
    std::array<float, Showdown::MAX_CHOICES> p{};
    float v = 0.5f;
  };
  bool oak = false;
  OakTarget oak_target[2];
  Train::Battle::CompressedFrames oak_frames;

  BattleData() = default;
  BattleData(const BattleData &) = delete;
  BattleData &operator=(const BattleData &) = delete;

  void reset(const pkmn_gen1_battle &b) {
    for (auto &c : chunk)
      c.clear();
    trace_log.clear();
    trace_ends.clear();
    asked[0] = asked[1] = false;
    Showdown::SelfPlay::reset_with(b, Hook{*this});
    if (oak) {
      oak_frames.battle = battle;
      oak_frames.updates.clear();
      oak_target[0] = oak_target[1] = OakTarget{};
    }
  }

  void resume(const pkmn_gen1_battle &b,
              const pkmn_gen1_chance_durations &durations,
              const std::array<pkmn_choice_kind, 2> &kinds,
              const Showdown::Binds &bd, const Showdown::Bookkeeping *pub_bk) {
    for (auto &c : chunk)
      c.clear();
    trace_log.clear();
    trace_ends.clear();
    asked[0] = asked[1] = false;
    Showdown::SelfPlay::resume(b, durations, kinds, bd, pub_bk);
  }

  Chosen choose(uint8_t p, pkmn_choice c) {
    return Showdown::SelfPlay::choose_with(p, c, Hook{*this});
  }

private:
  struct Hook {
    BattleData &self;
    void before_advance() const {
      if (self.oak)
        self.record_oak();
    }
    void on_raw(std::span<const uint8_t> raw) const {
      if (self.trace) {
        self.trace_log.insert(self.trace_log.end(), raw.begin(), raw.end());
        self.trace_ends.push_back(self.trace_log.size());
      }
    }
    void on_view(uint8_t p, std::span<const uint8_t> view_bytes) const {
      Encode::Tokens::tokenize(view_bytes, p, self.chunk[p]);
    }
  };

  void record_oak() {
    using Update = Train::Battle::CompressedFrames::Update;
    using P = decltype(Update::Side::empirical)::value_type;
    Update u{};
    float v[2]{0.5f, 0.5f};
    int set = 0;
    for (uint8_t p = 0; p < 2; p++) {
      Update::Side &s = p ? u.p2 : u.p1;
      s.k = n_legal[p];
      s.choice = pending[p];
      std::array<float, Showdown::MAX_CHOICES> pol{};
      const OakTarget &t = oak_target[p];
      const std::span<const pkmn_choice> legal_p{legal[p].data(), n_legal[p]};
      if (t.set) {
        for (size_t k = 0; k < n_option[p]; k++) {
          const pkmn_choice c = Showdown::engine_choice(option[p][k], legal_p);
          for (size_t j = 0; j < n_legal[p]; j++) {
            if (legal[p][j] == c)
              pol[j] += t.p[k];
          }
        }
        v[set++] = t.v;
      } else {
        for (size_t j = 0; j < n_legal[p]; j++)
          pol[j] = legal[p][j] == pending[p] ? 1.0f : 0.0f;
      }
      for (size_t j = 0; j < s.k; j++) {
        const float x = std::clamp(pol[j], 0.0f, 1.0f);
        s.empirical[j] = s.nash[j] =
            Train::Battle::compress_probs<double, P>(x);
      }
    }
    using V = decltype(u.empirical_value);
    const float e = set ? v[0] : 0.5f, m = set == 2 ? 0.5f * (v[0] + v[1]) : e;
    u.iterations = uint32_t(set);
    u.empirical_value =
        Train::Battle::compress_probs<double, V>(std::clamp(e, 0.0f, 1.0f));
    u.nash_value =
        Train::Battle::compress_probs<double, V>(std::clamp(m, 0.0f, 1.0f));
    oak_frames.updates.push_back(u);
    oak_target[0] = oak_target[1] = OakTarget{};
  }
};

} // namespace Train::SelfPlay
