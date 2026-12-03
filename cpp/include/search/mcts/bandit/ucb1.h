

#pragma once

#include <search/mcts/joint.h>
#include <search/mcts/util/int.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>

namespace MCTS {

#pragma pack(push, 1)
struct UCB1 {

  float c;

  struct Outcome {
    float value;
    uint8_t index;
  };

  struct Stats {

    std::array<float, 9> scores;
    std::array<uint24_t, 9> visits;
    uint8_t k;

    void init(const auto k) noexcept {
      this->k = k;
      std::fill(scores.begin(), scores.begin() + k, 0);
      std::fill(visits.begin(), visits.begin() + k, uint24_t{});
    }

    bool is_init() const noexcept { return k; }

    void update(const UCB1 &, const auto &outcome) noexcept {
      scores[outcome.index] += outcome.value;
      ++visits[outcome.index];
    }

    void select(auto &device, const UCB1 &params,
                auto &outcome) const noexcept {
      if (k == 1) {
        outcome.index = 0;
      } else {
        std::array<float, 9> q{};
        uint64_t N{};
        for (auto i = k - 1; i >= 0; --i) {
          if (visits[i] == 0) {
            outcome.index = i;
            return;
          }
          q[i] = (float)scores[i] / visits[i];
          N += visits[i];
        }
        float lnN = std::log(N);
        float max = -std::numeric_limits<float>::infinity();
        outcome.index = 0;
        for (auto i = 0; i < k; ++i) {
          float e = std::sqrt(params.c * lnN / visits[i]);
          float a = e + q[i];
          if (a > max) {
            max = a;
            outcome.index = i;
          }
        }
      }
    }

    // static_assert(sizeof(JointBandit) == 128);
  };

  using JointStats = Joint<UCB1>;
};
#pragma pack(pop)

} // namespace MCTS
