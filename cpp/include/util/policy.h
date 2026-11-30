#pragma once

#include <libpkmn/pkmn.h>
#include <search/mcts.h>
#include <util/strings.h>

namespace RuntimePolicy {

struct Options {
  std::string mode = "e";
  double temp = 1;
  double min = 0;
};

enum class Mode : char {
  prior = 'p',
  posterior = 'o',
  empirical = 'e',
  nash = 'n',
  uniform = 'u',
  argmax = 'x',
};

inline std::array<double, 9> get_policy(const auto &side, const auto &options) {
  const auto &prior = side.prior;
  const auto &empirical = side.empirical;
  const auto &nash = side.nash;

  std::array<double, 9> policy{};

  const auto mode_split = Parse::split(options.mode, '-');

  for (std::string_view word : mode_split) {
    const double w =
        (word.size() > 1) ? std::stod(std::string(word.substr(1))) : 1.0;

    switch (static_cast<Mode>(word[0])) {
    case Mode::prior: {
      std::transform(prior.begin(), prior.end(), policy.begin(), policy.begin(),
                     [w](double q, double p) { return p + w * q; });
      break;
    }
    case Mode::empirical: {
      std::transform(empirical.begin(), empirical.end(), policy.begin(),
                     policy.begin(),
                     [w](double e, double p) { return p + w * e; });
      break;
    }
    case Mode::nash: {
      std::transform(nash.begin(), nash.end(), policy.begin(), policy.begin(),
                     [w](double n, double p) { return p + w * n; });
      break;
    }
    case Mode::argmax: {
      const auto it = std::max_element(empirical.begin(), empirical.end());
      const size_t idx = std::distance(empirical.begin(), it);
      policy[idx] += w;
      break;
    }
    case Mode::uniform: {
      std::transform(policy.begin(), policy.begin() + side.k, policy.begin(),
                     [w, &side](double p) { return p + w / side.k; });
      break;
    }
    default: {
      throw std::runtime_error{"RuntimePolicy: invalid mode char: " +
                               std::string{word[0]}};
    }
    }
  }

  if (options.temp != 1) {
    if (options.temp <= 0) {
      throw std::runtime_error{"RuntimePolicy: temp must be > 0"};
    }
    double sum = 0;
    for (uint8_t i = 0; i < side.k; ++i) {
      policy[i] = std::pow(policy[i], options.temp);
      sum += policy[i];
    }
    if (sum > 0) {
      for (uint8_t i = 0; i < side.k; ++i) {
        policy[i] /= sum;
      }
    }
  }

  double sum = 0;
  for (uint8_t i = 0; i < side.k; ++i) {
    if (policy[i] < options.min) {
      policy[i] = 0;
    }
    sum += policy[i];
  }
  if (sum == 0) {
    MCTS::print_side(side);
    throw std::runtime_error{"RuntimePolicy: zero policy, mode: " +
                             options.mode};
  }
  for (uint8_t i = 0; i < side.k; ++i) {
    policy[i] /= sum;
  }

  return policy;
}

inline int process_and_sample(auto &device, const auto &side,
                              const auto &policy_options) {
  const auto p = get_policy(side, policy_options);
  const auto index = device.sample_pdf(p);
  assert(p[index] > 0);
  return index;
}

inline double get_value(const auto &output, const auto &options) {

  const auto get = [](auto x) {
    return x;
    // if constexpr (player == Player::P1) {
    //   return x;
    // } else {
    //   return 1 - x;
    // }
  };

  double value = 0;

  const auto mode_split = Parse::split(options.mode, '-');

  for (std::string_view word : mode_split) {
    const double w =
        (word.size() > 1) ? std::stod(std::string(word.substr(1))) : 1.0;

    switch (static_cast<Mode>(word[0])) {
    case Mode::prior: {
      value += w * get(output.initial_value);
      break;
    }
    case Mode::empirical: {
      value += w * get(output.empirical_value);
      break;
    }
    case Mode::nash: {
      value += w * get(output.nash_value);
      break;
    }
    case Mode::argmax: {
      std::array<std::pair<double, size_t>, 9> data{};
      for (auto i = 0; i < 9; ++i) {
        for (auto j = 0; j < 9; ++j) {
          data[i].first += output.value_matrix[i][j];
          data[i].second += output.visit_matrix[i][j];
        }
      }
      size_t max_visits = 0;
      auto argmax = 0;
      for (auto i = 0; i < 9; ++i) {
        if (data[i].second > max_visits) {
          max_visits = data[i].second;
          argmax = i;
        }
      }
      if (max_visits == 0) {
        throw std::runtime_error{"RuntimePolicy::get_score : empty visit "
                                 "matrix (Probably null MCTS::output.)"};
      }
      value += w * get(data[argmax].first / data[argmax].second);
      break;
    }
    default: {
      throw std::runtime_error{"RuntimePolicy: invalid mode char: " +
                               std::string{word[0]}};
    }
    }
  }

  return value;
}

inline double inverse_sigmoid(const double x) {
  return std::log(x) - std::log(1.0 - x);
}

struct JointValueHistory {

  std::vector<std::pair<double, double>> data;

  void update(const MCTS::Output &p1_output, const Options &p1_options,
              const MCTS::Output &p2_output, const Options &p2_options) {

    if (p1_output.iterations == 0 || p2_output.iterations == 0) {
      return;
    }
    data.emplace_back(get_value(p1_output, p1_options),
                      get_value(p2_output, p2_options));
  }

  PKMN::Result check_for_consensus(size_t n, double ff) const {
    if (n == 0 || ff == 0.0) {
      return PKMN::Result::None;
    }
    if (data.size() < n) {
      return PKMN::Result::None;
    }
    const bool consensus =
        std::all_of(data.end() - n, data.end(), [ff](const auto &x) {
          const double a = inverse_sigmoid(x.first);
          const double b = inverse_sigmoid(x.second);
          return (a >= ff && b >= ff) || (a <= -ff && b <= -ff);
        });
    if (consensus) {
      if (data.back().first > .5) {
        return PKMN::Result::Win;
      } else {
        return PKMN::Result::Lose;
      }
    }
    return PKMN::Result::None;
  }
};

} // namespace RuntimePolicy