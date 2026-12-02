#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

template <typename T>
inline void softmax_k(T *output, const float *logits, auto k) {
  constexpr bool is_integral = std::is_integral_v<T>;
  static thread_local float out[9];
  auto *o = [&]() {
    if constexpr (is_integral) {
      return out;
    } else {
      return output;
    }
  }();
  float max_val = logits[0];
  for (auto i = 1; i < k; ++i) {
    max_val = std::max(max_val, logits[i]);
  }
  float sum = 0;
  for (auto i = 0; i < k; ++i) {
    const float y = std::exp(logits[i] - max_val);
    o[i] = y;
    sum += y;
  }
  for (auto i = 0; i < k; ++i) {
    o[i] /= sum;
    if constexpr (is_integral) {
      output[i] = o[i] * std::numeric_limits<T>::max();
    }
  }
}

inline void softmax_9_temp(auto &forecast, const auto &gains, float temp) {
  float max_val = -std::numeric_limits<float>::infinity();
  for (auto i = 0; i < 9; ++i) {
    if (std::isfinite(gains[i])) {
      max_val = std::max(max_val, gains[i] * temp);
    }
  }
  float sum = 0;
  for (auto i = 0; i < 9; ++i) {
    const float y =
        std::isfinite(gains[i]) ? std::exp(gains[i] * temp - max_val) : 0.0f;
    forecast[i] = y;
    sum += y;
  }
  for (auto i = 0; i < 9; ++i) {
    forecast[i] /= sum;
  }
}

inline void softmax_9(auto &forecast, const auto &gains) {
  float max_val = -std::numeric_limits<float>::infinity();
  for (auto i = 0; i < 9; ++i) {
    if (std::isfinite(gains[i])) {
      max_val = std::max(max_val, gains[i]);
    }
  }
  float sum = 0;
  for (auto i = 0; i < 9; ++i) {
    const float y =
        std::isfinite(gains[i]) ? std::exp(gains[i] - max_val) : 0.0f;
    forecast[i] = y;
    sum += y;
  }
  for (auto i = 0; i < 9; ++i) {
    forecast[i] /= sum;
  }
}