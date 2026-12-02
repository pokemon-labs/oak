#pragma once

#include <libpkmn/pkmn.h>

#include <algorithm>
#include <cstring>
#include <istream>
#include <type_traits>

// std::tuple<uint16_t, uint16_t, uint16_t> VERSION = {1, 1, 0};

namespace Train::Battle {

template <typename T>
inline void write_bytes(char *buffer, size_t &index, const T &value) noexcept {
  static_assert(std::is_trivially_copyable_v<T>);
  std::memcpy(buffer + index, &value, sizeof(T));
  index += sizeof(T);
}

template <typename T>
inline void write_bytes(char *buffer, size_t &index, const T *data,
                        size_t count) noexcept {
  static_assert(std::is_trivially_copyable_v<T>);
  const size_t bytes = count * sizeof(T);
  std::memcpy(buffer + index, data, bytes);
  index += bytes;
}

template <typename T>
inline void read_bytes(const char *buffer, size_t &index, T &value) noexcept {
  static_assert(std::is_trivially_copyable_v<T>);
  std::memcpy(&value, buffer + index, sizeof(T));
  index += sizeof(T);
}

template <typename T>
inline void read_bytes(const char *buffer, size_t &index, T *data,
                       size_t count) noexcept {
  static_assert(std::is_trivially_copyable_v<T>);
  const size_t bytes = count * sizeof(T);
  std::memcpy(data, buffer + index, bytes);
  index += bytes;
}

template <typename in_type, typename out_type>
constexpr out_type compress_probs(in_type x) {
  if constexpr (std::is_integral_v<out_type>) {
    if constexpr (std::is_signed_v<out_type>) {
      static_assert(!std::is_same_v<out_type, out_type>,
                    "Signed integral types not supported to store probs.");
      return {};
    } else {
      const in_type clamped = std::clamp(x, in_type{0}, in_type{1});
      return static_cast<out_type>(clamped *
                                   std::numeric_limits<out_type>::max());
    }
  } else {
    return static_cast<out_type>(x);
  }
}

template <typename in_type, typename out_type>
constexpr out_type uncompress_probs(in_type x) {
  if constexpr (std::is_integral_v<in_type>) {
    return x / static_cast<out_type>(std::numeric_limits<in_type>::max());
  } else {
    return static_cast<out_type>(x);
  }
}

template <typename policy_type = uint16_t, typename value_type = uint16_t,
          typename offset_type = uint32_t>
struct CompressedFramesImpl {

  using Offset = offset_type;
  using FrameCount = uint16_t;

  struct Update {

    struct Side {
      uint8_t k;
      pkmn_choice choice;
      std::array<policy_type, 9> empirical;
      std::array<policy_type, 9> nash;

      Side() = default;
      Side(const auto &side, const auto choice) : k{side.k}, choice{choice} {
        for (auto i = 0; i < k; ++i) {
          empirical[i] = compress_probs<double, policy_type>(side.empirical[i]);
          nash[i] = compress_probs<double, policy_type>(side.nash[i]);
        }
      }
    };

    // we store
    using MN = uint8_t;
    using Iter = uint32_t;

    Iter iterations;
    value_type empirical_value;
    value_type nash_value;

    Side p1;
    Side p2;

    static constexpr size_t n_bytes_static(auto m, auto n) {
      // The leading byte is the combination m/n
      // Max: 1 + 2 + 4 + 4 + 72 = 83
      return sizeof(MN) + 2 * sizeof(pkmn_choice) + sizeof(Iter) +
             2 * sizeof(value_type) + 2 * (m + n) * sizeof(policy_type);
    }

    Update() = default;
    Update(const auto &search_output, pkmn_choice c1, pkmn_choice c2)
        : p1{search_output.p1, c1}, p2{search_output.p2, c2},
          iterations{static_cast<uint32_t>(search_output.iterations)},
          empirical_value{compress_probs<double, value_type>(
              search_output.empirical_value)},
          nash_value{
              compress_probs<double, value_type>(search_output.nash_value)} {}

    size_t n_bytes() const { return n_bytes_static(p1.k, p2.k); }

    bool write(char *const buffer) const {
      assert(p1.k >= 1 && p1.k <= 9 && p2.k >= 1 && p2.k <= 9);
      size_t index = 0;
      const MN mn = (p1.k - 1) | ((p2.k - 1) << 4);
      write_bytes(buffer, index, mn);
      write_bytes(buffer, index, p1.choice);
      write_bytes(buffer, index, p2.choice);
      write_bytes(buffer, index, iterations);
      write_bytes(buffer, index, empirical_value);
      write_bytes(buffer, index, nash_value);
      write_bytes(buffer, index, p1.empirical.data(), p1.k);
      write_bytes(buffer, index, p1.nash.data(), p1.k);
      write_bytes(buffer, index, p2.empirical.data(), p2.k);
      write_bytes(buffer, index, p2.nash.data(), p2.k);
      assert(index == n_bytes());
      return true;
    }

    bool read(const char *buffer,
              size_t max_bytes = std::numeric_limits<size_t>::max()) {
      if (max_bytes < sizeof(MN)) {
        return false;
      }
      size_t index = 0;
      MN mn;
      read_bytes(buffer, index, mn);
      p1.k = (mn % 16) + 1;
      p2.k = (mn / 16) + 1;
      if (p1.k > 9 || p2.k > 9 || n_bytes() > max_bytes) {
        return false;
      }
      read_bytes(buffer, index, p1.choice);
      read_bytes(buffer, index, p2.choice);
      read_bytes(buffer, index, iterations);
      read_bytes(buffer, index, empirical_value);
      read_bytes(buffer, index, nash_value);
      read_bytes(buffer, index, p1.empirical.data(), p1.k);
      read_bytes(buffer, index, p1.nash.data(), p1.k);
      read_bytes(buffer, index, p2.empirical.data(), p2.k);
      read_bytes(buffer, index, p2.nash.data(), p2.k);
      assert(index == n_bytes());
      return true;
    }

    void write_to_tensor(uint8_t *k, uint8_t *choice, Iter *iter,
                         float *empirical_policies, float *nash_policies,
                         float *ev, float *nv) const {
      k[0] = p1.k;
      k[1] = p2.k;
      choice[0] = p1.choice;
      choice[1] = p2.choice;
      iter[0] = iterations;
      std::fill_n(empirical_policies, 18, 0);
      std::fill_n(nash_policies, 18, 0);
      for (auto i = 0; i < p1.k; ++i) {
        empirical_policies[0 + i] =
            uncompress_probs<policy_type, float>(p1.empirical[i]);
        nash_policies[0 + i] = uncompress_probs<policy_type, float>(p1.nash[i]);
      }
      for (auto i = 0; i < p2.k; ++i) {
        empirical_policies[9 + i] =
            uncompress_probs<policy_type, float>(p2.empirical[i]);
        nash_policies[9 + i] = uncompress_probs<policy_type, float>(p2.nash[i]);
      }
      ev[0] = uncompress_probs<value_type, float>(empirical_value);
      nv[0] = uncompress_probs<value_type, float>(nash_value);
    }
  };

  pkmn_gen1_battle battle;
  pkmn_result result;
  std::vector<Update> updates;

  CompressedFramesImpl() = default;
  CompressedFramesImpl(const pkmn_gen1_battle &battle) : battle{battle} {}

  uint32_t n_bytes() const {
    uint32_t n = sizeof(Offset) + sizeof(FrameCount) +
                 sizeof(pkmn_gen1_battle) + sizeof(pkmn_result);
    for (const auto &update : updates) {
      n += update.n_bytes();
    }
    return n;
  }

  bool write(char *buffer) const {
    size_t index = 0;
    const Offset total_bytes = n_bytes();
    const FrameCount n_updates = static_cast<FrameCount>(updates.size());
    write_bytes(buffer, index, total_bytes);
    write_bytes(buffer, index, n_updates);
    write_bytes(buffer, index, battle.bytes, sizeof(pkmn_gen1_battle));
    write_bytes(buffer, index, result);
    for (const auto &update : updates) {
      const auto n = update.n_bytes();
      update.write(buffer + index);
      index += n;
    }
    assert(index == total_bytes);
    return true;
  }

  bool read(const char *buffer) {
    constexpr size_t header_bytes = sizeof(Offset) + sizeof(FrameCount) +
                                    sizeof(pkmn_gen1_battle) +
                                    sizeof(pkmn_result);
    size_t index = 0;
    Offset buffer_length;
    FrameCount n_updates;
    read_bytes(buffer, index, buffer_length);
    read_bytes(buffer, index, n_updates);
    if (buffer_length < header_bytes) {
      return false;
    }
    read_bytes(buffer, index, battle.bytes, sizeof(pkmn_gen1_battle));
    read_bytes(buffer, index, result);
    updates.clear();
    updates.reserve(n_updates);
    while (index < buffer_length) {
      updates.emplace_back();
      auto &update = updates.back();
      if (!update.read(buffer + index, buffer_length - index)) {
        updates.pop_back();
        return false;
      }
      index += update.n_bytes();
    }
    assert(updates.size() == n_updates);
    assert(index == buffer_length);
    return true;
  }
};

using CompressedFrames = CompressedFramesImpl<>;

} // namespace Train::Battle
