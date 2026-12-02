#pragma once

#include <nn/affine.h>

#include <fstream>
#include <vector>

namespace NN {

template <typename... Layers> struct FeedForwardNetwork {
  std::tuple<Layers...> layers;
  size_t max_out{0};

  static constexpr auto NumLayers = sizeof...(Layers);
  static_assert(NumLayers > 1,
                "FeedForwardNetwork requires more than 1 layer.");

  template <size_t I> auto &layer() { return std::get<I>(layers); }
  template <size_t I> const auto &layer() const { return std::get<I>(layers); }

  bool read_parameters(std::istream &stream) {
    bool ok = true;
    std::apply([&](auto &...l) { ((ok &= l.read_parameters(stream)), ...); },
               layers);
    if (!ok) {
      return false;
    }
    max_out = 0;
    std::apply(
        [&](auto &...l) {
          ((max_out = std::max(max_out, size_t(l.out_dim))), ...);
        },
        layers);
    return true;
  }

  template <typename... Dims> void resize(Dims... dims) {
    static_assert(sizeof...(Dims) == NumLayers + 1,
                  "resize() requires NumLayers + 1 dimensions (in, ..., out)");
    const std::array<uint32_t, NumLayers + 1> d{static_cast<uint32_t>(dims)...};
    max_out = 0;
    [&]<size_t... I>(std::index_sequence<I...>) {
      ((this->template layer<I>().resize(d[I], d[I + 1]),
        max_out = std::max(max_out, size_t(d[I + 1]))),
       ...);
    }(std::make_index_sequence<NumLayers>{});
  }

  template <Activation First, Activation... Rest>
  void propagate(const float *input, float *output) {
    static_assert((sizeof...(Rest) + 1) == NumLayers);
    auto &[buf_a, buf_b] = scratch_buffers();
    layer<0>().template propagate<First>(input, buf_a.data());
    propagate_impl<1, First, Rest...>(output, buf_a.data(), buf_b.data());
  }

  template <Activation First, Activation... Rest>
  void propagate(const float *input, const auto *index, float *output,
                 uint16_t n) {
    static_assert((sizeof...(Rest) + 1) == NumLayers);
    auto &[buf_a, buf_b] = scratch_buffers();
    layer<0>().template propagate<First>(input, index, buf_a.data(), n);
    propagate_impl<1, First, Rest...>(output, buf_a.data(), buf_b.data());
  }

  template <size_t I, Activation Prev, Activation Curr, Activation... Rest>
  void propagate_impl(float *final, float *buf_a, float *buf_b) {
    auto *in = (I & 1) ? buf_a : buf_b;
    auto *out = (I & 1) ? buf_b : buf_a;
    if constexpr (I == NumLayers - 1) {
      layer<I>().template propagate<Curr, Prev>(in, final);
    } else {
      layer<I>().template propagate<Curr, Prev>(in, out);
      propagate_impl<I + 1, Curr, Rest...>(final, buf_a, buf_b);
    }
  }

  template <size_t I, Activation Prev>
  void propagate_impl(float *final, float *, float *) {
    static_assert(I == NumLayers,
                  "propagate_impl reached terminal with unexpected index");
  }

private:
  std::pair<std::vector<float>, std::vector<float>> &scratch_buffers() const {
    static thread_local std::pair<std::vector<float>, std::vector<float>> bufs;
    if (bufs.first.size() < max_out) {
      bufs.first.resize(max_out);
      bufs.second.resize(max_out);
    }
    return bufs;
  }

public:
  void initialize(auto &device) {
    std::apply([&](auto &...l) { (l.initialize(device), ...); }, layers);
  }
};

using EmbeddingNet = FeedForwardNetwork<Affine<Eigen::ColMajor>, Affine<>>;
using EmbeddingNet3 =
    FeedForwardNetwork<Affine<Eigen::ColMajor>, Affine<>, Affine<>>;

using TeamBuildingNet =
    FeedForwardNetwork<Affine<Eigen::ColMajor>, Affine<>, Affine<>>;

// gives the FFNs the 'module' interface of the Battle::Network refactor
// i.e. only one activation param
template <Activation last = Activation::same>
struct MLP2 : public FeedForwardNetwork<Affine<>, Affine<>> {
  using Base = FeedForwardNetwork<Affine<>, Affine<>>;
  template <Activation act> void propagate(const float *input, float *output) {
    Base::template propagate<act, last == Activation::same ? act : last>(
        input, output);
  }
  template <Activation act>
  void propagate(const float *input, const auto *index, float *output, auto n) {
    Base::template propagate<act, last == Activation::same ? act : last>(
        input, index, output, n);
  }
};
template <Activation last = Activation::same>
struct MLP3 : public FeedForwardNetwork<Affine<>, Affine<>, Affine<>> {
  using Base = FeedForwardNetwork<Affine<>, Affine<>, Affine<>>;
  template <Activation act> void propagate(const float *input, float *output) {
    Base::template propagate<act, act, last == Activation::same ? act : last>(
        input, output);
  }
  template <Activation act>
  void propagate(const float *input, const auto *index, float *output, auto n) {
    Base::template propagate<act, act, last == Activation::same ? act : last>(
        input, index, output, n);
  }
};

// i.e.
using Trunk2 = MLP2<>;
using Head2 = MLP2<Activation::none>;

} // namespace NN