// Torch-free forward inference for Rby5Net (docs/rby5-spec.md,
// src/oak/nn/rby5.py): stateless 18-token bidirectional Pre-LN SwiGLU
// Transformer with RMSNorm(eps=1e-6), 3-class W/D/L Value head, and
// matchup-query split-key Q.K Policy head.
//
// Weights: src/oak/nn/rby5_export.py's RBY5NET1 binary format (supports both
// f32 and f16 stored tensors; 2D linear weights may be f16).
//
// CPU path uses Accelerate (cblas_sgemm) on Apple Silicon and Eigen elsewhere,
// with GCD / OpenMP parallelism for per-row embedding, RMSNorm, and T=18 SDPA.
//
// With OAK_RBY5_METAL (macOS builds), `set_gpu(mode)` runs the entire forward
// pass (including compact u8/i16 embedding unpacking, SwiGLU blocks, T=18
// bidirectional SDPA, value_only last-block CLS-only fast path, and optional
// Gumbel-max sampling) in custom Metal compute shaders (net-metal.mm /
// net-metal.metal).

#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __APPLE__
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#else
#include <Eigen/Core>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace NN::Rby5 {

// Wire format & architecture constants (must match oak/nn/rby5.py and
// cpp/include/encode/tokens/rby5.h).
constexpr int ACTIONS = 9;
constexpr int TOKENS = 18;

constexpr int U8_FIELD = 0;
constexpr int U8_FIELD_N = 7;
constexpr int U8_MOVES = 7;
constexpr int U8_MOVE_STRIDE = 4;
constexpr int U8_MONS = 23;
constexpr int U8_MON_STRIDE = 16;
constexpr int U8_ACTIVE = 215;
constexpr int U8_ACTIVE_STRIDE = 20;
constexpr int U8_FIELDS = 255;

constexpr int I16_FIELD = 0;
constexpr int I16_MOVES = 6;
constexpr int I16_MOVE_STRIDE = 11;
constexpr int I16_MON_HP = 50;
constexpr int I16_MON_HP_STRIDE = 2;
constexpr int I16_OUR_PRIV = 74;
constexpr int I16_OUR_PRIV_STRIDE = 10;
constexpr int I16_ACTIVE = 134;
constexpr int I16_ACTIVE_STRIDE = 14;
constexpr int I16_FIELDS = 162;

constexpr int SPECIES_N = 152;
constexpr int MOVES_N = 167;
constexpr int STATUS_N = 15;
constexpr int TYPES_N = 16;

constexpr int MOVESET_IN = 69;
constexpr int MOVESET_OUT = 64;
constexpr int FIELD_IN = 273;
constexpr int MOVE_IN = 87;
constexpr int MON_IN = 163;
constexpr int ACTIVE_IN = 277;

constexpr float MOVE_FEAT_SCALE[11] = {1.f / 1000.f, 1.f / 1000.f, 1.f / 1000.f,
                                       1.f / 256.f,  1.f / 256.f,  1.f / 256.f,
                                       1.f / 256.f,  1.f / 4.f,    1.f,
                                       1.f / 1000.f, 1.f / 1000.f};
constexpr float SWITCH_FEAT_SCALE[5] = {1.f / 1000.f, 1.f / 256.f, 1.f / 1000.f,
                                        1.f / 256.f, 1.f};

struct Config {
  int d = 512;
  int depth = 6;
  int heads = 8;
  int ff = 1024;
  float rms_eps = 1e-6f;
  int d_head() const { return d / heads; }
};

struct Timing {
  uint64_t policy_calls = 0;
  uint64_t policy_rows = 0;
  uint64_t value_calls = 0;
  uint64_t value_rows = 0;
  uint64_t sample_calls = 0;
  uint64_t sample_rows = 0;
  double policy_s = 0.0;
  double value_s = 0.0;
  double sample_s = 0.0;
  double gpu_s = 0.0;
};

enum class GpuMode { Off = 0, Fp32 = 1, Fp16 = 2, Fp16Fast = 3, Mps = 4 };

inline const char *gpu_mode_name(GpuMode m) {
  switch (m) {
  case GpuMode::Off:
    return "off";
  case GpuMode::Fp32:
    return "fp32";
  case GpuMode::Fp16:
    return "fp16";
  case GpuMode::Fp16Fast:
    return "fp16_fast";
  case GpuMode::Mps:
    return "mps";
  }
  return "off";
}

inline GpuMode parse_gpu_mode(const std::string &s) {
  if (s == "off" || s == "cpu" || s == "0" || s == "false")
    return GpuMode::Off;
  if (s == "fp32" || s == "f32")
    return GpuMode::Fp32;
  if (s == "fp16" || s == "f16")
    return GpuMode::Fp16;
  if (s == "fp16_fast" || s == "fast" || s == "auto" || s == "1" || s == "true")
    return GpuMode::Fp16Fast;
  if (s == "mps")
    return GpuMode::Mps;
  throw std::invalid_argument("unknown gpu mode: " + s +
                              " (expected off|fp32|fp16|fp16_fast|mps)");
}

inline std::atomic<int> &threads_setting() {
  static std::atomic<int> n{4};
  return n;
}

inline float fp16_to_fp32(uint16_t h) {
  uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant != 0) {
      exp = 1;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        exp--;
      }
      mant &= 0x03FFu;
      out = sign | ((exp + 112u) << 23) | (mant << 13);
    } else {
      out = sign;
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

inline float silu(float x) { return x / (1.f + std::exp(-x)); }

struct LinearView {
  const float *w = nullptr; // [out, in] row-major
  const float *b = nullptr; // [out] or nullptr
  int out = 0;
  int in = 0;
};

struct BlockView {
  const float *norm1 = nullptr; // [d]
  const float *norm2 = nullptr; // [d]
  LinearView qkv;               // [3*d, d]
  LinearView proj;              // [d, d]
  LinearView w12;               // [2*ff, d]
  LinearView w3;                // [d, ff]
};

struct RawTensor {
  size_t offset = 0;
  bool is_f16 = false;
  std::vector<int> shape;
  size_t numel() const {
    size_t n = 1;
    for (int v : shape)
      n *= size_t(v);
    return n;
  }
};

struct MetalBackend;
struct MetalDeleter {
  void operator()(MetalBackend *p) const;
};

// Implemented in net-metal.mm when OAK_RBY5_METAL is defined.
std::unique_ptr<MetalBackend, MetalDeleter>
make_metal(const class Net &net, GpuMode mode, std::string &err);
std::string metal_device_name(const MetalBackend &m);
void metal_policy_value(MetalBackend &m, int B, const uint8_t *u8,
                        const int16_t *i16, const uint8_t *legal,
                        float *out_logits, float *out_vlogits,
                        double &gpu_seconds);
void metal_value_only(MetalBackend &m, int B, const uint8_t *u8,
                      const int16_t *i16, const uint8_t *legal,
                      float *out_value, double &gpu_seconds);
void metal_sample_actions(MetalBackend &m, int B, const uint8_t *u8,
                          const int16_t *i16, const uint8_t *legal,
                          uint64_t seed, float clip, float temp,
                          uint8_t *out_picks, double &gpu_seconds);

class Net {
public:
  explicit Net(const std::string &path) { load_file(path); }
  ~Net() {
    metal_.reset();
    if (mapped_ && mapped_ != MAP_FAILED)
      munmap(mapped_, mapped_size_);
    if (fd_ >= 0)
      close(fd_);
  }
  Net(const Net &) = delete;
  Net &operator=(const Net &) = delete;

  const Config &config() const { return cfg_; }
  GpuMode gpu_mode() const { return gpu_mode_; }
  bool gpu() const { return gpu_mode_ != GpuMode::Off; }
  const Timing &timing() const { return timing_; }
  void reset_timing() { timing_ = Timing{}; }

  std::string device_name() const {
    if (!metal_)
      return "cpu";
    return metal_device_name(*metal_);
  }

  std::string set_gpu(GpuMode mode) {
    if (mode == GpuMode::Off) {
      metal_.reset();
      gpu_mode_ = GpuMode::Off;
      return "";
    }
    if (metal_ && gpu_mode_ == mode)
      return "";
    std::string err;
    auto m = make_metal(*this, mode, err);
    if (!m) {
      return err.empty() ? "Metal unavailable" : err;
    }
    metal_ = std::move(m);
    gpu_mode_ = mode;
    return "";
  }

  // Raw accessors for Metal backend initialization.
  const std::map<std::string, RawTensor> &raw_tensors() const { return raw_; }
  const uint8_t *raw_data() const { return data_base_; }
  const float *tensor_f32(const std::string &name) const {
    auto it = f32_ptrs_.find(name);
    if (it == f32_ptrs_.end())
      throw std::runtime_error("missing tensor: " + name);
    return it->second;
  }

  // Full forward pass returning policy logits [B, 9] (masked with -inf on
  // illegal slots) and value logits [B, 3].
  void forward_policy_value(int B, const uint8_t *u8, const int16_t *i16,
                            const uint8_t *legal, float *out_logits,
                            float *out_vlogits) {
    if (B <= 0)
      return;
    auto t0 = std::chrono::steady_clock::now();
    if (metal_) {
      double gs = 0.0;
      metal_policy_value(*metal_, B, u8, i16, legal, out_logits, out_vlogits,
                         gs);
      timing_.gpu_s += gs;
    } else {
      cpu_forward(B, u8, i16, legal, false, out_logits, out_vlogits, nullptr);
    }
    double dt =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    timing_.policy_calls++;
    timing_.policy_rows += uint64_t(B);
    timing_.policy_s += dt;
  }

  // Value-only fast path (skips 17/18 of last block + policy head).
  // Writes P(win) - P(loss) in [-1, 1] to out_value[B].
  void forward_value_only(int B, const uint8_t *u8, const int16_t *i16,
                          const uint8_t *legal, float *out_value) {
    if (B <= 0)
      return;
    auto t0 = std::chrono::steady_clock::now();
    if (metal_) {
      double gs = 0.0;
      metal_value_only(*metal_, B, u8, i16, legal, out_value, gs);
      timing_.gpu_s += gs;
    } else {
      cpu_forward(B, u8, i16, legal, true, nullptr, nullptr, out_value);
    }
    double dt =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    timing_.value_calls++;
    timing_.value_rows += uint64_t(B);
    timing_.value_s += dt;
  }

  // Policy forward + masked Gumbel-max sampling -> action index in [0..8].
  // Temperature `temp` is applied to logits first (temp <= 0 => greedy argmax).
  // When clip > 0, actions with p < clip / k (k = number of legal actions) are
  // excluded before sampling.
  void sample_actions(int B, const uint8_t *u8, const int16_t *i16,
                      const uint8_t *legal, uint64_t seed, uint8_t *out_picks,
                      float clip = 0.0f, float temp = 1.0f) {
    if (B <= 0)
      return;
    auto t0 = std::chrono::steady_clock::now();
    if (metal_) {
      double gs = 0.0;
      metal_sample_actions(*metal_, B, u8, i16, legal, seed, clip, temp,
                           out_picks, gs);
      timing_.gpu_s += gs;
    } else {
      std::vector<float> logits(size_t(B) * ACTIONS);
      std::vector<float> vlogits(size_t(B) * 3);
      cpu_forward(B, u8, i16, legal, false, logits.data(), vlogits.data(),
                  nullptr);
      const bool greedy = temp <= 0.0f;
      const float inv_t = greedy ? 1.0f : (1.0f / temp);
      for (int b = 0; b < B; b++) {
        const float *l = logits.data() + size_t(b) * ACTIONS;
        const uint8_t *g = legal + size_t(b) * ACTIONS;
        if (greedy) {
          float best = -std::numeric_limits<float>::infinity();
          uint8_t pick = 0;
          for (int a = 0; a < ACTIONS; a++) {
            if (g[a] && l[a] > best) {
              best = l[a];
              pick = uint8_t(a);
            }
          }
          out_picks[b] = pick;
          continue;
        }
        float sl[ACTIONS];
        float mx = -std::numeric_limits<float>::infinity();
        int n_leg = 0;
        for (int a = 0; a < ACTIONS; a++) {
          if (!g[a]) {
            sl[a] = -std::numeric_limits<float>::infinity();
            continue;
          }
          sl[a] = l[a] * inv_t;
          mx = std::max(mx, sl[a]);
          n_leg++;
        }
        float min_l = -std::numeric_limits<float>::infinity();
        if (clip > 0.0f && n_leg > 0) {
          float sum_e = 0.0f;
          for (int a = 0; a < ACTIONS; a++) {
            if (g[a])
              sum_e += std::exp(sl[a] - mx);
          }
          min_l = std::min(mx, mx + std::log(clip * sum_e / float(n_leg)));
        }
        float best = -std::numeric_limits<float>::infinity();
        uint8_t pick = 0;
        for (int a = 0; a < ACTIONS; a++) {
          if (!g[a] || sl[a] < min_l)
            continue;
          uint64_t h = splitmix64(seed ^ (uint64_t(b) * 0x9E3779B97F4A7C15ULL +
                                          uint64_t(a) * 0xBF58476D1CE4E5B9ULL));
          float u = std::clamp(float((h >> 40) + 1) * (1.f / 16777217.f), 1e-7f,
                               1.f - 1e-7f);
          float gumbel = -std::log(-std::log(u));
          float s = sl[a] + gumbel;
          if (s > best) {
            best = s;
            pick = uint8_t(a);
          }
        }
        out_picks[b] = pick;
      }
    }
    double dt =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    timing_.sample_calls++;
    timing_.sample_rows += uint64_t(B);
    timing_.sample_s += dt;
  }

  static uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
  }

private:
  Config cfg_;
  int fd_ = -1;
  void *mapped_ = nullptr;
  size_t mapped_size_ = 0;
  const uint8_t *data_base_ = nullptr;
  std::map<std::string, RawTensor> raw_;
  std::vector<float> f32_storage_; // unpacked fp16 tensors for CPU path
  std::map<std::string, const float *> f32_ptrs_;

  // Resolved weight views for CPU path
  const float *species_emb_ = nullptr;
  const float *move_emb_ = nullptr;
  const float *status_emb_ = nullptr;
  const float *type_emb_ = nullptr;
  LinearView moveset_proj_;
  LinearView field_mlp0_, field_mlp2_;
  LinearView move_mlp0_, move_mlp2_;
  LinearView mon_mlp0_, mon_mlp2_;
  LinearView active_mlp0_, active_mlp2_;
  const float *cls_token_ = nullptr;
  const float *role_field_ = nullptr;
  const float *role_our_move_ = nullptr;
  const float *role_our_active_ = nullptr;
  const float *role_our_bench_ = nullptr;
  const float *role_foe_active_ = nullptr;
  const float *role_foe_bench_ = nullptr;
  std::vector<BlockView> blocks_;
  const float *final_norm_ = nullptr;
  LinearView value_head_;
  LinearView policy_q_;
  LinearView key_move_;
  LinearView key_switch_;

  GpuMode gpu_mode_ = GpuMode::Off;
  std::unique_ptr<MetalBackend, MetalDeleter> metal_;
  Timing timing_;

  static void parallel_for(int n, const std::function<void(int)> &fn) {
    if (n <= 0)
      return;
    int nt = std::max(1, threads_setting().load());
    if (nt == 1 || n == 1) {
      for (int i = 0; i < n; i++)
        fn(i);
      return;
    }
#ifdef __APPLE__
    dispatch_apply(size_t(n),
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t i) {
                     fn(int(i));
                   });
#elif defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nt)
    for (int i = 0; i < n; i++)
      fn(i);
#else
    for (int i = 0; i < n; i++)
      fn(i);
#endif
  }

  // y[M, N] = x[M, K] * W[N, K]^T (+ bias[N])
  static void gemm(int M, int N, int K, const float *x, int ldx, const float *W,
                   const float *bias, float *y, int ldy,
                   bool accumulate = false) {
    if (M <= 0 || N <= 0 || K <= 0)
      return;
#ifdef __APPLE__
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, x, ldx,
                W, K, accumulate ? 1.0f : 0.0f, y, ldy);
#else
    using RowMatC =
        Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    Eigen::Map<const RowMatC, 0, Eigen::OuterStride<>> xm(
        x, M, K, Eigen::OuterStride<>(ldx));
    Eigen::Map<const RowMatC> wm(W, N, K);
    Eigen::Map<RowMatC, 0, Eigen::OuterStride<>> ym(y, M, N,
                                                    Eigen::OuterStride<>(ldy));
    if (accumulate)
      ym.noalias() += xm * wm.transpose();
    else
      ym.noalias() = xm * wm.transpose();
#endif
    if (bias) {
      for (int m = 0; m < M; m++) {
        float *row = y + size_t(m) * ldy;
        for (int n = 0; n < N; n++)
          row[n] += bias[n];
      }
    }
  }

  void load_file(const std::string &path) {
    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0)
      throw std::runtime_error("cannot open " + path);
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size < (1 << 16))
      throw std::runtime_error("invalid RBY5NET1 file: " + path);
    mapped_size_ = size_t(st.st_size);
    mapped_ = mmap(nullptr, mapped_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped_ == MAP_FAILED)
      throw std::runtime_error("mmap failed: " + path);

    const char *hdr = static_cast<const char *>(mapped_);
    constexpr size_t HEADER_BYTES = 1u << 16;
    if (std::memcmp(hdr, "RBY5NET1\n", 9) != 0)
      throw std::runtime_error("bad magic (expected RBY5NET1): " + path);
    data_base_ = static_cast<const uint8_t *>(mapped_) + HEADER_BYTES;

    size_t hdr_len = strnlen(hdr, HEADER_BYTES);
    std::istringstream iss(std::string(hdr + 9, hdr_len - 9));
    std::string line;
    size_t f16_elems = 0;
    while (std::getline(iss, line)) {
      if (line.empty())
        continue;
      if (line == "end")
        break;
      std::istringstream ls(line);
      std::string kind;
      ls >> kind;
      if (kind == "cfg") {
        std::string key, val;
        ls >> key >> val;
        if (key == "d")
          cfg_.d = std::stoi(val);
        else if (key == "depth")
          cfg_.depth = std::stoi(val);
        else if (key == "heads")
          cfg_.heads = std::stoi(val);
        else if (key == "ff")
          cfg_.ff = std::stoi(val);
        else if (key == "rms_eps")
          cfg_.rms_eps = std::stof(val);
      } else if (kind == "t") {
        std::string name, dt;
        RawTensor rt;
        ls >> name >> rt.offset >> dt;
        rt.is_f16 = (dt == "f16");
        if (!rt.is_f16 && dt != "f32")
          throw std::runtime_error("unsupported tensor dtype: " + dt);
        int dim = 0;
        while (ls >> dim)
          rt.shape.push_back(dim);
        size_t bytes = rt.numel() * (rt.is_f16 ? 2u : 4u);
        if (HEADER_BYTES + rt.offset + bytes > mapped_size_)
          throw std::runtime_error("tensor out of bounds: " + name);
        if (rt.is_f16)
          f16_elems += rt.numel();
        raw_[name] = std::move(rt);
      }
    }

    // Unpack any f16 tensors into contiguous f32 storage for the CPU path.
    f32_storage_.resize(f16_elems);
    size_t cursor = 0;
    for (const auto &[name, rt] : raw_) {
      if (rt.is_f16) {
        const uint16_t *src =
            reinterpret_cast<const uint16_t *>(data_base_ + rt.offset);
        float *dst = f32_storage_.data() + cursor;
        size_t n = rt.numel();
        for (size_t i = 0; i < n; i++)
          dst[i] = fp16_to_fp32(src[i]);
        f32_ptrs_[name] = dst;
        cursor += n;
      } else {
        f32_ptrs_[name] =
            reinterpret_cast<const float *>(data_base_ + rt.offset);
      }
    }

    bind_weights();
  }

  const float *req(const std::string &name, std::initializer_list<int> shape) {
    auto it = raw_.find(name);
    if (it == raw_.end())
      throw std::runtime_error("missing weight: " + name);
    if (it->second.shape.size() != shape.size())
      throw std::runtime_error("rank mismatch for " + name);
    int i = 0;
    for (int s : shape) {
      if (it->second.shape[i++] != s)
        throw std::runtime_error("shape mismatch for " + name);
    }
    return f32_ptrs_.at(name);
  }

  LinearView req_lin(const std::string &prefix, int out, int in, bool bias) {
    LinearView v;
    v.w = req(prefix + ".weight", {out, in});
    v.b = bias ? req(prefix + ".bias", {out}) : nullptr;
    v.out = out;
    v.in = in;
    return v;
  }

  void bind_weights() {
    const int d = cfg_.d, ff = cfg_.ff;
    species_emb_ = req("species_emb.weight", {SPECIES_N, 64});
    move_emb_ = req("move_emb.weight", {MOVES_N, 64});
    status_emb_ = req("status_emb.weight", {STATUS_N, 16});
    type_emb_ = req("type_emb.weight", {TYPES_N, 16});
    moveset_proj_ = req_lin("moveset_proj", MOVESET_OUT, MOVESET_IN, true);
    field_mlp0_ = req_lin("field_mlp.0", d, FIELD_IN, true);
    field_mlp2_ = req_lin("field_mlp.2", d, d, true);
    move_mlp0_ = req_lin("move_mlp.0", d, MOVE_IN, true);
    move_mlp2_ = req_lin("move_mlp.2", d, d, true);
    mon_mlp0_ = req_lin("mon_mlp.0", d, MON_IN, true);
    mon_mlp2_ = req_lin("mon_mlp.2", d, d, true);
    active_mlp0_ = req_lin("active_mlp.0", d, ACTIVE_IN, true);
    active_mlp2_ = req_lin("active_mlp.2", d, d, true);
    cls_token_ = req("cls_token", {d});
    role_field_ = req("role_field", {d});
    role_our_move_ = req("role_our_move", {d});
    role_our_active_ = req("role_our_active", {d});
    role_our_bench_ = req("role_our_bench", {d});
    role_foe_active_ = req("role_foe_active", {d});
    role_foe_bench_ = req("role_foe_bench", {d});

    blocks_.resize(cfg_.depth);
    for (int l = 0; l < cfg_.depth; l++) {
      std::string p = "blocks." + std::to_string(l) + ".";
      blocks_[l].norm1 = req(p + "norm1.weight", {d});
      blocks_[l].norm2 = req(p + "norm2.weight", {d});
      blocks_[l].qkv = req_lin(p + "qkv", 3 * d, d, false);
      blocks_[l].proj = req_lin(p + "proj", d, d, false);
      blocks_[l].w12 = req_lin(p + "w12", 2 * ff, d, false);
      blocks_[l].w3 = req_lin(p + "w3", d, ff, false);
    }
    final_norm_ = req("final_norm.weight", {d});
    value_head_ = req_lin("value_head", 3, d, true);
    policy_q_ = req_lin("policy_q", d, 3 * d, false);
    key_move_ = req_lin("key_move", d, d, false);
    key_switch_ = req_lin("key_switch", d, d, false);
  }

  void encode_moveset_one(const uint8_t *ids, const uint8_t *pp,
                          const uint8_t *maxpp, const uint8_t *rev,
                          float *out64) const {
    std::memset(out64, 0, MOVESET_OUT * sizeof(float));
    float in[MOVESET_IN];
    for (int s = 0; s < 4; s++) {
      uint8_t id = ids[s];
      if (id == 0)
        continue;
      uint8_t id_c = id < MOVES_N ? id : 0;
      std::memcpy(in, move_emb_ + size_t(id_c) * 64, 64 * sizeof(float));
      bool has_pp = maxpp[s] > 0;
      float ppf = float(pp[s]);
      float mppf = float(maxpp[s]);
      in[64] = (has_pp && pp[s] == 0) ? 1.f : 0.f;
      in[65] = (has_pp && pp[s] == 1) ? 1.f : 0.f;
      in[66] = has_pp ? (ppf / mppf) : 0.f;
      in[67] = ppf / 64.f;
      in[68] = rev[s] ? 1.f : 0.f;
      for (int o = 0; o < MOVESET_OUT; o++) {
        const float *w = moveset_proj_.w + size_t(o) * MOVESET_IN;
        float acc = moveset_proj_.b[o];
        for (int k = 0; k < MOVESET_IN; k++)
          acc += w[k] * in[k];
        out64[o] += silu(acc);
      }
    }
  }

  void rms_norm_rows(int rows, const float *x, const float *w, float *y) const {
    const int d = cfg_.d;
    const float eps = cfg_.rms_eps;
    parallel_for(rows, [&](int r) {
      const float *xr = x + size_t(r) * d;
      float *yr = y + size_t(r) * d;
      float ss = 0.f;
      for (int i = 0; i < d; i++)
        ss += xr[i] * xr[i];
      float inv = 1.f / std::sqrt(ss / float(d) + eps);
      for (int i = 0; i < d; i++)
        yr[i] = xr[i] * inv * w[i];
    });
  }

  void cpu_embed(int B, const uint8_t *u8, const int16_t *i16,
                 const uint8_t *legal, float *x) const {
    const int d = cfg_.d;
    std::vector<float> field_in(size_t(B) * FIELD_IN);
    std::vector<float> move_in(size_t(B) * 4 * MOVE_IN);
    std::vector<float> mon_in(size_t(B) * 12 * MON_IN);
    std::vector<float> act_in(size_t(B) * 2 * ACTIVE_IN);
    std::vector<uint8_t> act_gate(size_t(B) * 2);

    parallel_for(B, [&](int b) {
      const uint8_t *bu8 = u8 + size_t(b) * U8_FIELDS;
      const int16_t *bi16 = i16 + size_t(b) * I16_FIELDS;
      const uint8_t *bl = legal + size_t(b) * ACTIONS;

      // [FIELD]
      float *fi = field_in.data() + size_t(b) * FIELD_IN;
      for (int j = 0; j < 4; j++) {
        uint8_t mid = bu8[U8_FIELD + j];
        if (mid >= MOVES_N)
          mid = 0;
        std::memcpy(fi + j * 64, move_emb_ + size_t(mid) * 64,
                    64 * sizeof(float));
      }
      uint8_t flo = bu8[U8_FIELD + 4], fhi = bu8[U8_FIELD + 5];
      fi[256] = float(bi16[I16_FIELD + 0]) / 100.f;
      fi[257] = float(bi16[I16_FIELD + 1]) / 512.f;
      for (int k = 0; k < 8; k++)
        fi[258 + k] = float((flo >> k) & 1);
      fi[266] = float((fhi >> 0) & 1);
      fi[267] = float((fhi >> 1) & 1);
      fi[268] = float(bi16[I16_FIELD + 2]) / 256.f;
      fi[269] = float(bi16[I16_FIELD + 3]) / 64.f;
      fi[270] = float(bi16[I16_FIELD + 4]) / 256.f;
      fi[271] = float(bi16[I16_FIELD + 5]) / 64.f;
      fi[272] = float(bu8[U8_FIELD + 6]) / 24.f;

      // our_moves[0..3]
      for (int j = 0; j < 4; j++) {
        const uint8_t *mu = bu8 + U8_MOVES + j * U8_MOVE_STRIDE;
        const int16_t *mi = bi16 + I16_MOVES + j * I16_MOVE_STRIDE;
        float *mo = move_in.data() + (size_t(b) * 4 + j) * MOVE_IN;
        uint8_t mid = mu[0];
        uint8_t mpp = mu[1], mmax = mu[2], mfl = mu[3];
        uint8_t mid_c = mid < MOVES_N ? mid : 0;
        std::memcpy(mo, move_emb_ + size_t(mid_c) * 64, 64 * sizeof(float));
        bool exists = mid > 0;
        bool has_pp = exists && mmax > 0;
        mo[64] = exists ? 1.f : 0.f;
        mo[65] = bl[j] ? 1.f : 0.f;
        mo[66] = float((mfl >> 0) & 1);
        mo[67] = float((mfl >> 1) & 1);
        mo[68] = (has_pp && mpp == 0) ? 1.f : 0.f;
        mo[69] = (has_pp && mpp == 1) ? 1.f : 0.f;
        mo[70] = has_pp ? (float(mpp) / float(mmax)) : 0.f;
        mo[71] = float(mpp) / 64.f;
        mo[72] = float(mmax) / 64.f;
        for (int k = 0; k < 11; k++)
          mo[73 + k] = float(mi[k]) * MOVE_FEAT_SCALE[k];
        mo[84] = float((mfl >> 2) & 1);
        mo[85] = float((mfl >> 3) & 1);
        mo[86] = float((mfl >> 4) & 1);
      }

      // our_mons[0..5] & foe_mons[0..5]
      for (int k = 0; k < 12; k++) {
        const uint8_t *mu = bu8 + U8_MONS + k * U8_MON_STRIDE;
        const int16_t *mhp = bi16 + I16_MON_HP + k * I16_MON_HP_STRIDE;
        float *mo = mon_in.data() + (size_t(b) * 12 + k) * MON_IN;
        uint8_t sp = mu[0] < SPECIES_N ? mu[0] : 0;
        uint8_t st = mu[1] < STATUS_N ? mu[1] : 0;
        uint8_t lv = mu[2];
        uint8_t fl = mu[3];
        uint8_t exists = (fl >> 0) & 1;
        uint8_t on_field = (fl >> 1) & 1;
        uint8_t pub_seen = (fl >> 2) & 1;
        uint8_t is_alive = (fl >> 3) & 1;
        uint8_t has_atk = (fl >> 4) & 1;
        if (k == 0)
          act_gate[size_t(b) * 2 + 0] = on_field;
        if (k == 6)
          act_gate[size_t(b) * 2 + 1] = on_field;

        std::memcpy(mo, species_emb_ + size_t(sp) * 64, 64 * sizeof(float));
        std::memcpy(mo + 64, status_emb_ + size_t(st) * 16, 16 * sizeof(float));
        uint8_t mmax[4], mrev[4];
        int total_pp = 0;
        for (int s = 0; s < 4; s++) {
          mmax[s] = mu[12 + s] & 0x7Fu;
          mrev[s] = (mu[12 + s] >> 7) & 1u;
          if (mu[4 + s] > 0)
            total_pp += int(mu[8 + s]);
        }
        encode_moveset_one(mu + 4, mu + 8, mmax, mrev, mo + 80);

        float pub_hp = float(mhp[0]), max_hp = float(mhp[1]);
        float pub_hp_frac = 0.f;
        if (exists && !pub_seen)
          pub_hp_frac = 1.f;
        else if (is_alive && max_hp > 0.f)
          pub_hp_frac = pub_hp / max_hp;

        mo[144] = float(exists);
        mo[145] = float(on_field);
        mo[146] = float(pub_seen);
        mo[147] = float(lv) / 100.f;
        mo[148] = pub_hp_frac;
        mo[149] = max_hp / 512.f;
        mo[150] = float(is_alive);
        mo[151] = float(has_atk);
        mo[152] = (float(total_pp) * float(is_alive)) / 128.f;

        if (k < 6) {
          const int16_t *pr = bi16 + I16_OUR_PRIV + k * I16_OUR_PRIV_STRIDE;
          mo[153] = max_hp > 0.f ? (float(pr[0]) / max_hp) : 0.f;
          for (int j = 0; j < 4; j++)
            mo[154 + j] = float(pr[1 + j]) / 512.f;
          for (int j = 0; j < 5; j++)
            mo[158 + j] = float(pr[5 + j]) * SWITCH_FEAT_SCALE[j];
        } else {
          std::memset(mo + 153, 0, 10 * sizeof(float));
        }
      }

      // active_part[0..1]
      for (int s = 0; s < 2; s++) {
        const uint8_t *au = bu8 + U8_ACTIVE + s * U8_ACTIVE_STRIDE;
        const int16_t *ai = bi16 + I16_ACTIVE + s * I16_ACTIVE_STRIDE;
        float *ao = act_in.data() + (size_t(b) * 2 + s) * ACTIVE_IN;
        uint8_t sp = au[0] < SPECIES_N ? au[0] : 0;
        uint8_t t1 = au[1] < TYPES_N ? au[1] : 0;
        uint8_t t2 = au[2] < TYPES_N ? au[2] : 0;
        uint8_t dm = au[3] < MOVES_N ? au[3] : 0;
        std::memcpy(ao + 0, species_emb_ + size_t(sp) * 64, 64 * sizeof(float));
        std::memcpy(ao + 64, type_emb_ + size_t(t1) * 16, 16 * sizeof(float));
        std::memcpy(ao + 80, type_emb_ + size_t(t2) * 16, 16 * sizeof(float));
        std::memcpy(ao + 96, move_emb_ + size_t(dm) * 64, 64 * sizeof(float));
        uint8_t arev[4];
        for (int j = 0; j < 4; j++)
          arev[j] = au[4 + j] > 0 ? 1 : 0;
        encode_moveset_one(au + 4, au + 8, au + 12, arev, ao + 160);
        std::memset(ao + 224, 0, 24 * sizeof(float));
        ao[224 + std::min<int>(au[16], 4)] = 1.f;
        ao[229 + std::min<int>(au[17], 5)] = 1.f;
        ao[235 + std::min<int>(au[18], 3)] = 1.f;
        ao[239 + std::min<int>(au[19], 8)] = 1.f;
        for (int j = 0; j < 4; j++)
          ao[248 + j] = float(ai[j]) / 512.f;
        for (int j = 0; j < 6; j++)
          ao[252 + j] = float(ai[4 + j]) / 6.f;
        uint32_t vb = uint32_t(uint16_t(ai[10]));
        for (int j = 0; j < 16; j++)
          ao[258 + j] = float((vb >> j) & 1u);
        ao[274] = float(ai[11]) / 256.f;
        ao[275] = float(ai[12]) / 15.f;
        ao[276] = float(ai[13]) / 512.f;
      }
    });

    auto run_p2 = [&](int rows, const LinearView &l0, const LinearView &l2,
                      const float *in, std::vector<float> &out) {
      std::vector<float> mid(size_t(rows) * d);
      gemm(rows, d, l0.in, in, l0.in, l0.w, l0.b, mid.data(), d);
      for (float &v : mid)
        v = silu(v);
      out.resize(size_t(rows) * d);
      gemm(rows, d, d, mid.data(), d, l2.w, l2.b, out.data(), d);
    };

    std::vector<float> field_out, move_out, mon_out, act_out;
    run_p2(B, field_mlp0_, field_mlp2_, field_in.data(), field_out);
    run_p2(B * 4, move_mlp0_, move_mlp2_, move_in.data(), move_out);
    run_p2(B * 12, mon_mlp0_, mon_mlp2_, mon_in.data(), mon_out);
    run_p2(B * 2, active_mlp0_, active_mlp2_, act_in.data(), act_out);

    // Assemble [B, 18, d]
    parallel_for(B, [&](int b) {
      float *xb = x + size_t(b) * TOKENS * d;
      std::memcpy(xb + 0 * d, cls_token_, size_t(d) * sizeof(float));
      const float *fo = field_out.data() + size_t(b) * d;
      for (int i = 0; i < d; i++)
        xb[1 * d + i] = fo[i] + role_field_[i];
      for (int j = 0; j < 4; j++) {
        const float *mo = move_out.data() + (size_t(b) * 4 + j) * d;
        float *dst = xb + (2 + j) * d;
        for (int i = 0; i < d; i++)
          dst[i] = mo[i] + role_our_move_[i];
      }
      const float *m0 = mon_out.data() + size_t(b) * 12 * d;
      const float *a0 = act_out.data() + size_t(b) * 2 * d;
      float g0 = act_gate[size_t(b) * 2 + 0] ? 1.f : 0.f;
      float g1 = act_gate[size_t(b) * 2 + 1] ? 1.f : 0.f;
      for (int i = 0; i < d; i++)
        xb[6 * d + i] =
            m0[0 * d + i] + g0 * a0[0 * d + i] + role_our_active_[i];
      for (int j = 1; j < 6; j++) {
        float *dst = xb + (6 + j) * d;
        for (int i = 0; i < d; i++)
          dst[i] = m0[j * d + i] + role_our_bench_[i];
      }
      for (int i = 0; i < d; i++)
        xb[12 * d + i] =
            m0[6 * d + i] + g1 * a0[1 * d + i] + role_foe_active_[i];
      for (int j = 1; j < 6; j++) {
        float *dst = xb + (12 + j) * d;
        for (int i = 0; i < d; i++)
          dst[i] = m0[(6 + j) * d + i] + role_foe_bench_[i];
      }
    });
  }

  void cpu_forward(int B, const uint8_t *u8, const int16_t *i16,
                   const uint8_t *legal, bool value_only, float *out_logits,
                   float *out_vlogits, float *out_value) const {
    const int d = cfg_.d, ff = cfg_.ff, H = cfg_.heads, Dh = cfg_.d_head();
    const int BT = B * TOKENS;
    const float scale = 1.f / std::sqrt(float(Dh));

    std::vector<float> x(size_t(BT) * d);
    cpu_embed(B, u8, i16, legal, x.data());

    std::vector<float> h(size_t(BT) * d);
    std::vector<float> qkv(size_t(BT) * 3 * d);
    std::vector<float> attn(size_t(BT) * d);
    std::vector<float> ffn(size_t(BT) * 2 * ff);
    std::vector<float> swiglu(size_t(BT) * ff);

    const int full_layers = value_only ? (cfg_.depth - 1) : cfg_.depth;
    for (int l = 0; l < full_layers; l++) {
      const BlockView &blk = blocks_[l];
      rms_norm_rows(BT, x.data(), blk.norm1, h.data());
      gemm(BT, 3 * d, d, h.data(), d, blk.qkv.w, nullptr, qkv.data(), 3 * d);

      // Bidirectional SDPA over T=18 tokens
      parallel_for(B * H, [&](int bh) {
        int b = bh / H, head = bh % H;
        const float *qb = qkv.data() + size_t(b) * TOKENS * 3 * d;
        float *ab = attn.data() + size_t(b) * TOKENS * d;
        float scores[TOKENS];
        for (int tq = 0; tq < TOKENS; tq++) {
          const float *q = qb + tq * 3 * d + head * Dh;
          float mx = -std::numeric_limits<float>::infinity();
          for (int tk = 0; tk < TOKENS; tk++) {
            const float *k = qb + tk * 3 * d + d + head * Dh;
            float s = 0.f;
            for (int i = 0; i < Dh; i++)
              s += q[i] * k[i];
            s *= scale;
            scores[tk] = s;
            if (s > mx)
              mx = s;
          }
          float sum = 0.f;
          for (int tk = 0; tk < TOKENS; tk++) {
            scores[tk] = std::exp(scores[tk] - mx);
            sum += scores[tk];
          }
          float inv = 1.f / sum;
          float *out = ab + tq * d + head * Dh;
          std::memset(out, 0, size_t(Dh) * sizeof(float));
          for (int tk = 0; tk < TOKENS; tk++) {
            float w = scores[tk] * inv;
            const float *v = qb + tk * 3 * d + 2 * d + head * Dh;
            for (int i = 0; i < Dh; i++)
              out[i] += w * v[i];
          }
        }
      });

      gemm(BT, d, d, attn.data(), d, blk.proj.w, nullptr, x.data(), d, true);

      rms_norm_rows(BT, x.data(), blk.norm2, h.data());
      gemm(BT, 2 * ff, d, h.data(), d, blk.w12.w, nullptr, ffn.data(), 2 * ff);
      parallel_for(BT, [&](int r) {
        const float *a = ffn.data() + size_t(r) * 2 * ff;
        const float *b = a + ff;
        float *o = swiglu.data() + size_t(r) * ff;
        for (int i = 0; i < ff; i++)
          o[i] = silu(a[i]) * b[i];
      });
      gemm(BT, d, ff, swiglu.data(), ff, blk.w3.w, nullptr, x.data(), d, true);
    }

    if (value_only) {
      // Last block: token 0 (CLS) only
      const BlockView &blk = blocks_[cfg_.depth - 1];
      rms_norm_rows(BT, x.data(), blk.norm1, h.data());
      // q0: [B, d] from h[:, 0, :]
      std::vector<float> h0(size_t(B) * d), q0(size_t(B) * d);
      for (int b = 0; b < B; b++)
        std::memcpy(h0.data() + size_t(b) * d,
                    h.data() + size_t(b) * TOKENS * d,
                    size_t(d) * sizeof(float));
      gemm(B, d, d, h0.data(), d, blk.qkv.w, nullptr, q0.data(), d);
      // kv: [BT, 2*d]
      std::vector<float> kv(size_t(BT) * 2 * d);
      gemm(BT, 2 * d, d, h.data(), d, blk.qkv.w + size_t(d) * d, nullptr,
           kv.data(), 2 * d);

      std::vector<float> attn0(size_t(B) * d);
      parallel_for(B * H, [&](int bh) {
        int b = bh / H, head = bh % H;
        const float *q = q0.data() + size_t(b) * d + head * Dh;
        const float *kvb = kv.data() + size_t(b) * TOKENS * 2 * d;
        float scores[TOKENS];
        float mx = -std::numeric_limits<float>::infinity();
        for (int tk = 0; tk < TOKENS; tk++) {
          const float *k = kvb + tk * 2 * d + head * Dh;
          float s = 0.f;
          for (int i = 0; i < Dh; i++)
            s += q[i] * k[i];
          s *= scale;
          scores[tk] = s;
          if (s > mx)
            mx = s;
        }
        float sum = 0.f;
        for (int tk = 0; tk < TOKENS; tk++) {
          scores[tk] = std::exp(scores[tk] - mx);
          sum += scores[tk];
        }
        float inv = 1.f / sum;
        float *out = attn0.data() + size_t(b) * d + head * Dh;
        std::memset(out, 0, size_t(Dh) * sizeof(float));
        for (int tk = 0; tk < TOKENS; tk++) {
          float w = scores[tk] * inv;
          const float *v = kvb + tk * 2 * d + d + head * Dh;
          for (int i = 0; i < Dh; i++)
            out[i] += w * v[i];
        }
      });

      std::vector<float> c(size_t(B) * d);
      for (int b = 0; b < B; b++)
        std::memcpy(c.data() + size_t(b) * d, x.data() + size_t(b) * TOKENS * d,
                    size_t(d) * sizeof(float));
      gemm(B, d, d, attn0.data(), d, blk.proj.w, nullptr, c.data(), d, true);

      std::vector<float> cn(size_t(B) * d);
      rms_norm_rows(B, c.data(), blk.norm2, cn.data());
      std::vector<float> f0(size_t(B) * 2 * ff), s0(size_t(B) * ff);
      gemm(B, 2 * ff, d, cn.data(), d, blk.w12.w, nullptr, f0.data(), 2 * ff);
      for (int b = 0; b < B; b++) {
        const float *a = f0.data() + size_t(b) * 2 * ff;
        const float *bv = a + ff;
        float *o = s0.data() + size_t(b) * ff;
        for (int i = 0; i < ff; i++)
          o[i] = silu(a[i]) * bv[i];
      }
      gemm(B, d, ff, s0.data(), ff, blk.w3.w, nullptr, c.data(), d, true);

      rms_norm_rows(B, c.data(), final_norm_, cn.data());
      std::vector<float> vl(size_t(B) * 3);
      gemm(B, 3, d, cn.data(), d, value_head_.w, value_head_.b, vl.data(), 3);
      for (int b = 0; b < B; b++) {
        const float *v = vl.data() + size_t(b) * 3;
        float mx = std::max({v[0], v[1], v[2]});
        float e0 = std::exp(v[0] - mx), e1 = std::exp(v[1] - mx),
              e2 = std::exp(v[2] - mx);
        out_value[b] = (e2 - e0) / (e0 + e1 + e2);
      }
      return;
    }

    // Final RMSNorm over all [B, 18, d]
    rms_norm_rows(BT, x.data(), final_norm_, h.data());

    // Value head on cls = h[:, 0]
    std::vector<float> cls(size_t(B) * d);
    for (int b = 0; b < B; b++)
      std::memcpy(cls.data() + size_t(b) * d, h.data() + size_t(b) * TOKENS * d,
                  size_t(d) * sizeof(float));
    gemm(B, 3, d, cls.data(), d, value_head_.w, value_head_.b, out_vlogits, 3);

    // Policy head: q = policy_q([our_active(6), foe_active(12), field(1)])
    std::vector<float> q_in(size_t(B) * 3 * d), q_out(size_t(B) * d);
    std::vector<float> m_in(size_t(B) * 4 * d), s_in(size_t(B) * 5 * d);
    for (int b = 0; b < B; b++) {
      const float *hb = h.data() + size_t(b) * TOKENS * d;
      float *qi = q_in.data() + size_t(b) * 3 * d;
      std::memcpy(qi + 0 * d, hb + 6 * d, size_t(d) * sizeof(float));
      std::memcpy(qi + 1 * d, hb + 12 * d, size_t(d) * sizeof(float));
      std::memcpy(qi + 2 * d, hb + 1 * d, size_t(d) * sizeof(float));
      std::memcpy(m_in.data() + size_t(b) * 4 * d, hb + 2 * d,
                  size_t(4 * d) * sizeof(float));
      std::memcpy(s_in.data() + size_t(b) * 5 * d, hb + 7 * d,
                  size_t(5 * d) * sizeof(float));
    }
    gemm(B, d, 3 * d, q_in.data(), 3 * d, policy_q_.w, nullptr, q_out.data(),
         d);
    std::vector<float> km(size_t(B) * 4 * d), ks(size_t(B) * 5 * d);
    gemm(B * 4, d, d, m_in.data(), d, key_move_.w, nullptr, km.data(), d);
    gemm(B * 5, d, d, s_in.data(), d, key_switch_.w, nullptr, ks.data(), d);

    const float inv_sqrt_d = 1.f / std::sqrt(float(d));
    const float neg_inf = -std::numeric_limits<float>::infinity();
    parallel_for(B, [&](int b) {
      const float *qb = q_out.data() + size_t(b) * d;
      const uint8_t *bl = legal + size_t(b) * ACTIONS;
      float *lo = out_logits + size_t(b) * ACTIONS;
      for (int a = 0; a < 4; a++) {
        if (!bl[a]) {
          lo[a] = neg_inf;
          continue;
        }
        const float *kb = km.data() + (size_t(b) * 4 + a) * d;
        float dot = 0.f;
        for (int i = 0; i < d; i++)
          dot += qb[i] * kb[i];
        lo[a] = dot * inv_sqrt_d;
      }
      for (int a = 0; a < 5; a++) {
        if (!bl[4 + a]) {
          lo[4 + a] = neg_inf;
          continue;
        }
        const float *kb = ks.data() + (size_t(b) * 5 + a) * d;
        float dot = 0.f;
        for (int i = 0; i < d; i++)
          dot += qb[i] * kb[i];
        lo[4 + a] = dot * inv_sqrt_d;
      }
    });
  }
};

#ifndef OAK_RBY5_METAL
inline void MetalDeleter::operator()(MetalBackend *) const {}
inline std::unique_ptr<MetalBackend, MetalDeleter>
make_metal(const Net &, GpuMode, std::string &err) {
  err = "built without Metal support";
  return nullptr;
}
inline std::string metal_device_name(const MetalBackend &) { return "cpu"; }
inline void metal_policy_value(MetalBackend &, int, const uint8_t *,
                               const int16_t *, const uint8_t *, float *,
                               float *, double &) {}
inline void metal_value_only(MetalBackend &, int, const uint8_t *,
                             const int16_t *, const uint8_t *, float *,
                             double &) {}
inline void metal_sample_actions(MetalBackend &, int, const uint8_t *,
                                 const int16_t *, const uint8_t *, uint64_t,
                                 float, float, uint8_t *, double &) {}
#endif

} // namespace NN::Rby5
