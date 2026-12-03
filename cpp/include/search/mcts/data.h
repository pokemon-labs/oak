#pragma once

#include <libpkmn/data.h>
#include <nn/ffn/cache.h>
#include <nn/ffn/network.h>
#include <search/mcts/bandit/exp3.h>
#include <search/mcts/bandit/pexp3.h>
#include <search/mcts/bandit/pucb.h>
#include <search/mcts/bandit/regret-matching.h>
#include <search/mcts/bandit/ucb.h>
#include <search/mcts/bandit/ucb1.h>
#include <search/mcts/mcts.h>
#include <util/file-lock.h>
#include <util/strings.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <thread>
#include <variant>

namespace Search {

struct Eval {
  using Variant = std::variant<MCTS::MonteCarlo, PokeEngine::Eval,
                               std::shared_ptr<NN::Battle::NetworkBase>>;
  Variant data;
  template <class T, class... Args>
  Eval(std::in_place_type_t<T>, Args &&...args)
      : data(std::in_place_type<T>, std::forward<Args>(args)...) {}

  bool is_network() const noexcept {
    return std::holds_alternative<std::shared_ptr<NN::Battle::NetworkBase>>(
        data);
  }
};

class Network : public Eval {
public:
  using T = std::shared_ptr<NN::Battle::NetworkBase>;
  Network(int act = 1) : Eval(std::in_place_type<T>) {
    switch (static_cast<NN::Activation>(act)) {
    case NN::Activation::relu: {
      this->data = std::make_shared<NN::Battle::Network>();
      return;
    }
    case NN::Activation::clamp: {
      this->data = std::make_shared<NN::Battle::NetworkClamped>();
      return;
    }
    default: {
      throw std::runtime_error{"Invalid activation."};
    }
    }
  }
  Network(const Eval &eval) : Eval{std::in_place_type<T>} {
    if (std::holds_alternative<T>(eval.data)) {
      data = eval.data;
    } else {
      throw std::runtime_error{"Invalid Eval cast"};
    }
  }
  auto &get() { return std::get<T>(this->data); }
  const auto &get() const { return std::get<T>(this->data); }

  void zero_initialize() { data = std::make_shared<NN::Battle::Network>(); }

  bool read_parameters(const std::string &path) {
    auto [guard, file] = FileLock::try_open_file(path);
    struct Header {
      uint8_t bytes[8];
    };
    const auto read_params = [&](auto &network) -> bool {
      network->pokemon_net.read_parameters(file);
      network->active_net.read_parameters(file);
      network->moves_net.read_parameters(file);
      network->main_net_float()->read_parameters(file);
      if (file.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error{"Agent: trailing data in parameter file: " +
                                 path};
      }
      this->data = network;
      return true;
    };
    Header header{};
    static_assert(sizeof(header) == 8);
    file.read(reinterpret_cast<char *>(&header), 8);
    using NN::Activation;
    const auto activation = static_cast<Activation>(header.bytes[0] + 1);
    if (activation == Activation::clamp) {
      auto network = std::make_shared<NN::Battle::NetworkClamped>();
      return read_params(network);
    } else if (activation == Activation::relu) {
      auto network = std::make_shared<NN::Battle::Network>();
      return read_params(network);
    } else {
      throw std::runtime_error{"Agent: could not parse header at: " + path};
      return false;
    }
  }

  bool quantize() {
    auto network = get();
    if (auto net = std::dynamic_pointer_cast<NN::Battle::Network>(network)) {
      throw std::runtime_error{
          "Attempting to quantize a network with non clamped activations."};
      return false;
    } else if (auto net = std::dynamic_pointer_cast<NN::Battle::NetworkClamped>(
                   network)) {
      const auto [in, h, p, v] = network->shape();
      auto *m = network->main_net_float();
      auto q = NN::Battle::visit_quantized_network(in, h, p, v, [m](auto &net) {
        net.main_net.try_copy_parameters(*m);
      });
      if (!q) {
        throw std::runtime_error{"Network with that shape is not quantizable."};
      }
      q->pokemon_net = network->pokemon_net;
      q->active_net = network->active_net;
      q->moves_net = network->moves_net;
      this->data = q;
      return true;
    } else if (network->main_net_float() == nullptr) {
      return true;
    } else {
      assert(false);
    }
    return false;
  }
  bool is_quantized() const { return get()->main_net_float() == nullptr; }
};

class MonteCarlo : public Eval {
public:
  using T = MCTS::MonteCarlo;
  MonteCarlo() : Eval{std::in_place_type<T>} {}
  MonteCarlo(const Eval &eval) : Eval{std::in_place_type<T>} {
    if (std::holds_alternative<T>(eval.data)) {
      data = eval.data;
    } else {
      throw std::runtime_error{"Invalid Eval cast"};
    }
  }
  auto &get() { return std::get<T>(this->data); }
  const auto &get() const { return std::get<T>(this->data); }
  bool &forbid_switches() { return get().forbid_switches; }
  const bool &forbid_switches() const { return get().forbid_switches; }
  bool &forbid_status() { return get().forbid_status; }
  const bool &forbid_status() const { return get().forbid_status; }
};

class PokeEngine : public Eval {
public:
  using T = ::PokeEngine::Eval;
  PokeEngine() : Eval{std::in_place_type<T>} {}
  PokeEngine(const Eval &eval) : Eval{std::in_place_type<T>} {
    if (std::holds_alternative<T>(eval.data)) {
      data = eval.data;
    } else {
      throw std::runtime_error{"Invalid Eval cast"};
    }
  }
  auto &get() { return std::get<T>(this->data); }
  const auto &get() const { return std::get<T>(this->data); }
};

struct Heap {
  template <typename... T>
  using NodeVariantT = std::variant<std::monostate, MCTS::Node<T>...>;
  template <typename... T>
  using MatrixUCBNodeVariantT =
      std::variant<std::monostate, MCTS::MatrixUCBNode<T>...>;
  template <typename... T>
  using TableVariantT = std::variant<std::monostate, MCTS::Table<T>...>;

  using NodeVariant =
      NodeVariantT<MCTS::Exp3, MCTS::PExp3, MCTS::UCB, MCTS::PUCB, MCTS::UCB1,
                   MCTS::RegretMatching>;
  using MatrixUCBNodeVariant =
      MatrixUCBNodeVariantT<MCTS::Exp3, MCTS::PExp3, MCTS::UCB, MCTS::PUCB,
                            MCTS::UCB1, MCTS::RegretMatching>;
  using TableVariant =
      TableVariantT<MCTS::Exp3, MCTS::PExp3, MCTS::UCB, MCTS::PUCB, MCTS::UCB1,
                    MCTS::RegretMatching>;

  using Variant = std::variant<NodeVariant, MatrixUCBNodeVariant, TableVariant>;
  Variant data;

  template <class T, class... Args>
  Heap(std::in_place_type_t<T>, Args &&...args)
      : data(std::in_place_type<T>, std::forward<Args>(args)...) {}

  void reset() {
    std::visit([](auto &v) { v = std::monostate{}; }, data);
  }
};

class Node : public Heap {
public:
  Node() : Heap{std::in_place_type<Heap::NodeVariant>} {}

  bool update(uint8_t i, uint8_t j, const MCTS::Obs &obs) {
    const auto lambda = [&](auto &node) {
      using T = std::remove_cvref_t<decltype(node)>;
      if constexpr (std::is_same_v<T, std::monostate>) {
        return false;
      } else {
        if (auto child = node.children.find({i, j, obs});
            child == node.children.end()) {
          node = {};
          return false;
        } else {
          auto next = std::move(child->second);
          node = std::move(next);
          return true;
        }
      }
    };
    return std::visit(lambda, std::get<Heap::NodeVariant>(this->data));
  }
};

class MatrixUCBNode : public Heap {
public:
  MatrixUCBNode() : Heap{std::in_place_type<Heap::MatrixUCBNodeVariant>} {}
  // bool update(uint8_t i, uint8_t j, const MCTS::Obs &obs) {
  //   const auto lambda = [&](auto &node) {
  //     using T = std::remove_cvref_t<decltype(node)>;
  //     if constexpr (std::is_same_v<T, std::monostate>) {
  //       return false;
  //     } else {
  //       if (auto child = node.children.find({i, j, obs});
  //           child == node.children.end()) {
  //         node = {};
  //         return false;
  //       } else {
  //         std::swap(node, child->second);
  //         return true;
  //       }
  //     }
  //   };
  //   return std::visit(lambda, std::get<Heap::NodeVariant>(this->data));
  // }
};

class Table : public Heap {
public:
  Table() : Heap{std::in_place_type<Heap::TableVariant>} {}
};

struct Bandit {
  template <typename... T> using VariantT = std::variant<T...>;
  using Variant = VariantT<MCTS::Exp3, MCTS::PExp3, MCTS::UCB, MCTS::PUCB,
                           MCTS::UCB1, MCTS::RegretMatching>;
  Variant data;
  Bandit() = default;
  template <class T, class... Args>
  Bandit(std::in_place_type_t<T>, Args &&...args)
      : data(std::in_place_type<T>, std::forward<Args>(args)...) {}
  virtual ~Bandit() = default;
};

class Exp3 : public Bandit {
public:
  Exp3(float lr, float exploration)
      : Bandit{std::in_place_type<MCTS::Exp3>, lr, exploration} {}
};
class PExp3 : public Bandit {
public:
  PExp3(float lr, float exploration, float temp)
      : Bandit{std::in_place_type<MCTS::PExp3>, lr, exploration, temp} {}
};
class UCB : public Bandit {
public:
  UCB(float c) : Bandit{std::in_place_type<MCTS::UCB>, c} {}
};
class PUCB : public Bandit {
public:
  PUCB(float c) : Bandit{std::in_place_type<MCTS::PUCB>, c} {}
};
class UCB1 : public Bandit {
public:
  UCB1(float c) : Bandit{std::in_place_type<MCTS::UCB1>, c} {}
};
class RegretMatching : public Bandit {
public:
  RegretMatching(float exploration)
      : Bandit{std::in_place_type<MCTS::RegretMatching>, exploration} {}
};
struct MatrixUCB : public Bandit {
  float c;
  uint32_t interval;
  uint32_t grow;
  int discretize_factor;
  float old_weight;
  Nash::MatrixUCBSolver solver;
  MatrixUCB(const Bandit &params, float c, uint32_t interval = 1,
            uint32_t grow = 0, int discretize_factor = 256,
            float old_weight = 0,
            Nash::MatrixUCBSolver solver = Nash::MatrixUCBSolver::Legacy)
      : c{c}, interval{interval}, grow{grow},
        discretize_factor{discretize_factor}, old_weight{old_weight},
        solver{solver} {
    if (interval == 0) {
      throw std::runtime_error{"matrix-ucb: INTERVAL must be > 0"};
    }
    if (discretize_factor <= 0) {
      throw std::runtime_error{"matrix-ucb: DISCRETIZE_FACTOR must be > 0"};
    }
    this->data = params.data;
  }
};

// Budget

struct Budget {
  using Variant = std::variant<size_t, std::chrono::milliseconds, bool *>;
  Variant data;
  template <class T, class... Args>
  Budget(std::in_place_type_t<T>, Args &&...args)
      : data(std::in_place_type<T>, std::forward<Args>(args)...) {}
};

class Flag : public Budget {
public:
  explicit Flag(bool *flag) : Budget{std::in_place_type<bool *>, flag} {
    if (!flag) {
      throw std::invalid_argument{"Search::Flag requires a non-null pointer"};
    }
  }
  bool &value() { return *std::get<bool *>(this->data); }
};

class Iterations : public Budget {
public:
  Iterations(size_t i) : Budget{std::in_place_type<size_t>, i} {}
};

class Duration : public Budget {
public:
  Duration(size_t ms)
      : Budget{std::in_place_type<std::chrono::milliseconds>, ms} {}
};

class SideCache {
public:
  template <typename T> using Cache = NN::Battle::SideCache<T>;
  template <typename... T> using VariantT = std::variant<Cache<T>...>;
  using Variant = VariantT<float, uint8_t>;
  Variant data;

  bool is_quantized() const { return std::get_if<Cache<uint8_t>>(&data); }
  void quantize(std::shared_ptr<NN::Battle::NetworkBase> network) {
    if (!this->is_quantized()) {
      const auto &net = network.get();
      auto quantized = NN::Battle::quantize_cache(
          std::get<Cache<float>>(data), net->pokemon_out_dim(),
          net->active_out_dim(), net->moves_out_dim());
      data = std::move(quantized);
    }
  }
  void precompute(std::shared_ptr<NN::Battle::NetworkBase> network,
                  const ::PKMN::Side &side, uint8_t index) {
    const auto precompute = [&](auto &net) {
      using Network = typename std::remove_cvref_t<decltype(net)>;
      constexpr auto activation = Network::act;
      if (std::holds_alternative<NN::Battle::SideCache<float>>(this->data)) {
        auto &c = std::get<NN::Battle::SideCache<float>>(this->data);
        c.precompute<activation>(net, side, index);
      } else {
        auto &c = std::get<NN::Battle::SideCache<uint8_t>>(this->data);
        c.precompute<activation>(net, side, index);
      }
    };
    NN::Battle::visit_network(network, precompute);
  }
};

namespace Parse {

inline Eval eval(const std::string &s, bool quantize) {
  if (s == "mc" || s == "montecarlo") {
    return MonteCarlo{};
  }
  if (s == "fp") {
    return PokeEngine{};
  }
  Network network{};
  if (!network.read_parameters(s)) {
    throw std::runtime_error{"Parse::eval: could not read parameters at: " + s};
  }
  if (quantize) {
    network.quantize();
  }
  return network;
}

inline std::vector<std::string> split_dash_params(const std::string &s) {
  std::vector<std::string> tokens;
  std::string cur;
  for (size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    if (c == '-') {
      const bool is_exp_sign =
          cur.size() >= 2 && (cur.back() == 'e' || cur.back() == 'E') &&
          (std::isdigit(static_cast<unsigned char>(cur[cur.size() - 2])) ||
           cur[cur.size() - 2] == '.');
      const bool is_unary_minus = cur.empty() && !tokens.empty();
      if (!is_exp_sign && !is_unary_minus) {
        tokens.push_back(std::move(cur));
        cur.clear();
        continue;
      }
    }
    cur.push_back(c);
  }
  tokens.push_back(std::move(cur));
  return tokens;
}

inline Bandit bandit(const std::string &s) {
  const auto bandit_split = split_dash_params(s);
  if (bandit_split.size() < 2) {
    throw std::runtime_error{"Could not parse bandit string: " + s};
  }

  const auto &name = bandit_split[0];
  const float c_or_lr = std::stof(bandit_split[1]);

  if (name == "ucb") {
    return UCB{c_or_lr};
  } else if (name == "ucb1") {
    return UCB1{c_or_lr};
  } else if (name == "pucb") {
    return PUCB{c_or_lr};
  } else if (name == "rm") {
    return RegretMatching{c_or_lr};
  }
  float exploration = .05f;
  float temp = 1.0f;
  if (bandit_split.size() >= 3) {
    exploration = std::stof(bandit_split[2]);
  }
  if (bandit_split.size() >= 4) {
    temp = std::stof(bandit_split[3]);
  }
  if (name == "exp3") {
    return Exp3{c_or_lr, exploration};
  } else if (name == "pexp3") {
    return PExp3{c_or_lr, exploration, temp};
  } else {
    throw std::runtime_error{"Could not parse bandit string: " + name};
  }
}

inline MatrixUCB matrix_ucb(const Bandit &params, const std::string &s) {
  const auto split = split_dash_params(s);
  if (split.size() < 3) {
    throw std::runtime_error{
        "matrix-ucb: "
        "C-INTERVAL-GROW(-OLD_WEIGHT(-DISCRETIZE_FACTOR(-SOLVER)))"};
  }
  float c = std::stof(split[0]);
  uint32_t interval = std::stoull(split[1]);
  uint32_t grow = std::stoull(split[2]);
  if (interval == 0) {
    throw std::runtime_error{"matrix-ucb: INTERVAL must be > 0"};
  }
  float old_weight = 0;
  if (split.size() > 3) {
    old_weight = std::stof(split[3]);
  }
  if (!(old_weight >= 0 && old_weight < 1)) {
    throw std::runtime_error{"matrix-ucb: OLD_WEIGHT must be in [0, 1)"};
  }
  int discretize_factor = 256;
  if (split.size() > 4) {
    discretize_factor = std::stoi(split[4]);
  }
  if (discretize_factor <= 0) {
    throw std::runtime_error{"matrix-ucb: DISCRETIZE_FACTOR must be > 0"};
  }
  auto solver = Nash::MatrixUCBSolver::Legacy;
  if (split.size() > 5) {
    solver = Nash::parse_matrix_ucb_solver(split[5]);
  }
  return MatrixUCB{params,     c,     interval, grow, discretize_factor,
                   old_weight, solver};
}

inline Heap heap(const Bandit &bandit) {
  const auto *matrix_ucb_params =
      dynamic_cast<const Search::MatrixUCB *>(&bandit);
  if (matrix_ucb_params) {
    return MatrixUCBNode{};
  } else {
    return Node{};
  }
}

inline Budget budget(const std::string &s) {
  const auto pos = s.find_first_not_of("0123456789");
  const size_t number = std::stoull(s.substr(0, pos));
  const std::string unit = (pos == std::string::npos) ? "" : s.substr(pos);
  if (unit.empty()) {
    return Iterations{number};
  } else if (unit == "ms" || unit == "millisec" || unit == "milliseconds") {
    return Budget{std::in_place_type<std::chrono::milliseconds>,
                  std::chrono::milliseconds{number}};
  } else if (unit == "s" || unit == "sec" || unit == "seconds") {
    return Budget{std::in_place_type<std::chrono::milliseconds>,
                  std::chrono::milliseconds{number * 1000}};
  } else {
    throw std::runtime_error{"Invalid search duration specification: " + s};
  }
}

inline MCTS::RuntimeOptions options(const std::string &s) {
  const auto split = ::Parse::split(s, '-');
  uint32_t max_depth = 0;
  uint32_t rollout_depth = 0;
  float rollout_temp = 1;
  if (split.size() > 0) {
    max_depth = std::stoul(split[0]);
  }
  if (split.size() > 1) {
    rollout_depth = std::stoul(split[1]);
  }
  if (split.size() > 2) {
    rollout_temp = std::stof(split[2]);
  }
  return {max_depth, rollout_depth, rollout_temp};
}
} // namespace Parse

} // namespace Search