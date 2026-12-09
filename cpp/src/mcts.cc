#include <libpkmn/client.h>
#include <libpkmn/log.h>
#include <libpkmn/pkmn.h>
#include <nn/ffn/network.h>
#include <py/battle/frames.h>
#include <py/battle/output-buffer.h>
#include <py/libpkmn/data.h>
#include <search/mcts/bandit/exp3.h>
#include <search/mcts/bandit/pexp3.h>
#include <search/mcts/bandit/pucb.h>
#include <search/mcts/bandit/regret-matching.h>
#include <search/mcts/bandit/ucb.h>
#include <search/mcts/bandit/ucb1.h>
#include <search/mcts/data.h>
#include <search/mcts/mcts.h>
#include <util/cache-pool.h>
#include <util/policy.h>
#include <util/random.h>
#include <util/strings.h>

#include <pybind11/chrono.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <pkmn.h>

#include <chrono>
#include <fstream>
#include <memory>
#include <string_view>
#include <variant>

// budget
// #define NO_ITERATION
// #define NO_DURATION
// #define NO_FLAG

// evals
// #define NO_MONTE_CARLO
// #define NO_POKE_ENGINE
// #define NO_NETWORK

// bandits
// #define NO_UCB
#define NO_UCB1
// #define NO_PUCB
// #define NO_EXP3
// #define NO_PEXP3
// #define NO_REGRET_MATCHING
// matrix ucb
// #define NO_MATRIX_UCB

// heap
// #define NO_NODE
#define NO_TABLE

namespace RuntimeSearch {

MCTS::Output run(mt19937 &device, const pkmn_gen1_battle &battle,
                 const pkmn_gen1_chance_durations &durations,
                 const Search::Budget &budget, const Search::Bandit &params,
                 Search::Heap &heap, Search::Eval &eval,
                 MCTS::Output output = {}, MCTS::RuntimeOptions options = {},
                 Search::SideCache *p1_cache_ptr = nullptr,
                 Search::SideCache *p2_cache_ptr = nullptr) {

  MCTS::Input input{battle, durations, PKMN::result(battle)};

  const auto parse_eval = [&](const auto dur, const auto &params, auto &heap) {
    MCTS::Search s{};
    if (false) {
    }
#ifndef NO_NETWORK
    else if (auto *ptr = std::get_if<std::shared_ptr<NN::Battle::NetworkBase>>(
                 &eval.data)) {
      auto network_search = [&](auto &net) {
        using output_type = std::remove_cvref_t<decltype(net)>::T;
        constexpr auto activation = std::remove_cvref_t<decltype(net)>::act;

        const bool has_caches = p1_cache_ptr && p2_cache_ptr;
        if (has_caches) {
          if constexpr (std::is_same_v<output_type, float>) {
            auto &p1_cache =
                std::get<Search::SideCache::Cache<float>>(p1_cache_ptr->data);
            auto &p2_cache =
                std::get<Search::SideCache::Cache<float>>(p2_cache_ptr->data);
            output = s.run(device, dur, params, heap, net, input, output,
                           options, p1_cache, p2_cache);
          } else {
            auto &p1_cache =
                std::get<Search::SideCache::Cache<uint8_t>>(p1_cache_ptr->data);
            auto &p2_cache =
                std::get<Search::SideCache::Cache<uint8_t>>(p2_cache_ptr->data);
            output = s.run(device, dur, params, heap, net, input, output,
                           options, p1_cache, p2_cache);
          }
        } else {
          output =
              s.run(device, dur, params, heap, net, input, output, options);
          // throw std::runtime_error{"Network search must use caches."};
        }
      };
      auto net = *ptr; // shared ptr to base
      NN::Battle::visit_network(net, network_search);
      return output;
    }
#endif
    else {
      if constexpr (MCTS::is_contextual_bandit<decltype(MCTS::get_bandit_params(
                        params))>) {
        throw std::runtime_error{"Contextual bandits must use network eval"};
        return output;
      } else {
        if (false) {
        }
#ifndef NO_MONTE_CARLO
        else if (auto *ptr = std::get_if<MCTS::MonteCarlo>(&eval.data)) {
          return s.run(device, dur, params, heap, *ptr, input, output, options);
        }
#endif
#ifndef NO_POKE_ENGINE
        else if (auto *ptr = std::get_if<PokeEngine::Eval>(&eval.data)) {
          return s.run(device, dur, params, heap, *ptr, input, output, options);
        }
#endif
        else {
          throw std::runtime_error{"Invalid Eval"};
          return output;
        }
      }
    }
  };

  const auto parse_heap = [&](auto dur, auto params) {
    constexpr bool is_matrix_ucb = []() {
      if constexpr (requires { params.bandit; }) {
        return true;
      } else {
        return false;
      }
    }();
    auto bandit = [is_matrix_ucb](auto params) {
      if constexpr (is_matrix_ucb) {
        return params.bandit;
      } else {
        return params;
      }
    }(params);
    using Bandit = std::remove_cvref_t<decltype(bandit)>;
    using Node = MCTS::Node<Bandit>;
    using MatrixUCBNode = MCTS::MatrixUCBNode<Bandit>;
    using Table = MCTS::Table<Bandit>;
    auto *data = &heap.data;
    if (false) {
      // TODO yolo'd the constexpr below and don't understand it
    } else if constexpr (is_matrix_ucb) {
      auto *ptr = std::get_if<Search::Heap::MatrixUCBNodeVariant>(data);
      if (!ptr) {
        throw std::runtime_error{"MatrixUCB parse error"};
      }
      auto &mucb_node_variant = *ptr;
      if (std::holds_alternative<std::monostate>(mucb_node_variant)) {
        mucb_node_variant = MatrixUCBNode{};
      }
      if (std::holds_alternative<MatrixUCBNode>(mucb_node_variant)) {
        return parse_eval(dur, params,
                          std::get<MatrixUCBNode>(mucb_node_variant));
      } else {
        throw std::runtime_error{
            "MatrixUCBNode exists but does not match bandit"};
        return output;
      }
    }
#ifndef NO_NODE
    else if (auto *ptr = std::get_if<Search::Heap::NodeVariant>(data)) {
      auto &node_variant = *ptr;
      if (std::holds_alternative<std::monostate>(node_variant)) {
        node_variant = Node{};
      }
      if (std::holds_alternative<Node>(node_variant)) {
        return parse_eval(dur, params, std::get<Node>(node_variant));
      } else {
        throw std::runtime_error{"Node exists but does not match bandit"};
        return output;
      }
#endif
#ifndef NO_TABLE
    } else if (auto *ptr = std::get_if<Search::Heap::TableVariant>(data)) {
      auto &table_variant = *ptr;
      if (std::holds_alternative<std::monostate>(table_variant)) {
        table_variant = Table{};
      }
      if (std::holds_alternative<Table>(table_variant)) {
        return parse_eval(dur, params, std::get<Table>(table_variant));
      } else {
        throw std::runtime_error{"Node exists but does not match bandit"};
        return output;
      }
#endif
      // } else if () {

    } else {
      throw std::runtime_error{"Invalid heap"};
      return output;
    }
  };

  const auto parse_matrix_ucb_params = [&](auto dur, auto bandit) {
    const auto *matrix_ucb_params =
        dynamic_cast<const Search::MatrixUCB *>(&params);
    if (false) {
    }
#ifndef NO_MATRIX_UCB
    else if (matrix_ucb_params) {
      auto matrix_ucb =
          MCTS::MatrixUCBParams<std::remove_cvref_t<decltype(bandit)>>{};
      matrix_ucb.bandit = bandit;
      matrix_ucb.c = matrix_ucb_params->c;
      matrix_ucb.interval = matrix_ucb_params->interval;
      matrix_ucb.grow = matrix_ucb_params->grow;
      matrix_ucb.discretize_factor = matrix_ucb_params->discretize_factor;
      matrix_ucb.old_weight = matrix_ucb_params->old_weight;
      matrix_ucb.solver = matrix_ucb_params->solver;
      return parse_heap(dur, matrix_ucb);
    }
#endif
    else {
      return parse_heap(dur, bandit);
    }
  };

  const auto parse_bandit = [&](auto dur) {
    const auto *data = &params.data;
    if (false) {
#ifndef NO_EXP3
    } else if (auto *ptr = std::get_if<MCTS::Exp3>(data)) {
      return parse_matrix_ucb_params(dur, *ptr);
#endif
#ifndef NO_PEXP3
    } else if (auto *ptr = std::get_if<MCTS::PExp3>(data)) {
      return parse_matrix_ucb_params(dur, *ptr);
#endif
#ifndef NO_UCB
    } else if (auto *ptr = std::get_if<MCTS::UCB>(data)) {
      return parse_matrix_ucb_params(dur, *ptr);
#endif
#ifndef NO_PUCB
    } else if (auto *ptr = std::get_if<MCTS::PUCB>(data)) {
      return parse_matrix_ucb_params(dur, *ptr);
#endif
#ifndef NO_UCB1
    } else if (auto *ptr = std::get_if<MCTS::UCB1>(data)) {
      return parse_matrix_ucb_params(dur, *ptr);
#endif
#ifndef NO_REGRET_MATCHING
    } else if (auto *ptr = std::get_if<MCTS::RegretMatching>(data)) {
      return parse_matrix_ucb_params(dur, *ptr);
#endif
    } else {
      throw std::runtime_error{"Invalid bandit"};
      return output;
    }
  };

  const auto parse_budget_and_search = [&]() {
    if (false) {
    }
#ifndef NO_FLAG
    else if (auto *ptr = std::get_if<bool *>(&budget.data)) {
      return parse_bandit(*ptr);
    }
#endif
#ifndef NO_ITERATION
    else if (auto *ptr = std::get_if<size_t>(&budget.data)) {
      return parse_bandit(*ptr);
    }
#endif
#ifndef NO_DURATION
    else if (auto *ptr = std::get_if<std::chrono::milliseconds>(&budget.data)) {
      return parse_bandit(*ptr);
    }
#endif
    else {
      throw std::runtime_error("Invalid search budget.");
      return output;
    }
  };

  return parse_budget_and_search();
}

} // namespace RuntimeSearch

namespace {

Py::Battle::OutputBuffer cpp_inference(const Py::Battle::Frames &battle_frames,
                                       Search::Network &network,
                                       Search::SideCache *p1_cache,
                                       Search::SideCache *p2_cache) {
  auto net = network.get();
  if (!net) {
    throw std::runtime_error{"cpp_inference: network is null"};
  }

  Py::Battle::OutputBuffer buffer{battle_frames.size, net->pokemon_out_dim(),
                                  net->active_out_dim(), net->moves_out_dim()};
  if (battle_frames.size == 0) {
    return buffer;
  }

  mt19937 device{std::random_device{}()};

  auto *value = buffer.value.mutable_data();
  auto *p1_logit = buffer.policy_logit.mutable_data();
  auto *p2_logit = buffer.policy_logit.mutable_data() + 9;
  auto *p1_policy = buffer.policy.mutable_data();
  auto *p2_policy = buffer.policy.mutable_data() + 9;
  const auto *battle_ptr = battle_frames.battle.data();
  const auto *durations_ptr = battle_frames.durations.data();

  auto *p1_side = buffer.sides.mutable_data();
  auto *p2_side = buffer.sides.mutable_data() + buffer.side_out_dim;

  // This is only used to populate the `sides` tensor. The value/policy do not
  // use this embedding and will use the cache if provided.
  const auto write_battle_embedding =
      [&]<int act>(const pkmn_gen1_battle &battle,
                   const pkmn_gen1_chance_durations &durations) {
        constexpr auto activation = static_cast<NN::Activation>(act);
        NN::Battle::write_side_embedding<float, activation, false>(
            p1_side, PKMN::view(battle).sides[0], PKMN::view(durations).get(0),
            *net);
        NN::Battle::write_side_embedding<float, activation, false>(
            p2_side, PKMN::view(battle).sides[1], PKMN::view(durations).get(1),
            *net);
      };

  for (size_t i = 0; i < battle_frames.size; ++i) {
    pkmn_gen1_battle battle{};
    pkmn_gen1_chance_durations durations{};
    std::memcpy(&battle, battle_ptr, sizeof(pkmn_gen1_battle));
    std::memcpy(&durations, durations_ptr, sizeof(pkmn_gen1_chance_durations));

    auto heap = Search::Node{};
    const auto output = RuntimeSearch::run(
        device, battle, durations, Search::Iterations{0}, Search::PUCB{1.0},
        heap, network, MCTS::Output{}, {}, p1_cache, p2_cache);
    *value = output.initial_value;

    switch (net->activation_type()) {
    case 1:
      write_battle_embedding.operator()<1>(battle, durations);
      break;
    case 2:
      write_battle_embedding.operator()<2>(battle, durations);
      break;
    case 3:
      write_battle_embedding.operator()<3>(battle, durations);
      break;
    default:
      throw std::runtime_error{"cpp_inference: unknown activation type"};
    }

    std::copy_n(output.p1.logit.data(), output.p1.k, p1_logit);
    std::copy_n(output.p2.logit.data(), output.p2.k, p2_logit);
    std::copy_n(output.p1.prior.data(), output.p1.k, p1_policy);
    std::copy_n(output.p2.prior.data(), output.p2.k, p2_policy);

    value += 1;
    p1_logit += 18;
    p2_logit += 18;
    p1_policy += 18;
    p2_policy += 18;
    battle_ptr += sizeof(pkmn_gen1_battle);
    durations_ptr += sizeof(pkmn_gen1_chance_durations);
    p1_side += 2 * buffer.side_out_dim;
    p2_side += 2 * buffer.side_out_dim;
  }

  return buffer;
}

// Invokes F(name, affine_layer) for every float Affine<> layer in a
// NetworkBase: the three embedding nets (each 2 layers) plus MainNet's 8
// layers. Throws for quantized networks, which have no float layers/no
// Affine<float> storage to view. Order of iteration is stable and is the
// order used by write_parameters() below, matching
// Search::Network::read_parameters()'s on-disk layer order.
void for_each_float_layer(NN::Battle::NetworkBase &network, const auto &F) {
  auto *main = network.main_net_float();
  if (!main) {
    throw std::runtime_error{
        "Network: no float layers to expose (network is quantized)."};
  }
  F("pokemon_net.fc0", network.pokemon_net.layer<0>());
  F("pokemon_net.fc1", network.pokemon_net.layer<1>());
  F("active_net.fc0", network.active_net.layer<0>());
  F("active_net.fc1", network.active_net.layer<1>());
  F("moves_net.fc0", network.moves_net.layer<0>());
  F("moves_net.fc1", network.moves_net.layer<1>());
  F("main_net.fc0", main->fc0);
  F("main_net.fc1", main->fc1);
  F("main_net.value_fc2", main->value_fc2);
  F("main_net.value_fc3", main->value_fc3);
  F("main_net.p1_policy_fc2", main->p1_policy_fc2);
  F("main_net.p1_policy_fc3", main->p1_policy_fc3);
  F("main_net.p2_policy_fc2", main->p2_policy_fc2);
  F("main_net.p2_policy_fc3", main->p2_policy_fc3);
}

// Small FNV-1a byte hash. Deterministic across runs/platforms (unlike
// std::hash<string_view>, which is only guaranteed stable within a single
// process), but NOT the same algorithm as oak.torch's Python-side
// hash_bytes() (blake2b) -- this is for cheap local integrity/diffing
// checks (e.g. "did read_parameters round-trip correctly"), not for
// comparing against hashes computed on the old torch.py path.
uint64_t fnv1a(std::string_view bytes, uint64_t h = 0xcbf29ce484222325ULL) {
  for (const unsigned char byte : bytes) {
    h ^= byte;
    h *= 0x100000001b3ULL;
  }
  return h;
}

} // namespace

namespace py = pybind11;
using namespace ::PKMN::Data;
using namespace Py::PKMN;
using namespace Search;

PYBIND11_MODULE(mcts, m) {
  py::module_::import("oak");

  // Heap
  py::class_<Heap>(m, "Heap").def("reset", &Heap::reset,
                                  py::call_guard<py::gil_scoped_release>());
  py::class_<Node, Heap>(m, "Node").def(py::init<>());
  py::class_<Table, Heap>(m, "Table").def(py::init<>());
  py::class_<MatrixUCBNode, Heap>(m, "MatrixUCBNode").def(py::init<>());

  // Eval
  py::class_<Eval>(m, "Eval").def("is_network", &Eval::is_network);
  py::class_<Search::PokeEngine, Eval>(m, "PokeEngine")
      .def(py::init<>())
      .def(py::init<Eval>(), py::arg("eval"));
  py::class_<MonteCarlo, Eval>(m, "MonteCarlo")
      .def(py::init<>())
      .def(py::init<Eval>(), py::arg("eval"));
  py::class_<Network, Eval>(m, "Network")
      .def(py::init<int>(), py::arg("activation") = 1)
      .def(py::init<Eval>(), py::arg("eval"))
      .def("read_parameters", &Network::read_parameters, py::arg("path"),
           py::call_guard<py::gil_scoped_release>())
      .def(
          "resize",
          [](Network &net, uint32_t ph, uint32_t po, uint32_t ah, uint32_t ao,
             uint32_t mh, uint32_t mo, uint32_t h, uint32_t policy,
             uint32_t value) {
            auto network = net.get();
            network->resize(ph, po, ah, ao, mh, mo, h, policy, value);
          },
          py::arg("pokemon_hidden"), py::arg("pokemon_out"),
          py::arg("active_hidden"), py::arg("active_out"),
          py::arg("moves_hidden"), py::arg("moves_out"), py::arg("main_hidden"),
          py::arg("policy_hidden"), py::arg("value_hidden"))
      .def(
          "initialize",
          [](Network &net, uint64_t seed) {
            auto network = net.get();
            mt19937 device{seed};
            network->initialize(device);
          },
          py::arg("seed"))
      .def("activation",
           [](const Network &network) -> int {
             return network.get()->activation_type();
           })
      .def("quantize", &Network::quantize,
           py::call_guard<py::gil_scoped_release>())
      .def(
          "forward_side",
          [](Network &net, const Py::PKMN::SideProxy &side,
             const Py::PKMN::DurationProxy &duration,
             std::optional<std::reference_wrapper<SideCache>> cache)
              -> py::array {
            auto network = net.get();
            py::array result;
            const auto write_embedding = [&](auto &net) {
              using Network = typename std::remove_cvref_t<decltype(net)>;
              using T = Network::T;
              constexpr auto activation = Network::act;

              const auto dim = net.side_embedding_dim();
              py::array_t<T> arr(static_cast<py::ssize_t>(dim));
              T *embedding = arr.mutable_data();
              if (cache) {
                auto &side_cache =
                    std::get<NN::Battle::SideCache<T>>(cache->get().data);
                NN::Battle::write_side_embedding<T, activation, false>(
                    embedding, *side.p, *duration.p, net, side_cache);
              } else {
                NN::Battle::write_side_embedding<T, activation, false>(
                    embedding, *side.p, *duration.p, net);
              }
              result = std::move(arr);
            };
            NN::Battle::visit_network(network, write_embedding);
            return result;
          },
          py::arg("side"), py::arg("duration"), py::arg("cache") = std::nullopt)
      .def(
          "write_parameters",
          [](Network &net, const std::string &path) {
            auto network = net.get();
            if (!network->main_net_float()) {
              throw std::runtime_error{
                  "write_parameters: cannot serialize a quantized network."};
            }
            std::ofstream file(path, std::ios::binary);
            if (!file) {
              throw std::runtime_error{"write_parameters: could not open '" +
                                       path + "'"};
            }
            uint8_t header[8] = {};
            // Mirrors Network::read_parameters()'s header parsing
            // (py/search/data.h): byte 0 is 0 for relu, 1 for clamp.
            // Bytes 1-7 are reserved/unused there too.
            header[0] =
                dynamic_cast<NN::Battle::NetworkClamped *>(network.get()) ? 1
                                                                          : 0;
            file.write(reinterpret_cast<const char *>(header), sizeof(header));
            for_each_float_layer(*network, [&](const char *, auto &affine) {
              file.write(reinterpret_cast<const char *>(&affine.in_dim),
                         sizeof(uint32_t));
              file.write(reinterpret_cast<const char *>(&affine.out_dim),
                         sizeof(uint32_t));
              file.write(reinterpret_cast<const char *>(affine.biases.data()),
                         affine.out_dim * sizeof(float));
              // On-disk weight layout is always row-major, matching
              // Affine::read_parameters (nn/affine.h), regardless of this
              // layer's in-memory Eigen storage order.
              using Layer = std::remove_reference_t<decltype(affine)>;
              const typename Layer::MatrixRowMajor row_major_weights =
                  affine.weights;
              file.write(
                  reinterpret_cast<const char *>(row_major_weights.data()),
                  affine.out_dim * affine.in_dim * sizeof(float));
            });
            if (!file) {
              throw std::runtime_error{"write_parameters: write failed for '" +
                                       path + "'"};
            }
          },
          py::arg("path"),
          "Serialize this network to disk in the format read_parameters() "
          "expects. New counterpart to read_parameters() -- previously "
          "only implemented Python-side in oak.torch.")
      .def(
          "hash",
          [](Network &net) {
            auto network = net.get();
            uint64_t h = 0;
            for_each_float_layer(*network, [&](const char *, auto &affine) {
              using Layer = std::remove_reference_t<decltype(affine)>;
              const typename Layer::MatrixRowMajor row_major_weights =
                  affine.weights;
              const std::string_view weight_bytes(
                  reinterpret_cast<const char *>(row_major_weights.data()),
                  affine.out_dim * affine.in_dim * sizeof(float));
              const std::string_view bias_bytes(
                  reinterpret_cast<const char *>(affine.biases.data()),
                  affine.out_dim * sizeof(float));
              h = NN::combine_hash(h, fnv1a(weight_bytes));
              h = NN::combine_hash(h, fnv1a(bias_bytes));
            });
            return h;
          },
          "Order-dependent FNV-1a fingerprint of every float layer's "
          "parameters. Useful for e.g. asserting read_parameters() round-"
          "tripped correctly, or that two Network objects hold identical "
          "weights. NOT bit-for-bit comparable to oak.torch's old "
          "hash_bytes()/blake2b-based hash() -- different algorithm.");

  py::class_<SideCache, std::shared_ptr<SideCache>>(m, "SideCache")
      .def(py::init<>())
      .def(
          "precompute",
          [](SideCache &cache, Network &network,
             const Py::PKMN::SideProxy &side, int index) {
            if (index < 0 || index > 5) {
              throw std::out_of_range("index must be 0-5");
            }
            auto net = network.get();
            if (!net) {
              throw std::runtime_error(
                  "SideCache::precompute: network is null");
            }
            cache.precompute(net, *side.p, index);
          },
          py::arg("network"), py::arg("side"), py::arg("index"),
          py::call_guard<py::gil_scoped_release>())
      .def(
          "quantize",
          [](SideCache &cache, Network &network) {
            cache.quantize(network.get());
          },
          py::arg("network"), py::call_guard<py::gil_scoped_release>())
      .def("is_quantized",
           [](SideCache &cache) { return cache.is_quantized(); });
  // Live (search-time) cache entries go in unguarded maps; only with them
  // disabled can one SideCache be used by concurrent searches.
  m.attr("side_cache_thread_safe") = NN::Battle::disable_live_cache;

  py::class_<CachePool>(m, "CachePool")
      .def(py::init<>())
      .def("__len__",
           [](CachePool &cache_pool) {
             auto lock = std::unique_lock{cache_pool.mutex};
             return cache_pool.caches.size();
           })
      .def(
          "clear",
          [](CachePool &cache_pool) {
            auto lock = std::unique_lock{cache_pool.mutex};
            cache_pool.caches.clear();
          },
          "Drop every cache (searches holding one keep it alive).")
      .def(
          "get",
          [](CachePool &cache_pool, Search::Eval &eval,
             const Py::PKMN::SideProxy &side,
             bool use_pool) { return cache_pool.get(eval, *side.p, use_pool); },
          py::arg("eval"), py::arg("side"), py::arg("use_pool") = false,
          py::call_guard<py::gil_scoped_release>());

  // Budget
  py::class_<Budget>(m, "Budget");
  py::class_<Iterations, Budget>(m, "Iterations").def(py::init<size_t>());
  py::class_<Duration, Budget>(m, "Duration").def(py::init<size_t>());

  // Params
  py::class_<Bandit>(m, "Bandit");
  py::class_<UCB, Bandit>(m, "UCB").def(py::init<float>(), py::arg("c"));
  py::class_<PUCB, Bandit>(m, "PUCB").def(py::init<float>(), py::arg("c"));
  py::class_<UCB1, Bandit>(m, "UCB1").def(py::init<float>(), py::arg("c"));
  py::class_<Exp3, Bandit>(m, "Exp3").def(
      py::init<float, float>(), py::arg("lr"), py::arg("exploration"));
  py::class_<PExp3, Bandit>(m, "PExp3")
      .def(py::init<float, float, float>(), py::arg("lr"),
           py::arg("exploration"), py::arg("temp") = 1.0);
  py::class_<RegretMatching, Bandit>(m, "RegretMatching")
      .def(py::init<float>(), py::arg("exploration") = 0.0f);
  py::class_<MatrixUCB, Bandit>(m, "MatrixUCB")
      .def(py::init([](const Bandit &bandit, float c, uint32_t interval,
                       uint32_t grow, int discretize_factor, float old_weight,
                       const std::string &solver) {
             return MatrixUCB{bandit,
                              c,
                              interval,
                              grow,
                              discretize_factor,
                              old_weight,
                              Nash::parse_matrix_ucb_solver(solver)};
           }),
           py::arg("bandit"), py::arg("c"), py::arg("interval") = 1,
           py::arg("grow") = 1, py::arg("discretize_factor") = 256,
           py::arg("old_weight") = 0.0, py::arg("solver") = "legacy");
  py::class_<MCTS::RuntimeOptions>(m, "Options")
      .def(py::init<uint32_t, uint32_t, float>(), py::arg("max_depth") = 0,
           py::arg("rollout_depth") = 0, py::arg("rollout_temp") = 1.0);

  py::class_<MCTS::Output::Side>(m, "SideOutput")
      .def(py::init<>())
      .def_readonly("k", &MCTS::Output::Side::k)
      .def_readonly("choices", &MCTS::Output::Side::choices)
      .def_readonly("logit", &MCTS::Output::Side::logit)
      .def_readonly("prior", &MCTS::Output::Side::prior)
      .def_readonly("empirical", &MCTS::Output::Side::empirical)
      .def_readonly("nash", &MCTS::Output::Side::nash);

  py::class_<MCTS::Output>(m, "Output")
      .def(py::init<>())
      .def_readonly("iterations", &MCTS::Output::iterations)
      .def_readonly("duration", &MCTS::Output::duration)
      .def_property_readonly("duration_us",
                             [](const MCTS::Output &o) {
                               return static_cast<double>(o.duration.count());
                             })
      .def_readonly("initial_value", &MCTS::Output::initial_value)
      .def_readonly("empirical_value", &MCTS::Output::empirical_value)
      .def_readonly("nash_value", &MCTS::Output::nash_value)
      .def_readonly("p1", &MCTS::Output::p1)
      .def_readonly("p2", &MCTS::Output::p2)
      .def_readonly("visit_matrix", &MCTS::Output::visit_matrix)
      .def_readonly("value_matrix", &MCTS::Output::value_matrix)
      .def_property_readonly("empirical_matrix", [](const MCTS::Output &o) {
        auto arr = py::array_t<double>({9, 9});
        auto r = arr.mutable_unchecked<2>();
        for (size_t i = 0; i < 9; ++i)
          for (size_t j = 0; j < 9; ++j)
            r(i, j) = (i < o.p1.k && j < o.p2.k)
                          ? (o.visit_matrix[i][j]
                                 ? o.value_matrix[i][j] / o.visit_matrix[i][j]
                                 : 0.5)
                          : 0.0;
        return arr;
      });

  m.def(
      "output_string",
      [](const pkmn_gen1_battle &battle,
         const pkmn_gen1_chance_durations &durations, const pkmn_result result,
         const MCTS::Output &output) {
        return MCTS::output_string(output,
                                   MCTS::Input{battle, durations, result});
      },
      py::arg("battle"), py::arg("durations"), py::arg("result"),
      py::arg("output"));
  m.def(
      "run",
      [](const pkmn_gen1_battle &battle,
         const pkmn_gen1_chance_durations &durations, const Budget &budget,
         const Bandit &bandit, Heap &heap, Eval &eval, MCTS::Output output,
         MCTS::RuntimeOptions options,
         std::optional<std::reference_wrapper<SideCache>> p1_cache = {},
         std::optional<std::reference_wrapper<SideCache>> p2_cache = {},
         std::optional<uint64_t> seed = std::nullopt, bool reset_heap = false) {
        mt19937 device{seed ? *seed : std::random_device{}()};
        auto res = RuntimeSearch::run(
            device, battle, durations, budget, bandit, heap, eval, output,
            options, p1_cache.has_value() ? &p1_cache.value().get() : nullptr,
            p2_cache.has_value() ? &p2_cache.value().get() : nullptr);
        if (reset_heap) {
          heap.reset();
        }
        return res;
      },
      py::arg("battle"), py::arg("durations"), py::arg("budget"),
      py::arg("bandit"), py::arg("heap"), py::arg("eval"),
      py::arg("output") = MCTS::Output{},
      py::arg("options") = MCTS::RuntimeOptions{},
      py::arg("p1_cache") = std::nullopt, py::arg("p2_cache") = std::nullopt,
      py::arg("seed") = std::nullopt, py::arg("reset_heap") = false,
      py::call_guard<py::gil_scoped_release>());

  m.def(
      "get_policy_from_side",
      [](const MCTS::Output::Side &side, const std::string &mode, double temp,
         double min) {
        const auto options = RuntimePolicy::Options{
            mode,
            temp,
            min,
        };
        return RuntimePolicy::get_policy(side, options);
      },
      py::arg("side"), py::arg("mode"), py::arg("temp") = 1.0,
      py::arg("min") = 0.0);
  m.def(
      "sample_choice",
      [](const MCTS::Output::Side &side, const std::string &mode, double temp,
         double min, std::optional<uint64_t> seed = std::nullopt) -> uint8_t {
        const auto options = RuntimePolicy::Options{mode, temp, min};
        mt19937 device{seed ? *seed : std::random_device{}()};
        const int idx =
            RuntimePolicy::process_and_sample(device, side, options);
        return side.choices[static_cast<size_t>(idx)];
      },
      py::arg("side"), py::arg("mode"), py::arg("temp") = 1.0,
      py::arg("min") = 0.0, py::arg("seed") = std::nullopt);
  m.def(
      "get_value",
      [](const MCTS::Output &output, const std::string &mode) -> double {
        return RuntimePolicy::get_value(output,
                                        RuntimePolicy::Options{mode, 1.0, 0.0});
      },
      py::arg("output"), py::arg("mode"));
  m.def("parse_eval", &Search::Parse::eval, py::arg("s"),
        py::arg("quantize") = false, py::call_guard<py::gil_scoped_release>());
  m.def("parse_bandit", &Search::Parse::bandit);
  m.def("parse_matrix_ucb", &Search::Parse::matrix_ucb, py::arg("bandit"),
        py::arg("s"));
  m.def("parse_budget", &Search::Parse::budget);
  m.def("parse_options", &Search::Parse::options, py::arg("s"));
  m.def("parse_heap", &Search::Parse::heap, py::arg("bandit"));

  m.def(
      "cpp_inference",
      [](const Py::Battle::Frames &battle_frames, Network &network,
         std::optional<std::reference_wrapper<SideCache>> p1_cache = {},
         std::optional<std::reference_wrapper<SideCache>> p2_cache = {}) {
        return cpp_inference(
            battle_frames, network,
            p1_cache.has_value() ? &p1_cache.value().get() : nullptr,
            p2_cache.has_value() ? &p2_cache.value().get() : nullptr);
      },
      py::arg("battle_frames"), py::arg("network"),
      py::arg("p1_cache") = std::nullopt, py::arg("p2_cache") = std::nullopt);
}