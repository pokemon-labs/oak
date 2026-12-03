#pragma once

#include <nn/ffn/network.h>
#include <search/mcts/bandit/exp3.h>
#include <search/mcts/bandit/pexp3.h>
#include <search/mcts/bandit/pucb.h>
#include <search/mcts/bandit/regret-matching.h>
#include <search/mcts/bandit/ucb.h>
#include <search/mcts/bandit/ucb1.h>
#include <search/mcts/data.h>
#include <search/mcts/mcts.h>
#include <util/random.h>

#include <memory>
#include <variant>

namespace RuntimeSearch {

MCTS::Output run(mt19937 &device, const pkmn_gen1_battle &battle,
                 const pkmn_gen1_chance_durations &durations,
                 const Search::Budget &budget, const Search::Bandit &params,
                 Search::Heap &heap, Search::Eval &eval,
                 MCTS::Output output = {}, MCTS::RuntimeOptions = {},
                 Search::SideCache *p1_cache = nullptr,
                 Search::SideCache *p2_cache = nullptr);
} // namespace RuntimeSearch