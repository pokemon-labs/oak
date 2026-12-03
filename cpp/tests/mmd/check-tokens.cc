// Checks the tokens (src/tokens.hpp) on random self-play: truly random teams
// (oak's showdown/teams.h), uniform choices: tokenize gives one token per
// message of each player's view (oak's showdown/view.h), KIND nonzero,
// idents in range. The view itself and Showdown's choices are oak's
// cpp/tests/showdown/check-view.cc (check_view).
//
//   check_tokens [GAMES] [SEED]

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include <showdown/teams.h>
#include <train/selfplay/battle-data.h>

using namespace Showdown;
using namespace Encode::Tokens;
using namespace Train::SelfPlay;

namespace {

size_t failures = 0;

void fail(const char *what, size_t game) {
  if (failures++ < 20)
    std::printf("game %zu: %s\n", game, what);
}

} // namespace

int main(int argc, char **argv) {
  const size_t games = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 2000;
  std::mt19937_64 rng(argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1);
  size_t updates = 0, messages = 0;
  for (size_t g = 0; g < games; g++) {
    const Team t1 = random_team(rng), t2 = random_team(rng);
    pkmn_gen1_battle b = init_battle(rng(), t1, t2);
    std::array<uint8_t, LOG_SIZE> buf{};
    pkmn_gen1_battle_options options{};
    View views[2] = {View{0}, View{1}};
    pkmn_choice c1 = 0, c2 = 0;
    for (int turn = 0; turn < 1000; turn++) {
      pkmn_gen1_log_options log{buf.data(), buf.size()};
      pkmn_gen1_battle_options_set(&options, &log, nullptr, nullptr);
      const pkmn_result r = pkmn_gen1_battle_update(&b, c1, c2, &options);
      updates++;
      size_t used = 0;
      while (buf[used] != 0) {
        used += 1 + message_size(ArgType(buf[used]), &buf[used + 1]);
        messages++;
        if (used >= buf.size()) {
          fail("a message runs past the buffer", g);
          break;
        }
      }
      const std::vector<Obs> obs = split({buf.data(), used + 1});
      {
        std::vector<uint8_t> back;
        for (const Obs &o : obs) {
          back.push_back(uint8_t(o.type));
          back.insert(back.end(), o.data, o.data + o.size());
        }
        if (back.size() != used ||
            !std::equal(back.begin(), back.end(), buf.begin())) {
          fail("split doesn't give the bytes back", g);
        }
      }
      for (uint8_t p = 0; p < 2; p++) {
        std::array<uint8_t, LOG_SIZE> v = buf;
        const size_t n = views[p].apply({v.data(), used + 1});
        std::vector<Token> tokens;
        tokenize({v.data(), n}, p, tokens);
        if (tokens.size() != obs.size())
          fail("not one token per message", g);
        for (const Token &tk : tokens) {
          if (tk.c[KIND] <= 0 || tk.c[KIND] >= int16_t(ARG_TYPES))
            fail("a token's KIND out of range", g);
          for (Column col : {ACTOR, OTHER}) {
            if (tk.c[col] < 0 || tk.c[col] > 16)
              fail("an ident out of range", g);
          }
        }
      }
      if (pkmn_result_type(r))
        break;
      pkmn_choice chosen[2];
      for (uint8_t p = 0; p < 2; p++) {
        std::array<pkmn_choice, MAX_CHOICES> opts{};
        const pkmn_choice_kind kind = p ? pkmn_result_p2(r) : pkmn_result_p1(r);
        const size_t n =
            pkmn_gen1_battle_choices(&b, p ? PKMN_PLAYER_P2 : PKMN_PLAYER_P1,
                                     kind, opts.data(), opts.size());
        chosen[p] = opts[rng() % n];
      }
      c1 = chosen[0];
      c2 = chosen[1];
    }
  }
  std::printf(
      "check_tokens: %zu games, %zu updates, %zu messages: %zu failures\n",
      games, updates, messages, failures);
  return failures != 0;
}
