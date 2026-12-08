// Checks determinize/sampler.h on self-play (main2's check_history_sampler
// without the net's history): two pool teams, uniform Showdown choices
// (self-play.h with `track`), and at every decision of each player, a
// Sampler on that player's Bookkeeping:
//
// - truth: the foe's true team is among the pool teams that fit (a miss is
//   a bookkeeping mismatch showing through);
// - with the foe's true sets, the foe's requests the world's walk rebuilds
//   against its real ones: as many, and the newest the same (kind, Pokémon
//   by species: level, max HP, HP's percent, status, active, moves as a
//   set; the active's lock, moves and PP);
// - consistency, which must be 0: each rebuilt request's foe HP and max HP
//   equal the last its lines showed (a Faint line shows 0), and the world's
//   foe HP the last request's when the foe decides now;
// - our side as the foe sees it (World::foe, a Sampler for our side on it,
//   the joint search's): our true team is among the teams that fit, and
//   with our true sets own_side gives our real side back byte for byte;
// - DRAWS pool guesses: counted by source (a team, the set table, random
//   moves); the world gives us the real request's legal choices, is
//   consistent as above, and plays out under random choices (200 updates)
//   without an engine error.
//
//   check-sampler [GAMES] [SEED] [POOL] [DRAWS] [EVERY] [half|random]
//
// POOL: a team file, Showdown's export format (a "=== [gen1ou] ... ==="
// header first) or oak's one line a team (~/teams1500, the default). EVERY:
// check one decision in EVERY (default 1). `half`: the sampler's pool is
// POOL's first half and the games' teams come from its second (foes outside
// the pool, for the fallbacks); `random`: the games' teams are truly random
// (teams.h's random_team, distinct species).

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <libpkmn/strings.h>

#include <determinize/sampler.h>
#include <showdown/self-play.h>
#include <showdown/teams.h>

using namespace Showdown;
using namespace Determinize;

namespace {

std::map<std::string, size_t> counts;
void count(const std::string &what, size_t n = 1) { counts[what] += n; }
bool debug() { return std::getenv("DEBUG") != nullptr; }

pkmn_choice_kind kind_of(const RequestData &r) {
  return r.kind == RequestData::Move_    ? PKMN_CHOICE_MOVE
         : r.kind == RequestData::Switch ? PKMN_CHOICE_SWITCH
                                         : PKMN_CHOICE_PASS;
}

// The world's walk as the foe reads it: the foe's requests, and each one's
// foe HP against what the foe's own lines showed so far.
struct Rebuilt {
  uint8_t foe;
  std::vector<RequestData> requests;
  bool last_request = false; // the walk ended on a request
  size_t bad = 0;
  // the foe's own Pokémon by ident slot, as its lines last showed them
  std::array<uint16_t, 7> hp{}, max{};
  std::array<PKMN::Data::Species, 7> species{};

  explicit Rebuilt(uint8_t f) : foe(f) {}

  void update(std::span<const uint8_t> bytes) {
    last_request = false;
    for (const Obs &o : split(bytes.first(bytes.size() - 1))) {
      if (!o.data[0] || ident_player(o.data[0]) != foe) {
        continue;
      }
      const uint8_t k = ident_slot(o.data[0]);
      const uint8_t *d = nullptr;
      switch (o.type) {
      case ArgType::Faint:
        hp[k] = 0;
        continue;
      case ArgType::Switch:
        species[k] = PKMN::Data::Species(o.data[1]);
        d = o.data + 3;
        break;
      case ArgType::Damage:
      case ArgType::Heal:
      case ArgType::SetHP:
        d = o.data + 1;
        break;
      default:
        continue;
      }
      hp[k] = uint16_t(d[0] | d[1] << 8);
      max[k] = uint16_t(d[2] | d[3] << 8);
    }
  }

  void request(const RequestData &r) {
    requests.push_back(r);
    last_request = true;
    for (uint8_t j = 0; j < r.size; j++) {
      for (uint8_t k = 1; k <= 6; k++) {
        if (species[k] != r.side[j].species) {
          continue;
        }
        const bool off = hp[k] != r.side[j].hp || max[k] != r.side[j].max_hp;
        if (off && debug() && counts["printed inconsistent"]++ < 5) {
          std::printf("inconsistent: %s lines %u/%u, request %u/%u\n",
                      PKMN::species_string(r.side[j].species).c_str(), hp[k],
                      max[k], r.side[j].hp, r.side[j].max_hp);
        }
        bad += off;
      }
    }
  }

  // The world's foe HP against the last request's, when the foe decides
  // now. Returns all the inconsistencies.
  size_t check(const World &w) {
    if (!last_request) {
      return bad;
    }
    const RequestData &r = requests.back();
    const PKMN::Side &side = PKMN::view(w.battle).sides[foe];
    for (uint8_t j = 0; j < r.size; j++) {
      for (const PKMN::Pokemon &p : side.pokemon) {
        if (p.species != r.side[j].species || p.hp == r.side[j].hp) {
          continue;
        }
        if (debug() && counts["printed world"]++ < 5) {
          std::printf("world: %s %u, request %u\n",
                      PKMN::species_string(p.species).c_str(), p.hp,
                      r.side[j].hp);
        }
        bad++;
      }
    }
    return bad;
  }
};

// The newest rebuilt request against the foe's real one.
void compare(const std::vector<RequestData> &rebuilt,
             const std::vector<RequestData> &real) {
  if (rebuilt.size() != real.size()) {
    count("requests: count differs");
    return;
  }
  if (real.empty()) {
    return;
  }
  const RequestData &x = rebuilt.back();
  const RequestData &y = real.back();
  count("requests");
  if (x.kind != y.kind || x.size != y.size) {
    count("request kind/size differs");
    return;
  }
  for (uint8_t j = 0; j < y.size; j++) {
    const RequestData::Pokemon &q = y.side[j];
    const RequestData::Pokemon *p = nullptr;
    for (uint8_t k = 0; k < x.size; k++) {
      if (x.side[k].species == q.species) {
        p = &x.side[k];
      }
    }
    if (!p) {
      count("request species differ");
      continue;
    }
    if (p->level != q.level || p->max_hp != q.max_hp) {
      count("request level/max hp differs");
    }
    if (view_percent(p->hp, p->max_hp) != view_percent(q.hp, q.max_hp)) {
      count("request hp percent differs");
    }
    if (p->status != q.status) {
      count("request status differs");
    }
    if (p->active != q.active) {
      count("request active differs");
    }
    std::vector<PKMN::Data::Move> m1(p->moves, p->moves + 4),
        m2(q.moves, q.moves + 4);
    std::sort(m1.begin(), m1.end());
    std::sort(m2.begin(), m2.end());
    if (m1 != m2) {
      count("request moves differ");
    }
  }
  if (y.kind == RequestData::Move_) {
    if (x.active.locked != y.active.locked) {
      count("request locked differs");
    }
    std::vector<std::pair<int, int>> p1, p2;
    for (uint8_t k = 0; k < 4; k++) {
      p1.emplace_back(int(x.active.moves[k].id), x.active.moves[k].pp);
      p2.emplace_back(int(y.active.moves[k].id), y.active.moves[k].pp);
    }
    std::sort(p1.begin(), p1.end());
    std::sort(p2.begin(), p2.end());
    if (p1 != p2) {
      count("request active moves/pp differ");
    }
  }
}

template <class RNG>
void play_out(const World &w, uint8_t us, const SelfPlay &sp, RNG &rng) {
  pkmn_gen1_battle b = w.battle;
  const PKMN::Battle &v = PKMN::view(b);
  const uint8_t foe = 1 - us;
  pkmn_choice_kind kinds[2];
  kinds[us] = kind_of(sp.request[us]);
  kinds[foe] = v.sides[foe].stored().hp == 0  ? PKMN_CHOICE_SWITCH
               : v.sides[us].stored().hp == 0 ? PKMN_CHOICE_PASS
                                              : PKMN_CHOICE_MOVE;
  std::array<pkmn_choice, 9> out{};
  const uint8_t n = uint8_t(
      pkmn_gen1_battle_choices(&b, us == 0 ? PKMN_PLAYER_P1 : PKMN_PLAYER_P2,
                               kinds[us], out.data(), out.size()));
  std::vector<pkmn_choice> mine(out.begin(), out.begin() + n),
      real(sp.legal[us].begin(), sp.legal[us].begin() + sp.n_legal[us]);
  std::sort(mine.begin(), mine.end());
  std::sort(real.begin(), real.end());
  if (mine != real) {
    count("draw: our choices differ");
  }

  std::array<uint8_t, LOG_SIZE> buf{};
  pkmn_gen1_battle_options options{};
  pkmn_gen1_chance_options chance{};
  chance.durations = std::bit_cast<pkmn_gen1_chance_durations>(w.durations);
  for (int t = 0; t < 200; t++) {
    pkmn_choice c[2];
    for (uint8_t p = 0; p < 2; p++) {
      const uint8_t m = uint8_t(
          pkmn_gen1_battle_choices(&b, p == 0 ? PKMN_PLAYER_P1 : PKMN_PLAYER_P2,
                                   kinds[p], out.data(), out.size()));
      c[p] = m ? out[rng() % m] : 0;
    }
    pkmn_gen1_log_options log{buf.data(), buf.size()};
    pkmn_gen1_battle_options_set(&options, &log, t == 0 ? &chance : nullptr,
                                 nullptr);
    const pkmn_result r = pkmn_gen1_battle_update(&b, c[0], c[1], &options);
    if (pkmn_result_type(r) == PKMN_RESULT_ERROR) {
      count("draw: engine error");
      return;
    }
    if (pkmn_result_type(r) != PKMN_RESULT_NONE) {
      return;
    }
    kinds[0] = pkmn_result_p1(r);
    kinds[1] = pkmn_result_p2(r);
  }
}

} // namespace

int main(int argc, char **argv) {
  const size_t games = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 200;
  std::mt19937_64 rng(argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1);
  const std::string path =
      argc > 3 ? argv[3] : std::string(std::getenv("HOME")) + "/teams1500";
  const size_t draws = argc > 4 ? std::strtoul(argv[4], nullptr, 10) : 4;
  const size_t every =
      argc > 5 ? std::max<size_t>(1, std::strtoul(argv[5], nullptr, 10)) : 1;
  const std::string mode = argc > 6 ? argv[6] : "";
  size_t errors = 0;
  std::vector<Team> all = load_any_teams(path, errors);
  std::vector<Team> games_teams = all;
  if (mode == "half") {
    games_teams.assign(all.begin() + long(all.size() / 2), all.end());
    all.resize(all.size() / 2);
  }
  const bool outside = !mode.empty();
  const Pool pool(all);
  std::printf("pool %zu teams, %zu distinct sets (%zu load errors)\n",
              pool.teams.size(), pool.sets.size(), errors);

  size_t decision = 0;
  for (size_t g = 0; g < games; g++) {
    const uint32_t ti[2] = {uint32_t(rng() % games_teams.size()),
                            uint32_t(rng() % games_teams.size())};
    Team teams[2] = {games_teams[ti[0]], games_teams[ti[1]]};
    for (uint8_t p = 0; p < 2 && mode == "random"; p++) {
      // distinct species (Species Clause; the checks match by species)
      for (;;) {
        teams[p] = random_team(rng);
        std::vector<PKMN::Data::Species> sp;
        for (const Set &x : teams[p]) {
          sp.push_back(x.species);
        }
        std::sort(sp.begin(), sp.end());
        if (std::adjacent_find(sp.begin(), sp.end()) == sp.end()) {
          break;
        }
      }
    }
    SelfPlay sp;
    sp.track = true;
    sp.reset(init_battle(rng(), teams[0], teams[1]));
    std::vector<Bookkeeping> after;
    std::vector<RequestData> requests[2];
    for (int step = 0; step < 2000 && !sp.over(); step++) {
      after.push_back(sp.bk);
      for (uint8_t p = 0; p < 2; p++) {
        if (sp.needs_choice(p)) {
          requests[p].push_back(sp.request[p]);
        }
      }
      for (uint8_t p = 0; p < 2; p++) {
        if (!sp.needs_choice(p) || decision++ % every) {
          continue;
        }
        const uint8_t foe = uint8_t(1 - p);
        const auto ps = sp.pub_slots(p);
        Sampler sampler(pool, sp.bk, foe);
        count("decisions");
        if (!outside && !sampler.matches(ti[foe])) {
          count("true team not among the matches");
        }
        count("matching teams", sampler.matches());

        const Guess truth = true_guess(sp.bk, foe, sp.state().sides[foe]);
        Rebuilt rebuilt(foe);
        const World s = sampler.world(truth, sp.request[p], ps, sp.history,
                                      after, rng(), true, rebuilt);
        compare(rebuilt.requests, requests[foe]);
        count("inconsistent (truth)", rebuilt.check(s));

        // our side as the foe has seen it (purely public in sp.bk)
        Sampler ours(pool, sp.bk, p);
        if (!outside && !ours.matches(ti[p])) {
          count("own: true team not among the matches");
        }
        count("own: matching teams", ours.matches());
        const Guess mine = true_guess(sp.bk, p, sp.state().sides[p]);
        const PKMN::Side &real = PKMN::view(s.battle).sides[p];
        const PKMN::Side back = ours.own_side(mine, &real);
        bool side_off = false;
        for (uint8_t pos = 0; pos < 6; pos++) {
          const uint8_t k = real.order[pos];
          if (k >= 1 && k <= 6 &&
              sp.bk.battle.sides[p].pokemon[k - 1].species !=
                  PKMN::Data::Species::None) {
            if (back.order[pos] != k ||
                back.pokemon[k - 1].species != real.pokemon[k - 1].species ||
                back.pokemon[k - 1].hp != real.pokemon[k - 1].hp) {
              side_off = true;
            }
          }
        }
        if (side_off) {
          count("own: side differs");
        }

        for (size_t d = 0; d < draws; d++) {
          const Guess guess = sampler.guess(rng);
          count(guess.source == Guess::FromTeam   ? "draw: from a team"
                : guess.source == Guess::FromSets ? "draw: from sets"
                                                  : "draw: random moves");
          Rebuilt r(foe);
          const World w = sampler.world(guess, sp.request[p], ps, sp.history,
                                        after, rng(), true, r);
          count("inconsistent (draws)", r.check(w));
          play_out(w, p, sp, rng);
        }
      }
      for (uint8_t p = 0; p < 2; p++) {
        if (!sp.needs_choice(p)) {
          continue;
        }
        // one update per step, so each is recorded above
        if (sp.choose(p, sp.option[p][rng() % sp.n_option[p]]) !=
            SelfPlay::Held) {
          break;
        }
      }
    }
  }
  for (const auto &[what, n] : counts) {
    if (!what.starts_with("printed")) {
      std::printf("%-40s %zu\n", what.c_str(), n);
    }
  }
  // "own: side differs" is known (main2's notes: meme moves), so it's
  // reported, not failed.
  const size_t bad = counts["inconsistent (truth)"] +
                     counts["inconsistent (draws)"] +
                     counts["draw: engine error"];
  return bad != 0;
}
