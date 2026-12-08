// oak.showdown: Showdown tracking and determinization for Python
// (cpp/include/showdown, cpp/include/determinize). A Client follows one
// battle as one player sees it; a Sampler on it guesses the foe's team from a
// Pool and builds worlds (oak.Battle + oak.Durations) for oak.search.run.
// Battles and durations are pyoak's types, so `import oak` first (the
// package's showdown.py does).
//
// Sets are (species, level, (move, move, move, move)) tuples of libpkmn IDs.

#include <determinize/sampler.h>
#include <showdown/client.h>
#include <showdown/request-data.h>
#include <showdown/teams.h>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <bit>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace py = pybind11;

namespace {

using Determinize::Guess;
using Determinize::Pool;
using Determinize::Sampler;
using Determinize::World;
using Showdown::Client;
using Showdown::RequestData;
using Showdown::Set;
using Showdown::Team;

using SetTuple = std::tuple<int, int, std::array<int, 4>>;

SetTuple to_tuple(const Set &s) {
  std::array<int, 4> moves{};
  for (int i = 0; i < 4; i++) {
    moves[i] = int(s.moves[i]);
  }
  return {int(s.species), int(s.level), moves};
}

Set from_tuple(const SetTuple &t) {
  const int sp = std::get<0>(t);
  const int lvl = std::get<1>(t);
  if (sp < 1 || sp > int(PKMN::Data::Species::Mew)) {
    throw std::invalid_argument("invalid species id: " + std::to_string(sp));
  }
  if (lvl < 1 || lvl > 100) {
    throw std::invalid_argument("invalid level: " + std::to_string(lvl));
  }
  Set s{};
  s.species = PKMN::Data::Species(sp);
  s.level = uint8_t(lvl);
  for (int i = 0; i < 4; i++) {
    const int mv = std::get<2>(t)[i];
    if (mv < 0 || mv > int(PKMN::Data::Move::Struggle)) {
      throw std::invalid_argument("invalid move id: " + std::to_string(mv));
    }
    s.moves[i] = PKMN::Data::Move(mv);
  }
  return s;
}

void validate_ratio(double ratio) {
  if (!(ratio > 0.0 && ratio <= 1.0)) {
    throw std::invalid_argument("ratio must be in (0, 1]");
  }
}

std::vector<Team> teams_from(const std::vector<std::vector<SetTuple>> &in) {
  std::vector<Team> out;
  out.reserve(in.size());
  for (const auto &team : in) {
    if (team.empty() || team.size() > 6) {
      throw std::invalid_argument("each team must have 1 to 6 sets");
    }
    Team t;
    t.reserve(team.size());
    for (const auto &s : team) {
      t.push_back(from_tuple(s));
    }
    out.push_back(std::move(t));
  }
  return out;
}

const char *source_name(Guess::Source s) {
  return s == Guess::FromTeam   ? "team"
         : s == Guess::FromSets ? "sets"
                                : "random";
}

const char *kind_name(RequestData::Kind k) {
  return k == RequestData::Move_    ? "move"
         : k == RequestData::Switch ? "switch"
                                    : "wait";
}

// libpkmn's choice in `battle` for each of the client's Showdown options:
// the same choice when it's legal there, a move option the first legal move
// (Fight, a lock, a hidden bind: they do the same), else -1 (the world
// doesn't give us that choice: a bookkeeping mismatch).
std::vector<int> engine_choices(const Client &c, const pkmn_gen1_battle &b) {
  std::vector<int> out(c.n, -1);
  if (c.req.kind == RequestData::Wait) {
    return out;
  }
  const pkmn_choice_kind kind =
      c.req.kind == RequestData::Move_ ? PKMN_CHOICE_MOVE : PKMN_CHOICE_SWITCH;
  std::array<pkmn_choice, Showdown::MAX_CHOICES> legal{};
  pkmn_gen1_battle copy = b;
  const size_t n = pkmn_gen1_battle_choices(
      &copy, c.viewer() == 0 ? PKMN_PLAYER_P1 : PKMN_PLAYER_P2, kind,
      legal.data(), legal.size());
  for (uint8_t i = 0; i < c.n; i++) {
    const pkmn_choice o = c.options[i];
    for (size_t j = 0; j < n && out[i] < 0; j++) {
      if (legal[j] == o) {
        out[i] = legal[j];
      }
    }
    if (out[i] >= 0 || Showdown::choice_type(o) != PKMN_CHOICE_MOVE) {
      continue;
    }
    for (size_t j = 0; j < n && out[i] < 0; j++) {
      if (Showdown::choice_type(legal[j]) == PKMN_CHOICE_MOVE) {
        out[i] = legal[j];
      }
    }
  }
  return out;
}

// A Sampler on a client's purely-public bookkeeping (now), and the client,
// whose request and pub_slots provide our private side.
struct PySampler {
  const Client &client;
  Sampler sampler;
  PySampler(const Pool &pool, const Client &c)
      : client(c), sampler(pool, c.bookkeeping(), uint8_t(1 - c.viewer())) {}
};

// A world, with a snapshot of the public bookkeeping and our real private side
// (for counterfactual own types).
struct PyWorld {
  World world;
  Showdown::Bookkeeping bk;
  PKMN::Side real;
  uint8_t us;
};

// Guesses at our own side as the foe could see it: a Sampler on the shared
// public bookkeeping for our own side.
struct PyOwn {
  const PyWorld &world;
  Sampler sampler;
  PyOwn(const Pool &pool, const PyWorld &w)
      : world(w), sampler(pool, w.bk, w.us) {}
};

} // namespace

PYBIND11_MODULE(pyoakshowdown, m) {
  m.doc() = "Showdown tracking and determinization (oak.showdown).";

  py::class_<Client>(m, "Client",
                     "One Showdown battle as one player sees it: `feed` each "
                     "room message (its >room line removed), `request` each "
                     "|request| JSON, `choose(i)` to send option i.")
      .def(py::init<>())
      .def("feed", &Client::feed, py::arg("message"),
           "One message of the battle room. Raises on text it can't read.")
      .def("request", &Client::request, py::arg("json"),
           "A request's JSON; whether it asks for a choice.")
      .def_readonly("n", &Client::n, "The last request's options.")
      .def_readonly("rqid", &Client::rqid)
      .def_property_readonly(
          "options",
          [](const Client &c) {
            return std::vector<int>(c.options.begin(), c.options.begin() + c.n);
          },
          "The last request's Showdown options, as libpkmn choice bytes.")
      .def_property_readonly(
          "kind", [](const Client &c) { return kind_name(c.req.kind); },
          "The last request's kind: move, switch or wait.")
      .def("choice", &Client::choice, py::arg("i"),
           "The command for option i (`/choose move 2|rqid`).")
      .def("choose", &Client::choose, py::arg("i"),
           "Option i is sent: the bookkeeping hears it. Returns its command.")
      .def("revealed", &Client::revealed, py::arg("i"),
           "Whether option i names only what the foe has seen.")
      .def_property_readonly("viewer", &Client::viewer,
                             "Our side: 0 (p1) or 1 (p2).")
      .def_property_readonly(
          "battle",
          [](const Client &c) {
            return std::bit_cast<pkmn_gen1_battle>(c.bookkeeping().battle);
          },
          "The bookkeeping's battle (a copy): the foe's unseen Pokémon and "
          "moves empty, its HP estimated.")
      .def_property_readonly(
          "durations",
          [](const Client &c) {
            return std::bit_cast<pkmn_gen1_chance_durations>(
                c.bookkeeping().durations);
          },
          "The bookkeeping's durations (a copy).")
      .def_property_readonly("teamsize",
                             [](const Client &c) {
                               const auto &t = c.bookkeeping().teamsize;
                               return std::make_tuple(int(t[0]), int(t[1]));
                             })
      .def_property_readonly(
          "updates", [](const Client &c) { return c.history().size(); },
          "The updates parsed so far.")
      .def(
          "unknown",
          [](Client &c) {
            std::vector<std::string> out = std::move(c.unknown);
            c.unknown.clear();
            return out;
          },
          "Tags read past since the last call (for logging).")
      .def("engine_choices", &engine_choices, py::arg("battle"),
           "libpkmn's choice in `battle` (a world) for each option, as "
           "oak.search's output lists them; -1 where that world doesn't "
           "allow it.");

  py::class_<Pool>(m, "Pool",
                   "A team pool and its prior: rank decay over the pool's "
                   "order (`ratio`: the last team's weight over the first's).")
      .def(py::init([](const std::string &path, double ratio) {
             validate_ratio(ratio);
             size_t errors = 0;
             std::vector<Team> teams = Showdown::load_any_teams(path, errors);
             if (teams.empty()) {
               throw std::runtime_error("no teams in " + path);
             }
             for (const Team &t : teams) {
               if (t.empty() || t.size() > 6) {
                 throw std::invalid_argument("each team must have 1 to 6 sets");
               }
             }
             return Pool(std::move(teams), ratio);
           }),
           py::arg("path"), py::arg("ratio") = 0.1,
           "From a team file: Showdown's export format or oak's one line a "
           "team.")
      .def(py::init([](const std::vector<std::vector<SetTuple>> &teams,
                       double ratio) {
             validate_ratio(ratio);
             if (teams.empty()) {
               throw std::runtime_error("no teams");
             }
             return Pool(teams_from(teams), ratio);
           }),
           py::arg("teams"), py::arg("ratio") = 0.1)
      .def("__len__", [](const Pool &p) { return p.teams.size(); })
      .def(
          "team",
          [](const Pool &p, size_t i) {
            std::vector<SetTuple> out;
            for (const Set &s : p.teams.at(i)) {
              out.push_back(to_tuple(s));
            }
            return out;
          },
          py::arg("i"))
      .def_readonly("prior", &Pool::prior)
      .def(
          "set_prior",
          [](Pool &p, const std::vector<double> &w) {
            if (w.size() != p.teams.size()) {
              throw std::invalid_argument("one weight per team");
            }
            double total = 0.0;
            for (double x : w) {
              if (!std::isfinite(x) || x < 0.0) {
                throw std::invalid_argument(
                    "prior weights must be finite and non-negative");
              }
              total += x;
            }
            if (!(total > 0.0)) {
              throw std::invalid_argument("prior weights must sum to > 0");
            }
            p.set_prior(w);
          },
          py::arg("weights"));

  py::class_<Guess>(m, "Guess", "A guess at the foe's sets.")
      .def_property_readonly(
          "sets",
          [](const Guess &g) {
            std::vector<SetTuple> out;
            for (const Set &s : g.sets) {
              out.push_back(to_tuple(s));
            }
            return out;
          },
          "By the bookkeeping's numbering (the k-th Pokémon to appear "
          "first); species 0 past the team.")
      .def_property_readonly(
          "source", [](const Guess &g) { return source_name(g.source); },
          "The weakest step a Pokémon took: team, sets or random.")
      .def_property_readonly(
          "team",
          [](const Guess &g) -> py::object {
            return g.team == UINT32_MAX ? py::object(py::none())
                                        : py::object(py::int_(g.team));
          },
          "The pool team, when every set is one team's.");

  py::class_<PyWorld>(m, "World", "One world: the battle to search from.")
      .def_property_readonly(
          "battle", [](const PyWorld &w) { return w.world.battle; },
          "The world's battle (a copy), its hidden variables randomized.")
      .def_property_readonly("durations",
                             [](const PyWorld &w) {
                               return std::bit_cast<pkmn_gen1_chance_durations>(
                                   w.world.durations);
                             })
      .def_property_readonly("guess",
                             [](const PyWorld &w) { return w.world.guess; })
      .def(
          "own",
          [](const PyWorld &w, const Pool &pool) { return new PyOwn(pool, w); },
          py::arg("pool"), py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
          "Guesses at our own side as the foe has seen it (for types of our "
          "own): a sampler on the foe's view of us.");

  py::class_<PyOwn>(m, "OwnSampler",
                    "Guesses at our own side as the foe has seen it.")
      .def("matches", [](const PyOwn &o) { return o.sampler.matches(); })
      .def(
          "fits",
          [](const PyOwn &o, uint32_t team) { return o.sampler.matches(team); },
          py::arg("team"))
      .def(
          "guess",
          [](PyOwn &o, uint64_t seed) {
            std::mt19937_64 rng{seed};
            return o.sampler.guess(rng);
          },
          py::arg("seed"))
      .def(
          "battle",
          [](const PyOwn &o, const Guess &g) {
            PKMN::Battle b = std::bit_cast<PKMN::Battle>(o.world.world.battle);
            b.sides[o.world.us] = o.sampler.own_side(g, &o.world.real);
            return std::bit_cast<pkmn_gen1_battle>(b);
          },
          py::arg("guess"),
          "The world's battle with our side as guess `g`: what the foe has "
          "seen of us kept (and our exact HP), the rest from g.");

  py::class_<PySampler>(m, "Sampler",
                        "Guesses at the foe's team for one decision: build "
                        "one per decision (it reads the client's state now).")
      .def(py::init<const Pool &, const Client &>(), py::arg("pool"),
           py::arg("client"), py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
      .def(
          "matches", [](const PySampler &s) { return s.sampler.matches(); },
          "The pool teams that fit what the foe has shown.")
      .def(
          "fits",
          [](const PySampler &s, uint32_t team) {
            return s.sampler.matches(team);
          },
          py::arg("team"), "Whether pool team `team` fits.")
      .def(
          "guess",
          [](PySampler &s, uint64_t seed) {
            std::mt19937_64 rng{seed};
            return s.sampler.guess(rng);
          },
          py::arg("seed"))
      .def(
          "world",
          [](const PySampler &s, const Guess &g, uint64_t seed,
             bool randomize) {
            const Client &c = s.client;
            const auto ps = c.pub_slots();
            World w = s.sampler.world(g, c.req, ps, seed, randomize);
            const PKMN::Side real = PKMN::view(w.battle).sides[c.viewer()];
            return PyWorld{std::move(w), c.bookkeeping(), real, c.viewer()};
          },
          py::arg("guess"), py::arg("seed"), py::arg("randomize") = true,
          "The world for guess `g` (built directly from public bookkeeping "
          "and private request); `seed` its RNG.");
}
