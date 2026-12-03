// Python binding for src/env.hpp's SelfPlay (birch's birch_env.cpp on
// libpkmn's Gen 1). Plain pybind11 + numpy: every array is new, so
// torch.from_numpy wraps it without a copy. Built by CMakeLists.txt into
// ataraxos/_ext/.
//
// SelfPlay(battles, seed=1, teams=[], max_turns=0, shards=64, threads=8,
//          state=False):
// `teams` is a list of Showdown export files, pooled (none: truly random
// teams); `max_turns` ends a battle as turn max_turns + 1 starts, a tie
// with end_capped set (0: Showdown's 1000); `state` adds each decision's
// bookkeeping state (src/state_tokens.hpp).
//
// `reset()` and `step(picks)` return the next decisions as a dict:
//   battle u32 [D], game u32 [D], player u8 [D] (0 P1, 1 P2)
//   tokens i16 [T, COLUMNS], offsets i64 [D + 1]: decision i's tokens are
//     tokens[offsets[i]:offsets[i + 1]], its view since it last chose
//   request i16 [D, REQUEST_FIELDS]
//   state i16 [D, STATE_FIELDS], with `state` only
//   choices u8 [D, MAX_CHOICES] (libpkmn's choice bytes: type in bits 0-1,
//     data above; 0 past n), n u8 [D], at least 2
//   end_battle u32 [E], end_game u32 [E], end_result i8 [E] (P1's: 1 win,
//     -1 loss, 0 tie): the games that ended in this call; end_capped u8 [E],
//     1 for a tie by max_turns
//   end_team i32 [E, 2], end_prob f64 [E, 2]: each side's pool team and
//     the probability it was drawn with (-1 and 0 without a pool)
// `picks` is one index per decision, into its choices.
//
// `set_team_weights(w, role=-1)` sets the distribution new games draw teams
// from (f64 [pool], normalized; uniform until set), role 0's, 1's or both's
// (src/env.hpp: per seat, or per seat swapped in the odd battles after
// `set_alternate(True)`); `team_probs` (role 0's; `team_probs_of(role)`),
// `team_counts` (draws per team, both sides, since construction) and
// `team_names` are properties.
//
// `game_data()` gives libpkmn's tables for heuristic agents
// (ataraxos/eval/agents.py), as a dict of arrays indexed by the enums:
// move_bp, move_type, move_accuracy [MOVES] (None's row 0); species_types
// [SPECIES, 2], species_stats [SPECIES, 5] (HP, Atk, Def, Spe, Spc);
// type_chart [TYPES, TYPES] (effectiveness x 10); and the constant
// ARG_SWITCH.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <stdexcept>

#include <encode/battle/battle.h>
#include <encode/battle/key.h>
#include <encode/battle/policy.h>
#include <encode/tokens/pi4.h>
#include <encode/tokens/state-tokens.h>
#include <encode/tokens/tokens.h>
#include <libpkmn/pkmn.h>
#include <search/mmd/rollouts.h>
#include <showdown/teams.h>
#include <train/selfplay/client.h>
#include <train/selfplay/env.h>

namespace py = pybind11;

namespace {
namespace Tok = Encode::Tokens;
namespace SP = Train::SelfPlay;
namespace MMD = Search::MMD;
using Showdown::Binds;
using Showdown::RequestData;
using Showdown::Team;

// Loads team files in either Showdown export or Oak one-line format.
std::vector<Team> load_team_files(const std::vector<std::string> &files,
                                  size_t &errors,
                                  std::vector<std::string> *names = nullptr) {
  std::vector<Team> out;
  errors = 0;
  for (const std::string &file : files) {
    size_t e = 0;
    std::ifstream in(file);
    if (!in)
      throw std::runtime_error("can't read " + file);
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    const std::string first =
        Showdown::detail::trim(text.substr(0, text.find('\n')));
    if (first.starts_with("===")) {
      for (Showdown::NamedTeam &t : Showdown::parse_teams(text, e)) {
        out.push_back(std::move(t.team));
        if (names)
          names->push_back(std::move(t.name));
      }
    } else {
      for (Team &t : Showdown::parse_oak_teams(text, e)) {
        if (names)
          names->push_back("team_" + std::to_string(out.size()));
        out.push_back(std::move(t));
      }
    }
    errors += e;
  }
  return out;
}

// Oak Encode::Battle feature pack for evaluating .battle.net students in
// Showdown-view battles (distill/h2h.py).
constexpr size_t OAK_MON_FIELDS = 6;
constexpr size_t OAK_ACTIVE_DIM = Encode::Battle::Active::n_dim;

inline int16_t oak_move_index(PKMN::MoveSlot m) {
  using PKMN::Data::Move;
  if (m.id == Move::None || m.id == Move::Struggle || !m.pp)
    return -1;
  return int16_t((uint16_t(m.id) - 1) * Encode::Battle::Moves::n_pp +
                 Encode::Battle::ceil_log2_u8(m.pp) - 1);
}

inline float oak_bucket_hp(const PKMN::Pokemon &p) {
  const uint8_t bucket = Encode::Battle::Key::hp48(p.hp, p.stats.hp);
  return float(uint16_t(uint32_t(p.stats.hp) * bucket / 50)) /
         float(p.stats.hp);
}

inline void encode_oak_battle(const PKMN::Battle &battle,
                              const PKMN::Durations &durations, int16_t *mon,
                              float *hp, float *active) {
  std::fill(mon, mon + 2 * 6 * OAK_MON_FIELDS, int16_t(0));
  std::fill(hp, hp + 2 * 6, 0.0f);
  std::fill(active, active + 2 * OAK_ACTIVE_DIM, 0.0f);
  for (size_t s = 0; s < 2; s++) {
    const PKMN::Side &side = battle.sides[s];
    const PKMN::Duration &d = durations.get(s);
    for (size_t k = 0; k < 6; k++) {
      int16_t *m = mon + (s * 6 + k) * OAK_MON_FIELDS;
      for (size_t j = 2; j < OAK_MON_FIELDS; j++)
        m[j] = -1;
      const uint8_t id = side.order[k];
      if (id == 0)
        continue;
      const PKMN::Pokemon &p = side.pokemon[id - 1];
      if (p.hp == 0)
        continue;
      m[0] = int16_t(p.species);
      m[1] = int16_t(
          Encode::Battle::Status::get_status_index(p.status, d.sleep(k)));
      const auto &moves = k == 0 ? side.active.moves : p.moves;
      for (size_t j = 0; j < 4; j++)
        m[2 + j] = oak_move_index(moves[j]);
      hp[s * 6 + k] = oak_bucket_hp(p);
      if (k == 0)
        Encode::Battle::Active::write(side.active, d,
                                      active + s * OAK_ACTIVE_DIM);
    }
  }
}

// The pool's team names, kept beside the env.
struct Env : SP::Env {
  using SP::Env::Env;
  std::vector<std::string> names;
};
} // namespace

namespace {

template <typename T> py::array_t<T> array(std::vector<py::ssize_t> shape) {
  return py::array_t<T>(shape);
}

template <class Source> py::dict observe(const Source &env) {
  const auto &shards = env.shards();
  size_t D = 0, T = 0, E = 0;
  std::vector<size_t> d0(shards.size()), t0(shards.size()), e0(shards.size());
  for (size_t s = 0; s < shards.size(); s++) {
    d0[s] = D, t0[s] = T, e0[s] = E;
    D += shards[s].decisions.size();
    T += shards[s].tokens.size();
    E += shards[s].ends.size();
  }
  auto battle = array<uint32_t>({py::ssize_t(D)});
  auto game = array<uint32_t>({py::ssize_t(D)});
  auto player = array<uint8_t>({py::ssize_t(D)});
  auto tokens = array<int16_t>({py::ssize_t(T), py::ssize_t(Tok::COLUMNS)});
  auto offsets = array<int64_t>({py::ssize_t(D + 1)});
  auto request =
      array<int16_t>({py::ssize_t(D), py::ssize_t(Tok::REQUEST_FIELDS)});
  auto state = array<int16_t>(
      {py::ssize_t(env.state() ? D : 0), py::ssize_t(Tok::STATE_FIELDS)});
  auto choices =
      array<uint8_t>({py::ssize_t(D), py::ssize_t(Showdown::MAX_CHOICES)});
  auto n = array<uint8_t>({py::ssize_t(D)});
  auto end_battle = array<uint32_t>({py::ssize_t(E)});
  auto end_game = array<uint32_t>({py::ssize_t(E)});
  auto end_result = array<int8_t>({py::ssize_t(E)});
  auto end_capped = array<uint8_t>({py::ssize_t(E)});
  auto end_team = array<int32_t>({py::ssize_t(E), 2});
  auto end_prob = array<double>({py::ssize_t(E), 2});

  uint32_t *pb = battle.mutable_data();
  uint32_t *pg = game.mutable_data();
  uint8_t *pp = player.mutable_data();
  int16_t *pt = tokens.mutable_data();
  int64_t *po = offsets.mutable_data();
  int16_t *pr = request.mutable_data();
  int16_t *ps = state.mutable_data();
  uint8_t *pc = choices.mutable_data();
  uint8_t *pn = n.mutable_data();
  uint32_t *eb = end_battle.mutable_data();
  uint32_t *eg = end_game.mutable_data();
  int8_t *er = end_result.mutable_data();
  uint8_t *ec = end_capped.mutable_data();
  int32_t *et = end_team.mutable_data();
  double *ep = end_prob.mutable_data();
  po[D] = int64_t(T);
  {
    py::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic) num_threads(env.threads())
    for (size_t s = 0; s < shards.size(); s++) {
      const SP::Shard &sh = shards[s];
      int64_t at = int64_t(t0[s]);
      for (size_t k = 0; k < sh.decisions.size(); k++) {
        const SP::Decision &x = sh.decisions[k];
        const size_t i = d0[s] + k;
        pb[i] = x.battle;
        pg[i] = x.game;
        pp[i] = uint8_t(x.player);
        po[i] = at;
        at += sh.lengths[k];
        pn[i] = x.n;
        for (size_t c = 0; c < Showdown::MAX_CHOICES; c++) {
          pc[i * Showdown::MAX_CHOICES + c] = c < x.n ? x.options[c] : 0;
        }
      }
      std::memcpy(pt + t0[s] * Tok::COLUMNS, sh.tokens.data(),
                  sh.tokens.size() * sizeof(Tok::Token));
      std::memcpy(pr + d0[s] * Tok::REQUEST_FIELDS, sh.requests.data(),
                  sh.requests.size() * 2);
      if (env.state())
        std::memcpy(ps + d0[s] * Tok::STATE_FIELDS, sh.states.data(),
                    sh.states.size() * 2);
      for (size_t k = 0; k < sh.ends.size(); k++) {
        const SP::End &e = sh.ends[k];
        eb[e0[s] + k] = e.battle;
        eg[e0[s] + k] = e.game;
        er[e0[s] + k] = int8_t(e.outcome);
        ec[e0[s] + k] = e.capped;
        for (size_t side = 0; side < 2; side++) {
          et[(e0[s] + k) * 2 + side] = e.teams.index[side];
          ep[(e0[s] + k) * 2 + side] = e.teams.prob[side];
        }
      }
    }
  }
  py::dict out;
  out["battle"] = battle;
  out["game"] = game;
  out["player"] = player;
  out["tokens"] = tokens;
  out["offsets"] = offsets;
  out["request"] = request;
  if (env.state())
    out["state"] = state;
  out["choices"] = choices;
  out["n"] = n;
  out["end_battle"] = end_battle;
  out["end_game"] = end_game;
  out["end_result"] = end_result;
  out["end_capped"] = end_capped;
  out["end_team"] = end_team;
  out["end_prob"] = end_prob;
  return out;
}

// Rollouts' decisions: observe's dict (`battle` the rollout) with leaf u8
// [D], 1 where only the value is read, and root u32 [D].
py::dict observe_rollouts(const MMD::Rollouts &r) {
  py::dict out = observe(r);
  size_t D = 0;
  for (const auto &sh : r.shards())
    D += sh.decisions.size();
  auto leaf = array<uint8_t>({py::ssize_t(D)});
  auto root = array<uint32_t>({py::ssize_t(D)});
  size_t i = 0;
  for (size_t s = 0; s < r.shards().size(); s++) {
    for (size_t k = 0; k < r.shards()[s].decisions.size(); k++, i++) {
      leaf.mutable_data()[i] = r.leaves()[s][k];
      root.mutable_data()[i] =
          r.rollouts()[r.shards()[s].decisions[k].battle].root;
    }
  }
  out["leaf"] = leaf;
  out["root"] = root;
  return out;
}

// Prefill summaries of worlds `ws` (World's layout): tokens i16 [T,
// COLUMNS], offsets i64 [S + 1] over summaries, request i16 [S,
// REQUEST_FIELDS], summaries i64 [W + 1] (world w's are summaries[w]:
// summaries[w + 1]), t0 i64 [W], root u32 [W], source u8 [W] (0 a team, 1
// sets, 2 random).
py::dict layout_worlds(const std::vector<const MMD::World *> &ws) {
  size_t T = 0, S = 0;
  for (const auto *w : ws)
    T += w->tokens.size(), S += w->ends.size();
  auto tokens = array<int16_t>({py::ssize_t(T), py::ssize_t(Tok::COLUMNS)});
  auto offsets = array<int64_t>({py::ssize_t(S + 1)});
  auto request =
      array<int16_t>({py::ssize_t(S), py::ssize_t(Tok::REQUEST_FIELDS)});
  auto summaries = array<int64_t>({py::ssize_t(ws.size() + 1)});
  auto t0 = array<int64_t>({py::ssize_t(ws.size())});
  auto root = array<uint32_t>({py::ssize_t(ws.size())});
  auto source = array<uint8_t>({py::ssize_t(ws.size())});
  size_t t = 0, s = 0;
  for (size_t i = 0; i < ws.size(); i++) {
    const auto &w = *ws[i];
    std::memcpy(tokens.mutable_data() + t * Tok::COLUMNS, w.tokens.data(),
                w.tokens.size() * sizeof(Tok::Token));
    summaries.mutable_data()[i] = int64_t(s);
    std::memcpy(request.mutable_data() + s * Tok::REQUEST_FIELDS,
                w.requests.data(), w.requests.size() * 2);
    for (const uint32_t e : w.ends)
      offsets.mutable_data()[++s] = int64_t(t + e);
    t += w.tokens.size();
    t0.mutable_data()[i] = w.t0;
    root.mutable_data()[i] = w.root;
    source.mutable_data()[i] = uint8_t(w.source);
  }
  offsets.mutable_data()[0] = 0;
  summaries.mutable_data()[ws.size()] = int64_t(s);
  py::dict out;
  out["tokens"] = tokens;
  out["offsets"] = offsets;
  out["request"] = request;
  out["summaries"] = summaries;
  out["t0"] = t0;
  out["root"] = root;
  out["source"] = source;
  return out;
}

py::dict game_data() {
  namespace D = PKMN::Data;
  constexpr size_t MOVES = Showdown::MOVE_COUNT,
                   SPECIES = Showdown::SPECIES_COUNT, TYPES = 15;
  auto move_bp = array<int16_t>({py::ssize_t(MOVES)});
  auto move_type = array<int16_t>({py::ssize_t(MOVES)});
  auto move_accuracy = array<int16_t>({py::ssize_t(MOVES)});
  for (uint16_t m = 0; m < MOVES; m++) {
    const bool none = m == 0;
    move_bp.mutable_data()[m] = none ? 0 : D::move_data(m).bp;
    move_type.mutable_data()[m] = none ? 0 : int16_t(D::move_data(m).type);
    // MOVE_DATA's accuracy is out of 255.
    move_accuracy.mutable_data()[m] =
        none ? 0 : int16_t(D::move_data(m).accuracy * 100 / 255);
  }
  auto types = array<int16_t>({py::ssize_t(SPECIES), 2});
  auto stats = array<int16_t>({py::ssize_t(SPECIES), 5});
  std::fill(types.mutable_data(), types.mutable_data() + types.size(), 0);
  std::fill(stats.mutable_data(), stats.mutable_data() + stats.size(), 0);
  for (uint16_t s = 1; s < SPECIES; s++) {
    const auto d = D::get_species_data(D::Species(s));
    const auto &b = d.base_stats;
    const int16_t row[5] = {b.hp, b.atk, b.def, b.spe, b.spc};
    for (size_t i = 0; i < 2; i++)
      types.mutable_data()[s * 2 + i] = int16_t(d.types[i]);
    for (size_t i = 0; i < 5; i++)
      stats.mutable_data()[s * 5 + i] = row[i];
  }
  auto chart = array<int16_t>({py::ssize_t(TYPES), py::ssize_t(TYPES)});
  for (uint8_t a = 0; a < TYPES; a++) {
    for (uint8_t d = 0; d < TYPES; d++) {
      chart.mutable_data()[a * TYPES + d] =
          int16_t(int(D::TYPE_CHART[a][d]) * 10 / 2);
    }
  }
  py::dict out;
  out["move_bp"] = move_bp;
  out["move_type"] = move_type;
  out["move_accuracy"] = move_accuracy;
  out["species_types"] = types;
  out["species_stats"] = stats;
  out["type_chart"] = chart;
  out["ARG_SWITCH"] = int(Showdown::ArgType::Switch);
  return out;
}

} // namespace

PYBIND11_MODULE(pyoakenv, m) {
  m.doc() = "Lockstep Gen 1 self-play over libpkmn (src/env.hpp).";
  m.attr("COLUMNS") = int(Tok::COLUMNS);
  m.attr("REQUEST_FIELDS") = int(Tok::REQUEST_FIELDS);
  m.attr("STATE_FIELDS") = int(Tok::STATE_FIELDS);
  m.attr("MAX_CHOICES") = int(Showdown::MAX_CHOICES);
  m.def("game_data", &game_data);

  py::class_<Env>(m, "SelfPlay")
      .def(py::init([](size_t battles, uint64_t seed,
                       std::vector<std::string> teams, uint16_t max_turns,
                       size_t shards, int threads, bool state) {
             size_t errors = 0;
             std::vector<std::string> names;
             std::vector<Showdown::Team> pool =
                 load_team_files(teams, errors, &names);
             if (!teams.empty() && pool.empty())
               throw std::invalid_argument("no team parses");
             if (errors)
               py::print("pyoakenv:", errors, "teams don't parse, skipped");
             Env *env = new Env(battles, seed, shards, threads, std::move(pool),
                                max_turns, state);
             env->names = std::move(names);
             return env;
           }),
           py::arg("battles"), py::arg("seed") = 1,
           py::arg("teams") = std::vector<std::string>{},
           py::arg("max_turns") = 0, py::arg("shards") = 64,
           py::arg("threads") = 8, py::arg("state") = false)
      .def("reset",
           [](Env &env) {
             {
               py::gil_scoped_release release;
               env.reset();
             }
             return observe(env);
           })
      .def(
          "step",
          [](Env &env,
             py::array_t<uint8_t, py::array::c_style | py::array::forcecast>
                 picks) {
            if (picks.ndim() != 1 || size_t(picks.size()) != env.decisions()) {
              throw std::invalid_argument("step: one pick per decision");
            }
            const uint8_t *p = picks.data();
            size_t i = 0;
            for (const SP::Shard &sh : env.shards()) {
              for (const SP::Decision &x : sh.decisions) {
                if (p[i++] >= x.n)
                  throw std::invalid_argument("step: a pick past its choices");
              }
            }
            {
              py::gil_scoped_release release;
              env.step({p, size_t(picks.size())});
            }
            return observe(env);
          },
          py::arg("picks"))
      .def(
          "set_team_weights",
          [](Env &env,
             py::array_t<double, py::array::c_style | py::array::forcecast> w,
             int role) {
            if (w.ndim() != 1)
              throw std::invalid_argument(
                  "set_team_weights: one weight per team");
            env.set_team_weights(
                std::vector<double>(w.data(), w.data() + w.size()), role);
          },
          py::arg("w"), py::arg("role") = -1)
      .def("set_alternate", &Env::set_alternate, py::arg("on"))
      .def(
          "team_probs_of",
          [](const Env &env, int role) {
            if (role < 0 || role > 1)
              throw std::invalid_argument("role is 0 or 1");
            const auto &p = env.team_probs(role);
            return py::array_t<double>(py::ssize_t(p.size()), p.data());
          },
          py::arg("role"))
      .def_property_readonly("team_probs",
                             [](const Env &env) {
                               const auto &p = env.team_probs();
                               return py::array_t<double>(py::ssize_t(p.size()),
                                                          p.data());
                             })
      .def_property_readonly(
          "team_counts",
          [](const Env &env) {
            auto out = array<int64_t>({py::ssize_t(env.pool_size())});
            int64_t *o = out.mutable_data();
            std::fill(o, o + env.pool_size(), 0);
            for (const SP::Shard &sh : env.shards()) {
              for (size_t i = 0; i < sh.team_counts.size(); i++)
                o[i] += sh.team_counts[i];
            }
            return out;
          })
      .def_property_readonly("team_names",
                             [](const Env &env) { return env.names; })
      .def_property_readonly("battles", &Env::size)
      .def_property_readonly("decisions", &Env::decisions)
      .def("set_keep_after", &Env::set_keep_after, py::arg("on"))
      .def("set_light", &Env::set_light, py::arg("on"))
      // oak's .battle.data (battle_data.hpp's `oak`; 2026-11-26, the rby4 ->
      // oak distill): set_oak(on); set_oak_targets(p f32 [D, 9] over each
      // decision's options, v f32 [D] P1's value) before each step;
      // take_oak() -> (bytes, games) finished since the last call.
      .def("set_oak", &Env::set_oak, py::arg("on"))
      .def("set_oak_targets",
           [](Env &env,
              py::array_t<float, py::array::c_style | py::array::forcecast> p,
              py::array_t<float, py::array::c_style | py::array::forcecast> v) {
             const auto D = py::ssize_t(env.decisions());
             if (p.ndim() != 2 || p.shape(0) != D ||
                 p.shape(1) != py::ssize_t(Showdown::MAX_CHOICES) ||
                 v.ndim() != 1 || v.shape(0) != D)
               throw std::invalid_argument("set_oak_targets: p [D, 9], v [D]");
             env.set_oak_targets(p.data(), v.data());
           })
      // battle b's libpkmn bytes now (tests/py/check_oak_frames.py).
      .def("battle_bytes",
           [](const Env &env, size_t b) {
             const auto &x = env.battle(b).battle;
             return py::bytes(reinterpret_cast<const char *>(x.bytes),
                              sizeof(x.bytes));
           })
      .def("take_oak",
           [](Env &env) {
             auto [bytes, n] = env.take_oak();
             return py::make_tuple(py::bytes(bytes.data(), bytes.size()), n);
           })
      .def_property_readonly("stats",
                             [](const Env &env) {
                               uint64_t forced = 0, games = 0, capped = 0;
                               for (const SP::Shard &sh : env.shards()) {
                                 forced += sh.forced;
                                 games += sh.games;
                                 capped += sh.capped;
                               }
                               py::dict out;
                               out["forced"] = forced;
                               out["games"] = games;
                               out["capped"] = capped;
                               return out;
                             })
      // pi4's input (src/pi4.hpp, docs/pi4.md) for the last gather. With
      // `rows` (training) one row per battle with a decision, each player's
      // choices filled where it decides; else one row per decision, only the
      // deciding player's (evals, an agent per seat). state i16 [R, 2,
      // PI4_FIELDS] (from P1's side, then P2's), request i16 [R, 2,
      // REQUEST_FIELDS] (each player's current request), choices u8 [R, 2,
      // 9] and n u8 [R, 2] (n 1 where a side doesn't decide in the row),
      // battle and game u32 [R], player u8 [R] (the first deciding player),
      // dec i64 [R, 2] (the decision each side's pick answers, -1 none).
      // Needs `state` (light or not).
      .def(
          "pi4_obs",
          [](Env &env, bool rows) {
            if (!env.tracking())
              throw std::logic_error("pi4_obs needs state=True");
            const auto &shards = env.shards();
            const size_t S = shards.size();
            std::vector<size_t> r0(S), dbase(S);
            size_t R = 0, D = 0;
            for (size_t s = 0; s < S; s++) {
              r0[s] = R;
              dbase[s] = D;
              uint32_t last = UINT32_MAX;
              for (const SP::Decision &x : shards[s].decisions) {
                if (!rows || x.battle != last)
                  R++;
                last = x.battle;
              }
              D += shards[s].decisions.size();
            }
            constexpr size_t C = Showdown::MAX_CHOICES, F = Tok::PI4_FIELDS,
                             Q = Tok::REQUEST_FIELDS;
            auto state = array<int16_t>({py::ssize_t(R), 2, py::ssize_t(F)});
            auto request = array<int16_t>({py::ssize_t(R), 2, py::ssize_t(Q)});
            auto choices = array<uint8_t>({py::ssize_t(R), 2, py::ssize_t(C)});
            auto n = array<uint8_t>({py::ssize_t(R), 2});
            auto battle = array<uint32_t>({py::ssize_t(R)});
            auto game = array<uint32_t>({py::ssize_t(R)});
            auto player = array<uint8_t>({py::ssize_t(R)});
            auto dec = array<int64_t>({py::ssize_t(R), 2});
            int16_t *ps = state.mutable_data();
            int16_t *pq = request.mutable_data();
            uint8_t *pc = choices.mutable_data();
            uint8_t *pn = n.mutable_data();
            uint32_t *pb = battle.mutable_data();
            uint32_t *pg = game.mutable_data();
            uint8_t *pp = player.mutable_data();
            int64_t *pd = dec.mutable_data();
            std::fill(pc, pc + R * 2 * C, uint8_t(0));
            std::fill(pn, pn + R * 2, uint8_t(1));
            std::fill(pd, pd + R * 2, int64_t(-1));
            {
              py::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic) num_threads(env.threads())
              for (size_t s = 0; s < S; s++) {
                const SP::Shard &sh = shards[s];
                size_t r = r0[s];
                uint32_t last = UINT32_MAX;
                for (size_t k = 0; k < sh.decisions.size(); k++) {
                  const SP::Decision &x = sh.decisions[k];
                  if (k > 0 && (!rows || x.battle != last))
                    r++;
                  if (k == 0 || !rows || x.battle != last) {
                    const SP::BattleData &d = env.battle(x.battle);
                    pb[r] = x.battle;
                    pg[r] = x.game;
                    pp[r] = x.player;
                    Tok::encode_pi4(d, ps + r * 2 * F);
                    for (uint8_t q = 0; q < 2; q++)
                      Tok::encode(d.request[q], pq + (r * 2 + q) * Q);
                  }
                  last = x.battle;
                  for (size_t c = 0; c < x.n; c++)
                    pc[(r * 2 + x.player) * C + c] = x.options[c];
                  pn[r * 2 + x.player] = x.n;
                  pd[r * 2 + x.player] = int64_t(dbase[s] + k);
                }
              }
            }
            py::dict out;
            out["state"] = state;
            out["request"] = request;
            out["choices"] = choices;
            out["n"] = n;
            out["battle"] = battle;
            out["game"] = game;
            out["player"] = player;
            out["dec"] = dec;
            return out;
          },
          py::arg("rows") = true)
      // The last gather's decisions as the perfect-info net's input
      // (src/pi_env.hpp's encode on the battle and its chance durations), for
      // a pi net against a Showdown-view net (ataraxos/eval/pi_h2h.py): mon,
      // hp, active as ataraxos_pi's; policy i16 [D, 2, 9] and n u8 [D, 2]
      // with only the deciding player's side filled (its choices in this
      // env's order; the other side n 1).
      .def("pi_obs",
           [](Env &env) {
             const auto D = py::ssize_t(env.decisions()),
                        C = py::ssize_t(Showdown::MAX_CHOICES);
             auto mon = array<int16_t>({D, 2, 6, py::ssize_t(OAK_MON_FIELDS)});
             auto hp = array<float>({D, 2, 6});
             auto active = array<float>({D, 2, py::ssize_t(OAK_ACTIVE_DIM)});
             auto policy = array<int16_t>({D, 2, C});
             auto n = array<uint8_t>({D, 2});
             std::fill(policy.mutable_data(),
                       policy.mutable_data() + policy.size(), int16_t(0));
             std::fill(n.mutable_data(), n.mutable_data() + n.size(),
                       uint8_t(1));
             size_t i = 0;
             for (const SP::Shard &sh : env.shards()) {
               for (const SP::Decision &x : sh.decisions) {
                 const SP::BattleData &d = env.battle(x.battle);
                 const PKMN::Battle &b = d.state();
                 encode_oak_battle(
                     b, PKMN::view(PKMN::durations(d.options)),
                     mon.mutable_data() + i * 2 * 6 * OAK_MON_FIELDS,
                     hp.mutable_data() + i * 2 * 6,
                     active.mutable_data() + i * 2 * OAK_ACTIVE_DIM);
                 const std::span<const pkmn_choice> legal{
                     d.legal[x.player].data(), d.n_legal[x.player]};
                 int16_t *pol = policy.mutable_data() + (i * 2 + x.player) * C;
                 for (size_t k = 0; k < x.n; k++) {
                   const pkmn_choice c =
                       Showdown::engine_choice(x.options[k], legal);
                   pol[k] = int16_t(
                       Encode::Battle::Policy::get_index(b.sides[x.player], c));
                 }
                 n.mutable_data()[i * 2 + x.player] = x.n;
                 i++;
               }
             }
             py::dict out;
             out["mon"] = mon;
             out["hp"] = hp;
             out["active"] = active;
             out["policy"] = policy;
             out["n"] = n;
             return out;
           })
      .def_property_readonly("stats", [](const Env &env) {
        uint64_t forced = 0, games = 0, capped = 0;
        for (const SP::Shard &sh : env.shards()) {
          forced += sh.forced, games += sh.games, capped += sh.capped;
        }
        py::dict d;
        d["forced"] = forced; // one-choice requests answered without the net
        d["errors"] = 0;      // picks Showdown would reject: none in Gen 1
        d["games"] = games;
        d["capped"] = capped; // games ended by max_turns
        return d;
      });

  // src/rollouts.hpp. Rollouts(teams, keep, shards=64, threads=8,
  // state=True, ratio=0.1): the sampler's pool (Showdown export files) and
  // its rank-decay prior; `keep` the foe's prefill summaries kept.
  py::class_<MMD::Rollouts>(m, "Rollouts")
      .def(py::init([](std::vector<std::string> teams, size_t keep,
                       size_t shards, int threads, bool state, double ratio) {
             size_t errors = 0;
             std::vector<Showdown::Team> pool = load_team_files(teams, errors);
             if (pool.empty())
               throw std::invalid_argument("no team parses");
             auto *r = new MMD::Rollouts(std::move(pool), keep, shards, threads,
                                         state);
             r->pool() = Determinize::Pool(r->pool().teams, ratio);
             return r;
           }),
           py::arg("teams"), py::arg("keep"), py::arg("shards") = 64,
           py::arg("threads") = 8, py::arg("state") = true,
           py::arg("ratio") = 0.1)
      .def("clear", &MMD::Rollouts::clear)
      .def(
          "set_prior",
          [](MMD::Rollouts &r,
             py::array_t<double, py::array::c_style | py::array::forcecast> w) {
            if (size_t(w.size()) != r.pool().teams.size())
              throw std::invalid_argument("set_prior: one weight per team");
            r.pool().set_prior({w.data(), size_t(w.size())});
          },
          py::arg("w"))
      // a search at a SelfPlay battle's decision (the env with state and
      // set_keep_after(True)); returns the root. `truth`: every world has
      // the foe's true sets (tests)
      .def(
          "add_selfplay",
          [](MMD::Rollouts &r, const Env &env, size_t b, uint8_t p,
             uint32_t worlds, uint32_t reps, uint16_t depth, uint64_t seed,
             bool truth) {
            const SP::BattleData &d = env.battle(b);
            if (!d.track || !d.keep_after)
              throw std::invalid_argument(
                  "add_selfplay: the env needs state and keep_after");
            if (!d.needs_choice(p))
              throw std::invalid_argument("add_selfplay: no decision there");
            py::gil_scoped_release release;
            const Determinize::Guess g =
                Determinize::true_guess(d.bk[p], d.state().sides[1 - p]);
            return r.add(p, d.bk[p], d.history[p], d.after[p], d.request[p],
                         {d.option[p].data(), d.n_option[p]}, d.binds, worlds,
                         reps, depth, seed, truth ? &g : nullptr);
          },
          py::arg("env"), py::arg("battle"), py::arg("player"),
          py::arg("worlds"), py::arg("reps"), py::arg("depth"), py::arg("seed"),
          py::arg("truth") = false)
      // a search at the ladder Client's request now (ataraxos_client's
      // Client, which keeps no Binds: Binds{}); returns the root
      .def(
          "add_client",
          [](MMD::Rollouts &r, const SP::TokenClient &c, uint32_t worlds,
             uint32_t reps, uint16_t depth, uint64_t seed) {
            if (c.req.kind == Showdown::RequestData::Wait || c.n == 0)
              throw std::invalid_argument("add_client: no decision");
            py::gil_scoped_release release;
            return r.add(c.viewer(), c.bookkeeping(), c.history(), c.after(),
                         c.req, {c.options.data(), c.n}, Showdown::Binds{},
                         worlds, reps, depth, seed);
          },
          py::arg("client"), py::arg("worlds"), py::arg("reps"),
          py::arg("depth"), py::arg("seed"))
      // each world's foe prefill (layout_worlds) and each rollout's world
      // u32 [N], action u8 [N], differs u8 [N]
      .def("layout",
           [](const MMD::Rollouts &r) {
             std::vector<const MMD::World *> ws;
             for (const auto &w : r.worlds())
               ws.push_back(&w);
             py::dict out = layout_worlds(ws);
             const auto &rs = r.rollouts();
             auto world = array<uint32_t>({py::ssize_t(rs.size())});
             auto action = array<uint8_t>({py::ssize_t(rs.size())});
             auto differs = array<uint8_t>({py::ssize_t(rs.size())});
             for (size_t i = 0; i < rs.size(); i++) {
               world.mutable_data()[i] = rs[i].world;
               action.mutable_data()[i] = rs[i].action;
               differs.mutable_data()[i] = rs[i].differs;
             }
             out["world"] = world;
             out["action"] = action;
             out["differs"] = differs;
             return out;
           })
      // a joint root at a SelfPlay battle's decision (add_selfplay's env),
      // `a` of our types and `b` of the foe's; returns the joint root.
      // `truth`: the foe's types all take its true sets (tests)
      .def(
          "add_joint_selfplay",
          [](MMD::Rollouts &r, const Env &env, size_t b, uint8_t p,
             uint8_t types_a, uint8_t types_b, uint16_t depth, uint64_t seed,
             bool truth) {
            const SP::BattleData &d = env.battle(b);
            if (!d.track || !d.keep_after)
              throw std::invalid_argument(
                  "add_joint_selfplay: the env needs state and keep_after");
            if (!d.needs_choice(p))
              throw std::invalid_argument(
                  "add_joint_selfplay: no decision there");
            if (!types_a || !types_b)
              throw std::invalid_argument(
                  "add_joint_selfplay: a type a side at least");
            py::gil_scoped_release release;
            const Determinize::Guess g =
                Determinize::true_guess(d.bk[p], d.state().sides[1 - p]);
            return r.add_joint(
                p, d.bk[p], d.history[p], d.after[p], d.request[p],
                {d.option[p].data(), d.n_option[p]}, d.binds, types_a, types_b,
                depth, seed, truth ? &g : nullptr);
          },
          py::arg("env"), py::arg("battle"), py::arg("player"), py::arg("a"),
          py::arg("b"), py::arg("depth"), py::arg("seed"),
          py::arg("truth") = false)
      // a joint root at the ladder Client's request now (Binds{})
      .def(
          "add_joint_client",
          [](MMD::Rollouts &r, const SP::TokenClient &c, uint8_t types_a,
             uint8_t types_b, uint16_t depth, uint64_t seed) {
            if (c.req.kind == Showdown::RequestData::Wait || c.n == 0)
              throw std::invalid_argument("add_joint_client: no decision");
            if (!types_a || !types_b)
              throw std::invalid_argument(
                  "add_joint_client: a type a side at least");
            py::gil_scoped_release release;
            return r.add_joint(c.viewer(), c.bookkeeping(), c.history(),
                               c.after(), c.req, {c.options.data(), c.n},
                               Showdown::Binds{}, types_a, types_b, depth,
                               seed);
          },
          py::arg("client"), py::arg("a"), py::arg("b"), py::arg("depth"),
          py::arg("seed"))
      .def("clear_rollouts", &MMD::Rollouts::clear_rollouts)
      // this round's joint rollouts: cells i64 [K, 6], each (root, a, b, i,
      // j, count)
      .def(
          "schedule",
          [](MMD::Rollouts &r,
             py::array_t<int64_t, py::array::c_style | py::array::forcecast>
                 cells) {
            if (cells.ndim() != 2 || cells.shape(1) != 6)
              throw std::invalid_argument("schedule: cells [K, 6]");
            const int64_t *c = cells.data();
            for (py::ssize_t k = 0; k < cells.shape(0); k++, c += 6) {
              const auto &js = r.joints();
              if (c[0] < 0 || size_t(c[0]) >= js.size())
                throw std::invalid_argument("schedule: no such root");
              const auto &J = js[size_t(c[0])];
              if (c[1] < 0 || c[1] >= J.a || c[2] < 0 || c[2] >= J.b ||
                  c[5] < 0)
                throw std::invalid_argument("schedule: bad cell");
              if (c[3] < 0 || c[3] >= r.types()[J.first + c[1]].n || c[4] < 0 ||
                  c[4] >= r.types()[J.first + J.a + c[2]].n) {
                throw std::invalid_argument("schedule: bad choice");
              }
              r.schedule(size_t(c[0]), uint8_t(c[1]), uint8_t(c[2]),
                         uint8_t(c[3]), uint8_t(c[4]), uint32_t(c[5]));
            }
          },
          py::arg("cells"))
      // the joint roots' types, in order (root r's are first[r]:first[r] +
      // a[r] ours, A0 first, then b[r] the foe's): layout()'s prefill arrays
      // over types (each type's summaries before its root decision; none
      // for A0) and per type side u8, real u8, n u8, choices u8 [Y,
      // MAX_CHOICES], decides u8, source u8; the root decisions, one row a
      // type (run where decides): dec_tokens i16, dec_offsets i64 [Y + 1],
      // dec_request i16 [Y, REQUEST_FIELDS], dec_state i16 [Y,
      // STATE_FIELDS] (with state); per joint root first u32, a u8, b u8,
      // player u8
      .def("joint_layout",
           [](const MMD::Rollouts &r) {
             const auto &ts = r.types();
             const size_t Y = ts.size();
             std::vector<const MMD::World *> ws;
             size_t T = 0;
             for (const auto &t : ts)
               ws.push_back(&t.prefill), T += t.chunk.size();
             py::dict out = layout_worlds(ws);
             auto side = array<uint8_t>({py::ssize_t(Y)});
             auto real = array<uint8_t>({py::ssize_t(Y)});
             auto n = array<uint8_t>({py::ssize_t(Y)});
             auto decides = array<uint8_t>({py::ssize_t(Y)});
             auto choices = array<uint8_t>(
                 {py::ssize_t(Y), py::ssize_t(Showdown::MAX_CHOICES)});
             auto tokens =
                 array<int16_t>({py::ssize_t(T), py::ssize_t(Tok::COLUMNS)});
             auto offsets = array<int64_t>({py::ssize_t(Y + 1)});
             auto request = array<int16_t>(
                 {py::ssize_t(Y), py::ssize_t(Tok::REQUEST_FIELDS)});
             auto state = array<int16_t>({py::ssize_t(r.state() ? Y : 0),
                                          py::ssize_t(Tok::STATE_FIELDS)});
             size_t at = 0;
             for (size_t y = 0; y < Y; y++) {
               const auto &t = ts[y];
               side.mutable_data()[y] = t.side;
               real.mutable_data()[y] = t.real;
               n.mutable_data()[y] = t.n;
               decides.mutable_data()[y] = t.decides;
               for (size_t c = 0; c < Showdown::MAX_CHOICES; c++) {
                 choices.mutable_data()[y * Showdown::MAX_CHOICES + c] =
                     c < t.n ? t.options[c] : 0;
               }
               offsets.mutable_data()[y] = int64_t(at);
               std::memcpy(tokens.mutable_data() + at * Tok::COLUMNS,
                           t.chunk.data(), t.chunk.size() * sizeof(Tok::Token));
               at += t.chunk.size();
               Tok::encode(t.request,
                           request.mutable_data() + y * Tok::REQUEST_FIELDS);
               if (r.state())
                 Tok::encode_state(t.bk, state.mutable_data() +
                                             y * Tok::STATE_FIELDS);
             }
             offsets.mutable_data()[Y] = int64_t(at);
             const auto &js = r.joints();
             auto first = array<uint32_t>({py::ssize_t(js.size())});
             auto ja = array<uint8_t>({py::ssize_t(js.size())});
             auto jb = array<uint8_t>({py::ssize_t(js.size())});
             auto player = array<uint8_t>({py::ssize_t(js.size())});
             for (size_t i = 0; i < js.size(); i++) {
               first.mutable_data()[i] = js[i].first;
               ja.mutable_data()[i] = js[i].a;
               jb.mutable_data()[i] = js[i].b;
               player.mutable_data()[i] = js[i].player;
             }
             out["side"] = side;
             out["real"] = real;
             out["n"] = n;
             out["choices"] = choices;
             out["decides"] = decides;
             out["dec_tokens"] = tokens;
             out["dec_offsets"] = offsets;
             out["dec_request"] = request;
             if (r.state())
               out["dec_state"] = state;
             out["first"] = first;
             out["a"] = ja;
             out["b"] = jb;
             out["player"] = player;
             return out;
           })
      // each rollout's root u32, a u8, b u8, action u8, foe_action u8,
      // value f32 (ours), differs u8, done u8 (joint ones after a round)
      .def("joint_values",
           [](const MMD::Rollouts &r) {
             const auto &rs = r.rollouts();
             const py::ssize_t N = py::ssize_t(rs.size());
             auto root = array<uint32_t>({N});
             auto a = array<uint8_t>({N});
             auto b = array<uint8_t>({N});
             auto action = array<uint8_t>({N});
             auto foe_action = array<uint8_t>({N});
             auto value = array<float>({N});
             auto differs = array<uint8_t>({N});
             auto done = array<uint8_t>({N});
             for (size_t i = 0; i < rs.size(); i++) {
               const auto &x = rs[i];
               root.mutable_data()[i] = x.root;
               a.mutable_data()[i] = x.a;
               b.mutable_data()[i] = x.b;
               action.mutable_data()[i] = x.action;
               foe_action.mutable_data()[i] = x.foe_action;
               value.mutable_data()[i] = x.value;
               differs.mutable_data()[i] = x.differs;
               done.mutable_data()[i] = x.done;
             }
             py::dict out;
             out["root"] = root;
             out["a"] = a;
             out["b"] = b;
             out["action"] = action;
             out["foe_action"] = foe_action;
             out["value"] = value;
             out["differs"] = differs;
             out["done"] = done;
             return out;
           })
      .def(
          "start",
          [](MMD::Rollouts &r, uint64_t seed) {
            {
              py::gil_scoped_release release;
              r.start(seed);
              r.release();
            }
            return observe_rollouts(r);
          },
          py::arg("seed"))
      .def(
          "step",
          [](MMD::Rollouts &r,
             py::array_t<uint8_t, py::array::c_style | py::array::forcecast>
                 picks,
             py::array_t<float, py::array::c_style | py::array::forcecast>
                 values) {
            size_t D = 0;
            for (const auto &sh : r.shards())
              D += sh.decisions.size();
            if (size_t(picks.size()) != D || size_t(values.size()) != D) {
              throw std::invalid_argument(
                  "step: one pick and value per decision");
            }
            {
              py::gil_scoped_release release;
              r.step({picks.data(), D}, {values.data(), D});
            }
            return observe_rollouts(r);
          },
          py::arg("picks"), py::arg("values"))
      .def_property_readonly("done", &MMD::Rollouts::done)
      .def_property_readonly(
          "rollouts",
          [](const MMD::Rollouts &r) { return r.rollouts().size(); })
      .def(
          "q",
          [](const MMD::Rollouts &r, size_t root) {
            const std::vector<double> q = r.q(root);
            return py::array_t<double>(py::ssize_t(q.size()), q.data());
          },
          py::arg("root"));

  // Tokenizing Showdown client (train/selfplay/client.h), for arena and bots.
  py::class_<SP::TokenClient>(m, "Client")
      .def(py::init<>())
      .def(
          "feed",
          [](SP::TokenClient &c, const std::string &message) {
            c.feed(message);
          },
          py::arg("message"))
      .def(
          "request",
          [](SP::TokenClient &c, const std::string &text) {
            return c.request(text);
          },
          py::arg("json"))
      .def("choice", &SP::TokenClient::choice, py::arg("i"))
      .def("choose", &SP::TokenClient::choose, py::arg("i"))
      .def("revealed", &SP::TokenClient::revealed, py::arg("i"))
      .def_property_readonly("n",
                             [](const SP::TokenClient &c) { return int(c.n); })
      .def("viewer", &SP::TokenClient::viewer)
      .def("unknown",
           [](SP::TokenClient &c) {
             std::vector<std::string> out = std::move(c.unknown);
             c.unknown.clear();
             return out;
           })
      .def("take", [](SP::TokenClient &c) {
        const size_t T = c.tokens.size();
        py::array_t<int16_t> tokens(
            {py::ssize_t(T), py::ssize_t(Tok::COLUMNS)});
        std::memcpy(tokens.mutable_data(), c.tokens.data(),
                    T * sizeof(Tok::Token));
        c.tokens.clear();
        py::array_t<int64_t> offsets(2);
        offsets.mutable_data()[0] = 0;
        offsets.mutable_data()[1] = int64_t(T);
        py::array_t<int16_t> request(
            {py::ssize_t(1), py::ssize_t(Tok::REQUEST_FIELDS)});
        std::memcpy(request.mutable_data(), c.fields.data(),
                    Tok::REQUEST_FIELDS * sizeof(int16_t));
        py::array_t<uint8_t> choices(
            {py::ssize_t(1), py::ssize_t(Showdown::MAX_CHOICES)});
        for (size_t i = 0; i < Showdown::MAX_CHOICES; i++)
          choices.mutable_data()[i] = i < c.n ? c.options[i] : 0;
        py::array_t<uint8_t> n(1);
        n.mutable_data()[0] = c.n;
        py::array_t<int16_t> state(
            {py::ssize_t(1), py::ssize_t(Tok::STATE_FIELDS)});
        std::memcpy(state.mutable_data(), c.state().data(),
                    Tok::STATE_FIELDS * sizeof(int16_t));
        py::dict out;
        out["tokens"] = tokens;
        out["offsets"] = offsets;
        out["request"] = request;
        out["choices"] = choices;
        out["n"] = n;
        out["state"] = state;
        return out;
      });
}
