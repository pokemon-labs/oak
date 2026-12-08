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
#include <encode/tokens/rby5.h>
#include <encode/tokens/state-tokens.h>
#include <encode/tokens/tokens.h>
#include <libpkmn/pkmn.h>
#include <search/mmd/rby5-rollouts.h>
#include <search/mmd/rollouts.h>
#include <showdown/teams.h>
#include <train/selfplay/client.h>
#include <train/selfplay/env.h>
#include <train/selfplay/rby5-env.h>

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

struct Rby5PyEnv : SP::Rby5Env {
  using SP::Rby5Env::Rby5Env;
  std::vector<std::string> names;
};
} // namespace

namespace {

template <typename T> py::array_t<T> array(std::vector<py::ssize_t> shape) {
  return py::array_t<T>(shape);
}

py::dict observe_rby5(const SP::Rby5Env &env) {
  namespace R5 = Encode::Rby5;
  const auto &shards = env.shards();
  size_t D = 0, E = 0;
  std::vector<size_t> d0(shards.size()), e0(shards.size());
  for (size_t s = 0; s < shards.size(); s++) {
    d0[s] = D, e0[s] = E;
    D += shards[s].decisions.size();
    E += shards[s].ends.size();
  }
  auto battle = array<uint32_t>({py::ssize_t(D)});
  auto game = array<uint32_t>({py::ssize_t(D)});
  auto player = array<uint8_t>({py::ssize_t(D)});
  auto u8 = array<uint8_t>({py::ssize_t(D), py::ssize_t(R5::U8_FIELDS)});
  auto i16 = array<int16_t>({py::ssize_t(D), py::ssize_t(R5::I16_FIELDS)});
  auto legal = array<bool>({py::ssize_t(D), py::ssize_t(R5::ACTIONS)});
  auto end_battle = array<uint32_t>({py::ssize_t(E)});
  auto end_game = array<uint32_t>({py::ssize_t(E)});
  auto end_result = array<int8_t>({py::ssize_t(E)});
  auto end_capped = array<uint8_t>({py::ssize_t(E)});
  auto end_team = array<int32_t>({py::ssize_t(E), 2});
  auto end_prob = array<double>({py::ssize_t(E), 2});

  uint32_t *pb = battle.mutable_data();
  uint32_t *pg = game.mutable_data();
  uint8_t *pp = player.mutable_data();
  uint8_t *pu8 = u8.mutable_data();
  int16_t *pi16 = i16.mutable_data();
  bool *pl = legal.mutable_data();
  uint32_t *eb = end_battle.mutable_data();
  uint32_t *eg = end_game.mutable_data();
  int8_t *er = end_result.mutable_data();
  uint8_t *ec = end_capped.mutable_data();
  int32_t *et = end_team.mutable_data();
  double *ep = end_prob.mutable_data();
  {
    py::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic) num_threads(env.threads())
    for (size_t s = 0; s < shards.size(); s++) {
      const SP::Rby5Shard &sh = shards[s];
      for (size_t k = 0; k < sh.decisions.size(); k++) {
        const SP::Rby5Decision &x = sh.decisions[k];
        const size_t i = d0[s] + k;
        pb[i] = x.battle;
        pg[i] = x.game;
        pp[i] = x.player;
      }
      if (!sh.u8.empty()) {
        std::memcpy(pu8 + d0[s] * R5::U8_FIELDS, sh.u8.data(), sh.u8.size());
        std::memcpy(pi16 + d0[s] * R5::I16_FIELDS, sh.i16.data(),
                    sh.i16.size() * sizeof(int16_t));
        for (size_t k = 0; k < sh.legal.size(); k++)
          pl[d0[s] * R5::ACTIONS + k] = sh.legal[k] != 0;
      }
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
  out["u8"] = u8;
  out["i16"] = i16;
  out["legal"] = legal;
  out["end_battle"] = end_battle;
  out["end_game"] = end_game;
  out["end_result"] = end_result;
  out["end_capped"] = end_capped;
  out["end_team"] = end_team;
  out["end_prob"] = end_prob;
  return out;
}

py::dict observe_rby5_rollouts(const MMD::Rby5Rollouts &r) {
  namespace R5 = Encode::Rby5;
  const auto &shards = r.shards();
  size_t D = 0;
  std::vector<size_t> d0(shards.size());
  for (size_t s = 0; s < shards.size(); s++) {
    d0[s] = D;
    D += shards[s].decisions.size();
  }
  auto battle = array<uint32_t>({py::ssize_t(D)});
  auto root = array<uint32_t>({py::ssize_t(D)});
  auto player = array<uint8_t>({py::ssize_t(D)});
  auto leaf = array<uint8_t>({py::ssize_t(D)});
  auto u8 = array<uint8_t>({py::ssize_t(D), py::ssize_t(R5::U8_FIELDS)});
  auto i16 = array<int16_t>({py::ssize_t(D), py::ssize_t(R5::I16_FIELDS)});
  auto legal = array<bool>({py::ssize_t(D), py::ssize_t(R5::ACTIONS)});

  uint32_t *pb = battle.mutable_data();
  uint32_t *pr = root.mutable_data();
  uint8_t *pp = player.mutable_data();
  uint8_t *plf = leaf.mutable_data();
  uint8_t *pu8 = u8.mutable_data();
  int16_t *pi16 = i16.mutable_data();
  bool *pl = legal.mutable_data();
  {
    py::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic) num_threads(r.threads())
    for (size_t s = 0; s < shards.size(); s++) {
      const MMD::Rby5RolloutShard &sh = shards[s];
      for (size_t k = 0; k < sh.decisions.size(); k++) {
        const MMD::Rby5RolloutDecision &x = sh.decisions[k];
        const size_t i = d0[s] + k;
        pb[i] = x.rollout;
        pr[i] = x.root;
        pp[i] = x.player;
        plf[i] = x.leaf;
      }
      if (!sh.u8.empty()) {
        std::memcpy(pu8 + d0[s] * R5::U8_FIELDS, sh.u8.data(), sh.u8.size());
        std::memcpy(pi16 + d0[s] * R5::I16_FIELDS, sh.i16.data(),
                    sh.i16.size() * sizeof(int16_t));
        for (size_t k = 0; k < sh.legal.size(); k++)
          pl[d0[s] * R5::ACTIONS + k] = sh.legal[k] != 0;
      }
    }
  }
  py::dict out;
  out["battle"] = battle;
  out["root"] = root;
  out["player"] = player;
  out["leaf"] = leaf;
  out["u8"] = u8;
  out["i16"] = i16;
  out["legal"] = legal;
  return out;
}

// Encodes a synthetic Gen 1 position through the exact C++ `features.h` +
// `Encode::Rby5::encode` pipeline for counterfactual probes
// (docs/eval-probes.md).
py::dict encode_rby5_probe(const py::list &our_mons, const py::list &foe_mons,
                           const py::dict &our_active,
                           const py::dict &foe_active, uint16_t turn,
                           uint16_t last_damage, bool force_switch, bool locked,
                           bool maybe_locked) {
  namespace D = PKMN::Data;
  namespace R5 = Encode::Rby5;
  if (our_mons.empty() || our_mons.size() > 6 || foe_mons.empty() ||
      foe_mons.size() > 6)
    throw std::invalid_argument(
        "our_mons and foe_mons must each have 1..6 entries");

  Showdown::Bookkeeping bk(
      {uint8_t(our_mons.size()), uint8_t(foe_mons.size())});
  bk.battle.turn = turn;
  bk.battle.last_damage = last_damage;

  Showdown::RequestData req{};
  req.kind = force_switch ? RequestData::Switch : RequestData::Move_;
  req.size = uint8_t(our_mons.size());
  std::array<uint8_t, 6> pub_slots{};

  const auto get_int = [](const py::dict &d, const char *k, int def) {
    return d.contains(k) && !d[k].is_none() ? d[k].cast<int>() : def;
  };
  const auto get_bool = [](const py::dict &d, const char *k, bool def) {
    return d.contains(k) && !d[k].is_none() ? d[k].cast<bool>() : def;
  };

  auto fill_side = [&](const py::list &mons, uint8_t s, bool is_us) {
    PKMN::Side &sd = bk.battle.sides[s];
    PKMN::Duration &dur = bk.durations.get(s);
    uint8_t next_pub = 0;
    for (size_t i = 0; i < mons.size(); i++) {
      const py::dict m = mons[i].cast<py::dict>();
      const bool seen = get_bool(m, "seen", i == 0);
      const D::Species sp = D::Species(get_int(m, "species", 0));
      const uint8_t lvl = uint8_t(get_int(m, "level", 100));
      Showdown::Set set{};
      set.species = sp;
      set.level = lvl;
      std::array<uint8_t, 4> pps{};
      std::array<bool, 4> revs{};
      std::array<bool, 4> has_pp{};
      if (m.contains("moves") && !m["moves"].is_none()) {
        const py::list ms = m["moves"].cast<py::list>();
        for (size_t j = 0; j < ms.size() && j < 4; j++) {
          const py::tuple mt = ms[j].cast<py::tuple>();
          set.moves[j] = D::Move(mt[0].cast<int>());
          if (mt.size() > 1 && !mt[1].is_none()) {
            pps[j] = uint8_t(mt[1].cast<int>());
            has_pp[j] = true;
          }
          revs[j] = mt.size() > 2 ? mt[2].cast<bool>() : true;
        }
      }
      PKMN::Pokemon pk = PKMN::Init::init_pokemon(set);
      for (size_t j = 0; j < 4; j++) {
        if (set.moves[j] != D::Move::None && has_pp[j])
          pk.moves[j].pp = pps[j];
      }
      const uint16_t hp = uint16_t(get_int(m, "hp", int(pk.stats.hp)));
      const uint8_t st = uint8_t(get_int(m, "status", 0));
      const uint8_t slp = uint8_t(get_int(m, "sleep_dur", 0));
      pk.hp = hp;
      pk.status = hp > 0 ? D::Status(st) : D::Status::None;

      if (is_us) {
        auto &rp = req.side[i];
        rp.species = sp;
        rp.level = lvl;
        rp.hp = hp;
        rp.max_hp = pk.stats.hp;
        rp.status = Showdown::view_status(uint8_t(pk.status));
        rp.active = i == 0;
        rp.stats = pk.stats;
        for (size_t j = 0; j < 4; j++)
          rp.moves[j] = pk.moves[j].id;
        if (i == 0 && !force_switch) {
          req.active.locked = locked;
          req.active.maybe_locked = maybe_locked;
          if (!locked) {
            for (size_t j = 0; j < 4; j++) {
              req.active.moves[j].id = pk.moves[j].id;
              if (pk.moves[j].id != D::Move::None) {
                req.active.moves[j].pp = pk.moves[j].pp;
                req.active.moves[j].maxpp = D::max_pp(pk.moves[j].id);
                req.active.moves[j].disabled = pk.moves[j].pp == 0;
              }
            }
          } else {
            req.active.moves[0].id = pk.moves[0].id;
          }
        }
      }

      if (seen) {
        const uint8_t pub_k = ++next_pub;
        PKMN::Pokemon pub_pk = pk;
        // Keep only publicly revealed moves in `Bookkeeping`.
        std::array<PKMN::MoveSlot, 4> rev_ms{};
        uint8_t rn = 0;
        for (size_t j = 0; j < 4; j++) {
          if (pk.moves[j].id != D::Move::None && revs[j])
            rev_ms[rn++] = pk.moves[j];
        }
        pub_pk.moves = rev_ms;
        sd.pokemon[pub_k - 1] = pub_pk;
        const uint8_t pos = uint8_t(pub_k - 1);
        sd.order[pos] = pub_k;
        dur.set_sleep(pos, slp);
        if (is_us)
          pub_slots[i] = pub_k;
      }
    }
  };

  fill_side(our_mons, 0, true);
  fill_side(foe_mons, 1, false);

  auto apply_active = [&](const py::dict &cfg, uint8_t s, bool alive) {
    PKMN::Side &sd = bk.battle.sides[s];
    PKMN::Duration &dur = bk.durations.get(s);
    if (cfg.contains("last_selected"))
      sd.last_selected_move = D::Move(get_int(cfg, "last_selected", 0));
    if (cfg.contains("last_used"))
      sd.last_used_move = D::Move(get_int(cfg, "last_used", 0));
    if (get_bool(cfg, "counterable", false))
      bk.battle.last_moves[s].counterable = 1;
    bk.unshown[s] = get_bool(cfg, "unshown", false);
    if (!alive || sd.order[0] == 0)
      return;
    const PKMN::Pokemon &st = sd.stored();
    sd.active = PKMN::switch_in(st);
    sd.active.species = st.species;
    Showdown::bk::status_modify(uint8_t(st.status), sd.active.stats);

    if (cfg.contains("boosts") && !cfg["boosts"].is_none()) {
      const py::sequence bs = cfg["boosts"].cast<py::sequence>();
      auto apply_b = [](int b, uint16_t base, uint16_t &to) {
        const auto &pair = D::boosts[std::clamp(b, -6, 6) + 6];
        to = uint16_t(std::clamp<int>(int(base) * pair[0] / pair[1], 1, 999));
      };
      if (bs.size() > 0) {
        const int b = bs[0].cast<int>();
        sd.active.boosts.set_atk(int8_t(b));
        if (b != 0)
          apply_b(b, st.stats.atk, sd.active.stats.atk);
      }
      if (bs.size() > 1) {
        const int b = bs[1].cast<int>();
        sd.active.boosts.set_def(int8_t(b));
        if (b != 0)
          apply_b(b, st.stats.def, sd.active.stats.def);
      }
      if (bs.size() > 2) {
        const int b = bs[2].cast<int>();
        sd.active.boosts.set_spe(int8_t(b));
        if (b != 0)
          apply_b(b, st.stats.spe, sd.active.stats.spe);
      }
      if (bs.size() > 3) {
        const int b = bs[3].cast<int>();
        sd.active.boosts.set_spc(int8_t(b));
        if (b != 0)
          apply_b(b, st.stats.spc, sd.active.stats.spc);
      }
      if (bs.size() > 4)
        sd.active.boosts.set_acc(int8_t(bs[4].cast<int>()));
      if (bs.size() > 5)
        sd.active.boosts.set_eva(int8_t(bs[5].cast<int>()));
    }
    if (get_bool(cfg, "reapply_status_mod", false))
      Showdown::bk::status_modify(uint8_t(st.status), sd.active.stats);

    auto &v = sd.active.volatiles;
    if (cfg.contains("volatiles") && !cfg["volatiles"].is_none()) {
      const py::dict vd = cfg["volatiles"].cast<py::dict>();
      if (get_bool(vd, "bide", false))
        v.set_bide(true);
      if (get_bool(vd, "thrashing", false))
        v.set_thrashing(true);
      if (get_bool(vd, "charging", false))
        v.set_charging(true);
      if (get_bool(vd, "binding", false))
        v.set_binding(true);
      if (get_bool(vd, "invulnerable", false))
        v.set_invulnerable(true);
      if (get_bool(vd, "confusion", false))
        v.set_confusion(true);
      if (get_bool(vd, "mist", false))
        v.set_mist(true);
      if (get_bool(vd, "focus_energy", false))
        v.set_focus_energy(true);
      if (get_bool(vd, "substitute", false))
        v.set_substitute(true);
      if (get_bool(vd, "recharging", false))
        v.set_recharging(true);
      if (get_bool(vd, "rage", false))
        v.set_rage(true);
      if (get_bool(vd, "leech_seed", false))
        v.set_leech_seed(true);
      if (get_bool(vd, "toxic", false))
        v.set_toxic(true);
      if (get_bool(vd, "light_screen", false))
        v.set_light_screen(true);
      if (get_bool(vd, "reflect", false))
        v.set_reflect(true);
      if (get_bool(vd, "transform", false))
        v.set_transform(true);
    }
    v.set_substitute_hp(uint8_t(get_int(cfg, "sub_hp", 0)));
    v.set_toxic_counter(uint8_t(get_int(cfg, "toxic_counter", 0)));
    v.set_state(uint16_t(get_int(cfg, "vol_state", 0)));
    dur.set_binding(uint8_t(get_int(cfg, "dur_binding", 0)));
    dur.set_confusion(uint8_t(get_int(cfg, "dur_confusion", 0)));
    dur.set_attacking(uint8_t(get_int(cfg, "dur_attacking", 0)));
    dur.set_disable(uint8_t(get_int(cfg, "dur_disable", 0)));
    const int dm = get_int(cfg, "disable_move", 0);
    if (dm >= 1 && dm <= 4) {
      v.set_disable_move(uint8_t(dm));
      v.set_disable_left(1);
      if (s == 0 && !force_switch && !locked)
        req.active.moves[dm - 1].disabled = true;
    }
  };

  apply_active(our_active, 0, !force_switch && req.side[0].hp > 0);
  const bool foe_alive =
      bk.battle.sides[1].order[0] != 0 && bk.battle.sides[1].stored().hp > 0;
  apply_active(foe_active, 1, foe_alive);

  auto u8 = array<uint8_t>({1, py::ssize_t(R5::U8_FIELDS)});
  auto i16 = array<int16_t>({1, py::ssize_t(R5::I16_FIELDS)});
  auto legal = array<bool>({1, py::ssize_t(R5::ACTIONS)});
  R5::encode(bk, req, pub_slots, 0, u8.mutable_data(), i16.mutable_data(),
             legal.mutable_data());
  py::dict out;
  out["u8"] = u8;
  out["i16"] = i16;
  out["legal"] = legal;
  return out;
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
                     b, d.durations(),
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
      // Compact rby5 inputs (u8 [D, 255], i16 [D, 162], legal bool[D, 9]) for
      // the last gather's D decisions, so Rby5Agent can play inside SelfPlay
      // head-to-head against rby4, pi4, MaxDamage, or Random.
      .def("rby5_obs",
           [](const Env &env) {
             if (!env.tracking())
               throw std::logic_error("rby5_obs needs state=True");
             namespace R5 = Encode::Rby5;
             const auto &shards = env.shards();
             const size_t S = shards.size();
             std::vector<size_t> d0(S);
             size_t D = 0;
             for (size_t s = 0; s < S; s++) {
               d0[s] = D;
               D += shards[s].decisions.size();
             }
             auto u8 =
                 array<uint8_t>({py::ssize_t(D), py::ssize_t(R5::U8_FIELDS)});
             auto i16 =
                 array<int16_t>({py::ssize_t(D), py::ssize_t(R5::I16_FIELDS)});
             auto legal =
                 array<bool>({py::ssize_t(D), py::ssize_t(R5::ACTIONS)});
             uint8_t *pu8 = u8.mutable_data();
             int16_t *pi16 = i16.mutable_data();
             bool *pl = legal.mutable_data();
             {
               py::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic) num_threads(env.threads())
               for (size_t s = 0; s < S; s++) {
                 const SP::Shard &sh = shards[s];
                 for (size_t k = 0; k < sh.decisions.size(); k++) {
                   const SP::Decision &x = sh.decisions[k];
                   const SP::BattleData &d = env.battle(x.battle);
                   const size_t idx = d0[s] + k;
                   const auto ps = d.pub_slots(x.player);
                   R5::encode(d.bk, d.request[x.player], ps, x.player,
                              pu8 + idx * R5::U8_FIELDS,
                              pi16 + idx * R5::I16_FIELDS,
                              pl + idx * R5::ACTIONS);
                 }
               }
             }
             py::dict out;
             out["u8"] = u8;
             out["i16"] = i16;
             out["legal"] = legal;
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

  // Stateless single-POV Gen 1 self-play env for rby5 (rby5-env.h):
  // fixed 9-slot actions (0..3 move 1..4, 4..8 switch 2..6), compact 588-byte
  // observations (u8 [D, 255], i16 [D, 162], legal bool[D, 9]).
  py::class_<Rby5PyEnv>(m, "Rby5SelfPlay")
      .def(py::init([](size_t battles, uint64_t seed,
                       std::vector<std::string> teams, uint16_t max_turns,
                       size_t shards, int threads) {
             std::vector<Team> pool;
             std::vector<std::string> names;
             size_t errors = 0;
             pool = load_team_files(teams, errors, &names);
             if (!teams.empty() && pool.empty())
               throw std::invalid_argument("no team parses");
             auto *e = new Rby5PyEnv(battles, seed, shards, threads,
                                     std::move(pool), max_turns);
             e->names = std::move(names);
             return e;
           }),
           py::arg("battles"), py::arg("seed") = 1,
           py::arg("teams") = std::vector<std::string>{},
           py::arg("max_turns") = 0, py::arg("shards") = 64,
           py::arg("threads") = 8)
      .def("reset",
           [](Rby5PyEnv &env) {
             {
               py::gil_scoped_release release;
               env.reset();
             }
             return observe_rby5(env);
           })
      .def(
          "step",
          [](Rby5PyEnv &env,
             py::array_t<uint8_t, py::array::c_style | py::array::forcecast>
                 actions) {
            if (actions.ndim() != 1 ||
                size_t(actions.size()) != env.decisions())
              throw std::invalid_argument("step: one action per decision");
            const uint8_t *p = actions.data();
            size_t i = 0;
            for (const SP::Rby5Shard &sh : env.shards()) {
              for (size_t k = 0; k < sh.decisions.size(); k++) {
                const uint8_t a = p[i++];
                if (a >= Encode::Rby5::ACTIONS ||
                    !sh.legal[k * Encode::Rby5::ACTIONS + a])
                  throw std::invalid_argument("step: illegal action");
              }
            }
            {
              py::gil_scoped_release release;
              env.step({p, size_t(actions.size())});
            }
            return observe_rby5(env);
          },
          py::arg("actions"))
      .def(
          "set_team_weights",
          [](Rby5PyEnv &env,
             py::array_t<double, py::array::c_style | py::array::forcecast> w,
             int role) {
            env.set_team_weights(
                std::vector<double>(w.data(), w.data() + w.size()), role);
          },
          py::arg("w"), py::arg("role") = -1)
      .def("set_alternate", &Rby5PyEnv::set_alternate, py::arg("on"))
      .def(
          "team_probs_of",
          [](const Rby5PyEnv &env, int role) {
            if (role != 0 && role != 1)
              throw std::invalid_argument("role is 0 or 1");
            const auto &p = env.team_probs(role);
            return py::array_t<double>(py::ssize_t(p.size()), p.data());
          },
          py::arg("role"))
      .def_property_readonly("team_probs",
                             [](const Rby5PyEnv &env) {
                               const auto &p = env.team_probs(0);
                               return py::array_t<double>(py::ssize_t(p.size()),
                                                          p.data());
                             })
      .def_property_readonly(
          "team_counts",
          [](const Rby5PyEnv &env) {
            auto out = array<int64_t>({py::ssize_t(env.pool_size())});
            int64_t *o = out.mutable_data();
            std::fill(o, o + env.pool_size(), 0);
            for (const SP::Rby5Shard &sh : env.shards()) {
              for (size_t i = 0; i < sh.team_counts.size(); i++)
                o[i] += int64_t(sh.team_counts[i]);
            }
            return out;
          })
      .def_property_readonly("team_names",
                             [](const Rby5PyEnv &env) { return env.names; })
      .def_property_readonly("battles", &Rby5PyEnv::size)
      .def_property_readonly("decisions", &Rby5PyEnv::decisions)
      .def_property_readonly("stats", [](const Rby5PyEnv &env) {
        uint64_t forced = 0, games = 0, capped = 0;
        for (const SP::Rby5Shard &sh : env.shards()) {
          forced += sh.forced, games += sh.games, capped += sh.capped;
        }
        py::dict d;
        d["forced"] = forced;
        d["errors"] = 0;
        d["games"] = games;
        d["capped"] = capped;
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
            const auto ps = d.pub_slots(p);
            const Determinize::Guess g = Determinize::true_guess(
                d.bk, uint8_t(1 - p), d.state().sides[1 - p]);
            return r.add(p, d.bk, ps, d.history, d.after, d.request[p],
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
            const auto ps = c.pub_slots();
            return r.add(c.viewer(), c.bookkeeping(), ps, c.history(),
                         c.after(), c.req, {c.options.data(), c.n},
                         Showdown::Binds{}, worlds, reps, depth, seed);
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
            const auto ps = d.pub_slots(p);
            const Determinize::Guess g = Determinize::true_guess(
                d.bk, uint8_t(1 - p), d.state().sides[1 - p]);
            return r.add_joint(p, d.bk, ps, d.history, d.after, d.request[p],
                               {d.option[p].data(), d.n_option[p]}, d.binds,
                               types_a, types_b, depth, seed,
                               truth ? &g : nullptr);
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
            const auto ps = c.pub_slots();
            return r.add_joint(c.viewer(), c.bookkeeping(), ps, c.history(),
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
                 Tok::encode_state(t.bk, t.viewer,
                                   state.mutable_data() +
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

  // Stateless MMD rollouts for rby5 (search/mmd/rby5-rollouts.h): zero history
  // replay, fixed 9-slot actions, forced `n <= 1` steps advanced past leaves.
  py::class_<MMD::Rby5Rollouts>(m, "Rby5Rollouts")
      .def(py::init([](std::vector<std::string> teams, size_t shards,
                       int threads, double ratio) {
             size_t errors = 0;
             std::vector<Showdown::Team> pool = load_team_files(teams, errors);
             if (pool.empty())
               throw std::invalid_argument("no team parses");
             auto *r = new MMD::Rby5Rollouts(std::move(pool), shards, threads);
             r->pool() = Determinize::Pool(r->pool().teams, ratio);
             return r;
           }),
           py::arg("teams"), py::arg("shards") = 64, py::arg("threads") = 8,
           py::arg("ratio") = 0.1)
      .def("clear", &MMD::Rby5Rollouts::clear)
      .def("clear_rollouts", &MMD::Rby5Rollouts::clear_rollouts)
      .def(
          "set_prior",
          [](MMD::Rby5Rollouts &r,
             py::array_t<double, py::array::c_style | py::array::forcecast> w) {
            if (size_t(w.size()) != r.pool().teams.size())
              throw std::invalid_argument("set_prior: one weight per team");
            r.pool().set_prior({w.data(), size_t(w.size())});
          },
          py::arg("w"))
      .def(
          "add_selfplay",
          [](MMD::Rby5Rollouts &r, const Env &env, size_t b, uint8_t p,
             uint32_t worlds, uint32_t reps, uint16_t depth, uint64_t seed,
             bool truth) {
            const SP::BattleData &d = env.battle(b);
            if (!d.track)
              throw std::invalid_argument("add_selfplay: env needs state=True");
            if (!d.needs_choice(p))
              throw std::invalid_argument("add_selfplay: no decision there");
            py::gil_scoped_release release;
            const auto ps = d.pub_slots(p);
            const Determinize::Guess g = Determinize::true_guess(
                d.bk, uint8_t(1 - p), d.state().sides[1 - p]);
            return r.add(p, d.bk, ps, d.request[p], d.binds, worlds, reps,
                         depth, seed, truth ? &g : nullptr);
          },
          py::arg("env"), py::arg("battle"), py::arg("player"),
          py::arg("worlds"), py::arg("reps"), py::arg("depth"), py::arg("seed"),
          py::arg("truth") = false)
      .def(
          "add_rby5_selfplay",
          [](MMD::Rby5Rollouts &r, const Rby5PyEnv &env, size_t b, uint8_t p,
             uint32_t worlds, uint32_t reps, uint16_t depth, uint64_t seed,
             bool truth) {
            const SP::Rby5Battle &d = env.battle(b);
            if (!d.needs_choice(p))
              throw std::invalid_argument(
                  "add_rby5_selfplay: no decision there");
            py::gil_scoped_release release;
            const auto ps = d.pub_slots(p);
            const Determinize::Guess g = Determinize::true_guess(
                d.bk, uint8_t(1 - p), d.state().sides[1 - p]);
            return r.add(p, d.bk, ps, d.request[p], d.binds, worlds, reps,
                         depth, seed, truth ? &g : nullptr);
          },
          py::arg("env"), py::arg("battle"), py::arg("player"),
          py::arg("worlds"), py::arg("reps"), py::arg("depth"), py::arg("seed"),
          py::arg("truth") = false)
      .def(
          "add_client",
          [](MMD::Rby5Rollouts &r, const SP::TokenClient &c, uint32_t worlds,
             uint32_t reps, uint16_t depth, uint64_t seed) {
            if (c.req.kind == Showdown::RequestData::Wait || c.n == 0)
              throw std::invalid_argument("add_client: no decision");
            py::gil_scoped_release release;
            const auto ps = c.pub_slots();
            return r.add(c.viewer(), c.bookkeeping(), ps, c.req,
                         Showdown::Binds{}, worlds, reps, depth, seed);
          },
          py::arg("client"), py::arg("worlds"), py::arg("reps"),
          py::arg("depth"), py::arg("seed"))
      .def(
          "add_joint_selfplay",
          [](MMD::Rby5Rollouts &r, const Env &env, size_t b, uint8_t p,
             uint8_t types_a, uint8_t types_b, uint16_t depth, uint64_t seed,
             bool truth) {
            const SP::BattleData &d = env.battle(b);
            if (!d.track)
              throw std::invalid_argument(
                  "add_joint_selfplay: env needs state=True");
            if (!d.needs_choice(p))
              throw std::invalid_argument(
                  "add_joint_selfplay: no decision there");
            if (!types_a || !types_b)
              throw std::invalid_argument(
                  "add_joint_selfplay: a type a side at least");
            py::gil_scoped_release release;
            const auto ps = d.pub_slots(p);
            const Determinize::Guess g = Determinize::true_guess(
                d.bk, uint8_t(1 - p), d.state().sides[1 - p]);
            return r.add_joint(p, d.bk, ps, d.request[p], d.binds, types_a,
                               types_b, depth, seed, truth ? &g : nullptr);
          },
          py::arg("env"), py::arg("battle"), py::arg("player"), py::arg("a"),
          py::arg("b"), py::arg("depth"), py::arg("seed"),
          py::arg("truth") = false)
      .def(
          "add_joint_rby5_selfplay",
          [](MMD::Rby5Rollouts &r, const Rby5PyEnv &env, size_t b, uint8_t p,
             uint8_t types_a, uint8_t types_b, uint16_t depth, uint64_t seed,
             bool truth) {
            const SP::Rby5Battle &d = env.battle(b);
            if (!d.needs_choice(p))
              throw std::invalid_argument(
                  "add_joint_rby5_selfplay: no decision there");
            if (!types_a || !types_b)
              throw std::invalid_argument(
                  "add_joint_rby5_selfplay: a type a side at least");
            py::gil_scoped_release release;
            const auto ps = d.pub_slots(p);
            const Determinize::Guess g = Determinize::true_guess(
                d.bk, uint8_t(1 - p), d.state().sides[1 - p]);
            return r.add_joint(p, d.bk, ps, d.request[p], d.binds, types_a,
                               types_b, depth, seed, truth ? &g : nullptr);
          },
          py::arg("env"), py::arg("battle"), py::arg("player"), py::arg("a"),
          py::arg("b"), py::arg("depth"), py::arg("seed"),
          py::arg("truth") = false)
      .def(
          "add_joint_client",
          [](MMD::Rby5Rollouts &r, const SP::TokenClient &c, uint8_t types_a,
             uint8_t types_b, uint16_t depth, uint64_t seed) {
            if (c.req.kind == Showdown::RequestData::Wait || c.n == 0)
              throw std::invalid_argument("add_joint_client: no decision");
            if (!types_a || !types_b)
              throw std::invalid_argument(
                  "add_joint_client: a type a side at least");
            py::gil_scoped_release release;
            const auto ps = c.pub_slots();
            return r.add_joint(c.viewer(), c.bookkeeping(), ps, c.req,
                               Showdown::Binds{}, types_a, types_b, depth,
                               seed);
          },
          py::arg("client"), py::arg("a"), py::arg("b"), py::arg("depth"),
          py::arg("seed"))
      .def(
          "schedule",
          [](MMD::Rby5Rollouts &r,
             py::array_t<int64_t, py::array::c_style | py::array::forcecast>
                 cells) {
            namespace R5 = Encode::Rby5;
            if (cells.ndim() != 2 || cells.shape(1) != 6)
              throw std::invalid_argument("schedule: cells [K, 6]");
            const int64_t *c = cells.data();
            const auto &js = r.joints();
            const auto &ts = r.types();
            for (py::ssize_t k = 0; k < cells.shape(0); k++, c += 6) {
              if (c[0] < 0 || size_t(c[0]) >= js.size())
                throw std::invalid_argument("schedule: no such root");
              const auto &J = js[size_t(c[0])];
              if (c[1] < 0 || c[1] >= J.a || c[2] < 0 || c[2] >= J.b ||
                  c[5] < 0)
                throw std::invalid_argument("schedule: bad cell");
              const auto &A = ts[J.first + size_t(c[1])];
              const auto &B = ts[J.first + J.a + size_t(c[2])];
              if (c[3] < 0 || size_t(c[3]) >= R5::ACTIONS || !A.legal[c[3]])
                throw std::invalid_argument("schedule: illegal our action");
              if (B.waits) {
                if (c[4] != 0)
                  throw std::invalid_argument(
                      "schedule: waiting foe action must be 0");
              } else if (c[4] < 0 || size_t(c[4]) >= R5::ACTIONS ||
                         !B.legal[c[4]]) {
                throw std::invalid_argument("schedule: illegal foe action");
              }
              r.schedule(size_t(c[0]), uint8_t(c[1]), uint8_t(c[2]),
                         uint8_t(c[3]), uint8_t(c[4]), uint32_t(c[5]));
            }
          },
          py::arg("cells"))
      .def("layout",
           [](const MMD::Rby5Rollouts &r) {
             const auto &ws = r.worlds();
             const auto &rs = r.rollouts();
             auto w_root = array<uint32_t>({py::ssize_t(ws.size())});
             auto w_source = array<uint8_t>({py::ssize_t(ws.size())});
             for (size_t i = 0; i < ws.size(); i++) {
               w_root.mutable_data()[i] = ws[i].root;
               w_source.mutable_data()[i] = uint8_t(ws[i].source);
             }
             auto world = array<uint32_t>({py::ssize_t(rs.size())});
             auto action = array<uint8_t>({py::ssize_t(rs.size())});
             auto differs = array<uint8_t>({py::ssize_t(rs.size())});
             for (size_t i = 0; i < rs.size(); i++) {
               world.mutable_data()[i] = rs[i].world;
               action.mutable_data()[i] = rs[i].action;
               differs.mutable_data()[i] = rs[i].differs;
             }
             py::dict out;
             out["root"] = w_root;
             out["source"] = w_source;
             out["world"] = world;
             out["action"] = action;
             out["differs"] = differs;
             return out;
           })
      .def("joint_layout",
           [](const MMD::Rby5Rollouts &r) {
             namespace R5 = Encode::Rby5;
             const auto &ts = r.types();
             const size_t Y = ts.size();
             auto root = array<uint32_t>({py::ssize_t(Y)});
             auto side = array<uint8_t>({py::ssize_t(Y)});
             auto real = array<uint8_t>({py::ssize_t(Y)});
             auto waits = array<uint8_t>({py::ssize_t(Y)});
             auto decides = array<uint8_t>({py::ssize_t(Y)});
             auto n_actions = array<uint8_t>({py::ssize_t(Y)});
             auto source = array<uint8_t>({py::ssize_t(Y)});
             auto u8 =
                 array<uint8_t>({py::ssize_t(Y), py::ssize_t(R5::U8_FIELDS)});
             auto i16 =
                 array<int16_t>({py::ssize_t(Y), py::ssize_t(R5::I16_FIELDS)});
             auto legal =
                 array<bool>({py::ssize_t(Y), py::ssize_t(R5::ACTIONS)});
             for (size_t y = 0; y < Y; y++) {
               const auto &t = ts[y];
               root.mutable_data()[y] = t.root;
               side.mutable_data()[y] = t.side;
               real.mutable_data()[y] = t.real;
               waits.mutable_data()[y] = t.waits;
               decides.mutable_data()[y] = t.decides;
               n_actions.mutable_data()[y] = t.n_actions;
               source.mutable_data()[y] = uint8_t(t.guess.source);
               std::memcpy(u8.mutable_data() + y * R5::U8_FIELDS, t.u8.data(),
                           R5::U8_FIELDS);
               std::memcpy(i16.mutable_data() + y * R5::I16_FIELDS,
                           t.i16.data(), R5::I16_FIELDS * sizeof(int16_t));
               for (size_t a = 0; a < R5::ACTIONS; a++)
                 legal.mutable_data()[y * R5::ACTIONS + a] = t.legal[a];
             }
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
             py::dict out;
             out["root"] = root;
             out["side"] = side;
             out["real"] = real;
             out["waits"] = waits;
             out["decides"] = decides;
             out["n_actions"] = n_actions;
             out["source"] = source;
             out["u8"] = u8;
             out["i16"] = i16;
             out["legal"] = legal;
             out["first"] = first;
             out["a"] = ja;
             out["b"] = jb;
             out["player"] = player;
             return out;
           })
      .def("joint_values",
           [](const MMD::Rby5Rollouts &r) {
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
          [](MMD::Rby5Rollouts &r, uint64_t seed) {
            {
              py::gil_scoped_release release;
              r.start(seed);
            }
            return observe_rby5_rollouts(r);
          },
          py::arg("seed"))
      .def(
          "step",
          [](MMD::Rby5Rollouts &r,
             py::array_t<uint8_t, py::array::c_style | py::array::forcecast>
                 picks,
             py::array_t<float, py::array::c_style | py::array::forcecast>
                 values) {
            namespace R5 = Encode::Rby5;
            size_t D = 0;
            for (const auto &sh : r.shards())
              D += sh.decisions.size();
            if (size_t(picks.size()) != D || size_t(values.size()) != D)
              throw std::invalid_argument(
                  "step: one pick and value per decision");
            const uint8_t *p = picks.data();
            size_t idx = 0;
            for (const auto &sh : r.shards()) {
              for (size_t k = 0; k < sh.decisions.size(); k++, idx++) {
                if (sh.decisions[k].leaf)
                  continue;
                if (p[idx] >= R5::ACTIONS ||
                    !sh.legal[k * R5::ACTIONS + p[idx]])
                  throw std::invalid_argument("step: illegal rollout action");
              }
            }
            {
              py::gil_scoped_release release;
              r.step({p, D}, {values.data(), D});
            }
            return observe_rby5_rollouts(r);
          },
          py::arg("picks"), py::arg("values"))
      .def_property_readonly("done", &MMD::Rby5Rollouts::done)
      .def_property_readonly(
          "rollouts",
          [](const MMD::Rby5Rollouts &r) { return r.rollouts().size(); })
      .def(
          "q",
          [](const MMD::Rby5Rollouts &r, size_t root) {
            const auto q = r.q(root);
            return py::array_t<double>(py::ssize_t(q.size()), q.data());
          },
          py::arg("root"));

  m.def("rby5_encode_probe", &encode_rby5_probe, py::arg("our_mons"),
        py::arg("foe_mons"), py::arg("our_active") = py::dict(),
        py::arg("foe_active") = py::dict(), py::arg("turn") = 20,
        py::arg("last_damage") = 0, py::arg("force_switch") = false,
        py::arg("locked") = false, py::arg("maybe_locked") = false,
        "Encode a synthetic Gen 1 position via exact C++ features.h + rby5.h "
        "for counterfactual probes (docs/eval-probes.md).");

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
      .def("choice_action", &SP::TokenClient::choice_action, py::arg("a"))
      .def("choose_action", &SP::TokenClient::choose_action, py::arg("a"))
      .def("revealed", &SP::TokenClient::revealed, py::arg("i"))
      .def("rby5_obs",
           [](const SP::TokenClient &c) {
             namespace R5 = Encode::Rby5;
             auto u8 = array<uint8_t>({1, py::ssize_t(R5::U8_FIELDS)});
             auto i16 = array<int16_t>({1, py::ssize_t(R5::I16_FIELDS)});
             auto legal = array<bool>({1, py::ssize_t(R5::ACTIONS)});
             const auto ps = c.pub_slots();
             R5::encode(c.bookkeeping(), c.req, ps, c.viewer(),
                        u8.mutable_data(), i16.mutable_data(),
                        legal.mutable_data());
             py::dict out;
             out["u8"] = u8;
             out["i16"] = i16;
             out["legal"] = legal;
             return out;
           })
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
