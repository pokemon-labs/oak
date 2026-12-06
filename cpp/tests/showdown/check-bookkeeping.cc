// Checks bookkeeping.h against the true battle, as safari's
// tests/client.py checks PSBattle: random self-play, and after every update
// the single purely-public Bookkeeping, fed PublicView (view.h), must match
// the truth by oak's compare_battles (cpp/include/libpkmn/client.h) under
// safari's key for BOTH sides: the substitute's HP within 20, Bide's damage
// within 50, binding not compared, both sides' HP within 15, both sides' last
// selected move and the slot selected not compared (a full paralysis or a sleep
// leaves the choice out of the log), the last damage within 15. Also either
// side's recharging after a move that can flinch hit it: a flinch clears the
// recharge, and moving second it leaves nothing in the log. And a substitute's
// HP once a Psywave hit it, until it goes: Psywave's damage to it is never
// shown.
//
// Teams: 6 distinct species a side, level 100, 4 random moves each (the
// species distinct so the bench matches by species); a banned move is left
// out. Choices uniform over Showdown's (request-data.h), played as libpkmn's.
// A game stops at its first mismatch, which is counted by its reason; the
// first few are printed with the update's log (oak's text) and both battles.
//
//   check-bookkeeping [GAMES] [SEED] [BANNED,MOVES,...|-] [REASON]
//   [--force-bind] [--random] [--teams FILE]
// Also `unshown` (Counter's "maybe desync", 2026-11-24): after every update,
// each side's tracked last_selected_move against libpkmn's; a difference with
// the flag clear is unsound (printed, and failing the run when it changes the
// move's counterability), and how often the flag is set. Also checks the
// 32-update raw action history ring buffer invariants.
//
// BANNED is a comma-separated list of move names as libpkmn spells them
// (e.g. Mimic,Metronome,MirrorMove,Transform), or - for none; with REASON only
// the mismatches whose reason contains it are printed. With --force-bind, each
// team's lead gets a binding move, actives with a legal binding move are forced
// to click it, and opponents facing one switch 90% of the time so binding PP
// drains to 0 and triggers 0 -> 63 PP underflows. With --random, each team has
// 1-6 distinct species, 1-4 moves per mon, and random levels 1-100 (max DVs).

#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <libpkmn/client.h>
#include <libpkmn/log.h>
#include <libpkmn/strings.h>

#include <showdown/bookkeeping.h>
#include <showdown/request-data.h>
#include <showdown/teams.h>
#include <showdown/view.h>

using namespace Showdown;

namespace {

std::vector<PKMN::Data::Move> banned_moves(const char *arg) {
  std::vector<PKMN::Data::Move> out;
  if (!arg)
    return out;
  std::stringstream ss(arg);
  std::string name;
  while (std::getline(ss, name, ',')) {
    bool found = false;
    for (size_t m = 1; m < MOVE_COUNT; m++) {
      if (detail::key(PKMN::Data::MOVE_CHAR_ARRAY[m].data()) ==
          detail::key(name)) {
        out.push_back(PKMN::Data::Move(m));
        found = true;
      }
    }
    if (!found)
      std::printf("unknown move %s\n", name.c_str());
  }
  return out;
}

bool is_binding(PKMN::Data::Move m) {
  using enum PKMN::Data::Move;
  return m == Wrap || m == Bind || m == Clamp || m == FireSpin;
}

Team test_team(std::mt19937_64 &rng,
               const std::vector<PKMN::Data::Move> &banned,
               bool force_bind = false, bool random_teams = false) {
  std::vector<uint8_t> species(151);
  for (size_t i = 0; i < 151; i++)
    species[i] = uint8_t(i + 1);
  std::shuffle(species.begin(), species.end(), rng);
  static constexpr PKMN::Data::Move BINDERS[4] = {
      PKMN::Data::Move::Wrap, PKMN::Data::Move::Bind, PKMN::Data::Move::Clamp,
      PKMN::Data::Move::FireSpin};
  const size_t team_size = random_teams ? (1 + rng() % 6) : 6;
  Team team(team_size);
  for (size_t i = 0; i < team_size; i++) {
    Set &s = team[i];
    s.species = PKMN::Data::Species(species[i]);
    s.level = random_teams ? uint8_t(1 + rng() % 100) : 100;
    s.moves = {};
    const size_t n_moves = random_teams ? (1 + rng() % 4) : 4;
    size_t k = 0;
    if (force_bind && i == 0) {
      const auto b = BINDERS[rng() % 4];
      if (std::find(banned.begin(), banned.end(), b) == banned.end())
        s.moves[k++] = b;
    }
    while (k < n_moves) {
      const auto m = PKMN::Data::Move(1 + rng() % (MOVE_COUNT - 2));
      bool skip = std::find(banned.begin(), banned.end(), m) != banned.end();
      for (size_t j = 0; j < k; j++)
        skip |= s.moves[j] == m;
      if (!skip)
        s.moves[k++] = m;
    }
  }
  return team;
}

bool counterable(PKMN::Data::Move m) {
  if (m == PKMN::Data::Move::None || m == PKMN::Data::Move::Counter)
    return false;
  const PKMN::Data::MoveData md = PKMN::Data::move_data(m);
  return md.bp > 0 && (md.type == PKMN::Data::Type::Normal ||
                       md.type == PKMN::Data::Type::Fighting);
}

bool flinch_move(PKMN::Data::Move m) {
  using enum PKMN::Data::Move;
  return m == Headbutt || m == Stomp || m == Bite || m == LowKick ||
         m == BoneClub || m == HyperFang || m == RollingKick;
}

// safari's get_match_keys, symmetric for both sides (purely public view),
// `own` the bookkeeping it checks.
std::pair<PKMN::Battle, PKMN::Durations> keys(const PKMN::Battle &own,
                                              const bool psy_sub[2]) {
  PKMN::Battle b{};
  PKMN::Durations d{};
  for (uint8_t i = 0; i < 2; i++) {
    PKMN::Volatiles &v = b.sides[i].active.volatiles;
    v.set_substitute_hp(psy_sub[i] ? 255 : 20);
    v.set_state(50);
    v.set_binding(true);
    d.get(i).set_binding(1);
    b.sides[i].pokemon[0].hp = 15;
    b.sides[i].last_selected_move = PKMN::Data::Move(1);
    b.last_moves[i].index = 1;
    if (own.sides[i].active.volatiles.recharging() &&
        flinch_move(own.sides[1 - i].last_used_move)) {
      b.sides[i].active.volatiles.set_recharging(true);
    }
  }
  b.last_damage = 15;
  return {b, d};
}

std::string battle_string(const PKMN::Battle &b, const PKMN::Durations &d) {
  std::stringstream out;
  for (uint8_t s = 0; s < 2; s++) {
    const PKMN::Side &side = b.sides[s];
    out << "  p" << int(s + 1) << " order";
    for (uint8_t o : side.order)
      out << ' ' << int(o);
    out << " | last used " << PKMN::move_string(side.last_used_move)
        << ", selected " << PKMN::move_string(side.last_selected_move)
        << " | durations " << std::hex << d.get(s).data << std::dec
        << "\n    active " << PKMN::species_string(side.active.species)
        << " stats " << side.active.stats.atk << '/' << side.active.stats.def
        << '/' << side.active.stats.spe << '/' << side.active.stats.spc
        << " boosts " << int(side.active.boosts.atk()) << ','
        << int(side.active.boosts.def()) << ',' << int(side.active.boosts.spe())
        << ',' << int(side.active.boosts.spc()) << ','
        << int(side.active.boosts.acc()) << ',' << int(side.active.boosts.eva())
        << " volatiles " << PKMN::volatiles_to_string(side.active.volatiles)
        << " moves";
    for (const PKMN::MoveSlot &m : side.active.moves)
      out << ' ' << PKMN::move_string(m.id) << ':' << int(m.pp);
    out << '\n';
    for (const PKMN::Pokemon &p : side.pokemon) {
      if (p.species == PKMN::Data::Species::None)
        continue;
      out << "    " << PKMN::species_string(p.species) << ' ' << p.hp << '/'
          << p.stats.hp << " status " << int(uint8_t(p.status));
      for (const PKMN::MoveSlot &m : p.moves)
        out << ' ' << PKMN::move_string(m.id) << ':' << int(m.pp);
      out << '\n';
    }
  }
  out << "  turn " << b.turn << ", last damage " << b.last_damage
      << ", last moves " << int(b.last_moves[0].index) << '/'
      << int(b.last_moves[0].counterable) << ' ' << int(b.last_moves[1].index)
      << '/' << int(b.last_moves[1].counterable) << '\n';
  return out.str();
}

} // namespace

int main(int argc, char **argv) {
  bool force_bind = false;
  bool random_teams = false;
  std::string teams_file;
  std::vector<const char *> pos;
  for (int i = 1; i < argc; i++) {
    if (std::string(argv[i]) == "--force-bind")
      force_bind = true;
    else if (std::string(argv[i]) == "--random")
      random_teams = true;
    else if (std::string(argv[i]) == "--teams" && i + 1 < argc)
      teams_file = argv[++i];
    else
      pos.push_back(argv[i]);
  }
  const size_t games =
      pos.size() > 0 ? std::strtoul(pos[0], nullptr, 10) : 1000;
  std::mt19937_64 rng(pos.size() > 1 ? std::strtoull(pos[1], nullptr, 10) : 1);
  const std::vector<PKMN::Data::Move> banned = banned_moves(
      pos.size() > 2 && std::string(pos[2]) != "-" ? pos[2] : nullptr);
  const std::string only = pos.size() > 3 ? pos[3] : "";
  std::vector<Team> pool;
  if (!teams_file.empty()) {
    size_t parse_errors = 0;
    pool = load_any_teams(teams_file, parse_errors);
    if (pool.empty()) {
      std::printf("no teams loaded from %s\n", teams_file.c_str());
      return 1;
    }
  }
  std::map<std::string, size_t> reasons;
  size_t failed = 0, updates = 0, printed = 0, underflows = 0;
  // `unshown` against the truth, per (update, view)
  size_t views_n = 0, sel_diff = 0, sel_unflagged = 0, counter_unflagged = 0,
         flagged = 0, flagged_same = 0, flagged_live = 0, printed_unshown = 0;
  for (size_t g = 0; g < games; g++) {
    const Team t1 = pool.empty()
                        ? test_team(rng, banned, force_bind, random_teams)
                        : pool[rng() % pool.size()];
    const Team t2 = pool.empty()
                        ? test_team(rng, banned, force_bind, random_teams)
                        : pool[rng() % pool.size()];
    pkmn_gen1_battle b = init_battle(rng(), t1, t2);
    PKMN::Durations truth_d{};
    const std::array<uint8_t, 2> sizes = {uint8_t(t1.size()),
                                          uint8_t(t2.size())};
    Bookkeeping bk(sizes);
    PublicView pview{};
    Binds binds;
    std::array<uint8_t, LOG_SIZE> buf{};
    pkmn_gen1_battle_options options{};
    pkmn_choice c[2] = {0, 0};
    RequestData rq[2]{};
    std::vector<std::string> text;
    bool psy_sub[2] = {false, false};
    bool bad = false;
    for (int turn = 0; turn < 1000 && !bad; turn++) {
      pkmn_gen1_log_options log{buf.data(), buf.size()};
      pkmn_gen1_chance_options chance{};
      chance.durations = std::bit_cast<pkmn_gen1_chance_durations>(truth_d);
      pkmn_gen1_battle_options_set(&options, &log, &chance, nullptr);
      const PKMN::Battle before = PKMN::view(b);
      const pkmn_result r = pkmn_gen1_battle_update(&b, c[0], c[1], &options);
      {
        const PKMN::Battle &after = PKMN::view(b);
        for (uint8_t p = 0; p < 2; p++) {
          if (before.sides[p].order[0] != after.sides[p].order[0])
            continue;
          for (int j = 0; j < 4; j++) {
            if (before.sides[p].active.moves[j].id != PKMN::Data::Move::None &&
                before.sides[p].active.moves[j].id ==
                    after.sides[p].active.moves[j].id &&
                before.sides[p].active.moves[j].pp == 0 &&
                after.sides[p].active.moves[j].pp == 63) {
              underflows++;
            }
          }
        }
      }
      binds.update(before, PKMN::view(b));
      truth_d = std::bit_cast<PKMN::Durations>(
          *pkmn_gen1_battle_options_chance_durations(&options));
      updates++;
      {
        PKMN::Log::Parser<PKMN::Log::View::omniscient> parser{buf.data()};
        parser.battle = b;
        parser.parse();
        text.push_back(
            "-- " + PKMN::side_choice_string(PKMN::view(b).sides[0], c[0]) +
            " / " + PKMN::side_choice_string(PKMN::view(b).sides[1], c[1]));
        for (size_t j = 0; j < parser.log.size(); j++) {
          const std::string &l = parser.log[j];
          text.push_back(l);
          // `|kind|pNa: ...`: N is the side
          const auto side_of = [](const std::string &line) {
            const size_t k = line.find("|p", 1);
            return k == std::string::npos ? -1 : line[k + 2] - '1';
          };
          const int k = side_of(l);
          if (k < 0 || k > 1)
            continue;
          const bool sub = l.find("|Substitute") != std::string::npos;
          if ((sub && (l.starts_with("|-start|") || l.starts_with("|-end|"))) ||
              l.starts_with("|switch|") || l.starts_with("|faint|")) {
            psy_sub[k] = false;
          } else if (sub && l.starts_with("|-activate|") && j > 0 &&
                     parser.log[j - 1].find("|Psywave|") != std::string::npos) {
            psy_sub[k] = true;
          }
        }
      }
      size_t used = 0;
      while (buf[used] != 0)
        used += 1 + message_size(ArgType(buf[used]), &buf[used + 1]);
      std::array<pkmn_choice, MAX_CHOICES> opts[2];
      size_t n[2] = {0, 0};
      for (uint8_t p = 0; p < 2 && !pkmn_result_type(r); p++) {
        const pkmn_choice_kind kind = p ? pkmn_result_p2(r) : pkmn_result_p1(r);
        n[p] = pkmn_gen1_battle_choices(&b, p ? PKMN_PLAYER_P2 : PKMN_PLAYER_P1,
                                        kind, opts[p].data(), opts[p].size());
      }
      {
        std::array<uint8_t, LOG_SIZE> v = buf;
        const size_t len = pview.apply({v.data(), used + 1});
        bk.update(split({v.data(), len}));
        if (!pkmn_result_type(r)) {
          for (uint8_t p = 0; p < 2; p++) {
            const pkmn_choice_kind kind =
                p ? pkmn_result_p2(r) : pkmn_result_p1(r);
            rq[p] = request_data(PKMN::view(b), p, kind,
                                 binds.of(PKMN::view(b), p));
          }
        }
        // Check raw_history ring buffer invariants.
        const size_t expected_hist =
            std::min<size_t>(size_t(turn), Bookkeeping::HISTORY_CAP);
        if (bk.history_size() != expected_hist) {
          bad = true;
          failed++;
          reasons["raw_history size mismatch"]++;
        } else if (expected_hist > 0) {
          const RawUpdate &ru = bk.recent(0);
          if (ru.moved_first > 2) {
            bad = true;
            failed++;
            reasons["raw_history invalid moved_first"]++;
          }
          for (uint8_t s = 0; s < 2 && !bad; s++) {
            const SideAction &sa = ru.side[s];
            const bool needs_actor = sa.kind == ActionKind::Move ||
                                     sa.kind == ActionKind::Switch ||
                                     sa.kind == ActionKind::UnrevealedMove;
            if (needs_actor && sa.actor_species == 0) {
              bad = true;
              failed++;
              reasons["raw_history missing actor_species"]++;
            }
            if ((sa.kind == ActionKind::Move || sa.kind == ActionKind::Switch ||
                 sa.kind == ActionKind::ForceSwitch) &&
                sa.payload == 0) {
              bad = true;
              failed++;
              reasons["raw_history missing payload"]++;
            }
          }
        }
        for (uint8_t f = 0; f < 2; f++) {
          const PKMN::Data::Move truth =
              PKMN::view(b).sides[f].last_selected_move;
          const PKMN::Data::Move tracked =
              bk.battle.sides[f].last_selected_move;
          const bool flag = bk.unshown[f];
          views_n++;
          flagged += flag;
          flagged_same += flag && truth == tracked;
          flagged_live += flag && PKMN::view(b).last_moves[f].counterable;
          if (truth != tracked) {
            sel_diff++;
            if (!flag) {
              sel_unflagged++;
              const bool counter = counterable(truth) != counterable(tracked);
              counter_unflagged += counter;
              if (printed_unshown++ < 3) {
                std::printf("== unshown: game %zu, turn %d, side p%d: "
                            "selected %s, tracked %s%s\n",
                            g, turn, f + 1, PKMN::move_string(truth).c_str(),
                            PKMN::move_string(tracked).c_str(),
                            counter ? " (counterability differs)" : "");
                const size_t from = text.size() > 12 ? text.size() - 12 : 0;
                for (size_t j = from; j < text.size(); j++)
                  std::printf("%s\n", text[j].c_str());
              }
            }
          }
        }
        if (!bad) {
          const auto [key, dkey] = keys(bk.battle, psy_sub);
          std::string reason;
          if (!PKMN::Client::compare_battles(bk.battle, bk.durations,
                                             PKMN::view(b), truth_d, key, dkey,
                                             reason)) {
            bad = true;
            failed++;
            reasons[reason]++;
            if (reason.find(only) != std::string::npos && printed++ < 3) {
              std::printf("== game %zu, turn %d: %s\n", g, turn,
                          reason.c_str());
              const size_t from = text.size() > 30 ? text.size() - 30 : 0;
              for (size_t j = from; j < text.size(); j++)
                std::printf("%s\n", text[j].c_str());
              std::printf("truth:\n%sbookkeeping:\n%s",
                          battle_string(PKMN::view(b), truth_d).c_str(),
                          battle_string(bk.battle, bk.durations).c_str());
            }
          }
        }
      }
      if (pkmn_result_type(r))
        break;
      // uniform over Showdown's choices (or force-bind), played as libpkmn's
      for (uint8_t p = 0; p < 2; p++) {
        std::array<pkmn_choice, MAX_CHOICES> shown{};
        const uint8_t k = showdown_choices(rq[p], shown.data());
        pkmn_choice option = shown[rng() % k];
        if (force_bind && rq[p].kind == RequestData::Move_) {
          // Prefer clicking a legal binding move if our active has one.
          pkmn_choice bind_opt = 0;
          if (!rq[p].active.locked) {
            for (uint8_t i = 0; i < k; i++) {
              if (choice_type(shown[i]) == PKMN_CHOICE_MOVE) {
                const uint8_t d = choice_data(shown[i]);
                if (d >= 1 && d <= 4 &&
                    is_binding(rq[p].active.moves[d - 1].id)) {
                  bind_opt = shown[i];
                  break;
                }
              }
            }
          } else if (is_binding(rq[p].active.moves[0].id)) {
            for (uint8_t i = 0; i < k; i++) {
              if (choice_type(shown[i]) == PKMN_CHOICE_MOVE) {
                bind_opt = shown[i];
                break;
              }
            }
          }
          if (bind_opt) {
            option = bind_opt;
          } else {
            // If foe is binding or has a binding move, switch 90% of the time
            // to drain binding PP and trigger 0 -> 63 underflow, while staying
            // in 10% of the time to test multi-turn continuations & silent
            // ends.
            const PKMN::Side &foe = PKMN::view(b).sides[1 - p];
            bool foe_has_bind = foe.active.volatiles.binding();
            for (int j = 0; j < 4 && !foe_has_bind; j++)
              foe_has_bind |= is_binding(foe.active.moves[j].id);
            if (foe_has_bind && (rng() % 10) != 0) {
              std::array<pkmn_choice, MAX_CHOICES> sw{};
              uint8_t nsw = 0;
              for (uint8_t i = 0; i < k; i++) {
                if (choice_type(shown[i]) == PKMN_CHOICE_SWITCH)
                  sw[nsw++] = shown[i];
              }
              if (nsw > 0)
                option = sw[rng() % nsw];
            }
          }
        }
        c[p] = engine_choice(option, {opts[p].data(), n[p]});
      }
    }
  }
  std::printf("check_bookkeeping: %zu games, %zu updates, %zu PP underflows: "
              "%zu games mismatched\n",
              games, updates, underflows, failed);
  std::vector<std::pair<size_t, std::string>> sorted;
  for (const auto &[r, k] : reasons)
    sorted.push_back({k, r});
  std::sort(sorted.rbegin(), sorted.rend());
  for (const auto &[k, r] : sorted)
    std::printf("  %6zu  %s\n", k, r.c_str());
  std::printf("unshown: %zu views; the other side's last selected move differs "
              "in %zu, %zu of them unflagged "
              "(%zu changing counterability); flag set in %zu (%.2f%%), %zu of "
              "them with the truth's move, %zu "
              "with its counterable flag set\n",
              views_n, sel_diff, sel_unflagged, counter_unflagged, flagged,
              100.0 * flagged / std::max<size_t>(1, views_n), flagged_same,
              flagged_live);
  return failed != 0 || counter_unflagged != 0;
}
