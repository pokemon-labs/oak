// Checks client.h against the true battle (birch's check_client for Gen 1):
// each player's Client, fed what Showdown would send it, must give the same
// request, choices and choice texts as self-play (self-play.h) gives that
// player, and at each decision the same bookkeeping and history as a
// Bookkeeping fed that player's view bytes directly.
//
// Per update, each player's message is its view (view.h) printed by the
// Formatter's Stream::View with the other side numbered as the view numbers
// it, wrapped as Showdown's room sends it: the room's header lines before
// the first update, a blank line and a timestamp, `upkeep` before `turn`, a
// chat line now and then. Then each player's request, written as
// Showdown's JSON (sim/side.ts getRequestData, sim/pokemon.ts
// getMoveRequestData: the locks, Fight, Struggle and maybeLocked as
// request-data.h has them). Choices are uniform over Showdown's, each
// sent to the Client too; a battle stops at turn 300.
//
// The JSON writer is this file's reading of Showdown, so the reader is
// checked against it here, and against Showdown's own requests by
// `check-client showdown DUMP` (cpp/tests/showdown/play.cjs's dump: every
// request parses, and the Client's choices are the ones Showdown takes).
//
//   check-client [GAMES] [SEED] [TEAM_FILE]
//   check-client showdown DUMP
//
// With TEAM_FILE, the teams are drawn from it (with its nicknames' species
// names) instead of truly random; both modes count each move request's
// shape (a lock, Fight, maybeLocked, ...), so the bind tracking can be held
// up to Showdown's on one pool.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <showdown/client.h>
#include <showdown/format.h>
#include <showdown/names.h>
#include <showdown/self-play.h>
#include <showdown/teams.h>
#include <showdown/view.h>

using namespace Showdown;

namespace {

std::string quote(std::string_view s) {
  std::string out = "\"";
  for (const char c : s) {
    if (c == '"' || c == '\\')
      out += '\\';
    out += c;
  }
  return out + "\"";
}

std::string status_text(uint8_t s) {
  using S = PKMN::Data::Status;
  if (s & 7)
    return " slp";
  if (s == uint8_t(S::Toxic))
    return " tox";
  if (s == uint8_t(S::Poison))
    return " psn";
  if (s == uint8_t(S::Burn))
    return " brn";
  if (s == uint8_t(S::Freeze))
    return " frz";
  if (s == uint8_t(S::Paralysis))
    return " par";
  return "";
}

std::string move_name(PKMN::Data::Move m) {
  return std::string(names::MOVES[uint8_t(m)]);
}
std::string move_id(PKMN::Data::Move m) {
  return detail::key(names::MOVES[uint8_t(m)]);
}

// `r` as Showdown's JSON for `player`, whose Pokémon in slot s are named by
// `names` at party position side.order[s - 1].
std::string to_json(const RequestData &r, uint16_t rqid, const PKMN::Side &side,
                    const Names &names, uint8_t player) {
  std::string j = "{";
  if (r.kind == RequestData::Move_) {
    const RequestData::Active &a = r.active;
    j += "\"active\":[{\"moves\":[";
    if (a.locked) {
      const PKMN::Data::Move m = a.moves[0].id;
      if (a.recharge)
        j += "{\"move\":\"Recharge\",\"id\":\"recharge\"}";
      else if (m == PKMN::Data::Move::None)
        j += "{\"move\":\"Fight\",\"id\":\"fight\"}";
      else if (m == PKMN::Data::Move::Struggle)
        j += "{\"move\":\"Struggle\",\"id\":\"struggle\",\"target\":"
             "\"randomNormal\",\"disabled\":false}";
      else
        j += "{\"move\":" + quote(move_name(m)) +
             ",\"id\":" + quote(move_id(m)) + "}";
    } else {
      bool first = true;
      for (const RequestData::ActiveMove &m : a.moves) {
        if (m.id == PKMN::Data::Move::None)
          continue;
        if (!first)
          j += ",";
        first = false;
        j += "{\"move\":" + quote(move_name(m.id)) +
             ",\"id\":" + quote(move_id(m.id)) +
             ",\"pp\":" + std::to_string(m.pp) +
             ",\"maxpp\":" + std::to_string(m.maxpp) +
             ",\"target\":\"normal\",\"disabled\":" +
             (m.disabled ? "true" : "false") + "}";
      }
    }
    j += "]";
    if (a.trapped)
      j += ",\"trapped\":true";
    if (a.maybe_locked)
      j += ",\"maybeLocked\":true";
    j += "}],";
  } else if (r.kind == RequestData::Switch) {
    j += "\"forceSwitch\":[true],";
  } else {
    j += "\"wait\":true,";
  }
  j += "\"side\":{\"name\":" + quote(names.player[player]) + ",\"id\":\"p" +
       std::to_string(player + 1) + "\",\"pokemon\":[";
  for (uint8_t i = 0; i < r.size; i++) {
    const RequestData::Pokemon &q = r.side[i];
    if (i)
      j += ",";
    std::string details(names::SPECIES[uint8_t(q.species)]);
    if (q.level != 100)
      details += ", L" + std::to_string(q.level);
    const std::string condition = q.hp == 0 ? "0 fnt"
                                            : std::to_string(q.hp) + "/" +
                                                  std::to_string(q.max_hp) +
                                                  status_text(q.status);
    j += "{\"ident\":" +
         quote("p" + std::to_string(player + 1) + ": " +
               names.nickname[player][side.order[i] - 1]) +
         ",\"details\":" + quote(details) +
         ",\"condition\":" + quote(condition) +
         ",\"active\":" + (q.active ? "true" : "false") +
         ",\"stats\":{\"atk\":" + std::to_string(q.stats.atk) +
         ",\"def\":" + std::to_string(q.stats.def) +
         ",\"spa\":" + std::to_string(q.stats.spc) +
         ",\"spd\":" + std::to_string(q.stats.spc) +
         ",\"spe\":" + std::to_string(q.stats.spe) + "},\"moves\":[";
    bool first = true;
    for (uint8_t k = 0; k < 4; k++) {
      if (q.moves[k] == PKMN::Data::Move::None)
        continue;
      if (!first)
        j += ",";
      first = false;
      j += quote(move_id(q.moves[k]));
    }
    j += "],\"baseAbility\":\"noability\",\"item\":\"\",\"pokeball\":"
         "\"pokeball\"}";
  }
  j += "]}";
  if (r.kind != RequestData::Wait)
    j += ",\"noCancel\":true";
  j += ",\"rqid\":" + std::to_string(rqid) + "}";
  return j;
}

// A move request's shape, for comparing how often each comes up here and
// on Showdown.
const char *shape(const RequestData &q) {
  const RequestData::Active &a = q.active;
  return a.trapped   ? "hard lock"
         : !a.locked ? (a.maybe_locked ? "maybeLocked" : "move list")
         : a.moves[0].id == PKMN::Data::Move::None     ? "Fight"
         : a.moves[0].id == PKMN::Data::Move::Struggle ? "Struggle"
                                                       : "semi-lock";
}

// The fields where two requests differ, named; empty if none.
std::string request_diff(const RequestData &a, const RequestData &b) {
  std::string out;
  const auto field = [&](const std::string &name, int x, int y) {
    if (x != y)
      out += " " + name + " " + std::to_string(x) + " vs " + std::to_string(y);
  };
  field("kind", a.kind, b.kind);
  field("update", a.update, b.update);
  field("locked", a.active.locked, b.active.locked);
  field("recharge", a.active.recharge, b.active.recharge);
  field("trapped", a.active.trapped, b.active.trapped);
  field("maybe_locked", a.active.maybe_locked, b.active.maybe_locked);
  field("size", a.size, b.size);
  for (int k = 0; k < 4; k++) {
    const std::string m = "active move " + std::to_string(k) + " ";
    const RequestData::ActiveMove &x = a.active.moves[k],
                                  &y = b.active.moves[k];
    field(m + "id", int(x.id), int(y.id));
    field(m + "pp", x.pp, y.pp);
    field(m + "maxpp", x.maxpp, y.maxpp);
    field(m + "disabled", x.disabled, y.disabled);
  }
  for (int s = 0; s < 6; s++) {
    const std::string q = "side " + std::to_string(s) + " ";
    const RequestData::Pokemon &x = a.side[s], &y = b.side[s];
    field(q + "species", int(x.species), int(y.species));
    field(q + "level", x.level, y.level);
    field(q + "hp", x.hp, y.hp);
    field(q + "max_hp", x.max_hp, y.max_hp);
    field(q + "status", x.status, y.status);
    field(q + "active", x.active, y.active);
    field(q + "atk", x.stats.atk, y.stats.atk);
    field(q + "def", x.stats.def, y.stats.def);
    field(q + "spe", x.stats.spe, y.stats.spe);
    field(q + "spc", x.stats.spc, y.stats.spc);
    for (int k = 0; k < 4; k++)
      field(q + "move " + std::to_string(k), int(x.moves[k]), int(y.moves[k]));
  }
  return out;
}

struct Counts {
  uint64_t games = 0, decisions = 0, forced = 0, updates = 0, capped = 0;
  std::map<std::string, uint64_t> shapes;
  std::map<std::string, uint64_t> failures;
  std::map<std::string, uint64_t> unknown;
  int printed = 0;
};

struct Game {
  SelfPlay d;
  Names names;
  View views[2] = {View{0}, View{1}};
  Names viewed[2];
  Client clients[2];
  uint16_t rqid = 0;
  bool started = false;
  size_t seen[2] = {0, 0}; // history compared so far
  bool failed = false;
  std::mt19937_64 *rng;
  Counts *n;
  uint64_t game;

  void fail(const std::string &what, const std::string &detail = "") {
    failed = true;
    n->failures[what]++;
    if (n->printed < 12 && n->failures[what] <= 2) {
      n->printed++;
      std::printf("FAIL %s (game %llu, turn %u)\n%s", what.c_str(),
                  (unsigned long long)game, d.turn(), detail.c_str());
    }
  }

  int team_size(uint8_t p) const {
    int k = 0;
    for (const PKMN::Pokemon &x : d.state().sides[p].pokemon)
      k += x.species != PKMN::Data::Species::None;
    return k;
  }

  // Each player's message for the update in d.buffer, then its request.
  void send_update() {
    const size_t used = d.used;
    for (uint8_t p = 0; p < 2; p++) {
      std::vector<uint8_t> copy(d.buffer.begin(),
                                d.buffer.begin() + std::ptrdiff_t(used + 1));
      views[p].apply(copy);
      const uint8_t foe = 1 - p;
      viewed[p].player = names.player;
      viewed[p].nickname[p] = names.nickname[p];
      for (uint8_t slot = 1; slot <= 6; slot++) {
        if (views[p].number[slot])
          viewed[p].nickname[foe][views[p].number[slot] - 1] =
              names.nickname[foe][slot - 1];
      }
      const Formatter formatter(viewed[p], Stream::View);
      std::string msg;
      if (!started) {
        msg += "|init|battle\n|title|" + names.player[0] + " vs. " +
               names.player[1] + "\n|j|☆" + names.player[p] +
               "\n|t:|1700000000\n|gametype|singles\n|player|p1|" +
               names.player[0] + "|1|\n|player|p2|" + names.player[1] +
               "|2|\n|teamsize|p1|" + std::to_string(team_size(0)) +
               "\n|teamsize|p2|" + std::to_string(team_size(1)) +
               "\n|gen|1\n|tier|[Gen 1] OU\n|rule|Sleep Clause Mod: Limit one "
               "foe put to sleep\n|\n|t:|1700000000\n|start\n";
      } else {
        msg += "|\n|t:|1700000000\n";
      }
      if ((*rng)() % 16 == 0)
        msg += "|c|☆" + names.player[foe] + "|gl hf\n";
      for (const std::string &l : formatter.format(copy)) {
        if (l.starts_with("|turn|"))
          msg += "|upkeep\n";
        msg += l + "\n";
      }
      if ((*rng)() % 64 == 0)
        msg += "|inactive|Battle timer is ON\n";
      deliver(p, msg);
    }
    started = true;
    if (d.over())
      return;
    rqid++;
    for (uint8_t p = 0; p < 2; p++)
      ask(p);
  }

  void deliver(uint8_t p, const std::string &msg) {
    if (failed)
      return;
    try {
      clients[p].feed(msg);
    } catch (const std::exception &e) {
      fail(std::string("feed: ") + e.what());
    }
  }

  void ask(uint8_t p) {
    if (failed)
      return;
    const std::string json =
        to_json(d.request[p], rqid, d.state().sides[p], names, p);
    try {
      clients[p].request(json);
    } catch (const std::exception &e) {
      fail(std::string("request: ") + e.what(), "  " + json + "\n");
    }
  }

  // Compares p's Client with self-play at a decision: the request and its
  // choices; with `take` (two or more choices, a decision a player makes),
  // also the bookkeeping and the history since the last one.
  void compare(uint8_t p, bool take) {
    if (failed)
      return;
    Client &c = clients[p];
    const std::string diff = request_diff(d.request[p], c.req);
    if (!diff.empty()) {
      return fail("request", "  " +
                                 to_json(d.request[p], rqid, d.state().sides[p],
                                         names, p) +
                                 "\n " + diff + "\n");
    }
    const uint8_t k = d.n_option[p];
    if (k != c.n || !std::equal(d.option[p].begin(), d.option[p].begin() + k,
                                c.options.begin()))
      return fail("choices");
    for (uint8_t x = 0; x < k; x++) {
      const pkmn_choice ch = d.option[p][x];
      const std::string want =
          "/choose " +
          (choice_type(ch) == PKMN_CHOICE_MOVE
               ? "move " + std::to_string(choice_data(ch))
               : "switch " + std::to_string(choice_data(ch))) +
          "|" + std::to_string(rqid);
      if (c.choice(x) != want)
        return fail("choice text", "  " + c.choice(x) + " vs " + want + "\n");
    }
    if (!take)
      return;
    const Bookkeeping &want = d.bk;
    const Bookkeeping &got = c.bookkeeping();
    if (std::memcmp(&want.battle, &got.battle, sizeof(PKMN::Battle)) != 0)
      return fail("bookkeeping: battle");
    if (std::memcmp(&want.durations, &got.durations, sizeof(PKMN::Durations)) !=
        0) {
      return fail("bookkeeping: durations");
    }
    if (want.unshown != got.unshown || want.teamsize != got.teamsize ||
        want.raw_count != got.raw_count ||
        std::memcmp(&want.raw_history, &got.raw_history,
                    sizeof(want.raw_history)) != 0)
      return fail("bookkeeping: unshown, teamsize, or raw_history");
    const auto &h = d.history;
    const auto &ch = c.history();
    if (h.size() != ch.size()) {
      return fail("history size", "  " + std::to_string(h.size()) + " vs " +
                                      std::to_string(ch.size()) + "\n");
    }
    for (size_t u = seen[p]; u < h.size(); u++) {
      n->updates++;
      if (h[u].size() != ch[u].size())
        return fail("history: an update's length");
      for (size_t m = 0; m < h[u].size(); m++) {
        const Obs &a = h[u][m], &b = ch[u][m];
        if (a.type != b.type || a.size() != b.size() ||
            std::memcmp(a.data, b.data, a.size()) != 0) {
          return fail("history: a message",
                      "  kind " + std::to_string(int(a.type)) + "\n");
        }
      }
    }
    seen[p] = h.size();
  }

  void play(const pkmn_gen1_battle &battle) {
    d.track = true;
    d.reset(battle);
    send_update();
    while (!d.over() && !failed) {
      if (d.turn() > 300) {
        n->capped++;
        break;
      }
      bool acted = false;
      for (uint8_t p = 0; p < 2; p++) {
        if (failed || d.over() || !d.needs_choice(p))
          continue;
        acted = true;
        const uint8_t k = d.n_option[p];
        if (d.request[p].kind == RequestData::Move_)
          n->shapes[shape(d.request[p])]++;
        compare(p, k > 1);
        if (k > 1)
          n->decisions++;
        else
          n->forced++;
        const uint8_t x = std::uniform_int_distribution<int>(0, k - 1)(*rng);
        if (!failed)
          clients[p].choose(x);
        switch (d.choose(p, d.option[p][x])) {
        case SelfPlay::Held:
          break;
        case SelfPlay::Advanced:
        case SelfPlay::Ended:
          send_update();
          break;
        }
        break;
      }
      if (!acted)
        break;
    }
    for (const Client &c : clients) {
      for (const std::string &t : c.unknown)
        n->unknown[t]++;
    }
    n->games++;
  }
};

// --- check_client showdown DUMP: Showdown's own requests.

std::string choice_key(std::string s) {
  // "/choose move 2|7" -> "move 2"
  if (s.starts_with("/choose "))
    s = s.substr(8);
  return s.substr(0, s.find('|'));
}

int showdown(const char *path) {
  std::ifstream in(path);
  if (!in) {
    std::printf("can't read %s\n", path);
    return 2;
  }
  std::string line;
  std::unique_ptr<Client> clients[2];
  bool dead[2] = {false, false};
  std::vector<std::string> text;
  int channel = -1;
  uint64_t battles = 0, requests = 0, choices = 0, failed = 0, printed = 0;
  std::map<std::string, uint64_t> failures, unknown, shapes;
  const auto fail = [&](int side, const std::string &what,
                        const std::string &detail) {
    dead[side] = true;
    failures[what]++;
    failed++;
    if (printed++ < 10)
      std::printf("FAIL p%d %s (battle %llu)\n  %s\n", side + 1, what.c_str(),
                  (unsigned long long)battles, detail.c_str());
  };
  while (std::getline(in, line)) {
    if (channel >= 0) {
      if (line == ".") {
        if (channel > 0 && !dead[channel - 1]) {
          std::string msg;
          for (const std::string &l : text)
            msg += l + "\n";
          try {
            clients[channel - 1]->feed(msg);
          } catch (const std::exception &e) {
            fail(channel - 1, "feed", e.what());
          }
        }
        text.clear();
        channel = -1;
      } else {
        text.push_back(line);
      }
      continue;
    }
    if (line.starts_with("B ")) {
      for (int s = 0; s < 2; s++) {
        if (clients[s]) {
          for (const std::string &t : clients[s]->unknown)
            unknown[t]++;
        }
        clients[s] = std::make_unique<Client>();
        dead[s] = false;
      }
      battles++;
    } else if (line.starts_with("U ")) {
      channel = std::atoi(line.c_str() + 2);
    } else if (line.starts_with("R ")) {
      // R SIDE JSON: a request
      const int s = line[2] - '0';
      if (dead[s])
        continue;
      requests++;
      try {
        clients[s]->request(line.substr(4));
      } catch (const std::exception &e) {
        fail(s, "request", std::string(e.what()) + "\n  " + line.substr(4));
      }
    } else if (line.starts_with("C ")) {
      // C SIDE CHOICE\tCHOICE...: the choices Showdown takes; X SIDE I: the one
      // made
      const int s = line[2] - '0';
      if (dead[s])
        continue;
      std::set<std::string> want, got;
      size_t start = 4;
      while (start <= line.size()) {
        size_t tab = line.find('\t', start);
        if (tab == std::string::npos)
          tab = line.size();
        if (tab > start)
          want.insert(line.substr(start, tab - start));
        start = tab + 1;
      }
      Client &c = *clients[s];
      for (uint8_t i = 0; i < c.n; i++)
        got.insert(choice_key(c.choice(i)));
      choices++;
      if (c.req.kind == RequestData::Move_)
        shapes[shape(c.req)]++;
      if (want != got) {
        std::string w, g;
        for (const std::string &x : want)
          w += " [" + x + "]";
        for (const std::string &x : got)
          g += " [" + x + "]";
        fail(s, "choices",
             "Showdown's" + w + "\n  the client's" + g + " (request kind " +
                 std::to_string(int(c.req.kind)) + ", rqid " +
                 std::to_string(c.rqid) + ")");
      }
    } else if (line.starts_with("X ")) {
      const int s = line[2] - '0';
      if (dead[s])
        continue;
      const std::string made = line.substr(4);
      Client &c = *clients[s];
      for (uint8_t i = 0; i < c.n; i++) {
        if (choice_key(c.choice(i)) == made)
          c.choose(i);
      }
    }
  }
  for (int s = 0; s < 2; s++) {
    if (clients[s]) {
      for (const std::string &t : clients[s]->unknown)
        unknown[t]++;
    }
  }
  std::printf("%llu battles, %llu requests, %llu choice sets compared\n",
              (unsigned long long)battles, (unsigned long long)requests,
              (unsigned long long)choices);
  for (const auto &[what, count] : shapes)
    std::printf("  move request: %-14s %llu\n", what.c_str(),
                (unsigned long long)count);
  for (const auto &[tag, count] : unknown)
    std::printf("  unknown tag %-20s %llu\n", tag.c_str(),
                (unsigned long long)count);
  for (const auto &[what, count] : failures)
    std::printf("  %-30s %llu\n", what.c_str(), (unsigned long long)count);
  std::printf("%llu failures\n", (unsigned long long)failed);
  return failed ? 1 : 0;
}

} // namespace

int main(int argc, char **argv) {
  if (argc > 2 && std::string(argv[1]) == "showdown")
    return showdown(argv[2]);
  const uint64_t games = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1000;
  const uint64_t seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1;

  std::vector<Team> pool;
  if (argc > 3) {
    size_t errors = 0;
    pool = load_teams({argv[3]}, errors);
    if (pool.empty() || errors) {
      std::printf("%s: %zu teams, %zu errors\n", argv[3], pool.size(), errors);
      return 2;
    }
  }
  std::mt19937_64 rng(seed);
  Counts n;
  for (uint64_t g = 0; g < games; g++) {
    const Team t1 = pool.empty() ? random_team(rng) : pool[rng() % pool.size()];
    const Team t2 = pool.empty() ? random_team(rng) : pool[rng() % pool.size()];
    auto game = std::make_unique<Game>();
    game->rng = &rng;
    game->n = &n;
    game->game = g;
    game->names.player = {"Alice Smith", "bob"};
    const Team *teams[2] = {&t1, &t2};
    for (size_t s = 0; s < 2; s++) {
      std::map<std::string, int> seen;
      for (size_t i = 0; i < teams[s]->size(); i++) {
        std::string nick(names::SPECIES[uint8_t((*teams[s])[i].species)]);
        const int k = ++seen[nick];
        if (k > 1)
          nick += " " + std::to_string(k);
        game->names.nickname[s][i] = nick;
      }
    }
    game->play(init_battle(rng(), t1, t2));
  }
  std::printf("%llu games (%llu capped at turn 300), %llu decisions, %llu "
              "forced, %llu updates compared\n",
              (unsigned long long)n.games, (unsigned long long)n.capped,
              (unsigned long long)n.decisions, (unsigned long long)n.forced,
              (unsigned long long)n.updates);
  for (const auto &[what, count] : n.shapes)
    std::printf("  move request: %-14s %llu\n", what.c_str(),
                (unsigned long long)count);
  for (const auto &[tag, count] : n.unknown)
    std::printf("  unknown tag %-20s %llu\n", tag.c_str(),
                (unsigned long long)count);
  uint64_t total = 0;
  for (const auto &[what, count] : n.failures) {
    std::printf("  %-50s %llu\n", what.c_str(), (unsigned long long)count);
    total += count;
  }
  std::printf("%llu games failed\n", (unsigned long long)total);
  return total ? 1 : 0;
}
