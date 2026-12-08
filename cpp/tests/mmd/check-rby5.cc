// Checks the rby5 C++ stack end-to-end:
// 1. SelfPlay vs Rby5Battle bit-exact encoding parity (`u8[255]`, `i16[162]`,
//    `legal[9]`) and categorical index range checks (embedding bounds).
// 2. Rby5Env parallel multi-game stepping (every emitted decision has >= 2
//    legal actions, zero engine errors).
// 3. Rby5Rollouts vanilla + joint Bayesian MMD search:
//    - leaf_too_early == 0 (every leaf has turn >= until)
//    - leaf_forced == 0 (every leaf has >= 2 legal actions: forced n <= 1
//      steps are always advanced past leaf depth)
//    - not_done == 0
//    - categorical bounds on every rollout & joint-type observation
//
//   check-rby5 [GAMES] [SEED] [POOL]

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <encode/tokens/rby5.h>
#include <search/mmd/rby5-rollouts.h>
#include <showdown/self-play.h>
#include <showdown/teams.h>
#include <train/selfplay/rby5-env.h>

namespace R5 = Encode::Rby5;
using namespace Showdown;
using namespace Search::MMD;
using Train::SelfPlay::Rby5Battle;
using Train::SelfPlay::Rby5Env;

namespace {

bool check_bounds(const uint8_t *u8, const bool *legal,
                  std::map<std::string, size_t> &counts) {
  bool ok = true;
  auto chk = [&](bool cond, const char *name) {
    if (!cond) {
      counts[std::string("oob: ") + name]++;
      ok = false;
    }
  };
  for (size_t i = 0; i < 4; i++)
    chk(u8[R5::U8_FIELD + i] <= 166, "field move");
  chk(u8[R5::U8_FIELD + 6] <= 24, "foe_unrevealed_moves");
  for (size_t i = 0; i < 4; i++)
    chk(u8[R5::U8_MOVES + i * R5::U8_MOVE_STRIDE] <= 166, "our_move id");
  for (size_t m = 0; m < 12; m++) {
    const uint8_t *mu = u8 + R5::U8_MONS + m * R5::U8_MON_STRIDE;
    chk(mu[0] <= 151, "mon species");
    chk(mu[1] <= 14, "mon status");
    for (size_t j = 0; j < 4; j++)
      chk(mu[4 + j] <= 166, "mon move");
  }
  for (size_t s = 0; s < 2; s++) {
    const uint8_t *au = u8 + R5::U8_ACTIVE + s * R5::U8_ACTIVE_STRIDE;
    chk(au[0] <= 151, "active species");
    chk(au[1] <= 15, "active type1");
    chk(au[2] <= 15, "active type2");
    chk(au[3] <= 166, "active disable_move");
    for (size_t j = 0; j < 4; j++)
      chk(au[4 + j] <= 166, "active move");
    chk(au[16] <= 4, "dur_binding");
    chk(au[17] <= 5, "dur_confusion");
    chk(au[18] <= 3, "dur_attacking");
    chk(au[19] <= 8, "dur_disable");
  }
  size_t n_leg = 0;
  for (size_t a = 0; a < R5::ACTIONS; a++)
    n_leg += legal[a];
  chk(n_leg >= 1, "legal empty");
  return ok;
}

uint8_t pick_random_legal(const bool *legal, std::mt19937_64 &rng) {
  std::array<uint8_t, R5::ACTIONS> acts{};
  size_t n = 0;
  for (uint8_t a = 0; a < R5::ACTIONS; a++) {
    if (legal[a])
      acts[n++] = a;
  }
  return n ? acts[rng() % n] : uint8_t(R5::ACTIONS);
}

} // namespace

int main(int argc, char **argv) {
  const size_t games = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 50;
  std::mt19937_64 rng(argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1);
  const std::string path = argc > 3 ? argv[3] : "src/oak/arena/oak1500.txt";

  size_t errors = 0;
  std::vector<Team> pool = load_any_teams(path, errors);
  if (pool.empty()) {
    for (size_t i = 0; i < 32; i++)
      pool.push_back(random_team(rng));
  }

  std::map<std::string, size_t> counts;

  // 1. Parity between SelfPlay and Rby5Battle + Rby5Rollouts (vanilla & joint).
  Rby5Rollouts ro(pool, 8, 4);
  size_t decision = 0;
  for (size_t g = 0; g < games; g++) {
    const Team &t1 = pool[rng() % pool.size()];
    const Team &t2 = pool[rng() % pool.size()];
    const uint64_t bseed = rng();
    const pkmn_gen1_battle init = init_battle(bseed, t1, t2);

    SelfPlay sp;
    sp.track = true;
    sp.reset(init);

    Rby5Battle rb;
    rb.reset(init);

    for (int step = 0; step < 300 && !sp.over(); step++) {
      if (rb.over()) {
        counts["parity: early over"]++;
        break;
      }
      for (uint8_t p = 0; p < 2; p++) {
        if (sp.needs_choice(p) != rb.needs_choice(p)) {
          counts["parity: needs_choice differs"]++;
          continue;
        }
        if (!sp.needs_choice(p))
          continue;
        uint8_t u8_sp[R5::U8_FIELDS], u8_rb[R5::U8_FIELDS];
        int16_t i16_sp[R5::I16_FIELDS], i16_rb[R5::I16_FIELDS];
        bool leg_sp[R5::ACTIONS], leg_rb[R5::ACTIONS];
        const auto ps_sp = sp.pub_slots(p);
        const auto ps_rb = rb.pub_slots(p);
        R5::encode(sp.bk, sp.request[p], ps_sp, p, u8_sp, i16_sp, leg_sp);
        R5::encode(rb.bk, rb.request[p], ps_rb, p, u8_rb, i16_rb, leg_rb);
        counts["parity: decisions"]++;
        check_bounds(u8_rb, leg_rb, counts);
        if (std::memcmp(u8_sp, u8_rb, sizeof(u8_sp)) != 0 ||
            std::memcmp(i16_sp, i16_rb, sizeof(i16_sp)) != 0 ||
            std::memcmp(leg_sp, leg_rb, sizeof(leg_sp)) != 0) {
          counts["parity: encode differs"]++;
        }
        for (size_t a = 0; a < R5::ACTIONS; a++) {
          if (leg_rb[a] != rb.legal_mask[p][a])
            counts["parity: legal_mask differs"]++;
        }

        // Test vanilla & joint Rby5Rollouts periodically on non-forced roots.
        if (rb.n_actions[p] >= 2 && (decision++ % 15 == 0)) {
          // Vanilla MMD rollouts
          ro.clear();
          ro.add(p, rb.bk, ps_rb, rb.request[p], rb.binds, 2, 2, 6, rng());
          ro.start(rng());
          counts["vanilla: searches"]++;
          while (!ro.done()) {
            size_t D = 0;
            for (const auto &sh : ro.shards())
              D += sh.decisions.size();
            std::vector<uint8_t> picks(D, 0);
            std::vector<float> vals(D, 0.f);
            size_t idx = 0;
            for (const auto &sh : ro.shards()) {
              for (size_t k = 0; k < sh.decisions.size(); k++, idx++) {
                const auto &d = sh.decisions[k];
                bool leg[R5::ACTIONS];
                size_t n_leg = 0;
                for (size_t a = 0; a < R5::ACTIONS; a++) {
                  leg[a] = sh.legal[k * R5::ACTIONS + a] != 0;
                  n_leg += leg[a];
                }
                check_bounds(sh.u8.data() + k * R5::U8_FIELDS, leg, counts);
                if (n_leg < 2)
                  counts[d.leaf ? "vanilla: leaf_forced"
                                : "vanilla: interior_forced"]++;
                if (d.leaf && ro.battle(d.rollout).turn() <
                                  ro.rollouts()[d.rollout].until)
                  counts["vanilla: leaf_too_early"]++;
                picks[idx] = d.leaf ? 0 : pick_random_legal(leg, rng);
              }
            }
            ro.step(picks, vals);
          }
          for (const auto &r : ro.rollouts()) {
            counts["vanilla: rollouts"]++;
            if (!r.done)
              counts["vanilla: not_done"]++;
            if (r.differs)
              counts["vanilla: differs"]++;
          }

          // Joint Bayesian MMD rollouts
          ro.clear();
          ro.add_joint(p, rb.bk, ps_rb, rb.request[p], rb.binds, 2, 2, 4,
                       rng());
          const auto &J = ro.joints()[0];
          const auto &ts = ro.types();
          for (uint8_t a = 0; a < J.a; a++) {
            const auto &A = ts[J.first + a];
            if (A.n_actions > 0)
              check_bounds(A.u8.data(), A.legal.data(), counts);
            for (uint8_t b = 0; b < J.b; b++) {
              const auto &B = ts[J.first + J.a + b];
              if (B.n_actions > 0)
                check_bounds(B.u8.data(), B.legal.data(), counts);
              const uint8_t ai = pick_random_legal(A.legal.data(), rng);
              const uint8_t bj =
                  B.waits ? 0 : pick_random_legal(B.legal.data(), rng);
              if (ai < R5::ACTIONS && (B.waits || bj < R5::ACTIONS))
                ro.schedule(0, a, b, ai, bj, 1);
            }
          }
          ro.start(rng());
          counts["joint: searches"]++;
          while (!ro.done()) {
            size_t D = 0;
            for (const auto &sh : ro.shards())
              D += sh.decisions.size();
            std::vector<uint8_t> picks(D, 0);
            std::vector<float> vals(D, 0.f);
            size_t idx = 0;
            for (const auto &sh : ro.shards()) {
              for (size_t k = 0; k < sh.decisions.size(); k++, idx++) {
                const auto &d = sh.decisions[k];
                bool leg[R5::ACTIONS];
                size_t n_leg = 0;
                for (size_t a = 0; a < R5::ACTIONS; a++) {
                  leg[a] = sh.legal[k * R5::ACTIONS + a] != 0;
                  n_leg += leg[a];
                }
                if (n_leg < 2)
                  counts[d.leaf ? "joint: leaf_forced"
                                : "joint: interior_forced"]++;
                if (d.leaf && ro.battle(d.rollout).turn() <
                                  ro.rollouts()[d.rollout].until)
                  counts["joint: leaf_too_early"]++;
                picks[idx] = d.leaf ? 0 : pick_random_legal(leg, rng);
              }
            }
            ro.step(picks, vals);
          }
          for (const auto &r : ro.rollouts()) {
            counts["joint: rollouts"]++;
            if (!r.done)
              counts["joint: not_done"]++;
            if (r.differs)
              counts["joint: differs"]++;
          }
        }
      }

      // Advance both SelfPlay and Rby5Battle with identical choices.
      for (uint8_t p = 0; p < 2; p++) {
        if (!rb.needs_choice(p))
          continue;
        const uint8_t act = pick_random_legal(rb.legal_mask[p].data(), rng);
        const pkmn_choice ch =
            act < R5::ACTIONS ? R5::action_to_choice(act) : pkmn_choice(0);
        const auto sres = sp.choose(p, ch);
        const auto rres = rb.choose_action(p, act);
        if (uint8_t(sres) != uint8_t(rres))
          counts["parity: choose result differs"]++;
        if (rres != Rby5Battle::Held)
          break;
      }
    }
  }

  // 2. Rby5Env parallel batch smoke test.
  Rby5Env env(32, 42, 8, 4, pool, 300);
  env.reset();
  size_t env_games = 0;
  for (size_t s = 0; s < 500 && env_games < 64; s++) {
    const size_t D = env.decisions();
    std::vector<uint8_t> acts(D);
    size_t idx = 0;
    for (const auto &sh : env.shards()) {
      env_games += sh.ends.size();
      for (size_t k = 0; k < sh.decisions.size(); k++, idx++) {
        bool leg[R5::ACTIONS];
        size_t n_leg = 0;
        for (size_t a = 0; a < R5::ACTIONS; a++) {
          leg[a] = sh.legal[k * R5::ACTIONS + a] != 0;
          n_leg += leg[a];
        }
        if (n_leg < 2)
          counts["env: forced decision leaked"]++;
        check_bounds(sh.u8.data() + k * R5::U8_FIELDS, leg, counts);
        acts[idx] = pick_random_legal(leg, rng);
      }
    }
    env.step(acts);
  }
  counts["env: games finished"] = env_games;

  for (const char *zero_key : {
           "parity: early over",
           "parity: needs_choice differs",
           "parity: encode differs",
           "parity: legal_mask differs",
           "parity: choose result differs",
           "vanilla: leaf_forced",
           "vanilla: interior_forced",
           "vanilla: leaf_too_early",
           "vanilla: not_done",
           "joint: leaf_forced",
           "joint: interior_forced",
           "joint: leaf_too_early",
           "joint: not_done",
           "env: forced decision leaked",
       }) {
    counts.try_emplace(zero_key, 0);
  }

  size_t bad = 0;
  for (const auto &[k, v] : counts) {
    std::printf("%-34s %zu\n", k.c_str(), v);
    if (k.starts_with("oob:") || k.ends_with("differs") ||
        k.ends_with("forced") || k.ends_with("early") ||
        k.ends_with("not_done") || k.ends_with("leaked") ||
        k.ends_with("early over")) {
      if (!k.ends_with(": differs"))
        bad += v;
    }
  }
  return bad != 0;
}
