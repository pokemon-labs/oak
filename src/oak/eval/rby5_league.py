"""Tiered, GPU-pooled evolutionary search league for rby5 (MMD + RD).

Supplants `search_rd_vs_mmd.py` with a single-process, compiled-GPU multi-pod
match engine that:
  1. Pools all active pods and heterogeneous search configs (`mmd_team`,
     `mmd_pair`, `rd_mat`, `rd_samp`, `mmd_vanilla`, `plain` — with arbitrary
     `depth`, `rounds`, `budget`, `types`) into one compiled `Rby5Evaluator`.
  2. Runs exact side-swapped `(env_ab, env_ba)` matched pairs with continuous
     slot refill (`shards = pod_battles`, zero length bias, zero dead-game
     rollouts) and splits the team file into disjoint sampler-pool vs game
     teams by default.
  3. Organizes configs into iso-compute nominal inference tiers
     (`--tiers 2000,4000,8000`, plus tier 0 `plain` anchor) so evolution never
     collapses to max budget, while adjacent-tier neighbor bridges measure the
     Elo-vs-compute scaling curve in one global Bradley-Terry table.
  4. Fast-tracks newcomers against their tier leader and retires weak configs
     early via an anytime-valid paired mixture-SPRT + bootstrap `P(tier_top)`,
     immediately replacing retired slots with mutated perturbations locked to
     the same budget tier.

Example (4090 / 3090):
    python -m oak.eval.rby5_league CKPT runs/league1 --teams src/oak/arena/oak1500.txt \
        --tiers 2000,4000,8000 --pop_per_tier 6,5,4 --pods 12 --pod_battles 4 \
        --hours 3.0

    python -m oak.eval.rby5_league --standings runs/league1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import torch

from oak import env as oak_env
from oak.nn import rby5 as rby5net
from oak.search.rby5_gpu import (
    Rby5Evaluator,
    SearchBatchState,
    SearchSpec,
    apply_pooled_gpu_results,
    budget_for_tier,
    run_pooled_gpu_eval,
)

# ---------------------------------------------------------------------------
# Team pool splitting (disjoint belief-sampler pool vs game teams)
# ---------------------------------------------------------------------------


def prepare_teams(
    team_files: list[str],
    out_dir: str,
    *,
    pool_files: list[str] | None = None,
    split: bool = True,
    top_teams: int = 150,
) -> tuple[list[str], list[str]]:
    """Returns `(pool_team_files, game_team_files)`.

    When `top_teams > 0`, takes only the first `top_teams` teams (e.g. top 150
    of `oak1500.txt`). When `pool_files` is omitted and `split=True`, splits
    even/odd interleaved (`[::2]` pool, `[1::2]` games) so both halves have
    matching team quality with zero overlap.
    """
    if pool_files:
        return list(pool_files), list(team_files)

    pool_path = os.path.join(out_dir, "pool_teams.txt")
    game_path = os.path.join(out_dir, "game_teams.txt")
    if split and os.path.exists(pool_path) and os.path.exists(game_path):
        return [pool_path], [game_path]
    if not split and top_teams <= 0:
        return list(team_files), list(team_files)

    blocks: list[str] = []
    for tf in team_files:
        text = open(tf).read()
        blocks.extend("=== " + b for b in text.split("=== ")[1:])
    if top_teams > 0:
        blocks = blocks[:top_teams]
    if not split or len(blocks) < 2:
        with open(game_path, "w") as f:
            f.write("".join(blocks))
        return [game_path], [game_path]
    with open(pool_path, "w") as f:
        f.write("".join(blocks[::2]))
    with open(game_path, "w") as f:
        f.write("".join(blocks[1::2]))
    return [pool_path], [game_path]


# ---------------------------------------------------------------------------
# Ratings: Bradley-Terry Elo, bootstrap CIs, and paired mixture-SPRT
# ---------------------------------------------------------------------------


def bt_elo(names: list[str], games: list[dict], iters: int = 200) -> np.ndarray:
    """Bradley-Terry Elo (MM algorithm; ties half a win), anchored at `names[0]=0`."""
    idx = {n: i for i, n in enumerate(names)}
    k = len(names)
    w = np.zeros((k, k), dtype=np.float64)
    for g in games:
        a, b = idx.get(g["a"]), idx.get(g["b"])
        if a is None or b is None:
            continue
        s = (g["res"] + 1.0) * 0.5
        w[a, b] += s
        w[b, a] += 1.0 - s
    n = w + w.T
    p = np.ones(k, dtype=np.float64)
    for _ in range(iters):
        wins = w.sum(1) + 0.5
        denom = (n / (p[:, None] + p[None, :])).sum(1) + 1.0 / (p + 1.0)
        p = wins / np.maximum(denom, 1e-30)
        p /= max(p[0], 1e-30)
    return 400.0 * np.log10(np.maximum(p, 1e-30))


def paired_scores(games: list[dict]) -> list[tuple[str, str, float]]:
    """Groups side-swapped `(flip=0, flip=1)` games into `(a, b, y)` pairs.

    `y ∈ {0.0, 0.25, 0.5, 0.75, 1.0}` is `a`'s mean score across the two
    swapped games on the same `(seed, slot, game)`.
    """
    by_pair: dict[tuple, dict[int, dict]] = {}
    for g in games:
        key = (g["seed"], g["slot"], g["game"], g["a"], g["b"])
        by_pair.setdefault(key, {})[int(g["flip"])] = g
    out: list[tuple[str, str, float]] = []
    for sides in by_pair.values():
        if 0 in sides and 1 in sides:
            s0 = (sides[0]["res"] + 1.0) * 0.5
            s1 = (sides[1]["res"] + 1.0) * 0.5
            out.append((sides[0]["a"], sides[0]["b"], 0.5 * (s0 + s1)))
    return out


def mixture_sprt_llr(
    config_name: str,
    leader_elo: float,
    elo_map: dict[str, float],
    pairs: list[tuple[str, str, float]],
    *,
    deltas: tuple[float, ...] = (50.0, 120.0, 250.0),
    var_floor: float = 0.10,
    var_prior: float = 0.14,
    var_prior_n: float = 4.0,
) -> tuple[float, int]:
    """Anytime-valid paired mixture-SPRT LLR for `H1: Elo >= leader` vs
    `H0: Elo = leader - delta` (uniform mixture over `deltas`).

    Returns `(llr, n_pairs)` where negative `llr` means evidence that
    `config_name` is weaker than `leader_elo`. Retire when
    `llr <= log(cut / (1 - cut))` (e.g. `-2.944` for `cut = 0.05`).
    """
    ys: list[float] = []
    opp_elos: list[float] = []
    for a, b, y in pairs:
        if a == config_name:
            ys.append(y)
            opp_elos.append(elo_map.get(b, 0.0))
        elif b == config_name:
            ys.append(1.0 - y)
            opp_elos.append(elo_map.get(a, 0.0))
    n = len(ys)
    if n == 0:
        return 0.0, 0

    y_arr = np.asarray(ys, dtype=np.float64)
    opp_arr = np.asarray(opp_elos, dtype=np.float64)
    c_elo = elo_map.get(config_name, leader_elo)
    mu_hat = 1.0 / (1.0 + 10.0 ** ((opp_arr - c_elo) / 400.0))
    emp_ss = float(np.sum((y_arr - mu_hat) ** 2))
    var = max(var_floor, (emp_ss + var_prior_n * var_prior) / (n + var_prior_n))

    mu1 = 1.0 / (1.0 + 10.0 ** ((opp_arr - leader_elo) / 400.0))
    log_bfs = []
    for d in deltas:
        mu0 = 1.0 / (1.0 + 10.0 ** ((opp_arr - (leader_elo - d)) / 400.0))
        # Positive when data favors H0 (weaker than leader) over H1 (at leader)
        bf_d = float(np.sum(((y_arr - mu1) ** 2 - (y_arr - mu0) ** 2) / (2.0 * var)))
        log_bfs.append(bf_d)
    m = max(log_bfs)
    log_mix_bf = m + math.log(sum(math.exp(v - m) for v in log_bfs) / len(log_bfs))
    return -log_mix_bf, n


def rate_tiered(
    names: list[str],
    tiers_by_name: dict[str, int],
    active: set[str],
    games: list[dict],
    *,
    boot: int = 200,
    seed: int = 0,
    min_games: int = 32,
) -> dict:
    """Computes global Bradley-Terry Elo, 95% CIs, per-tier leaders,
    per-tier `P(>= tier_leader)`, and paired mixture-SPRT LLRs."""
    elo = bt_elo(names, games)
    elo_map = {n: float(elo[i]) for i, n in enumerate(names)}
    counts = {n: 0 for n in names}
    for g in games:
        if g["a"] in counts:
            counts[g["a"]] += 1
        if g["b"] in counts:
            counts[g["b"]] += 1

    rng = np.random.default_rng(seed)
    n_g = len(games)
    if n_g > 0 and boot > 0:
        samples = np.array(
            [
                bt_elo(names, [games[i] for i in rng.integers(n_g, size=n_g)], iters=80)
                for _ in range(boot)
            ]
        )
        lo, hi = np.percentile(samples, [2.5, 97.5], axis=0)
    else:
        samples = elo[None, :]
        lo, hi = elo.copy(), elo.copy()

    # Determine leader per tier (top active with >= min_games, else top active)
    tier_leaders: dict[int, int] = {}
    p_tier_top = np.ones(len(names), dtype=np.float64)
    by_tier: dict[int, list[int]] = {}
    for i, n in enumerate(names):
        by_tier.setdefault(tiers_by_name[n], []).append(i)

    for t, idxs in by_tier.items():
        act = [i for i in idxs if names[i] in active]
        if not act:
            act = idxs
        qual = [i for i in act if counts[names[i]] >= min_games] or act
        leader = max(qual, key=lambda i: elo[i])
        tier_leaders[t] = leader
        for i in idxs:
            p_tier_top[i] = float((samples[:, i] >= samples[:, leader] - 1e-9).mean())

    pairs = paired_scores(games)
    sprt_llr: dict[str, float] = {}
    sprt_pairs: dict[str, int] = {}
    for i, n in enumerate(names):
        t = tiers_by_name[n]
        lead_i = tier_leaders[t]
        if i == lead_i:
            sprt_llr[n] = 0.0
            sprt_pairs[n] = sum(1 for a, b, _ in pairs if a == n or b == n)
        else:
            llr, npairs = mixture_sprt_llr(n, float(elo[lead_i]), elo_map, pairs)
            sprt_llr[n] = llr
            sprt_pairs[n] = npairs

    return dict(
        names=names,
        elo=elo,
        elo_map=elo_map,
        lo=lo,
        hi=hi,
        samples=samples,
        counts=counts,
        tier_leaders=tier_leaders,
        p_tier_top=p_tier_top,
        sprt_llr=sprt_llr,
        sprt_pairs=sprt_pairs,
        pairs=pairs,
    )


# ---------------------------------------------------------------------------
# Seeding & Perturbation (tier-locked mutations)
# ---------------------------------------------------------------------------

DEPTH_GRID = (1, 2, 3, 4, 6, 8, 10)
ROUNDS_GRID = (1, 2, 4, 8, 12, 16)
TYPES_GRID = (1, 2, 3, 4)
RD_ITERS_GRID = (50, 100, 200, 500, 1000)


def _round_sig(x: float, sig: int = 2) -> float:
    if x == 0.0:
        return 0.0
    mag = math.floor(math.log10(abs(x)))
    return round(x, max(0, sig - 1 - mag))


def _clamp_rounds_and_budget(spec: SearchSpec) -> SearchSpec:
    """Locks `budget` to `spec.tier` and ensures `per_round >= 4`."""
    if spec.method == "plain":
        return spec
    if spec.method == "mmd_vanilla":
        b = budget_for_tier(spec.tier, spec.depth, 1, 1, 1)
        return replace(spec, budget=max(b, 16), rounds=1)
    r = max(1, spec.rounds)
    b = budget_for_tier(spec.tier, spec.depth, spec.types_a, spec.types_b, r)
    # Keep at least 4 rollouts/round so multinomial sampling isn't degenerate
    while r > 1 and b // r < 4:
        r = max(1, r // 2)
    b = budget_for_tier(spec.tier, spec.depth, spec.types_a, spec.types_b, r)
    return replace(spec, budget=b, rounds=r)


def seed_tier_specs(tier: int, methods: list[str], pop: int) -> list[SearchSpec]:
    """Creates a diverse initial population for `tier` across `methods`."""
    templates: list[SearchSpec] = []
    if "mmd_team" in methods:
        templates.append(
            _clamp_rounds_and_budget(
                SearchSpec(
                    method="mmd_team",
                    tier=tier,
                    depth=4,
                    rounds=4,
                    types_a=3,
                    types_b=3,
                )
            )
        )
    if "rd_mat" in methods:
        templates.append(
            _clamp_rounds_and_budget(
                SearchSpec(
                    method="rd_mat",
                    tier=tier,
                    depth=4,
                    rounds=4,
                    types_a=3,
                    types_b=3,
                    rd_iters=500,
                    lr=1.0,
                )
            )
        )
    if "mmd_pair" in methods:
        templates.append(
            _clamp_rounds_and_budget(
                SearchSpec(
                    method="mmd_pair",
                    tier=tier,
                    depth=4,
                    rounds=4,
                    types_a=3,
                    types_b=3,
                )
            )
        )
    if "rd_samp" in methods:
        templates.append(
            _clamp_rounds_and_budget(
                SearchSpec(
                    method="rd_samp",
                    tier=tier,
                    depth=4,
                    rounds=12 if tier <= 2000 else 16,
                    types_a=3,
                    types_b=3,
                    lr=0.5,
                    ix_gamma=0.05,
                )
            )
        )
    if "mmd_vanilla" in methods:
        templates.append(
            _clamp_rounds_and_budget(
                SearchSpec(method="mmd_vanilla", tier=tier, depth=4, rounds=1, reps=2)
            )
        )

    # Extra depth / prior variants if pop > len(templates)
    extras = [
        SearchSpec(
            method="mmd_team", tier=tier, depth=2, rounds=4, types_a=3, types_b=3
        ),
        SearchSpec(
            method="rd_mat",
            tier=tier,
            depth=2,
            rounds=4,
            types_a=3,
            types_b=3,
            rd_iters=200,
            lr=1.0,
        ),
        SearchSpec(
            method="mmd_team", tier=tier, depth=8, rounds=4, types_a=3, types_b=3
        ),
        SearchSpec(
            method="rd_mat",
            tier=tier,
            depth=8,
            rounds=4,
            types_a=3,
            types_b=3,
            rd_iters=500,
            lr=1.0,
        ),
        SearchSpec(
            method="mmd_team",
            tier=tier,
            depth=4,
            rounds=4,
            types_a=2,
            types_b=2,
            beta=0.05,
        ),
    ]
    for ex in extras:
        if ex.method in methods:
            templates.append(_clamp_rounds_and_budget(ex))

    out: list[SearchSpec] = []
    seen: set[str] = set()
    for s in templates:
        nm = s.short_name()
        if nm not in seen:
            seen.add(nm)
            out.append(s)
        if len(out) >= pop:
            break
    return out


def _step_grid(val, grid: tuple, rng: np.random.Generator):
    if val in grid:
        i = grid.index(val)
    else:
        i = min(range(len(grid)), key=lambda k: abs(grid[k] - val))
    delta = int(rng.choice([-1, 1]))
    ni = max(0, min(len(grid) - 1, i + delta))
    if ni == i:
        ni = max(0, min(len(grid) - 1, i - delta))
    return grid[ni]


def mutate_spec(
    parent: SearchSpec,
    methods: list[str],
    seen: set[str],
    rng: np.random.Generator,
    max_tries: int = 40,
) -> SearchSpec | None:
    """Perturbs 1-2 parameters of `parent` while staying in `parent.tier`."""
    for _ in range(max_tries):
        s = parent
        n_mut = 1 if rng.random() < 0.65 else 2
        if s.method in ("mmd_team", "mmd_pair"):
            knobs = [
                "depth",
                "rounds",
                "types",
                "floor",
                "shrink",
                "beta",
                "alpha",
                "foe_beta",
            ]
            if "mmd_team" in methods and "mmd_pair" in methods:
                knobs.append("mmd_mode")
        elif s.method == "rd_mat":
            knobs = [
                "depth",
                "rounds",
                "types",
                "floor",
                "shrink",
                "rd_iters",
                "lr",
                "lr_decay",
                "use_avg",
                "init_from_net",
            ]
        elif s.method == "rd_samp":
            knobs = [
                "depth",
                "rounds",
                "types",
                "floor",
                "lr",
                "lr_decay",
                "ix_gamma",
                "use_avg",
            ]
        elif s.method == "mmd_vanilla":
            knobs = ["depth", "beta", "alpha"]
        else:
            return None

        chosen = rng.choice(knobs, size=min(n_mut, len(knobs)), replace=False)
        for k in chosen:
            if k == "depth":
                s = replace(s, depth=_step_grid(s.depth, DEPTH_GRID, rng))
            elif k == "rounds":
                s = replace(s, rounds=_step_grid(s.rounds, ROUNDS_GRID, rng))
            elif k == "types":
                if rng.random() < 0.7:
                    t = _step_grid(s.types_a, TYPES_GRID, rng)
                    s = replace(s, types_a=t, types_b=t)
                elif rng.random() < 0.5:
                    s = replace(s, types_a=_step_grid(s.types_a, TYPES_GRID, rng))
                else:
                    s = replace(s, types_b=_step_grid(s.types_b, TYPES_GRID, rng))
            elif k == "floor":
                v = float(
                    np.clip(s.floor + rng.choice([-0.1, -0.05, 0.05, 0.1]), 0.05, 0.6)
                )
                s = replace(s, floor=round(v, 2))
            elif k == "shrink":
                v = float(np.clip(s.shrink * math.exp(rng.normal(0.0, 0.45)), 0.1, 8.0))
                s = replace(s, shrink=_round_sig(v, 2))
            elif k == "beta":
                v = float(np.clip(s.beta * math.exp(rng.normal(0.0, 0.45)), 0.002, 0.3))
                s = replace(s, beta=_round_sig(v, 2))
            elif k == "alpha":
                v = float(
                    np.clip(
                        max(s.alpha, 1e-4) * math.exp(rng.normal(0.0, 0.5)),
                        0.0002,
                        0.05,
                    )
                )
                s = replace(s, alpha=_round_sig(v, 2))
            elif k == "foe_beta":
                if s.foe_beta < 0:
                    v = float(
                        np.clip(s.beta * math.exp(rng.normal(0.0, 0.45)), 0.002, 0.3)
                    )
                    s = replace(s, foe_beta=_round_sig(v, 2))
                elif rng.random() < 0.3:
                    s = replace(s, foe_beta=-1.0)
                else:
                    v = float(
                        np.clip(
                            s.foe_beta * math.exp(rng.normal(0.0, 0.45)), 0.002, 0.3
                        )
                    )
                    s = replace(s, foe_beta=_round_sig(v, 2))
            elif k == "mmd_mode":
                s = replace(
                    s, method="mmd_pair" if s.method == "mmd_team" else "mmd_team"
                )
            elif k == "rd_iters":
                s = replace(s, rd_iters=_step_grid(s.rd_iters, RD_ITERS_GRID, rng))
            elif k == "lr":
                v = float(np.clip(s.lr * math.exp(rng.normal(0.0, 0.45)), 0.05, 6.0))
                s = replace(s, lr=_round_sig(v, 2))
            elif k == "lr_decay":
                v = float(rng.choice([1.0, 0.995, 0.99, 0.98, 0.95]))
                s = replace(s, lr_decay=v)
            elif k == "ix_gamma":
                v = float(
                    np.clip(s.ix_gamma * math.exp(rng.normal(0.0, 0.5)), 0.005, 0.3)
                )
                s = replace(s, ix_gamma=_round_sig(v, 2))
            elif k == "use_avg":
                s = replace(s, use_avg=not s.use_avg)
            elif k == "init_from_net":
                s = replace(s, init_from_net=not s.init_from_net)

        s = _clamp_rounds_and_budget(s)
        if s.short_name() not in seen:
            return s
    return None


# ---------------------------------------------------------------------------
# GPU-pooled Paired Match Pod
# ---------------------------------------------------------------------------


class _EnvRunner:
    """Drives one `Rby5SelfPlay` (either `flip=0` A=P1 or `flip=1` B=P1)
    for `games_per_slot` games per battle slot, skipping search on dead slots."""

    def __init__(
        self,
        env,
        roll_a,
        roll_b,
        name_a: str,
        name_b: str,
        spec_a: SearchSpec,
        spec_b: SearchSpec,
        *,
        flip: int,
        seed: int,
        games_per_slot: int,
        pod_id: int,
    ):
        self.env = env
        self.roll_a = roll_a
        self.roll_b = roll_b
        self.name_a = name_a
        self.name_b = name_b
        self.spec_a = spec_a
        self.spec_b = spec_b
        self.flip = int(flip)
        self.seed = int(seed)
        self.K = int(games_per_slot)
        self.pod_id = int(pod_id)

        self.obs = env.reset()
        self.done_slots: dict[tuple[int, int], int] = {}
        self.n_slots = (
            env.size if hasattr(env, "size") else int(self.obs["battle"].max()) + 1
        )
        self.total_needed = self.n_slots * self.K
        self.finished_games: list[dict] = []

        self.infs_a = 0
        self.infs_b = 0
        self.roots_a = 0
        self.roots_b = 0
        self.t_sample = 0.0
        self.t_rollout_cpp = 0.0
        self.t_solve = 0.0
        self.t_env = 0.0

        self.st_a: SearchBatchState | None = None
        self.st_b: SearchBatchState | None = None
        self.st_dead: SearchBatchState | None = None
        self._rows_a: np.ndarray = np.zeros(0, dtype=np.int64)
        self._rows_b: np.ndarray = np.zeros(0, dtype=np.int64)
        self._rows_dead: np.ndarray = np.zeros(0, dtype=np.int64)
        self._step_i = 0
        self.done = False
        self._prepare_turn()

    def _collect_ends(self, obs: dict[str, np.ndarray]) -> None:
        for bt, gm, res in zip(obs["end_battle"], obs["end_game"], obs["end_result"]):
            bt_i, gm_i, res_i = int(bt), int(gm), int(res)
            if gm_i < self.K and (bt_i, gm_i) not in self.done_slots:
                a_res = res_i if self.flip == 0 else -res_i
                self.done_slots[(bt_i, gm_i)] = a_res
                self.finished_games.append(
                    {
                        "seed": self.seed,
                        "slot": bt_i,
                        "game": gm_i,
                        "flip": self.flip,
                        "pod": self.pod_id,
                        "a": self.name_a,
                        "b": self.name_b,
                        "res": a_res,
                        "t": time.time(),
                    }
                )
        if len(self.done_slots) >= self.total_needed:
            self.done = True

    def _prepare_turn(self) -> None:
        self._collect_ends(self.obs)
        if self.done:
            self.st_a = self.st_b = self.st_dead = None
            return
        obs = self.obs
        live = obs["game"] < self.K
        is_a = (obs["player"] == 0) if self.flip == 0 else (obs["player"] == 1)
        self._rows_a = np.flatnonzero(live & is_a)
        self._rows_b = np.flatnonzero(live & ~is_a)
        self._rows_dead = np.flatnonzero(~live)

        s_base = self.seed * 1_000_003 + self.flip * 500_009 + self._step_i * 17
        self.st_a = SearchBatchState(self.spec_a, self.roll_a, seed=s_base + 1)
        self.st_a.start_rby5_selfplay(self.env, obs, self._rows_a, seed=s_base + 1)
        self.st_b = SearchBatchState(self.spec_b, self.roll_b, seed=s_base + 2)
        self.st_b.start_rby5_selfplay(self.env, obs, self._rows_b, seed=s_base + 2)
        if len(self._rows_dead):
            self.st_dead = SearchBatchState(
                SearchSpec(method="plain", tier=0), None, seed=s_base + 3
            )
            self.st_dead.start_rby5_selfplay(
                self.env, obs, self._rows_dead, seed=s_base + 3
            )
        else:
            self.st_dead = None

    def active_states(self) -> list[SearchBatchState]:
        if self.done:
            return []
        out = []
        for st in (self.st_a, self.st_b, self.st_dead):
            if st is not None and st.phase not in ("IDLE", "DONE"):
                out.append(st)
        return out

    def try_advance(self) -> list[dict]:
        """Steps `env` if all searches for the current turn finished; returns newly finished games."""
        if self.done:
            return []
        for st in (self.st_a, self.st_b, self.st_dead):
            if st is not None and st.phase != "DONE":
                return []

        n = len(self.obs["player"])
        picks = np.zeros(n, dtype=np.uint8)
        if len(self._rows_a):
            picks[self._rows_a] = self.st_a.picks
            self.infs_a += self.st_a.infs_policy + self.st_a.infs_value
            self.roots_a += len(self._rows_a)
            self.t_sample += self.st_a.t_sample
            self.t_rollout_cpp += self.st_a.t_rollout_cpp
            self.t_solve += self.st_a.t_solve
        if len(self._rows_b):
            picks[self._rows_b] = self.st_b.picks
            self.infs_b += self.st_b.infs_policy + self.st_b.infs_value
            self.roots_b += len(self._rows_b)
            self.t_sample += self.st_b.t_sample
            self.t_rollout_cpp += self.st_b.t_rollout_cpp
            self.t_solve += self.st_b.t_solve
        if len(self._rows_dead) and self.st_dead is not None:
            picks[self._rows_dead] = self.st_dead.picks

        t0 = time.perf_counter()
        self.obs = self.env.step(picks)
        self.t_env += time.perf_counter() - t0
        self._step_i += 1
        prev_n = len(self.finished_games)
        self._prepare_turn()
        return self.finished_games[prev_n:]


class MatchPod:
    """Long-lived paired-match pod owning reusable `Rby5Rollouts` engines."""

    def __init__(
        self,
        pod_id: int,
        pool_teams: list[str],
        game_teams: list[str],
        pod_battles: int,
        games_per_slot: int,
        max_turns: int,
        rollout_threads: int,
    ):
        self.pod_id = pod_id
        self.game_teams = list(game_teams)
        self.pod_battles = int(pod_battles)
        self.games_per_slot = int(games_per_slot)
        self.max_turns = int(max_turns)
        self.rollout_threads = int(rollout_threads)
        # 4 reusable C++ rollout engines (ab_a, ab_b, ba_a, ba_b)
        self.rolls = [
            oak_env.Rby5Rollouts(
                list(pool_teams),
                shards=max(16, pod_battles * 4),
                threads=rollout_threads,
            )
            for _ in range(4)
        ]
        self.name_a: str = ""
        self.name_b: str = ""
        self.ab: _EnvRunner | None = None
        self.ba: _EnvRunner | None = None

    def assign(
        self,
        name_a: str,
        name_b: str,
        spec_a: SearchSpec,
        spec_b: SearchSpec,
        seed: int,
    ) -> None:
        self.name_a = name_a
        self.name_b = name_b
        # shards == pod_battles => slot b's game k gets identical (teams, rng) in ab and ba
        env_ab = oak_env.Rby5SelfPlay(
            self.pod_battles,
            seed=seed,
            teams=self.game_teams,
            max_turns=self.max_turns,
            shards=self.pod_battles,
            threads=min(self.rollout_threads, self.pod_battles),
        )
        env_ba = oak_env.Rby5SelfPlay(
            self.pod_battles,
            seed=seed,
            teams=self.game_teams,
            max_turns=self.max_turns,
            shards=self.pod_battles,
            threads=min(self.rollout_threads, self.pod_battles),
        )
        self.ab = _EnvRunner(
            env_ab,
            self.rolls[0],
            self.rolls[1],
            name_a,
            name_b,
            spec_a,
            spec_b,
            flip=0,
            seed=seed,
            games_per_slot=self.games_per_slot,
            pod_id=self.pod_id,
        )
        self.ba = _EnvRunner(
            env_ba,
            self.rolls[2],
            self.rolls[3],
            name_a,
            name_b,
            spec_a,
            spec_b,
            flip=1,
            seed=seed,
            games_per_slot=self.games_per_slot,
            pod_id=self.pod_id,
        )

    @property
    def done(self) -> bool:
        return self.ab is None or (self.ab.done and self.ba.done)

    def active_states(self) -> list[SearchBatchState]:
        if self.ab is None:
            return []
        return self.ab.active_states() + self.ba.active_states()

    def advance(self) -> list[dict]:
        if self.ab is None:
            return []
        return self.ab.try_advance() + self.ba.try_advance()

    def harvest_stats(self) -> dict:
        if self.ab is None:
            return {}
        return {
            "a": self.name_a,
            "b": self.name_b,
            "infs_a": self.ab.infs_a + self.ba.infs_a,
            "infs_b": self.ab.infs_b + self.ba.infs_b,
            "roots_a": self.ab.roots_a + self.ba.roots_a,
            "roots_b": self.ab.roots_b + self.ba.roots_b,
            "t_sample": self.ab.t_sample + self.ba.t_sample,
            "t_rollout_cpp": self.ab.t_rollout_cpp + self.ba.t_rollout_cpp,
            "t_solve": self.ab.t_solve + self.ba.t_solve,
            "t_env": self.ab.t_env + self.ba.t_env,
        }


# ---------------------------------------------------------------------------
# League state, scheduling, persistence & standings formatting
# ---------------------------------------------------------------------------


class TieredLeague:
    """Manages configs, ratings, SPRT retirement, mutations, and scheduling."""

    def __init__(
        self,
        out_dir: str,
        tiers: list[int],
        pop_per_tier: list[int],
        methods: list[str],
        *,
        cross_tier_frac: float = 0.25,
        tier_balance: str = "compute",
        min_games: int = 32,
        sprt_min_pairs: int = 6,
        fast_track_pairs: int = 10,
        cut: float = 0.05,
        no_mutate: bool = False,
        no_evolve: bool = False,
        seed: int = 1,
    ):
        self.dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.tiers = sorted(set(int(t) for t in tiers if t > 0))
        self.pop_per_tier = {t: p for t, p in zip(self.tiers, pop_per_tier)}
        self.methods = list(methods)
        self.cross_tier_frac = float(cross_tier_frac)
        self.tier_balance = tier_balance
        self.min_games = int(min_games)
        self.sprt_min_pairs = int(sprt_min_pairs)
        self.fast_track_pairs = int(fast_track_pairs)
        self.cut = float(cut)
        self.no_mutate = bool(no_mutate)
        self.no_evolve = bool(no_evolve)
        self.sprt_thresh = math.log(self.cut / (1.0 - self.cut))
        self.rng = np.random.default_rng(seed)

        self.configs_path = os.path.join(out_dir, "configs.json")
        self.games_path = os.path.join(out_dir, "games.jsonl")
        self.standings_path = os.path.join(out_dir, "standings.txt")
        self.log_path = os.path.join(out_dir, "league.log")

        self.configs: dict[str, dict] = (
            {}
        )  # name -> {spec, active, parent, retired_reason}
        self.games: list[dict] = []
        self.cost_infs: dict[str, int] = {}
        self.cost_roots: dict[str, int] = {}
        self.tier_infs: dict[int, int] = {0: 0, **{t: 0 for t in self.tiers}}
        self.next_seed = 1000
        self.last_rating: dict | None = None

        self._load_or_init()

    def log(self, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')}  {msg}"
        print(line, flush=True)
        with open(self.log_path, "a") as f:
            f.write(line + "\n")

    def _save_configs(self) -> None:
        data = [
            {
                "name": n,
                "spec": rec["spec"].to_dict(),
                "active": rec["active"],
                "parent": rec.get("parent", ""),
                "retired_reason": rec.get("retired_reason", ""),
                "infs": self.cost_infs.get(n, 0),
                "roots": self.cost_roots.get(n, 0),
            }
            for n, rec in self.configs.items()
        ]
        tmp = self.configs_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, self.configs_path)

    def _load_or_init(self) -> None:
        if os.path.exists(self.configs_path):
            raw = json.load(open(self.configs_path))
            for item in raw:
                spec = SearchSpec.from_dict(item["spec"])
                self.configs[item["name"]] = {
                    "spec": spec,
                    "active": bool(item["active"]),
                    "parent": item.get("parent", ""),
                    "retired_reason": item.get("retired_reason", ""),
                }
                self.cost_infs[item["name"]] = int(item.get("infs", 0))
                self.cost_roots[item["name"]] = int(item.get("roots", 0))
                self.tier_infs[spec.tier] = (
                    self.tier_infs.get(spec.tier, 0) + self.cost_infs[item["name"]]
                )
        else:
            plain = SearchSpec(method="plain", tier=0)
            self.configs["plain"] = {
                "spec": plain,
                "active": True,
                "parent": "anchor",
                "retired_reason": "",
            }
            for t in self.tiers:
                for sp in seed_tier_specs(t, self.methods, self.pop_per_tier[t]):
                    self.configs[sp.short_name()] = {
                        "spec": sp,
                        "active": True,
                        "parent": "seed",
                        "retired_reason": "",
                    }
            self._save_configs()

        if os.path.exists(self.games_path):
            seen_keys = set()
            for line in open(self.games_path):
                try:
                    g = json.loads(line)
                except json.JSONDecodeError:
                    continue
                k = (g["seed"], g["slot"], g["game"], g["flip"], g["a"], g["b"])
                if k not in seen_keys:
                    seen_keys.add(k)
                    self.games.append(g)
            if self.games:
                self.next_seed = max(int(g["seed"]) for g in self.games) + 1

    def record_games(self, new_games: list[dict]) -> None:
        if not new_games:
            return
        self.games.extend(new_games)
        with open(self.games_path, "a") as f:
            for g in new_games:
                f.write(json.dumps(g) + "\n")

    def record_costs(self, stats: dict) -> None:
        if not stats:
            return
        for side in ("a", "b"):
            name = stats[side]
            infs = int(stats[f"infs_{side}"])
            roots = int(stats[f"roots_{side}"])
            self.cost_infs[name] = self.cost_infs.get(name, 0) + infs
            self.cost_roots[name] = self.cost_roots.get(name, 0) + roots
            if name in self.configs:
                t = self.configs[name]["spec"].tier
                self.tier_infs[t] = self.tier_infs.get(t, 0) + infs

    def active_in_tier(self, tier: int) -> list[str]:
        return [
            n
            for n, rec in self.configs.items()
            if rec["active"] and rec["spec"].tier == tier
        ]

    def update_ratings_and_evolve(self) -> dict | None:
        names = list(self.configs.keys())
        if "plain" in names and names[0] != "plain":
            names.remove("plain")
            names.insert(0, "plain")
        tiers_by_name = {n: self.configs[n]["spec"].tier for n in names}
        active = {n for n, rec in self.configs.items() if rec["active"]}
        r = rate_tiered(
            names,
            tiers_by_name,
            active,
            self.games,
            boot=200,
            seed=len(self.games),
            min_games=self.min_games,
        )
        self.last_rating = r

        changed = False
        if not self.no_evolve:
            # 1. Retire weak configs strictly within their tier (SPRT fast-cut + bootstrap)
            for t in self.tiers:
                act = self.active_in_tier(t)
                if len(act) <= 2:
                    continue
                lead_i = r["tier_leaders"][t]
                leader = r["names"][lead_i]
                if r["counts"][leader] < self.min_games:
                    continue
                for n in list(act):
                    if n == leader or len(act) <= 2:
                        continue
                    i = r["names"].index(n)
                    llr = r["sprt_llr"][n]
                    npairs = r["sprt_pairs"][n]
                    ptop = float(r["p_tier_top"][i])
                    ng = r["counts"][n]
                    reason = ""
                    if npairs >= self.sprt_min_pairs and llr <= self.sprt_thresh:
                        reason = (
                            f"SPRT LLR={llr:.2f}<={self.sprt_thresh:.2f} "
                            f"({npairs} pairs, elo {r['elo'][i]:.0f} vs {r['elo'][lead_i]:.0f})"
                        )
                    elif ng >= self.min_games and ptop < self.cut:
                        reason = (
                            f"P(tier_top)={ptop:.3f}<{self.cut} "
                            f"({ng} games, elo {r['elo'][i]:.0f} vs {r['elo'][lead_i]:.0f})"
                        )
                    if reason:
                        self.configs[n]["active"] = False
                        self.configs[n]["retired_reason"] = reason
                        act.remove(n)
                        changed = True
                        self.log(f"retired [t={t}] {n}: {reason}")

        # 2. Mutate to refill any tier below target pop_per_tier
        if not self.no_evolve and not self.no_mutate:
            seen = set(self.configs.keys())
            name_idx = {nm: idx for idx, nm in enumerate(r["names"])}
            for t in self.tiers:
                target = self.pop_per_tier[t]
                act = self.active_in_tier(t)
                parents = [n for n in act if n in name_idx]
                if not parents:
                    continue
                weights = np.array(
                    [float(r["p_tier_top"][name_idx[n]]) + 0.05 for n in parents],
                    dtype=np.float64,
                )
                weights /= weights.sum()
                while len(act) < target:
                    parent_name = str(self.rng.choice(parents, p=weights))
                    child = mutate_spec(
                        self.configs[parent_name]["spec"], self.methods, seen, self.rng
                    )
                    if child is None:
                        break
                    cname = child.short_name()
                    seen.add(cname)
                    self.configs[cname] = {
                        "spec": child,
                        "active": True,
                        "parent": parent_name,
                        "retired_reason": "",
                    }
                    act.append(cname)
                    changed = True
                    self.log(f"mutated [t={t}] {cname} <- {parent_name}")

        if changed:
            self._save_configs()
            # Refresh rating dict so newly added children are present in r["names"]
            names = list(self.configs.keys())
            if "plain" in names and names[0] != "plain":
                names.remove("plain")
                names.insert(0, "plain")
            tiers_by_name = {n: self.configs[n]["spec"].tier for n in names}
            active = {n for n, rec in self.configs.items() if rec["active"]}
            r = rate_tiered(
                names,
                tiers_by_name,
                active,
                self.games,
                boot=200,
                seed=len(self.games),
                min_games=self.min_games,
            )
            self.last_rating = r
        return r

    def pick_next_matchup(self, in_flight: list[tuple[str, str]]) -> tuple[str, str]:
        """Prioritizes newcomers (vs tier leader), strong within-tier contenders
        (Thompson/bootstrap Elo), and adjacent-tier neighbor bridges."""
        r = self.last_rating
        inflight_counts: dict[str, int] = {}
        pair_counts: dict[tuple[str, str], int] = {}
        for g in self.games:
            for x, y in ((g["a"], g["b"]), (g["b"], g["a"])):
                pair_counts[(x, y)] = pair_counts.get((x, y), 0) + 1
        for a, b in in_flight:
            inflight_counts[a] = inflight_counts.get(a, 0) + 1
            inflight_counts[b] = inflight_counts.get(b, 0) + 1
            for x, y in ((a, b), (b, a)):
                pair_counts[(x, y)] = pair_counts.get((x, y), 0) + 8

        # Cross-tier neighbor bridge?
        all_tiers = [0] + self.tiers
        if (
            r is not None
            and len(all_tiers) >= 2
            and self.rng.random() < self.cross_tier_frac
        ):
            bridges = [
                (all_tiers[i], all_tiers[i + 1]) for i in range(len(all_tiers) - 1)
            ]

            # Prefer bridge with fewest games (weighted lightly by cost)
            def bridge_score(b_pair):
                t0, t1 = b_pair
                a0 = self.active_in_tier(t0)
                a1 = self.active_in_tier(t1)
                if not a0 or not a1:
                    return 1e18
                n0 = r["names"][r["tier_leaders"][t0]]
                n1 = r["names"][r["tier_leaders"][t1]]
                g_cnt = pair_counts.get((n0, n1), 0)
                cost_w = (
                    (t0 + t1) / max(self.tiers[0], 1)
                    if self.tier_balance == "compute"
                    else 1.0
                )
                return g_cnt * cost_w + float(self.rng.random()) * 2.0

            t0, t1 = min(bridges, key=bridge_score)
            a0 = self.active_in_tier(t0)
            a1 = self.active_in_tier(t1)
            if a0 and a1:
                c0 = r["names"][r["tier_leaders"][t0]]
                c1 = r["names"][r["tier_leaders"][t1]]
                return c0, c1

        # Within-tier selection: choose tier according to tier_balance
        valid_tiers = [t for t in self.tiers if len(self.active_in_tier(t)) >= 2]
        if not valid_tiers:
            act = [n for n, rec in self.configs.items() if rec["active"]]
            return act[0], act[1]

        def tier_load(t: int) -> float:
            act = self.active_in_tier(t)
            g_cnt = sum(
                (r["counts"].get(n, 0) if r else 0) + inflight_counts.get(n, 0) * 8
                for n in act
            )
            if self.tier_balance == "compute":
                return (self.tier_infs.get(t, 0) + g_cnt * t * 40) / max(len(act), 1)
            if self.tier_balance == "sqrt":
                return (g_cnt * math.sqrt(t)) / max(len(act), 1)
            return g_cnt / max(len(act), 1)

        t = min(
            valid_tiers,
            key=lambda x: tier_load(x) * (0.95 + 0.1 * float(self.rng.random())),
        )
        act = self.active_in_tier(t)

        # 1. Fast-track under-sampled newcomers directly against tier leader
        leader = r["names"][r["tier_leaders"][t]] if r is not None else act[0]
        newcomers = [
            n
            for n in act
            if n != leader
            and (
                (r["sprt_pairs"].get(n, 0) if r else 0) + inflight_counts.get(n, 0) * 4
            )
            < self.fast_track_pairs
        ]
        if newcomers:
            a = min(
                newcomers,
                key=lambda n: (r["sprt_pairs"].get(n, 0) if r else 0)
                + inflight_counts.get(n, 0) * 4
                + float(self.rng.random()) * 0.5,
            )
            return a, leader

        # 2. Thompson-sample two strong / uncertain contenders in the tier
        if r is not None and len(r["samples"]) > 1:
            s_idx = int(self.rng.integers(len(r["samples"])))
            samp = r["samples"][s_idx]
            name_idx = {nm: idx for idx, nm in enumerate(r["names"])}
            ranked = sorted(
                act,
                key=lambda n: float(samp[name_idx[n]]) if n in name_idx else 0.0,
                reverse=True,
            )
            a = ranked[0]
            # Pick opponent from top contenders, preferring least-played pair
            cand = ranked[1 : min(len(ranked), 4)]
            b = min(
                cand,
                key=lambda n: pair_counts.get((a, n), 0)
                + float(self.rng.random()) * 2.0,
            )
            return a, b

        a, b = self.rng.choice(act, size=2, replace=False)
        return str(a), str(b)

    def format_standings(self, perf_line: str = "") -> str:
        r = self.last_rating
        head = f"{time.strftime('%H:%M:%S')}  {len(self.games)} games ({len(r['pairs']) if r else 0} pairs)"
        if r is None or not self.games:
            return head + ("\n  " + perf_line if perf_line else "")

        rec = {n: [0, 0, 0] for n in r["names"]}
        for g in self.games:
            j = {1: 0, 0: 1, -1: 2}[g["res"]]
            if g["a"] in rec:
                rec[g["a"]][j] += 1
            if g["b"] in rec:
                rec[g["b"]][2 - j] += 1

        lines = [head]
        if perf_line:
            lines.append("  " + perf_line)

        # Tier Scaling Summary
        lines.append("")
        lines.append("Tier scaling summary (anchor plain = 0 Elo):")
        lines.append(
            f"  {'tier':>6}  {'leader':<34}  {'elo':>6}  {'95% CI':>13}  {'dElo':>6}  {'infs/rt':>7}  {'W-T-L':>10}"
        )
        prev_elo = None
        for t in [0] + self.tiers:
            if t not in r["tier_leaders"]:
                continue
            li = r["tier_leaders"][t]
            ln = r["names"][li]
            e = r["elo"][li]
            de = f"{e - prev_elo:+6.0f}" if prev_elo is not None else f"{'-':>6}"
            prev_elo = e
            rt = self.cost_roots.get(ln, 0)
            inf_rt = f"{self.cost_infs.get(ln, 0) / rt:7.0f}" if rt > 0 else f"{'-':>7}"
            w, ti, l = rec[ln]
            t_lbl = "plain" if t == 0 else f"{t}"
            lines.append(
                f"  {t_lbl:>6}  {ln:<34}  {e:6.0f}  [{r['lo'][li]:5.0f},{r['hi'][li]:5.0f}]  "
                f"{de}  {inf_rt}  {f'{w}-{ti}-{l}':>10}"
            )

        # Per-tier detailed tables
        for t in self.tiers:
            t_idxs = [
                i for i, n in enumerate(r["names"]) if self.configs[n]["spec"].tier == t
            ]
            t_idxs.sort(
                key=lambda i: (
                    -int(self.configs[r["names"][i]]["active"]),
                    -r["elo"][i],
                )
            )
            lines.append("")
            lines.append(
                f"Tier {t} (active {len(self.active_in_tier(t))}/{self.pop_per_tier[t]}):"
            )
            lines.append(
                f"    {'config':<42}  {'elo':>6}  {'95% CI':>13}  {'W-T-L':>10}  "
                f"{'P(top)':>6}  {'LLR':>6}  {'infs/rt':>7}"
            )
            for i in t_idxs:
                n = r["names"][i]
                mark = " " if self.configs[n]["active"] else "x"
                w, ti, l = rec[n]
                rt = self.cost_roots.get(n, 0)
                inf_rt = (
                    f"{self.cost_infs.get(n, 0) / rt:7.0f}" if rt > 0 else f"{'-':>7}"
                )
                lines.append(
                    f"  {mark} {n:<42}  {r['elo'][i]:6.0f}  [{r['lo'][i]:5.0f},{r['hi'][i]:5.0f}]  "
                    f"{f'{w}-{ti}-{l}':>10}  {r['p_tier_top'][i]:6.2f}  {r['sprt_llr'][n]:6.2f}  {inf_rt}"
                )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------


def parse_int_list(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def run_league(args: argparse.Namespace) -> None:
    if args.standings:
        lg = TieredLeague(
            args.standings,
            tiers=[2000],
            pop_per_tier=[4],
            methods=["mmd_team"],
            no_evolve=True,
        )
        lg.tiers = sorted(
            {rec["spec"].tier for rec in lg.configs.values() if rec["spec"].tier > 0}
        )
        for t in lg.tiers:
            lg.pop_per_tier.setdefault(t, 4)
        lg.update_ratings_and_evolve()
        print(lg.format_standings())
        return

    torch.set_num_threads(args.torch_threads)
    dev = torch.device(args.device)
    if dev.type == "cuda" and args.mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, dev.index or 0)

    tiers = parse_int_list(args.tiers)
    pops = parse_int_list(args.pop_per_tier)
    if len(pops) == 1:
        pops = pops * len(tiers)
    if len(pops) != len(tiers):
        raise ValueError(
            f"--pop_per_tier length ({len(pops)}) must be 1 or match --tiers ({len(tiers)})"
        )
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    os.makedirs(args.dir, exist_ok=True)
    pool_teams, game_teams = prepare_teams(
        args.teams,
        args.dir,
        pool_files=args.pool_teams or None,
        split=not args.no_split_teams,
        top_teams=args.top_teams,
    )

    net = rby5net.load_net(args.ckpt, dev, weights=args.weights)
    use_compile = (dev.type == "cuda") if args.compile is None else args.compile
    evaluator = Rby5Evaluator(
        net,
        dev,
        amp=not args.no_amp,
        act_rows=args.act_rows,
        compile=use_compile,
        graphs=args.graphs,
    )

    league = TieredLeague(
        args.dir,
        tiers=tiers,
        pop_per_tier=pops,
        methods=methods,
        cross_tier_frac=args.cross_tier_frac,
        tier_balance=args.tier_balance,
        min_games=args.min_games,
        sprt_min_pairs=args.sprt_min_pairs,
        fast_track_pairs=args.fast_track_pairs,
        cut=args.cut,
        no_mutate=args.no_mutate,
        no_evolve=args.no_evolve,
        seed=args.seed,
    )
    if league.games:
        league.update_ratings_and_evolve()

    pods = [
        MatchPod(
            pod_id=i,
            pool_teams=pool_teams,
            game_teams=game_teams,
            pod_battles=args.pod_battles,
            games_per_slot=args.games_per_slot,
            max_turns=args.max_turns,
            rollout_threads=args.threads,
        )
        for i in range(args.pods)
    ]

    league.log(
        f"start rby5_league: dir={args.dir} ckpt={args.ckpt} dev={dev} "
        f"compile={use_compile} graphs={args.graphs} act_rows={args.act_rows} "
        f"pods={args.pods}x({args.pod_battles}x2 battles, K={args.games_per_slot}) "
        f"tiers={tiers} pop={pops} methods={methods}"
    )

    t_start = time.perf_counter()
    t_last_report = t_start
    deadline = t_start + args.hours * 3600.0 if args.hours > 0 else float("inf")
    games_start = len(league.games)
    phase_t = {"sample": 0.0, "rollout_cpp": 0.0, "solve": 0.0, "env": 0.0}

    def assign_pod(pod: MatchPod) -> None:
        in_flight = [(p.name_a, p.name_b) for p in pods if not p.done]
        a, b = league.pick_next_matchup(in_flight)
        sd = league.next_seed
        league.next_seed += 1
        pod.assign(a, b, league.configs[a]["spec"], league.configs[b]["spec"], sd)

    for pod in pods:
        assign_pod(pod)

    # Split pods into 2 disjoint groups so CPU C++ rollout stepping / NumPy RD
    # solves for one group overlap with GPU inference for the other.
    groups = [pods[0::2], pods[1::2]] if len(pods) >= 2 else [pods]

    def _cpu_step_group(
        group: list[MatchPod], res: dict | None
    ) -> list[tuple[MatchPod, list[dict]]]:
        apply_pooled_gpu_results(res)
        out: list[tuple[MatchPod, list[dict]]] = []
        for pod in group:
            if pod.ab is None:
                continue
            out.append((pod, pod.advance()))
        return out

    def _finish_group_updates(
        updates: list[tuple[MatchPod, list[dict]]], stopping: bool
    ) -> bool:
        any_finished_pod = False
        for pod, new_g in updates:
            if new_g:
                league.record_games(new_g)
            if pod.done:
                st = pod.harvest_stats()
                league.record_costs(st)
                for k in phase_t:
                    phase_t[k] += st.get(f"t_{k}", 0.0)
                any_finished_pod = True
                if not stopping:
                    assign_pod(pod)
                else:
                    pod.ab = pod.ba = None
        if any_finished_pod:
            league.update_ratings_and_evolve()
        return any_finished_pod

    pool = ThreadPoolExecutor(max_workers=1) if len(groups) == 2 else None
    pending_fut = None
    g_idx = 0
    try:
        while True:
            now = time.perf_counter()
            done_budget = (
                args.max_games > 0
                and (len(league.games) - games_start) >= args.max_games
            )
            stopping = now >= deadline or done_budget

            grp = groups[g_idx]
            grp_states: list[SearchBatchState] = []
            for pod in grp:
                grp_states.extend(pod.active_states())

            res = run_pooled_gpu_eval(grp_states, evaluator) if grp_states else None

            any_finished_pod = False
            if pending_fut is not None:
                any_finished_pod |= _finish_group_updates(
                    pending_fut.result(), stopping
                )
                pending_fut = None

            if pool is not None:
                pending_fut = pool.submit(_cpu_step_group, grp, res)
                g_idx ^= 1
            else:
                any_finished_pod |= _finish_group_updates(
                    _cpu_step_group(grp, res), stopping
                )

            if stopping:
                if pending_fut is not None:
                    any_finished_pod |= _finish_group_updates(
                        pending_fut.result(), True
                    )
                    pending_fut = None
                if all(p.done for p in pods):
                    break

            now = time.perf_counter()
            if any_finished_pod or (now - t_last_report >= args.report_every):
                el = max(now - t_start, 1e-6)
                tot_infs = (
                    evaluator.stats["policy_infs"] + evaluator.stats["value_infs"]
                )
                tot_batches = max(
                    1,
                    evaluator.stats["policy_batches"]
                    + evaluator.stats["value_batches"],
                )
                g_done = len(league.games) - games_start
                t_gpu = evaluator.times["gpu_policy"] + evaluator.times["gpu_value"]
                perf_line = (
                    f"{tot_infs / el / 1e3:6.1f}k infs/s | {g_done / el * 3600:5.0f} games/hr | "
                    f"avg_batch={tot_infs / tot_batches:5.0f} | "
                    f"gpu={t_gpu:.1f}s cpp={phase_t['rollout_cpp']:.1f}s "
                    f"solve={phase_t['solve']:.1f}s samp={phase_t['sample']:.1f}s env={phase_t['env']:.1f}s"
                )
                text = league.format_standings(perf_line)
                with open(league.standings_path, "w") as f:
                    f.write(text + "\n")
                if now - t_last_report >= args.report_every:
                    print("\n" + text + "\n", flush=True)
                    t_last_report = now
    except KeyboardInterrupt:
        league.log("interrupted by user; saving final standings")
    finally:
        if pending_fut is not None:
            pending_fut.result()
        if pool is not None:
            pool.shutdown(wait=True)

    league.update_ratings_and_evolve()
    league._save_configs()
    el = max(time.perf_counter() - t_start, 1e-6)
    tot_infs = evaluator.stats["policy_infs"] + evaluator.stats["value_infs"]
    g_done = len(league.games) - games_start
    perf_line = f"{tot_infs / el / 1e3:6.1f}k infs/s | {g_done / el * 3600:5.0f} games/hr | elapsed={el:.1f}s"
    text = league.format_standings(perf_line)
    with open(league.standings_path, "w") as f:
        f.write(text + "\n")
    print("\n" + text + "\n", flush=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt", nargs="?", help="Path to rby5 checkpoint")
    ap.add_argument("dir", nargs="?", help="Output league directory (resumable)")
    ap.add_argument("--standings", default="", help="Print DIR standings and exit")
    ap.add_argument("--teams", nargs="+", default=["src/oak/arena/oak1500.txt"])
    ap.add_argument("--pool_teams", nargs="+", default=[])
    ap.add_argument(
        "--top_teams",
        type=int,
        default=150,
        help="Take only the first N teams from --teams (0 = all)",
    )
    ap.add_argument("--no_split_teams", action="store_true")
    ap.add_argument("--weights", default="ema", choices=["ema", "net"])
    ap.add_argument("--tiers", default="2000,4000,8000", help="Nominal infs/root tiers")
    ap.add_argument(
        "--pop_per_tier",
        default="6,5,4",
        help="Active configs per tier (single int or comma list matching --tiers)",
    )
    ap.add_argument(
        "--methods",
        default="mmd_team,mmd_pair,rd_mat,rd_samp",
        help="Comma-separated methods to seed & mutate",
    )
    ap.add_argument("--cross_tier_frac", type=float, default=0.25)
    ap.add_argument(
        "--tier_balance", default="compute", choices=["compute", "sqrt", "games"]
    )
    ap.add_argument("--pods", type=int, default=12, help="Concurrent paired match pods")
    ap.add_argument(
        "--pod_battles", type=int, default=4, help="Parallel slots per side in each pod"
    )
    ap.add_argument(
        "--games_per_slot",
        type=int,
        default=2,
        help="Paired games per slot per pod assignment (2*pod_battles*K total games)",
    )
    ap.add_argument("--max_turns", type=int, default=300)
    ap.add_argument("--act_rows", type=int, default=4096)
    ap.add_argument("--compile", dest="compile", action="store_true", default=None)
    ap.add_argument("--no_compile", dest="compile", action="store_false")
    ap.add_argument("--graphs", action="store_true")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--mem_frac", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=4, help="C++ OpenMP rollout threads")
    ap.add_argument("--torch_threads", type=int, default=4)
    ap.add_argument("--min_games", type=int, default=32)
    ap.add_argument("--sprt_min_pairs", type=int, default=6)
    ap.add_argument("--fast_track_pairs", type=int, default=10)
    ap.add_argument("--cut", type=float, default=0.05)
    ap.add_argument(
        "--no_mutate",
        action="store_true",
        help="Allow SPRT/bootstrap retirement but do not spawn mutated children",
    )
    ap.add_argument(
        "--no_evolve",
        action="store_true",
        help="Fixed roster: disable both retirement and mutation",
    )
    ap.add_argument(
        "--hours", type=float, default=0.0, help="Stop after N hours (0=forever)"
    )
    ap.add_argument(
        "--max_games", type=int, default=0, help="Stop after N new games (0=no limit)"
    )
    ap.add_argument("--report_every", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=1)
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    if not args.standings and (not args.ckpt or not args.dir):
        ap.error("ckpt and dir are required unless --standings is set")
    run_league(args)


if __name__ == "__main__":
    main()
