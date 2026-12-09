"""Match evaluator and SPRT runner backed by oak / oak.search.mcts / oak.train."""

from __future__ import annotations

import argparse
import datetime
import math
import os
import random
import sys
import threading
from dataclasses import dataclass

import oak
import oak.search
import oak.train

from ._common import (
    AtomicCounter,
    JointValueHistory,
    TeamProvider,
    build_bandit,
    flush_buffer,
    sample_policy,
    signal_handlers,
    wait_if_suspended,
)

_ELO_FACTOR = 400.0 / math.log(10.0)


def _inverse_sigmoid(x: float) -> float:
    if x <= 0.0:
        return float("-inf")
    if x >= 1.0:
        return float("inf")
    return math.log(x) - math.log(1.0 - x)


def _format_duration_us(microseconds: float) -> str:
    if microseconds >= 10000.0:
        return f"{microseconds / 1000.0}ms"
    return f"{microseconds}us"


# ---- SPRT math --------------------------------------------------------------


def elo_to_score(elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def score_to_elo(score: float) -> float:
    s = min(max(score, 1e-9), 1.0 - 1e-9)
    return -400.0 * math.log10(1.0 / s - 1.0)


def _regularized(counts: list[int]) -> list[float]:
    p = [float(c) if c > 0 else 1e-3 for c in counts]
    total = sum(p)
    return [x / total for x in p]


def _mle(p: list[float], s: float) -> list[float]:
    k = len(p)
    eps = 1e-12
    lo = -1.0 / (1.0 - s) + eps
    hi = 1.0 / s - eps
    deltas = [i / (k - 1) - s for i in range(k)]

    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f_mid = sum(pi * d / (1.0 + mid * d) for pi, d in zip(p, deltas))
        if f_mid > 0.0:
            lo = mid
        else:
            hi = mid

    lam = 0.5 * (lo + hi)
    q = [pi / (1.0 + lam * d) for pi, d in zip(p, deltas)]
    total = sum(q)
    return [x / total for x in q]


def compute_llr(counts: list[int], s0: float, s1: float) -> float:
    n = sum(counts)
    if n == 0:
        return 0.0
    p = _regularized(counts)
    q0 = _mle(p, s0)
    q1 = _mle(p, s1)
    return n * sum(pi * math.log(q1i / q0i) for pi, q0i, q1i in zip(p, q0, q1))


def mean_se(counts: list[int]) -> tuple[float, float]:
    n = sum(counts)
    if n == 0:
        return 0.5, 0.0
    k = len(counts)
    outcomes = [i / (k - 1) for i in range(k)]
    mean = sum(c * a for c, a in zip(counts, outcomes)) / n
    var = sum(c * (a - mean) ** 2 for c, a in zip(counts, outcomes)) / n
    return mean, math.sqrt(var / n)


_VERDICT_STRINGS = {
    "H0": "H0 accepted",
    "H1": "H1 accepted",
    "Truncated": "inconclusive (max-games reached)",
    "Interrupted": "inconclusive (interrupted)",
    None: "none",
}


class MatchStats:
    """Thread-safe W/D/L, pentanomial, and optional SPRT state."""

    def __init__(
        self,
        sprt: bool,
        use_pairs: bool,
        s0: float,
        s1: float,
        lower: float,
        upper: float,
        min_samples: int,
    ) -> None:
        self.lock = threading.Lock()
        self.sprt = sprt
        self.use_pairs = use_pairs
        self.s0 = s0
        self.s1 = s1
        self.lower = lower
        self.upper = upper
        self.min_samples = min_samples
        self.wdl = [0, 0, 0]  # [loss, draw, win] from P1's perspective
        self.penta = [0, 0, 0, 0, 0]
        self.last_llr = 0.0
        self.verdict: str | None = None

    def _samples_locked(self) -> int:
        return sum(self.penta) if self.use_pairs else sum(self.wdl)

    def record_match(
        self,
        s1: int,
        s2: int,
        mirror: bool,
        terminated: threading.Event,
        suspended: threading.Event,
    ) -> None:
        with self.lock:
            if self.verdict is not None:
                return
            self.wdl[s1] += 1
            if not mirror:
                self.wdl[s2] += 1
                self.penta[s1 + s2] += 1
            if not self.sprt:
                return
            counts = self.penta if self.use_pairs else self.wdl
            self.last_llr = compute_llr(counts, self.s0, self.s1)
            if self._samples_locked() < self.min_samples:
                return
            if self.last_llr >= self.upper:
                self.verdict = "H1"
            elif self.last_llr <= self.lower:
                self.verdict = "H0"
            if self.verdict is not None:
                terminated.set()
                suspended.clear()

    def snapshot(self):
        with self.lock:
            counts = self.penta if self.use_pairs else self.wdl
            return (
                list(self.wdl),
                list(self.penta),
                self.last_llr,
                self.verdict,
                mean_se(counts),
                self._samples_locked(),
            )


class WelfordStats:
    """Thread-safe running mean/variance accumulator."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, value: float) -> None:
        with self._lock:
            self.count += 1
            delta = value - self.mean
            self.mean += delta / self.count
            delta2 = value - self.mean
            self.m2 += delta * delta2

    def merge_batch(self, values: list[float]) -> None:
        if not values:
            return
        with self._lock:
            for value in values:
                self.count += 1
                delta = value - self.mean
                self.mean += delta / self.count
                delta2 = value - self.mean
                self.m2 += delta * delta2

    def snapshot(self) -> tuple[float, float]:
        with self._lock:
            var = self.m2 / (self.count - 1) if self.count > 1 else 0.0
            return self.mean, var


@dataclass
class ThreadProgress:
    battle_length: int = 0
    p1_empirical: float = 0.0
    p1_nash: float = 0.0
    p1_iterations: int = 0
    p2_empirical: float = 0.0
    p2_nash: float = 0.0
    p2_iterations: int = 0


def build_parser(sprt_default: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate two Oak agents head-to-head (with optional SPRT).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--seed", type=int, default=None, help="Global program seed")
    default_threads = max(1, os.cpu_count() or 1)
    parser.add_argument(
        "--threads",
        type=int,
        default=default_threads,
        help="Number of parallel eval game pairs (players swap teams) to run",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=1 << 14,
        help="Max number of game pairs before termination (0 = infinite)",
    )
    parser.add_argument("--save", action="store_true", help="Sets --dir to a timestamp")
    parser.add_argument(
        "--dir", dest="working_dir", type=str, default=None, help="Save directory"
    )
    parser.add_argument(
        "--teams", dest="teams_path", type=str, default="", help="Path to teams file"
    )
    parser.add_argument(
        "--mirror-match", action="store_true", help="Use the same teams for p1, p2"
    )
    parser.add_argument(
        "--print-prob",
        type=float,
        default=0.0,
        help="Probability to print battle state",
    )
    parser.add_argument(
        "--max-battle-length",
        type=int,
        default=-1,
        help="Drop battles exceeding this many updates",
    )
    parser.add_argument(
        "--print-interval", type=int, default=15, help="Status print interval (seconds)"
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=8,
        help="Size of battle buffer (MB) before write",
    )
    parser.add_argument(
        "--cache-pool", action="store_true", help="Use a shared side cache pool"
    )
    parser.add_argument(
        "--reuse", action="store_true", help="P2 searches using P1's heap and output"
    )

    # Shared + per-player agent args
    for prefix in ("", "p1-", "p2-"):
        parser.add_argument(f"--{prefix}budget", type=str, default=None)
        parser.add_argument(f"--{prefix}bandit", type=str, default=None)
        parser.add_argument(f"--{prefix}eval", type=str, default=None)
        parser.add_argument(f"--{prefix}matrix-ucb", type=str, default=None)
        parser.add_argument(f"--{prefix}options", type=str, default=None)
        parser.add_argument(f"--{prefix}quantize", action="store_true")
        parser.add_argument(f"--{prefix}policy-mode", type=str, default=None)
        parser.add_argument(f"--{prefix}policy-temp", type=float, default=None)
        parser.add_argument(f"--{prefix}policy-min", type=float, default=None)

    parser.add_argument("--forfeit-value", type=float, default=0.0)
    parser.add_argument("--forfeit-n", type=int, default=1)

    # SPRT args
    parser.add_argument(
        "--sprt",
        action="store_true",
        default=sprt_default,
        help="Enable sequential probability ratio test (SPRT) stopping",
    )
    parser.add_argument(
        "--elo0", type=float, default=0.0, help="SPRT H0: P1 Elo <= elo0"
    )
    parser.add_argument(
        "--elo1", type=float, default=30.0, help="SPRT H1: P1 Elo >= elo1"
    )
    parser.add_argument(
        "--alpha", type=float, default=0.05, help="SPRT false positive rate"
    )
    parser.add_argument(
        "--beta", type=float, default=0.05, help="SPRT false negative rate"
    )
    parser.add_argument(
        "--sprt-model",
        type=str,
        default="pair",
        choices=("pair", "game"),
        help="SPRT sample model (pair or game)",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=8,
        help="Minimum samples before SPRT stopping",
    )

    # Accepted for CLI compatibility (team-building out of scope)
    parser.add_argument("--max-pokemon", type=int, default=6)
    parser.add_argument("--team-modify-prob", type=float, default=0.0)
    parser.add_argument("--pokemon-delete-prob", type=float, default=0.0)
    parser.add_argument("--move-delete-prob", type=float, default=0.0)
    parser.add_argument("--build-network-path", type=str, default="")
    parser.add_argument("--max-build-traj", type=int, default=1 << 10)
    return parser


def _resolve_agent_args(args: argparse.Namespace) -> None:
    def fill(base_attr: str, p1_attr: str, p2_attr: str, flag_name: str) -> None:
        base_val = getattr(args, base_attr)
        for player, attr in (("p1", p1_attr), ("p2", p2_attr)):
            if getattr(args, attr) is None:
                if base_val is None:
                    raise ValueError(
                        f"--{flag_name} (or --{player}-{flag_name}) is required."
                    )
                setattr(args, attr, base_val)
                print(f"setting {player} {flag_name} = {base_val}")

    fill("budget", "p1_budget", "p2_budget", "budget")
    fill("eval", "p1_eval", "p2_eval", "eval")
    fill("bandit", "p1_bandit", "p2_bandit", "bandit")
    fill("policy_mode", "p1_policy_mode", "p2_policy_mode", "policy-mode")

    for attr, base_attr, default in (
        ("p1_policy_temp", "policy_temp", 1.0),
        ("p2_policy_temp", "policy_temp", 1.0),
        ("p1_policy_min", "policy_min", 0.0),
        ("p2_policy_min", "policy_min", 0.0),
    ):
        if getattr(args, attr) is None:
            base_val = getattr(args, base_attr)
            setattr(args, attr, default if base_val is None else base_val)


def _play_game(
    worker_id: int,
    p1_team: list[oak.Set],
    p2_team: list[oak.Set],
    args: argparse.Namespace,
    rng: random.Random,
    p1_cache_pool: oak.search.CachePool,
    p2_cache_pool: oak.search.CachePool,
    p1_bandit: oak.search.Bandit,
    p2_bandit: oak.search.Bandit,
    p1_budget: oak.search.Budget,
    p2_budget: oak.search.Budget,
    p1_options: oak.search.Options,
    p2_options: oak.search.Options,
    p1_search_stats: tuple[WelfordStats, WelfordStats],
    p2_search_stats: tuple[WelfordStats, WelfordStats],
    progress: list[ThreadProgress],
    progress_lock: threading.Lock,
    match_counter: AtomicCounter,
    p1_buffer,
    p2_buffer,
    terminated: threading.Event,
    suspended: threading.Event,
) -> int | None:
    battle = oak.battle(p1_team, p2_team, rng.getrandbits(64))
    durations = oak.Durations()
    result = oak.update(battle, durations, 0, 0)

    # TODO: os.stat mtime caching could avoid redundant reloads if ever needed.
    p1_eval = oak.search.parse_eval(args.p1_eval, args.quantize or args.p1_quantize)
    p2_eval = oak.search.parse_eval(args.p2_eval, args.quantize or args.p2_quantize)

    p1_s1_cache = p1_cache_pool.get(p1_eval, battle.side(0), args.cache_pool)
    p1_s2_cache = p1_cache_pool.get(p1_eval, battle.side(1), args.cache_pool)
    p2_s1_cache = p2_cache_pool.get(p2_eval, battle.side(0), args.cache_pool)
    p2_s2_cache = p2_cache_pool.get(p2_eval, battle.side(1), args.cache_pool)

    p1_frames = oak.train.CompressedFrames(battle) if args.working_dir else None
    p2_frames = oak.train.CompressedFrames(battle) if args.working_dir else None

    p1_heap = oak.search.parse_heap(p1_bandit)
    p2_heap = oak.search.parse_heap(p2_bandit)
    use_adjudication = args.forfeit_n > 0 and args.forfeit_value != 0.0
    adjudicator = JointValueHistory() if use_adjudication else None
    adjudicated = False
    adj_result: int | None = None
    updates = 0
    local_p1_iters: list[float] = []
    local_p1_durs: list[float] = []
    local_p2_iters: list[float] = []
    local_p2_durs: list[float] = []

    while oak.result_type(result) == oak.RESULT_NONE:
        if suspended.is_set():
            wait_if_suspended(terminated, suspended)
        if terminated.is_set():
            return None
        if args.max_battle_length >= 1 and updates >= args.max_battle_length:
            return None

        p1_choices, p2_choices = oak.choices(battle, result)
        print_outputs = args.print_prob > 0.0 and rng.random() < args.print_prob

        p1_output = None
        p2_output = None
        p1_choice = p1_choices[0]
        p2_choice = p2_choices[0]

        if len(p1_choices) > 1 or args.reuse:
            p1_output = oak.search.run(
                battle,
                durations,
                p1_budget,
                p1_bandit,
                p1_heap,
                p1_eval,
                options=p1_options,
                p1_cache=p1_s1_cache,
                p2_cache=p1_s2_cache,
                seed=rng.getrandbits(64),
                reset_heap=not args.reuse,
            )
            local_p1_iters.append(float(p1_output.iterations))
            local_p1_durs.append(p1_output.duration_us)
            p1_choice = oak.search.sample_choice(
                p1_output.p1,
                args.p1_policy_mode,
                args.p1_policy_temp,
                args.p1_policy_min,
                rng.getrandbits(64),
            )
            if print_outputs:
                print("P1:")
                print(oak.search.output_string(battle, durations, result, p1_output))

        if len(p2_choices) > 1:
            if args.reuse and p1_output is not None:
                p2_output = oak.search.run(
                    battle,
                    durations,
                    p2_budget,
                    p2_bandit,
                    p1_heap,
                    p2_eval,
                    p1_output,
                    p2_options,
                    p2_s1_cache,
                    p2_s2_cache,
                    seed=rng.getrandbits(64),
                    reset_heap=True,
                )
            else:
                p2_output = oak.search.run(
                    battle,
                    durations,
                    p2_budget,
                    p2_bandit,
                    p2_heap,
                    p2_eval,
                    options=p2_options,
                    p1_cache=p2_s1_cache,
                    p2_cache=p2_s2_cache,
                    seed=rng.getrandbits(64),
                    reset_heap=True,
                )
            local_p2_iters.append(float(p2_output.iterations))
            local_p2_durs.append(p2_output.duration_us)
            p2_choice = oak.search.sample_choice(
                p2_output.p2,
                args.p2_policy_mode,
                args.p2_policy_temp,
                args.p2_policy_min,
                rng.getrandbits(64),
            )
            if print_outputs:
                print("P2:")
                print(oak.search.output_string(battle, durations, result, p2_output))
        elif args.reuse:
            p1_heap.reset()

        progress[worker_id] = (
            updates,
            p1_output.empirical_value if p1_output is not None else 0.0,
            p1_output.nash_value if p1_output is not None else 0.0,
            p1_output.iterations if p1_output is not None else 0,
            p2_output.empirical_value if p2_output is not None else 0.0,
            p2_output.nash_value if p2_output is not None else 0.0,
            p2_output.iterations if p2_output is not None else 0,
        )

        if adjudicator is not None and p1_output is not None and p2_output is not None:
            adjudicator.update(
                p1_output, args.p1_policy_mode, p2_output, args.p2_policy_mode
            )
            adj_result = adjudicator.check_for_consensus(
                args.forfeit_n, args.forfeit_value
            )
            if adj_result is not None:
                adjudicated = True
                break

        if p1_frames is not None and p2_frames is not None:
            p1_frames.add_skipped_update(
                p1_choices, p2_choices, p1_choice, p2_choice, p1_output
            )
            p2_frames.add_skipped_update(
                p1_choices, p2_choices, p1_choice, p2_choice, p2_output
            )

        if print_outputs:
            print(f"MATCH: {match_counter.value} UPDATE: {updates}")
            print(oak.battle_string(battle, durations))

        result = oak.update(battle, durations, p1_choice, p2_choice)
        updates += 1

    p1_search_stats[0].merge_batch(local_p1_iters)
    p1_search_stats[1].merge_batch(local_p1_durs)
    p2_search_stats[0].merge_batch(local_p2_iters)
    p2_search_stats[1].merge_batch(local_p2_durs)

    if adjudicated and adj_result is not None:
        result = oak.make_result(adj_result)

    if p1_frames is not None and p2_frames is not None:
        p1_frames.set_result(result)
        p2_frames.set_result(result)
        p1_buffer.write(p1_frames)
        p2_buffer.write(p2_frames)

    rtype = oak.result_type(result)
    if rtype == oak.RESULT_WIN:
        return 2
    if rtype == oak.RESULT_LOSE:
        return 0
    if rtype == oak.RESULT_TIE:
        return 1
    raise RuntimeError(f"Unexpected terminal result type: {rtype}")


def _worker(
    worker_id: int,
    thread_seed: int,
    args: argparse.Namespace,
    provider: TeamProvider,
    p1_cache_pool: oak.search.CachePool,
    p2_cache_pool: oak.search.CachePool,
    stats: MatchStats,
    p1_search_stats: tuple[WelfordStats, WelfordStats],
    p2_search_stats: tuple[WelfordStats, WelfordStats],
    progress: list[ThreadProgress],
    progress_lock: threading.Lock,
    match_counter: AtomicCounter,
    buffer_counter: AtomicCounter,
    terminated: threading.Event,
    suspended: threading.Event,
) -> None:
    rng = random.Random(thread_seed)
    target_bytes = args.buffer_size << 20
    capacity_bytes = (args.buffer_size + 1) << 20

    p1_buffer = (
        oak.train.BattleFrameBuffer(capacity_bytes) if args.working_dir else None
    )
    p2_buffer = (
        oak.train.BattleFrameBuffer(capacity_bytes) if args.working_dir else None
    )

    p1_bandit = build_bandit(args.p1_bandit, args.p1_matrix_ucb)
    p2_bandit = build_bandit(args.p2_bandit, args.p2_matrix_ucb)
    p1_budget = oak.search.parse_budget(args.p1_budget)
    p2_budget = oak.search.parse_budget(args.p2_budget)
    p1_options = oak.search.parse_options(args.p1_options or "")
    p2_options = oak.search.parse_options(args.p2_options or "")

    try:
        while not terminated.is_set():
            if args.max_games > 0 and match_counter.next() >= args.max_games:
                break

            p1_team = provider.sample_team(rng)
            p2_team = p1_team if args.mirror_match else provider.sample_team(rng)

            play_args = (
                worker_id,
                args,
                rng,
                p1_cache_pool,
                p2_cache_pool,
                p1_bandit,
                p2_bandit,
                p1_budget,
                p2_budget,
                p1_options,
                p2_options,
                p1_search_stats,
                p2_search_stats,
                progress,
                progress_lock,
                match_counter,
                p1_buffer,
                p2_buffer,
                terminated,
                suspended,
            )

            s1 = _play_game(worker_id, p1_team, p2_team, *play_args[1:])
            if s1 is None:
                continue

            s2 = 0
            if not args.mirror_match and not terminated.is_set():
                s2 = _play_game(worker_id, p2_team, p1_team, *play_args[1:])
                if s2 is None:
                    continue

            if not terminated.is_set():
                stats.record_match(s1, s2, args.mirror_match, terminated, suspended)

            if args.working_dir and p1_buffer is not None and p2_buffer is not None:
                if p1_buffer.size >= target_bytes:
                    flush_buffer(
                        p1_buffer, os.path.join(args.working_dir, "p1"), buffer_counter
                    )
                if p2_buffer.size >= target_bytes:
                    flush_buffer(
                        p2_buffer, os.path.join(args.working_dir, "p2"), buffer_counter
                    )
    finally:
        if args.working_dir and p1_buffer is not None and p2_buffer is not None:
            flush_buffer(
                p1_buffer, os.path.join(args.working_dir, "p1"), buffer_counter
            )
            flush_buffer(
                p2_buffer, os.path.join(args.working_dir, "p2"), buffer_counter
            )


def _print_status(
    args: argparse.Namespace,
    stats: MatchStats,
    p1_search_stats: tuple[WelfordStats, WelfordStats],
    p2_search_stats: tuple[WelfordStats, WelfordStats],
    progress: list[ThreadProgress],
    progress_lock: threading.Lock,
    final: bool,
) -> None:
    wdl, penta, llr, verdict, (mean, se), samples = stats.snapshot()
    games = wdl[0] + wdl[1] + wdl[2]
    avg_score = (wdl[2] + 0.5 * wdl[1]) / games if games > 0 else 0.5

    if final:
        print(f"score: {avg_score} over {games} games.")
    else:
        elo_diff = _inverse_sigmoid(avg_score) * _ELO_FACTOR
        print(f"score: {avg_score} over {games} games; Elo diff: {elo_diff}")
    print("W D L:")
    print(f"{wdl[2]} {wdl[1]} {wdl[0]}")

    if not final or stats.sprt:
        print("search stats (iterations mean/stdev, duration mean/stdev):")
        for name, (iters, dur) in (("p1", p1_search_stats), ("p2", p2_search_stats)):
            iter_m, iter_v = iters.snapshot()
            dur_m, dur_v = dur.snapshot()
            print(
                f"\t{name}: {iter_m}/{math.sqrt(iter_v)}, "
                f"{_format_duration_us(dur_m)}/{_format_duration_us(math.sqrt(dur_v))}"
            )

    if stats.sprt:
        elo = score_to_elo(mean)
        elo_lo = score_to_elo(mean - 1.96 * se)
        elo_hi = score_to_elo(mean + 1.96 * se)
        model_name = "pair" if stats.use_pairs else "game"
        print(
            f"sprt: LLR {llr:.3f} ({stats.lower:.3f}, {stats.upper:.3f}) "
            f"elo0 {args.elo0:.3f} elo1 {args.elo1:.3f} "
            f"alpha {args.alpha:.3f} beta {args.beta:.3f} model {model_name}"
        )
        unit = "pairs" if stats.use_pairs else "games"
        print(
            f"sprt: Elo {elo:.1f} [{elo_lo:.1f}, {elo_hi:.1f}] (95%) over {samples} {unit}"
        )
        if stats.use_pairs:
            print(
                "sprt: penta [0 1/4 1/2 3/4 1]: "
                f"{penta[0]} {penta[1]} {penta[2]} {penta[3]} {penta[4]}"
            )
        if final:
            print(f"SPRT: {_VERDICT_STRINGS[verdict]}")

    if not final:
        snap = list(progress)
        print("info: ")
        for i, tp in enumerate(snap):
            print(
                f"\t{i}: {tp[0]}, "
                f"({tp[1]}/{tp[2]} {tp[3]}), "
                f"({tp[4]}/{tp[5]} {tp[6]})"
            )
    sys.stdout.flush()


def _progress_loop(
    args: argparse.Namespace,
    stats: MatchStats,
    p1_search_stats: tuple[WelfordStats, WelfordStats],
    p2_search_stats: tuple[WelfordStats, WelfordStats],
    progress: list[ThreadProgress],
    progress_lock: threading.Lock,
    match_counter: AtomicCounter,
    terminated: threading.Event,
    suspended: threading.Event,
) -> None:
    interval = max(1, args.print_interval)
    while not terminated.is_set():
        wait_if_suspended(terminated, suspended)
        if args.max_games > 0 and match_counter.value >= args.max_games:
            return
        if terminated.wait(interval):
            return
        _print_status(
            args,
            stats,
            p1_search_stats,
            p2_search_stats,
            progress,
            progress_lock,
            final=False,
        )


def main(argv: list[str] | None = None, sprt_default: bool = False) -> int:
    parser = build_parser(sprt_default=sprt_default)
    args = parser.parse_args(argv)

    if (
        args.team_modify_prob > 0.0
        or args.pokemon_delete_prob > 0.0
        or args.move_delete_prob > 0.0
        or args.max_pokemon != 6
    ):
        raise ValueError("Team building is out of scope for Python vs.")
    if args.threads < 1:
        raise ValueError("--threads must be >= 1")
    if args.buffer_size < 1:
        raise ValueError("--buffer-size must be >= 1")

    if args.seed is None:
        args.seed = random.SystemRandom().getrandbits(64)

    _resolve_agent_args(args)

    if args.sprt:
        if not (args.elo1 > args.elo0):
            raise ValueError("--elo1 must be greater than --elo0.")
        if not (0.0 < args.alpha < 1.0 and 0.0 < args.beta < 1.0):
            raise ValueError("--alpha and --beta must be in (0, 1).")
        if args.sprt_model == "game" and not args.mirror_match:
            raise ValueError(
                "--sprt-model=game ignores the team-swapped pairing and overstates "
                "the variance; it is only valid with --mirror-match."
            )
        use_pairs = not args.mirror_match
        if args.sprt_model == "pair" and args.mirror_match:
            print("--mirror-match has no team-swapped pairs; using game model")
        s0 = elo_to_score(args.elo0)
        s1 = elo_to_score(args.elo1)
        lower = math.log(args.beta / (1.0 - args.alpha))
        upper = math.log((1.0 - args.beta) / args.alpha)
        print(
            f"SPRT: H0 elo <= {args.elo0}, H1 elo >= {args.elo1}, "
            f"alpha {args.alpha}, beta {args.beta}, bounds ({lower}, {upper}), "
            f"model {'pair' if use_pairs else 'game'}"
        )
    else:
        use_pairs = not args.mirror_match
        s0 = s1 = 0.5
        lower = upper = 0.0

    if args.save and args.working_dir is None:
        prefix = "sprt" if args.sprt else "vs"
        args.working_dir = datetime.datetime.now().strftime(
            f"{prefix}-%Y-%m-%d-%H:%M:%S"
        )

    if args.working_dir is not None:
        os.makedirs(args.working_dir, exist_ok=False)
        os.makedirs(os.path.join(args.working_dir, "p1"), exist_ok=False)
        os.makedirs(os.path.join(args.working_dir, "p2"), exist_ok=False)
        print(f"Created directory {args.working_dir}")
        oak.util.save_args(args, args.working_dir)

    provider = TeamProvider(args.teams_path)
    p1_cache_pool = oak.search.CachePool()
    p2_cache_pool = oak.search.CachePool()

    stats = MatchStats(
        sprt=args.sprt,
        use_pairs=use_pairs,
        s0=s0,
        s1=s1,
        lower=lower,
        upper=upper,
        min_samples=args.min_samples,
    )
    p1_search_stats = (WelfordStats(), WelfordStats())
    p2_search_stats = (WelfordStats(), WelfordStats())
    progress = [(0, 0.0, 0.0, 0, 0.0, 0.0, 0) for _ in range(args.threads)]
    progress_lock = threading.Lock()

    match_counter = AtomicCounter(0)
    buffer_counter = AtomicCounter(0)
    terminated = threading.Event()
    interrupted = threading.Event()
    suspended = threading.Event()

    master_rng = random.Random(args.seed)
    thread_seeds = [master_rng.getrandbits(64) for _ in range(args.threads)]

    with signal_handlers(
        terminated, suspended, interrupted=interrupted, suspend_msg="Suspended.\n"
    ):
        workers = [
            threading.Thread(
                target=_worker,
                args=(
                    t,
                    thread_seeds[t],
                    args,
                    provider,
                    p1_cache_pool,
                    p2_cache_pool,
                    stats,
                    p1_search_stats,
                    p2_search_stats,
                    progress,
                    progress_lock,
                    match_counter,
                    buffer_counter,
                    terminated,
                    suspended,
                ),
            )
            for t in range(args.threads)
        ]
        printer = threading.Thread(
            target=_progress_loop,
            args=(
                args,
                stats,
                p1_search_stats,
                p2_search_stats,
                progress,
                progress_lock,
                match_counter,
                terminated,
                suspended,
            ),
            daemon=True,
        )
        for w in workers:
            w.start()
        printer.start()
        for w in workers:
            w.join()
        terminated.set()
        printer.join(timeout=2.0)

    if args.sprt:
        with stats.lock:
            if stats.verdict is None:
                stats.verdict = "Interrupted" if interrupted.is_set() else "Truncated"

    _print_status(
        args,
        stats,
        p1_search_stats,
        p2_search_stats,
        progress,
        progress_lock,
        final=True,
    )
    return 0


def sprt_main(argv: list[str] | None = None) -> int:
    return main(argv=argv, sprt_default=True)


if __name__ == "__main__":
    raise SystemExit(main())
