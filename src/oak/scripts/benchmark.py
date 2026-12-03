"""Search benchmark CLI (replacement for C++ `benchmark` executable)."""

from __future__ import annotations

import argparse
import threading
import time

import oak
import oak.search

from ._common import build_bandit

_BENCHMARK_TEAMS_SPEC: tuple[list[tuple[str, tuple[str, ...]]], ...] = (
    [
        ("Jynx", ("Blizzard", "LovelyKiss", "Psychic", "Rest")),
        ("Chansey", ("IceBeam", "Sing", "SoftBoiled", "Thunderbolt")),
        ("Cloyster", ("Blizzard", "Clamp", "Explosion", "HyperBeam")),
        ("Rhydon", ("BodySlam", "Earthquake", "RockSlide", "Substitute")),
        ("Starmie", ("Blizzard", "Recover", "Thunderbolt", "ThunderWave")),
        ("Tauros", ("Blizzard", "BodySlam", "Earthquake", "HyperBeam")),
    ],
    [
        ("Alakazam", ("Psychic", "Recover", "SeismicToss", "ThunderWave")),
        ("Chansey", ("Reflect", "SeismicToss", "SoftBoiled", "ThunderWave")),
        ("Exeggutor", ("Explosion", "Psychic", "SleepPowder", "StunSpore")),
        ("Lapras", ("Blizzard", "HyperBeam", "Sing", "Thunderbolt")),
        ("Snorlax", ("BodySlam", "Earthquake", "HyperBeam", "SelfDestruct")),
        ("Tauros", ("Blizzard", "BodySlam", "Earthquake", "HyperBeam")),
    ],
)

_SEED = 1111111


def _make_team(spec: list[tuple[str, tuple[str, ...]]]) -> list[oak.Set]:
    team: list[oak.Set] = []
    for species_name, move_names in spec:
        s = oak.Set()
        s.species = oak.id_to_species(species_name)
        s.level = 100
        s.moves = [oak.id_to_move(m) for m in move_names]
        team.append(s)
    return team


def benchmark_teams() -> tuple[list[oak.Set], list[oak.Set]]:
    return _make_team(_BENCHMARK_TEAMS_SPEC[0]), _make_team(_BENCHMARK_TEAMS_SPEC[1])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m oak.scripts.benchmark",
        description="Benchmark Oak MCTS search speed.",
    )
    parser.add_argument(
        "--budget",
        type=str,
        default=str(1 << 20),
        help="Search budget, e.g. 1024/100ms/8s (default: 1048576)",
    )
    parser.add_argument(
        "--bandit",
        type=str,
        default="ucb-1.0",
        help="Bandit algorithm and parameters (default: ucb-1.0)",
    )
    parser.add_argument(
        "--eval",
        type=str,
        default="mc",
        help="Eval: mc, fp, or <network-path> (default: mc)",
    )
    parser.add_argument(
        "--matrix-ucb",
        type=str,
        default=None,
        help="MatrixUCB C-INTERVAL-GROW(-OLD_WEIGHT(-DISCRETIZE(-SOLVER)))",
    )
    parser.add_argument(
        "--options",
        type=str,
        default="",
        help="Runtime search options DEPTH-ROLLOUT-TEMP",
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Use quantized main subnet",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Include heap cleanup in time",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="Number of worker threads; all threads use the same seed (default: 1)",
    )
    return parser


def run_benchmark(args: argparse.Namespace) -> list[tuple[int, int]]:
    """Run the benchmark across `args.threads` threads.

    Returns a list of `(duration_us, iterations)` per thread.
    """
    p1_team, p2_team = benchmark_teams()
    results: list[tuple[int, int]] = [(0, 0)] * args.threads
    errors: list[BaseException] = []

    def worker(index: int) -> None:
        try:
            battle = oak.battle(p1_team, p2_team, _SEED)
            durations = oak.Durations()
            oak.update(battle, durations, 0, 0)

            ev = oak.search.parse_eval(args.eval, args.quantize)
            p1_cache = None
            p2_cache = None
            if ev.is_network():
                cache_pool = oak.search.CachePool()
                p1_cache = cache_pool.get(ev, battle.side(0), False)
                p2_cache = cache_pool.get(ev, battle.side(1), False)

            bandit = build_bandit(args.bandit, args.matrix_ucb)
            budget = oak.search.parse_budget(args.budget)
            search_options = oak.search.parse_options(args.options)
            heap = oak.search.parse_heap(bandit)

            start = time.perf_counter()
            output = oak.search.run(
                battle,
                durations,
                budget,
                bandit,
                heap,
                ev,
                options=search_options,
                p1_cache=p1_cache,
                p2_cache=p2_cache,
                seed=_SEED,
            )
            if args.cleanup:
                heap.reset()
                microseconds = int((time.perf_counter() - start) * 1_000_000)
            else:
                microseconds = int(output.duration_us)
            results[index] = (microseconds, int(output.iterations))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(args.threads)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    if errors:
        raise errors[0]
    return results


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.threads < 1:
        raise ValueError("--threads must be >= 1")
    results = run_benchmark(args)
    for i, (microseconds, iterations) in enumerate(results):
        print(f"thread {i}")
        if microseconds >= 10000:
            dur = f"{microseconds // 1000}ms."
        else:
            dur = f"{microseconds}µs."
        print(f"{dur} {iterations} iterations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
