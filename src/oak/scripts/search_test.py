"""Search mechanics verification CLI (replacement for C++ `search-test` executable)."""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass

import oak
import oak.search

from ._common import build_bandit

SMALL_ERROR = 0.03


@dataclass(frozen=True)
class SearchCase:
    position: str
    expected: float
    error: float = SMALL_ERROR


CONFUSION_DURATION_CASES: tuple[SearchCase, ...] = (
    SearchCase(
        "starmie seismictoss 1hp (conf:5) | snorlax bodyslam 1hp", 1.0, error=0.0
    ),
    SearchCase(
        "starmie seismictoss 1hp (conf:4) | snorlax bodyslam 1hp", 0.5 + 0.5 / 2
    ),
    SearchCase(
        "starmie seismictoss 1hp (conf:3) | snorlax bodyslam 1hp", 0.33 + 0.66 / 2
    ),
    SearchCase(
        "starmie seismictoss 1hp (conf:2) | snorlax bodyslam 1hp", 0.25 + 0.75 / 2
    ),
    SearchCase("starmie seismictoss 1hp (conf:1) | snorlax bodyslam 1hp", 0.5),
)

SLEEP_CASES: tuple[SearchCase, ...] = (
    SearchCase(
        "starmie seismictoss 1hp slp6 | snorlax seismictoss 1hp", 0.0, error=0.0
    ),
    SearchCase("starmie seismictoss 101hp slp0 | snorlax seismictoss 1hp", 1.0 / 7),
    SearchCase("starmie seismictoss 101hp slp1 | snorlax seismictoss 1hp", 1.0 / 6),
    SearchCase("starmie seismictoss 101hp slp2 | snorlax seismictoss 1hp", 1.0 / 5),
    SearchCase("starmie seismictoss 101hp slp3 | snorlax seismictoss 1hp", 1.0 / 4),
    SearchCase("starmie seismictoss 101hp slp4 | snorlax seismictoss 1hp", 1.0 / 3),
    SearchCase("starmie seismictoss 101hp slp5 | snorlax seismictoss 1hp", 1.0 / 2),
    SearchCase(
        "starmie seismictoss 101hp slp6 | snorlax seismictoss 1hp", 1.0, error=0.0
    ),
)

ALL_CASES: tuple[SearchCase, ...] = CONFUSION_DURATION_CASES + SLEEP_CASES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m oak.scripts.search_test",
        description="Verify MCTS empirical values on known confusion/sleep positions.",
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
        default="exp3-1.0-0.1",
        help="Bandit algorithm and parameters (default: exp3-1.0-0.1)",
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
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for reproducibility",
    )
    return parser


def run_case(
    case: SearchCase,
    args: argparse.Namespace,
    rng: random.Random,
    ev: oak.search.Eval,
    bandit: oak.search.Bandit,
    budget: oak.search.Budget,
    search_options: oak.search.Options,
) -> None:
    battle, durations, _ = oak.parse_battle(case.position, rng.getrandbits(64))
    p1_cache = None
    p2_cache = None
    if ev.is_network():
        cache_pool = oak.search.CachePool()
        p1_cache = cache_pool.get(ev, battle.side(0), False)
        p2_cache = cache_pool.get(ev, battle.side(1), False)

    heap = oak.search.parse_heap(bandit)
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
        seed=rng.getrandbits(64),
    )
    if abs(output.empirical_value - case.expected) > case.error:
        print(case.position, file=sys.stderr)
        print(
            f"value: {output.empirical_value} - expected: {case.expected}",
            file=sys.stderr,
        )
        raise AssertionError(
            f"search_test failed for {case.position!r}: "
            f"got {output.empirical_value}, expected {case.expected} +/- {case.error}"
        )


def run_tests(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    ev = oak.search.parse_eval(args.eval, args.quantize)
    bandit = build_bandit(args.bandit, args.matrix_ucb)
    budget = oak.search.parse_budget(args.budget)
    search_options = oak.search.parse_options(args.options)

    for case in ALL_CASES:
        run_case(case, args, rng, ev, bandit, budget, search_options)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_tests(args)
    print("All tests passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
