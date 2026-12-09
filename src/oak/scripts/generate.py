"""Self-play battle data generator backed by oak / oak.search.mcts / oak.train."""

from __future__ import annotations

import argparse
import datetime
import os
import random
import threading
import time

import oak
import oak.search
import oak.train

from ._common import (
    AtomicCounter,
    JointValueHistory,
    TeamProvider,
    build_bandit,
    endless_battle_check,
    flush_buffer,
    sample_policy,
    signal_handlers,
    wait_if_suspended,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate self-play training data (.battle.data).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--seed", type=int, default=None, help="Global program seed")
    parser.add_argument(
        "--dir", dest="working_dir", type=str, default=None, help="Save directory"
    )
    default_threads = max(1, (os.cpu_count() or 2) - 1)
    parser.add_argument(
        "--threads",
        type=int,
        default=default_threads,
        help="Number of parallel self-play games to run",
    )
    parser.add_argument(
        "--max-battles",
        type=int,
        default=1 << 25,
        help="Number of valid self-play games before program termination (0 = infinite)",
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=8,
        help="Size of battle buffer (MB) before write",
    )
    parser.add_argument(
        "--print-interval",
        type=int,
        default=30,
        help="Number of seconds between status prints",
    )
    parser.add_argument(
        "--debug-print",
        type=str,
        default="false",
        help="Accepted for CLI compatibility",
    )
    parser.add_argument(
        "--fast-search-prob",
        type=float,
        default=0.0,
        help="Probability a search with only fast-budget is used",
    )
    parser.add_argument(
        "--max-battle-length",
        type=int,
        default=-1,
        help="Battles exceeding this many updates are dropped",
    )
    parser.add_argument(
        "--cache-pool",
        action="store_true",
        help="Use a shared cache pool - not appropriate for RL but faster otherwise.",
    )
    parser.add_argument(
        "--teams", dest="teams_path", type=str, default="", help="Path to teams file"
    )

    # Agent args
    parser.add_argument(
        "--budget", type=str, required=True, help="Search budget, e.g. 1024/100ms/8s"
    )
    parser.add_argument(
        "--bandit", type=str, required=True, help="Bandit algorithm and parameters"
    )
    parser.add_argument(
        "--eval", type=str, required=True, help="Eval mc/fp/<network-path>"
    )
    parser.add_argument("--matrix-ucb", type=str, default=None, help="MatrixUCB spec")
    parser.add_argument(
        "--options",
        type=str,
        default=None,
        help="Runtime search options DEPTH-ROLLOUT-TEMP",
    )
    parser.add_argument(
        "--quantize", action="store_true", help="Use quantized main subnet"
    )

    parser.add_argument("--policy-mode", type=str, required=True, help="Policy mode")
    parser.add_argument(
        "--policy-temp",
        type=float,
        default=1.0,
        help="P-norm just before clipping/sampling",
    )
    parser.add_argument(
        "--policy-min", type=float, default=0.0, help="Probs below this will be zeroed"
    )

    parser.add_argument(
        "--fast-budget", type=str, default=None, help="Fast search budget"
    )
    parser.add_argument(
        "--fast-bandit", type=str, default=None, help="Accepted for CLI compatibility"
    )
    parser.add_argument(
        "--fast-eval", type=str, default=None, help="Accepted for CLI compatibility"
    )
    parser.add_argument(
        "--fast-matrix-ucb",
        type=str,
        default=None,
        help="Accepted for CLI compatibility",
    )
    parser.add_argument(
        "--fast-options", type=str, default=None, help="Accepted for CLI compatibility"
    )
    parser.add_argument(
        "--fast-quantize", action="store_true", help="Accepted for CLI compatibility"
    )
    parser.add_argument(
        "--fast-policy-mode", type=str, default=None, help="Fast policy mode"
    )
    parser.add_argument(
        "--fast-policy-temp",
        type=float,
        default=1.0,
        help="Accepted for CLI compatibility",
    )
    parser.add_argument(
        "--fast-policy-min",
        type=float,
        default=0.0,
        help="Accepted for CLI compatibility",
    )

    parser.add_argument(
        "--t1-budget", type=str, default=None, help="Accepted for CLI compatibility"
    )
    parser.add_argument(
        "--t1-bandit", type=str, default=None, help="Accepted for CLI compatibility"
    )
    parser.add_argument(
        "--t1-eval", type=str, default=None, help="Accepted for CLI compatibility"
    )
    parser.add_argument(
        "--t1-matrix-ucb", type=str, default=None, help="Accepted for CLI compatibility"
    )
    parser.add_argument(
        "--t1-options", type=str, default=None, help="Accepted for CLI compatibility"
    )
    parser.add_argument(
        "--t1-quantize", action="store_true", help="Accepted for CLI compatibility"
    )

    parser.add_argument(
        "--forfeit-value", type=float, default=0.0, help="Adjudication logit threshold"
    )
    parser.add_argument(
        "--forfeit-n", type=int, default=1, help="Min consecutive turns to adjudicate"
    )

    # Accepted for rl.py compatibility; team-building is out of scope.
    parser.add_argument("--max-pokemon", type=int, default=6)
    parser.add_argument("--team-modify-prob", type=float, default=0.0)
    parser.add_argument("--pokemon-delete-prob", type=float, default=0.0)
    parser.add_argument("--move-delete-prob", type=float, default=0.0)
    parser.add_argument("--battle-skip-prob", type=float, default=0.0)
    parser.add_argument("--build-network-path", type=str, default="")
    parser.add_argument("--max-build-traj", type=int, default=1 << 10)
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if (
        args.team_modify_prob > 0.0
        or args.pokemon_delete_prob > 0.0
        or args.move_delete_prob > 0.0
        or args.battle_skip_prob > 0.0
        or args.max_pokemon != 6
    ):
        raise ValueError("Team building is out of scope for Python generate.")
    if args.threads < 1:
        raise ValueError("--threads must be >= 1")
    if args.buffer_size < 1:
        raise ValueError("--buffer-size must be >= 1")


def _worker(
    worker_id: int,
    thread_seed: int,
    args: argparse.Namespace,
    provider: TeamProvider,
    cache_pool: oak.search.CachePool,
    buffer_counter: AtomicCounter,
    battle_counter: AtomicCounter,
    frame_counter: AtomicCounter,
    battle_lengths: list[int],
    terminated: threading.Event,
    suspended: threading.Event,
) -> None:
    rng = random.Random(thread_seed)
    target_bytes = args.buffer_size << 20
    buffer_capacity = (args.buffer_size + 1) << 20
    battle_buffer = oak.train.BattleFrameBuffer(buffer_capacity)

    bandit = build_bandit(args.bandit, args.matrix_ucb)
    main_budget = oak.search.parse_budget(args.budget)
    fast_budget = oak.search.parse_budget(args.fast_budget)
    live_options = oak.search.parse_options(args.options or "")

    try:
        while not terminated.is_set():
            p1_team = provider.sample_team(rng)
            p2_team = provider.sample_team(rng)
            if endless_battle_check(p1_team, p2_team):
                print("EBC check failed. Continuing.", flush=True)
                continue

            battle = oak.battle(p1_team, p2_team, rng.getrandbits(64))
            durations = oak.Durations()
            result = oak.update(battle, durations, 0, 0)

            # TODO: os.stat mtime caching could avoid redundant reloads if ever needed.
            ev = oak.search.parse_eval(args.eval, args.quantize)
            p1_cache = cache_pool.get(ev, battle.side(0), args.cache_pool)
            p2_cache = cache_pool.get(ev, battle.side(1), args.cache_pool)

            heap = oak.search.parse_heap(bandit)
            frames = oak.train.CompressedFrames(battle)
            use_adjudication = args.forfeit_n > 0 and args.forfeit_value != 0.0
            adjudicator = JointValueHistory() if use_adjudication else None
            adjudicated = False
            adj_result: int | None = None

            cur_len = 0
            battle_lengths[worker_id] = 0
            dropped = False

            while oak.result_type(result) == oak.RESULT_NONE:
                if args.max_battle_length >= 1 and cur_len >= args.max_battle_length:
                    print("Max episode length exceeded", flush=True)
                    dropped = True
                    break

                if suspended.is_set():
                    wait_if_suspended(terminated, suspended)
                if terminated.is_set():
                    flush_buffer(battle_buffer, args.working_dir, buffer_counter)
                    return

                use_fast = (
                    args.fast_search_prob > 0.0 and rng.random() < args.fast_search_prob
                )
                budget = fast_budget if use_fast else main_budget
                policy_mode = (
                    (args.fast_policy_mode or args.policy_mode)
                    if use_fast
                    else args.policy_mode
                )

                output = oak.search.run(
                    battle,
                    durations,
                    budget,
                    bandit,
                    heap,
                    ev,
                    options=live_options,
                    p1_cache=p1_cache,
                    p2_cache=p2_cache,
                    seed=rng.getrandbits(64),
                    reset_heap=True,
                )

                if adjudicator is not None:
                    adjudicator.update(output, policy_mode, output, policy_mode)
                    adj_result = adjudicator.check_for_consensus(
                        args.forfeit_n, args.forfeit_value
                    )
                    if adj_result is not None:
                        adjudicated = True
                        break

                p1_choice = oak.search.sample_choice(
                    output.p1,
                    policy_mode,
                    args.policy_temp,
                    args.policy_min,
                    rng.getrandbits(64),
                )
                p2_choice = oak.search.sample_choice(
                    output.p2,
                    policy_mode,
                    args.policy_temp,
                    args.policy_min,
                    rng.getrandbits(64),
                )
                frames.add_update(output, p1_choice, p2_choice)

                result = oak.update(battle, durations, p1_choice, p2_choice)

                cur_len += 1
                battle_lengths[worker_id] = cur_len

            if dropped:
                continue

            if adjudicated and adj_result is not None:
                result = oak.make_result(adj_result)

            frames.set_result(result)
            battle_buffer.write(frames)
            frame_counter.add(len(frames))
            completed = battle_counter.add(1)
            if args.max_battles > 0 and completed >= args.max_battles:
                terminated.set()
            if battle_buffer.size >= target_bytes:
                flush_buffer(battle_buffer, args.working_dir, buffer_counter)
    finally:
        flush_buffer(battle_buffer, args.working_dir, buffer_counter)


def _print_loop(
    args: argparse.Namespace,
    battle_counter: AtomicCounter,
    frame_counter: AtomicCounter,
    battle_lengths: list[int],
    terminated: threading.Event,
    suspended: threading.Event,
) -> None:
    frames_done = 0
    battles_done = 0
    interval = max(1, args.print_interval)
    while not terminated.is_set():
        wait_if_suspended(terminated, suspended)
        if terminated.wait(interval):
            return
        frames_now = frame_counter.value
        battles_now = battle_counter.value
        print(f"{(frames_now - frames_done) / float(interval)} frames/sec.")
        print(f"{(battles_now - battles_done) / float(interval)} episodes/sec.")
        if args.max_battles > 0:
            print(f"progress: {battles_now / args.max_battles * 100.0}%")
        frames_done = frames_now
        battles_done = battles_now
        lengths_str = " ".join(str(x) for x in battle_lengths)
        print(f"Episode Lengths: {lengths_str}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(args)

    if args.seed is None:
        args.seed = random.SystemRandom().getrandbits(64)
    if args.working_dir is None:
        args.working_dir = datetime.datetime.now().strftime(
            "generate-%Y-%m-%d-%H:%M:%S"
        )
    if args.t1_budget is None:
        args.t1_budget = args.budget
    if args.fast_budget is None:
        args.fast_budget = args.budget

    os.makedirs(args.working_dir, exist_ok=False)
    print(f"Created directory {args.working_dir}", flush=True)
    oak.util.save_args(args, args.working_dir)

    provider = TeamProvider(args.teams_path)
    cache_pool = oak.search.CachePool()

    terminated = threading.Event()
    suspended = threading.Event()
    buffer_counter = AtomicCounter(0)
    battle_counter = AtomicCounter(0)
    frame_counter = AtomicCounter(0)
    battle_lengths = [0] * args.threads

    master_rng = random.Random(args.seed)
    thread_seeds = [master_rng.getrandbits(64) for _ in range(args.threads)]

    with signal_handlers(
        terminated, suspended, suspend_msg="Suspended. Ctrl + Z to resume.\n"
    ):
        workers = [
            threading.Thread(
                target=_worker,
                args=(
                    t,
                    thread_seeds[t],
                    args,
                    provider,
                    cache_pool,
                    buffer_counter,
                    battle_counter,
                    frame_counter,
                    battle_lengths,
                    terminated,
                    suspended,
                ),
            )
            for t in range(args.threads)
        ]
        printer = threading.Thread(
            target=_print_loop,
            args=(
                args,
                battle_counter,
                frame_counter,
                battle_lengths,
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

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
