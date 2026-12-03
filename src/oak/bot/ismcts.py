"""IS-MCTS engine for the unified Showdown / pkmn.bot driver (oak.bot.bot)."""

from __future__ import annotations

import asyncio
import os
import random
import time

import numpy as np
import oak.search
import oak.showdown

from .search import Policy, SearchConfig, Selection, choose, thread_eval

_PROGRESS_TAGS = frozenset(
    {"move", "switch", "drag", "cant", "faint", "turn", "upkeep", "win", "tie"}
)


def add_args(ap) -> None:
    ap.add_argument(
        "--predictor-teams",
        type=str,
        required=True,
        help="The pool the foe's team is guessed from (e.g. ~/teams1500)",
    )
    ap.add_argument(
        "--predictor-ratio",
        type=float,
        default=0.1,
        help="The pool's last team's prior over its first's (rank decay; 1 is uniform)",
    )
    ap.add_argument(
        "--budget",
        type=str,
        default="1000ms",
        help="Search budget per world: iterations (4096) or time (1000ms)",
    )
    ap.add_argument(
        "--eval",
        type=str,
        default=None,
        help="Eval: a .battle.net path for a network, mc, or None (fp) for PokeEngine",
    )
    ap.add_argument(
        "--quantize",
        action="store_true",
        help="Quantize the network eval and its side caches",
    )
    ap.add_argument(
        "--bandit", type=str, default="ucb-1.0", help="Oak bandit algorithm"
    )
    ap.add_argument(
        "--matrix-ucb",
        type=str,
        default="",
        help="Matrix UCB C-INTERVAL-GROW, e.g. 1.0-1-1. Requires network eval",
    )
    ap.add_argument(
        "--our-types",
        "--p1-types",
        dest="our_types",
        type=int,
        default=1,
        help="Our types: our real team, then guesses at what the foe could think we have",
    )
    ap.add_argument(
        "--foe-types",
        "--p2-types",
        dest="foe_types",
        type=int,
        default=1,
        help="Guesses at the foe's team (sampled from the pool by prior; repeats merge)",
    )
    ap.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Search worker threads (default: our_types * foe_types)",
    )
    ap.add_argument(
        "--policy",
        type=str,
        default=Policy.bayesian_nash.name,
        choices=[e.name for e in Policy],
    )
    ap.add_argument(
        "--selection",
        type=str,
        default=Selection.sample.name,
        choices=[e.name for e in Selection],
    )
    ap.add_argument("--policy-min", type=float, default=0.0)
    ap.add_argument(
        "--policy-min-uniform",
        action="store_true",
        help="--policy-min is in units of uniform (1/k): 1 drops less-than-uniform actions",
    )
    ap.add_argument("--policy-temp", type=float, default=1.0)
    ap.add_argument(
        "--skip-bayes",
        action="store_true",
        help="Skip the Bayes-Nash solve (then --policy can't be bayesian_nash)",
    )
    ap.add_argument(
        "--skip-monochoice",
        action="store_true",
        help="Do not search if only one action is possible",
    )
    ap.add_argument(
        "--no-side-cache",
        action="store_true",
        help="Don't precompute network side caches (they are kept per game and shared)",
    )
    ap.add_argument(
        "--opponent-budget",
        action="append",
        default=[],
        metavar="NAME=BUDGET",
        help="A different budget against an opponent (repeatable), e.g. cocoa=1000ms",
    )


class Engine:
    """Process-wide IS-MCTS state: predictor pool, search config, and eval."""

    def __init__(self, args) -> None:
        if not (0 < args.predictor_ratio <= 1):
            raise ValueError("--predictor-ratio must be in (0, 1]")
        policy = Policy[args.policy]
        if args.skip_bayes and policy == Policy.bayesian_nash:
            raise ValueError("--skip-bayes with --policy bayesian_nash")

        our_types = max(1, args.our_types)
        foe_types = max(1, args.foe_types)
        side_cache = not args.no_side_cache and args.eval not in (
            None,
            "fp",
            "mc",
            "montecarlo",
        )
        if side_cache and not oak.search.side_cache_thread_safe:
            raise SystemExit(
                "oak's side caches aren't thread safe: use --no-side-cache"
            )

        self.cfg = SearchConfig(
            budget=args.budget,
            eval=args.eval,
            quantize=args.quantize,
            bandit=args.bandit,
            matrix_ucb=args.matrix_ucb,
            our_types=our_types,
            foe_types=foe_types,
            parallelism=args.threads or our_types * foe_types,
            policy=policy,
            selection=Selection[args.selection],
            policy_min=args.policy_min,
            policy_temp=args.policy_temp,
            policy_min_uniform=args.policy_min_uniform,
            skip_bayes=args.skip_bayes,
            side_cache=side_cache,
        )
        self.skip_monochoice = args.skip_monochoice
        self.opponent_budget: dict[str, str] = {}
        for item in args.opponent_budget:
            name, _, budget = item.partition("=")
            if not budget:
                raise ValueError(f"--opponent-budget wants NAME=BUDGET, got {item}")
            self.opponent_budget[name.strip().lower()] = budget
        self.predictor_teams = os.path.expanduser(args.predictor_teams)
        self.pool = oak.showdown.Pool(self.predictor_teams, args.predictor_ratio)
        self.rng = random.Random(args.seed)
        thread_eval(self.cfg.eval, self.cfg.quantize)  # load the net up front

    def start_loop(self) -> None:
        pass

    def header_fields(self) -> dict:
        return {
            "engine": "ismcts",
            "eval": self.cfg.eval or "fp",
            "budget": self.cfg.budget,
        }

    def summary(self) -> str:
        return (
            f"ismcts eval={self.cfg.eval or 'fp'} budget={self.cfg.budget} "
            f"types={self.cfg.our_types}x{self.cfg.foe_types} "
            f"policy={self.cfg.policy.name} ({len(self.pool)} predictor teams)"
        )

    def new_battle(self, room: str, foe: str | None, game: int) -> "BattleEngine":
        budget = self.opponent_budget.get((foe or "").strip().lower())
        return BattleEngine(self, room, budget)


class BattleEngine:
    """Per-battle IS-MCTS state: oak.showdown.Client + side CachePool."""

    def __init__(self, engine: Engine, room: str, budget: str | None) -> None:
        self.engine = engine
        self.room = room
        self.budget = budget
        self.client = oak.showdown.Client()
        self.caches = oak.search.CachePool() if engine.cfg.side_cache else None
        self.sent: int | None = None

    def before_feed(
        self, lines: list[str], *, has_request: bool, has_error: bool
    ) -> None:
        """Commits our previous choice to bookkeeping once the server accepts it."""
        if self.sent is None:
            return
        if has_error:
            self.sent = None
            return
        progressed = has_request
        if not progressed:
            for line in lines:
                if line.startswith("|"):
                    tag = line.split("|", 2)[1]
                    if tag in _PROGRESS_TAGS or tag.startswith("-"):
                        progressed = True
                        break
        if progressed:
            self.client.choose(self.sent)
            self.sent = None

    def feed(self, text: str) -> list[str]:
        self.client.feed(text)
        return list(self.client.unknown())

    def commit_choice(self, i: int) -> None:
        # Defer client.choose(i) until the next non-|error| room message.
        self.sent = i

    async def decide(self, request_json: str, req: dict, *, is_alive) -> dict | None:
        if not self.client.request(request_json):
            return None
        if self.client.n == 1 and self.engine.skip_monochoice:
            self.sent = 0
            return {"mono": True, "cmd": self.client.choice(0)}
        tic = time.monotonic()
        i, w, search = await asyncio.to_thread(
            choose,
            self.client,
            self.engine.pool,
            self.caches,
            self.engine.rng,
            self.engine.cfg,
            self.budget,
        )
        if not is_alive():
            return None
        elapsed = round(time.monotonic() - tic, 2)
        n = self.client.n
        cmds = [self.client.choice(k) for k in range(n)]
        logp = np.log(np.maximum(w, 1e-12)).tolist()
        return {
            "cmds": cmds,
            "logp": logp,
            "used": w.tolist(),
            "revealed": [bool(self.client.revealed(k)) for k in range(n)],
            "pick": int(i),
            "p_win": round(float(search.our_value()), 4),
            "tokens": None,
            "extra": {
                "search_s": elapsed,
                "iterations": search.total_iterations(),
                "worlds": len(search.outputs),
                "matches": search.matches,
            },
            "log_line": f"{cmds[i].split('|')[0]} ({elapsed:.2f}s; {search.summary()})",
        }
