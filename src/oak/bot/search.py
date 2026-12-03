"""IS-MCTS over determinized worlds (safari's src/search.py on oak.showdown).

Per decision of ours:

1. Types. The foe's: --foe-types guesses from the pool (oak.showdown.Sampler,
   drawn by the pool's prior; repeats merge, their weights added). Ours: our
   real team, then --our-types - 1 guesses at what the foe could think we
   have (World.own). Weights are uniform over the draws.
2. Worlds. One per (our type, foe type): the bookkeeping with the foe's
   type filled in (Sampler.world: the foe's HP estimated from what we saw,
   hidden variables randomized), our side swapped for our type's.
3. Searches. One oak.search.run per world, the full budget each, on a shared
   thread pool (the search releases the GIL), with side caches from the
   game's oak.search.CachePool.
4. Combine. Each type's empirical/nash/prior policy, weighted by the other
   player's types; and the Bayes-Nash solve over the worlds' empirical
   matrices (bayes_nash.Solver: softmax policy gradient, 10000 iterations).
5. Act. Our real type's policy (--policy), process_policy(min, temp),
   mapped onto Showdown's options (Client.engine_choices), sampled or argmax.

Sides are absolute, as libpkmn's: when we are p2, our types are the grid's
columns.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np
import oak
import oak.search
import oak.showdown

from . import bayes_nash

logger = logging.getLogger(__name__)


class Policy(Enum):
    bayesian_nash = auto()
    empirical = auto()
    nash = auto()
    prior = auto()
    argmax = auto()


class Selection(Enum):
    sample = auto()
    argmax = auto()


@dataclass
class SearchConfig:
    budget: str = "1000ms"
    eval: str | None = None
    quantize: bool = False
    bandit: str = "ucb-1.0"
    matrix_ucb: str = ""
    our_types: int = 1
    foe_types: int = 1
    parallelism: int = 1
    policy: Policy = Policy.bayesian_nash
    selection: Selection = Selection.sample
    policy_min: float = 0.0
    policy_temp: float = 1.0
    policy_min_uniform: bool = False
    skip_bayes: bool = False
    side_cache: bool = True


# one pool for every search, so --threads caps the total even when several
# battles search at once
_executor: ThreadPoolExecutor | None = None
_executor_lock = threading.Lock()
_local = threading.local()


def _get_executor(parallelism: int) -> ThreadPoolExecutor:
    global _executor
    if _executor is None:
        with _executor_lock:
            if _executor is None:
                _executor = ThreadPoolExecutor(max_workers=max(1, parallelism))
    return _executor


def thread_eval(eval_spec: str | None, quantize: bool = False) -> oak.search.Eval:
    """This thread's eval: each search thread parses its own, as oak's vs.cc."""
    key = (eval_spec or "fp", quantize)
    if (
        getattr(_local, "eval_key", None) != key
        or getattr(_local, "eval", None) is None
    ):
        _local.eval = oak.search.parse_eval(key[0], key[1])
        _local.eval_key = key
    return _local.eval


def process_policy(policy, min_val=0.0, temp=1.0) -> np.ndarray:
    x = np.asarray(policy, dtype=float)
    if temp != 1.0:
        x = x**temp
        s = x.sum()
        if s:
            x /= s
    if min_val > 0.0:
        x = np.where(x >= min_val, x, 0.0)
        s = x.sum()
        if s:
            x /= s
    return x


def parse_matrix_ucb(bandit: oak.search.Bandit, s: str) -> oak.search.MatrixUCB:
    """C-INTERVAL-GROW, as oak's Search::Parse::matrix_ucb (minus discretize)."""
    split = s.split("-")
    assert len(split) >= 3, "matrix-ucb: C-INTERVAL-GROW"
    return oak.search.MatrixUCB(bandit, float(split[0]), int(split[1]), int(split[2]))


def output_to_dict(output: oak.search.Output) -> dict:
    """An oak.search.Output as plain data (for logging, and later vis/replay)."""
    out = {
        "m": output.p1.k,
        "n": output.p2.k,
        "iterations": output.iterations,
        "initial_value": output.initial_value,
        "empirical_value": output.empirical_value,
        "nash_value": output.nash_value,
        "visit_matrix": output.visit_matrix,
        "value_matrix": output.value_matrix,
        "empirical_matrix": output.empirical_matrix,
    }
    for prefix, side in (("p1", output.p1), ("p2", output.p2)):
        out[f"{prefix}_choices"] = list(side.choices)
        out[f"{prefix}_logit"] = list(side.logit)
        out[f"{prefix}_prior"] = list(side.prior)
        out[f"{prefix}_empirical"] = list(side.empirical)
        out[f"{prefix}_nash"] = list(side.nash)
    return out


def search_cell(battle, durations, caches, budget: str, cfg: SearchConfig) -> dict:
    start = time.perf_counter()
    bandit = oak.search.parse_bandit(cfg.bandit)
    if cfg.matrix_ucb:
        bandit = parse_matrix_ucb(bandit, cfg.matrix_ucb)
        heap = oak.search.MatrixUCBNode()
    else:
        heap = oak.search.Node()
    kwargs = {}
    if caches is not None:
        kwargs = {"p1_cache": caches[0], "p2_cache": caches[1]}
    output = oak.search.run(
        battle,
        durations,
        oak.search.parse_budget(budget),
        bandit,
        heap,
        thread_eval(cfg.eval, cfg.quantize),
        **kwargs,
    )
    out = output_to_dict(output)
    out["duration"] = int((time.perf_counter() - start) * 1000)
    return out


class Types:
    """One player's types: what each is (a label for logs), its weight, and
    its strategies (per Policy, over that player's choices in its worlds)."""

    def __init__(self, labels: list[str], weights: list[float]) -> None:
        total = sum(weights)
        self.n = len(labels)
        self.labels = labels
        self.omega = [w / total for w in weights]
        self.strategies = [{p: [0.0] * 9 for p in Policy} for _ in range(self.n)]


def _draw(draw, n: int, rng: random.Random):
    """n draws of `draw(seed)` (oak.showdown Guesses), repeats merged."""
    guesses, weights, index = [], [], {}
    for _ in range(n):
        g = draw(rng.getrandbits(64))
        key = tuple((species, level, tuple(moves)) for species, level, moves in g.sets)
        if key in index:
            weights[index[key]] += 1
            continue
        index[key] = len(guesses)
        guesses.append(g)
        weights.append(1)
    return guesses, weights


def _label(g) -> str:
    return g.source + (f" {g.team}" if g.team is not None else "")


class Search:
    """The worlds, searches and solve for one decision of `client`'s."""

    def __init__(
        self,
        client: oak.showdown.Client,
        pool: oak.showdown.Pool,
        caches: oak.search.CachePool | None,
        rng: random.Random,
        cfg: SearchConfig,
        budget: str | None = None,
    ) -> None:
        self.client = client
        self.cfg = cfg
        self.us = client.viewer
        self.budget = budget or cfg.budget
        sampler = oak.showdown.Sampler(pool, client)
        self.matches = sampler.matches()

        foe, foe_w = _draw(sampler.guess, cfg.foe_types, rng)
        worlds = [sampler.world(g, rng.getrandbits(64)) for g in foe]
        ours, ours_w = [None], [1]
        if cfg.our_types > 1:
            own = worlds[0].own(pool)
            more, more_w = _draw(own.guess, cfg.our_types - 1, rng)
            ours += more
            ours_w += more_w
        self.ours = Types(["real"] + [_label(g) for g in ours[1:]], ours_w)
        self.foe = Types([_label(g) for g in foe], foe_w)

        # the grid by absolute side: rows p1's types, columns p2's
        self.p1, self.p2 = (
            (self.ours, self.foe) if self.us == 0 else (self.foe, self.ours)
        )
        self.durations = worlds[0].durations
        self.battles: dict[tuple[int, int], oak.Battle] = {}
        for i in range(self.ours.n):
            owns = None
            for j, w in enumerate(worlds):
                if i == 0:
                    b = w.battle
                else:
                    owns = w.own(pool)
                    b = owns.battle(ours[i])
                self.battles[self.cell(i, j)] = b
        self.caches = {}
        if caches is not None:
            ev = thread_eval(cfg.eval, cfg.quantize)
            for pair, b in self.battles.items():
                self.caches[pair] = (
                    caches.get(ev, b.side(0), True),
                    caches.get(ev, b.side(1), True),
                )
        self.outputs: dict[tuple[int, int], dict] = {}

    def cell(self, ours: int, foe: int) -> tuple[int, int]:
        """The grid cell (p1 type, p2 type) of our type `ours` and the foe's `foe`."""
        return (ours, foe) if self.us == 0 else (foe, ours)

    def indices(self):
        return [(i, j) for i in range(self.p1.n) for j in range(self.p2.n)]

    def run(self) -> None:
        start = time.perf_counter()
        ex = _get_executor(self.cfg.parallelism)
        futures = {
            ex.submit(
                search_cell,
                self.battles[pair],
                self.durations,
                self.caches.get(pair),
                self.budget,
                self.cfg,
            ): pair
            for pair in self.indices()
        }
        for future, pair in futures.items():
            self.outputs[pair] = future.result()
        logger.debug(
            f"oak.search.run: {len(futures)} world(s) (max_workers={self.cfg.parallelism}, "
            f"budget={self.budget}) took {time.perf_counter() - start:.3f}s wall-clock"
        )

        # each type's choices are the same across the other player's types
        for i, j in self.indices():
            if self.outputs[(i, j)]["p1_choices"][: self.outputs[(i, j)]["m"]] != (
                self.outputs[(i, 0)]["p1_choices"][: self.outputs[(i, 0)]["m"]]
            ):
                logger.warning(f"p1's choices differ at ({i},{j}) and ({i},0)")
            if self.outputs[(i, j)]["p2_choices"][: self.outputs[(i, j)]["n"]] != (
                self.outputs[(0, j)]["p2_choices"][: self.outputs[(0, j)]["n"]]
            ):
                logger.warning(f"p2's choices differ at ({i},{j}) and (0,{j})")
        self.p1_actions = [self.outputs[(i, 0)]["m"] for i in range(self.p1.n)]
        self.p2_actions = [self.outputs[(0, j)]["n"] for j in range(self.p2.n)]

        for t1, t2 in self.indices():
            output = self.outputs[(t1, t2)]
            s1 = self.p1.strategies[t1]
            s2 = self.p2.strategies[t2]
            o1 = self.p1.omega[t1]
            o2 = self.p2.omega[t2]
            for p in (Policy.empirical, Policy.nash, Policy.prior):
                for i in range(9):
                    s1[p][i] += o2 * output[f"p1_{p.name}"][i]
                    s2[p][i] += o1 * output[f"p2_{p.name}"][i]
            for strategy, prefix, weight in ((s1, "p1", o2), (s2, "p2", o1)):
                s = output[f"{prefix}_empirical"]
                best = max(range(len(s)), key=s.__getitem__)
                strategy[Policy.argmax][best] += weight

    def solve(self) -> None:
        if self.cfg.skip_bayes:
            return
        p1 = bayes_nash.Player(self.p1_actions, self.p1.omega)
        p2 = bayes_nash.Player(self.p2_actions, self.p2.omega)
        matrices = {}
        for i, j in self.indices():
            out = self.outputs[(i, j)]
            matrices[(i, j)] = np.asarray(out["empirical_matrix"])[
                : self.p1_actions[i], : self.p2_actions[j]
            ]
        start = time.perf_counter()
        p1_avg, p2_avg, _, _ = bayes_nash.Solver(p1, p2, matrices).run(10000, 1.0, 1.0)
        logger.debug(
            f"bayes_nash: {self.p1.n}x{self.p2.n} types took {time.perf_counter() - start:.3f}s"
        )
        for t in range(self.p1.n):
            for i in range(self.p1_actions[t]):
                self.p1.strategies[t][Policy.bayesian_nash][i] = p1_avg[t, i]
        for t in range(self.p2.n):
            for i in range(self.p2_actions[t]):
                self.p2.strategies[t][Policy.bayesian_nash][i] = p2_avg[t, i]

    def option_weights(self) -> np.ndarray:
        """Our real type's policy (--policy, processed) over the client's
        options. An option the world doesn't allow gets 0; options libpkmn
        plays the same (Fight's) share their choice's weight with the first."""
        prefix = "p1" if self.us == 0 else "p2"
        cell = self.cell(0, 0)
        out = self.outputs[cell]
        k = out["m"] if self.us == 0 else out["n"]
        choices = out[f"{prefix}_choices"][:k]
        policy = np.asarray(self.ours.strategies[0][self.cfg.policy][:k], dtype=float)
        mapped = self.client.engine_choices(self.battles[cell])
        options = self.client.options
        w = np.zeros(self.client.n)
        taken = set()
        # Prefer exact matches (e.g. under maybeLocked, assign the binding
        # move's weight to its own slot rather than the first fallback slot).
        for exact in (True, False):
            for i, c in enumerate(mapped):
                if exact != (c == options[i]):
                    continue
                if c >= 0 and c in choices and c not in taken:
                    w[i] = policy[choices.index(c)]
                    taken.add(c)
        # --policy-min and --policy-temp act on the options Showdown offers: a
        # world can allow choices Showdown doesn't (a switch while trapped), and
        # their weight would otherwise push every offered option under the min
        if w.sum() > 0:
            n = len(taken)
            w = process_policy(
                w / w.sum(),
                (
                    self.cfg.policy_min / n * (1 - 1e-6)
                    if self.cfg.policy_min_uniform
                    else self.cfg.policy_min
                ),
                self.cfg.policy_temp,
            )
        if w.sum() <= 0:
            logger.warning(
                f"no option has weight: options {mapped}, search choices {choices}"
            )
            w = (
                np.array([1.0 if c >= 0 else 0.0 for c in mapped])
                if any(c >= 0 for c in mapped)
                else np.ones(len(w))
            )
        return w / w.sum()

    def our_value(self) -> float:
        out = self.outputs[self.cell(0, 0)]
        return out["empirical_value"] if self.us == 0 else 1.0 - out["empirical_value"]

    def total_iterations(self) -> int:
        return sum(o["iterations"] for o in self.outputs.values())

    def summary(self) -> str:
        return (
            f"{self.matches} pool teams fit; foe types {self.foe.labels}, ours {self.ours.labels}; "
            f"{len(self.outputs)} worlds, {self.total_iterations()} iterations; our value {self.our_value():.3f}"
        )


def choose(
    client: oak.showdown.Client,
    pool: oak.showdown.Pool,
    caches: oak.search.CachePool | None,
    rng: random.Random,
    cfg: SearchConfig,
    budget: str | None = None,
) -> tuple[int, np.ndarray, Search]:
    """One decision: the option of client's to play, its weights, and the search."""
    search = Search(client, pool, caches, rng, cfg, budget)
    search.run()
    search.solve()
    w = search.option_weights()
    if cfg.selection == Selection.sample:
        i = rng.choices(range(len(w)), weights=w, k=1)[0]
    else:
        i = int(np.argmax(w))
    return i, w, search
