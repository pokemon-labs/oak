"""Causal-net / rby5 / MMD search engine for the unified Showdown / pkmn.bot driver (oak.bot.bot)."""

from __future__ import annotations

import asyncio
import time
import traceback

import numpy as np


def used_probs(logp, temperature=1.0, greedy=False, top_k=0, ban=(), min_prob=0.0):
    """The probabilities a pick is drawn from, given the policy's
    log-probabilities over the legal choices [n]: one-hot on the best when
    greedy, else the softmax at `temperature` over the `top_k` best (0: all),
    the choices in `ban` left out, then those under `min_prob` / n set to 0
    and the rest renormalized (the best always kept; 0: none pruned)."""
    lp = np.array(logp, np.float64)
    for i in ban:
        if 0 <= i < len(lp):
            lp[i] = -np.inf
    if not np.isfinite(lp).any():
        raise ValueError("every choice banned")
    if greedy or temperature <= 0:
        w = np.zeros(len(lp))
        w[int(np.argmax(lp))] = 1.0
        return w
    if top_k:
        lp[np.argsort(-lp)[top_k:]] = -np.inf
    w = np.exp((lp - lp.max()) / temperature)
    w /= w.sum()
    if min_prob > 0:
        w[(w < min_prob / len(w)) & (w < w.max())] = 0.0
        w /= w.sum()
    return w


def repick(logp, rng, temperature=1.0, greedy=False, top_k=0, ban=(), min_prob=0.0):
    """A choice drawn from used_probs, and those probabilities."""
    w = used_probs(logp, temperature, greedy, top_k, ban, min_prob)
    return int(rng.choice(len(w), p=w)), w


def add_args(ap) -> None:
    ap.add_argument(
        "--ckpt", required=True, help="Policy checkpoint (.pt: causal/rby4 or rby5)"
    )
    ap.add_argument("--weights", default="ema", choices=["ema", "net"])
    ap.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="sampling temperature (0: greedy)",
    )
    ap.add_argument(
        "--min-prob",
        type=float,
        default=0.0,
        help="after the temperature, probabilities under this / the number of choices go to 0 "
        "and the rest renormalize (1: under uniform; 0: off)",
    )
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument(
        "--search-pool",
        default="",
        help="search with this team file as the history sampler's pool (none: no search)",
    )
    ap.add_argument(
        "--search-budget", type=int, default=128, help="rollouts per decision"
    )
    ap.add_argument(
        "--search-reps", type=int, default=2, help="rollouts per (world, choice)"
    )
    ap.add_argument(
        "--search-depth", type=int, default=10, help="turns before the leaf"
    )
    ap.add_argument(
        "--search-device",
        default=None,
        help="device for MMD search (default: cuda if available else cpu)",
    )
    ap.add_argument(
        "--search-joint",
        default="",
        choices=["", "per_type", "per_pair"],
        help="joint search mode (none: plain): --search-budget rollouts over "
        "--search-rounds rounds, --search-types a side",
    )
    ap.add_argument(
        "--search-types", type=int, default=3, help="the joint search's types a side"
    )
    ap.add_argument(
        "--search-rounds", type=int, default=4, help="the joint search's rounds"
    )


def _p_win(value) -> float:
    """P(win), a draw worth 1/2, from the (loss, draw, win) logits."""
    import torch

    p = torch.softmax(value.float(), -1)
    return float(p[2] + p[1] / 2)


class Engine:
    """Process-wide MMD / policy-net state (causal/rby4 or rby5): policy, optional Search, and lock."""

    def __init__(self, args) -> None:
        import torch

        from oak import env as oak_env
        from oak.nn import rby5 as rby5net

        self._torch = torch
        self._oak_env = oak_env
        self._rby5_safe_policy_probs = rby5net.safe_policy_probs
        self.args = args
        self.rng = np.random.default_rng(args.seed)

        torch.set_num_threads(args.threads)
        ck_meta = torch.load(
            args.ckpt, map_location="cpu", weights_only=False, mmap=True
        )
        self.is_rby5 = rby5net.is_rby5(ck_meta["config"]["size"])
        self.search = None
        self.search_device = args.search_device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        if self.is_rby5:
            self._make_actor = None
            self.policy = rby5net.load_net(args.ckpt, "cpu", args.weights)
            if args.search_pool:
                from oak.search.mmd.rby5 import Rby5Search
                from oak.search.mmd.solver import SearchConfig

                cfg = SearchConfig(
                    budget=args.search_budget,
                    reps=args.search_reps,
                    depth=args.search_depth,
                    joint=bool(args.search_joint),
                    joint_mode=args.search_joint or "per_type",
                    types_a=args.search_types,
                    types_b=args.search_types,
                    joint_budget=args.search_budget,
                    rounds=args.search_rounds,
                )
                self.search = Rby5Search(
                    rby5net.load_net(args.ckpt, self.search_device, args.weights),
                    [args.search_pool],
                    self.search_device,
                    cfg,
                    threads=args.threads,
                )
        else:
            from oak.eval.agents import load_policy
            from oak.nn.causal.actor import make_actor
            from oak.search.mmd.torch import Search, SearchConfig

            self._make_actor = make_actor
            self.policy = load_policy(args.ckpt, "cpu", args.weights)
            if args.search_pool:
                cfg = SearchConfig(
                    budget=args.search_budget,
                    reps=args.search_reps,
                    depth=args.search_depth,
                    joint=bool(args.search_joint),
                    joint_mode=args.search_joint or "per_type",
                    types_a=args.search_types,
                    types_b=args.search_types,
                    joint_budget=args.search_budget,
                    rounds=args.search_rounds,
                )
                self.search = Search(
                    load_policy(args.ckpt, self.search_device, args.weights),
                    [args.search_pool],
                    self.search_device,
                    cfg,
                    threads=args.threads,
                )
        self.search_lock: asyncio.Lock | None = None

    def start_loop(self) -> None:
        self.search_lock = asyncio.Lock()

    def header_fields(self) -> dict:
        return {
            "engine": "mmd",
            "arch": "rby5" if self.is_rby5 else "causal",
            "ckpt": self.args.ckpt,
        }

    def summary(self) -> str:
        a = self.args
        arch = "rby5" if self.is_rby5 else "causal"
        s = (
            f"mmd ({arch}) policy {a.ckpt} ({a.weights}), "
            f"temperature {a.temperature}, min prob {a.min_prob}"
        )
        if a.search_pool:
            s += (
                f"; search: pool {a.search_pool}, budget {a.search_budget}, "
                f"reps {a.search_reps}, depth {a.search_depth} on {self.search_device}"
            )
        return s

    def new_battle(self, room: str, foe: str | None, game: int) -> "BattleEngine":
        return BattleEngine(self, room, game)


class BattleEngine:
    """Per-battle MMD state: oak.env.Client + causal actor (or stateless rby5)."""

    def __init__(self, engine: Engine, room: str, game: int) -> None:
        self.engine = engine
        self.room = room
        self.game = game
        self.client = engine._oak_env.Client()
        self.actor = (
            None
            if engine.is_rby5
            else engine._make_actor(engine.policy, 1, "cpu", amp=False)
        )
        self._legal_actions: list[int] = []

    def before_feed(
        self, lines: list[str], *, has_request: bool, has_error: bool
    ) -> None:
        pass

    def feed(self, text: str) -> list[str]:
        self.client.feed(text)
        return list(self.client.unknown())

    def commit_choice(self, i: int) -> None:
        # The bookkeeping hears the choice sent, as in training.
        if self.engine.is_rby5:
            self.client.choose_action(self._legal_actions[i])
        else:
            self.client.choose(i)

    async def _decide_rby5(self, *, is_alive) -> dict | None:
        obs = self.client.rby5_obs()
        legal_actions = [int(a) for a in np.flatnonzero(obs["legal"][0])]
        self._legal_actions = legal_actions
        u8 = self.engine._torch.from_numpy(obs["u8"])
        i16 = self.engine._torch.from_numpy(obs["i16"])
        legal_t = self.engine._torch.from_numpy(obs["legal"])
        with self.engine._torch.no_grad():
            logits, value = self.engine.policy(u8, i16, legal_t, with_q=False)
            _, safe_lp, _ = self.engine._rby5_safe_policy_probs(logits, legal_t)
        net_lp_9 = safe_lp[0].cpu().numpy()
        lp = [float(net_lp_9[a]) for a in legal_actions]
        net_lp = list(lp)
        pick_dense = int(self.engine.rng.choice(len(legal_actions), p=used_probs(lp)))
        cmds = [self.client.choice_action(a) for a in legal_actions]
        cmd_to_dense = {self.client.choice(k): k for k in range(self.client.n)}
        revealed = [
            bool(self.client.revealed(cmd_to_dense[c])) if c in cmd_to_dense else True
            for c in cmds
        ]
        q, searched, search_error = None, None, None
        if self.engine.search is not None:
            try:
                tic = time.monotonic()
                assert self.engine.search_lock is not None
                async with self.engine.search_lock:
                    sp, qs, slp = await asyncio.to_thread(
                        self.engine.search.run_client,
                        self.client,
                    )
                if not is_alive():
                    return None
                slp_9 = slp[0].cpu().numpy()
                lp = [float(slp_9[a]) for a in legal_actions]
                q = [round(float(qs[0][a]), 4) for a in legal_actions]
                pick_dense = legal_actions.index(int(sp[0]))
                searched = round(time.monotonic() - tic, 2)
            except Exception as e:  # noqa: BLE001
                search_error = {
                    "error": "search",
                    "what": repr(e),
                    "trace": traceback.format_exc(),
                }
        t, floor = self.engine.args.temperature, self.engine.args.min_prob
        if t == 1 and floor <= 0:
            pick, used = pick_dense, used_probs(lp)
        else:
            pick, used = repick(lp, self.engine.rng, t, min_prob=floor)
        extra = {}
        if q is not None:
            extra = {
                "net_probs": [round(float(np.exp(x)), 4) for x in net_lp],
                "q": q,
                "search_s": searched,
            }
        return {
            "cmds": cmds,
            "logp": lp,
            "used": used.tolist(),
            "revealed": revealed,
            "pick": pick,
            "p_win": round(_p_win(value[0]), 4),
            "tokens": 0,
            "extra": extra,
            "search_error": search_error,
            "log_line": None,
        }

    async def decide(self, request_json: str, req: dict, *, is_alive) -> dict | None:
        if not self.client.request(request_json):
            return None  # a wait
        if self.client.n == 1:  # answered without the net, as in training
            return {"mono": True, "cmd": self.client.choose(0)}
        if self.engine.is_rby5:
            return await self._decide_rby5(is_alive=is_alive)
        d = self.client.take()
        obs = dict(
            d,
            battle=np.zeros(1, np.uint32),
            game=np.array([self.game], np.uint32),
            player=np.zeros(1, np.uint8),
        )
        with self.engine._torch.no_grad():
            picks, logp, value = self.actor.act(obs)
        n = self.client.n
        cmds = [self.client.choice(k) for k in range(n)]
        net_lp, q, searched = logp[0, :n].tolist(), None, None
        search_error = None
        if self.engine.search is not None:
            try:
                tic = time.monotonic()
                assert self.engine.search_lock is not None
                async with self.engine.search_lock:
                    sp, qs, slp = await asyncio.to_thread(
                        self.engine.search.run_client,
                        self.client,
                        self.actor,
                        0,
                        obs,
                        logp,
                    )
                if not is_alive():
                    return None
                picks, logp, q = sp, slp, [round(float(x), 4) for x in qs[0]]
                searched = round(time.monotonic() - tic, 2)
            except Exception as e:  # noqa: BLE001
                search_error = {
                    "error": "search",
                    "what": repr(e),
                    "trace": traceback.format_exc(),
                }
        lp = logp[0, :n].tolist()
        t, floor = self.engine.args.temperature, self.engine.args.min_prob
        if t == 1 and floor <= 0:
            pick, used = int(picks[0]), used_probs(lp)
        else:
            pick, used = repick(lp, self.engine.rng, t, min_prob=floor)
        extra = {}
        if q is not None:
            extra = {
                "net_probs": [round(float(np.exp(x)), 4) for x in net_lp],
                "q": q,
                "search_s": searched,
            }
        return {
            "cmds": cmds,
            "logp": lp,
            "used": used.tolist(),
            "revealed": [bool(self.client.revealed(k)) for k in range(n)],
            "pick": pick,
            "p_win": round(_p_win(value[0]), 4),
            "tokens": int(d["offsets"][1]),
            "extra": extra,
            "search_error": search_error,
            "log_line": None,
        }
