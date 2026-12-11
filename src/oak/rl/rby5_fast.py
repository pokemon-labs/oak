"""Single-POV flat buffer, async/CUDA-graphed actor, and ping-pong env wrapper
for rby5 (docs/rby5-spec.md).

Adapts the speedups of `oak.rl.fast` (vectorized numpy trajectory assembly,
pinned-memory async host<->device transfers, CUDA-graphed actor + Gumbel-max
sampling, ping-pong dual envs) from 2-player lockstep `Pi4Env` rows to
single-POV `[D, ...]` decisions with fixed 9-slot `legal_mask` and scalar
`(0, 1)` Expected SARSA Q stats.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from oak.nn.rby5 import (
    ACTIONS,
    I16_FIELDS,
    U8_FIELDS,
    Rby5Net,
    rollout_q_stats,
    safe_policy_probs,
)

INPUT_KEYS = ("u8", "i16", "legal")
AT_CAP = ("draw", "drop", "bootstrap")


@dataclass
class Rby5Data:
    """Finished single-POV trajectories laid out contiguously in flat arrays.

    Trajectory `g` occupies decisions `[start[g], start[g] + length[g])`.
    Because `rby5` is stateless, the learner shuffles kept decision indices
    i.i.d. directly across `[0, N)` without trajectory padding.
    """

    u8: np.ndarray  # uint8[N, 255]
    i16: np.ndarray  # int16[N, 162]
    legal: np.ndarray  # bool[N, 9]
    pick: np.ndarray  # uint8[N] in 0..8
    safe_logp: np.ndarray  # float32[N, 9] (0.0 on ~legal)
    value: np.ndarray  # float32[N, 3] viewer's (loss, draw, win) logits
    start: np.ndarray  # int64[G]
    length: np.ndarray  # int64[G]
    reward: np.ndarray  # int64[G] viewer's: +1, 0, -1
    player: np.ndarray  # int64[G] 0 P1, 1 P2
    truncated: np.ndarray  # bool[G] True iff capped under "bootstrap"
    q_exp: np.ndarray | None = None  # float32[N] in (0, 1)
    q_pick: np.ndarray | None = None  # float32[N] in (0, 1)
    q_spread: np.ndarray | None = None  # float32[N] in [0, 1], [-1, 1] value scale


class FlatBuffer:
    """Vectorized numpy single-POV trajectory buffer for `Rby5SelfPlay`."""

    def __init__(self, at_cap: str = "draw", gather: bool = False):
        if at_cap not in AT_CAP:
            raise ValueError(f"at_cap must be one of {AT_CAP}, got {at_cap!r}")
        self.at_cap = at_cap
        self.gather = gather
        self.parts: list[dict[str, np.ndarray]] = []
        self.size = 0
        self.ends: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self.n_games = 0

    def end(self, obs: dict[str, np.ndarray]) -> None:
        if len(obs["end_battle"]) == 0:
            return
        capped = obs["end_capped"].astype(bool)
        self.ends.append(
            (
                obs["end_battle"].astype(np.int64),
                obs["end_game"].astype(np.int64),
                obs["end_result"].astype(np.int64),
                capped,
            )
        )
        self.n_games += int((~capped).sum() if self.at_cap == "drop" else len(capped))

    def add(
        self,
        obs: dict[str, np.ndarray],
        pick: np.ndarray,
        safe_logp: np.ndarray,
        value: np.ndarray,
        q_extra: dict[str, np.ndarray] | None = None,
    ) -> None:
        D = len(obs["player"])
        if D == 0:
            return
        part = {
            "u8": obs["u8"],
            "i16": obs["i16"],
            "legal": obs["legal"],
            "battle": obs["battle"],
            "game": obs["game"],
            "player": obs["player"],
            "pick": pick,
            "safe_logp": safe_logp,
            "value": value,
        }
        if q_extra:
            part["q_exp"] = q_extra["q_exp"]
            part["q_pick"] = q_extra["q_pick"]
            if "q_spread" in q_extra:
                part["q_spread"] = q_extra["q_spread"]
        self.parts.append(part)
        self.size += D

    def games(self) -> int:
        return self.n_games

    def _col(self, key: str, idx: np.ndarray, offsets: np.ndarray) -> np.ndarray:
        """Gathers column `key` at arbitrary global indices `idx` part-by-part."""
        if len(idx) == 0:
            return self.parts[0][key][:0]
        part = np.searchsorted(offsets, idx, side="right") - 1
        order = np.argsort(part, kind="stable")
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        s_idx = idx[order]
        s_part = part[order]
        cuts = np.searchsorted(s_part, np.arange(len(self.parts) + 1))
        pieces = [
            self.parts[j][key][s_idx[cuts[j] : cuts[j + 1]] - offsets[j]]
            for j in range(len(self.parts))
            if cuts[j + 1] > cuts[j]
        ]
        return np.concatenate(pieces)[inv]

    def _index_ended(self, battle: np.ndarray, game: np.ndarray):
        key = (battle.astype(np.int64) << 32) | game.astype(np.int64)
        if self.ends:
            eb, eg, er, ec = (np.concatenate(x) for x in zip(*self.ends))
            ekey = (eb << 32) | eg
            o = np.argsort(ekey, kind="stable")
            ekey, er, ec = ekey[o], er[o], ec[o]
            pos = np.minimum(np.searchsorted(ekey, key), len(ekey) - 1)
            ended = ekey[pos] == key
            result, capped = er[pos], ec[pos]
        else:
            ended = np.zeros(len(key), bool)
            result = np.zeros(len(key), np.int64)
            capped = np.zeros(len(key), bool)
        return key, ended, result, capped

    def take(self) -> Rby5Data:
        if not self.parts:
            empty_u8 = np.zeros((0, U8_FIELDS), np.uint8)
            empty_i16 = np.zeros((0, I16_FIELDS), np.int16)
            empty_l = np.zeros((0, ACTIONS), bool)
            empty_i64 = np.zeros(0, np.int64)
            return Rby5Data(
                u8=empty_u8,
                i16=empty_i16,
                legal=empty_l,
                pick=np.zeros(0, np.uint8),
                safe_logp=np.zeros((0, ACTIONS), np.float32),
                value=np.zeros((0, 3), np.float32),
                start=empty_i64,
                length=empty_i64,
                reward=empty_i64,
                player=empty_i64,
                truncated=np.zeros(0, bool),
            )
        if self.gather:
            return self._take_gather()

        cat = {k: np.concatenate([p[k] for p in self.parts]) for k in self.parts[0]}
        key, ended, result, capped = self._index_ended(cat["battle"], cat["game"])
        fin = ended & ~(capped & (self.at_cap == "drop"))
        fin_idx = np.flatnonzero(fin)
        side_fin = cat["player"][fin_idx].astype(np.int64)
        # Group by (game key, player), preserving chronological order within each.
        order = np.lexsort((fin_idx, side_fin, key[fin_idx]))
        rows = fin_idx[order]
        side = side_fin[order]

        gk = key[rows]
        new = (
            np.r_[True, (gk[1:] != gk[:-1]) | (side[1:] != side[:-1])]
            if len(rows)
            else np.zeros(0, bool)
        )
        start = np.flatnonzero(new).astype(np.int64)
        length = np.diff(np.r_[start, len(rows)]).astype(np.int64)
        player = side[start].astype(np.int64)
        reward = (result[rows[start]] * np.where(player == 0, 1, -1)).astype(np.int64)
        truncated = (capped[rows[start]] & (self.at_cap == "bootstrap")).astype(bool)

        data = Rby5Data(
            u8=np.ascontiguousarray(cat["u8"][rows]),
            i16=np.ascontiguousarray(cat["i16"][rows]),
            legal=np.ascontiguousarray(cat["legal"][rows]),
            pick=np.ascontiguousarray(cat["pick"][rows]),
            safe_logp=np.ascontiguousarray(cat["safe_logp"][rows]),
            value=np.ascontiguousarray(cat["value"][rows]),
            start=start,
            length=length,
            reward=reward,
            player=player,
            truncated=truncated,
            q_exp=(
                np.ascontiguousarray(cat["q_exp"][rows]) if "q_exp" in cat else None
            ),
            q_pick=(
                np.ascontiguousarray(cat["q_pick"][rows]) if "q_pick" in cat else None
            ),
            q_spread=(
                np.ascontiguousarray(cat["q_spread"][rows])
                if "q_spread" in cat
                else None
            ),
        )

        keep = np.flatnonzero(~ended)
        self.parts = [{k: v[keep] for k, v in cat.items()}] if len(keep) else []
        self.size = len(keep)
        self.ends = []
        self.n_games = 0
        return data

    def _take_gather(self) -> Rby5Data:
        offsets = np.cumsum([0] + [len(p["player"]) for p in self.parts])[:-1]
        idx_cols = {
            k: np.concatenate([p[k] for p in self.parts])
            for k in ("battle", "game", "player")
        }
        key, ended, result, capped = self._index_ended(
            idx_cols["battle"], idx_cols["game"]
        )
        fin = ended & ~(capped & (self.at_cap == "drop"))
        fin_idx = np.flatnonzero(fin)
        side_fin = idx_cols["player"][fin_idx].astype(np.int64)
        order = np.lexsort((fin_idx, side_fin, key[fin_idx]))
        rows = fin_idx[order]
        side = side_fin[order]

        gk = key[rows]
        new = (
            np.r_[True, (gk[1:] != gk[:-1]) | (side[1:] != side[:-1])]
            if len(rows)
            else np.zeros(0, bool)
        )
        start = np.flatnonzero(new).astype(np.int64)
        length = np.diff(np.r_[start, len(rows)]).astype(np.int64)
        player = side[start].astype(np.int64)
        reward = (result[rows[start]] * np.where(player == 0, 1, -1)).astype(np.int64)
        truncated = (capped[rows[start]] & (self.at_cap == "bootstrap")).astype(bool)

        has_q = "q_exp" in self.parts[0]
        has_qs = "q_spread" in self.parts[0]
        data = Rby5Data(
            u8=np.ascontiguousarray(self._col("u8", rows, offsets)),
            i16=np.ascontiguousarray(self._col("i16", rows, offsets)),
            legal=np.ascontiguousarray(self._col("legal", rows, offsets)),
            pick=np.ascontiguousarray(self._col("pick", rows, offsets)),
            safe_logp=np.ascontiguousarray(self._col("safe_logp", rows, offsets)),
            value=np.ascontiguousarray(self._col("value", rows, offsets)),
            start=start,
            length=length,
            reward=reward,
            player=player,
            truncated=truncated,
            q_exp=(
                np.ascontiguousarray(self._col("q_exp", rows, offsets))
                if has_q
                else None
            ),
            q_pick=(
                np.ascontiguousarray(self._col("q_pick", rows, offsets))
                if has_q
                else None
            ),
            q_spread=(
                np.ascontiguousarray(self._col("q_spread", rows, offsets))
                if has_qs
                else None
            ),
        )

        keep = np.flatnonzero(~ended)
        if len(keep):
            self.parts = [
                {
                    k: (
                        idx_cols[k][keep]
                        if k in idx_cols
                        else self._col(k, keep, offsets)
                    )
                    for k in self.parts[0]
                }
            ]
        else:
            self.parts = []
        self.size = len(keep)
        self.ends = []
        self.n_games = 0
        return data


class Rby5Envs:
    """Multi-env wrapper for `--pingpong` over `Rby5SelfPlay` instances."""

    def __init__(self, envs, sizes):
        self.envs = envs
        self.offsets = np.cumsum([0] + list(sizes))[:-1].astype(np.uint32)

    def shift(self, i: int, obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        off = int(self.offsets[i])
        if off == 0:
            return obs
        obs = dict(obs)
        obs["battle"] = obs["battle"] + np.uint32(off)
        obs["end_battle"] = obs["end_battle"] + np.uint32(off)
        return obs

    def set_team_weights(self, w, role: int = -1) -> None:
        for e in self.envs:
            e.set_team_weights(w, role)

    def set_alternate(self, on: bool) -> None:
        for e in self.envs:
            e.set_alternate(on)

    @property
    def team_probs(self):
        return self.envs[0].team_probs

    @property
    def team_names(self):
        return self.envs[0].team_names

    @property
    def team_counts(self):
        return np.sum([np.asarray(e.team_counts, np.int64) for e in self.envs], 0)

    @property
    def stats(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self.envs:
            for k, v in e.stats.items():
                out[k] = out.get(k, 0) + v
        return out


class Rby5Actor:
    """Eager single-POV actor for `Rby5Net`."""

    def __init__(self, net: Rby5Net, device, amp: bool = True, q: bool = False):
        self.net = net
        self.dev = torch.device(device)
        self.amp = amp
        self.q = q

    @torch.no_grad()
    def act(self, obs: dict[str, np.ndarray]):
        D = len(obs["player"])
        if D == 0:
            empty_q = (
                {
                    "q_exp": np.zeros(0, np.float32),
                    "q_pick": np.zeros(0, np.float32),
                    "q_spread": np.zeros(0, np.float32),
                }
                if self.q
                else None
            )
            return (
                np.zeros(0, np.uint8),
                np.zeros((0, ACTIONS), np.float32),
                np.zeros((0, 3), np.float32),
                empty_q,
            )
        u8 = torch.from_numpy(obs["u8"]).to(self.dev)
        i16 = torch.from_numpy(obs["i16"]).to(self.dev)
        legal = torch.from_numpy(obs["legal"]).to(self.dev)
        with torch.autocast(
            self.dev.type,
            dtype=torch.bfloat16,
            enabled=self.amp and self.dev.type == "cuda",
        ):
            out = self.net(u8, i16, legal, with_q=self.q)
        logits, value = out[0], out[1]
        _, safe_logp, p = safe_policy_probs(logits, legal)
        pick = torch.multinomial(p, 1).squeeze(-1)
        extra = None
        if self.q:
            q_exp, q_pick, q_spread = rollout_q_stats(p, out[2], pick)
            extra = {
                "q_exp": q_exp.cpu().numpy(),
                "q_pick": q_pick.cpu().numpy(),
                "q_spread": q_spread.cpu().numpy(),
            }
        return (
            pick.to(torch.uint8).cpu().numpy(),
            safe_logp.cpu().numpy(),
            value.float().cpu().numpy(),
            extra,
        )


class Rby5AsyncActor:
    """Async pinned-memory + optional compiled / CUDA-graphed single-POV actor.

    `capacity` must be `>= 2 * battles` (both players can decide simultaneously).
    With `graphs=True`, pads `D < capacity` with row 0 and samples via exact
    NaN-free Gumbel-max over legal slots so the whole forward + sampling step
    replays as a single CUDA graph.
    """

    def __init__(
        self,
        net: Rby5Net,
        device,
        amp: bool,
        capacity: int,
        slots: int = 1,
        graphs: bool = False,
        gumbel: bool = False,
        compile: bool = False,
        q: bool = False,
    ):
        self.net = net
        self.dev = torch.device(device)
        self.amp = amp
        self.cap = capacity
        self.graphs = graphs
        self.gumbel = gumbel or graphs
        self.q = q
        self._net_step = (
            self._net_step_eager
            if not compile
            else torch.compile(
                self._net_step_eager,
                mode="default",
                dynamic=False if graphs else True,
            )
        )
        cuda = self.dev.type == "cuda"
        self.pin_in = [self._alloc_in("cpu", pin=cuda) for _ in range(slots)]
        self.pin_out = [self._alloc_out("cpu", pin=cuda) for _ in range(slots)]
        self.events = [torch.cuda.Event() if cuda else None for _ in range(slots)]
        self.din = self._alloc_in(self.dev)
        self.dout = self._alloc_out(self.dev) if graphs else None
        self._bucket_step = max(256, (capacity + 7) // 8)
        self._graph_pool = torch.cuda.graph_pool_handle() if graphs and cuda else None
        self.graphs_by_b: dict[int, torch.cuda.CUDAGraph] = {}

    def _alloc_in(self, device, pin: bool = False) -> dict[str, torch.Tensor]:
        C = self.cap
        return {
            "u8": torch.empty(
                (C, U8_FIELDS), dtype=torch.uint8, device=device, pin_memory=pin
            ),
            "i16": torch.empty(
                (C, I16_FIELDS), dtype=torch.int16, device=device, pin_memory=pin
            ),
            "legal": torch.empty(
                (C, ACTIONS), dtype=torch.bool, device=device, pin_memory=pin
            ),
        }

    def _alloc_out(self, device, pin: bool = False) -> dict[str, torch.Tensor]:
        C = self.cap
        out = {
            "pick": torch.empty((C,), dtype=torch.uint8, device=device, pin_memory=pin),
            "safe_logp": torch.empty(
                (C, ACTIONS), dtype=torch.float32, device=device, pin_memory=pin
            ),
            "value": torch.empty(
                (C, 3), dtype=torch.float32, device=device, pin_memory=pin
            ),
        }
        if self.q:
            for k in ("q_exp", "q_pick", "q_spread"):
                out[k] = torch.empty(
                    (C,), dtype=torch.float32, device=device, pin_memory=pin
                )
        return out

    def _net_step_eager(self, u8: torch.Tensor, i16: torch.Tensor, legal: torch.Tensor):
        with torch.autocast(
            self.dev.type,
            dtype=torch.bfloat16,
            enabled=self.amp and self.dev.type == "cuda",
            cache_enabled=False,
        ):
            out = self.net(u8, i16, legal, with_q=self.q)
        _, safe_logp, p = safe_policy_probs(out[0], legal)
        q_all = out[2].float() if self.q else None
        return safe_logp, p, out[1].float(), q_all

    def _forward(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        legal = x["legal"]
        safe_logp, p, value, q_all = self._net_step(x["u8"], x["i16"], legal)
        if self.gumbel:
            u = torch.rand_like(safe_logp).clamp_(1e-10, 1 - 1e-7)
            gumbel = -torch.log(-torch.log(u))
            scores = torch.where(legal, safe_logp + gumbel, float("-inf"))
            pick = scores.argmax(dim=-1)
        else:
            pick = torch.multinomial(p, 1).squeeze(-1)
        out = {
            "pick": pick.to(torch.uint8),
            "safe_logp": safe_logp,
            "value": value,
        }
        if self.q:
            out["q_exp"], out["q_pick"], out["q_spread"] = rollout_q_stats(
                p, q_all, pick
            )
        return out

    def _bucket(self, D: int) -> int:
        step = self._bucket_step
        return min(self.cap, ((D + step - 1) // step) * step)

    def _capture(self, b: int) -> torch.cuda.CUDAGraph:
        din_b = {k: v[:b] for k, v in self.din.items()}
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(3):
                self._forward(din_b)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with (
            torch.cuda.graph(
                g, pool=self._graph_pool, capture_error_mode="thread_local"
            ),
            torch.no_grad(),
        ):
            for k, v in self._forward(din_b).items():
                self.dout[k][:b].copy_(v)
        self.graphs_by_b[b] = g
        return g

    @torch.no_grad()
    def launch(self, obs: dict[str, np.ndarray], slot: int = 0) -> tuple[int, int]:
        D = len(obs["player"])
        if D == 0:
            return slot, 0
        if D > self.cap:
            raise ValueError(f"{D} decisions exceed actor capacity {self.cap}")
        rows = self._bucket(D) if self.graphs else D
        pin = self.pin_in[slot]
        for k in INPUT_KEYS:
            pin[k][:D].copy_(torch.from_numpy(obs[k]))
            if self.graphs and D < rows:
                pin[k][D:rows] = pin[k][:1]
        for k in INPUT_KEYS:
            self.din[k][:rows].copy_(pin[k][:rows], non_blocking=True)
        out = self.pin_out[slot]
        if self.graphs:
            g = self.graphs_by_b.get(rows)
            if g is None:
                g = self._capture(rows)
            g.replay()
            src = self.dout
        else:
            src = self._forward({k: v[:D] for k, v in self.din.items()})
        for k in out:
            out[k][:D].copy_(src[k][:D], non_blocking=True)
        if self.events[slot] is not None:
            self.events[slot].record()
        return slot, D

    def collect(self, handle: tuple[int, int]):
        slot, D = handle
        if D == 0:
            empty_q = (
                {
                    "q_exp": np.zeros(0, np.float32),
                    "q_pick": np.zeros(0, np.float32),
                    "q_spread": np.zeros(0, np.float32),
                }
                if self.q
                else None
            )
            return (
                np.zeros(0, np.uint8),
                np.zeros((0, ACTIONS), np.float32),
                np.zeros((0, 3), np.float32),
                empty_q,
            )
        if self.events[slot] is not None:
            self.events[slot].synchronize()
        out = self.pin_out[slot]
        extra = (
            {k: out[k][:D].numpy().copy() for k in ("q_exp", "q_pick", "q_spread")}
            if self.q
            else None
        )
        return (
            out["pick"][:D].numpy().copy(),
            out["safe_logp"][:D].numpy().copy(),
            out["value"][:D].numpy().copy(),
            extra,
        )

    def act(self, obs: dict[str, np.ndarray]):
        return self.collect(self.launch(obs))
