"""pkmn.ai stdio arena bot for rby5 (torch-free C++/Metal runtime).

    python -m oak.arena.main --net net.bin --pool oak1500.txt [--gpu mps] \
        [--algo mmd_team|mmd_pair|rd_mat|rd_samp|vanilla] \
        [--budget 8177] [--budget-tiers 2044,4088,8177,16355] [--target-sec 8.0]

Protocol (pkmn/ai arena/arbiter.ts):
  - Prints `/ready` once loaded.
  - Reads Showdown battle chunks, `|request|<JSON>`, and `|inactive|...` lines.
  - Answers each decision request with an optional `/info <JSON>` line followed
    by one bare choice (`move 1`, `switch 3`, `default`), flushed to stdout.
  - Logs diagnostics to stderr.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import select
import sys
import time
import traceback

import numpy as np

from oak import env as oak_env
from oak.nn.rby5_native import (
    ACTIONS,
    Rby5NativeEvaluator,
    check_gpu,
    clip_policy_np,
    load as load_net,
    make_synthetic_obs,
)
from oak.search.rby5_native import ALGOS, NativeSearchConfig, Rby5NativeSearch

SETTLE = 0.5
INFO_CHARS = 2048
INFO_POLICY = 8


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def bare(choice: str) -> str:
    if choice.startswith("/choose "):
        choice = choice[len("/choose ") :]
    return choice.split("|", 1)[0]


def send(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def info_line(
    win: float, policy: dict[str, float], nodes: int | None, nps: float | None
) -> str | None:
    d: dict[str, object] = {}
    if win is not None and math.isfinite(float(win)):
        d["win"] = round(float(np.clip(win, 0.0, 1.0)), 4)
    if policy:
        top = sorted(policy.items(), key=lambda kv: -kv[1])[:INFO_POLICY]
        pol: dict[str, float] = {}
        for k, v in top:
            if not math.isfinite(float(v)) or v <= 0.0:
                continue
            rv = round(float(np.clip(v, 0.0, 1.0)), 4)
            if rv > 0.0:
                pol[k] = rv
        if pol:
            d["policy"] = pol
    if nodes is not None and int(nodes) >= 0:
        d["nodes"] = int(nodes)
    if nps is not None and math.isfinite(float(nps)) and nps >= 0:
        d["nps"] = int(round(float(nps)))
    if not d:
        return None
    s = "/info " + json.dumps(d, separators=(",", ":"))
    return s if len(s) <= INFO_CHARS else None


class BudgetController:
    """Adaptive per-decision budget selector across rollout tiers (e.g. 2x..16x).

    Measures live throughput (`rows_per_sec`) and `infs_per_rollout` via EMA,
    then picks the highest budget tier whose predicted wall time fits within
    both `--target-sec` and a safe fraction of the remaining turn clock.
    """

    def __init__(
        self,
        default_budget: int,
        tiers: list[int],
        *,
        depth: int,
        target_sec: float = 8.0,
        min_left: float = 10.0,
        clock_frac: float = 0.25,
    ):
        self.default_budget = max(1, int(default_budget))
        self.tiers = sorted({max(1, int(t)) for t in tiers})
        self.target_sec = float(target_sec)
        self.min_left = float(min_left)
        self.clock_frac = float(clock_frac)
        self.rows_per_sec: float | None = None
        self.infs_per_rollout: float = max(2.0, 1.8 * depth)
        self.last_search: float = 0.0

    def choose(self, left: float | None) -> int | None:
        """Returns rollout budget for this decision, or None to skip search."""
        if not self.tiers:
            if left is not None and left < max(self.min_left, 3.0 * self.last_search):
                return None
            return self.default_budget

        if left is not None and left < self.min_left:
            return None

        # Before first measurement, start at default_budget (clamped to tiers)
        if self.rows_per_sec is None:
            start = min(self.tiers, key=lambda t: abs(t - self.default_budget))
            return start

        cap = self.target_sec if self.target_sec > 0 else float("inf")
        if left is not None:
            cap = min(cap, max(0.0, (left - self.min_left) * self.clock_frac))
        if cap <= 0.0:
            return None

        chosen = None
        for t in self.tiers:
            est_s = (t * self.infs_per_rollout) / max(self.rows_per_sec, 1.0)
            if est_s <= cap:
                chosen = t
        if chosen is None and (left is None or left >= self.min_left + 5.0):
            # If clock is comfortable, still allow the smallest tier
            est_min = (self.tiers[0] * self.infs_per_rollout) / max(
                self.rows_per_sec, 1.0
            )
            if left is None or est_min <= max(0.0, (left - self.min_left) * 0.5):
                chosen = self.tiers[0]
        return chosen

    def observe(self, rollouts: int, evals: int, wall_s: float) -> None:
        self.last_search = wall_s
        if wall_s <= 1e-4 or evals <= 0 or rollouts <= 0:
            return
        rps = evals / wall_s
        ipr = evals / rollouts
        alpha = 0.35
        if self.rows_per_sec is None:
            self.rows_per_sec = rps
            self.infs_per_rollout = ipr
        else:
            self.rows_per_sec = (1.0 - alpha) * self.rows_per_sec + alpha * rps
            self.infs_per_rollout = (1.0 - alpha) * self.infs_per_rollout + alpha * ipr


class Lines:
    def __init__(self, fd: int = 0):
        self.fd, self.buf, self.eof = fd, b"", False

    def get(self, timeout: float | None = None) -> str | None:
        end = None if timeout is None else time.monotonic() + timeout
        while b"\n" not in self.buf:
            if self.eof:
                if self.buf:
                    line, self.buf = self.buf, b""
                    return line.decode("utf-8", "replace")
                raise EOFError
            if end is not None:
                left = end - time.monotonic()
                if left <= 0 or not select.select([self.fd], [], [], left)[0]:
                    return None
            chunk = os.read(self.fd, 65536)
            if not chunk:
                self.eof = True
            else:
                self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return line.decode("utf-8", "replace").rstrip("\r")


class Bot:
    def __init__(
        self,
        evaluator: Rby5NativeEvaluator,
        search: Rby5NativeSearch | None,
        budget_ctrl: BudgetController | None,
        *,
        temp: float = 1.0,
        clip: float = 1.0,
        greedy: bool = False,
    ):
        self.eval = evaluator
        self.search = search
        self.budget_ctrl = budget_ctrl
        self.temp = float(temp)
        self.clip = float(clip)
        self.greedy = bool(greedy)
        self.client = oak_env.Client()
        self.buffer: list[str] = []
        self.request: str | None = None
        self.chosen_action: int | None = None
        self.sent: str | None = None
        self.rqid = None
        self.refused: set[str] = set()
        self.left: float | None = None
        self.turn = 0
        self.decisions = 0
        self.last_search = 0.0
        self.search_times: list[float] = []
        self.tier_counts: dict[str, int] = {}
        self.broken = False
        self.rng = np.random.default_rng()

    def fail(self, where: str, exc: Exception) -> None:
        log(f"client failed in {where}: {exc!r}")
        traceback.print_exc(file=sys.stderr)
        self.broken = True

    def flush(self) -> None:
        if not self.buffer:
            return
        chunk = "\n".join(self.buffer)
        self.buffer.clear()
        if not self.broken:
            try:
                self.client.feed(chunk)
            except Exception as e:  # noqa: BLE001
                self.fail("feed", e)

    def feed(self, line: str) -> bool:
        if self.chosen_action is not None:
            a, self.chosen_action = self.chosen_action, None
            if line.startswith("|error|"):
                log("refused:", line)
                if "[Invalid choice]" in line and self.sent is not None:
                    self.refused.add(self.sent)
            elif not self.broken:
                try:
                    self.client.choose_action(a)
                except Exception as e:  # noqa: BLE001
                    self.fail("choose_action", e)

        if line.startswith("|utm|"):
            return False
        if line.startswith("|request|"):
            self.flush()
            self.request = line[len("|request|") :]
            try:
                j = (
                    json.loads(self.request)
                    if self.request not in ("", "null")
                    else None
                )
            except ValueError:
                j = {}
            wait = (
                True if j is None else (j.get("wait") if isinstance(j, dict) else False)
            )
            rqid = j.get("rqid") if isinstance(j, dict) else None
            if rqid is None or rqid != self.rqid:
                self.rqid, self.refused = rqid, set()
            if wait:
                self.answer(self.request)
                self.request = None
            return False
        if line.startswith("|inactive|"):
            m = re.match(r"\|inactive\|Time left: ([\d.]+) sec this turn", line)
            if m:
                self.left = float(m.group(1))
            if self.request is not None:
                self.answer(self.request)
                self.request = None
            return False
        if line.startswith("|error|"):
            log(line)
            return False
        if line.startswith("|turn|"):
            self.turn = int(line[6:]) if line[6:].isdigit() else self.turn
        self.buffer.append(line)
        if line.startswith("|win|") or line == "|tie" or line.startswith("|tie|"):
            self.flush()
            self._log_summary(line)
            return True
        return False

    def _log_summary(self, end_line: str) -> None:
        t = self.eval.net.timing
        total_rows = int(t["policy_rows"] + t["value_rows"] + t["sample_rows"])
        total_net = float(t["policy_s"] + t["value_s"] + t["sample_s"])
        gpu_s = float(t["gpu_s"])
        rps = total_rows / total_net if total_net > 0 else 0.0
        tiers_str = " ".join(f"{k}={v}" for k, v in sorted(self.tier_counts.items()))
        if self.search_times:
            st = np.asarray(self.search_times, dtype=np.float64)
            s_str = f"search mean={st.mean():.2f}s p50={np.median(st):.2f}s max={st.max():.2f}s"
        else:
            s_str = "search=none"
        log(
            f"ended: {end_line} after {self.decisions} decisions, turn {self.turn}; "
            f"{s_str}; net={total_rows} rows in {total_net:.2f}s (gpu {gpu_s:.2f}s, "
            f"{rps:.0f} r/s); tiers: {tiers_str or 'none'}"
        )

    def answer(self, text: str) -> None:
        if not self.broken:
            try:
                if not self.client.request(text):
                    return
                if self.client.n == 1:
                    obs = self.client.rby5_obs()
                    legal = obs["legal"].astype(bool)
                    leg = np.flatnonzero(legal[0])
                    if len(leg):
                        a = int(leg[0])
                        cmd = bare(self.client.choice_action(a))
                        if cmd in self.refused:
                            log("the one choice was refused: default")
                            return self.send_default()
                        info = None
                        try:
                            _, _, v_net = self.eval.eval_policy_value(
                                obs["u8"], obs["i16"], legal
                            )
                            win = 0.5 * (1.0 + float(v_net[0]))
                            info = info_line(win, {cmd: 1.0}, None, None)
                        except Exception as e:  # noqa: BLE001
                            log("no /info (forced):", repr(e))
                        return self.choose(a, cmd, info)
                return self.decide()
            except Exception as e:  # noqa: BLE001
                self.fail("request", e)
        try:
            if json.loads(text).get("wait"):
                return
        except (ValueError, AttributeError):
            pass
        self.send_default()

    def send_default(self) -> None:
        self.chosen_action = None
        self.sent = "default"
        self.left = None
        send("default")

    def decide(self) -> None:
        c = self.client
        obs = c.rby5_obs()
        u8 = obs["u8"]
        i16 = obs["i16"]
        legal = obs["legal"].astype(bool)

        _, p_net, v_net = self.eval.eval_policy_value(u8, i16, legal)
        pol = clip_policy_np(p_net[0], legal[0], self.clip, temp=self.temp)
        v_val = float(v_net[0])
        pick = (
            int(np.argmax(pol))
            if self.greedy
            else int(self.rng.choice(ACTIONS, p=pol / pol.sum()))
        )
        how = "net"
        nodes, nps = None, None
        left = self.left

        budget = (
            self.budget_ctrl.choose(left)
            if (self.search is not None and self.budget_ctrl is not None)
            else None
        )
        if self.search is not None and budget is not None:
            tic = time.monotonic()
            net0 = dict(self.eval.net.timing)
            try:
                sp, spol, _sq, _sv = self.search.search_client(c, budget=budget)
                pick, pol, how = (
                    sp,
                    spol,
                    f"{self.search.cfg.algo}:b{budget}",
                )
                nodes = self.search.last_rollouts
            except Exception as e:  # noqa: BLE001
                log("search failed, playing net pick:", repr(e))
                traceback.print_exc(file=sys.stderr)
            self.last_search = time.monotonic() - tic
            if how != "net":
                self.search_times.append(self.last_search)
                if self.budget_ctrl is not None:
                    self.budget_ctrl.observe(
                        self.search.last_rollouts,
                        self.search.last_evals,
                        self.last_search,
                    )
            net1 = dict(self.eval.net.timing)
            split = " ".join(f"{k} {v:.2f}" for k, v in self.search.last_timing.items())
            net_s = (
                (net1["policy_s"] - net0["policy_s"])
                + (net1["value_s"] - net0["value_s"])
                + (net1["sample_s"] - net0["sample_s"])
            )
            gpu_s = net1["gpu_s"] - net0["gpu_s"]
            calls = (
                (net1["policy_calls"] - net0["policy_calls"])
                + (net1["value_calls"] - net0["value_calls"])
                + (net1["sample_calls"] - net0["sample_calls"])
            )
            rows = (
                (net1["policy_rows"] - net0["policy_rows"])
                + (net1["value_rows"] - net0["value_rows"])
                + (net1["sample_rows"] - net0["sample_rows"])
            )
            rps = (
                f" ema={self.budget_ctrl.rows_per_sec:.0f}r/s"
                if (self.budget_ctrl and self.budget_ctrl.rows_per_sec)
                else ""
            )
            log(
                f"search split: {split}; net {net_s:.2f} s (gpu {gpu_s:.2f}) "
                f"over {calls} calls, {rows} rows{rps}"
            )
            if how != "net" and nodes is not None and self.last_search > 0:
                nps = nodes / self.last_search

        self.decisions += 1
        self.tier_counts[how] = self.tier_counts.get(how, 0) + 1
        cmd = bare(c.choice_action(pick))
        if cmd in self.refused:
            leg = np.flatnonzero(legal[0])
            order = sorted(leg, key=lambda a: -float(pol[a]))
            alt = [
                int(a)
                for a in order
                if bare(c.choice_action(int(a))) not in self.refused
            ]
            if not alt:
                return self.send_default()
            pick = alt[0]
            cmd = bare(c.choice_action(pick))
            how += ", refused before"

        win = 0.5 * (1.0 + v_val)
        info = None
        try:
            policy_map: dict[str, float] = {}
            for a in np.flatnonzero(legal[0]):
                k = bare(c.choice_action(int(a)))
                policy_map[k] = policy_map.get(k, 0.0) + float(pol[a])
            info = info_line(win, policy_map, nodes, nps)
        except Exception as e:  # noqa: BLE001
            log("no /info:", repr(e))

        log(
            f"turn {self.turn}: {cmd} ({how}, {self.last_search:.2f} s, "
            f"win {win:.2f}, left {left})"
        )
        self.choose(pick, cmd, info)

    def choose(self, action: int, cmd: str, info: str | None = None) -> None:
        self.chosen_action = action
        self.sent = cmd
        self.left = None
        if info:
            send(info)
        send(cmd)


def parse_tiers(s: str) -> list[int]:
    if not s or not s.strip():
        return []
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="pkmn.ai rby5 stdio arena bot")
    p.add_argument("--net", required=True, help="Path to RBY5NET1 .bin file")
    p.add_argument("--pool", required=True, help="Path to team pool (e.g. oak1500.txt)")
    p.add_argument(
        "--gpu",
        nargs="?",
        const="mps",
        default="off",
        help="Metal GPU mode: off|fp32|fp16|fp16_fast|mps (flag alone -> mps)",
    )
    p.add_argument("--no-search", action="store_true")
    p.add_argument(
        "--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "4"))
    )
    p.add_argument("--shards", type=int, default=16)
    p.add_argument("--act-rows", type=int, default=2048)

    # Search algorithm & shared settings
    p.add_argument("--algo", default="mmd_team", choices=ALGOS)
    p.add_argument("--budget", type=int, default=8177)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--types-a", type=int, default=3)
    p.add_argument("--types-b", type=int, default=3)
    p.add_argument("--floor", type=float, default=0.25)
    p.add_argument("--shrink", type=float, default=1.0)
    p.add_argument(
        "--temp",
        type=float,
        default=1.0,
        help="Sampling temperature applied before --clip (<=0 for argmax)",
    )
    p.add_argument(
        "--clip",
        type=float,
        default=1.0,
        help="Zero actions with prob < clip / k before sampling (0=off, 1=uniform)",
    )
    p.add_argument(
        "--rollout-temp",
        type=float,
        default=1.0,
        help="Rollout sampling temperature applied before --rollout-clip",
    )
    p.add_argument(
        "--rollout-clip",
        type=float,
        default=0.0,
        help="Zero rollout actions with prob < rollout_clip / k (0=off, 1=uniform)",
    )
    p.add_argument("--greedy", action="store_true")

    # Adaptive budget awareness (e.g. --budget-tiers 2044,4088,8177,16355 --target-sec 8.0)
    p.add_argument(
        "--budget-tiers",
        default="",
        help="Comma-separated rollout budget tiers for adaptive scaling (empty=fixed --budget)",
    )
    p.add_argument(
        "--target-sec",
        type=float,
        default=8.0,
        help="Target seconds per search move when --budget-tiers is set (0=clock-only)",
    )
    p.add_argument("--min-left", type=float, default=10.0)
    p.add_argument("--clock-frac", type=float, default=0.25)

    # Vanilla / MMD params
    p.add_argument("--worlds", type=int, default=0)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--alpha", type=float, default=0.002)
    p.add_argument("--beta", type=float, default=0.02)
    p.add_argument("--foe-beta", type=float, default=-1.0)
    p.add_argument(
        "--magnet", default="attack_switch", choices=("attack_switch", "uniform")
    )
    p.add_argument("--eta", type=float, default=0.0)
    p.add_argument("--no-extra", action="store_true")
    p.add_argument("--mmd-iters", type=int, default=2000)
    p.add_argument("--mmd-tol", type=float, default=1e-5)

    # RD params
    p.add_argument("--rd-iters", type=int, default=500)
    p.add_argument("--rd-lr", type=float, default=1.0)
    p.add_argument("--rd-lr-decay", type=float, default=1.0)
    p.add_argument("--ix-gamma", type=float, default=0.05)
    p.add_argument("--rd-init-uniform", action="store_true")
    p.add_argument("--rd-last", action="store_true")

    args = p.parse_args(argv)

    t0 = time.monotonic()
    net, _ = load_net(args.net, gpu="off", threads=args.threads)
    if args.gpu not in ("off", "cpu", "0"):
        ok, info = check_gpu(net, mode=args.gpu)
        if ok:
            log(
                f"gpu on ({info['device']}, mode={info['mode']}, "
                f"kl={info['max_kl']:.2e}, val_max={info['val_max']:.2e})"
            )
        else:
            log(f"gpu off (fallback to cpu): {info}")
    else:
        log("gpu off (requested cpu)")

    evaluator = Rby5NativeEvaluator(net, act_rows=args.act_rows)
    search = None
    budget_ctrl = None
    if not args.no_search:
        cfg = NativeSearchConfig(
            algo=args.algo,
            budget=args.budget,
            rounds=args.rounds,
            depth=args.depth,
            types_a=args.types_a,
            types_b=args.types_b,
            floor=args.floor,
            shrink=args.shrink,
            worlds=args.worlds,
            reps=args.reps,
            alpha=args.alpha,
            beta=args.beta,
            foe_beta=args.foe_beta,
            magnet=args.magnet,
            eta=args.eta,
            extra=not args.no_extra,
            mmd_iters=args.mmd_iters,
            mmd_tol=args.mmd_tol,
            rd_iters=args.rd_iters,
            rd_lr=args.rd_lr,
            rd_lr_decay=args.rd_lr_decay,
            ix_gamma=args.ix_gamma,
            init_from_net=not args.rd_init_uniform,
            use_avg=not args.rd_last,
            temp=args.temp,
            clip=args.clip,
            rollout_temp=args.rollout_temp,
            rollout_clip=args.rollout_clip,
            greedy=args.greedy,
            act_rows=args.act_rows,
        )
        search = Rby5NativeSearch(
            evaluator, [args.pool], cfg, shards=args.shards, threads=args.threads
        )
        tiers = parse_tiers(args.budget_tiers)
        budget_ctrl = BudgetController(
            args.budget,
            tiers,
            depth=args.depth,
            target_sec=args.target_sec,
            min_left=args.min_left,
            clock_frac=args.clock_frac,
        )
        log(
            f"search: algo={cfg.algo} d={cfg.depth} r={cfg.rounds} b={cfg.budget} "
            f"types={cfg.types_a}x{cfg.types_b} temp={cfg.temp} clip={cfg.clip} "
            f"rtemp={cfg.rollout_temp} rclip={cfg.rollout_clip} "
            f"tiers={tiers or 'fixed'} target_s={args.target_sec}"
        )

    # Quick warmup + throughput probe (seeds BudgetController before Turn 1
    # and logs real hardware rows/s in the 16 KiB head of diagnostic stderr).
    try:
        wb = min(256, args.act_rows)
        wu8, wi16, wleg = make_synthetic_obs(wb, seed=99)
        evaluator.sample_actions(
            wu8, wi16, wleg, seed=1, clip=args.rollout_clip, temp=args.rollout_temp
        )
        evaluator.eval_values(wu8, wi16, wleg)
        net.reset_timing()
        tw0 = time.perf_counter()
        evaluator.sample_actions(
            wu8, wi16, wleg, seed=2, clip=args.rollout_clip, temp=args.rollout_temp
        )
        tw1 = time.perf_counter()
        evaluator.eval_values(wu8, wi16, wleg)
        tw2 = time.perf_counter()
        samp_rps = wb / max(tw1 - tw0, 1e-6)
        val_rps = wb / max(tw2 - tw1, 1e-6)
        # Weighted throughput (rollouts are ~85% sample, ~15% value_only)
        eff_rps = 0.85 * samp_rps + 0.15 * val_rps
        if budget_ctrl is not None:
            budget_ctrl.rows_per_sec = eff_rps
        log(
            f"warmup (B={wb}): sample={samp_rps:.0f} r/s, value_only={val_rps:.0f} r/s, "
            f"seed_rps={eff_rps:.0f} r/s"
        )
        net.reset_timing()
    except Exception as e:  # noqa: BLE001
        log(f"warmup skipped: {e!r}")

    log(f"loaded in {time.monotonic() - t0:.2f} s; cfg={net.config}")
    send("/ready")

    bot = Bot(
        evaluator,
        search,
        budget_ctrl,
        temp=args.temp,
        clip=args.clip,
        greedy=args.greedy,
    )
    lines = Lines()
    try:
        while True:
            timeout = SETTLE if bot.request is not None else None
            line = lines.get(timeout)
            if line is None:
                if bot.request is not None:
                    req, bot.request = bot.request, None
                    bot.answer(req)
                continue
            if bot.feed(line):
                break
    except EOFError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
