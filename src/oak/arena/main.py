"""pkmn.ai stdio arena bot for rby5 (torch-free C++/Metal runtime).

    python -m oak.arena.main --net net.bin --pool oak1500.txt [--gpu fp16_fast]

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
    load as load_net,
)
from oak.search.mmd.solver import SearchConfig
from oak.search.rby5_native import Rby5NativeSearch

SETTLE = 0.5
MIN_LEFT = 10.0
INFO_CHARS = 2048
INFO_POLICY = 8


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def bare(choice: str) -> str:
    return choice[len("/choose ") :] if choice.startswith("/choose ") else choice


def send(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def info_line(
    win: float, policy: dict[str, float], nodes: int | None, nps: float | None
) -> str | None:
    d: dict[str, object] = {"win": round(float(np.clip(win, 0.0, 1.0)), 4)}
    if policy:
        top = sorted(policy.items(), key=lambda kv: -kv[1])[:INFO_POLICY]
        d["policy"] = {k: round(float(v), 4) for k, v in top if v > 1e-4}
    if nodes is not None:
        d["nodes"] = int(nodes)
    if nps is not None and math.isfinite(nps):
        d["nps"] = round(float(nps), 1)
    s = "/info " + json.dumps(d, separators=(",", ":"))
    return s if len(s) <= INFO_CHARS else None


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
    def __init__(self, evaluator: Rby5NativeEvaluator, search: Rby5NativeSearch | None):
        self.eval = evaluator
        self.search = search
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
                self.client.update(chunk)
            except Exception as e:  # noqa: BLE001
                self.fail("update", e)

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
            log("ended:", line, f"after {self.decisions} decisions, turn {self.turn}")
            return True
        return False

    def answer(self, text: str) -> None:
        if not self.broken:
            try:
                if not self.client.request(text):
                    return
                if self.client.n == 1:
                    obs = self.client.rby5_obs()
                    leg = np.flatnonzero(obs["legal"])
                    if len(leg):
                        a = int(leg[0])
                        cmd = bare(self.client.choice_action(a))
                        if cmd in self.refused:
                            log("the one choice was refused: default")
                            return self.send_default()
                        return self.choose(a, cmd)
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
        u8 = obs["u8"][None]
        i16 = obs["i16"][None]
        legal = obs["legal"][None].astype(bool)

        _, p_net, v_net = self.eval.eval_policy_value(u8, i16, legal)
        pol = p_net[0]
        v_val = float(v_net[0])
        pick = int(self.rng.choice(ACTIONS, p=pol / pol.sum()))
        how = "net"
        nodes, nps = None, None
        left = self.left

        if self.search is not None and (
            left is None or left >= max(MIN_LEFT, 3.0 * self.last_search)
        ):
            tic = time.monotonic()
            net0 = dict(self.eval.net.timing)
            try:
                sp, spol, _sq, sv = self.search.search_client(c)
                pick, pol, v_val, how = sp, spol, sv, "search"
                nodes = self.search.last_rollouts
            except Exception as e:  # noqa: BLE001
                log("search failed, playing net pick:", repr(e))
                traceback.print_exc(file=sys.stderr)
            self.last_search = time.monotonic() - tic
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
            log(
                f"search split: {split}; net {net_s:.2f} s (gpu {gpu_s:.2f}) "
                f"over {calls} calls, {rows} rows"
            )
            if how == "search" and nodes is not None and self.last_search > 0:
                nps = nodes / self.last_search

        self.decisions += 1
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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="pkmn.ai rby5 stdio arena bot")
    p.add_argument("--net", required=True, help="Path to RBY5NET1 .bin file")
    p.add_argument("--pool", required=True, help="Path to team pool (e.g. oak1500.txt)")
    p.add_argument(
        "--gpu",
        nargs="?",
        const="fp16_fast",
        default="off",
        help="Metal GPU mode: off|fp32|fp16|fp16_fast (flag alone -> fp16_fast)",
    )
    p.add_argument("--no-search", action="store_true")
    p.add_argument(
        "--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "4"))
    )
    p.add_argument("--shards", type=int, default=16)
    p.add_argument("--budget", type=int, default=512)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--types-a", type=int, default=3)
    p.add_argument("--types-b", type=int, default=3)
    p.add_argument("--act-rows", type=int, default=2048)
    args = p.parse_args(argv)

    t0 = time.monotonic()
    net, err = load_net(args.net, gpu="off", threads=args.threads)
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
    if not args.no_search:
        cfg = SearchConfig(
            joint=True,
            joint_mode="per_type",
            types_a=args.types_a,
            types_b=args.types_b,
            joint_budget=args.budget,
            rounds=args.rounds,
            depth=args.depth,
            act_rows=args.act_rows,
        )
        search = Rby5NativeSearch(
            evaluator, [args.pool], cfg, shards=args.shards, threads=args.threads
        )
    log(f"loaded in {time.monotonic() - t0:.2f} s; cfg={net.config}")
    send("/ready")

    bot = Bot(evaluator, search)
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
