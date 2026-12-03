"""Teacher -> oak battle net distillation, round 0's data (docs/distill.md).

The teacher plays itself in rby4's env (ataraxos_env's SelfPlay with
`state`), sampling its raw policy (EMA weights); the env records every game
as oak's CompressedFrames (src/battle_data.hpp's `oak`), each libpkmn update
labelled with the teacher's policies mapped onto libpkmn's legal choices and
its value (W + D/2, P1's side). Out: DIR/N.battle.data, oak's format, for
`python -m oak.scripts.battle --data-dir DIR`.

The teacher is picked by the checkpoint's size:
- pi4 (docs/pi4.md; the distillation's teacher, the user's, 2026-11-27): the
  perfect-info net on `pi4_obs` rows (one per battle, both players' policies
  and P1's value from one forward; light env), so `nash_value` and
  `empirical_value` are the same value.
- a Showdown-view net (rby4; 2026-11-26's round 0, by mistake: the teacher
  was to be pi4): each player's own view; both players' values averaged in
  `nash_value`, the first one in `empirical_value`.

    python -m oak.distill.gen_oak CKPT TEAMFILES... --out DIR --games 200000
"""

import argparse
import os
import time

import numpy as np
import torch

from oak import env as oak_env

PI4_INPUTS = ("state", "request", "choices", "n")


class Writer:
    """Finished games into DIR/N.battle.data, `per_file` games a file (a
    resumed run continues the numbering)."""

    def __init__(self, out, per_file, total):
        os.makedirs(out, exist_ok=True)
        self.out, self.per_file, self.total = out, per_file, total
        self.done = len([f for f in os.listdir(out) if f.endswith(".battle.data")])
        self.buf, self.in_buf, self.games, self.t0 = [], 0, 0, time.time()

    def add(self, env):
        data, n = env.take_oak()
        if n:
            self.buf.append(data)
            self.in_buf += n
            self.games += n
        if self.in_buf >= self.per_file or (self.games >= self.total and self.in_buf):
            path = os.path.join(self.out, f"{self.done}.battle.data")
            with open(path + ".tmp", "wb") as f:
                f.write(b"".join(self.buf))
            os.replace(path + ".tmp", path)
            self.done += 1
            dt = time.time() - self.t0
            print(
                f"{path}: {self.in_buf} games, total {self.games} ({self.games / dt:.1f} games/s, {dt:.0f}s) "
                f"capped {env.stats['capped']}",
                flush=True,
            )
            self.buf, self.in_buf = [], 0

    @property
    def finished(self):
        return self.games >= self.total


def make_env(args, light):
    env = oak_env.SelfPlay(
        args.battles,
        args.seed,
        teams=list(args.teams),
        max_turns=args.max_turns,
        threads=args.threads,
        state=True,
    )
    env.set_light(light)
    env.set_oak(True)
    return env


def run_showdown(args, dev, w):
    from oak.eval.agents import load_policy
    from oak.nn.causal.actor import make_actor

    net = load_policy(args.ckpt, dev)
    actor = make_actor(
        net, args.battles, dev, amp=dev.type == "cuda", graphs=bool(args.graphs)
    )
    env = make_env(args, light=False)
    obs = env.reset()
    while not w.finished:
        picks, logp, value = actor.act(obs)
        probs = logp.exp().cpu().numpy().astype(np.float32)
        wdl = torch.softmax(value, -1).cpu().numpy()  # (loss, draw, win), the decider's
        own = wdl[:, 2] + 0.5 * wdl[:, 1]
        p1 = np.where(obs["player"] == 0, own, 1.0 - own).astype(np.float32)
        env.set_oak_targets(probs, p1)
        obs = env.step(picks)
        w.add(env)


@torch.no_grad()
def run_pi4(args, dev, w):
    from oak.nn.pi4 import load_net

    net = load_net(args.ckpt, dev)
    amp = dev.type == "cuda" and bool(args.amp)
    env = make_env(args, light=True)
    env.reset()
    while not w.finished:
        o = env.pi4_obs(True)
        dec = o["dec"]
        x = [
            torch.from_numpy(np.ascontiguousarray(o[k])).to(dev, non_blocking=True)
            for k in PI4_INPUTS
        ]
        with torch.autocast(dev.type, torch.bfloat16, enabled=amp):
            value, logits = net(*x)
        probs = torch.softmax(logits.float(), -1)  # [R, 2, 9], 0 past n
        picks = torch.multinomial(probs.view(-1, probs.shape[-1]), 1).view(
            probs.shape[:2]
        )
        wdl = torch.softmax(value.float(), -1)  # (loss, draw, win), P1's
        v1 = (wdl[:, 2] + 0.5 * wdl[:, 1]).cpu().numpy()
        probs, picks = probs.cpu().numpy(), picks.cpu().numpy().astype(np.uint8)
        D = env.decisions
        # every decision is answered by exactly one (row, side)
        if not np.array_equal(
            np.bincount(dec[dec >= 0], minlength=D), np.ones(D, np.int64)
        ):
            raise RuntimeError(
                f"pi4_obs's dec doesn't cover the {D} decisions once each"
            )
        p = np.zeros((D, probs.shape[-1]), np.float32)
        v = np.zeros(D, np.float32)
        out = np.zeros(D, np.uint8)
        for s in (0, 1):
            m = dec[:, s] >= 0
            p[dec[m, s]] = probs[m, s]
            v[dec[m, s]] = v1[m]
            out[dec[m, s]] = picks[m, s]
        env.set_oak_targets(p, v)
        env.step(out)
        w.add(env)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("teams", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--games", type=int, default=200_000)
    p.add_argument("--battles", type=int, default=4096)
    p.add_argument(
        "--per_file", type=int, default=4096, help="games per .battle.data file"
    )
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--max_turns", type=int, default=300)
    p.add_argument(
        "--graphs", type=int, default=0, help="Showdown-view teachers: CUDA graphs"
    )
    p.add_argument("--amp", type=int, default=1, help="pi4: bf16 autocast on CUDA")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    from oak.nn.pi4 import is_pi4

    dev = torch.device(args.device)
    size = torch.load(args.ckpt, map_location="cpu", weights_only=False, mmap=True)[
        "config"
    ]["size"]
    w = Writer(args.out, args.per_file, args.games)
    print(f"teacher {args.ckpt} (size {size}), {args.games} games", flush=True)
    (run_pi4 if is_pi4(size) else run_showdown)(args, dev, w)


if __name__ == "__main__":
    main()
