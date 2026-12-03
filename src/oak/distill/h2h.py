"""Distill evals (docs/distill.md): pi4 or an oak battle net against an oak
battle net (the student, ginger), policy only, in rby4's env (pi4/agents.py's
`match`: `a` plays P1 in the even battles, P2 in the odd ones, each battle's
first game counts). Every side samples its raw policy at temperature 1, as
oak's `vs --budget 1 --policy-mode p`.

The oak net runs in vanilla torch (oak.torch.BattleNetwork) on oak's battle
encoding rebuilt from `SelfPlay.pi_obs` (src/pi_env.hpp: oak's Encode::Battle
features, HP on the search cache's 50 buckets): pokemon = species one-hot,
status one-hot, HP; moves = id x PP-bucket multi-hot; active dense as is.

    python -m oak.distill.h2h A B [TEAMFILES...] [--battles 2048]

A is a pi4 checkpoint or a .battle.net, B a .battle.net. `--check` compares
the torch oak net against oak's C++ (one-iteration search's prior) on the
first decisions of each game, where every chance duration is 0, and exits.
"""

import argparse
import os
import time

import numpy as np
import torch

import oak.torch
import oak.train

from oak.eval import agents
from oak.rl import metrics

N_SPECIES, N_STATUS = 151, 15
POKEMON_DIM, MOVES_DIM = oak.train.pokemon_in_dim, oak.train.moves_in_dim


def load_oak(path):
    """A .battle.net, its dims from the sibling `args` (oak.scripts.battle's)
    when there is one, else oak's defaults."""
    dims = {}
    a = os.path.join(os.path.dirname(path), "args")
    if os.path.exists(a):
        kw = dict(l.strip().lstrip("-").split("=", 1) for l in open(a) if "=" in l)
        names = dict(
            phd="pokemon_hidden_dim",
            ahd="active_hidden_dim",
            mhd="moves_hidden_dim",
            pod="pokemon_out_dim",
            aod="active_out_dim",
            mod="moves_out_dim",
            hd="hidden_dim",
            vhd="value_hidden_dim",
            pohd="policy_hidden_dim",
        )
        dims = {k: int(kw[v]) for k, v in names.items() if v in kw}
    net = oak.torch.BattleNetwork(**dims)
    with open(path, "rb") as f:
        net.read_parameters(f)
    return net.eval()


def oak_logits(net, po):
    """pi_obs rows -> policy logits [D, 2, 9] over each side's choices
    (-inf past n) and P1's value [D]."""
    mon = torch.from_numpy(po["mon"]).long()  # [D, 2, 6, 6]
    hp = torch.from_numpy(po["hp"])
    D = mon.shape[0]
    alive = mon[..., 0] > 0
    pk = torch.zeros(D, 2, 6, POKEMON_DIM)
    pk.scatter_(3, (mon[..., :1] - 1).clamp(min=0), 1.0)
    pk.scatter_(3, N_SPECIES + mon[..., 1:2].clamp(min=0), 1.0)
    pk[..., N_SPECIES + N_STATUS] = hp
    mv = torch.zeros(D, 2, 6, MOVES_DIM + 1)
    mi = mon[..., 2:]
    mv.scatter_(3, torch.where(mi >= 0, mi, MOVES_DIM), 1.0)
    mv = mv[..., :MOVES_DIM]
    act = torch.from_numpy(po["active"])
    pk_o = net.pokemon_net(pk) * alive[..., None]
    mv_o = net.moves_net(mv) * alive[..., None]
    ac_o = net.active_net(act) * alive[..., :1]
    side = torch.cat([ac_o, torch.cat([pk_o, mv_o], -1).flatten(2)], -1)
    value, l1, l2 = net.main_net(side.flatten(1))
    logit = torch.stack([l1, l2], 1)  # [D, 2, policy_out_dim]
    idx = torch.from_numpy(po["policy"]).long()
    out = torch.gather(logit, 2, idx)
    n = torch.from_numpy(po["n"]).long()
    out = out.masked_fill(torch.arange(9)[None, None] >= n[..., None], float("-inf"))
    return out, value[:, 0]


class OakAgent:
    def __init__(self, net):
        self.net = net

    def start(self, battles):
        pass

    @torch.no_grad()
    def act(self, env, obs, rows):
        po = env.pi_obs()
        sub = {
            k: np.ascontiguousarray(po[k][rows])
            for k in ("mon", "hp", "active", "policy", "n")
        }
        lg, _ = oak_logits(self.net, sub)
        side = torch.from_numpy(obs["player"][rows].astype(np.int64))
        lg = lg[torch.arange(len(rows)), side]
        return torch.multinomial(torch.softmax(lg, -1), 1)[:, 0].to(torch.uint8).numpy()


def make(path, device):
    if path.endswith(".battle.net"):
        return OakAgent(load_oak(path))
    return agents.make_pi4_eval_agent(path, device, amp=False)


@torch.no_grad()
def check(path, teams, battles):
    """torch vs oak's C++ prior at each game's first decisions."""
    import oak
    import oak.search

    from oak import env as oak_env

    net = load_oak(path)
    cnet = oak.search.Network()
    cnet.read_parameters(path)
    env = oak_env.SelfPlay(
        battles, 7, teams=list(teams), max_turns=300, threads=1, state=True
    )
    obs = env.reset()
    po = env.pi_obs()
    lg, _ = oak_logits(net, po)
    worst, rows = 0.0, 0
    for i, (b, p) in enumerate(zip(obs["battle"], obs["player"])):
        out = oak.search.run(
            oak.Battle(env.battle_bytes(int(b))),
            oak.Durations(),
            oak.search.Iterations(1),
            oak.search.PUCB(1.0),
            oak.search.Node(),
            cnet,
        )
        side = out.p2 if p else out.p1
        k = int(po["n"][i, p])
        cp = np.array(side.prior[: side.k])
        tp = torch.softmax(lg[i, p, :k], -1).numpy()
        # options may repeat a libpkmn choice; compare as sorted multisets
        if side.k == k:
            worst = max(worst, float(np.abs(np.sort(cp) - np.sort(tp)).max()))
            rows += 1
    print(f"{rows} decisions compared, max |prior diff| {worst:.2e}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b", nargs="?")
    p.add_argument("teams", nargs="*")
    p.add_argument("--battles", type=int, default=2048)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max_turns", type=int, default=300)
    p.add_argument("--device", default="cpu")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    teams = args.teams or [
        os.path.join(os.path.dirname(__file__), "../arena/oak1500.txt")
    ]
    if args.check:
        return check(args.a, teams, 64)
    a, b = make(args.a, args.device), make(args.b, args.device)
    w = t = l = 0
    t0 = time.time()
    for c in range(0, args.battles, args.chunk):
        env = agents.pi4_eval_env(args.seed + c, teams, args.max_turns, args.threads)
        dw, dt, dl = agents.match_pi4(env, a, b, min(args.chunk, args.battles - c))
        w, t, l = w + dw, t + dt, l + dl
        n = w + t + l
        lo, hi = (
            metrics.wilson((w + 0.5 * t) / n, n)
            if hasattr(metrics, "wilson")
            else (float("nan"),) * 2
        )
        print(
            f"{n} games: {w}-{t}-{l} score {(w + 0.5 * t) / n:.3f} [{lo:.3f}, {hi:.3f}] "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
