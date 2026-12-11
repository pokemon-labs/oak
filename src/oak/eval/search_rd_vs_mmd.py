"""Head-to-head comparison of Joint MMD vs Bayesian Replicator Dynamics
(`matrix` and `sample` modes) on GPU for rby5 checkpoints.

    python -m oak.eval.search_rd_vs_mmd CKPT TEAMFILE \
        [--battles 64] [--budget 512] [--device cuda] [--mem_frac 0.0]
"""

from __future__ import annotations

import argparse
import time

import torch

from oak.eval.agents import Rby5Agent, match_pi4, pi4_eval_env
from oak.nn import rby5 as rby5net
from oak.rl import metrics
from oak.search.mmd.rby5 import Rby5Search, Rby5SearchAgent
from oak.search.mmd.solver import SearchConfig
from oak.search.rd_rby5 import Rby5RdSearch, Rby5RdSearchAgent, RdConfig


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt", help="Path to rby5 checkpoint")
    p.add_argument("teams", nargs="+", help="Team file(s)")
    p.add_argument("--weights", default="ema", choices=["ema", "net"])
    p.add_argument(
        "--battles", type=int, default=64, help="Battles per side (swapped = 2x)"
    )
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--budget", type=int, default=512)
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--types_a", type=int, default=3)
    p.add_argument("--types_b", type=int, default=3)
    p.add_argument("--rd_iters", type=int, default=500)
    p.add_argument("--rd_lr", type=float, default=1.0)
    p.add_argument("--sample_rounds", type=int, default=16)
    p.add_argument("--sample_lr", type=float, default=0.5)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="cuda")
    p.add_argument("--mem_frac", type=float, default=0.0)
    args = p.parse_args()

    if args.device.startswith("cuda") and args.mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac)

    net = rby5net.load_net(args.ckpt, args.device, weights=args.weights)

    net_agent = Rby5Agent(net, args.device, amp=True)

    mmd_cfg = SearchConfig(
        joint=True,
        types_a=args.types_a,
        types_b=args.types_b,
        depth=args.depth,
        joint_budget=args.budget,
        rounds=4,
    )
    mmd_agent = Rby5SearchAgent(
        Rby5Search(net, args.teams, args.device, mmd_cfg, threads=args.threads, seed=1)
    )

    rd_mat_cfg = RdConfig(
        mode="matrix",
        types_a=args.types_a,
        types_b=args.types_b,
        depth=args.depth,
        budget=args.budget,
        rounds=4,
        rd_iters=args.rd_iters,
        lr=args.rd_lr,
        init_from_net=True,
        use_avg=True,
    )
    rd_mat_agent = Rby5RdSearchAgent(
        Rby5RdSearch(
            net, args.teams, args.device, rd_mat_cfg, threads=args.threads, seed=2
        )
    )

    rd_samp_cfg = RdConfig(
        mode="sample",
        types_a=args.types_a,
        types_b=args.types_b,
        depth=args.depth,
        budget=args.budget,
        rounds=args.sample_rounds,
        lr=args.sample_lr,
        init_from_net=True,
        use_avg=True,
    )
    rd_samp_agent = Rby5RdSearchAgent(
        Rby5RdSearch(
            net, args.teams, args.device, rd_samp_cfg, threads=args.threads, seed=3
        )
    )

    matchups = [
        ("mmd_joint", mmd_agent, "net_only", net_agent),
        ("rd_matrix", rd_mat_agent, "net_only", net_agent),
        ("rd_sample", rd_samp_agent, "net_only", net_agent),
        ("rd_matrix", rd_mat_agent, "mmd_joint", mmd_agent),
        ("rd_sample", rd_samp_agent, "mmd_joint", mmd_agent),
        ("rd_matrix", rd_mat_agent, "rd_sample", rd_samp_agent),
    ]

    for name_a, ag_a, name_b, ag_b in matchups:
        t0 = time.time()
        W = T = L = 0
        for i in range(0, args.battles, args.chunk):
            n = min(args.chunk, args.battles - i)
            env = pi4_eval_env(
                args.seed + i, args.teams, max_turns=300, threads=args.threads
            )
            w1, t1, l1 = match_pi4(env, ag_a, ag_b, n)
            l2, t2, w2 = match_pi4(env, ag_b, ag_a, n)
            W += w1 + w2
            T += t1 + t2
            L += l1 + l2
        g = W + T + L
        s = (W + T / 2) / g
        lo, hi = metrics.wilson(s, g)
        print(
            f"{name_a:10s} vs {name_b:10s}: {W:3d}-{T:2d}-{L:3d}  "
            f"score={s:.4f}  95%=[{lo:.3f}, {hi:.3f}]  ({time.time() - t0:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
