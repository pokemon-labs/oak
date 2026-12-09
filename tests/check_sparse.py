"""Check --sparse-inputs against the dense path on real games (run on the box).

    python tests/check_sparse.py DATA_DIR [--games 20] [--device cuda]

For each game (every frame, oak's from_bytes): the sparse pairs scattered
back must equal the dense rows exactly, and a random clamp (discrete) net's
forward_batch must agree dense vs sparse, and with the old `inference` on
the OutputBuffer.
"""

import argparse
import glob
import os

import torch

import oak
import oak.train
import oak.torch


def scatter(idx, val, dim):
    out = torch.zeros(*idx.shape[:-1], dim)
    out.scatter_add_(-1, idx.long(), val)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data_dir")
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()

    files = sorted(glob.glob(os.path.join(a.data_dir, "*.battle.data")))
    games = []
    for f in files:
        games += oak.train.read_battle_data(f)
        if len(games) >= a.games:
            break
    games = games[: a.games]

    torch.manual_seed(0)
    net = oak.torch.BattleNetwork(activation=oak.torch.Activation.clamp).to(a.device)
    worst_in, worst_v, worst_p, worst_old = 0.0, 0.0, 0.0, 0.0
    frames_total = 0
    for data, n in games:
        dense = oak.train.EncodedBattleFrames.from_bytes(data, n)
        sparse = oak.train.SparseEncodedBattleFrames.from_bytes(data, n)
        d = oak.torch.Batch(dense, False, a.device).load(dense)
        s = oak.torch.Batch(sparse, True, a.device).load(sparse)
        for name, dim in (
            ("pokemon", oak.train.pokemon_in_dim),
            ("active", oak.train.active_in_dim),
            ("moves", oak.train.moves_in_dim),
        ):
            rebuilt = scatter(
                getattr(s, name + "_idx").cpu(), getattr(s, name + "_val").cpu(), dim
            )
            worst_in = max(
                worst_in, (rebuilt - getattr(d, name).cpu()).abs().max().item()
            )
        for t in oak.torch.Batch.TARGETS:
            assert torch.equal(getattr(d, t), getattr(s, t)), t
        with torch.no_grad():
            vd, pd = net.forward_batch(d)
            vs, ps = net.forward_batch(s)
            fin = torch.isfinite(pd)
            assert torch.equal(fin, torch.isfinite(ps))
            worst_v = max(worst_v, (vd - vs).abs().max().item())
            worst_p = max(worst_p, (pd[fin] - ps[fin]).abs().max().item())
            # the old OutputBuffer path, on CPU
            net_cpu = net.cpu()
            out = oak.torch.OutputBuffer(
                oak.train.OutputBuffer(n, net.pokemon_out_dim, net.active_out_dim)
            )
            net_cpu.inference(oak.torch.EncodedBattleFrames(dense), out, True)
            worst_old = max(worst_old, (out.value - vd.cpu()).abs().max().item())
            fc = fin.cpu()
            worst_old = max(
                worst_old,
                (out.policy_logit[fc] - pd.cpu()[fc]).abs().max().item(),
            )
            net.to(a.device)
        frames_total += n
    print(f"{len(games)} games, {frames_total} frames")
    print(f"inputs rebuilt vs dense: {worst_in:.2e}")
    print(f"value dense vs sparse: {worst_v:.2e}, policy logits: {worst_p:.2e}")
    print(f"value+policy forward_batch vs old inference: {worst_old:.2e}")
    ok = worst_in == 0 and worst_v < 1e-5 and worst_p < 1e-4 and worst_old < 1e-5
    print("OK" if ok else "MISMATCH")


if __name__ == "__main__":
    main()
