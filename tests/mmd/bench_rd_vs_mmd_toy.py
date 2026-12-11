"""Budget-normalized toy Bayesian matrix game benchmark: Joint MMD vs Replicator Dynamics.

Treats each cell `(a, b, i, j)` of a random 3x3-type Bayesian matrix game (up to
9 actions a side, matching rby5 search) as a noisy rollout oracle with known true
mean `Q_true[a, b, i, j] in [-1, 1]` (binary +/-1 win/loss draws with mean Q_true).

Compares strictly at identical total sample budgets `B in {128, 256, 512, 1024, 2048}`:
  1. `net_prior`   : starting net policy (0 samples)
  2. `mmd_joint`   : multi-round adaptive sampling + cell_means + solver.mmd (lam=0.022)
  3. `rd_mat_50`   : multi-round adaptive sampling + cell_means + bayes_nash_rd (50 iters)
  4. `rd_mat_500`  : multi-round adaptive sampling + cell_means + bayes_nash_rd (500 iters)
  5. `rd_sample`   : pure sample-based EXP3-IX replicator dynamics (logit += lr * adv)

Evaluates under two prior regimes:
  - `good_prior` : noisy near-BNE net (search should refine without overfitting noise)
  - `bad_prior`  : confident wrong net (search must move policy away from the prior)

Metrics (all evaluated against the noiseless ground-truth `Q_true`):
  - True Bayesian NashConv (exploitability of (p1, p2) on Q_true)
  - True EV vs BNE opponent (how much each method gets exploited by true Nash)
  - Policy movement: TV distance `0.5 * |p - pi_net|_1` and argmax flip rate
  - Pairwise H2H expected value on `Q_true` across methods at B=512

    python3 tests/mmd/bench_rd_vs_mmd_toy.py
"""

from __future__ import annotations

import ast
import importlib.util
import os

import numpy as np

# Load real `mmd`, `cell_means`, and `bayes_nash_rd` without needing native C++ ext.
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _load_solver():
    try:
        from oak.search.mmd.solver import cell_means, mmd

        return mmd, cell_means
    except ModuleNotFoundError:
        p = os.path.join(_ROOT, "src", "oak", "search", "mmd", "solver.py")
        spec = importlib.util.spec_from_file_location("oak_mmd_solver", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.mmd, mod.cell_means


def _load_rd():
    try:
        from oak.search.rd_rby5 import _softmax_masked, bayes_nash_rd

        return bayes_nash_rd, _softmax_masked
    except ModuleNotFoundError:
        p = os.path.join(_ROOT, "src", "oak", "search", "rd_rby5.py")
        with open(p) as f:
            tree = ast.parse(f.read(), filename=p)
        keep = [
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and n.name in ("_softmax_masked", "bayes_nash_rd")
        ]
        ns = {"np": np}
        exec(compile(ast.Module(body=keep, type_ignores=[]), p, "exec"), ns)
        return ns["bayes_nash_rd"], ns["_softmax_masked"]


mmd, cell_means = _load_solver()
bayes_nash_rd, _softmax_masked = _load_rd()


def bayesian_metrics(Q, w1, w2, p1, p2, g1, g2):
    """Exact Bayesian NashConv and per-player best-response gaps on Q_true."""
    q1 = np.einsum("abij,b,bj->ai", Q, w2, p2)
    q2 = -np.einsum("abij,a,ai->bj", Q, w1, p1)
    v1 = (p1 * q1).sum(axis=-1)
    v2 = (p2 * q2).sum(axis=-1)
    br1 = np.where(g1, q1, -np.inf).max(axis=-1)
    br2 = np.where(g2, q2, -np.inf).max(axis=-1)
    exp1 = float(((br1 - v1) * w1).sum())
    exp2 = float(((br2 - v2) * w2).sum())
    return exp1 + exp2, exp1, exp2


def expected_payoff(Q, w1, w2, p1, p2) -> float:
    return float(np.einsum("a,b,ai,abij,bj->", w1, w2, p1, Q, p2))


def sample_rollouts(rng, Q_true, counts):
    """Draw binary +/-1 rollout outcomes with mean Q_true for each cell count."""
    total = np.zeros_like(Q_true)
    nz = np.nonzero(counts)
    for a, b, i, j in zip(*nz):
        c = int(counts[a, b, i, j])
        p_win = 0.5 * (1.0 + np.clip(Q_true[a, b, i, j], -1.0, 1.0))
        wins = rng.binomial(c, p_win)
        total[a, b, i, j] = 2.0 * wins - c  # sum of c draws in {-1, +1}
    return total


def make_games(rng, n_games=40, A=3, B=3, C=6):
    """Generate random 3x3-type Bayesian matrix games + true BNE + good/bad priors."""
    games = []
    w1 = np.full(A, 1.0 / A)
    w2 = np.full(B, 1.0 / B)
    for _ in range(n_games):
        n1 = rng.integers(3, C + 1, size=A)
        n2 = rng.integers(3, C + 1, size=B)
        g1 = np.arange(C)[None, :] < n1[:, None]
        g2 = np.arange(C)[None, :] < n2[:, None]
        Q = rng.uniform(-0.9, 0.9, size=(A, B, C, C))
        Q *= g1[:, None, :, None] & g2[None, :, None, :]

        # Ground-truth BNE via low-lambda extragradient MMD
        u1 = np.where(g1, -np.log(n1[:, None]), -1e9)
        u2 = np.where(g2, -np.log(n2[:, None]), -1e9)
        l1_ne, l2_ne, q1_ne, q2_ne, _ = mmd(
            Q[None],
            w1,
            w2,
            u1[None],
            u2[None],
            1e-4,
            1e-4,
            g1[None],
            g2[None],
            eta=0.5,
            iters=15000,
            tol=1e-7,
            extra=True,
        )
        p1_ne, p2_ne = np.exp(l1_ne[0]), np.exp(l2_ne[0])
        v_ne = expected_payoff(Q, w1, w2, p1_ne, p2_ne)

        # Good prior: noisy softmax around BNE action values
        lp1_good = np.where(g1, q1_ne[0] / 0.12 + rng.normal(0, 0.5, size=(A, C)), -1e9)
        lp1_good -= np.logaddexp.reduce(lp1_good, axis=-1, keepdims=True)
        lp2_good = np.where(g2, q2_ne[0] / 0.12 + rng.normal(0, 0.5, size=(B, C)), -1e9)
        lp2_good -= np.logaddexp.reduce(lp2_good, axis=-1, keepdims=True)

        # Bad prior: confident on a random (often suboptimal) legal action
        lp1_bad = np.where(g1, rng.normal(0, 1.5, size=(A, C)), -1e9)
        for a in range(A):
            worst = int(np.argmin(np.where(g1[a], q1_ne[0, a], np.inf)))
            lp1_bad[a, worst] += 3.0
        lp1_bad -= np.logaddexp.reduce(lp1_bad, axis=-1, keepdims=True)

        lp2_bad = np.where(g2, rng.normal(0, 1.5, size=(B, C)), -1e9)
        for b in range(B):
            worst = int(np.argmin(np.where(g2[b], q2_ne[0, b], np.inf)))
            lp2_bad[b, worst] += 3.0
        lp2_bad -= np.logaddexp.reduce(lp2_bad, axis=-1, keepdims=True)

        games.append(
            dict(
                Q=Q,
                w1=w1,
                w2=w2,
                g1=g1,
                g2=g2,
                p1_ne=p1_ne,
                p2_ne=p2_ne,
                v_ne=v_ne,
                good=(lp1_good, lp2_good),
                bad=(lp1_bad, lp2_bad),
            )
        )
    return games


def run_mmd_joint(
    rng, g, lp1, lp2, budget, rounds=4, floor=0.25, shrink=1.0, alpha=0.002, beta=0.02
):
    Q_true, w1, w2, g1, g2 = g["Q"], g["w1"], g["w2"], g["g1"], g["g2"]
    A, B, C = Q_true.shape[0], Q_true.shape[1], Q_true.shape[2]
    lam = alpha + beta
    u1 = g1 / g1.sum(-1, keepdims=True)
    u2 = g2 / g2.sum(-1, keepdims=True)
    rho1 = np.where(g1, np.log(np.maximum(u1, 1e-300)), -1e9)
    rho2 = np.where(g2, np.log(np.maximum(u2, 1e-300)), -1e9)
    m1 = (alpha * rho1 + beta * lp1) / lam
    m2 = (alpha * rho2 + beta * lp2) / lam
    m1 = np.where(
        g1, m1 - np.logaddexp.reduce(np.where(g1, m1, -1e9), -1, keepdims=True), -1e9
    )
    m2 = np.where(
        g2, m2 - np.logaddexp.reduce(np.where(g2, m2, -1e9), -1, keepdims=True), -1e9
    )

    total = np.zeros_like(Q_true)
    count = np.zeros_like(Q_true)
    l1, l2 = m1[None].copy(), m2[None].copy()
    per_round = max(1, budget // rounds)
    legal = g1[:, None, :, None] & g2[None, :, None, :]

    for _ in range(rounds):
        s1 = (1.0 - floor) * np.exp(l1[0]) + floor * u1
        s2 = (1.0 - floor) * np.exp(l2[0]) + floor * u2
        prob = (s1[:, None, :, None] * s2[None, :, None, :]) / (A * B)
        counts = rng.multinomial(per_round, prob.reshape(-1) / prob.sum()).reshape(
            prob.shape
        )
        total += sample_rollouts(rng, Q_true, counts)
        count += counts
        Q_hat = cell_means(total, count, legal, shrink)
        l1, l2, _, _, _ = mmd(
            Q_hat[None],
            w1,
            w2,
            m1[None],
            m2[None],
            lam,
            lam,
            g1[None],
            g2[None],
            l1=l1,
            l2=l2,
            eta=1.0,
            iters=1000,
            tol=1e-5,
            extra=True,
        )
    return np.exp(l1[0]), np.exp(l2[0])


def run_rd_matrix(
    rng,
    g,
    lp1,
    lp2,
    budget,
    rounds=4,
    floor=0.25,
    shrink=1.0,
    rd_iters=500,
    lr=1.0,
    use_avg=True,
):
    Q_true, w1, w2, g1, g2 = g["Q"], g["w1"], g["w2"], g["g1"], g["g2"]
    A, B = Q_true.shape[0], Q_true.shape[1]
    u1 = g1 / g1.sum(-1, keepdims=True)
    u2 = g2 / g2.sum(-1, keepdims=True)
    init1 = np.where(g1, lp1, -np.inf)
    init2 = np.where(g2, lp2, -np.inf)
    p1 = _softmax_masked(init1, g1)
    p2 = _softmax_masked(init2, g2)

    total = np.zeros_like(Q_true)
    count = np.zeros_like(Q_true)
    per_round = max(1, budget // rounds)
    legal = g1[:, None, :, None] & g2[None, :, None, :]

    for _ in range(rounds):
        s1 = (1.0 - floor) * p1 + floor * u1
        s2 = (1.0 - floor) * p2 + floor * u2
        prob = (s1[:, None, :, None] * s2[None, :, None, :]) / (A * B)
        counts = rng.multinomial(per_round, prob.reshape(-1) / prob.sum()).reshape(
            prob.shape
        )
        total += sample_rollouts(rng, Q_true, counts)
        count += counts
        Q_hat = cell_means(total, count, legal, shrink)
        p1_avg, p2_avg, p1_last, p2_last, _, _ = bayes_nash_rd(
            Q_hat,
            w1,
            w2,
            g1,
            g2,
            init_logits1=init1,
            init_logits2=init2,
            iterations=rd_iters,
            lr=lr,
        )
        p1 = p1_avg if use_avg else p1_last
        p2 = p2_avg if use_avg else p2_last
    return p1, p2


def run_rd_sample(
    rng, g, lp1, lp2, budget, rounds=16, floor=0.25, lr=0.5, ix_gamma=0.05, use_avg=True
):
    Q_true, g1, g2 = g["Q"], g["g1"], g["g2"]
    A, B, C = Q_true.shape[0], Q_true.shape[1], Q_true.shape[2]
    u1 = g1 / g1.sum(-1, keepdims=True)
    u2 = g2 / g2.sum(-1, keepdims=True)
    l1 = np.where(g1, lp1, -np.inf)
    l2 = np.where(g2, lp2, -np.inf)
    p1 = _softmax_masked(l1, g1)
    p2 = _softmax_masked(l2, g2)
    p1_sum = np.zeros_like(p1)
    p2_sum = np.zeros_like(p2)
    per_round = max(1, budget // rounds)

    for _ in range(rounds):
        s1 = (1.0 - floor) * p1 + floor * u1
        s2 = (1.0 - floor) * p2 + floor * u2
        prob = (s1[:, None, :, None] * s2[None, :, None, :]) / (A * B)
        counts = rng.multinomial(per_round, prob.reshape(-1) / prob.sum()).reshape(
            prob.shape
        )
        total = sample_rollouts(rng, Q_true, counts)

        p1_sum += p1
        p2_sum += p2

        # Exact vectorized equivalent of per-sample EXP3-IX update in rd_rby5.py
        w_opp = p2 / np.maximum(s2, 1e-12)  # [B, C]
        w_own = p1 / np.maximum(s1, 1e-12)  # [A, C]
        # Sum over (b, j) of total[a,b,i,j] * w_opp[b,j], divided by (s1[a,i] + ix_gamma)
        q1_num = np.einsum("abij,bj->ai", total, w_opp) / (s1 + ix_gamma)
        n1_type = np.maximum(counts.sum(axis=(1, 2, 3)), 1.0)
        q1_hat = np.where(g1, q1_num / n1_type[:, None], 0.0)

        q2_num = -np.einsum("abij,ai->bj", total, w_own) / (s2 + ix_gamma)
        n2_type = np.maximum(counts.sum(axis=(0, 2, 3)), 1.0)
        q2_hat = np.where(g2, q2_num / n2_type[:, None], 0.0)

        adv1 = q1_hat - (p1 * q1_hat).sum(axis=-1, keepdims=True)
        adv2 = q2_hat - (p2 * q2_hat).sum(axis=-1, keepdims=True)
        l1 = np.where(g1, l1 + lr * adv1, -np.inf)
        l2 = np.where(g2, l2 + lr * adv2, -np.inf)
        p1 = _softmax_masked(l1, g1)
        p2 = _softmax_masked(l2, g2)

    if use_avg:
        return p1_sum / rounds, p2_sum / rounds
    return p1, p2


def main():
    rng = np.random.default_rng(0)
    games = make_games(rng, n_games=40, A=3, B=3, C=6)
    budgets = (128, 256, 512, 1024, 2048)

    methods = [
        ("mmd_joint", lambda r, g, l1, l2, B: run_mmd_joint(r, g, l1, l2, B)),
        (
            "rd_mat_50",
            lambda r, g, l1, l2, B: run_rd_matrix(r, g, l1, l2, B, rd_iters=50, lr=1.0),
        ),
        (
            "rd_mat_500",
            lambda r, g, l1, l2, B: run_rd_matrix(
                r, g, l1, l2, B, rd_iters=500, lr=1.0
            ),
        ),
        (
            "rd_samp_lr.5",
            lambda r, g, l1, l2, B: run_rd_sample(r, g, l1, l2, B, rounds=16, lr=0.5),
        ),
        (
            "rd_samp_lr2",
            lambda r, g, l1, l2, B: run_rd_sample(r, g, l1, l2, B, rounds=16, lr=2.0),
        ),
    ]

    for regime in ("good", "bad"):
        print(
            f"\n==================== PRIOR REGIME: {regime.upper()} (40 random 3x3x6 Bayesian games) ===================="
        )
        # Baseline net_prior stats
        nc_base, reg_base = [], []
        for g in games:
            lp1, lp2 = g[regime]
            p1, p2 = np.exp(lp1), np.exp(lp2)
            nc, _, _ = bayesian_metrics(
                g["Q"], g["w1"], g["w2"], p1, p2, g["g1"], g["g2"]
            )
            nc_base.append(nc)
            reg_base.append(
                g["v_ne"] - expected_payoff(g["Q"], g["w1"], g["w2"], p1, g["p2_ne"])
            )
        print(
            f"net_prior (B=0): NashConv={np.mean(nc_base):.4f} | Regret vs BNE={np.mean(reg_base):+.4f}"
        )

        hdr = f"{'budget':>6s} | {'method':12s} | {'NashConv':>8s} | {'Regret_NE':>9s} | {'TV_move':>7s} | {'flip%':>6s}"
        print(hdr)
        print("-" * len(hdr))
        policies_512 = {}
        for B in budgets:
            for name, fn in methods:
                ncs, regs, tvs, flips = [], [], [], []
                pols = []
                mrng = np.random.default_rng(1000 + B)
                for g in games:
                    lp1, lp2 = g[regime]
                    p1_0 = np.exp(lp1)
                    p1, p2 = fn(mrng, g, lp1, lp2, B)
                    pols.append((p1, p2))
                    nc, _, _ = bayesian_metrics(
                        g["Q"], g["w1"], g["w2"], p1, p2, g["g1"], g["g2"]
                    )
                    ncs.append(nc)
                    regs.append(
                        g["v_ne"]
                        - expected_payoff(g["Q"], g["w1"], g["w2"], p1, g["p2_ne"])
                    )
                    tvs.append(float(0.5 * np.abs(p1 - p1_0).sum(axis=-1).mean()))
                    flips.append(
                        float((p1.argmax(axis=-1) != p1_0.argmax(axis=-1)).mean())
                    )
                if B == 512:
                    policies_512[name] = pols
                print(
                    f"{B:6d} | {name:12s} | {np.mean(ncs):8.4f} | {np.mean(regs):+9.4f} | "
                    f"{np.mean(tvs):7.4f} | {100*np.mean(flips):5.1f}%"
                )
            print("-" * len(hdr))

        # Exact pairwise H2H EV matrix on Q_true at B=512 (symmetrized: P1=A vs P2=B minus P1=B vs P2=A / 2)
        print(
            f"\nPairwise H2H EV advantage at B=512 ({regime} prior; >0 means row beats col):"
        )
        names = [m[0] for m in methods]
        print(f"{'row \\ col':12s} " + " ".join(f"{n:>12s}" for n in names))
        for na in names:
            row = []
            for nb in names:
                if na == nb:
                    row.append(f"{'---':>12s}")
                    continue
                diffs = []
                for idx, g in enumerate(games):
                    p1a, p2a = policies_512[na][idx]
                    p1b, p2b = policies_512[nb][idx]
                    ev_ab = expected_payoff(g["Q"], g["w1"], g["w2"], p1a, p2b)
                    ev_ba = expected_payoff(g["Q"], g["w1"], g["w2"], p1b, p2a)
                    diffs.append(0.5 * (ev_ab - ev_ba))
                row.append(f"{np.mean(diffs):+12.4f}")
            print(f"{na:12s} " + " ".join(row))


if __name__ == "__main__":
    main()
