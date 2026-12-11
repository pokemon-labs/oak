# Test-time search: Joint MMD and Replicator Dynamics

For research peers and their agents. Read this alongside the Ataraxos paper
(arXiv 2511.07312, "Superhuman AI for Stratego…", Methods and SI S3). With
both, you should be able to reimplement our search from scratch. The
code is not public, so everything needed is stated here.

Domain: Gen 1 OU Pokémon singles. Both players move at once, the game is
stochastic, and teams are hidden. There are at most 9 legal choices a side
(4 moves + 5 switches; `C = 9` below), and a game lasts tens of turns.
Values are from our side, win-minus-loss, in `[-1, 1]`.

Summary: the paper's search computes one KL-regularized best response to
the opponent's *net* policy. We keep the payoff table `Q_AB(i, j)` over both
players' root choices and solve a small Bayesian game of guessed teams at the
root. We study two game solvers over this root table:
1. **Joint Magnetic Mirror Descent (MMD)** with extragradient steps
   (`src/oak/search/mmd/solver.py`, `src/oak/search/mmd/rby5.py`), anchoring
   both players to their own nets. Plain simultaneous MMD cycles at any step
   size that converges in reasonable time; extragradient cancels the
   skew-symmetric rotation. When the opponent has one choice, Joint MMD
   reduces exactly to the paper's closed form.
2. **Bayesian Replicator Dynamics (RD)** (`src/oak/search/rd_rby5.py`), both
   on the empirical payoff matrix (`mode="matrix"`) and directly from sampled
   rollouts (`mode="sample"`). In logit space, MMD is literally Replicator
   Dynamics plus linear pull-back (weight decay) toward the magnet logits.

---

## Notation and definitions

Throughout this document, player 1 is **us** (maximizing) and player 2 is the
**foe** (minimizing; zero-sum payoff `-Q`).

| Symbol | Meaning |
| --- | --- |
| `C` | Action-slot width (`C = 9`: 4 moves + 5 switches). |
| `i, j` | Root action indices in `0..C-1` for us (`i`) and the foe (`j`). |
| `A, B` | Type indices for us (`A = 0..n_A - 1`, `A0` = our real team) and the foe (`B = 0..n_B - 1`). |
| `w1_A, w2_B` | Type prior probabilities (`sum_A w1_A = 1`, `sum_B w2_B = 1`); uniform `1/n_A, 1/n_B` in search. |
| `omega_AB` | Product type weight `w1_A * w2_B`. |
| `g1_A, g2_B` | Boolean legal-action masks of shape `[C]` for type `A` and type `B`. |
| `Q_AB(i, j)` | Estimated expected root value in `[-1, 1]` for us when type pair `(A, B)` plays `(i, j)`. |
| `pi1_A, pi2_B` | Net's root policy distribution over legal actions for type `A` / `B`. |
| `rho1_A, rho2_B` | Training magnet distribution (half moves, half switches, uniform within each legal group). |
| `alpha, beta, foe_beta` | Regularization weights on `rho` (`alpha`) and on the net prior (`beta` for us, `foe_beta` for the foe; default `foe_beta = beta`). |
| `lam1, lam2` | Total KL regularization weights: `lam1 = alpha + beta`, `lam2 = alpha + foe_beta`. |
| `m1_A, m2_B` | Combined magnet log-policies: `normalize((alpha log rho + beta_side log pi) / lam_side)`. |
| `l1_A, l2_B` | Solver policy logits (log-policies when normalized with `normalize`). |
| `p1_A, p2_B` | Solver policies `softmax(l)` over legal actions (`p = exp(l)` when `l` is normalized). |
| `q1_A(i), q2_B(j)` | Expected action values under the opponent's current policy: `q1_A(i) = sum_B w2_B sum_j Q_AB(i, j) p2_B(j)`, `q2_B(j) = -sum_A w1_A sum_i Q_AB(i, j) p1_A(i)`. |
| `v1_A, v2_B` | Expected value of a type's current policy: `v1_A = <p1_A, q1_A>`, `v2_B = <p2_B, q2_B>`. |
| `adv1_A, adv2_B` | Action advantages: `adv1_A(i) = q1_A(i) - v1_A`, `adv2_B(j) = q2_B(j) - v2_B`. |
| `eta` | Step size in MMD; `lr` is the logit step size in Replicator Dynamics. |
| `normalize(x, g)` | Masked log-softmax: set `x = -1e9` (or `-inf`) where `~g`, then subtract `logsumexp(x)`. |
| `NashConv(p1, p2)` | Bayesian exploitability on ground-truth `Q`: `sum_A w1_A (max_{i in g1_A} q1_A(i) - v1_A) + sum_B w2_B (max_{j in g2_B} q2_B(j) - v2_B) >= 0` (`0` iff exact Bayesian Nash Equilibrium). |

---

## 1. Vanilla Ataraxos search (the paper's, as we first ran it)

At a root decision with `n` legal choices `i`:

1. Sample hidden states (worlds) from a belief model. In the paper this is
   `~1000 / n` samples; ours is `budget / (reps * n)` worlds with `reps = 2`.
2. For every `(world, choice i)`, run rollouts. Our first choice is forced to
   `i`. After that, **both sides sample their nets**, including the
   opponent's root action, which comes from `pi2` on its sampled information
   state. The leaf comes `depth` turns later and is scored by the value head:
   `P(win) - P(loss)`. A finished game scores `+1 / 0 / -1`.
3. `q1(i)` is the mean leaf value over choice `i`'s rollouts.
4. Play a draw from the closed-form regularized update (`lam1 = alpha + beta`):

   ```
   p1_search = argmax_p <q1, p> - alpha KL(p || rho1) - beta KL(p || pi1)
             ∝ [ e^{q1} · rho1^alpha · pi1^beta ]^(1 / lam1)
             = softmax(q1 / lam1 + m1)
   ```

   The paper uses `alpha = 0.002`, `beta = 0.02` (`lam1 = 0.022`). Our `rho`
   puts half the mass on moves and half on switches, uniform within each
   group, all of it on one group if the other is empty.

We keep this search as the baseline.

### What goes wrong

`q1(i) = E_{j ~ pi2}[ Q(i, j) ]`. The opponent's root action is averaged
under its **net prior**, and that prior is held fixed. So the update is a
(regularized) best response to the net's prediction of the opponent. When
the prediction is confident and wrong, the search commits hard to the
counter of an action the opponent never plays. Our vanilla ladder bot kept
using Sing into a paralyzed Tauros. The search was best-responding to a
predicted switch, and the switch never came. The real opponent also
reacts to *our* policy, which vanilla search cannot represent: it has no
model of what the foe does if we change our play.

The fix is to let the opponent respond inside the search. Keep the
opponent's root action as a separate table axis instead of averaging it
out. Then solve for both players' policies together.

A note on a dead end: iterating the one-sided update (`p1' = softmax(q1(p2)/lam1 + m1)`,
`p2' = softmax(q2(p1)/lam2 + m2)`) simultaneously on both sides cycles
violently at `lam = 0.022` (overshooting by `~||Q|| / lam ≈ 45x`), and with
no magnet it collapses onto a single action. The regularization toward each
side's net keeps the joint solution sensible, and extragradient MMD (or
time-averaged RD) solves the simultaneous coupling cleanly.

---

## 2. Modified search: tabularize the opponent's response

### 2.1 Bayesian game over types

Teams are hidden on both sides, so the root game is a small Bayesian game:

- **Our types** `A = 0..n_A - 1` (`n_A = 3`):
  - `A0` is our real team.
  - `A1..A{n_A - 1}` are our team *as the opponent might believe it*. They
    keep everything the opponent has seen of us, including our exact HP.
    Our unrevealed Pokémon, and the unused moves of revealed Pokémon (the
    active's included), are resampled by the same sampler we use for the
    foe, run on the foe's view of us.
- **The opponent's types** `B = 0..n_B - 1` (`n_B = 3`) are independent draws
  from our belief sampler over the foe's team. Ours is a history-consistent
  sampler over a team pool. The paper's belief net plays this role.
- Type weights `w1_A = 1 / n_A` and `w2_B = 1 / n_B` are **uniform**. Draws
  are not deduped, so a repeated draw counts twice.

Each type has its own information state: its history rebuilt as that type
would have seen it (or stateless observation in `rby5`). That gives the
type's net root policy `pi1_A` (or `pi2_B`), which is used in its magnet.
`A0` uses the real actor's view and policy. A type with one legal choice at
the root (or one that waits) has one choice.

Why our side needs types too: with only `A0`, the opponent's response
would condition on our real hidden team. That is information it does not
have, and it makes the search over-pessimistic. With types, each opponent
type `B` responds to our *mixture* over `A`. Each of our types responds to
the mixture over `B`.

### 2.2 Rollouts fill a cell table

A rollout is assigned a **cell** `(A, B, i, j)`. The world is `B`'s sampled
world, with our side replaced by `A`'s team. Our root choice is forced to
`i` and **the opponent's root choice is forced to `j`**. Hidden counters
and the RNG seed are fresh for every rollout. After the root, both sides
sample their nets, our net with `A`'s view and theirs with `B`'s, for
`depth` turns. The leaf value is the same as in vanilla search.

For each cell we keep the sum of values `total[A, B, i, j]` and the count
`count[A, B, i, j]`. These are kept apart from the policies, so the policies
can change without invalidating the data.

**Never accumulate `q` across solves.** `q1_A` depends on `p2`, and `p2`
moves every round. Store the cell sums `total` and counts `count`, and
recompute `q1, q2` from `Q_AB` at every solve.

### 2.3 Cell means: filling and shrinking

Inside each `(A, B)` block, over its legal `i x j` (`g1_A(i) & g2_B(j)`):

```
row(i)     = mean value of the block's rollouts with our choice i (any j)
col(j)     = mean value of the block's rollouts with foe choice j (any i)
prior_ij   = mean(row(i), col(j))    if both exist
           = whichever one exists    if only one does
           = the block's overall mean, if the block has any rollouts
           = 0                       otherwise
Q_AB(i, j) = (total_ij + s · prior_ij) / (count_ij + s)      s = shrink = 1
```

Illegal cells are `0`, and they are masked out everywhere else. An empty
cell reads as its prior. A cell with one rollout sits halfway between that
rollout and the prior. Without this step, a single lucky rollout in a thin
cell can swing the equilibrium.

### 2.4 Objective and fixed point

`per_type` mode (the default) treats each type as its own player, in
agent form. With `lam1 = alpha + beta` for us and `lam2 = alpha + foe_beta`
for the foe:

```
q1_A(i) =  sum_B w2_B sum_j Q_AB(i, j) p2_B(j)
q2_B(j) = -sum_A w1_A sum_i Q_AB(i, j) p1_A(i)

m1_A = normalize((alpha log rho1_A + beta     log pi1_A) / lam1, g1_A)
m2_B = normalize((alpha log rho2_B + foe_beta log pi2_B) / lam2, g2_B)

Each type maximizes <q, p> - lam KL(p || exp(m)). The fixed point (the
KL-regularized / quantal-response Bayesian equilibrium) is:

  p1_A ∝ exp(m1_A + q1_A / lam1) = [ e^{q1_A} rho1_A^alpha pi1_A^beta     ]^(1 / lam1)
  p2_B ∝ exp(m2_B + q2_B / lam2) = [ e^{q2_B} rho2_B^alpha pi2_B^foe_beta ]^(1 / lam2)
```

Each side's equilibrium policy is the paper's closed form, but `q` now
depends on the other side's *equilibrium* policy instead of its fixed net
prior. If the foe has one choice everywhere, `q1` equals the vanilla `q`
and the result is exactly the vanilla update (verified to `1e-6`, section 7).
In the unregularized limit `lam1, lam2 -> 0`, this fixed point converges to
an exact Bayesian Nash Equilibrium (`NashConv -> 0`).

### 2.5 Solving with MMD and extragradient

**MMD step** (Sokota et al. 2022, magnetic mirror descent), in log-space,
for every type of both players at once, with step `eta`:

```
step(l1, l2; at1, at2):                  # q read at the policies (at1, at2)
    q1 = q1(exp(at2)); q2 = q2(exp(at1))   # formulas in 2.4
    l1' = normalize((l1 + eta q1 + eta lam1 m1) / (1 + eta lam1), g1)
    l2' = normalize((l2 + eta q2 + eta lam2 m2) / (1 + eta lam2), g2)
```

The fixed point of this map is exactly the equilibrium in 2.4: setting
`l' = l` gives `lam l = q + lam m + const`.

**Plain MMD cycles.** Plain simultaneous MMD (`l <- step(l; at = l)`)
converges in a two-player zero-sum game only for `eta <= ~lam / L^2`, with
`L ~ max |Q|` (about `1` here). The skew-symmetric bilinear coupling
`(Q, -Q^T)` rotates the iterates, and the regularizer's per-step contraction
`1 / (1 + eta lam)` has to beat that rotation. With `lam = 0.022`,
`eta ≈ 0.005–0.02` contracts only `~eta · lam ≈ 1e-4` per step, so
convergence takes over 20k iterations. Any step large enough to finish
quickly (`eta = 1`) orbits the fixed point instead of reaching it.

**Our fix: extragradient (mirror-prox).** Take a half step to a lookahead
point `(h1, h2)`, then take the real step from the *original* iterate
`(l1, l2)` with `q` read at the lookahead:

```
l1, l2 = m1, m2                               # first solve; later solves warm-start (2.6)
repeat up to iters = 2000 times:
    h1, h2 = step(l1, l2; at = (l1, l2))      # lookahead
    n1, n2 = step(l1, l2; at = (h1, h2))      # real step, q from the lookahead
    d = max |exp(n) - exp(l)|  over both players, all types, all choices
    l1, l2 = n1, n2
    if d < tol: break                         # tol 1e-5 (joint), 1e-4 (training)
```

Reading `q` at the lookahead cancels the first-order skew-symmetric rotation.
That makes the method stable for `eta < ~1 / L` whatever `lam` is, so we use
**`eta = 1`**. The fixed point does not change. Measured on `3x3` types with
9 choices: about 430 iterations to `1e-5` (~40 ms numpy), and about 330 when
warm-started inside the search. Plain MMD at `eta = lam / 4` hits the 20k
cap. Linear convergence of entropy-regularized extragradient is known (Cen,
Wei & Chi 2021); we use the KL-to-magnet version.

Our C++ port of the one-type-a-side case (used in training, section 6) uses
the same steps and the same stopping rule, and matches the numpy version to
`1e-7`.

### 2.6 Rounds: allocating the budget

The budget is `budget` rollouts per root over `rounds` rounds, with
`per_round = budget / rounds`. Each root keeps its cell sums and its current
`(l1, l2)` across rounds.

```
policies p1_A, p2_B := exp(m1_A), exp(m2_B)   # before the first solve
for round in 1..rounds:
    s1_A = (1 - floor) p1_A + floor · uniform(g1_A)       floor = 0.25
    s2_B = (1 - floor) p2_B + floor · uniform(g2_B)
    P(cell A, B, i, j) ∝ w1_A w2_B s1_A(i) s2_B(j)
    counts ~ Multinomial(per_round, P)        # rollouts per cell this round
    run them, add to total and count
    Q = cell_means(total, count, legal, shrink)           # 2.3
    (l1, l2) = MMD(Q), warm-started from the last round   # 2.5
```

The rounds put the samples where the current equilibrium puts its mass.
The floor keeps every legal cell sampled now and then, so a cell's value
can change the solution. A table of `n_A · n_B · C · C` cells (up to 729) is
far too many for uniform coverage at our budgets.

### 2.7 What we play

We sample our move from `p1_A0`, the real team's policy from the last
solve. There is no further mixing. The reported `q` is `q1_A0`.

### 2.8 `per_pair` mode (alternative, not the default)

This mode solves an independent two-player game for each pair `(A, B)`,
with `w1 = w2 = 1` inside each. It plays `sum_B w2_B p1_{A0,B}`. For round
sampling, our type `A`'s policy is `mean_B p1_AB` and the foe's type `B`'s is
`mean_A p2_AB`. With one type a side it equals `per_type` (check 3 in
section 7). It lets each of our types condition on the foe's type, which is
information we do not have, so `per_type` is the principled one. In the
league, one `per_pair` config came second (`d8r2`, +184 over 15 games) and
another was retired (`d4r2`), so the data doesn't separate the two modes
(section 5).

---

## 3. Full Joint MMD algorithm (one root)

```
inputs: root, net, belief sampler, cfg
types:
  A0 = real; A1..A{n_A - 1} = resample our hidden info from the foe's view
  B0..B{n_B - 1} = belief samples of the foe
  for each type: build its obs, run the net at the root -> pi_type, legal mask g_type
  m_type = normalize((alpha log rho_type + beta_side log pi_type) / lam_side, g_type)
cells: total[A, B, i, j] = 0, count[A, B, i, j] = 0
l1, l2 = None
for round in 1..rounds:
    p1, p2 = exp(l1), exp(l2)  (or exp(m1), exp(m2) if l is None)
    draw per_round cells by 2.6, run each rollout:
        world = B's world with our side as A; fresh seed and hidden counters
        force (i, j) at the root; both nets play depth turns
        value = P(win) - P(loss) at our next decision, or +1/0/-1 if the game ended
    accumulate total, count
    Q = cell_means(total, count, legal, shrink)
    l1, l2 = extragradient_MMD(Q, w1, w2, m1, m2, lam1, lam2, start = l1, l2)
play i ~ exp(l1_A0)
```

Many roots run together: every rollout decision of every root goes in one
net batch per step. That is an engineering detail and does not change the
algorithm.

---

## 4. Replicator Dynamics (RD) search and the logit-space connection to MMD

An alternative to MMD is **discrete-time Replicator Dynamics** (multiplicative
weights / Hedge in logit space, implemented for Bayesian games in
`~/bayes-nash/bayes_nash.py` and integrated into `oak` in
`src/oak/search/rd_rby5.py`).

### 4.1 Exact logit-space connection: MMD = RD + magnet weight decay

Rewrite the MMD update in 2.5 purely as an additive update on the logits
`l' = l + Delta l`. Subtracting `l` from both sides of
`l' = (l + eta q + eta lam m) / (1 + eta lam)` and defining the effective
step size `eta_eff = eta / (1 + eta lam)`:

```
MMD (logit-first form):
    l <- l + eta_eff * (adv - lam * (l - m))

Replicator Dynamics (unregularized, lam = 0):
    l <- l + lr * adv
```

Replacing `q` with `adv = q - <p, q>` does not change the policy after
`softmax`, since subtracting a constant per type cancels in normalization.

This makes the relationship between the two algorithms exact:

- **MMD is Replicator Dynamics plus linear pull-back (`-lam * (l - m)`)** —
  literally L2 weight decay in logit space toward the magnet logits `m`.
  - Setting the bracket to zero gives `adv - lam * (l - m) = 0`, i.e.
    `l = m + q / lam + const`, the exact Ataraxos fixed point (2.4).
  - **Gauge requirement:** `l` and `m` must share the same additive gauge
    (either both `normalize`d via `log_softmax` or both zero-meaned over
    legal actions) so `l - m` is not polluted by arbitrary constant shifts in
    raw logits.
  - **Step-size cap:** in `solver.py`'s fractional form, `eta_eff * lam =
    eta * lam / (1 + eta * lam) < 1` automatically; in raw additive form,
    `lr * lam < 1` is required so the pull-back does not overshoot.
  - **Extragradient** keeps the exact same additive form, simply evaluating
    `adv` at the lookahead logits `l_{t + 1/2}` instead of `l_t`.
- **Last-iterate vs time-average:** because Replicator Dynamics has `lam = 0`
  and no lookahead, its *last iterate* orbits around the Bayesian Nash
  Equilibrium under skew-symmetric coupling `(Q, -Q^T)`. Its **time-averaged
  policy** `bar_p = (1 / T) sum_{t=1}^T p^(t)` converges to unregularized BNE
  (`NashConv -> 0`) at `O(1 / sqrt(T))` (or `O(1 / T)` with `lr` tuning).
  Extragradient MMD converges in the *last iterate* at a linear rate to the
  KL-regularized equilibrium.
- **Explicit tether vs implicit early-stopping prior:** when RD is initialized
  at the raw net logits (`l1_A = log pi1_A`, `l2_B = log pi2_B`) instead of
  uniform `0`, the initial logits act as a *decaying* prior whose influence
  scales as `~1 / (T * lr)`. Running few RD steps (e.g. `T = 50`) strongly
  anchors to the net (analogous to large `beta` in MMD); running `T -> inf`
  washes out the prior completely and solves the unregularized empirical
  payoff matrix `Q`.

### 4.2 Two RD search formulations (`src/oak/search/rd_rby5.py`)

In `~/bayes-nash/bayes_nash.py`, the Bayesian RD update weights each type
pair `(A, B)` by `omega_AB = w1_A * w2_B`:

```
for t = 1..T:
    p1_A = softmax(l1_A, g1_A);   p2_B = softmax(l2_B, g2_B)
    p1_sum += p1;                 p2_sum += p2
    r1_AB(i) =  sum_j Q_AB(i, j) p2_B(j)
    r2_AB(j) = -sum_i Q_AB(i, j) p1_A(i)
    v_AB     =  sum_i p1_A(i) r1_AB(i)
    l1_A    +=  lr * sum_B omega_AB * (r1_AB - v_AB)
    l2_B    +=  lr * sum_A omega_AB * (r2_AB + v_AB)
return bar_p1 = p1_sum / T, bar_p2 = p2_sum / T
```

*(Note: multiplying by `omega_AB = w1_A * w2_B` scales type `A`'s effective
step size by `w1_A`; for uniform `w1_A = 1 / n_A`, this is equivalent to
scaling `lr` by `1 / n_A`.)*

We implement two search modes over `Rby5Rollouts` (`RdConfig`):

1. **Empirical-matrix RD (`mode="matrix"`):** uses the exact same multi-round
   adaptive cell sampling (`rounds = 4`, `floor = 0.25`) and empirical cell
   table `(total, count)` + `cell_means(..., shrink = 1)` as Joint MMD, then
   runs `bayes_nash_rd` on `Q` initialized from the net's root log-probs and
   returns `bar_p1_A0`. Setting `rounds = 1, floor = 1.0` reduces to a single
   uniform pass over all cells.
2. **Sample-based / bandit RD (`mode="sample"`):** skips solving a payoff
   matrix. Over `rounds` small batches (e.g. `16` rounds of `budget / 16`
   rollouts), it samples `(A, B, i, j)` from `(s1, s2)` (`floor = 0.25`),
   forms EXP3-IX importance-weighted action-value estimates per type (with
   opponent reweighting `p2 / s2` and denominator `s1 + ix_gamma`), updates
   the logits directly (`l1_A += lr * adv1_hat`, `l2_B += lr * adv2_hat`),
   and returns the time-averaged policy across rounds.

### 4.3 Budget-normalized toy benchmark (`tests/mmd/bench_rd_vs_mmd_toy.py`)

Tested locally on 40 random `3x3`-type, up-to-6-action Bayesian matrix games
with noisy binary `+/-1` rollout draws (`E[draw] = Q_true`), strictly
budget-normalized by total cell samples `B in {128, 256, 512, 1024, 2048}`,
under two prior regimes:
- **Good prior:** noisy softmax around the true BNE (`NashConv = 0.213` at `B = 0`).
- **Bad prior:** confident on a suboptimal action (`NashConv = 0.679` at `B = 0`).

| Budget `B` | `mmd_joint` (`lam=.022`) | `rd_mat_50` | `rd_mat_500` | `rd_samp` (`lr=.5`) | `rd_samp` (`lr=2`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Good prior** (`NashConv` on `Q_true`, ↓) | | | | | |
| 128 | 0.4248 | **0.2643** | 0.4605 | 0.2691 | 0.3660 |
| 512 | 0.2559 | 0.1984 | 0.2525 | **0.1923** | 0.2367 |
| 2048 | **0.1146** | 0.1285 | 0.1189 | 0.1656 | 0.1599 |
| **Bad prior** (`NashConv` on `Q_true`, ↓) | | | | | |
| 128 | 0.4865 | 0.5363 | 0.4625 | 0.5508 | **0.4332** |
| 512 | **0.3034** | 0.4424 | 0.3459 | 0.5677 | 0.3845 |
| 2048 | 0.1846 | 0.4032 | **0.1634** | 0.5903 | 0.3499 |

Pairwise H2H EV at `B = 512` on `Q_true`:
- **Good prior:** `mmd_joint` vs `rd_mat_500` = `-0.0027` (even), vs `rd_samp(lr=.5)` = `+0.0120`, vs `rd_samp(lr=2)` = `+0.0072`.
- **Bad prior:** `mmd_joint` beats every RD variant: vs `rd_mat_500` = `+0.0129`, vs `rd_mat_50` = `+0.0715`, vs `rd_samp(lr=2)` = `+0.0453`, vs `rd_samp(lr=.5)` = `+0.1100`.

Main conclusions:
1. **Always keep the empirical `Q` table.** Sample-based bandit RD discards
   previous rounds' samples, eats importance-weighting variance (`1 / s`),
   and stalls as budget grows (`NashConv` stays at `0.35–0.59` on bad priors
   at `B = 2048`).
2. **Matrix RD (`rd_mat_500`) closely tracks `mmd_joint`.** Once both share
   the empirical `Q` table, they move the policy nearly the same distance and
   are within noise on H2H at `B = 512`. At high budget (`B = 2048`) under a
   bad prior, `rd_mat_500` slightly edges out `mmd_joint` (`0.163` vs `0.185`)
   because RD lets the bad prior wash out while MMD keeps its permanent
   `lam = 0.022` tether.
3. **Prior-strength tradeoff at low budget.** With a good prior and thin cell
   counts (`B = 128–256` over ~324 cells), both `mmd_joint (lam = 0.022)` and
   `rd_mat_500` overfit rollout noise and worsen `NashConv` relative to the
   raw net. Stronger prior anchoring (`rd_mat_50`, or larger `beta` in MMD)
   wins on good priors up to `B = 1024`, at the cost of under-correcting bad
   priors.

---

## 5. Settings and results

### Settings

| Setting | Value | Notes |
| --- | --- | --- |
| `alpha, beta` | `0.002, 0.02` | the paper's; `lam = 0.022` |
| `foe_beta` | `= beta` | |
| magnet `rho` | half moves / half switches, uniform within | |
| types | `3 x 3`, uniform weights | `per_type` |
| `budget, rounds` | `1024, 4` | 256 rollouts a round |
| `depth` | `4` turns | |
| `floor, shrink` | `0.25, 1` | |
| MMD | extragradient, `eta = 1`, `<= 2000` iters, `tol = 1e-5` | warm-started across rounds |

These are the settings for our Showdown and pkmn.ai bot `applemagpie`. In
the league notation below it is `d4r4b1k3x3_team`. Speed on a 3060: about
`0.7 s` a search.

### Search league

Both sides searched, with `rby4 ckpt1750`. Elo is relative to the vanilla
search, from 361 games. Config names read
`d{depth}r{rounds}b{budget in k}{n_A}x{n_B}_{team = per_type | pair = per_pair}`.

| Config | Elo vs vanilla | Games W-L |
| --- | --- | --- |
| `d4r4b1k3x3_team` | +228 | 22-10 |
| `d8r2b2k3x3_pair` | +184 | 10-5 |
| `d4r4b2k1x1_team` | +181 | 14-8 |
| `d4r8b2k3x3_team` | +148 | |
| `d4r4b2k3x3_team` | +148 | 42-22 |
| `d4r2b2k3x3_team` | +72 | 30-29 |

What we took from it: **rounds matter most** (`r4 > r2 > r1`, and `r1` was
retired). At `r4`, half the budget is fine. Depth 8 and `r4` do not stack.
`1x1` (no type uncertainty, just the opponent-response table) also came out
well ahead of vanilla (+181). Sample sizes are small, so treat these as
directions, not exact gaps.

---

## 6. Variant: search during self-play training (perfect information)

This is the same machinery, cut down for a perfect-information trainer.
It is used on a share `p` of decisions, KataGo style.

- One type a side (no hidden information). The magnet is the **net prior
  alone**: `alpha = 0`, `lam = beta = 0.03`.
- One round, so the cells are drawn from the priors: each of the
  `budget = 64` rollouts takes a `(P1, P2)` pair from the priors. With
  probability `0.25` a rollout's pair is uniform over legal pairs instead.
  This is a per-rollout mixture, not per-side as in 2.6.
- Depth 1 (one turn, then the value head). Same cell means (`shrink = 1`),
  same extragradient MMD (`eta = 1`).
- Both sides play a draw from their posteriors. The posteriors become
  cross-entropy policy targets, and those decisions are left out of the
  PPO loss. The W/D/L under the posteriors, `sum_ij p1_i p2_j W_ij`, is
  mixed into the value target.

Settings test: 80 roots from a weak net, each scored by the posterior's
gain over the prior, `sum_i (post_i - prior_i) q_ref(i)`. `q_ref` came
from an independent, deeper reference search (depth 8, 256 rollouts,
uniform cells) against the foe's prior. `alpha = 0` (the prior alone as the
magnet) beat the paper's 1:10 `alpha:beta` ratio at every `lam`. The gain
grew as `lam` fell to `0.02`, the smallest we tried. Depth 1 with budget 64
gave the most gain per forward pass, and budget 128 added nothing at
depth 1.

---

## 7. Checks you should reproduce

1. **MMD converges to Bayesian Nash as `lam -> 0`, and plain/vanilla cycle**
   (`tests/mmd/test_mmd_bayesian_nash.py`):
   - Analytical 2-type Bayesian bluffing game (`NashConv < 1e-3`).
   - Random `3x4`-type Bayesian games with non-uniform priors and ragged
     legal masks: `NashConv` decreases monotonically across `lam = 1e-1..1e-4`.
   - At `lam = 0.022`, both iterated vanilla closed-form updates and plain
     MMD (`extra=False, eta=1`) cycle without converging, while extragradient
     MMD (`extra=True, eta=1`) converges cleanly.
2. **RD converges to Bayesian Nash from arbitrary net logits**
   (`tests/mmd/test_rd_bayesian_nash.py`): time-averaged `bayes_nash_rd`
   recovers the exact BNE even when initialized from wrong raw logits.
3. **Foe with one choice gives vanilla** (`tests/mmd/check_joint.py`):
   the joint result matches the closed-form update to `1e-6`.
4. **`per_type` == `per_pair` with one type a side.**
5. With a real net and the foe's true sets as its type: each foe type's
   root policy should match the real foe actor's (`KL 0.0007–0.01`, argmax
   agreement 100%). This checks the rebuilt histories, not the solver.

---

## 8. Pitfalls (each of these cost us time or would have)

- Plain MMD at a "reasonable" step (`0.1–1`) **cycles silently**. It hits
  the iteration cap and returns an arbitrary point on the orbit. Use
  extragradient, or check the KKT residual.
- Accumulating `q` across rounds is wrong (2.2). Store the cell sums `total`
  and counts `count`.
- Zero-sum sign: the foe's payoff is `-Q`. It is easy to get the einsum
  axes or the sign backwards. Check 3 catches it.
- Normalize the magnet over the **legal** choices after mixing `rho` and
  `pi`, and keep illegal entries at `-1e9` (or `-inf`) through every step.
- In logit-space MMD (`l += eta_eff * (adv - lam * (l - m))`), keep `l` and
  `m` in the same additive gauge (both `log_softmax`ed or both centered).
- Empty cells need a prior (2.3). `Q = 0` for an unseen cell biases the
  solution toward unexplored actions whenever the true value is negative.
- Force **both** root actions. If the foe's root action is left sampled,
  the "table" is really vanilla `q` with noise.
- The first round's sampling policy is the magnet, not the net prior. With
  `alpha > 0` the two differ.

## References

- Ataraxos: arXiv 2511.07312 (the test-time search and "update equivalence": Methods, SI S3.6-S3.7).
- MMD: Sokota et al., "A Unified Approach to Reinforcement Learning, Quantal Response
  Equilibria, and Two-Player Zero-Sum Games", ICLR 2023 (arXiv 2206.05825).
- Extragradient / mirror-prox: Korpelevich 1976; Nemirovski 2004. Entropy-regularized
  games: Cen, Wei & Chi, "Fast Policy Extragradient Methods for Competitive Games with
  Entropy Regularization", NeurIPS 2021.
