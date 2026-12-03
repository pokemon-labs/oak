# Joint MMD search: our change to Ataraxos's test-time search

For research peers and their agents. Read this alongside the Ataraxos paper
(arXiv 2511.07312, "Superhuman AI for Stratego…", Methods and SI S3). With
both, you should be able to reimplement our search from scratch. The
code is not public, so everything needed is stated here.

Domain: Gen 1 OU Pokémon singles. Both players move at once, the game is
stochastic, and teams are hidden. There are at most 9 legal choices a side
(4 moves + 5 switches; `C = 9` below), and a game lasts tens of turns.
Values are from our side, win-minus-loss, in [-1, 1].

Summary: the paper's search computes one KL-regularized best response to
the opponent's *net* policy. We keep the payoff table `Q(i, j)` over both
players' root choices. Then we solve a KL-regularized *game* at the root.
Both players are anchored to their own nets, and we solve over a small
Bayesian game of guessed teams. The solver is magnetic mirror descent (MMD)
with extragradient steps, because plain MMD cycles at any step size that
converges in reasonable time. When the opponent has one choice, the search
reduces exactly to the paper's closed form.

---

## 1. Vanilla Ataraxos search (the paper's, as we first ran it)

At a root decision with legal choices `i = 1..n`:

1. Sample hidden states (worlds) from a belief model. In the paper this is
   ~1000 / n samples; ours is `budget / (reps * n)` worlds with `reps = 2`.
2. For every (world, choice i), run rollouts. Our first choice is forced to
   `i`. After that, **both sides sample their nets**, including the
   opponent's root action, which comes from its net on its sampled
   information state. The leaf comes `depth` turns later and is scored by
   the value head: `P(win) - P(loss)`. A finished game scores +1 / 0 / -1.
3. `q(i)` is the mean leaf value over choice i's rollouts.
4. Play a draw from the closed-form regularized update:

   ```
   pi_search = argmax_p <q, p> - alpha KL(p || rho) - beta KL(p || pi)
             ∝ [ e^q · rho^alpha · pi^beta ]^(1 / (alpha + beta))
   ```

   Here `pi` is the net's root policy and `rho` is the training magnet. The
   paper uses alpha = 0.002, beta = 0.02. Our `rho` puts
   half the mass on moves and half on switches, uniform within each group,
   all of it on one group if the other is empty.

We keep this search as the baseline.

### What goes wrong

`q(i) = E_{j ~ pi_foe}[ Q(i, j) ]`. The opponent's root action is averaged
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

A note on a dead end: iterating the one-sided update (we respond, then
the foe responds, and so on) with **no magnet** sharpens with budget.
That collapsed the opponent onto a single action. The regularization
toward each side's net is what keeps the joint solution sensible.

---

## 2. Modified search: tabularize the opponent's response

### 2.1 Bayesian game over types

Teams are hidden on both sides, so the root game is a small Bayesian game:

- **Our types** `A = 0..a-1` (a = 3):
  - `A0` is our real team.
  - `A1` and `A2` are our team *as the opponent might believe it*. They
    keep everything the opponent has seen of us, including our exact HP.
    Our unrevealed Pokémon, and the unused moves of revealed Pokémon (the
    active's included), are resampled by the same sampler we use for the
    foe, run on the foe's view of us.
- **The opponent's types** `B = 0..b-1` (b = 3) are independent draws from
  our belief sampler over the foe's team. Ours is a history-consistent
  sampler over a team pool. The paper's belief net plays this role.
- Type weights `P(A)` and `P(B)` are **uniform**. Draws are not deduped,
  so a repeated draw counts twice.

Each type has its own information state: its history rebuilt as that type
would have seen it. That gives the type's net root policy `pi_A` (or
`pi_B`), which is used in its magnet. `A0` uses the real actor's history
and policy. A type with one legal choice at the root (or one that waits)
has one choice.

Why our side needs types too: with only `A0`, the opponent's response
would condition on our real hidden team. That is information it does not
have, and it makes the search over-pessimistic. With types, each opponent
type B responds to our *mixture* over A. Each of our types responds to
the mixture over B.

### 2.2 Rollouts fill a cell table

A rollout is assigned a **cell** `(A, B, i, j)`. The world is B's sampled
world, with our side replaced by A's team. Our root choice is forced to
`i` and **the opponent's root choice is forced to `j`**. Hidden counters
and the RNG seed are fresh for every rollout. After the root, both sides
sample their nets, our net with A's history and theirs with B's, for
`depth` turns. The leaf value is the same as in vanilla search.

For each cell we keep the sum of values and the count. These are kept
apart from the policies, so the policies can change without invalidating
the data.

**Never accumulate q across solves.** `q` depends on the other side's
policy, and that policy moves every round. Store the cell means
`Q_AB(i, j)` and recompute `q` from them at every solve.

### 2.3 Cell means: filling and shrinking

Inside each `(A, B)` block, over its legal `i x j`:

```
row(i)   = mean value of the block's rollouts with our choice i (any j)
col(j)   = mean value of the block's rollouts with foe choice j (any i)
prior_ij = mean(row(i), col(j))    if both exist
         = whichever one exists    if only one does
         = the block's overall mean, if the block has any rollouts
         = 0                       otherwise
Q_AB(i,j) = (sum_ij + s · prior_ij) / (count_ij + s)        s = shrink = 1
```

Illegal cells are 0, and they are masked out everywhere else. An empty
cell reads as its prior. A cell with one rollout sits halfway between that
rollout and the prior. Without this step, a single lucky rollout in a thin
cell can swing the equilibrium.

### 2.4 Objective and fixed point

`per_type` mode (the default) treats each type as its own player, in
agent form. With `lam1 = alpha + beta` for us and `lam2 = alpha + foe_beta`
for the foe (the foe's own beta, equal to ours unless set otherwise):

```
q1_A(i) =  sum_B P(B) sum_j Q_AB(i, j) p2_B(j)          # our type A's action values
q2_B(j) = -sum_A P(A) sum_i Q_AB(i, j) p1_A(i)          # zero-sum: the foe gets -Q

magnet log-probs, per type:
  m1_A = (alpha log rho_A + beta     log pi_A) / lam1    (renormalized over legal)
  m2_B = (alpha log rho_B + foe_beta log pi_B) / lam2

Each type maximizes <q, p> - lam KL(p || exp(m)). The fixed point (the
KL-regularized / quantal-response equilibrium) is:

  p1_A ∝ exp(m1_A + q1_A / lam1) = [ e^{q1_A} rho_A^alpha pi_A^beta ]^(1/lam1)
  p2_B ∝ exp(m2_B + q2_B / lam2)
```

Each side's equilibrium policy is the paper's closed form, but `q` now
depends on the other side's *equilibrium* policy instead of its fixed net
prior. If the foe has one choice everywhere, `q1` equals the vanilla `q`
and the result is exactly the vanilla update. We verified this
numerically to 1e-6 (section 6).

### 2.5 Solving with MMD and extragradient

**MMD step** (Sokota et al. 2022, magnetic mirror descent), in log-space,
for every type of both players at once, with step `eta`:

```
step(l1, l2; at1, at2):                  # q read at the policies (at1, at2)
    q1 = q1(exp(at2)); q2 = q2(exp(at1))   # formulas in 2.4
    l1' = normalize( (l1 + eta q1 + eta lam1 m1) / (1 + eta lam1) )
    l2' = normalize( (l2 + eta q2 + eta lam2 m2) / (1 + eta lam2) )
```

`normalize` is log-softmax over the legal choices; illegal entries are set
to -1e9. The fixed point of this map is exactly the equilibrium in 2.4.
To check, set `l' = l` and solve: `lam l = q + lam m + const`.

**Plain MMD cycles.** Plain MMD (`l <- step(l; at = l)`) converges in a
two-player zero-sum game only for `eta <= ~lam / L^2`, with `L ~ max|Q|`
(about 1 here). The bilinear coupling rotates the iterates, and the
regularizer's per-step contraction `1 / (1 + eta lam)` has to beat that
rotation. With lam = 0.022, eta ≈ 0.005-0.02 contracts about `eta·lam`
(~1e-4) per step, so convergence takes over 20k iterations. Any step large
enough to finish quickly orbits the fixed point instead of reaching it.

**Our fix: extragradient (mirror-prox).** Take a half step to a lookahead
point, then take the real step from the *original* iterate with `q` read
at the lookahead:

```
l1, l2 = m1, m2                               # first solve; later solves warm-start (2.6)
repeat up to iters = 2000 times:
    h1, h2 = step(l1, l2; at = (l1, l2))      # lookahead
    n1, n2 = step(l1, l2; at = (h1, h2))      # real step, q from the lookahead
    d = max |exp(n) - exp(l)|  over both players, all types, all choices
    l1, l2 = n1, n2
    if d < tol: break                         # tol 1e-5 (joint), 1e-4 (training)
```

Reading `q` at the lookahead cancels the first-order rotation. That makes
the method stable for `eta < ~1/L` whatever `lam` is, so we use **eta = 1**.
The fixed point does not change. Measured
on 3x3 types with 9 choices: about 430 iterations to 1e-5 (~40 ms numpy),
and about 330 when warm-started inside the search. Plain MMD at
eta = lam/4 hits the 20k cap. Linear convergence of entropy-regularized
extragradient is known (Cen, Wei & Chi 2021); we use the KL-to-magnet
version.

Our C++ port of the one-type-a-side case (used in training, section 5)
uses the same steps and the same stopping rule, and matches the numpy
version to 1e-7.

### 2.6 Rounds: allocating the budget

The budget is `budget` rollouts per root over `rounds` rounds, with
`per_round = budget / rounds`. Each root keeps its cell sums and
its current `(l1, l2)` across rounds.

```
policies p1_A, p2_B := the magnets exp(m1_A), exp(m2_B)    # before the first solve
for round in 1..rounds:
    s1_A = (1 - floor) p1_A + floor · uniform(legal_A)       floor = 0.25
    s2_B = (1 - floor) p2_B + floor · uniform(legal_B)
    P(cell A,B,i,j) ∝ P(A) P(B) s1_A(i) s2_B(j)
    counts ~ Multinomial(per_round, P)          # rollouts per cell this round
    run them, add to the cells' sums and counts
    Q = cell_means(...)                         # 2.3
    (l1, l2) = MMD(Q), warm-started from the last round's (l1, l2)   # 2.5
```

The rounds put the samples where the current equilibrium puts its mass.
The floor keeps every legal cell sampled now and then, so a cell's value
can change the solution. A table of `a·b·n·m` cells (up to 729) is far too
many for uniform coverage at our budgets.

### 2.7 What we play

We sample our move from `p1_A0`, the real team's policy from the last
solve. There is no further mixing. The reported `q` is `q1_A0`.

### 2.8 `per_pair` mode (alternative, not the default)

This mode solves an independent two-player game for each pair `(A, B)`,
with `P = 1` inside each. It plays `sum_B P(B) p1_{A0,B}`. For round
sampling, our type A's policy is `mean_B p1_AB` and the foe's type B's is
`mean_A p2_AB`. With one type a side it equals `per_type` (check 3 in
section 6). It lets each of our types condition on the foe's
type, which is information we do not have, so `per_type` is the principled
one. In the league, one `per_pair` config came second (d8r2, +184 over 15
games) and another was retired (d4r2), so the data doesn't separate the
two modes (section 4).

---

## 3. Full algorithm (one root)

```
inputs: root, net, belief sampler, cfg
types:
  A0 = real; A1..A{a-1} = resample our hidden info from the foe's view
  B0..B{b-1} = belief samples of the foe
  for each type: rebuild its history, run the net at the root -> pi_type, legal mask
  m_type = normalize((alpha log rho + beta_side log pi_type) / lam_side)
cells: total[A,B,i,j] = 0, count[A,B,i,j] = 0
l1, l2 = None
for round in 1..rounds:
    p1, p2 = exp(l1), exp(l2)  (or the magnets if l is None)
    draw per_round cells by 2.6, run each rollout:
        world = B's world with our side as A; fresh seed and hidden counters
        force (i, j) at the root; both nets play depth turns (A's and B's histories)
        value = P(win) - P(loss) at our next decision, or +1/0/-1 if the game ended
    accumulate total, count
    Q = cell_means(total, count, legal, shrink)
    l1, l2 = extragradient_MMD(Q, P(A), P(B), m1, m2, lam1, lam2, start = l1, l2)
play a ~ exp(l1[A0])
```

Many roots run together: every rollout decision of every root goes in one
net batch per step. That is an engineering detail and does not change the
algorithm.

---

## 4. Settings and results

### Settings

| Setting | Value | Notes |
| --- | --- | --- |
| alpha, beta | 0.002, 0.02 | the paper's; lam = 0.022 |
| foe's beta | = ours | |
| magnet rho | half moves / half switches, uniform within | |
| types | 3 x 3, uniform weights | `per_type` |
| budget, rounds | 1024, 4 | 256 rollouts a round |
| depth | 4 turns | |
| floor, shrink | 0.25, 1 | |
| MMD | extragradient, eta 1, ≤ 2000 iters, tol 1e-5 | warm-started across rounds |

These are the settings for our Showdown and pkmn.ai bot `applemagpie`. In
the league notation below it is `d4r4b1k3x3_team`. Speed
on a 3060: about 0.7 s a search.

### Search league

Both sides searched, with rby4 ckpt1750. Elo is relative to the vanilla
search, from 361 games. Config names read
`d{depth}r{rounds}b{budget in k}{a}x{b}_{team = per_type | pair = per_pair}`.

| Config | Elo vs vanilla | Games W-L |
| --- | --- | --- |
| d4r4b1k3x3_team | +228 | 22-10 |
| d8r2b2k3x3_pair | +184 | 10-5 |
| d4r4b2k1x1_team | +181 | 14-8 |
| d4r8b2k3x3_team | +148 | |
| d4r4b2k3x3_team | +148 | 42-22 |
| d4r2b2k3x3_team | +72 | 30-29 |

What we took from it: **rounds matter most** (r4 > r2 > r1, and r1 was
retired). At r4, half the budget is fine. Depth 8 and r4 do not stack.
1x1 (no type uncertainty, just the opponent-response table) also
came out well ahead of vanilla (+181). Sample sizes are small, so treat these as
directions, not exact gaps.

---

## 5. Variant: search during self-play training (perfect information)

This is the same machinery, cut down for a perfect-information trainer.
It is used on a share `p` of decisions, KataGo style.

- One type a side (no hidden information). The magnet is the **net prior
  alone**: alpha = 0, lam = beta = 0.03.
- One round, so the cells are drawn from the priors: each of the
  `budget = 64` rollouts takes a (P1, P2) pair from the priors. With
  probability 0.25 a rollout's pair is uniform over legal pairs instead.
  This is a per-rollout mixture, not per-side as in 2.6.
- Depth 1 (one turn, then the value head). Same cell means (shrink 1),
  same extragradient MMD (eta 1).
- Both sides play a draw from their posteriors. The posteriors become
  cross-entropy policy targets, and those decisions are left out of the
  PPO loss. The W/D/L under the posteriors, `sum_ij p1_i p2_j W_ij`, is
  mixed into the value target.

Settings test: 80 roots from a weak net, each scored by the posterior's
gain over the prior, `sum_i (post_i - prior_i) q_ref(i)`. `q_ref` came
from an independent, deeper reference search (depth 8, 256 rollouts,
uniform cells) against the foe's prior. Alpha 0 (the prior alone as the
magnet) beat the paper's 1:10 alpha:beta ratio at every lam. The gain
grew as lam fell to 0.02, the smallest we tried. Depth 1 with budget 64
gave the most gain per forward pass, and budget 128 added nothing at
depth 1.

---

## 6. Checks you should reproduce

1. **MMD converges on random games.** 3x3 types, 2-9 choices a side, `Q ~
   U(-1, 1)`, Dirichlet magnets. The residual of each side's policy
   against `softmax(q / lam + m)` should go to ~0. Extragradient at eta 1
   should converge in hundreds of iterations, and plain MMD at eta = lam/4
   should not converge within 20k.
2. **Foe with one choice gives vanilla.** The joint result should match
   the closed-form update (we get 1e-6).
3. **`per_type` == `per_pair` with one type a side.**
4. With a real net and the foe's true sets as its type: each foe type's
   root policy should match the real foe actor's. We get KL 0.0007-0.01,
   with argmax agreement 100%. This checks the rebuilt histories, not the
   solver.

---

## 7. Pitfalls (each of these cost us time or would have)

- Plain MMD at a "reasonable" step (0.1-1) **cycles silently**. It hits
  the iteration cap and returns an arbitrary point on the orbit. Use
  extragradient, or check the residual.
- Accumulating `q` across rounds is wrong (2.2). Store the cell sums.
- Zero-sum sign: the foe's payoff is `-Q`. It is easy to get the einsum
  axes or the sign backwards. Check 2 catches it.
- Normalize the magnet over the **legal** choices after mixing rho and pi,
  and keep illegal entries at -1e9 through every step.
- Empty cells need a prior (2.3). Q = 0 for an unseen cell biases the
  solution toward unexplored actions whenever the true value is negative.
- Force **both** root actions. If the foe's root action is left sampled,
  the "table" is really vanilla `q` with noise.
- The first round's sampling policy is the magnet, not the net prior. With
  alpha > 0 the two differ.

## References

- Ataraxos: arXiv 2511.07312 (the test-time search and "update equivalence": Methods, SI S3.6-S3.7).
- MMD: Sokota et al., "A Unified Approach to Reinforcement Learning, Quantal Response
  Equilibria, and Two-Player Zero-Sum Games", ICLR 2023 (arXiv 2206.05825).
- Extragradient / mirror-prox: Korpelevich 1976; Nemirovski 2004. Entropy-regularized
  games: Cen, Wei & Chi, "Fast Policy Extragradient Methods for Competitive Games with
  Entropy Regularization", NeurIPS 2021.
