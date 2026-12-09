# Adapting Advantage Filtering to Simultaneous-Move Stochastic Games

## 1. Recap: Ataraxos Advantage Filtering

In Ataraxos-style on-policy RL (e.g., PPO + TD($\lambda$) value learning in Stratego), **advantage filtering** drops rollout decisions whose estimated advantage magnitude $|\hat A_t|$ falls below a threshold $\tau$ (typically a quantile of $|\hat A_t|$ within the iteration, such as the 50th or 75th percentile) before running the learner update. The goal is to skip routine or already-converged turns, concentrate gradient updates on high-signal decisions, and cut learner compute per iteration.

In mostly deterministic, alternating-move games, $|\hat A_t|$ is a reasonable proxy for whether the chosen move mattered. In **simultaneous-move stochastic games** (such as Pokémon), post-transition $|\hat A_t|$ is dominated by opponent-action surprise and RNG, which turns advantage filtering from a speedup into a systematic source of policy and critic bias.

This document explains why naive post-transition filtering (and naive $\pi_{\text{opp}} \cdot P_{\text{chance}}$ reweighting) fails, and specifies a drop-in **pre-transition $Q$-spread filter** that preserves unbiasedness for the policy, value head, and Q-head without importance-sampling weights.

---

## 2. Notation and Definitions

All equations in this document use the following definitions at decision step $t$ for the acting player:

- $s_t$: the player's decision-time observation (public game state plus viewer-private information) **before** either player's move is executed or any turn RNG is drawn.
- $\mathcal{A}$: the discrete action space, and $\mathcal{A}_{\text{legal}}(s_t) \subseteq \mathcal{A}$ the subset of legal actions at $s_t$. (Forced 1-action turns with $|\mathcal{A}_{\text{legal}}(s_t)| = 1$ are assumed already excluded.)
- $\pi(a \mid s_t)$: the actor's masked policy probability for action $a \in \mathcal{A}$, satisfying $\pi(a \mid s_t) = 0$ for $a \notin \mathcal{A}_{\text{legal}}(s_t)$ and $\sum_{a \in \mathcal{A}} \pi(a \mid s_t) = 1$.
- $a_t \sim \pi(\cdot \mid s_t)$: the acting player's sampled action.
- $b_t \sim \pi_{\text{opp}}(\cdot \mid s_t^{\text{opp}})$: the opponent's simultaneous action.
- $\omega_t \sim P_{\text{chance}}(\cdot \mid s_t, a_t, b_t)$: all turn-level stochastic outcomes (accuracy, crits, secondary effects, damage rolls, speed ties, hidden-state reveals, etc.).
- $\tau_{>t}$: the remainder of the episode trajectory after turn $t$.
- $V(s_t) \in [-1, 1]$: the critic's state-value estimate (expected game outcome: loss $= -1$, draw $= 0$, win $= +1$).
- $Q(s_t, a) \in [-1, 1]$: the Expected SARSA Q-head's predicted expected outcome after taking action $a$ at $s_t$ and following $\pi$ thereafter, averaged over $(b_t, \omega_t, \tau_{>t})$.
  - *Scaling note:* If a Q-head predicts a win probability in $(0, 1)$ via a raw logit $z_Q(s_t, a) \in \mathbb{R}$ and logistic sigmoid $\sigma(x) = \frac{1}{1+e^{-x}}$, i.e. $Q_{\text{prob}}(s_t, a) = \sigma(z_Q(s_t, a))$, convert to the $[-1, 1]$ value scale via $Q(s_t, a) = 2\,Q_{\text{prob}}(s_t, a) - 1$. All differences $|Q(s_t, a) - \bar Q(s_t)|$ are then $2\,|Q_{\text{prob}}(s_t, a) - \bar Q_{\text{prob}}(s_t)|$.
- $Q(s_t, a, b) \in [-1, 1]$: the expected outcome given *both* players' actions $(a, b)$, averaged over $(\omega_t, \tau_{>t})$.
- $\bar Q(s_t) = \sum_{a \in \mathcal{A}} \pi(a \mid s_t)\, Q(s_t, a)$: the policy-weighted expected Q-value at $s_t$ (the pre-transition Expected SARSA baseline).
- $A(s_t, a_t) = Q(s_t, a_t) - V(s_t)$: the true action advantage of $a_t$ at $s_t$.
- $A_Q(s_t, a_t) = Q(s_t, a_t) - \bar Q(s_t)$: the Q-head's pre-transition advantage estimate.
- $\delta_t = V(s_{t+1}) - V(s_t)$: the 1-step TD error (for episodic zero-sum games with discount $\gamma = 1$ and terminal-only reward $r_T \in \{-1, 0, +1\}$, with $V(s_{T+1}) \equiv r_T$).
- $\hat A_t = \sum_{k \ge 0} \lambda^k \delta_{t+k}$: the Generalized Advantage Estimator (GAE) with parameter $\lambda \in [0, 1]$.
- $R_t^{(\lambda)}$: the TD($\lambda$) return target for training $V(s_t)$.
- $y_t^Q$: the 1-step Expected SARSA target for training $Q(s_t, a_t)$ ($y_t^Q = \bar Q(s_{t+1})$ on non-terminal steps; terminal outcome at episode end).

---

## 3. Why Post-Transition Advantage Filtering Breaks (Bias, Not Just Noise)

In a simultaneous-move stochastic game, the 1-step TD error $\delta_t$ decomposes into three zero-mean-noise-orthogonal components:

$$\delta_t = \underbrace{\big[Q(s_t, a_t) - V(s_t)\big]}_{A(s_t, a_t)\text{ (action signal)}} + \underbrace{\big[Q(s_t, a_t, b_t) - Q(s_t, a_t)\big]}_{\xi^{\text{opp}}_t\text{ (opponent-action noise)}} + \underbrace{\big[V(s_{t+1}) - Q(s_t, a_t, b_t)\big]}_{\xi^{\text{chance}}_t\text{ (chance + reveal noise)}}$$

Multi-step GAE $\hat A_t = \delta_t + \lambda \delta_{t+1} + \dots$ mixes in future turns' $\xi^{\text{opp}}$ and $\xi^{\text{chance}}$ as well.

Without filtering, $\mathbb{E}_{b_t, \omega_t}[\xi^{\text{opp}}_t + \xi^{\text{chance}}_t \mid s_t, a_t] = 0$, so lucky and unlucky rolls cancel in expectation. **Hard-thresholding on post-transition $|\hat A_t| \ge \tau$ breaks that cancellation whenever the noise distribution is skewed:**

1. **Positive-skew upside hax (e.g., 10% freeze/crit or 30% paralysis):**
   Suppose a neutral ($0$-EV) move yields $\delta = +0.54$ on a 10% freeze and $\delta = -0.06$ on the 90% normal hit. With $\tau = 0.10$, the 10% freeze passes and the 90% base outcome is dropped:
   $$\mathbb{E}\big[\delta \cdot \mathbb{1}(|\delta| \ge \tau)\big] = 0.10 \times (+0.54) = +0.054 > 0$$
   The policy is systematically biased toward fishing for rare upside hax.

2. **Negative-skew accuracy or rare opponent reads (e.g., 90% Blizzard or a 5% aggressive punish):**
   The 90% normal hit ($\delta = +0.06$) is dropped while the 10% miss ($\delta = -0.54$) is kept. The policy becomes systematically biased against imperfect-accuracy moves and against equilibrium plays that lose to rare opponent reads.

3. **Critic S-curve compression toward 50%:**
   When the same filter mask drops steps from the value and Q-head losses, $V$ and $Q$ train disproportionately on dramatic turn swings. From an 85%-winning position, smooth wins tick winrate up by $+1\text{--}2\%$ per turn ($|\hat A_t| < \tau$) and get dropped, while crits/freezes/throws drop winrate by $-25\%$ ($|\hat A_t| \ge \tau$) and get kept. The mirror happens from 15%-losing positions. The result is a systematic S-curve compressing value predictions toward 50%, which degrades both bootstrapping and downstream tree search.

4. **Late-training signal-to-noise collapse:**
   As the policy improves, true move-choice advantage $\operatorname{std}(A_Q)$ shrinks (near equilibrium, competing legal moves often differ by $< 1\%$ winrate), while opponent + RNG noise $\operatorname{std}(\xi^{\text{opp}} + \xi^{\text{chance}})$ remains large (~10× larger). A high-quantile $|\hat A_t|$ cutoff then selects almost purely RNG/hax swings rather than informative move choices, starving the Q-head and amplifying critic bias.

---

## 4. Why Weighting by $w_t = \pi_{\text{opp}}(b_t) \cdot P_{\text{chance}}(\omega_t)$ Fails

A natural first idea — especially when the simulator can return exact transition probabilities $P_{\text{chance}}(\omega_t)$ — is to weight samples or filter scores by $w_t = \pi_{\text{opp}}(b_t) \cdot P_{\text{chance}}(\omega_t)$. This fails in both variants:

### Case A: Weighting advantages or losses by $w_t$
1. **Probability squaring (breaks Nash & EV math):** Self-play *already* samples $(b_t, \omega_t)$ with frequency $\pi_{\text{opp}}(b_t) P_{\text{chance}}(\omega_t)$. Multiplying by $w_t$ shifts the effective sampling distribution to $\propto (\pi_{\text{opp}} \cdot P_{\text{chance}})^2$:
   - Against an 80/20 opponent mix, $\pi_{\text{opp}}^2$ trains against $0.64 / (0.64 + 0.04) \approx 94/6$, so the policy stops defending against minority counterplay and cannot converge to Nash.
   - A 70%-accurate move ($0.49$ vs. $0.09$) looks ~84.5% accurate; a 10% freeze ($0.01$ vs. $0.81$) looks ~1.2%.
2. **Branching-factor / damage-roll distortion:** Raw $P_{\text{chance}}(\omega_t)$ measures how many RNG draws occurred on a turn, not how lucky the outcome was. If $P_{\text{chance}}$ includes damage rolls (e.g., $1/39$ per attack), a completely mundane turn where both Pokémon attack has $P_{\text{chance}} \approx 1/1521$, whereas a double switch has $P_{\text{chance}} = 1$ — a $>1000\times$ distortion against combat turns. Even excluding damage rolls, two paralyzed Pokémon both acting normally have $P_{\text{chance}} = (3/4)^2 = 9/16$ vs. $1.0$ for switching.
3. **GAE horizon mismatch:** $\hat A_t$ depends on $\delta_{t+1}, \delta_{t+2}, \dots$, so turn $t$'s $w_t$ does not attenuate a lucky turn $t+1$ leaking back into $\hat A_t$ with weight $\lambda$.

### Case B: Using $|w_t \cdot \hat A_t| \ge \tau$ only for the filter mask (unweighted loss)
For a **2-outcome, zero-mean** event ($p x_1 + (1-p) x_2 = 0$), $p|x_1| = (1-p)|x_2|$, so multiplying by $p$ equalizes the two tails of a pure binary hax event ($0.1 \times 0.54 = 0.9 \times 0.06 = 0.054$). However, it still fails in general:
- The **damage-roll / branching-factor** distortion still drops combat turns relative to switches.
- With **3+ outcomes** (e.g., probabilities $(0.8, 0.1, 0.1)$ and shifts $(-0.05, +0.20, +0.20)$), $p|\delta|$ is $0.04$ vs. $0.02$; a threshold at $0.03$ keeps only the negative outcome and drops both positive ones.
- Whenever true $A(s_t, a_t) \ne 0$, $p|A + x_1| \ne (1-p)|A + x_2|$, reintroducing asymmetric truncation bias.

---

## 5. The Core Fix: Pre-Transition $Q$-Spread Filtering

Any filter mask $M_t \in \{0, 1\}$ (or keep probability $p_{\text{keep}} \in (0, 1]$) that depends **only on information available before $(b_t, \omega_t)$ are realized** — i.e., a function of $s_t$ (or $(s_t, a_t)$) — pulls cleanly outside the expectation over opponent actions, chance, and future turns:

$$\mathbb{E}_{b_t, \omega_t, \tau_{>t}}\!\big[ M_t \cdot \hat A_t \mid s_t, a_t \big] = M_t \cdot A(s_t, a_t)$$

This eliminates lucky-turn selection bias, skewed-tail bias, and Nash distortion, while collapsing back to standard Ataraxos filtering in a deterministic alternating-move game (where $Q(s_t, a_t) = V(s_{t+1})$).

### 5.1 The per-turn filter score: $Q$-spread

If the network includes an Expected SARSA Q-head, the actor already evaluates $\pi(a \mid s_t)$ and $Q(s_t, a)$ across all legal actions at rollout time. Define one scalar per turn — the **policy-weighted $L_1$ $Q$-spread**:

$$S_1(s_t) = \sum_{a \in \mathcal{A}} \pi(a \mid s_t)\,\big|Q(s_t, a) - \bar Q(s_t)\big|$$

*(If using win-probability $Q_{\text{prob}} \in (0, 1)$, multiply by $2$ to match the $[-1, 1]$ value scale.)*

Note why the absolute value $|\cdot|$ is essential: without it, the sum is identically zero because $\bar Q(s_t)$ is the policy-weighted mean of $Q(s_t, a)$:

$$\sum_{a \in \mathcal{A}} \pi(a \mid s_t)\,\big(Q(s_t, a) - \bar Q(s_t)\big) = \sum_{a \in \mathcal{A}} \pi(a \mid s_t)\,Q(s_t, a) - \bar Q(s_t)\sum_{a \in \mathcal{A}} \pi(a \mid s_t) = \bar Q(s_t) - \bar Q(s_t) = 0$$

With $|\cdot|$, $S_1(s_t) = \mathbb{E}_{a \sim \pi(\cdot \mid s_t)}\!\big[|Q(s_t, a) - \bar Q(s_t)|\big]$ is the **mean absolute deviation** of action values under the current policy.

**Intuition:** $S_1(s_t)$ asks *"before we sample our move, before the opponent acts, and before any dice roll, how much expected winrate is actually at stake across the moves our policy is considering?"*

- **Low $S_1(s_t)$ (dropped):**
  - Converged turns where $\pi$ puts ~99% mass on one move ($\pi(a^* \mid s_t)|Q(s_t, a^*) - \bar Q(s_t)| \approx 0$).
  - Indifferent turns where all considered moves have nearly equal expected winrate (e.g., Body Slam $\approx 50\%$, Blizzard $\approx 50\%$, Switch $\approx 50\%$) — **even if a 10% freeze or double full-paralysis happens afterward**, the turn is still dropped.
- **High $S_1(s_t)$ (kept):**
  - Active decision points where $\pi$ splits probability across moves with meaningfully different expected winrates (e.g., 60% on a 55% winrate move and 40% on a 42% winrate move gives $S_1 = 0.125$ on the $[-1, 1]$ scale).
  - **Every outcome of that turn is kept** — both the 90% Blizzard hits and the 10% misses, both the 95% normal opponent plays and the 5% punish reads — in their exact natural frequencies.

**Why this is 100% unbiased with zero importance weights:** Because $S_1(s_t)$ depends *only* on $s_t$, the keep decision is conditionally independent of $(a_t, b_t, \omega_t, \tau_{>t})$ given $s_t$. For every kept state $s_t$:
- **Policy:** $\mathbb{E}[\hat A_t \mid s_t, a_t, \text{keep}(s_t)] = A(s_t, a_t)$ (unbiased).
- **Value head ($V$):** $\mathbb{E}[R_t^{(\lambda)} \mid s_t, \text{keep}(s_t)] = V^\pi(s_t)$ (unbiased — no S-curve compression).
- **Q-head ($Q$):** $\mathbb{E}[y_t^Q \mid s_t, a_t, \text{keep}(s_t)] = Q^\pi(s_t, a_t)$ (unbiased).

### 5.2 Comparison of pre-transition filter designs

| Option | Filter criterion | Unbiasedness | Compute focus | Extra requirements / risks |
|---|---|---|---|---|
| **B. State-level $Q$-spread + floor** *(recommended)* | Keep based only on $S_1(s_t)$ (or headroom $S_{\max}(s_t)$), plus uniform random floor $p_{\text{floor}}$ | **Policy, $V$, and $Q$:** all 100% unbiased with zero importance weights | Skips routine/converged/indifferent turns cleanly; slightly less per-FLOP amplification than A on a 90/10 *wrong-policy* state (keeps all 10 visits instead of just the 1 good-action visit) | Save 1 extra float $S_1(s_t)$ per rollout decision; needs short warmup + random floor $p_{\text{floor}} > 0$. |
| **A. Action-level $|A_Q|$ + floor** | Keep if $|A_Q(s_t, a_t)| \ge \tau$, plus probabilistic floor $p_{\text{keep}} \in [p_{\min}, 1]$ | **Policy & $Q$:** unbiased w.r.t. $(b_t, \omega_t)$.<br>**$V(s_t)$:** *biased* unless corrected (filtering on $a_t$ shows $V$ mostly blunders/outliers) | Closest to Ataraxos: on a 95/5 converged state, skips routine $a^*$ and focuses FLOPs on the 5% exploration clicks | Must IPS-weight `value_loss` by $1 / p_{\text{keep}}$ (or train $V$ only on a uniform random slice); warmup + floor still required. |
| **C. Unfiltered / uniform random control** | Drop only forced 1-action states (or subsample uniformly at random) | 100% unbiased | No turn prioritization | Essential baseline to verify whether any filtering helps in your game. |

---

## 6. Implementation Recipe

### 6.1 Iteration-level selection algorithm

Let $N$ be the total number of collected decisions in an iteration, $r_{\text{keep}} \in (0, 1]$ the target fraction of decisions to train on, $W \ge 0$ the warmup length in iterations (e.g., $W = 15$), and $p_{\text{floor}} \in (0, r_{\text{keep}})$ the random floor fraction of $N$:

1. **Rollout:** For each decision $t \in \{1, \dots, N\}$, compute and store $S_1(s_t) = \sum_{a \in \mathcal{A}} \pi(a \mid s_t)\,|Q(s_t, a) - \bar Q(s_t)|$ alongside the rollout buffer (all quantities are already on GPU during action selection).
2. **Warmup ($\text{iter} < W$):** Do not filter on $S_1(s_t)$ while $Q$ is freshly initialized. Keep either $n_{\text{keep}} = \operatorname{round}(N \cdot r_{\text{keep}})$ decisions uniformly at random (to match steady-state gradient steps per iteration) or 100% of decisions.
3. **Steady state ($\text{iter} \ge W$):**
   - Set total keep budget $n_{\text{keep}} = \max\!\big(1, \operatorname{round}(N \cdot r_{\text{keep}})\big)$.
   - Take the $n_{\text{top}} = \operatorname{round}\!\big(N \cdot (r_{\text{keep}} - p_{\text{floor}})\big)$ indices with the largest $S_1(s_t)$.
   - Sample $n_{\text{rand}} = n_{\text{keep}} - n_{\text{top}}$ indices **uniformly without replacement** from the remaining $N - n_{\text{top}}$ decisions.
   - Concatenate both index sets and shuffle uniformly at random into minibatches for the PPO, value, and Q-head updates.
   - Example splits: for $r_{\text{keep}} = 0.25$, use $p_{\text{floor}} \approx 0.08\text{--}0.10$ (top 15–17% + 8–10% random); for $r_{\text{keep}} = 0.50$, use $p_{\text{floor}} \approx 0.10\text{--}0.15$ (top 35–40% + 10–15% random).

**Why the random floor $p_{\text{floor}} > 0$ is mandatory:** If $Q$ mistakenly predicts all moves are equal on some class of states (early in training, or after the self-play meta shifts), a hard filter with $p_{\text{floor}} = 0$ drops those states from the Q-head loss as well — creating a self-reinforcing blind spot where $Q$ never learns they matter. Keeping a uniform random slice of the low-spread pool ensures both $Q$ and $V$ continuously see the full state distribution and can self-correct.

### 6.2 Orthogonal design choices

1. **Keep GAE $\hat A_t$ in the PPO policy loss initially:** Don't blend $A_Q$ into the policy loss at the same time as changing the filter; that isolates the filter change with zero Q-approximation bias in PPO. Once $\operatorname{corr}(A_Q, \hat A)$ is confirmed high, blending $A_Q$ can be tested separately for variance reduction.
2. **$L_1$ spread $S_1(s_t)$ vs. headroom $S_{\max}(s_t)$:**
   - $S_1(s_t) = \sum_{a \in \mathcal{A}} \pi(a \mid s_t)\,|Q(s_t, a) - \bar Q(s_t)|$ is robust to noisy $Q$ estimates on rarely-visited actions because each slot is weighted by $\pi(a \mid s_t)$.
   - $S_{\max}(s_t) = \max_{a \in \mathcal{A}_{\text{legal}}(s_t)} Q(s_t, a) - \bar Q(s_t)$ also catches states where $\pi$ has low entropy on a *suboptimal* move while a better legal move exists according to $Q$, at the cost of higher sensitivity to single-slot $Q$ overestimation noise.
3. **Longer-term (CTDE) opponent-action control variate:** Independent of filtering, during self-play a centralized joint critic $\hat Q_{\text{joint}}(s_t, a_t, b_t)$ allows subtracting $\hat Q_{\text{joint}}(s_t, a_t, b_t) - \sum_{b'} \pi_{\text{opp}}(b' \mid s_t^{\text{opp}})\,\hat Q_{\text{joint}}(s_t, a_t, b')$ from $\delta_t$. That term has **exact conditional mean zero** given $(s_t, a_t)$ even when $\hat Q_{\text{joint}}$ is imperfect, removing opponent-action variance $\xi^{\text{opp}}_t$ with zero bias (though not chance variance $\xi^{\text{chance}}_t$).

### 6.3 Diagnostics to verify

- **Value calibration (ECE):** Reliability curve of $V(s_t)$ against actual game outcomes should stay linear without S-curve compression toward 50%.
- **Q-head tracking:** Pearson correlation $\operatorname{corr}(A_Q, \hat A)$ should stay near the theoretical noise ceiling $\operatorname{std}(A_Q) / \operatorname{std}(\hat A)$ rather than collapsing late in training.
- **Head-to-head strength:** Compare against a matched-budget uniform random keep baseline at identical iterations and wall-clock time.

---

## 7. Note on Clean Ablation Design

To cleanly test whether filtering helps or hurts without confounding gradient-step counts, learning-rate/temperature schedules, EMA decay, or PPO off-policy drift, compare three arms at the **same rollout size $N$, minibatch size, and keep fraction $r_{\text{keep}}$**:

1. **Post-transition GAE filter:** top $r_{\text{keep}}$ by $|\hat A_t|$.
2. **Uniform random control:** uniform random $r_{\text{keep}}$ (zero-confounder baseline).
3. **Pre-transition $Q$-spread filter:** top $(r_{\text{keep}} - p_{\text{floor}})$ by $S_1(s_t)$ plus $p_{\text{floor}}$ random.

Note that **uniform random dropping is an ablation control, not a production recipe** for 1-epoch on-policy PPO: with TD($\lambda$)/GAE ($\lambda \approx 0.5$) and minibatches shuffled across thousands of games, within-game turn correlation already decays exponentially ($\sim \lambda^{\Delta t}$), so throwing away 75% of rollouts randomly wastes rollout GPU time. If the uniform random control beats post-transition GAE filtering, the practical next step is either reclaiming that rollout compute (fewer games per iteration at 100% keep) or verifying that pre-transition $Q$-spread filtering beats both.
