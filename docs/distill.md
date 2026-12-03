# Distilling pi4 into a CPU search net (plan, 2026-11-25)

Nothing here is built. The teacher is pi4 (~14M, perfect info, rby4-style
inputs, Expected SARSA; `docs/pi4.md`). The student is a small Oak net for
CPU tree search: Oak's encoding, policy + value heads, no SARSA in training.

## Data
- Round 0: teacher self-play states, each labelled with pi4's full outputs.
  At most 9 actions a side, so store all the logits, not samples.
- Rounds 1+ (DAgger): the student plays, the teacher labels the states it
  reaches, and the student retrains on everything collected so far. Two or
  three rounds is usually enough.
- Every state is added again with the sides swapped (value flipped).
- The labeller must emit both encodings for each state: rby4-style tokens for
  pi4 and Oak's features for the student (`src/pi_env.hpp` already builds
  Oak's).

## Targets (illegal actions masked)
- Policy: KL(teacher || student) on both players' heads, temperature 1. Match
  the full distribution: the root's Nash/MMD selection uses the mixed parts.
- Value: cross-entropy on the teacher's W/D/L, with ~10-25% weight on the
  game outcome so the student doesn't inherit the teacher's value bias.
- Optional Q head: MSE to the teacher's Q over legal actions. It's an
  auxiliary target that can improve the shared features. Search can skip it
  (no CPU cost), or later use it to fill unvisited cells of the root matrix.
- Starting weights: 1 policy : 1 value : 0.5 Q.

## Training
- Supervised: Adam, large batches, a few epochs a round, same frozen teacher.
- LR: cosine or linear to ~0 over the known step count. A fixed-length job
  ends better at a low LR. Exponential decay is fine too.

## Choosing the student size
- Train 2-3 sizes (e.g. ginger-sized, 2x, 4x).
- Judge them by games at equal time per move with search, and report the
  iterations/sec ratio. Never compare different nets at equal iterations.
- Held-out KL, top-1 agreement and value MSE are sanity checks only.

## Afterwards, if needed
- A short PG fine-tune of the student with a KL term to the teacher as a
  magnet, only if it plateaus below the teacher at equal wall time.

## Round 0 (status, 2026-11-27)
- 2026-11-26, by mistake, rby4 ckpt1750 was the teacher instead of pi4 (the
  user meant pi4). It produced 200k games (`~/distill/r0` on the box) and a
  student (`r0_net`: oak's default dims with a value hidden layer of 64,
  15001 steps on CPU, ~2h20m). Policy only, ckpt7500 vs ckpt15000 scored
  0.509 [0.493, 0.524], and ckpt12500 vs ginger scored 0.814 over 4096 games.
  These numbers say nothing about pi4.
- 2026-11-27, pi4 ckpt975 (EMA) is the teacher. `ataraxos/distill/gen_oak.py`
  takes the pi4 path from the checkpoint's size: `pi4_obs` rows in the light
  env, one forward giving both players' policies and P1's value. It plays
  200k games on oak1500 into `~/distill/r0_pi4`, then trains the student into
  `r0_pi4_net` with the rby4 round's flags. Both steps run from
  `~/distill/run_r0_pi4.sh` in tmux session `r0pi4`, and pi4's training stays
  paused while they do. A 513-game smoke run had 0 bad policies, iterations 2
  on 88% of updates (0 on 1.6%), and P1 values with mean 0.49 and std 0.28.

## Round 0 results (2026-11-28, laptop; the box was taken offline)

Both students are `r0_net` / `r0_pi4_net` from HF (identical training flags;
only the teacher differs). Policy only, every side sampling its raw policy
(oak's `vs --budget 1 --bandit pucb-1.0 --policy-mode p`, oak's sample
teams, seed 1). ginger is `~/RL/ginger/3100.battle.net`. `vs` aborts at
exit ("corrupted double-linked list"), so the counts are its last report.

| match | score | games |
|---|---|---|
| pi4 student 15000 vs ginger 3100 | 0.778 | 7124 |
| pi4 student 12500 vs ginger 3100 | 0.771 | 5920 |
| rby4 student 15000 vs ginger 3100 | 0.834 | 6390 |
| pi4 student 15000 vs rby4 student 15000 | 0.417 | 6020 |

So the student of pi4 is weaker than the student of rby4 (-58 Elo head to
head) after the same 15001 steps on the same 200k games.

pi4 vs its student: `python -m ataraxos.distill.h2h A B [TEAMS]`
(`ataraxos/distill/h2h.py`): an oak .battle.net in vanilla torch
(oak.torch.BattleNetwork) on oak's encoding rebuilt from
`SelfPlay.pi_obs`, against pi4 (pi4/agents.py) or another .battle.net, in
rby4's env on oak1500. `--check`: the torch prior vs oak's C++
(one-iteration search) on each game's first decisions: 1.9e-6 (student),
5.1e-7 (ginger). Cross-check: student vs ginger there 0.789 [0.763, 0.813]
over 1024 (vs `vs`'s 0.778).

pi4 teacher (ckpt975 EMA) vs pi4 student 15000, h2h.py on oak1500, 1024
games: 887-1-136, 0.867 [0.845, 0.886] (~20 min on 4 laptop threads).
pi4 teacher vs rby4 student 15000: 853-1-170, 0.833 [0.809, 0.855] (1024).
pi4 teacher vs rby4 teacher (ckpt1750 EMA): 550-6-468, 0.540 [0.509, 0.570]
(1024; ~+28 Elo, pi4 at 1.08B decisions from scratch vs rby4's ~3.2B with
rby3). The teachers are close; rby4's student is still the stronger one
(-58 Elo for pi4's), so pi4's policy transfers worse into the oak net.

Neither student is quantizable: both are plain ReLU (`--discrete` off, the
rby4 round's flags), and oak's `vs --p1-quantize` refuses them ("Attempting
to quantize a network with non clamped activations"). ginger was trained
with `--discrete`. The next students retrain with `--discrete` on the same
data.
