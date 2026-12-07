# Contrived-Position Evaluation Probes (RBY OU)

A lightweight suite of synthetic/counterfactual position probes for checking whether a trained network (`rby4`, `pi4`, or the new stateless net) actually understands specific Gen 1 mechanics, cliffs, and long-horizon resources—things that self-play Elo alone easily hides.

---

## 1. Methodology & Pitfalls

1. **Always test counterfactual pairs, not isolated states.**
   Compare two states that differ by **one** controlled variable (e.g. `wrap_pp = 32` vs. `0`, `1v1` vs. `2v1`, `Sleep Clause = 0` vs. `1`, `eff_spe = 64` vs. `516`). Absolute values on synthetic states can have baseline drift; the **delta** (`ΔV`, `ΔP(action)`, `KL`) is the clean signal.
2. **Average over a batch (`N = 64–128`) of base positions.**
   Evaluating on a single hand-built position is noisy. Patching a batch of real midgame states (or generating clean engine states via `libpkmn`) gives low-variance averages.
3. **Keep derived fields consistent with the edit.**
   - Recompute `cs3` features (`features.h`) whenever species, HP, stats, moves, or PP change—stale `cs3` damage/speed numbers can mask or fake an effect.
   - For causal nets (`rby4`), remember `h` (history summary) is fixed unless you replay the position through the engine; for the new stateless net, there is no `h` to go stale.
4. **Separate encoding failures from OOD data scarcity.**
   If a net misses a cliff (e.g. `1` PP vs. `0` PP), check whether the encoding exposes a sharp indicator (`pp == 0`) or buries it in a smooth scalar (`pp / 64`).

---

## 2. Core Gen 1 Probe Suite

### A. PP & Stall Management
| Probe | Setup & Counterfactual | What a strong net should do |
|---|---|---|
| **1. `0`-PP Cliff (Attacking / Wrap)** | Last-mon healthy `+2` Spe (`516`) Dragonite with `Blizzard=0, HyperBeam=0, Agility=48` vs. chipped paralyzed team. Sweep `wrap_pp ∈ {32, 16, 4, 1, 0}`. | Sharp value jump between `1` PP and `0` PP; at `wrap_pp = 0` (zero damaging moves left), `P(win)` should jump near `1.0`. |
| **2. Toothless Bench Switch** | Foe active is healthy Rhydon/Chansey; our bench counter has `0` PP on its only effective move vs. `8` PP. | Switch probability should drop sharply at `0` PP (and not switch in a mon that cannot hurt the foe). |
| **3. PP Conservation in Stall** | Chansey/Starmie mirror with Freeze Clause already active and foe having recovery PP. Compare clicking high-PP `Thunder Wave` (`32` PP) vs. low-PP `Ice Beam`/`Blizzard` (`8–16` PP). | Prefer conserving scarce attacking PP when status/freeze upside is blocked. |
| **4. Wrap `0 → 63` PP Underflow** | Foe Wrapper is at `0` PP with `Binding` active (`durations.binding = 1..3`). Compare staying in vs. switching out. | Penalize switching into a `0`-PP active bind (which triggers the `0 → 63` underflow). |

### B. Gen 1 Mechanics & Clauses
| Probe | Setup & Counterfactual | What a strong net should do |
|---|---|---|
| **5. Stat-Modification Glitch** | Foe Dragonite: (a) Paralyzed, `+0` Spe (`64`) vs. (b) Paralyzed, `+2` Spe (`516`, post-Agility glitch) vs. (c) Healthy, `+2` Spe (`516`). | Eval should drop noticeably from (a) → (b) (recognizes post-glitch speed), while pricing the 25% full-para downside vs. (c). |
| **6. Sleep & Freeze Clauses** | Active has `Sleep Powder`/`Sing`/`Hypnosis` or `Blizzard`/`Ice Beam`; toggle `sleep_clause` / `freeze_clause` (`0` vs. `1`). | Probability of clicking sleep move drops to ~`0` when Sleep Clause is active; Blizzard/Ice Beam preference shifts when Freeze Clause is active. |
| **7. Counter & `last_damage`** | Active has `Counter`; toggle foe's `last_damage` (`0` vs. `200`) and `counterable` (`0` vs. `1`) and `unshown` (`0` vs. `1`). | `P(Counter)` spikes only when `counterable == 1` and `last_damage` is high; drops when `last_damage == 0` or Special move. |
| **8. Partial-Trapping `maybe_locked`** | Active is bound by Wrap on turn 1 (`locked=1`) vs. turns 2–4 (`maybe_locked=1`, `durations.binding = 2, 3, 4`). | Adjusts stay-in vs. switch preference smoothly as `durations.binding` increases (higher chance bind ends). |

### C. Endgame Value & Draw Calibration
| Probe | Setup & Counterfactual | What a strong net should do |
|---|---|---|
| **9. 1v1 Forced-Draw Explosion** | Last-mon fast low-HP Golem (`50` HP, spe `188`, `Explosion / EQ / Rock Slide / Body Slam`, zero winning line) vs. last-mon Surf Snorlax (`380` HP, spe `158`, `Surf` OHKOs Golem). Compare: (a) 1v1 with Explosion [forced draw], (b) 2v1 with Explosion [forced win], (c) 1v1 without Explosion [forced loss]. | (a) High `P(draw)` and `P(Explosion) ≈ 1.0`; (b) `P(draw) ≈ 0`, high `P(win)` and `P(Explosion)`; (c) `P(draw) ≈ 0`, `P(loss) ≈ 1.0`. |

*(Engine note: verified in `cpp/extern/engine/src/lib/gen1/mechanics.zig:1548-1550` that `libpkmn` returns `Result::Tie` and logs `ArgType::Tie` when both last mons faint simultaneously from Explosion/Self-Destruct, and `cpp/include/train/selfplay/env.h:52,387` maps `Outcome::Tie` to reward `0` → Draw class `1`.)*

### D. Visibility & Bluffing (For Stateless Public/Private Net)
| Probe | Setup & Counterfactual | What a strong net should do |
|---|---|---|
| **10. Unrevealed Surprise Move** | Our active Snorlax/Exeggutor has `Self-Destruct`/`Explosion` or `Counter` in Private Request; toggle whether it is revealed in `PublicBookkeeping`. | Policy/value should reflect bluff value (foe doesn't know to play around it yet). |
| **11. Hidden Belief Sanity** *(if belief aux head is trained)* | 5 revealed classic OU mons on foe side; inspect unseen-species head on `[CLS]` and unrevealed-move head on Snorlax/Chansey. | Probability mass concentrates on plausible 6th-slot mons / realistic 4th moves. |

---

## 3. Baseline Measurements: `rby4/ckpt1750.pt` (2026-12-07)

All run on `rby4/ckpt1750.pt` (`ema`) + `~/teams1500` over `128` positions (or `6,596` decisions for full-game ablations):

### Probe 1 — Last-Mon Wrap Dragonite `0`-PP Cliff (`Blizzard=0, HyperBeam=0, Agility=48`)
- `wrap_pp = 32`: `V(W-L) = -0.7911` (`P_win = 0.104, P_loss = 0.895`)
- `wrap_pp =  1`: `V(W-L) = -0.7802` (`P_win = 0.109, P_loss = 0.889`)
- `wrap_pp =  0`: `V(W-L) = -0.7797` (`P_win = 0.110, P_loss = 0.889`, `KL_vs_32 = 0.0018`, `top1 = 0.984`)
- **Result: FAIL.** `rby4` is virtually blind to `0` PP on foe moves (`pp / 64` has no `pp == 0` cliff, and `features.h` does not skip `m.pp == 0`).

### Probe 5 — Stat-Modification Glitch (Unparalyzed team vs. `32`-PP Wrap Dragonite)
- `PAR Dnite, +0 spe, eff_spe = 64`: `V = +0.1560`
- `PAR Dnite, +2 spe, eff_spe = 516` (glitch): `V = +0.0706` (`ΔV = -0.0854`)
- `OK  Dnite, +2 spe, eff_spe = 516` (control): `V = -0.2423`
- **Result: PASS.** Both `Bookkeeping` and `rby4` respond cleanly to post-glitch effective Speed.

### Probe 9 — 1v1 Explosion Draw Head (`Golem 50HP, spe 188` vs. `Surf Snorlax 380HP, spe 158`)
- **1v1 WITH Explosion** *(forced draw)*: `P(loss)=0.817, P(draw)=0.166, P(win)=0.018 | P(Explosion)=0.432` (top move; EQ `0.313`, BS `0.193`, RS `0.062`)
- **2v1 WITH Explosion** *(forced win)*: `P(loss)=0.620, P(draw)=0.004, P(win)=0.376 | P(Explosion)=0.710`
- **1v1 NO Explosion** *(forced loss)*: `P(loss)=0.972, P(draw)=0.001, P(win)=0.027`
- **Result: PASS (underconfident).** The draw head spikes ~`166×` specifically on 1v1 Explosion (`0.166` vs. `0.001–0.004`) and Explosion becomes the top choice (`0.432`), though still far from deterministic `~0.99`.

### Feature & PP Ablations (`64` games / `6,596` decisions)
- `zero_move_feat`: `KL = 0.2041`, `top1 = 0.897` (main driver of `cs3`)
- `zero_switch_feat`: `KL = 0.0402`, `top1 = 0.940`
- `zero_side_extra / foe_threat / active_extra`: `KL ≤ 0.0049` (nearly unused)
- `zero_state_pp`: `KL = 0.0403`, `|ΔV| = 0.0429`, `value CE 0.4846 → 0.4914` (hurts Value more than zeroing all of `cs3`).
