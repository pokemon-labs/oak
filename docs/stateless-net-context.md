# Stateless Network Design Context (Public Bookkeeping + Private Request, Zero Direct History)

Working context for specifying a successor to `rby4` (`cs3` + Expected SARSA, `8.49M` params). Settled decisions are distinguished from open questions below.

---

## 1. Motivation & Empirical Basis

`rby4` puts **4.33M of its 8.49M params** (51%) into a 3-stage history pipeline (`LineEncoder` + `UpdateEncoder` + 4 causal layers, `window=8`), leaving only `3.29M` in its 5-layer decision block. That history stack complicates and slows down search (every search node must carry/clone KV-caches or re-encode recent updates) and hurts training throughput.

Three converging signals support **dropping all direct move history (`K = 0`)** and putting the full **10–15M param budget** into one stateless bidirectional Pre-LN transformer over current state:
1. **Ataraxos ([`common/docs/ataraxos.pdf`](../common/docs/ataraxos.pdf), Extended Data Fig. 1, §§S2–S3):** Temporal attention / recurrence over turns hurt compute-normalized RL performance and clashed with advantage filtering. Moving to a single stateless encoder-only Pre-LN transformer (`8` layers, `d=384, heads=8, ff=1536`, `14.7M` params) with distinct `λ_val = 0.8` / `λ_adv = 0.5` solved both.
2. **Loxias (`0.0.0`, RBY OU):** Beats `rby4` with a `384 × 8` (`9.8M`) stateless transformer and **zero direct history** (*"pure embedding of the current state — no direct history"*).
3. **`rby4` ablation + RBY domain reality:** In `oak.eval.ablate` (§7), turns 5–8 contributed virtually nothing (`KL = 0.0107`, `96.9%` top-1 kept, Value CE unchanged at `0.4317`), and most of `h_win1`'s pull came from `rby4` lacking `last_damage`/`last_move`/`counterable`/`unshown` in `State`. In RBY OU, the remaining multi-turn behavioral tells (Counter Chansey, Eggy's 4th move, Rest Tauros) are narrow enough that static/structural cues (revealed moves, team comp, HP/status, `last_move`) cover most of it without paying for history tokens or ring-buffer complexity.

---

## 2. High-Level Input Split (Settled: Zero Direct History)

Strictly current state only — **no history encoder, no raw-update tokens, no update ring buffer**:

1. **Public Bookkeeping:** Everything publicly observable from the shared battle log for *both* sides—what the opponent knows about us and what we know about them. Includes `last_damage`, `last_selected_move`, `last_used_move`, `counterable`, and `unshown` because those are real current-state Gen 1 battle fields required for Counter / Mirror Move / Disable mechanics.
2. **Private Request:** What only we know (unrevealed Pokémon, unrevealed moves, exact HP/max HP, stored stats, active PP/maxPP) plus the Showdown decision interface (`kind`, locks, `disabled`, Showdown slot order).
3. **Engineered Matchup Features (`cs3`):** Per-move and per-switch-in damage/KO/speed features computed from our private `Request` + foe's `PublicBookkeeping` (with `m.pp == 0` filtering fixed).

Both **Public Bookkeeping** and **Private Request** represent our own side on purpose: Public Bookkeeping tells the network *what our opponent has seen of us* (bluffing, preserving surprise KOs/Explosion/Counter), while Private Request tells the network *what we actually have and can legally click*. *(Exact entity-token layout—e.g. separate vs. merged own-side tokens with a `publicly_seen` bit—is still open in §7.)*

**Key Gen 1 bench invariant (no separate private-bench bookkeeping needed):**
Showdown's `|request|` JSON does **not** include PP for `side.pokemon` and collapses all sleep/Rest to `"slp"`. However, in Gen 1 a bench Pokémon can never spend PP or acquire status/sleep without first being active on the field—meaning every bench mon with spent PP, Rest, or `sleep_turns > 0` is **already tracked in `PublicBookkeeping`**. Any mon/move absent from `PublicBookkeeping` has never been used, so its PP is trivially `maxpp` and its status is `NONE`.

---

## 3. Showdown Gen 1 `|split|` Audit & Shared Public Bookkeeping

Checked against Pokémon Showdown `master` (`7aa073fb2e46`, 2026-12-05) across `sim/` and `data/mods/gen1/`.

### What `|split|` actually changes in Gen 1
Between the owner/omniscient stream (`secret`) and the opponent/spectator stream (`shared`), Showdown splits **only two things** in Gen 1:

1. **HP representation (`sim/pokemon.ts` `getHealth` / `getFullDetails`):**
   - Owner (`secret`): exact `hp/maxhp` (e.g. `243/403 par`).
   - Opponent / spectator (`shared`): `percent/100` under HP Percentage Mod (`ceil(100 * hp / maxhp)`, capped at `99` whenever `hp < maxhp`), or `pixels/48` without it.
   - Everything else in `switch`, `-damage`, `-heal`, `-sethp`, `status`, and `details` is identical on both streams.
2. **Counter Desync Clause Mod `-hint` (`data/mods/gen1/moves.ts:152–228`):**
   - Showdown resolves Counter strictly from the **Counter user's public POV** (`target.side.lastEnemyMove` = last *announced* move, `target.side.lastEnemySelectedMove !== 'counter'`).
   - When the target had an unannounced click (full para, sleep, freeze, flinch) whose counterability differed from their last announced move, Showdown sends a private `|split|target.side` `|-hint|Desync Clause Mod activated!...` **only to the target's side**—both when Counter fails (target's last announced move wasn't counterable, unannounced click was) and when Counter succeeds (vice versa).
   - **Can the Counter user infer it happened?** **No.** In both split cases, Counter's success or failure matches exactly what the Counter user already expected from the public log, and the private hint gives the target zero new game information (they already knew what they clicked).
   - The **only** case where Counter reveals hidden info—target switched in, spent the turn sleeping, and has Counter in slot 1, causing Counter to fail unexpectedly despite `lastEnemyMove` being counterable and `lastDamage > 0`—emits a **shared/public** `|-hint|` to both sides (no `|split|`).
   - *(Engine note: `libpkmn` models cartridge mechanics rather than Showdown's Desync Clause Mod, which is why `bookkeeping.h` tracks `unshown` as a "maybe desync" flag when the foe had an unannounced click.)*

*(Also: `deductPP` in `data/mods/gen1/scripts.ts:37-42` sends a private `|-hint|` to `this.side` on `0 → 63` PP underflow — zero new info to the owner, and exact `0 → 63` tracking is already deduced from the public log; see [gen1-pp-bookkeeping.md](file:///home/user/oak/docs/gen1-pp-bookkeeping.md). Note also that partial-trapping `maybe_locked` is genuinely hidden at request time after turns 2–4, while PP is always exact retroactively once the turn resolves because continuations emit `[from] move: <bind>`. For future Gen 3 / ADV OU context: `|split|` also hides own exact HP% and adds a silent Pressure announcement in `data/mods/gen3/abilities.ts:186`.)*

### Consequence: Truly Public, Shareable Bookkeeping
Because the Gen 1 public stream differs from the owner stream **only by HP%**:
- A **truly public `PublicBookkeeping`** built strictly from the `shared` public stream—where **both** sides start empty, fill Pokémon in order of first appearance, reveal moves only when used, and track `%`-estimated HP—has three major properties:
  1. **Zero train/test mismatch:** At test time on Showdown, convert our own HP through `view_percent` when feeding `PublicBookkeeping` (while keeping exact HP in `Request`).
  2. **Shared in RL & search rollouts:** One `PublicBookkeeping` serves both players (just swap `(ours, foe)` perspective at encode time).
  3. **"What opp knows about us" for free:** Unrevealed mons and unrevealed moves on our side are naturally absent from Public Bookkeeping and present only in Private Request.

### Replace `Showdown::Bookkeeping` In-Place (Single Purely-Public `Bookkeeping`)
`rby4` is deprecated (only running as a static package on `pkmn.ai`), and we are replacing the self-play and tokenization stack for the new stateless net anyway. Keeping two separate 1,400-line bookkeeping implementations is unnecessary:
- **`pi4` ([pi4.h](file:///home/user/oak/cpp/include/encode/tokens/pi4.h#L29-L61)) stays intact:** `pi4_bookkeeping()` builds state from `d.state()` + `d.durations()` and only reads 4 public fields (`last_selected_move`, `last_used_move`, `last_moves[s]`, `unshown[s]`), which are identical in a purely-public `Bookkeeping` (~5-line update).
- **`Client` ([client.h](file:///home/user/oak/cpp/include/showdown/client.h)):** Converts our own HP through `view_percent` when feeding `bk_`, while `RequestData` already holds our exact private team.
- **`Sampler` ([sampler.h](file:///home/user/oak/cpp/include/determinize/sampler.h)):** Gets simpler — `World::foe` *already is* the public `Bookkeeping` (no `Seen::hide()` needed to reconstruct what the foe saw of us); `Sampler` just takes `(public_bk, our_private_side)`.
- **`SelfPlay`:** Tracks one shared public `Bookkeeping` per battle instead of `bk[2]`, halving bookkeeping work.

**Plan:** Refactor `Showdown::Bookkeeping` in-place to be purely public (built on the 1M-game-verified PP/continuation/boost logic in [gen1-pp-bookkeeping.md](file:///home/user/oak/docs/gen1-pp-bookkeeping.md)) alongside the new self-play and tokenization stack.

---

## 4. Complete Field Inventory & `rby4` Tokenization Cleanup

### A. Public State (`PublicBookkeeping`)

Every real game-state field in `Showdown::Bookkeeping` / `PKMN::Battle` / `PKMN::Durations` (excluding private RNG, parsing scratch `stored`, and intra-turn-only `flinch`/`multi_hit`):

| Scope | Fields | Notes / Changes vs. old `rby4` `state-tokens.h` |
|---|---|---|
| **Battle** | `turn` | Clamped (e.g. `1000`), scaled. |
| | `last_damage` | **New vs. `rby4`** (previously `pi4`-only). Needed for Counter / Bide. |
| **Side (×2: ours, foe)** | `teamsize` | Via per-slot `exists` (`k <= teamsize`). |
| | `last_selected_move`, `last_used_move` | **New vs. `rby4`** (previously `pi4`-only). |
| | `last_moves.counterable`, `unshown` (maybe-desync) | **New vs. `rby4`** (previously `pi4`-only). |
| | `last_moves.index` | **New** (move slot 1–4 of last click; minor Counter/Mirror Move detail). |
| | Side PP summaries *(candidate)* | `side_alive_pp / 256`, `side_recovery_pp / 64`, `pp_diff / 128` so `[CLS]` Value can directly price PP wars. |
| **Active (×2: ours, foe)** | `species`, `type1`, `type2` | Types can differ from species (Conversion / Transform). |
| | Effective `stats` (`atk, def, spe, spc`) | Modified stats incl. boosts, status drops, Gen 1 stat-mod glitch (verified working in `Bookkeeping` + `rby4`). |
| | `boosts` (`atk, def, spe, spc, acc, eva`) | `-6..+6`, scaled `/ 6`. |
| | Active `moves[4]` + `pp[4]` | Active's current moveset (differs from stored after Mimic / Transform). |
| | `volatiles` (16 persistent flags) | `bide, thrashing, charging, binding, invulnerable, confusion, mist, focus_energy, substitute, recharging, rage, leech_seed, toxic, light_screen, reflect, transform`. |
| | `substitute_hp`, `toxic_counter`, `volatile.state` | `state` holds Bide accumulated damage, etc. |
| | `disable_move` | Resolved to `Move` ID (`0` if none). |
| | `transform_species` | **New vs. `rby4`** (`side<<3 \| slot` of Transform target). |
| | Public count-up `durations` | `confusion` (`0–7`), `disable` (`0–15`; fix `rby4`'s `/ 7` bug), `attacking` (`0–7`), `binding` (`0–7`). Never leak hidden countdown RNG. |
| | Active `hp`, `status` (15-class) | Include directly on active instead of `rby4`'s `cs3` `active_extra` patch. |
| **Party (×12: 6 ours, 6 foe)** | `exists`, `seen`, `is_active` | Both sides numbered by public first-appearance order (`1..6`). |
| | `species`, `level`, `hp`, `max_hp` | Public `%`-estimated HP for both sides. |
| | **Discrete `status` (15 classes)** | **Cleanup vs. `rby4`:** Replace raw cartridge byte `Emb(256, d)` (~9 rows used) + separate `sleep_turns / 7` float with `{NONE, PSN, BRN, FRZ, PAR, TOX, SLP_1..SLP_7, REST_1, REST_2}`. |
| | Party `moves[4]` + `pp[4]` | Only publicly revealed moves (unrevealed slots zeroed on both sides). **Fix `rby4` 0-PP blind spot:** explicit `pp == 0` flag, `pp / maxpp`, `pp / 64`, `has_attacking_pp`, `mon_total_pp` (see Probe 1 in [eval-probes.md](file:///home/user/oak/docs/eval-probes.md)). |
| | Stored unmodified `stats` & `types` | **Optional in Gen 1** (deterministic from max-DV `species, level`); **required in Gen 3** (EVs/natures). |

*(Gen 3 future fields to keep room for: weather + turns, spikes layers per side, light screen/reflect turns, Wish/Future Sight timers, items, abilities, EVs/natures, per-move `maybe_disabled`.)*

### B. Engineered Matchup Features (`cs3`, `features.h` — Keep Core & Fix `m.pp == 0` Bug)

`rby4` ablation (§7) showed **`move_feat` (`KL = 0.2041`)** and **`switch_feat` (`KL = 0.0402`)** carry almost all of `cs3`'s value, while `side_extra` / `foe_threat` / `active_extra` were near-zero (`KL ≤ 0.005`):
- **Keep & fix:**
  - **Our active moves vs. foe active (`4 × 9`):** `min/max/crit_max` damage per-mille of foe HP (capped 2000), `ko%`, `crit_ko%`, `crit%`, `hit%` (of 256), `type_eff` (×4), `moves_first` (`-1/0/+1`).
  - **Our switch-ins vs. foe active (`6 × 5`):** `max_taken_dmg%`, `max_taken_ko%`, `max_dealt_dmg%`, `max_dealt_ko%`, `speed_cmp`.
  - **Bug fix in `features.h` `incoming()`:** Skip `m.pp == 0` moves when computing `max_taken` / `max_dealt` (currently `features.h` includes 0-PP moves as if usable).
- **Candidate additions to evaluate:**
  - `breaks_50%_recovery` (`min/max_dmg > 50%`), `2HKO` / `crit+hit KO`.
  - Gen 1 status-infliction legality per move (Body Slam vs. Normal, Blizzard vs. Ice, T-Wave vs. Ground, Sleep/Freeze Clauses).
- **Cleanup vs. `rby4`:** Drop all `zero_linear`s (only existed for `cs2 → cs3` warm-start) and eliminate `request_features`'s on-GPU move-ID / species-ID matching hack.

*Note on per-player computation:* Because our own move and switch-in calculations need our **private** unrevealed moves and exact HP against the foe's **public** state, `cs3` matchup features remain per-player (computed from our private `Request` + foe's `PublicBookkeeping`).

### C. Private Info & Action Surface (`Request`)

Strictly viewer-private (from `RequestData`):
- **Header flags:** Really only **2 non-redundant flags**: `is_force_switch` (`kind == Switch`, free switch-in without taking a hit) and `maybe_locked` (partial-trapping ambiguity on turns 2+ and turn after silent end). No need for a dedicated Header token—can fold onto `[CLS]` or our active token. *(Drops `rby4`'s dead `update`, constant `size`, and redundant `locked`/`recharge`/`trapped`, and fixes clamping categorical `kind` as a raw float.)*
- **4 Active Moves (`4` fields each):** `move_id`, `pp`, `maxpp`, `disabled` (in Showdown's `move(1..4)` order, handling locks / Struggle / Fight / Mimic / Transform).
- **6 Our Party Mons (`14` fields each):** in Showdown slot order (active first, matching `switch(2..6)` directly): `species`, `level`, exact `hp`, exact `max_hp`, `status`, `active`, stored `atk/def/spe/spc`, all `4` moves (including unrevealed; fix `rby4`'s unmasked `move_id == 0` sum).

---

## 5. Architecture & Output Heads

### Single Bidirectional Trunk
- **Target size:** **10–15M parameters** (exact `d / heads / ff / depth` deferred to spec; for reference, `pi4`'s trunk `d=384, heads=6, ff=1152, depth=8` is `~11.8M` in layers + `~1.4M` in embeddings/heads ≈ `~13.2M` total).
- Stock PyTorch Pre-LN bidirectional `TransformerEncoder` (`norm_first=True`, `activation="gelu"`, `dropout=0.0`) + final `LayerNorm`.
- **100% stateless:** one forward pass per decision, zero KV-cache in search, clean advantage filtering during RL.

### Output Heads
- **`[CLS]` Value token (`x[0]`):** Learned dummy vector (optionally carrying global battle/header flags). Feeds **Value head:** `Linear(d → 3)` → `(loss, draw, win)` logits, trained via CE against TD(λ) returns (consider Ataraxos's split `λ_val = 0.8` / `λ_adv = 0.5` + larger batch size for PP/hax variance). Does **not** drive policy logits.
- **Target token:** For each legal choice `c`, the transformer output vector of the specific token `c` refers to—`req_moves[i]` for `move(i)`, `req_mons[s]` for `switch(s)`.
- **Policy head (open — see probe results in §7):**
  - **Option A — Active-to-action dot product (`rby4`/`pi4` default):**
    `q = query(req_mons[0])`, `k_c = key(target_tok + choice_emb(c))`, `logit_c = (q · k_c) / √d`.
  - **Option B — Direct per-action token readout with split Move / Switch heads (Loxias-style):**
    Drop `query(active)` and score each action token directly via separate Move and Switch projections (`Linear(d → 1)` or small 2-layer MLP) on `target_tok`.
- **Q-head (Expected SARSA — SETTLED: single logit `(0, 1)`):**
  - `MLP(x[0] + tc) → 1` scalar logit per choice (replaces `rby4`'s 3-class W/D/L).
  - Rollout saves `q_exp[t] = Σ_a π(a | s_t) · sigmoid(Q(s_t, a))` ∈ `[0, 1]`.
  - Loss on taken action `a_t`: `BCEWithLogitsLoss(Q(s_t, a_t), target[t])`, where `target[t] = q_exp[t + 1]` on non-terminal steps and `(reward + 1) / 2` ∈ `{0, 0.5, 1}` at terminal steps.
- **Optional training-time auxiliary heads (zero inference cost):**
  - **Hidden Opponent Belief heads (preferred):** Multi-label BCE from `[CLS]` predicting unseen opponent species + multi-label BCE on each revealed foe mon token predicting its unrevealed moves.
  - **Opponent-Action head (skip):** Not useful for our search (which already determinizes hidden worlds and runs full policy inference from the opponent's POV), awkward target space under hidden info, and largely redundant with Expected SARSA.

---

## 6. Reference Point: Loxias (RBY)

[Loxias](https://pkmn.ai/wiki/projects/Loxias) (`0.0.0`) is an external RL-only RBY OU agent trained with PPO self-play (no human imitation) that plays **slightly stronger than `rby4`**.

### Side-by-Side Comparison

| Dimension | Loxias RBY (`0.0.0`, size `l`) | Redesign (this doc) | `rby4` (baseline) |
|---|---|---|---|
| **Backbone & size** | Stateless Transformer, `384 × 8` (**`9.8M`** params; `xl` is `384 × 12`, `14.6M`). | Stateless Pre-LN Transformer, **10–15M** params (ref: `384 × 8`, `ff=1152` ≈ `13.2M`). | `8.49M` total: **`3.29M`** decision block (`256 × 5`) + **`4.33M`** 3-stage history pipeline. |
| **History** | **None** ("pure embedding of the current state - no direct history"). | **None (`K = 0`)** — strictly current state (`PublicBookkeeping` + `last_damage`/`last_move`). | Heavy 3-stage causal history encoder (`window=8`, KV-cache). |
| **State & visibility split** | Wiki says "public battle state" + move & own-Pokémon tokens (details unspecified). | Explicit **Public Bookkeeping** + **Private Request** split, full Gen 1 Counter/duration/15-class status/0-PP fields, plus **`cs3` core matchup features**. | Single viewer `Bookkeeping` + `Request` + `cs3` (missing `last_damage`/`last_move`/`maybe_desync`, blind to 0-PP foe moves). |
| **Policy head** | **Direct per-token readouts:** split Move + Switch heads. | Open: **Option A** (`Q·K`) vs. **Option B** (split Move/Switch direct readouts). | Active-to-action `Q·K` dot product. |
| **Value & auxiliary heads** | **Value head** + **Opponent head**. No Q-head. | **Value head** (`W/D/L` 3-class from `[CLS]`) + **Expected SARSA Q-head** (**single `(0, 1)` BCE logit**) + optional **Hidden Belief** aux heads. | `W/D/L` Value head + `W/D/L` Expected SARSA Q-head. |
| **Training & scale** | Progressive `n → xs → s → m → l → xl` via **online distillation** (~4–10M games) → **KL-anchored PPO** (~2–5M, `1 → 0`) → **plain PPO** + **league**. **~500M games** total. | Expected SARSA + damped/filtered PPO (Ataraxos-style); scaling/warm-start recipe TBD. | ~**23M games** across `rby3` + `rby4` lineage, pure self-play. |
| **Search (RBY)** | Depth-1 matrix-game & decoupled-PUCT helped small nets, **within noise on largest nets**. Arena bot is **policy-only**. | Designed to be search-friendly (stateless; search determinizes worlds and runs full opp-POV policy). | Slow to search due to history stack / KV-cache. |

### Key Takeaways from Loxias
- **Offline distillation overfits and collapses on self-play**; if we warm-start or scale up via distillation, do **online distillation + KL-anchored PPO (`1 → 0`)**.
- **Training scale is a major confounder** (`~15–20×` more games + league play); keep `cs3` and Expected SARSA for sample efficiency, and validate checkpoints against diverse opponents / contrived probes ([eval-probes.md](file:///home/user/oak/docs/eval-probes.md)) rather than self-play Elo alone.

---

## 7. Completed Pre-Spec Experiments & Open Decisions

### Completed Pre-Spec Experiments (all on `rby4/ckpt1750.pt` + `~/teams1500`)

1. **History vs. state ablation (`oak.eval.ablate`, DONE 2026-12-06 — 64 games / 7,706 decisions):**
   - `h_win4` (window 8→4): `KL = 0.0107`, `96.9%` top-1, Value CE unchanged (`0.4317` vs `0.4320`).
   - `h_win1`: `KL = 0.1453`, `88.3%` top-1. `h_shuf`: `KL = 0.4059`, `80.6%` top-1, Value CE `0.4332`.
   - `state_shuf`: `KL = 3.5679`, `30.9%` top-1, Value CE `0.8908`.
2. **Policy-head ablation & frozen-trunk probes (DONE 2026-12-07 — 64 games / 6,596 decisions):**
   - `cos(q, q_mean) = 0.577` (p10 `0.379`, p90 `0.727`); `q_mean` → `KL = 0.4335`, `75.5%` top-1; `q_shuf` → `KL = 0.9371`, `63.6%` top-1.
   - Frozen-trunk 80/20 traj val probes: `SharedLinear(tc)` `0.2574` / `78.6%`; **`SplitLinear(tgt)` (Loxias-style, no `choice_emb`) `0.2269` / `80.3%`**; `SplitMLP(tgt)` `0.1689` / `83.3%`; `SplitMLP([tgt, active])` `0.0482` / `91.8%`.
   - *Takeaway:* `rby4` actively used `q(active_mon)`, and split Move/Switch projections beat shared + `choice_emb`. Does not settle `Q·K` vs. `SplitLinear` from scratch.
3. **`cs3` & party-PP zeroing ablation (DONE 2026-12-07 — 64 games / 6,596 decisions):**
   - `zero_move_feat`: **`KL = 0.2041`**, `89.7%` top-1; `zero_switch_feat`: `KL = 0.0402`, `94.0%` top-1; `zero_all_cs3`: `KL = 0.2605`, `85.4%` top-1 (`|ΔV| = 0.0275`).
   - `zero_side_extra` (`0.0003`), `zero_foe_threat` (`0.0023`), `zero_active_extra` (`0.0049`): essentially unused.
   - `zero_state_pp`: `KL = 0.0403`, **`|ΔV| = 0.0429`**, Value CE `0.4846 → 0.4914` (hurts Value more than zeroing all of `cs3`).
4. **Contrived-position probes (DONE 2026-12-07 — full table in [eval-probes.md](file:///home/user/oak/docs/eval-probes.md)):**
   - **Wrap `0`-PP cliff:** **FAIL** (`V = -0.7911` at `32` PP vs. `-0.7797` at `0` PP with zero damaging moves left).
   - **Stat-modification glitch:** **PASS** (paralyzed Dragonite `+0` spe `64` → `+2` spe `516` drops `V` by `-0.085`).
   - **1v1 Explosion draw head (`Golem 50HP` vs. `Surf Lax 380HP`):** **PASS (underconfident)** — `P(draw) = 0.166` (`166×` over `0.001` no-Explosion / `0.004` 2v1), `P(Explosion) = 0.432` (top move).

### Open Decisions

1. **Entity-token layout (next up):** Exact token set for `PublicBookkeeping` + `Private Request` — e.g. separate `12` public mons + `10` private tokens (`~23` tokens, close to `rby4`) vs. merged own-side tokens with `publicly_seen` + `public_hp%` (`~18` tokens) vs. dedicated tokens for both actives' moves (`~22` tokens), plus how `moveset()` encodes bench moves + `pp == 0`.
2. **Exact trunk dimensions** within the 10–15M target (e.g. `d=384, depth=8` with `ff=2d` ~10M like Loxias `l` vs. `ff=3d` ~13.2M like `pi4` vs. deeper `depth=10–12`) — **deferred until vast.ai 4090 (12+ cores) throughput benchmarking**.
3. **Policy head choice:** Keep active-to-action dot product (Option A) vs. switch to direct per-action readouts with split Move / Switch heads (Option B, Loxias-style) — tiebreak via small-scale from-scratch A/B if needed.
4. **Auxiliary Hidden Belief heads:** Whether to add multi-label BCE heads for unseen foe species + unrevealed foe moves during self-play (zero inference cost).
5. **Additional RBY engineered inputs & RL knobs:** Whether to add `2HKO` / `breaks_50%_recovery`, status-infliction legality, and side/mon PP totals (`side_alive_pp`, `pp_diff`), plus split `λ_val = 0.8` / `λ_adv = 0.5` and larger batch size.
6. **Training recipe & warm-start:** Train from scratch vs. progressive online distillation + KL-anchored PPO (and whether to add a checkpoint league).
