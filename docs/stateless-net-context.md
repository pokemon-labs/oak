# Stateless Network Design Context (Public Bookkeeping + Private Request + Raw Update History)

Working context for specifying a successor to `rby4` (`cs3` + Expected SARSA, `8.49M` params). Nothing here is final—settled preferences are distinguished from open questions below.

---

## 1. Motivation & Ataraxos Takeaways

`rby4` puts **4.33M of its 8.49M params** (51%) into a 3-stage history pipeline (`LineEncoder` + `UpdateEncoder` + 4 causal layers, `window=8`), leaving only `3.29M` in its 5-layer decision block. That history stack complicates and slows down search (every search node must carry/clone KV-caches or re-encode recent updates) and hurts training throughput.

The Ataraxos paper ([`common/docs/ataraxos.pdf`](../common/docs/ataraxos.pdf), §§S2.1–S2.2 & p. 25) hit the same wall in Stratego RL:
- Temporal attention / recurrence over turns hurt compute-normalized RL performance due to runtime/memory overhead and poor interaction with advantage filtering.
- Instead, Ataraxos uses **one stateless encoder-only transformer** fed two complementary forms of history:
  1. **Cumulative bookkeeping features (§S2.1):** Long-horizon facts that never age out, folded directly onto the state.
  2. **Raw recent moves (§S2.2):** The last 32 raw moves appended directly as input features (no separate history encoder, no KV-cache).

Our goal is the Pokémon equivalent: **one stateless bidirectional Pre-LN transformer (10–15M params)** fed **Public Bookkeeping + Private Request + Raw Per-Update History**.

---

## 2. High-Level Input Split

Every decision is a single flat token sequence:

```text
[ [CLS] Value (1) | Private Request + cs3 (11) | Public Bookkeeping + cs3 + last (14) | Raw Update History (K) ]
```

1. **Public Bookkeeping (`14` tokens):** Everything publicly observable from the shared battle log for *both* sides—what the opponent knows about us and what we know about them. Designed from first principles to cover every real field of `Showdown::Bookkeeping`, rather than blindly inheriting `state-tokens.h`.
2. **Private Request (`11` tokens):** What only we know (unrevealed Pokémon, unrevealed moves, exact HP/max HP, stored stats, PP/maxPP) plus the Showdown decision interface (`kind`, locks, `disabled`, Showdown slot order).
3. **Raw Update History (`K` tokens):** Minimal raw action records for the most recent `K` engine updates (including deduced unrevealed moves).

Both **Public Bookkeeping** and **Private Request** include our own Pokémon on purpose: Public Bookkeeping tells the network *what our opponent has seen of us* (crucial for bluffing, preserving surprise KOs/Explosion/Counter, and tracking opponent beliefs), while Private Request tells the network *what we actually have and can legally click*.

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

*(Also: `deductPP` in `data/mods/gen1/scripts.ts:37-42` sends a private `|-hint|` to `this.side` on `0 → 63` PP underflow — zero new info to the owner, and exact `0 → 63` tracking is already deduced from the public log; see [gen1-pp-bookkeeping.md](file:///home/user/oak/docs/gen1-pp-bookkeeping.md). For future Gen 3 / ADV OU context: `|split|` also hides own exact HP% and adds a silent Pressure announcement in `data/mods/gen3/abilities.ts:186`.)*

### Consequence: Truly Public, Shareable Bookkeeping
Because the Gen 1 public stream differs from the owner stream **only by HP%**:
- A **truly public `PublicBookkeeping`** built strictly from the `shared` public stream—where **both** sides start empty, fill Pokémon in order of first appearance, reveal moves only when used, and track `%`-estimated HP—has three major properties:
  1. **Zero train/test mismatch:** At test time on Showdown, convert our own HP through `view_percent` when feeding `PublicBookkeeping` (while keeping exact HP in `Request`).
  2. **Shared in RL & search rollouts:** One `PublicBookkeeping` + one raw-update history buffer serves both players (just swap `(ours, foe)` perspective at encode time).
  3. **"What opp knows about us" for free:** Unrevealed mons and unrevealed moves on our side are naturally absent from Public Bookkeeping and present only in Private Request.

### Replace `Showdown::Bookkeeping` In-Place (Single Purely-Public `Bookkeeping`)
`rby4` is deprecated (only running as a static package on `pkmn.ai`), and we are replacing the self-play and tokenization stack for the new stateless net anyway. Keeping two separate 1,400-line bookkeeping implementations is unnecessary:
- **`pi4` ([pi4.h](file:///home/user/oak/cpp/include/encode/tokens/pi4.h#L29-L61)) stays intact:** `pi4_bookkeeping()` builds state from `d.state()` + `d.durations()` and only reads 4 public fields (`last_selected_move`, `last_used_move`, `last_moves[s]`, `unshown[s]`), which are identical in a purely-public `Bookkeeping` (~5-line update).
- **`Client` ([client.h](file:///home/user/oak/cpp/include/showdown/client.h)):** Converts our own HP through `view_percent` when feeding `bk_`, while `RequestData` already holds our exact private team.
- **`Sampler` ([sampler.h](file:///home/user/oak/cpp/include/determinize/sampler.h)):** Gets simpler — `World::foe` *already is* the public `Bookkeeping` (no `Seen::hide()` needed to reconstruct what the foe saw of us); `Sampler` just takes `(public_bk, our_private_side)`.
- **`SelfPlay`:** Tracks one shared public `Bookkeeping` (+ 32-update ring buffer) per battle instead of `bk[2]`, halving bookkeeping work.

**Plan:** Refactor `Showdown::Bookkeeping` in-place to be purely public (built on the 1M-game-verified PP/continuation/boost logic in [gen1-pp-bookkeeping.md](file:///home/user/oak/docs/gen1-pp-bookkeeping.md)) alongside the new self-play and tokenization stack.

---

## 4. Complete Field Inventory

### A. Public State (`PublicBookkeeping` → `14` tokens: `2` Actives + `12` Party)

Every real game-state field in `Showdown::Bookkeeping` / `PKMN::Battle` / `PKMN::Durations` (excluding private RNG, parsing scratch `stored`, and intra-turn-only `flinch`/`multi_hit`):

| Scope | Fields | Notes / Changes vs. old `rby4` `state-tokens.h` |
|---|---|---|
| **Battle** | `turn` | Clamped (e.g. `1000`), scaled. |
| | `last_damage` | **New vs. `rby4`** (previously `pi4`-only). Needed for Counter / Bide. |
| **Side (×2: ours, foe)** | `teamsize` | Via per-slot `exists` (`k <= teamsize`). |
| | `last_selected_move`, `last_used_move` | **New vs. `rby4`** (previously `pi4`-only). |
| | `last_moves.counterable`, `unshown` (maybe-desync) | **New vs. `rby4`** (previously `pi4`-only). |
| | `last_moves.index` | **New** (move slot 1–4 of last click; minor Counter/Mirror Move detail). |
| **Active (×2: ours, foe)** | `species`, `type1`, `type2` | Types can differ from species (Conversion / Transform). |
| | Effective `stats` (`atk, def, spe, spc`) | Modified stats incl. boosts, status drops, Gen 1 stat-mod glitch. |
| | `boosts` (`atk, def, spe, spc, acc, eva`) | `-6..+6`, scaled `/ 6`. |
| | Active `moves[4]` + `pp[4]` | Active's current moveset (differs from stored after Mimic / Transform). |
| | `volatiles` (16 persistent flags) | `bide, thrashing, charging, binding, invulnerable, confusion, mist, focus_energy, substitute, recharging, rage, leech_seed, toxic, light_screen, reflect, transform`. |
| | `substitute_hp`, `toxic_counter`, `volatile.state` | `state` holds Bide accumulated damage, etc. |
| | `disable_move` | Resolved to `Move` ID (`0` if none). |
| | `transform_species` | **New vs. `rby4`** (`side<<3 \| slot` of Transform target). |
| | Public count-up `durations` | `confusion` (`0–7`), `disable` (`0–15`; note `rby4` divided by `7`—fix scale), `attacking` (`0–7`), `binding` (`0–7`). Never leak hidden countdown RNG. |
| **Party (×12: 6 ours, 6 foe)** | `exists`, `seen`, `is_active` | Both sides numbered by public first-appearance order (`1..6`). |
| | `species`, `level`, `hp`, `max_hp`, `status`, `sleep_turns` | Public `%`-estimated HP for both sides; public status (`slp`, not Rest/counter); count-up `sleep_turns` (`0–7`). |
| | Party `moves[4]` + `pp[4]` | Only publicly revealed moves (unrevealed slots zeroed on both sides). |
| | Stored unmodified `stats` & `types` | **Optional in Gen 1** (deterministic from max-DV `species, level`); **required in Gen 3** (EVs/natures). |

*(Gen 3 future fields to keep room for: weather + turns, spikes layers per side, light screen/reflect turns, Wish/Future Sight timers, items, abilities, EVs/natures.)*

### B. Engineered Matchup & Side Features (`cs3`, `features.h` — Keep)

Keep `cs3`'s engineered features (cheap to compute in C++, strong prior for damage/KO arithmetic, easy to ablate later via input fuzzing):
- **Our active moves vs. foe active (`4 × 9` → added to Request move tokens):** `min/max/crit_max` damage per-mille of foe HP (capped 2000), `ko%`, `crit_ko%`, `crit%`, `hit%` (of 256), `type_eff` (×4), `moves_first` (`-1/0/+1`).
- **Our switch-ins vs. foe active (`6 × 5` → added to Request party tokens):** `max_taken_dmg%`, `max_taken_ko%`, `max_dealt_dmg%`, `max_dealt_ko%`, `speed_cmp`.
- **Foe's known active moves vs. our active (`4 × 9` → summed onto foe active token).**
- **Active & side summaries (added to both active tokens):** active mon's `status_emb`, `hp_frac`, `sleep_turns`; per-side `alive/6`, `total_hp_frac/6`, `unseen/6`, Sleep Clause active (alive non-Rest sleeper), Freeze Clause active.

*Note on per-player computation:* Because our own move and switch-in calculations need our **private** unrevealed moves and exact HP against the foe's **public** state, `cs3` matchup features remain per-player (computed from our private `Request` + foe's `PublicBookkeeping`).

### C. Private Info & Action Surface (`Request` → `11` tokens)

Same clean layout as `tokens.h` / `policy.py`, strictly viewer-private:
- **1 Header token (`7` fields):** `kind` (`move`/`forceSwitch`/`wait`), `update`, `locked`, `recharge`, `trapped`, `maybe_locked`, `size`.
- **4 Active Move tokens (`4` fields each):** `move_id`, `pp`, `maxpp`, `disabled` (in Showdown's `move(1..4)` order, handling locks / Struggle / Fight / Mimic / Transform).
- **6 Our Party tokens (`14` fields each):** in Showdown slot order (active first, matching `switch(2..6)` directly): `species`, `level`, exact `hp`, exact `max_hp`, `status`, `active`, stored `atk/def/spe/spc`, all `4` moves (including unrevealed).

### D. Raw Per-Update History (`K` tokens, Minimal)

**Per-update, not per-turn:** Each entry corresponds to one engine update (`SelfPlay::advance_with`), not one game turn. Gen 1 has 1–2 updates/turn (main turn + optional faint replacement); Gen 3 can have 3+ updates/turn (e.g. Baton Pass switch → opponent attack & KO → replacement → Spikes KO → replacement). One update cleanly holds `(our_action, foe_action)` where an idle side during a single-sided replacement gets `PASS`.

**Minimal per-side action fields:**
- `actor_species` (active Pokémon taking the action; `0` if none/PASS)
- `action_kind ∈ {NONE, MOVE, SWITCH, FORCE_SWITCH, PASS, UNREVEALED_MOVE}`
- `payload`: `move_id` (for `MOVE`), incoming `species` (for `SWITCH` / `FORCE_SWITCH`), `0` otherwise
- Plus 1 shared per-update field: `moved_first` (`0` = none/N/A, `1` = us, `2` = foe)

**Deduced `UNREVEALED_MOVE`:** Whenever a side definitely clicked *some move* (not a switch) without revealing which one:
- Obvious cases: full paralysis, asleep, frozen, flinched, bound, confusion self-hit.
- Priority/order deduction: switches always execute before moves (except Gen 3 Pursuit, which announces itself directly as `MOVE(Pursuit)`). So if a side fainted before acting—or stayed in against Gen 3 Baton Pass—we know they clicked a move and emit `UNREVEALED_MOVE`.
- Built strictly from the public stream, so raw history is also 100% shared between both players (just flip `(ours, foe)`).

*(Kept minimal for now; optional extra outcome flags like `cant_reason`, `miss/fail/immune`, `crit`, `ko` can be added later if ablations show value.)*

---

## 5. Architecture & Output Heads

### Single Bidirectional Trunk
- **Target size:** **10–15M parameters** (exact `d / heads / ff / depth` deferred to spec; for reference, `pi4`'s trunk `d=384, heads=6, ff=1152, depth=8` is `~11.8M` in layers + `~1.4M` in embeddings/heads ≈ `~13.2M` total).
- Pre-LN bidirectional TransformerEncoder layers + final LayerNorm over the `26 + K` tokens.
- **100% stateless:** one forward pass per decision, zero KV-cache in search, clean advantage filtering during RL.

### Output Heads & Terminology
- **`[CLS]` Value token (`x[0]`):** Learned dummy vector with no input features of its own. Attends over all tokens to form a global state summary.
  - Feeds **Value head only:** `Linear(d → 3)` → `(loss, draw, win)` logits.
  - Does **not** drive the policy logits.
- **Target token:** For each legal choice `c`, the transformer output vector of the specific Request token `c` refers to—`req_moves[i]` for `move(i)`, `req_mons[s]` for `switch(s)`.
- **Policy head (two options—keep Option A for now, worth ablating Option B):**
  - **Option A — Active-to-action dot product (`rby4`/`pi4` default):**
    `q = query(req_mons[0])` (our active mon), `k_c = key(target_tok + choice_emb(c))`, `logit_c = (q · k_c) / √d`.
    *(Parallels Ataraxos's `Q·K` head over `(from, to)` squares; in Pokémon singles the "from" mon is always fixed, so this is an inductive bias conditioning each choice on the active mon rather than extra expressiveness.)*
  - **Option B — Pure per-action token readout (simpler):**
    Drop `query(active)` and score each action token directly via `Linear(d → 1)` (or small 2-layer MLP) on `target_tok + choice_emb(c)`. After 6–8 layers of full self-attention, every move and bench token has already attended to the active mon.
- **Q-head (Expected SARSA):** `MLP(x[0] + target_tok + choice_emb(c)) → 3` W/D/L logits per choice.

---

## 6. Reference Point: Loxias (RBY)

[Loxias](https://pkmn.ai/wiki/projects/Loxias) (`0.0.0`) is an external RL-only RBY OU agent trained with PPO self-play (no human imitation) that plays **slightly stronger than `rby4`**. Its architecture and training recipe provide a useful empirical check on our tentative redesign—with the caveat that the wiki leaves some input details unspecified and the training regimes differ dramatically.

### Side-by-Side Comparison

| Dimension | Loxias RBY (`0.0.0`, size `l`) | Tentative Redesign (this doc) | `rby4` (baseline) |
|---|---|---|---|
| **Backbone & size** | Stateless Transformer, `384 × 8` (**`9.8M`** params; `xl` is `384 × 12`, `14.6M`). `l`→`xl` delta (`+4.8M` / 4 layers ≈ `1.2M`/layer ≈ `8d²`) suggests a narrower FFN (`~2× d`) than `pi4`'s `3× d`. | Stateless Pre-LN Transformer, **10–15M** params (ref: `384 × 8`, `ff=1152` ≈ `13.2M`). | `8.49M` total: **`3.29M`** decision block (`256 × 5`) + **`4.33M`** 3-stage history pipeline. |
| **History** | **None** ("pure embedding of the current state - no direct history"). | **Stateless raw update ring buffer** (`K` recent updates appended as flat tokens) + cumulative `PublicBookkeeping`. | Heavy 3-stage causal history encoder (`window=8`, KV-cache). |
| **State & visibility split** | Wiki says "public battle state" + move & own-Pokémon tokens. *Unspecified:* exact tokenization, whether own-public vs. own-private visibility is separated, Counter bookkeeping (`last_damage` / `maybe_desync`), or engineered damage features. | Explicit **Public Bookkeeping (14)** + **Private Request (11)** split (models what opp knows about us), full Gen 1 Counter/duration fields, plus **`cs3` engineered matchup features**. | Single viewer `Bookkeeping` + `Request` + `cs3` (missing `last_damage` / `last_move` / `maybe_desync`). |
| **Policy head** | **Direct per-token readouts:** Move head (1 logit/move tok) + Switch head (1 logit/own-mon tok), combined into one legal-choice softmax. | **Option A:** Active-to-action `Q·K` dot product; **Option B:** pure per-action readout (open). | Active-to-action `Q·K` dot product. |
| **Value & auxiliary heads** | **Value head** (win estimate from global token) + **Opponent head** (cross-entropy predicting opponent's action from global token). No Q-head. | **Value head** (`W/D/L` 3-class from `[CLS]`) + **Expected SARSA Q-head** (`W/D/L` per choice). No opponent head. | `W/D/L` Value head + Expected SARSA Q-head. |
| **Training & scale** | Progressive `n → xs → s → m → l → xl` via **online distillation** (~4–10M games) → **KL-anchored PPO** (~2–5M, `1 → 0`) → **plain PPO** + **league** (past smaller/current checkpoints + heuristics). **~500M games** total (`300M+` on large runs), 1× RTX 5090. | Expected SARSA + damped/filtered PPO (Ataraxos-style); scaling/warm-start recipe TBD. | ~**23M games** across `rby3` + `rby4` lineage, pure self-play. |
| **Search (RBY)** | Tested depth-1 matrix-game search (sampled worlds + opp-head blend) & decoupled-PUCT MCTS; helped small nets, **within noise on largest nets** (value error compounds). Arena bot is **policy-only**. | Designed to be search-friendly (stateless), though live value of search vs. strong policy remains to be tested. | Slow to search due to history stack / KV-cache. |

### Conclusions & Implications for Our Redesign

1. **Strong validation of dropping `rby4`'s history encoder and putting ~10–15M params into one stateless trunk.**
   Loxias beats `rby4` with **zero direct history** and a `384 × 8` (`9.8M`) stateless transformer—almost exactly our target trunk size (`10–15M`), and `~3×` larger in the decision block than `rby4`'s `3.29M`. Spending half the parameter budget on a causal history stack is unnecessary for strong RBY play.
2. **Don't over-invest FLOPs in a long history window `K` upfront—treat `K=0` as a real baseline.**
   Because a history-free current-state transformer already surpasses `rby4`, RBY's value from raw update history is likely concentrated in subtle behavioral/bluffing cues (e.g., stay-in reads, unrevealed clicks, double-switch patterns) rather than core tactical strength. Keep the 32-update ring buffer in C++ as planned, but **benchmark `K=0` against small `K` (e.g. `K=8` or packed `8–16`)** rather than paying `1.63×–2.28×` FLOPs for `K=16..32` by default.
3. **Training scale is a major confounder—our input/RL recipe is likely much more sample-efficient.**
   Loxias's edge over `rby4` comes with **~15–20× more self-play games** (`300M+` on large runs / `~500M` total vs. `rby4`'s `~23M`), a **`~3×` larger decision trunk**, **progressive distillation**, and **league play**. That `rby4` is only slightly behind suggests our denser signals (`cs3` damage/KO features, Expected SARSA Q-head, advantage filtering) buy substantial sample efficiency. We should **keep `cs3` and Expected SARSA** unless ablations show they bottleneck asymptotic strength—and note that **league opponents** and **longer training / progressive scaling** may matter as much as architecture.
4. **Promote direct per-token policy readouts (Option B) — specifically split Move / Switch heads.**
   Loxias confirms that separate linear/MLP heads on move tokens and own-Pokémon tokens (without an active-mon `Q·K` dot product) work well at `384 × 8`. This strengthens the case for Option B, especially using distinct Move and Switch readout projections rather than forcing both through one shared projection + `choice_emb`.
5. **Consider adding a lightweight Opponent-Action auxiliary head.**
   Loxias pairs PPO with cross-entropy prediction of the opponent's action from the global token. This is cheap to add alongside our Value and Q heads, gives dense per-step supervision specifically targeting simultaneous-move prediction, and supplies an opponent prior if we ever test shallow matrix-game search. *(Design detail to check before adopting: what target space to predict when the opponent's moves/bench are partially hidden—e.g. public action slots or revealed-move/switch classes—and whether it actually helps on top of Expected SARSA.)*
6. **If we warm-start or scale up via distillation, do it online + KL-anchored.**
   Loxias explicitly reports that **offline distillation on fixed teacher positions overfit and collapsed once self-play began**, whereas **online distillation** (student plays its own games, ~4–10M) followed by **KL-anchored PPO** (weight `1 → 0`, ~2–5M) worked cleanly. This directly informs any future warm-start of our 10–15M stateless net from `rby4`/`pi4` (or progressive `small → large` scaling).
7. **Optimize for policy strength first; don't rely on offline eval alone.**
   Loxias's RBY search results (gains vanishing into noise at `l`/`xl` due to compounding value error) reinforce prioritizing raw policy/value quality in the 10–15M trunk—and if we do pursue test-time search, value calibration (not just search speed) will be the real hurdle. Likewise, Loxias's observation that small offline self-play gains often failed to transfer to the live ladder argues for validating architecture/checkpoint choices against a diverse opponent pool or live A/B testing rather than self-play Elo alone.

---

## 7. Open Decisions & Next Steps

1. **History window `K` and token packing:**
   Base sequence is `26` tokens (`1` Val + `11` Request + `14` Public State). At `d=384, ff=1152`, attention is **<3% of layer FLOPs** even at `N=58`, so compute scales nearly linearly with `N = 26 + K`:

   | Option | Updates covered | Approx. turns | Total tokens `N` | FLOPs vs. `K=0` |
   |---|---|---|---|---|
   | `K=0` (bookkeeping only, Loxias-style) | 0 | — | 26 | `1.00×` |
   | `K=8` (1 update/tok) | 8 | ~4–7 | 34 | `1.31×` |
   | `K=16` (1 update/tok) | 16 | ~10–15 | 42 | `1.63×` |
   | `K=32` (1 update/tok) | 32 | ~22–30 | 58 | `2.28×` |
   | **Packed (2 updates/tok, 16 toks)** | **32** | **~22–30** | **42** | **`1.63×`** |
   | **Multi-res (`8×1 + 8×2`, 16 toks)** | **24** | **~16–22** | **42** | **`1.63×`** |

   *Suggestion:* Store a **32-update ring buffer** in C++ (`PublicBookkeeping`) regardless, so the data format supports up to 32 updates and `K` (`0` vs. small `K` vs. packed) remains a pure model-config knob.

2. **Exact trunk dimensions** within the 10–15M target (e.g. `d=384, depth=8` with `ff=2d` ~10M like Loxias `l` vs. `ff=3d` ~13.2M like `pi4` vs. deeper `depth=10–12`) — **deferred until vast.ai 4090 (12+ cores) throughput benchmarking**.
3. **Policy head choice:** Keep active-to-action dot product (Option A) vs. switch to direct per-action readouts with split Move / Switch heads (Option B, Loxias-style).
4. **Auxiliary opponent-action head:** Whether to add a Loxias-style opponent-action cross-entropy head alongside our Expected SARSA Q-head (and how to define its target space under hidden info).
5. **Training recipe & warm-start:** Whether to train from scratch vs. progressive online distillation + KL-anchored PPO (and whether to add a checkpoint league).
6. **Pre-spec experiment — `rby4` input-fuzzing ablation (`oak.eval.ablate`, DONE 2026-12-06):**
   Ran on `rby4/ckpt1750.pt` + `~/teams1500` (64 games / 128 trajectories / 7,706 decisions, `window=8`):

   | Variant | KL(intact ‖ variant) | Top-1 kept | Mean `\|ΔV\|` | Value CE |
   |---|---:|---:|---:|---:|
   | `const` (base rate) | — | — | — | `0.6931` |
   | **`intact`** | `0.0000` | `1.000` | `0.0000` | **`0.4320`** |
   | `h_win4` (window 8→4) | **`0.0107`** | **`0.969`** | `0.0062` | **`0.4317`** |
   | `h_win1` (window 8→1) | `0.1453` | `0.883` | `0.0245` | `0.4329` |
   | `h_shuf` (shuffle all history) | `0.4059` | `0.806` | `0.0294` | `0.4332` |
   | `foe_shuf` (shuffle foe mons) | `2.4961` | `0.382` | `0.6632` | `1.0822` |
   | `state_shuf` (shuffle all state) | `3.5679` | `0.309` | `0.5654` | `0.8908` |
   | `both_shuf` | `3.7596` | `0.288` | `0.5739` | `0.9027` |

   **Takeaway:** Strongly validates dropping the 4.33M-param causal history stack. Turns 5–8 (`h_win4`) contribute virtually nothing (`KL = 0.0107`, `96.9%` top-1 kept, value CE unchanged at `0.4317`), and shuffling the entire history encoder barely moves value (`0.4320 → 0.4332`, `|ΔV| = 0.029`), whereas shuffling bookkeeping/state destroys both policy (`30.9%` top-1) and value (`0.8908` CE). Start the new stateless net benchmarking `K=0` vs. small `K` (4–8).
