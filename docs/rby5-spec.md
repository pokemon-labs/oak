# `rby5` Network Specification

Stateless bidirectional Transformer for RBY OU (`K = 0` direct history). Trained runs with different RL hyperparameters share this architecture and are named `rby5a`, `rby5b`, etc.

---

## 1. Input Contract & Invariants

Strictly current state — **no history encoder, no raw log tokens, no update ring buffer, no KV-cache**:

1. **Public Bookkeeping (`cpp/include/showdown/bookkeeping.h`):** Symmetrically public state parsed strictly from the shared battle log for both sides (`%`-estimated HP via `view_percent`, first-appearance mon discovery `1..6`, revealed moves with exact `u6` PP wrap, effective stats/boosts, volatiles, count-up durations, `last_damage`, `last_selected_move`, `last_used_move`, `counterable`, `unshown`). One instance is shared across both players in self-play and search rollouts.
2. **Private Request (`cpp/include/showdown/request-data.h`):** Viewer-private team (unrevealed mons/moves, exact HP/max HP, stored stats, active PP/maxPP) and Showdown decision interface (`is_force_switch`, `maybe_locked`, `locked`, `recharge`, `disabled`, slot order). Joined to `PublicBookkeeping`'s first-appearance slots via `req_slot -> pub_slot` (`public_view.number[viewer][order[i]]` in `SelfPlay`; exposed `party_` + `pub_view_` in `Client`); `d.sleep(pos)` is looked up by `bk.order[pos] == pub_slot`, never by `req_slot`.
3. **Engineered Matchup Features (`cpp/include/encode/tokens/features.h`):** Per-move and per-mon (active + bench) damage/KO/speed features computed per viewer from our private `Request` + `PublicBookkeeping` (live active/PP + foe state), pre-aligned in C++ directly onto their owning tokens.

**Gen 1 bench invariant:** Showdown's `|request|` omits bench PP and collapses sleep/Rest to `"slp"`. In Gen 1, a bench mon cannot spend PP or gain status without having been active, so any spent PP or sleep/Rest state on a bench mon is already tracked in `PublicBookkeeping`; unrevealed moves have `pp == maxpp` and unrevealed mons have `status = NONE`. Max DVs, max StatExp, and max PP Ups are assumed throughout.

**Fixed 9-slot action space:**
- Slots `0..3` = `move(1..4)`, slots `4..8` = `switch(2..6)`, aligned with `legal_mask: bool[B, 9]`.
- Strictly **permutation-equivariant** across `our_moves[0..3]`, `our_mons[1..5]`, and `foe_mons[1..5]` (no slot-index positional embeddings).

---

## 2. Token Sequence (`[B, 18, d]`)

Fixed 18-token sequence — zero padding, zero masks in self-attention:

| Indices | Token(s) | Role Embedding | Count | Alignment |
|---|---|---|---|---|
| `0` | `[CLS]` | `cls_token` (`nn.Parameter(d)`) | 1 | Pure learned readout (Value & Q-head) |
| `1` | `[FIELD]` | `role_field` | 1 | Global battle + side-level state |
| `2..5` | `our_moves[0..3]` | `role_our_move` (shared) | 4 | Action slots `0..3` (`move 1..4`) |
| `6` | `our_mons[0]` | `role_our_active` | 1 | Showdown slot 0 (active / fainted on `forceSwitch`) |
| `7..11` | `our_mons[1..5]` | `role_our_bench` (shared) | 5 | Action slots `4..8` (`switch 2..6`) |
| `12` | `foe_mons[0]` | `role_foe_active` | 1 | Foe active (`foe.order[0]`) |
| `13..17` | `foe_mons[1..5]` | `role_foe_bench` (shared) | 5 | Foe bench (`foe.order[1..5]` + unseen slots) |

---

## 3. Input Embeddings & P2 Projections

All Gen 1 categoricals are packed as `uint8` from C++.

### Shared Embedding Tables (`20,912` params)
- `species_emb`: `Embedding(152, 64)` (`0` = none/unseen, `1..151` species)
- `move_emb`: `Embedding(167, 64)` (`0` = none/empty, `1..165` moves, `166` = `Fight`/`Recharge`; `recharging` is already in `active_part`, and a dedicated `Recharge` row would never train since `r.active.recharge` always has `n_legal == 1`)
- `status_emb`: `Embedding(15, 16)`:
  - `0: NONE`, `1: PSN`, `2: BRN`, `3: FRZ`, `4: PAR`, `5: TOX`
  - `6..12: SLP_1..SLP_7` (normal sleep, `d.sleep` clamped to `1..7`)
  - `13: REST_1` (`d.sleep == 1`, 2 turns left), `14: REST_2` (`d.sleep == 2`, wakes next turn)
- `type_emb`: `Embedding(16, 16)` (`0` = none, `1..15` Gen 1 types; mono-type repeats `type1` in `type2` per `libpkmn`)

### Shared 4-Move Set Encoder (`encode_moveset`, output `64`)
Used for `our_mons` (`RequestData::side[i].moves` + per-move `revealed` bit; note Showdown/`RequestData` put `active.moves` in `side[0].moves` on Transform/Mimic), `foe_mons` (4 public moves), and `active_part` (`PublicBookkeeping`'s `active.moves[4]` for both sides — symmetric and survives `r.active.locked == true`):
- Per slot `i ∈ {0..3}`: `cat([move_emb(id) (64), pp_is_0, pp_is_1, pp / maxpp, pp / 64, revealed])` (`69` dims), where:
  - `pp_is_0` / `pp_is_1` are gated by `id != 0 && maxpp > 0`.
  - `revealed` is `1` iff the move is revealed in `PublicBookkeeping` on `our_mons`, and `1` for all `id > 0` on `foe_mons` and `active_part`.
  - `maxpp = 5` when `v.transform() == true` on `active_part`, else `PKMN::Data::max_pp(id)`.
  - `pp / maxpp` is left uncapped so `0 → 63` Wrap underflow (`63 / 32 ≈ 1.97`) remains distinguishable.
- `Linear(69, 64) → SiLU`, masked by `(id > 0)`, summed over the 4 slots → `[..., 64]`.

### Per-Token P2 Projection MLPs (`Linear(in_dim, d) → SiLU → Linear(d, d)`)

#### `[FIELD]` (`in_dim = 273`)
- Categoricals (`256`): `move_emb` × 4 for `(our, foe) × (last_selected_move, last_used_move)`.
- Scalars (`17`):
  - Battle (`4`): `min(turn, 1000) / 100`, `last_damage / 512`, `is_force_switch` (`kind == Switch`), `maybe_locked`.
  - Counter/desync (`4`): `our_counterable`, `our_unshown` (`unshown && counterable`), `foe_counterable`, `foe_unshown`.
  - Clauses (`4`): `our_sleep_clause`, `our_freeze_clause`, `foe_sleep_clause`, `foe_freeze_clause` (`our_*` = our side has a living non-Rest sleeper / living frozen mon, blocking foe's sleep/freeze; `foe_*` = foe's side, blocking ours).
  - Side PP summaries (`5`): `our_alive_pp / 256`, `our_recovery_pp / 64`, `foe_revealed_alive_pp / 256`, `foe_recovery_pp / 64`, `foe_unrevealed_moves / 24` (unrevealed move slots across living foe mons: `4` per unseen mon, `max(0, 4 - n_revealed)` per seen living mon, `0` for Ditto once Transform is revealed; recovery = `Recover`, `Soft-Boiled`, `Rest`).
- Output: `field_mlp(x) + role_field`.

#### `our_moves[0..3]` (`in_dim = 87`)
- One-entry locked requests (`r.active.locked == true`, e.g. asleep/frozen/bound `Fight`, `Struggle`, `Bide`, `Wrap` turn 2, `Recharge`, hard locks):
  - Slot `0` gets `move_id = 166 (Fight/Recharge)` if `r.active.recharge || moves[0].id == None`, else `moves[0].id`.
  - `has_pp = (maxpp > 0)`; `pp_is_0` and `pp_is_1` are `0` whenever `!has_pp`.
  - Slots `1..3` are zeroed. On `forceSwitch`, all 4 slots are zeroed.
- Categoricals (`64`): `move_emb(move_id)`.
- Move slot scalars (`9`): `exists` (`move_id != 0`), `is_legal` (`legal_mask[i]`), `is_locked_slot` (`i == 0 && r.active.locked`), `revealed` (`1` if revealed in `PublicBookkeeping` or `Struggle`, `0` for synthetic `166`/unrevealed), `pp_is_0` (`has_pp && pp == 0`), `pp_is_1` (`has_pp && pp == 1`), `pp / maxpp` (`0` if `!has_pp`), `pp / 64`, `maxpp / 64`.
- Matchup features (`14`, zeroed if `move_id ∈ {0, 166}` or no live foe active):
  - Core `cs3` (`9`): `min_dmg / foe_hp`, `max_dmg / foe_hp`, `crit_max_dmg / foe_hp` (all capped at `2.0`), `ko_chance / 256`, `crit_ko_chance / 256`, `crit_chance / 256`, `hit_chance / 256`, `type_eff / 4`, `moves_first (-1/0/+1)`.
  - Recovery-loop & 2HKO (`5`): `min_dmg / foe_max_hp`, `max_dmg / foe_max_hp` (capped `2.0`), `breaks_50pct_min` (`min_dmg * 2 > foe_max_hp`), `two_hko_min` (`min_dmg * 2 >= foe_hp`), `two_hko_max` (`max_dmg * 2 >= foe_hp`) — with `SuperFang` special-cased to `two_hko_min = two_hko_max = (foe_hp <= 2)`.
- Output: `move_mlp(x) + role_our_move`.

#### `our_mons[0..5]` & `foe_mons[0..5]` (shared `mon_mlp`, `in_dim = 163`)
Private fields are zeroed on `foe_mons`; sides and active/bench slots are distinguished by role embeddings.
- Categoricals (`144`): `species_emb(species)` (`64`), `status_emb(status_15)` (`16`), `encode_moveset(...)` (`64`).
- Shared scalars (`9`): `exists`, `is_on_field` (`slot == 0 && is_alive`, per side), `publicly_seen`, `level / 100` (`0` if unseen foe), `public_hp_frac` (`bk_p.hp / bk_p.stats.hp` when seen, `1.0` if `exists && !seen`, `0` if fainted/empty), `max_hp / 512`, `is_alive`, `has_attacking_pp` (`0` if `!exists || !is_alive`; on `our_mons`, `1` iff ≥ 1 move with `pp > 0` is damaging [`bp > 0 || effect ∈ {OHKO, Bide}`]; on `foe_mons`, `1` iff unseen, `< 4` moves revealed [except Ditto with Transform], or ≥ 1 revealed damaging move has `pp > 0`), `mon_total_pp / 128` (`0` if `!is_alive`).
- Private own-side scalars (`10`, zeroed on `foe_mons`): `exact_hp_frac`, `stored_stats[4] / 512` (`atk, def, spe, spc`), and `switch_feat[5]` (computed for **all 6 `our_mons[0..5]`** whenever `is_alive && foe_alive`—using live `us.active` boosts/screens/volatiles on slot `0` and simulated switch-in on `1..5`; zero when fainted/`forceSwitch` or on `foe_mons`): `max_taken_dmg / our_hp`, `max_taken_ko / 256`, `max_dealt_dmg / foe_hp`, `max_dealt_ko / 256`, `speed_cmp (-1/0/+1)` (reflects boosts, paralysis, and the Gen 1 stat-mod glitch under max DVs/StatExp) with **`m.pp == 0` moves skipped** in `incoming()`.

#### Shared Active Overlay (`active_part`, `in_dim = 277`)
Computed for `our_mons[0]` and `foe_mons[0]`, gated **per side** by `is_on_field` (`slot == 0 && is_alive`, so on single `forceSwitch` our fainted slot `0` is zeroed while a surviving foe active stays on-field), and added before role embeddings:
- Categoricals (`224`): `species_emb(active.species)` (`64`), `type_emb(type1)` (`16`), `type_emb(type2)` (`16`), `move_emb(disable_move)` (`64`), `encode_moveset(bk.active.moves)` (`64`, from `PublicBookkeeping` for both sides).
- One-hot count-up durations (`24`): `binding` (`0..4`, 5), `confusion` (`0..5`, 6), `attacking` (`0..3`, 4), `disable` (`0..8`, 9); clamped at upper bound, one-hot bucket `0` = `1` when inactive.
- Scalars (`29`): `eff_stats[4] / 512`, `boosts[6] / 6`, `16` persistent volatile bits (`bide, thrashing, charging, binding, invulnerable, confusion, mist, focus_energy, substitute, recharging, rage, leech_seed, toxic, light_screen, reflect, transform`), `substitute_hp / 256`, `toxic_counter / 15`, `min(volatile_state, 32767) / 512`.
- Output added to slot `0`: `is_on_field * active_mlp(x)`.

*(Dropped from `rby4`/`pi4`: raw 256-byte status, `last_moves.index`, `transform_species`, `zero_linear` warm-start layers, GPU `request_features` matching, `side_extra`/`foe_threat`/`active_extra`, `RequestData` dead flags `update`/`size`/`trapped`.)*

---

## 4. Bidirectional Transformer Trunk

Custom Pre-LN SwiGLU encoder block (`nn.RMSNorm(d, eps=1e-6)`, bias-free attention and FFN projections; `cls_token` and `role_*` initialized with `std = 0.02`):
- Fused QKV: `Linear(d, 3 * d, bias=False)` → `F.scaled_dot_product_attention(..., attn_mask=None, is_causal=False, dropout_p=0.0)` → `Linear(d, d, bias=False)`.
- Fused SwiGLU: `Linear(d, 2 * ff, bias=False)` → `chunk(2)` → `F.silu(a) * b` → `Linear(ff, d, bias=False)`.
- Final `RMSNorm(d, eps=1e-6)` after the last block (explicit `eps` avoids PyTorch's `finfo(bf16).eps ≈ 7.8e-3` vs `fp32` mismatch).
- `torch.compile`-friendly fixed `[B, 18, d]` shape, plus a `value_only=True` fast path for search leaf evaluation (skips both Policy and Q heads; optionally runs only token `0` through the final block).

### Sizing & Pre-Train 4090 Benchmark Pair
Benchmark both candidates on the 4090 box (`b ∈ {1, 64, 2048, 8192}`, eager + `torch.compile`, with and without Q-head) before locking the training config; prioritize the primary config unless throughput/latency favors the deeper narrow config:

| Candidate | `d` | `L` | `H` (`d_head`) | `ff` (SwiGLU) | Trunk | Inputs (P2) | Heads | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Primary** | `512` | `6` | `8` (`64`) | `1024` | `15.74M` | `1.49M` | `1.58M` | **`18.80M`** |
| **Alternative** | `384` | `8` | `6` (`64`) | `1024` | `14.16M` | `0.93M` | `0.89M` | **`15.98M`** |

---

## 5. Output Heads & Loss Interfaces

Let `h = trunk(x)` (`[B, 18, d]`): `cls = h[:, 0]`, `field = h[:, 1]`, `our_moves = h[:, 2:6]`, `our_active = h[:, 6]`, `our_bench = h[:, 7:12]`, `foe_active = h[:, 12]`. Cast head outputs (`value_logits`, `logits`, `Q`) to `float32` before softmax/sigmoid/losses.

1. **Value head (`[B, 3]`):**
   - `value_logits = Linear(d, 3)(cls)` → `(loss, draw, win)`.
   - Trained via cross-entropy against TD(λ) `(loss, draw, win)` return distributions.
2. **Policy head (`[B, 9]` — `Q·K` with matchup query & split keys):**
   - `q = Linear(3 * d, d, bias=False)(cat([our_active, foe_active, field], dim=-1))` (`[B, d]`).
   - `K = cat([key_move(our_moves), key_switch(our_bench)], dim=1)` (`[B, 9, d]`, bias-free `Linear(d, d)` each).
   - `logits = (einsum("bd,bad->ba", q, K) / sqrt(d)).float().masked_fill(~legal_mask, float("-inf"))`.
   - **NaN-safe reductions:** After `logp = F.log_softmax(logits, dim=-1)`, immediately zero illegal slots with `safe_logp = torch.where(legal_mask, logp, 0.0)` and `p = torch.where(legal_mask, safe_logp.exp(), 0.0)` **before** computing `entropy`, `kl_data`, `kl_magnet`, or `q_exp` (avoids both forward and backward `0 * (-inf) = NaN`).
   - `attack_switch` magnet splits directly on slots `0..3` (moves) vs. `4..8` (switches).
   - **Search leaves:** skipped under `value_only=True`.
3. **Q-head (`[B, 9]` — Expected SARSA, single logit `(0, 1)`):**
   - Split 2-layer MLPs (`d_q = d // 2`):
     - `q_move`: `Linear(d, d_q) → SiLU → Linear(d_q, 1)` on `cls[:, None] + our_moves` (`[B, 4]`).
     - `q_switch`: `Linear(d, d_q) → SiLU → Linear(d_q, 1)` on `cls[:, None] + our_bench` (`[B, 5]`).
   - **Rollout:** evaluates all 9 slots to compute `q_exp[t] = Σ_a π(a | s_t) · sigmoid(Q(s_t, a))` and `q_pick[t] = sigmoid(Q(s_t, a_t))`.
   - **Learner (static-shape, `torch.compile`-safe):** gather the single taken action token `tok = actions[arange(B), a_t]` (`[B, d]`), evaluate both `q_move(cls + tok)` and `q_switch(cls + tok)`, and select via `torch.where(a_t < 4, qm, qs)` (avoids data-dependent boolean-index graph breaks; `< 0.1%` of trunk FLOPs).
   - **Loss:** `BCEWithLogitsLoss(Q(s_t, a_t), target[t])`, where `target[t] = q_exp[t + 1]` on non-terminal steps, `(reward + 1) / 2 ∈ {0, 0.5, 1}` at terminal steps, and `q_exp[t]` at truncated (`at_cap == "bootstrap"`) episode ends.
   - **Advantage scale:** `q_adv = 2 * (q_pick - q_exp)` (maps `q_pick - q_exp ∈ [-1, 1]` to `[-2, 2]` to match GAE on `V = P(win) - P(loss) ∈ [-1, 1]` and `adv_filt_thresh`).
   - **Search leaves:** skipped under `value_only=True`.
4. **Auxiliary heads:** None.

*(Run-level RL hyperparameters — `td_lambda`, `gae_lambda`, `sarsa_adv`, `minibatch`, `adv_filt_rate`, `lr`, magnet schedule — are not fixed by this spec and vary across runs `rby5a`, `rby5b`, etc. Because `rby5` is stateless, minibatches are i.i.d. shuffled kept decisions rather than packed trajectories.)*

---

## 6. C++ & Pipeline Changes

- **`cpp/include/showdown/bookkeeping.h`:** Remove the unused 32-update `raw_history` ring buffer (already refactored to purely public).
- **`cpp/include/showdown/client.h`:** Expose `req_slot -> pub_slot` mapping (`party_` + `pub_view_`) so live Showdown joins `RequestData` and `PublicBookkeeping` identically to `SelfPlay`.
- **`cpp/include/encode/tokens/features.h`:** Add `(Bookkeeping, RequestData, pub_slots, viewer)` path; fix `incoming()` to skip `m.pp == 0` moves (computing slot `0` with live active state as well as bench `1..5`); add the 5 recovery-loop / 2HKO scalars (with `SuperFang` 2HKO special case).
- **New `rby5` C++ encoder & fixed 9-slot action dispatch:** Pack compact `uint8` categoricals/PP/flags + aligned scalars + `legal_mask[9]` directly into the 18-token layout (no `tokens`, `offsets`, `buckets`, or `summarize_grouped`), and map fixed action slots (`0..3 = move(1..4)`, `4..8 = switch(2..6)`) across `Env`, `Client`, `Rollouts`, `magnet`, eval agents, and MMD search.
- **Single-POV `SelfPlay`, flat buffer & `AsyncActor`:** One shared public `Bookkeeping` per battle, flat single-POV `[D, ...]` decision arrays (no trajectory padding/packing for the learner), adapting `oak.rl.fast` speedups (`fused_adam`, `gae="gpu"`, `compile_train`, `pingpong`, CUDA graphs) from 2-player lockstep `Pi4Env` to single-POV + 1-logit Q.
- **`Sampler` (`cpp/include/determinize/sampler.h`), `SelfPlay::resume` & `Rollouts`:** Simplify `Sampler` to `(public_bk, our_private_side)` (updating pre-`0112524` `now.player` / `d.bk[p]` references), align `public_view` / first-appearance numbering + `durations.sleep` remapping so shared `public_bk` stays valid across rollout switches, and advance forced `n == 1` steps past leaf depth so leaf evaluation stays in-distribution.
- **Pre-train & early-checkpoint verification:**
  1. 4090 timing benchmark: `512×6` vs. `384×8` at `b ∈ {1, 64, 2048, 8192}`, and Expected SARSA train-step overhead check.
  2. Contrived probes ([eval-probes.md](eval-probes.md)) + white-box audit (Value Lens / Layer-Skip) at ~1–2M games.
  3. Arena C++/Metal export (`pkmn.ai`) deferred until post-training.
