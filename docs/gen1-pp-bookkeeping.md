# Gen 1 PP Tracking & Bookkeeping Context

Supersedes [wrap-pp-underflow.md](file:///home/user/oak/docs/wrap-pp-underflow.md) (which mistakenly assumed partial-trapping PP is ambiguous and requires `[min_pp, max_pp]` bounds).

---

## 1. Foremost Question: Do We Need PP Ranges / Bounds?

**No.** In competitive Gen 1 (Showdown and cartridge), opponent PP is **exact** from the public battle log alone. We do **not** need `[min_pp, max_pp]` bounds or any ancillary PP-tracking fields in `Showdown::Bookkeeping` or the network inputs.

### Why `wrap-pp-underflow.md` was mistaken
While a partial-trapping bind (`Wrap`, `Bind`, `Clamp`, `Fire Spin`) **ending** is silent in Gen 1, a bind **continuing** is **not** silent:
- **Pokémon Showdown** (`data/mods/gen1/scripts.ts:203-204, 330-331`):
  - Fresh Wrap (`1` PP): `|move|...|Wrap|...` (no `[from]`)
  - Continuation (`0` PP): `|move|...|Wrap|...|[from] move: Wrap`
- **Gen 1 cartridges** (`pret/pokered` & `pret/pokeyellow` `engine/battle/core.asm`):
  - Fresh Wrap (`1` PP): `"<USER> used WRAP!"`
  - Continuation (`0` PP): `"<USER>'s attack continues!"` (`AttackContinuesText`)

Only `libpkmn`'s binary log previously omitted `Move.From` on continuation turns (even under `-Dshowdown=true`), which made silent bind-end + fresh Wrap look identical to a continuation.

### What *is* still hidden
After turns 2–4 of a bind, whether `Binding` is still active *before* the next turn starts is genuinely hidden. This matters once Wrap is at `0` PP (switching while `Binding` is still active triggers the `0 → 63` underflow). That state is **already** represented in `Showdown::Bookkeeping` by `v.binding()` + `d.binding()`.

---

## 2. How Showdown Server & Client Handle Gen 1 PP & Underflow

Verified directly against `smogon/pokemon-showdown` (`master`) and `smogon/pokemon-showdown-client` (`master`).

### Showdown server (`data/mods/gen1/scripts.ts:28-51`)
```ts
deductPP(move, amount) {
    const ppData = this.getMoveSlot(this.side.lastSelectedMoveSlot);
    if (!ppData) return 0;
    ppData.used = true;

    if (!amount) amount = 1;
    ppData.pp -= amount;

    if (ppData.pp < 0) {
        this.battle.hint(
            "In Gen 1, if a Pokémon is forced to use a move with 0 PP, the move will underflow to have 63 PP.",
            undefined, this.side,
        );
    }
    ppData.pp = this.battle.trunc(ppData.pp, 6);
    ...
}
```
- **6-bit unsigned wrap:** `0 - 1` truncates to **`63`** (`0x3F`).
- **No public protocol message:** The `|-hint|` is sent **privately to `this.side` only** (via `|split|`). Showdown never transmits the opponent's PP count over the wire. *(Note: this is a 3rd Gen 1 `|split|` case alongside HP% and Counter Desync Clause Mod, though it reveals nothing new to the owner.)*

### Showdown client (`play.pokemonshowdown.com/src/battle.ts:1568-1617`, `battle-tooltips.ts:1606-1638`)
- Tracks opponent PP purely from `|move|` lines:
  - If `kwArgs.from` starts with `"move:"` (`Wrap`, `Thrash`, `Rage`, `Metronome`, `Mirror Move`, etc.), `pp = 0`.
  - Otherwise (fresh move), `pp = 1`.
- **Does not wrap on underflow:** `battle-tooltips.ts:1629` simply prints `maxpp - ppUsed` (so after 33 fresh Wraps on a 32-PP Wrap, the client shows `-1/32`, not `63/32`).
- **Why `61` can show up in Gen 1 tooltips:** `battle-tooltips.ts:1617` caps `maxpp` at `61` for Gen 1–2 (`if (this.battle.gen < 3) maxpp = Math.min(61, maxpp)` — the Gen 1 cap for 40-PP moves with 3 PP Ups, `40 + 3×7 = 61`). The actual underflow value in both cartridge and Showdown is **`63`**.
- **Client PP ranges are Gen 3 only:** The client's `PPState = number | [number, number]` range logic (`battle.ts:1593-1642`) exists solely for Gen 3's hidden Pressure ability. In Gen 1, `ppUsed` is always an exact scalar.

### How the Wrap PP underflow glitch happens (`mechanics.zig`)
1. Opponent spends their last Wrap PP (`1 → 0`), setting `volatiles.Binding = true` (duration 2–5 turns).
2. Next turn, opponent is locked into Wrap despite having `0` PP. You switch.
3. Switches run before moves (`turnOrder`) and clear `foe.active.volatiles.Binding = false` (`switchIn`).
4. Wrap now executes fresh instead of continuing, calls `decrementPP` at `0` PP, and wraps `u6`: `0 -% 1 = 63` (even when switching into a Ghost-type, since `decrementPP` runs in `canMove` before hit/immunity checks).
5. **Safe counterplay:** Once Wrap is at `0` PP and `Binding` could still be active, stay in until the bind ends naturally, misses, or the opponent switches / uses another move.

---

## 3. Protocol Log Discrepancies (`libpkmn` vs. Showdown `master`)

### Fixed in `cpp/extern/engine`
Fixed on branch `fix/gen1-move-from` (`1afbb1c9`, PR message in [pr-gen1-move-from.md](file:///home/user/oak/docs/pr-gen1-move-from.md)) and **merged into `fix/gen1-calc-sizes`**:
1. **Emit `from = side.last_selected_move` on Gen 1 locked/semi-locked `|move|` continuations:** `Binding` (`Wrap`/`Bind`/`Clamp`/`FireSpin`), `Thrashing` (`Thrash`/`PetalDance`), `Rage`, and two-turn `Charging` moves (turn 2).
2. **Prefix `Move.From` with `"move: "` in `src/pkg/protocol.ts`:** Matches `smogon/pokemon-showdown@202b6b385c` (2026-11-10).
3. **Removed `[from]`-elision workaround in `src/test/integration.ts`:** Still asserts `[from]` equality while normalizing bare move names from older `@pkmn/sim`.

### Known intentional omissions in `engine` (do not affect PP)
Documented in `cpp/extern/engine/src/test/integration.ts`:
- `|-status|...|psn|[silent]` ordering relative to `|switch|` on double switch-in.
- `[of]` on status damage (`|-damage|` / `|-heal|`), omitted to avoid redundant state.

### Intractable / Edge-Case PP Tracking: MMMT (`Mimic`, `Metronome`, `Mirror Move`, `Transform`)

The four active-move-modifying / move-calling moves (**MMMT**) introduce genuinely intractable or Showdown-quirk PP-tracking ambiguities:

1. **`Mimic`:** If the opponent uses `Mimic` and copies a move they **already have** in another moveslot, both slots show the same move name in `|move|`. From the public log, it is impossible to know whether they clicked their original move slot or the `Mimic` slot (so you cannot tell which slot's PP decremented).
2. **`Transform`:** Copies the target's active moveset with 5 PP each. When combined with `Mimic` copying a duplicate move, or `Metronome`/`Mirror Move` (which on cartridge/Showdown increments the underlying *stored* move slot's PP via `incrementPP`, even wrapping `u6`), the opponent cannot disambiguate which active/stored slot was modified.
3. **`Metronome`:** Can call `Hyper Beam` (causing Showdown's auto-selection quirk that deducts PP from a `Hyper Beam` slot if present, else 0 PP), `Mimic`, or a binding move (where Showdown's broken `partialtrappinglock` does not lock the user to the called binding move).
4. **`Mirror Move`:** Same caller/auto-selection interactions as `Metronome` when copying `Hyper Beam`, `Mimic`, two-turn charging moves, or binding moves.

**Competitive frequency (`~/teams1500`, 1,500 RBY OU teams / 9,000 Pokémon):**

| Move | Teams | Pokémon |
|---|---:|---:|
| `Metronome` | 0 / 1,500 | 0 / 9,000 |
| `Mirror Move` | 0 / 1,500 | 0 / 9,000 |
| `Transform` | 0 / 1,500 | 0 / 9,000 |
| `Mimic` | 4 / 1,500 (0.27%) | 9 / 9,000 (0.10%) |
| *For comparison — binding moves:* | | |
| `Clamp` | 183 / 1,500 (12.2%) | 183 / 9,000 |
| `Wrap` | 57 / 1,500 (3.8%) | 144 / 9,000 |
| `Fire Spin` | 16 / 1,500 (1.1%) | 19 / 9,000 |
| `Bind` | 5 / 1,500 (0.33%) | 5 / 9,000 |

Because MMMT is essentially nonexistent in competitive RBY OU (and non-max PP Ups are not used), **precluding `Mimic,Metronome,MirrorMove,Transform` in bookkeeping tests** isolates real competitive mechanics where PP tracking is exact.

---

## 4. Implementation Status in `oak`

- **[x] `engine` (`fix/gen1-calc-sizes` `7c8aa9d5`) & `libpkmn` rebuild:** Merged `fix/gen1-move-from` into `fix/gen1-calc-sizes` and rebuilt all 4 `libpkmn-showdown.a` archives via `./dev/libpkmn`.
- **[x] [text-parser.h](file:///home/user/oak/cpp/include/showdown/text-parser.h#L404-L414):** Strips `"move: "` prefix from `[from]` before `moves_.contains(f)`.
- **[x] [format.h](file:///home/user/oak/cpp/include/showdown/format.h#L249-L250):** Emits `|[from] move: ` + `move_name(d[4])`.
- **[x] [bookkeeping.h](file:///home/user/oak/cpp/include/showdown/bookkeeping.h#L833-L995):**
  - Distinguishes `from_self` (`from_move == m`) vs. `from_caller` (`!from_self && (Metronome || MirrorMove)`), keeping `before_move(s)` on continuations and guarding `via[s]` / `bind_shown[s]`.
  - Treats binding moves without `from_self` as fresh binds (1 PP, resets `d.set_binding(1)`), and with `from_self` as continuations (0 PP, increments `d.binding()`, clears `v.binding()`/`d.binding()` on turn 5 when `d.binding() >= 4`).
  - Replaces `std::max(0, ms.pp - int(spend))` with 6-bit wrap `uint8_t((ms.pp - int(spend)) & 63)` so `0 → 63` PP underflow is tracked accurately.
  - Updates `last_moves[player].index` on a fresh move if `selected()` skipped it under `maybe_locked` and an opponent switch cleared `v.binding()`.
- **[x] Verification:**
  - `check-bookkeeping 100000 1 Mimic,Metronome,MirrorMove,Transform`: **0 PP mismatches** across **100,000 games / 11,263,106 updates** (109 PP underflows).
  - `check-bookkeeping 100000 1 Mimic,Metronome,MirrorMove,Transform --force-bind`: **0 PP mismatches** across **100,000 games / 20,190,451 updates / 226,065 PP underflows (`0 → 63`)**.
  - `check-bookkeeping` 4×250k `--random` (levels 1–100, 1–6 mons, 1–4 moves, MMMT precluded): **0 PP mismatches** and **0 `def`/`spe`/`spc` stat mismatches** across **1,000,000 games / 43,148,799 updates / 3,071 PP underflows**.
  - `check-client 200`: **0 failures** across 12,425 decisions.
- **[ ] Remaining:** Push `fix/gen1-calc-sizes` in `cpp/extern/engine`, rebuild any remaining `oak` / pybind targets when ready, and commit.
