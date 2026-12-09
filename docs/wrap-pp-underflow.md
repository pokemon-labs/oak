# Gen 1 Wrap PP Underflow & Bookkeeping Context

Context notes on the Gen 1 partial-trapping (Wrap / Bind / Clamp / Fire Spin) PP underflow glitch, why it matters in real games, and what `Showdown::Bookkeeping` needs to track before exposing better information to the net.

---

## 1. Why This Matters

Strong Gen 1 teams with a Wrap user (e.g. Dragonite, Victreebel, Cloyster, Tentacruel) are genuinely competitive, and when facing one you often **have** to PP-stall Wrap — as long as they have Wrap PP, you don't get to move.

In practice:
- Normal anti-Wrap play involves switching repeatedly to burn their PP (switching breaks `Binding`, forcing a fresh Wrap and 1 PP deduction). You usually only stay in across multiple turns of Wrap when fishing for a miss (e.g. with a Thunder Wave user) or when you have no safe switch.
- Because Wrap stalling down to 0 PP actually comes up in real games, accidentally triggering the PP underflow glitch (handing the opponent **63 PP** on Wrap) is a game-losing blunder that both humans and the bot need to understand and avoid.

---

## 2. How the PP Underflow Glitch Works (`mechanics.zig`)

All references below are in `cpp/extern/engine/src/lib/gen1/mechanics.zig`.

1. **Opponent spends their last Wrap PP (`1 → 0`)**:
   - `canMove` (lines 774–796) calls `decrementPP` (lines 812–830), dropping Wrap from `1` to `0` PP.
   - `Effects.binding` (lines 2467–2482) sets `volatiles.Binding = true` and rolls a 2–5 turn duration (`attacks = roll - 1`).
   - Wrap is now at **0 PP** while `Binding` is still active.

2. **Next turn: opponent continues Wrap at 0 PP, and you switch**:
   - Because `volatiles.Binding` is `true`, move selection allows continuing Wrap without requiring `pp > 0`:
     - Showdown (`choices`, lines 3209–3225): locks them into Wrap regardless of PP (the `m.pp == 0` check on line 3218 only applies to Bide).
     - Cartridge (`choices`, lines 3196–3202): auto-continues before the move menu opens.
   - `selectMove` (lines 153–175) keeps `last_selected_move = .Wrap` (`saveMove`, lines 214–216 explicitly allows 0 PP here).

3. **Your switch executes first and clears `Binding`**:
   - `turnOrder` (line 270) runs switches before moves.
   - `switchIn` (line 252) runs:
     ```zig
     foe.active.volatiles.Binding = false;
     ```

4. **Wrap restarts fresh instead of continuing, underflowing `0 → 63`**:
   - Normally, continuation turns of Wrap hit `if (volatiles.Binding)` in `beforeMove` (lines 732–745) and return `.done`, **skipping `canMove` and `decrementPP`** (turns 2–5 of a bind cost 0 PP).
   - Because your switch cleared `Binding`, `beforeMove` returns `.ok` and falls through to `canMove` (line 775), which executes a **new** Wrap against your incoming Pokémon and calls `decrementPP` (lines 823, 828):
     ```zig
     move_slot.pp = @as(u6, @intCast(move_slot.pp)) -% 1;
     ```
   - Gen 1 stores PP in the lower 6 bits (`u6`, range `0..63`; the upper 2 bits store PP Ups). Wrapping subtraction on `0` underflows to **63 PP** (on both `active` and `stored`).
   - Switching to a Ghost-type does **not** prevent this: `decrementPP` runs in `canMove` before hit/immunity checks in `doMove`.

### How to finish a Wrap PP-stall safely
Once the opponent's Wrap *could* be at 0 PP and they currently have you bound (`Binding == true`), **stay in** until the bind ends naturally (`attacks == 0` clears `Binding` at lines 74–75), or until they miss / switch / use a different move. Once `Binding` is off, they can no longer auto-select 0-PP Wrap.

---

## 3. Why Tracking Opponent Wrap PP Is Nontrivial

In Gen 1, **Wrap ending is silent** — there is no end-of-bind log message.

If you stay in across multiple turns of Wrap:
- Turn 1: Wrap hits (1 PP spent; bind duration is 2–5 turns).
- Turn 2: Wrap continues (0 PP spent; min duration is 2 turns, so it *cannot* have ended after turn 1).
- Turn 3: If you stayed in and see Wrap again, **you don't necessarily know** whether this is turn 3 of the first Wrap (0 PP spent) or turn 1 of a brand-new Wrap after a 2-turn bind ended silently (1 PP spent).

Because of this ambiguity, the opponent's true Wrap PP is not always a single known number — **it is an interval `[min_pp, max_pp]`** (until an underflow possibly complicates it).

### Observable signals that narrow the bounds
Even without a bind-end message, several log events give exact information:
- **You switch**: clears `Binding`, so the Wrap hitting your incoming mon is guaranteed to be a new Wrap (both `min_pp` and `max_pp` decrement by 1).
- **Wrap misses**: always a new Wrap (continuations can't miss), costs 1 PP, and ends `Binding`.
- **Opponent uses another move or switches**: `Binding` had already ended before that turn.
- **Turn 6+ in a row while staying in**: a single bind lasts at most 5 turns, so at least one new Wrap *must* have started by turn 6 (tightens `max_pp`).
- **Damage change or critical hit on a supposed continuation turn**: continuation turns reuse `last_damage` verbatim and never roll a new hit/crit. On our side (where HP is exact, not rounded percentages), a different damage amount or a crit proves a fresh Wrap started on that turn (costs 1 PP and resets the bind duration counter to 1).
- **Stay-in duration**: if you stay in for only the minimum 2 turns (turn 1 + turn 2), turn 2 is guaranteed not to spend PP.

### The underflow twist
Naively wrapping `0 - 1 → 63` in bookkeeping is **not** enough on its own:
- If `bookkeeping.h` only tracks a point estimate (currently an upper bound, since it never deducts on silent restarts), then when `min_pp == 0` but `max_pp > 0`, switching out *might* have underflowed their PP to 63 while the point estimate still thinks they have `> 0` PP.
- Conversely, if you over-deducted by 1 earlier, wrapping `0 → 63` would hallucinate 63 PP when they actually had 1 → 0.
- With `[min_pp, max_pp]` bounds:
  - As long as `min_pp > 0`, switching into Wrap is guaranteed safe (no underflow possible).
  - Once `min_pp == 0` while `Binding` could be active, switching risks triggering the `0 → 63` underflow (and if you do switch while `min_pp == 0`, the opponent's possible PP set splits: either it decremented normally if true PP was `> 0`, or it underflowed to `63` if true PP was `0`).

---

## 4. Current Gaps in `Showdown::Bookkeeping`

In `cpp/include/showdown/bookkeeping.h`:
1. **Clamps PP at 0 instead of handling underflow** (lines 896, 915, 920):
   ```cpp
   ms.pp = uint8_t(std::max(0, ms.pp - int(spend)));
   ```
   Even when a switch-into-0-PP-Wrap is unambiguously observed (e.g. all 32 Wraps were forced by switches/misses), `bookkeeping.h` clamps `0 - 1` to `0` instead of `63`.
2. **Never detects silent restarts while staying in** (lines 853–868, 972–974):
   - `v.binding()` stays `true` on every consecutive `Wrap` log line until a miss, switch, or different move.
   - `d.binding()` saturates at `std::min(4, d.binding() + 1)` and never triggers a new-bind deduction at turn 6.
   - Damage changes and crits on continuation turns are not used to detect a new Wrap.

---

## 5. Planned Order of Work

1. **Bookkeeping first**: Improve `Showdown::Bookkeeping` to track binding PP accurately (min/max PP bounds before overflow, using damage/crit/max-duration signals to tighten bounds, and properly handling the `0 → 63` underflow case rather than clamping to 0).
2. **Net encoding later** (handled separately): Once bookkeeping holds the right information, decide how to expose it to the model in `state-tokens.h` / `net.py`.
