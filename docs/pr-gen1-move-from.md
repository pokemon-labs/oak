# gen1: log `[from]` on locked/semi-locked continuations and prefix with `"move: "`

### Summary
- Emit `from = side.last_selected_move` on Gen 1 `|move|` continuation turns for binding (`Wrap`/`Bind`/`Clamp`/`FireSpin`), thrashing (`Thrash`/`PetalDance`), `Rage`, and two-turn charging moves (turn 2).
- Decode `Move.From` as `move: <Move>` in `src/pkg/protocol.ts` to match `smogon/pokemon-showdown@202b6b385c`.
- Remove the `[from]`-elision workaround for `|move|` in `src/test/integration.ts` (normalizing bare move names from pre-`202b6b385c` `@pkmn/sim` to `move: <name>` while still asserting `[from]` equality).
- Update Gen 1 continuation-turn expectations in `src/lib/gen1/test.zig` and `src/pkg/protocol.test.ts`.

### Why
Both Pokémon Showdown (`data/mods/gen1/scripts.ts`: `if (lockedMove) sourceEffect = move;`) and Gen 1 cartridges (`pokered`/`pokeyellow`: `AttackContinuesText` vs. normal move text) distinguish continuation turns from fresh move uses. Without `Move.From` on binding continuations, a partial-trapping move's silent end followed by a fresh use was indistinguishable from a continuation in the engine's log, making opponent PP tracking appear ambiguous when it is actually exact.

No changes to `Battle` layout or `MAX_LOGS` (180 already accounted for 6-byte `|move|` on turn-2 charging moves).
