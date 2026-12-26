# MAC shortslot review 142 — verdict: fix first

Base `9445873157..saguaro/q1-mac-shortslot` (one commit, 1071ad8ec, 9 files). Reading only: no build, no card run.

## Faults

1. **Queued takeover can cut an unsaved conversation (data loss).** `engines/qfn/src/program/generate.cpp:20947` calls
   `persist_slot(...)` and discards its return. It does pass `ram=true` (the 6th argument of the `persist_slot`
   signature at `:19278`), and the outer guard at `:20941` is `sdir || conversations.enabled()`, so the early
   `return true` at `:19288` cannot be reached vacuously there: with `ram=true` and either store enabled, the save
   is attempted. The defect is narrower: a busy/failed save (`generate.cpp:19332-19335`, `19352-19355`) still falls
   through to the unconditional `window_kv_take` at `:21090`, whose first step clamps `used` at
   `engines/qfn/metal/src/engine/window.cpp:3847`. Concrete case: a 100K chat idle in a batch slot, a 446-token chat
   admitted queued, the save refused because the drafter is busy — the admission proceeds and the old chat is cut,
   not parked. The fast lane does this right: `engines/qfn/include/saguaro_qfn/serve/read_beat.hpp:237-238` checks
   the return and passes `ram=true, light=true`. Fix: abort the admission on `false` (unguard first), as the lane does.

2. **Shared opening misclassified as the same conversation, then cut unsaved.** `generate.cpp:20939-20949` sets
   `from_this` when any checkpoint prefix matches and `at >= held - at` (`slot_leaves_conversation`, `slot_persist.hpp:33`),
   skipping the save. Concrete case: slot holds 200K, checkpoint at 150K, new prompt diverges at 150K with `n=151K`:
   `kv_take_cap(262144, 151001, ...)` returns 196608 (`runtime/mem/platform/mac_facts.hpp:249-256`) and
   `kv_trim_cap` keeps 196608 (`window.cpp:3842`, `engines/qfn/metal/src/engine/kv_grow.hpp:78`) — the resize does
   not discard 150K-200K. The loss is via `used = min(used, from)` at `window.cpp:3847` plus the new prompt
   overwriting from its 150K resume: the unsaved tail beyond the checkpoint is gone, the checkpoint alone survives
   (re-readable, not saved as the author's note claims). Tighten `from_this` to a real continuation, or persist on
   divergence.

## Checked and sound

- Continuing its own long conversation: both admissions pass full `n+1`; `kv_trim_cap`
  (`engines/qfn/metal/src/engine/kv_grow.hpp:78`) takes `max(noted, cells)` and `kv_fit` keeps cells below `from`, so a
  resume-from-checkpoint or full-ids continuation is never cut below the step it writes. Image prompts never take the
  fast lane (`read_beat.hpp:180`); queued image slots go through `persist_slot` with their keys, and `cells` (not token
  count) bounds the trim.
- Request ending between admission and first step: `kv_take` only notes (`window.cpp:3895-3901`); no resize until a
  `trim=true` `kv_fit`. An abort leaves the note set, but the slot is idle and the next admission calls
  `window_kv_take` (`generate.cpp:21090` / `read_beat.hpp:249`), overwriting `shrink_to`/`taken` before any step on
  that slot — no path to a step consuming a stale note was found.
- CUDA/HIP: nothing changes. The new `generate.cpp:21090` and `read_beat.hpp:249` calls hit the empty
  `CudaStep::window_kv_take` (`engines/qfn/src/core/step_cuda.cpp:194`); the removed `slot_admit_fit` block was
  `#if SAGUARO_GPU_METAL`; `window_kv_taken`/`kv_gave` live under the Metal guard (`generate.cpp:23271`, `:23393`).
  `kv_take_cap`/`kv_trim_cap` are Metal-only callers. Elastic-idle trimming on CUDA/HIP is untouched.
- Arena regrow on a taken trim depends on the unified drain (`unified_drain.hpp:319` `kv_gave` only clears
  `size_set_`, and `tick()` needs `armed_`). With `SAGUARO_METAL_UNIFIED_DRAIN=0` a taken trim never regrows, unlike
  the old immediate `arena_regrow` (performance only, nit).

## Tests

New tests gate on new symbols, so all fail to build without the change — but none exercises the cut itself:
`kv_grow_test` (5 `kv_trim_cap` cases, new function), `mac_facts_test` (6-arg `kv_take_cap`, new `arena_short`),
`unified_drain_test` (`kv_gave`, `how==2`; `how==1` is the pre-existing path). No test covers `kv_fit`'s `used` clamp,
the note-then-abort path, the `ram` flag, or the CUDA no-op. Metal/engine behaviour was not run here (no build per plan).
