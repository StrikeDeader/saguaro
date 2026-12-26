# MAC shortslot review 142 — verdict: fix first

Base `9445873157..saguaro/q1-mac-shortslot` (one commit, 1071ad8ec, 9 files). Reading only: no build, no card run.

## Faults

1. **Queued takeover can cut an unsaved conversation (data loss).** `engines/qfn/src/program/generate.cpp:20947` calls
   `persist_slot(...)` and discards its return, and passes no `ram` flag. With no `--session-dir` (the default shape:
   `prompt_cache` on, conversation cache sized from free RAM) `persist_slot` returns `true` immediately at
   `generate.cpp:19282` without parking anything, yet the outer guard at `:20935` expects a save. The unconditional
   `window_kv_take` at `:21090` then cuts the slot at its first step (`engines/qfn/metal/src/engine/window.cpp:3842-3851`).
   Concrete case: a 100K chat idle in a batch slot, a 446-token chat admitted queued, no session dir, no usable
   checkpoint — the old chat is gone, not parked. A failed save (busy/sync, `generate.cpp:19332-19335`) proceeds the
   same way. The fast lane does this right: `engines/qfn/include/saguaro_qfn/serve/read_beat.hpp:237-238` checks the
   return and passes `ram=true, light=true`. Fix: pass `ram=true` and abort the admission on `false`, as the lane does.

2. **Shared opening misclassified as the same conversation, then cut unsaved.** `generate.cpp:20939-20947` sets
   `from_this` when any checkpoint prefix matches and `at >= held - at` (`slot_leaves_conversation`, `slot_persist.hpp:33`),
   skipping the save. Concrete case: slot holds 200K, checkpoint at 150K, new prompt diverges at 150K with `n=151K`,
   arena short: `kv_take_cap` (`runtime/mem/platform/mac_facts.hpp:249`) notes 196608, first step from 150K clamps
   `used` to 150K (`window.cpp:3847`) and discards the old tail 150K-200K. Only the checkpoint survives (re-readable,
   not saved as the author's note claims). Tighten `from_this` to a real continuation, or persist on divergence.

## Checked and sound

- Continuing its own long conversation: both admissions pass full `n+1`; `kv_trim_cap`
  (`engines/qfn/metal/src/engine/kv_grow.hpp:78`) takes `max(noted, cells)` and `kv_fit` keeps cells below `from`, so a
  resume-from-checkpoint or full-ids continuation is never cut below the step it writes. Image prompts never take the
  fast lane (`read_beat.hpp:182`); queued image slots go through `persist_slot` with their keys, and `cells` (not token
  count) bounds the trim.
- Request ending between admission and first step: `kv_take` only notes (`window.cpp:3895-3901`); no resize until a
  `trim=true` `kv_fit`. But the note is not cleared on abort — queued `yarn_fit` failure at `generate.cpp:21119-21121`
  and lane MTP failure at `read_beat.hpp:259-262` return with `shrink_to`/`taken` still set, to be consumed by the
  next step on that slot. Clear it on those exits (nit, recoverable via checkpoints).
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
