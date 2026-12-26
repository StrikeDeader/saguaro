# Unit 2 — Prefill pipe

Parent: `docs/design/QFN-ON-HOST.md` §3 Unit 2, §2 (prefill pipe, shared
openings). Depends on Unit 1e. CPU only in this unit's hands; card gates are
the manager's. Parallel-safe with Units 3 and 4 (disjoint files/seats).

## Goal

`QfnModel::prefill()` serves prompt reads through the existing prefill
machinery, beside decode, keeping a read's lent room, pausing at layer
boundaries — the caps `qfn_spec.hpp:252-254` already declare. `serve/qfn_engine.py`
stays the default.

## What moves / changes

- `prefill()` over `engines/qfn/src/prefill/prefill.cpp` (7,179 lines) via
  `CudaStep::prompt_run` / `window_ensure` (currently seat methods — close
  them, checking every `Status`).
- `read_begin` / `read_finish` / `read_landed` (Glimmer's shape,
  `glm_model.cpp:2814-2840`) for read-beside-decode: the host loop calls
  `read_begin`, decodes beside it (`decode_share`, `host_main.cpp:1005`), then
  `read_finish`. Keep-read and layer-pause semantics come from
  `sched/read_run.{hpp,cpp}` — reuse, do not reimplement.
- Shared openings: a request starting from a checkpoint takes its `SeqView`
  position from the Store's parts (the :25303 start-from-checkpoint path in
  `generate.cpp` becomes a `SeqView` position, not a session seek).
- Fast lane (`generate.cpp:5735-5834`) stays behind its existing switch; the
  pipe must not change its behaviour.

## CPU proof

- New CPU test: chunk-boundary handling (a chunk ending mid-layer-boundary
  pauses and resumes at the same position); `prefill()` before `bind()`
  refuses; a kept read survives a decode step between `read_begin` and
  `read_finish` on the fake/step seam.
- `ctest -R 'qfn|host_loop'` green; `check_non_linux` rc 0; HIP syntax check
  on changed files only; CUDA build of touched targets only.

## Card test owed (manager)

- **G1** with long prompts (32K, 120K) through the host path, greedy-identical
  to `LegacyDriver`.
- Read-beside: a prompt read beside decode does not drop decode tok/s below
  today's band (RULES.md's main measure: one chat, then two chats, then
  prompt reads).
- Keep-read: a cancelled read resumes from its kept room without re-reading
  the prefix.

## Files

Changed: `models/qfn/qfn_engine.cpp`, `models/qfn/qfn_model.cpp`,
`engines/qfn/src/core/step_cuda.cpp`, `engines/qfn/src/prefill/prefill.cpp`
(wiring only), `models/qfn/tests/qfn_prefill_test.cpp` (new). Commit per
piece, named paths only.
