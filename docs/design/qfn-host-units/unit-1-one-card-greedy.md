# Unit 1 — One card, greedy, no draft (first goal)

Parent: `docs/design/QFN-ON-HOST.md` §3 Unit 1, §4. Base: `saguaro/q1-merge-142b`.
Role: coder. CPU only in this unit's hands — build GPU code, run CPU-only tests;
the card gates are the manager's (below). No GPU test binary, no engine run, no
`nvidia-smi` load. HIP: compile only the files this unit changes, `-fsyntax-only`
via `tools/hip_syntax_check.py`'s `compile_commands.json` entry (configure once
with the brief's toolchain command; do not run its full sweep). CUDA: build only
the touched targets with `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`,
at most 6 jobs.

## Goal

Qwen4-35B-A3B on ONE card, everything in VRAM, greedy answers identical to
today's engine. `QfnModel::bind()` stops refusing; `decode()` serves greedy
decode through `CudaStep`. `serve/qfn_engine.py`'s `LegacyDriver` path is
untouched and still the default.

## What moves (extraction — verbatim where possible)

`main()`'s load half (`engines/qfn/src/program/generate.cpp:1868-~9134`, the P8
serve banner at :9134 is the boundary — the serve loop does not move) becomes
`QfnEngine::load()` in new `models/qfn/qfn_engine.{hpp,cpp}`:

1. geometry → `WeightTable::load` (weights, PLE :4442, head before cache :6408)
2. session carve + stage sessions (:5179) → `CudaStep::window_init`
3. graph capture (:8549) and the `Verifier` bind (`step_cuda.hpp`'s `Bind`)

`main()` keeps argv/settings parsing and calls `QfnEngine::load()`; fill points
stay where they are (the M1/M2 read-once-static lesson: moving a fill point
changes when a knob is read). `QfnModel::bind()` then sizes the spec's weights
(`models/qfn/qfn_spec.hpp:262-281` are 0 bytes today) from the loaded table and
records the plan/exec facts it already keeps (`qfn_model.cpp:32-33`).

## What changes (behaviour — behind a switch, OFF until measured)

- `QfnModel::bind()`/`decode()` fill in behind their refusals' names
  (`qfn_model.cpp:40-71`); `prefill()` stays refused until Unit 2.
- `CudaStep`'s seat methods this unit needs (`window_run`,
  `window_copy_logits`) stop returning the seat report; every `Status` is
  checked at the call site (Glimmer's pattern, `glm_model.cpp:2842-2850`).
- One new switch, e.g. `SAGUARO_QFN_HOST=1`, selects the host path; OFF keeps
  `saguaro-qfn --serve` + `LegacyDriver` as the default. One log line at load
  says it is on.

## Explicitly not this unit

No prefill pipe (Unit 2 — the card test uses short prompts through the shape
today's serve path gives; say so in the report, do not claim a pipe). No draft
(MTP Unit 4), no RAM/SSD tier (Unit 3), no split/batch (Unit 5), no pictures
(Unit 6), no Metal (Unit 7). No `SessionState` ↔ `PartView` binding beyond what
greedy decode + save/restore need — and that binding is gated by G4 below
(design §5 risk 1).

## CPU proof (this unit's hands)

- `ctest -R 'qfn_(spec|store)_test'` green (existing).
- New CPU test: `bind()` refuses by name on a pack whose geometry will not
  read; sizes weights from a fixture GGUF header; `decode()` before `bind()`
  refuses "not bound".
- `check_non_linux` rc 0 (stub proxy only — the Linux-checkable evidence).
- HIP syntax check on changed `.cu`/`.cpp` files only; CUDA build of touched
  targets only, rc 0.

## Card test owed (manager)

- **G1** greedy-identical vs `LegacyDriver` (`serve/qfn_engine.py` driving
  `saguaro-qfn --serve`) on the fixed set: short, 32K, 120K. One card, all
  weights in VRAM.
- **G4** save → restart → restore: the reply continues from the restored
  state. Hard gate — G1 alone does not flip the switch.
- **G3** decode tok/s for one chat within today's band on 1x P40 (sm_61) and
  1x RX 9070 XT (gfx1201, HIP).
- Report: hit rate, VRAM booked vs the plan, and the load line with the new
  switch's log line visible.

## Files

New: `models/qfn/qfn_engine.{hpp,cpp}`, `models/qfn/tests/qfn_engine_test.cpp`.
Changed: `models/qfn/qfn_model.{hpp,cpp}`, `engines/qfn/src/program/generate.cpp`
(load seat only), `engines/qfn/src/core/step_cuda.cpp` (seat methods only),
`models/qfn/CMakeLists.txt`. Commit per piece; `git add` named paths only.
