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

## Split (required: the load half is ~7,266 lines, not one unit)

`main()`'s load half (`engines/qfn/src/program/generate.cpp:1868-~9134`, the P8
serve banner at :9134 is the boundary — the serve loop does not move) becomes
`QfnEngine::load()` in new `models/qfn/qfn_engine.{hpp,cpp}`, in five sequential
sub-units, each ≤ ~2,000 lines by span, each building and passing its CPU proof
alone, today's path still the default:

| Sub-unit | Span | Moved |
|---|---|---|
| 1a (moved) | `:1869-3721` (1,853) | `load_args()`: arguments, settings, environment |
| 1b (moved) | `:3722-5178` (1,457) | `load_weights()`: geometry, `WeightTable::load`, PLE, the stages' dense weights, the split search |
| 1c (moved) | `:5179-6477` (1,299) | `load_sessions()`: the session carve, the batch slots, the drafters, the native head |
| 1d (moved) | `:6478-7911` (1,434) | `load_tiers()`: the expert sources, the CPU pool, the expert cache's sizing |
| 1e-1 (moved) | `:7912-9132` (1,221) | `load_graphs()`: the expert fill, the hit path, the graph capture, the token path |
| 1e-2 (written, not run on a card) | no span | behaviour, behind the switch: the spec's weights sized from the GGUF header, the load's helpers in `load_helpers.cpp`, `bind()`, `prefill()` in short windows, `decode()` |

1e is split because moving and changing code do not share a commit: 1e-1 is extraction, 1e-2 is the behaviour below.

`main()` keeps argv/settings parsing and calls `QfnEngine::load()`; fill points
stay where they are (the M1/M2 read-once-static lesson: moving a fill point
changes when a knob is read). 1a-1d are extraction only: `bind()`/`decode()`
keep refusing. Only 1e sizes the spec's weights
(`models/qfn/qfn_spec.hpp:262-281` are 0 bytes today) from the loaded table,
records the plan/exec facts `qfn_model.cpp:32-33` already keeps, and fills in
`bind()`/`decode()` (next section). No sub-unit may grow past ~2,000 moved
lines; split further before starting, and name the new split here.

## What changes (behaviour — 1e only, behind a switch, OFF until measured)

- `QfnModel::bind()`/`decode()` fill in behind their refusals' names
  (`qfn_model.cpp:40-71`); `prefill()` stays refused until Unit 2.
- `CudaStep`'s seat methods this unit needs (`window_run`,
  `window_copy_logits`) stop returning the seat report; every `Status` is
  checked at the call site (Glimmer's pattern, `glm_model.cpp:2842-2850`).
- One new switch, e.g. `SAGUARO_QFN_HOST=1`, selects the host path; OFF keeps
  `saguaro-qfn --serve` + `LegacyDriver` as the default. One log line at load
  says it is on.

### As built (1e-2)

- Build: `-DSAGUARO_QFN=ON -DSAGUARO_QFN_HOST=ON` links the engine into `saguaro-model` (off by default: every
  `saguaro-model` build would compile the QFN engine). Run: `SAGUARO_QFN_HOST=1` and
  `SAGUARO_QFN_HOST_CONFIG=<the model's config>`: its args name the pack folder and the expert profile, which the
  host's `--pack <gguf>` does not. The config's `env` must be set for the process, as the server does for `saguaro-qfn`.
- `models/qfn/qfn_host.hpp` is the interface between `QfnModel` (CPU code, tested with a fake engine) and the engine
  (`qfn_host_engine.cpp`: `QfnEngine::load()`, `CudaStep`, a `Verifier` of 4 rows).
- `prefill()` does not refuse, unlike the text above: the host reads every prompt through it. It reads through the
  decode windows, 4 tokens each. That is right for short prompts only; the prompt pipe is still Unit 2.
- One conversation, held in the engine's own `SessionState`. It goes on from its own end or a new one starts at 0; any
  other position is refused by name. So a second turn that needs a checkpoint, a parked or a restored conversation is
  refused.

What is missing before the switch can be more than a test:

1. The engine's K/V and recurrent state are not the host's state parts. The host allocates its parts beside them
   (kept free through `--vram-reserve-mib`) and would save parts nobody wrote. G4 cannot pass: `SessionState` has to
   be bound to `PartView`s first.
2. `BindInput`'s plan is not used: the engine sizes its own memory. The host's plan and
   the engine's load can disagree.
3. A failed load inside `QfnEngine::load()` still prints its reason itself; `Status` carries the code and, where the load
   kept it, the text. A bad argument ends the process (`exit(2)`, as in `saguaro-qfn`).
4. `ModelConfig` does not say which config the host was started with, hence `SAGUARO_QFN_HOST_CONFIG`. With a field
   for the host's `--settings-file` that switch can go.
5. The adaptive expert tier and `--turbo` stand still: the first fill from the expert profile stays.

## Explicitly not this unit

No prefill pipe (Unit 2 — the card test uses short prompts through the shape
today's serve path gives; say so in the report, do not claim a pipe). No draft
(MTP Unit 4), no RAM/SSD tier (Unit 3), no split/batch (Unit 5), no pictures
(Unit 6), no Metal (Unit 7). No `SessionState` ↔ `PartView` binding beyond what
greedy decode + save/restore need — and that binding is gated by G4 below
(design §5 risk 1).

## CPU proof (this unit's hands)

- Each sub-unit: `ctest -R 'qfn_(spec|store)_test'` green (existing) and
  `check_non_linux` rc 0; 1a-1d add no behaviour test (extraction only).
- 1e: new CPU test — `bind()` refuses by name on a pack whose geometry will
  not read; sizes weights from a fixture GGUF header; `decode()` before
  `bind()` refuses "not bound".
- `check_non_linux` rc 0 (stub proxy only — the Linux-checkable evidence).
- HIP syntax check on changed `.cu`/`.cpp` files only; CUDA build of touched
  targets only, rc 0.

## Card test owed (manager — after 1e only; 1a-1d owe none)

`bench/qfn_host_u1_check.py` runs the test owed for the move and, with `--host`, G1 on the short prompt.

- **G1** greedy-identical vs `LegacyDriver` (`serve/qfn_engine.py` driving
  `saguaro-qfn --serve`) on **short prompts only**. One card, all weights
  in VRAM. This unit has no prefill pipe (`prefill()` stays refused until
  Unit 2), so 32K/120K are not Unit 1 gates — they are Unit 2's G1.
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
