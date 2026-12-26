# Unit 4 — MTP and n-gram drafting, Turbo

Parent: `docs/design/QFN-ON-HOST.md` §3 Unit 4, §2 (MTP/n-gram, Turbo).
Depends on Unit 1e (drafting needs the bound engine; Unit 2's pipe is not on
this unit's critical path). CPU only in this unit's hands; card gates are the
manager's. Parallel-safe with Units 2 and 3.

## Goal

Drafting as the host does it: `Model::drafter()` (DRAFT-3) for the MTP head
and the suffix/ngram drafter, host-verified through `DraftOut::q_window`
(`include/saguaro/model/model.hpp:355-360`). Turbo's `drop`/`skip` pass
through as per-request options. dflash2 is **not** ported — it is refused for
Qwen4 (`generate.cpp:2765-2770`).

## What moves / changes

- MTP (`engines/qfn/src/core/mtp.cpp`, 3,032 lines; reserve :3965-4025,
  batch-mtp :5351-6030) registered via `Model::drafter()`; the `mtp_kv` state
  part (`qfn_spec.hpp:152-165`, `blocks = 1`) is the drafter's K/V through
  the Store — re-check that figure against the CUDA session layout here
  (design §2, open fact) before any card run.
- n-gram / suffix drafting: `kernels/ngram.hpp` calls (:28494, :29455,
  :30193) and `src/spec/suffix_drafter.cpp` + `controller.cpp` (already
  extracted) become host drafters; `ple_hist` (NG_HIST = 9) is their state.
- dmtp (`dmtp.cpp`): gated, single-conversation only (`generate.cpp:3233`);
  refuse by name with `--batch`, logged. `--batch-mtp` stays behind its
  switch; piped MTP (`SAGUARO_PIPED_MTP`) likewise.
- Turbo: `turbo/registry.hpp` (already extracted) — `turbo_drop` /
  `turbo_skip` ride the per-request wire option (ARCH 8.1) into the step;
  lossy, opt-in, one load log line per enabled turbo feature.

## CPU proof

- Existing `suffix_drafter_test`, `controller_test`, `draft_*_test` stay
  green.
- New CPU tests: MTP registration refuses before bind; `Turbo` parse
  (`drop`/`skip`) round-trips through the wire option; dmtp refuses with
  `--batch` by name.
- `ctest -R 'qfn|draft|spec'` green; `check_non_linux` rc 0; HIP syntax
  check on changed files only; CUDA build of touched targets only.

## Card test owed (manager)

- **G1** with MTP on: greedy-identical to `LegacyDriver` with MTP on.
- **G3**: accepted-draft rate and decode tok/s with `--batch-mtp` off, then
  on; no decode loss vs today's engine at the same settings.
- Turbo: `turbo_drop` and `turbo_skip=ssd|ram` KL check vs no-turbo on the
  fixed set; the load log line names each enabled feature.
- dmtp: single-conversation greedy-identical; the `--batch` refusal logged.

## Files

Changed: `models/qfn/qfn_engine.cpp`, `engines/qfn/src/core/mtp.cpp` (wiring
only), `engines/qfn/src/spec/` (wiring only), `models/qfn/tests/qfn_draft_test.cpp`
(new). Commit per piece, named paths only.
