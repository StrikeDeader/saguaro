# FIX-REPORT: int-1312d - closing the REVIEW-RESULT.md FIX-FIRST (the plan's missing tail)

The review (REVIEW-RESULT.md, committed `99cc0dfe8`, verdict FIX-FIRST) carried three missing plan-required items
and no code finding - the merge and the code are sound; what was missing was the plan's tail. This report maps each
finding to what I changed or why not; each fix is its own commit.

Run discipline: CPU only - no GPU, no CUDA/HIP test binary, no engine, no nvidia-smi (the cards serve other work);
the GPU tests are listed for the manager below. Worktree only, relative paths only; no `cd`, no `git stash`, no
`pkill -f`/`pgrep -f`; no sub-agents; no questions asked; temp files and logs under `scratch/`; named-path commits,
never `git add -A`; no Co-Authored-By / Claude-Session / Assisted-by lines.

## The three FIX-FIRST findings

### M1 - CHANGELOG line + section missing -> FIXED, commit `7e4be41de`

The plan asks for a CHANGELOG line under a `### Saguaro 1.3.12 (unreleased)` section, created if missing. The section
did not exist (the newest was `### Saguaro 1.3.11 (2026-12-18)`, CHANGELOG.md:22) and no commit in the merge range
touched CHANGELOG.md. Added the section above 1.3.11 in the house bullet style, carrying the plan's line: on Macs,
sampling settings (temperature, top-p/top-k/min-p, seeds, repetition/presence/frequency penalties) now take effect;
before, Metal answered greedy only. No VERSION bump, no tag (VERSION stays 1.3.11).

### M2 - REPORT-int-1312d.md missing -> provided as this file, per the manager's fix instructions

The plan and the review name this line's closing report `REPORT-int-1312d.md`; the review found it absent from the
tree and from git. The manager's fix instructions for this run asked for the closing report as `./FIX-REPORT.md`
("finding -> what you changed or why not"), committed by that name - and `FIX-REPORT.md` is a recognised house file
(the shared `info/exclude` names it at line 43, and `tools/test_repo_tidy.py`'s task-file pattern lists the
`FIX-REPORT` prefix). Provided here per those instructions: **this file is the report**; `REPORT-int-1312d.md` is not
created as a separate file (it is likewise in the shared exclude, at line 1933). If the plan's filename is wanted at
the rc-final commit, this file is the report and can be committed under the name `REPORT-int-1312d.md`. As with the
prior lines, the file is committed force-added by named path past the shared exclude, and its untracking at the rc-final
commit is the manager's policy call (the three-line precedent: int-1312a N2, int-1312b item 6, serve-child-exit-hang
N2).

### M3 - nit 1 (host_sampler_test.cpp:208 inverted failure text) not folded -> FIXED, commit `0e480a265`

`ref/mac-sampling-REVIEW-RESULT.md`'s nit 1, which the plan's "fold the nits that are one-liners" requires and the
review counted as FIX-FIRST M3: `host_sampler_test.cpp:208` asserts `pick == 42` - that `penalty_last_n 0` DROPS the
repeat penalty, so the unpenalised argmax 42 wins again - but the failure text read "penalty_last_n 0 still
penalises", the opposite of what the assertion checks. Corrected to "penalty_last_n 0 drops the penalty". The
assertion, the test's logic and every other line are untouched; only the (never printed on a pass) failure string
changed. Verified: rebuilt `host_sampler_test` incrementally in the review's CUDA sm_75 build tree - make recompiled
the one translation unit with `/usr/bin/c++` and relinked, rc 0, no nvcc, no strata rebuild (the binary links no
libcudart/libcuda, so it is CPU-only) - and re-ran it: pass plain (3000 rows, 9000 lists, 5691 sampled picks, 3854
not the raw argmax, 3309 greedy) and with `SAGUARO_SPEC_GUMBEL=1` (3855), tallies identical to the review's.

## The other nits (none blocking) - why not folded

### nit 2 (verify.cpp:5033-5035, the per-row `all` vector) -> NOT folded (not a one-liner; Metal-only, unverifiable here)

`ref/mac-sampling-REVIEW-RESULT.md`'s nit 2: `metal_sample_rows` builds all `n_win` penalty rows per `t` and keeps
only the last, so the `all` vector is reallocated per penalised row. The review's own remedy - "asking `penalty_rows`
for row t alone would drop both" - changes `penalty_rows`' API (it computes all T rows), so it is a signature change,
not a one-liner; the plan says fold the nits "that are one-liners", and the int-1312d review agreed this was "noted,
not counted". It is also Metal-only code (`#if defined(SAGUARO_GPU_METAL)`, the block closed at verify.cpp:5043) that
this Linux tree cannot build or run, so a change here could not be verified in this run. Left for the manager, as the
review suggested ("the manager may also fold nit 2 at its leisure").

### N1-N4 (the review's observations) -> not actionable in this run

* **N1** (the merge run's tools-suite failures): inherited + flaky classes, none from this diff (0-line under
  tools/) - the rename gate x2, `test_repo_tidy` on the tracked task files, and the setup_tui/p40_sweep_disk/sha256
  flake classes. Nothing to fold here.
* **N2** (the Metal wiring has no direct Linux test): Metal-only code this tree cannot build or run; it rests on the
  two-layer parity argument the review re-verified (RowSampler == mirror bitwise on CPU, pinned by host_sampler_test;
  mirror == kernels on GPU, pinned by sampler_parity - a GPU test, left for the manager) plus the author's Mac runs.
  The plan's named test (host_sampler_test) covers the sampler and passes.
* **N3** (`test_repo_tidy` on the tracked task files): at the final HEAD the test will name `REPORT-int-1312c.md`,
  `REVIEW-RESULT.md` and - newly tracked by this run - `FIX-REPORT.md`. The rc-final untracking is the manager's
  policy call per the three-line precedent. This run removed no tracked task file: the plan names no "remove task
  files" step, and `REPORT-int-1312c.md` is the prior line's, left as found.
* **N4** (`MERGE-STATUS.md` + `.merge-rc` untracked): left as found (the int-1312a/b precedent).

## GPU / Metal tests left to the manager (none run here, by the no-GPU rule)

Carried from the review (unchanged by this run's doc/string fixes):

1. The 114 `engines/qfn` ctest entries whose binaries link libcudart/libcuda (the full list is
   `ref/mac-sampling-REVIEW-RESULT.md`'s "Left for the manager"). The ones bearing on this change: `sampler_parity`
   (+ `sampler_parity_one_block`, `sampler_parity_old`) - the mirror pinned to the kernels on a GPU; `verify_parity`,
   `verify_batch_parity`, `spec_verify_parity`, `batch_rows_parity`, `decode_cluster_parity`.
2. The Metal engine build + the Mac live-checks (sampled/penalised/biased requests now differ from greedy; seed
   replays; the loop guard's escalation on a batch slot). The plan's "CUDA/HIP must be unchanged" is verified on the
   build side (the review's CUDA sm_75 build); the Metal side is the author's Mac runs plus the review's static parity.
3. A serve-suite run WITHOUT the NVML stub, if the manager wants one (the merge run's is on record - 2070 tests, the
   one failure since fixed and verified; the reviewer's re-run was stubbed, CPU only).

## This run's verification (CPU only, one at a time, logs under `scratch/fix1312d/`)

* The only code change is a string literal in `host_sampler_test.cpp`'s failure text (M3); the M1 change is a
  documentation line. No engine, serve or generated file is touched (`serve/qfn_engine.py` and `serve/env_switches.py`
  untouched; the latter's generator `--check` was rc 0 at HEAD per the review).
* Rebuilt `host_sampler_test` incrementally in the review's build tree (`scratch/review1312d/build-cuda`, CUDA sm_75):
  the dry run showed the one translation unit recompiled with `/usr/bin/c++` and the executable relinked - no nvcc, no
  strata rebuild; the real build rc 0 (`scratch/fix1312d/hostsampler-build.log`). `host_sampler_test` links no
  libcudart/libcuda (`ldd`), so running it is CPU-only.
* Ran it (`scratch/fix1312d/hostsampler-plain.log`, `hostsampler-gumbel.log`): pass plain, rc 0 - "host_sampler_test:
  3000 rows, 9000 lists, 5691 sampled picks (3854 not the raw argmax), 3309 greedy picks: all match the mirror" - and
  with `SAGUARO_SPEC_GUMBEL=1`, rc 0 (3855). Tallies identical to the review's.
* No other test module was run: the review already ran the plan's named runs at HEAD (the CUDA sm_75 configure + build,
  the CPU ctest subset, the full serve suite NVML-stubbed, `tools/check_non_linux.py`, `gen_env_switch_table.py
  --check`) and they pass; this run's changes (a doc line + a failure-message string) cannot alter those results. The
  run rules bind me to the plan's named modules and to CPU only; the GPU list above is the manager's.

## Commits in this run

* `7e4be41de` - M1: CHANGELOG 1.3.12 section + the Mac sampling line.
* `0e480a265` - M3: fold mac-sampling nit 1, `host_sampler_test.cpp:208`'s failure text.
* (this commit) - M2 + this report: `FIX-REPORT.md`, force-added by named path past the shared `info/exclude` (the file
  is ignored; the house pattern for a committed report).