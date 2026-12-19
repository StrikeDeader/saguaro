# FIX-REPORT: int-1312d - closing the final REVIEW-RESULT.md FIX-FIRST (M1)

The final review (REVIEW-RESULT.md, committed `410fbf8af`, verdict FIX-FIRST) carried one blocking finding - M1, the
serve suite red at HEAD - plus F2 (the report filename) and the process note; it re-verified everything else green.
This pass fixes M1, disposes of the rest, and re-runs the plan's named verifications after the change (the process
note's lesson). This file supersedes the prior fix pass's report (`47ec5d407`, which closed the first review's M1-M3;
its content lives in git history).

Run discipline: CPU only - no GPU, no CUDA/HIP test binary run, no engine, no nvidia-smi (the cards serve other
work); the GPU tests are listed for the manager below. Worktree only, relative paths only; no `cd`, no `git stash`,
no `pkill -f`/`pgrep -f`; no sub-agents; no questions asked; logs under `scratch/fix1312d-final/`; named-path
commits, never `git add -A`; no Co-Authored-By / Claude-Session / Assisted-by lines.

## M1 - the serve suite is RED at HEAD -> FIXED, commit `a9e445fe6`

**What fails at HEAD:** `serve.test_update.Pieces.test_version_file_is_the_changelog_s_release` (serve/test_update.py:
112-119) pins VERSION (its `-dev`/`-rc` suffix stripped) to the newest `### Saguaro X.Y.Z` CHANGELOG line. Commit
`7e4be41de` added the plan-required `### Saguaro 1.3.12 (unreleased)` section (CHANGELOG.md:22) while VERSION stayed
1.3.11 - the plan's "No VERSION bump" and its "the serve suite must pass" cannot both hold as written.

**What I changed:** VERSION `1.3.11` -> `1.3.12-dev` (one line, nothing else). This is the review's option (a), and
the only option that satisfies both hard requirements:

* The CHANGELOG section stays (the plan requires it; deferring it contradicts the prior review's M1, which the final
  review re-confirmed was right).
* The test is untouched (changing it is a weakened assertion - prohibited without Ken).
* VERSION with a `-dev` suffix is the house pattern for a draft release: `2b1710775` set `VERSION=1.3.11-rc1` in the
  same commit that added the `### Saguaro 1.3.11 (unreleased)` section, and the test's own docstring (serve/test_update
  .py:112-115) describes exactly this state - "VERSION names the same release - its -dev suffix says the release is
  not out yet".

**Disclosed deviation, for the manager:** the plan's wording says "No VERSION bump"; `1.3.12-dev` changes the file.
The review itself said the resolution "is the manager's call" and that option (a) "deviates from the plan's 'No
VERSION bump' wording". This run's instructions (fix every FIX-FIRST finding, unattended, no questions) made (a) the
decision: it is not a release (no tag; `git tag --points-at HEAD` stays empty; the manager's rc-final sets the plain
`1.3.12`), and nothing in the tree parses VERSION strictly - `RELEASE_TAG` (saguaro_version.py:13) matches only GitHub
release tags, and every test that reads the VERSION file (serve/test_starting.py:332, serve/test_savings.py:736,
tools/test_bench.py:443) compares against the file itself, not a literal. One behavioural note, same as the house's
`-rc1` state: `vtuple("1.3.12-dev")` is None (serve/update.py:39-41), so on the *release* channel `newer()` is False
until rc-final - a dev checkout offering itself a release it has not shipped is the bug the test guards against in
reverse; the branch/beta channel is unaffected.

**Verification (the process note, honoured - every plan-named run re-done after the change):** see the section below.
The suite that was red is green: `serve.test_update` alone 31 tests OK rc 0 (the previously-failing test ok by name,
scratch/fix1312d-final/test_update.log:27-28), and the full serve suite NVML-stubbed **Ran 2070, OK (skipped=24),
rc 0, zero FAIL:/ERROR: lines** (scratch/fix1312d-final/serve-tests.log).

## F2 - the plan names REPORT-int-1312d.md; the tree has FIX-REPORT.md -> not renamed; this file, per this run's instructions

The final review flagged (non-blocking, no verdict impact) that the plan's last item is `REPORT-int-1312d.md` while
the closing report is `FIX-REPORT.md`, and left the substitution to the manager. This run's instructions name
`./FIX-REPORT.md` explicitly ("finding -> what you changed or why not"), so the report is committed under that name;
`REPORT-int-1312d.md` is not created. The substance the review credited still holds: the report exists, is complete,
and `FIX-REPORT` is a recognised house file (tools/test_repo_tidy.py:12's task pattern). If Ken reads the plan's
filename as binding, this file is the report and can be committed under the name `REPORT-int-1312d.md` at the rc-final
commit - the manager's call, as the review framed it.

## nit 2 (verify.cpp:5033-5035, the per-row `all` vector) -> NOT folded (not cheap; the review agrees)

The review re-adjudicated this exactly as the prior one: the remedy changes `penalty_rows`' signature (it computes all
T rows), so it is not a one-liner, and the plan says fold the nits "that are one-liners". It is Metal-only code
(`#if defined(SAGUARO_GPU_METAL)`) that this Linux tree cannot build or run, so a change here could not be verified.
Stands for the manager, together with the review's O4 (the CUDA batch `penalty_last_n=0` design gap - real,
long-standing, deliberately not carried by this line).

## The process note -> addressed

The review's process note (the prior fix pass declined to re-run the serve suite reasoning that "a doc line ... cannot
alter those results" - the doc line is precisely what the test reads) is accepted: this pass changed one file (VERSION,
which the serve suite reads) and re-ran **all** of the plan's named verifications afterwards, below.

## This run's verification (CPU only, one at a time, logs under `scratch/fix1312d-final/`)

Conditions on the record: load ~50.9 at launch, ~18.9 at the end (the box's other sessions); 40 cores; python 3.13
(/opt/llm/saguaro/.venv); serve suite NVML-stubbed via `LD_LIBRARY_PATH=scratch/review1312d/nvml-stub` (the review's
stub, an ELF with zero NVML symbols - the reader children take the no-driver path), so nothing touched a GPU.

* **serve suite (full, the plan's item 4, the one that was red):** `Ran 2070 tests in 744.3 s`, `OK (skipped=24)`,
  rc 0, zero `FAIL:`/`ERROR:` lines (serve-tests.log, serve-tests.rc) - the review's run at HEAD had the same 2070
  with `failures=1`; the flip is the VERSION line.
* **serve.test_update alone (pre-commit check):** 31 tests, OK, rc 0; the previously-failing
  `test_version_file_is_the_changelog_s_release` ok by name (test_update.log:27-28).
* **host_sampler_test (the plan's CPU ctest, named):** pass plain, rc 0 - "3000 rows, 9000 lists, 5691 sampled picks
  (3854 not the raw argmax), 3309 greedy picks: all match the mirror" (hostsampler-plain.log) - and with
  `SAGUARO_SPEC_GUMBEL=1`, rc 0, 3855 (hostsampler-gumbel.log). Tallies identical to every prior run. The binary links
  no libcudart/libcuda (`ldd`), so running it is CPU-only.
* **CPU ctest subset (the review's 149-name regex, scratch/review1312d/logs/cpu_re.txt):** 98% passed, 3 failed out of
  149, 270.7 s, rc 8 - the three documented environment failures only (`platform_memory_test` mlock ulimit,
  `pool_tasks_test` NUMA timeout, `pool_cores_test` NUMA), identical to both prior runs and untouched by this diff
  (ctest_cpu.log, ctest_cpu.rc).
* **CUDA sm_75 build (the plan's item 5, build only - no binary run):** incremental `make -j16` in the review's build
  tree (`scratch/review1312d/build-cuda`, the plan's exact configure: nvcc cuda-13.1, arch 75): rc 0, **zero
  recompilations**, zero `error:` diagnostics (build-all.log, build-all.rc) - VERSION is not a build input: the CMake
  projects hardcode `MAYA_VERSION`/`STRATA_VERSION` (CMakeLists.txt:15,23; engines/qfn/CMakeLists.txt:15,33) and no
  engines/qfn source or test reads the VERSION file (grep). "CUDA/HIP must be unchanged" stands on the review's
  first-hand guard verification (every new verify.cpp/generate.cpp line inside `#if defined(SAGUARO_GPU_METAL)`).
* **tools/check_non_linux.py:** rc 0 - 640 backend entry points declared, 562 called, all defined in CUDA + HIP +
  Metal (check_non_linux.log, check_non_linux.rc).
* **tools/gen_env_switch_table.py --check:** rc 0 (env-check.log, env-check.rc) - and the serve suite's env-table
  tests pass within the full run above.

No tag at HEAD (`git tag --points-at HEAD` empty); CHANGELOG.md untouched by this pass (the section stays); no test
changed, no assertion weakened; `serve/qfn_engine.py` and `serve/server.py` untouched (and never hand-edited).

## GPU / Metal tests left to the manager (none run here, by the no-GPU rule)

Unchanged from the reviews and the prior report:

1. The 114 `engines/qfn` ctest entries whose binaries link libcudart/libcuda (the full list is
   `ref/mac-sampling-REVIEW-RESULT.md`'s "Left for the manager"). The ones bearing on this change: `sampler_parity`
   (+ `sampler_parity_one_block`, `sampler_parity_old`); `verify_parity`, `verify_batch_parity`, `spec_verify_parity`,
   `batch_rows_parity`, `decode_cluster_parity`.
2. The Metal engine build + the Mac live-checks (sampled/penalised/biased requests now differ from greedy; seed
   replays; the loop guard's escalation on a batch slot).
3. A serve-suite run WITHOUT the NVML stub, if the manager wants one (every run on this line, including this one, was
   stubbed so no reader child touched a card).
4. The review's O2: the tracked task files at HEAD (`FIX-REPORT.md`, `REPORT-int-1312c.md`, `REVIEW-RESULT.md` -
   `tools/test_repo_tidy.py` will fail on them) - the rc-final untracking is the manager's policy call per the
   three-line precedent; this run removed no tracked task file (the plan names no removal step).

## Commits in this run

* `a9e445fe6` - M1: VERSION `1.3.12-dev` (the review's option (a); the full reasoning and the disclosed deviation are
  in the commit message).
* (this commit) - `FIX-REPORT.md`: this report, per this run's instructions (F2 above).