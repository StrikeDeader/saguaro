# REVIEW-RESULT int-1312d - FIX-FIRST

FIX-FIRST

Read-only review of `git diff 8f4c781c2..HEAD` (8 commits: the --no-ff merge 5b160aad6 of saguaro/q1-mac-sampling's
cc3960906a + 9af1ee5cd6, the manager's a8f647bf4 regenerating serve/env_switches.py, the prior review 99cc0dfe8
(FIX-FIRST M1-M3), and the fix pass 7e4be41de (M1) + 0e480a265 (M3) + 47ec5d407 (M2, FIX-REPORT.md)) against
PLAN-int-1312d.md and the closing report. The prior review's code verification stands and I re-verified its
load-bearing claims first-hand; this review's own runs are at HEAD, CPU only (logs under scratch/review1312d-final/).

## The finding (blocking)

### M1 - the serve suite is RED at HEAD: the M1 fix (CHANGELOG 1.3.12 section) breaks serve/test_update.py's version
### consistency test, and the plan's "No VERSION bump" forbids the house fix

- What fails: `serve.test_update.Pieces.test_version_file_is_the_changelog_s_release`
  (serve/test_update.py:111-119) - `AssertionError: '1.3.11' != '1.3.12'`. The test pins VERSION (its -dev/-rc
  suffix stripped) to the newest `### Saguaro X.Y.Z` line of CHANGELOG.md (serve/test_update.py:117). Commit
  7e4be41de added `### Saguaro 1.3.12 (unreleased)` (CHANGELOG.md:22) while VERSION stayed 1.3.11 - the plan requires
  both ("No VERSION bump, no tag" and the 1.3.12 section), and the plan also requires the serve suite to pass. At
  HEAD all three cannot hold; the serve suite is the one that went red.
- Evidence: my run at HEAD, NVML-stubbed (scratch/review1312d/nvml-stub, ELF with 0 nvml symbols), venv python:
  `Ran 2070 tests in 672.600s / FAILED (failures=1, skipped=24)`, rc 1 - the single failure is the one above
  (scratch/review1312d-final/serve-tests.log:3731-3748). At 99cc0dfe8 (before the CHANGELOG section) the same suite
  was green: `Ran 2070 / OK (skipped=24)`, rc 0 (scratch/review1312d/logs/serve-tests.log, serve-tests.rc=0). The
  test result flipped pass -> fail on a coder commit; that is the brief's FIX-FIRST class, and it also means the
  plan's "Verify: ... the serve suite" item does not pass at HEAD.
- The plan is internally inconsistent here, so the resolution is the manager's call, not a code fix I can point at:
  (a) the house pattern - 2b1710775 ("Saguaro 1.3.11-rc1") added `### Saguaro 1.3.11 (unreleased)` (CHANGELOG.md:22
  at that commit) and set VERSION=1.3.11-rc1 in the same commit; the test's own docstring (serve/test_update.py:
  112-114) describes exactly this state ("the draft section's heading, and VERSION names the same release - its -dev
  suffix says the release is not out yet"). VERSION=1.3.12-dev would make the suite green but deviates from the
  plan's "No VERSION bump" wording - the manager/Ken must bless it. (b) Changing the test is a weakened assertion -
  prohibited without Ken. (c) Deferring the CHANGELOG section to rc-final contradicts the prior review's M1
  FIX-FIRST, which was right: the section is in the plan.
- Process note for the manager: the fix pass knew the suite existed and declined to re-run it - FIX-REPORT.md:100-103
  ("No other test module was run ... this run's changes (a doc line + a failure-message string) cannot alter those
  results"). The doc line is precisely what this test reads; the regression slipped through that reasoning. Not a
  separate finding, but the fix pass should re-run the plan's named suites after any change, doc included.

### F2 - the plan names the closing report REPORT-int-1312d.md; at HEAD it is FIX-REPORT.md (manager to confirm)

The plan's last item is "REPORT-int-1312d.md". No such file exists in the tree or in git; the closing report is
FIX-REPORT.md (47ec5d407), which maps M1/M2/M3 to their dispositions and carries the GPU list (FIX-REPORT.md:12-86).
FIX-REPORT.md:22-33 says the manager's fix instructions named `./FIX-REPORT.md` ("finding -> what you changed or why
not") - I cannot verify that instruction from inside the worktree, and this review's own task message names
./REPORT-int-1312d.md, which is absent. Substantively the item is met (the report exists, is complete, and
FIX-REPORT is a recognised house file - tools/test_repo_tidy.py:12's task pattern lists the FIX-REPORT prefix), and
the prior line's precedent treats an instructed deviation as not-FIX-FIRST (int-1312c N2, twice adjudicated). But
the plan's filename is binding text: if Ken reads it strictly, the file must be committed under the name
REPORT-int-1312d.md at the rc-final commit (FIX-REPORT.md:29-30 offers exactly this). Verdict impact: none - the
verdict is FIX-FIRST on M1 regardless; this is flagged so the manager disposes of it in the same pass.

## Plan conformance (every requirement the PLAN states, done/missing)

The plan is one paragraph; each requirement below, with its commit or run:

1. **One --no-ff merge of saguaro/q1-mac-sampling, plain messages, no attribution** - DONE. 5b160aad6, parents
   8f4c781c2 + 9af1ee5cd6, merge-base 71b8f7b5ca; message is the single plain line "Merge saguaro/q1-mac-sampling
   into saguaro/q1-int-1312d"; `git log 8f4c781c2..HEAD` grep for Co-Authored-By/Claude-Session/Assisted-by/
   Signed-off: nothing (rc 1). The branch's nine files are byte-identical tip-to-merge (`git diff 9af1ee5cd
   5b160aad6 -- <the nine files>` empty; +636/-120 over 71b8f7b5c..9af1ee5cd).
2. **Fold the mac-sampling review's nits that are one-liners (ref/mac-sampling-REVIEW-RESULT.md)** - DONE for the
   one that is a one-liner. Nit 1 (host_sampler_test.cpp:208's inverted failure text) folded in 0e480a265: only the
   failure string changed ("penalty_last_n 0 drops the penalty"), the assertion (`pick == 42`) and every other line
   untouched - I diffed it and confirmed the built binary carries the new text (strings). Nit 2 (verify.cpp:5033-5035,
   the per-row `all` vector) is NOT folded, correctly: its remedy changes penalty_rows' signature (it computes all T
   rows), so it is not a one-liner - the plan's "that are one-liners" exempts it, and the prior review adjudicated
   the same ("noted, not counted"). It is Metal-only code this tree cannot build or run; stands for the manager.
3. **Verify: CPU ctest (incl. host_sampler_test)** - DONE at HEAD, by me. host_sampler_test: pass plain (3000 rows,
   9000 lists, 5691 sampled picks, 3854 not the raw argmax, 3309 greedy - all match the mirror) and with
   SAGUARO_SPEC_GUMBEL=1 (3855), rc 0 both (scratch/review1312d-final/hostsampler-*.log); tallies identical to the
   fix pass's and the prior review's runs. The CPU-only ctest subset (the prior run's 149-name regex): 98% passed,
   3 failed - platform_memory_test (mlock ulimit), pool_tasks_test (NUMA timeout), pool_cores_test (NUMA) - exactly
   the environment class the branch review and the prior review documented, untouched by this diff (scratch/
   review1312d-final/ctest_cpu.log, rc 8 as before).
4. **Verify: the serve suite** - FAILS at HEAD. See M1. (Green at 99cc0dfe8, on record; red at HEAD from 7e4be41de.)
5. **Verify: a CUDA sm_75 build of saguaro-qfn (-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc), CUDA/HIP
   unchanged** - DONE. The plan's exact configure is the build tree the prior review left (CMakeCache: nvcc
   cuda-13.1, CMAKE_CUDA_ARCHITECTURES=75, SAGUARO_ENABLE_CUDA=ON); incremental `make -j16` at HEAD: rc 0, all
   targets built, no diagnostic touching the diff (the log's single "error" grep hit is the target name
   device_error_test; scratch/review1312d-final/build-all.log). Build only - no GPU binary run (the no-GPU rule).
   "CUDA/HIP must be unchanged" re-verified first-hand: every new line in engines/qfn/src/core/verify.cpp sits
   inside `#if defined(SAGUARO_GPU_METAL)` blocks (run()'s Metal early-return :3697-3712, the metal_sample/
   metal_sample_rows block :4974-5043, batch_launch_rows' Metal path :5047-5066), the generate.cpp hunk
   (:20281-20288, set_slot_history staging) is guarded the same way, and window.cpp is Metal-only by path; the
   full from-configure build at 99cc0dfe8 is on record (scratch/review1312d/logs/build-all.log).
6. **Verify: tools/check_non_linux.py** - DONE at HEAD, by me: rc 0, 640 backend entry points, 562 called, all
   defined in CUDA + HIP + Metal (scratch/review1312d-final/check_non_linux.log).
7. **CHANGELOG line under "### Saguaro 1.3.12 (unreleased)", section created if missing** - DONE (7e4be41de,
   CHANGELOG.md:22-26, house bullet style, the plan's sentence carried nearly verbatim) - but it is what turns the
   serve suite red; see M1. The item is done and must stay done; the conflict is resolved on the VERSION side or by
   the manager, not by dropping the section.
8. **No VERSION bump, no tag** - DONE as written (VERSION reads 1.3.11, unchanged across the range; `git tag
   --points-at HEAD` empty) - and this is half of M1's conflict.
9. **REPORT-int-1312d.md** - not under that name; provided as FIX-REPORT.md per the claimed manager instruction.
   See F2 - manager to confirm the substitution or rename at the rc-final commit.

No PLAN-UPDATE or RCA is named by the plan or present in the tree; nothing else missing or deferred, so the only
FIX-FIRST triggers are M1 (the serve suite red / the plan's verification item failing at HEAD) and, if the plan's
filename is read as binding, F2.

## Correctness / house-rule checks (the brief's list)

- **Merge cleanliness**: re-verified (conformance item 1) - byte-identical branch content, plain messages, no
  attribution trailers anywhere in the range.
- **Feature OFF unchanged / byte-identical paths**: on CUDA/HIP the preprocessor sees no new line (item 5's guard
  verification); Metal greedy-without-penalties keeps the window's pick - run() calls metal_sample only when
  head_sampling_ (verify.cpp:3705), and metal_sample_rows continues past a slot whose request is greedy with no
  penalty (verify.cpp:5027), both pinned bitwise by host_sampler_test's greedy tallies (3309, matching on every
  run). No behaviour change outside SAGUARO_GPU_METAL.
- **Locks / threads / stdout**: the diff adds no lock, no thread, no print - host_sampler.hpp is header-only
  compute plus RowSampler's thread_local (prior review verified; the new test exercises the pick paths only).
  Nothing to interleave.
- **Generated files**: serve/qfn_engine.py 0-line across the range (as is serve/server.py); serve/env_switches.py
  +1 line via the manager's regeneration (a8f647bf4) - `tools/gen_env_switch_table.py --check` rc 0 at HEAD
  (scratch/review1312d-final/env-check.log), and the serve suite's env-table tests pass at HEAD (my run's single
  failure is the version test, not the env table - the merge run's failure is indeed fixed).
- **Tests really exercise the change**: host_sampler_test pins RowSampler to the mirror bitwise over 3000 rows /
  9000 lists including the penalty_last_n=0 case whose message 0e480a265 fixed; sampler_parity (GPU, manager's)
  pins the mirror to the kernels. The serve suite covers the CHANGELOG/VERSION contract - and caught M1, which is
  the suite doing its job. No test was changed from answered to refused and no assertion was weakened anywhere in
  the range (the only test-file change is the failure-string fix, which leaves the assertion intact).
- **No paths outside the repo, no secrets** in the diff; the CHANGELOG's only path-like mention is host_sampler.hpp.
- **VERSION / tag discipline**: 1.3.11, no tag at HEAD.

## Observations for the manager (not findings)

- O1 - GPU/Metal list, unchanged from the prior review and carried by FIX-REPORT.md:74-86: the 114 engines/qfn
  ctest entries linking libcudart/libcuda (sampler_parity + one_block/old, verify_parity, verify_batch_parity,
  spec_verify_parity, batch_rows_parity, decode_cluster_parity among them), the Metal engine build + the Mac
  live-checks, and an unstubbed serve run if wanted. I ran none of these (no-GPU rule); my build ran no binary.
- O2 - tracked task files at HEAD: FIX-REPORT.md, REPORT-int-1312c.md, REVIEW-RESULT.md (tools/test_repo_tidy.py:12,22
  will fail on them; PLAN-int-1312d.md and REVIEW-BRIEF.md are shared-exclude-ignored and untracked). The rc-final
  untracking is the manager's policy call per the three-line precedent; this run removed no tracked task file (the
  plan names no removal step).
- O3 - my serve-suite run's conditions, on the record: launch load ~19.6 on 40 cores, NVML-stubbed via
  LD_LIBRARY_PATH (stub verified: ELF, 0 nvml symbols), 672.6 s, no leftovers post-run; the prior review's green
  run was at similar load (~20), so the red/green difference between the runs is the CHANGELOG section, not load.
- O4 - nit 2 (verify.cpp:5033-5035) and the CUDA batch penalty_last_n=0 gap (the branch review's design question -
  a real gap, long-standing, deliberately not carried by this line) both stand for the manager.

## Rules checked

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and tools/review_lint.py absent from the worktree).

## My run

CPU only: no GPU, no CUDA/HIP test binary run, no engine, no nvidia-smi; the CUDA sm_75 build compiled only. Ran
the plan's named modules one at a time at HEAD: the incremental build (rc 0), host_sampler_test plain +
SAGUARO_SPEC_GUMBEL=1 (rc 0, rc 0), the 149-entry CPU ctest subset (rc 8 - the three documented environment
failures), tools/check_non_linux.py (rc 0), gen_env_switch_table.py --check (rc 0), the serve suite NVML-stubbed
(Ran 2070, failures=1 - M1). REVIEW-RESULT.md the only file written and committed (named path, never git add -A);
no code edited; relative paths only; no cd, no git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked;
logs under scratch/review1312d-final/; no Co-Authored-By / Claude-Session / Assisted-by lines.