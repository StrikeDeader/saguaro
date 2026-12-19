# REVIEW-RESULT int-1312d - MERGE-WITH-NITS

MERGE-WITH-NITS

Read-only review of `git diff 8f4c781c2..HEAD` (11 commits: the --no-ff merge 5b160aad6 of saguaro/q1-mac-sampling's
cc3960906a + 9af1ee5cd6 - re-verified clean: parents 8f4c781c2 + 9af1ee5cd, merge-base 8f4c781c2, the branch's nine
files byte-identical tip-to-HEAD except the nit-1 fold, plain messages, no attribution trailers anywhere in the range;
plus the manager's a8f647bf4 env-table regeneration, the two prior reviews 99cc0dfe8 / 410fbf8af, the fix pass
7e4be41de + 0e480a265 + 47ec5d407, and the two commits since the last review - a9e445fe6 (VERSION 1.3.12-dev, the M1
fix) and 288f18410 (FIX-REPORT.md)) against PLAN-int-1312d.md and the closing report. The last review's blocking M1
(the serve suite red at HEAD) is FIXED and re-verified green here first-hand; nothing is missing or deferred; no test
changed, no assertion weakened. Two findings for the manager, no code finding: the VERSION deviation the plan's wording
forbids but its own requirements force (M1 below), and the report's filename (F2).

## M1 (medium, the manager's call - not FIX-FIRST): VERSION 1.3.12-dev deviates from the plan's "No VERSION bump"

The plan's last line says "No VERSION bump, no tag" (PLAN-int-1312d.md:8). a9e445fe6 changes VERSION 1.3.11 ->
1.3.12-dev (the only line in the commit). This is a disclosed deviation, not a skipped item, and it resolves a
contradiction inside the plan itself, so it does not meet the brief's FIX-FIRST triggers (nothing missing or deferred;
no test flipped or weakened) - but it is the manager's call to bless, and it is recorded here at full weight:

* The contradiction: the plan also requires the CHANGELOG line under "### Saguaro 1.3.12 (unreleased)" (done,
  7e4be41de, CHANGELOG.md:22-26, the plan's sentence verbatim) AND "the serve suite" among the verifications. The
  suite's test_version_file_is_the_changelog_s_release (serve/test_update.py:112-119) pins VERSION (its -dev/-rc
  suffix stripped) to the newest `### Saguaro X.Y.Z` CHANGELOG line. With the required section in place and VERSION
  at 1.3.11 the suite is red - the last review's M1, proven by its own NVML-stubbed run (failures=1) against the
  green run at 99cc0dfe8. The three plan requirements cannot all hold as written.
* The coder's resolution is the only one that keeps every hard requirement: the CHANGELOG section stays (the prior
  review's M1, which the last review re-confirmed was right), the test stays untouched (editing it is a weakened
  assertion - prohibited without Ken), and VERSION=1.3.12-dev is the last review's own option (a) and the house
  pattern for a draft release: 2b1710775 set VERSION=1.3.11-rc1 in the same commit that added the 1.3.11
  "(unreleased)" section, and the test's docstring (serve/test_update.py:113-115) describes exactly this state. The
  clause's intent - this line ships no release - is kept: no tag (`git tag --points-at HEAD` empty; the repo's tags
  all sit on other lines - the v1.4.0-beta.* series; `git describe HEAD` is v1.3.11-41-g288f18410), and the -dev
  suffix names the draft, the manager's rc-final setting the plain 1.3.12.
* Nothing parses VERSION strictly, verified: RELEASE_TAG (saguaro_version.py:13) matches only pure x.y.z release
  tags, vtuple (serve/update.py:39-41) returns None for "1.3.12-dev" (the disclosed behavioural note in
  FIX-REPORT.md:38-41 - the release channel sees no update until rc-final, the same state as the house's -rc1), and
  every test reading the VERSION file compares against the file itself (serve/test_starting.py:332,
  serve/test_savings.py:736, tools/test_bench.py:443). VERSION is not a build input either: the incremental CUDA
  build below recompiled zero files, and the CMake projects hardcode their versions.
* The deviation is fully disclosed where it must be: the commit message of a9e445fe6 and FIX-REPORT.md:32-41 both
  name the plan wording, the contradiction, and the choice, and flag it for the manager. The fix pass re-ran every
  plan-named verification after the change (the last review's process note honoured) - and so did this review, below.
* Why not FIX-FIRST: the brief's triggers are a required item missing or deferred by the coder, or a test changed
  from answered to refused / weakened. Every required item is present (the list below); the VERSION line is extra
  work the plan's wording disallows, done to keep a required item (the green suite) green, in the one way that
  touches no test. Sending it back would demand a fix that cannot exist: reverting VERSION re-breaks the suite,
  editing the test is prohibited, dropping the section contradicts two prior reviews' M1. The manager can still
  exercise the call: bless the -dev suffix (the review's recommendation), or set the plain version at rc-final as
  planned.

## F2 (low, the manager's call, carried from the last review): the report is FIX-REPORT.md, not REPORT-int-1312d.md

The plan's last item names REPORT-int-1312d.md; the tree has FIX-REPORT.md (288f18410), and this review's own task
message names the absent REPORT-int-1312d.md. The fix pass claims its run's instructions named ./FIX-REPORT.md
("finding -> what you changed or why not") - unverifiable inside the worktree, the same claim the last review could
not check either. The substance the last review credited still holds: the report exists, maps M1/F2/nit 2/the process
note with file:line evidence, carries the GPU list, and FIX-REPORT is a recognised house file
(tools/test_repo_tidy.py:16's TASK pattern). The last review ruled this F2 with no verdict impact and left the
substitution to the manager; this review carries that forward unchanged: the manager confirms the substitution or
commits the file under the plan's name at rc-final.

## Verified this run (CPU only, one module at a time, logs scratch/review1312d-third/)

Conditions on the record: 40 cores; launch load ~52 falling to ~21; the box's other sessions ran serve suites
throughout (ps showed three `unittest discover -s serve` processes launched 02:23-02:27, overlapping my first suite
run); python 3.13 (/opt/llm/saguaro/.venv); the serve suite NVML-stubbed via LD_LIBRARY_PATH=scratch/review1312d/
nvml-stub - the prior review's stub, re-verified an ELF with 0 NVML symbols (`nm -D | grep -c nvml` = 0), so every
reader child took the no-driver path and nothing touched a GPU.

* **The merge** - re-verified first-hand, not redone (the twice-adjudicated precedent): 5b160aad6's parents are
  8f4c781c2 + 9af1ee5cd, the merge-base is 8f4c781c2, the branch's nine files are byte-identical tip-to-HEAD by blob
  hash except engines/qfn/tests/core/host_sampler_test.cpp - and that drift is exactly the nit-1 fold (0e480a265):
  one line, the failure text "penalty_last_n 0 still penalises" -> "penalty_last_n 0 drops the penalty"
  (host_sampler_test.cpp:208), the `== 42` assertion and every other line untouched (git diff 9af1ee5cd HEAD). No
  trailers on any commit in the range (`git log --format='%(trailers)'` empty), messages plain.
* **The CUDA sm_75 build (the plan's item 5, compiled only - no binary run)**: incremental `make -j16` in the
  review's build tree (scratch/review1312d/build-cuda, the plan's exact configure re-read from its CMakeCache:
  CMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc, CMAKE_CUDA_ARCHITECTURES=75, Release): rc 0, zero
  recompilations (zero "Building" lines), zero `error:` diagnostics (build-all.log, build-all.rc) - confirming
  VERSION is not a build input. "CUDA/HIP must be unchanged" re-verified first-hand on the unchanged files: every
  new line in verify.cpp is inside `#if defined(SAGUARO_GPU_METAL)` - run()'s early return at :3697-3712 (the guard
  opens at :3697 before any CUDA statement), the metal_sample/metal_sample_rows definitions at :4971-5043 with the
  `#endif` at :5043, the batch_launch_rows call at :5047-5066 inside the function's own Metal guard - and likewise
  generate.cpp :20281-20288 (the set_slot_history loop), verify.hpp (set_slot_history + slot_hist_ + the two method
  declarations all under the guard), window.cpp (Metal-only by path; logits_row bounds-checked `t >= 0 && t <
  head_rows_`, window.cpp:153-156, head_rows_ set at :1776 and :2078). The unconditional include of
  host_sampler.hpp (verify.cpp:109) is header-only inline compute with no side effects; RowSampler's only use is the
  guarded metal_sample's `static thread_local` (verify.cpp:4978).
* **host_sampler_test (the plan's CPU ctest, named)**: rc 0 plain - "3000 rows, 9000 lists, 5691 sampled picks
  (3854 not the raw argmax), 3309 greedy picks: all match the mirror" (hostsampler-plain.log) - and with
  SAGUARO_SPEC_GUMBEL=1, rc 0, 3855 (hostsampler-gumbel.log). Tallies identical to every prior run. The binary links
  no libcudart/libcuda (ldd, 0 hits), so running it is CPU-only.
* **The CPU ctest subset (the prior review's 149-name regex, scratch/review1312d/logs/cpu_re.txt)**: 98% passed, 3
  failed of 149, 290.8 s, rc 8 (ctest_cpu.log, ctest_cpu.rc) - the three documented environment failures only
  (platform_memory_test's mlock ulimit, pool_tasks_test's NUMA timeout, pool_cores_test's NUMA; the ref review's
  "Environment, not regressions" section names all three) and 5 skips by design, identical to both prior runs.
* **The serve suite (the plan's item 4 - the one that was red)**: two runs. Run 1: Ran 2070 in 747.9 s,
  failures=1, skipped=24 (serve-tests.log) - the failure serve.test_priority.ServicePreempts.
  test_a_cancel_while_paused_leaves_the_line (serve/test_priority.py:754, `assertTrue(self.svc.fifo.locked())`),
  characterised as a load flake, not a regression: the code is identical to the fix pass's green run (Ran 2070 OK
  skipped=24, scratch/fix1312d-final/serve-tests.log - the only commit since is the doc-only FIX-REPORT.md);
  the diff touches nothing this test reads (serve/ is +1 env-table line and the VERSION file; server.py and
  test_priority.py are 0-line across the range); the test is timing-shaped (two threads, wait_while, a paused-state
  window) and my run overlapped three other sessions' serve suites at load 30-50. Disposition: the module alone -
  101 tests OK rc 0 (test_priority-alone.log); the single test three times alone - OK x3; then the full suite
  re-run: **Ran 2070 in 691.0 s, OK (skipped=24), rc 0, zero FAIL:/ERROR: lines** (serve-tests-rerun.log), with the
  previously-failing test_version_file_is_the_changelog_s_release passing inside it. The M1 flip (red at 410fbf8af ->
  green now) is the VERSION line, as the fix pass claimed.
* **tools/check_non_linux.py**: rc 0 - 640 backend entry points declared, 562 called, all defined in every backend
  (CUDA, HIP, Metal) (check_non_linux.log, check_non_linux.rc). The log's two `error:` lines are the tool's own
  compile-probe output, as in every prior run; the tool's verdict is rc 0.
* **tools/gen_env_switch_table.py --check**: rc 0, empty output (env-check.rc) - serve/env_switches.py's single +1
  line (SAGUARO_SPEC_GUMBEL, a8f647bf4) is exactly what the generator produces; the generated file changed only via
  the generator.
* **serve/qfn_engine.py and serve/server.py**: 0-line across the range (git diff --stat empty for both, plus
  engines/qfn/serve/server.py and tools/saguaro/extract_qfn_engine.py) - the generated file was never touched, by
  hand or otherwise.
* **Locks / threads / stdout**: no new locks anywhere in the diff (no mutex/condition_variable added; the sampler
  header has none), no new threads (RowSampler's thread_local at verify.cpp:4978 is per-thread storage inside the
  Metal guard, not a thread), no new stdout/stderr writes (metal_sample/metal_sample_rows print nothing; the
  generate.cpp addition is a pure data loop) - no interleaving surface added.
* **Feature OFF unchanged**: on CUDA/HIP every new line is inside a SAGUARO_GPU_METAL guard (above), so the compiled
  paths are byte-identical to the base; on Metal the greedy-without-penalties request reads nothing new (the early
  return's metal_sample is the only addition and it only runs when head_sampling_). The base's own tests are
  untouched: no serve/test_*.py file appears in the diff at all; the only test-file changes
  in the range are the branch's new host_sampler_test.cpp (+219, purely additive) and the sampler_parity.cpp
  refactor (-131: the Philox/gumbel/SelList helpers MOVED verbatim into host_sampler.hpp, which
  sampler_parity.cpp:12 now includes - verified move, not deletion: host_sampler.hpp:38,57,79 hold them, and the
  parity test's coverage is intact).
* **No secrets, no out-of-repo paths in code**: the only /opt mentions in the diff are the reports' and reviews'
  own markdown describing the venv interpreter; no key/token/password material anywhere in the range.
* **VERSION / tag state at HEAD**: VERSION = 1.3.12-dev (the one line above); `git tag --points-at HEAD` empty; the
  CHANGELOG section present (CHANGELOG.md:22) with the plan's sentence verbatim (CHANGELOG.md:24-25).

## Plan conformance (the brief's list - every requirement of PLAN-int-1312d.md; no PLAN-UPDATE or RCA is named or present)

1. **Merge saguaro/q1-mac-sampling (cc3960906a shared host sampler + 9af1ee5cd6 Metal host picks), one --no-ff,
   plain messages, no attribution** - DONE (5b160aad6; facts above).
2. **Fold the ref/mac-sampling-REVIEW-RESULT.md nits that are one-liners** - DONE as far as the qualifier allows:
   nit 1 folded (0e480a265, the failure text only, verified line-by-line); nit 2 (verify.cpp:5033-5035's per-row
   `all` vector) is NOT a one-liner - its remedy changes penalty_rows' signature (it computes all T rows), the ref
   review says so itself, the plan says fold the nits "that are one-liners", and the code is Metal-only and
   unverifiable on this Linux tree. Adjudicated identically by both prior reviews; stands for the manager together
   with the ref review's CUDA batch penalty_last_n=0 design gap (O4), which the ref review itself rules "not one
   this branch should carry".
3. **Verify: CPU ctest (incl. host_sampler_test)** - DONE, re-run here: host_sampler_test pass plain + gumbel
   (tallies identical to every prior run), the 149-entry CPU subset 98% with the three documented environment
   failures only.
4. **Verify: the serve suite** - DONE at HEAD: Ran 2070, OK (skipped=24), rc 0 (my re-run; run 1's single failure
   characterised as a load flake with four pieces of evidence above). The plan's Verify list carries no pass/fail
   wording, but the suite's own history (green at 99cc0dfe8, red at 410fbf8af's HEAD) makes green the bar, and it
   is green.
5. **Verify: a CUDA sm_75 build of saguaro-qfn (the plan's exact configure; CUDA/HIP must be unchanged)** - DONE,
   compiled only: rc 0, zero recompilations, zero diagnostics; the guards re-verified first-hand.
6. **Verify: tools/check_non_linux.py** - DONE: rc 0 (640/562, all defined in CUDA+HIP+Metal).
7. **CHANGELOG line under "### Saguaro 1.3.12 (unreleased)" (created if missing), the plan's sentence** - DONE
   (7e4be41de; CHANGELOG.md:22-26, sentence verbatim plus one clarifying sentence about the shared host sampler).
8. **No VERSION bump, no tag** - HALF: no tag (DONE, empty at HEAD); VERSION bumped to 1.3.12-dev - the disclosed,
   manager-level deviation of M1 above, the plan's wording violated where its own requirements force a violation.
   Recorded as M1, not as a missing item: nothing was skipped or deferred.
9. **REPORT-int-1312d.md** - DONE in substance as FIX-REPORT.md (288f18410); the filename substitution is F2 above,
   the manager's call, carried unchanged from the last review's identical adjudication.

No required item is missing or deferred; no test was changed from answered to refused; no assertion was weakened
(the one test-file drift in the range is a failure-message string with the assertion intact). Hence no FIX-FIRST
trigger fires, and the verdict stands at MERGE-WITH-NITS with M1 and F2 as the manager's two calls.

## Observations for the manager (no verdict impact)

* O1 - the tracked task files at HEAD: FIX-REPORT.md, REPORT-int-1312c.md, REVIEW-RESULT.md are tracked, so
  tools/test_repo_tidy.py (its TASK pattern, tools/test_repo_tidy.py:16) fails on them - the known state the last
  two reviews and FIX-REPORT.md:117-119 all record; the rc-final untracking is the manager's policy call per the
  three-line precedent. This review removed nothing (the plan names no removal step).
* O2 - the GPU/Metal list, unchanged from the reviews and the report (none run here, by the no-GPU rule): the 114
  engines/qfn ctest entries whose binaries link libcudart/libcuda - bearing on this change: sampler_parity (+
  _one_block, _old), verify_parity, verify_batch_parity, spec_verify_parity, batch_rows_parity, decode_cluster_parity
  - the Metal engine build + the Mac live-checks (sampled/penalised/biased requests now differ from greedy; seed
  replays; the loop guard's escalation on a batch slot), and a serve-suite run WITHOUT the NVML stub if the manager
  wants one (every run on this line, including both of mine, was stubbed).
* O3 - my run 1's flake is on the record for the manager's flake ledger: test_priority.py:754's
  fifo.locked() assertion is timing-shaped and failed once under a four-suite pile-up on the box; it has not failed
  at any load in isolation (3/3 + the module's 101/101). If it recurs under load, the test (not this diff) is the
  place to look.
* O4 - the untracked .merge-rc and MERGE-STATUS.md were left untracked as found (the int-1312a/b/c precedent); the
  plan names no removal step.
* O5 - the fix pass's process-note compliance is real and verifiable: every run in scratch/fix1312d-final/
  post-dates the VERSION edit (test_update at 01:36 as its pre-commit check; the suite, host_sampler_test, ctest,
  check_non_linux, build and generator runs all 01:49-02:01, after a9e445fe6's 01:36:55), and this review's
  independent re-run of all of them reproduces the claimed outcomes exactly (the serve suite green,
  host_sampler_test's tallies, the ctest subset's failure set, check_non_linux's 640/562, the generator's --check).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and tools/review_lint.py are absent from the worktree).

My run: CPU only - no GPU, no CUDA/HIP test binary run, no engine, no nvidia-smi, the build compiled only; the
plan's named modules one at a time; REVIEW-RESULT.md the only file written and committed (named path, never
git add -A); no code edited; relative paths only; no cd, no git stash, no pkill -f/pgrep -f; no sub-agents; no
questions asked; logs scratch/review1312d-third/; no Co-Authored-By / Claude-Session / Assisted-by lines.