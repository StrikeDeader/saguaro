# FIX-REPORT.md - snapshot-copy-p2p (issue #28): disposition of REVIEW-RESULT.md's findings (fix round 3)

Task: fix every FIX-FIRST finding and the cheap nits of `REVIEW-RESULT.md` (the round-3 review at b939eb49b,
against `PLAN-snapshot-copy-p2p.md`), commit each fix, report here. Date: 2026-12-19. Role: fix pass, CPU only -
no GPU, no engine, no CUDA/HIP test binary, no nvidia-smi anywhere in this pass (the cards serve other work).
The verdict was FIX-FIRST on one ground (B1), no high/medium finding, one new low doc nit (N1); round-1's N1/N2
stay fixed and the reviewer re-verified them at this tip. Findings -> disposition below; the GPU/HIP-owed list
for the manager is at the end. One fix was committed (N1 - the citation corrected, 74b85ffc7); B1 is not
fixable by the coder on this host: re-verified unrunnable first-hand at this tip and left manager-owed with its
exact command - the review's own words: the disposition is "re-verified ... first-hand at this tip (below) and
endorse[d] ... as the honest handling", and "the ground goes to the manager with the command recorded under B1 -
it is not new work for the coder"; "a further coder round cannot run the check on a host without ROCm".

## B1 (FIX-FIRST - the plan-named HIP syntax check, PLAN-snapshot-copy-p2p.md:20): not fixable by the coder on this host - re-verified unrunnable first-hand at this tip (b939eb49b); left manager-owed with its exact command; no code change

The disposition, endorsed by the review and unchanged from the fix pass's (b41406b91, 13c21cfb1): the ground goes
to the manager with the command recorded; the p4-unit-13 precedent (5cdb514a3, 3eda7e441, df67c8a23, 5a933fd36 -
recorded at FIX-REPORT.md:16-18 of the round-2 blob, git history carries it) returned FIX-FIRST on this same
ground round after round with each FIX-REPORT the accepted disposition. Re-verified first-hand at this tip,
every step inside the worktree (logs `scratch/fix28-round3/b1-verify.log`,
`scratch/fix28-round3/hip_syntax_check_demo.log`):

- The tool drives ROCm's clang at its own first gate: `tools/hip_syntax_check.py:94`
  (`clang = rocm / "llvm" / "bin" / "clang++"`), the gate at :96-97 (`FileNotFoundError` when absent);
  `--rocm` defaults to `SAGUARO_HIP_SYNTAX_ROCM` / `ROCM_PATH` / `/opt/rocm` (`hip_syntax_check.py:118`) -
  printenv-checked at this tip, neither env var is set. `/opt/rocm` itself was never probed (outside the
  worktree, barred by this run's bounds; the unset env vars and the in-worktree demo below settle
  un-runnability without it).
- No ROCm tree is in-tree: `git ls-files '*clang*'` names only `tools/test_setup_clangcl.py` (a test, not a
  compiler tree).
- The tool's second prerequisite is also absent: `--ggml` defaults to `third_party/llama.cpp`
  (`hip_syntax_check.py:95`, gate at :98-99) - `third_party/` holds beellama.cpp, exllamav3, ggml, wheels; no
  llama.cpp. It is gitignored (`.gitignore:34`, `/third_party/llama.cpp/`) and setup.py-fetched at
  `LLAMA_CPP_COMMIT` `3cf03257f2...` (`setup.py:30-31`, `get_llama_cpp()` at :773) - fetching it would write
  outside the tracked tree and still would not supply ROCm.
- In-worktree demo re-run at this tip, nothing outside the worktree touched (`--rocm` and `TMPDIR` both point
  inside, the sanctioned venv interpreter, the three changed files passed explicitly - the tool's default scope
  is the top-level `src/*.cu`): `TMPDIR=scratch/fix28-round3/tmp
  /opt/llm/saguaro/.venv/bin/python tools/hip_syntax_check.py --rocm scratch/fix28-round3/rocm-absent <the
  three changed files>` fails at the tool's own first gate - `FileNotFoundError:
  scratch/fix28-round3/rocm-absent/llvm/bin/clang++ not found` (`hip_syntax_check.py:97`, rc=1). The gate is
  above the tool's tempdir use (`:100`), so the tempdir was never reached and nothing was written.
- Why this is the disposition and not a run: the check is genuinely unrunnable on this host (both
  prerequisites absent, verified above), and it is not one of the GPU tests the run instructions hand to the
  manager either - it runs no binary and no GPU (`-fsyntax-only`, no link). The only honest disposition is the
  manager-owed command, recorded here per the house flow; the review concurs it "is not new work for the
  coder".

Manager-owed command (on a ROCm host; the tool's default scope is the top-level `src/*.cu`, so the engines/qfn
files must be passed explicitly) - unchanged from the prior rounds:

    python tools/hip_syntax_check.py --rocm <rocm-install> --ggml third_party/llama.cpp \
        engines/qfn/src/core/conversation_copy.hpp \
        engines/qfn/include/strata/program/vram_live.hpp \
        engines/qfn/src/core/conversation_snapshot.cpp

and/or the engines/qfn HIP build itself as the check: `cmake -S engines/qfn -B <dir> -DSAGUARO_ENABLE_HIP=ON`
(the option at `engines/qfn/CMakeLists.txt:102`, the backend's include at :161, `find_package(hip REQUIRED)` at
:334; `engines/qfn/cmake/hip_backend.cmake:58` `find_package(hip CONFIG REQUIRED)` - the citation N1 corrects,
read first-hand) on a host with ROCm's hip/hipblas. Also available there or on any CPU host:
`tools/test_hip_compat.py` - the name-mapping scanner, "No ROCm or GPU needed" - not run by this or the prior
fix rounds: it is not the plan's named check and the run instructions bound this pass to the plan's named test
modules.

Risk evidence for the manager (the review's, load-bearing parts re-verified first-hand at this tip): the diff's
only new CUDA API name is `cudaGetLastError` - counted at this pass: zero occurrences in
`conversation_copy.hpp` at the base (8f4c781c2, via git show), three at HEAD - and it is already mapped for the
qfn HIP build: `engines/qfn/include/strata/platform/hip_compat/strata_hip.h:83`,
`#define cudaGetLastError hipGetLastError` (read first-hand); `std::atexit` (`<cstdlib>`) and `std::snprintf`
(`<cstdio>`) are standard with the headers included (grep first-hand: `conversation_snapshot.cpp:12`/`:20`,
`vram_live.hpp:13`, `conversation_copy.hpp:14-15`); the CUDA sm_75 build compiles all three changed sources
(the review's incremental build at this tip is a complete no-op, rc=0, 0 Building/Linking lines,
`scratch/review28-round3/build-incremental.log` - the reviewer's log, present on disk from its run in this
worktree). Low risk - but the rule does not weigh risk; running the check is the manager's.

## N1 (low, doc - the FIX-REPORT's `hip_backend.cmake:101` citation): fixed - the citation corrected, committed 74b85ffc7 before this report

The review: FIX-REPORT.md:52-53 (the round-2 blob) cited `cmake/hip_backend.cmake:101` for
`find_package(hip CONFIG REQUIRED)`; the actual line is `:58`, and ":101 is the continuation of the
compat-header gate's FATAL_ERROR at :99-102, not a find_package". Verified first-hand at this tip before
editing - there are two `hip_backend.cmake` files in the tree, and the review's description matches
`engines/qfn/cmake/hip_backend.cmake` exactly:

- The cited sentence is about the engines/qfn HIP build, whose backend file is
  `engines/qfn/cmake/hip_backend.cmake` (`engines/qfn/CMakeLists.txt:161`, `include(cmake/hip_backend.cmake)`
  resolves against engines/qfn - read first-hand); there `find_package(hip CONFIG REQUIRED)` is at :58 and
  :99-102 is the compat-header gate (`if(NOT EXISTS ...)` at :99, the message continuation at :101, `endif()`
  at :102) - the review's :58 / :99-102 description matches line for line.
- The top-level `cmake/hip_backend.cmake:101` is indeed a `find_package(hip CONFIG REQUIRED)` (read
  first-hand) - but it belongs to the top-level build, not the engines/qfn build the sentence cites; the
  round-2 report's citation named the wrong file for its context, and the round-2 review's re-check had read
  the top-level file (hence "no inaccuracy found" and the miss passing two rounds, as the review says).

What changed: the citation in FIX-REPORT.md now reads `engines/qfn/cmake/hip_backend.cmake:58`, with the
include path and the reason (commit 74b85ffc7, one edit to the round-2 report; this report carries the
corrected citation). No code impact; the manager-owed command itself is unaffected (the citation is context,
not the command), as the review says.

## Nits otherwise: none

The review names no other nit: "no new finding this round beyond N1"; round-1's N1 (d5c2b2853, both new test
files' EOF newlines) and N2 (e639a10ab, the REPORT's Step-1 figures reconciled) "stay fixed and re-verified at
this tip" by the reviewer. Nothing was left unfixed this round for want of trying.

## Observations (the review's O1-O6 - manager info; dispositions unchanged, endorsed by the review)

- O1: the GPU/HIP-owed list is at the end - nothing in any round touched a GPU.
- O2: the queued-copy paths still return sync errors without consuming the slot (`copy_stream_done`
  `conversation_copy.hpp:153-160`, `order_after_queued` :307, `narrow_sync` :343 - ranges re-read first-hand
  at this tip) - the disclosed follow-up (REPORT's open question 2); not the field path (the save syncs inside
  `copy_nonblocking`, whose report-and-clear is at :134-146, re-read); left alone for the minimal change; the
  review concurs.
- O3: the sibling `maya::program::VramLive` (`include/maya/program/vram_live.hpp`, no stop()/atexit) - out of
  scope for this diff (issue #28 is the qfn engine's and this diff does not touch it); flagged for the
  manager's call, as in the prior rounds.
- O4: the stray untracked root copy of `issue-28-comment-0419.md` - left as found (untracked, not part of the
  diff; the `ref/` copy is the house location). Confirmed still the only untracked file at this tip
  (`git status --porcelain`, `scratch/fix28-round3/b1-verify.log`).
- O5: the tracked task files vs `tools/test_repo_tidy.py`'s `test_no_task_files_tracked` - the rc-final
  untracking is the manager's policy call; this task's instructions ("commit each fix", "write ./FIX-REPORT.md
  ... and commit it") direct these files to be tracked. The gate already failed on this branch's tracked task
  files before this round (disclosed by the prior rounds, not new).
- O6: the copy's root cause is deliberately not speculatively fixed (REPORT's caveat) - the skip-and-log is the
  safe D-054 avoidance; a targeted fix follows the manager's GPU evidence. The review concurs; a speculative
  retry could escalate a clean failure to a sticky fault.

## My runs at this tip (CPU only; no GPU, no engine, no CUDA/HIP test binary, no nvidia-smi)

- The B1 re-verification above: env check, in-tree clang scan, `third_party/` listing, the three files'
  existence, and the in-worktree HIP-syntax-check demo - `scratch/fix28-round3/b1-verify.log`,
  `scratch/fix28-round3/hip_syntax_check_demo.log`. The demo's `--rocm` and `TMPDIR` point inside the
  worktree; `/opt/rocm` was never probed; the tool fails at its own first gate before any compiler or tempdir
  use, so nothing was compiled or written by it.
- The code-delta check: `git diff --stat b41406b91..HEAD` over `engines/ serve/ tools/ include/ src/
  CHANGELOG.md VERSION` is empty at this tip (the delta since review-2's tip is REVIEW-RESULT.md and
  FIX-REPORT.md alone) - so the review's CPU re-verification at this same tip stands for the code unchanged:
  the eleven diff-relevant ctest modules one at a time with the GPUs hidden (8 pass, 3 skip-77 as designed),
  the serve suite NVML-stubbed (Ran 2070 OK skipped=24 in 687.3 s, zero FAIL/ERROR), the version gate
  (`serve/test_update.py:112-119`), and the incremental CUDA sm_75 build a complete no-op (the reviewer's
  logs, `scratch/review28-round3/`, present on disk from its run in this worktree).
- Not re-run, and why: the plan's named test modules - no code byte changed this round (this pass's delta is
  FIX-REPORT.md alone: the N1 citation fix and this report), and the review re-ran the diff-relevant modules,
  the serve suite and the incremental build first-hand at this very tip (b939eb49b) with the results above.
  Re-running them for a documentation-only delta would add nothing; the precedent is the round-2 fix pass
  (13c21cfb1), whose non-reruns the review did not fault. The HIP syntax check - unrunnable here (B1 above);
  the demo above is the in-worktree re-verification of that fact, not a run of the check.

## GPU-owed list for the manager (per the run instructions; nothing in this pass touched a GPU)

1. The plan-named HIP syntax check on a ROCm host (B1's command above) and/or the engines/qfn HIP build itself
   (`cmake -S engines/qfn -B <dir> -DSAGUARO_ENABLE_HIP=ON`); optionally `tools/test_hip_compat.py`
   (CPU-only, runnable anywhere).
2. The GPU repro on mangonel (the plan's step 3 + UPDATE 1; REPORT-snapshot-copy-p2p.md's "Repro for the
   manager"): 2 x T4, uneven 28/12 `--layer-split`, the issue's settings, the two-prompt sequence,
   `SAGUARO_P2P_HANDOFF=1`; and the UPDATE 1 variant with `SAGUARO_P2P_HANDOFF` unset. The enriched
   "conversation snapshot copy: ... (dst=0x... src=0x... n=...)" line is what names the failing part: `src` in
   the slot's VMM spool range = part 4 (`idx_pooled`, the suspect); `src` in a host pool piece = parts 0-3
   (reopens that analysis - send the line back).
3. `conversation_copy_fail_quiet_test` with a device visible (should pass, not skip - the contract path; it
   skips 77 with the GPUs hidden).
4. `conversation_snapshot_test` and `conversation_copy_streams_test` with a device (GPU lane, should pass).

## My run (summary)

CPU only; no GPU, no engine, no CUDA/HIP test binary, no nvidia-smi anywhere in this pass. No path outside the
worktree read, listed or written - the HIP demo's `--rocm` and `TMPDIR` point inside the worktree and
`/opt/rocm` was never probed (the unset env vars and the gate read settle un-runnability); the interpreter is
the sanctioned `/opt/llm/saguaro/.venv/bin/python`. Relative paths only; no cd, no `git stash`, no
`pkill -f`/`pgrep -f`; no sub-agents; no questions asked. Commits: 74b85ffc7 (FIX-REPORT.md - the N1 citation
fix) and this FIX-REPORT.md (round 3), both named-path adds of a tracked file; never `git add -A`; no
Co-Authored-By / Claude-Session / Assisted-by lines; not pushed (the branch has no upstream). Logs under
`scratch/fix28-round3/` (`b1-verify.log`, `hip_syntax_check_demo.log`). This file replaces the fix pass's
round-2 FIX-REPORT.md (13c21cfb1, as corrected by 74b85ffc7) in the tree; git history carries it, and the
review's line citations into it (FIX-REPORT.md:16-18, :52-53) read against that blob.