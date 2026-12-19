# FIX-REPORT.md - snapshot-copy-p2p (issue #28): disposition of REVIEW-RESULT.md's findings (fix round 2)

Task: fix every FIX-FIRST finding and the cheap nits of `REVIEW-RESULT.md` (the re-review at b41406b91, committed
3e74178ea, against `PLAN-snapshot-copy-p2p.md`), commit each fix, report here. Date: 2026-12-19. Role: fix pass,
CPU only - no GPU, no engine, no CUDA/HIP test binary, no nvidia-smi anywhere in this pass (the cards serve other
work); every in-worktree run hides the cards with `CUDA_VISIBLE_DEVICES=-1`. The verdict was FIX-FIRST on one
ground (B1) with no high/medium finding and no new nit (the prior review's N1/N2 are fixed and the reviewer
verified them). Findings -> disposition below; the GPU-owed list for the manager is at the end. No code fix was
possible or required this round: B1 is unrunnable on this host (the review says so in as many words - "No further
coder action is required or possible for B1 on this host") and the review names no nit; the deliverable is this
report, committed.

## B1 (FIX-FIRST - the plan-named HIP syntax check, PLAN-snapshot-copy-p2p.md:20): not fixable by the coder on this host - re-verified unrunnable first-hand at this tip; left manager-owed with its exact command; no code change

The review's own disposition, endorsed and unchanged from the fix pass's (b41406b91): the ground goes to the
manager with the command recorded; the p4-unit-13 precedent (5cdb514a3, 3eda7e441, df67c8a23, 5a933fd36) returned
FIX-FIRST on this same ground round after round with this same brief text, each round's FIX-REPORT the accepted
disposition. Re-verified first-hand at this tip (3e74178ea), every step inside the worktree:

- The tool drives ROCm's clang at its own first gate: `tools/hip_syntax_check.py:94-97`
  (`clang = rocm / "llvm" / "bin" / "clang++"`, `FileNotFoundError` when absent); `--rocm` defaults to
  `SAGUARO_HIP_SYNTAX_ROCM` / `ROCM_PATH` / `/opt/rocm` (`hip_syntax_check.py:118`) - printenv-checked, neither
  env var is set in this shell. `/opt/rocm` itself was never probed (outside the worktree, barred by this run's
  bounds; the unset env vars and the in-worktree demo below settle un-runnability without it).
- No ROCm tree is in-tree: `git ls-files '*clang*'` names only `tools/test_setup_clangcl.py` (a test, not a
  compiler tree); the fix pass's worktree-wide globs (b41406b91) found no `llvm/bin/clang*` or `clang-20*` either.
- The tool's second prerequisite is also absent: `--ggml` defaults to `third_party/llama.cpp`
  (`hip_syntax_check.py:95`, gate at :98-99) - `third_party/` holds beellama.cpp, exllamav3, ggml, wheels; no
  llama.cpp. It is gitignored (`.gitignore:34`) and setup.py-fetched at `LLAMA_CPP_COMMIT` `3cf03257f2...`
  (`setup.py:30-31`, `get_llama_cpp()` at :773-775) - fetching it would write outside the worktree's tracked
  tree and still would not supply ROCm.
- In-worktree demo re-run at this tip, nothing outside the worktree touched (`--rocm` and `TMPDIR` both point
  inside, the interpreter the sanctioned venv): `TMPDIR=scratch/fix28-round2 /opt/llm/saguaro/.venv/bin/python
  tools/hip_syntax_check.py --rocm scratch/fix28-round2/rocm-absent <the three changed files>` fails at the
  tool's own first gate - `FileNotFoundError: scratch/fix28-round2/rocm-absent/llvm/bin/clang++ not found`
  (`hip_syntax_check.py:97`), log `scratch/fix28-round2/hip_syntax_check_demo.log`. The gate is above the tool's
  tempdir use, so the tempdir was never reached and nothing was written.
- Why this is the disposition and not a run: the check is genuinely unrunnable on this host (both prerequisites
  absent, verified above), and it is not one of the GPU tests the run instructions hand to the manager either -
  it runs no binary and no GPU (`-fsyntax-only`, the tool's own docstring: "no GPU, no link"). The only honest
  disposition is the manager-owed command, recorded here per the house flow.

Manager-owed command (on a ROCm host; the tool's default scope is the top-level `src/*.cu`, so the engines/qfn
files must be passed explicitly):

    python tools/hip_syntax_check.py --rocm <rocm-install> --ggml third_party/llama.cpp \
        engines/qfn/src/core/conversation_copy.hpp \
        engines/qfn/include/strata/program/vram_live.hpp \
        engines/qfn/src/core/conversation_snapshot.cpp

and/or the engines/qfn HIP build itself as the check: `cmake -S engines/qfn -B <dir> -DSAGUARO_ENABLE_HIP=ON`
(the option at `engines/qfn/CMakeLists.txt:102`, the backend's include at :161, `find_package(hip REQUIRED)` at
:334; `engines/qfn/cmake/hip_backend.cmake:58` `find_package(hip CONFIG REQUIRED)` - round-3 nit N1 corrected the
earlier `cmake/hip_backend.cmake:101` citation: the top-level file's :101 is a find_package but not the file the
engines/qfn build includes, and in engines/qfn/cmake/hip_backend.cmake :101 is the compat-header gate's FATAL_ERROR
continuation at :99-102) on a
host with ROCm's hip/hipblas. Also available there or on any CPU host: `tools/test_hip_compat.py` - the
name-mapping scanner, "No ROCm or GPU needed" (`tools/test_hip_compat.py:3`) - not run by the coder rounds: it is
not the plan's named check and outside the run-instruction bounds (the review applied the same bounds).

Risk evidence for the manager (the review's, re-verified first-hand at b41406b91; the code is byte-identical at
this tip): the diff's only new CUDA API name is `cudaGetLastError` - zero occurrences in `conversation_copy.hpp`
at the base (8f4c781c2, counted via git show), three at HEAD - and it is already mapped for the qfn HIP build:
`engines/qfn/include/strata/platform/hip_compat/strata_hip.h:83`, `#define cudaGetLastError hipGetLastError`, and
used across the codebase; `std::atexit` (`<cstdlib>`) and `std::snprintf` (`<cstdio>`) are standard with the
headers already included; the CUDA sm_75 build compiles all three changed sources (my incremental build at this
tip is a complete no-op, `scratch/fix28-round2/build-incremental.log`, 0 Building/Linking lines). Low risk - but
the rule does not weigh risk; running the check is the manager's.

## Nits: none - the review names no nit, and none is cheap-and-open

The review: "no new finding", and the prior review's two nits are "fixed and verified" - N1 (d5c2b2853, both new
test files' EOF newlines; hunk-read, no code byte changed) and N2 (e639a10ab, the REPORT's Step-1 figures
reconciled to one cell count, every figure re-verified against the code: 4004 cells
`conversation_snapshot.cpp:91`, K/V 2,050,048 B, scales 64,064 B, idx 512,512 B). No code nit, no test nit, no
doc nit remains in the review's Findings section; nothing was left unfixed this round for want of trying.

## Observations (the review's O1-O6 - manager info; dispositions unchanged, endorsed by the review)

- O2: the queued-copy paths still return sync errors without consuming the slot (`copy_stream_done`,
  `conversation_copy.hpp:153-159`, `narrow_sync`, `order_after_queued`) - the disclosed follow-up (REPORT's open
  question 2); not the field path (the save syncs inside `copy_nonblocking`, which now consumes); a queued-path
  exit has not been seen. Left alone for the minimal change - the review: the fix pass's dispositions "are correct
  as far as they go".
- O3: the top-level engines' heartbeat is a different class (`maya::program::VramLive`,
  `include/maya/program/vram_live.hpp:34`, beat at :65, no stop()/atexit at all) - out of scope for this diff
  (issue #28 is the qfn engine's and this diff does not touch it); the manager's call whether the same exit-path
  class deserves a look there.
- O4: the stray untracked root copy of `issue-28-comment-0419.md` - left as found, as both prior rounds left it
  (untracked, not part of the diff; the `ref/` copy is the house location and is what the plan and the REPORT
  cite).
- O5: the tracked task files vs `tools/test_repo_tidy.py`'s `test_no_task_files_tracked` - the rc-final
  untracking is the manager's policy call; this task's "commit each fix" / "write ./FIX-REPORT.md ... and commit
  it" instructs these files to be tracked. The gate already fails on this branch's tracked `REVIEW-RESULT.md` /
  `REPORT-int-1312c.md` before this round (disclosed, not new).
- O1/O6: the GPU/HIP-owed list is at the end; the reviewer's run conditions are on the record in the review
  itself. No action here.

## My re-verification runs at this tip (CPU only, GPUs hidden, one module at a time)

- The eleven diff-relevant ctest modules (the review's set), serially, `CUDA_VISIBLE_DEVICES=-1`: 8 pass
  (`vram_live_exit_test`, `conversation_split_failure_test`, `conversation_host_copy_test`,
  `conversation_validation_test`, `slot_sizing_test`, `session_save_reclaim_test`,
  `conversation_cache_publication_test`, `device_error_test`), 3 skip-77 as designed (`conversation_copy_fail_quiet_test`,
  `conversation_snapshot_test`, `conversation_copy_streams_test` - the GPU lane, no device visible). Logs
  `scratch/fix28-round2/ctest-<name>.log`. Identical outcome to the review's run at b41406b91 (the code is
  byte-identical since).
- CUDA sm_75 incremental build (cache matches the plan's flags: `CMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`,
  `CMAKE_CUDA_ARCHITECTURES=75`, `SAGUARO_BUILD_TESTS`/`SAGUARO_BUILD_CONVERSATION_TESTS` ON): complete no-op,
  0 Building/Linking lines, `scratch/fix28-round2/build-incremental.log`. Build only - no binary run, no GPU.
- The HIP-syntax-check demo above (`scratch/fix28-round2/hip_syntax_check_demo.log`).
- Not re-run, and why: the full 296-test ctest - the review did not re-run it at this tip either (the delta since
  its full re-run at 75300eee4 - 83/296, the failure set identical to the coder's by name, all environmental - is
  whitespace/markdown only; the review re-ran the eleven modules at b41406b91 and I have re-run them at this tip).
  The serve suite - the review re-ran it first-hand at b41406b91 (Ran 2070 OK skipped=24 in 692.98 s,
  NVML-stubbed, zero FAIL/ERROR, the version gate inside it); the code is byte-identical at this tip and this
  round's delta is this markdown file alone. The version gate (`serve/test_update.py:112-119`) - it ran inside
  that serve-suite run; `CHANGELOG.md`/`VERSION` unchanged since.

## GPU-owed list for the manager (per the run instructions; nothing in this pass touched a GPU)

1. The GPU repro on mangonel (the plan's step 3 + UPDATE 1): 2 x T4, uneven 28/12 `--layer-split`, the issue's
   settings, the two-prompt sequence, `SAGUARO_P2P_HANDOFF=1`; and the UPDATE 1 variant with
   `SAGUARO_P2P_HANDOFF` unset. The enriched "conversation snapshot copy: ... (dst=0x... src=0x... n=...)" line
   is what names the failing part: `src` in the slot's VMM spool range = part 4 (`idx_pooled`, the suspect);
   `src` in a host pool piece = parts 0-3 (reopens that analysis - send the line back). The config and the
   expected before/after lines are in REPORT-snapshot-copy-p2p.md's "Repro for the manager" section.
2. `conversation_copy_fail_quiet_test` with a device visible (should pass, not skip - the contract path; it skips
   77 with the GPUs hidden, re-verified at this tip).
3. `conversation_snapshot_test` and `conversation_copy_streams_test` with a device (GPU lane, should pass).
4. The plan-named HIP syntax check on a ROCm host (B1's command above) and, with it, the engines/qfn HIP build
   itself; optionally `tools/test_hip_compat.py` (CPU-only, runnable anywhere).

## My run (summary)

CPU only; one test module at a time; no GPU, no engine, no CUDA/HIP test binary, no nvidia-smi (the incremental
build compiles only). No path outside the worktree read, listed or written - the HIP demo's `--rocm` and `TMPDIR`
point inside the worktree and `/opt/rocm` was never probed (the unset env vars and the gate read settle
un-runnability); the interpreter is the sanctioned `/opt/llm/saguaro/.venv/bin/python`. Relative paths only; no
cd, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; no questions asked. Commits: this FIX-REPORT.md only
(named-path add past the shared info/exclude, the house way; no code fix was possible or required this round - B1
is manager-owed and the review names no nit); never `git add -A`; no Co-Authored-By / Claude-Session /
Assisted-by lines. Logs under `scratch/fix28-round2/` (`build-incremental.log`, `hip_syntax_check_demo.log`,
`ctest-*.log` x11). This file replaces the fix pass's round-1 FIX-REPORT.md (b41406b91) in the tree; git history
carries it, and the review's line citations into it read against that blob.