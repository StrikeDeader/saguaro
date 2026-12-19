# FIX-REPORT.md - snapshot-copy-p2p (issue #28): disposition of REVIEW-RESULT.md's findings

Task: fix every FIX-FIRST finding and the cheap nits of `REVIEW-RESULT.md` (the review of d8e3814c3 against
`PLAN-snapshot-copy-p2p.md`), commit each fix, report here. Date: 2026-12-19. Role: fix pass, CPU only - no GPU,
no engine, no CUDA/HIP test binary, no nvidia-smi anywhere in this pass (the cards serve other work); every
in-worktree run hides the cards with `CUDA_VISIBLE_DEVICES=-1`. The verdict was FIX-FIRST on one ground (B1)
with two low nits (N1, N2); no high/medium finding. Findings -> disposition below; the GPU-owed list for the
manager is at the end.

## B1 (FIX-FIRST - the plan-named HIP syntax check was deferred by the coder): verified unrunnable here first-hand, left manager-owed with its exact command; no code change

The plan's Verify line (PLAN-snapshot-copy-p2p.md:20) names the HIP syntax check; the coder deferred it
(REPORT-snapshot-copy-p2p.md:172-176) and the review's binding rule makes a deferred required item FIX-FIRST
whatever the reason. The house disposition flow for this exact ground is the FIX-REPORT round (d611caace,
8b40c66b4 - the p4-unit-13 passes): the fixer verifies un-runnability first-hand inside the worktree and
leaves the exact command manager-owed. Done, first-hand:

- The tool drives ROCm's clang at its own first gate: `tools/hip_syntax_check.py:94-97`
  (`clang = rocm / "llvm" / "bin" / "clang++"`, `FileNotFoundError` when absent), `--rocm` defaulting to
  `/opt/rocm` via `SAGUARO_HIP_SYNTAX_ROCM` / `ROCM_PATH` (`hip_syntax_check.py:118`) - neither env var set in
  this shell (checked).
- No ROCm tree is in-tree: worktree-wide globs for `**/llvm/bin/clang*` and `**/clang-20*` find nothing.
- The tool's second prerequisite is also absent: `--ggml` defaults to `third_party/llama.cpp`
  (`hip_syntax_check.py:95`, checked at :98-99) - not in `third_party/` (beellama.cpp, exllamav3, ggml,
  wheels); it is gitignored (`.gitignore:34`) and setup.py-fetched at `LLAMA_CPP_COMMIT`
  `3cf03257f2...` (`setup.py:30-31`, `get_llama_cpp()` at :773-775).
- In-worktree demo, nothing outside the worktree touched (`--rocm` and `TMPDIR` pointed inside, the
  interpreter the sanctioned venv): `TMPDIR=scratch/fix28 /opt/llm/saguaro/.venv/bin/python
  tools/hip_syntax_check.py --rocm scratch/fix28/rocm-absent <the three changed files>` fails at the tool's
  own first gate - `FileNotFoundError: scratch/fix28/rocm-absent/llvm/bin/clang++ not found`
  (`hip_syntax_check.py:97`), log `scratch/fix28/hip_syntax_check_demo.log`. `/opt/rocm` never touched; the
  tool's tempdir never reached (the gate is before it).
- Why this is the disposition and not a run: the check is genuinely unrunnable on this host (both
  prerequisites absent, verified above), and it is not one of the GPU tests my run instructions hand to the
  manager either - it runs no binary and no GPU (`-fsyntax-only`, the tool's own docstring: "no GPU, no
  link"). The only honest disposition is the manager-owed command, recorded here per the house flow.

Manager-owed command (on a ROCm host):

    python tools/hip_syntax_check.py --rocm <rocm-install> --ggml third_party/llama.cpp \
        engines/qfn/src/core/conversation_copy.hpp \
        engines/qfn/include/strata/program/vram_live.hpp \
        engines/qfn/src/core/conversation_snapshot.cpp

(note the tool's default scope is the top-level `src/*.cu`; the engines/qfn files must be passed explicitly),
and/or the engines/qfn HIP build itself as the check: `cmake -S engines/qfn -B <dir> -DSAGUARO_ENABLE_HIP=ON`
(the option at `engines/qfn/CMakeLists.txt:102`; `find_package(hip REQUIRED)` at :334;
`cmake/hip_backend.cmake:101`) on a host with ROCm's hip/hipblas. Also available there or on any CPU host:
`tools/test_hip_compat.py` - the name-mapping scanner, "No ROCm or GPU needed" (`tools/test_hip_compat.py:3`)
- not run here: it is not the plan's named check and outside my run-instruction bounds (the review applied
  the same bounds).

Risk evidence for the manager (the review's, spot-verified first-hand here): the diff's only new CUDA API name
is `cudaGetLastError` - new to `conversation_copy.hpp` (the base file at 8f4c781c2 had zero occurrences,
counted) - and it is already mapped for the qfn HIP build:
`engines/qfn/include/strata/platform/hip_compat/strata_hip.h:83`, `#define cudaGetLastError hipGetLastError`
(line verified), and used across the codebase; `std::atexit` (`<cstdlib>`) and `std::snprintf` (`<cstdio>`)
are standard with the headers already included; the CUDA sm_75 build compiles all three changed sources (the
review's incremental build at the base was a no-op). Low risk - but the rule does not weigh risk; running the
check is the manager's.

## N1 (low - both new test files lacked a trailing newline): FIXED, d5c2b2853

Appended the missing newline to `engines/qfn/src/core/conversation_copy_fail_quiet_test.cpp` and
`engines/qfn/src/program/vram_live_exit_test.cpp` - the diff's "\ No newline at end of file" markers cleared,
the last line re-added identically: no code byte changed. Verified: both targets rebuild clean in the CUDA
sm_75 build dir (`scratch/fix28/build-n1.log`, rc=0; build only, no binary run), and at this tip with the GPUs
hidden, run one at a time: `vram_live_exit_test` passes (1.33 s, `scratch/fix28/ctest-vram-live-exit.log`),
`conversation_copy_fail_quiet_test` skips (77) as designed
(`scratch/fix28/ctest-copy-fail-quiet.log`).

## N2 (low - the REPORT's rig-geometry figures did not reconcile): FIXED, e639a10ab

`REPORT-snapshot-copy-p2p.md`'s Step-1 parenthetical (the review's REPORT:36-37) mixed cell counts: "4005
cells -> K/V part 2,050,048 B" (2,050,048 = 4004 x 512, the save's page-rounded layout at upto=4001) while
"scales 64,128 B" = 4008 x 16, and "4005 cells kept" is the slot's kept count from the issue log
(`ref/issue-28-comment-0419.md:229`, "trimmed to 4005 cells") - a different quantity (`slot_units`,
`engines/qfn/include/strata/core/slot_sizing.hpp:43-45`). The figure now derives every part from one cell
count, each verified against the code at HEAD: the layout rounds upto=4001 up to whole pages - 4004 cells
(`engines/qfn/src/core/conversation_snapshot.cpp:91`); K/V parts 4004 x 512 B/cell = 2,050,048 B each
(n_head_kv 2 x head_dim 256 at int8's 1 B, :107); scales 4004 x 16 B/cell = 64,064 B each (:108-109 - the old
64,128 replaced); idx_pooled (4001/4 + 1) = 1001 rows x 512 B = 512,512 B (:96, :110); the kept-count and
GGUF-geometry caveats are said (the reporter's GGUF is not in the repo) so the manager does not key on the
figures when reading the GPU run's enriched dst/src/n lines. The conclusion the figure carries is unchanged
and holds for any plausible geometry: every part is below the 4 MiB threaded threshold, so all five fall to
`transfer()` -> `copy_nonblocking`. Prose only, no code. The file is git-excluded by the house pattern
(shared info/exclude); committed per the task's "commit each fix" by named-path force-add, the 49ec0f320
precedent - the rc-final untracking is the manager's call (`tools/test_repo_tidy.py`'s
`test_no_task_files_tracked` already fails on this branch's tracked `REVIEW-RESULT.md` / `REPORT-int-1312c.md`;
disclosed, not new).

## Observations (the review's O2-O5 - manager info, no action here)

- O2: the queued-copy paths still return sync errors without consuming the slot (`copy_stream_done`,
  `narrow_sync`, `order_after_queued`) - the disclosed follow-up (REPORT's open question 2); not the field
  path (the save syncs inside `copy_nonblocking`, which now consumes); left alone for the minimal change.
- O3: the top-level engines' heartbeat is a different class (`maya::program::VramLive`,
  `include/maya/program/vram_live.hpp:34`, beat at :65, no stop()/atexit at all) - out of scope for this diff
  (issue #28 is the qfn engine's); the manager's call whether the same exit-path class deserves a look there.
- O4: the stray untracked root copy of `issue-28-comment-0419.md` - left as found (the `ref/` copy is the
  house location and is what the plan and the report cite).
- O5: the reviewer's run conditions - on the record, no action.

## GPU-owed list for the manager (per the run instructions; nothing in this pass touched a GPU)

1. The GPU repro on mangonel (the plan's step 3 + UPDATE 1): 2 x T4, uneven 28/12 `--layer-split`, the issue's
   settings, the two-prompt sequence, `SAGUARO_P2P_HANDOFF=1`; and the UPDATE 1 variant with
   `SAGUARO_P2P_HANDOFF` unset. The enriched "conversation snapshot copy: ... (dst=0x... src=0x... n=...)"
   line is what names the failing part: `src` in the slot's VMM spool range = part 4 (`idx_pooled`, the
   suspect); `src` in a host pool piece = parts 0-3 (reopens that analysis - send the line back). The config
   and the expected before/after lines are in REPORT-snapshot-copy-p2p.md's "Repro for the manager" section.
2. `conversation_copy_fail_quiet_test` with a device visible (should pass, not skip - the contract path; it
   skips 77 with the GPUs hidden, re-verified at this tip).
3. `conversation_snapshot_test` and `conversation_copy_streams_test` with a device (GPU lane, should pass).
4. The plan-named HIP syntax check on a ROCm host (B1's command above) and, with it, the engines/qfn HIP
   build itself.

## My run (summary)

CPU only; one test module at a time; no GPU, no engine, no CUDA/HIP test binary, no nvidia-smi. No path
outside the worktree read, listed or written (the HIP demo's `--rocm` and `TMPDIR` point inside the worktree;
the interpreter is the sanctioned `/opt/llm/saguaro/.venv/bin/python`). Relative paths only; no cd, no
`git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; no questions asked. Runs: the two N1 test modules
(above) and the HIP-syntax-check un-runnability demo - the rest of the plan-named checks (full CPU ctest,
serve suite, CUDA sm_75 build) were re-run first-hand by the reviewer at the base and are untouched by this
pass's whitespace/prose-only changes (the two rebuilt targets are the only binaries whose inputs changed).
Commits: d5c2b2853 (N1), e639a10ab (N2), this FIX-REPORT.md (named-path add past the shared info/exclude, as
the task instructs); never `git add -A`; no Co-Authored-By / Claude-Session / Assisted-by lines. Logs under
`scratch/fix28/` (`build-n1.log`, `hip_syntax_check_demo.log`, `ctest-vram-live-exit.log`,
`ctest-copy-fail-quiet.log`).