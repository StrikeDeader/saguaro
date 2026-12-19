# REPORT-int-1312e.md - the 1.3.12 integration: int-1312d + cuda-batch-penalties + snapshot-copy-p2p

Date: 2026-12-19. Role: integration run, CPU only - no GPU, no CUDA/HIP test binary run, no engine, no
nvidia-smi load; the GPU/ROCm/Metal work is listed for the manager (section 4). Base:
saguaro/q1-int-1312d = 1e0d5109e (1.3.12 so far). The plan's two scripted merges are done:
cuda-batch-penalties (merged before this run, 5d1161873) and snapshot-copy-p2p (merged here, 86b51d1f8).
VERSION 1.3.12-dev untouched; no tag (--points-at HEAD empty); no push.

## 1. The merges

**cuda-batch-penalties** (saguaro/q1-cuda-batch-penalties = c16754bdd): merged before this run as
5d1161873 (parents 1e0d5109e + c16754bdd); that merge already dropped the branch's REPORT-cuda-batch-penalties.md
(git diff c16754bdd..5d1161873: the deletion alone). Verified intact here: the merge's tree = the branch tip
minus that one file, REVIEW-RESULT.md the branch's review (dropped by the task-file commit below).

**snapshot-copy-p2p** (saguaro/q1-snapshot-copy-p2p = 6abe3db4e): merged here as 86b51d1f8
(--no-ff, parents 5d1161873 + 6abe3db4e, merge-base 8f4c781c2). Three conflicts, all resolved:

* **CHANGELOG.md** (both sides added the "### Saguaro 1.3.12 (unreleased)" section): kept both sides'
  intent - ONE 1.3.12 section (grep -c at HEAD: 1) with three bullets: the base's Mac sampling line,
  the NVIDIA/AMD penalties line (cuda-batch's, 71ce0a0bd) and the issue #28 line (the branch's).
  The plan's "a line each for the two fixes (measured claims only)" holds: each fix has its own line,
  the lines are the branches' own as reviewed on their branches, none rewritten (the #28 line says the
  copy itself still fails on the rig - the measured, honest claim; the penalties line's byte-identity
  claim is by construction, the greedy-no-penalty continue, as the cuda-batch review verified).
* **FIX-REPORT.md** (add/add) and **REVIEW-RESULT.md** (both modified): task files - the branch's versions
  refused, HEAD's kept through the merge, dropped by the task-file commit below (the plan's "drop branch
  task files").
* **REPORT-snapshot-copy-p2p.md** (the branch's new task file): dropped in the merge resolution
  (git rm -f by name; the content read for this report and saved at scratch/int1312e/).

Auto-merged and verified: engines/qfn/CMakeLists.txt (both sides' hunks present at HEAD - the branch's
conversation_copy_fail_quiet_test :1855 and vram_live_exit_test :2022, HEAD's host_sampler_test :2106);
VERSION (both sides 1.3.12-dev, identical, no conflict); the branch's five code files byte-identical to
the branch tip (git diff 6abe3db4e over vram_live.hpp, conversation_copy.hpp, conversation_snapshot.cpp,
the two new test files: empty). No code file was modified by both branches - the branches' code footprints
are disjoint (the merge-base 8f4c781c2 predates the mac-sampling merge, and the branch simply does not
carry those files' later changes, so the 3-way merge keeps HEAD's side of them untouched).

**99a40df1b - the task files out** (the plan's step): git rm FIX-REPORT.md (int-1312d's fix pass),
REPORT-int-1312c.md, REVIEW-RESULT.md (the cuda-batch review the earlier merge kept). After it,
git ls-files names no agent task file (the test_repo_tidy regex, tools/test_repo_tidy.py:12, matches
nothing tracked), so the tools suite's known-failure set is the plan's - and test_repo_tidy did pass in
the run below (the int-1312c aa8bf31cd0 precedent, "drop the previous line's task files from the tree").
MERGE-STATUS.md and .merge-rc left untracked as found (the int-1312c precedent).

## 2. Files changed (this run: 5d1161873..HEAD)

* CHANGELOG.md (+14 - the #28 bullet under the existing 1.3.12 section).
* engines/qfn/CMakeLists.txt (+16 - the two new test targets, auto-merged).
* engines/qfn/include/strata/program/vram_live.hpp (+6 - the atexit stop of the VRAM heartbeat).
* engines/qfn/src/core/conversation_copy.hpp (+15 - copy_nonblocking's report-and-clear).
* engines/qfn/src/core/conversation_snapshot.cpp (+4 - the enriched failure line, dst/src/n).
* engines/qfn/src/core/conversation_copy_fail_quiet_test.cpp (+41, new - GPU lane, skip 77 without a device).
* engines/qfn/src/program/vram_live_exit_test.cpp (+77, new - CPU, the exit-under-ticking-heartbeat pin).
* Removed: FIX-REPORT.md, REPORT-int-1312c.md, REVIEW-RESULT.md (the task files, 99a40df1b).
* Whole line vs the int-1312d tip (1e0d5109e..HEAD): 15 files, +418/-529 - the cuda-batch code
  (verify.hpp +18, verify.cpp +49, generate.cpp +8, host_sampler_test.cpp +95,
  serve/test_batch_slot_penalties.py +96) plus the above plus the CHANGELOG and the removals.
* Generated files 0-line across 1e0d5109e..HEAD: serve/qfn_engine.py, engines/qfn/serve/, serve/server.py,
  serve/env_switches.py (the diff over them is empty; the env table's --check below).
* serve/qfn_engine.py edited never by hand (its header declares it the source; the extraction flow has no
  referent in this tree, as every record on this line discloses); engines/qfn/serve/server.py untouched.

## 3. The runs (all CPU only, one at a time; logs scratch/int1312e/)

The NVML stub (scratch/nvml-stub/libnvidia-ml.so.1, rebuilt for this run): a valid ELF shared object
(gcc -shared) with zero NVML symbols (file + nm -D: 0), and _open_nvml() verified first-hand to load it
with every one of its 22 declared symbols missing (serve/telemetry.py) - every reader child on the
no-driver path, no real NVML call anywhere. TMPDIR under scratch for every run.

* **The serve suite** (the plan's, backgrounded the house way: setsid nohup, discover -s serve -t . -v,
  LD_LIBRARY_PATH the stub; launch load ~20/40): **Ran 2074 tests in 683.8 s - OK (skipped=24), rc 0,
  zero FAIL/ERROR** (scratch/int1312e/serve-tests.log). 2074 = the base's 2070 plus the cuda-batch
  branch's 4 new pins - serve.test_batch_slot_penalties' four tests all in the log. The 1551
  ResourceWarning lines are the pre-existing cosmetic noise (the int-1312c record's 1545 class). Post-run
  plain ps (read-only, nothing signalled): no process of this worktree survived.
* **The tools suite** (the plan's tools/run_tests.py on the sanctioned venv python): **3067 tests in
  731.2 s - 3017 ok, 44 skipped, 6 failed** (scratch/int1312e/tools-tests.log). The 6:
  - the plan's known base failures: **test_rename_upstream.RealTree x2** (test_check_passes_over_the_worktree,
    test_internal_tool_check_passes_over_the_worktree) - the inherited int-1312a N1 rename-gate class
    (the strata::kernels exception-list entry), 0-line under tools/ on this line.
  - the four house-recorded flake classes, all load-dependent, the box at load ~20-35 through both suite
    runs (the int-1312d review's "known setup_tui/p40/sha256/screen flake classes"; they fired here as the
    manager's own runs have seen them): **test_setup_tui.Screen x2** (the screen/ctrl-c teardown),
    **test_p40_sweep_disk** (the ctrl-c trap, "0 != 130 : NOT-REACHED"), **test_setup_ling** (the sha256
    cache class, "SystemExit not raised" - the int-1312a N3 size+mtime_ns memory on this box's ZFS).
    None is a new failure from the merge (0-line under tools/; the merge touched serve/ and engines/qfn/ only).
  - **test_repo_tidy passed** - the task-file drop's effect; the plan's known-failure set holds.
  - The one "FAIL:" line at :78 ("the on arm's mean KL ...") is a check tool's stdout, not a test failure
    (the int-1312c record's line-126 shape). The suite's only nvidia-smi contact is test_alloc_recovery's
    import-time read-only capability probe (the house record: read-only, no GPU load; the test skips here).
* **The engine's CPU build + ctest** (the plan's): cmake -S engines/qfn -B scratch/build-cpu
  -DSAGUARO_BUILD_TESTS=ON (CUDA/HIP off by default). The CPU build builds strata_spec, strata_kernels_cpu,
  ggml and the 132 registered tests; the GPU runtime - strata_core/strata_engine/strata, which carry
  verify.cpp, generate.cpp and conversation_snapshot.cpp (CMakeLists.txt:660/:924/:1170) - exists only
  under SAGUARO_ENABLE_CUDA/HIP, so the merged GPU-side code is not compiled by a CPU-only build (section
  4 item 1). **Build rc 0, zero errors, zero warnings**; the merged tree's CPU-side test binaries built
  (vram_live_exit_test, host_sampler_test). **ctest serial (-j1): 98% - 126 passed, 4 skipped by design
  (expert_multi_test, native_hadamard_test, tq_cpu_parity, tq_cpu_parity_avx2), 2 failed out of 132,
  217.3 s** (scratch/int1312e/ctest-cpu.log):
  - **pool_tasks_test** (Timeout 180.15 s) and **pool_cores_test** (the NUMA topology assertion, "the
    workers sit on the topology's cores, in its order" on this box's 2-node/40-processor topology) - two
    of the three documented environment failures the house record names (the third, platform_memory_test's
    mlock ulimit, passed here - the environment's state; the code is 0-line under both). The new
    **vram_live_exit_test passed (1.31 s)** and **host_sampler_test passed (2.09 s)**.
* **gen_env_switch_table --check**: rc 0 (the branch is 0-line on serve/env_switches.py; the base's
  SAGUARO_SPEC_GUMBEL entry intact).

Not run, by the plan's own naming: the CUDA build (no nvcc on this run's PATH - section 4 item 1),
check_non_linux, host_sampler_test standalone (it ran inside the ctest above), any GPU-lane test.

## 4. GPU / manager list (nothing run here, by instruction)

1. **The CUDA sm_75 build of the merged tree** (build only, never run): nvcc is not on this run's PATH and
   the plan names the CPU build only. Each branch compiled its own side (the cuda-batch review's coherence
   check; the snapshot-copy branch's CUDA sm_75 build compiles all three of its sources - the round-5
   review), and no file was modified by both branches (the one both-side file, engines/qfn/CMakeLists.txt,
   auto-merged with both hunks verified), but the combined tree has not been compiled with CUDA in this
   run. The house configure shape: cmake -S engines/qfn -B build -DSAGUARO_ENABLE_CUDA=ON
   -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_BUILD_TESTS=ON.
2. **The cuda-batch plan's two mangonel checks**: greedy byte-identical vs v1.3.11 on mangonel (one load,
   the same prompts - expected by construction, the greedy-no-penalty continue), and the looping-prompt A/B
   with repetition_penalty 1.5 showing the output changes (the change's live proof on a card).
3. **The snapshot-copy repro on mangonel** (the branch report's section, saved at
   scratch/int1312e/REPORT-snapshot-copy-p2p-branch-copy.md): the issue's config (2 x T4, uneven 28/12
   --layer-split, SAGUARO_P2P_HANDOFF=1, elastic slots + give, --batch 1, the issue's model), the
   UPDATE 1 variant with SAGUARO_P2P_HANDOFF unset; read the enriched dst/src/n line - src in the slot's
   VMM spool range = part 4 (idx_pooled, the suspect), src in a host pool piece = parts 0-3. The branch's
   owed HIP syntax check is CLOSED (the manager ran it on mangonel, 91/91 clean for gfx1201 - the branch
   FIX-REPORT's B1 closure, in git history).
4. **The GPU-lane tests with a device**: conversation_copy_fail_quiet_test (the contract path; should
   pass, not skip), conversation_snapshot_test, conversation_copy_streams_test; the eight named sampler
   parity tests from the 114-entry libcudart/libcuda-linking ctest list (sampler_parity,
   sampler_parity_one_block, sampler_parity_old, verify_parity, verify_batch_parity, spec_verify_parity,
   batch_rows_parity, decode_cluster_parity - verify_batch_parity/batch_rows_parity cover the batch row
   path the penalties change touches); the full GPU ctest class.
5. **The Metal build + the Mac live-checks**: verify.hpp's member moved out of the Metal guard (Metal's
   behaviour unchanged - it consumed slot_hist_ exactly as before - but the Metal build has not been
   compiled since, and no Mac exists on this line).
6. **A serve-suite run without the NVML stub**, if the manager wants one (every run on this line is
   stubbed, so no reader child touched a card).
7. **The rc-final untracking of REPORT-int-1312e.md**: committed per the task message against the house
   untracked pattern (the shared info/exclude names it; force-added by named path) - the disclosed
   deviation; at the final HEAD test_repo_tidy will name this file, the remedy one git rm --cached at
   rc-final, the manager's policy call per the three-line precedent (int-1312a N2, int-1312b item 6,
   serve-child-exit-hang N2).
8. **The inherited rename-gate fold** before the release gate: the strata::kernels exception-list entry
   in tools/saguaro/rename_rules.py (the known x2; the house remedy is the entry, not a reword).

## 5. Open questions

1. **The #28 copy's root cause** (which part, why "invalid argument"): the manager's GPU run with the
   enriched line answers it; the branch deliberately did not add a speculative avoidance (a retry could
   escalate a clean failure to a sticky fault). Carried follow-ups (the branch's disclosures): the
   queued-copy paths (copy_stream_done, narrow_sync, order_after_queued) still return sync errors without
   consuming the slot - not the field path; the maya::program::VramLive sibling (include/maya/program/
   vram_live.hpp, no stop/atexit) out of scope, flagged like the UPDATE_EXIT sibling precedent.
2. **The slot_hist_ lifetime on CUDA** (the cuda-batch review's N2): verified safe by tracing every
   reader/writer (the ids change only where no window is in flight); the belt-and-braces copy option
   (set_slot_history copying the tail, one 16 KiB memcpy per slot per window) is the manager's call.
   The per-row all scratch vector (N1) stands for both backends - not a one-liner.
3. **The tools suite's four flake-class failures**: for the flake ledger, the load conditions on record
   (launch load ~20/40, the box shared). The ple_reader_selftest flake the cuda-batch review recorded
   (its O2) did not fire here.
4. **The CPU build's coverage gap** (section 3): the CPU-only build does not compile verify.cpp /
   generate.cpp / conversation_snapshot.cpp (the GPU runtime libraries); the merged GPU-side code rests
   on each branch's own CUDA-build record and the disjoint-footprint merge argument until item 4.1 runs.

## 6. Run discipline

CPU only throughout: no GPU, no CUDA/HIP test binary run, no engine, no nvidia-smi load (the one
import-time read-only capability probe inside the plan-named tools suite, the house-recorded class);
no CUDA build (no nvcc on PATH). No path outside the worktree read, listed or written, except the
sanctioned /opt/llm/saguaro/.venv/bin/python (executed, never listed). Worktree only; relative paths;
scratch/ for every log, the NVML stub and the build tree (scratch/build-cpu, gitignored); the plan's
named runs one at a time; named-path commits, never git add -A; no git stash, no pkill -f/pgrep -f;
no sub-agents; no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines; no tag,
no push. Logs: scratch/int1312e/ (serve-tests.log, tools-tests.log, build-cpu.log, ctest-cpu.log, the
two branch-report copies).