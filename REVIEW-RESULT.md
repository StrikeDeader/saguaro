VERDICT: MERGE-WITH-NITS

# Review: saguaro/q1-int-1312e at fd43aa469 (+ the reviewer's 5da00c49f)

## Merges
- 5d1161873 (cuda-batch-penalties, clean): merge^1..merge equals branch base..tip for every code/test file
  (verify.hpp, verify.cpp, generate.cpp, host_sampler_test.cpp, serve/test_batch_slot_penalties.py, CHANGELOG) -
  diffs identical. REPORT-cuda-batch-penalties.md dropped; the branch's REVIEW-RESULT.md came in, out in 99a40df1b.
- 86b51d1f8 (snapshot-copy-p2p, CHANGELOG conflict): merge^1..merge brings exactly the branch's changes (merge-base
  8f4c781c2..6abe3db4e) to CMakeLists.txt, vram_live.hpp, conversation_copy.hpp, conversation_copy_fail_quiet_test.cpp,
  conversation_snapshot.cpp, vram_live_exit_test.cpp - +/- lines identical. The branch's VERSION bump is moot
  (int-1312d already 1.3.12-dev). CHANGELOG resolution: one 1.3.12 section, the Mac line, the penalties line, the #28
  line - both sides kept, no duplicate header.
- The two branches do not touch the same code (verify/generate vs conversation_copy/snapshot/vram_live): no semantic
  interaction.
- Nothing unrelated: int-1312d..HEAD touches only the files above + task files.
- VERSION untouched by int-1312e (1.3.12-dev from int-1312d).

## Cleanup commit 99a40df1b
Removes only FIX-REPORT.md, REPORT-int-1312c.md, REVIEW-RESULT.md (agent task files). No real file removed.

## Findings
- N1 (nit, fixed in 5da00c49f): CHANGELOG.md:32-37 - the #28 entry was 14 lines of engine internals (last-error slot,
  atexit, upstream #3350, test names), not plain words. Rewritten to 6 lines with the same facts the user sees
  (the three error lines, save skipped and logged, engine keeps running, exit crash fixed, log line names the copy).
  serve.test_update, serve.test_think_budget, tools test_changed/test_docs_new_engines pass after it.
- N2 (nit, manager's call): REPORT-int-1312e.md is tracked (fd43aa469), so tools/test_repo_tidy.py fails at HEAD;
  this REVIEW-RESULT.md (committed per the brief) adds a second. Both must be untracked before the rc/release.
  The report's "test_repo_tidy green" was true before fd43aa469 only.
- N3 (observation): the CHANGELOG penalties entry (CHANGELOG.md:27-31) is still somewhat technical ("penalty window",
  "the window's rows"); acceptable, could be shortened at release.
- Pre-existing, not in the diff: engines/qfn/src/core/verify.cpp:4172 unused variable 'f' warning (blame 2026-11-18).

## Tests (CPU only, NVML stub on LD_LIBRARY_PATH, CUDA_VISIBLE_DEVICES empty; logs scratch/review-1312e/)
| | int-1312e | int-1312d (temp worktree) |
|---|---|---|
| serve suite | 2074 run, 1 fail (serve.test_priority ...test_a_cancel_while_paused_leaves_the_line - load race under concurrent builds; module re-run 3/3 OK) | 2070 run, OK (skipped=24) |
| tools suite | 3067: 3019 ok, 44 skip, 4 fail | 3067: 3019 ok, 44 skip, 4 fail - same 4 |
| qfn ctest (CPU, -j1) | 132: 126 pass, 4 skip, 2 fail | 131: 125 pass, 4 skip, 2 fail - same 2 |

tools failures on both: test_rename_upstream RealTree x2, test_setup_ling sha256, test_repo_tidy (task files tracked
on both). ctest failures on both: pool_tasks_test (timeout), pool_cores_test (NUMA env). New: vram_live_exit_test
passes, host_sampler_test passes. CPU builds: rc 0, 0 warnings on both.
- CUDA sm_75 (nvcc 13.1, scratch/review-1312e/build-cuda, -j 16): generate.cpp.o, conversation_snapshot.o,
  verify.o compile rc 0; one warning, the pre-existing verify.cpp:4172.
- HIP syntax check (rocm-7.1-syntax, llama.cpp-3cf03257, gfx1201, -j 16): 91 of 91 clean, rc 0.
