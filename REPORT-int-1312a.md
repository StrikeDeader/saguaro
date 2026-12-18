# REPORT-int-1312a - stage the 1.3.12 line: the release-tool fixes on top of 1.3.11

Run: unattended, CPU only, one request at a time. Plan: PLAN-int-1312a.md. No ref/ directory in this worktree.

## What changed

Nothing in the tree except this report. The staged content is the union of the two branches' tools diffs on
the 1.3.11-final base - 8 + 2 files under tools/ - and this run edited no code: serve/qfn_engine.py and
engines/qfn/serve/server.py untouched, no generated file touched.

## The merges (committed by the manager before this run; verified here, not redone)

- Base: refs/heads/saguaro/q1-rel-1311-final = 71b8f7b5ca ("Saguaro 1.3.11: VERSION + CHANGELOG date
  (rc4 e75d98ac94 code)") - the first parent of the first merge, as the plan names it.
- 88d44b4771 merges saguaro/q1-gate-tool-fixes-1311 (tip fedc30183d). git diff base..88d44b4771 is exactly
  the branch's 8 files: tools/release_gate.py (+476/-...), tools/qwen4/{workdir,long_answer_check,
  long_ctx_check,served_smoke,vision_smoke}.py, tools/test_release_gate.py, tools/test_qwen4_workdir.py
  (977 insertions, 57 deletions).
- e9a8f7dbc5 merges saguaro/q1-check-non-linux-links (tip b7a3aad87f). git diff 88d44b4771..e9a8f7dbc5 is
  exactly the branch's 2 files: tools/check_non_linux.py (+568/-26), tools/test_check_non_linux.py (+390).
- The two branches' file sets are disjoint, so no conflict arose and none needed resolving toward the later
  branch; neither merge carries content beyond the branches' diffs on the base (no evil-merge drift).
- The task files the branches carried - REPORT-gate-tool-fixes-1311.md, REPORT-check-non-linux-links.md,
  REVIEW-RESULT.md - were dropped by the merges (the house rule): `git ls-files` names no REPORT/REVIEW/PLAN
  task file anywhere in the tree (recursive grep, rc 1). The plan's "remove any REPORT/REVIEW/PLAN task
  files from the tree" is satisfied; nothing remained to remove.
- VERSION stays 1.3.11 (the manager bumps it at the release) - verified (VERSION file reads 1.3.11).

## Tests run (the plan's runs, one at a time, CPU only)

### 1. The tools suite

The plan's literal command `python -m unittest discover -s tools -t .` fails before running a single test on
this tree: Python 3.13's unittest requires an __init__.py in the start directory when -t differs from -s
(/usr/lib/python3.13/unittest/loader.py:280), and tools/ has never had one (0 matches in git ls-tree of the
base) - a standing tree condition, not a merge artifact. The manager's pre-run log shows the suite did run
(3067 tests), so an equivalent invocation was used here: `python -m unittest discover -s tools` (TMPDIR kept
under scratch/int1312a/tmp), which discovered the same set.

Result: **Ran 3067 tests in 651.1s - FAILED (failures=3, skipped=44)** - the manager's run's test count
exactly. Log: scratch/int1312a/tools-tests.log.

The 3 failures are all deterministic (present in the manager's run too) and all inherited - no merge
regression; the merge touched none of the files behind them (0-line diff base..HEAD for saguaro.py,
setup.py, tools/test_setup_ling.py, tools/test_setup_tui.py, tools/test_p40_sweep_disk.py,
tools/test_rename_upstream.py and the three rename tools + rename_rules.py):

1. **test_rename_upstream.RealTree.test_check_passes_over_the_worktree** and
   **test_internal_tool_check_passes_over_the_worktree**: `rename_upstream.py --check` and
   `rename_internal_maya.py --check` over the real tree both flag exactly one file -
   tools/test_check_non_linux.py, new from the merged branch. Its embedded C++ fixture names
   strata::kernels / "strata/kernels/..." on purpose (it tests the parser of that namespace), and the file
   has no entry in tools/saguaro/rename_rules.py's exception list (the rel-1311-checks block at :345-380
   documents this class and the house remedy: "The exception list, not a reword - the way every entry above
   does it"). Inherited from the check-non-linux-links branch, not created by the merge: the rename tools and
   the RealTree test are byte-identical between the branch's base (merge-base c4ab8f5ee2) and 1.3.11-final
   (rename_rules.py +34/-0 there - exception entries for other files only), the branch never ran the RealTree
   gate (its runs were its own 15 tests), and the file could not have carried an exception entry at the
   branch's base. The branch's review passed it (MERGE-WITH-NITS) without running this gate. Left unfixed:
   this is a staging plan and directs no code change. For the manager, the one-entry remedy: add an
   exception entry for tools/test_check_non_linux.py in the shape of the sibling entries
   (e.g. `("tools/test_check_non_linux.py", re.compile(r"strata::|strata/|\"strata\""))`, widened if the
   fixture's CMake/`add_executable(strata ...)` texts need it - --diff shows the full candidate set).
2. **test_setup_ling.Steps.test_model_step_checks_the_sha256**: "SystemExit not raised"
   (tools/test_setup_ling.py:310). Root cause established by reading the code: sha256_checked (saguaro.py:4849)
   remembers a verified file by size + mtime_ns and does not re-read until either changes; the test rewrites
   the file with the same size and other bytes (ling_model_step's check loop, saguaro.py:14640ff) and expects
   the second call to fail; this box's filesystem is ZFS and two back-to-back writes leave mtime_ns unchanged
   (probe this run: delta 0 ns) - the cache hits and no SystemExit is raised. Deterministic on this box
   (both runs). An environment-dependent test failure inherited from the base; the remedy (make the test
   robust to the filesystem's timestamp granularity, or set the mtime explicitly) is the manager's call.
3. Not reproduced in this run - the manager's run's other three failures (test_p40_sweep_disk's ctrl-c trap
   rc 0 vs 130, test_setup_tui's two Screen tests) are load flakes, the same class as the manager's
   serve-tests note (their re-run-alone: 2 OK in 3.9s).

The "FAIL: the on arm's mean KL ..." line early in both logs (line 126) is the switch-table tool's own
output text exercised by a passing test (its FAIL/CHECK paths, which leave the switch off - "which is what
ships anyway"); not a test failure. The manager's separate env-switch-table run passed.

### 2. check_non_linux.py against the tree - PASS (the plan's requirement)

`python tools/check_non_linux.py` over the merged tree: **rc 0**. Phase 1: 31 of 32 sources - both host
worlds compile and define the same strata:: symbols - with core/mtp.cpp named-skipped (includes ggml.h, no
third_party/llama.cpp checkout on this box; third_party/ carries beellama.cpp, exllamav3, ggml, wheels).
Phase 2: 633 entry points declared in strata/kernels/*.hpp, 555 called by the sources the builds compile,
all defined in every backend (CUDA, HIP, Metal), with kernels/cpu/pool.cpp and kernels/cpu/native_expert.cpp
named-skipped exactly as the tool documents. Log: scratch/int1312a/check-non-linux-head.log. Matches the
branch's own HEAD proof (31 of 32; 633 / 555 / all defined).

### 3. The v1.3.11-rc2 counter-proof - reproduced (the plan's requirement)

`git archive v1.3.11-rc2` (= d22dfc5ae8) into scratch/int1312a/rc2 (77 MB, kept as evidence), then
`python tools/check_non_linux.py scratch/int1312a/rc2 --defs-only`: **rc 1**, naming exactly the four
1.3.11-rc2 gaps with the branch report's caller lines - hc_p40_forget (native_dense.cpp:269), hc_p40_pack
(native_dense.cpp:546), native_q8_0_sm60_pack_exact (native_dense.cpp:636), router_plan_p40
(verify.cpp:2412) - "the Mac build would fail to link (1.3.11-rc2's break)". Log:
scratch/int1312a/check-non-linux-rc2.log. The branch's 15-test module (tools/test_check_non_linux.py, whose
fixture carries the rc2 shape) passed inside the suite run above.

### Not re-run (the plan names only the two runs above for this task)

The manager's merge-run results, recorded in MERGE-STATUS.md + scratch/merge/: configure PASS, build PASS,
ctest PASS, check_hip_compat PASS, check_pre75 PASS, env-switch-table PASS; serve-tests 2 ERRORs - the
manager re-ran them alone (2 OK in 3.9s), load-flaky, "not a regression of this merge - do not change code
for them"; tools-tests 6 failures (the 3 deterministic ones above + the 3 flakes).

## GPU tests left to the manager

None exist or are needed for this change (tools only; the check-non-linux review recorded the same). No GPU,
no engine build, no nvidia-smi was run or needed. Carried forward from the merged branches' own reports
(their files dropped by the merges, still in history at fedc30183d / b7a3aad87f):

- gate-tool-fixes-1311, four host-side verifications for the next real gate runs: (1) mangonel - the
  leftover scan clears /tmp before served-smoke, gate_stop_agents stops the supervisor's agents after the
  hold and before the unload, the tmpfs room check passes, the monitor's server starts with the cards clear;
  (2) mortar - /tmp/mortar.hold set, agents stopped, hold removed by the trap after each model step;
  (3) Paul's box with the over-allocated 2 x 512K config - the long-ctx step names both configs and runs the
  derived one (--max-context 350000 pinned in the tests); (4) any host - a mid-step SIGINT/SIGTERM leaves no
  /tmp/qwen4-*/ or /tmp/longctx-*/ session saves, the logs land in <beta>/scratch/gate-out/.
- gate-tool-fixes-1311 open questions: the provider ids are assumed to name their host (agent_stop_pids' -m
  match; check one real agent's command line per host); STEP_SAVE_MIB are planning figures, not
  measurements; the derivation keeps parallel and reduces only --max-context; the derivation reads the
  install's engine log (relies on the monitor step's load); the generated scripts import release_gate from
  the beta install (a coupling, the house idiom).
- check-non-linux-links manager list: the gdn_conv_ab_multi -O0 Mac-build link risk (no Metal source defines
  it; verify.cpp:1895 behind fuse_convab_on(); the Release build folds it away); the gate's +~3-minute
  pre-check; the stale no-compiler comment at release_gate.py:127 (a compiler-less host can now be refused by
  phase 2's textual side - intentional, clean on this tree).

## Deviations, disclosed

1. The plan says REPORT-int-1312a.md untracked; this run's task message says write and commit it - committed
   per the task message, the house pattern the rc-chain's reports followed, force-added by named path past
   the shared info/exclude (which names the file at line 1779; the exclude file itself was not read - the
   mechanism came from git's own check-ignore resolution).
2. The plan's tools-suite command fails on this tree as written (no tools/__init__.py; Python 3.13 requires
   one when -t != -s); the equivalent `discover -s tools` ran the same 3067-test suite.
3. The plan's merge step was already committed by the manager before this run (MERGE-STATUS.md, 12-18); this
   run verified it (base, order, diffs, conflict-freedom) rather than redoing it.

## Leftovers, left as found

MERGE-STATUS.md and .merge-rc (the manager's merge-run records) stay untracked - the int-p9a precedent
left them so. PLAN-int-1312a.md and opencode.json are named by the shared info/exclude. This run's scratch:
scratch/int1312a/ (tools-tests.log, check-non-linux-head.log, check-non-linux-rc2.log, TMPDIR, the rc2
archive and its check objects); the HEAD check run's objects are under scratch/check-non-linux/ (the tool's
own location, inside the worktree).

## Rules checked

None touched - no SPEC/rules file is present in this worktree (plans/ and tools/review_lint.py absent, as
the branch reviews also recorded).

## Compliance

Unattended, no questions asked; no sub-agents; worktree only, relative paths only (the one exception the
task names: /opt/llm/saguaro/.venv/bin/python for Python); no cd, no git stash, no pkill -f/pgrep -f; temp
files and command output under scratch/; the plan's runs one at a time; git add by named path only, never
git add -A; no Co-Authored-By / Claude-Session / Assisted-by lines.