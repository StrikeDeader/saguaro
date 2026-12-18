# REVIEW-RESULT.md - int-1312a review: MERGE-WITH-NITS

Verdict: **MERGE-WITH-NITS**

Read-only review of `git diff 71b8f7b5ca9b632c6e0138979977bf583a57e535..HEAD` (HEAD d87d5c2f42; 11 files: 10
under tools/ + REPORT-int-1312a.md, +2068/-83) against PLAN-int-1312a.md and REPORT-int-1312a.md, every
load-bearing claim re-verified first-hand (merge structure and diffs, line citations, the manager's logs, and
the plan's two runs re-run on this box). No code edited; REVIEW-RESULT.md the only file written.

## The staged content is sound

- **The merges are provably clean.** 88d44b4771's first parent is the base 71b8f7b5ca and its second parent is
  fedc30183d (tip of saguaro/q1-gate-tool-fixes-1311); e9a8f7dbc5's parents are 88d44b4771 and b7a3aad87f (tip
  of saguaro/q1-check-non-linux-links) - the plan's order. Each merge's diff against its first parent equals the
  branch's own tools/ diff from the merge-base c4ab8f5ee2 byte-for-byte (`git diff base..88d44b4771` ==
  `git diff c4ab8f5ee2..fedc30183d -- tools/`, 8 files +977/-57; likewise merge 2, 2 files +932/-26) - no
  evil-merge drift; the residual tip-to-merge diffs are exactly the mainline's own post-branch-point files
  (rename_rules.py, test_api_doc.py, test_glm_oracle.py, test_shards.py). The two branches' file sets are
  disjoint (verified from the merge-base file lists), so no conflict arose and the "resolve toward the later
  branch" rule needed no exercise. The branches' task files (REPORT-gate-tool-fixes-1311.md,
  REPORT-check-non-linux-links.md, REVIEW-RESULT.md) are absent from both merge trees.
- **Tools-only honoured.** serve/qfn_engine.py, engines/qfn/serve/server.py, saguaro.py, the rename tools,
  tools/saguaro/rename_rules.py, tools/test_setup_ling.py and tools/test_setup_hy4.py are all 0-line base..HEAD
  (no generated file touched, no engine/server change, no extractor owed). VERSION reads 1.3.11 (VERSION:1).
- **Locks / threads / stdout.** The diff introduces no lock (no threading/Lock/acquire anywhere in it).
  check_non_linux's two ThreadPoolExecutor pools (tools/check_non_linux.py:676, :759) run workers that return
  (path, status, detail) and print nothing - every print happens on the main thread after ex.map, and
  subprocess output is captured - so no stdout interleaving. The qwen4 step tools stay single-process and the
  generated gate blocks run sequentially.
- **Feature-OFF paths unchanged.** Engine/serve code untouched; the four step tools without --out behave as
  before (the folder is kept, the logs live in work, `where()` returns the old `work` string -
  tools/qwen4/workdir.py:64-69); the gate's steps always carry --out, so the gate path is the new one by
  design (PLAN-gate-tool-fixes-1311 item 1). The one behaviour change on a compiler-less box - check_non_linux's
  phase 2 textual side can now exit 1 where the old phase-1-only SKIP exited 0 - is the merged branch's
  intentional design, recorded by that branch's review (b7a3aad87f) and clean on this tree (my run: rc 0).
- **Tests really exercise the change.** tools/test_qwen4_workdir.py (7 tests incl. real SIGTERM/SIGINT children
  asserting exit 143/130, the folder gone, the logs copied to --out); tools/test_release_gate.py's AgentStop /
  DerivedConfig / TmpLeftovers / SaveRoom / OutDir (pure functions pinned against fake ps output, Paul's
  524288 x 2 -> 350000, a fake /tmp, the room arithmetic, and the generated scripts' orderings - the leftover
  scan before the room check, gate_stop_agents before the unload, LONGCTX_CFG resolved before the tool runs);
  tools/test_check_non_linux.py (parse units + end-to-end rc2-shape fixtures compiled with the box's compiler at
  -O2 + the real tree's textual side). The only test edits in the diff are the long-ctx pin
  `--config "$CFG"` -> `--config "$LONGCTX_CFG"` (tools/test_release_gate.py:337 - follows the new behaviour,
  the pin keeps its force) and one comment: nothing weakened, nothing turned from answered to refused.
- **No secrets, no out-of-repo paths.** The diff's only /opt mentions are the report's own compliance line and
  two fake-ps fixture strings in tools/test_release_gate.py (text, not access). The tools' /tmp and $BETA
  usage is the gate's documented host-runtime design, unchanged in kind; test temp stays inside the worktree
  (test_qwen4_workdir and test_release_gate's fixtures use ROOT/scratch; my suite run's TMPDIR was kept under
  scratch/review1312a/tmp).

## Findings

None high, none medium. Six low nits, three observations - all for the manager, none blocking.

### N1 - the tools suite is red at HEAD on the rename gate (2 tests) - inherited, the remedy is one line, the manager folds it before the release

test_rename_upstream.RealTree.test_check_passes_over_the_worktree and test_internal_tool_check_passes_over_the_worktree
fail at HEAD: both rename checks over the real tree flag exactly one file - tools/test_check_non_linux.py, new
from the merged check-non-linux-links branch (my run: scratch/review1312a/tools-tests.log:1801 and :1859; the
gate's output at :1855, "CHECK FAILED: 1 file(s) would change, e.g.: tools/test_check_non_linux.py"). The file's
embedded C++ fixture names strata::kernels / "strata/kernels/..." on purpose, and
tools/saguaro/rename_rules.py's exception list carries no entry for it (verified: 0 matches; the rel-1311-checks
comment at :345 carries the house remedy - "The exception list, not a reword"). Inherited, not merge-made: the
rename tools, the RealTree test and rename_rules.py are 0-line base..HEAD, rename_rules.py's only
merge-base..base change is +34/-0 of other files' entries (verified), the branch never ran this gate (its review
b7a3aad87f passed MERGE-WITH-NITS without it), and the file could not have carried an entry at the branch's base.
The report diagnosed it accurately and left the one-line remedy (REPORT:54-69). Not FIX-FIRST: the plan directs
no code change, the manager's own merge-run recorded the failure first (MERGE-STATUS.md;
scratch/merge/tools-tests.log:1811/:1869), and no test was edited. The manager should fold the exception entry
(the report's suggested shape, widened if the fixture's CMake texts need it) before the 1.3.12 release - the
rename gate runs in the release flow.

### N2 - test_repo_tidy fails at HEAD: the committed REPORT-int-1312a.md is a tracked task file - the instructed deviation's concrete consequence, the manager's policy call

tools/test_repo_tidy.RepoTidy.test_no_task_files_tracked (tools/test_repo_tidy.py:22) fails at HEAD:
REPORT-int-1312a.md is tracked (my run's log:1873, "Lists differ: ['REPORT-int-1312a.md'] != []"). This is the
direct consequence of the report commit - the plan's "REPORT-int-1312a.md untracked" line vs. the task message's
write-and-commit - the disclosed deviation 1 (REPORT:138-141), the house pattern the chain followed (int-1311b/c
on the manager's acceptance; 3f0bdc9dc1 ruled the identical deviation "not FIX-FIRST - substance met, untracking
belongs to the rc final commit"; int-p9a's O2 recorded test_repo_tidy flagging a committed report as "the
manager's policy call"). The report's "git ls-files names no REPORT/REVIEW/PLAN task file anywhere in the tree"
(REPORT:30-32) is true of the merge trees but false of the final HEAD because of its own commit - the report
discloses the commit but does not note this test consequence (its suite run predates the commit; the 3-failure
count was accurate then, not now). Not FIX-FIRST: the deviation was instructed by the task message and carries
the chain's explicit precedent; FIX-FIRSTing it would overrule the manager's own instruction. The manager's
call: untrack at the rc final commit, or accept the red until then. Note for the manager: at final HEAD the
suite tally is 4 failures, not the report's 3 (N1 x2 + N2 + N3).

### N3 - the report's "deterministic on this box" for the sha256-class failure does not hold: it is timing-dependent

REPORT:70-77 calls the test_setup_ling sha256 failure "Deterministic on this box (both runs)". My re-run shows
the class rotates: test_setup_ling.Steps.test_model_step_checks_the_sha256 passed this run, and instead
test_setup_hy4.Steps.test_files_in_place_are_checked_not_downloaded failed (tools/test_setup_hy4.py:322,
"SystemExit not raised by hy4_model_step") - the same mechanism: sha256_checked (saguaro.py:4849-4855) remembers
a verified file by size + mtime_ns and does not re-read until either changes; both tests rewrite a file with the
same size and other bytes and expect the second call to fail; on this box's ZFS (verified: the filesystem is zfs)
back-to-back writes can leave mtime_ns unchanged, and whether they do depends on the timestamp tick - across the
three runs the failing member rotated (manager: setup_ling; coder: setup_ling; this review: setup_hy4).
saguaro.py, tools/test_setup_ling.py and tools/test_setup_hy4.py are all 0-line base..HEAD - inherited,
environmental, not a merge regression. The report's root-cause reading is accurate and its remedy ("the
manager's call") stands; only the "deterministic" characterisation is off.

### N4 - stale line citation in the carried-forward manager item (release_gate.py:127 -> :146 / :2508 at HEAD)

REPORT:133-134 carries "the stale no-compiler comment at release_gate.py:127" - the check-non-linux-links
branch's line number, not HEAD's: at HEAD the comment ("The check SKIPs - exit 0 - on a box with no C++
compiler") sits at tools/release_gate.py:146 (module docstring) and :2508 (the generated win-step script); :127
was correct in b7a3aad87f's tree (verified), where that branch's review recorded it. The fact stands: with
phase 2 a compiler-less host can be refused by the textual side, so the comment is stale - intentional, and
clean on this tree (my run: rc 0). Report-accuracy nit on a carried-forward item; the manager's list should
cite :146/:2508.

### N5 - the "kept" NOTE is printed by two of the four step tools (cosmetic)

The "(kept: ... - no --out, or --work named)" NOTE is printed by tools/qwen4/served_smoke.py:253-255 and
tools/qwen4/vision_smoke.py:354-356 but not by tools/qwen4/long_answer_check.py:188 or
tools/qwen4/long_ctx_check.py:518 - a manual run without --out of the latter two gets no note, though their
folders are kept the same way (workdir.kept() is identical for all four; only the print differs).

### N6 - an exception before the run's try/finally leaves the step's temp dir (empty of session saves)

The four step tools install the WorkFolder before the config read/parse/write (tools/qwen4/served_smoke.py:191-192,
tools/qwen4/vision_smoke.py:277-278, tools/qwen4/long_answer_check.py:111-112,
tools/qwen4/long_ctx_check.py:332-333), and the exception-path cleanup is the run's finally - an exception before
the try (a malformed or unreadable config) leaves the temp dir behind, where tools/qwen4/workdir.py:5's "removed
on exit, on SIGINT/SIGTERM and on an exception" reads as covering it. Impact minimal and not a regression: such
a dir predates the server's start so it carries no session saves, and the gate's leftover scan
(release_gate.py's leftover_session_dirs) targets only dirs with a sessions/ folder. Previously nothing was
cleaned at all.

### I1 - no committed review of saguaro/q1-gate-tool-fixes-1311 exists in history (process note)

The branch carries its implementation commits (bb1f9b0d1e, d8a5909585, c6ac5743ad) and report (fedc30183d) but no
REVIEW-RESULT commit (verified: git log --all --grep over the whole history) - unlike its sibling, whose review
is b7a3aad87f (MERGE-WITH-NITS). The plan directed both merges and the manager committed them; this review
covers the branch's code (no blocking defect found: the pure functions are pinned, the generated blocks'
orderings pinned, the signal path tested with real children). Flagging for the record only.

### I2 - the report's carried-forward manager lists verified accurate

REPORT:113-134 matches the branches' history: gate-tool-fixes' four host-side verifications and five open
questions (fedc30183d's report, still in history), check-non-linux's three items (b7a3aad87f's review: the
gdn_conv_ab_multi -O0 Mac-build link risk, the gate's +~3-minute pre-check, the stale comment - see N4 for its
line at HEAD).

### I3 - the plan's literal tools-suite command fails on this tree (verified; deviation 2 accurate)

`python -m unittest discover -s tools -t .` fails before a test - ImportError "Start directory is not
importable" (/usr/lib/python3.13/unittest/loader.py:308); tools/ has never had an __init__.py (0 matches in
git ls-tree of the base). REPORT:142-143 is accurate; the equivalent `discover -s tools` discovered the same
3067-test set (my run's count matches the manager's and the coder's).

## Plan conformance

The plan carries no numbered items; its seven requirements, each done (nothing missing, nothing deferred by the
coder):

1. **Base rel-1311-final = 71b8f7b5ca; merge saguaro/q1-gate-tool-fixes-1311 then
   saguaro/q1-check-non-linux-links; conflicts toward the later branch** - DONE: 88d44b4771 then e9a8f7dbc5,
   parents and order verified, no conflict (file sets disjoint), no drift (above). Note: the merges were
   committed by the manager before the coder's run (REPORT's disclosed deviation 3); the coder verified the
   end state rather than redoing it - the tree state the plan binds is in place.
2. **VERSION stays 1.3.11** - DONE (VERSION:1; the manager bumps it at the release).
3. **Run the tools suite** - DONE via the disclosed equivalent invocation (the literal command fails on the
   loader on this tree, verified - I3); my re-run at HEAD: 3067 tests, 654.0s, 4 failures, 44 skips - the two
   inherited rename-gate reds (N1), one consequence of the instructed report-commit deviation (N2), one
   inherited ZFS-timing failure of the sha256-checked class (N3): none a merge regression, every file behind
   them 0-line base..HEAD or the instructed deviation itself.
4. **check_non_linux.py against the tree, must pass** - DONE: my run rc 0 (31 of 32, mtp.cpp named-skipped;
   phase 2's 633 declared / 555 referenced / all defined; pool.cpp and kernels/cpu/native_expert.cpp named-skipped
   as the tool documents). Matches REPORT:86-94.
5. **Fail on v1.3.11-rc2 per check-non-linux-links' own test** - DONE: my fresh archive of v1.3.11-rc2
   (d22dfc5ae8, VERSION reads 1.3.11-rc2) -> `--defs-only` rc 1 naming exactly hc_p40_forget
   (native_dense.cpp:269), hc_p40_pack (:546), native_q8_0_sm60_pack_exact (:636), router_plan_p40
   (verify.cpp:2412); the branch's 15-test module (tools/test_check_non_linux.py) passed inside my suite run.
6. **Remove any REPORT/REVIEW/PLAN task files from the tree** - DONE for the branches' files (none in the merge
   trees or in HEAD's git ls-files beyond the report itself); the report is tracked per the task message's
   instruction (deviation 1, house precedent) - test_repo_tidy now flags it (N2), the manager's policy call,
   untracking belonging to the rc final commit per the precedent.
7. **REPORT-int-1312a.md with merges, conflicts, test runs** - DONE: all three content pieces present and
   verified (merges/conflicts section confirmed above; the test-run section accurate except N3's
   "deterministic" characterisation and N4's stale line); committed per the task message, disclosed.

No PLAN-UPDATE or RCA is named by the plan or present in the tree.

Nothing required is missing or deferred, and no test was changed from answered to refused or weakened, so no
FIX-FIRST trigger applies: the four suite failures at HEAD are two inherited rename-gate reds (N1), one
consequence of the instructed report-commit deviation (N2), and one inherited environmental timing failure (N3)
- all flagged for the manager with the house precedent behind them (3f0bdc9dc1: the report-commit deviation
"not FIX-FIRST"; int-p9a O2: repo_tidy's flag of a committed report is "the manager's policy call"; the
manager's own MERGE-STATUS note on the load-flaky pair: "do not change code for them"). The two items the
manager should answer before the 1.3.12 release: N1 (the one-line exception entry) and N2 (the untracking at the
rc final commit, or an accepted red until then).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and tools/review_lint.py absent from this
worktree; the diff changes no SPEC rule's subject).

## The plan's runs, re-run first-hand by this review (CPU only, one at a time)

1. The literal plan command `/opt/llm/saguaro/.venv/bin/python -m unittest discover -s tools -t .`: fails before
   a test (I3). Log: scratch/review1312a/literal-cmd.log.
2. `check_non_linux.py` over the merged tree: **rc 0** - phase 1's 31 of 32 and phase 2's 633 / 555 / all
   defined, the three named skips. Log: scratch/review1312a/check-head.log.
3. The v1.3.11-rc2 counter-proof on a fresh archive of mine (`git archive v1.3.11-rc2` into
   scratch/review1312a/rc2, kept as evidence): `--defs-only` **rc 1**, exactly the four gaps with the report's
   caller lines. Log: scratch/review1312a/check-rc2.log.
4. The tools suite (the equivalent invocation `discover -s tools`, TMPDIR under scratch/review1312a/tmp):
   **Ran 3067 tests in 654.0s - FAILED (failures=4, skipped=44)** - the count and skips match the manager's and
   the coder's runs; the four failures are N1 x2 + N2 + N3 (above). The branch's 15-test module and the 7
   workdir tests passed inside the run (no FAIL lines from them); the line-126 "FAIL: the on arm's mean KL ..."
   is again the switch-table tool's own output text exercised by a passing test, not a test failure. Log:
   scratch/review1312a/tools-tests.log.

## GPU tests left to the manager

None exist or are needed for this change (tools only; nothing GPU-adjacent in the diff). This review ran no GPU,
no engine, no CUDA/HIP binary, no nvidia-smi. The branches' owed host-side verification lists are carried in
REPORT:113-134 and verified accurate (I2).

## Compliance

Unattended, no questions asked; no sub-agents; worktree only, relative paths only (the task's one exception:
/opt/llm/saguaro/.venv/bin/python for Python); no cd, no git stash, no pkill -f/pgrep -f; scratch under
scratch/review1312a/ (the rc2 archive, the four logs, TMPDIR, the full.diff copy); the plan's runs one at a
time, CPU only; no code edited; REVIEW-RESULT.md the only tracked file written and committed (named path, never
git add -A); no Co-Authored-By / Claude-Session / Assisted-by lines.