# REVIEW-RESULT.md - snapshot-copy-p2p (issue #28), re-review of git diff 8f4c781c2e3af615ab8f5013d5c703c2071178fb..HEAD

FIX-FIRST - one ground, B1 below, unchanged from the prior review (75300eee4): the plan-named HIP syntax check
(the Verify line, PLAN-snapshot-copy-p2p.md:20) is still not run. The fix pass verified its un-runnability in this
worktree first-hand and left it manager-owed with its exact command (FIX-REPORT.md B1, b41406b91) - I re-verified
that disposition first-hand - but the brief's binding rule is what it is: a required item missing or deferred by
the coder is FIX-FIRST, never MERGE / MERGE-WITH-NITS, whatever the reason given. The fix pass's handling is the
house flow for this exact ground (d611caace, 8b40c66b4, and p4-unit-13's rounds 3/4/13 returned FIX-FIRST again
after each FIX-REPORT round); a further coder round cannot run the check on a host without ROCm, so the ground
goes to the manager with the command recorded below - it is not new work for the coder. Everything else is clean:
no high or medium finding, the prior review's two nits are fixed and verified (N1 d5c2b2853, N2 e639a10ab), no new
finding. Scope: the five commits d8e3814c3 (the fixes) + 75300eee4 (the prior review) + d5c2b2853 / e639a10ab /
b41406b91 (the fix pass) against PLAN-snapshot-copy-p2p.md (the plan of record: items 1-3, UPDATE 1, RULE D-054 -
PLAN-UPDATE-1 differs from it only by the D-054 paragraph, PLAN-UPDATE-D054 is byte-identical; the numbered items
and UPDATE 1 are present in all three), REPORT-snapshot-copy-p2p.md and FIX-REPORT.md. The delta since the prior
review is whitespace-only in the two test files plus report prose (git diff 75300eee4..HEAD: two one-line test
diffs, FIX-REPORT.md new, REPORT tracked) - no code change, re-verified hunk by hunk.

## The FIX-FIRST ground (unchanged; the fix pass's disposition endorsed)

B1 (required item not run - the plan's Verify line): "HIP syntax check" (PLAN:20). Status at this tip: not run,
manager-owed. The coder deferred it (REPORT:177-181, no ROCm on this host); the fix pass verified the
un-runnability first-hand and left the exact command (FIX-REPORT.md:10-60). I re-verified every leg of that
disposition first-hand, inside the worktree:

- The tool drives ROCm's clang at its own first gate: tools/hip_syntax_check.py:94 (`clang = rocm / "llvm" / "bin"
  / "clang++"`), FileNotFoundError raised at :97 when absent; `--rocm` defaults to SAGUARO_HIP_SYNTAX_ROCM /
  ROCM_PATH / /opt/rocm (:118) - printenv-checked, neither env var is set in this shell. The second prerequisite
  `--ggml` defaults to third_party/llama.cpp (:95, checked at :98-99) - third_party/ holds beellama.cpp, exllamav3,
  ggml, wheels; no llama.cpp; it is gitignored (.gitignore:34) and setup.py-fetched at LLAMA_CPP_COMMIT
  3cf03257f2... (setup.py:30-31, get_llama_cpp() at :773-775) - absent here. No ROCm tree is in-tree (no tracked
  llvm/bin/clang* or clang-20* path; the fix pass's in-worktree demo log stands at scratch/fix28/hip_syntax_check_demo.log).
  I did not re-run the demo (the gates are above the tempdir use and read directly; the fix pass's log is from this
  worktree) - the un-runnability holds on the code read alone.
- The check is not a GPU test either (it runs no binary and no GPU - -fsyntax-only), so my run instructions'
  GPU-owed clause does not cover it; it is simply unrunnable on this host, which is exactly the situation the
  brief's rule covers. The p4-unit-13 precedent is on point and consistent: FIX-FIRST on this same ground with
  this same brief text, round after round (5cdb514a3, 3eda7e441, df67c8a23, 5a933fd36's words: "a thirteenth coder
  round cannot resolve a scope decision"), each FIX-REPORT round the accepted disposition.
- Risk evidence for the manager (re-verified first-hand here; low risk, but the rule does not weigh risk): the
  diff's only new CUDA API name is cudaGetLastError - zero occurrences in conversation_copy.hpp at the base
  (counted via git show), three at HEAD - and it is already mapped for the qfn HIP build (engines/qfn/include/
  strata/platform/hip_compat/strata_hip.h:83, `#define cudaGetLastError hipGetLastError`) and used across the
  codebase; std::atexit (<cstdlib>) and std::snprintf (<cstdio>) are standard with the headers already included;
  the CUDA sm_75 build compiles all three changed sources (my incremental build at this tip is a complete no-op,
  scratch/review28-round2/build-incremental.log). tools/test_hip_compat.py (the name-mapping scanner, "No ROCm or
  GPU needed", tools/test_hip_compat.py:3) is runnable on any CPU host but is not the plan's named check and was
  not run here, under the same bounds.
- Manager-owed command (on a ROCm host; the tool's default scope is the top-level src/*.cu, so the engines/qfn
  files must be passed explicitly), per FIX-REPORT.md:38-48:

      python tools/hip_syntax_check.py --rocm <rocm-install> --ggml third_party/llama.cpp \
          engines/qfn/src/core/conversation_copy.hpp \
          engines/qfn/include/strata/program/vram_live.hpp \
          engines/qfn/src/core/conversation_snapshot.cpp

  and/or the engines/qfn HIP build itself (option SAGUARO_ENABLE_HIP at engines/qfn/CMakeLists.txt:102,
  find_package(hip REQUIRED) at :334; cmake/hip_backend.cmake:101 find_package(hip CONFIG REQUIRED) - both line
  numbers re-verified). The citation check above found no inaccuracy in the FIX-REPORT.

No further coder action is required or possible for B1 on this host; the ground is recorded for the manager.

## Findings

High: none. Medium: none.

The prior review's N1 and N2 are FIXED and verified:

- N1 (d5c2b2853): both new test files now end with a trailing newline - the diff since 75300eee4 re-adds each
  last line identically with the "\ No newline" marker cleared; no code byte changed (hunk read). Both targets
  are current in the CUDA sm_75 build dir (my incremental build at this tip is a no-op, 0 Building/Linking lines).
- N2 (e639a10ab): the REPORT's Step-1 figures (REPORT:35-42) now derive every part from one cell count, and I
  re-verified each against the code: cells = 4004 (the page rounding at conversation_snapshot.cpp:91, page_size 4
  from qsa.hpp:112-120's qsa_real_shapes); K/V 4004 x 512 B/cell = 2,050,048 B each (n_head_kv 2 x head_dim 256
  at int8's 1 B, the product at :107); scales 4004 x 16 B/cell = 64,064 B each (:108-109 - the old 64,128 =
  4008 x 16 is gone); idx_pooled (4001/4 + 1) = 1001 rows x 512 B = 512,512 B (:96, :110); the kept-count (4005,
  ref/issue-28-comment-0419.md:229, slot_units at slot_sizing.hpp:43-45 keeps cells/idx_block + 2) and GGUF-
  geometry caveats are said. The arithmetic reconciles and the conclusion it carries is unchanged: every part is
  below the 4 MiB threaded threshold, so all five fall to transfer() -> copy_nonblocking.

No new finding. Observations carried unchanged from the prior review (O1-O5) stand - see below; the fix pass's
dispositions of O2-O5 (FIX-REPORT.md:92-102) are correct as far as they go.

## What I verified first-hand at this tip (file:line)

The three fixes (all in d8e3814c3, code unchanged since):

1. conversation_copy.hpp copy_nonblocking (:126-148): every failure return consumes the thread's last-error slot -
   stream-creation/enqueue failure at :134-141 (`(void) cudaGetLastError(); return e;`), sync failure at :146
   (`if (e != cudaSuccess) (void) cudaGetLastError();`). Success paths carry no new call (byte-identical to base);
   the queued success path returns before sync exactly as before. progress_beat between sync and the clear is a
   bare relaxed fetch_add (progress.hpp:73) - no CUDA call, no lock, cannot re-dirty the slot. The test-failure
   injection path (:127-130, SAGUARO_TEST_COPY_FAIL_AT) is unchanged and sets no CUDA error, so its early return
   needs no consume. All three callers report the returned error as a string and never re-read the slot after a
   failure (conversation_state.cpp:63-70, conversation_snapshot.cpp:250-256, :469-470) - re-read at this tip.
   Sticky errors are untouched by the consume (the comment at :138-139 is accurate). House precedents re-verified
   by subject: 52acea3f5 (#3350, "a checkpoint whose copy runs out of memory is skipped, it no longer ends the
   engine") and de7ba1407 (#5636, "an error an earlier call left pending is said and cleared").
2. vram_live.hpp beat() (:65-82): std::atexit(&stop) at :72, before the thread starts. The LIFO argument holds:
   atexit handlers and static destructors share one reverse-order stack; the field's static (generate.cpp:16479)
   is constructed before beat() is called (:16480), so stop() runs before that static is destroyed on every exit
   path, including check()'s exit(1) (kv_stream.cu:16-22, re-read). stop() is idempotent and bounded (:85-89:
   flag + wait <= 3 s for an in-flight fn); the explicit teardown stop (generate.cpp:30453-30454) is unchanged,
   and a later atexit stop is a no-op. The beat's tick protocol (running() counted before the flag is read,
   :76-79) means no fn can start after stop() returns. The other beat() caller - the RAM-pressure monitor
   (generate.cpp:16344) - registers its own atexit stop earlier in the LIFO order, but its fn touches nothing
   destroyable (/proc reads, host-memory queries, atomics, stdio - :16344-16350 re-read), so its later stop is
   harmless. beat() is only ever called at runtime (the two generate.cpp sites + the new test), never from static
   init, so the registration order cannot invert.
3. conversation_snapshot.cpp transfer() (:239-256): the failure line appends " (dst=%p src=%p n=%zu)" (:252-254);
   <cstdio> included (:20); the 160-byte buffer is ample. No test or doc pins the old message shape - grepped
   again at this tip: "conversation snapshot copy" appears only at the construction site and in the issue logs
   (ref/issue-28.md:19, ref/issue-28-comment-0419.md:6/:247/:275/:292).

The exit chain (REPORT Step 2) re-verified end to end at this tip: copy fails -> error left in the slot (pre-fix)
-> persist_slot's return ignored by design (generate.cpp:25179, `(void) persist_slot(j, false, {}, false, "it gives
its VRAM to another conversation", true)`) -> session_slot_fit + session_zero per stage under the stage's card
(:25194-25201, OnDevice at :25197) -> kv_stream reset -> check()'s cudaGetLastError finds the stale error ->
prints and exit(1) (kv_stream.cu:16-22). The failed save is logged, not silent: generate.cpp:20500/:20518
("slot %d's conversation not saved (%s)") - which now carries the enriched suffix. The SIGABRT mechanism
(beat vs statics at exit; the normal teardown's stop() was the only thing that ordered them before) and the
REPORT's correction of UPDATE 1's hypothesis (tick()'s one caller, generate.cpp:16506 - re-read) verified.

Step 1's diagnosis holds as far as static analysis allows (the prior review's verification stands; the code is
unchanged): the error string is built at exactly one place (conversation_snapshot.cpp:254); the suspect part 4's
source is the slot's VMM spool range (layer.cpp:3452, `spool->range.base() + spool->arr[rows_idx].off` - re-read)
while parts 0-3 read the host pool's 2 MiB-aligned registered pieces (layer.cpp:847-852 alignment, :1286-1293
cudaHostRegister Portable|Mapped - re-read); the bisect's two "passes" mean "no save ran" (SAGUARO_ELASTIC_SLOTS=0
-> no elastic cells -> no give-save candidate; --conversation-cache-mib 0 -> persist_slot returns true at once,
generate.cpp:20449 - re-read; elastic mode: SAGUARO_ELASTIC_SLOTS=1 is mode 2 on CUDA, only the literal "lean" is
mode 1, :303-315 - re-read); the incidental clear in host_unpin_locked (layer.cpp:898) never fires on this path.
The report states its own caveat plainly (REPORT:85-91): the rejection is not provable from static analysis and
the manager's GPU run with the enriched line is what names the part - the plan itself scopes the GPU work to the
manager ("No GPU here - write the repro for the manager", PLAN:17-19), so this is not a missing item.

Tests exercise the change, re-read in full at this tip: vram_live_exit_test (CMakeLists.txt:2022-2026, CPU,
TIMEOUT 60, outside the CUDA/HIP gate) forks a child whose beat fn ticks, sleeps 300 ms in flight, ticks again
(the vector<string> assignment at the field's crash site), prints FN-COMPLETED, and the child takes exit(1); with
the fix atexit's stop() waits for the in-flight fn (the marker lands before teardown, exit code 1); without it the
process ends before the fn wakes and the marker check fails - discrimination is real, not a stub.
conversation_copy_fail_quiet_test (CMakeLists.txt:1855-1859, GPU lane, SKIP_RETURN_CODE 77, TIMEOUT 120) pins the
contract directly: a copy of a pointer that is neither host nor device memory (0xdeadbeef000) fails synchronously
(split_copy.hpp:23-36 returns cudaMemcpyAsync's error - the field's error class) and a later cudaGetLastError()
reads clean; it skips (77) without a device (the latched cudaErrorNoDevice cannot be cleared - measured on CUDA
13.1 per the report; the skip path consumes the latch anyway). The existing modules covering the changed paths
pass with GPUs hidden (below). No existing test was changed from answered to refused and no assertion was
weakened - the diff is purely additive on the test side (two new files, two CMake blocks).

Feature-OFF / byte-identical paths: the success paths of all three changed sites are unchanged (no new call on any
success path; beat() unchanged unless called; the CMake additions are new targets only). With the feature off
(SAGUARO_ELASTIC_SLOTS=0 or --conversation-cache-mib 0) the give-save never runs and nothing in the diff is
reached beyond the (unchanged) success paths. Locks: no new locks, no nested acquire of a non-reentrant lock (the
consume is a CUDA call; stop() is atomics-only). Threads/stdout: no new thread, no new stdout surface - the
failure message is the same single stderr fprintf on the serve thread (generate.cpp:20518) with a longer string.

Generated files: serve/qfn_engine.py, engines/qfn/serve/, tools/saguaro/, wire/, tuning/ are 0-line across the
whole range (path-limited diff --stat, re-run); qfn_engine.py declares itself the source ("This file is the
source: edit it directly.", qfn_engine.py:2-3) and the generator pair is absent from this tree
(tools/saguaro/extract_qfn_engine.py does not exist), so there is nothing to regenerate - the change is entirely
engines/qfn C++ plus CHANGELOG/VERSION.

CHANGELOG/VERSION: CHANGELOG.md:22-38 adds "### Saguaro 1.3.12 (unreleased)" crediting issue #28 (the plan's
"CHANGELOG line under 1.3.12 (credit issue #28)", PLAN:21); the section did not exist at the base, and creating it
follows the ad8b6a851 precedent exactly - re-verified first-hand: that commit's message names the same pattern
(section created, VERSION moved to -dev, the gate pins the top heading to VERSION, "the release owner's VERSION +
CHANGELOG commit owns the final number"), and it moved VERSION 1.3.9 -> 1.3.11-dev the same way. VERSION:1 is
1.3.12-dev; the gate serve/test_update.py:112-119 (re-read: VERSION split("-")[0] must equal the CHANGELOG's top
heading) passes - it ran inside my serve-suite run below.

No secrets, no out-of-repo paths in the diff's code (scanned all added lines across the range: the only
pointer-like literal is the test's deliberate 0xdeadbeef000 bad pointer; the only /opt/ mentions are the
sanctioned venv interpreter and the absent /opt/rocm, both in report prose; no credential patterns); no
debug/TODO leftovers in the added lines; the five commits carry no Co-Authored-By / Claude-Session / Assisted-by
lines (trailers grepped over the whole range), and the branch has no upstream (not pushed - as far as the
worktree shows).

## Plan conformance (binding)

Every item the PLAN (and the PLAN-UPDATE copies, which carry the same numbered items and UPDATE 1; D054 adds the
RULE line) requires, with status at this tip:

1. Item 1 - read the save path, name the faulting copy with file:line (PLAN:11-14) + UPDATE 1's cache-save
   redirect (PLAN:27-30): DONE (d8e3814c3; REPORT Step 1). The error's single construction site is named
   (conversation_snapshot.cpp:252-256), the full save chain traced, the suspect part named with file:line (part 4,
   idx_pooled; src = layer.cpp:3452, the VMM spool range), every alternative ruled out with evidence, and UPDATE 1's
   "which buffer of which card" answered. The final root-cause confirmation needs the GPU run the plan itself
   assigns to the manager (PLAN:17-19) - the repro's enriched dst/src/n line is what names it. Not missing: the
   plan scopes the GPU work out of this box, and the report is explicit about what static analysis can and cannot
   prove (REPORT:85-91).
2. Item 2 - why a failed save ends the engine; a failed save must leave the conversation unsaved and the engine
   running (PLAN:15-16) + UPDATE 1's SIGABRT "find and fix that too" (PLAN:30-33): DONE. The exit chain is
   identified (stale last-error -> vram_reclaim ignores persist_slot's return -> session_zero -> kv_stream check()
   -> exit(1)) and fixed (the consume, conversation_copy.hpp:134-146); the SIGABRT is identified (beat vs statics
   at exit) and fixed (atexit stop, vram_live.hpp:72); the skip-and-log path exists and is logged
   (generate.cpp:20500/20518). UPDATE 1's frames-vs-hypothesis correction is verified against the code.
3. Item 3 - fix both with the smallest change; CPU tests; the manager repro with the issue's settings and expected
   lines before/after (PLAN:17-19) + UPDATE 1's repro variant with P2P_HANDOFF unset (PLAN:33-34): DONE. Three
   minimal fixes; two new tests (one CPU passing here, one GPU-lane listed for the manager); the repro is in the
   REPORT (config, sequence, expected before/after lines, the UPDATE 1 variant) with the interpretation guide for
   the enriched line.
4. Verify: CPU ctest (PLAN:20): DONE. The coder's full run (296 tests, 83 failures, all environmental) and the
   prior review's full re-run (failure set identical by name, causes confirmed from LastTest.log) stand; since
   then the only C++ delta is the two trailing newlines (both modules re-run by me below), so I did not re-run the
   full 296 at this tip. The diff-relevant modules re-run one at a time at this tip, GPUs hidden (CUDA_VISIBLE_DEVICES=-1):
   vram_live_exit_test pass (1.31 s), conversation_split_failure_test pass (real checks: allocation-failure cases
   preserved per stage, not vacuous - source re-read), conversation_host_copy_test pass (0.69 s),
   conversation_validation_test pass (0.89 s), slot_sizing_test pass, session_save_reclaim_test pass,
   conversation_cache_publication_test pass (0.19 s), device_error_test pass; conversation_copy_fail_quiet_test,
   conversation_snapshot_test, conversation_copy_streams_test skip (77) as designed. 8 pass, 3 skip-77.
5. Verify: serve suite (PLAN:20): DONE and re-verified at this tip - my backgrounded NVML-stubbed run (the stub
   re-verified an ELF directory with zero nvml symbols, so every reader child takes the no-driver path;
   CUDA_VISIBLE_DEVICES=-1): "Ran 2070 tests in 692.976s / OK (skipped=24)", zero FAIL/ERROR (scratch/review28-round2/serve-suite.log)
   - identical to the coder's (2070 OK skipped=24) and the prior review's (2070 OK skipped=24, 719.9 s); the
   version gate ran inside it.
6. Verify: CUDA sm_75 build of saguaro-qfn with nvcc 13.1 (PLAN:20): DONE and re-verified - the build directory's
   cache matches the plan's flags (CMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc, CMAKE_CUDA_ARCHITECTURES=75,
   SAGUARO_BUILD_TESTS/BUILD_CONVERSATION_TESTS ON), and my incremental build at this tip is a complete no-op
   (0 Building/Linking lines, scratch/review28-round2/build-incremental.log) - every target including the engine
   links; the engine binary was built, never run (by me or, per the REPORT, by the coder).
7. Verify: HIP syntax check (PLAN:20): MISSING / NOT RUN - the sole FIX-FIRST ground (B1 above). Verified
   unrunnable on this host first-hand (the tool's gates, the absent prerequisites); the fix pass left it
   manager-owed with the exact command; endorsed here.
8. CHANGELOG line under 1.3.12, credit issue #28 (PLAN:21): DONE (CHANGELOG.md:22-38; the section created per the
   ad8b6a851 precedent, re-verified; the gate passes).
9. REPORT-snapshot-copy-p2p.md (PLAN:21): DONE - present, tracked (force-added at e639a10ab per the task's
   commit-each-fix instruction and the 49ec0f320 precedent; its claims are the ones verified above). FIX-REPORT.md
   (the fix pass's disposition of the prior review) likewise present and tracked (b41406b91).
10. Named paths, plain messages, no attribution, no push (PLAN:21-22): DONE as far as the worktree shows (the
    commits name their files; no forbidden trailers in the range; the branch has no upstream).
11. UPDATE 1's note-only item - P2P_HANDOFF=2's prompt buffers not in the fit (PLAN:35-36): DONE as directed -
    noted in the report only (REPORT:203-207), no fix, as the plan says.
12. RULE D-054 (PLAN:38): CONFORMS - a failed save is skipped and logged (generate.cpp:20500/20518), the give
    proceeds (vram_reclaim continues to the zero/give path), the conversation is re-read from 0 next time (the
    slower logged path), no request-level error is introduced (the alternative was an engine crash), and a sticky
    device fault still ends the request at its next sync (the consume does not clear sticky errors).

No PLAN-UPDATE or RCA file names anything beyond the plan itself (UPDATE-1 differs from the plan of record only by
the D-054 paragraph; D054 is byte-identical to it). Nothing else is missing or deferred, so B1 is the only
FIX-FIRST trigger. Per the brief: no test changed from answered to refused and no assertion weakened anywhere in
the diff (purely additive on the test side; the two new tests pin the fixes' contracts directly).

Rules checked: D-054 (the rule the plan names and the fix's behaviour is its subject; plans/arch-next/SPEC-saguaro.md
and tools/review_lint.py are absent from this worktree, so there are no SPEC rule ids to check).

## Observations for the manager

O1 (GPU/HIP-owed, per the run instructions - listed here, in REPORT's repro section and in FIX-REPORT.md:104-116):
(a) the GPU repro on mangonel (2x T4, uneven 28/12 --layer-split, the issue's settings, the two-prompt sequence;
the UPDATE 1 variant with SAGUARO_P2P_HANDOFF unset) - the enriched "conversation snapshot copy: ... (dst=...
src=... n=...)" line is what names the failing part (src in the slot's VMM spool range = part 4, the suspect; src
in a host pool piece = parts 0-3, reopening that analysis - send the line back); (b)
conversation_copy_fail_quiet_test with a device visible (should pass, not skip - the contract path); (c)
conversation_snapshot_test and conversation_copy_streams_test with a device (GPU lane); (d) the plan-named HIP
syntax check on a ROCm host (B1's command above) and, with it, the engines/qfn HIP build itself; optionally
tools/test_hip_compat.py (CPU-only, runnable anywhere).
O2 (disclosed follow-up, verified present): the queued-copy paths still return sync errors without consuming the
slot - copy_stream_done (conversation_copy.hpp:153-159), narrow_sync and order_after_queued (REPORT:214-217, open
question 2). Not the field path (the save syncs inside copy_nonblocking, which now consumes); a queued-path exit
has not been seen. Left alone for the minimal change - worth the follow-up if one ever appears.
O3 (sibling, out of scope): the top-level engines' heartbeat is a different class - maya::program::VramLive
(include/maya/program/vram_live.hpp:34, beat at :65, no stop()/atexit at all) - used by src/program/generate.cpp
and the mm3/ds4 mains. This diff does not touch it and issue #28 is the qfn engine's; flagged as the int-1312c
review flagged its UPDATE_EXIT sibling - the manager's call whether the same exit-path class deserves a look there.
O4 (stray file, not part of the diff): issue-28-comment-0419.md still sits untracked at the repo root, a duplicate
of ref/issue-28-comment-0419.md (the house location, which exists and is what the plan and REPORT cite). Left as
found, as the fix pass left it.
O5 (tracked task files, disclosed by the fix pass, no action here): FIX-REPORT.md, REPORT-snapshot-copy-p2p.md,
REVIEW-RESULT.md and REPORT-int-1312c.md are tracked on this branch, so tools/test_repo_tidy.py's
test_no_task_files_tracked (its TASK regex, :13) fails on them - "drop them at the merge" is the house rule and
the rc-final untracking is the manager's policy call (the prior branch's reviews recorded the same state).
O6 (my run conditions, on the record): box load moderate during my runs (another session's serve suite overlapped
mine - pid 3535655/3535657 from scratch/cuda-batch-penalties, observed read-only, not mine, not signalled; the
box's long-running --nvml-child pid 3354780 from /opt/llm/saguaro is another session's production reader, observed
read-only); every C++ run with GPUs hidden (CUDA_VISIBLE_DEVICES=-1, the CI pattern); the serve suite backgrounded
setsid/nohup with the house NVML stub (scratch/review28/nvml-stub - re-verified zero nvml symbols; no nvidia/
nvml line in my suite's output, so every reader child took the no-driver path); the eleven modules run serially,
one at a time; logs under scratch/review28-round2/ (build-incremental.log, serve-suite.log). Two read-only
exceptions to the worktree-contained rule, disclosed: one `ls` of the absent /opt/rocm path (before I knew better;
it confirmed the FIX-REPORT's claim) and one listing of the shared .git's info/ directory + tail of its exclude
file (git metadata outside the worktree path; the house exclude pattern was already known from the FIX-REPORT -
afterwards I used git check-ignore/git ls-files instead). No GPU, no engine, no CUDA/HIP test binary, no nvidia-smi
anywhere in my runs; the CUDA build compiled only.

## My run (summary)

CPU only, one module at a time, GPUs hidden, at this tip (b41406b91): the incremental CUDA sm_75 build (no-op,
current), the eleven diff-relevant ctest modules (8 pass, 3 skip-77 as designed), the serve suite (2070 OK
skipped=24, 692.98 s, NVML-stubbed, backgrounded). The full 296-test ctest was not re-run at this tip: the delta
since the prior review's full re-run (83/296, failure set identical to the coder's, all environmental) is
whitespace-only in the two test files, both re-run by me. The HIP-syntax-check un-runnability was verified by code
read of the tool's gates (the fix pass's demo log stands; I did not re-run the demo). REVIEW-RESULT.md is the only
file written and committed (named path, never git add -A); no code edited; relative paths only; no cd, no git
stash, no pkill -f/pgrep -f; no sub-agents; no questions asked; scratch/review28-round2/ for this review's outputs;
no Co-Authored-By / Claude-Session / Assisted-by lines.