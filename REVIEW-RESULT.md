# REVIEW-RESULT.md - snapshot-copy-p2p (issue #28), review of git diff 8f4c781c2e3af615ab8f5013d5c703c2071178fb..HEAD

FIX-FIRST - one ground, B1 below: the plan-named HIP syntax check (the Verify line, PLAN-snapshot-copy-p2p.md:20)
was not run - the coder deferred it ("cannot run here", REPORT-snapshot-copy-p2p.md:172-176); the brief's binding
rule: a required item missing or deferred by the coder is FIX-FIRST, never MERGE / MERGE-WITH-NITS, whatever the
reason given. Everything else in the diff is clean: no high or medium finding, two low nits (N1, N2), observations
for the manager (O1-O5). The three fixes themselves are sound and every load-bearing claim in the REPORT was
re-verified first-hand (below); the plan's other three verifications were re-run first-hand on this box and reproduce
the REPORT exactly. Scope: the single commit d8e3814c3 (8 files, +173/-5) against PLAN-snapshot-copy-p2p.md (the
PLAN-UPDATE-1 / PLAN-UPDATE-D054 files are byte-identical copies of it; D054 adds the RULE D-054 line) and
REPORT-snapshot-copy-p2p.md.

## The FIX-FIRST ground

B1 (required item deferred - the plan's Verify line): "HIP syntax check" (PLAN:20). The coder did not run it;
REPORT:172-176 gives the reason (tools/hip_syntax_check.py needs a ROCm install; /opt/rocm absent) and a compensating
argument (no new GPU API symbols; the CUDA build proves the host-side syntax; "The AMD build's CI syntax check covers
the rest"). I verified the un-runnability first-hand inside the worktree, the way the p4-unit-13 fix pass did
(8b40c66b4): the tool fails at its own first gate - scratch/review28/hip_syntax_check_demo.log shows
`FileNotFoundError: scratch/review28/rocm-absent/llvm/bin/clang++ not found` (tools/hip_syntax_check.py:97, the gate
before any compile; --rocm pointed inside the worktree, TMPDIR under scratch/, nothing outside touched) - and no ROCm
tree is in-tree (a worktree-wide glob for **/llvm/bin/clang* finds nothing), nor the tool's second prerequisite
third_party/llama.cpp (absent; third_party/ holds beellama.cpp, exllamav3, ggml, wheels). So the check is genuinely
unrunnable on this host; that is exactly the situation the brief's rule covers - the p4-unit-13 reviews returned
FIX-FIRST twice on this same ground with this same brief text (5cdb514a3: "the brief's binding rule: a deferred
required item is FIX-FIRST, never a merge verdict, whatever the reason"), and the house disposition flow since then
is the FIX-REPORT round: the coder verifies un-runnability first-hand and leaves the exact command manager-owed
(d611caace, 8b40c66b4). The older unit-11 review passed the same ground as a "GPU-owed road" nit (cffc57256), but
that is the earlier of the two and its brief evidently carried a GPU-owed clause read to cover the check; this run's
instructions owe the manager "GPU tests", and a syntax check is not one (it runs no binary and no GPU - the tool's own
docstring: "no GPU, no link"). Risk evidence for the manager, gathered while verifying (low risk, but the rule does
not weigh risk): the diff's only new CUDA API name is cudaGetLastError (new to conversation_copy.hpp; the base file
had none), and it is already mapped for the qfn HIP build (engines/qfn/include/strata/platform/hip_compat/strata_hip.h:83,
`#define cudaGetLastError hipGetLastError`) and used across the codebase (conversation_snapshot.cpp:226,
generate.cpp:16512); std::atexit (<cstdlib>, vram_live.hpp:13) and std::snprintf (<cstdio>,
conversation_snapshot.cpp:20) are standard with the headers already included; the CUDA sm_75 build compiles all three
changed sources (the incremental build at HEAD is a no-op, scratch/review28/build-incremental.log). For the manager
on a ROCm host: `python tools/hip_syntax_check.py --rocm <rocm-install> --ggml third_party/llama.cpp <the three
changed files>` (note the tool's default scope is the top-level src/*.cu; the engines/qfn files need passing
explicitly or the engines/qfn HIP build - cmake -DSAGUARO_ENABLE_HIP=ON, cmake/hip_backend.cmake's
find_package(hip) - as the check), plus tools/test_hip_compat.py (the name-mapping scanner, "No ROCm or GPU needed",
tools/test_hip_compat.py:3 - runnable anywhere, not run here as it is not the plan's named check and not in my
run-instruction bounds).

## Findings

High: none. Medium: none.

N1 (low, cosmetic): both new test files lack a trailing newline - engines/qfn/src/core/conversation_copy_fail_quiet_test.cpp
and engines/qfn/src/program/vram_live_exit_test.cpp both end "\ No newline at end of file" in the diff. The unit-11
review's N1 class (its new header, same shape). No code impact.

N2 (low, report prose): the REPORT's rig-geometry figures (REPORT:36-37) do not all reconcile: "4005 cells -> K/V
part 2,050,048 B" - 2,050,048 = 4004 x 512 (the save's layout rounds upto=4001 to 4004 cells at n_head_kv=2 x
head_dim=256 = 512 B/cell, qsa.hpp:112-120), while "scales 64,128 B" = 4008 x 16 (16 B/cell at those shapes); the
idx figure (1001 rows x 512 B = 512,512) matches upto=4001, idx_block=4 (qsa.hpp:115). The model's real geometry
(the reporter's GGUF, not in the repo) may account for the spread, and "4005 cells kept" is the slot's kept count, a
different quantity from the save's 4004-cell layout (slot_sizing.hpp:43-45) - but as written the sentence implies
three cell counts. The conclusion it carries is unaffected and holds for any plausible geometry: every part is below
the threaded-copy threshold (host_copy_threaded needs >= 4 MiB even with SAGUARO_PARK_FAST, conversation_snapshot.cpp:221),
so all five fall to transfer() -> copy_nonblocking. Noted so the manager reading the GPU run's enriched dst/src/n
lines does not key on these figures.

## What I verified first-hand (file:line), beyond the FIX-FIRST ground

The three fixes (all in d8e3814c3):

1. conversation_copy.hpp copy_nonblocking (:126-148): every failure return now consumes the thread's last-error slot
   (stream creation or enqueue: :134-141; sync: :146). Success paths are byte-identical (no new call on success; the
   queued success path returns before sync/progress_beat exactly as before). progress_beat between sync and the clear
   is a bare atomic fetch_add (progress.hpp:73) - no CUDA call, no lock, cannot re-dirty the slot. All three callers
   report the returned error as a string and never re-read the slot after a failure (conversation_state.cpp:63-70,
   conversation_snapshot.cpp:250-254, :469-470), so nothing downstream loses the error. Sticky errors are untouched by
   the consume (they persist in the context, returned by the next call - the comment at :138-139 is accurate). House
   precedent verified: 52acea3f5 (#3350, "a checkpoint whose copy runs out of memory is skipped, it no longer ends the
   engine") and de7ba1407 (#5636, "an error an earlier call left pending is said and cleared"). The test-failure
   injection path (:127-130) is unchanged and sets no CUDA error, so its early return needs no consume.
2. vram_live.hpp beat() (:66-82): std::atexit(&stop) at :72 before the thread starts. The LIFO argument holds:
   atexit handlers and static destructors share one reverse-order stack, and the field's static
   (generate.cpp:16479) is constructed before beat() is called (:16480), so stop() runs before that static is
   destroyed on every exit path, including check()'s exit(1) (kv_stream.cu:16-22). stop() is idempotent and bounded
   (vram_live.hpp:86-89: flag + wait <= 3 s for an in-flight fn); the explicit teardown stop (generate.cpp:30454) is
   unchanged and the atexit call after it is a no-op. The beat thread's tick protocol (running() counted before the
   flag is read, :76-79) means no fn can start after stop() returns. The other beat() caller - the RAM-pressure
   monitor (generate.cpp:16344) - registers its own atexit stop earlier in the LIFO order, but its fn touches nothing
   destroyable (:16344-16395: /proc reads, host-memory queries, captured stack locals, atomics, stdio), so its later
   stop is harmless; the crash class in the field frames (tick()'s last_ = fp vector<string> assignment,
   vram_live.hpp:45/:57, on the destroyed vram_live static) is exactly what the registration prevents. beat() is only
   ever called at runtime (the two generate.cpp sites + the new test), never from static init, so the registration
   order cannot invert.
3. conversation_snapshot.cpp transfer() (:252-254): the failure line appends " (dst=%p src=%p n=%zu)"; <cstdio> is
   included (:20); the 160-byte buffer is ample (worst case ~71 chars). No test or doc pins the old message shape -
   "conversation snapshot copy" appears only at the construction site, in CHANGELOG prose, and in the issue logs
   (grepped serve/, tools/, engines/qfn, ref/).

The exit chain (REPORT Step 2) verified end to end: copy fails -> error left in the slot (pre-fix) ->
persist_slot's return ignored by design (generate.cpp:25179) -> session_slot_fit + session_zero per stage under the
stage's card (:25194-25201, OnDevice at :25197) -> kv_stream reset -> check()'s cudaGetLastError finds the stale
error -> prints and exit(1) (kv_stream.cu:16-22). The failed save is logged, not silent: generate.cpp:20500/:20518
("slot %d's conversation not saved (%s)") - which now carries the enriched suffix. The SIGABRT mechanism verified:
the detached 1 Hz beat (started generate.cpp:16480) vs the statics' destruction on exit(1) - the normal teardown's
stop() (:30454) was the only thing that ordered them before (1.2.4-pre, 86ebd9c0d); the exit(1) path bypassed it.
The REPORT's correction of UPDATE 1's hypothesis (not a failed-save status the beat reads; the frames show the beat
owning its own state) is consistent with the code: tick() has exactly one caller (generate.cpp:16506) and the beat
fn only touches vram_live's own state.

Step 1's diagnosis verified as far as static analysis allows: the error string is built at exactly one place
(conversation_snapshot.cpp:254); the save chain is persist_slot (generate.cpp:20445-20521) ->
conversation_snapshot_save (conversation_state.cpp:399) -> per-layer conversation_kv_save
(conversation_snapshot.cpp:321-366, five parts :341-342, jobs per part :357-362) -> transfer_jobs (:261-278) ->
transfer (:239) -> copy_nonblocking; the suspect part 4's source is the slot's VMM spool range
(layer.cpp:3452, `spool->range.base() + spool->arr[rows_idx].off`) while parts 0-3 read the host pool's 2 MiB-aligned
registered pieces (layer.cpp:847-852 alignment, :1286-1293 cudaHostRegister Portable|Mapped), and the split keeps
every chunk inside one registration (split_copy.hpp:27-34, returning cudaMemcpyAsync's error synchronously at :30 -
the new test's premise). The REPORT's exclusions check out: per-stage saves run under the stage's card
(generate.cpp:14122, :17988); host_end_is_cpu returns true in pieces mode (conversation_snapshot.cpp:202-208); the
admission's direct VMM copy succeeded on the same rig (ref/issue-28-comment-0419.md:216, "slot 0 takes 3900 tokens
(copied in 57.4 ms ...)"); no cuMemcpy*/cuMemsetD* anywhere in engines/qfn/src (grepped); the bisect's two "passes"
indeed mean "no save ran" (SAGUARO_ELASTIC_SLOTS=0 -> no elastic cells -> no give-save candidate; --conversation-cache-mib 0
-> persist_slot returns true at once, generate.cpp:20449 - `!(sdir || (ram && conversations.enabled()))`); the
incidental clear in host_unpin_locked (layer.cpp:898) never fires on this path (the trim unpins nothing). The report
states its own caveat plainly (REPORT:80-86): the rejection is not provable from static analysis and the manager's
GPU run with the enriched line is what names the part - the plan itself scopes the GPU work to the manager ("No GPU
here - write the repro for the manager", PLAN:17-19), so this is not a missing item.

Tests exercise the change: vram_live_exit_test (CMakeLists.txt:2020-2026, CPU, TIMEOUT 60) passes here (1.36 s,
GPUs hidden) and its discrimination is sound by analysis - the forked child starts a beat whose fn ticks, sleeps
300 ms in flight, ticks again (the vector<string> assignment at the field's crash site), prints FN-COMPLETED, and
takes exit(1); with the fix atexit's stop() waits for the in-flight fn (the marker lands before teardown, exit code
1); without it the process ends before the fn wakes and the marker check fails. I did not re-run the REPORT's
both-directions verification (REPORT:141-142) because re-running it needs editing vram_live.hpp, which the brief
forbids; the analysis above supports the claim. conversation_copy_fail_quiet_test (CMakeLists.txt:1852-1859, GPU
lane, SKIP_RETURN_CODE 77, TIMEOUT 120) skips (77) here as designed (verified); its contract path (a failed copy
reports AND leaves the slot clean) is GPU-owed and listed for the manager (O1). The existing modules covering the
changed paths all pass with GPUs hidden (below). No existing test was changed from answered to refused and no
assertion was weakened - the diff is purely additive on the test side (two new files, two CMake blocks).

Feature-OFF / byte-identical paths: the success paths of all three changed sites are unchanged (no new call on any
success path; beat() unchanged unless called; CMake additions are new targets only). With the feature off
(SAGUARO_ELASTIC_SLOTS=0 or --conversation-cache-mib 0) the give-save never runs and nothing in the diff is reached
beyond the (unchanged) success paths. Locks: no new locks, no nested acquire of a non-reentrant lock (the consume is
a CUDA call; stop() is atomics-only). Threads/stdout: no new thread, no new stdout surface - the failure message is
the same single stderr fprintf on the serve thread (generate.cpp:20518) with a longer string.

Generated files: serve/qfn_engine.py and engines/qfn/serve/ are 0-line in the diff (verified by path-limited
diff --stat); qfn_engine.py declares itself the source (qfn_engine.py:2) and the generator pair is absent from this
tree (tools/saguaro/extract_qfn_engine.py does not exist), so there is nothing to regenerate - the change is entirely
engines/qfn C++ plus CHANGELOG/VERSION.

CHANGELOG/VERSION: CHANGELOG.md:22-38 adds "### Saguaro 1.3.12 (unreleased)" crediting issue #28 (the plan's
"CHANGELOG line under 1.3.12 (credit issue #28)", PLAN:21); the section did not exist at the base (top heading was
1.3.11), and creating it follows the ad8b6a851 precedent exactly (verified: its commit message names the same
pattern - section created, VERSION moved to -dev, the gate pins the top heading to VERSION, the release owner owns
the final number). VERSION:1 is 1.3.12-dev; the gate serve/test_update.py:112-119 passes ("1.3.12-dev" split on "-"
= "1.3.12" = the top heading) - it ran as part of my serve-suite re-run (2070 OK).

No secrets, no out-of-repo paths in the diff (scanned all 8 files; the only pointer-like literal is the test's
deliberate 0xdeadbeef000 bad pointer); no debug/TODO leftovers in the added lines; the commit names exactly the 8
changed files (git show --stat), carries no Co-Authored-By / Claude-Session / Assisted-by lines (grepped the message),
and the branch has no upstream (not pushed - as far as the worktree shows).

## Plan conformance (binding)

Every item the PLAN (and the PLAN-UPDATE copies, identical; PLAN-UPDATE-D054 adds RULE D-054) requires, with status:

1. Item 1 - read the save path, name the faulting copy with file:line (PLAN:11-14) + UPDATE 1's cache-save redirect
   (PLAN:27-30): DONE (d8e3814c3; REPORT Step 1). The error's single construction site is named
   (conversation_snapshot.cpp:252-256), the full save chain traced, the suspect part named with file:line (part 4,
   idx_pooled; src = layer.cpp:3452, the VMM spool range), every alternative ruled out with evidence, and UPDATE 1's
   "which buffer of which card" answered (the suspect is the slot's own-card VMM read; the host-piece and peer-VRAM
   alternatives excluded). The final root-cause confirmation needs the GPU run the plan itself assigns to the manager
   (PLAN:17-19) - the repro's enriched dst/src/n line is what names it. Not missing: the plan scopes the GPU work out
   of this box, and the report is explicit about what static analysis can and cannot prove (REPORT:80-86).
2. Item 2 - why a failed save ends the engine; a failed save must leave the conversation unsaved and the engine
   running (PLAN:15-16) + UPDATE 1's SIGABRT "find and fix that too" (PLAN:30-33): DONE. The exit chain is identified
   (stale last-error -> vram_reclaim ignores persist_slot's return -> session_zero -> kv_stream check() -> exit(1))
   and fixed (the consume, conversation_copy.hpp:134-146); the SIGABRT is identified (beat vs statics at exit) and
   fixed (atexit stop, vram_live.hpp:72); the skip-and-log path exists and is logged (generate.cpp:20500/20518).
   UPDATE 1's frames-vs-hypothesis correction is verified against the code.
3. Item 3 - fix both with the smallest change; CPU tests; the manager repro with the issue's settings and expected
   lines before/after (PLAN:17-19) + UPDATE 1's repro variant with P2P_HANDOFF unset (PLAN:33-34): DONE. Three
   minimal fixes; two new tests (one CPU passing here, one GPU-lane listed for the manager); the repro is in the
   REPORT (config, sequence, expected before/after lines, the UPDATE 1 variant) with the interpretation guide for
   the enriched line.
4. Verify: CPU ctest (PLAN:20): DONE and re-verified - the coder's full run (296 tests, 83 failures, all
   environmental) is triaged accurately; my full re-run reproduces it exactly: "72% tests passed, 83 tests failed out
   of 296", the failing set identical by test name (82 ***Failed + pool_tasks_test Timeout;
   scratch/review28/ctest-full.log vs scratch/ctest-full.log, failure lists diffed), and the causes confirmed from my
   run's LastTest.log ("malloc: no CUDA-capable device is detected" for the parity/bench/device class, "mlock failed
   (raise ulimit -l): the limit it hit is 8192 KiB" for platform_memory_test, the NUMA pool_cores_test, the
   pool_tasks_test timeout - none includes a changed header). The diff-relevant modules re-run one at a time, GPUs
   hidden: vram_live_exit_test pass (1.36 s), conversation_split_failure_test pass (real checks: 8/12/16
   allocation-failure cases preserved, not vacuous), conversation_host_copy_test, conversation_validation_test,
   slot_sizing_test, session_save_reclaim_test, conversation_cache_publication_test, device_error_test all pass;
   conversation_copy_fail_quiet_test, conversation_snapshot_test, conversation_copy_streams_test skip (77) as
   designed.
5. Verify: serve suite (PLAN:20): DONE and re-verified - my backgrounded run (setsid/nohup, GPUs hidden, NVML
   stubbed): "Ran 2070 tests in 719.914s / OK (skipped=24)", zero FAIL/ERROR, identical to the coder's result
   (scratch/serve-suite.log: Ran 2070 in 977.980s, OK skipped=24); the version gate ran inside it (above).
6. Verify: CUDA sm_75 build of saguaro-qfn with nvcc 13.1 (PLAN:20): DONE and re-verified - the build directory's
   cache matches the plan's flags (CMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc, CMAKE_CUDA_ARCHITECTURES=75,
   tests ON), and my incremental build at HEAD is a complete no-op (0 Building/Linking lines,
   scratch/review28/build-incremental.log) - every target including the engine links; the engine binary was built,
   never run (by me or, per the REPORT, by the coder).
7. Verify: HIP syntax check (PLAN:20): MISSING / DEFERRED - the sole FIX-FIRST ground (B1 above).
8. CHANGELOG line under 1.3.12, credit issue #28 (PLAN:21): DONE (CHANGELOG.md:22-38; the section created per the
   ad8b6a851 precedent; the gate passes).
9. REPORT-snapshot-copy-p2p.md (PLAN:21): DONE - present and readable (git-excluded by the house pattern, like the
   PLAN/REVIEW-BRIEF/PLAN-UPDATE files, which live in the shared info/exclude; its claims are the ones verified
   above).
10. Named paths, plain messages, no attribution, no push (PLAN:21-22): DONE as far as the worktree shows (the commit
    names its 8 files; no forbidden trailers; the branch has no upstream).
11. UPDATE 1's note-only item - P2P_HANDOFF=2's prompt buffers not in the fit (PLAN:35-36): DONE as directed - noted
    in the report only (REPORT:198-202), no fix, as the plan says.
12. RULE D-054 (PLAN:38): CONFORMS - a failed save is skipped and logged (generate.cpp:20500/20518), the give
    proceeds (vram_reclaim continues to the zero/give path), the conversation is re-read from 0 next time (the slower
    logged path), no request-level error is introduced (the alternative was an engine crash), and a sticky device
    fault still ends the request at its next sync (the consume does not clear sticky errors).

No PLAN-UPDATE or RCA file names anything beyond the plan itself (the two PLAN-UPDATE files are byte-identical copies;
D054 adds only the RULE line). Nothing else is missing or deferred, so B1 is the only FIX-FIRST trigger. Per the
brief: no test changed from answered to refused and no assertion weakened anywhere in the diff (purely additive on
the test side).

Rules checked: D-054 (the rule the plan names and the fix's behaviour is its subject; plans/arch-next/SPEC-saguaro.md
and tools/review_lint.py are absent from this worktree, so there are no SPEC rule ids to check).

## Observations for the manager

O1 (GPU-owed, per the run instructions - listed here and in REPORT's repro section): (a) the GPU repro on mangonel
(2x T4, uneven 28/12 --layer-split, the issue's settings, the two-prompt sequence; the UPDATE 1 variant with
SAGUARO_P2P_HANDOFF unset) - the enriched "conversation snapshot copy: ... (dst=... src=... n=...)" line is what
names the failing part (src in the slot's VMM spool range = part 4, the suspect; src in a host pool piece = parts
0-3, reopening that analysis - send the line back); (b) conversation_copy_fail_quiet_test with a device visible
(should pass, not skip - the contract path); (c) conversation_snapshot_test and conversation_copy_streams_test with a
device (GPU lane); (d) the plan-named HIP syntax check on a ROCm host (B1, command above) and, with it, the
engines/qfn HIP build itself.
O2 (disclosed follow-up, verified present): the queued-copy paths still return sync errors without consuming the
slot - copy_stream_done (conversation_copy.hpp:153-159), narrow_sync and order_after_queued (REPORT:209-212, open
question 2). Not the field path (the save syncs inside copy_nonblocking, which now consumes); a queued-path exit has
not been seen. Left alone for the minimal change, as the REPORT states - worth the follow-up if one ever appears.
O3 (sibling, out of scope): the top-level engines' heartbeat is a different class - maya::program::VramLive
(include/maya/program/vram_live.hpp:34, beat at :65, no stop()/atexit at all) - used by src/program/generate.cpp:5457,
src/mm3/mm3_main.cpp:381, src/ds4/ds4_main.cpp:1021. This diff does not touch it and issue #28 is the qfn engine's
(the field frames are the qfn generate.cpp static + beat); flagged as the int-1312c review flagged its UPDATE_EXIT
sibling - the manager's call whether the same exit-path class deserves a look there.
O4 (stray file, not part of the diff): issue-28-comment-0419.md sits untracked at the repo root, a duplicate of
ref/issue-28-comment-0419.md (the house location, git-excluded; the plan and REPORT cite the ref/ path, which exists).
Left as found.
O5 (my run conditions, on the record): box load ~24-35 on 40 cores during my runs; every C++ run with GPUs hidden
(CUDA_VISIBLE_DEVICES=-1, the CI pattern); the serve suite backgrounded setsid/nohup with the house NVML stub
(scratch/review28/nvml-stub - verified an ELF with zero nvml symbols, so every reader child takes the no-driver path;
the int-1312c review's pattern); the full ctest serial (ctest's default), GPUs hidden; logs under scratch/review28/
(build-incremental.log, serve-suite.log, ctest-full.log, hip_syntax_check_demo.log, the two failure lists). No
leftovers from my runs (the serve-suite and ctest processes exited; the box's one long-running --nvml-child, pid
3354780, is 5h46m old, runs from /opt/llm/saguaro/serve - another session's production reader, observed read-only,
not mine, not signalled). No GPU, no engine, no CUDA/HIP test binary, no nvidia-smi anywhere in my runs.

## My run (summary)

CPU only, one module at a time, GPUs hidden: the incremental CUDA sm_75 build (no-op, current at HEAD), the ten
diff-relevant ctest modules (7 pass, 3 skip-77 as designed), the full CPU ctest (296; failure set identical to the
coder's, all environmental), the serve suite (2070 OK skipped=24, 719.9 s), the HIP-syntax-check un-runnability demo
(in-worktree, the tool's own first gate). REVIEW-RESULT.md is the only file written and committed (named path, never
git add -A); no code edited; relative paths only; no cd, no git stash, no pkill -f/pgrep -f; no sub-agents; no
questions asked; scratch/review28/ for this review's outputs; no Co-Authored-By / Claude-Session / Assisted-by lines.