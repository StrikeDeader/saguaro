# REPORT-snapshot-copy-p2p - issue #28: "conversation snapshot copy: invalid argument" on a 2-card layer split

Task: `PLAN-snapshot-copy-p2p.md` (UPDATE 1 + RULE D-054). Base: `8f4c781c2` (int-1312c, the 1.3.12 hotfix line).
Date: 2026-12-19. Role: coder, no GPU here (the machine has 4 cards but GPU work is out of scope; every run below
hides them with `CUDA_VISIBLE_DEVICES=-1`, the CI "GPU hidden" pattern).

## Summary

Three fixes, each pinned by a test; CPU verification green; the copy's root cause needs one GPU run on the
manager's side (the repro below, with the new enriched log line, names it).

1. `engines/qfn/src/core/conversation_copy.hpp` - `copy_nonblocking()` now **reports and clears**: a failed copy's
   error goes to the caller as before, and the thread's last-error slot is consumed (`(void) cudaGetLastError()`)
   so it cannot be found - and acted on - by a later `cudaGetLastError()` reader. This severs the chain that ended
   the engine after a failed save.
2. `engines/qfn/include/strata/program/vram_live.hpp` - `VramLive::beat()` registers `stop()` with `std::atexit`:
   on **every** exit path (not only the teardown that calls `stop()`), the detached heartbeat is stopped before the
   statics constructed before the beat are destroyed. This removes the `free(): invalid pointer` / SIGABRT.
3. `engines/qfn/src/core/conversation_snapshot.cpp` - `transfer()`'s failure line now names the copy:
   `conversation snapshot copy: <error> (dst=%p src=%p n=%zu)`. The save's parts are distinguishable by their
   address ranges (host pool pieces vs the slot's VMM spool range), so the manager's GPU run identifies the exact
   failing copy.

Per RULE D-054: the save is a cache - a failed save is **skipped and logged**, the conversation is re-read from 0
next time (slower, and logged), the give proceeds, the engine lives. No request-level error is introduced; a sticky
device fault still ends the request at its next sync, as before (a sticky error is NOT cleared by the consume).

## Step 1 - the faulting copy (named, with the evidence chain)

The error string is built at exactly one place: `transfer()`, `engines/qfn/src/core/conversation_snapshot.cpp:252`
(pre-fix numbering; now :252-256 with the enrichment). The save path: `persist_slot`
(`engines/qfn/src/program/generate.cpp:20445`) -> `conversation_snapshot_save`
(`engines/qfn/src/core/conversation_state.cpp:399`) -> per-layer `conversation_kv_save`
(`conversation_snapshot.cpp:330-364`): five parts (K, V, K-scales, V-scales, idx_pooled), jobs built per part at
:355-360, moved by `transfer_jobs` (:259) - each part here is below the 4 MiB threaded threshold (save layout at
upto=4001: the layout rounds upto up to whole pages, 4004 cells, `conversation_snapshot.cpp:91`; K/V parts
4004 x 512 B/cell = 2,050,048 B each - n_head_kv 2 x head_dim 256 at int8's 1 B; scales 4004 x 16 B/cell =
64,064 B each; idx_pooled (4001/4 + 1) = 1001 rows x 512 B = 512,512 B; `qsa_real_shapes`,
`engines/qfn/include/strata/kernels/qsa.hpp:112-120`, the products at `conversation_snapshot.cpp:107-110`; the
issue log's "trimmed to 4005 cells" is the slot's kept count, a different quantity - `slot_units`,
`engines/qfn/include/strata/core/slot_sizing.hpp:43-45` - and the reporter's GGUF geometry is not in the repo, so
these are the repo artifact's figures), so `host_copy_threaded` declines and every part falls to
`transfer()` -> `copy_nonblocking` -> `memcpy_async_split` (`engines/qfn/include/strata/kernels/split_copy.hpp:23-36`)
-> `cudaMemcpyAsync(..., cudaMemcpyDefault, private stream)`.

**The suspect: part 4, `idx_pooled` - the only copy in the save whose source is device memory under elastic-slot
management.** Its source is `st.idx_pooled = spool->range.base() + spool->arr[rows_idx].off`
(`engines/qfn/src/core/layer.cpp:3452`) - a pointer inside the slot's VMM spool range. Parts 0-3 read the elastic
host pool's registered pieces (base 2 MiB-aligned, `layer.cpp:852`; piece offsets multiples of 2 MiB, `layer.cpp:847`;
`cudaHostRegister(..., Portable|Mapped)`, `layer.cpp:1286-1293`), and the split keeps every chunk inside one
registration (`split_copy.hpp:27-34`). A host->host copy between registered pieces and pageable image segments is the
well-trodden direction (restores do the reverse all the time); the VMM-sourced D2H is the save's one unusual copy.

**Ruled out, with evidence:**

- *P2P peer VRAM (`SAGUARO_P2P_HANDOFF=1`)*: the reporter's bisect fails twice with the handoff unset (env checked
  on the live process; `ref/issue-28-comment-0419.md`).
- *Cross-card src/dst*: each stage's save runs under that stage's card - `OnDevice(eslot_dev(k))`
  (`generate.cpp:17988`, stage saves :14117-14129); the private stream and the handle pool are keyed by the current
  device (`conversation_copy.hpp:83-104`, :32-74).
- *A device-mapped host alias treated as a device pointer (or vice versa)*: this rig runs pieces mode (no
  prefix-mode warning in the reporter's log). `host_end_is_cpu` (`conversation_snapshot.cpp:202-208`) returns true
  for pieces mode, so `cpu_ends=true`; the sub-4 MiB parts then go through `cudaMemcpyDefault`, which resolves both
  ends. The dst image segments are plain pageable memory, one job per segment (`ConversationBuffer::visit`), so no
  dst spans two registrations.
- *An unmapped idx tail after the trim to 1 cell*: `slot_units` for the indexer keeps `cells/idx_block + 2` rows
  (`engines/qfn/include/strata/core/slot_sizing.hpp`); the save needs `upto/idx_block + 1` (`conversation_snapshot.cpp:344`).
  At 4005 cells kept vs 4001 requested: 1003 >= 1001 for any `idx_block` (`qsa_shapes` derives it from the model,
  `engines/qfn/include/strata/core/layout.hpp:29-40`), and the 2 MiB chunk rounding adds margin. The trim also
  unpins nothing (each host array holds exactly one 2 MiB piece for this slot), which is why the incidental
  `cudaGetLastError()` in `host_unpin_locked` (`layer.cpp:898`) never fired - relevant to step 2, not to the copy.
- *`cudaMemcpyAsync` rejecting VMM wholesale*: the admission's direct slot copy wrote into the slot's VMM
  `idx_pooled` successfully on the same rig ("slot 0 takes 3900 tokens (copied in 57.4 ms ...)", issue log), and
  `cudaMemsetAsync` on fresh VMM chunks works (the grow's zero fill). VMM pointers per se are not rejected.
- *Stream/device mixups*: none found (stream and pool indexing above).
- *Driver-API copies*: there are none (`cuMemcpy*`/`cuMemsetD*` appear nowhere in `engines/qfn/src`).

**The bisect is weaker than it first reads** (important for interpreting the manager's runs): with
`SAGUARO_ELASTIC_SLOTS=0` the slot has no elastic cells, `vram_reclaim` finds no candidate, and **the failing save
never runs**; with `--conversation-cache-mib 0`, `persist_slot` returns true at once (`generate.cpp:20449`) - again
no save. Both "passes" mean "no save ran", so the bisect isolates *the elastic slot's give-save path*, not
VMM-vs-carved memory. (`SAGUARO_ELASTIC_SLOTS=1` is mode 2, elastic, on CUDA - `generate.cpp:303-315`; only the
literal `lean` is mode 1.)

**Caveat, stated plainly:** the engine side checks out at every step above, so the rejection is not yet provable
from static analysis - it needs the GPU run below. The enriched line names the copy: `src` inside the slot's VMM
spool range (compare the `VRAM dev=` / VA-log figures, or `SAGUARO_DEBUG_VA`) = part 4, confirming the suspect;
`src` inside a host pool piece = parts 0-3, which would reopen the host-piece analysis. A speculative retry (e.g.
explicit-kind copy) was deliberately NOT added: if the cause is an unmapped read, a retry could escalate a clean
non-sticky failure into a sticky fault - the opposite of D-054. The skip-and-log path is the safe avoidance; a
targeted fix for the copy follows the evidence.

## Step 2 - why a failed save ended the engine (and the SIGABRT after it)

The exit chain (all times from the issue's log):

1. The save's copy fails: `cudaMemcpyAsync` returns `invalid argument` and **records it in the calling thread's
   last-error slot**; `transfer()` reports it ("slot 0's conversation not saved (conversation snapshot copy:
   invalid argument)"), `persist_slot` returns false.
2. `vram_reclaim` ignores the return by design (`generate.cpp:25179`: `(void) persist_slot(j, false, {}, false,
   "it gives its VRAM to another conversation", true)`) and proceeds to zero the slot: `session_slot_fit(u, 1, true)`
   then `session_zero` per stage under the stage's card (:25194-25201).
3. `session_zero` -> `qsa_state_zero` -> `kv_stream_reset` (`engines/qfn/src/core/layer.cpp:3708`, :3153) ->
   `check()` (`engines/qfn/src/kernels/cuda/kv_stream.cu:16-22`): `cudaGetLastError()` finds the **stale**
   `invalid argument` from step 1 (nothing consumed it - the trim to 1 cell unpinned no piece, so the incidental
   clear at `layer.cpp:898` never ran), prints "kv_stream: reset: invalid argument" and calls `std::exit(1)` (:20).

The SIGABRT (some runs, ~40 ms after the exit began): `exit(1)` runs the statics' destructors - including the
function-local `static strata::program::VramLive vram_live` (`generate.cpp:16479`) - freeing its `last_` string
vector's buffer, while the detached 1 Hz heartbeat thread (`vram_live.hpp:66-82`, started at `generate.cpp:16480`)
is still alive. Its next tick runs `tick()`'s `last_ = fp` assignment (`vram_live.hpp:45`, :57) - the
`vector<string>` assignment in the fault frames - on the destroyed vector: `free(): invalid pointer`, SIGABRT.
Frames match exactly: beat worker (+0x1c3b38) -> `main::{lambda()#92}` (+0x1c330b, the beat lambda at
`generate.cpp:16480`) -> the assignment (+0x165871). The normal teardown calls `VramLive::stop()` first
(`generate.cpp:30453-30454`, the 1.2.4-pre fix); the `exit(1)` path bypassed it. The plan's first hypothesis (the
failed-save path writing a status the beat reads) is not what the frames show - the beat only ever touches its own
`VramLive` state, and `tick()` has exactly one caller (`generate.cpp:16506`), so it is not a two-ticker race.

Both mechanisms are fixed (Summary 1 and 2): the stale error can no longer reach `check()`'s read, and even if some
other path exits while the beat ticks, `stop()` now runs before the statics are destroyed.

## Step 3 - the fixes

1. **`engines/qfn/src/core/conversation_copy.hpp`, `copy_nonblocking()` (:126-148)**: on any failure return
   (stream creation, enqueue, or sync), `(void) cudaGetLastError()` consumes the slot before returning `e`. The
   caller still reports `e` unchanged. Sticky errors (a sick card) are NOT cleared by `cudaGetLastError` and still
   end the request at the next sync - existing behaviour, kept. House precedents for "reported and cleared":
   `52acea3f5` (#3350, `checkpoint_failure_is_survivable`) and `de7ba1407` (#5636, "an error an earlier call left
   pending is said and cleared, not blamed on the capture's first launch"). This single funnel covers all three
   snapshot copy callers: `transfer()` (`conversation_snapshot.cpp:250`), `copy()` (`conversation_state.cpp:66`),
   and `conversation_kv_copy()` (`conversation_snapshot.cpp:467`).
2. **`engines/qfn/include/strata/program/vram_live.hpp`, `beat()` (:65-82)**: `std::atexit(&stop)` before the thread
   starts. atexit handlers and static destructors share one LIFO stack, so `stop()` runs before any static
   constructed before the beat (the field's `vram_live` at `generate.cpp:16479` qualifies) is destroyed - on every
   exit path, including `check()`'s `exit(1)`. `stop()` is idempotent and bounded (waits up to 3 s for an in-flight
   fn); the normal teardown's explicit `stop()` (`generate.cpp:30454`) is unchanged.
3. **`engines/qfn/src/core/conversation_snapshot.cpp`, `transfer()` (:250-256)**: the failure line appends
   ` (dst=%p src=%p n=%zu)`. No test or doc pins the old message shape (searched `serve/`, `tools/`, `engines/qfn`).

## Tests

- **`engines/qfn/src/program/vram_live_exit_test.cpp`** (new; CPU; registered with `TIMEOUT 60`): a forked child
  starts a beat whose fn ticks, pauses 300 ms in flight, ticks again (the `vector<string>` assignment - the field's
  crash site), prints `FN-COMPLETED`, and the child then takes the field's `std::exit(1)` path. With the fix,
  atexit's `stop()` waits for the in-flight fn: `FN-COMPLETED` is printed before teardown, exit code 1. Without it,
  the process dies before the fn wakes and the marker is missing. **Verified in both directions** (the `atexit` line
  temporarily removed -> `FAIL: the beat's fn completed...`; restored -> pass). `ctest`: 1.33 s, pass.
- **`engines/qfn/src/core/conversation_copy_fail_quiet_test.cpp`** (new; GPU lane, `SKIP_RETURN_CODE 77`): with a
  device visible, `copy_nonblocking` on a pointer that is neither host nor device memory fails synchronously
   (`split_copy.hpp:30` returns `cudaMemcpyAsync`'s `cudaErrorInvalidValue` - the field's error class); the test
   pins that the error is reported AND the last-error slot is left clean (a later `check()`-style read sees
   `cudaSuccess`). With no device visible it skips: **measured on CUDA 13.1 here, a device-less runtime latches
   `cudaErrorNoDevice` (code 100), which `cudaGetLastError()` cannot clear** (double-read probe: still 100) - the
   contract is only observable where errors are clearable. The skip path is verified here (exit 77); the contract
   path runs on the manager's GPU machine (repro below).
- Existing relevant CPU modules, run one at a time (GPUs hidden): `conversation_host_copy_test`,
  `conversation_split_failure_test`, `conversation_validation_test`, `slot_sizing_test`,
  `session_save_reclaim_test`, `conversation_cache_publication_test`, `device_error_test`, `vram_live_exit_test` -
  all pass. GPU-lane `conversation_snapshot_test` and `conversation_copy_streams_test` skip (77) as designed.

## Verification status

- **CUDA sm_75 build**: `cmake -S engines/qfn -B scratch/build-qfn -DCMAKE_BUILD_TYPE=Release
  -DSAGUARO_ENABLE_CUDA=ON -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_BUILD_CONVERSATION_TESTS=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75`, then a full build: every
  target including the `saguaro-qfn` engine links. (The engine binary was built, never run.)
- **CPU ctest** (GPUs hidden): relevant modules above pass. Full run (296 tests): 83 failures, **all environmental,
  none from the change** - triaged: ~81 GPU parity/bench/device tests fail with "no CUDA-capable device is detected"
  (e.g. `rope_parity`: "malloc x: no CUDA-capable device is detected"; CI avoids this class by not building GPU
  tests without CUDA), `platform_memory_test` fails on the container's 8 MiB `RLIMIT_MEMLOCK` ("mlock failed
  (raise ulimit -l)"), `pool_cores_test` on the container's NUMA topology ("the workers sit on the topology's cores,
  in its order"). Neither of the last two includes any changed header.
- **Serve suite**: `/opt/llm/saguaro/.venv/bin/python -m unittest discover -s serve -p "test_*.py" -t .` -
  **2070 tests, OK (skipped=24)**. After the CHANGELOG/VERSION change: `serve.test_update` - 31 tests, OK (the gate
  `test_version_file_is_the_changelog_s_release` passes: CHANGELOG's top heading `### Saguaro 1.3.12 (unreleased)`
  vs `VERSION` = `1.3.12-dev`, the `ad8b6a851` pattern; the release owner's commit owns the final number and date).
- **HIP syntax check**: cannot run here - `tools/hip_syntax_check.py` needs a ROCm install (`--rocm` /
  `SAGUARO_HIP_SYNTAX_ROCM`; `/opt/rocm` is absent, and `tools/test_hip_compat.py` skips without it). The changed
  files add no new GPU API symbols (`cudaGetLastError` is already used in `conversation_snapshot.cpp:226` and
  across the core; `snprintf`/`atexit` are std; `vram_live.hpp` is pure standard), and the host-side syntax of all
  three changed sources is proven by the CUDA build compiling them. The AMD build's CI syntax check covers the rest.

## Repro for the manager (GPU; plan step 3 + UPDATE 1)

Config (the issue's, on mangonel): 2 x T4 (16 GB), uneven 28/12 split via `--layer-split`, `SAGUARO_P2P_HANDOFF=1`,
`SAGUARO_ELASTIC_SLOTS=1`, `SAGUARO_ELASTIC_SLOTS_GIVE=1`, `SAGUARO_IDLE=1`, `--batch 1`, `--max-context 153600`,
`--kv int8 --kv-resident 32768`, `--conversation-cache-mib auto`, the issue's model (Qwen4 35B-A3B GSQ-RCO IQ3_S).
Sequence: (1) a short chat (~3.9K tokens), (2) a fresh ~35K prompt - the give-save fires ("saving slot 0's
conversation (4001 tokens) before it gives its VRAM to another conversation"). UPDATE 1's variant: the same with
`SAGUARO_P2P_HANDOFF` unset (the issue comment shows it fails identically there).

- **Before the fix** (expected, from the issue's logs): "slot 0's conversation not saved (conversation snapshot
  copy: invalid argument)" -> "kv_stream: reset: invalid argument" -> the engine exits (code 1); on some runs
  additionally "free(): invalid pointer" + SIGABRT with frames in `VramLive::beat`/`tick`.
- **After the fix** (expected): "slot 0's conversation not saved (conversation snapshot copy: invalid argument
  (dst=0x... src=0x... n=...))" -> **no** "kv_stream: reset" line, **no** exit, **no** SIGABRT; the engine serves on;
  the conversation's next prompt re-reads from 0 (slower first token - the logged, D-054 avoidance path). Read the
  named line: `src` in the slot's VMM spool range = part 4 (`idx_pooled`, the suspect); `src` in a host pool piece =
  parts 0-3 (reopens the host-piece analysis - send the line back).
- Also on the GPU machine: `conversation_copy_fail_quiet_test` (the contract path; should pass, not skip),
  `conversation_snapshot_test` and `conversation_copy_streams_test` (GPU lane, should pass with a device).

## UPDATE 1's note-only item (no fix, per the plan)

With `SAGUARO_P2P_HANDOFF=2`, its two 160 MiB prompt buffers left 34 MiB free on the 8 GB card (reserve 512), and
the first short prompt hit a CUDA allocation failure: mode 2's prompt buffers are not included in the fit. Noted
here only, as the plan directs.

## Open questions / follow-ups

1. The copy's root cause (which part, why `invalid argument`): the manager's GPU run with the enriched line answers
   it; a targeted avoidance for a confirmed part-4/VMM cause (e.g. a registered bounce for the indexer read) is the
   follow-up - deliberately not added speculatively here (a retry could escalate a clean failure to a sticky fault).
2. The queued-copy paths (`copy_stream_done`, `narrow_sync`, `order_after_queued` - `conversation_copy.hpp:144-151`,
   :334-346, :298-323) return sync errors without consuming the slot; a queued copy's async failure could in
   principle leave a stale error for a later `check()`. Not the field path (the save syncs inside `copy_nonblocking`,
   which now consumes); left alone for the minimal change. Worth a follow-up if a queued-path exit is ever seen.
3. The `cudaErrorNoDevice` latch (CUDA 13.1, device-less runtime): `cudaGetLastError()` cannot clear it - only
   matters for test design on GPU-less machines (the new test skips there), not for the engine (which requires a
   device).
4. CHANGELOG/VERSION: `### Saguaro 1.3.12 (unreleased)` + `VERSION` = `1.3.12-dev` follow `ad8b6a851`'s pattern;
   the release owner's VERSION + CHANGELOG commit owns the final number and date (gate:
   `serve/test_update.py::test_version_file_is_the_changelog_s_release`).