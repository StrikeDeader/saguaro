# mac-mtl4-encode — Metal 4 command encoding with baked argument tables on the decode window (design)

Status: **design only, not implemented.** The plan's profile gate (the host-encode share of a decode step on an
M2 Max) and its verification loop (a Mac build + a greedy on/off run) need a Mac; this document was written from a
Linux worktree where neither can run and the run brief forbids any GPU work on this host. It follows
`PLAN-mac-mtl4-encode.md`: profile first, EXACT only (greedy tokens identical on/off), behind a switch default OFF
until the Mac's own on/off check. Every file:line citation below was read in this tree (branch
`saguaro/q1-mac-mtl4-encode`, base `ec20e9978`). The MTL4 API surface was read from the metal-cpp vendored in this
repo's **history** (§2's provenance caveat).

## 1. Census: the host encode per decode step today

A "decode step" is one `Window::step` — one window buffer per step, plus the draft chain's buffer per speculative
round. Both cross the boundary through `mtl::Context::run_graph` — `[cb commit]; [cb waitUntilCompleted];`
(`engines/qfn/metal/src/mtl_rt.mm:337-338`, the call at `:328-345`):

| # | command buffer | encoded at | what it carries |
|---|---|---|---|
| 1 | the window | `window.cpp:1433` / `:1453` → `run_ds` (`:1459-1462`) → `run_graph` | the deferred GDN fold if any (`window.cpp:1305`), the PLE rows (`:1306-1311`, `:1314-1353`), all NL layers (`:1313`, `:1354`), the head + argmax (`:1356-1372`) |
| 2 | the MTP draft chain | `window.cpp:2616` → `run_graph` | the catch-up, draft 0 and the steps, one buffer (`:2606-2625`; `mtp_encode` `:2331-2426`) |

Streaming (experts not resident) replaces the single wait with per-cut shared-event handshakes
(`run_graph_seg`, `mtl_rt.mm:347-386`) — out of scope here (§3).

### What the host does per step

The dispatch lists are **already cached per window shape**: `wcache_` (`window.cpp:389-395`) keyed by
`(Tn, head, hp, MAXT+1, pend_fold, sel, mrope, slot)` (`:1411-1412`). A cache hit patches only the QSA inline
arguments and one grid (`:1417-1441` — the `QsaArgs` memcpy at `:1421-1430`); a miss builds the list once via
`encode()` (`:1303-1373`, called at `:1448`). So today's per-step host cost is **the Metal call re-encode itself**,
not list building: `run_graph` makes one command buffer + one concurrent compute encoder, then per dispatch
(`encode()`, `mtl_rt.mm:284-305`): `require_fit` + `setComputePipelineState` + one `setBuffer`/`setBytes` **per
argument** (+ `setThreadgroupMemoryLength`, + the direct or indirect dispatch). Typical window dispatches carry
5-20 arguments: `gemv` 5 (`window.cpp:876-877`), `gdn_step` 12 (`:1005-1010`), `qsa_prep` 20 (`:1043-1050`) —
≈ 7-22 Metal calls a dispatch. The MoE experts' dispatches are already indirect (the grid comes from a device
buffer: `window.cpp:1211`, `:1225`), and the kernel tree has a bake-once replay path for benches (`run_icb`,
`mtl_rt.mm:411-460`) — the classic-API ancestor of what this design does for the engine.

### How many dispatches a step has (structural count)

Qwen4-35B-A3B on the Mac defaults (UD-IQ3_XXS, experts resident, `--mtp`): NL = 40 (`engines/qfn/include/saguaro_qfn/core/compiled_geo.hpp:25`,
`:55` — blk.40 is the in-file MTP block), 10 QSA layers (`l % 4 == 3`) + 30 GDN layers, one conversation group,
PLE on (the n-gram table; load-time `window.cpp:824`). Counting `encode()`/`layer_g()` line by line:

| block | dispatches | where |
|---|---|---|
| GDN layer | 23: `gr_read` 3 (`:895-943`) + qkv/gate/alpha/beta GEMVs 4 + `gdn_step` 1 (`:1001-1014`) + `ssm_out` GEMV 1 (`xprep` skipped while fused, `:376`, `:1017`) | `:982-1018` |
| QSA layer | 26-28: `gr_read` 3 + q/k/v/indexer GEMVs 5 + `qsa_prep` 1 + `qsa_attn` 1 + `qsa_merge` 1 + `attn_output` GEMV 1, + `qsa_score`/`qsa_topk` 2 when `sel` (past 2051 cells or unfused) | `:1019-1104`, `:1058-1076` |
| FFN/MoE block (every layer) | 14: `gr_read` 3 + router GEMV 1 + shared-expert GEMVs 3 + `moe_route` 1 + `swiglu_prep` 1 + `moe_gu` 1 + shared-down GEMV 1 + `moe_down` 1 + `moe_combine_sh` 1, + Hadamard rows 0-2 (Gyro, `:1203`) | `:1105-1237` |
| PLE (window level) | 8: 3 before layer 0 + 5 after (`gr_norm`, the three PLE norms, `ple_conv_add`) | `:1306-1311`, `:1314-1353` |
| head | 6: `gr_read` 3 + output GEMV 1 + `argmax_part` 1 + `argmax_final` 1 | `:1356-1372` |
| draft chain (per round) | ≈ 25-30 a step (`mtp_encode` + `mtp_pick`), one buffer for all steps | `:2331-2426`, `:2606-2625` |

≈ **950-1000 dispatches a T=1 window** (the fold adds some when a commit is pending; batch groups add one
`gdn_step`/QSA chain per group). The count is structural — the tree's own hooks print the exact one per window
(`SAGUARO_METAL_TRACE`, `window.cpp:1713-1715`; `SAGUARO_METAL_KPROF`, `:1665-1667`).

### What it costs, and the share to chase

The tree's own anchor: the strata runtime's graph re-encode measures **~0.17 µs a dispatch on an M5 Max**
(`engines/qfn/metal/src/gpu/runtime.cpp:11-12` — that path is 3 Metal calls a dispatch, `:234-244`). The `mtl_rt`
path is ~7-22 calls a dispatch (§1), so scaling by call count gives ≈ **0.4-0.6 µs a dispatch** (an extrapolation:
the M2 Max's CPU is also slower than the M5 Max anchor). The window's encode is therefore ≈ **0.4-0.6 ms**, against
the M2 Max's ≈ 16-18 ms a token (54.6-62.4 tok/s drafted, `docs/METAL.md:70-73`; 62.0 tok/s, `docs/SPEEDS.md:14`)
— ≈ **2.5-4%**, straddling the plan's ~3% gate. The plan expects 0-5%; the gate (§5) decides.

Measured precedents in this tree's history, all M5 Max: `1f4b6b361` (lazy fold — one buffer removed per round:
commit 0.87 → 0.05 ms/round, +1% tok/s); `026d7cd4a` (draft chain in one buffer — +6-8% at `--spec 4`, including
the per-step host work it removed); `e03c0fa43` (token_chain: 12.01 ms T=1 / 17.23 ms T=3 wall against a 7.27 ms
bound — the GPU work dwarfs the overhead, so the encode share is what is left to chase). The commit+wait component
of the gate's column is bounded by `1f4b6b361`'s 0.87 ms (a whole extra buffer, fold included).

## 2. The MTL4 surface (the pinned metal-cpp; read from the copy vendored in this repo's history)

**Provenance caveat.** The build's pin is Apple's **metal-cpp_26** (`saguaro.py:3507-3508`, SHA-256-checked at
`:3511-3522`; the CI caches the same zip, `.github/workflows/macos.yml:141-158`). That folder is not in the
worktree (setup downloads it). The MTL4 declarations below were read from the metal-cpp vendored in this repo's
history (`src/qwen-metal/metal-cpp` at `ff0b407f9`) — and that copy is **partial**: `MTL4CommandQueue.hpp` includes
`MTL4CommitFeedback.hpp`, which is absent from it, and there is no `MTLFence.hpp` either. Every call must be
re-checked against the pinned metal-cpp_26 headers on the Mac before implementing (§7.5).

- Entry: `MTL::Device::newMTL4CommandQueue()` / `newMTL4CommandQueue(descriptor, error)` (MTLDevice.hpp:471-472).
- `MTL4::CommandQueue`: `commit(buffers[], count[, CommitOptions])` — a **batch** commit of an array of command
  buffers; `signalEvent`/`wait(MTL::Event, value)`; `addResidencySet(s)`. `CommitOptions::addFeedbackHandler`
  (the feedback header is absent from the vendored copy — its shape is unknown here).
- `MTL4::CommandAllocator`: `reset()`, `allocatedSize()`. `MTL4::CommandBuffer`: `beginCommandBuffer(allocator[,
  options])`, `computeCommandEncoder()`, `endCommandBuffer()`, `useResidencySet(s)`,
  `writeTimestampIntoHeap(CounterHeap, index)`. **No commit method on the buffer, and no `GPUStartTime`/`GPUEndTime`
  anywhere in the MTL4 encoder/buffer/queue headers** (verified over all three) — the timing substitute is an open
  question (§7.2).
- `MTL4::ComputeCommandEncoder`: `setComputePipelineState(MTL::ComputePipelineState*)` — the **classic** pipeline
  type, so pipelines do not change; `setArgumentTable(MTL4::ArgumentTable*)`; `setThreadgroupMemoryLength`;
  `dispatchThreadgroups(MTL::Size, MTL::Size)` and `dispatchThreadgroups(MTL::GPUAddress indirect, MTL::Size)`
  (the indirect overload the MoE dispatches need). Base `MTL4::CommandEncoder`: `barrierAfterEncoderStages` /
  `barrierAfterQueueStages` / `barrierAfterStages(MTL::Stages, MTL::Stages, MTL4::VisibilityOptions)` with
  `VisibilityOptionNone/Device/ResourceAlias`.
- `MTL4::ArgumentTable` (+ `ArgumentTableDescriptor`): `maxBufferBindCount`, `initializeBindings`,
  `supportAttributeStrides`; `setAddress(MTL::GPUAddress, bindingIndex[, attributeStride])`, `setResource`,
  `setSamplerState`, `setTexture`. `MTL::Buffer::gpuAddress()` exists (MTLBuffer.hpp:48).
- There is **no table form of an inline (`setBytes`) argument** — the kernels' arg structs are plain PODs read as
  `constant X& [[buffer(i)]]` (the probe's `AxpyArgs`, `probe/mtl_probe.cpp:31-36`), so an inline argument becomes
  a small shared-storage buffer the host writes.

## 3. Design: `SAGUARO_METAL_MTL4` (default OFF)

**Scope: `run_graph` only** — the window buffer and the draft chain buffer. `run` / `run_graph_seg` / `run_icb` /
`warm` and the benches stay classic; streaming is out of scope (its chunked arena buffers, `mtl_rt.mm:218-248`,
would need per-chunk `setAddress`; revisit only if the gate passes and streaming Macs matter).

- **Bake.** For each `wcache_` entry, one `MTL4::ArgumentTable` per dispatch, built at `encode()` time: buffer
  argument `i` → `setAddress(gpuAddress(chunk-of(buf, off)) + off-within-chunk, i)` (the chunk selection is
  `BO()`, `mtl_rt.mm:42-47`); inline argument `i` → a small shared `MTLBuffer` per dispatch, its values written by
  the host. The table is baked once per window shape and lives as long as the `Cached` entry.
- **Per step (cache hit).** The `QsaArgs` patch (`window.cpp:1421-1430`) becomes a memcpy into the baked arg
  buffer — shared storage is CPU-writable, and the engine's serial structure (`run_graph` waits before the next
  round) orders the write against the GPU's read; no hazard. The re-encode is then per dispatch
  `setComputePipelineState` + `setArgumentTable` + [`setThreadgroupMemoryLength`] + `dispatchThreadgroups` =
  **3-4 calls instead of 7-22**.
- **Barriers.** `Dispatch::barrier` (`mtl_rt.h:63`) → the MTL4 encoder's stage barriers with
  `VisibilityOptionDevice` — the mapping from `memoryBarrierWithScope:MTLBarrierScopeBuffers` (`mtl_rt.mm:333`)
  must be verified on the Mac (§7.3): a wrong choice is a correctness bug, not just speed.
- **Buffers and lifecycle.** One MTL4 queue per `Context`; one `MTL4::CommandAllocator`; per `run_graph`:
  `beginCommandBuffer(allocator)` → encode → `endCommandBuffer` → queue `commit(&cb, 1)` → wait → `reset()` the
  allocator for the next round. The engine waits immediately after every commit, so one allocator should be safe;
  the reset-while-in-flight rule must be confirmed on the Mac (§7.4).
- **Invalidation — the design's one correctness trap.** A baked table freezes `gpuAddress`; the classic path
  re-resolves the handle on every encode (`mtl_rt.mm:287-296` via `BO()`), which is why `wcache_` survives K/V
  growth today. `kv_resize` (`window.cpp:3226-3252`; its `re` lambda `:3229-3234` is alloc_lazy + memcpy +
  free_lazy + assign-in-place) re-creates `kq`/`vq`/`ksc`/`vsc`/`pooled` — and the shared tables when the capacity
  changes — mid-conversation, and the cache key (`:1411-1412`) carries no generation. The design must **rebuild
  (or drop) the baked tables whenever a bound buffer is re-created**: hook `kv_resize` (and the arena `rewrap`,
  `mtl_rt.mm:277-282`, out of scope with streaming), or add a resize generation to the key. A stale address would
  read the freed old buffer.
- **Wait + timing.** MTL4 exposes no `GPUStartTime`/`GPUEndTime` (§2), so `run_graph`'s return (`mtl_rt.mm:343`)
  and the profile hook's GPU column (`window.cpp:1675`, `:1691-1697`) need a substitute:
  `writeTimestampIntoHeap` (counter heap), `CommitOptions` feedback, a fence, or the queue's event wait. Settle it
  on the Mac (§7.2). EXACT does not depend on the choice — timing is measurement, not work.
- **EXACT argument.** Same pipelines (`MTL::ComputePipelineState` untouched), same binding addresses and values,
  same dispatch order, same barriers, same kernels (the MSL is unchanged, compiled at run time, `mtl_rt.mm:98`) —
  the GPU sees the identical command stream; only the host call structure changes. Greedy on/off token identity is
  the acceptance test (the house standard: `1f4b6b361` and `026d7cd4a` both shipped on it).
- **Switch + fallback.** `SAGUARO_METAL_MTL4=1`, default OFF, read once like `fuse_` (`window.cpp:376`);
  capability gate `Context::supports_metal4()` (`mtl_rt.mm:69-72`); unsupported → the classic path, byte-identical;
  switch off → today's code path, unchanged (the new code sits beside it, not inside it).
- **Change surface.** `engines/qfn/metal` only — `mtl_rt.h`/`mtl_rt.mm` (the MTL4 queue/allocator, table baking,
  a `run_graph_mtl4`), `window.cpp` (the `Cached` entries carry tables + arg buffers; the patch path memcpys;
  `run_ds` `:1459-1462` picks; the `kv_resize` invalidation). The plan's other named area — the shared `spec/` and
  `program/` sources — needs **no change**: the host loop, `verify`/`mtp`/`generate` are untouched. No MSL change.
  No NOTICE.md credit (no DankAttn code is ported — §7.6).

## 4. macOS/SDK version gates (the plan: "stated")

- **Compile:** the metal-cpp headers are self-contained (the MTL4 headers include only metal-cpp's own) and resolve
  classes/selectors at run time through the ObjC runtime (`_MTL_PRIVATE_CLS`/`_MTL_PRIVATE_SEL`) — MTL4 calls
  compile on any CI runner's SDK; the `qfn-metal` job (`.github/workflows/macos.yml:127-180`, `macos-latest`)
  compiles the engine and every `tests/*.cpp` on every push, and the new code must compile there. No Xcode-26
  requirement at compile time (confirm against the pinned headers on the Mac, §7.5).
- **Run:** macOS ≥ 26 **and** `MTLGPUFamilyMetal4` (`mtl_rt.mm:69-72`: `@available(macOS 26.0, *)` +
  `supportsFamily`). On older macOS the MTL4 classes do not exist — an alloc would fail or crash — so the
  capability check is mandatory, not an optimization.
- **The M2 Max question:** the M2 Max is Apple9 (the tree's device strings, `runtime.cpp:396`); whether it reports
  `MTLGPUFamilyMetal4` is not knowable from this tree. `probe/mtl_probe.cpp:65-68` prints the families including
  metal4; `tests/mm_bench.cpp:22` and `tests/rt_bench.cpp:229-230` print `supports_metal4`. **If the M2 Max reports
  metal4=0, the MTL4 path can never run on the plan's profile machine and the item is moot there** — the first Mac
  check (§5 step 0) decides the task's fate on that machine.
- **MSL:** unchanged, compiled at run time (`mtl_rt.mm:98`) — no kernel-side gate.

## 5. The profile gate (the plan's first step; no code needed)

**Step 0 (feasibility):** on the M2 Max, run the family probe (`probe/mtl_probe.cpp`, or any
`supports_metal4` printer) — §4. If metal4=0, stop: the item cannot run there, and this design stays a design for
Metal4-family Macs.

**Step 1 (the gate):** build the documented way (`engines/qfn/metal/CMakeLists.txt:11`; the CI mirrors it,
`macos.yml:127-180`) or `./saguaro.sh --setup --backend metal`, and run a greedy decode on the `docs/METAL.md:70-73`
config (Qwen4-35B-A3B UD-IQ3_XXS, experts resident, `--mtp`) with `SAGUARO_METAL_PROFILE=1`. Flag note (the sibling
review's N2, verified here): the engine binary errors on unknown flags (`generate.cpp:3562-3568`) — `--bench` is
`saguaro.py`'s (`saguaro.py:109`); use the engine's `--tokens-file` (`generate.cpp:1043`, `:3182`) or
`./saguaro.sh --bench`.

Read the `Window` destructor's per-class lines (`window.cpp:1670-1685`):
`host before P, run_graph R (GPU G, so encode/submit/wait E), patch+finish F`, plus the commit/draft lines. The
gate's number = **(E_window + E_draft + E_commit) / (round wall)** per window class. `SAGUARO_METAL_TRACE=1` adds
per-window wall vs GPU + the dispatch count (`:1713-1715`); `SAGUARO_METAL_KPROF=T` attributes the GPU side per
kernel class (`:1665-1667`). Serve path: `SAGUARO_DECODE_TIMING=1` (`generate.cpp:24780`, `:8692`).

**Decision rule (the plan's):** share under ~3% → stop, skip the implementation (the plan expects 0-5%; §1's
extrapolation is 2.5-4% — inside the gate's uncertainty, hence the measurement). At or over 3%: implement §3 behind
the switch, then steps 2-4.

**Step 2 (build + EXACT):** the Mac build; greedy on/off token identity over the same corpus
(`SAGUARO_METAL_MTL4` off vs on — the house A/B).
**Step 3 (payoff):** the tok/s A/B on the M2 Max, off vs on; compare against the gate's share.
**Step 4 (fallback):** on a non-Metal4 Mac, or with the switch off, the path is byte-identical to today's.

## 6. Why this run did not implement it

- This worktree is a Linux host: `engines/qfn/metal` refuses to configure off macOS
  (`engines/qfn/metal/CMakeLists.txt:18-20`), `mtl_rt.mm` is Objective-C++ (`#import <Metal/Metal.h>`, `:4`) and
  `runtime.cpp` needs metal-cpp + the ObjC runtime (`:13-17`) — neither compiles here; not even `-fsyntax-only`
  reaches `window.cpp`/`mtl_rt.mm` (the standing note from the MP rounds: `85d991c14` checked the **shared**
  sources via `generate.cpp -fsyntax-only` through `include/metal_compat` with `-DSAGUARO_GPU_METAL=1`, and
  `window.cpp` was "NOT compiled here … every line of this diff"). No code changed this run, so nothing needed
  building.
- The plan's gate (profile on the M2 Max) and its verification loop (Mac build + greedy on/off identity + tok/s
  A/B) need the Mac; the run brief forbids any GPU run on this host and leaves them to the manager.
- The MTL4 wait/timing mechanism is unresolved (§2, §3): shipping an encode path whose completion semantics are
  guessed would violate the plan's EXACT-only rule.
- Precedent: the sibling task under the same constraints (mac-spec-syncs → `docs/design/mac-spec-fuse.md`,
  `8e01b8f06`) delivered census + design + recipe from this situation; its review (`0111ae9a9`) endorsed it as
  matching the plan's profile-first gate.

## 7. Open questions

1. **The M2 Max's `MTLGPUFamilyMetal4` support** (the probe, §5 step 0) — whether the item can run on the profile
   machine at all.
2. **The MTL4 completion + timing mechanism** — no `GPUStartTime`/`GPUEndTime` in the MTL4 headers (verified):
   `writeTimestampIntoHeap` vs `CommitOptions` feedback vs fence vs the queue's event wait; the profile hook's GPU
   column depends on it. `MTL4CommitFeedback.hpp` is absent from the vendored copy, so its shape is unknown here.
3. **The barrier mapping** (`memoryBarrierWithScope:MTLBarrierScopeBuffers` ↔ stage barriers +
   `VisibilityOptions`) — verify on the Mac; a wrong choice is a correctness bug.
4. **The allocator/buffer lifecycle** — `reset()` while a committed buffer may be in flight; the engine's
   wait-immediately pattern should make it safe; confirm.
5. **The API surface was read from the partial vendored copy in history** — re-verify every call against the
   pinned metal-cpp_26 headers on the Mac before implementing.
6. **`REPORT-dankattn-metal.md` and DankAttn's `engine/core/mtl4.h` are unreachable**: the report lives outside this
   worktree (`/data/llm/logs/opencode-dev/plans/later/burst-edit/`; the run brief forbids reading outside it) and
   is absent from this repo's history (verified: `git log --all --diff-filter=A -- '*REPORT-dankattn*' '*dankattn*'`
   is empty; `-S dankattn` matches only the burst-replay/burst-a commits that document the absence; no DankAttn in
   the tree or in `ref/`). The design is reconstructed from the plan's one-line description plus the pinned
   metal-cpp's surface; if the report becomes reachable, its numbers may replace §1's extrapolation. No code is
   ported, so NOTICE.md carries no credit (the plan: "credit in NOTICE if code is ported").
7. **The ~950-1000-dispatch count is structural** — the Mac's hooks print the exact one. If commit+wait (not
   encode) dominates the gate's "encode/submit/wait" column, the tables buy less than §1's estimate; the sibling's
   fuse-round design (one buffer per round) is the complementary lever, and the two are independent.
8. **The `kv_resize` invalidation (§3) must land before any on-run** — it is the design's one correctness trap.