# Recorded steps: can a buffer move or be freed under a live recording?

Audit of 2026-12-25 (the code of 1.4.1-beta.1). Reading only: no build, no card run, no
engine run. Every claim below is from source unless marked **[INFER]**.
"Recorded step" = a CUDA graph (or the Glimmer prepared-stage equivalent) whose
replay re-uses kernel/copy parameters baked at capture.

## Faults first

### F1 — Glimmer: failed growth frees buffers before the generation bump
**Fixed in 1.4.1-rc2:** a growth allocates before it frees, and the generation moves before
any allocation (`models/glimmer/glm_devbuf.hpp`, `glm_work.hpp`). As it was in beta.1:

`models/glimmer/glm_model.cpp:117-126` `DevBuf::ensure` frees the old buffer
(`gm::dev_free(p)`, `p = nullptr`) *before* `gm::dev_alloc`; a failed alloc
(`models/glimmer/glm_mem.cu:46-49`, throws via `ok`) leaves the buffer empty with
its `bytes = 0`. In `ensure_lanes` (`:2345-2352`) the order is
`grow(m)` → `step_logits.ensure(...)` → `++ws_gen`. If `step_logits.ensure`
throws, `ws_gen` is not bumped and `lane_cap` is unchanged, so prepared stages
keyed on the old `ws_gen` (`:2224-2226`) still match and replay against a freed /
null `step_logits`. `ensure_lanes` is called outside the `try` in `begin_step`
(`:2427`), so the exception escapes rather than falling back to the direct walk.
`grow` (`:1256-1278`) has the same shape at member level: `++ws_gen` happens
first (safe for prepared stages), but `mp->w.owned(m)` may throw mid-member with
`cap` still the old value and `p[]` pointing at freed `own[]` buffers.

### F2 — ds4: static sites are shape-checked only, not pointer-checked
`graphs_refill` (`src/ds4/ds4_model.cu:26170+`) refuses a static entry only when
kernel, arg count, arg sizes, grid, block or smem move. Pointer *values* are
compared only in the debug probe (`graphs_debug()` memcmp, "only reported,
never refused"). `Dyn` sites are re-fed (`cudaGraphExecKernelNodeSetParams`),
so a pointer that moves and is *not* marked `Dyn` replays its capture-time
address silently. `graphs_match` (`:26287+`) skips non-kernel nodes ("the
copies, the events: content-addressed at replay").
**[INFER]** the concrete failure: a window whose static kernel takes an
expert-cache / tail address that the elastic take re-maps between windows
(`DS4_ELASTIC_TAKE`, `src/ds4/ds4_model.cu:11408+`, `src/ds4/ds4_elastic.hpp:108`)
replays into unmapped or re-owned memory. No such site was proven to exist;
the hazard is that the check cannot see it.

### F3 — ling: capture failure leaves the stream capturing
`src/ling/ling_model.cu:3936-3940` (decode) and `:6262-6266` (window) call
`cudaStreamBeginCapture` then `CK(cudaStreamEndCapture)`. If `EndCapture` or
`cudaGraphInstantiate` throws, `graph_ready` stays false and the next call
re-enters `cudaStreamBeginCapture` on a stream already in capture mode.
**[INFER]** — `CK` throws; no abort/reset of the capture was found.

## Per-engine tables

### ds4 — opt-in whole-window graphs (`SAGUARO_DS4_GRAPHS`, off by default)

| Question | Answer |
|---|---|
| Recording | Journal in `src/ds4/ds4_pdl.cuh`; `graphs::note`, `kMaxEntries = 8192`, `kMaxArena = 8 << 20` (`src/ds4/ds4_kernels.cu:47-56`). Bucket per (seq, T, spec, phase). |
| Larger shape | Fill runs the host path once with launches suppressed; `graphs_refill` re-feeds `Dyn` sites; static shape move → recapture; refusal disarms graphs for the run (`src/ds4/ds4_model.cu:25955+`, `:26170+`). |
| Give-way / regrow / failed alloc | Elastic KV uses a fixed VMM reservation VA (`src/ds4/ds4_elastic.hpp:108`); grow maps into `b.va`, release gives granules, not the reservation. |
| What drops the recording | `graphs_match` failure, capture error, journal overflow → `disarm(...)` + eager run (`:26856+`). Static pointer drift: nothing (F2). |
| Verdict | Shape-safe, pointer-value blind. **Fault F2 (inferred).** |

### ik2 — resident / block / parallel / TP / draft graphs

| Question | Answer |
|---|---|
| Recording | `FastGraph g_fgraph[4]` by `OutMode` (`src/ik2/ik2_main.cu:3975+`); `g_bgraph[T][4]`, `g_pgraph` by slot key, `g_tpgraph[4]`, draft graph keyed on `anchor_h` identity. |
| Larger shape | New `T` / slot key → new entry. `block_init`/`par_init`/`tp_init` allocate once at load (`:7810`, `:8786`, `:9730`); per-call data goes through device-side tables written before capture/replay (e.g. `g_blk.blob` via `cudaMemcpyAsync` into a fixed device array). |
| Give-way / regrow / failed alloc | KV grows map into a fixed VMM base; `kv_grow` failure rolls back (base unchanged). Expert residency is read per token from `Layer::tab_blob` (`:5840`); demoted experts read from pinned RAM, no slot (`:1935`, `:2417`, `:2633`). Dynamic offload (`g_off_dynamic`, `:1026`) keeps its plan device-side (`cls_dyn`), read by the graph. |
| What drops the recording | `g_fgraph` invalidated on slot change; other entries are keyed, not dropped. No explicit drop found for `g_bgraph`/`g_pgraph`/`g_tpgraph` — acceptable only because their backing arrays are load-fixed. |
| Verdict | Safe by indirection (fixed VA + device-side tables). **[INFER]** block/TP bodies read no host-side pointer that can move. |

### ling — per-conversation decode / window graphs

| Question | Answer |
|---|---|
| Recording | `Gpu::GraphSet` per bound conversation (`src/ling/ling_model.cu:3932+`, `:6261+`); position via device buffer `d_step`, written by `set_step`/`set_step_win` before capture and replay. |
| Larger shape | `wgraph[W-1]` per window width; KV elastic `kv_back_gpu` (`:390`) maps into the fixed `kv_base` reservation, doubling/tile-rounded; `kv_unback_gpu` (`:494`) unmaps only above `tok_end`. |
| Give-way / regrow / failed alloc | `pool_give_gpu` (`:605`) syncs, calls `graphs_off` (`:702`, destroys every conversation's exec + graph), then unbacks expert slots. `kv_back_gpu` failure drops a parked conversation then calls `pool_give_gpu` (so graphs die before the unback). |
| What drops the recording | `graphs_off` — the only drop path. `kv_drop_conv` does not call it; safety rests on `kv_conv_advance` re-backing the same VA before replay. **[INFER]** a replay before the re-back would read unmapped KV. |
| Verdict | Safe on the paths checked. **Fault F3 (inferred)** on capture failure. |

### mm3 — per-shape layer graphs

| Question | Answer |
|---|---|
| Recording | `GraphEntry` map (`src/mm3/mm3_model.cu:4455+`), key: tokens, head rows, `nblk = cur_pos / g.blk + 1`, residual buffer `d.h`, bound sequence, `rseq`/`rpos`; `kGraphKeep = 12`. |
| Larger shape | `ctx_ensure` before every forward (`:5191`, `:5721`, `:5836`, `:5870`); VMM ranges have a fixed base. `ctx_fit` (`:5856`) pairs `ctx_trim` with an immediate re-grow at the same VA. |
| Give-way / regrow / failed alloc | `ctx_trim` (`:744`) unmaps above `n` but does not clear graphs — safe only because `ctx_fit` re-grows before the next forward. `ctx_ensure` failure → `ctx_take` + retry; `can_take` false returns false before the chunk. |
| What drops the recording | `graphs_clear()` from `ctx_take` (`:829`), `read_end` (`:891`), `ctx_give` (`:961`), destructor (`:1346`). Capture failure (`body(true)`) falls back to `graph_on = false` + `body(false)` retry. |
| Verdict | Safe on the paths checked. **[INFER]** `ctx_trim` outside `ctx_fit` would replay against an unmapped tail. |

### hy4 — no recorded steps

| Question | Answer |
|---|---|
| Recording | None. `grep cudaGraph\|hipGraph\|GraphExec\|BeginCapture\|EndCapture src/hy4/` returned nothing; "capture" hits are state-save to RAM (`src/hy4/hy4_main.cpp:786`, `:954`, `:1034`). |
| Larger shape / give-way | Elastic K/V is arithmetic only (`src/hy4/hy4_elastic.hpp`); VMM uses a fixed address (`src/hy4/hy4_model.cu:4395`, "The address never moves"). |
| What drops the recording | Nothing — there is no recording. |
| Verdict | No hazard. |

### glm — three pieces

#### glm-5 core (`src/core/`) — per-layer decode graphs

| Question | Answer |
|---|---|
| Recording | `LayerGraphs` (`src/core/glm_layer_graphs.hpp`): key `Rc`, `Ro`, `all_resident`, `pipe_t`, `turbo`, `mw`, `mf` — no position, KV base, or expert pointer. DFlash graphs (`src/core/glm_dflash.cu`) keyed by `B`/`head_type`/`head_mma`/`head_w`/`s`, load-fixed buffers, position via `dyn_d`. |
| Larger shape | `seq_grow` before enqueue in `fast_layers` (`src/core/glm_fast_path.cu:8670`); elastic VMM maps into a fixed base. |
| Give-way / regrow / failed alloc | `pool_grow_arena` (`src/core/glm_model.cu:2590+`) reallocates the arena, then clears `kda_graphs` iff `captures > 0` (entries exist iff `captures > 0`). `seq_release` (`src/core/glm_multi.cu:1099-1140`) unbacks elastic regions with no clear — but `seq_grow` re-grows the same base before the next replay. `pool_give`/`lend_slots` (`src/core/glm_multi.cu:591`, `src/core/glm_prefill.cu:1935`) rewrite the device expert table `F->tab` in place via `tab_update` after `fast_boundary`. `score_rows` (`src/core/glm_model.cu:2570+`) doubles a side buffer on the reference path only. |
| What drops the recording | `pool_grow_arena` only, plus capture-failure fallback (`kda_graph_broken`, `src/core/glm_fast_path.cu:8685+`). |
| Verdict | Safe on the paths checked. **[INFER]** `all_resident` refresh depends on the boundary/preload sync `lend_slots` runs. |

#### `models/glm` — wrapper only

No graph capture of its own (`models/glm/glm_runtime.cpp` calls
`maya::core::Glm5Model` unchanged). Inherits the glm-5 core verdict.

#### Glimmer (`models/glimmer`) — prepared stages

| Question | Answer |
|---|---|
| Recording | `Prepared` stages keyed by `(stage, m, splits, gen = ws_gen)` (`models/glimmer/glm_model.cpp:2222-2248`); one per shape, LRU-evicted at `kPrepared = 64` per stage. Bodies read only members' fixed buffers. |
| Larger shape | `grow(m)` (`:1256`) bumps `ws_gen` *before* re-basing owned buffers; `ensure_lanes` (`:2345`) re-bases `step_logits` and bumps `ws_gen` after. |
| Give-way / regrow / failed alloc | `DevBuf::ensure` (`:117-126`) frees before allocating. Failed `dev_alloc` in `ensure_lanes` leaves `ws_gen` unbumped (F1); failed `owned()` in `grow` leaves `p[]` stale. `launch_step` calls `grow(m)` again (`:2430`). |
| What drops the recording | Nothing destroys prepared stages on re-base; staleness is by `ws_gen` mismatch at lookup. On failed growth the generation is exactly what does not move. |
| Verdict | **Fault F1 (proven in code; fixed in 1.4.1-rc2).** |

### qfn — layer / token / verify / MTP graphs

| Question | Answer |
|---|---|
| Recording | `GraphRegistry` (`engines/qfn/include/saguaro_qfn/core/graph.hpp`): kernel arguments are baked at capture and never re-read; per-step values must be device-buffer data. Per-layer `pre`/`post` graphs (`engines/qfn/src/core/session.cpp:612+`), token graph, verify window/commit graphs (`engines/qfn/src/core/verify.cpp:3156+`), MTP graphs (`engines/qfn/src/core/mtp.cpp:1610+`). |
| Larger shape | `VmmRange` reserves a fixed VA (`engines/qfn/include/saguaro_qfn/core/vmm.hpp:49+`); `map_range`/`unmap` only change physical backing at the same address. |
| Give-way / regrow / failed alloc | Host elastic pools are the moving part: `host_prefix_reregister_locked` (`engines/qfn/src/core/layer.cpp:1031`) unregisters/re-registers and rewrites owner `host` pointers. Guarded by `HostGate` (`engines/qfn/include/saguaro_qfn/core/host_gate.hpp`): enqueues enter the gate, give-backs take it exclusive, drain, sync, then un/register; every unregister bumps the pool `epoch`. Captures hold reader gates and stamp the epoch *at entry* (`session.cpp:612`); replays check `host_graph_stale` inside the gates (`session.cpp:702+`, `verify.cpp:3656+`). `host_grow_solo` runs before capture/replay in the verify path (`verify.cpp:3740`). |
| What drops the recording | `drop_host_graphs()` (`verify.cpp:3599`) destroys all exec banks and zeroes `host_epoch_`; MTP/session sets are re-captured when the fold moves (`mtp.hpp:327-330`). Failed `map_range` leaves what landed mapped and returns false — no partial-VA move. |
| Verdict | Safest of the set: the epoch/gate design closes the host-base race the audit was looking for. **[INFER]** device-VMM unmaps are safe only because replay never reads a position past the mapped prefix (the `backed` bound, `host_gate.hpp:54+`). |

## Summary

| Engine | Moving buffer under a live recording? | Drop point |
|---|---|---|
| ds4 | Shape: no. Pointer values: unchecked (F2, inferred) | `disarm` on match/capture failure |
| ik2 | No (fixed VA + device-side tables) | Keyed entries; `g_fgraph` on slot change |
| ling | No on checked paths; capture failure (F3, inferred) | `graphs_off` in `pool_give_gpu` |
| mm3 | No on checked paths (`ctx_trim` outside `ctx_fit` inferred) | `graphs_clear` in `ctx_take`/`read_end`/`ctx_give` |
| hy4 | No recorded steps | — |
| glm-5 core | No on checked paths | `pool_grow_arena` only |
| models/glm | Wrapper; inherits glm-5 | — |
| Glimmer | **Until 1.4.1-rc2: failed growth (F1, proven)** | `ws_gen` (did not move on a throw) |
| qfn | No (epoch + gates) | `drop_host_graphs` on stale epoch |

The common safe pattern is a fixed VMM reservation plus indirection through a
device-side table, or an epoch/gate that fences give-backs against replays.
The two places that break it are the opposite shapes: ds4 checks shape but not
pointer values, and Glimmer freed before it bumped the generation (until 1.4.1-rc2).
