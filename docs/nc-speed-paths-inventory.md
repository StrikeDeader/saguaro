# NemoChonk speed paths: inventory for nc-paths-prep-142 (step 1)

Base `saguaro/q1-int-141l`. Source of the item: `ref/FOLLOWUPS-141.md` (`nc-speed-paths-elsewhere`):
on the P40 (sm_61) all speed paths were off (UD-IQ2_XXS 1,788 ms a step, a 1,941-token read 364 s);
with `STEP=eager PICKS MMVQ MOE_READ GDP_SCAN FUSE_* =1` (no `READ_TC`) by hand it was 312 ms a step.
This file lists what `dev::settle` decides, what each path needs from a card, and whether the
sm_61 and HIP gfx1201 builds have the code. It changes no behaviour; step 2 gates on it.

## Where the switches are read

- `models/nemochonk/model/nc_dev.hpp:17-27` — `dev::Switches`: six fields, `-1` = not named in the
  environment. `nc_dev.cpp:447-463` (`switches()`) parses them once: `NEMOCHONK_PICKS`,
  `NEMOCHONK_MMVQ`, `NEMOCHONK_MOE_READ`, `NEMOCHONK_GDP_SCAN`, `NEMOCHONK_READ_TC` (`on()`:
  first character not `'0'`; empty/unset = `-1`), and `NEMOCHONK_STEP` (`'0'`→0, `'e'`/`'1'`→1
  eager, anything else→2 recorded, unset→`-1`).
- `nc_dev.cpp:481-495` (`settle()`) — called from `nc_model.cpp:703` (bind, before the first plan)
  and `nc_spec.hpp:309` (`describe()`). Today: if any field is `-1`, `measured` = every named card
  has `generation() == 75` (`nc_dev.cpp:472-479`, CUDA `major*10+minor`, 0 on CPU/fake/HIP);
  unset fields take `measured`, `step` takes `2` if measured else `0`; `moe::pick_wide()` follows
  `picks`. The load log prints the resolved values at `nc_model.cpp:705-710`.
- `NEMOCHONK_COUNT_USE` (`nc_dev.hpp:26`, `nc_dev.cpp:456-457`) is a profiling switch, not a speed
  path: it forces `step_mode()` to 0 (`nc_step.inc:9`). Out of scope.

## The six `dev::settle` switches

| Switch (field) | What it does | Needs from the card | sm_61 (P40) build | HIP gfx1201 build |
|---|---|---|---|---|
| `NEMOCHONK_STEP` (`step`, `nc_dev.hpp:24`) | Prepared decode step: `1` = eager `nc_step.inc` walk over `kernels/step_tab.cu` tables; `2` = same walk captured as a CUDA/HIP graph and replayed (`nc_step.inc:382-446`, `dev::record` `nc_dev.cpp:143-198`) | **CUDA sm_75+ tensor cores**: the step attention uses `mma_f16`/`ldmatrix` (`kernels/attn_tc.cuh:32-60`, `__CUDA_ARCH__ >= 750` else `__trap()`), and `step::supported()` requires `tensor_cores()` (cc ≥ 75) at `step_tab.cu:300-302`. HIP stubs return `false`/no-op (`step_tab.cu:9-23`). Graph capture itself is excluded on sm_61 (`nc_graph.cpp:172`) and `record()` returns `nullptr` on CPU/fake, falling back to eager (`nc_step.inc:434-446`). No bf16 needed (FP16 tensor-core tiles, FP32 state). | **No** — `supported()` false, falls back to the general walk, but the switch stays "on" in the log. | **No** — HIP stubs; same fallback. |
| `NEMOCHONK_PICKS` (`picks`, `nc_dev.hpp:23`) | Experts pick-by-pick (one block a pick, all quant types, up to 640) instead of only MXFP4/Q8_0 up to 64: `pick_wide()` (`moe/moe_pick.hpp:35-39`) read by `moe_gpu.cu:1380` and `:1639` (`moe_gpu_direct`'s cap). Kernels `moe/moe_pick.cu` (llama.cpp `vec_dot_*` products, `common.cuh`/`vecdotq.cuh` from the ggml-CUDA copy). | **CUDA build with the MMQ library**: `moe_pick.cu` is compiled only inside the `nemochonk_moe_read` library, gated `TARGET maya_mmq AND MAYA_ENABLE_CUDA AND _maya_mmq_glu` (`models/nemochonk/CMakeLists.txt:116-128`). No tensor-core or bf16 requirement in the kernels themselves (warp 32-lane dot products). If the hooks are not installed `pick_type()` is false and the old dispatch runs (`moe_gpu.cu:1380`). | **Yes, if the MMQ library built** — CUDA; the manual P40 run used it. | **No** — the library is CUDA-only; `pick_hooks()` stays null, so the switch is inert but misleadingly "on". |
| `NEMOCHONK_MOE_READ` (`moe_read`, `nc_dev.hpp:20`) | A prompt read's routed experts as grouped integer products (llama.cpp MMQ tiles): `moe_read_ready()` (`nc_ops_gpu.cu:1084-1085`, needs `T >= 64` and `L.grouped`), `moe_read_reserve()` (`:1094-1116`), `moe/moe_read.cu`. | **CUDA build with the MMQ library** (same CMake gate as PICKS; `NEMOCHONK_MOE_READ=1` defined only there, `CMakeLists.txt:126`; without it `nc_ops_gpu.cu:1167-1177` stubs answer `false`/`0`/no-op). Runtime gate per layer: `rd::supported()` (`moe_read.cu:278-297`) — expert types, `lat`/`ffn` % 256, and a `ggml_cuda_mmq_get_config` tile that fits the card's shared memory; refused on Blackwell (`BLACKWELL_MMA_AVAILABLE`). MMQ tiles use int8 tensor cores where the card has them; the config lookup is what decides, not a fixed cc floor. | **Yes, if the MMQ library built** — and the layer's config fits; the manual P40 run used it. | **No** — CUDA-only library; stubs answer false. |
| `NEMOCHONK_GDP_SCAN` (`gdp_scan`, `nc_dev.hpp:21`) | The GDP recurrence as one warp per state column (`kernels/gdp_scan.cu`), for reads and steps, instead of the chunked scan / per-position step loop (`nc_model.cpp:1245`, `:1397-1404`). | **CUDA or HIP** with a warp of 32 (`__shfl_xor_sync` reductions, `gdp_scan.cu:32-43`); plain FP32, no tensor cores, no bf16. The file is a single source: `cuda_runtime.h` or `hip/hip_runtime.h` (`gdp_scan.cu:8-12`). The consumer also requires `dev::on_device()` (`nc_model.cpp:1245`). | **Yes** — the manual P40 run used it. | **Yes** — single source; HIP compat provides the shuffle intrinsics (`include/saguaro/hip_compat/intrinsics.hpp:311-314`). |
| `NEMOCHONK_READ_TC` (`read_tc`, `nc_dev.hpp:22`) | A read's sparse attention on tensor cores: indexer's INT8 scores and the attention (`nc_ops_gpu.cu:661`, `:671`, `:782`), `kernels/read_attn.cu`. | **CUDA sm_75+ tensor cores**: `mma_s8` (m8n8k16 INT8) and `mma_f16` (m16n8k8 FP16) plus `ldmatrix` (`attn_tc.cuh:32-60`, `__CUDA_ARCH__ >= 750` else `__trap()`); `read_attn.cu:1` says "Turing's (and later) tensor cores". HIP stubs return `false` (`read_attn.cu:20-27`) and the caller falls back to the general kernels (`nc_ops_gpu.cu:671-672`). No bf16 (FP16 tiles). | **No** — compiled-in kernels would trap; the manual run left it off. | **No** — HIP stubs, general kernels. |
| `NEMOCHONK_MMVQ` (`mmvq`, `nc_dev.hpp:25`) | UD files' K-quant dense rows (Q4_K/Q5_K/Q6_K, plus IQ4_XS by name) on the native MMVQ family instead of the tiled path (`nc_ops_gpu.cu:154`, route decision `kernels/mm_route.hpp:76-80` over `glm_mmvq.hpp`). | **CUDA or HIP** (the native kernels run on both). The interleaved (IL) kernels are CUDA-only (`src/kernels/cuda/native_mmvq.cu:1830` `#if !defined(__HIPCC__)`); on HIP the route passes cc 0 and takes the multi-column kernels (`nc_ops_gpu.cu:157-169`, `mm_route.hpp:51-53`). IL tables exist for sm_75 and sm_61 (`glm_mmvq.hpp:106-121`); gfx1201 has no IL row and uses the multi-column / tensor-core route there. No bf16 requirement (INT8 Q8_1 activation blocks). | **Yes** — IL cells measured on the P40 itself (`glm_mmvq.hpp:46-48`). | **Yes** — multi-column kernels; the route's gfx1201 answer. |

## Other speed switches (not set by `dev::settle`)

These are read-once statics or per-call guards outside `settle()`. They ship **off** (unset = off)
and each already declines on a build that cannot run it; step 2 leaves them alone and step 4 keeps
their defaults:

- `NEMOCHONK_FUSE_QUANT` / `NEMOCHONK_FUSE_NORM` (`kernels/nc_fuse.hpp:15-22`; consumers
  `mm_launch.cu:468`, `moe_gpu.cu:1506` and `:1713`, `nc_model.cpp:1498` and `:1671`). Warp-based
  fusions in CUDA/HIP single sources; shared-memory cap `kFuseShmMax` = 40 KiB (`nc_fuse.hpp:28`).
  No arch floor found; on a CPU build the launchers are not compiled, so the switch is inert.
- `NEMOCHONK_MMVQ_IL` (+ `NEMOCHONK_MMVQ_IL_ROWS`, `kernels/mm_il_table.hpp:150-160`). Per-card
  rows-a-warp tables for the decode GEMVs; tables ship for sm_75, sm_61 and gfx1201
  (`mm_il_table.hpp:54-83`), the sm_61/gfx1201 tables are design defaults, not yet card-measured.
  HIP builds have no IL kernel (`native_mmvq.cu:1923-1935` stubs), so the call falls back.
- `NEMOCHONK_GDP_FUSED` (`nc_model.cpp:1224-1241`, `NcModel::gdp_fused_active()`), the fused GDP
  prep/step (`kernels/gdp.cu:354-387`, single source CUDA/HIP). Entries decline shapes they do not
  cover and the caller keeps the plain chain (`nc_model.cpp:1324-1332`).
- `NEMOCHONK_GDP_ROLLBACK=replay` (`nc_model.cpp:2301-2325`, `replay_on()`): host-side verify
  rollback by replay; gated on the geometry fitting the window slot. Unset/`snapshot` = the old
  snapshot path.
- `NEMOCHONK_GDP_CHUNK` / tier (`opt_.gdp_chunk`, `kernels/gdp_chunk.hpp:46-93`): tier selection is
  already by capability — FMA on sm_61 / HIP without WMMA, Wmma sm_70+, Sm75 sm_75+, HipWmma on
  gfx11/gfx12 (`gdp_chunk.hpp:172-197`). Not a `dev::settle` switch.

## Defaults (step 4: unchanged)

No default moved. `settle()`'s unset (`-1`) arms are exactly the pre-change ones: every
unset switch takes `measured` (all named cards CUDA sm_75), `step` takes `2` (recorded)
when measured else `0` (`nc_dev.cpp:513`, `:525`; `measured_cards()` is the old
`generation(d) == 75` test). The gate only touches **explicit** requests that a build/card
cannot run, forcing them off with a log line; an explicit request on a runnable card is
kept. The key is capability (CUDA cc / HIP gcn key), never a product name — no `T4`/`P40`/
`9070` string appears in the gate. Non-`settle` switches were not touched: `GDP_FUSED`,
`GDP_ROLLBACK`, `MMVQ_IL` and `FUSE_*` stay off when unset. Unmeasured switches therefore
ship off on sm_61 and gfx1201 until `tools/card_tests/nc_paths.py` measures them.

## What step 2 must do

`settle()` today only sets **unset** switches by the sm_75 test. An explicit `=1` for a path the
build/card cannot run stays on (log says so) and then either falls back silently (STEP, READ_TC via
`supported()`/stubs) or traps (`attn_tc.cuh`'s `__trap()` if a sm_61 build ever reached a
tensor-core kernel) or is inert (PICKS/MOE_READ on HIP). Step 2 forces such explicit requests off
with one clear log line, keyed on backend + arch (CUDA cc / HIP gcn key), never on a product name,
and keeps the unset defaults exactly as they are (measured = every card CUDA sm_75).
