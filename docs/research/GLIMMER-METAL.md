# Muse Glimmer 1.5 on Metal: design

Rule (D-044, Ken 12-24): one project that works in both places. Metal adds a device layer and kernels, nothing else.

## 1. Shared, Metal's own, and what has to change

**Shared, used as it is:** `glm_model.cpp` (the walk, its segments, capture and replay), the K/V stores and record formats,
`glm_graphs.hpp`, `glm_place.hpp`, `glm_spec.hpp`, the drafter's round, runtime/, serve/, saves, settings, the planner (it
already knows a unified pool). Checked with the Mac's compiler: `glm_model.cpp` compiles unchanged, and `glm_mem.cu` compiles
unchanged under QFN's `metal_compat` (the CUDA names on Metal) once `cudaMemcpy2D` is added there (done). So the device layer
is the same one source for CUDA, HIP and Metal. There is no `glm_mem_metal`.

**Metal's own:** MSL kernels, and per entry a thin launcher with the entry's existing name and arguments. They sit beside the
CUDA ones (`src/kernels/metal/`, `models/glimmer/kernels/*_metal.cpp`). The runtime is QFN's (`engines/qfn/metal/src/gpu/runtime.cpp`).

**Interfaces to change (shared files, agreed with mangonel first):**

| # | Where | Change | Why |
|---|---|---|---|
| 1 | `CMakeLists.txt`, `models/glimmer/CMakeLists.txt` | `MAYA_KERNELS_METAL` next to CUDA / HIP / CPU (done); the family switches once all its kernels exist | today's `MAYA_ENABLE_METAL` builds only GLM's program and returns |
| 2 | `glm_mem.cu`, `graphs_native()` | true on Metal | there is no compute capability to ask; replay is native in the runtime |
| 3 | the host K/V tier (`host_main.cpp`) | off on unified memory: no window, `split` = 0 (done) | one pool; a host span also has a CPU address the GPU cannot read |
| 4 | the draft length | none: `draft_width` already picks it from the measured step time per row count | on Apple GPUs a step gets dearer at row 9 |

Pinned memory has two addresses on Metal. The launchers translate it (`pos`, the staged views and plans), so no interface changes.

## 2. Entries the walk calls

| Entry | On Metal today | Work |
|---|---|---|
| `gemv_q`, `head_q` (Q4_K) | QFN's `gemv.metal`, 1 to 8 rows, own activation form | the q8_1 input, up to 16 rows, the head's scale and softcap |
| `qkv_gate`, `swiglu`, `sandwich`, `quantize_q8_1`, `rms_norm` | nothing with these arguments | new, small |
| `glm_attn_decode_step` (QK-norm, RoPE, append, split-K, gate) | nothing: QFN's attention has another layout | new: F16 ring, INT4-g32 global |
| `glm_kv_prefill` | nothing | new, step 5 |
| `df2_*` (the drafter) | nothing | new, step 4 |
| `gemv` (f32 activations) | in part | needed by the tiny F32 test model |
| `embd_norm`, `glm_tp_*`, the hand-off | the host read is shared; one GPU, no splits | none |

Metal has no double. `glimmer_linear_body.inc` already allows a float accumulator; the norms' sums are f32 lane sums, as on CUDA.
The bar is the goldens' existing 1e-5, not bit equality. If float misses it, that is reported, and the bar stays.

## 3. Order

1. Build choice, device layer, then `gemv_q` + `quantize_q8_1`. **First test:** the existing `glimmer_linear_test`, CPU against
   Metal, Q4_K at 1, 4, 8, 9 and 16 rows.
2. The remaining linear entries, the attention step, the head: the tiny model's golden test passes end to end.
3. The step as one recorded graph. The launchers read the staged views and plans in place: each recorded copy would end the
   compute encoder, two or three times a layer.
4. 8 and 16 rows with the weights read once, then the drafter.
5. The prompt kernel, chunks of 256 and more.

## 4. Memory (M2 Max, 32 GB: 34.4 GB of RAM, Metal's working set 26.8 GB, largest buffer 20.1 GB)

| | GB |
|---|---|
| Q4_K weights | 15.7 |
| global K/V at 262,144 tokens (4,160 B each) | 1.09 (1M tokens: 4.36) |
| local rings, one conversation (39 layers, 2,064 slots, F16) | 0.08 |
| **left in Metal's share, before the drafter and workspace** | **9.9** |

It does not fit beside the production engine (20 to 24 GB): a model run stops production. Weights are first copied, as on CUDA.
Whether to map the file instead is decided in step 4: a copy also allows a faster row order.

## 5. Speed to expect

Reference: lingmulongtai/muse-glimmer-apple-silicon (MIT), same file, M2 Max with **38** cores: 48.8 ms at 1 row, about 86 at 8,
about 134 at 16; prose 19, code 45, tool calls 48 tok/s. Our M2 Max has **30** cores. One row is limited by memory bandwidth and should be
close; 8 and 16 rows are limited by the cores, so up to 38/30 slower: about 109 and 169 ms. These are estimates until measured.
Its half-precision Q4_K multiply for this chip generation is the candidate for step 4. ashhart/TensorFold (Apache-2.0) is the second
source. Kernels and ideas only, with credit and notices.
