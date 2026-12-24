# arch14-kernel-libs — GPU kernels per architecture: inventory

INVENTORY ONLY for the 1.4 architecture rework (binaries + one shared core/platform layer + nothing
machine-specific at build time). No code changes. Every claim below is a `file:line` in this worktree.

Scope: which `.cu` sources and libraries build for which `sm_`/`gfx` targets, their sizes, PTX/JIT
fallbacks, and the arch-specific defaults. There are **no `.hip` files in the tree** — the `.cu` sources
are the HIP sources: the HIP backend flips their language (`cmake/hip_backend.cmake:137-143`).
Total GPU sources: ~276 `.cu`/`.cuh` files outside `third_party/` and `ref/`.

## 1. How the target architectures are chosen

| file:line | what | engines | suggested 1.4 handling |
|---|---|---|---|
| CMakeLists.txt:234-235 | default `CMAKE_CUDA_ARCHITECTURES=native` (before `enable_language`, else nvcc's own sm_75 default leaks in); `CUDAARCHS` env honoured | all root targets (maya, maya-ds4, maya-mm3, maya-hy4, saguaro-ik2, saguaro-ling) | keep one host-side arch resolver; make the default explicit per binary, not per build tree |
| CMakeLists.txt:249-290 | "native" expands to the visible cards' own archs; cards below sm_60 dropped; Pascal dropped when a Volta+ card is present (display-card problem, #56) | all root targets | move into the shared layer: one function "archs for these cards" used by every engine |
| CMakeLists.txt:292-305 | floor: below compute capability 6.0 is a FATAL_ERROR | all root targets | one floor constant per engine, read by build and setup alike |
| CMakeLists.txt:313-321 | Pascal (sm_6x) in the list appends `-Xptxas -dlcm=ca` to **all** CUDA flags (L1 caching of global loads, #212) | maya (GLM), maya-ds4, maya-mm3, maya-hy4, saguaro-ik2, saguaro-ling | per-target property, not a global flag — a mixed-arch build must not slow the sm_70+ code |
| engines/qfn/CMakeLists.txt:269-270 | engines/qfn default: `CMAKE_CUDA_ARCHITECTURES 120` (RTX 50) when unset | saguaro-qfn | same resolver as above |
| engines/qfn/CMakeLists.txt:277-283, 312-317 | `_strata_pre75` derived from the arch list; sets `SAGUARO_PRE75_BUILD=1` and (MSVC) shared cudart; pre-sm_75 archs need a CUDA 12.x toolkit | saguaro-qfn | arch-conditional defines belong in per-arch kernel libs, selected by the host engine |
| CMakeLists.txt:2560, 2614-2616 | the root build wraps engines/qfn as an ExternalProject: `_qfn_archs 75` default, or the pre-75 arch list when every card is old; always `-DSAGUARO_MMQ_TAB=ON` and `SAGUARO_MMQ_TAB_TYPES=` (empty) + `SAGUARO_MMQ_TAB_KQ_TYPES=q4_k;q5_k;q5_1;q6_k;q8_0` | saguaro-qfn | this split build (two CMake projects, arch lists computed twice) is exactly what 1.4 removes: one build, per-arch libs |
| CMakeLists.txt:2625-2654 | HIP path: same tree via engines/qfn's own HIP backend (`-DSAGUARO_ENABLE_HIP=ON -DSAGUARO_PREFILL_MMQ=ON`), this build's `CMAKE_HIP_ARCHITECTURES`; **"No kq libraries on HIP: the K-quant MMQ stays in the engine"** | saguaro-qfn (AMD) | keep the difference explicit in the lib manifest: strata_kq/kq_tab are CUDA-only |
| saguaro.py:3088-3092 | `arch_setting()`: setup passes the cards' compute capabilities by name, never "native" | all | becomes the single source of truth for 1.4's per-arch lib selection |
| saguaro.py:2109-2111 | `nvcc_range()`: Blackwell needs CUDA ≥ 12.8; min arch < 75 means CUDA < 13 (13 dropped Pascal/Volta) | all NVIDIA builds | toolkit-per-arch choice is machine-specific at build time today; 1.4 wants prebuilt per-arch libs instead |
| tools/build.py:68-98 | `--arch` takes compute capabilities (CUDA) or gfx names (HIP); `tools/check_pre75`-gated sources | all | unchanged API surface for 1.4 |

Per-engine compute-capability floors (setup-side gates, `saguaro.py` / fit modules):

| file:line | floor | engine |
|---|---|---|
| saguaro.py:133 | `MIN_CC = 60` (GLM; Pascal experimental) | maya (saguaro-glm) |
| saguaro.py:610, 674 | `DS4_MIN_CC = 61`, `DS4_GGUF_MIN_CC = 61` | maya-ds4 |
| saguaro.py:713-714, 768 | `MM3_MIN_CC = 70`, `MM3_MIN_CC_NOW = 80`, `MM3_GGUF_MIN_CC = 70` | maya-mm3 |
| tools/hy4_fit.py:17 | `MIN_CC = 70` | maya-hy4 |
| tools/ik2_fit.py:39 | `MIN_CC = 60` | saguaro-ik2 |
| tools/ling_fit.py:81 | `MIN_CC = 61` | saguaro-ling |
| tools/qfn_fit.py:36 | `MIN_CC = 61` (`QF.SM75` used for the ISA-floor decision, saguaro.py:3094-3110) | saguaro-qfn |

## 2. Kernel sources per target, and their arch filtering

| file:line | what (sources → target) | arch rule | suggested 1.4 handling |
|---|---|---|---|
| CMakeLists.txt:691-697 | `maya_core` ← `src/core/device.cu`, `src/core/pinned.cu` (+ host) | whole-build arch list | shared core layer candidates: device/pinned are platform, not engine |
| CMakeLists.txt:706-720+ | `maya_kernels` STATIC ← the shared `src/kernels/cuda/*.cu` set (dequant_s2, s2_gemv*, s_gemv, router_top10, router_sigmoid, quantize_act, rope, sampler, s2_gemv_q8, s2_expert_grouped, shared_expert, glm_hc, glm_kda, glm_ffn, …) | whole-build arch list | this is the closest thing to a "kernel lib" already: extract as-is per arch |
| CMakeLists.txt:860+, 981-992 | `maya_engine`, `maya_prefill` (gemm.cu, kernels.cu), `maya` exe (generate.cpp) | whole-build arch list | one host engine over the libs |
| CMakeLists.txt:1000-1015 | `maya-ds4` exe ← `src/ds4/*.cu` (ds4_model, ds4_kernels, ds4_vision, ds4_gguf, ds4_iq, …); comment: every sm_70+ instruction is guard-compiled per arch (WMMA traps below sm_70, PDL PTX is sm_90), per-device `tc_ok` gates at run time; sm_61 needs CUDA 12.x; `tools/check_pre75.py` is the gate | builds for the PC's arch list; runtime gates per device | per-arch kernel libs + run-time capability check is exactly today's shape — keep, but make the guard table declarative |
| CMakeLists.txt:1177-1191, 1410-1416 | maya-mm3: `_mm3_archs` filters the list to sm_70+ (EXL3 kernels exceed Pascal's 4 KB parameter space); target property `CUDA_ARCHITECTURES ${_mm3_archs}` | sm_70+ only | per-arch lib variant selected by the engine at load |
| CMakeLists.txt:1201-1210 | `maya-mm3` exe ← `src/mm3/*.cu` (+ `src/ds4/ds4_iq.cu`, `ds4_lt.cu` for GGUF) | as above | same |
| CMakeLists.txt:1221-1232 | `maya-hy4` exe ← `src/hy4/*.cu` (+ its own `src/hy4/ds4/ds4_iq.cu` copy) | setup gate HY4F.MIN_CC=70; no target-side filter | fold the floor into the lib manifest |
| CMakeLists.txt:1440-1463, 1575-1578 | saguaro-ik2: `_ik2_archs` — sm_60+; a `90` in the list becomes `90a` (Hopper wgmma prefill attention); `ik2_kernels` STATIC ← ik2_kernels.cu, ik2_off.cu (+ `ik2_pascal.cu` with `SAGUARO_IK2_PASCAL=1`, NVIDIA CUDA only, k::arch_class 60 FP32 kernels); "all"/"all-major" honoured | sm_60+; 90→90a | the `90a` special case is the model for per-arch lib variants (ISA-specific code in its own lib) |
| CMakeLists.txt:1613-1634, 1708-1730 | saguaro-ling: `_ling_archs` filters to sm_61+ (target property); exe ← `src/ling/*.cu` + `src/hy4/hy4_kernels.cu` + `src/kernels/cuda/glmd_dec.cu`, `glmd_batch.cu` + `src/ds4/ds4_iq.cu`, `ds4_lt.cu`; Pascal paths compile out per device (attn_tc/attn_flash need major ≥ 7) | sm_61+ | same |
| engines/qfn/CMakeLists.txt:563-612 | `strata_kernels` STATIC ← the whole `src/kernels/cuda/*.cu` set of engines/qfn (~55 files: s2_gemv*, gdn*, qsa*, native_*, iq_kernels*, kv_*, …) | whole-build arch list | the qfn engine's kernel lib: split per arch |
| engines/qfn/CMakeLists.txt:918 | `strata_prefill` ← src/prefill/gemm.cu, kernels.cu, kernels_qwen4.cu | whole-build arch list | same |
| engines/qfn/CMakeLists.txt:961-962 | `strata` exe → OUTPUT_NAME `saguaro-qfn` (the engine fatbin: all of the above + strata_core/strata_engine, linked per arch list; `CUDA_MODULE_LOADING=EAGER` loads every kernel at start) | whole-build arch list | 1.4's "one host engine": today's strata is it; the arch-specific part moves out |
| tools/vision/CMakeLists.txt:5, engines/qfn/tools/vision/CMakeLists.txt:5 | vision-qfn picture reader: `-DMAYA/SAGUARO_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native` | native | small helper; leave for later |
| tools/card_tests/lowmem_holder.cu | card-test helper, not shipped | n/a | out of scope |

## 3. Libraries beside the engine (the "libstrata_kq*" set)

| file:line | what | arch rule / sizes | suggested 1.4 handling |
|---|---|---|---|
| engines/qfn/CMakeLists.txt:2208-2235 | `strata_kq` SHARED ← `src/prefill/mmq_kq_lib.cu` + `ggml_cuda_host.cu` + one `mmq-instance-<type>.cu` per K-quant type (q4_k q5_k q5_1 q6_k), **static CUDA runtime, its own copy of ggml_cuda_host's symbols**, same archs as the engine | CUDA only (gfx906 keeps them in strata_mmq: engines/qfn/CMakeLists.txt:2114-2118); ~3.8 MB of VRAM (3 IQ3_XXS expert slots on a P100) — the reason it is a library at all (engines/qfn/CMakeLists.txt:88-93) | keep as a per-arch kernel lib loaded by the host engine; ABI (`strata_kq_abi/init/run`) already the right shape |
| engines/qfn/CMakeLists.txt:2236-2262 | `strata_kq_tab` SHARED ← `src/prefill/mmq_kq_tab_lib.cu` + generated `mmq-tab-<type>.cu` for `SAGUARO_MMQ_TAB_KQ_TYPES` (default q4_k;q5_k;q5_1;q6_k, root build adds q8_0: CMakeLists.txt:2617); pointer-table MMQ, "same tiles, same launch, same bits" as strata_kq (src/prefill/mmq_kq_tab_lib.cu:1-5) | CUDA only, not gfx906 (engines/qfn/CMakeLists.txt:110); 9 instances = +15 MB binary, 36-38 MiB VRAM per GPU on sm_86, ~70% of upstream MMQ compile time per arch (175 s at sm_86) (engines/qfn/CMakeLists.txt:104-112) | per-arch lib, opened only with `SAGUARO_MMQ_KQ=1 SAGUARO_MMQ_DIRECT=1` — the run-time opt-in stays |
| engines/qfn/include/saguaro_qfn/prefill/mmq_kq_abi.hpp:1-45 | the ABI header: `STRATA_KQ_ABI_VERSION 2`, lib names (`libstrata_kq.so` / `.dll`), fn typedefs, tab fns | — | this is the contract 1.4's per-arch libs should keep |
| engines/qfn/src/prefill/mmq_kq_loader.cpp:1-120 | `dlopen` of strata_kq (+ strata_kq_tab with it), symbol resolution, `SAGUARO_MMQ_DIRECT` handling | — | host-engine side; unchanged |
| engines/qfn/CMakeLists.txt:2102-2106, 2372+ (root CMakeLists.txt:2372, 2423) | `strata_mmq` / root `maya_mmq` STATIC ← moe_mmq.cu, moe_fused*.cu, mmq_nvfp4_w4a8.cu + `mmq-instance-<type>.cu` template instances from the llama.cpp checkout (`third_party/llama.cpp`, `SAGUARO_QFN_GGML_DIR` CMakeLists.txt:2534) | types: q8_0 always; q5_0 with `SAGUARO_ORCA_Q4KS_MMQ` (OFF, engines/qfn/CMakeLists.txt:103); q4_k/q5_k/q5_1/q6_k with `SAGUARO_MMQ_KQUANTS` (ON); TQ overlay instances (tq2_t tqk6 tqk7 iq1_m iq1_s) with `SAGUARO_MMQ_TQ_OVERLAY` (ON, engines/qfn/CMakeLists.txt:94) | per-type instances are the natural per-arch lib unit; the overlay (cmake/strata_ggml_tq_overlay.cmake) is build-time machine-specific patching — 1.4 wants it prebuilt |
| engines/qfn/CMakeLists.txt:2134-2141 | `strata_mmq_w4a4` STATIC ← mmq_nvfp4_w4a4.cu, built with archs rewritten `12x → 12xa` (RTX 50 FP4 MMA); default binary unchanged, a card without the 120a image falls back to W4A8 **at run time** | sm_120a only | the model for arch-specific ISA code beside a portable default |
| CMakeLists.txt:1474-1480 | `ik2_kernels` STATIC (ik2_kernels.cu, ik2_off.cu, + ik2_pascal.cu / `SAGUARO_IK2_PASCAL=1` on NVIDIA) | sm_60+ | per-arch lib candidate |
| CMakeLists.txt:1424-1436 | `strata_fmt` STATIC — host-only (packs), zstd optional | n/a | not a kernel lib |

## 4. AMD / HIP targets

| file:line | what | targets | suggested 1.4 handling |
|---|---|---|---|
| cmake/hip_backend.cmake:4-6 | default `CMAKE_HIP_ARCHITECTURES gfx1100` | root HIP builds | one resolver |
| cmake/hip_backend.cmake:14-22 | arch classes: validated `gfx1100 gfx1201 gfx1151`; community `gfx1101 gfx1200`; unvalidated `gfx1010…gfx1034, gfx1150`; wave64 CDNA `gfx908 gfx906 gfx942 gfx950` (half-wavefront compat, experimental) | all root HIP targets | the class table is machine-specific knowledge — becomes lib metadata in 1.4 |
| cmake/hip_backend.cmake:52-70 | `MAYA_HIP_WAVE64` for wave64 cards; `-ffp-contract=on` for gfx942/gfx950 (bit-exactness of the GEMV parity, tests/glm_mv_nt_test.cu) | all | per-arch compile flag → per-arch lib |
| cmake/hip_backend.cmake:73-75, src/core/device.cu:28-40 | `MAYA_HIP_ARCHS="gfx…"` compiled in; the runtime device check refuses a binary carried to a card it has no code for **with a clear startup message** instead of "invalid device function" | all HIP targets | this is today's substitute for PTX/JIT fallback; 1.4 keeps the check, the libs carry the arch list |
| cmake/hip_backend.cmake:79-90 | `MAYA_HAS_WMMA=1` only for gfx1100/1101/1102/1150/1151/1200/1201 (ROCm 7 dropped rocWMMA; glm_batch.cu's f16q prompt attention) | all | arch-conditional define → per-arch lib |
| cmake/hip_backend.cmake:120-134 | `maya_hip_runtime`: hip_compat headers force-included (`cuda_runtime.h`), `.cu` files re-labelled HIP (137-143) | all | the compat layer is the "one shared platform layer" seed |
| engines/qfn/CMakeLists.txt:74-85, 248-267 | `SAGUARO_HIP_GFX906`: the CUDA targets compiled for gfx906 (MI50) through `include/saguaro_qfn/platform/hip_compat`; `CMAKE_HIP_ARCHITECTURES gfx906`; kq types stay inside strata_mmq | saguaro-qfn (MI50) | gfx906 = a lib variant, not a separate backend |
| engines/qfn/CMakeLists.txt:86-129 | `SAGUARO_ENABLE_HIP` (wave32 RDNA): engines/qfn/cmake/hip_backend.cmake, `SAGUARO_PREFILL_MMQ` required-with; K-quant MMQ stays in the engine (code objects load on first use on HIP — engines/qfn/CMakeLists.txt:92) | saguaro-qfn (AMD) | keep; the "loads on first use" difference is why the kq split is CUDA-only |
| tools/check_hip_compat.py:115-272 | build gate: no inline PTX (mma.sync, ldmatrix, cp.async…) in code an AMD pass compiles; every CUDA name mapped in hip_compat | all HIP builds | becomes a lib-build check per arch |

## 5. PTX / JIT fallbacks and binary sizes

| file:line | what | suggested 1.4 handling |
|---|---|---|
| (whole tree) | **No embedded PTX / no driver JIT fallback anywhere**: no `-gencode …,code=compute_*` (virtual), no fatbin embedding step; every target compiles for exactly the named `sm_`/`gfx` list (real SASS only). CMake's `-real`/`-virtual` suffixes are parsed but never requested (CMakeLists.txt:279, engines/qfn/CMakeLists.txt:296). A binary runs only on the archs it was built for | per-arch libs make this explicit: each lib names its archs; the host engine picks and reports |
| CMakeLists.txt:1004 | the one PTX mention in kernels: ds4's PDL (programmatic dependent launch) PTX is sm_90, guard-compiled per arch | stays a per-arch kernel detail |
| engines/qfn/CMakeLists.txt:88-93, 104-112 | sizes: strata_kq's four K-quant instances ≈ 3.8 MB VRAM; strata_mmq's nine pointer-table instances +15 MB binary / 36-38 MiB VRAM per GPU (sm_86) / +175 s compile per arch; `SAGUARO_Q6K_EXPERTS` adds one grouped-kernel instance, +19 KB of sm_60 code (engines/qfn/CMakeLists.txt:96-99) | the VRAM-per-lib numbers are what the run-time loader must budget; keep them in the lib manifest |
| saguaro.py:2109-2111, 2159-2169 | CUDA 13 cannot compile sm_6x/sm_70 → setup picks a CUDA 12.x toolkit for Pascal/Volta; Blackwell needs ≥ 12.8 | prebuilt per-arch libs remove the toolkit-per-arch problem |
| engines/qfn/CMakeLists.txt:105-109 note | "the engine loads every kernel of its own binary at start (CUDA_MODULE_LOADING=EAGER)" — the reason optional kernels left as libraries | 1.4: lazy per-arch libs, load on demand |

## 6. Arch-specific defaults (what is on per architecture)

| file:line | what | default | suggested 1.4 handling |
|---|---|---|---|
| engines/qfn/CMakeLists.txt:95 | `SAGUARO_MMQ_KQUANTS` (K-quant MMQ prompt kernels) | **ON** since MODEL-UPDATE Phase 1 (became strata_kq on CUDA) | per-arch lib, default on |
| engines/qfn/CMakeLists.txt:99-102 | `SAGUARO_Q6K_EXPERTS` (Q6_K gate/up grouped expert kernels; `SAGUARO_Q6K_EXPERTS=1` define) | **ON** | compile into the arch lib |
| engines/qfn/CMakeLists.txt:94 | `SAGUARO_MMQ_TQ_OVERLAY` (gyro trellis MMQ instances via a configure-time overlay of llama.cpp headers) | **ON** | build-time patching — prebuild per arch in 1.4 |
| engines/qfn/CMakeLists.txt:112-120 | `SAGUARO_MMQ_TAB` | OFF by default (VRAM cost), but the root build passes **ON** (CMakeLists.txt:2616) with `SAGUARO_MMQ_TAB_TYPES=` empty and KQ types q4_k;q5_k;q5_1;q6_k;q8_0 | engine-side types list stays run-time; lib carries the instances |
| engines/qfn/CMakeLists.txt:103 | `SAGUARO_ORCA_Q4KS_MMQ` (q5_0) | OFF | optional lib instance |
| engines/qfn/CMakeLists.txt:277-317 | `SAGUARO_PRE75_BUILD=1` when any arch < 75 (dp4a/nanosleep replacements in include/saguaro_qfn/kernels/dp4a.hpp); tools/check_pre75.py gates the sources | derived from arch list | per-arch lib variant |
| engines/qfn/src/core/nv_defaults.cpp:19-101 | run-time per-arch default env tables: sm_86 (`SAGUARO_SM86_PERF`), sm_75 Turing (`SAGUARO_SM75_STACK`, on since K1), sm_60 P100 (`SAGUARO_SM60_PERF`), sm_61 (`SAGUARO_SM61_DEFAULTS`, empty until a P40 sweep — CHANGELOG "Pascal" section) | on by default, per device cc | arch metadata beside each lib; the engine applies the table for the card it found |
| CMakeLists.txt:313-321 | Pascal `-dlcm=ca` | on when sm_6x in list | per-arch compile flag |
| CMakeLists.txt:2559-2575, saguaro.py:3094-3110 | engines/qfn arch split: all-old build takes the outer generator/compilers and `SAGUARO_ISA_FLOOR` (avx on Ivy Bridge P40 boxes); mixed lists keep the T4 build's options (`_qfn_isa -DSAGUARO_ISA_FLOOR=avx`) | — | machine-specific at build time today; 1.4 removes it |

## 7. Open questions for the rework

1. The engines duplicate kernel sources by design (src/hy4/ds4 vs src/ds4, `MAYA_DS4_IQ_ONLY`,
   `MAYA_LING_SWIGLU`, `DS4_IQ_MIN_FORMS` defines — CMakeLists.txt:1213, 1660-1666). Per-arch libs force a
   decision: one kernel source set with per-engine defines, or per-engine libs?
2. `strata_kq` carries a static CUDA runtime and its own copy of ggml_cuda_host's symbols
   (engines/qfn/CMakeLists.txt:2209-2210, 2227). 1.4's shared core/platform layer should decide whether
   libs share the runtime or keep the isolation.
3. No PTX anywhere means an sm_X-only binary; the run-time guards (device.cu's MAYA_HIP_ARCHS check,
   ds4's `tc_ok`) are the only safety net. Per-arch libs should make "which archs does this lib cover"
   declarative data, not a compile-time string.
4. The vision helpers build with `native` (tools/vision/CMakeLists.txt:5) — a build-time machine
   dependency 1.4 explicitly wants gone; small, but it must be on the list.