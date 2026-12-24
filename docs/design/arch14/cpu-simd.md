# arch14 / cpu-simd — every CPU SIMD path and how it is selected today

Inventory for the 1.4 architecture rework (Ken 12-06: **one binary + one shared core/platform layer + nothing
machine-specific at build time**). This is INVENTORY ONLY — no code was changed, nothing was built, no GPU was run.
Base: `saguaro/dev` (worktree branch `saguaro/q1-arch14-cpu-simd`).

Scope: every hand-written CPU SIMD path (AVX1 / AVX2 / AVX-512 / AVX-VNNI / NEON / F16C / BMI2) in the repository's
own code, the mechanism that selects it today (compile-time `#ifdef` / per-file ISA flag vs runtime CPUID), and a
suggested 1.4 handling. Upstream `third_party/ggml` (ggml-cpu) is external and is summarised, not line-inventoried.

Engines in this tree (one repository, two build roots):

| Build root | Project | Executables | Namespace | Notes |
| --- | --- | --- | --- | --- |
| `engines/qfn/` | `strata` (QFN) | `strata` (`src/program/generate.cpp`) | `strata::` | flagship engine; own CPU kernels under `engines/qfn/src/kernels/cpu`; Metal (arm64) compat under `engines/qfn/metal` |
| `.` (top level) | `maya` | `maya-ds4`, `maya-hy4`, `maya-mm3`, `saguaro-ik2`, `saguaro-ling`, GLM in `maya_engine` | `maya::` | model engines, each gated on `MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP`; a CPU "lane" computes experts from RAM/SSD |

Shared CPU kernel library: `src/kernels/cpu` + `include/saguaro/kernels/cpu` (target `maya_kernels_cpu`), used by GLM
(`src/core/glm_*`) and as the native-expert lane. The model engines reuse the DS4 rows (`src/ds4/ds4_iq_cpu.cpp`,
`src/ds4/ds4_gguf_cpu.cpp`) and copies of them (`src/hy4/ds4/…`, `src/ling/…`).

---

## 1. The three selection mechanisms in use today

**(P1) Per-file ISA flag + runtime CPUID gate.** The whole translation unit is compiled for one instruction set
(CMake `set_source_files_properties(… COMPILE_OPTIONS "-mavx512f;…" )` on GCC/Clang, `/arch:AVX512` on MSVC). The
call site is gated by a runtime CPUID probe, so a TU's SIMD never executes on a CPU that lacks it. Used by the shared
`maya_kernels_cpu` AVX-512/AVX2 kernels and the QFN engine kernels. *Single-binary compatible* (every TU is in the one
binary; the flag is a per-TU constant, not a per-machine choice) — but the ISA level of each file is still fixed at
build time, and the call site must never touch the TU before the probe.

**(P2) Per-function `target(...)` attribute + runtime CPUID probe.** The file is compiled for the x86-64 baseline and
each kernel function carries `__attribute__((target("avx2,fma")))` / `target("avx512f,…")` (GCC/Clang only). A
runtime CPUID probe picks the tier; a scalar or ggml-cpu fallback exists. Used by the model engines (DS4, Hy4, IK2,
EXL3) and by the AVX1 / IQ2v / IQ3v shared kernels. *This is the cleanest single-binary pattern* — but it is
GCC/Clang-only; on MSVC the `target` macros expand to nothing and the code relies on "MSVC compiles any intrinsic as
it is" (see §7 and the `MAYA_IQV_SPLIT` split-file workaround).

**(P3) Build-time ISA selection (the machine-specific part).** CMake options and ggml-cpu's configured SIMD level fix
what gets compiled and for which CPU: `MAYA_PORTABLE`, `MAYA_CPU_X86`, `MAYA_NATIVE_EXPERTS`, `MAYA_CPU_VNNI_EMULATE`,
`MAYA_IQV_SPLIT`, `SAGUARO_ISA_FLOOR`, `SAGUARO_PORTABLE`, `SAGUARO_AVXVNNI`, and `GGML_NATIVE` / `GGML_AVX` /
`GGML_AVX2` / `GGML_AVX512` / `GGML_FMA` / `GGML_F16C` / `GGML_BMI2` / `GGML_CPU_ARM_ARCH` (plus the Windows
configure-time CPUID read in `cmake/win_cpu_guard.cmake`). **This is the layer 1.4 wants gone** ("nothing
machine-specific at build time"). See §8.

---

## 2. The runtime CPU-probe layer (the CPUID gates)

These are the functions the P1/P2 call sites consult. All are compiled for the baseline (no SIMD), so probing is safe
on any x86-64; on arm64 the compat `<cpuid.h>` (§6) makes every leaf read zero, so no x86 kernel is ever chosen.

| file:line | probe | features tested | engine / users |
| --- | --- | --- | --- |
| `src/kernels/cpu/expert_layout.cpp:29` | `cpu_avx512_ok()` | AVX-512 F/BW/VL/DQ + VNNI + VBMI, OS XCR0 `0xE6`; `SAGUARO_FORCE_AVX2=1` → no | maya (GLM, native experts) |
| `src/kernels/cpu/expert_layout.cpp:61` | `cpu_avx512bw_ok()` | AVX-512 F/BW/VL/DQ (no VNNI/VBMI) | maya |
| `src/kernels/cpu/expert_layout.cpp:96` | `cpu_avx2_ok()` | AVX2 + FMA, OS saves YMM | maya |
| `include/saguaro/kernels/cpu/expert_layout.hpp:43-49` | declarations | — | maya |
| `engines/qfn/src/kernels/cpu/expert_layout.cpp:26` | `cpu_isa_cap()` | `SAGUARO_FORCE_ISA=avx2\|avx\|sse` cap | strata |
| `engines/qfn/src/kernels/cpu/expert_layout.cpp:42` | `cpu_avx512_ok()` | as maya + `cpu_isa_cap()` | strata |
| `engines/qfn/src/kernels/cpu/expert_layout.cpp:77` | `cpu_avx512bw_ok()` | AVX-512 F/BW/VL/DQ | strata |
| `engines/qfn/src/kernels/cpu/expert_layout.cpp:111` | `cpu_avx2_ok()` | AVX2 + FMA + F16C | strata |
| `engines/qfn/src/kernels/cpu/expert_layout.cpp:146` | `cpu_avx1_ok()` | AVX + OSXSAVE (Sandy Bridge floor) | strata |
| `engines/qfn/src/kernels/cpu/expert_layout.cpp:174` | `cpu_sse42_ok()` | SSE4.2 + POPCNT (Nehalem floor) | strata |
| `engines/qfn/src/kernels/cpu/expert_layout.cpp:189` | `isa_floor_build()` | `SAGUARO_ISA_FLOOR_AVX/_NONE` compile defs | strata (P3) |
| `engines/qfn/src/kernels/cpu/expert_layout.cpp:220` | `cpu_gather_fast()` | Intel + AVX-VNNI, not E-core-only (Alder Lake+) | strata |
| `engines/qfn/src/kernels/cpu/expert_layout.cpp:242` | `cpu_gather_fast_here()` | + CPUID 1Ah core type (hybrid P/E) per thread | strata |
| `engines/qfn/src/kernels/cpu/expert_layout.cpp:261` | `cpu_avxvnni_ok()` | AVX-VNNI (CPUID 7.1:EAX[4]); `SAGUARO_NO_AVXVNNI=1` → no | strata |
| `engines/qfn/src/kernels/cpu/expert_layout.cpp:276` | `cpu_name()` | brand string (messages) | strata |
| `engines/qfn/src/kernels/cpu/expert_layout.cpp:323` | `cpu_features()` | AVX512 F/BW/VL/VNNI/VBMI bits | strata |
| `engines/qfn/src/kernels/cpu/expert_layout.cpp:346` | `cpu_require_expert_support()` | hard floor check at start (VNNI+VBMI) | strata |
| `src/ds4/ds4_iq_cpu.cpp:76` | `iq_isa()` / `isa():115` | `IqCpuIsa{avx2,avx1,w512,x512,pop512,bmi2,…}` via CPUID+XGETBV | DS4, Hy4, IK2, MM3, Ling (shared rows) |
| `src/ds4/ds4_gguf_cpu.cpp:219` | `detect()` / `cpu():262` | `Cpu{avx1,avx2,vnni256,avx512,vnni512,vbmi,bmi2}` | DS4 MX (MXFP4/int8) |
| `src/ds4/ds4_gguf_cpu.cpp:273` | `pick_tier()` / `measure_tier():287` | **measured** tier choice; `SAGUARO_DS4_MX_TIER=` override | DS4 MX |
| `src/kernels/cpu/exl3_cpu.cpp:1073` | `cpu_avx512_exl3()` | AVX-512 F/BW + FMA | EXL3 (MM3, DS4/Hy4/IK2 lane) |
| `src/kernels/cpu/exl3_cpu.cpp:1100` | `cpu_avx512_vnni()` | AVX-512 VNNI | EXL3 |
| `src/kernels/cpu/exl3_cpu.cpp:1112` | `cpu_avx512_vbmi2()` | AVX-512 VBMI2; `SAGUARO_EXL3_NO_VBMI2=1` → no | EXL3 |
| `src/kernels/cpu/exl3_cpu.cpp:1132` | `cpu_f16c()` | F16C | EXL3 |
| `src/kernels/cpu/exl3_cpu.cpp:1147` | `tier_mask()` / `detect_tier():1159` | tier bitmask (scalar/AVX2/AVX512/VNNI); `SAGUARO_FORCE_AVX2=1` | EXL3 |
| `src/ik2/ik2_cpu.cpp:20` | `isa_level()` | GCC `__builtin_cpu_supports` / MSVC `__cpuid`; env `avx`/`avx2` cap | IK2 |
| `src/kernels/cpu/iq_avx1.cpp:28` | `cpu_avx1_only()` | SSSE3/SSE4.1/SSE4.2/AVX, no AVX2 (MSVC → false) | maya (GLM AVX1 rows) |
| — (none) | **MM3 has no probe** | `mm3_host.cpp` assumes AVX2+FMA unconditionally | MM3 (gap, §5) |

Startup gating in the QFN engine: `engines/qfn/src/program/generate.cpp:4245-4273` (ISA-floor check),
`:4457-4466` (`cpu_require_expert_support`, native-pack AVX1 path). Maya equivalent:
`src/kernels/cpu/expert_layout.cpp:131` `no_simd_kernel()` (aborts when neither AVX2 nor AVX-512).

---

## 3. Area A — shared / maya CPU kernels (`src/kernels/cpu`, `include/saguaro/kernels/cpu`)

Used by GLM (`src/core/glm_*`) and as the native-expert lane. Library `maya_kernels_cpu`
(`CMakeLists.txt:2220-2222`), `MAYA_NATIVE_EXPERTS=1` (`:2267`).

| file:line | what (ISA) | selection today | status / 1.4 handling |
| --- | --- | --- | --- |
| `src/kernels/cpu/expert.cpp` | Q2_0 expert rows, AVX-512 VNNI+VBMI (`_mm256_dpbusd_epi32`, `_mm256_multishift_epi64_epi8`) | **P1**: per-file `/arch:AVX512` (MSVC `:2129`) or `-mavx512f…vnni…vbmi` (GCC/Clang `:2147`, `:2154`); gated by `cpu_avx512_ok()` | Already dispatched. 1.4: keep per-file flag or move to `target()`; the flag is a build-time constant, fine for one binary |
| `src/kernels/cpu/q2_avx2.cpp` | Q2_0 rows + Q8_1 act-quant, AVX2; AVX-VNNI copy under `SAGUARO_AVXVNNI` | **P1** (`/arch:AVX2` `:2130`, `-mavx2;-mfma;-mf16c` `:2158`) + **P3** `SAGUARO_AVXVNNI` compile def; runtime `cpu_avx2_ok()` / `cpu_avxvnni_ok()` | Already dispatched (VNNI copy is compile-gated *and* runtime-gated). 1.4: fold `SAGUARO_AVXVNNI` into the runtime probe |
| `src/kernels/cpu/iq_avx512.cpp` | multi-token IQ expert rows, AVX-512 F/BW/VL/DQ | **P1** (`/arch:AVX512` `:2229`, `-mavx512f…` `:2254`); `cpu_avx512_ok()` | Already dispatched |
| `src/kernels/cpu/iq_avx2.cpp` | multi-token IQ rows, AVX2 (+AVX-VNNI); note `:70` no run-time ctor before `cpu_avx2_ok()` | **P1** (`/arch:AVX2` `:2232`, `-mavx2;-mfma;-mf16c` `:2256`); `cpu_avx2_ok()` | Already dispatched; P1 means the whole TU is AVX2 — 1.4 could prefer P2 `target()` to scope it |
| `src/kernels/cpu/iq_avx1.cpp` | GLM native rows on AVX-only CPUs (Sandy/Ivy), 128-bit | **P2**: `target("avx,sse4.2,ssse3")` per function via `include/saguaro/kernels/cpu/iq_avx1_kern.inc`; `cpu_avx1_only():28`; **MSVC → `false`** (`:20`, no AVX1 rows on MSVC) | Already dispatched (GCC/Clang). 1.4: MSVC has no AVX1 rung — either add a `target()`-equivalent or drop the rung |
| `src/kernels/cpu/iq_avx512_one.cpp` | one-token IQ2_XXS rows, AVX-512 VBMI + BMI2 (`pdep`) | **P1** (`/arch:AVX512` `:2233`, `-mavx512…vbmi…bmi2` `:2260`); `cpu_avx512_ok()` + `cpu_bmi2_ok():97` | Already dispatched |
| `src/kernels/cpu/kq_avx512.cpp` | router / KQ dot, AVX-512 F/BW/VL/DQ | **P1** (`/arch:AVX512` `:2230`, `-mavx512f…` `:2263`); `cpu_avx512bw_ok()` | Already dispatched |
| `src/kernels/cpu/iq2v_rows.cpp` (+ `iq2v_avx2.inc`) | 2nd-gen IQ2 rows; per-tier `target("avx2,fma")` / `target("avx2,fma,avxvnni")` (`:143-151`) | **P2** (`IQX_TARGET:39`); MSVC uses **P3** `MAYA_IQV_SPLIT` split files `iq2v_rows_z.cpp` (`/arch:AVX512` `:2242`) | Already dispatched (GCC/Clang). 1.4: the MSVC split-file workaround is build-time — replace with `target()`-equivalent or `/arch:` per TU |
| `src/kernels/cpu/iq3v_rows.cpp` (+ `iq3v_avx2.inc`) | 2nd-gen IQ3_XXS/IQ4_XS rows, same pattern | **P2** + **P3** `MAYA_IQV_SPLIT` (`iq3v_rows_z.cpp` `:2246`) | as above |
| `src/kernels/cpu/native_expert.cpp` | native (IQ) expert dispatch: `pick_rows():106`, `pick_rows1():159` | **runtime**: `cpu_avx512_ok():115`, `cpu_avx2_ok():116`, `cpu_avx1_only():118`; env `SAGUARO_NO_IQ512/IQ256/IQ128`, `SAGUARO_GLM_CPU_MT/1T` | Already dispatched. This is the model 1.4 wants everywhere |
| `src/kernels/cpu/exl3_cpu.cpp` | EXL3 routed experts; tiers scalar/AVX2/AVX-512/VNNI/VBMI2 | **P2**: `target(...)` macros `:33-38` (MSVC → empty `:40-51`); runtime `tier_mask():1147`; `.inc` included twice (`exl3_cpu_avx512.inc`) | Already dispatched (GCC/Clang). MSVC empty-macro path needs the §7 treatment |
| `src/kernels/cpu/portable.cpp` | non-x86 (aarch64) scalar fallback; `unsupported():19` aborts x86-only kernels; `cpu_features():31` empty | **compile-time**: built instead of the x86 kernels when `NOT MAYA_CPU_X86` (`CMakeLists.txt:2224-2225`) | **P3** build-time arch choice. 1.4: a single binary would need this compiled *in* and selected at run time (it already reports "no AVX-512") |
| `include/saguaro/platform/cpu_relax.hpp:8-20` | spin-wait hint + store fence, per arch (`_mm_pause`/`_mm_sfence` vs `yield`/`dmb oshst`) | **`#ifdef`** on `__x86_64__` / `__aarch64__` | Not compute SIMD (synchronisation). Fine as `#ifdef`; 1.4 platform layer owns it |

---

## 4. Area B — QFN / Strata engine (`engines/qfn`)

Own CPU kernels (`engines/qfn/src/kernels/cpu`, namespace `strata::kernels::cpu`), library `strata_kernels_cpu`
(`engines/qfn/CMakeLists.txt:1936-1940`). Probes in §2. Dispatch in `engines/qfn/src/kernels/cpu/native_expert.cpp`
(`tq_rows_own():38`, `tq_isa()` trellis `:343-344`, nvfp4 `:381-388`/`:459-464`, iq avx512/avx2/avx1 `:298-314`) and
`engines/qfn/src/program/generate.cpp:4245-4466`.

| file:line | what (ISA) | selection today | status / 1.4 handling |
| --- | --- | --- | --- |
| `engines/qfn/src/kernels/cpu/expert.cpp` | Q2_0 rows, AVX-512 VNNI+VBMI | **P1** (`/arch:AVX512` `:1836`, `-mavx512…vnni…vbmi` `:1841`); `cpu_avx512_ok()` | Already dispatched |
| `engines/qfn/src/kernels/cpu/q2_avx2.cpp` | Q2_0 rows AVX2; AVX-VNNI copy `target("avxvnni")` (`:42-43`), `vnni_on():384` = `SAGUARO_AVXVNNI && cpu_avxvnni_ok()` | **P1** + **P3** `SAGUARO_AVXVNNI` (`engines/qfn/CMakeLists.txt:1866-1871`, probe `:1850-1864`) | Already dispatched; 1.4: drop the `SAGUARO_AVXVNNI` build gate, keep `cpu_avxvnni_ok()` |
| `engines/qfn/src/kernels/cpu/iq_avx512.cpp`, `nvfp4_avx512.cpp` | IQ / NVFP4 rows, AVX-512 VNNI+VBMI+VPOPCNTDQ | **P1** (`/arch:AVX512` `:1943-1944`, `-mavx512…` `:1958-1959`); `cpu_avx512_ok()` | Already dispatched |
| `engines/qfn/src/kernels/cpu/iq_avx2.cpp` (+ `iq_avx2_rows.inl`) | IQ rows AVX2; AVX-VNNI copy under `SAGUARO_AVXVNNI` (`:39-43`, `:376-380`) | **P1** (`/arch:AVX2` `:1945`, `-mavx2` `:1960`) + **P3** `SAGUARO_AVXVNNI`; `cpu_avx2_ok()` / `cpu_avxvnni_ok()` | Already dispatched; 1.4: runtime-only VNNI |
| `engines/qfn/src/kernels/cpu/kq_avx2.cpp` | router dot AVX2 | **P1** (`/arch:AVX2` `:1946`, `-mavx2` `:1961`); `cpu_avx2_ok()` | Already dispatched |
| `engines/qfn/src/kernels/cpu/kq_avx1.cpp` | router lookahead AVX1 dot (no AVX2/FMA) | **P1** (`/arch:AVX` `:1951`, `-mavx` `:1968`); `cpu_avx1_ok()` | Already dispatched |
| `engines/qfn/src/kernels/cpu/q2_avx1.cpp` | older-CPU Q2_0 rows + act-quant, 128-bit (issue #1699) | **P1** (`/arch:AVX` `:1954`); `cpu_avx1_ok() && !cpu_avx2_ok()` | Already dispatched |
| `engines/qfn/src/kernels/cpu/iq_avx1.cpp` | older-CPU i-quant rows, SSSE3/SSE2 | **P1** (`/arch:AVX` `:1956`); `iq_avx1.hpp` | Already dispatched |
| `engines/qfn/src/kernels/cpu/nvfp4_avx2.cpp` | NVFP4 rows AVX2 | **P1** (`/arch:AVX2` `:1947`, `-mavx2` `:1962`); `cpu_avx2_ok()` | Already dispatched |
| `engines/qfn/src/kernels/cpu/tq_avx2.cpp` | trellis (TQ2_T/TQK6/TQK7) rows AVX2+FMA | **P1** (`-mavx2;-mfma;-mf16c` `:1964`); `tq_isa()` / `cpu_avx2_ok()` (`tq_cpu.hpp:21`) | Already dispatched |
| `engines/qfn/src/kernels/cpu/tq_avx512.cpp` | trellis rows AVX-512 F/BW/VL/VBMI/VNNI | **P1** (`-mavx512…vnni…vbmi` `:1965-1966`); `tq_isa()` / `cpu_avx512_ok()` | Already dispatched |
| `engines/qfn/src/kernels/cpu/tq_cpu.cpp` | trellis scalar fallback (`tq_isa():125`) | runtime `tq_isa()` | Already dispatched |
| `engines/qfn/src/kernels/cpu/native_expert.cpp` | all native-expert dispatch | **runtime** probes + env (`SAGUARO_NO_*`, `SAGUARO_KQ256`, `SAGUARO_IQ256_GATHER`, `SAGUARO_IQ3S_MT1`) | Already dispatched — the reference dispatch layer |
| `engines/qfn/metal/include/metal_compat/cpuid.h:3-5` | arm64 `<cpuid.h>` shim: every leaf reads 0 | **`#ifdef`** (Metal build) | Makes §2 probes report "no x86 SIMD" on arm64 — the runtime gate already excludes x86 kernels there. 1.4: keep (platform layer) |
| `engines/qfn/metal/include/metal_compat/immintrin.h:3-4` | arm64 `_mm_pause`/`_mm_sfence` (`yield`, `dmb ishst`) | **`#ifdef`** | Synchronisation only, not compute. 1.4: platform layer |
| `engines/qfn/metal/src/engine/stubs*.cpp` | CPUID/intrinsic stubs for the Metal (arm64) build | **`#ifdef`** | Same as above |

QFN build-time ISA knobs (**P3**): `SAGUARO_ISA_FLOOR=avx|none` (`engines/qfn/CMakeLists.txt:43-49`, ggml floor
`:1901-1920`), `SAGUARO_PORTABLE` (`:38`), `SAGUARO_HAVE_AVXVNNI_INTRINSICS`/`SAGUARO_AVXVNNI` (`:1850-1871`),
icx `/arch:AVX512`+VNNI/VBMI fixup (`:2660-2668`). The engine's own kernels stay in the binary behind the runtime
checks even in a floor build — the floor only changes ggml-cpu and the startup check.

---

## 5. Area C–G — model engines (DS4, Hy4, MM3, IK2, Ling)

All five are GPU engines (`MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP`) whose **CPU lane** computes experts from RAM/SSD.
They share the DS4 row kernels: `src/ds4/ds4_iq_cpu.cpp` and `src/ds4/ds4_gguf_cpu.cpp`, with copies under
`src/hy4/ds4/` (Hy4, IK2, Ling link these — `CMakeLists.txt:181,1197,1220,1483`).

| file:line | what (ISA) | engine | selection today | status / 1.4 handling |
| --- | --- | --- | --- | --- |
| `src/ds4/ds4_iq_cpu.cpp:41` | `IQ_AVX2 = target("avx2,fma")`; `iq_rows_avx2():275` | DS4 (+Hy4/IK2/MM3/Ling copies) | **P2** + runtime `iq_isa():76` | Already dispatched (GCC/Clang) |
| `src/ds4/ds4_iq_cpu.cpp:415` | `IQ_BMI2 = target("avx2,fma,bmi2")`; `iq1s_rows_avx2():423` | DS4 lane | **P2** + `isa().bmi2` | Already dispatched |
| `src/ds4/ds4_iq_cpu.cpp:494-496` | `IQ_512`/`IQ_512BW`/`IQX_TARGET(s)` = `target("avx512f,…")` | DS4 lane | **P2** + `isa().x512/w512/pop512` | Already dispatched |
| `src/ds4/ds4_iq_cpu.cpp:650-653` | `IQX_ATTR` (VPOPCNTDQ variant) | DS4 lane | **P2** + `isa().pop512` | Already dispatched |
| `src/ds4/ds4_iq512_kern.inc` | AVX-512 rows (IQ2_XS, IQ3_XXS, IQ1_M), included once per tier with `IQX_NS`/`IQX_ATTR` | DS4 lane | **P2** (MSVC: `IQX_ATTR` empty — see §7) | Already dispatched (GCC/Clang) |
| `src/ds4/ds4_gguf_cpu.cpp:27-32` | `MX_TARGET(s)`/`MX_AVX2 = target("avx2,fma")`; `rows_avx2():95`, `hsum():87` | DS4 MX (MXFP4/int8) | **P2** + runtime `detect():219` | Already dispatched |
| `src/ds4/ds4_gguf_cpu.cpp:127-149` | `MXK_*` tiers: avx2 / avx2+avxvnni / avx / avx512 / avx512vnni (`MXK_ATTR`) | DS4 MX | **P2** + `pick_tier():273` (measured) + `SAGUARO_DS4_MX_TIER=` | Already dispatched; the measured pick is a nice model for 1.4 |
| `src/ds4/ds4_gguf_cpu.cpp:64` | `rows_scalar` fallback | DS4 MX | runtime | Already dispatched (scalar rung exists) |
| `src/ds4/ds4_mx_kern.inc` | int8 MXFP4 rows, one body per tier (`MXK_NS`/`MXK_ATTR`) | DS4 MX | **P2** (MSVC: empty) | Already dispatched (GCC/Clang) |
| `src/ds4/ds4_host_ar.cpp:64` | `target("avx2,f16c")` FP16 reduce-sum (all-reduce) | DS4 | **P2**; **no runtime probe** (assumes AVX2+F16C) | **Gap**: needs a probe/fallback for a universal binary |
| `src/hy4/hy4_lane.cpp:118` | `_mm_pause()` spin; delegates all IQ rows to `iqc::` (src/hy4/ds4) | Hy4 | cpuid only for the CPU name (`:896-908`) | Inherits DS4 dispatch; no own heavy SIMD |
| `src/mm3/mm3_host.cpp:14,33,47,56` | `dot`/`rms_rows`/`sum_into` `target("avx2,fma")`, `pause` `_mm_pause` | MM3 | **P2 but NO probe, NO scalar fallback** | **Gap**: MM3 CPU lane assumes AVX2+FMA on x86; aarch64 unsupported. 1.4: add probe + fallback (or route through ggml-cpu) |
| `src/mm3/mm3_cpu.cpp:22` | lane orchestration (pool/jobs); includes `<immintrin.h>` | MM3 | (no own SIMD kernels) | n/a |
| `src/ik2/ik2_cpu.cpp:20` | `isa_level()` (GCC `__builtin_cpu_supports` / MSVC `__cpuid`), env cap | IK2 | **runtime** | Already dispatched |
| `src/ik2/ik2_cpu.cpp:141,172` | `nvfp4_rows_avx512` `target("avx512f,avx512bw,avx512vl,fma")`, `target("avx")`; dispatch `:230-232` | IK2 | **P2** + `isa_level()` | Already dispatched (GCC/Clang); scalar rung exists |
| `src/ik2/ik2_lane.cpp`, `src/hy4/hy4_lane.cpp` | offload CPU lane (links DS4 rows) | IK2, Hy4 | inherits DS4 | n/a |
| `src/ling/ling_model.hpp:3` | "AVX2 / AVX1 CPU lane (the hy4 ds4 lane: iq_avx1_kern.inc where AVX2 is absent)" | Ling | inherits Hy4/DS4 rows | No own CPU SIMD; delegates |

---

## 6. Area H — aarch64 / NEON / Metal

There is **no hand-written NEON** in the repository's own code. aarch64 (DGX Spark / Grace, Apple Silicon Metal) is
served by:

| file:line | what | selection today | status / 1.4 handling |
| --- | --- | --- | --- |
| `CMakeLists.txt:2182-2186` | ggml-cpu built with `GGML_CPU_ARM_ARCH="armv8.6-a+dotprod+i8mm+fp16"`, `GGML_NATIVE=OFF` | **P3** build-time arch flag | **Machine-specific at build time.** 1.4: ggml-cpu would need its own runtime dispatch, or a shared NEON layer |
| `CMakeLists.txt:35-36,2220-2225` | "other architectures take the portable fallbacks and ggml-cpu's own NEON dot products"; `NOT MAYA_CPU_X86` → only `native_expert.cpp` + `portable.cpp` compiled | **P3** `MAYA_CPU_X86` | **Build-time arch choice** — the x86 SIMD kernels are not even compiled on an aarch64 build. 1.4: compile them in and let the probes reject them (they already do via §2/§6 shims) |
| `src/kernels/cpu/portable.cpp` | scalar fallback; aborts x86-only kernels (`:19`) | built instead of x86 kernels | See Area A |
| `engines/qfn/metal/include/metal_compat/cpuid.h` | arm64 CPUID shim → all probes false | **`#ifdef`** (Metal build) | Runtime gate already excludes x86 kernels on arm64 |
| `engines/qfn/metal/include/metal_compat/immintrin.h`, `src/engine/stubs*.cpp` | arm64 pause/fence + CPUID/intrinsic stubs | **`#ifdef`** | Sync only |
| `include/saguaro/platform/cpu_relax.hpp:13-16` | aarch64 `yield` / `dmb oshst` | **`#ifdef`** | Sync only |
| ggml-cpu (external `third_party/ggml`, fetched `CMakeLists.txt:2204-2212`) | NEON / AVX / AVX-512 dot products | upstream runtime dispatch (`ggml_cpu_has_*`) when `GGML_NATIVE`, else build-time | External; 1.4 must decide whether ggml-cpu's level is a build-time or run-time choice |

---

## 7. The MSVC question (P2's weak spot)

P2's `target(...)` attributes are GCC/Clang-only. On MSVC the macros expand to nothing
(`src/ds4/ds4_iq_cpu.cpp:43`, `src/ds4/ds4_gguf_cpu.cpp:31`, `src/kernels/cpu/exl3_cpu.cpp:40-51`,
`src/kernels/cpu/iq_avx1.cpp:20`). The code comments claim "MSVC compiles any intrinsic as it is"
(`ds4_gguf_cpu.cpp:24-26`, `ds4_mx_kern.inc:3-4`) and the shared kernels work around it with **P3** split files
(`MAYA_IQV_SPLIT`: `iq2v_rows_z.cpp` / `iq3v_rows_z.cpp` compiled `/arch:AVX512`, `CMakeLists.txt:2240-2246`).
The QFN engine and shared kernels use explicit per-file `/arch:` flags on MSVC (`CMakeLists.txt:2129-2130,2229-2246`;
`engines/qfn/CMakeLists.txt:1836-1837,1943-1956`). **Open question for 1.4:** confirm whether the model engines
(DS4/Hy4/IK2/MM3/Ling) are actually built on MSVC and, if so, how their empty-`target()` tiers get an ISA — or whether
they are GCC/Clang-only and the inventory should say so.

---

## 8. Area J — build-time ISA selection (the "machine-specific at build time" layer 1.4 removes)

| file:line | knob | what it fixes | engine |
| --- | --- | --- | --- |
| `CMakeLists.txt:26` | `MAYA_PORTABLE` | AVX2-baseline release build (ggml `GGML_NATIVE=OFF`, `GGML_AVX/AVX2/FMA/F16C/BMI2=ON`, `:2187-2191`) | maya |
| `CMakeLists.txt:2182-2200` | `GGML_NATIVE` / `GGML_AVX*` / `GGML_CPU_ARM_ARCH` | ggml-cpu's SIMD level (build host, or a fixed set, or an ARM arch) | maya (all) |
| `CMakeLists.txt:2195-2215` + `cmake/win_cpu_guard.cmake` + `cmake/win_cpu_features.py` | `MAYA_WIN_CPU_FEATURES` | Windows: configure-time CPUID read seeds ggml's SIMD cache (Smart App Control workaround) | maya (MSVC) |
| `CMakeLists.txt:2136-2156` | `MAYA_CPU_VNNI_EMULATE` | CPU expert kernel uses AVX512-BW instead of VNNI dot products | maya |
| `CMakeLists.txt:2240-2246` | `MAYA_IQV_SPLIT` | MSVC: separate AVX2 / AVX-512 row files | maya |
| `CMakeLists.txt:2220-2225,2267` | `MAYA_CPU_X86`, `MAYA_NATIVE_EXPERTS` | whether x86 SIMD kernels / native IQ experts are compiled | maya |
| `CMakeLists.txt:85-89` | `MAYA_ENABLE_SYCL` + `-mf16c` | SYCL runtime host F16C (Arc) | maya (IK2 SYCL) |
| `engines/qfn/CMakeLists.txt:38,43-49` | `SAGUARO_PORTABLE`, `SAGUARO_ISA_FLOOR=avx\|none` | older-CPU floor build (ggml floor + startup check) | strata |
| `engines/qfn/CMakeLists.txt:1850-1871,2660-2668` | `SAGUARO_HAVE_AVXVNNI_INTRINSICS` / `SAGUARO_AVXVNNI`, icx `/arch` fixup | whether AVX-VNNI copies are compiled | strata |
| `engines/qfn/CMakeLists.txt:1898-1920` | `GGML_*` floor settings | ggml-cpu SIMD for the floor build | strata |

Runtime overrides that already exist (the run-time half of the story): `SAGUARO_FORCE_AVX2`, `SAGUARO_FORCE_ISA`,
`SAGUARO_NO_AVXVNNI`, `SAGUARO_NO_IQ512/IQ256/IQ128`, `SAGUARO_NO_NVFP4_512/256`, `SAGUARO_IQ256_GATHER`,
`SAGUARO_DS4_MX_TIER`, `SAGUARO_EXL3_NO_VBMI2`, `SAGUARO_KQ256`, `SAGUARO_IQ3S_MT1`, `SAGUARO_GLM_CPU_MT/1T`.

---

## 9. Verdict — already dispatched vs needs runtime dispatch for one x86-64 binary

**Already runtime-dispatched (one binary works today on x86-64, GCC/Clang):**
- Shared `maya_kernels_cpu` AVX-512/AVX2/AVX1 kernels (Area A) — per-file ISA flag + `cpu_avx512_ok`/`cpu_avx2_ok`/`cpu_avx1_only` gates; `native_expert.cpp` is the dispatch model.
- QFN/Strata engine kernels (Area B) — same pattern, plus AVX-VNNI and trellis rungs; `SAGUARO_ISA_FLOOR` only changes ggml + the startup check.
- DS4 IQ rows + MX rows (Area C) — per-function `target()` + `iq_isa()`/`detect()`/`pick_tier()` (measured) + scalar fallback.
- IK2 NVFP4 (Area F) — `isa_level()` + `target()` + scalar rung.
- Hy4 / Ling (Areas D, G) — delegate to the DS4 rows; no own heavy SIMD.
- aarch64 exclusion (Area H) — the arm64 CPUID shim makes every probe false, so x86 kernels are never picked; ggml-cpu NEON does the compute.

**Needs work for "one binary + nothing machine-specific at build time":**
1. **MM3 host helpers** (`src/mm3/mm3_host.cpp:14-56`): AVX2+FMA assumed, **no CPUID probe, no scalar fallback**, x86-only. Add a probe + fallback (or route through ggml-cpu) — the clearest single-binary gap.
2. **DS4 all-reduce** (`src/ds4/ds4_host_ar.cpp:64`): `target("avx2,f16c")` with **no probe** — assumes AVX2+F16C.
3. **MSVC P2 path** (§7): empty `target()` macros + the `MAYA_IQV_SPLIT` split-file workaround are build-time; confirm MSVC support for the model engines or state it is GCC/Clang-only.
4. **ggml-cpu SIMD level** (§8): `GGML_NATIVE`/`GGML_AVX*`/`GGML_CPU_ARM_ARCH`/`win_cpu_guard` are machine-specific at build time. This is upstream, but 1.4's "nothing machine-specific at build time" forces a decision: runtime-dispatched ggml, or a shared core layer that replaces it.
5. **Build-time arch split** (`MAYA_CPU_X86`, `portable.cpp`): the x86 kernels are not compiled on an aarch64 build. A universal binary would compile everything in and rely on the probes (which already reject x86 on arm64).
6. **Compile-gated SIMD copies** (`SAGUARO_AVXVNNI`, `MAYA_CPU_VNNI_EMULATE`, `MAYA_IQV_SPLIT`): fold the build gate into the existing runtime probes (`cpu_avxvnni_ok()` etc.) so the code is always present and chosen at run time.
7. **AVX1 rung on MSVC** (`src/kernels/cpu/iq_avx1.cpp:20` returns false): no AVX1 rows on MSVC; decide whether 1.4 keeps an AVX1 rung at all.

---

## 10. Open questions for the 1.4 design

- Is ggml-cpu (external) in scope for "nothing machine-specific at build time", or does 1.4 replace its CPU lane with the shared core layer?
- Are the model engines (DS4/Hy4/IK2/MM3/Ling) expected to build on MSVC, or are they GCC/Clang-only? (Determines whether §7 is a real gap.)
- Should the per-file ISA flags (P1) become per-function `target()` (P2) everywhere for consistency, or is P1 acceptable because each TU is still in the one binary?
- Does 1.4 want a *measured* tier pick (as DS4 MX `pick_tier()` already does) as the house standard, or pure CPUID gating?
- aarch64: keep ggml-cpu NEON as the compute layer, or write a shared NEON core? (There is no hand-written NEON today.)