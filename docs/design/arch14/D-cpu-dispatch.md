# arch14 / D — runtime CPU dispatch: one x86-64 binary that serves AVX1..AVX-512/VNNI/VBMI

Design for 1.4 work item 1.4 (PLAN-DRAFT phase 1; SUMMARY items E1–E3): replace the per-source ISA flags chosen
at build time (`root CMakeLists.txt:2079-2264`, `engines/qfn/CMakeLists.txt:1830-1985`) with one shared
CPU-kernel story — kernels compiled once for every ISA tier the release supports, chosen at run time behind a
single dispatch table, with the CPUID probe read once. Covers function multiversioning vs per-ISA TUs +
dispatch table, the affected kernels (from `docs/design/arch14/cpu-simd.md` on `saguaro/q1-arch14-cpu-simd`,
reviewed MERGE-WITH-NITS), how tests cover every path, and Windows (cl / icx / clang-cl) + Linux + macOS.

**DESIGN ONLY.** No code changed, nothing built, no GPU run. Base: `saguaro/dev` @ `ec20e9978`.
Sources: `cpu-simd.md` (the kernel inventory; its citations were re-verified by its review), `build-flags.md`
§9.1, `gpuless-ci.md` §2.3/§2.4/§5 (the test surface), `SUMMARY.md` E1–E3, `PLAN-DRAFT.md` phase 1.
Decisions that 1.1 owes this design (namespace, MSVC support, ggml-cpu scope) are marked OQ and the design
states what it needs from them.

---

## 1. The problem, in one paragraph

Today a binary's CPU instruction-set coverage is fixed at build time: per-file ISA flags
(`set_source_files_properties(... COMPILE_OPTIONS "-mavx512f;..." )` / `/arch:AVX512`), CMake knobs
(`MAYA_PORTABLE`, `SAGUARO_ISA_FLOOR`, `MAYA_CPU_VNNI_EMULATE`, `MAYA_IQV_SPLIT`, `MAYA_CPU_X86`,
`SAGUARO_AVXVNNI`, the `GGML_*` family, `win_cpu_guard`), and — on aarch64 — x86 kernels not compiled at all.
Ken's 12-06 direction: **one binary per program, nothing machine-specific at build time, every machine choice
detected at run time.** The good news the inventories found: the run-time half already exists. Every kernel
family is already gated by a CPUID probe (`cpu_avx512_ok`, `cpu_avx2_ok`, `cpu_avx1_only`, `iq_isa`,
`detect()`/`pick_tier()`, `tier_mask()`, `isa_level()`), `native_expert.cpp` is a working dispatch layer, and
`SAGUARO_FORCE_ISA`/`SAGUARO_FORCE_AVX2` already fake lower tiers for tests. What is missing is (a) one probe
read once instead of four parallel CPUID readers, (b) the build-time knobs and the compile-gated kernel copies
folded into that runtime layer, (c) two unprobed gaps (MM3, DS4 all-reduce) that would take an illegal
instruction on a CPU without AVX2+FMA in a universal binary, and (d) a test surface that proves every rung.

## 2. What exists today (the three mechanisms, per cpu-simd §1)

- **(P1) per-file ISA flag + runtime CPUID gate.** The whole TU is compiled for one ISA; the call site is gated
  by a probe. Used by the shared `maya_kernels_cpu` AVX-512/AVX2 kernels and the QFN engine kernels
  (`CMakeLists.txt:2125-2160,2229-2246`; `engines/qfn/CMakeLists.txt:1836-1841,1943-1968`). Single-binary
  compatible already: the flag fixes the TU's ISA, not the machine — every tier's code is in the one binary and
  the probe decides. The comment at `CMakeLists.txt:2079-2090` states exactly this rule (and why the scalar
  fallback must NOT sit in a wide-ISA TU).
- **(P2) per-function `target(...)` + runtime CPUID probe.** Baseline TU, each kernel function carries
  `__attribute__((target("avx2,fma")))` etc.; a probe picks the tier; scalar/ggml fallback exists. Used by the
  model engines (DS4 `ds4_iq_cpu.cpp:41/415/494-496`, DS4 MX `ds4_gguf_cpu.cpp:27-32,127-149`, EXL3
  `exl3_cpu.cpp:33-38`, IK2 `ik2_cpu.cpp:141,172`, maya AVX1 rows `iq_avx1.cpp`). GCC/Clang-only: on MSVC the
  macros expand to nothing and the code relies on per-file `/arch:` or the `MAYA_IQV_SPLIT` split files.
- **(P3) build-time ISA selection.** The machine-specific layer 1.4 removes (cpu-simd §8): the knobs above plus
  `GGML_NATIVE`/`GGML_CPU_ARM_ARCH` (`CMakeLists.txt:2182-2200`), the Windows configure-time CPUID read
  (`cmake/win_cpu_guard.cmake`, `CMakeLists.txt:2195-2215`), `MAYA_CPU_X86` (x86 kernels not compiled on
  aarch64, `CMakeLists.txt:2219-2225`), and qfn's `SAGUARO_ISA_FLOOR`/`SAGUARO_PORTABLE`
  (`engines/qfn/CMakeLists.txt:38-52`).

The probes themselves (cpu-simd §2; all verified by the cpu-simd review): maya `expert_layout.cpp:29/61/96/131`,
qfn `expert_layout.cpp:26-346` (thirteen: `cpu_isa_cap`, `cpu_avx512_ok`, `cpu_avx512bw_ok`, `cpu_avx2_ok`,
`cpu_avx1_ok`, `cpu_sse42_ok`, `isa_floor_build`, `cpu_gather_fast`, `cpu_gather_fast_here`, `cpu_avxvnni_ok`,
`cpu_name`, `cpu_features`, `cpu_require_expert_support`), plus four parallel families in the model engines:
`iq_isa()` (`ds4_iq_cpu.cpp:76`), `detect()`/`pick_tier()`/`measure_tier()` (`ds4_gguf_cpu.cpp:219/273/287` —
a **measured** tier pick with `SAGUARO_DS4_MX_TIER=` override), `tier_mask()`/`detect_tier()`
(`exl3_cpu.cpp:1147/1159`), `isa_level()` (`ik2_cpu.cpp:20`). Every probe is cached in a `static const`
initializer (one CPUID pass per probe, thread-safe), but the caches are per-probe: `cpu_avx512_ok`,
`cpu_avx2_ok`, `iq_isa`, `detect`, `tier_mask` and `isa_level` each re-read leaves 0/1/7 and XGETBV
independently, with slightly different feature sets and env handling (`SAGUARO_FORCE_AVX2` is honoured in the
maya/qfn AVX-512 probes; `SAGUARO_FORCE_ISA` only in qfn's `cpu_isa_cap`).

## 3. The two candidate mechanisms

### 3.1 Function multiversioning (compiler FMV: `target_clones`/IFUNC, `__builtin_cpu_supports`)

What it would buy: the compiler emits one version per ISA and a resolver picks at load; no hand-written tables.

Why it is **not** the design (all four reasons are disqualifying on their own):

1. **Portability.** IFUNC resolvers are a Linux/ELF+glibc mechanism. They do not exist on macOS (Mach-O) or
   Windows (COFF/PE). The repo ships all three, plus arm64. Clang's `target_clones` lowers to IFUNC, so it is
   Linux-only too; GCC's is likewise. MSVC/cl has no FMV at all.
2. **The Windows story.** The repo's Windows host compilers are cl (with per-file `/arch:` and the icx
   `/clang:-mavx512vnni`-style fixups, `CMakeLists.txt:2660-2671`) and ROCm's clang++ for HIP
   (`engines/qfn/cmake/hip_backend.cmake:117-120`). Only per-TU flags or the clang `target` attribute work
   there; neither is FMV.
3. **The policy the compilers cannot express.** Two existing behaviours are dispatch policies, not ISA facts:
   the **measured** tier pick (DS4 MX `pick_tier()`/`measure_tier()`, `ds4_gguf_cpu.cpp:273/287` — it times
   tiers and may choose below the CPUID maximum) and the **per-core** gather policy (`cpu_gather_fast_here()`,
   qfn `expert_layout.cpp:242-260`: CPUID 0x1Ah core type, E-core-only detection per thread, Alder Lake+).
   A load-time IFUNC resolver can do neither.
4. **Auditability.** `engines/qfn/tools/check_isa_guard.py` disassembles the linked binary (Linux: the static
   lib; Windows: `/MAP` + capstone/pefile) and fails unless every EVEX/AVX-VNNI/VAES/GFNI/SHA-holding function
   is an allow-listed kernel entry behind a CPU check. FMV's resolver-selected COMDAT copies would defeat the
   check's whole premise; the hand-written table keeps the "wide code is only reachable behind a probe"
   invariant statically visible.

FMV is noted as rejected, not ignored: if a future tier count makes the table unbearable, the P2 `target()`
families are the ones that could adopt `target_clones` on Linux only, behind the same table interface.

### 3.2 Per-ISA TUs + one dispatch table (the existing P1/P2 hybrid, generalised) — **the design**

Every ISA tier's kernels are compiled into the one binary (P1 per-file flags where MSVC must accept them, P2
`target()` where GCC/Clang give finer granularity), and a single run-time layer decides which entry runs:

- **One probe, read once** (§4): a `cpu_caps` singleton — one CPUID pass (leaves 0, 1, 7, 7.1, 0x1Ah) + one
  XGETBV, env caps applied at init — that every predicate derives from.
- **One tier ladder** (§5): scalar → SSE4.2+POPCNT → AVX1 → AVX2+FMA+F16C → AVX-512 F/BW/VL/DQ → +VNNI(+VBMI),
  with AVX-VNNI-256, VBMI2, VPOPCNTDQ, BMI2 as feature bits rather than rungs.
- **One table shape per kernel family** (§6): a struct of function pointers (one per rung) resolved once from
  `cpu_caps`, mirroring the ladder `native_expert.cpp:pick_rows()` already runs
  (`src/kernels/cpu/native_expert.cpp:106-150`: `cpu_avx512_ok()` → `cpu_avx2_ok()` → `cpu_avx1_only()`, each
  with its `SAGUARO_NO_IQ512/IQ256/IQ128` opt-out and a ggml-cpu `vec_dot` floor).
- **The env channel stays** (cpu-simd §8's list): `SAGUARO_FORCE_ISA`, `SAGUARO_FORCE_AVX2`, `SAGUARO_NO_*`,
  `SAGUARO_DS4_MX_TIER`, … — they are the run-time half of the story already, and the tests (§9) use them.

Why this wins: it is the mechanism the codebase already uses and has already hardened (the `isa_guard_check`
ctest, the SDE emulated-CPU tests, the per-family parity tests); it works on cl, icx, clang-cl, GCC and Clang
on all three OSes; it keeps the measured pick and the per-core gather policy; and "per-file ISA flag" stops
being a machine-specific choice the moment every tier is in the binary — it becomes just one encoding of
"this TU's code is AVX-512", which is a property of the kernel, not of the build machine.

### 3.3 Decision summary

| # | decision | one line |
|---|---|---|
| D-1 | Mechanism | per-ISA TUs + explicit dispatch table (P1/P2 hybrid generalised); compiler FMV rejected (§3.1) |
| D-2 | Probe | one `cpu_caps` singleton, CPUID read once, env caps applied at init; per-core gather check stays per-thread |
| D-3 | Ladder | scalar / SSE4.2+POPCNT / AVX1 / AVX2+FMA+F16C / AVX-512 F,BW,VL,DQ / +VNNI(+VBMI); VNNI-256, VBMI2, VPOPCNTDQ, BMI2 are feature bits |
| D-4 | Encodings | keep P1 per-file flags as the MSVC-compatible encoding; prefer P2 `target()` where it exists; both behind the one table. Opportunistic per family, not a big-bang rewrite |
| D-5 | Compile gates | fold `SAGUARO_AVXVNNI`, `MAYA_CPU_VNNI_EMULATE`, `MAYA_IQV_SPLIT` into runtime selection (E2, §7) |
| D-6 | ggml-cpu | outcome-neutral: the design works whether 1.1/A2 keeps runtime-dispatched ggml, replaces its CPU lane, or vendors a fixed-ISA copy; release builds drop `GGML_NATIVE` host-native selection either way |

## 4. D-2 in detail: the `cpu_caps` singleton

Today's six independent CPUID readers collapse into one, in the shared platform layer (1.3's `platform::`
library; the namespace is 1.1/A1's decision — this design calls it `cpu_caps` and keeps the existing probe
names as wrappers during migration):

```
struct cpu_caps {                      // filled once, at first use (static init / call_once)
    unsigned leaf0_max, leaf7_max;
    bool osxsave, avx, fma, f16c, avx2, bmi1, bmi2;
    bool avx512_f, avx512_bw, avx512_vl, avx512_dq, avx512_vnni, avx512_vbmi,
         avx512_vbmi2, avx512_vpopcntdq, avxvnni;          // leaf 7 / 7.1
    unsigned xcr0_avx512_state;                             // XGETBV(0) & 0xE6 == 0xE6
    int    isa_cap;                                         // SAGUARO_FORCE_ISA: 3 native, 2 avx2, 1 avx, 0 sse
    bool   force_avx2;                                      // SAGUARO_FORCE_AVX2=1
    // derived, in ladder order:
    tier   best() const;                                    // the D-3 ladder
    bool   has(tier t) const; bool feat(feat_bit f) const;
};
```

Rules:

1. **Read once.** One pass over leaves 0, 1, 7, 7.1 and one XGETBV; every predicate (`cpu_avx512_ok()` and
   its five siblings, `iq_isa().avx2/...`, `detect().Cpu{...}`, `tier_mask()`, `isa_level()`) becomes a
   projection of the singleton. The existing names and signatures stay (call sites in both roots keep
   compiling); the four engine-local probe families are deleted once their projections are proven equal —
   the equality is exactly what the new `cpu_caps_test` (§9) checks per env setting.
2. **Env caps apply at init**, with today's semantics: `SAGUARO_FORCE_ISA=avx2|avx|sse` caps qfn's ladder
   (`engines/qfn/src/kernels/cpu/expert_layout.cpp:26-38`); `SAGUARO_FORCE_AVX2=1` forces the AVX-512 probes
   false (maya `expert_layout.cpp:31`, qfn `:44`); unrecognised values warn and are ignored (qfn `:36`). The
   design extends `SAGUARO_FORCE_ISA` to the maya root and the model engines (today only qfn honours it) —
   that is what makes "test every rung on one machine" possible (§9.2.3).
3. **arm64 keeps reporting nothing.** The `<cpuid.h>` shim pattern (`engines/qfn/metal/include/metal_compat/
   cpuid.h`, every leaf reads 0) makes `cpu_caps` all-false on aarch64, so no x86 rung is ever picked; this is
   already how the Metal build excludes x86 kernels (cpu-simd §6). The singleton initialises to "no x86"
   under the same `#ifdef`, no runtime cost.
4. **The per-core gather check stays out of the singleton.** `cpu_gather_fast_here()`
   (`engines/qfn/src/kernels/cpu/expert_layout.cpp:242-260`) reads CPUID 0x1Ah per thread because hybrid
   P/E-ness is a per-core property; it remains a separate per-thread query, documented as such.
5. **Brand string and messages** (`cpu_name()`, qfn `:276`) move onto the singleton too — one leaf-0x8004
   read, cached with everything else.

## 5. D-3 in detail: the tier ladder

| rung | name | gate (all from `cpu_caps`) | today's users |
|---|---|---|---|
| 0 | scalar | baseline x86-64 | all families' fallbacks; `portable.cpp` on aarch64 |
| 1 | sse42 | SSE4.2 + POPCNT | qfn `SAGUARO_ISA_FLOOR=none` floor; `cpu_sse42_ok()` (qfn `expert_layout.cpp:174`) |
| 2 | avx1 | AVX + OSXSAVE | qfn `cpu_avx1_ok()` (`:146`); maya `cpu_avx1_only()` (`iq_avx1.cpp:28`, MSVC→false); qfn `kq_avx1.cpp`, `q2_avx1.cpp`, `iq_avx1.cpp` (P1 `/arch:AVX`) |
| 3 | avx2 | AVX2 + FMA (+F16C where the kernel uses it) + OS saves YMM | `cpu_avx2_ok()` (maya `:96`, qfn `:111` — qfn's also requires F16C); the bulk of the AVX2 kernels |
| 4 | avx512 | F/BW/VL/DQ + XCR0 0xE6 | `cpu_avx512bw_ok()` (maya `:61`, qfn `:77`); `iq_avx512.cpp`, `kq_avx512.cpp`, `iq512_kern.inc`, `tq_avx512.cpp`, `nvfp4_avx512.cpp` |
| 5 | avx512_vnni | rung 4 + VNNI (+VBMI where the kernel uses it) | `cpu_avx512_ok()` (maya `:29`, qfn `:42` — both require VNNI+VBMI); `expert.cpp`, `iq_avx512_one.cpp` (VBMI+BMI2), `tq_avx512.cpp` |
| bits | avxvnni (256-bit VNNI), vbmi2, vpopcntdq, bmi2, f16c | leaf 7 / 7.1 bits | `cpu_avxvnni_ok()` (qfn `:261`, `SAGUARO_NO_AVXVNNI`), `cpu_bmi2_ok()` (maya `iq_avx512_one.cpp:97`), `cpu_avx512_vbmi2()` (`exl3_cpu.cpp:1112`, `SAGUARO_EXL3_NO_VBMI2`), `cpu_f16c()` (`:1132`) |

Notes:

- The ladder is a **total order with feature bits hanging off it**, which is what the existing probes already
  assume (`cpu_avx512_ok()` ⊃ `cpu_avx512bw_ok()` ⊃ `cpu_avx2_ok()` ⊃ `cpu_avx1_ok()` ⊃ `cpu_sse42_ok()`;
  the `SAGUARO_ISA_FLOOR` check at `engines/qfn/src/program/generate.cpp:4245-4275` walks the same order).
- **F16C is a bit, not a rung**, even though qfn's `cpu_avx2_ok()` tests it: kernels that need F16C test the
  bit; the DS4 all-reduce gap (§7.2) is exactly a kernel that assumed the bit without testing it.
- **Measured selection is allowed below the ladder, never above.** DS4 MX's `pick_tier()`/`measure_tier()`
  (`ds4_gguf_cpu.cpp:273/287`) may time rungs and pick a lower one (its comment records the AVX2-vs-AVX-512
  clock reality); the rule the design adds: the measured pick must intersect `cpu_caps.best()` — a measured
  CPU can never choose a rung the CPUID gate forbids. Pure-CPUID gating remains the house default for
  correctness gates; measured picking stays where it already is (OQ-4).
- The startup floors stay but change meaning: `cpu_require_expert_support()` (qfn `expert_layout.cpp:346`,
  called from `generate.cpp:4457`) and maya's `no_simd_kernel()` (`expert_layout.cpp:131`) stop being
  "this build refuses your CPU" and become "this kernel family has no rung for your CPU; here is what runs
  instead" (ggml-cpu / scalar), with the message keeping today's advice text.

## 6. The affected kernels (cpu-simd §3–§6, per family)

Each family's "1.4 handling" column below is the work item; the citations are cpu-simd's (review-verified).

### 6.1 Shared / maya kernels — `maya_kernels_cpu` (`src/kernels/cpu`, `CMakeLists.txt:2125-2160,2219-2267`)

| family | today | 1.4 handling |
|---|---|---|
| `expert.cpp` (Q2_0, AVX-512 VNNI+VBMI) | P1 + `cpu_avx512_ok()` | keep P1 encoding; table entry; `MAYA_CPU_VNNI_EMULATE` folds (§7.3) |
| `q2_avx2.cpp` (Q2_0+Q8_1 act, AVX2; VNNI copy under `SAGUARO_AVXVNNI`) | P1 + P3 gate | compile the VNNI copy always; gate on `cpu_avxvnni_ok()` only (§7.3) |
| `iq_avx512.cpp`, `kq_avx512.cpp`, `iq_avx512_one.cpp` | P1 + probes | table entries; no change beyond the caps singleton |
| `iq_avx2.cpp` | P1 + `cpu_avx2_ok()` | table entry |
| `iq_avx1.cpp` (128-bit rows, `target("avx,sse4.2,ssse3")`) | P2; **MSVC→false** (`:20`) | keep P2; MSVC rung is OQ-3 |
| `iq2v_rows.cpp`/`iq3v_rows.cpp` (+`_z.cpp` under `MAYA_IQV_SPLIT`) | P2; P3 split on MSVC | split becomes the only MSVC encoding, option dropped (§7.4) |
| `exl3_cpu.cpp` (scalar/AVX2/AVX-512/VNNI/VBMI2) | P2 + `tier_mask()` | `tier_mask()` becomes a `cpu_caps` projection; MSVC empty-macro path per OQ-1 |
| `native_expert.cpp` (`pick_rows():106`, `pick_rows1():159`) | runtime dispatch + env | **the model**: its ladder becomes the table resolver; env opt-outs move onto `cpu_caps` init |
| `portable.cpp` (aarch64 scalar) | compiled instead of x86 kernels | compiled **alongside** them; probes reject x86 on aarch64 (§7.6) |

### 6.2 QFN / Strata engine kernels — `strata_kernels_cpu` (`engines/qfn/src/kernels/cpu`, `engines/qfn/CMakeLists.txt:1830-1985`)

| family | today | 1.4 handling |
|---|---|---|
| `expert.cpp`, `q2_avx2.cpp` | P1 (+`SAGUARO_AVXVNNI` probe `:1848-1871`) | as 6.1; the `SAGUARO_HAVE_AVXVNNI_INTRINSICS` compile probe becomes a runtime `cpu_caps.avxvnni` (the compiler probe only decides whether the *intrinsic spelling* compiles — keep it as a source-availability guard, drop it as a selection gate) |
| `iq_avx512.cpp`, `nvfp4_avx512.cpp`, `iq_avx2.cpp`, `kq_avx2.cpp`, `nvfp4_avx2.cpp`, `tq_avx2.cpp`, `tq_avx512.cpp` | P1 + `cpu_avx*_ok()`/`tq_isa()` | table entries |
| `kq_avx1.cpp`, `q2_avx1.cpp`, `iq_avx1.cpp` (P1 `/arch:AVX`, the older-CPU rungs, issue #1699) | P1 + `cpu_avx1_ok()` | table entries; these are the rungs `SAGUARO_ISA_FLOOR=avx` builds exist for — the floor build itself is retired (§8) |
| `tq_cpu.cpp` (scalar trellis) | runtime `tq_isa()` | rung 0 entry |
| `native_expert.cpp` (`tq_rows_own():38`, dispatch `:295-314`, trellis `:340-345`, nvfp4 `:381-388/459-464`) | runtime + env | the reference dispatch layer; same treatment as maya's |

### 6.3 Model engines (DS4, Hy4, MM3, IK2, Ling)

| family | today | 1.4 handling |
|---|---|---|
| DS4 IQ rows (`ds4_iq_cpu.cpp:41/275/415/423/494-496/650-653`, `iq512_kern.inc`) | P2 + `iq_isa()` | P2 stays (GCC/Clang); on cl per OQ-1; `iq_isa()` → caps projection |
| DS4 MX rows (`ds4_gguf_cpu.cpp:27-32/64/87/95/127-149`, `ds4_mx_kern.inc`) | P2 + `detect()` + **measured** `pick_tier()` + scalar rung `:64` | stays; measured pick intersects the ladder (§5); `SAGUARO_DS4_MX_TIER` stays |
| DS4 all-reduce (`ds4_host_ar.cpp:63-82`) | P2, **no probe** | **gap — fix (§7.2)** |
| MM3 host helpers (`mm3_host.cpp:11-56`: `dot`, `rms_rows` `target("avx2,fma")`; `sum_into` `target("avx2")`; `pause`) | P2, **no probe, no scalar rung** | **gap — fix (§7.1)** |
| IK2 NVFP4 (`ik2_cpu.cpp:141/172`, dispatch `:230-232`) | P2 + `isa_level()` + scalar rung | `isa_level()` → caps projection |
| Hy4 / Ling lanes | delegate to the DS4 rows (`src/hy4/ds4/…`, `src/ling/…`) | inherit; no own SIMD |

### 6.4 aarch64 / Metal

No hand-written NEON exists (cpu-simd §6). The design does not create one: on aarch64 the probes report no
x86 rung, `portable.cpp`/ggml-cpu NEON compute, and the Metal build keeps its CPUID/immintrin stubs
(`engines/qfn/metal/include/metal_compat/`, `src/engine/stubs*.cpp`). A macOS "universal" binary is a fat
binary (two slices, each dispatching within its own arch) — Mach-O has no in-binary x86+arm64 runtime switch.
Whether ggml-cpu NEON stays the aarch64 compute layer or a shared NEON core replaces it is OQ-5 (1.1/A2's
ggml decision), out of this design's scope beyond "the probes must keep rejecting x86 kernels there".

## 7. The gaps and the build-time folds (the actual code work, SUMMARY E2/E3)

### 7.1 MM3 host helpers — no probe, no fallback (E3, the clearest gap)

`src/mm3/mm3_host.cpp:11-56`: `dot` and `rms_rows` carry `target("avx2,fma")`, `sum_into` `target("avx2")`,
`pause()` is `_mm_pause()`; there is no CPUID probe anywhere in `src/mm3` and no scalar rung; the caller
(`mm3_tp.cu:203-205`) is ungated. On a CPU without AVX2+FMA in a universal binary this is an illegal
instruction, not a slow path. **Fix:** gate the three helpers on `cpu_caps` rung 3 (AVX2+FMA; `sum_into` on
AVX2 alone), add scalar rungs (the loops are short; `dot` already has a scalar tail at `:24`), and add the
functions to `check_isa_guard.py`'s allow-list as gated entries. Tests: §9.2.4.

### 7.2 DS4 all-reduce — `ar_host_sum` no probe (E3)

`src/ds4/ds4_host_ar.cpp:63-82`: `target("avx2,f16c")` under a compile-time `HAR_X86` only; the scalar loop at
`:77-82` is the vector loop's tail handler (it runs after `i + 8 <= i1` exhausts), not a fallback; the sole
caller `ds4_kernels.cu:5669` is ungated. **Fix:** probe F16C+AVX2 at first call (cached), scalar path otherwise;
same isa_guard treatment. The FP16 min/max NaN semantics (`:73-74`, `:80`) must match between rungs — the
parity test in §9.2.4 covers it.

### 7.3 `SAGUARO_AVXVNNI` and `MAYA_CPU_VNNI_EMULATE` — compile gates fold into runtime (E2)

- `SAGUARO_AVXVNNI` (qfn `engines/qfn/CMakeLists.txt:1850-1871`, maya `CMakeLists.txt` via the same knob
  family): the AVX-VNNI copies of the AVX2 kernels (`q2_avx2.cpp`, `iq_avx2.cpp`, `*_rows.inl`) are compiled
  only when the compiler probe passes, and taken at run time only when `cpu_avxvnni_ok()` (qfn
  `expert_layout.cpp:261`, `SAGUARO_NO_AVXVNNI` opt-out). **Fold:** always compile the copies (the compiler
  probe stays only as a source-availability guard for old toolchains — Rocky 9's GCC 11 + binutils 2.35,
  `CMakeLists.txt:2136-2146`), select on `cpu_caps.avxvnni` alone.
- `MAYA_CPU_VNNI_EMULATE` (`CMakeLists.txt:2136-2156`): chooses at build time between VNNI dot products and
  AVX512-BW's u8×s8 dots in `expert.cpp` (the `MAYA_CPU_DPBUSD_BW=1` define). **Fold:** compile both forms
  (P2 `target()` per function on GCC/Clang; two TUs on cl), pick on `cpu_caps.avx512_vnni` — the BW form is
  simply rung 4's entry for this kernel. The toolchain probe (`MAYA_CPU_VNNI_ASM`) keeps deciding whether the
  VNNI *spelling* compiles, never whether it runs.

### 7.4 `MAYA_IQV_SPLIT` — already runtime, make it the only MSVC encoding (E2)

The split (`iq2v_rows_z.cpp`/`iq3v_rows_z.cpp`, `/arch:AVX512`, `CMakeLists.txt:2229-2246`) is *not* a
build-time machine choice: the caller runs each form only where the CPU takes it (the comment at
`CMakeLists.txt:2234-2237` records the #1235 Windows-decode measurement that forced the split). **Fold:**
drop the option; the split is the unconditional MSVC encoding of the P2 families, and the GCC/Clang single-file
`target()` form stays as-is. The dispatch table sees one family with two rungs either way.

### 7.5 The MSVC empty-`target()` path (E3, shape depends on OQ-1)

On cl the P2 macros expand to nothing (`ds4_iq_cpu.cpp:43`, `ds4_gguf_cpu.cpp:31`, `exl3_cpu.cpp:40-51`,
`iq_avx1.cpp:20`) and the code comments claim "MSVC compiles any intrinsic as it is". If 1.1/A1 says the model
engines build on cl, the P2 families need the qfn-style per-TU `/arch:` encoding (D-4) or a clang-cl build
(the repo already accepts ROCm's clang++ as the Windows HIP host, `hip_backend.cmake:117-120`, and icx with
`/clang:` fixups, `CMakeLists.txt:2660-2671`). If A1 says GCC/Clang-only, the empty macros stay and the
inventory says so. **This design requires no decision beyond "one of the two", and is neutral between them**
(both are D-4 encodings behind the same table).

### 7.6 `MAYA_CPU_X86` build split and the portable fallback (E3-adjacent)

`CMakeLists.txt:2219-2225`: on aarch64 only `native_expert.cpp` + `portable.cpp` are compiled — the x86
kernels are not even in the binary. **Fold for the universal binary:** compile everything in, let the probes
reject x86 on aarch64 (they already do via the shim pattern, §4.3). Keep `MAYA_CPU_X86` as a release-packaging
knob (an aarch64-only pack may still skip the x86 TUs for build time), default ON everywhere.

### 7.7 ggml-cpu (E6 — deferred to 1.1/A2, this design is outcome-neutral)

The engine's own kernels sit on top of ggml-cpu's `vec_dot` as the floor rung (`native_expert.cpp` dispatch,
§6). Whichever way A2 decides — runtime-dispatched ggml, shared-layer replacement, or a vendored fixed-ISA
copy (F1) — the table's rung-0/floor entries point at whatever ggml offers. What this design fixes regardless:
release builds stop selecting ggml's ISA from the build host (`GGML_NATIVE`, `win_cpu_guard`,
`CMakeLists.txt:2192-2199`) and stop shipping per-floor ggml builds (`SAGUARO_ISA_FLOOR`'s ggml settings,
`engines/qfn/CMakeLists.txt:1898-1920`); one vendored ggml (F1) carries one declared ISA set.

## 8. Build-time knobs: retire, keep, change meaning

| knob | today | 1.4 |
|---|---|---|
| `SAGUARO_ISA_FLOOR` (qfn `:43-52`) | older-CPU build: ggml floor + startup check | **retire** as a build: one binary's rungs 0–2 cover those CPUs; `isa_floor_build()` (`expert_layout.cpp:189`) and the `generate.cpp:4245-4275` floor check become messages off `cpu_caps` |
| `SAGUARO_PORTABLE` (qfn `:38`, maya `CMakeLists.txt:26`) | AVX2-baseline release build | **retire**: the universal binary's release build; the static-MSVC-runtime part stays (it is a runtime-distribution choice, not an ISA choice) |
| `MAYA_PORTABLE` | same for maya | **retire** (same) |
| `GGML_NATIVE` / `win_cpu_guard` (`:2192-2215`) | host-native ggml ISA; Windows configure-time CPUID seed | **retire** in release builds (runtime decides; §7.7) |
| `MAYA_CPU_VNNI_EMULATE`, `SAGUARO_AVXVNNI`, `MAYA_IQV_SPLIT` | compile gates | **fold into runtime** (§7.3–7.4); compiler-availability probes stay as source guards |
| `MAYA_CPU_X86` | x86 kernels compiled or not | **default ON everywhere**; kept as a pack-size knob (§7.6) |
| per-file `/arch:` / `-m…` flags | the P1 encoding | **stay** (D-4), but only ever as "this TU is tier N" — never as "this build is for machine M"; `isa_guard_check` enforces it |
| icx `/clang:-mavx512vnni` fixups (`:2660-2671`) | icx spelling | **stay** while icx is supported; P2 `target()` (which icx honours) is the cleaner encoding if icx becomes a first-class Windows path |
| env overrides (`SAGUARO_FORCE_ISA` and the `SAGUARO_NO_*` family, cpu-simd §8) | runtime tier forcing | **keep and widen**: `SAGUARO_FORCE_ISA` extended to maya + model engines (§4.2); they are the test channel (§9.2.3) |

## 9. How tests cover every path

### 9.1 What already covers the rungs (gpuless-ci §2.3/§2.4 — all CPU-only)

- **Per-kernel parity tests** against ggml/scalar references: `router_dot_parity` + `_avx`,
  `iq_avx2_parity` (+`_iq3s_mt1`), `iq_avx1_parity`, `kq_avx1_parity`, `q8k_quant_parity` (+`_avx`),
  `tq_cpu_parity` (+`_avx2`), `nvfp4_cpu_parity`, `q2_bitplane_parity`, `native_hadamard_test`,
  `dequant_q5_1_test`, `df2_head_q4_test`, `ds4_markov_q8_test`, `native_split_test`, `native_rows_exact_test`,
  `ds4_iq1_rows_nopdep`/`_measured`, `ling_gu_clamp_test` (qfn `:1988-2046`, `:2534-2679`; root
  `:2273-2300`, `:2464-2518`), `expert_multi_test` (skips 77 without AVX-512, qfn `:2556`).
- **`isa_guard_check`** (qfn `:2640-2652`, SKIP 77): disassembles the linked binary and fails if wide-ISA code
  is reachable outside the allow-list — the static proof that the table's gates hold.
- **SDE emulated CPUs** (qfn `:2654-2667`): `sde_hsw_*` (Haswell: AVX2, no AVX-512) and `sde_adl_*`
  (Alder Lake: AVX-VNNI) over five parity tests — today's only way to *execute* the lower rungs on one box.
- **Env forcing**: `SAGUARO_FORCE_ISA`, `SAGUARO_FORCE_AVX2`, the `SAGUARO_NO_*` family, `SAGUARO_DS4_MX_TIER`
  — the rungs' opt-outs are already testable without SDE.
- **The trapped host-only tests** (gpuless-ci §2.3: `ds4_mx_rows`, `ds4_iq512_rows(_default)`,
  `ds4_iq_avx1_rows(_default)`, `ds4_iq_host_test`, the `mm3_*`/`ling_*` set) cover the model-engine rungs but
  sit inside the GPU gate; 1.2 moves them out (its item 3) — this design's changes must land behind that move
  so they stay covered CPU-only.

### 9.2 What this design adds

1. **`cpu_caps_test`** (new, both roots): under the env matrix (`SAGUARO_FORCE_ISA=avx2|avx|sse`,
   `SAGUARO_FORCE_AVX2=1`, `SAGUARO_NO_AVXVNNI=1`, unset) assert (a) the singleton's bits match the CPUID
   reading the old per-probe code made (the equality proof for §4.1), (b) `best()` follows the ladder,
   (c) the old probe names and the new projections agree for every setting. Runs anywhere, no GPU.
2. **`dispatch_table_test`** (new, both roots): for every kernel family, the resolved table is non-null on
   every rung the CPU legally has, resolves to the next-lower rung (or the ggml/scalar floor) below it, and
   the resolved entry's output matches the parity reference on the *current* tier — extending the
   `native_rows_exact_test` pattern to the DS4/EXL3/IK2 families the trapped tests cover.
3. **A per-tier CI job** (the vehicle is 1.2's ctest CPU job, gpuless-ci §4.1): run the CPU parity herd once
   per `SAGUARO_FORCE_ISA` setting on an ordinary runner — no SDE needed to exercise rungs 0–2 and the
   opt-out paths; SDE's `hsw`/`adl` chips stay for the *instruction-level* proof on the AVX2/VNNI rungs.
   Add an AVX-512 SDE chip (`skl`/`icl`) to the `sde_${chip}_${test}` loop (qfn `:2655`) when SDE is present —
   today only hsw/adl are wired, so rung 4/5 has no emulated execution.
4. **Gap regressions** (§7.1–7.2): `mm3_host` scalar-vs-AVX2 parity for `dot`/`rms_rows`/`sum_into` (the
   trapped `mm3_lane_test` family, once 1.2 frees it), and an `ar_host_sum` FP16 parity test across the F16C
   bit on/off (`SAGUARO_FORCE_ISA` cannot drop F16C alone today — the caps design adds a `SAGUARO_NO_F16C`
   test knob, or the test runs the scalar path directly).
5. **isa_guard extension**: after §7.1–7.2, `mm3_host.cpp`'s helpers and `ar_host_sum` join the allow-list as
   gated entries; the check keeps proving the invariant for the whole universal binary.

### 9.3 What the manager runs (never in a GPU-less lane; listed per the plan)

- **Per-tier throughput on real hardware** (PLAN-DRAFT phase 1's card list, CPU half): the expert-lane benches
  — `tests/ds4_cpu_bench.cpp`, `ds4_lane_bench.cpp`, `ds4_iq_avx1_bench.cpp`, `ds4_mx_bench.cpp`, and the
  `glm_cpu_bench` the `native_expert.cpp:112-114` comment cites — on at least one AVX-512 box, one AVX2 box
  and one older box, forced with `SAGUARO_FORCE_ISA`/`SAGUARO_FORCE_AVX2`, before and after: no regression on
  any tier. (CPU-only, but the boxes are the manager's.)
- **The GPU-gated parity herd that exercises the same kernels through the engines**: `native_expert_parity_*`
  (qfn `:2458-2513`), the top-level GPU block's `*_parity` set (`CMakeLists.txt:690-2075`), `dequant_bf16_test`
  (38 GB model, qfn `:2546-2550`).
- **SDE on a card box** if the manager wants the emulated-tier runs inside the GPU pipeline (SDE itself is
  CPU-only; this is convenience, not requirement).

### 9.4 The coverage argument, stated plainly

Every rung is covered three ways: *statically* (isa_guard proves wide code is gated), *by execution* (parity
tests per family + SDE hsw/adl + the FORCE_ISA matrix on ordinary runners), and *by measurement* (the manager's
per-tier benches, no regression on any tier). The two gaps get their own regressions (§9.2.4). What cannot be
covered CPU-only is the engines' GPU-side behaviour with the same kernels — that is the manager's list above.

## 10. Implementation order (the 1.4 work breakdown, SUMMARY E1–E3, ~75–120 h)

Dependencies: **1.1** (namespace/include-tree decision, the MSVC answer, the ggml answer) and **1.2** (the
green CPU-only baseline: the ctest job, the trapped tests out of the GPU gate) come first; this item blocks
nothing outside phase 1 except E6/F1's ggml shape.

1. **`cpu_caps` singleton + wrappers** (§4): platform layer (1.3's `platform::cpu` or `platform::misc` per
   1.3's landing), both roots' probes become projections; `cpu_caps_test` lands with it. (15–20 h)
2. **Gap fixes** (§7.1–7.2): MM3 probe+scalar rungs, `ar_host_sum` probe+scalar path, isa_guard allow-list,
   the two regressions (§9.2.4). (10–15 h)
3. **E2 folds** (§7.3–7.4): AVXVNNI both roots, `MAYA_CPU_VNNI_EMULATE` two-form, IQV_SPLIT unconditional.
   (10–15 h)
4. **Universal compile-in** (§7.6): `MAYA_CPU_X86` default ON, `portable.cpp` alongside; the aarch64 build
   keeps working through the shims. (5–10 h)
5. **Per-family table unification** (§6): both roots' dispatch ladders become table resolvers over the caps;
   opportunistic P1→table per family, `native_expert.cpp` first (it is the model). (20–30 h)
6. **Knob retirement** (§8): `SAGUARO_ISA_FLOOR`, `SAGUARO_PORTABLE`/`MAYA_PORTABLE`, `GGML_NATIVE`/
   `win_cpu_guard` out of release builds; messages off `cpu_caps`. (10–15 h; the ggml part waits on A2/E6)
7. **Test + CI wiring** (§9.2): `dispatch_table_test`, the per-tier FORCE_ISA job (1.2's vehicle), the SDE
   AVX-512 chip. (5–10 h)

Each step lands green on the CPU-only surface before the next; the manager's per-tier benches (§9.3) run
before/after step 5 (the big one) and after step 6.

## 11. Open questions

- **OQ-1 (1.1/A1):** do the model engines (DS4/Hy4/IK2/MM3/Ling) build on MSVC/cl? Gates §7.5's shape
  (per-TU `/arch:` encoding vs clang-cl vs "GCC/Clang-only, documented"). The design is neutral; it needs an
  answer, not a direction.
- **OQ-2 (1.1/A2):** ggml-cpu in scope or replaced? Gates §7.7/step 6's ggml half; the table interface is
  outcome-neutral by construction.
- **OQ-3:** the AVX1/SSE rungs on MSVC (`iq_avx1.cpp:20` returns false — no AVX1 rows on cl today): keep
  (encode as a `/arch:AVX` TU) or drop the rung on Windows? Affects release-matrix coverage of Sandy/Ivy
  boxes, not the mechanism.
- **OQ-4:** measured tier pick as house standard or pure CPUID? This design: CPUID gates correctness,
  measured picking stays where it exists (DS4 MX) and must intersect the ladder (§5). If Ken wants measured
  picking everywhere, the caps singleton grows a `measure()` hook — cheap, but it buys runtime on every start.
- **OQ-5:** aarch64 compute layer: ggml-cpu NEON (today) or a shared NEON core (none exists)? Out of this
  design's scope beyond the probes' rejection (§6.4); it is A2's ggml answer plus a 1.4-later decision.
- **OQ-6:** namespace/include-tree for the shared `cpu_caps` (`saguaro::`? `maya::`? `strata::`?) — 1.1/A1.
  This design uses the existing probe names as the migration surface so the answer lands late without rework.

## 12. What this design deliberately does NOT do

- No compiler FMV/IFUNC (§3.1) — recorded as rejected, with the reason, so it is not re-litigated mid-1.4.
- No new NEON kernels (§6.4, OQ-5).
- No change to the ggml-cpu lane's API (only to how its ISA is selected, §7.7, pending A2).
- No big-bang P1→P2 rewrite: D-4 keeps both encodings; the table is the only thing every family must agree on.
- No GPU-side work: the per-arch GPU libraries are 1.4's E4 (a different design doc).