# ARCH 1.4 — SUMMARY of the arch14 inventories (input for the Opus 1.4 plan)

Purpose: group the 1.4 architecture rework into work items, each with a rough agent-hours estimate and a
recommended order. **This document plans nothing and changes nothing** — it is the distilled input for the
Opus 1.4 plan, which makes the decisions. The 1.4 direction (Ken 12-06): **binaries + one shared
core/platform layer + nothing machine-specific at build time.**

Base: `saguaro/dev` @ `ec20e9978`. Source inventories read from the `saguaro/q1-arch14-*` branches
(each is `docs/design/arch14/<name>.md` on its own branch; line numbers there are that branch's base):

| inventory | branch | what it covers |
|---|---|---|
| `build-flags.md` | `saguaro/q1-arch14-build-flags` | every build-time decision that makes a binary machine/host-specific (ISA flags, CUDA/HIP arch lists, host probes, setup detection, build env) |
| `cpu-simd.md` | `saguaro/q1-arch14-cpu-simd` | every hand-written CPU SIMD path and how it is selected (P1 per-file flag / P2 `target()` / P3 build-time knobs) |
| `dependencies.md` | `saguaro/q1-arch14-deps` | bundled / third-party deps per engine (llama.cpp, ggml, forks, Python, system libs) |
| `gpuless-ci.md` | `saguaro/q1-arch14-gpuless-ci` | every test suite and whether it runs without a GPU; what a GPU-less CI could run |
| `handshake.md` | `saguaro/q1-arch14-handshake` | how the server finds, version-checks and talks to each engine binary today |
| `arch14-kernel-libs.md` | `saguaro/q1-arch14-kernel-libs` | GPU kernels per architecture: sources, arch filtering, PTX/JIT, arch-specific defaults |
| `legacy-names.md` | `saguaro/q1-arch14-legacy-names` | every legacy Strata/Maya name and what migration (if any) each needs |
| `arch14-platform-dup.md` | `saguaro/q1-arch14-platform-dup` | the duplicated OS/platform layers (pinned alloc, mmap, direct I/O, threads/affinity, VMM) |

**Missing:** `saguaro/q1-arch14-ondisk-formats` has **no `docs/design/arch14/` doc** (its tip is the base
commit `ec20e9978` — that inventory has not landed). The on-disk-format decisions below are therefore drawn
from `legacy-names.md` §7 and `dependencies.md`, and are flagged where the missing inventory would matter
(open question OQ-0).

## How to read the hours

- **agent-hours** are a *rough planning estimate* for one agent doing the item (read, change, verify on CPU
  where possible, commit) — not a commitment, and not wall-clock. Ranges reflect the spread between "the
  inventories already tell us exactly what to do" and "this needs a design decision first."
- **order** is the recommended sequence (phases A→H below). Items inside a phase are roughly independent and
  can be parallelised; the phases are dependency-ordered. GPU verification is always the manager's (this is
  an inventory/plan document; nothing here was built or run).
- An item's **source** column names the inventory (and section) it comes from, so the Opus plan can pull the
  full `file:line` tables from the branch docs instead of repeating them here.

---

## Phase A — prerequisites and decisions (block everything else)

| id | work item | source | rough agent-hours | order / depends |
|---|---|---|---|---|
| A1 | Decide the shared namespace + include-tree name (`saguaro::` / `include/saguaro/`?) and confirm the model engines (DS4/Hy4/IK2/MM3/Ling) build on MSVC or are GCC/Clang-only | legacy-names §2/§3/OQ1; cpu-simd §7/OQ | 2–4 (decision only) | first; blocks C1, D8, E3 |
| A2 | Decide whether ggml-cpu (external) is in scope for "nothing machine-specific at build time", or whether 1.4 replaces its CPU lane with the shared core layer | cpu-simd §8/OQ; dependencies §1 | 2–4 (decision only) | first; blocks E6, F1 |
| A3 | Decide `maya-metal` keep-vs-rename (the one target whose name IS the user-visible binary) and the `maya:*` metrics-namespace keep-vs-migrate | legacy-names §6a/§5d/OQ2 | 1–2 (decision only) | first; blocks C2, C3 |
| A4 | Land the missing `ondisk-formats` inventory (branch has no doc) so the on-disk migration is decided from a real inventory, not inferred | (this summary) | 4–8 (inventory task) | first; blocks C5 |
| A5 | Settle the four dead-reference findings the build-flags inventory surfaced (stale `win_simd_features`, dead `SAGUARO_ENABLE_SYCL`, dead `glm_dsa.cmake` include, frozen `STRATA_VERSION="0.1.48-metal"`) — remove or restore | build-flags §8 OQ1–4 | 3–6 | early; cheap cleanup |

**Phase A total: ~12–24 agent-hours (mostly decisions + one inventory).**

## Phase B — widen the test surface first (so the rework is covered)

Rationale: do this before the big restructure so every later change has a green CPU-only baseline to break.
All of it is CPU-only / CI-config work; no GPU.

| id | work item | source | rough agent-hours | order / depends |
|---|---|---|---|---|
| B1 | Fix the test-suite defaults (`tests/CMakeLists.txt` never committed → both suites silently default OFF; Catch2 path dead) and guard `expert_parity` on `EXISTS pack/full/experts.bin` | gpuless-ci §4.2/§4.4/OQ1/OQ2 | 3–6 | first in B |
| B2 | Add the ctest CPU job (no code): root `cmake -DMAYA_BUILD_TESTS=ON` (no toolkit) `ctest -E expert_parity` → **+76 Linux tests**; optionally `engines/qfn` standalone → **+~119** | gpuless-ci §3/§4.1 | 6–10 | after B1 |
| B3 | Move the ~24 trapped host-only tests (30 registrations) out of the GPU gate so they build/test without a toolkit — "the shared core/platform layer should build and test once" | gpuless-ci §4.3 | 8–14 | after B1; pairs with D |
| B4 | Fold `tests.yml`'s ten hand-compiled `c++` steps into the ctest job; gate the Windows tools suite once a green run proves it | gpuless-ci §4.5/§4.6 | 4–8 | after B2 |
| B5 | Decide the 18 orphan `tests/` GPU-era programs (fold into card-tests umbrella or delete) and delete the dead `engines/qfn/tests/sycl/test_setup_intel_prefill.py` | gpuless-ci §2.7/OQ4/OQ6 | 3–6 | anytime in B |

**Phase B total: ~24–44 agent-hours.**

## Phase C — renames + migrations (mechanical, tool-driven; before the big restructure)

Rationale: land the final names first so the platform/build rework (D, E) lands in the renamed tree instead
of being renamed twice. The rename machinery already exists (`tools/saguaro/rename_*.py`, `rename_rules.py`)
and passes `--check` at base; this is "the same tool run one step further."

| id | work item | source | rough agent-hours | order / depends |
|---|---|---|---|---|
| C1 | One shared namespace + include tree: `strata::`/`maya::` → shared (11,415 hits / 1,186 files); `include/saguaro_qfn` + `include/saguaro` → one tree (2,772 / 977); `git mv` + rule-driven `#include` fix, drop the qfn exception | legacy-names §2/§3 | 15–25 | after A1 |
| C2 | CMake target/project/binary names take the program's name (`saguaro-glm`, `saguaro-qfn`, …); OUTPUT_NAME mappings + "target keeps its old name" comments disappear; touches every build line, CI workflow, `saguaro.py`, docs build sections | legacy-names §6 | 10–15 | after A3 |
| C3 | Finish the log-prefix sweep: extend `LOG_SRC_PATHS` to `engines/qfn/metal` + `engines/qfn/include` (70 prefixes left) + hand-fix usage/`--version` lines (ds4/mm3/ling/qfn) + thread names + User-Agent strings; **keep the two server-parsed prefix lines' spelling** | legacy-names §5a/§5b/§5c | 5–8 | after C2 |
| C4 | Python module/package renames in one sweep: `strata_tokenizer` (64 refs, converge the two copies), `strata_control` (25 modules), `maya_quants` (28 refs), `maya_bench/changed/golden/import/nightly/quant` + their tests | legacy-names §7.9 | 10–15 | after A1 |
| C5 | Wire + on-disk **dual-read/dual-route** migrations (the only family with real migrations): `.strata` pack format + magic **keep reading unchanged**; GGUF keys (`strata.ple.*`, arch `strata-embd`/`strata-ple`) dual-read; session/slot identity ids dual-read; cache/tuning magics (`STRATA_/MAYA_*_V1`) dual-read; `~/.maya/` dot-names dual-read; `/v1/strata/*` routes dual-route; browser `strata.*` storage keys + `indexedDB("maya")` decide migrate-vs-fresh; `strata_tune` config key joins `migrate_configs.py` | legacy-names §7.1–§7.8/OQ3–6 | 20–30 | after A4; needs a release-window rule |
| C6 | Build-time option names: top-level `MAYA_*` → the one shared family; retire the `STRATA_X→MAYA_X` alias shim (`cmake/maya_old_names.cmake`); kept-`STRATA_` tuning macros take the shared spelling or are documented frozen; **`STRATA_VERSION`/`MAYA_VERSION` values are load-bearing (printed + keyed into saved state) — rename the define, keep the value format** | legacy-names §8 | 10–15 | after A1/A3 |

**Phase C total: ~70–108 agent-hours.**

## Phase D — the shared platform layer (consolidation)

Rationale: one `platform/` library, header-only where engines cannot link each other (the `aux_cpus.hpp`
rule), compiled once for all binaries; everything below it runtime-detected. Source of truth for the
divergence list is `arch14-platform-dup.md`.

| id | work item | source | rough agent-hours | order / depends |
|---|---|---|---|---|
| D1 | `platform::memory` — strata's superset copy (`lock_resident[_ranges]`, mlock notes) wins; merge the two `PinnedArena` twins into one granule-register/give-back API; migrate the **five raw-`cudaHost*` engines (306 occurrences: ds4/hy4/ik2/mm3/ling)** onto it | platform-dup §A | 30–40 | after C1 |
| D2 | `platform::arena` — merge `granule_arena.hpp`'s four primitives and strata `address_range.hpp`'s four (reserve/commit/discard/release); pure growth arithmetic on top per engine | platform-dup §B | 15–20 | after D1 |
| D3 | `platform::vmm` — ONE wrapper in strata's `vmm.cpp` shape (runtime detection, chunk handles, `vmm_last_error`); reduce the seven Range/Pool classes to growth policies; **delete the five CMake `*_HIP_VMM` probes** | platform-dup §E | 25–35 | after A2; pairs with E5 |
| D4 | `platform::threads` — strata's `aux_cpus` + `numa_cpus` + `thread_name` as the base; fold in ds4/ling topology readers + pin helpers (**one cpulist parser, one topology reader, one affinity API**); converge the two CPU pools (576 vs 1502 lines) | platform-dup §D | 20–30 | after C1 |
| D5 | `platform::direct_file` — the strata copy (worker pinning, macOS branch) as the one async unbuffered reader; DS4's per-fd refusal registry + ling's calibration/fallback become policies; **one 4096 alignment constant** | platform-dup §C | 10–15 | after D1 |
| D6 | `platform::host` — the readings family: RAM avail/total (mm3's cgroup walk as the Linux one), commit limit, DXGI dedicated + shared (maya `dedicated.hpp` + strata `gpu_shared_memory_budget`), macOS (`mac_memory`), PSI/oomd/rotational probes, `give_back` policy | platform-dup §A/§F | 15–20 | after D1 |
| D7 | `platform::misc` — `fatal_trace` (already universal), `env_switch`/`env_report`/`saguaro_env`, `idle_gate`, `commit_growth`, `read_stdin`/`seek_cur`/`read_small`, mm3 `populate_mapped` + ds4 `prefetch` family as one populate/advise API | platform-dup §F | 8–12 | after D1 |
| D8 | Deduplicate `ggml-common.h` (top-level vs qfn copy → one in the shared layer); move `strata_control` + converge the two `strata_tokenizer` copies into the shared core/platform layer (the driver's `sys.path` append into one engine's tree goes away) | dependencies §2; legacy-names §7.9; handshake §1 | 8–12 | after C4 |

**Phase D total: ~131–184 agent-hours.** (Largest phase; D1 is the single biggest item.)

## Phase E — build-time → runtime (the rework itself)

Rationale: the heart of 1.4. Remove machine-specific choices from the binary; detect at run time. Source of
truth: `build-flags.md`, `cpu-simd.md`, `arch14-kernel-libs.md`.

| id | work item | source | rough agent-hours | order / depends |
|---|---|---|---|---|
| E1 | One shared CPU-kernel library compiled once at a fixed floor + runtime dispatch, replacing the per-source ISA flags (root `CMakeLists.txt:2079-2264`, qfn `:1830-1985`) — "the biggest block"; the `SAGUARO_FORCE_ISA`/CPUID machinery + `native_expert.cpp` dispatch model already exist | build-flags §9.1; cpu-simd §3/§4/§9 | 40–60 | after C1/D4 |
| E2 | Fold the compile-gated SIMD copies into the existing runtime probes: `SAGUARO_AVXVNNI`, `MAYA_CPU_VNNI_EMULATE`, `MAYA_IQV_SPLIT` (code always present, chosen at run time) | cpu-simd §8/§9.6; build-flags §3.1 | 10–15 | after E1 |
| E3 | Fix the dispatch gaps for a universal binary: MM3 host helpers (AVX2+FMA assumed, no probe, no fallback), DS4 all-reduce (`ds4_host_ar.cpp:64` no probe), the MSVC `target()`-empty path (per A1's MSVC decision) | cpu-simd §5/§7/§9.1–3/§9.7 | 10–20 | after A1 |
| E4 | Per-arch GPU kernel libs + one arch resolver: collapse the per-engine arch filters + `native` resolution (root `:228-324`, `:1180-1192`, `:1438-1456`, `:1611-1638`; qfn `:269-319`) to one supported range / per-arch libs; the `strata_kq` ABI (`mmq_kq_abi.hpp`) + `ik2` `90a` + `strata_mmq_w4a4` `12xa` are the per-arch-lib models; arch coverage becomes declarative lib metadata | kernel-libs §1/§2/§3/§6; build-flags §1.2 | 30–50 | after A2 |
| E5 | Runtime probes replace build-time defines: `MAYA_HIP_ARCHS`, `SAGUARO_HIP_ARCHS`, `SAGUARO_VISION_HIP_ARCHS`, the five `*_HIP_VMM`, `MAYA_HAS_WMMA`, `SAGUARO_NATIVE_EXPERTS` — `gpu_arch.h` (vision-qfn), `arch_defaults.cpp` (qfn) and strata `vmm.cpp` already show the runtime-probe pattern | build-flags §9.3; kernel-libs §4; platform-dup §E | 20–30 | after D3 |
| E6 | ggml-cpu SIMD-level decision (per A2): runtime-dispatched ggml, or the shared core layer replaces its CPU lane; drop `GGML_NATIVE`/`win_cpu_guard` host-native paths; one vendored ggml (see F1) | cpu-simd §8/§9.4/OQ; build-flags §1.1 | 15–25 | after A2/F1 |
| E7 | Build-time platform defaults → runtime policy tables: `gfx12_platform_defaults.hpp` and friends become a runtime policy table; per-engine CC floors (`MIN_CC`/`DS4_MIN_CC`/`MM3_MIN_CC`/…) collapse to one supported range read by build and setup alike | kernel-libs §6; platform-dup §F; build-flags §5 | 8–12 | after E4 |

**Phase E total: ~133–212 agent-hours.** (E1 is the single largest item in the whole rework.)

## Phase F — dependencies (vendoring / packaging)

Rationale: a binary release ships built artifacts and must not fetch or patch at install/configure time.
Source of truth: `dependencies.md`.

| id | work item | source | rough agent-hours | order / depends |
|---|---|---|---|---|
| F1 | One vendored ggml copy in-repo (or pre-built): remove the three `FetchContent`s (root `:2203`, `metal_backend.cmake:37`, qfn `:1923`) and `setup.py`'s install-time download; pre-apply `mmq-fused-swiglu.patch` + the two Metal patches into the vendored copy; keep the one llama.cpp pin (`3cf03257`) as the single source | dependencies §1/§2 | 20–30 | after A2; pairs with E6 |
| F2 | Decide the third fork (agentionai/llama.cpp `073bc9e68`, trellis types): vendor the trellis files fully into one place, or drop the trellis types from the release | dependencies §2/§7 | 4–8 | after A2 |
| F3 | Vendor the Python `PY_PACKAGES` set as offline wheels (like `third_party/wheels` already is for the TUI) so a binary install never touches PyPI | dependencies §4 | 8–12 | anytime |
| F4 | Ship/bundle the GPU runtime libs: `cudart`+`cublas` (NVIDIA), the ROCm DLLs `amdhip64`/`rocblas`/`hipblas`/`hipblaslt` per GPU arch (AMD; keep the qfn Windows delay-load pattern); make zstd required-and-vendored or drop pack reading; vendor `gguf-py`; assemble the attribution list; **flag the DFlash2 drafter MODEL (CC BY-NC-ND 4.0) in any release checklist** | dependencies §5/§6/§7 | 12–18 | after E4 |
| F5 | Drop dead knobs from a release: `SAGUARO_ORACLE_*` (dormant), Catch2/`tests/`, micro-benchmarks, the optional oneMKL shim (unless Intel-GPU product is claimed); `data/exl3-exllamav3/*.bin` are test-only fixtures | dependencies §3/§6/§7 | 4–8 | anytime |

**Phase F total: ~48–76 agent-hours.**

## Phase G — handshake (server ↔ binary)

Rationale: replace name-sniffing / version-string guessing / byte-greps with one declared handshake. The
manifest pattern already exists in `strata_control/engine_component.py`; the cheap pre-GPU `--version` call
already exists (`generate.cpp:3091-3095`). Source of truth: `handshake.md`.

| id | work item | source | rough agent-hours | order / depends |
|---|---|---|---|---|
| G1 | One handshake before `--serve`: extend `--version` (or a `--handshake` on the pipe) to exchange binary version, protocol version(s) (line/batch/ENC/measure), capability words + INFO keys, argv flags, and min/max server/protocol version; server refuses/degrades **by declaration** | handshake §7.1 | 15–25 | after C2/E4 (stable binaries) |
| G2 | Generalize the `engine_component.py` manifest (schema, hashes, `min_runtime`, `min_driver`, typed refusals) to every engine; retire BUILD.json-beside-exe and MAYA-BUILD.json's machine-specific fields (nvcc paths, GPU ids) | handshake §7.2; build-flags §5 | 15–20 | after G1 |
| G3 | Protocol versions + one schema: GEN/BGEN sampling keys, DONE/BDONE fields, PP/RDONE/RHB optional fields, the slot-line vocabulary are duplicated driver↔engine with no shared definition; the `_VlenLines` divert + ik2 `head`-line re-parsing are symptoms of one undeclared multiplexed pipe | handshake §4/§7.3 | 20–30 | after G1 |
| G4 | Declare the environment channel: unify the two near-duplicate `child_env` implementations; name which `SAGUARO_*` vars the binary reads (mirrored `SAGUARO_REPEATABLE` semantics, `SAGUARO_RESERVE_RESTARTED` as restart state go away) | handshake §5/§7.4 | 10–15 | after G1 |
| G5 | Retire the path/name conventions: driver picked by exe suffix (`server.py:27-40`), `saguaro-qfn-qwen4`→`saguaro-qfn` migration, `strata-device` sibling-file convention, `strata-sycl.sh` indirection, the relative-exe resolution asymmetry between the two drivers | handshake §1/§7.5 | 8–12 | after G2 |

**Phase G total: ~68–102 agent-hours.**

## Phase H — setup UX (last; integrates everything)

Rationale: the user-facing surface that consumes the reworked build/release. Source: `build-flags.md` §5,
`dependencies.md` §4–6, `handshake.md` §1–2.

| id | work item | source | rough agent-hours | order / depends |
|---|---|---|---|---|
| H1 | Shrink MAYA-BUILD.json to source hash + version + targets (machine facts — nvcc path, GPU ids, lib dirs — move to the runtime-detected platform layer) | build-flags §5; handshake §2 | 6–10 | after G2 |
| H2 | Config JSON as the single server↔binary meeting point, with a version field the server checks at start | handshake §1/§2 | 6–10 | after G1 |
| H3 | Offline install: binary release ships the built artifacts + vendored wheels; no llama.cpp download, no FetchContent, no PyPI at install time | dependencies §6 | 8–12 | after F1/F3 |
| H4 | Per-arch prebuilt libs remove the toolkit-per-arch problem (CUDA 12.x for Pascal/Volta, ≥12.8 for Blackwell); setup picks a release, not a build config | kernel-libs §5; build-flags §5 | 8–12 | after E4/F4 |

**Phase H total: ~28–44 agent-hours.**

---

## Recommended order (one line per phase)

1. **A** — decisions + land the missing ondisk-formats inventory + cheap dead-reference cleanup. *(~12–24 h)*
2. **B** — widen the CPU-only test surface so the rework has a baseline. *(~24–44 h)*
3. **C** — renames + migrations, tool-driven, land the final names first. *(~70–108 h)*
4. **D** — the shared platform layer (one `platform/` lib; D1 is the biggest). *(~131–184 h)*
5. **E** — build-time → runtime (E1 shared CPU-kernel lib + E4 per-arch GPU libs are the giants). *(~133–212 h)*
6. **F** — dependencies: one vendored ggml, offline wheels, bundled GPU runtime libs. *(~48–76 h)*
7. **G** — the handshake (one declared exchange; generalize the component manifest). *(~68–102 h)*
8. **H** — setup UX: shrink the stamp, offline install, per-arch prebuilt libs. *(~28–44 h)*

**Grand total (rough): ~514–794 agent-hours.** Phases B, C, F are largely independent of each other and can
run in parallel once A's decisions are in; D and E are the critical path and overlap heavily (D3↔E5, D1↔E1,
E6↔F1). GPU verification for every phase is the manager's — this plan documents no builds and no GPU runs.

---

## Cross-cutting open questions (for the Opus 1.4 plan / Ken)

Collected from every inventory's open-questions section, de-duplicated. **OQ-0 is new from this summary.**

- **OQ-0 (new):** `saguaro/q1-arch14-ondisk-formats` has no inventory doc — the on-disk-format group (C5) is
  planned from `legacy-names.md` §7 + `dependencies.md` alone. Land that inventory before committing C5.
- **OQ-1:** Is ggml-cpu (external) in scope for "nothing machine-specific at build time", or does 1.4 replace
  its CPU lane with the shared core layer? *(cpu-simd §10; A2)*
- **OQ-2:** Are the model engines (DS4/Hy4/IK2/MM3/Ling) expected to build on MSVC, or are they GCC/Clang-only?
  Determines whether the `target()`-empty path is a real gap. *(cpu-simd §7/§10; A1)*
- **OQ-3:** Should per-file ISA flags (P1) become per-function `target()` (P2) everywhere, or is P1 acceptable
  because each TU is still in the one binary? *(cpu-simd §10)*
- **OQ-4:** Does 1.4 want a *measured* tier pick (DS4 MX `pick_tier()` already does) as the house standard, or
  pure CPUID gating? *(cpu-simd §10)*
- **OQ-5:** aarch64: keep ggml-cpu NEON as the compute layer, or write a shared NEON core? (No hand-written
  NEON exists today.) *(cpu-simd §10)*
- **OQ-6:** The shared namespace / include-tree name (`saguaro::` / `include/saguaro/`?) — C1/C2's work order
  is fixed either way. *(legacy-names OQ1; A1)*
- **OQ-7:** `maya-metal` keep-or-rename (user-visible binary) and the `maya:*` metrics namespace (wire name —
  decide with the dashboards, `docs/MONITOR.md`). *(legacy-names OQ2; A3)*
- **OQ-8:** The wire release-window rule for C5's dual-read/dual-route (how long the server answers
  `/v1/strata/*` and reads `strata_*` keys); the C122 precedent (one release, notes read once) is the model.
  *(legacy-names OQ3)*
- **OQ-9:** `indexedDB.open("maya", 1)` — a rename orphans every stored chat unless a migration runs; decide
  migrate-vs-fresh. *(legacy-names OQ4)*
- **OQ-10:** The three engines' autotune-table magics (`STRATA_/MAYA_*_V1`): dual-read is cheap, but if 1.4
  also changes the table format, one migration replaces three. *(legacy-names OQ5)*
- **OQ-11:** `strata_tune` rides in users' config JSON sampling blocks — its dual-read belongs to
  `migrate_configs.py`'s family, not only the server's. *(legacy-names OQ6)*
- **OQ-12:** The two `strata_tokenizer` copies and the `strata_control` qfn/top split — converging them is
  part of "one shared core/platform layer"; the rename is the easy half. *(legacy-names OQ7; D8)*
- **OQ-13:** `tests/CMakeLists.txt` (Catch2 suite behind `MAYA_CUDA_TESTS`) was never committed on any branch
  — dead reference or missing file? Wire or delete. *(gpuless-ci OQ1; B1)*
- **OQ-14:** `expert_parity`'s data: should CI fetch/generate `pack/full/experts.bin`, or do both copies get
  the `EXISTS` guard? *(gpuless-ci OQ2; B1)*
- **OQ-15:** The 18 orphan `tests/` GPU-era programs: delete in 1.4, or move under a card-tests umbrella?
  *(gpuless-ci OQ4; B5)*
- **OQ-16:** `tools/accuracy/test_vs_llamacpp.py` has no `__init__.py` — confirm 3.12 discovery picks it up
  (CPU-only either way) and name it explicitly if the lane should own it. *(gpuless-ci OQ5)*
- **OQ-17:** `engines/qfn/tests/sycl/test_setup_intel_prefill.py` is dead (imports a missing
  `sycl/setup_intel.py`); delete with the SYCL remnants, or restore? *(gpuless-ci OQ6; B5)*
- **OQ-18:** Two upstream pins coexist — BUILD `3cf03257` and CITATION `272aad8b9` (`ref/upstream-llama.cpp`);
  they must not drift into each other; 1.4 should say so in one place. *(dependencies §7)*
- **OQ-19:** `third_party/ggml/` holds no compiled ggml (only header + pin + license + three patches);
  `DGX_SPARK_BUILD.md`'s "patched copy of ggml-cuda sources" overstates it — the vendored copy should be the
  honest version. *(dependencies §7)*
- **OQ-20:** `strata_kq` carries a static CUDA runtime + its own copy of `ggml_cuda_host` symbols — should
  1.4's libs share the runtime or keep the isolation? *(kernel-libs OQ2)*
- **OQ-21:** Per-arch libs force a decision on the engines' deliberately-duplicated kernel sources
  (`src/hy4/ds4` vs `src/ds4`, `MAYA_DS4_IQ_ONLY`, `DS4_IQ_MIN_FORMS`): one kernel source set with
  per-engine defines, or per-engine libs? *(kernel-libs OQ1)*
- **OQ-22:** The DFlash2 drafter MODEL (not code) is CC BY-NC-ND 4.0 — a binary release must not bundle or
  auto-offer it; flag in any release checklist. *(dependencies §7)*
- **OQ-23 (build-flags §8):** four dead references — `cmake/win_cpu_features.py` calls the dropped
  `setup.win_simd_features()`; `engines/qfn/CMakeLists.txt:18` `SAGUARO_ENABLE_SYCL` → missing `sycl/`;
  root `CMakeLists.txt:2658` includes the missing `cmake/glm_dsa.cmake`; `engines/qfn/metal` hardcodes
  `STRATA_VERSION="0.1.48-metal"`. Remove or restore (A5).
- **OQ-24 (build-flags §8):** arch-list divergence — qfn's `hip_backend.cmake` knows gfx1151/gfx1152, the
  root's does not; unify into one table (folds into E4's one-resolver work).