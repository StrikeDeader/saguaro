# arch14 / legacy-names - every legacy Strata and Maya name in the tree

Inventory for the 1.4 architecture rework (Ken 12-06: binaries + one shared core/platform layer + nothing
machine-specific at build time). **Inventory only - nothing here is renamed, moved or migrated by this task.**

Base: `ec20e9978` (saguaro/dev, "Merge Saguaro 1.3.4 back into dev"). Scan date: 2026-12-07.

## How this inventory was made

`scratch/inventory.py` (not committed - `scratch/` is gitignored) scanned every text file of the worktree
(2,151 files) for the name families below and counted them per file. Excluded, following the house skip list
(`tools/saguaro/rename_rules.py`): `.git/`, `third_party/` (vendored), build trees, `ref/`, `scratch/`,
`docs/` and `bench/results/` (prose and recorded runs), `CHANGELOG.md` / `NOTICE.md` (the register names both
sides on purpose), and `PLAN-/REPORT-/NEXT-/REVIEW-RESULT-/FIX-REPORT-*.md` (task papers that quote old names
to describe them). Counts are occurrences of the category's patterns, not of the words "strata"/"maya" in
prose; a file's count says how much of that family it carries, nothing more.

The four rename tools (`tools/saguaro/rename_env.py`, `rename_internal_maya.py`, `rename_log_prefixes.py`,
`rename_upstream.py`) all pass `--check` at this base: whatever they were scoped to sweep IS swept. What
remains is exactly what their scopes and exception lists leave behind - this document is that remainder,
plus the names no rename family ever owned (the server's wire keys, the browser's storage keys, the pack
format's on-disk names).

Engine column: which program the name reaches. `qfn` = the QFN engine (`saguaro-qfn`, engines/qfn),
`qfn-metal` = engines/qfn/metal (the Metal half of the QFN engine), `qfn-vision` = engines/qfn/tools/vision
(`vision-qfn`), `glm` = `saguaro-glm` (src/program, src/core, src/kernels, src/prefill), `ds4` =
`saguaro-ds4`, `mm3` = `saguaro-mm3`, `hy4` = `saguaro-hy4`, `ik2` = `saguaro-ik2`, `ling` = `saguaro-ling`,
`metal` = `maya-metal` (src/metal, cmake/metal_backend.cmake), `server` = serve/ (the Python server and web
app), `launcher` = saguaro.py / saguaro.sh, `tools` = the tools/ tree, `tests` = the C++ test suite,
`shared` = the top-level project's core/artifact/platform/spec layers, `pack` = src/strata_fmt (the pack
format library), `build` = CMake, `all` = everything.

## Summary

| # | family | hits | files | migration needed? | 1.4 handling (short) |
|---|--------|-----:|------:|-------------------|----------------------|
| 1 | `libstrata_kq*` (+ `libmaya-onemkl.so`) | 10 | 6 | no (internal ABI, ships with the binary) | rename with the shared core; both sides rename atomically |
| 2 | `strata::` / `maya::` namespaces | 11,415 | 1,186 | no | one shared namespace; mechanical, tool-driven |
| 3 | `include/strata` / `include/maya` | 2,772 | 977 | no | one shared include tree; `git mv` + rule-driven `#include` fix |
| 4 | `MAYA_*` / `STRATA_*` env aliases still read | 5 (test fixtures) | 1 | **none - there are no runtime readers left** | record the finding; keep the `--check` gates |
| 5 | log / usage / version prefixes | 912 | 150 | no (stdout/stderr text) | finish the sweep (two trees the tool never covered) + hand-fix usage lines |
| 6 | binary names (targets, projects, exe names) | 168 | 10 | no (build folder names only) | targets take the program's name; `maya-metal` is the one user-visible exception |
| 7 | pack-format / on-disk names | 342 | 130 | **yes - the only family with real migrations** | dual-read (old name read, new name written) per item below |
| 8 | build-time names: options, defines, projects (extra) | 2,436 | 260 | no (build folder caches) | 1.4's "nothing machine-specific at build time" restructures this family |

---

## 1. `libstrata_kq*` - the dlopen'd libraries

Two shared libraries the QFN engine opens at run time (never linked), plus one on the SYCL side. They are an
internal ABI between a program and its own sibling library - both always ship together, so no user file ever
carries the name. **No migration; rename atomically when the shared core lands.**

| file:line | what | engine | suggested 1.4 handling |
|-----------|------|--------|------------------------|
| engines/qfn/include/strata/prefill/mmq_kq_abi.hpp:11 | `#define STRATA_KQ_LIB_NAME "libstrata_kq.so"` - the dlopen name | qfn | rename define + string with the library |
| engines/qfn/include/strata/prefill/mmq_kq_abi.hpp:18 | `#define STRATA_KQ_TAB_LIB_NAME "libstrata_kq_tab.so"` | qfn | same |
| engines/qfn/CMakeLists.txt:2217 | `add_library(strata_kq SHARED ...)` - builds libstrata_kq.so | qfn (CUDA/HIP) | target takes the new library name |
| engines/qfn/CMakeLists.txt:2210 | comment: "libstrata_kq.so / strata_kq.dll; moe_mmq.cu opens it" | qfn | comment follows |
| engines/qfn/CMakeLists.txt:2244 | `add_library(strata_kq_tab SHARED ...)` - builds libstrata_kq_tab.so | qfn (CUDA) | same |
| CMakeLists.txt:2531 | top comment: "libstrata_kq.so + libstrata_kq_tab.so (one set, loaded ...)" | build | comment follows |
| CMakeLists.txt:2586, :2602 | the QFN sub-build's `--target strata strata_kq strata_kq_tab` lines | build | targets follow §6 |
| tools/build.py:24-25 | build output comment naming both libraries | tools | text follows |
| tools/qfn/build.sh:14 | same, in the shell build script | tools | text follows |
| tools/saguaro/rename_rules.py:49 | the rename table's comment: "libstrata_kq) stay" - the family was deliberately kept | tools | exception list updated when renamed |

The dlopen site is `engines/qfn/src/prefill/mmq_kq_loader.cpp:74,111` (opens the library next to the engine
when a model asks for a K-quant MMQ); the names reach no config, no CLI, no wire format.

**The sibling library on the SYCL side - `libmaya-onemkl.so`** (same category, Maya side):

| file:line | what | engine | suggested 1.4 handling |
|-----------|------|--------|------------------------|
| CMakeLists.txt:125 | `add_library(maya-onemkl SHARED src/platform/sycl_onemkl_shim.cpp)` | build (SYCL) | target + library take the shared-core name |
| CMakeLists.txt:132 | `MAYA_SYCL_ONEMKL_SHIM="libmaya-onemkl.so"` - the name compiled into the engine and dlopen'd | ik2 (SYCL) | define + string rename together |
| src/platform/sycl_onemkl_shim.cpp:2 | comment naming the library | shared | comment follows |
| include/maya/sycl_compat/cublas_v2.h:21 | `#elif defined(MAYA_SYCL_ONEMKL_SHIM)` | shared (SYCL) | macro name is build-side (§8) |
| saguaro.py:1996 | comment: "libmaya-onemkl.so, is built beside the engine and loaded" | launcher | comment follows |

## 2. `strata::` / `maya::` namespaces

The two C++ namespace families: `strata::` is engines/qfn's own (project `strata`), `maya::` is the top-level
project's (project `maya`, from upstream v1.1.75's strata->maya rename, kept as ours). 11,415 occurrences in
1,186 files - the largest family by far, and purely internal: no file on disk, no wire format, no user surface
carries a namespace name. **Mechanical rename to one shared namespace when the shared core lands; the existing
rule machinery (`rename_rules.py`'s `R_NS` / `R_NSD`) already does `strata::` -> `maya::` inside the top-level
tree, so the 1.4 pass is the same tool run one step further (`maya::` -> the new name) plus the qfn tree it
today skips.**

By area (full per-file counts: `scratch/inventory.py` regenerates `scratch/inventory.json`):

| area | hits | files |
|---|---:|---:|
| engines/qfn/src | 5,121 | 332 |
| engines/qfn/metal | 1,489 | 27 |
| engines/qfn/include | 1,039 | 231 |
| include (include/maya - the top-level header tree) | 614 | 120 |
| src/core | 500 | 29 |
| engines/qfn/tests | 481 | 74 |
| src/kernels | 472 | 89 |
| src/ds4 | 465 | 61 |
| tests (top-level) | 413 | 123 |
| src/program | 178 | 2 |
| src/ling | 160 | 14 |
| src/hy4 | 107 | 13 |
| src/mm3 | 79 | 17 |
| src/metal (maya-metal) | 79 | 15 |
| src/ik2 | 71 | 5 |
| src/prefill | 56 | 7 |
| src/strata_fmt | 25 | 2 |
| tools, src/spec, engines/qfn/bench, src/platform, serve, src/artifact, engines/qfn/tools, CMakeLists.txt | 66 | 25 |
| **total** | **11,415** | **1,186** |

Top 25 files:

| file | hits |
|---|---:|
| engines/qfn/src/program/generate.cpp | 2,015 |
| engines/qfn/metal/src/engine/stubs.cpp | 1,007 |
| engines/qfn/src/core/layer.cpp | 399 |
| engines/qfn/src/prefill/prefill.cpp | 284 |
| src/program/generate.cpp | 177 |
| engines/qfn/src/core/verify.cpp | 176 |
| src/core/glm_model.cu | 159 |
| src/ds4/ds4_main.cpp | 148 |

(plus the metal tree's `window.cpp`, `stream.cpp`, the ik2/hy4/mm3/ling mains, and every header that declares
a `maya::`/`strata::` symbol.)

Notes:
- The separation is clean: no engines/qfn file uses `maya::` and no top-level file uses `strata::` except
  `tests/prompt_chunks_test.cpp`, which deliberately includes QFN's `strata/program/prefill_plan.hpp`
  (pinned by `rename_rules.py`'s EXC_TEXT), and the rename tools' own tables/tests.
- `serve/qfn_engine.py` is skip-listed by the internal rename family (INTERNAL_SKIP_PATHS): its `strata`
  mentions are Python-side and genuine (the `strata_control` package, §7.9) - and the file's own header says
  "This file is the source: edit it directly" (no extraction step in this tree).
- Thread names inside the engines are already `saguaro-*` (e.g. engines/qfn/src/program/generate.cpp:2297
  `name_this_thread("saguaro-adjob")`); the stragglers are in §5.

## 3. `include/strata` and `include/maya` - the two header trees

| tree | what it is | carried by |
|------|-----------|-----------|
| `include/maya/` (top level) | the top-level project's public headers (core, kernels, platform, prefill, program, spec, artifact, plan, hip_compat, sycl_compat) | glm, ds4, mm3, hy4, ik2, ling, metal, shared |
| `engines/qfn/include/strata/` | the QFN engine's own headers (same layer split, plus ngram) | qfn, qfn-metal, qfn-vision |

2,772 occurrences in 977 files (`#include "maya/..."` / `"strata/..."` lines and `include/strata|maya` path
strings in CMake, scripts and comments). The path rename is already ruled: `rename_rules.py`'s `INTERNAL_PATHS`
names `include/strata -> include/maya` (done at the M1 intake) and `R_INC` / `R_HDR` / `R_DIR` / `R_PYP` rewrite
the path forms; engines/qfn's tree is excepted from the internal family (`INTERNAL_SKIP_PATHS`) precisely so a
path into it named from our tree says where the file really lives. **1.4 handling: one shared include tree
(e.g. `include/saguaro/`) fed by `git mv` of both trees plus a rule-driven `#include` fix - the same machinery,
one step further, with the qfn tree's exception dropped once there is one tree.**

By area:

| area | hits | files |
|---|---:|---:|
| engines/qfn/src | 1,211 | 315 |
| engines/qfn/metal | 297 | 26 |
| engines/qfn/include | 292 | 180 |
| src/kernels | 205 | 86 |
| include/maya (self-references) | 150 | 110 |
| engines/qfn/tests | 111 | 74 |
| tests (top-level) | 105 | 64 |
| src/core | 97 | 25 |
| tools | 51 | 17 |
| src/ds4 | 39 | 13 |
| src/ik2, src/hy4 | 50 | 16 |
| src/program | 24 | 2 |
| CMakeLists.txt | 22 | 1 |
| src/mm3, src/ling, src/prefill | 54 | 17 |
| engines/qfn/bench, serve, src/spec, engines/qfn/CMakeLists.txt, engines/qfn/cmake, src/platform, engines/qfn/tools, src/metal, src/artifact, src/strata_fmt, cmake, CONTRIBUTING.md, saguaro.py | 64 | 31 |
| **total** | **2,772** | **977** |

Top files: engines/qfn/src/program/generate.cpp (128), engines/qfn/metal/src/engine/stubs.cpp (111),
stubs_0145.cpp (111), engines/qfn/src/core/verify.cpp (57), engines/qfn/src/prefill/prefill.cpp (53),
engines/qfn/src/core/layer.cpp (47), engines/qfn/src/core/mtp.cpp (40), engines/qfn/src/core/expert_source.cpp (23).

Two path-string stragglers worth naming (they are correct as they stand, pinned by EXC_TEXT):
`serve/test_read_rate_true.py` quotes `engines/qfn/include/strata/` (the real header path) and
`tests/prompt_chunks_test.cpp` includes `strata/program/prefill_plan.hpp` (QFN's real header).

## 4. `MAYA_*` / `STRATA_*` environment aliases still read

**Finding: none. The tree has no run-time reader of a `MAYA_*` or `STRATA_*` environment variable left.**
Evidence:

- `include/maya/platform/saguaro_env.hpp:1-2` - the setting helper reads `SAGUARO_<name>` "and only that
  (no bare DS4_* / HY4_* fallback)".
- `tools/saguaro/rename_env.py` docstring: "the settings are SAGUARO_*, not the two old prefixes (same suffix,
  one name, **no aliases**)"; the old alias code (MAYA_X + STRATA_X of one suffix merging into one setting) is
  gone - `migrate_configs.py` carries its rule only for migrating *old config files*, and `configs/` today
  holds no old key (scan: 0 hits).
- `tools/saguaro/rename_env.py --check` passes: "no renameable setting name left".
- The scan's only getenv-shaped hits are the rename tool's own test fixtures (fake names, no real reader):

| file:line | what | engine |
|-----------|------|--------|
| tools/test_rename_upstream.py:56 | fixture `getenv("MAYA_SOMETHING_NEW")` | tools (test) |
| tools/test_rename_upstream.py:62 | fixture `getenv("STRATA_OLD_THING")` | tools (test) |
| tools/test_rename_upstream.py:218 | fixture `getenv("STRATA_PORTABLE")` | tools (test) |
| tools/test_rename_upstream.py:246 | fixture `getenv("MAYA_DS4_SLOT_KEEP")` | tools (test) |
| tools/test_rename_upstream.py:351 | fixture `getenv("MAYA_QFN_NEW_THING")` | tools (test) |

The remaining `MAYA_*` / `STRATA_*` occurrences in the tree are **build-time** names - CMake options, compile
definitions and cache variables (§8) - and the rename tools' own rule tables. `tools/maya_bench.py:1368`
(`k.startswith("MAYA_")`) writes `-DSTRATA_` flags beside `-D MAYA_` ones for a pre-v1.1.75 checkout's CMake
cache: build flags, not environment. **1.4 handling: nothing to migrate; keep `rename_env.py --check` and
`migrate_configs.py` as the gates that keep it that way.**

## 5. Log, usage and version prefixes

`rename_log_prefixes.py` swept its five default trees (`src/`, `tools/vision/`, `include/maya/sycl_compat/`,
`engines/qfn/src/`, `engines/qfn/tools/vision/`) - `--check` passes on them. What remains, 912 hits in 150
files, splits into five kinds:

### 5a. Engine log prefixes in trees the sweep never covered (53 + 17 prefixes)

`--check` over `engines/qfn/metal` and `engines/qfn/include` (run read-only for this inventory) reports
**70 renameable prefixes left** - the tool's `LOG_SRC_PATHS` does not include either tree:

| file:line | what | engine | suggested 1.4 handling |
|-----------|------|--------|------------------------|
| engines/qfn/include/strata/core/conversation_cache.hpp:458 | `"strata serve: ..."` | qfn | sweep: add the tree to LOG_SRC_PATHS |
| engines/qfn/include/strata/kernels/cpu/numa_pool.hpp:76 | `"strata cpu pool: ..."` | qfn | sweep |
| engines/qfn/include/strata/kernels/cpu/pool_plan.hpp:284 | comment quoting the `"strata generate: "` prefix | qfn | sweep (comment) |
| engines/qfn/include/strata/platform/aux_cpus.hpp:409,430 | `"strata aux cpus: ..."` | qfn | sweep |
| engines/qfn/include/strata/core/pin_budget.hpp, pinned_ring.hpp, dma_batch.hpp, artifact/gguf_reader.hpp, program/prefill_plan.hpp | 12 more prefixes | qfn | sweep |
| engines/qfn/metal/src/engine/missing.cpp:20,27,53,64 | `"strata metal: ..."` | qfn-metal | sweep |
| engines/qfn/metal/src/engine/stream.cpp (14 lines) | `"strata metal stream: ..."` | qfn-metal | sweep |
| engines/qfn/metal/src/engine/window.cpp (32 lines) | `"strata metal: ..."`, `"strata metal stream: ..."`, `"strata metal kprof: ..."`, `"strata metal profile: ..."` | qfn-metal | sweep |
| engines/qfn/metal/src/engine/prompt_chain.inc:102,426 | `"strata metal: prompt ..."` | qfn-metal | sweep |
| engines/qfn/metal/src/gpu/runtime.cpp:189 | `"strata metal runtime: ..."` | qfn-metal | sweep |
| engines/qfn/metal/CMakeLists.txt:54 | `message(STATUS "strata metal: ...")` | qfn-metal | build text follows |

These are the same shape the sweep already renamed elsewhere ("strata part:" -> "saguaro part:"), so the
1.4 handling is mechanical: extend `LOG_SRC_PATHS` (or pass the trees explicitly) and re-run. The server DOES
key on two prefix lines of the qfn engine - `serve/qfn_engine.py:743` matches `"saguaro serve: layer split:
layers "` (written at engines/qfn/src/program/generate.cpp:11157, already swept) and `:443` matches
`"saguaro mtp: "` (engines/qfn/src/core/mtp.cpp, already swept) - so the sweep must keep those two lines'
spelling; none of the 70 left above is one the server parses (the engine protocol's INFO/PP/RDONE/DONE lines
carry no prefix), so no reader breaks.

### 5b. Usage and version lines still naming the old program (hand-fix; the sweep deliberately skips them)

| file:line | what | engine | suggested 1.4 handling |
|-----------|------|--------|------------------------|
| src/ds4/ds4_main.cpp:208,218,220,221,225,227 | usage block: `"maya-ds4 --pack ..."` | ds4 | hand-rename to `saguaro-ds4` (the binary's name; this is what `--help` prints - the line win2-ci's load smoke runs) |
| src/ds4/ds4_main.cpp:5221 | `--version`: `"maya-ds4 %s (build %s)"` | ds4 | same |
| src/mm3/mm3_main.cpp:2482,2494 | usage: `"usage: maya-mm3 --pack DIR ..."` | mm3 | hand-rename to `saguaro-mm3` |
| src/ling/ling_main.cu:2701 | usage: `"maya-ling --gguf ..."` | ling | hand-rename to `saguaro-ling` |
| engines/qfn/src/program/generate.cpp:1039 | usage: `"strata generate --pack DIR ..."` | qfn | hand-rename to `saguaro-qfn` |
| engines/qfn/src/program/generate.cpp:3094 | `--version`: `"strata %s"` with STRATA_VERSION | qfn | hand-rename; the version string itself is §7/§8 (STRATA_VERSION) |
| CMakeLists.txt:1016 | help text: "maya-ds4 --version's build id" | build | comment/help follows |

(The other engines' usage lines are already renamed: `saguaro-glm` at src/program/generate.cpp:323,
`saguaro-hy4` at src/hy4/hy4_main.cpp:2354, `saguaro-ik2` at src/ik2/ik2_main.cu:11827. `rename_log_prefixes.py`
documents that invocation/usage lines are NOT its job - they are hand fixes, as the M1 intake did them.)

### 5c. Thread names and User-Agent strings

| file:line | what | engine | suggested 1.4 handling |
|-----------|------|--------|------------------------|
| serve/server.py:5260 | thread `name="strata-queue-watch"` | server | rename (internal only) |
| serve/lifeline.py:52,266 | threads `"strata-lifeline-anchor"`, `"strata-lifeline-reaper"` | server | rename |
| serve/qfn_engine.py:3506 | `User-Agent: "strata"` on the engine's own HTTP reads | server (qfn driver) | rename with the wire pass (§7.7) |
| serve/server.py:3199 | `User-Agent: "maya"` on update checks | server | rename with the wire pass |

### 5d. The metrics namespace `maya:*` - KEEP (wire name)

serve/server.py:6190-6207 and following export Prometheus gauges/counters named `maya:requests_total`,
`maya:decode_peak_tokens_seconds`, `maya:engine_alive`, ... `rename_log_prefixes.py` deliberately does not
touch metric namespaces ("no space after the colon"). These are on-the-wire names anything scraping the
server's /metrics reads. **1.4 handling: a wire migration like §7.7 - new names with an alias window, or keep
forever; decide with the dashboards (docs/MONITOR.md).**

### 5e. Test and tool strings that simulate or quote engine output (follow their engine)

The rest of the 912: tools/test_config_names.py, test_setup_ds4.py, test_setup_hy4.py, test_setup_ling.py,
test_maya_quants.py, serve/test_savings.py, test_models.py, test_server.py, ... (586 hits in tools/, 133 in
serve/) - fixtures quoting config file names (`maya-x.json`), quant keys (`"maya-s": "Maya-S"` - §"stays"
below), old exe names in fake build folders, and engine-log simulations. They follow whatever §5a/§5b and the
§7 migrations decide; none is a user surface by itself. saguaro.py's 64 hits are the same kind (the
OLD_NAMES/PROG_NAMES maps of §6, quant keys, comments).

## 6. Binary names - CMake targets, projects, and the names on disk

The programs' OUTPUT_NAMEs are already `saguaro-*`; what keeps the old names are the **CMake target and project
names** (build-folder internal, but they are what a build command, a CI line and a comment spells), the one
target whose name IS its binary (`maya-metal`), and the launcher's old-name resolution maps.

### 6a. Targets and projects (top-level project `maya`, CMakeLists.txt:11 `project(maya VERSION 0.1.27)`)

| target / project | OUTPUT_NAME (the binary) | file:line | engine |
|------------------|--------------------------|-----------|--------|
| `maya` | saguaro-glm | CMakeLists.txt:992-993 | glm |
| `maya-ds4` | saguaro-ds4 | CMakeLists.txt:1009-1012 | ds4 |
| `maya-mm3` | saguaro-mm3 | CMakeLists.txt:1201-1203 | mm3 |
| `maya-hy4` | saguaro-hy4 | CMakeLists.txt:1221-1223 | hy4 |
| `maya-ik2` (SYCL lane) | - (saguaro-ik2 is the CUDA target, CMakeLists.txt:1485) | CMakeLists.txt:190 | ik2 |
| `saguaro-ik2`, `saguaro-ling` | same | CMakeLists.txt:1485, :1643 | ik2, ling |
| `maya-metal` | **maya-metal** (target name IS the binary) | cmake/metal_backend.cmake:116 | metal |
| `maya-onemkl` | libmaya-onemkl.so (§1) | CMakeLists.txt:125 | ik2 (SYCL) |
| `maya_vision` / `maya-vision` | vision-glm | tools/vision/CMakeLists.txt:8,89,99 | vision |
| `maya_core`, `maya_engine`, `maya_prefill`, `maya_kernels`, `maya_kernels_cpu`, `maya_mmq`, `maya_plan`, `maya_spec`, `maya_artifact`, `maya_warnings`, `maya_hip_runtime`, `maya_sycl_runtime`, `maya_metal` | libraries | CMakeLists.txt (65 target-name hits) + cmake/*.cmake | shared |
| `strata-device` (top level!) | strata-device | CMakeLists.txt:699 | shared (a test tool) |
| `strata_fmt`, `strata_fmt_test`, `strata_fmt_gpu_test` | libraries/tests | CMakeLists.txt (§7.1) | pack |

### 6b. Targets and projects (qfn project `strata`, engines/qfn/CMakeLists.txt:15 `project(strata VERSION 0.1.49.2)`)

| target / project | OUTPUT_NAME | file:line | engine |
|------------------|-------------|-----------|--------|
| `strata` | saguaro-qfn | engines/qfn/CMakeLists.txt:962 | qfn |
| `strata_kq`, `strata_kq_tab` | libstrata_kq(.so/_tab.so) (§1) | engines/qfn/CMakeLists.txt:2217+ | qfn |
| `strata_core`, `strata_kernels`, `strata_kernels_cpu`, `strata_prefill`, `strata_spec`, `strata_plan`, `strata_artifact`, `strata_warnings`, `strata_engine`, `strata_mmq`, `strata_mmq_w4a4` | libraries | engines/qfn/CMakeLists.txt (60 hits) | qfn |
| `strata-gguf`, `strata-dequant`, `strata-plan`, `strata-device`, `strata-load`, `strata-concurrent`, `strata-overlap` | tools/tests | engines/qfn/CMakeLists.txt:360-544 | qfn |
| `strata_metal` (project), `strata_gpu_metal`, `strata_core_metal`, `strata_metal_host`, `strata_metal_kernels`, `strata` (metal's own engine target) | engines/qfn/metal/CMakeLists.txt:16,58,65,114,121,131 (OUTPUT_NAME saguaro-qfn at :133) | qfn-metal |
| `strata_vision` (project), `strata-vision`, `strata-vision-gguf-test`, `strata-vision-arch-test` | engines/qfn/tools/vision/CMakeLists.txt:17,128,172,178 | qfn-vision |

**1.4 handling: targets take the program's name (`saguaro-glm`, `saguaro-qfn`, ...) or the shared layer's name;
the OUTPUT_NAME mappings and the "the target keeps its old one" comments disappear with them. Mechanical, but
it touches every build line, CI workflow (.github/workflows/*.yml spell `-DMAYA_*` options and `--target`
names), saguaro.py's build commands and the docs' build sections - one sweep, no run-time effect.**

### 6c. The names the launcher and the tools still spell

| file:line | what | engine | suggested 1.4 handling |
|-----------|------|--------|------------------------|
| saguaro.py:1357 | `OLD_NAMES = {"strata": "maya", "strata-ds4": "maya-ds4", "strata-vision": "maya-vision"}` | launcher | keep while old build folders are found; retire when no install can hold a pre-C122 build |
| saguaro.py:1358-1360 | `PROG_NAMES = {"strata": "saguaro-glm", ..., "maya": "saguaro-glm", "maya-ds4": "saguaro-ds4", ...}` | launcher | same |
| saguaro.py:1366-1368 | old exe names scanned for in build folders | launcher | same |
| saguaro.py:1411 | `EXE = BUILD / ("maya-metal" if backend == "metal" else ...)` | launcher | follows §6a's maya-metal rename |
| saguaro.py:822 | `HY4_TARGET = "maya-hy4"` (comment: the CMake target keeps its old name) | launcher | follows §6a |
| saguaro.py:3488 | "build-maya-hip.bat" mention (a build script's name) | launcher | text follows |
| tools/maya_bench.py:345 | `ENGINE_NAME` regex accepts `maya-metal` | tools | follows the rename |
| tools/hip/build_maya_windows.bat | file name (a Windows build script) | tools | rename file + its references |
| tools/vision/maya_vision.cpp | file name (its own header comment already says "tools/vision/strata_vision.cpp" - stale) | vision | rename file |
| engines/qfn/cmake/strata_ggml_tq_overlay.cmake, engines/qfn/cmake/strata-utf8.manifest, engines/qfn/tools/vision/strata-utf8.manifest | file names | qfn | rename files |
| cmake/maya_old_names.cmake | file name (the STRATA_X -> MAYA_X option alias shim, §8) | build | retires with §8 |

## 7. Pack-format and on-disk names - the migrations

The only family where a name outlives the binary that wrote it: files, keys and wire fields on disk or on the
wire that a 1.4 rename would orphan. Each item below says what reads/writes it and what the migration is.
**House pattern (from the C122 config rename and the .maya-switch notes): read the old name, write the new
one, for one release window - `tools/config_names.py:83-88` (`note_paths`) is the working example.**

### 7.1 The `.strata` pack format (the big one)

The Inkling-2 / Hy4-SQ model packs: files named `*.strata`, magic `STRATA\x00\x01`, read by src/strata_fmt
(C++), tools/strata/strata_pack.py (numpy reference) and the engines.

| file:line | what | engine | suggested 1.4 handling |
|-----------|------|--------|------------------------|
| src/strata_fmt/strata_pack.cpp:29 | `kMagic[8] = {'S','T','R','A','T','A',0x00,0x01}` - the on-disk magic | pack, ik2, hy4 | **keep reading it**; a new magic only if the format itself changes (it should not) |
| src/strata_fmt/strata_pack.hpp:1,50 | "Strata .strata v1.x pack reader", `sniff()` | pack | doc/comment follows the format's name |
| src/strata_fmt/strata_pack.cpp:107,135 | error texts "not a .strata pack", ".strata packs without zstd" | pack | user-visible text; rename only with a format bump |
| src/strata_fmt/ (strata_inkling.hpp/.cpp, strata_pack.hpp/.cpp, sf_codecs.h, sf_json.h) | the library's file names | pack, ik2 | `git mv` with the shared core; the format's name in comments/docs follows |
| tools/strata/strata_pack.py, tools/strata/inkling_map.py | the Python reader (header: "Format and decode arithmetic ported from Strata (MIT ...)") | tools | file/package rename; credits stay (NOTICE.md) |
| tools/strata_pack.py | the older pack builder ("Strata P1.S6/S7", `strata-pack build/verify/info`; its C++ counterpart never landed - engines/qfn/CMakeLists.txt:3-4) | tools | rename or fold into the new tools tree |
| tests/strata_fmt_test.cpp, tests/strata_fmt_gpu_test.cu, tests/strata_ref.h | the format's tests | tests | follow the library |
| src/ik2/ik2_main.cu:173 | "a Strata pack (--model X.strata), seen as the GGUF" | ik2 | comment follows |
| CMakeLists.txt:1421 | "src/strata_fmt: Strata's .strata packs (reader + codecs ...)" | build | comment follows |
| tools/test_setup_ik2.py:1020-1052 | fixtures: `Inkling-2-Mini-SQ-15.strata`, magic `STRATA\x00\x01` | tools (test) | follows the format |

**Migration verdict: the `.strata` extension and the `STRATA` magic are a published on-disk format with packs
in the wild (Inkling 2 Mini ships as one). 1.4 keeps reading them unchanged; renaming the format is a separate
decision with a real migration cost and buys nothing.** What 1.4 can rename is the *code* that reads it
(§2/§3) and the tool/file names above.

### 7.2 GGUF keys and architecture values (packed models on disk)

| file:line | what | engine | suggested 1.4 handling |
|-----------|------|--------|------------------------|
| engines/qfn/src/kernels/ngram.cpp:276,294-298 | reads `strata.ple.format`, `strata.ple.scale` from packed GGUFs | qfn | **dual-read**: new key first, old key accepted (packed PLE tables exist) |
| engines/qfn/src/ngram/ple_reader_test.cpp:133-134,446 | fixtures writing those keys | qfn (test) | follows |
| engines/qfn/src/core/native_head.cpp:131-133 | `general.architecture == "strata-embd"` (the --embd-gguf one-tensor file) | qfn | **dual-read** the arch value |
| engines/qfn/src/program/generate.cpp:4091-4095 | `general.architecture == "strata-ple"` (PLE-only table) | qfn | **dual-read** |
| engines/qfn/src/ngram/ple_reader_test.cpp:128 | fixture writing arch "strata-ple" | qfn (test) | follows |
| tools/mtp_pack.py:145-149 | writes `strata.mtp.source`, `strata.mtp.source_sha256`, `strata.mtp.expert_format`, `strata.mtp.expert_quantizer` | tools | provenance keys with NO reader in the tree (scan): renaming the writer is free; old packs keep the old keys harmlessly |
| tools/gguf_writer.py:192 | `general.name = "strata tiny"` (the tiny test model) | tools | cosmetic; rename with the writers |
| engines/qfn/src/kernels/cpu/iq_avx2.cpp:100 | comment quoting "strata.exe exited 0xC000001D" (an old binary's name in a bug note) | qfn | history; stays |

The readers of these keys are all inside the engines; the keys live in model packs users already have. The
house dual-read pattern applies; the writers (tools/) move to the new keys in the same release.

### 7.3 Session and slot identity strings (saved conversations and slot files)

| file:line | what | engine | suggested 1.4 handling |
|-----------|------|--------|------------------------|
| src/program/generate.cpp:1463,1466 | `"maya-session-2 engine=" << MAYA_VERSION`, `"maya-session-3 fmt=..."` - the slot file's identity line | glm | **dual-read**: old ids match saved slots, new id written |
| src/ds4/ds4_model.cu:12566,12568 | `"maya-ds4-session-2/-3"` | ds4 | same |
| src/hy4/hy4_model.cu:12143 | `"maya-hy4-session-1 engine="` | hy4 | same |
| engines/qfn/src/program/generate.cpp:11637 + engines/qfn/src/core/conversation_file.cpp:960 | the qfn engine's session identity is structured (SessionFileIdentity: inputs + model fingerprints + `engine` = STRATA_VERSION), not a "-session-N" string | qfn | the engine-version key is §8's STRATA_VERSION value; no id string to migrate |
| engines/qfn/src/core/conversation_file_test.cpp:159, src/core/session_dir_test.cpp:147,326,361,410 | `"strata-session-test-"`, `"strata-sessiondir-*"` test dir prefixes | qfn (test) | follow |
| engines/qfn/tests/core/native_dense_ple_key_test.cpp:41 | `"strata-ple-key-test-"` (a test's session-dir prefix) | qfn (test) | follows |
| STRATA_VERSION via SessionConfig (engines/qfn/src/core/conversation_file.cpp:960 `b.str("engine", c.engine_version)`; engines/qfn/include/strata/core/conversation_file.hpp:74 "a file is bound to one engine version"; engines/qfn/src/program/generate.cpp:11674) | the engine version string inside every saved QFN conversation | qfn | the version VALUE changes with the project version anyway; 1.4 only decides whether the *define* is renamed (§8) - a saved file's engine key must keep matching |

These ids are written into slot/session files under the session directory and matched on resume; a rename
without dual-read orphans running conversations' saved state.

### 7.4 Cache and version strings

| file:line | what | engine | suggested 1.4 handling |
|-----------|------|--------|------------------------|
| engines/qfn/src/core/expert_source.cpp:5899 | `hash_text(h, "strata-shared-expert-arena-pack-v1")` - seeds the shared-expert-arena cache key | qfn | changing the string invalidates every cache; keep the string or migrate the cache with it |
| engines/qfn/src/prefill/gemm_autotune.hpp:79 | `kMagic = "STRATA_GEMM_AUTOTUNE_V1"` - the autotune table's magic | qfn | **dual-read** the old magic in the reader |
| engines/qfn/tests/prefill/gemm_autotune_test.cpp:110 | fixture writing it | qfn (test) | follows |
| src/prefill/hipblaslt_tuning.hpp:47 | `magic != "MAYA_HIPBLASLT_TUNING_V1"` | glm (HIP) | **dual-read** (the tuning tables on disk carry it) |
| engines/qfn/src/prefill/hipblaslt_tuning.hpp:47 | `magic != "STRATA_HIPBLASLT_TUNING_V1"` | qfn (HIP) | same |
| engines/qfn/src/prefill/rocblas_tuning.hpp:52 | `magic != "STRATA_ROCBLAS_TUNING_V1"` | qfn (HIP) | same |
| engines/qfn/strata_control/hipblaslt_tuning.py:39 | `HEADER = "STRATA_HIPBLASLT_TUNING_V1"` (the tuner writes it) | qfn | writer follows the reader |
| tools/hip/tune_hipblaslt.cpp:426 | writes `MAYA_HIPBLASLT_TUNING_V1` | tools (HIP) | writer follows |
| tools/test_maya_hip.py (9 hits) | fixtures writing the tuning magics | tools (test) | follows |
| engines/qfn/tests/prefill/tuning_header_arch_family_test.cpp:47 | fixture | qfn (test) | follows |

### 7.5 Home, config and build dot-names

| file:line | what | engine | suggested 1.4 handling |
|-----------|------|--------|------------------------|
| src/ik2/ik2_main.cu:7001 | `~/.maya/ik2-offload-calib.txt` - a calibration file in the home dot-dir | ik2 | **dual-read**: check the new dir, fall back to `~/.maya/`; write the new one |
| tools/maya_nightly.py:22 | STALE docstring: "the bench ... takes gpu<N> / radeon in ~/.maya/locks" - the bench actually locks in `~/.saguaro/locks` (tools/maya_bench.py:45) | tools | docstring fix (no migration) |
| tools/config_names.py:83-88 | `note_paths`: reads `.maya-switch.json` / `.maya-delete.json` beside the new `.saguaro-*` names (written once, by pre-1.2.2 servers) | launcher, server | the working dual-read example; retire when no old server can run |
| serve/models.py:48-52 | `SWITCH_FILE = ".saguaro-switch.json"`, `DELETE_FILE = ".saguaro-delete.json"` | server | already renamed; the old names are read-only fallbacks |
| serve/server.py:5070 | comment: ".maya-delete.json note of before the C122 rename" | server | history; stays |
| tools/maya_import.py:20 | `VERIFIED = ".maya-verified.json"` - the import record | tools | **dual-read** like the switch notes |
| CMakeLists.txt:2330-2357 | `strata-ggml-cuda` build subfolder and its `.strata-stamp` file | build | build-folder internal; renames with §6, no migration (a stale folder re-stamps) |

### 7.6 Crash-dump file names

| file:line | what | engine | suggested 1.4 handling |
|-----------|------|--------|------------------------|
| src/program/generate.cpp:588 | `"maya-stall-%lu.dmp"` (Windows stall dumps) | glm | rename freely (diagnostic artifacts) |
| engines/qfn/src/program/generate.cpp:2108 | `"strata-stall-%lu.dmp"` | qfn | rename freely |

### 7.7 The server's wire and API surface (server <-> web app / API clients)

| file:line | what | engine | suggested 1.4 handling |
|-----------|------|--------|------------------------|
| serve/server.py:9704,9746 | routes `GET /v1/strata/stream`, `POST /v1/strata/cancel` | server | **dual-route**: serve the new path and the old one for a window (the web app and any bookmarked client use them) |
| serve/server.py:6553,8217,8226,8268,8441-8442,10242,10247 | request keys `strata_mcp`, `strata_resume`; chunk fields `strata_conv`, `strata_mcp` | server | **dual-read** keys; web app + server release together |
| serve/qfn_engine.py:1717,1733-1747 | sampling keys `strata_tune`, `strata_checkpoint`, `strata_img_keys`, `strata_prefix` | server (qfn driver) | same; these ride in config files too (`strata_tune` in a config's sampling block) |
| serve/qfn_engine.py:2062-2348 | internal attributes `_strata_queue_deadline`, `_strata_queue_started`, `_strata_request_id` | server | internal; free rename |
| serve/qfn_engine.py:3506 | `User-Agent: "strata"` | server | free rename |
| serve/server.py:3199 | `User-Agent: "maya"` | server | free rename |
| serve/server.py:4236 | `{"engine": ... or "maya"}` - the /health engine value default | server | wire value; check clients (docs/RESPONSES.md, the web app) before renaming |
| serve/server.py:6190+ | metrics `maya:*` (§5d) | server | keep or migrate with the dashboards |
| serve/web/chats.js:320,441,446,493-494,528,642 | the web app sends `strata_mcp`, `strata_resume`, reads `strata_conv`, calls `v1/strata/stream` / `v1/strata/cancel` | server (web) | follows the server's dual window |
| serve/web/chats.js:364,400,445,525; chat-view.js:31; server.js | comments naming the same keys | server (web) | follow |
| serve/lifeline.py:29 | `from strata_control import procs` (§7.9) | server | module rename |

### 7.8 The browser's storage keys (server <-> the user's browser)

| file:line | what | engine | suggested 1.4 handling |
|-----------|------|--------|------------------------|
| serve/web/lib.js:45-54 | localStorage `maya.<key>` written, `strata.<key>` still read (pre-rename releases) | server (web) | **the working dual-read example**; retire the `strata.*` read when no old page can be open |
| serve/web/chats.js:64,91,129,708 | `maya.chats-fallback`, `maya.chat` written; `strata.chat` removed on reset | server (web) | rename with lib.js |
| serve/web/lib.js:63 | `indexedDB.open("maya", 1)` | server (web) | **the DB name is the storage itself** - rename means a migration or a fresh DB; decide deliberately |
| serve/web/app.js:118 | `window.maya = {S, chatView}` (a console handle) | server (web) | free rename |
| serve/web/models.js:39-40 | sessionStorage `maya.deleted` | server (web) | free rename |
| serve/web/chats.js:697 | download name `maya-chat-<ts>.md` | server (web) | free rename (a file the user saves) |
| serve/web/md.js:237 | download name `maya-code.<ext>` | server (web) | free rename |
| serve/web/chats.js:708 | reset loop removes `maya.*` and `strata.*` keys, keeps `maya.theme` / `maya.scheme` | server (web) | follows |

### 7.9 Python module and package names (imported by name at run time)

| file:line | what | engine | suggested 1.4 handling |
|-----------|------|--------|------------------------|
| tools/strata_tokenizer.py + engines/qfn/tools/strata_tokenizer.py | `import strata_tokenizer` - 64 files reference it (serve/server.py:153,3533, saguaro.py, tools/, bench/hy4/) | all Python | rename the module + every import in one sweep (pure Python, no disk state); the two copies should converge |
| engines/qfn/strata_control/ (25 modules) | `from strata_control import ...` - serve/qfn_engine.py:32-37, serve/lifeline.py:29, tools/ | server (qfn driver), tools | rename the package + imports; serve/qfn_engine.py is the source (edit directly - no extraction step in this tree) |
| tools/maya_quants.py | `import maya_quants` - 28 files (serve/models.py:45, serve/server.py:203, serve/model_pull.py:18, saguaro.py, tools/) | all Python | rename + imports in one sweep |
| tools/maya_bench.py, maya_changed.py, maya_golden.py, maya_import.py, maya_nightly.py, maya_quant/ | file names (the bench, the change checker, the golden runner, the importer, the nightly runner, the quant pipeline) | tools | rename files + their cross-references (docs, CI, cron) |
| tools/maya_quant/recipes/maya-{l,m,s24,s-v1,s-v2}.json | recipe file names | tools | the Maya-S quant family's recipes - see "stays" below; decide with the quant names |
| tools/test_maya_*.py (14 files) | test file names | tools (test) | follow their module |

## 8. Build-time names (extra family - 1.4's "nothing machine-specific at build time")

Not in the plan's list, but legacy names the 1.4 rework restructures anyway: the build's own option and macro
names. 2,436 hits in 260 files.

- **Projects**: `project(maya VERSION 0.1.27)` (CMakeLists.txt:11), `project(strata VERSION 0.1.49.2)`
  (engines/qfn/CMakeLists.txt:15), `project(strata_metal)` (engines/qfn/metal/CMakeLists.txt:16),
  `project(strata_vision)` (engines/qfn/tools/vision/CMakeLists.txt:17), `project(maya_vision)`
  (tools/vision/CMakeLists.txt:8).
- **Top-level options are `MAYA_*`**: MAYA_PORTABLE, MAYA_ENABLE_CUDA, MAYA_ENABLE_HIP, MAYA_PREFILL_MMQ,
  MAYA_ENABLE_SYCL, MAYA_BUILD_TESTS, MAYA_WERROR, MAYA_ENABLE_METAL, MAYA_NATIVE_EXPERTS, MAYA_GGML_DIR,
  MAYA_SYCL_ONEMKL, MAYA_SERVE_PYTHON3, MAYA_PYTHON3, ... (CMakeLists.txt: 239 hits; .github/workflows/*.yml
  spell them on every CI line).
- **qfn's options are already `SAGUARO_*`** (the S11 rename, 1.2.5) with NO aliases - old `-DSTRATA_X` fails
  loudly (engines/qfn/cmake/saguaro_old_names.cmake:1-9). The top level keeps a STRATA_X -> MAYA_X alias shim
  instead: `cmake/maya_old_names.cmake` (included first; drops each old cache entry once read, one deprecation
  line).
- **Compile definitions kept with the old spelling on purpose** (engines/qfn/cmake/saguaro_old_names.cmake:9
  `_saguaro_kept`): `STRATA_VERSION` (the engine's version string - printed, and keyed into saved
  conversations, §7.3), `STRATA_XOR_BPERMUTE`, `STRATA_IQ_PARITY_DISPATCH_ONLY`, `STRATA_W_NO_T16`,
  `STRATA_W_LB`, `STRATA_W_NO_OCC` - internal tuning macros passed as raw -D flags. Counts: STRATA_VERSION 11
  hits / 5 files; the five tuning macros 15 hits / 2 files each at most.
- **Maya-side build macros**: `MAYA_VERSION`, `MAYA_RELEASE`, `MAYA_BUILD_ID` (CMakeLists.txt:15 +
  cmake/build_id.cmake), `MAYA_USE_HIP`, `MAYA_USE_SYCL`, `MAYA_SYCL_ONEMKL*`, `MAYA_DS4_*` (IQ_ONLY,
  MXFP4_WMMA_FP8, NO_LIGHT, NO_TC, ...), `MAYA_LING_SWIGLU`, `MAYA_HAS_WMMA`, `MAYA_BUILD_ID`, `MAYA_RELEASE`
  - the ones tools/test_ds4_w4a8_switch.py and tools/check_pre75.py pin as staying MAYA_* (their allow lists).
- **By area**: engines/qfn/src 684/49, src/kernels 280/19, CMakeLists.txt 239/1, tools 204/41, src/ik2 168/9,
  src/ds4 166/19, include/maya 152/19, src/hy4 108/10, src/core 91/14, engines/qfn/include 68/17, cmake 67/5,
  src/mm3 65/8, tests 53/19, src/prefill 34/5, src/ling 15/6, engines/qfn/metal 13/5, the rest 30/12.

**1.4 handling: this family IS the "nothing machine-specific at build time" item - backend selection moves out
of build-time option names (or the options take the one shared family), the two old-names alias shims retire,
and the kept-STRATA_ tuning macros either take the shared spelling or are documented as frozen. The version
defines (MAYA_VERSION / STRATA_VERSION) are the load-bearing ones: their values are printed and keyed into
saved state (§7.3), so the rename is free but the value format is not.**

---

## File and directory names carrying a legacy name

(Complete `find` list at this base, minus docs/ and bench/results/ prose. "stays" = kept by design, see below.)

| path | what | verdict for 1.4 |
|------|------|-----------------|
| cmake/maya_old_names.cmake | the STRATA_X -> MAYA_X option alias shim | retires with §8 |
| include/maya/ | the top-level header tree | `git mv` to the shared tree (§3) |
| src/strata_fmt/ (+ strata_pack.*, strata_inkling.*) | the pack-format library | rename with the shared core; the FORMAT keeps its name (§7.1) |
| engines/qfn/include/strata/ | the qfn header tree | `git mv` (§3) |
| engines/qfn/include/strata/platform/hip_compat/strata_hip.h | a header file name | follows the tree |
| engines/qfn/strata_control/ | the Python control package | rename (§7.9) |
| engines/qfn/tools/strata_tokenizer.py, tools/strata_tokenizer.py | the tokenizer modules | rename, converge (§7.9) |
| engines/qfn/tools/vision/strata_vision.cpp, strata-utf8.manifest | vision sources | rename (§6b) |
| engines/qfn/cmake/strata_ggml_tq_overlay.cmake, strata-utf8.manifest | build helpers | rename (§6c) |
| engines/qfn/metal/include/strata/ | the metal tree's include dir | follows §3 |
| tests/strata_fmt_test.cpp, strata_fmt_gpu_test.cu, strata_ref.h | the format's tests | follow §7.1 |
| tools/strata/, tools/strata_pack.py | the pack tools | rename (§7.1) |
| tools/maya_quants.py, maya_bench.py, maya_changed.py, maya_golden.py, maya_import.py, maya_nightly.py | the tools | rename (§7.9) |
| tools/maya_quant/ (+ recipes/maya-*.json) | the quant pipeline | the recipes carry the Maya-S quant family - decide with it |
| tools/test_maya_*.py (14 files) | the tests | follow their modules |
| tools/vision/maya_vision.cpp | the vision encoder source | rename (§6c) |
| tools/hip/build_maya_windows.bat | the Windows build script | rename (§6c) |
| tools/saguaro/rename_internal_maya.py | the rename tool | stays (it must spell the old names; its folder is skip-listed) |
| configs/Hy4-Flash-Maya-S-IQ2_S.json | a config file name | stays (the Maya-S quant name, below) |
| data/hy4-expert-hot-Hy4-Flash-Maya-{S,M,L,XS}.bin, data/hy4-hot-seed/... | expert-hot data files | stays (the quant name, below) |

## What stays, by design (not residue)

- **The Maya quant names** - Maya-S / Maya-M / Maya-L / Maya-XS / Maya-S24 and their keys (`"maya-s"` etc. in
  configs, saguaro.py:629-634, tools/maya_quants.py, the recipes, the data files, docs): a product name users
  see, kept by `rename_rules.py`'s BRAND_RULES ("the Maya quant names ... stay"). 1.4 leaves them unless the
  product itself is renamed.
- **The history files** - CHANGELOG.md, NOTICE.md, docs/DIVERGENCE.md, docs/UPSTREAM.md, docs/triage/: they
  name both sides on purpose (the skip list).
- **The rename layer itself** - tools/saguaro/ (rule tables, the four tools, migrate_configs.py) and
  tools/test_rename_upstream.py: they must spell the old names to find them; skip-listed.
- **The `.strata` pack format's name and magic** (§7.1) and the **`maya:*` metrics namespace** (§5d) unless a
  migration is decided; the **STRATA_VERSION value** (§7.3/§8) keyed into saved conversations.
- **Upstream credits** - "Strata (MIT, Copyright (c) 2026 Strata contributors)" in tools/strata/
  strata_pack.py's header and NOTICE.md: history and licence, never renamed.

## Open questions for the 1.4 design

1. **The shared namespace and include tree's name** - this inventory assumes one (`saguaro::`,
   `include/saguaro/`); the rework decides, and §2/§3's counts are the work order either way.
2. **`maya-metal`**: the one target whose name IS the binary users run on macOS. Renaming it is a user-visible
   change (the exe in build-metal/); keep-or-rename is a product call, not a mechanical one.
3. **The wire window**: §7.7-7.8's dual-read/dual-route needs a release-window rule (how long the server keeps
   answering `/v1/strata/*` and reading `strata_*` keys). The C122 precedent (one release, notes read once) is
   the model.
4. **The `indexedDB.open("maya", 1)` database** (§7.8): a rename orphans every stored chat in existing
   browsers unless a migration runs; decide migrate-vs-fresh.
5. **The tuning magics** (§7.4): three engines' autotune tables carry `STRATA_/MAYA_*_V1` magics; dual-read
   is cheap, but if 1.4 also changes the table format, one migration replaces three.
6. **`strata_tune` in config files** (§7.7): the key rides in users' config JSON sampling blocks, so its
   dual-read belongs to `migrate_configs.py`'s family, not only the server's.
7. **The two `strata_tokenizer` copies and the `strata_control` package's qfn/top split** (§7.9): converging
   them is part of "one shared core/platform layer" - the rename is the easy half.