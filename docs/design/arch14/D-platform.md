# D-platform — one platform layer for every engine (1.4 phase 1, item 1.3)

Base: `saguaro/dev` @ `ec20e9978`. DESIGN ONLY: no code changed, nothing built, nothing run (the task's
terms). Sources: the `arch14-platform-dup` inventory (`saguaro/q1-arch14-platform-dup`; its file:line cites
re-verified against this commit), `gpuless-ci` (`saguaro/q1-arch14-gpuless-ci`), `legacy-names`
(`saguaro/q1-arch14-legacy-names`) and `PLAN-DRAFT.md` (`saguaro/q1-arch14-plan-draft`) item 1.3. The
direction is Ken's (12-06): **binaries + one shared core/platform layer + nothing machine-specific at build
time.**

This is the design for 1.3, the shared platform layer: ONE `platform/` library every engine builds on,
replacing `maya::platform` (`include/saguaro/platform` + `src/platform`), its QFN twin (`strata::platform`,
`engines/qfn/include/saguaro_qfn/platform` + `engines/qfn/src/platform`), `src/ds4/ds4_os.hpp`,
`src/mm3/mm3_os.hpp`, `src/ling/ling_sys.hpp` and the hy4/ik2 VMM helpers. Implementation waits for the 1.4
plan's approval. The one input this design assumes from 1.1 is the namespace (OQ-6 below): it writes
`saguaro::platform` as the working name; every sub-library split here is independent of which name 1.1 picks.

## 1. The rules the layer is built under

1. **One library, compiled once for all binaries.** The eight platform layers of the inventory
   (`arch14-platform-dup` §"The engines and their layers") become one; every engine binary links the same
   sources.
2. **Header-only where engines cannot link each other** — the `aux_cpus.hpp` rule (its header comment:
   "Header-only on purpose: the callers sit in four libraries that do not link each other"). Parts that need
   a `.cpp` (memory, direct_file, numa, vmm) compile into one `saguaro_platform` library every binary links;
   the rest stay headers.
3. **Nothing machine-specific at build time.** The OS is the one compile-time choice (one backend per
   sub-library); every machine capability below it — VMM support, page size, THP, NUMA nodes, CPU topology,
   DXGI readings — is detected at run time. The five `*_HIP_VMM` CMake probes and `gfx12_platform_defaults`
   are the shapes this removes (section 5).
4. **Where copies diverged, the superset wins.** The inventory's drift item 1: strata's platform copy is a
   fork that grew (`lock_resident_ranges`, the DXGI shared-budget, `total_physical_memory`, read-ahead,
   `proc_io_sample`, the file-cache rules, mlock-failure notes, DirectFile worker pinning, macOS F_NOCACHE)
   while maya's copy stopped at the original pair — "every fix landed twice or zero times". The layer starts
   from strata's superset and folds the main tree's unique pieces (ds4's refusal registry and hugetlb pool,
   ling's calibration and THP-off arena, mm3's cgroup walk and populate) in as policies.
5. **Policies, not forks.** Engine-specific behaviour becomes a policy parameter of one mechanism, never a
   second copy: DS4's per-fd refusal registry and ling's chunk calibration are policies of `direct_file`;
   the seven VMM Range/Pool classes are growth policies over one wrapper; the three THP behaviours are one
   knob.
6. **Every sub-library lands with its CPU-only tests out of the GPU gate** (1.2's baseline lands first;
   section 7).

## 2. Where the layer lives, and how every binary gets it

- **Sources:** `include/saguaro/platform/*.hpp` + `src/platform/*.cpp` at the repo root (the root project's
  existing homes for the maya copies), built as one `saguaro_platform` static library plus the header-only
  parts. If 3.3's rename sweep lands first, the layer lands in the renamed tree directly (PLAN-DRAFT's
  ordering note); the file names change, the design does not.
- **The root project** links `saguaro_platform` into `maya_core`/`maya_kernels` (today those compile
  `src/platform/memory.cpp` and `src/platform/direct_file.cpp` themselves — `CMakeLists.txt:691`, `:742`)
  and into every engine executable (`maya-ds4` `:1009`, `maya-mm3` `:1201`, `maya-hy4` `:1221`,
  `saguaro-ik2` `:1485`, `saguaro-ling` `:1643`).
- **engines/qfn** is a standalone CMake project built through the root's ExternalProject
  (`CMakeLists.txt:2572` region). Its build compiles the SAME root sources: `strata_core` already compiles
  `src/platform/memory.cpp`, `src/platform/numa.cpp`, `src/platform/numa_cpus.cpp` from its own tree
  (`engines/qfn/CMakeLists.txt:520`); the wiring change is to point those at the shared directory (the
  ExternalProject passes the repo root, as it already passes `-DSAGUARO_ISA_FLOOR` and the test flags) and
  delete the twin headers. This is open question OQ-2 below (pass-the-path vs fully header-only).
- **The twin trees' extras converge with it:** the two `hip_compat` shim sets (`include/saguaro/hip_compat`,
  `engines/qfn/include/saguaro_qfn/platform/hip_compat` — the cuBLAS/cuda-name→HIP maps,
  `engines/qfn/CMakeLists.txt:258-262`) become one set, because the layer's `vmm.cpp` is the one place that
  needs both APIs (adjacent to E5's probe unification).

## 3. The API

Nine sub-libraries, in PLAN-DRAFT 1.3's order with the task's named API list mapped onto them: pinned alloc
→ `memory`, mmap → `arena`, direct I/O → `direct_file`, VMM/granule arena → `vmm` + `arena`, threads/
affinity → `threads`, NUMA → `numa`, file locking → `lock`, plus `host` (the readings family) and `misc`
(the remainder), which 1.3 names and the inventory proposes. Each section: what it absorbs (file:line), the
API shape, and the policy knobs. Signatures are sketches, not contracts.

### 3.1 `platform::memory` — pinned / resident host memory

Absorbs:

| today | file:line | note |
|---|---|---|
| `lock_resident` / `unlock_resident` | `include/saguaro/platform/memory.hpp:21,24` + `src/platform/memory.cpp:15,54,61,71` | the base of the twin pair (mlock / working-set minimum + VirtualLock) |
| the strata superset | `engines/qfn/include/saguaro_qfn/platform/memory.hpp:23,28,31` + `engines/qfn/src/platform/memory.cpp:24,63,106,185,199,219` | **wins**: adds `lock_resident_ranges` (one working-set margin for many regions) and mlock-failure notes naming the RLIMIT_MEMLOCK actually hit (`memlock_limit_text`, memory.cpp:168) |
| `PinnedArena` twins | `include/saguaro/core/pinned.hpp:25` + `src/core/pinned.cu` (GLM) vs `engines/qfn/include/saguaro_qfn/core/pinned.hpp:49` + `engines/qfn/src/core/pinned.cu` (QFN) | same name, same job, separate code; strata's adds PadMap (:159) and the UMA no-register flag (`arena_no_register`, SAGUARO_ARENA_PIN_GIB); merge into one |
| `anon_alloc` / `anon_free` | `src/ds4/ds4_os.hpp:556,617` | mmap/VirtualAlloc(+ExNuma) anonymous RAM, MADV_HUGEPAGE/NOHUGEPAGE switch, mbind MPOL_PREFERRED — THP **on** by default |
| `alloc_nohuge` / `free_nohuge` | `src/ling/ling_sys.hpp:43,57` | the same with THP **off** (the pinning alignment needs whole 4 KiB pages) — one knob, not two allocators |
| `huge_alloc` / `huge2m_free` | `src/ds4/ds4_os.hpp:631,653` | the explicit 2 MiB hugetlbfs pool (MAP_HUGETLB + mbind); unique to DS4 — keep-as-policy is open question OQ-3 |
| `numa_map` / `numa_unmap` / `numa_mapped` | `engines/qfn/src/platform/numa.cpp:175,190,203` | a fourth way to get host memory — folds into `numa` (3.5) |
| the raw `cudaHost*` sites | ds4_model.cu (64), hy4_model.cu (63), ik2_main.cu (135), mm3_model.cu (27), ling_model.cu (17) — 306 comment-stripped occurrences (the inventory's count) | **the biggest pin-alloc duplication: five engines, no shared wrapper.** They migrate onto the arena API below, one engine per step (section 6) |

API shape:

```
namespace saguaro::platform::memory {
struct LockResult { bool ok; uint64_t locked_bytes; std::string note; };   // strata's copy, verbatim
LockResult lock_resident(void* p, uint64_t bytes);
LockResult lock_resident_ranges(const std::vector<std::pair<void*, uint64_t>>& regions);
void unlock_resident(void* p, uint64_t bytes);

enum class PageBacking { LargePages, NormalPages, PinnedByCuda };          // the twins' enum, kept
struct ArenaPolicy {
    uint64_t slice_bytes = 0;          // per-slice registration fallback (plan v0.3 P5)
    std::vector<uint64_t> slice_starts;   // per-layer slices (P6) + max_pinned_bytes cap
    uint64_t max_pinned_bytes = 0;
    bool thp = true;                   // ds4 anon_alloc's default vs ling alloc_nohuge's off: one knob
    int numa_node = -1;                // -1 = leave alone; else bind before registering (pinned_arena_numa_plan)
    bool allow_register = true;        // the UMA no-register flag (SAGUARO_ARENA_PIN_GIB)
};
class PinnedArena {                    // the merged twin: base/capacity/backing/note/locked_bytes/
    bool open(uint64_t bytes, const ArenaPolicy&);   // reserve (arena) + THP + optional NUMA bind
    bool register_range(uint64_t off, uint64_t len); // cudaHostRegister, else lock_resident fallback
    void unregister_range(uint64_t off, uint64_t len);
    uint64_t give_back(uint64_t bytes);  // unregister + arena discard + the note, in one call (OQ-8)
    uint8_t* data(); bool valid(); ...
};
}
```

Backends: Linux mlock/mlockall + MADV_HUGEPAGE/NOHUGEPAGE (+ the hugetlb pool as a policy); Windows
VirtualLock + the working-set minimum raised ONCE per range set (that is `lock_resident_ranges`' rule, and
the reason it exists); macOS mlock + MAP_ANONYMOUS (the Metal arenas). Partial success is reported, not
hidden — both twins' `LockResult.note` goes to the startup print, unchanged.

### 3.2 `platform::arena` — host address space: reserve / commit / discard / release

Absorbs the twin primitives and the drop-mapped family:

| today | file:line | note |
|---|---|---|
| `GranuleArena` + its four primitives | `include/saguaro/core/granule_arena.hpp:61` (open :70, ensure :115, release :145, close :163; reserve_ :175 mmap MAP_NORESERVE, back_ :194, unback_ :205, unmap_ :184; thread-safe gate :49) | the host-side granule pattern (GLM kv_stream, hy4 kv_host_rows, hy4_elastic) |
| `reserve_range` / `release_range` / `commit_range` / `discard_range` | `engines/qfn/include/saguaro_qfn/platform/address_range.hpp:25,35,46,56` | **the SAME four calls** (its header says so), standalone; QFN layer.cpp's HostPool is the user |
| drop-mapped-pages x4 | mm3 `drop_mapped` `src/mm3/mm3_os.hpp:130` (hardcoded 4096), ling `drop_copied_pages` `src/ling/ling_sys.hpp:71` (sysconf + GetLastError, returns bytes), ds4 `release_copied_cache` `src/ds4/ds4_os.hpp:410` (fd-keyed), strata `discard_range` | three page-size policies + three return rules; ONE source (sysconf/GetSystemInfo), ONE return rule |
| file mapping + the view cache | ds4 `map_ro` `:313` / `unmap` `:330` / `view_of_fd` `:307` (the only fd→view cache in the tree), mm3 `map_file` `:113`, ling's DirectGgufReader reads | one file-mapping API, the view cache is the one copy |
| populate / advise | mm3 `populate_mapped` `:153` (MADV_POPULATE_READ / PrefetchVirtualMemory + 1-byte-per-page fallback, stoppable), ds4 `prefetch` `:443` / `prefetch_cold` `:508` / `advise` `:372` | one populate/advise API (the mechanism lives here, the calls land in `misc`'s surface) |

API shape: `reserve(bytes)` / `commit(p, n)` / `discard(p, n)` / `release(p, n)` (the merged four),
`drop_copied(p, n) -> uint64_t` (the one drop-mapped rule, returning the bytes handed back),
`map_file(fd, bytes)` + `unmap_file` (with the view cache), and `GranuleArena` as the granule wrapper on
top (its open/ensure/release/close semantics and thread-safe gate, unchanged). Windows: MEM_RESERVE /
MEM_COMMIT / MEM_DECOMMIT / MEM_RELEASE; `commit_range` returning false on the commit limit keeps its
meaning (the caller's warning path is host_limits' `commit_verdict`, 3.7).

Growth arithmetic stays engine-side but on one pure shape: `vmm_grow.hpp`'s need/granularity/give-way
functions (`engines/qfn/include/saguaro_qfn/core/vmm_grow.hpp:34,44,54,84,96` — pure, testable without a card)
become the layer's `grow` helpers; QFN's `kv_host_growth.hpp`, mm3's `kvh_*` (`src/mm3/mm3_kv_host_growth.hpp:24,33,41,51`)
and hy4's `host_*` (`src/hy4/hy4_elastic.hpp:31,60,66,73,80`) stay as each engine's policy over them.

### 3.3 `platform::vmm` — GPU virtual memory

ONE wrapper in strata's `vmm.cpp` shape (the inventory's verdict): run-time driver detection (CUDA via
`cudaGetDriverEntryPoint[ByVersion]`, `engines/qfn/src/core/vmm.cpp:32-34`; HIP detected AT RUN TIME
`:246-341` — no CMake probe), chunk handles + `take_grown_chunk` (`engines/qfn/include/saguaro_qfn/core/vmm.hpp:29`),
granularity query, and last-driver-error reporting (`vmm_last_error` `:128`/`:330` — the best of the family;
the no-VMM answer at `:433` is the refusal shape). The seven wrappers become growth policies over it:

| today | file:line | job | becomes |
|---|---|---|---|
| strata `vmm.hpp`/`vmm.cpp` + `vmm_grow.hpp` | as above | the twin | **the base — it IS the shape** |
| GLM `Vmm` | `src/core/glm_multi.cu:52-90` (entry lookup :64, `vmm_prop` :87) + elastic grows :184 | reserve whole context, back with granules | the wrapper + a granule policy |
| mm3 `Range` | `src/mm3/mm3_vmm.hpp:16-187` (Range :106, no-op :187) | CUDA-only, grow-at-end | grow-at-end policy (no HIP path today — the wrapper's detection gives it one) |
| ling free functions | `src/ling/ling_vmm.hpp:27-321` (HIP half :152-302, `hip_why` :152) | kv reserve/back | the wrapper (free-function style collapses into the class) |
| ik2 `Range` | `src/ik2/ik2_vmm.hpp:31-568` (units :35, commit-ordering, shrink codes, CUDA+HIP+no-op) | elastic K/V | **unit-commit policy — the richest of the seven; its units/commit-order/shrink define the layer's commit API** |
| ds4 `Pool` | `src/ds4/ds4_elastic.hpp:29-521` (Pool CUDA :81, HIP :521, fallback :788; `hip_*` free functions :369-511) | load-time granule pool + give-way growth (DS4_ELASTIC_TAKE) | pool-of-granules policy |
| ds4 peer | `src/ds4/ds4_peer_vmm.hpp:23-141` (per-allocation `cuMemSetAccess`) | the BAR1 fix (TP pair) | keeps its peer job; shares the entry lookup + error reporting |
| hy4 inline | `src/hy4/hy4_model.cu` (57 cuMem*/hipMem* occurrences over 49 lines; kv_reserve_rows :4370, kv_grow_rows :4458) + `hy4_elastic.hpp:92,118,125,138` | whole-context VRAM rows backed per write | the wrapper + hy4's pure arithmetic stays |

- The 2 MiB floor — `hip_alloc_step` x4 (`src/core/glm_memory.hpp:416`, `src/hy4/hy4_elastic.hpp:108`,
  `src/ling/ling_elastic.hpp:29`, `src/ds4/ds4_elastic_hip.hpp:21`, the gfx1201 fix, comments
  cross-referencing each other) plus QFN's inline equivalent (`engines/qfn/src/core/vmm.cpp:319-321`) —
  becomes ONE function in the layer.
- **The five CMake probes are deleted:** `CMakeLists.txt:873-902` (GLM_HIP_HAS_VMM), `:1048-1077`
  (DS4), `:1238-1267` (HY4), `:1498-1528` (IK2), `:1672-1701` (LING) → the `SAGUARO_*_HIP_VMM` defines.
  QFN already proves run-time detection works; each probe dies with its engine's migration step (section 6),
  and the manager re-measures detection on real drivers (7.3).

### 3.4 `platform::threads` — cpulists, topology, affinity, thread names

Absorbs the most complete affinity layer in the tree plus the two cousins:

- **base: strata's** — `aux_cpus.hpp` (parse_cpu_list :52 strict, derive :87, restrict_list :119, parse_spec
  :138, configure :220, note_owned_thread :237, sweep :245 over /proc/self/task, pin_current_thread :257,
  restore :266, set_enabled :277, place_off_host :318, release_host_inheritors :329, allowed_cpus :352, plan
  :359, read_topology :366, set_topology :385; Linux-only with no-op stubs :416-424; header-only on purpose),
  `numa_cpus.cpp` (parse_cpulist :16 lenient, numa_node_cpus :37, pin_this_thread :50), `thread_name.hpp`
  (name_this_thread :22/:24 — the maya tree has none today).
- **folded in:** ling's `CpuTopology` :199 / `parse_cpulist` :208 / `detect_cpu_topology` :223 /
  `pin_thread_to_numa_node` :346 / `default_cpu_threads` :368 (topology honouring the process affinity
  mask — ling's rule wins); ds4's `pin_self` :676 / `pin_thread` :686 / `Core` :699 / `node_core_threads`
  :707 (physical-core enumeration; Windows GetLogicalProcessorInformationEx with the first-64-CPU/group-0
  limits — those become the platform's documented Windows ceiling, not a per-engine guess); mm3's `pin_self`
  passthrough `:146`; `cpu_relax.hpp` (maya_cpu_pause/maya_store_fence).

The inventory's drift items 7/8 resolve to: **one cpulist parser** (the three — strict-with-error, skip-bad,
skip-bad — become one with a strictness flag), **one topology reader** (the three become one, injectable
source), **one affinity API** (pin by cpu / list / node, pin_current_thread, sweep, restore — the four APIs
collapse), thread naming everywhere. Testability rule: every reader takes an injectable source (istream/path)
— the `give_back.hpp` `mem_available(std::istream&)` pattern — so parsing is tested on fixtures, not on the
host's /proc (this is also what opens a Windows GPU-less test run, 7.2).

The two CPU pools (`src/kernels/cpu/pool.cpp` 576 lines vs `engines/qfn/src/kernels/cpu/pool.cpp` 1502 —
drift item 11) converge on these primitives; the pool itself is the CPU-kernel lane (1.4's E1), so the
primitives land here and the convergence rides with E1 (OQ-4). PLAN-DRAFT puts pool convergence under 1.3's
threads item; either order works — the primitives are the dependency either way.

### 3.5 `platform::numa`

Absorbs strata's `numa.hpp:15-52` + `numa.cpp:22-215` as the base (numa_node_count :15, numa_node_of_pci
:18, numa_layer_nodes :22, numa_spans :32, numa_place_mode :36 — SAGUARO_NUMA_PLACE, numa_bind :41 raw mbind
MPOL_MF_MOVE, numa_resident_by_node :45 move_pages, numa_map/unmap/mapped :48/:50/:52 — **no libnuma link,
raw syscalls, kept**), plus ling's `gpu_numa_node` :321 / `build_numa_cpuset` :337, ds4's `interleave_nodes`
`ds4_os.hpp:592` (MPOL_INTERLEAVE over all online nodes) and `anon_alloc`'s node/nodes parameters. One
placement API: node lookup (pci/bus id), spans, bind (mode: preferred / interleave / strict), move_resident,
place-mode policy. macOS: empty (no NUMA today; the aux_cpus no-op-stub pattern).

### 3.6 `platform::direct_file` — unbuffered I/O (+ the spill-file contract)

**The strata copy wins** (the inventory: the two copies "differ in exactly these three ways" — I/O workers
pinned via `aux_cpus::pin_current_thread()` (`engines/qfn/src/platform/direct_file.cpp:188,314`), the macOS
F_NOCACHE branch (`:309-312`), everything else identical): one async unbuffered reader (Windows
NO_BUFFERING+OVERLAPPED, Linux O_DIRECT preads, macOS F_NOCACHE), a small thread pool (SAGUARO_IO_THREADS,
default 4 Windows / 16 Linux), workers pinned via `platform::threads`, the 4096 alignment contract — with
**one** constant (`kDirectAlign` `ds4_os.hpp:82` and `DirectFile::alignment()` define it twice today).
maya's copy (`src/platform/direct_file.cpp`) is unused in the main tree (only `tests/platform/direct_file_async.cpp`
builds it — the PLE reader that motivated it is QFN-only, `engines/qfn/src/ngram/ple_reader.cpp`); the
shared layer keeps it alive as the one copy plus its test.

The diverged policies become parameters, not copies:

- **DS4's refusal registry** (`DirectRefused`/`direct_refuse`/`direct_is_refused`/`direct_forget`,
  `ds4_os.hpp:88-123` — a filesystem that refuses O_DIRECT is remembered per fd, forgotten on close) → a
  `RefusalRegistry` policy on open().
- **ling's calibration + fallback** (`DirectGgufReader` `ling_sys.hpp:377`, `calibrate_chunk` :436 picks
  128/256/512/1024 KiB by timing, `read_span` :458, buffered fallback :487; Windows buffered by design :374)
  → a `Calibration` policy (measure once; the cal-store stays engine-side, `ling_sys.hpp:637-662`).
- **the cache-vs-direct rules** (strata `memory.cpp:161-262`: `file_cache_keeps` :54,
  `file_tier_prefers_direct` :73, `read_ahead_enabled` :81, `advise_willneed` :84/:86, `proc_io_sample`
  :268 — the measured rules #357/#577/#1194/#3237) → `platform::host`'s policy (3.7); the reader asks it,
  engines stop hard-coding their own choice.
- **hy4's SpillFile** (`src/hy4/hy4_spill.hpp:28-119`: buffered positional pread/pwrite, any thread,
  unlink-on-close, O_EXCL create :50) → the layer's positional-IO contract: a buffered sibling of
  DirectFile (open/create/delete/read-at/write-at) so the spill-file shape is shared; hy4 keeps its ring
  arithmetic.

### 3.7 `platform::host` — the readings family + the give-back rule

Absorbs the RAM/commit/DXGI/macOS/probe family (drift item 12: five readings families today):

| today | file:line | note |
|---|---|---|
| `ram_avail` (cgroup walk) | `src/mm3/mm3_os.hpp:42` | MemAvailable AND the tightest cgroup v2 limit on the path to the root — **the Linux one** |
| give-back rule | `include/saguaro/platform/give_back.hpp:33,50,60,73,82` | `decide`/`mem_available`/`psi_some10`/`cgroup_room`/`read_now` — pure policy + /proc parsing; its cgroup walk is duplicated by mm3's :42 (one walk) |
| `ram_avail` + `commit` | `src/ds4/ds4_os.hpp:747,757-760` | DS4's readings |
| `total_physical_memory`, `gpu_shared_memory_budget` | `engines/qfn/src/platform/memory.cpp:155/:229, :113` | DXGI NON_LOCAL budget/usage (#243) |
| `dedicated_bytes` | `include/saguaro/platform/dedicated.hpp:26` | DXGI dedicated VRAM per adapter LUID — **complementary DXGI readings that live in different trees today** → one `vram_readings` |
| macOS readings | `engines/qfn/include/saguaro_qfn/platform/mac_memory.hpp:20,51,66,85` | the main tree has none (its Metal engine is separate) |
| host probes | ling `process_rss_bytes` :99, `systemd_oomd_active` :114, `seek_penalty` :136, `is_rotational_disk` :164 | the unique probes; one family |
| chunk caps / commit verdicts | `engines/qfn/include/saguaro_qfn/platform/host_limits.hpp:24,29,41` | #1630/#1607 warnings; the main tree's engines carry the same warnings inline |
| `commit_growth` | `include/saguaro/platform/commit.hpp:31` | Windows page-file growth room (RegGetValueW, advapi32 loaded at run time) |

ONE give-back policy (`decide(Reading, Rule, held, chunk)` — already pure and tested,
`tests/give_back_policy_test.cpp`), ONE vram_readings (dedicated + shared-budget + usage), ONE set of RAM
readers with the injectable-source rule. `gfx12_platform_defaults.hpp:10` (a build-time platform default)
does NOT belong here: it becomes a runtime policy table in E7 — noted as a boundary, not absorbed.

### 3.8 `platform::lock` — file locking

The tree's locking today is three families, none shared (all verified at this commit):

| family | today | where |
|---|---|---|
| pid lock files | write the pid, check liveness, take over a dead holder | `engines/qfn/metal/tools/metal_repack.py:29` (`.repack.lock`) + the engine's check (`engines/qfn/metal/src/engine/window.cpp:545-561` `repack_pid_running`: live-pid via `kill(pid,0)`, `SAGUARO_METAL_IGNORE_REPACK=1` override — added after the 128 GB M5 Max froze twice); setup's `.preparing.lock` (same check); `tools/maya_nightly.py:53,195,344` (`saguaro-nightly.lock`; `tools/test_nightly.py:234-237` fixes the semantics: live other pid = locked, dead = takeover) |
| advisory locks | `fcntl.flock` LOCK_EX (Linux/macOS) / `msvcrt.locking` LK_LOCK (Windows) | `engines/qfn/strata_control/profiles.py:186-210` (the `_lock` context manager — both branches already), `bench/hy4/run.py:28-29` |
| atomic create-new | `O_CREAT\|O_EXCL` (+`\|O_NOFOLLOW`) | `src/hy4/hy4_spill.hpp:50`, `engines/qfn/src/core/conversation_file.cpp:351-353`, `engines/qfn/src/core/session_log.cpp:686`, `saguaro.py:4448` |

The layer's C++ API (one sub-library, three primitives, one documented lock-file format — pid + start tick,
the nightly/repack convention):

```
namespace saguaro::platform::lock {
bool acquire(pid_lock&, const std::string& path, std::string& why);  // O_EXCL create + pid write; false = a live holder
bool try_acquire(pid_lock&, const std::string& path);                // non-blocking
bool alive(const std::string& path, long& pid);                      // the window.cpp/nightly liveness check, one copy
void release(pid_lock&);
bool advisory(int fd, bool exclusive);                               // flock(2) / LockFileEx — the C++ twin of profiles.py's _lock
bool create_new(const std::string& path, int& fd);                   // the O_EXCL|O_NOFOLLOW create, one copy
}
```

Who moves onto it: `window.cpp`'s `repack_pid_running` (the engine side of the metal repack), hy4_spill's
open (create_new), the session/conversation creates (QFN core, create_new). The Python tools
(`maya_nightly.py`, `profiles.py`, `metal_repack.py`, `bench/hy4/run.py`) are NOT forced onto a shared
module in this phase — serve/ and tools/ are Python, the platform layer is C++; the design's contribution
is one lock-file FORMAT + one C++ API, and the Python side agrees on the format (OQ-5).

### 3.9 `platform::misc`

`saguaro_fatal_trace` / `install_fatal_trace` (`include/saguaro/platform/fatal_trace.hpp:22,34` — already
shared by all six mains; keep as-is), the env family (`env_switch.hpp:11,25`, `env_report.hpp:24`,
`saguaro_env.hpp:10` — QFN reads env inline today; one family), `IdleGate`/`idle_gate`/`idle_poke`/
`idle_env` (`idle_gate.hpp:22,54-63`), `read_small`/`read_stdin`/`seek_cur` (`mm3_os.hpp:28,89,104` —
`seek_cur` exists because MSVC has no fseeko; hy4_model.cu has its own skip), `replace_file`
(`ds4_os.hpp:257`), `file_size`/`pread_full`/`close_fd` (`:273,283,264`), `working_set_bytes` (`:390`),
the populate/advise surface (3.2's mechanism). The `strata_tokenizer`/`strata_control`/`ggml-common.h`
convergence (D8) is the shared CORE layer, not the platform layer — boundary, section 8.

## 4. Per-OS backends

Rule: the OS is the one compile-time choice (one backend per sub-library, `#ifdef _WIN32` / `__APPLE__`);
every machine capability below it is run-time (rule 3). The matrix is what exists in the tree today — the
layer adds no new per-OS mechanism except where noted:

| API | Linux | Windows | macOS |
|---|---|---|---|
| memory | mlock + MADV_HUGEPAGE/NOHUGEPAGE; hugetlb pool (policy); MAP_ANONYMOUS | VirtualLock + working-set minimum (raised once per range set); VirtualAlloc(+ExNuma) | mlock + MAP_ANONYMOUS (the Metal arenas) |
| arena | mmap MAP_NORESERVE + MADV_DONTNEED; sysconf page size | MEM_RESERVE/MEM_COMMIT/MEM_DECOMMIT/MEM_RELEASE; GetSystemInfo page size | mmap + madvise (the strata copy's paths) |
| vmm | cuMem*/hipMem* at run time (entry lookup + runtime HIP detection) | the same (qfn's Windows delay-load pattern) | no VMM — `vmm_last_error`'s refusal shape (`vmm.cpp:433`) |
| threads | /proc/self/task sweep, sysfs topology, sched_setaffinity, pthread_setname_np | SetThreadAffinityMask (ds4's first-64/group-0 limits become the documented ceiling), GetLogicalProcessorInformationEx, GetThreadDescription | no pinning/sweep today (aux_cpus' no-op stubs :416-424 are the pattern); pthread_setname_np |
| numa | raw mbind/move_pages syscalls (no libnuma) | VirtualAllocExNuma (ds4 anon_alloc's node param) | empty |
| direct_file | O_DIRECT preads | NO_BUFFERING + OVERLAPPED (+ completion port) | F_NOCACHE (the strata copy's branch) |
| host | /proc/meminfo, cgroup v2, PSI, /proc/io, rotational probe | GlobalMemoryStatusEx, commit limit, DXGI dedicated+shared, RegGetValueW page-file | mac_memory's readings (VM statistics, pressure) |
| lock | flock(2), O_EXCL\|O_NOFOLLOW | LockFileEx/msvcrt, O_EXCL | flock(2), O_EXCL |

Notes:

- **Metal engines** consume the same headers: maya-metal via the header-only env_switch/fatal_trace includes
  (`src/metal/main.cpp:7`, `src/metal/serve.cpp:14` — the `../../include/saguaro/platform` path hack disappears
  with the include tree), QFN-metal via its stubs (`engines/qfn/metal/src/engine/stubs.cpp:107-112` already
  includes the strata platform headers). The layer's macOS backends are the strata copy's (direct_file
  F_NOCACHE, mac_memory) + no-op stubs where the tree has none (aux_cpus, numa).
- **The Windows thread ceiling** (ds4's first-64-CPU/group-0, `ds4_os.hpp:676-699`) becomes the platform's
  documented Windows behaviour, not a per-engine guess.
- **qfn's Linux-only tests** (fork, /proc, sched_setaffinity — the reason named at `CMakeLists.txt:2574-2577`)
  are what the layer's shims (injectable readers, no-op stubs) open up: a Windows GPU-less run becomes
  possible (gpuless-ci §4.7); `pool_affinity_test`'s WIN32/Linux split (`engines/qfn/CMakeLists.txt:2538/2542`)
  is the existing pattern.

## 5. What moves from build time to run time (this phase)

| build-time today | run-time replacement |
|---|---|
| the five `*_HIP_VMM` CMake probes (`CMakeLists.txt:873-902, 1048-1077, 1238-1267, 1498-1528, 1672-1701`) | `vmm_available()`/`vmm_reason()` per-device detection (`vmm.cpp:246+` pattern) — DELETED with each engine's step |
| per-engine page-size hardcodes (mm3 `drop_mapped`'s 4096) | sysconf/GetSystemInfo, one source (arena) |
| per-engine cache-vs-direct hardcodes | host's measured rules (`file_cache_keeps`/`file_tier_prefers_direct` family) |
| per-engine THP choices (ds4 on / ling off) | one `ArenaPolicy::thp` knob |

(ISA flags, arch lists, `MAYA_HAS_WMMA`, `SAGUARO_NATIVE_EXPERTS`, `gfx12_platform_defaults` are E1/E4/E5/E7 —
not this layer.)

## 6. Migration order, engine by engine

Order rationale: the layer is built FROM the strata superset, so QFN validates it first with the smallest
diff; ds4_os.hpp is the biggest single layer and mm3/ling delegate to it (mm3_os.hpp:25
`namespace sys = maya::ds4::os`), so DS4 goes before them; the 306 `cudaHost*` sites move one engine per
step, each followed by the manager's card verification (7.3). If 3.3's renames land first, every step below
lands in the renamed tree — the file names change, the order does not. Each step is one engine, its own CPU
tests green before the next step starts.

| step | engine | what switches | what stays engine-private | CPU tests that guard it |
|---|---|---|---|---|
| 0 | (no engine) | the layer lands: `saguaro_platform` + headers + the tests of 7.1; 1.2's green baseline first; the trapped platform tests move out of the GPU gate | — | all of 7.1 (new + moved) |
| 1 | QFN (`saguaro-qfn`) | the `strata::platform` twin → the layer (its own code, rebased: aux_cpus/numa/vmm/direct_file/host_limits ARE the layer's base); the standalone build consumes the shared sources (OQ-2's wiring) | `vmm_grow` arithmetic (the engine's growth policy over the layer), gfx12 defaults (E7), arch/nv defaults (E4/E5) | qfn's ~119 CPU registrations; platform_memory/numa/numa_cpus/aux_cpus/direct_file/host_limits tests |
| 2 | GLM (`saguaro-glm`) + maya-metal | `maya::platform` → the layer (memory/direct_file/give_back/dedicated/env_*/fatal_trace/idle_gate/commit); `granule_arena` → arena; the PinnedArena merge lands (GLM's twin); `glm_multi.cu`'s VMM → vmm (**GLM probe deleted**); maya-metal's header-only includes re-pointed | glm's graph/weights/pack logic | platform_memory_test (un-trapped), direct_file_async_test, granule_arena_test, give_back_policy_test |
| 3 | DS4 (`saguaro-ds4`) | `ds4_os.hpp` → the layer piece by piece: direct I/O + refusal registry → direct_file policy; anon_alloc/huge2m/interleave → memory/arena/numa policies; pin_self/pin_thread/node_core_threads → threads; ram_avail/commit → host; map_ro/view cache/release_copied_cache/prefetch family → arena/misc; `ds4_peer_vmm` keeps its peer job on the shared entry lookup (**DS4 probe deleted**); mm3/ling keep thin shims during the transition (they already delegate) | ds4_store/engram/pool logic, the elastic arithmetic (ds4_elastic's Pool policy over vmm) | ds4_pool/store/elastic/copy_cache(+windows)/win_shared/read_group/path_policy tests |
| 4 | MM3 (`saguaro-mm3`) | `mm3_os.hpp` dissolves: ram_avail→host, map_file/drop_mapped→arena, populate_mapped→misc/advise, pin_self→threads, read_small/read_stdin/seek_cur→misc; `mm3_vmm` → vmm grow-at-end policy (**MM3 probe deleted**) | `mm3_kv_host_growth` (kvh_*), the lane/slot logic | mm3_kv_host_growth/state_gate/lane_plan/slots/park/serve_wire tests |
| 5 | HY4 (`saguaro-hy4`) | the mm3_os cross-include (`hy4_pack.hpp`) → the layer; `hy4_spill` → the spill-file contract; `hy4_model.cu`'s inline VMM → vmm granule policy (**HY4 probe deleted**); hy4_elastic's pure arithmetic stays | pstream/ring arithmetic, the lane logic | hy4_plan/elastic/populate/ring/snap/conv/pstream/tp_summer tests |
| 6 | IK2 (`saguaro-ik2`) | `ik2_vmm` → vmm (its unit-commit/shrink semantics ARE the layer's commit API — **IK2 probe deleted**); the 135 `cudaHost*` sites → memory (the biggest single pin migration); fatal_trace re-pointed (its only `maya::platform` use today) | the ik2 lane/kernels | ik2_convs/tier/slot_persist/metal_ref/gguf_ik2 tests + the elastic card checks |
| 7 | Ling (`saguaro-ling`) | `ling_sys.hpp` dissolves: alloc_nohuge/free_nohuge→arena THP-off, drop_copied_pages→arena, DirectGgufReader→direct_file + calibration policy, topology/numa→threads/numa, process_rss/oomd/seek_penalty/rotational→host, host_name→host (**LING probe deleted**) | the LNGP profile / plan_expert_slots / cal-store (`ling_sys.hpp:528-693` — engine policy, per the inventory) | ling_unit/mv_heads/yarn tests (the tests.yml hand-compile steps fold into the ctest job per 1.2) |
| 8 | cleanup | the old headers die: `include/saguaro/platform/*`, `engines/qfn/include/saguaro_qfn/platform/*`, `ds4_os.hpp`, `mm3_os.hpp`, `ling_sys.hpp`; the hip_compat sets converge (one); the GPU-less ctest job runs the whole platform suite; the Windows GPU-less run opens via the shims | — | the full CPU lane (root +76, qfn +~119, per 1.2) |

## 7. Tests

### 7.1 The CPU-only surface (the layer's own)

**Moved** (must build WITHOUT a toolkit — today several are trapped in the GPU gate): `platform_memory_test`
(root `src/platform/memory_test.cpp` → `CMakeLists.txt:2035`, trapped: links `maya_core` + the GPU runtime;
qfn twin `engines/qfn/CMakeLists.txt:1581`) — the layer's memory test links NO GPU runtime (`lock_resident`
is pure OS); `platform_numa_test` (qfn `:1701`), `numa_cpus_test` (qfn `:1705`), `aux_cpus_test` (qfn
`:2676`), `direct_file_async_test` (root `:2505` Linux-only; qfn twin `:2673`), `host_limits_test` (qfn
`tests/platform/`), `granule_arena_test` (root `:671`), `give_back_policy_test` (root `:378`).

**New** (per sub-library, CPU-only, fixture-driven where the tree reads the host):

- arena: reserve/commit/discard/release round-trips on synthetic ranges; the granule wrapper's
  ensure/release/close + thread-safe gate; the THP policy flag; ONE page-size source (a regression test for
  mm3's hardcoded-4096 divergence); `drop_copied`'s return-value rule; `map_file`'s view cache (two maps of
  one file share).
- threads: the cpulist parser strict/lenient fixtures (the three parsers' merged behaviour, including the
  garbage-part cases); the topology reader from injected sysfs content; thread naming; sweep on a forked
  child (Linux).
- vmm: the growth arithmetic is pure (`vmm_grow`'s need/granularity/give-way — testable without a card); the
  2 MiB floor function (`hip_alloc_step`'s gfx1201 fix) as pure arithmetic; `vmm_last_error`'s reporting
  shape against a fake failing call.
- direct_file: the refusal-registry policy (a path whose open refuses O_DIRECT — the registry remembers,
  forgets on close); calibration on a real file; the alignment constant (one); the completion/wake contract
  (the existing `direct_file_async_test` extended).
- host: the readings from injected /proc content (MemAvailable, cgroup max/current, PSI — the
  `give_back_policy_test` pattern extended to mm3's cgroup walk + PSI + oomd + rotational fixtures); the
  give-back `decide()` rule extended with mm3's walk case.
- lock: the pid lock file (live self-pid = refused, dead pid = takeover — the nightly's fixed semantics);
  create_new races (two creators, one wins); advisory lock try/acquire/release.
- misc: env_switch/env_report/saguaro_env on fixture strings; seek_cur/read_stdin; fatal_trace's install
  (a faulting child).

### 7.2 What the GPU-less CI runs (after 1.2)

The 1.2 ctest job (root `-DMAYA_BUILD_TESTS=ON`, no toolkit, `ctest -E expert_parity` → +76 Linux tests;
engines/qfn standalone → +~119) carries ALL of 7.1; the trapped platform tests move OUT of the GPU gate as
part of step 0; `tests.yml`'s hand-compiled `c++` steps fold in (1.2's B4). No new CI machinery: the layer's
tests are ordinary ctest targets in the existing CPU blocks.

### 7.3 The manager's (card / real hardware — never in a GPU-less lane)

- `platform::vmm`'s runtime detection on real drivers: CUDA Pascal→Blackwell, ROCm gfx10xx–gfx12xx, with
  and without hipMemCreate — the five deleted probes' replacements must answer correctly per card (PLAN-DRAFT
  phase 1's card list).
- The five migrated pin engines (ds4/hy4/ik2/mm3/ling) under real load: elastic K/V growth, park/unpark,
  the SSD expert tier — the 306 `cudaHost*` conversions must not change VRAM/RAM behaviour on each card
  family.
- NUMA placement on a real multi-node box (mbind/move_pages/interleave); the DS4 TP peer-VMM (BAR1) path on
  a real pair.
- Windows: commit_growth/DXGI dedicated+shared readings, VirtualLock behaviour, the Windows thread ceiling;
  macOS: F_NOCACHE direct file + mac_memory readings + the Metal engines on the re-pointed headers.
- Per engine step: that engine's parity/card suite + the T1 quick check (`tools/ci/check.sh` + `t1.py`)
  after its switch.

## 8. Boundaries (what is NOT this layer)

- **Engine-private, stays:** ling's LNGP/cal-store/plan_expert_slots, hy4's pstream/ring arithmetic, the
  serve_wire headers, mm3's `kvh_*`, ds4's store/engram logic, `gfx12_platform_defaults` (→ E7's runtime
  table).
- **Adjacent items, named so the boundary is explicit:** D8 (`ggml-common.h` dedup + `strata_control` /
  `strata_tokenizer` convergence — the shared CORE layer, Python-side), E1 (the shared CPU-kernel lib — the
  pools' convergence rides here), E4/E5 (per-arch GPU libs + the runtime-probe unification — the
  hip_compat sets converge there), 3.3 (the renames — if it lands first, this layer lands in the renamed
  tree), 1.2 (the test baseline — green before step 0).
- **serve/ + tools/ are Python and carry no platform code** (the inventory's note); the lock FORMAT is
  shared with them, the code is not (OQ-5).

## 9. Open questions (for Ken / the 1.4 plan)

1. **The namespace / include-tree name** (1.1 / legacy-names OQ1) — this document writes `saguaro::platform`
   as the working name; the split is independent of the choice.
2. **The layer's wiring into engines/qfn's standalone build:** the ExternalProject passes the repo root and
   the qfn CMake compiles the shared sources (today it compiles its own `src/platform/*.cpp` —
   `engines/qfn/CMakeLists.txt:520`), or the layer goes fully header-only + per-target compiles? (The
   aux_cpus rule forces header-only for SOME parts; memory/direct_file/numa/vmm need one `.cpp` each.)
3. **ds4's hugetlbfs pool** (`huge_alloc`/`huge2m_free`, `ds4_os.hpp:631-675`): keep as a memory policy
   (MAP_HUGETLB + mbind) or drop in 1.4? Nothing else reads it; it is the one allocator no other engine
   wants.
4. **The CPU pools** (576 vs 1502 lines): converge under this layer (PLAN-DRAFT 1.3's threads item) or with
   E1's shared CPU-kernel lib? The primitives (pin/sweep/name) land here either way.
5. **The lock format's Python side:** one documented convention (pid + start tick) is this design's answer;
   a shared Python lock helper (today `profiles.py`'s `_lock`, `maya_nightly.py`, `bench/hy4/run.py` each
   roll their own) — in scope for 1.4 or later?
6. **maya-metal:** the header-only env_switch/fatal_trace includes re-point (`src/metal/main.cpp:7`'s
   `../../include/saguaro` path hack disappears with the include tree) — or does the Metal engine get a small
   platform subset of its own? (Its include path is src/metal today.)
7. **MSVC** (1.1 / cpu-simd OQ): ds4_os.hpp's Windows paths (VirtualAlloc/VirtualLock/
   GetLogicalProcessorInformationEx/IOCTL_STORAGE_QUERY_PROPERTY) and mm3's `seek_cur` (the MSVC fseeko gap)
   assume the model engines build on MSVC; if 1.1 says GCC/Clang-only, the Windows backends stay but the
   MSVC-specific workarounds leave scope.
8. **The PinnedArena merge's give-back API:** one `give_back(bytes)` per arena, or the arena exposes
   unregister+discard and the engine composes? (The strata twin's PadMap (:159) and the UMA flag suggest the
   arena owns the composition.)