# arch14-platform-dup - the duplicated OS/platform layers

Base: `saguaro/dev` (ec20e9978). INVENTORY ONLY for the 1.4 architecture rework: binaries + one shared
core/platform layer + nothing machine-specific at build time. This document lists every function of the
duplicated platform layers - pinned alloc, mmap/reserved address space, direct I/O, threads/affinity, VMM -
with file:line, which engines use it, where the copies diverge, and the suggested 1.4 handling. No code was
changed for this inventory.

## The engines and their layers

| Engine (binary) | Sources | Platform layer it uses today |
| --- | --- | --- |
| GLM-5.3-Flash (`maya`) | `src/core`, `src/program` | `maya::platform` (include/saguaro/platform + src/platform), `maya::core` (pinned, granule_arena), its own VMM code in `glm_multi.cu` |
| DeepSeek-V4.1-Flash (`maya-ds4`) | `src/ds4` | `maya::platform` (partial), `maya::ds4::os` (ds4_os.hpp - its own full OS layer), `ds4_elastic*`, `ds4_peer_vmm` |
| MiniMax-M3.1-Flash (`maya-mm3`) | `src/mm3` | `mm3::os` (mm3_os.hpp, wraps ds4_os.hpp), `mm3::vmm` (mm3_vmm.hpp), `mm3_kv_host_growth` |
| Hy4-Flash (`maya-hy4` / `saguaro-hy4`) | `src/hy4` | `maya::platform` (partial), **mm3_os.hpp (cross-use)**, `granule_arena.hpp`, `hy4_elastic`, `hy4_spill`, VMM inline in `hy4_model.cu` |
| Inkling 2 Mini (`saguaro-ik2` / `maya-ik2`) | `src/ik2` | `maya::platform` (fatal_trace only), `ik2::vmm` (ik2_vmm.hpp), 135 `cudaHost*` occurrences (73 lines) in `ik2_main.cu` |
| Ling-3.2-air (`saguaro-ling` / `maya-ling`) | `src/ling` | `maya::platform` (partial), `ling::sys` (ling_sys.hpp, wraps ds4_os.hpp), `ling::vmm` (ling_vmm.hpp), `ling_elastic` |
| Qwen4-35B-A3B (`strata`, engines/qfn) | `engines/qfn` | `strata::platform` (the twin), `strata::core` (pinned, vmm, vmm_grow, kv_host_growth, address_range, aux_cpus, numa, numa_cpus) |
| Metal (`maya-metal`) | `src/metal`, `engines/qfn/metal` | `maya::platform/env_switch` (main tree), strata platform stubs (QFN's Metal build) |

`serve/` is Python and carries no platform code. `src/strata_fmt` is format code, not platform code.

## A. Pinned / resident host memory

| file:line | what | engines | divergence / 1.4 handling |
| --- | --- | --- | --- |
| include/saguaro/platform/memory.hpp:21,24 + src/platform/memory.cpp:15,54,61,71 | `lock_resident` / `unlock_resident`: mlock (Linux) / raise working-set minimum + VirtualLock (Windows) | maya_core (src/core/pinned.cu) | The base of the twin pair. |
| engines/qfn/include/saguaro_qfn/platform/memory.hpp:23,28,31 + engines/qfn/src/platform/memory.cpp:24,63,106,185,199,219 | Same, **plus** `lock_resident_ranges` (one working-set margin for many regions), mlock-failure notes that name the RLIMIT_MEMLOCK actually hit (`memlock_limit_text` memory.cpp:168) | QFN | Diverges from maya's copy: strata's is a superset. **1.4: keep strata's behaviour, one `platform::memory` for everyone.** |
| src/ds4/ds4_os.hpp:556 `anon_alloc`, :617 `anon_free` | mmap/VirtualAlloc(+ExNuma) anonymous RAM, MADV_HUGEPAGE / MADV_NOHUGEPAGE switch, mbind MPOL_PREFERRED | DS4, mm3 (via mm3_os), ling (via ling_sys) | Third policy for the same thing (THP on by default here). |
| src/ds4/ds4_os.hpp:631 `huge2m_free`, :653 `huge_alloc` | explicit 2 MiB hugetlbfs pool (MAP_HUGETLB + mbind) | DS4 | Unique; nothing else reads the hugetlb pool. |
| src/ling/ling_sys.hpp:43 `alloc_nohuge`, :57 `free_nohuge` | MADV_NOHUGEPAGE anonymous arena (Windows: ds4 `anon_alloc`) | ling | Diverges: THP explicitly OFF (the pinning alignment needs whole 4 KiB pages). |
| include/saguaro/platform/give_back.hpp:33 `decide`, :50 `mem_available`, :60 `psi_some10`, :73 `cgroup_room`, :82 `read_now` | the RAM-tier give-back rule: MemAvailable + cgroup v2 room + PSI some-avg10 -> chunks to return | GLM (glm_fast_path.cu), ling (ling_model.cu) | Pure policy + /proc parsing. cgroup walk duplicated by mm3_os.hpp:42. |
| src/mm3/mm3_os.hpp:42 `ram_avail` | MemAvailable **and** the tightest cgroup v2 limit on the path to the root | mm3, hy4 (hy4_pack.hpp includes mm3_os.hpp) | Diverges from give_back.hpp:73 (a different cgroup walk, min-of-path vs single file). |
| engines/qfn/src/core/pinned.cu + engines/qfn/include/saguaro_qfn/core/pinned.hpp:49 `PinnedArena` | QFN's pinned expert arena (cudaHostRegister pool, UMA no-register flag :39) | QFN | Twin of include/saguaro/core/pinned.hpp:25 `PinnedArena` (GLM) - same name, same job, separate code; strata's adds PadMap (:159) and the UMA flag. |
| src/core/pinned.cu (maya::core) | GLM's pinned expert arena; uses maya `lock_resident` | GLM | 9 cudaHost* sites here vs 10 in QFN's twin. |
| cudaHostAlloc / cudaHostRegister call sites (no wrapper), comment-stripped occurrences: ds4_model.cu (64), hy4_model.cu (63), ik2_main.cu (135), mm3_model.cu (27), ling_model.cu (17) - 306 between them | each engine pins its own pools/staging with raw driver calls | DS4, hy4, ik2, mm3, ling | **The biggest pin-alloc duplication: five engines, no shared wrapper.** 1.4: one `platform::pinned` arena API (reserve/register/give-back) over these. |

## B. Host address space: mmap, reserve, commit, discard

| file:line | what | engines | divergence / 1.4 handling |
| --- | --- | --- | --- |
| src/ds4/ds4_os.hpp:313 `map_ro`, :330 `unmap`, :307 `view_of_fd` | read-only file mapping (MAP_PRIVATE), an fd->view cache so two maps of one file share, MADV_DONTNEED variants | DS4, mm3 (mm3_os.hpp:113 `map_file`), ling (ling_sys.hpp DirectGgufReader reads) | The only file-mapping layer with a view cache. |
| include/saguaro/core/granule_arena.hpp:61 `GranuleArena` (open :70, ensure :115, release :145, close :163; reserve_ :175 mmap MAP_NORESERVE, back_ :194, unback_ :205, unmap_ :184) | reserved address range, pages backed (cudaHostRegister'd) per granule as written; thread-safe gate (:49) | GLM (glm_fast_state.hpp; glm_model.cu:969 kv_stream_make), hy4 (hy4_model.cu:4241 kv_host_rows, hy4_elastic.hpp) | The host-side granule pattern. |
| engines/qfn/include/saguaro_qfn/platform/address_range.hpp:25 `reserve_range`, :35 `release_range`, :46 `commit_range`, :56 `discard_range` | the SAME four calls as granule_arena's reserve_/back_/unback_/unmap_ (its header says so), standalone, used by QFN layer.cpp:696 HostPool (reserve_range :730,:829; commit_range :734,:979,:1055; discard_range :881,:960,:992; release_range :741) | QFN | **Copy-paste twin of granule_arena's primitives.** 1.4: one `platform::arena` (reserve/commit/discard/release) + one granule wrapper on top. |
| src/mm3/mm3_os.hpp:130 `drop_mapped` | drop whole pages of a read-only file mapping after copying (MADV_DONTNEED + MADV_PAGEOUT / VirtualUnlock) | mm3, hy4 | Same idea as C below's `drop_copied_pages` and ds4's `release_copied_cache` - three copies, three page-size policies (hardcoded 4096 vs sysconf vs GetSystemInfo). |
| src/ling/ling_sys.hpp:71 `drop_copied_pages` | same, returns the bytes handed back, sysconf page size, GetLastError check on Windows | ling | Diverges from mm3's: return value, page-size source, oomd note. |
| src/ds4/ds4_os.hpp:410 `release_copied_cache`, :350 `unlock_range` | same idea for DS4's mapped GGUF (fd-based) | DS4 | Third copy; fd-keyed instead of pointer-keyed. |
| src/mm3/mm3_os.hpp:153 `populate_mapped` | bring a mapping's pages in (MADV_POPULATE_READ / PrefetchVirtualMemory + 1-byte-per-page fallback), stoppable | mm3, hy4 (HY4_EG_POPULATE) | Unique; ds4_os.hpp:443 `prefetch` / :508 `prefetch_cold` are the DS4-shaped cousins (PrefetchVirtualMemory / MADV_WILLNEED batches). |
| engines/qfn/src/platform/numa.cpp:175 `numa_map`, :190 `numa_unmap`, :203 `numa_mapped` | anonymous mapping bound to a NUMA node | QFN | A fourth way to get host memory. |
| src/ds4/ds4_os.hpp:592 `interleave_nodes` | MPOL_INTERLEAVE over all online nodes | DS4 | Unique. |

## C. Direct / unbuffered I/O

| file:line | what | engines | divergence / 1.4 handling |
| --- | --- | --- | --- |
| include/saguaro/platform/direct_file.hpp:23 `DirectFile` + src/platform/direct_file.cpp:151-257 (Windows NO_BUFFERING+OVERLAPPED), :303-360 (Linux O_DIRECT preads), :62 `io_threads` (SAGUARO_IO_THREADS), :26 `now_us`, :31/:40 `alloc_aligned`/`free_aligned` | async unbuffered reads from a small thread pool; 4096 alignment contract | compiled into maya_kernels (CMakeLists.txt:742) | **In the main tree only tests/platform/direct_file_async.cpp uses it** - the n-gram/PLE reader that motivated it lives only in QFN. Dead weight as-is. |
| engines/qfn/include/saguaro_qfn/platform/direct_file.hpp + engines/qfn/src/platform/direct_file.cpp | the twin: same API, **divergences**: I/O workers pinned via `strata::aux_cpus::pin_current_thread()` (:188, :314), macOS branch (F_NOCACHE, :309-312) | QFN (src/ngram/ple_reader.cpp, metal stubs) | The two copies differ in exactly these three ways; everything else is identical. 1.4: one `platform::direct_file`, workers pinned, macOS branch kept. |
| src/ds4/ds4_os.hpp:67 `open_direct`, :82 `kDirectAlign` (4096), :83 `direct_span`, :88-123 `DirectRefused`/`direct_refuse`/`direct_is_refused`/`direct_forget`, :131 `pread_direct`, :163 `copy_direct`, :176 `open_unbuffered`, :188 `pread_unbuffered_aligned`, :205 `pread_unbuffered`, :210 `open_par`, :221 `pread_par` | synchronous O_DIRECT with a per-fd "refused" registry (a filesystem that refuses O_DIRECT is remembered), plus Windows unbuffered/overlapped reads | DS4 (ds4_store, ds4_engram_io, ds4_pool, ds4_reader_pin), ling (ling_sys.hpp:377 `DirectGgufReader`), mm3 | Diverges from DirectFile: synchronous, per-fd refusal memory, no pool. `kDirectAlign` duplicates `DirectFile::alignment()` (both 4096, separately defined). |
| src/ling/ling_sys.hpp:377 `DirectGgufReader` (open :384, `calibrate_chunk` :436 - picks 128/256/512/1024 KiB by timing, `read_span` :458, buffered fallback :487) | O_DIRECT expert reads with automatic buffered fallback and chunk calibration; Windows: buffered by design (:374 comment) | ling | The only copy with calibration and fallback. Its O_DIRECT path calls ds4_os's `pread_direct`. 1.4: the fallback+calibration policy belongs in the shared reader; the mechanism in `platform::direct_file`. |
| src/hy4/hy4_spill.hpp:28 `SpillFile` (open :36, read :77, write :97, `measure` :119) | KV spill file: buffered pread/pwrite (Windows ReadFile/WriteFile with offset), any thread, deleted on close/unlink on Linux | hy4 | Buffered, not direct - but it is the spill-file shape (create/delete/positional IO). 1.4: one `platform::spill_file` or fold into the direct-file layer's positional contract. |
| engines/qfn/include/saguaro_qfn/platform/memory.hpp:54 `file_cache_keeps`, :73 `file_tier_prefers_direct`, :81 `read_ahead_enabled`, :84/:86 `advise_willneed` (pointer + fd, POSIX_FADV_WILLNEED, macOS F_RDADVISE), engines/qfn/src/platform/memory.cpp:161-262, :268 `proc_io_sample` | when unbuffered beats the page cache (measured rules #357/#577/#1194/#3237) + read-ahead hints + process I/O sampling | QFN | Unique policy; the main tree's engines each hard-code their own choice (DS4's DirectGgufReader wants direct; ling calibrates; GLM reads through the cache). 1.4: keep the rules, share the measurement. |

## D. Threads, affinity, NUMA

| file:line | what | engines | divergence / 1.4 handling |
| --- | --- | --- | --- |
| engines/qfn/include/saguaro_qfn/platform/aux_cpus.hpp:52 `parse_cpu_list` (strict), :87 `derive`, :119 `restrict_list`, :138 `parse_spec`, :220 `configure`, :237 `note_owned_thread`, :245 `sweep` (/proc/self/task), :257 `pin_current_thread`, :266 `restore`, :277 `set_enabled`, :318 `place_off_host`, :329 `release_host_inheritors`, :352 `allowed_cpus`, :359 `plan`, :366 `read_topology`, :385 `set_topology` (Linux-only; no-op stubs :416-424) | `--aux-cpus`: every non-worker thread (incl. the CUDA driver's) onto CPUs no pool worker uses | QFN only | Header-only on purpose (four libraries that do not link each other). The most complete affinity layer in the tree. |
| engines/qfn/src/platform/numa_cpus.cpp:16 `parse_cpulist` (lenient: skips bad parts), :37 `numa_node_cpus`, :50 `pin_this_thread` | pin the calling thread to a node's CPUs (SAGUARO_PARALLEL_LOAD) | QFN (park_numa.cpp) | |
| engines/qfn/include/saguaro_qfn/platform/aux_cpus.hpp:52 vs engines/qfn/src/platform/numa_cpus.cpp:16 vs src/ling/ling_sys.hpp:208 | **three cpulist parsers** (strict-with-error / skip-bad / skip-bad) | QFN x2, ling | ling's is a third copy of the lenient one. 1.4: one parser. |
| engines/qfn/include/saguaro_qfn/platform/numa.hpp:15-52 + engines/qfn/src/platform/numa.cpp:22-215 | `numa_node_count`, `numa_node_of_pci`, `numa_layer_nodes`, `numa_spans`, `numa_place_mode` (SAGUARO_NUMA_PLACE), `numa_bind` (raw mbind, MPOL_MF_MOVE), `numa_resident_by_node` (move_pages), `numa_map/unmap/mapped` | QFN (pinned.cu, numa_place.cpp, park_numa.cpp) | No libnuma link (raw syscalls). The main tree has NO equivalent layer. |
| src/ds4/ds4_os.hpp:676 `pin_self`, :686 `pin_thread`, :699 `Core`, :707 `node_core_threads` | single-CPU pinning (Windows: SetThreadAffinityMask, first 64 CPUs, group 0); physical-core enumeration (Windows GetLogicalProcessorInformationEx / Linux sysfs topology) | DS4; mm3 (mm3_os.hpp:146 `pin_self` passthrough); ling (ling_sys.hpp:223 `detect_cpu_topology` reuses `node_core_threads` on Windows) | Diverges from strata's: one CPU at a time, no lists, no sweeps, Windows group 0 only. |
| src/ling/ling_sys.hpp:199 `CpuTopology`, :208 `parse_cpulist`, :223 `detect_cpu_topology`, :321 `gpu_numa_node`, :337 `build_numa_cpuset`, :346 `pin_thread_to_numa_node`, :368 `default_cpu_threads` | physical-core + NUMA discovery honouring the process affinity mask; per-node pinning (Linux only) | ling | A second topology discovery (vs ds4's `node_core_threads` and strata's `aux_cpus::read_topology`). 1.4: one topology reader. |
| include/saguaro/platform/cpu_relax.hpp:11-19 `maya_cpu_pause`, `maya_store_fence` | spin-wait hints (x86 pause / ARM yield / atomic fence) | GLM (graph.cpp), kernels/cpu (pool.cpp, expert_layout.cpp) | Tiny; same family. |
| src/kernels/cpu/pool.cpp (576 lines) vs engines/qfn/src/kernels/cpu/pool.cpp (1502 lines) | the CPU expert pool: worker threads pinned one-per-physical-core | GLM tree vs QFN | Twins that have drifted far apart (QFN's names threads via thread_name.hpp, has the Windows half of `name_this_thread` inline :1485). 1.4: one pool. |
| engines/qfn/include/saguaro_qfn/platform/thread_name.hpp:22 (Windows decl), :24 (inline definition) `name_this_thread` | thread names (pthread_setname_np / GetThreadDescription) | QFN | Unique (maya tree has none). |
| src/ling/ling_sys.hpp:114 `systemd_oomd_active`, :136 `seek_penalty`, :164 `is_rotational_disk` | host probes: oomd daemon scan, Windows IOCTL_STORAGE_QUERY_PROPERTY rotational check | ling | Unique probes; belong in the shared host-readings family. |

## E. GPU virtual memory (VMM)

Seven wrappers of the same driver API (cuMemAddressReserve/Create/Map/SetAccess/... or the hipMem* equivalents),
each with its own runtime entry-point lookup, its own Range/Pool class and its own no-op fallback:

| file:line | what | engines | divergence / 1.4 handling |
| --- | --- | --- | --- |
| src/core/glm_multi.cu:52-90 (`Vmm` struct :52, `vmm()` entry lookup via cudaGetDriverEntryPoint[ByVersion] :64, `vmm_prop` :87) + elastic-context grows around :184 (`glmfast::glm_hip_alloc_step`) | GLM's elastic contexts: reserve whole context, back with granules | GLM | Inline in a .cu; CUDA + a HIP path (SAGUARO_GLM_HIP_VMM, CMakeLists.txt:873-902). |
| src/mm3/mm3_vmm.hpp:16-187 (`Api` :19, `entry` :34, `api()` :49, `prop_of` :63, `granule` :72, `access_list` :86, `Range` :106 with open/grow/shrink/close) | CUDA-only address range, granule pieces mapped from the start; no-op Range :187 | mm3 (mm3_model.cu:116,128,151 icv/resv/kgr) | **No HIP path.** Diverges: grow-only-at-end (no ik2's units). |
| src/ling/ling_vmm.hpp:27-321 (`Api` :31, free functions `reserve` :91, `addr_free` :94, `make` :101, `release` :110, `back` :118, `unback` :133; HIP half :152-302; no-op :314-321) | the same calls as free functions; one allocation per granule, access over the whole backed prefix | ling (ling_model.cu:335 kv_reserve_gpu, :377-461) | Diverges from mm3's: free-function style, HIP supported, `hip_why` :152 error naming. |
| src/ik2/ik2_vmm.hpp:31-568 (`Api` CUDA :42 with `entry` :57, `api()` :72; `prop_of` :88, `granule` :97, `access_list` :111, `granule_rounding` :136; `Range` CUDA :149 open/commit/shrink/close :162-338; HIP `Range` :393-548 with reserve_span :486, map_units :501; no-op :550-568; `units_returned` :35) | elastic K/V: whole-context reservation, unit-sized commits in position order, shrink | ik2 (ik2_main.cu:632, :1320 pool_vmm_open, :1351) | The most built-out of the main-tree copies: units vs granules, commit-ordering, shrink codes, CUDA+HIP+no-op. |
| src/ds4/ds4_elastic.hpp:29-521 (`Vmm` :29, `vmm()` :41, `prop` :64, `granule` :71, `Pool` CUDA :81; HIP free functions `hip_why` :369, `hip_granule` :379, `hip_grant` :407, `hip_zero` :455, `hip_create` :467, `hip_release` :481, `hip_reserve` :486, `hip_addr_free` :496, `hip_map` :501, `hip_unmap` :511; `Pool` HIP :521; `Pool` fallback :788) | per-conversation KV reservations backed from a load-time granule pool, grown with tail slots the cards give back (DS4_ELASTIC_TAKE) | DS4 (ds4_model.cu:1899, :1951, :25595) | The pool-of-granules shape (make at load, give-way growth) - unique among the five. |
| src/ds4/ds4_peer_vmm.hpp:23-141 (`Api` :25, `api()` :38, `Buf` :70, `alloc` :90, `wanted` :141) | peer-access memory granted per ALLOCATION (cuMemCreate+cuMemSetAccess) instead of per context - the BAR1 fix | DS4 (TP pair, SAGUARO_DS4_PEER_VMM) | A different job (peer mapping) on the same API; keep separate but share the entry lookup. |
| engines/qfn/include/saguaro_qfn/core/vmm.hpp (VmmRange :49+, `vmm_available`, `vmm_reason`, `vmm_granularity`, `vmm_chunk_new/free`, `vmm_last_error`) + engines/qfn/src/core/vmm.cpp (HIP handled AT RUNTIME :246, :323, :341) | the QFN twin: reserve once, chunk map/unmap, chunk hand-over (`take_grown_chunk` vmm.hpp:29), last-driver-error reporting | QFN | **Runtime HIP detection - no CMake probe**, unlike the five main-tree engines. The best error-reporting of the family (`vmm_last_error`). |
| engines/qfn/include/saguaro_qfn/core/vmm_grow.hpp:34 `VmmRoomStat`, :44 `kVmmReliefRounds`, :54 `vmm_grow_room`, :84 `vmm_grow_room_pooled`, :96 `vmm_grow_failure_text` | pure grow/relief arithmetic (need, granularity, give-way) | QFN (layer.cpp) | Pure - the shape 1.4 wants for all engines' grow arithmetic. |
| src/hy4/hy4_model.cu (57 cuMem*/hipMem* occurrences over 49 lines, comment-stripped; kv_reserve_rows :4370, kv_grow_rows :4458) + src/hy4/hy4_elastic.hpp:92 `vram_reserve_bytes`, :118 `vram_backed`, :125 `vram_map_bytes`, :138 `vram_grant_bytes` | hy4's whole-context VRAM rows backed with physical pages only where written | hy4 | VMM inline in the model .cu (no header); pure arithmetic split into hy4_elastic.hpp. |
| src/mm3/mm3_kv_host_growth.hpp:24 `kvh_step_up`, :33 `kvh_grow_pos`, :41 `kvh_trim_pos`, :51 `kvh_trim_bound` vs engines/qfn/include/saguaro_qfn/core/kv_host_growth.hpp | the streamed host K/V growth arithmetic | mm3 vs QFN | mm3's header says it is "QFN's kv_host_growth.hpp rule for this engine" - a deliberate re-statement, positions-vs-pages units. |
| src/hy4/hy4_elastic.hpp:31 `host_step_cells`, :60 `host_granule`, :66 `host_store_bytes`, :73 `host_store_bytes_ring`, :80 `host_slot_span` | the host-side (granule_arena) growth arithmetic | hy4 | Same family as QFN's kv_host_growth + mm3's kvh_*. |
| src/ling/ling_elastic.hpp:18 `align_up`, :36 `Region`, :49 `mla_pair`, :67 `Span`, :73 `reserve_span`, :100 `MultiSpan`, :115 `reserve_span_multi` | the reservation LAYOUT arithmetic (regions, spans, multi-conversation) | ling | Unique layout maths; the others grow one flat range. |
| `hip_alloc_step` x4 literal copies + QFN's inline equivalent: src/core/glm_memory.hpp:416 (`glm_hip_alloc_step`), src/hy4/hy4_elastic.hpp:108, src/ling/ling_elastic.hpp:29, src/ds4/ds4_elastic_hip.hpp:21 (+ QFN's 2 MiB-floor rounding inline in vmm.cpp:319-321, not a named function) | the gfx1201 fix: 2 MiB floor over the driver's reported minimum (a 4 KiB minimum driver refuses sub-MiB grows) | GLM, hy4, ling, DS4, QFN | **Four copies of one 6-line function plus QFN's inline equivalent** (the comments all cross-reference each other). 1.4: one. |
| CMake probes: CMakeLists.txt:873-902 (GLM_HIP_HAS_VMM), :1048-1077 (DS4_HIP_HAS_VMM), :1238-1267 (HY4_HIP_HAS_VMM), :1498-1528 (IK2_HIP_HAS_VMM), :1672-1701 (LING_HIP_HAS_VMM) -> SAGUARO_*_HIP_VMM defines | build-time "does this ROCm ship hipMemCreate" checks, five times | GLM, DS4, hy4, ik2, ling | **Machine-specific at build time - exactly what 1.4 removes.** QFN already proves runtime detection works (vmm.cpp). 1.4: one runtime probe in the shared VMM layer, no per-engine CMake checks. |

## F. Supporting platform services (maya::platform vs strata twin, and the rest)

| file:line | what | engines | divergence / 1.4 handling |
| --- | --- | --- | --- |
| include/saguaro/platform/commit.hpp:31 `commit_growth` | Windows page-file growth room (RegGetValueW, advapi32 loaded at run time) | GLM (glm_fast_path.cu), DS4 (ds4_os.hpp), hy4 (hy4_lane.cpp) | Header-only Win32; identical users in three engines. |
| include/saguaro/platform/dedicated.hpp:26 `dedicated_bytes` | DXGI dedicated VRAM per adapter LUID (dxgi.dll loaded at run time) | GLM, DS4 (ds4_model.cu), hy4 (hy4_lane.cpp) | vs strata's `gpu_shared_memory_budget` (memory.hpp:37, QueryVideoMemoryInfo NON_LOCAL) - **complementary DXGI readings that live in different trees.** 1.4: one `platform::vram_readings`. |
| engines/qfn/src/platform/memory.cpp:113 `gpu_shared_memory_budget`, :155/:229 `total_physical_memory` | DXGI shared-memory budget/usage; physical RAM | QFN | strata-only additions (see A). |
| include/saguaro/platform/env_switch.hpp:11 `env_switch_value`, :25 `env_switch`; env_report.hpp:24 `env_report`; saguaro_env.hpp:10 `saguaro_env` | env-var parsing/reporting helpers | GLM, DS4, hy4, metal; program/generate.cpp | Tiny, maya-only; QFN has none (it reads env inline). |
| include/saguaro/platform/fatal_trace.hpp:22 `saguaro_fatal_trace`, :34 `install_fatal_trace` | SIGSEGV backtrace (Linux) | DS4, hy4, ik2, ling, mm3, program/generate - all six mains | Already shared by everyone who installs it. Keep as-is in the shared layer. |
| include/saguaro/platform/idle_gate.hpp:22 `IdleGate`, :54-63 `idle_gate`/`idle_poke`/`idle_env` | idle spin-down gate | GLM, DS4, program | maya-only. |
| engines/qfn/include/saguaro_qfn/platform/host_limits.hpp:24 `auto_chunk_cap`, :29 `warn_user_chunk`, :41 `commit_verdict` | Windows HIP prefill chunk caps (#1630) + commit-limit warning (#1607) | QFN | strata-only; the main tree's engines carry the same warnings inline. |
| engines/qfn/include/saguaro_qfn/platform/mac_memory.hpp:20 `mac_host_memory`, :51 `mac_swap_used`, :66 `mac_memory_pressure`, :85 `mac_process_memory` | macOS readings of /proc-equivalents | QFN (conversation_memory.cpp) | strata-only; the main tree has no macOS host-memory reader (its Metal engine is separate). |
| engines/qfn/include/saguaro_qfn/core/gfx12_platform_defaults.hpp:10 `gfx12_prompt_defaults_on` | which platforms take the gfx12 prompt defaults (Windows off until tested) | QFN | **A build-time platform default** - 1.4's "nothing machine-specific at build time" targets this shape; becomes a runtime policy table. |
| src/ling/ling_sys.hpp:527+ LNGP profile, :608 `plan_expert_slots`, :637-662 `cal_key`/`cal_load`/`cal_save`, :693 `host_name` | binary expert-placement profile, per-PC calibration store | ling | Engine policy, not platform - but `host_name`/cal-store are host-reading utilities. |
| src/mm3/mm3_os.hpp:28 `read_small`, :76 `ram_total`, :89 `read_stdin`, :104 `seek_cur` | small file read, RAM total, stdin, 64-bit fseek | mm3, hy4 | Generic; fold into the shared layer (`seek_cur` exists because MSVC has no fseeko - hy4_model.cu has its own skip, mm3_os.hpp:103 comment). |

## Where the copies have actually diverged (the drift list)

1. **maya::platform vs strata::platform** - strata is a fork that grew: `lock_resident_ranges`, DXGI shared-budget,
   `total_physical_memory`, read-ahead (`advise_willneed` x2), `proc_io_sample`, the file-cache policy rules
   (`file_cache_keeps`, `file_tier_prefers_direct`), mlock-failure notes, DirectFile worker pinning, macOS
   F_NOCACHE. maya's copy stopped at the original pair. Every fix landed twice or zero times.
2. **maya's DirectFile is unused in the main tree** (only tests/platform/direct_file_async.cpp builds it); the
   PLE reader that uses it is QFN-only (engines/qfn/src/ngram/ple_reader.cpp).
3. **granule_arena.hpp's four primitives vs strata address_range.hpp's four** - same mmap/VirtualAlloc calls,
   two code bases (granule_arena.hpp:175-215 vs address_range.hpp:25-62).
4. **VMM: seven wrappers** (glm_multi.cu, mm3_vmm, ling_vmm, ik2_vmm, ds4_elastic, ds4_peer_vmm, strata vmm) -
   differing entry lookup, Range semantics (grow-at-end vs unit-commit vs pool), error reporting (only strata's
   `vmm_last_error` names the failing call), HIP support (mm3 has none; ik2/ling/ds4/hy4/glm gate it behind FIVE
   CMake probes; strata detects at runtime).
5. **`hip_alloc_step` x4** (plus QFN's inline equivalent in vmm.cpp:319-321) with identical 2 MiB-floor logic
   and cross-referencing comments.
6. **Pin-alloc: no wrapper at all** - ds4/hy4/ik2/mm3/ling call cudaHostAlloc/cudaHostRegister directly (306
   comment-stripped occurrences between them) while GLM and QFN have PinnedArena twins of each other.
7. **Three cpulist parsers** (aux_cpus.hpp:52 strict, numa_cpus.cpp:16 lenient, ling_sys.hpp:208 lenient).
8. **Topology discovery x3** (ds4 `node_core_threads`, ling `detect_cpu_topology`, strata `aux_cpus::read_topology`),
   **affinity APIs x4** (ds4 single-CPU, strata pin_this_thread/pin_current_thread+sweep, ling node-set, mm3
   passthrough).
9. **drop-mapped-pages x4** (mm3 `drop_mapped` hardcoded 4096, ling `drop_copied_pages` sysconf+GetSystemInfo,
   ds4 `release_copied_cache` fd-keyed, strata `discard_range` MADV_DONTNEED-only).
10. **Direct-I/O policy split**: strata has measured cache-vs-direct rules; ling calibrates chunks at run time;
    DS4 remembers refusals per fd; hy4's spill file is buffered; GLM/maya's async pool is unused. One alignment
    constant (4096) is defined twice (`kDirectAlign`, `DirectFile::alignment()`).
11. **CPU pool twins** (src/kernels/cpu/pool.cpp 576 lines vs engines/qfn/src/kernels/cpu/pool.cpp 1502) have
    drifted into different engines with different threading APIs.
12. **RAM/commit readings x5** (mm3 `ram_avail` cgroup-walk, give_back `mem_available`+`cgroup_room`+PSI, ds4
    `ram_avail`+`commit`, strata `total_physical_memory`+mac_memory, ling `process_rss_bytes`+oomd probe).

## Suggested 1.4 handling (input for the shared platform layer)

One `platform/` library, header-only where the engines cannot link each other (the aux_cpus.hpp rule), compiled
once for all binaries; everything below it is runtime-detected - no SAGUARO_*_HIP_VMM-style CMake probes, no
gfx12_platform_defaults-style build-time platform switches.

- `platform::memory` - strata's superset copy (lock_resident[_ranges], unlock, mlock notes) + the PinnedArena
  pair merged into one granule-register/give-back API that the five raw-cudaHost* engines migrate onto.
- `platform::arena` - granule_arena's four primitives and strata address_range merged (reserve/commit/discard/
  release), with GranuleArena/VmmRoom-like pure arithmetic on top per engine's growth rule.
- `platform::direct_file` - the strata copy (worker pinning, macOS branch) as the one async unbuffered reader;
  DS4's refusal registry and ling's calibration/fallback become policies of it; one 4096 constant.
- `platform::threads` - strata's aux_cpus + numa_cpus + thread_name as the base; ds4/ling's topology readers and
  pin helpers folded in (one cpulist parser, one topology reader, one affinity API); the two CPU pools converge.
- `platform::vmm` - ONE wrapper (strata's vmm.cpp shape: runtime detection, chunk handles, last-error reporting),
  the seven Range/Pool classes reduced to growth policies over it; the five CMake HIP probes deleted.
- `platform::host` - the readings family: RAM avail/total (mm3's cgroup walk as the Linux one), commit limit,
  DXGI dedicated+shared (maya's dedicated.hpp + strata's gpu_shared_memory_budget), macOS (mac_memory), PSI/oomd/
  rotational probes, give_back policy.
- `platform::misc` - fatal_trace (already universal), env_switch/env_report/saguaro_env, idle_gate, commit_growth,
  read_stdin/seek_cur/read_small, mm3's populate_mapped + ds4's prefetch family as one populate/advise API.

Engine-private files that are NOT platform (stay with their engines): ling's LNGP/cal-store/plan_expert_slots,
hy4's pstream/ring arithmetic, the serve_wire headers, gfx12_prompt_defaults (becomes a runtime policy table).