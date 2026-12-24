# P4-SPLIT-MAP - the map for splitting `engines/qfn/src/program/generate.cpp` into the ARCH units

PLAN-p4-split-map deliverable 1 (+ deliverable 3, the state-struct list, section 4). **Analysis only - no engine code
moves in this job.** Base: `int-14b` (`8136ddd990`). Host: mortar. CPU only.

`generate.cpp` at this base is **31,410 lines**; `main()` is **3289-31410** (~28.1K lines, 396 named lambdas, 204
flags, ~320 `getenv`). ARCH's own count (31,038 lines, `main()` 3282-EOF, 438 lambdas) is an older base; every line
range here is **at this base** and is re-anchored by `tools/gen_region_map.py` (deliverable 2) as the file moves.

Read with: `ref/ARCH-saguaro.md` (the units, section 0 + 2 + 3 + 7 + 8), `ref/PLAN-migration.md` section P4,
`ref/DECISIONS.md` (D-017: P3 before P4), `ref/P3-JOBS.md` (the P3 jobs and the regions they edit - reconstructed,
see its source note).

---

## 1. What P4 is, and the rule the map obeys

P4 (PLAN-migration "P4 - QFN `main()` split into runtime units", 1.4.1, item 1): *DESIGN-1.4 step 4 aimed at the ARCH
units `sched/`, `conv/`, `spec/`, `sample/`, `serve/`; explicit state structs; one unit per commit; moves separate from
changes.* Comparable: `solo-loop-removal` moved ~1,400 lines with callers in 8.9 h; `main()` is ~27.7K lines in ~8
units. Exit: G0 per commit where flags are unchanged, else G1 + G3 per 3-4 commits; `main.cpp` ~100-200 lines;
Windows CI green; the Mac gated.

The map's binding rules, from PLAN-migration and ARCH 0:

- **One unit per commit; moves separate from changes.** A move is a move-only commit: the code lands byte-for-byte in
  its new unit, behaviour identical (G0 where flags are unchanged). A change (a new state struct, a renamed seam) is a
  separate commit after the move.
- **New code lands as libraries, called from `main()` until the split** (ARCH 0, PLAN-migration P3 item 14). P3's
  broker/claims/displace libraries are already under `runtime/`; P4 is their first consumer wiring. P4 moves only
  today's code, not P3's.
- **Moves touching a P3 region land AFTER that P3 job lands** (PLAN-p4-split-map deliverable 1). `ref/P3-JOBS.md`
  names the collisions; the move order (section 6) puts them last.
- **Dependencies point downward** (ARCH 0): `app/` > `serve/` > `sched/` > `conv/`/`spec/`/`sample/` > `model/`/
  `exec/`/`experts/`/`mem/` > `gpu/` > `platform/`; `config/`, `obs/`, `artifact/` are leaves. A move may not create a
  reverse edge (the layering lint, `tools/arch/deps.py`, fails it).

## 2. The target units (ARCH 0)

| Unit | Owns (ARCH 0 / 2 / 3 / 7 / 8) | P4 step 4 target? |
|---|---|---|
| `app/` | `main.cpp` ~100-200 lines: the composition root (parse, wire, run, shut down) | yes (the residue) |
| `serve/` (engine) | EngineServer: codec, handshake, command queue, event writer; the line protocol (ARCH 1, 1.2) | **yes** |
| `sched/` | Scheduler: ranks, admission (rows + claims), StepPolicy (shares), ReadPipeline, displacement; the "sched" thread; the step loop (ARCH 2.1, 2.2, 7) | **yes** |
| `conv/` | ConversationStore: records + lifecycle FSM, PrefixIndex (continuation identity), tiers, writer/preload; checkpoints, park/restore, state copy (ARCH 10) | **yes** |
| `spec/` | Drafters + Controller (MTP, DSpark, DFlash, lookup, suffix); draft policy (ARCH 8) | **yes** |
| `sample/` | Sampler + Verify (exact methods) + counter RNG; the logits window + head (ARCH 3.1, 8) | **yes** |
| `turbo/` | Turbo registry: `enabled(Feature, SeqView)`, the level (ARCH 8.1, D-034) | yes (leaf) |
| `model/` | Model interface, ModelSpec, registry; weight bind, geometry, head (ARCH 3) | later wave |
| `exec/` | ParallelPlan, Stage, Comm, CPU lane; layer split, stage threads (ARCH 6) | later wave |
| `experts/` | ExpertResidency: VRAM cache, RAM tier, file tier, peer; adaptive tier; per-rank counters (ARCH 0, SCHED-7) | later wave |
| `mem/` | Ledger, Planner, Broker, Loans, DeviceArena (VMM/pointer table), HostArena; give-way, vision loan (ARCH 5) | later wave |
| `gpu/` | Backend: Device/Stream/Event/Graph/kernel registry over CUDA/HIP, Metal (ARCH 14) | later wave |
| `platform/` | host probe, NUMA, direct I/O, mmap, page locking, threads (ARCH 0) | leaf |
| `config/` | typed settings, the tuning tables, the env-switch classification (ARCH 4, D-005) | leaf |
| `obs/` | observability: telemetry, metrics, stat lines, stall report (ARCH 13) | leaf |
| `artifact/` | one pack container + reader (ARCH 11) | leaf |

P4 step 4 names five (`sched/`, `conv/`, `spec/`, `sample/`, `serve/`) plus the `app/` residue. The map still assigns
**every** region to its final ARCH unit, because the split is only clean if each lambda has one home; the support
units (`model/`, `exec/`, `experts/`, `mem/`, `gpu/`, `platform/`, `config/`, `obs/`, `turbo/`) are the later waves
and the leaves.

## 3. How to read the region map

- A **region** is one function, one named-lambda block, or one contiguous block with a single responsibility. Its
  **anchor** is its function/lambda name or a marker comment - the string `tools/gen_region_map.py` re-finds as
  generate.cpp moves.
- **Range** is at this base. Where a region is "anchor .. next anchor", the end is exclusive-ish; re-anchor before
  trusting it.
- **State** names what the region reads/writes: `Options o` fields, the shared structs (section 4), file-scope
  globals, lambda captures. `[&]` everywhere means "everything in main() is in scope" - the map calls out the fields
  each region actually touches.
- **Callers/callees** are the cross-unit edges (the edges the layering lint will police after the move).
- **P3** names the P3 job that edits the same region now (`ref/P3-JOBS.md`), or `-`.

## 4. The explicit state structs P4 needs (deliverable 3)

The shared mutable state first. Each is a candidate for an explicit struct that a unit owns; today most are
`main()`-local aggregates captured by `[&]` or file-scope globals. "Owner" is the unit that will own the struct after
the split; "split" notes whether P4 must break it into per-unit pieces (the big ones).

### 4.1 Shared mutable state (own these first)

| Struct / state | Range (this base) | Fields (abridged) | Today's home | Owner after P4 | Split? |
|---|---|---|---|---|---|
| `Options o` (region R85, moved by M1) | 684-1114 (~430 lines, ~200 fields) | pack, tokens, max_new, max_context, greedy/seed/top_k/top_p/temperature, rope_*, native_*, ple_*, kv_*, dump_*, pool_*, split/layer-split, expert-cache, session, serve, turbo, batch, draft | `main()` local | `config/` (typed `Settings`/`ModelConfig` seed) + `app/` (the CLI parse) | yes: split into `config::Settings` (typed, validated) from `app::CliFlags`; the ~320 `getenv` reads move to `config/` (P6 classifies the names) |
| `GpuStage` | 1954-1977 | dev, lb/le, pcie_frac, link_gbps, `WeightTable wt`, `NativeDense`, `NativeHead head`, `SessionState ss`, stream, `ExpertCache cache`, profile, d_res/d_ram/d_skip_usage/d_turbo_stats, `Verifier ver`/`ver_b`, `Prefill sp`, adapt stream/ev/live, mrope | file scope (anon ns) | `model/` (wt/dense/head/ss/sp) + `experts/` (cache/profile/d_res/d_ram) + `exec/` (stream/ver/adapt) | **yes - the biggest**: one struct today spans four units; P4 splits it into `model::Stage`, `experts::StageResidency`, `exec::StageExec` |
| `BSlot` | 16611-16665 | active/stop, x, draft[]/n_draft, p, produced/max_new, t0, `ids`+cached/cvec/img/imgs, `checks` (ConvCheckpoint[]), partial/tainted, lane_* (fast lane), adm_* (admission timing), cache0/look0/draft_acc/draft_off, `Turbo turbo` | `main()` local (serve scope) | `conv/` (the conversation record: ids/checks/imgs/turbo) + `sched/` (the row: active/stop/x/p/produced/draft) | **yes**: split into `conv::Record` + `sched::Row`; today one struct is both the conversation's cache and the scheduler's row |
| `strata::core::SessionState ss` (+ `bslot_ss`) | 5403 (solo), 7077 (`bslot_ss`) | K/V, GDN, indexer, turbo_drop/turbo_skip, block | `strata::core` (library) | `conv/` (conversation state) over `model/` | no (already a library type); P4 moves the glue that fills/copies it |
| `StageServe` | 1808-1905 | pool, vers[], drives[], cores, host_works, tasks, stop/serving/waiting, ready, mu/cv/th, group | file scope (anon ns) | `exec/` (the CPU-lane serve thread) | no |
| `StagePools` | 1906-1953 | stages[] (the stages sharing the engine's pool) | file scope | `exec/` | no |
| `Drive` / `SplitDrive` | 1639-1705 / 1706-1806 | jobs, host_res, pool, stage, split state | file scope | `exec/` (CPU-lane drive) | no |
| `StdinShared` | 15689-15709 | stop_req, mu/cv, lines, eof, vlen_cmd/vlen_extra_b (vision lend), sdir, prefetch | `main()` local (serve scope) | `serve/` (the command queue + the stdin reader thread) | no |
| `CheckpointPool` | 2573-2615 | on/cap, free_ (recycled `ConvCheckpoint`), marks | file scope (anon ns) | `conv/` | no |
| `Turbo` | 1527-1531 | drop, skip | file scope | `turbo/` (the per-row level; `turbo::enabled` reads it) | no |
| `MemSample` | 1987-~2040 | a host-memory reading (RSS/available/pinned) | file scope | `platform/` (host probe) / `mem/` | no |
| adaptive-residency state (serve scope) | host_res 10312, profile 5911, heat 14816, pending 14831, astate 15313, aswaps 15314 | residency table, learned profile, heat, in-flight swaps, the swap state machine | `main()` local | `experts/` (ExpertResidency) | yes: bundle into `experts::ResidencyState` |
| `xcache` (`strata::core::ExpertCache`) | 8648 | the primary card's VRAM expert cache | `main()` local | `experts/` | no (library type) |
| `stages` (`vector<unique_ptr<GpuStage>>`) | 5794 | the per-GPU stages | `main()` local | `exec/` / `model/` | with GpuStage |

### 4.2 File-scope globals (own or dissolve these)

| Global | Range | What | Owner after P4 |
|---|---|---|---|
| `g_turbo_res` | 1563 | the device residency table the skip reads is live | `turbo/` (a `turbo::enabled` input) |
| `g_turbo_ssd` | 1567 | the RAM-layout fact for skip=ssd | `turbo/` + `experts/` |
| `g_turbo_skip_live` / `g_turbo_skip_dirty` | 1574-1575 | anything routing with a skip bar now; the fold gate | `turbo/` (counted by `sched/`, folded by `experts/`) |
| `g_req_vram_free_mib` | 2204 | the last request's free-VRAM reading | `mem/` / `obs/` |
| `kVramSafeMib` | 2207 | the safe VRAM floor | `mem/` |
| `g_last_h2d_gbps` | 2856 | the last PCIe probe reading | `platform/` |
| `g_warm_thr` / `g_warm_join` | 3023-3024 | the warm-up thread + its joiner | `platform/` (threads) / `gpu/` |
| `g_vl_slot_backed` | 3258 | per-slot vision-loan-backed bytes (atomic[64]) | `mem/` (the vision loan) - P3-vision-loan-engine |
| `g_host_mu` | (host-pressure scope) | the host-pressure mutex | `mem/` / `platform/` - P3-foreign-pressure |

### 4.3 The seams ARCH 3 already names (the model interface's today-form)

These lambdas are the model plug-in's seams today; P4 moves them toward `model/` (and the step/admission parts toward
`sched/`). ARCH line cites are the older base; this base in brackets:

| Seam | ARCH cite | This base | Target |
|---|---|---|---|
| `stage_prefill` | G:20597 | 20945 | `model/` (prefill) + `sched/` (ReadPipeline) |
| `pump` | G:19204 | 19558 | `sched/` (the step loop) |
| `regroup` | G:19127 | 19482 | `sched/` (decode groups) |
| `copy_to_slot` | G:18271 | 18619 | `conv/` (state copy) - P3-grow-path |
| `copy_from_slot` | G:18317 | 18672 | `conv/` (state copy) - P3-grow-path |
| `persist_slot` | G:19596 | 19947 | `conv/` (persist) |
| `slot_admit_fit` | G:18108 | 18451 | `sched/` (admission/memory) - P3-grow-path |

## 5. The region map

Ranges at this base. "P3" = the job editing the same region now (`ref/P3-JOBS.md`). Units per section 2.
Region ids R85-R91 were added by the review's F1 fix to close the coverage gaps; they sit in their range's
section table, out of id order, and the tool's MANIFEST and its test's pin carry them too.

### 5.0 File header

| ID | Range | Anchor | Unit | State | Callers/callees | P3 |
|---|---|---|---|---|---|---|
| R01 | 1-240 | includes + `strata::metal_engine` fwd decls (6-10, 206) | platform/ (dissolves) | - | every unit includes its own after the split; the Metal fwd decls -> `gpu/` (Metal) | - |

### 5.A Anonymous-namespace helpers (241-3288)

| ID | Range | Anchor | Unit | State | Callers/callees | P3 |
|---|---|---|---|---|---|---|
| R02 | 241-254 | `under_wddm` (245) | gpu/ | static `dxg` | load path (WDDM pin cap) | - |
| R03 | 255-267 | `vram_free_note` (255) | mem/ | `cudaMemGetInfo` | alloc-failure messages | - |
| R04 | 268-283 | `df2_vram_note` (272) | spec/ | `geo::kQwen4` | DFlash2 drafter setup error | - |
| R05 | 284-460 | `host_vram_main_env`, `elastic_slots_mode/give/idle`, `elastic_slots_env`, `elastic_idle_seconds/fast`, `mtp_reserve_plan_env`, `pipe_byield_nodrain_env`, `admit_merge_first_env`, `ckpt_pool_env`, `ckpt_threads_env`, `slot_grid_buckets_env`, `session_max_ckpt_count`, `slot_ckpt_move_env`, `slot_copy_batchsync_env` | config/ | read-once `static` env caches | elastic slots (sched/mem), MTP reserve (spec), checkpoint pool (conv) | grow-path (elastic slots), line-protocol (byield) |
| R06 | 458-525 | `pin_blobs_on`, `adapt_copy_h2d`, `pin_blobs`, `unpin_blobs` | mem/ | pinned blob vectors | load path, adaptive tier | - |
| R07 | 542-562 | `metal_vram_parts` (549), `pipe_dbg_env` (636 is below - Metal only here) | gpu/ (Metal) | the process Ledger's owner rows (MU-1: the window_vram_parts seam it replaced is deleted) | Metal load | - |
| R08 | 573-683 | `BatchStallWatch` (573), `BatchStallPhase` (603), `SwapHome` (630) | obs/ + exec/ | stall scopes; SwapHome's `cache` ptr | the serve loop's stall watchdog; stage swaps | - |
| R85 | 684-1114 | `Options` (684) | config/ + app/ | `Options o`: all ~200 fields - the file's central shared state (4.1's first row), read by nearly every region | every unit reads `o.*` after the split; `apply_repeatable` (R09) maps Options to the pure decision's view; `app/`'s CLI parse fills it | - |
| R09 | 1115-1165 | `apply_repeatable` (1125), with its doc-comment block (1116-1124) | config/ | `Options o` | bl33 --repeatable; gates many env reads | - |
| R10 | 1166-1506 | `usage` (1166) | app/ | - | `--help` | - |
| R11 | 1507-1526 | `chain_tail` (1507), `extra_sources_reset/append` (1516/1519) | spec/ | suffix drafter; extra sources | draft chain | - |
| R12 | 1527-1616 | `Turbo` (1527), `turbo_key/turbo_repick_on/turbo_drop_of/turbo_skip_of` (1532-1616) | turbo/ | `Turbo`, g_turbo_* | slot_turbo, the router bar | - |
| R13 | 1617-1636 | `parse_i64_list` (1617) | config/ | - | flag parsing | - |
| R14 | 1637-1806 | the `StageServe` fwd decl (1637) + the Drive comment (1638), `Drive` (1639), `SplitDrive` (1706) | exec/ | jobs, host_res, pool, stage | CPU-lane drive | - |
| R15 | 1651-1798 | `drive_pool`, `drive_pool_multi`, `drive_fold`, `drive_sync`, `drive_pool_stage`, `drive_pool_split` (1651-1798) | exec/ | Drive, expert jobs | the CPU-lane pool serve | - |
| R16 | 1807-1953 | `StageServe` (1808), `StagePools` (1906) | exec/ | pool, vers, drives, cores, thread | the stage serve threads | - |
| R17 | 1954-1977 | `GpuStage` (1954; the struct closes at 1977 - the review's N1: 1978-1986 was swallowed by the stated end) | model/+experts/+exec (split) | see 4.1 | the per-GPU stages | - |
| R18 | 1978-2042 | `ram_note` (1981, host-memory telemetry - the review's N1: it belonged to no region; platform/ beside the MemSample it reads), `MemSample` (1987), `mem_sample` (1990) | platform/ | host-memory reading | RAM guard, pressure | foreign-pressure |
| R19 | 2043-2203 | `file_tier_activity` (2043), `disk_wait_thread_count` (2090), `stage_text` (2108), `on_rotational_disk` (2123), `disk_wait_threads` (2143), `drive_read_gbps` (2174), `launch_blocking` (2193) | platform/ | disk/IO probes | the file expert tier, read pacing | - |
| R20 | 2204-2266 | `g_req_vram_free_mib` (2204), `kVramSafeMib` (2207) | mem/ | atomic VRAM free | the serve VRAM beat, alloc floor | foreign-pressure |
| R21 | 2209-2387 | `stall_report` (2209), `mem_mark` (2267), `adapt_nowait/lag/overlap/evict_sync` (2286-2333), `res_check` (2333), `res_patch_pairs` (2356), `res_pairs_alloc` (2368) | obs/ + experts/ | stall report; residency check | the watchdog; the residency table | - |
| R22 | 2388-2615 | `JobThread` (2388), `fnv1a` (2481), `conv_state_sizes` (2489), `ConvStreams` (2500), `ConvSyncScope` (2514), `checkpoint_save/restore` (2533/2551), `ConvCheckpoint` (2479), `CheckpointPool` (2573) | conv/ | checkpoints, conv streams | park/restore, persist | grow-path |
| R23 | 2616-3022 | `StageThreads` (2616) | exec/ | stage worker threads | the CPU lane, stage serve | - |
| R24 | 2690-2773 | `load_control_vectors` (2690) | model/ | control vectors | load | - |
| R25 | 2774-3078 | `pcie_auto_split_ok` (2774), `pcie_fast_link_enabled` (2787), `g_last_h2d_gbps` (2856), `probe_pcie_h2d_gbps` (2857), `pcie_frac_for_gbps` (2921), `measure_pool_affinity` (2940), `g_warm_thr`/`g_warm_join` (3023-3024, the HIP warm-up thread's globals - cited under R26 before the review's N4; 3023 is inside THIS range), `PcieAuto` (3036) | platform/ + exec/ | PCIe probes, pool affinity, the warm-thread globals | the split search, the pool layout | - |
| R26 | 3079-3288 | `ple_direct_rows_per_s` (3079), `prime_hw_queues` (3113), `batch_graph_layouts` (3169), `wide_window_cap` (3186), `vram_short` (3192), `device_poisoned` (3208), `arena_malloc_wait` (3223), `saguaro_ring_trace` (3267), `saguaro_fatal_trace` (3273) | gpu/ + platform/ + obs/ | device state, traces | load, the fatal paths, telemetry | unloaded-wait (device_poisoned) |

### 5.B main() startup + flags + load (3289-8647)

| ID | Range | Anchor | Unit | State | Callers/callees | P3 |
|---|---|---|---|---|---|---|
| R27 | 3289-3850 | main start: log-async (3291), build stamp (3342), kernel preload (3359), `--gpu` (3373), stdout fd swap (3833) | app/ + serve/ + gpu/ | `Options o`, the log queues | the protocol fd (serve), the stamp (app) | - |
| R28 | 3850-5600 | flag resolution: layer split (4045), primary device (4034), prefill (3933), `pcie_balance` (4757), `add_foreign` (5009), `card0` (5235), `why_text` (5263) | config/ + exec/ | `Options o`, device lists | the split search, the caches | - |
| R29 | 5600-6072 | `take` (5636, the PLE hash constants read from the model file - cited under R28 before the review's N4; 5636 is inside THIS range), `load_stage_weights` (5796), stage carving begins | model/ | `GpuStage wt/dense/head`, `ss` | bind, the split search | - |
| R30 | 6073-6700 | the split search: `gdn_snapshot_bytes` (6073, cited under R29 before the review's N4; it is this region's first line), `carve_bytes` (6091), `stage_room` (6117), `stage_left` (6135), `cost` (6226), `predict` (6237), `stage_max` (6289), `chunk_bytes` (6308), `can_start` (6342), `slots_est_of` (6344), `fit_one` (6350), `all_fit` (6355), `room_mib` (6373), `parts_of` (6403), `consider` (6420), `proportional` (6441), `search` (6452), `range_hold` (6487), `fmt` (6562), `split_diagnosis` (6616), `stage_of` (6696) | exec/ | `GpuStage` rooms, `Options o` | the layer-split plan (ParallelPlan) | - |
| R86 | 6701-6824 | post-split stage setup: the profile ranking (6701-6718), `--layer-split auto`'s stage-weight trim (6719-6745), the NUMA placement - `SAGUARO_NUMA_PLACE`/`NUMA_CARD`/`PARK_NUMA` (6746-6824) | exec/ + platform/ (+ experts/ profile, model/ weights) | `profile`/`profile_all`, the stages' weights, this thread's NUMA mask | the split search's output made real; the arena's first touch; every later thread inherits the mask | - |
| R87 | 6825-7013 | the sessions' sizing: CUDA0's + each stage's session carved to its layer range (6825-6989), the qsa elastic reset + the batch/MTP env resolution (6991-7013) | model/ + sched/ + config/ | `stages`' sessions (`session_init`/`session_bytes`), `Options o`'s batch knobs, the env reads | the ReadPipeline's sessions; feeds `batch_groups_for` (R31) | - |
| R31 | 7014-7200 | `batch_groups_for` (7014), `slots_in_windows` (7064), `slot_drop` (7172), `bslot_ss` (7077) | sched/ + conv/ | batch groups, `bslot_ss` | admission, the slot sessions | - |
| R32 | 7201-7800 | the slot-budget / give-order / solo-mode / MTP / fast-lane resolution (7201-7391), `fast_lane_max` (7392), `mtp_pass_idle` (7482), `solo_host_fit` (7642), `back_whole` (7722), `solo_host_fit_r` (7751), `solo_backed_cells` (7759), `solo_host_trim` (7768), `solo_vram_fit` (7737 field / 17795 lambda) | conv/ + spec/ + mem/ + sched/ | the slot budget, `give_order`, the solo session, MTP | the solo path, the VRAM fit, the give-way's knobs | **delete-solo** (solo_vram_fit), grow-path |
| R88 | 7801-7844 | the logits buffer's allocation + the prefill-head alias binding + the additional contexts (7833-7843) | sample/ + model/ + gpu/ | `d_logits`, `prefill_head_alias_bound`, `native_head`, the remote contexts | the head + sampling; the drafter's window; the remote caches | - |
| R89 | 7845-8525 | the CPU expert pool + the resident arena + the pleauto tier decision (`pleauto::decide`/`rebuild`) + the pinning (`SAGUARO_PIN_BY_NEED`) + the parallel load (`node_of`) | experts/ + platform/ | the arena, the tier's RAM/direct split, the pinned share, each card's NUMA node | the expert loads; the tier's decision; the pool's serve | - |
| R90 | 8526-8647 | `HostReliefScope` (8526) + R4's slot storage (8557) + `back_whole` (8590) + the VRAM report (8636-8647) | mem/ + conv/ + obs/ | the host relief, the slot storage, the sessions' elastic state, the device notes | the cache's sizing; the state copy; the VRAM line | - |

### 5.C Expert cache + head + K/V + prompt path (8600-13300)

| ID | Range | Anchor | Unit | State | Callers/callees | P3 |
|---|---|---|---|---|---|---|
| R33 | 8648-9700 | `xcache` (8648), `shrink_to` (9084), `cache_bytes` (9114), `read_batch` (9238), `fill_sized` (9367), `fill_stage` (9454), `helper_holds` (9668) | experts/ | `xcache`, the VRAM fill, the helper caches | the VRAM fill, the lend | - |
| R91 | 9701-9844 | the router copy + the lookahead drafter's setup (`SAGUARO_LOOKAHEAD_K`, 9705-9712) + the expert-cache hit path (R4.2c, 9722) + the routing trace / per-stage timing (9771-9794) + the GDN internals note | spec/ + experts/ + model/ | `lookahead`, the routers, the hit path, the trace/timing files | the drafter; the cache's hits; the stats lines | - |
| R34 | 9845-10515 | the graphs' section comment + the capture re-capture (9845-9864), `graphs_stale` (9865), `run_head` (9917), `put_input` (9943), `res_put` (10316), `host_res` (10312), `token_graphs_stale` (10408), the per-token term accumulators (10423), the pinned share (10506-10515) | sample/ + model/ + experts/ + obs/ | `d_logits`, the head, graphs, residency, the --stats accumulators | the head + sampling, the decode, the stats lines | - |
| R35 | 10516-10857 | the bytes->slots comment (10516-10517), `slots_from_bytes` (10518), `bytes_from_slots` (10531), `lend_slots` (10537), `request_chunk` (10542), `equal_chunk` (10565), `planned_chunk` (10574), `biggest_chunk` (10648), `plan_lend` (10657), `old_rule` (10660), `room_of` (10699), `scan` (10705), `host_plan_chunk` (10749), `add` (10786) | mem/ + sched/ | chunk/lend planning | the prompt lend, the chunk plan | - |
| R36 | 10858-11096 | `kvg_start` (10858), `kvg_ensure` (10876), `heat` (10898), `freeable` (10904), `kvg_trim` (11003) | mem/ + conv/ | the elastic K/V, the cache heat | the K/V grow, the slot fit | **grow-path** (kvg_ensure) |
| R37 | 11097-11921 | `adapt_async_off` (11097), `decide_split_ring` (11123), `share_default_ok` (11417), `cache_slots_for` (11592), `part_slots` (11596), `part_bytes` (11600), `fits_one` (11625), `fits` (11631), `ring_room` (11652), `old_pick` (11672), `scan` (11682), `probe` (11691) | experts/ | the split ring, the cache slots | the adaptive tier, the ring pick | - |
| R38 | 11922-12196 | `prompt_pool_of` (11922), `init_prompt_paths` (11923), `own_fits` (11963) | sched/ | the prompt pools | the ReadPipeline | - |
| R39 | 12197-12700 | `ram_upload` (12197), `fold_skip_usage` (12247), `turbo_take` (12290), `stage_ver` (12314), `pcie_num_of` (12317), `stage_ver_p` (12328), `stage_dev` (12353), `p2p_ok` (12355), `p2p_handoff` (12364) | model/ + turbo/ + exec/ | the RAM upload, turbo, stage versions, P2P | load, the router, peer experts | - |
| R40 | 12701-13100 | `free_slot_mtp_rows` (12701), `pl_prepare` (12869), `pl_drain` (12891), `adopt_msg_tail` (12960), `drop` (12966), `env_num` (12999) | spec/ + sched/ | MTP rows, the prefill pipeline | the MTP drafter, admission | - |

### 5.D Conversation / checkpoint state (13100-15680)

| ID | Range | Anchor | Unit | State | Callers/callees | P3 |
|---|---|---|---|---|---|---|
| R41 | 13101-13315 | the `sdir` / `model_fp` / `config_fp` declarations (13101-13107), `session_identity` (13108), `ckpt_use` (13227), `park_ss` (13265), `park_draft` (13271), `disk_checks_of` (13285), `state_of` (13297) | conv/ + spec/ | session identity, checkpoints, park state | the slot's conversation, the drafter | grow-path |
| R42 | 13316-14101 | `admit` (13316), `spill_from` (13334), `state_keep` (13479), `state_key/run_print/print/note/check` (13489-13581), `turn_capture` (13581), `keep_of` (13657), `spill_current` (13717), `park_body` (13727), `spill` (13731), `draft_of` (13787), the retained-K/V reuse + the park's capture adoption + the RAM-gate admission pass (13801-14101): `admit` (13908), `refuse_ram` (13916), `say_evicted` (13928), `admit_room` (13933) | conv/ + sched/ + spec/ | the conversation state, spill/park, the draft | admission, park, the drafter | grow-path (admit) |
| R43 | 14102-14260 | `live_from_checks` (14102), `park_current` (14126), `pp_host_point` (14160), `pp_stage_ms` (14168), `pp_running_ms` (14169), `pp_run_begin/end` (14176/14180), `rhb_print` (14216), `rhb_solo` (14228), `rhb_solo_piece` (14239) | conv/ + serve/ + obs/ | park state, read-beat lines | the read-beat protocol, the server | line-protocol (RHB) |
| R44 | 14259-14531 | `nonfinite_hit` (14259), `imgs_below` (14271), `gpu_sync_ok` (14297), `main_writers` (14306), `checkpoint_at` (14313) with its save/evict body (14401-14531) | conv/ + gpu/ | non-finite logits, writers, checkpoints | the state drop, the save | - |
| R45 | 14532-15092 | the `SAGUARO_SPLIT_MTP_BATCH` preamble (14532-14536), `prompt_draft_kv` (14537), `env_i` (14686), `pcie_auto_step` (14786), `num_of` (14799), `res_upload` (14904), `lazy_land` (14926), `apply_pending` (14959), `res_sync` (15022) | spec/ + mem/ + experts/ | the draft K/V, the residency upload | the drafter, the residency | - |
| R46 | 15093-15683 | `adapt` (15093), `home_of` (15130), `a_env/due/mark/pick/back/from/in_one/choose/copy_in/post_batch/stage_in/in/ready/gap/picked` (15330-15521), `adapt_tick` (15521), `adapt_quiesce` (15656), `save_profile` (15667) | experts/ | the adaptive tier state machine (heat, pending, astate, aswaps) | the expert swap rounds | - |

### 5.E Serve scope: line protocol + slot state + give-way (15684-19480)

| ID | Range | Anchor | Unit | State | Callers/callees | P3 |
|---|---|---|---|---|---|---|
| R47 | 15684-15900 | `StdinShared` (15689), the stdin reader thread + `getline_fd` (15724), `next_line` (15790), `tr` (15822) | serve/ | StdinShared, the lines queue | the command queue, STOP/VLEND/VRECLAIM | line-protocol, vision-loan |
| R48 | 15901-16272 | `env_on` (15901), `vram_line` (16036), `mtp_on` (16080), `slot_state` (16089), `sample` (16144) | serve/ + mem/ + spec/ + sample/ | the VRAM line, MTP, the slot state, batch sampling | the VRAM beat, the sampler | - |
| R49 | 16273-16490 | `vl_mapped` (16273), `vl_mtp_on` (16277), `vl_slotf` (16284), `vl_add` (16291), `vl_split` (16330), `relend` (16476), `fits` (16480) | mem/ (vision loan) | `g_vl_slot_backed`, the lend | the vision lend, the encode | **vision-loan-engine** |
| R50 | 16490-16708 | `vram_command` (16490), `slot_turbo` (16672), `adm_first` (16693) | serve/ + turbo/ + sched/ | the VRAM command, the slot turbo, admission | POST /v1/vram, the router bar | - |
| R51 | 16611-16670 | `BSlot` (16611), `bs` (16666), `slot_skip_live` (16670) | conv/ + sched/ (split) | see 4.1 | the slot runtime | grow-path |
| R52 | 16709-16974 | `bdone_stats` (16709), `bdone_say` (16734), `batch_stat_line` (16763), `report_batch_window` (16844), `plan_slot` (16864), `plan_round` (16905), `learn_round` (16922), `try_next_line` (16926) | obs/ + sched/ + serve/ | batch telemetry, the slot plan, the line reader | the stat lines, the serve loop | - |
| R53 | 16975-17340 | `direct_slot_copy` (16975), `sync_all` (16978), `failed` (16988), `eslot_dev` (17028), `slot_mem_note` (17030), `kmem_note` (17301), `budget_keep` (17336) | mem/ + obs/ + conv/ | the slot memory notes, the budget | the memory lines | - |
| R54 | 17341-17663 | the loan-reach comment (17341), `give_top` (17342), `give_upload` (17347), `give_body` (17364), `freeable` (17377), `heat` (17386), `give` (17479), `fresh_room` (17486), `rest_candidate` (17506), `rest_one` (17517), `slot_wake` (17531), `give_parallel` (17553), `take_back` (17593) with its give-guard loans/regions + slot-budget take-back body (17601-17663) | mem/ (Broker/give-way) | `give_floor` 17084, the cache, the heat | the give-way table | **grow-path, foreign-pressure** |
| R55 | 17664-17940 | the `SAGUARO_XCACHE_VERIFY` preamble (17664-17668), `xcache_verify` (17669), `slot_fit` (17740), `fits` (17752), `slots_low_water` (17885), `free_to_driver` (17904) | experts/ + sched/ | the cache verify, the slot fit | the slot admission fit | **grow-path** (17739-18625) |
| R56 | 17941-18450 | the `env_mib` helper + the VRAM-floor constants + the give-way/vlen setup comment (17941-18020), `vlen_consume` (18021), `floor_of` (18054), `vram_floor` (18064), `giveway_step` (18096), `vlen_tick` (18182), `kv_window_step` (18267), `slot_follow_cells` (18320), `slot_residency_restart` (18328), `elastic_idle` (18346), `give_tail` (18439) | mem/ + conv/ | the give-way step, the K/V window, elastic idle | the grow path, the elastic slots | **grow-path, vision-loan, line-protocol** |
| R57 | 18451-18620 | `slot_admit_fit` (18451), `slot_end` (18547), `slot_grow_or_end` (18582) | sched/ | the admission fit, the grow-or-end | admission, the grow path | **grow-path** (ARCH seam) |
| R58 | 18619-18771 | `copy_to_slot` (18619), `copy_from_slot` (18672), `copy_slot_into` (18729) | conv/ | the state copy | the slot state copy | **grow-path** (ARCH seam) |
| R59 | 18772-18872 | `yarn_fit` (18772), `yarn_move` (18789), `scale` (18804), `slot_yarn` (18835) | conv/ + model/ | the YaRN K/V rows | the K/V yarn | grow-path (slot_yarn) |
| R60 | 18873-19481 | `stage_verifier` (18873), `gm` (19041), `adapt_land` (19050), `fl_dump_first` (19085), `fl_verdict` (19108), `pm_verdict` (19188), `pm_collect` (19422) | sample/ + experts/ + spec/ | the verifier, the fold verdicts | verify, the adaptive fold | - |

### 5.F Decode groups + pump + persist (19482-20720)

| ID | Range | Anchor | Unit | State | Callers/callees | P3 |
|---|---|---|---|---|---|---|
| R61 | 19482-19557 | `regroup` (19482), `landed` (19493), `group_active` (19514), `end_slots_vram` (19535) | sched/ | the decode groups | the step loop | **grow-path** (end_slots_vram) |
| R62 | 19558-19895 | `pump` (19558), `lane_in` (19718), `pipe_drain` (19888) | sched/ | the decode groups, the lane, the pipe | the step loop (ARCH pump) | - |
| R63 | 19896-19946 | `decode_turn` (19896), `add_main_streams` (19928) | sched/ | the decode turn | the serve loop | - |
| R64 | 19947-20153 | `persist_slot` (19947), `takeover_save/restore/land/tick` (20031-20149) | conv/ | the persist, the takeover | the save/restore | grow-path |
| R65 | 20154-20482 | `launch` (20154), `refill_issue/wait/one/refill/refill_lazy` (20340-20429) | experts/ + exec/ | the refill | the expert refill | - |
| R66 | 20483-20720 | `lend_want` (20483), `stage_covers` (20497), `lend` (20509) | mem/ (loans) | the lend | the prompt lend | vision-loan |

### 5.G Admission line protocol (20721-24590)

| ID | Range | Anchor | Unit | State | Callers/callees | P3 |
|---|---|---|---|---|---|---|
| R67 | 20721-20944 | `cy_yield_line` (20721), `adm_parse` (20741), `adm_decide` (20819), `pre` (20827), `adm_take` (20865), `adm_bstop` (20881), `adm_lines` (20890), `read_share_set` (20910), `adm_lend_covers` (20925), `lent_reaches` (20937) | serve/ + sched/ | the BGEN/admission lines | the line protocol, admission | line-protocol |
| R68 | 20945-20977 | `stage_prefill` (20945), `stage_ss` (20946), `stage_stream` (20947), `stage_writers` (20962) | model/ + sched/ | the prefill, the stage state | the ReadPipeline (ARCH stage_prefill) | - |
| R69 | 20978-21668 | `adm_loan` (20978), `adm_host_point` (21098), `adm_stage_ms` (21106), `rhb_slot` (21109), `slot_grid_settle` (21143), `keep_stopped_read` (21200), `adm_keep_checkpoints` (21237), `bra_kept` (21265), `adm_find_short` (21306), `adm_deepest_slot` (21326), `adm_held` (21355), `pre` (21359), `restore_tight` (21384), `adm_saved` (21420), `slot_restore` (21471), `give_back` (21477), `part` (21490), `draft` (21493), `adm_seat` (21579), `adm_load_images` (21602) | sched/ + conv/ + spec/ + serve/ | the admission, the restore, the draft, the loan | admission, the read-beat, the drafter | grow-path, vision-loan, line-protocol |
| R70 | 21669-22158 | `adm_prepare` (21669), `refuse` (21678), `no_room` (21684), `pre` (21700), `note` (21710), `adm_source` (21719), `mrope_back_to_identity` (21915), `adm_read` (21933) | sched/ + model/ + serve/ | the admission prepare/read, the refusal | admission, the read | **delete-solo** (refusal texts) |
| R71 | 22159-22511 | `sync_stages` (22159), `read` (22170), `run` (22214), `deeper` (22347) | sched/ | the stage sync, the read/run | the ReadPipeline | - |
| R72 | 22512-22757 | `br_env_ms` (22512), `fl_take` (22526), `pre` (22542), `adm_multi_run` (22654) | serve/ + sched/ | the read-beat, the multi-admission | the serve loop | line-protocol |
| R73 | 22758-23601 | `ms` (22758), the read-beat gate + `GateOff` (22807) + the loan sizing + the piece cap (22758-22905), `take` (22906), `make_piece` (22995), `queue_pieces` (23108), `finish` (23163), `at` (23283), `cy_done` (23331) | sched/ + serve/ | the piece queue, the read-beat gate, the loan | the admission run | - |
| R74 | 23602-23860 | `adm_run` (23602), `take` (23720) | sched/ | the admission run | the serve loop | grow-path |
| R75 | 23861-24592 | `ram_pressure_tick` (23861), `park_tick` (23951), `turn_tick` (24199), `kv_fingerprint` (24232), `kv_print_take/check` (24263/24273), `kv_verify_tick` (24287), `eidle_tick` (24304) | mem/ + conv/ + sched/ | the pressure/park/turn/K/V ticks | the serve loop's ticks | **foreign-pressure** (ram_pressure_tick), grow-path (eidle) |

### 5.H The main serve loop (24593-25385)

| ID | Range | Anchor | Unit | State | Callers/callees | P3 |
|---|---|---|---|---|---|---|
| R76 | 24593-25385 | the main `for(;;)` (24593): `try_next_line` (24657), `decode_turn` (24662), `adm_run` (24650/24854), `refuse` (24875), `moving` (24884), `blocking` (24891), `draft_of` (24903), `solo_draft` (24908), `state_of` (24946), `admit` (24978) | serve/ + sched/ | the line, the slot state, the dispatch | the command queue, admission, decode | **delete-solo** (BGEN->GEN 24408-24427 at the plan's base), displace, line-protocol |

### 5.I The solo path (25386-27921)

| ID | Range | Anchor | Unit | State | Callers/callees | P3 |
|---|---|---|---|---|---|---|
| R77 | 25386-26408 | `put` (25386), `upload_mrope` (25450), `starts_with` (25566), `yarn_skip` (25661), `tokens_match` (25743), `consider` (25750), `consider_deep` (25816), the conversation fetch / restore block (25821-26408): the incoming `SavedConversation`, the rewind-park, the slot-ckpt move, the restore sync, the checks eviction | conv/ + model/ | the solo state, mrope, the token match, the incoming conversation | the solo path | **delete-solo** |
| R78 | 26409-26974 | `off_path` (26409), `windows_ok` (26647), `read_windows_pl` (26684), `fail` (26710), `think_before` (26778), `read_windows` (26785), `slot_pregrow_start` (26907), `read_part` (26930) | sched/ (ReadPipeline/pregrow) | the windows, the pregrow | the solo read | **grow-path** (slot_pregrow_start) |
| R79 | 26975-27727 | `run` (26975), `run1` (27064), `give_way` (27080), `env_on` (27137), `piece_now` (27475), `piped_decode` (27481) | sched/ + mem/ | the solo run, the give-way | the solo decode | **delete-solo**, grow-path |
| R80 | 27728-27921 | `pin_checkpoint` (27728), `solo_yarn_rows` (27754), `yarn_cross` (27765), `ctx` (27817), `merge_from` (27856), `prefill_multi_test` (27876) | conv/ + model/ | the checkpoint pin, the yarn rows | the solo path | **delete-solo** |

### 5.J Checkpoint / snapshot / diff (27922-30293)

| ID | Range | Anchor | Unit | State | Callers/callees | P3 |
|---|---|---|---|---|---|---|
| R81 | 27922-28341 | `dev_of` (27922), `zero_slot` (27923), `hash_slot` (27937), `mix/mixv/mixb` (27939-27941), `snap_slot` (27964), `addf/addq` (27966/27971), `snap_diff` (27995), `make_job` (28020), `list` (28032) | conv/ | the snapshot hash/diff | the save/restore, the KV fingerprint | - |
| R82 | 28342-29769 | `dec_snap` (28342), `pf` (28775), `msd` (28796), `hash_dev` (28995), `hash_cells` (29009), `kv_arrays` (29039), `span` (29437) | conv/ + mem/ | the decoded snapshot, the KV arrays | the snapshot, the K/V | - |
| R83 | 29770-30293 | `on_disk` (29770), `delta_ok` (29774), `to_write` (29777) | conv/ | the on-disk delta | the persistence | - |

### 5.K Teardown / shutdown (30294-31410)

| ID | Range | Anchor | Unit | State | Callers/callees | P3 |
|---|---|---|---|---|---|---|
| R84 | 30294-31410 | `read_ids` (30294), `apply_pending` (30456), `adapt` (30489), `draft_next` (30753), `pf` (30790/30812), the teardown (session_graphs_free 31399, the cudaFrees 31401-31408, `return 0` 31409) | app/ + experts/ + spec/ + gpu/ | the pending swaps, the drafter, the device buffers | shutdown | - |

**Coverage check:** R01-R91 span 1-31410 with no gap - re-verified by parsing the 91 rows against 1-31410
(`scratch/p4/gaps.py`; the review's F1 found 17 gaps / 3,406 lines: R85-R91 were added and R03/R04/R09/R14/R32/R34/
R35/R41/R42/R44/R45/R54/R55/R56/R73/R77 extended or re-cut to close them). The anonymous namespace (241-3288) is R02-R26
+ R85, main()'s startup/load R27-R40 + R86-R90, the conversation state R41-R46, the serve scope R47-R60, the
decode/pump R61-R66, the admission protocol R67-R75, the serve loop R76, the solo path R77-R80, the snapshot R81-R83,
the teardown R84.

## 6. The move order

Each move (M1, M2, ...) is **one reviewable unit**: a move-only commit (or a move + the one change it forces), builds
on its own, passes the suites on its own. Gate per PLAN-migration P4: **G0** where flags are unchanged (a pure move),
else **G1 + G3 per 3-4 commits**. Moves touching a P3 region are LAST (after that P3 job lands, `ref/P3-JOBS.md`).

Ordering principle: leaves and no-P3-collision regions first (they unblock everything and carry no P3 risk), then the
five named units in dependency order (serve/ and conv/ before spec/ and sample/ before sched/, since sched/ calls the
others), then the support units (model/, exec/, experts/, mem/, gpu/), then the P3-collision regions, then the `app/`
residue last (it is what is left when every lambda has a home).

### Wave 0 - before P4 (already landed or in flight; P4 is the first consumer)

- P3's libraries: `mem::Broker` (p3-broker-lib), `conv::ClaimBook` (p3-claims-lib), the displace policy
  (p3-displace-policy) under `runtime/`, `main()` not calling them. **No P4 move here.**

### Wave 1 - leaves, no P3 collision (each one commit, G0)

| Move | Unit | Regions | Why first |
|---|---|---|---|
| M1 | `config/` | R05, R09, R13, R85 (the `Options` struct - the move that must own it, 4.1) + the `Options` parse half of R10/R28 | the typed-settings seed; every later move reads `config::Settings`, not `Options o` raw. No P3 collision. |
| M2 | `platform/` | R18, R19, R25 (probes + the warm-thread globals g_warm_thr/g_warm_join - the review's N4 moved them from R26, whose range never contained 3023), R86 (NUMA-placement half) | pure host/IO/PCIe probes; leaves; no P3 collision (the pressure part of R18/R20 waits for M12). The warm thread's hipBLAS work is gpu/'s (called from R89). |
| M3 | `obs/` | R08 (stall scopes), R21 (stall_report), R34 (per-token accumulators half), R52 (telemetry half), R90 (VRAM-report half) | the telemetry/stat lines; leaves. |
| M4 | `turbo/` | R12, R11 (chain_tail/extra_sources are spec - see M8), the g_turbo_* globals | the turbo registry; a leaf; the g_turbo_skip_live fold stays with experts/ until M12. |
| M5 | `gpu/` | R02, R07, R26 (device_poisoned/arena_malloc_wait/ring+fatal traces) | the device backend glue; no P3 collision (device_poisoned's unloaded-wait wiring is P3-unloaded-wait, server-side). |

### Wave 2 - the five named units (dependency order; each one commit, G0)

| Move | Unit | Regions | Depends on | Notes |
|---|---|---|---|---|
| M6 | `serve/` (protocol) | R47, R52 (try_next_line), R67 (line parse), R72 (read-beat), R76 (the loop shell) | M1, M3 | the command queue + the line protocol (StdinShared, getline_fd, next_line, try_next_line, adm_parse/adm_decide, the VLEND/VRECLAIM reader). The VLEND/VRECLAIM *memory* half waits for M12 (vision-loan). |
| M7 | `conv/` (state) | R22, R41, R42 (state/spill/park), R43, R44, R58 (copy_to/from_slot), R59, R64 (persist/takeover), R77 (state half), R80, R81, R82, R83 | M6 | the conversation record + checkpoints + park/restore + state copy. **R58/R59 and the R42 admit are P3-grow-path - those specific moves wait for Wave 4.** The non-colliding conv moves (checkpoints, snapshot, persist) go now. |
| M8 | `spec/` | R04, R11, R40 (MTP), R45 (draft_kv), R60 (verdicts half), R69 (draft half), R84 (draft_next), R91 (lookahead half) | M7 | the drafters + controller. The draft K/V (R45) and the draft-of (R69) touch the slot state - coordinate with M7's BSlot split. |
| M9 | `sample/` | R34 (head/run_head/put_input), R48 (sample), R60 (stage_verifier/fl_verdict/pm_verdict), R88 (logits-buffer half) | M7 | the head + the logits window + the sampler + verify. `d_logits` becomes the runtime-owned `LogitsWindow` (ARCH 3.1). |
| M10 | `sched/` (core) | R31, R38, R61 (regroup), R62 (pump), R63 (decode_turn), R71, R73, R74 | M6, M7, M8, M9 | the step loop + admission + ReadPipeline. **The admit/grow/copy calls inside these (slot_admit_fit, slot_grow_or_end, copy_to_slot) are P3-grow-path - the call sites move now, the grow logic waits for Wave 4.** |

### Wave 3 - support units (glue over the existing libraries; each one commit, G0)

| Move | Unit | Regions | Notes |
|---|---|---|---|
| M11 | `model/` | R24, R29, R39 (weight half), R68 (stage_prefill), R70 (adm_read half), R87 (session-sizing half), R88 (head-alias half) | weight bind, geometry, the prefill seam. |
| M12 | `exec/` | R14, R15, R16, R23, R30 (the split search), R39 (p2p half), R65, R86 (stage-weight-trim half) | the ParallelPlan + the CPU lane + the stage threads. The split search (R30) is pure planning - G0. |
| M13 | `experts/` | R33, R37, R46, R65 (refill half), R89 (the pool/arena/tier), R91 (hit-path half), the adaptive-residency state bundle (4.1) | the expert cache + residency + the adaptive tier. |
| M14 | `mem/` (non-P3) | R03, R06, R20, R35 (chunk plan), R53 (memory notes), R66 (lend), R90 (host relief + slot storage) | the loans + the chunk plan + the VRAM notes. **The give-way (R54), the kvg backing (R36), the vision loan (R49) wait for Wave 4.** |

### Wave 4 - AFTER the named P3 jobs land (ref/P3-JOBS.md)

These are the riskiest moves; they wait for p3-grow-path, p3-foreign-pressure, p3-vision-loan-engine and
p3-delete-* so P4 moves code that is already settled, and the P3 libraries (broker/claims) get their first engine
wiring here.

| Move | Unit | Regions | Waits for | Gate |
|---|---|---|---|---|
| M15 | `mem/` (give-way) | R54 (give-way), R56 (give-way step/elastic idle), R20 (pressure global) | p3-grow-path, p3-foreign-pressure | G1 + G3 (the give path moves speed) |
| M16 | `sched/` (admit/grow) | R55 (slot_fit), R57 (slot_admit_fit/slot_end/slot_grow_or_end), R36 (kvg_ensure), R78 (pregrow), R74 (adm_run grow calls) | p3-grow-path | G1 + G3 |
| M17 | `conv/` (copy/yarn) | R58 (copy_to/from_slot), R59 (yarn), R61 (end_slots_vram) | p3-grow-path | G1 + G3 |
| M18 | `mem/` (vision loan) | R49 (vl_*), R66 (lend), the VLEND/VRECLAIM memory half of R47, g_vl_slot_backed | p3-vision-loan-engine | G1 + G3 |
| M19 | `mem/` (pressure) | R75 (ram_pressure_tick), R18/R20 (pressure half) | p3-foreign-pressure | G1 + G3 |
| M20 | deletions | R32/R77/R79/R80 (the solo path), the refusal texts (R70, R76) | p3-delete-solo / p3-delete-qe-refusals | move-only after the deletion lands; confirm what survives |

### Wave 5 - the residue

| Move | Unit | Regions | Notes |
|---|---|---|---|
| M21 | `app/` | R27 (the composition root), R10 (usage), R84 (the shutdown shell) | `main.cpp` ~100-200 lines: parse, wire the units, run, shut down. This is what is left when every lambda has a home. |

**Sequencing summary:** M1-M5 (leaves) -> M6-M10 (the five named units) -> M11-M14 (support) -> **P3 lands** ->
M15-M20 (the P3-collision regions) -> M21 (the app/ residue). Each move builds and passes the suites on its own;
G0 per move where flags are unchanged, G1 + G3 per 3-4 moves where they are not.

## 7. The riskiest 5 regions (preview; full reasoning in REPORT-p4-split-map.md)

1. **R54 + R55 + R57 - the give-way / slot-fit / admit / grow zone (G:17342-18625).** Both p3-grow-path and
   p3-foreign-pressure edit it; it is the memory hot path (G3-sensitive); `give_floor` and the refusal texts here are
   slated for deletion. The last, most-collaborative moves (M15-M17).
2. **R17 `GpuStage` (1954-1977) + R51 `BSlot` (16611-16665).** The two big shared structs that span four units
   (model/experts/exec and conv/sched). Splitting them is a *change*, not a move - it needs its own commit after the
   move, and it touches every region that captures them.
3. **R76 the main serve loop (24593-25385).** The dispatch hub; p3-delete-solo (BGEN->GEN), p3-displace-policy and
   p3-line-protocol all touch it. Moving it last-but-one, after the dispatch it calls has a home.
4. **R49 + R66 + the VLEND/VRECLAIM half of R47 - the vision loan.** p3-vision-loan-engine is still landing; the loan
   state (`g_vl_slot_backed`) is shared with the encode; the wait is counted (MEM-5's one exception). M18 waits.
5. **R32 + R77-R80 - the solo path.** Slated for DELETION (p3-delete-solo, PLAN-migration P3 item 13). P4 must not
  spend a move restructuring code that is about to go; confirm the deletion, then move only the survivor.

## 8. Open questions / gaps

- **`plans/arch-next/p3/*/PLAN.md` is absent** from this worktree and its git history (the P3 PLAN files were
  untracked on the P3 branches). `ref/P3-JOBS.md` is reconstructed from `ref/PLAN-migration.md` P3 + the P3 branch
  REPORTs/commits. The manager should confirm the job names and the collision ranges against the real plans.
- **ARCH's line cites are an older base** (31,038 lines; `main()` 3282). Every cite here is re-anchored at this base
  (31,410 lines; `main()` 3289); `tools/gen_region_map.py` re-finds the anchors as the file moves.
- **The 396 named lambdas are grouped into 91 regions** (R85-R91 added by the review's F1 fix to close the coverage
  gaps). A few small helpers share a region with a note; a move may split a region if its unit assignment forces it
  (the map is a planning tool, not a cage).
- **`Options o` is read by nearly every region.** M1 (config/) must land first and cleanly, or every later move
  re-plumbs the options read. The ~320 `getenv` reads are P6's classification job; P4 moves the reads to `config/`
  without classifying the names.