# arch14-gpuless-ci — every test suite, and whether it runs without a GPU

INVENTORY ONLY for the 1.4 architecture rework (binaries + one shared core/platform layer + nothing
machine-specific at build time). Read-only survey of saguaro/dev @ `ec20e9978`: no code changed, nothing
built, nothing run (the plan's own terms). Every claim below is from the sources at that commit; line
numbers are that commit's.

Engines named below are the binaries: `saguaro-glm` (GLM-5.3-Flash, CMake target `maya`), `saguaro-ds4`
(DeepSeek), `saguaro-hy4` (Hy4-Flash), `saguaro-mm3` (MiniMax), `saguaro-ik2` (Inkling-2),
`saguaro-ling` (Ling-3.2), `saguaro-qfn` (Qwen3.8-Flash-Next / Qwen4, `engines/qfn`), `maya-metal`
(Apple Silicon GLM), `saguaro-ik2-metal` (Inkling-2-Mini, `src/ik2/metal`). "shared" = the server,
installer and the common layers (`include/saguaro/{core,platform,program}`, `src/{artifact,spec,prefill,
kernels/cpu,program}`, `serve/`, `tools/`).

## 1. What runs where today

| entry point | what it runs | GPU needed | where it runs |
|---|---|---|---|
| `.github/workflows/tests.yml:14-109` (python job) | serve/ suite (:96-107), tools/ suite (:108-109), five standalone checkers (:37-51), ten hand-compiled C++ steps (:52-95) | no | GitHub `ubuntu-latest`, every push + PR |
| `.github/workflows/tests.yml:111-128` (qfn-hip-compile) | builds `saguaro-qfn` + every test target for gfx1201 in the ROCm 7.1 image (`tools/qfn/build_hip.sh`, which passes `-DSAGUARO_BUILD_TESTS=ON`, `tools/qfn/build_hip.sh:17`); runs no test | no (compile only) | manual `workflow_dispatch` |
| `.github/workflows/windows.yml:19-101` | builds `saguaro-qfn` + `saguaro-hy4` for sm_75 with `-DMAYA_BUILD_TESTS=OFF` (:77), runs both `--help` (:87-91), then the tools/ suite (:95-101, `continue-on-error`: "It has never run on Windows: it gates once a green run here proves it does", :92-94) | no | `windows-latest`, push to main/saguaro/dev |
| `.github/workflows/macos.yml:18-119` (metal job) | builds `maya-metal` + its tests, runs the CPU ctest subset (:85-87: `metal_sampler_test`, `metal_model_test_cpu`); the GPU subset (:91-96, :109-116) only when the hosted runner happens to have an Apple7 Metal device | CPU part no; GPU part uses the hosted runner's GPU | `macos-latest`, every push + PR |
| `.github/workflows/macos.yml:128-183` (qfn-metal job) | builds `engines/qfn/metal` (engine + every glob-built test program) and runs the no-GPU unit test `ctx_check_test` directly; since MU-5 (1.4 P3 item 17) the folder's other no-GPU unit test (`arena_budget_test`) moved with the policy it tests to `runtime/mem/tests/mac_facts_test.cpp`, in the top-level ctest suite | no | `macos-latest`, every push + PR |
| maintainers' boxes (no CI) | the engine parity tests on Tesla V100s before a merge (`CONTRIBUTING.md:58-61`); the HIP ctest run on an AMD card (`tools/qfn/build_hip.sh:7-8`); `tools/ci/check.sh` + `tools/ci/t1.py` (the T1 quick check on a GPU box); `tools/card_tests/` card checks; the release hardware round (`docs/TESTING.md`) | yes | maintainer hardware |

No workflow ever configures the top-level project with `MAYA_BUILD_TESTS=ON` or runs its ctest, and no
workflow runs `engines/qfn`'s ctest: the C++ test suites exist but nothing GPU-less executes them today.

## 2. Inventory

### 2.1 serve/ — the server suite (Python)

| file:line | what | engines | GPU-free today? | suggested 1.4 handling |
|---|---|---|---|---|
| `serve/test_*.py` (95 files), run by `unittest discover -s serve` (`.github/workflows/tests.yml:100-107`) | the server, frontends, vision, MCP, telemetry, QFN protocol — all against `MockEngine`/fake engines (`serve/fake_solo_parity_engine.py`, `fake_multi_engine.py`, `fake_ik2_stream_engine.py`, `serve/mcp_fake_server.py`); even the QFN tests drive the real `StrataEngine` class over a fake script (`serve/test_qfn_batch_stats.py:62-71`, `serve/test_qfn_admit_order.py:2,21-22`: "no process, no GPU") | shared (every engine's frontend) | yes — runs green on the GPU-less runner today | keep as the shared-layer suite; it already is engine-agnostic |
| `serve/test_qfn_*.py` (20 files) | QFN protocol/admission/stats/vision/session rules over fakes | saguaro-qfn | yes | keep |
| `serve/test_metal_serve.py` is NOT here (it lives in `tools/`, see 2.2) | — | — | — | — |

### 2.2 tools/ — installer, packing, docs and card-tool suites (Python)

| file:line | what | engines | GPU-free today? | suggested 1.4 handling |
|---|---|---|---|---|
| `tools/test_*.py` (114 files) + `tools/card_tests/test_*.py` (6) + `tools/qwen4/test_*.py` (2) + `tools/saguaro_top/test_*.py` (5), run by `unittest discover -s tools` (`.github/workflows/tests.yml:109`; `windows.yml:101` gates it) | setup/installer, packing, calibration math, doc-consistency, card-tool argument handling — argument parsers, output parsing, synthetic GGUFs, `cmake -P` parser checks | shared + every engine's tooling | yes, with two kinds of guard: (a) optional-dependency skips — `tools/test_iq_pack.py:61`, `tools/test_ds4_ref_gguf.py:71`, `tools/test_inkling2v_patch.py:70` need llama.cpp's `gguf-py`/`tools/mtmd` from `third_party/llama.cpp` (`tools/_paths.py`, checked out by CI at `tests.yml:19-28`); (b) the ONE GPU-gated test: `tools/test_alloc_recovery.py:114-115` `skipIf(not gpu_present())` — `gpu_present()` (:46-52) tolerates a missing `nvidia-smi`, so a GPU-less box skips it cleanly | keep; these are install-time (not build-time) machine-facing tools, so they stay outside 1.4's "nothing machine-specific at build time" rule |
| `tools/accuracy/test_vs_llamacpp.py:1-12` | the KL-math half of the accuracy comparison, "CPU only, no model, no card, no GPU"; the card half (llama-perplexity vs the engine) is the manager's | shared | yes — but the folder has no `__init__.py`, so whether `discover` picks it up on 3.12 is unverified (no workflow names it either way) | keep the CPU half in the lane; the card half stays with the manager |
| `tools/check_hip_compat.py`, `tools/check_pre75.py`, `tools/test_settings_doc.py`, `tools/test_models_doc.py`, `tools/test_api_doc.py` (own steps, `tests.yml:37-51`) | CUDA→HIP name mapping, Pascal-tier intrinsic guards, docs-vs-code consistency — source readers | shared | yes | keep |
| `tools/test_metal_serve.py:1-10` | `maya-metal --serve` driven by `serve/server.py` on the synthetic fixture; takes `MAYA_METAL GGUF` argv, so discovery-import is safe but a real run needs the binary | maya-metal | run needs a Metal GPU; also registered as ctest `metal_serve_test` (`cmake/metal_backend.cmake:139-143`) and run only in macos.yml's GPU step | manager/Mac territory |
| `tools/ci/check.sh` + `tools/ci/t1.py` | the T1 quick check: builds, takes a GPU lane (`flock`), loads a model, three greedy requests, hashes (`tools/ci/README.md`) | every engine | no — needs a GPU box | stays the manager's; its locks/lanes are the model 1.4's shared CI should keep |
| `tools/card_tests/` (checks themselves: `pause.py`, `save_restore.py`, `elastic_start.py`, `lowmem_*`, `park*`, `p40_*`, `*.sh`) | the card checks (cardrun.py's test-copy surgery, `tools/card_tests/cardrun.py:1-14`) | every engine | no — a live card + install | manager's; their unit tests already run in the CPU lane |
| `tools/test_nightly.py`, `tools/test_release_gate.py`, `tools/test_maya_hip.py` etc. | nightly-plan, deployment-gate and HIP-report logic with stand-ins ("no GPU, no git", `tools/test_nightly.py:1-5`) | shared | yes | keep |

### 2.3 ctest — top-level `CMakeLists.txt` (174 `add_test` registrations)

Gate facts first:

- `MAYA_BUILD_TESTS` (`CMakeLists.txt:213`) defaults ON only when `tests/CMakeLists.txt` AND `bench/micro`
  both exist (`:210-212`). `tests/CMakeLists.txt` has never been committed on any branch, and `bench/micro`
  holds only `ds4_prefill_stats.md` — so a fresh configure gets the suite OFF, `enable_testing()`
  (`:2521`) never fires, and `add_subdirectory(tests)` (`:2523-2525`, the Catch2 suite behind
  `MAYA_CUDA_TESTS`, `:2071-2074`) never runs.
- The big GPU block is `if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)` (`:690`, closes `:2075`); both options
  default OFF (`:50-51`), so a plain configure skips it entirely and the CPU blocks below build with the
  host compiler and no toolkit.
- `MAYA_ENABLE_METAL=ON` returns early (`:222-225`) — the Metal build registers only
  `cmake/metal_backend.cmake`'s tests (2.5).

| block (CMakeLists.txt) | gate | tests | GPU-free at runtime? | notes |
|---|---|---|---|---|
| `:372-596` host-code block | `MAYA_BUILD_TESTS` | 49 | yes — every one is commented "no GPU, no CUDA" | the list below |
| `:599-685` `EXCLUDE_FROM_ALL` block | `MAYA_BUILD_TESTS` + `EXISTS` | 10 | yes | built by name or by the suite |
| `:2091-2114` spec/program/prefill | `MAYA_BUILD_TESTS` | 6 | yes | `src/spec/*`, `src/program/conv_cache_test.cpp`, `src/prefill/failure_test.cpp` |
| `:2273-2300` native-expert CPU lane | `MAYA_NATIVE_EXPERTS` (ON by default, `:2168`) + `MAYA_BUILD_TESTS` (+ x86 for 4) | 6 | yes | compares against ggml-cpu's dot — needs the ggml checkout (`:2201-2212`: `MAYA_GGML_DIR` or FetchContent of the pinned llama.cpp) |
| `:2464-2518` CPU kernels | `MAYA_BUILD_TESTS` | 7 | yes, except `expert_parity` | `expert_parity` (`:2481`) hard-requires `pack/full/experts.bin`, which is NOT in the repo (no `pack/` dir) — it would fail, not skip; `engines/qfn/CMakeLists.txt:551-557` shows the `EXISTS` guard pattern to copy. Platform splits: `ds4_copy_cache_windows_test` WIN32-only (`:2498-2502`), `direct_file_async_test` Linux-only (`:2504-2509`) |
| `:690-2075` GPU block | `MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP` | 88 registrations | no | kernel parity (`glm_*_parity`, `exl3*`, `s2_*`, `iq1_s`, `router_*`, `sampler`, `rope`, …), engine gates (`glm_model_test:1926`), device selftests (`cuda/hip_device_selftest:2043-2045`), the HIP suite (`hip_*:1784-1838`, `:2438-2444` live in the native block), model-level `glm_model_big_gen`/`glm_model_big_test` (`:1964-1968`, 1.2 GB fixture generated by `tools/glm_big_fixture.py`), mm3/hy4/ling GPU tests (`:1301-1407`, `:1721-1746`), the oracle parity loop (`:847`, 7 tests, only with `MAYA_ORACLE_SOURCE_DIR`+`MAYA_ORACLE_BUILD_DIR` set), and the `tests/core` foreach (`:958-968`, 7 tests linking `maya_engine`+`maya_prefill`) |
| `:71-207` SYCL block | `MAYA_ENABLE_SYCL` | 3 | no (Intel GPU) | `ik2_kernels_test:178`, `ik2_off_test:187`, `sycl_compat_test:205`; no workflow builds SYCL |

The 78 GPU-free registrations (the CI-ready ctest list):

- `:372-596` (49): `exl3_hip_scalar_policy_test:374`, `ds4_path_policy_test:376`, `give_back_policy_test:380`,
  `ds4_read_group_test:384`, `ds4_tp_kind_test:386`, `ds4_draft_placement_test:388`, `ds4_reader_pin_test:392`,
  `ds4_win_shared_test:396`, `ds4_prefill_stats_test:398`, `ds4_pool_test:404`, `ds4_pcie_test:406`,
  `vram_late_test:409`, `ds4_ram_slice_test:411`, `ds4_watchdog_test:414`, `bg_writer_test:423`,
  `ds4_slots_test:431`, `ik2_convs_test:438`, `ds4_marks_test:442`, `ds4_serve_wire_test:447`,
  `ds4_ep_test:452`, `restore_test:458`, `exit_save_test:465`, `session_cap_test:471`, `prompt_chunks_test:476`,
  `ds4_take_fmt_test:481`, `ds4_elastic_test:487`, `ds4_pipe_sched_test:493`, `mm3_serve_wire_test:499`,
  `read_beat_test:505`, `read_layers_test:509`, `glm_verify_commit_test:514`, `ds4_logprobs_test:518`,
  `gguf_reader_test:522`, `ds4_ablate_test:526`, `hy4_plan_test:529`, `mm3_state_gate_test:534`,
  `glm_beside_stream_test:539`, `ik2_tier_test:543`, `ik2_slot_persist_test:548`, `ik2_metal_ref_test:558`,
  `ik2_gguf_ik2_test:562`, `ik2_metal_engine_test:566`, `hy4_populate_test:570`, `hy4_ring_test:573`,
  `hy4_elastic_test:576`, `hy4_pstream_test:580`, `hy4_snap_test:584`, `hy4_conv_test:588`,
  `hy4_tp_summer_test:595`.
- `:599-685` (10): `ds4_engram_reader_test:602` (NOT WIN32), `ds4_multi_attn_plan_test:609`,
  `ds4_prompt_mem_test:616`, `ds4_cpu_prepare_rows_test:622`, `ds4_cpu_prepare_stub_test:626`,
  `hipblaslt_table_list_test:634`, `env_report_test:642`, `env_switch_test:649`, `idle_gate_test:663`,
  `granule_arena_test:678`.
- `:2091-2114` (6): `suffix_drafter_test:2094`, `controller_test:2097`, `draft_policy_test:2100`,
  `draft_cost_test:2104`, `conv_cache_test:2108`, `prefill_failure_test:2113`.
- `:2273-2300` (6, x86): `ds4_markov_q8_test:2274`, `native_split_test:2278`, `native_rows_exact_test:2284`,
  `ds4_iq1_rows_nopdep:2290`, `ds4_iq1_rows_measured:2292`, `ling_gu_clamp_test:2300`.
- `:2464-2518` (7): `expert_multi_test:2475`, `expert_parity:2481` (data-blocked, see above), `pool_test:2486`,
  `pool_stress:2490`, `ds4_copy_cache_windows_test:2501` (WIN32), `direct_file_async_test:2508` (Linux),
  `ds4_store_test:2516`.

Trapped host-only tests (would run GPU-free but cannot BUILD without a GPU toolkit, because they sit inside
the `:690` gate or link a GPU library): `file_expert_source_test:936`, the `tests/core` foreach `:962`
(`expert_profile_save_test`, `expert_profile_version_test`, `split_groups_test`, `exl3_mma_rows_test`,
`prefix_cut_test`, `mtp_rows_test`, `prefill_pieces_test` — commented "CPU only"), `glm_cal_test:973`,
`ds4_mx_rows:1096`, `ds4_iq512_rows:1113`/`ds4_iq512_rows_default:1115`, `ds4_iq_avx1_rows:1123`/
`ds4_iq_avx1_rows_default:1125`, `ds4_iq_host_test:1138`, `ds4_packinfo_test:1168`,
`mm3_lane_test:1379`, `mm3_sampler_test:1384`, `mm3_lane_plan_test:1389`, `mm3_slots_test:1393`,
`mm3_kv_host_growth_test:1399`, `mm3_park_test:1407`, `ling_unit_test:1754`, `ling_mv_heads_test:1761`,
`ling_yarn_test:1768`, `glm_memory_test:1939`, `glm_split_devices_test:1943`, `glm_slot_writer_test:1950`,
`glm_win_tail_test:1956`, `platform_memory_test:2037` ("working-set lock of a host region (CPU only)" but it
links `maya_core` + the GPU runtime). The mm3/ling ones' own headers say it ("on the CPU", "no GPU",
"GPU-free", e.g. `tests/mm3_park_test.cpp:1-3`, `tests/ling_unit_test.cpp:1`, `tests/ling_yarn_test.cpp:1`).
`tests.yml:52-95` already proves the CPU-only pattern: it compiles eleven of this suite's own CPU targets
straight with `c++` on the GPU-less runner — two of them from this trapped list (`ling_unit_test`,
`glm_memory_test`).

### 2.4 ctest — `engines/qfn/CMakeLists.txt` (273 `add_test` registrations)

Gate facts: `SAGUARO_BUILD_TESTS` (`:135`) defaults ON only when `engines/qfn/tests/CMakeLists.txt` AND
`bench/micro` exist (`:132-134`) — the former was never committed, so default OFF. The top-level
`SAGUARO_QFN` external project passes `-DSAGUARO_BUILD_TESTS=ON -DSAGUARO_BUILD_CONVERSATION_TESTS=ON`
on Linux (`CMakeLists.txt:2572`) and OFF on Windows with the reason: "its test programs are Linux-only
(fork, /proc, sched_setaffinity) and the setup never runs them" (`CMakeLists.txt:2574-2577`).
`SAGUARO_NATIVE_EXPERTS` (ON by default, `engines/qfn/CMakeLists.txt:140`) drags in ggml: `SAGUARO_GGML_DIR`
or a FetchContent of the pinned llama.cpp (`:1887-1933`) — CPU-only, but a checkout or network is needed.

| block | gate | tests | GPU-free at runtime? | notes |
|---|---|---|---|---|
| `:142-246` conversation/session | `SAGUARO_BUILD_CONVERSATION_TESTS` (OFF by default, `:136`) | 21 | yes | `conversation_cache_test:146` … `turn_save_test:245` |
| `:367-505` program/prefill policy | `SAGUARO_BUILD_TESTS` | 27 | yes | `batch_telemetry_test:370` … `qfn_prefetch_test:503` (gguf reader/split/geometry, model_family, batch/br gates, stage_cores, tuning header, gemm_autotune, split/turbo/share rules, prefill_plan/help, work_steal, gdn chunk gates, host_limits, resident/vram/ram policies) |
| `:519-1653` GPU block | `SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP` | 131 | no | the parity herd: `qsa_*` (`:638-733`), `hip_*` (`:991-1096`), `*_parity` (`:1120-1645`), device selftests (`:1621-1623`), `graph_registry_test:1633`, `pinned_capture:1645`, `expert_arena_load:552` (correctly `EXISTS`-guarded on `pack/full/experts.bin`, `:551`), plus host tests trapped in the gate (`exchange_storage_test:789`, `memory_guard_test:798`, `file_expert_source_test:806`, `vmm_test:810`, `host_ring_test:821`, `host_gate_test:826`, `device_error_test:830`, `platform_memory_test:1583`, `pin_budget_test:1588`, `conversation_copy_streams_test:1594`, …) |
| `:1709-1743` arch/spec | `SAGUARO_BUILD_TESTS` | 11 | yes | `arch_defaults_test:1710`, `uma_cache_test:1713`, `nv_defaults_test:1716`, `q8_one_copy_rule_test:1719`, `sm75_series_test:1722`, `image_arch_test:1725`, `pcie_fast_link_test:1728`, `suffix_drafter_test:1731`, `controller_test:1734`, `draft_policy_test:1737`, `spec_start_test:1740` |
| `:1699-1828` host rules | `SAGUARO_BUILD_TESTS OR SAGUARO_BUILD_CONVERSATION_TESTS` | 29 | yes | `platform_numa_test:1703` … `admit_reuse_test:1827` (numa, message boundary, slot grid, read progress, split ring, conv cache, window evict, draft plans, bf16 bits, gdn conv fuse, batch rows/groups, nonfinite scan, watchdog, async log, vlen pause/preempt, fast lane, layer pause, slot persist/idle, session opts, idle reclaim, repeatable) |
| `:1988-2046`, `:2438` native-expert CPU lane | `SAGUARO_NATIVE_EXPERTS` + `SAGUARO_BUILD_TESTS` (x86 for most) | 13 | yes | `dequant_q5_1_test:1992`, `df2_head_q4_test:2002`, `pool_tasks_test:2010`, `router_dot_parity:2012`/`_avx:2013`, `iq_avx2_parity:2023`/`_iq3s_mt1:2024`, `iq_avx1_parity:2032`, `kq_avx1_parity:2039`, `q8k_quant_parity:2045`/`_avx:2046`, `ggml_tq_overlay:2077` (conditional on the ggml checkout's MMQ sources), `nvfp4_cpu_parity:2438` |
| `:2278-2325` CUDA prefill | `SAGUARO_ENABLE_CUDA` + `SAGUARO_BUILD_TESTS` | 6 | no | `prefill_fused_moe_test:2282`, `prefill_fused_iq_test:2287`, `prefill_mmq_scatter_test:2293`, `prefill_mmq_tab_test:2307`, `prefill_mmq_kquant_test:2316`, `mmq_qwen4_parity:2325` |
| `:2408-2425` HIP prefill | else-branch of `:2086` (HIP) | 4 | no | `hip_prefill_fused_moe:2408`, `hip_prefill_fused_iq:2414`, `_f16:2417`, `hip_prefill_mmq_parity:2425` |
| `:2458-2513` native expert parity | `SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP` + `SAGUARO_BUILD_TESTS` | 7 registrations | no | `qwen4_quant_exact:2458`, `native_expert_parity_*:2493-2513` (foreach) |
| `:2534-2679` CPU kernels | `SAGUARO_BUILD_TESTS` | ~20 | yes | `pool_affinity_test:2538/2542` (WIN32 and Linux variants both exist), `expert_multi_test:2554` (skips 77 without AVX-512, `:2556`), `q2_bitplane_parity:2561` (x86), `native_hadamard_test:2570`, `tq_cpu_parity:2576`/`_avx2:2577`, `expert_parity:2585` (same `pack/full/experts.bin` question), `pool_test:2590`, `pool_cores_test:2594`, `pool_plan_test:2598`, `numa_pool_test:2603`, `warm_policy_test:2607`, `kv_prefix_keep_test:2612`, `tap_split_test:2617`, `pipe_auto_test:2622`, `read_gap_test:2628`, `pool_stress:2632`, `isa_guard_check:2644/2648` (conditional: needs the `iq_avx2_parity` target + Python3, not MSVC), `sde_${chip}_${test}:2659` (only with `SAGUARO_SDE` + Intel SDE), `direct_file_async_test:2673` (Linux), `aux_cpus_test:2679` |

Also in `engines/qfn`:

- `dequant_bf16_test` (`:2548-2550`) is built but never registered: "not a ctest: needs the 38 GB model; run
  it by hand or from tools/gpu_session.py" (`:2546-2547`) — manager's.
- `engines/qfn/tests/sycl/test_setup_intel_prefill.py` is an ORPHAN: it imports `engines/qfn/sycl/setup_intel.py`
  (`:11-13`), and `engines/qfn/sycl/` does not exist; nothing references the file. Dead since the qfn split-in.

### 2.5 Metal (macOS) suites

| file:line | what | engines | GPU-free today? | suggested 1.4 handling |
|---|---|---|---|---|
| `cmake/metal_backend.cmake:130-156` (inside the `MAYA_ENABLE_METAL` build, which returns at `CMakeLists.txt:222-225`) | `metal_sampler_test:135` (CPU: sampler vs its reference), `metal_model_test_cpu:146` (GLM gates on ggml-cpu, `SAGUARO_METAL_CPU=1`), `metal_model_test:144`, `metal_model_test_evict:147`, `metal_model_window:152`, `metal_model_big_slice:154`, `metal_serve_test:140`, `metal_allocator_free_blocks:128`, big-fixture gen (`:158-`) | maya-metal | the two CPU ones yes — macos.yml runs exactly them (`.github/workflows/macos.yml:85-87`); the rest need the hosted runner's Metal device and run only when it reports Apple7 (`macos.yml:91-96`) | keep the CPU subset in CI; the rest is Mac-hardware territory |
| `engines/qfn/metal/CMakeLists.txt:43-49` (glob) + `:69-70` | every `tests/*.cpp` is built; only `runtime_hello` is registered with ctest. `ctx_check_test` is the no-GPU unit test macos.yml runs directly; `arena_budget_test` moved with the policy it tests to `runtime/mem/tests/mac_facts_test.cpp` (MU-5, 1.4 P3 item 17 - the top-level ctest seat); the other ~25 programs (`dense_mm_parity`, `expert_parity`, `fuse_parity`, `gdn_*`, `gemv_parity`, `gr*_parity`, `mma_parity`, `moe_mm_parity`, `pair_parity`, `prompt_*`, `qsa_*`, `route_parity`, `sample_parity`, `wrap_split_test`, …) run MSL through `mtl_rt` | saguaro-qfn (Metal) | `ctx_check_test` yes, and the moved `mac_facts_test` (top-level ctest, Linux); the parity herd no (Metal GPU; "contributor-Mac territory") | manager/Mac |
| `src/ik2/metal/CMakeLists.txt:40-48` | `ik2_metal_kernels_test`, `ik2_metal_draft_test` — own macOS project (`cmake -S src/ik2/metal`), "both need a Metal GPU" (`:38-39`); no workflow builds it | saguaro-ik2-metal | no | Mac-hardware territory; 1.4 should decide whether a third standalone Metal project survives |

### 2.6 `src/*/*_test*` files and where they are wired

| file:line | what | engines | GPU-free today? | suggested 1.4 handling |
|---|---|---|---|---|
| `src/artifact/gguf_reader_test.cpp` → `CMakeLists.txt:522` | GGUF reader refusals on a synthetic GGUF | shared (artifact) | yes (CPU block) | shared-layer test |
| `src/spec/{suffix_drafter,controller,draft_policy,draft_cost}_test.cpp` → `:2094-2104` | speculation components | shared (spec) | yes | shared-layer test |
| `src/program/conv_cache_test.cpp` → `:2108`; `src/prefill/failure_test.cpp` → `:2113` | conversation-cache retention; allocation-failure recovery | shared | yes | shared-layer test |
| `src/platform/memory_test.cpp` → `:2037` | working-set lock of a host region ("CPU only") | shared (platform) | blocked — inside the GPU gate, links `maya_core` + runtime | move to the CPU block in 1.4 (it IS the platform layer's test) |
| `src/kernels/cpu/{native_split,native_rows_exact,expert_multi,pool}_test.cpp` → `:2278,2284,2475,2486` | CPU-lane kernels vs ggml-cpu's dot; the worker pool | shared (kernels/cpu) | yes (x86 for two) | shared-layer test |
| `src/kernels/dequant_bf16_test.cpp` → `:2469` (built, NOT registered; qfn twin `engines/qfn/CMakeLists.txt:2548`) | device dequantizers vs the artifact's CPU dequantizers on real shards | shared + GPU engines | no — GPU runtime + the 38 GB model | manager's; keep unregistered or guard on data |
| `src/core/glm_model_test.cpp` → `:1926`; `src/core/glm_model_big_test.cpp` → `:1968` (+`glm_model_big_gen:1964`) | GLM engine gates, selftest + the 45-layer 1.2 GB fixture | saguaro-glm | no (GPU block; the big one also needs `tools/glm_big_fixture.py` + numpy) | manager's |
| `src/core/glm_pack_test.cpp` → `:1957` (built, NO `add_test`) | GLM pack | saguaro-glm | n/a — orphan target inside the GPU gate | decide in 1.4: register or drop |
| `src/metal/metal_sampler_test.cpp`, `src/metal/metal_model_test.cpp` → `cmake/metal_backend.cmake:131-156` | see 2.5 | maya-metal | sampler + `_cpu` variant yes | see 2.5 |
| `src/ik2/metal/tests/ik2_metal_{kernels,draft}_test.cpp` → `src/ik2/metal/CMakeLists.txt:42-48` | see 2.5 | saguaro-ik2-metal | no | see 2.5 |

### 2.7 Unregistered test programs under `tests/` (manual / GPU-era)

Not referenced by any CMakeLists (verified by name): `ds4_copy_cache.cpp`, `ds4_engram_ram.cpp`,
`ds4_allreduce_dma.cu`, `ds4_ar_latency.cu`, `ds4_attn_mma_test.cu`, `ds4_attn_v7t4_test.cu`,
`ds4_index_score_tc.cu`, `ds4_router_rows_test.cu`, `ds4_tab_set_buffer_sentinel.cu`, `ds4_topk_order.cu`,
`dsa_topk_parity.cu`, `hy4_attn_flash_check.cu`, `hy4_attn_tc_check.cu`, `ik2_p2p_stream.cu`,
`iq_gu_bench.cu`, `iq_mv_bench.cu`, `iq_set_bench.cu`, `tp_sync_bench.cu` — GPU kernel tests/benches run by
hand on card boxes. 1.4 should either fold them into the card-check family (`tools/card_tests/`) or delete
them; they are invisible to every automated lane today. (`tests/hip/`, `tests/core/`, `tests/platform/`
sources ARE wired — see 2.3.)

## 3. What a GPU-less CI could run AS IS today

- **Linux (ubuntu-latest):** everything `tests.yml` runs now (serve 95 files, tools ~127 files, five
  checkers, ten hand-compiled C++ steps). PLUS, with no code change — a new job configuring
  `cmake -DMAYA_BUILD_TESTS=ON` (no CUDA/HIP) and running ctest: of the 78 registrations of 2.3, 76 run
  on a Linux runner (minus the WIN32-only `ds4_copy_cache_windows_test` and the data-blocked
  `expert_parity` — `ctest -E expert_parity` until it is guarded). And `engines/qfn` standalone
  (`-DSAGUARO_BUILD_TESTS=ON -DSAGUARO_BUILD_CONVERSATION_TESTS=ON`, `SAGUARO_GGML_DIR` at the pinned
  checkout): its ~119 CPU registrations (21 + 27 + 9 + 29 + 13 + ~20), minus `expert_parity:2585` if
  the pack question bites there too. Caveat: this inventory built nothing (the
  plan's terms), so the first such job may shake out compile issues in blocks that have not been built
  CPU-only recently — the gates say they are host code, and `tests.yml:52-95` already builds eleven of
  them with bare `c++`, which is strong evidence.
- **Windows:** the tools/ suite (already attempted, `continue-on-error` — the file itself says it gates
  once green). The top-level CPU ctest blocks are mostly portable host code (several are WIN32-aware:
  `ds4_copy_cache_windows_test`, `pool_affinity_test`'s WIN32 variant); `engines/qfn`'s suite is
  Linux-only by design (`CMakeLists.txt:2574-2577`). `ds4_engram_reader_test`/`direct_file_async_test`
  are UNIX-only; the x86 intrinsics tests run on x86_64 Windows runners.
- **macOS:** `macos.yml` as today (Metal CPU subset + the build-only jobs; since MU-5 the qfn-metal job runs no test
  directly - the arena-policy unit test moved to the top-level ctest suite). A
  plain CPU-only top-level ctest build on macOS is unproven (nothing exercises it); `engines/qfn`'s
  suite is Linux-only.

## 4. The smallest changes that would open more

1. **Add the ctest CPU job** (no code): configure `-DMAYA_BUILD_TESTS=ON`, no toolkit, `ctest -E
   expert_parity` — +76 Linux tests (2.3). Optionally the same for `engines/qfn` (+~119, Linux runner,
   ggml checkout — CI already checks llama.cpp out at `tests.yml:19-28`).
2. **Guard `expert_parity`** (`CMakeLists.txt:2481`, qfn twin `engines/qfn/CMakeLists.txt:2585`) on
   `EXISTS pack/full/experts.bin` like `engines/qfn/CMakeLists.txt:551-557` does — then it joins the job
   wherever the pack exists, and skips elsewhere.
3. **Move the ~24 trapped host-only tests out of the GPU gate** (30 registrations — list at the end of
   2.3, plus qfn's `:789-830`, `:1583-1600`): they are commented "no GPU" but cannot build without a
   toolkit. This is
   exactly 1.4's point — the shared core/platform layer should build and test once, without a machine-
   specific toolkit at configure time. Biggest single widening: ~24 more tests on every GPU-less box.
4. **Fix the test-suite defaults** (`CMakeLists.txt:210-213`, `engines/qfn/CMakeLists.txt:132-135`):
   `tests/CMakeLists.txt` never existed, so both suites silently default OFF and the `add_subdirectory(tests)`
   Catch2 path (`CMakeLists.txt:2523-2525`) is dead. Either commit it, drop the condition, or default ON
   when the sources are present — today every consumer must remember `-D`.
5. **Gate the Windows tools suite** (`windows.yml:96`) once a green run proves it — the workflow's own
   stated plan; no code.
6. **Fold `tests.yml:52-95`'s ten hand-compiled `c++` steps into the ctest job** (optional cleanup): the
   same targets the job would build; duplication is drift risk.
7. **Platform-shim `engines/qfn`'s Linux-only tests** (fork, `/proc`, `sched_setaffinity` — the reason
   named at `CMakeLists.txt:2574-2575`) behind 1.4's platform layer to open a Windows GPU-less run;
   `pool_affinity_test`'s WIN32/Linux split (`engines/qfn/CMakeLists.txt:2535-2543`) is the existing pattern.
8. **Nothing to open in serve/ + tools/** — they are GPU-free today; keep them first in any lane. The one
   GPU-conditional test (`tools/test_alloc_recovery.py:114-115`) already skips cleanly.

## 5. GPU tests left to the manager (never in a GPU-less lane)

- Top-level ctest GPU block (`CMakeLists.txt:690-2075`, 88 registrations): all `*_parity`, engine gates
  (`glm_model_test`), device selftests, the HIP suite, `glm_model_big_*`, mm3/hy4/ling GPU tests, oracle
  parity (when configured). Runbook: `CONTRIBUTING.md:58-61` (V100s before merge).
- `engines/qfn` GPU block (`:519-1653`, 131) + CUDA/HIP prefill (`:2278-2325`, `:2408-2425`) +
  `native_expert_parity_*` (`:2458-2513`). Runbook: `tools/qfn/build_hip.sh:7-8` (ctest on the HIP card).
- Metal: everything in 2.5 beyond `metal_sampler_test`/`metal_model_test_cpu` (`arena_budget_test` is no longer
  Metal-territory: it moved to `runtime/mem/tests/mac_facts_test.cpp`, the top-level ctest suite, by MU-5).
- `dequant_bf16_test` (both projects) — needs the 38 GB model shards.
- `tools/ci/` T1, `tools/card_tests/` checks, `tools/accuracy/` card half, nightly GPU runs, and the 18
  orphan `tests/` programs of 2.7.

## 6. Open questions (for Ken / the 1.4 plan)

1. `tests/CMakeLists.txt` (the Catch2 suite behind `MAYA_CUDA_TESTS`, `CMakeLists.txt:2071-2074`) was never
   committed on any branch — dead reference, or missing file? 1.4 should settle it (wire or delete).
2. `expert_parity`'s data: should CI fetch/generate `pack/full/experts.bin`, or do both copies get the
   `EXISTS` guard (item 4.2)?
3. The "host-only" classification of the trapped tests (2.3/2.4) comes from their comments and link lines;
   no build was run here. The first CPU-only CI job is the verification.
4. The 18 orphan `tests/` programs (2.7): delete in 1.4, or move under a card-tests umbrella?
5. `tools/accuracy/test_vs_llamacpp.py` — no `__init__.py`; confirm whether 3.12's discovery picks it up
   (it is CPU-only either way) and name it explicitly if the lane should own it.
6. `engines/qfn/tests/sycl/test_setup_intel_prefill.py` is dead (imports a missing `sycl/setup_intel.py`);
   delete with the SYCL remnants, or restore the module?