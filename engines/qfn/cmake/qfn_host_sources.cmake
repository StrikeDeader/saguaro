# qfn_host_sources.cmake - engines/qfn's ONE source list (MU-8, PLAN-migration P4 item 5).
#
# Every host source the GPU builds (CUDA / HIP) and the Metal backend compile, listed once here with the
# per-backend seats named apart: the CUDA / HIP targets (strata_core ... strata below) and the Metal backend
# (cmake/backend_metal.cmake) both assemble their targets from these variables, so a source moves once and both
# builds see it - metal/'s old hand-kept SAGUARO_METAL_HOST_SOURCES list (deleted with metal/CMakeLists.txt) is
# gone.  The variables are plain lists of paths relative to engines/qfn; the Metal backend's additions that have
# no CUDA / HIP seat (the Mac-only sources) live in SAGUARO_QFN_SRC_METAL_EXTRA.
#
# A backend's set is the shared list plus its own seat:
#   CUDA / HIP: SAGUARO_QFN_SRC_ENGINE_CUDA  (the .cu seats, the CUDA step, the CUDA-only units)
#   Metal:      SAGUARO_QFN_SRC_ENGINE_METAL (step_metal.cpp) + SAGUARO_QFN_SRC_METAL_EXTRA

# strata_core (GPU runtime): the device, the pinned memory, the NUMA placement and the graph / weights / layout
# hosts.  The Metal backend compiles the same seats (device.cu / pinned.cu as CXX under metal_compat, set with
# set_source_files_properties in backend_metal.cmake).  P4 split's M2 (PLAN-p4-qfn-host-api step 2; the merge with
# qfn-mu8-one-cmake) seats pcie_probe.cpp + numa_placement.cpp here - not CPU-only (the probe times real
# host->device copies, the placement asks the card's NUMA node), so they ride strata_core's PUBLIC GPU runtime
# link exactly like graph.cpp's host translation unit does, and the Metal backend compiles them under metal_compat
# like the rest of this list.
set(SAGUARO_QFN_SRC_CORE
  src/core/device.cu
  src/core/pinned.cu
  src/platform/memory.cpp
  src/platform/numa.cpp
  src/platform/numa_cpus.cpp
  src/platform/pcie_probe.cpp
  src/platform/numa_placement.cpp
  src/core/numa_place.cpp
  src/core/park_numa.cpp
  src/core/graph.cpp
  src/core/weights.cpp
  src/core/layout.cpp)

# P4 split's M1 (PLAN-p4-qfn-host-api step 1; the map's config/ leaf): the Options struct (R85) +
# apply_repeatable (R09) + parse_i64_list (R13) + the read-once env helpers (R05), moved out of generate.cpp
# (include/saguaro_qfn/config/options.hpp + env.hpp).  CPU only: no model, no GPU.  The GPU builds seat it in the
# strata_config archive (the strata target links it); the Metal backend compiles the same two under metal_compat
# in strata_metal_host (the host_telemetry seat's shape - the Metal strata target compiles generate.cpp, which
# calls them, and env.cpp's SAGUARO_GPU_METAL arm reads the define strata_gpu_metal's PUBLIC export carries).
set(SAGUARO_QFN_SRC_CONFIG
  src/config/options.cpp
  src/config/env.cpp)

# The engine's composed host sources - the seat both backends share.  (The comments of the old lists ride the
# files' history; the units' PLAN tags stay in engines/qfn/CMakeLists.txt at the targets that link them.)
#   X2: qfn_prefetch.cpp is the decode-side guess's host bookkeeping, no device calls.
#   MU-6a: step.cpp is the Step interface's one model step (model_step); each backend seats its own step file
#   (step_cuda.cpp / step_metal.cpp) in its own set below.
#   p3-binding-probe: binding_selftest.cpp is the one TU that defines saguaro::mem::binding_probe, which
#   generate.cpp calls unconditionally - it joins each backend's host archive beside vmm.cpp, whose no-VMM
#   stubs it calls.
set(SAGUARO_QFN_SRC_ENGINE
  src/core/layer.cpp
  src/core/session.cpp
  src/core/expert_source.cpp
  src/core/remote_experts.cpp
  src/core/qfn_prefetch.cpp
  src/core/expert_cache.cpp
  src/core/native_head.cpp
  src/core/native_dense.cpp
  src/core/verify.cpp
  src/core/mtp.cpp
  src/core/mtp_pass.cpp
  src/core/conversation_snapshot.cpp
  src/core/conversation_state.cpp
  src/core/conversation_memory.cpp
  src/core/peer_experts.cpp
  src/core/arch_defaults.cpp
  src/core/vmm.cpp
  src/core/devnotes.cpp
  src/core/conversation_file.cpp
  src/core/session_dir.cpp
  src/core/session_log.cpp
  src/core/step.cpp
  src/program/overrides.cpp      # PLAN-p3-conv-owned-kv item 2: SAGUARO_OVERRIDE's gates (CFG-2/CFG-3), CUDA-free
  src/program/slot_binding.cpp   # PLAN-p3-conv-owned-kv item 2: the K/V binding's verdict (PERF-7) + the override
  ../../runtime/mem/src/binding_selftest.cpp)

# The CUDA / HIP seat of the engine: the .cu companions and the CUDA-only units.  (remote_expert_opt.cu,
# mtp_gguf.cpp, dflash2.cpp, dmtp.cpp and nv_defaults.cpp are the CUDA / HIP tree's; conv_chunks.cpp is
# PLAN-p3-conv-owned-kv's conversation-owned K/V chunks - the Metal build's step owns its K/V and does not
# compile it; step_cuda.cpp is MU-6a's CUDA/HIP step.)
set(SAGUARO_QFN_SRC_ENGINE_CUDA
  src/core/remote_expert_opt.cu
  src/core/mtp_gguf.cpp
  src/core/dflash2.cpp
  src/core/dmtp.cpp
  src/core/nv_defaults.cpp
  src/core/step_cuda.cpp
  src/program/conv_chunks.cpp)

# The Metal seat of the engine: MU-6a's MetalStep, which wires strata::metal_engine (window.cpp,
# strata_metal_kernels) behind the Step interface.  model_step() is MetalStep here; step_cuda.cpp is not.
set(SAGUARO_QFN_SRC_ENGINE_METAL src/core/step_metal.cpp)

# The prompt path's host seat: prefill.cpp compiles in every backend (strata_prefill on CUDA / HIP beside
# gemm.cu / kernels.cu; the Metal host archive on its own - the .cu kernels are the CUDA / HIP tree's).
set(SAGUARO_QFN_SRC_PREFILL_HOST src/prefill/prefill.cpp)

# The ngram / PLE / direct-file hosts: on CUDA / HIP they live in strata_kernels beside the .cu kernels
# (ngram.cpp shares ple.cu's geometry constants); the Metal host archive compiles the same three.
set(SAGUARO_QFN_SRC_NGRAM
  src/kernels/ngram.cpp
  src/ngram/ple_reader.cpp
  src/platform/direct_file.cpp)

# P4 item 1's units, one variable each - the strata_spec / _turbo / _sched / _platform / _obs / _model / _mem /
# _serve / _conv / _exec libraries on CUDA / HIP, the Metal host archive's entries on Metal.
set(SAGUARO_QFN_SRC_SPEC
  src/spec/suffix_drafter.cpp
  src/spec/controller.cpp
  src/spec/draft_policy.cpp
  src/spec/draft_source.cpp
  src/spec/draft_glue.cpp)      # P4 item 1: the drafting glue moved out of generate.cpp
set(SAGUARO_QFN_SRC_TURBO src/turbo/registry.cpp)
set(SAGUARO_QFN_SRC_SCHED src/sched/group_policy.cpp)
# P4 item 1's nineteenth unit: the ReadPipeline's read/run - not CPU-only (it compiles under the GPU gate on
# CUDA / HIP and under metal_compat on Metal); both backends compile it.
set(SAGUARO_QFN_SRC_SCHED_GPU src/sched/read_run.cpp)
set(SAGUARO_QFN_SRC_PLATFORM src/platform/host_telemetry.cpp)
set(SAGUARO_QFN_SRC_OBS src/obs/batch_stall.cpp)
set(SAGUARO_QFN_SRC_MODEL src/model/control_vectors.cpp)
set(SAGUARO_QFN_SRC_MEM src/mem/chunk_plan.cpp)
set(SAGUARO_QFN_SRC_SERVE
  src/serve/admission_parse.cpp
  src/serve/read_beat.cpp)
set(SAGUARO_QFN_SRC_CONV src/conv/session_identity.cpp)
set(SAGUARO_QFN_SRC_EXEC src/exec/stage_serve.cpp)

# The strata program (OUTPUT_NAME saguaro-qfn on every backend): generate.cpp and the evictables' glue, the
# layer split's search and the platform lock library's one source.
# qfn-host-u1a-143 (unit 1a): the load entry - main()'s argv/settings/env resolution moved verbatim into
# QfnEngine::load() (models/qfn/qfn_engine.hpp); generate.cpp keeps the seat (the load() call + the
# LoadState rebinds).  Both backends compile it: generate.cpp's main() calls load() on every backend.
set(SAGUARO_QFN_SRC_PROGRAM
  src/program/generate.cpp
  ../../models/qfn/qfn_engine.cpp
  ../../models/qfn/qfn_prompt.cpp
  ../../models/qfn/qfn_state.cpp
  ../../models/qfn/qfn_read.cpp
  ../../models/qfn/qfn_step.cpp     # the host's decode step over the stages
  ../../models/qfn/qfn_turbo.cpp
  ../../models/qfn/qfn_tier.cpp      # the adaptive expert tier, the resident RAM copy, the elastic K/V
  ../../models/qfn/qfn_resident.cpp
  ../../models/qfn/qfn_kv_room.cpp
  ../../models/qfn/qfn_split.cpp    # the layer split's windows, shared with the model host
  src/program/load_helpers.cpp      # the helpers generate.cpp and the load share
  src/program/evict_experts.cpp
  src/program/evict_conversations.cpp
  src/program/evict_ple_cache.cpp   # p3-grow-path: the glue's Broker walks evict_registry()'s two evictables
  src/exec/split_search.cpp         # P4 item 1's thirteenth unit
  ../../runtime/platform/src/lock.cpp)   # p3-memory-modes (MEM-11): the platform lock library's one source

# The Metal backend's own sources - no CUDA / HIP seat:
#   loop_adapter_stub.cpp: the Metal tree's loop-adapter stub;
#   the CPU expert kernels the Metal engine links (the x86 AVX-512 seats - expert.cpp / q2_avx2.cpp - are not
#   among them; strata_kernels_cpu keeps its own list on CUDA / HIP).
set(SAGUARO_QFN_SRC_METAL_EXTRA
  src/kernels/loop_adapter_stub.cpp
  src/kernels/cpu/pool.cpp
  src/kernels/cpu/expert_layout.cpp
  src/kernels/cpu/native_expert.cpp
  src/kernels/cpu/hadamard.cpp
  src/kernels/cpu/tq_cpu.cpp)

# The Metal strata program's own source: MU-2's Mac pressure sampler (the thin adapter - the Apple API calls
# live only there), compiled into the engine the way the top tree seats it as saguaro_mem_mac_pressure;
# __APPLE__-gated inside.
set(SAGUARO_QFN_SRC_PROGRAM_METAL ../../runtime/mem/platform/mac/mac_pressure.cpp)