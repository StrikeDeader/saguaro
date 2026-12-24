# metal/ - Strata on Apple Silicon (Metal), MAC-PLAN.md.  Its own CMake project like sycl/, macOS only, never part of
# the CUDA / HIP / SYCL builds.
#
# Two parts:
#   * the kernel tree (mac-kern): the runtime face src/mtl_rt.*, the MSL kernels kernels/*.metal (compiled at run time),
#     CPU references src/ref_*.cpp and the parity / bench programs tests/*.cpp;
#   * the engine (mac-design): the shared host sources from ../src, UNCHANGED - include/metal_compat goes first on the
#     include path and gives them the CUDA runtime names on Metal, as include/saguaro_qfn/hip_compat does on HIP - over
#     the Metal device runtime src/gpu/runtime.cpp (metal-cpp) and the kernel library src/engine/*.
#
#   cmake -S metal -B build-metal -G Ninja -DCMAKE_BUILD_TYPE=Release -DMETAL_CPP_DIR=... [-DSAGUARO_GGML_DIR=...]
#   ninja -C build-metal
cmake_minimum_required(VERSION 3.24)
# the options of 1.2.5 lost their old STRATA_ names with no aliases: one clear refusal, naming the SAGUARO_* one
include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/saguaro_old_names.cmake)
project(strata_metal LANGUAGES C CXX OBJCXX)

if(NOT APPLE)
  message(FATAL_ERROR "metal/ builds on macOS only")
endif()

# The engine build stamp (PLAN-build-stamp-1310 item 1): the top project's saguaro.py hashes engines/qfn's tree
# (tools/build_stamp.py) and hands the digest here for the Metal build of saguaro-qfn; compiled into the engine and
# printed on its first load line.  Empty (a hand cmake of metal/ alone): "unknown".
set(SAGUARO_BUILD_STAMP "" CACHE STRING "the engine build stamp saguaro.py computed at build time (empty: unknown)")
if(SAGUARO_BUILD_STAMP STREQUAL "")
  set(_strata_metal_build_stamp "unknown")
else()
  set(_strata_metal_build_stamp "${SAGUARO_BUILD_STAMP}")
endif()
add_compile_definitions(SAGUARO_BUILD_STAMP="${_strata_metal_build_stamp}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O2")
set(CMAKE_OBJCXX_FLAGS_RELEASE "-O2")

get_filename_component(SAGUARO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(GGML_COMMON "${SAGUARO_ROOT}/third_party/ggml/ggml-common.h")

# ---- the kernel tree (mac-kern) ------------------------------------------------------------------------------------
# gguf_lite.cpp is gone from this list: PLAN-p8 item 5 moved the Metal tree's GGUF parsing onto the shared
# artifact reader (mtl_artifact below); the engine's model container is src/engine/model_file.hpp.
add_library(mtl_rt STATIC src/mtl_rt.mm src/ref_quant.cpp)
# MU-1: src/mtl_ledger.hpp (the recording route) reads the Ledger's headers from runtime/mem/include and (MU-5) the
# footprint-mode switch from runtime/mem/platform/mac/mac_memory.hpp; PUBLIC so the engine and the kernel-tree tests
# that include mtl_rt.h see them too
target_include_directories(mtl_rt PUBLIC src ${SAGUARO_ROOT}/third_party/ggml ${SAGUARO_ROOT}/include
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../../runtime/mem/include
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../../runtime/mem)
target_compile_options(mtl_rt PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
target_compile_definitions(mtl_rt PRIVATE
  SAGUARO_GGML_COMMON_DEFAULT="${GGML_COMMON}"
  SAGUARO_METAL_KERNELS_DEFAULT="${CMAKE_CURRENT_SOURCE_DIR}/kernels")
target_link_libraries(mtl_rt PUBLIC "-framework Metal" "-framework Foundation")

# PLAN-p8 item 5: the shared artifact reader (runtime/artifact) - artifact::Source + GgufSource over the strata
# GGUF reader, the one model reader the engine moves onto.  This is a standalone project, so the top-level
# CMake's saguaro_artifact target is not visible here and the library's sources are compiled here instead: the
# same three, the same two include seats (PUBLIC the artifact headers, PRIVATE engines/qfn/include for
# gguf_source.cpp's pimpl over saguaro_qfn/artifact/gguf_reader.hpp).  maya_warnings is a top-level target and is not
# linked here; the sources are -Wall -Wextra clean anyway (the top-level build pins that).
add_library(mtl_artifact STATIC
  ${SAGUARO_ROOT}/../../runtime/artifact/src/source.cpp
  ${SAGUARO_ROOT}/../../runtime/artifact/src/gguf_source.cpp
  ${SAGUARO_ROOT}/../../runtime/artifact/src/qfn_source.cpp)
target_include_directories(mtl_artifact PUBLIC ${SAGUARO_ROOT}/../../runtime/artifact/include)
target_include_directories(mtl_artifact PRIVATE ${SAGUARO_ROOT}/include)

file(GLOB SAGUARO_METAL_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp)
list(REMOVE_ITEM SAGUARO_METAL_TESTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_hello.cpp)
foreach(src ${SAGUARO_METAL_TESTS})
  get_filename_component(t ${src} NAME_WE)
  add_executable(${t} ${src})
  target_link_libraries(${t} PRIVATE mtl_rt mtl_artifact)
endforeach()
target_include_directories(big_block_test PRIVATE ${SAGUARO_ROOT}/include)
add_test(NAME big_block_test COMMAND big_block_test)

# ---- the device runtime and the engine (mac-design) ---------------------------------------------------------------
set(METAL_CPP_DIR "" CACHE PATH "metal-cpp headers (https://developer.apple.com/metal/cpp/), e.g. metal-cpp_26")
if(NOT EXISTS "${METAL_CPP_DIR}/Metal/Metal.hpp")
  message(STATUS "strata metal: METAL_CPP_DIR is not set: the device runtime and the engine are not built")
  return()
endif()

# p2-ledger-lib: mem::'s Metal backend - the SAME one source as the CUDA and HIP backends
# (runtime/mem/src/backend_cuda.cpp, ARCH 14: "CUDA and HIP from one source"), compiled here under
# metal_compat (ARCH 17.1: "mem:: gets a Metal backend under that shim"): every cudaX name resolves
# through metal_compat to strata::gpu's Metal implementation. Nothing calls it yet (observe-only;
# PLAN-migration P2 item 4 routes the engines' allocations through the Ledger).
add_library(strata_gpu_metal STATIC src/gpu/runtime.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../runtime/mem/src/backend_cuda.cpp)
target_include_directories(strata_gpu_metal BEFORE PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include/metal_compat
                           ${CMAKE_CURRENT_SOURCE_DIR}/include ${SAGUARO_ROOT}/include
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../../runtime/mem/include
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../../runtime/mem)   # MU-5: platform/mac/mac_memory.hpp
target_include_directories(strata_gpu_metal SYSTEM PUBLIC ${METAL_CPP_DIR})
target_compile_definitions(strata_gpu_metal PUBLIC SAGUARO_GPU_METAL=1)
target_link_libraries(strata_gpu_metal PUBLIC "-framework Metal" "-framework Foundation" "-framework QuartzCore")

add_library(strata_core_metal STATIC ${SAGUARO_ROOT}/src/core/graph.cpp)
target_link_libraries(strata_core_metal PUBLIC strata_gpu_metal)
add_executable(runtime_hello tests/runtime_hello.cpp)
target_link_libraries(runtime_hello PRIVATE strata_core_metal)
enable_testing()
add_test(NAME runtime_hello COMMAND runtime_hello)
# the host sampler the engine picks sampled / penalised / biased tokens with (include/saguaro_qfn/kernels/host_sampler.hpp)
# against the kernels' mirror (CPU, header-only).  runtime/sample/include: host_sampler.hpp reads the sampler
# chain header, which since p8-one-sampler aliases the runtime's one sampler (saguaro::sample).
add_executable(host_sampler_test ${SAGUARO_ROOT}/tests/core/host_sampler_test.cpp)
target_include_directories(host_sampler_test PRIVATE ${SAGUARO_ROOT}/include
                           ${SAGUARO_ROOT}/../../runtime/sample/include)
add_test(NAME host_sampler_test COMMAND host_sampler_test)
# batch-logit-bias: a batch slot's logit_bias (the slot key's bound and ids, the redraw decision, the bias's order;
# CPU, header-only) - metal_sample_rows applies it through the same RowSampler
add_executable(slot_logit_bias_test ${SAGUARO_ROOT}/tests/core/slot_logit_bias_test.cpp)
target_include_directories(slot_logit_bias_test PRIVATE ${SAGUARO_ROOT}/include
                           ${SAGUARO_ROOT}/../../runtime/sample/include)
add_test(NAME slot_logit_bias_test COMMAND slot_logit_bias_test)

# The engine: ggml (the native expert formats' type traits and ggml-cpu) from a llama.cpp checkout at the commit the
# PC build pins (CMakeLists.txt: 3cf03257).
option(SAGUARO_METAL_ENGINE "Build the engine (strata) for Metal" ON)
set(SAGUARO_GGML_DIR "" CACHE PATH "llama.cpp checkout at the pinned commit")
if(NOT SAGUARO_METAL_ENGINE)
  return()
endif()
if(NOT EXISTS "${SAGUARO_GGML_DIR}/ggml/CMakeLists.txt")
  message(FATAL_ERROR "SAGUARO_GGML_DIR='${SAGUARO_GGML_DIR}' is not a llama.cpp checkout")
endif()
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_STATIC ON CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_BLAS OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory(${SAGUARO_GGML_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)

set(S ${SAGUARO_ROOT}/src)
set(SAGUARO_METAL_HOST_SOURCES
  ${S}/core/device.cu ${S}/core/pinned.cu ${S}/platform/memory.cpp ${S}/core/graph.cpp ${S}/core/weights.cpp ${S}/core/layout.cpp
  ${S}/core/layer.cpp ${S}/core/session.cpp ${S}/core/expert_source.cpp ${S}/core/remote_experts.cpp ${S}/core/expert_cache.cpp
  ${S}/core/qfn_prefetch.cpp   # X2: host bookkeeping the dispatch links against (the switch itself is never wired on Metal)
  ${S}/core/native_head.cpp ${S}/core/native_dense.cpp ${S}/core/verify.cpp ${S}/core/mtp.cpp ${S}/core/mtp_pass.cpp
  ${S}/core/conversation_snapshot.cpp ${S}/core/conversation_state.cpp ${S}/core/conversation_memory.cpp
  ${S}/core/peer_experts.cpp ${S}/core/arch_defaults.cpp ${S}/core/vmm.cpp ${S}/core/devnotes.cpp ${S}/core/conversation_file.cpp
  ${S}/core/step.cpp ${S}/core/step_metal.cpp   # MU-6a: the Step interface's one model step (model_step) + MetalStep, which wires strata::metal_engine (window.cpp, strata_metal_kernels) behind the interface; the shared host sources above reach the step through model_step() at the rewired seam.  step_cuda.cpp (the CUDA/HIP seat) is not listed - model_step is MetalStep here.  UNBUILT on Linux; the Mac (mu-6b) builds + tests it
  ${S}/kernels/ngram.cpp ${S}/kernels/loop_adapter_stub.cpp ${S}/ngram/ple_reader.cpp ${S}/platform/direct_file.cpp
  ${S}/prefill/prefill.cpp
  ${S}/core/session_dir.cpp ${S}/core/session_log.cpp ${S}/core/numa_place.cpp   # Saguaro: saved conversations, the
  ${S}/platform/numa.cpp ${S}/platform/numa_cpus.cpp ${S}/core/park_numa.cpp     # session log, NUMA placement and the
  # X3 park-NUMA hooks (generate.cpp calls park_numa_enable/on unconditionally; all three are no-ops off Linux)
  ${S}/spec/suffix_drafter.cpp ${S}/spec/controller.cpp ${S}/spec/draft_policy.cpp ${S}/spec/draft_source.cpp
  ${S}/spec/draft_glue.cpp   # P4 item 1: the drafting glue moved out of generate.cpp (saguaro_qfn/spec/draft_glue.hpp)
  ${S}/turbo/registry.cpp    # P4 item 1's second unit: the turbo registry moved out of generate.cpp (saguaro_qfn/turbo/registry.hpp)
  ${S}/sched/group_policy.cpp   # P4 item 1's third unit: the batch-group policy moved out of generate.cpp (saguaro_qfn/sched/group_policy.hpp)
  ${S}/model/control_vectors.cpp   # P4 item 1's eleventh unit: the control vector loader moved out of generate.cpp (saguaro_qfn/model/control_vectors.hpp)
  ${S}/platform/host_telemetry.cpp   # P4 item 1's eighth unit: the host-memory telemetry + the disk/IO probes moved out of generate.cpp (saguaro_qfn/platform/host_telemetry.hpp)
  ${S}/mem/chunk_plan.cpp   # P4 item 1's twelfth unit: the chunk plan moved out of generate.cpp (saguaro_qfn/mem/chunk_plan.hpp); not CPU-only - it compiles under metal_compat like the prefill sources above
  ${S}/obs/batch_stall.cpp   # int-14i integration fix (the int-14h 39669772d shape, for p4-unit-9): the batch stall detector + the stall report + the adaptive-tier readers moved out of generate.cpp (saguaro_qfn/obs/batch_stall.hpp); the Metal strata target compiles generate.cpp, which calls them, and the move listed the file in the CUDA / HIP build only
  ${S}/conv/session_identity.cpp   # P4 item 1's fourteenth unit: the session identity + the ckpt-usage counters + the park/spill preflight moved out of generate.cpp (saguaro_qfn/conv/session_identity.hpp); not CPU-only - it compiles under metal_compat like the prefill sources above
  ${S}/exec/stage_serve.cpp   # P4 item 1's seventeenth unit: the stage serve threads moved out of generate.cpp (saguaro_qfn/exec/stage_serve.hpp); not CPU-only - the moved types' serve loop needs strata::core::Verifier whole, and verify.hpp reaches <cuda_runtime.h> - it compiles under metal_compat like the host sources above
  ${S}/serve/admission_parse.cpp   # P4 item 1's fifteenth unit: the admission line parse moved out of generate.cpp (saguaro_qfn/serve/admission_parse.hpp); the unit's functions are header-inline templates the Metal strata target's generate.cpp instantiates, and this seat compiles the header under metal_compat like the sources above
  ${S}/sched/read_run.cpp   # P4 item 1's nineteenth unit: the ReadPipeline's read/run moved out of generate.cpp (src/sched/read_run.hpp); not CPU-only - it compiles under metal_compat like the chunk_plan / batch_stall sources above
  ${S}/serve/read_beat.cpp   # P4 item 1's sixteenth unit: the fast-lane read + the decode-turn gate's figures moved out of generate.cpp (saguaro_qfn/serve/read_beat.hpp); the unit's fl_take is a header-inline template the Metal strata target's generate.cpp instantiates, and this seat holds the unit's env reads (the map's C5) + the gate's definition, compiled under metal_compat like the sources above
  ${S}/kernels/cpu/pool.cpp ${S}/kernels/cpu/expert_layout.cpp ${S}/kernels/cpu/native_expert.cpp
  ${S}/kernels/cpu/hadamard.cpp ${S}/kernels/cpu/tq_cpu.cpp)   # Gyro: the Hadamard rotation, the scalar trellis rows
list(APPEND SAGUARO_METAL_HOST_SOURCES   # PLAN-p3-conv-owned-kv (REVIEW-RESULT B2): generate.cpp's start block calls
  ${S}/program/overrides.cpp ${S}/program/slot_binding.cpp)   # both unconditionally (the SAGUARO_OVERRIDE gates and
  # the K/V binding verdict's table); the CUDA/HIP tree seats them in strata_engine, so Metal's link needs them too
set_source_files_properties(${S}/core/device.cu ${S}/core/pinned.cu PROPERTIES LANGUAGE CXX)

# The kernel library: Metal implementations (src/engine/*.cpp) and, for every entry point not ported yet, a stub
# that stops the engine with the entry point's name (src/engine/stubs.cpp, generated by tools/gen_stubs.py).
file(GLOB SAGUARO_METAL_ENGINE_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/*.cpp)

# p3-binding-probe (REVIEW-RESULT finding 1): binding_selftest.cpp - the shared host source ${S}/program/generate.cpp
# (the strata executable below) calls saguaro::mem::binding_probe unconditionally, and this is the one translation unit
# that defines it (the CUDA/HIP build adds it to strata_engine under its own guard, engines/qfn/CMakeLists.txt:1001).
# It compiles under metal_compat like the other shared host sources (every cudaX name it uses - cudaMemcpy /
# DeviceSynchronize / GetDevice / SetDevice / Success - metal_compat's cuda_runtime.h provides), and it joins THIS
# archive beside ${S}/core/vmm.cpp, whose no-VMM stubs it calls (vmm_available -> false, vmm.hpp's "Metal ... no
# virtual memory" branch): the probe then resolves within one archive (no cross-archive link order to get wrong) and
# answers `copy` on Metal, as ARCH 17.1 says. runtime/mem/include reaches it through strata_gpu_metal's PUBLIC
# export (the backend_cuda.cpp line above).
add_library(strata_metal_host STATIC ${SAGUARO_METAL_HOST_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../runtime/mem/src/binding_selftest.cpp)
# ${SAGUARO_ROOT}/../include: the repo root's include/, for the generated per-arch rows header
# (saguaro/config/arch_rows_generated.hpp) that core/arch_defaults.cpp reads (PLAN-p6-arch-rows, P6 item 6)
# runtime/sample/include: since p8-one-sampler the shared host sources read the one sampler's headers
# (saguaro_qfn/kernels/sampler.hpp aliases saguaro::sample; the Mac sampling's host_sampler.hpp reads its rng) -
# the CUDA tree gives the same path directory-wide (engines/qfn/CMakeLists.txt), the Mac build names it here
target_include_directories(strata_metal_host PUBLIC ${SAGUARO_ROOT}/include ${SAGUARO_ROOT}/../../include ${S}/core ${SAGUARO_ROOT}/third_party/ggml
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../../runtime/sample/include
                           ${SAGUARO_GGML_DIR}/ggml/include ${SAGUARO_GGML_DIR}/ggml/src ${SAGUARO_GGML_DIR}/ggml/src/ggml-cpu)
# p8-one-sampler on Metal: saguaro_qfn/kernels/sampler.hpp includes saguaro/sample/chain.hpp (runtime/sample, header-only),
# as engines/qfn/CMakeLists.txt adds for the CUDA / HIP build - PUBLIC so the engine and its tests see it too
target_include_directories(strata_metal_host PUBLIC ${SAGUARO_ROOT}/../../runtime/sample/include)
target_compile_definitions(strata_metal_host PUBLIC SAGUARO_NATIVE_EXPERTS=1 STRATA_VERSION="0.1.48-metal")
target_compile_options(strata_metal_host PRIVATE -Wno-unused-parameter -Wno-deprecated-declarations)
target_link_libraries(strata_metal_host PUBLIC strata_gpu_metal ggml-cpu ggml-base)

add_library(strata_metal_kernels STATIC ${SAGUARO_METAL_ENGINE_SOURCES})
# MU-5 (1.4 P3 item 17): the arena-budget rule's new home - runtime/mem/platform/mac_facts.hpp, moved out of
# src/engine/arena_budget.h; window.cpp and stream.cpp include it as "platform/mac_facts.hpp"
target_include_directories(strata_metal_kernels PRIVATE src ${SAGUARO_ROOT}/third_party/ggml
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../../runtime/mem)
target_compile_definitions(strata_metal_kernels PRIVATE
  SAGUARO_GGML_COMMON_DEFAULT="${GGML_COMMON}" SAGUARO_METAL_KERNELS_DEFAULT="${CMAKE_CURRENT_SOURCE_DIR}/kernels"
  SAGUARO_METAL_ENGINE_KERNELS_DEFAULT="${CMAKE_CURRENT_SOURCE_DIR}/src/engine/msl"
  SAGUARO_METAL_DATA_DEFAULT="${SAGUARO_ROOT}/data")
# the kernels' argument structs are braced from the model's sizes, variables since one binary runs both shapes
target_compile_options(strata_metal_kernels PRIVATE -Wno-c++11-narrowing)
# mtl_artifact: the engine's model container (src/engine/model_file.hpp) reads the model through GgufSource
target_link_libraries(strata_metal_kernels PUBLIC strata_metal_host mtl_rt mtl_artifact)

add_executable(strata ${S}/program/generate.cpp ${S}/program/evict_conversations.cpp
  ${S}/program/evict_experts.cpp ${S}/program/evict_ple_cache.cpp   # p3-grow-path: the glue's Broker walks evict_registry()'s two evictables; the expert give-way's class was a pre-existing gap here (the CUDA / HIP build has always compiled it)
  ${S}/exec/split_search.cpp   # P4 item 1's thirteenth unit: the layer split's search moved out of generate.cpp (saguaro_qfn/exec/split_search.hpp)
  # p3-memory-modes (MEM-11, ARCH 5.7): the platform lock library's one source, compiled into the
  # engine (the CUDA / HIP tree seats it in the strata target the same way).  On macOS its mlock path
  # is empty (ARCH 17.1: the wired-limit check is the whole of dedicated there) and the load line says
  # the Metal heaps lock at P10.
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../runtime/platform/src/lock.cpp
  # MU-2 (PLAN-mu-2-mac-drain): MU-3's Mac pressure sampler (the thin adapter - the Apple API calls
  # live only there), compiled into the engine the way the top tree seats it as saguaro_mem_mac_pressure
  # (this project cannot see that target): generate.cpp's fmonitor sets Samplers::mac to it and the
  # arena's unified drain acts on its asks.  __APPLE__-gated inside; the Mac build is its check.
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../runtime/mem/platform/mac/mac_pressure.cpp)
# P3 (p3-engine-settings): --settings-file's reader (saguaro_qfn/core/settings_file.hpp) takes the top tree's
# JSON reader (src/strata_fmt/sf_json.h) the way the engine takes Saguaro's shared hip_compat layer: the
# include path crosses the trees ("strata_fmt/sf_json.h")
target_include_directories(strata PRIVATE "${SAGUARO_ROOT}/../../src")
# P3 (p3-plan-at-load; CTX-3a): the plan at load's Metal facts read the engine's own macOS keep-free
# (mac_facts.hpp's arena_keep - the one place that formula lives; MU-5 moved it from src/engine/arena_budget.h
# to runtime/mem/platform/), so the plan's OS allowance cannot drift from what the engine actually keeps beside macOS
target_include_directories(strata PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../runtime/mem)
# p3-evict-conversations: the conversations' evictables read the compiled give-way table from the top
# tree's include/ (the same crossing the CUDA / HIP build makes)
target_include_directories(strata PRIVATE "${SAGUARO_ROOT}/../../include")
# p3-memory-modes (MEM-11): the platform lock library's headers (saguaro/platform/lock.hpp) - the
# engine's dedicated load's wired-limit check and figures read it
target_include_directories(strata PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../../runtime/platform/include")
# p3-grow-path: the glue reads the claim book from runtime/conv/include (runtime/mem/include reaches this
# target through strata_gpu_metal's PUBLIC include dirs)
target_include_directories(strata PRIVATE "${SAGUARO_ROOT}/../../runtime/conv/include")
target_link_libraries(strata PRIVATE strata_metal_kernels strata_metal_host strata_metal_kernels)
set_target_properties(strata PROPERTIES OUTPUT_NAME saguaro-qfn)   # Saguaro: the program's name, as the CUDA / HIP
                                                                # build's (the target keeps Strata's)
