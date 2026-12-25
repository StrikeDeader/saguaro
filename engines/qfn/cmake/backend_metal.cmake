# backend_metal.cmake - the Metal backend of the one CMake (MU-8, PLAN-migration P4 item 5): SAGUARO_BACKEND=metal
# reaches here from engines/qfn/CMakeLists.txt and nothing else of the tree is configured.  It replaces
# metal/'s own CMake project (deleted with this step): the same two parts, over engines/qfn's one source list
# (cmake/qfn_host_sources.cmake) instead of metal/'s hand-kept one.
#
#   * the kernel tree (mac-kern): the runtime face metal/src/mtl_rt.*, the MSL kernels metal/kernels/*.metal
#     (compiled at run time), the CPU references metal/src/ref_*.cpp and the parity / bench programs
#     metal/tests/*.cpp;
#   * the engine (mac-design): the shared host sources from src/ (the one list), UNCHANGED - metal/include/
#     metal_compat goes first on the include path and gives them the CUDA runtime names on Metal, as
#     include/saguaro_qfn/hip_compat does on HIP - over the Metal device runtime metal/src/gpu/runtime.cpp
#     (metal-cpp) and the kernel library metal/src/engine/*.
#
#   cmake -S engines/qfn -B build-metal/qfn -DSAGUARO_BACKEND=metal -DCMAKE_BUILD_TYPE=Release
#         -DMETAL_CPP_DIR=... [-DSAGUARO_GGML_DIR=...]
#   cmake --build build-metal/qfn --target strata        (the program saguaro-qfn - the target keeps its name)
#
# The build stamp is NOT plumbed here (MU-8: metal/'s own SAGUARO_BUILD_STAMP block went with its CMakeLists.txt):
# the one tree's stamp reaches every target - engines/qfn's own SAGUARO_BUILD_STAMP above the include, or the top
# project's when this tree joins it.  Empty: "unknown", as before.
if(NOT APPLE)
  message(FATAL_ERROR "SAGUARO_BACKEND=metal builds on macOS only")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
# The old metal/ project's default (the MU-8 review's N4): a hand `cmake -DSAGUARO_BACKEND=metal` with no
# -DCMAKE_BUILD_TYPE still gets Release, where metal/ alone used to default to it.  Every documented path
# (saguaro.py's Metal set-up, the qfn-metal CI job, metal/tests/gyro_parity.sh) passes Release explicitly.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# The Metal build's Release is -O2 as metal/'s own project's was (the tree's default Release flags stay untouched
# for the CUDA / HIP builds - nothing else configures on this path).
set(CMAKE_CXX_FLAGS_RELEASE "-O2")
set(CMAKE_OBJCXX_FLAGS_RELEASE "-O2")
enable_language(OBJCXX)

set(SAGUARO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")   # engines/qfn, as metal/CMakeLists.txt's SAGUARO_ROOT was
set(GGML_COMMON "${SAGUARO_ROOT}/third_party/ggml/ggml-common.h")

# ---- the kernel tree (mac-kern) ------------------------------------------------------------------------------------
# gguf_lite.cpp is gone from this list: PLAN-p8 item 5 moved the Metal tree's GGUF parsing onto the shared
# artifact reader (mtl_artifact below); the engine's model container is metal/src/engine/model_file.hpp.
add_library(mtl_rt STATIC metal/src/mtl_rt.mm metal/src/ref_quant.cpp)
# MU-1: metal/src/mtl_ledger.hpp (the recording route) reads the Ledger's headers from runtime/mem/include and
# (MU-5) the footprint-mode switch from runtime/mem/platform/mac/mac_memory.hpp; PUBLIC so the engine and the
# kernel-tree tests that include mtl_rt.h see them too
target_include_directories(mtl_rt PUBLIC metal/src ${SAGUARO_ROOT}/third_party/ggml ${SAGUARO_ROOT}/include
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/mem/include
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/mem)
target_compile_options(mtl_rt PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
target_compile_definitions(mtl_rt PRIVATE
  SAGUARO_GGML_COMMON_DEFAULT="${GGML_COMMON}"
  SAGUARO_METAL_KERNELS_DEFAULT="${CMAKE_CURRENT_SOURCE_DIR}/metal/kernels")
target_link_libraries(mtl_rt PUBLIC "-framework Metal" "-framework Foundation")

# PLAN-p8 item 5: the shared artifact reader (runtime/artifact) - artifact::Source + GgufSource over the strata
# GGUF reader, the one model reader the engine moves onto.  The top-level CMake's saguaro_artifact target is not
# this build's and the library's sources are compiled here instead: the same three, the same two include seats
# (PUBLIC the artifact headers, PRIVATE engines/qfn/include for gguf_source.cpp's pimpl over
# saguaro_qfn/artifact/gguf_reader.hpp).  maya_warnings is a top-level target and is not linked here; the sources are
# -Wall -Wextra clean anyway.
add_library(mtl_artifact STATIC
  ${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/artifact/src/source.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/artifact/src/gguf_source.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/artifact/src/qfn_source.cpp)
target_include_directories(mtl_artifact PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/artifact/include)
target_include_directories(mtl_artifact PRIVATE ${SAGUARO_ROOT}/include)

file(GLOB SAGUARO_METAL_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/metal/tests/*.cpp)
list(REMOVE_ITEM SAGUARO_METAL_TESTS ${CMAKE_CURRENT_SOURCE_DIR}/metal/tests/runtime_hello.cpp)
foreach(src ${SAGUARO_METAL_TESTS})
  get_filename_component(t ${src} NAME_WE)
  add_executable(${t} ${src})
  target_link_libraries(${t} PRIVATE mtl_rt mtl_artifact)
endforeach()
enable_testing()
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
# through metal_compat to strata::gpu's Metal implementation.
add_library(strata_gpu_metal STATIC metal/src/gpu/runtime.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/mem/src/backend_cuda.cpp)
target_include_directories(strata_gpu_metal BEFORE PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/metal/include/metal_compat
                           ${CMAKE_CURRENT_SOURCE_DIR}/metal/include ${SAGUARO_ROOT}/include
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/mem/include
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/mem)   # MU-5: platform/mac/mac_memory.hpp
target_include_directories(strata_gpu_metal SYSTEM PUBLIC ${METAL_CPP_DIR})
target_compile_definitions(strata_gpu_metal PUBLIC SAGUARO_GPU_METAL=1)
target_link_libraries(strata_gpu_metal PUBLIC "-framework Metal" "-framework Foundation" "-framework QuartzCore")

add_library(strata_core_metal STATIC ${SAGUARO_ROOT}/src/core/graph.cpp)
target_link_libraries(strata_core_metal PUBLIC strata_gpu_metal)
add_executable(runtime_hello metal/tests/runtime_hello.cpp)
target_link_libraries(runtime_hello PRIVATE strata_core_metal)
add_test(NAME runtime_hello COMMAND runtime_hello)
add_test(NAME runtime_hello_fault COMMAND runtime_hello fault)
add_test(NAME runtime_hello_fault_silent COMMAND runtime_hello fault silent)
# the host sampler the engine picks sampled / penalised / biased tokens with (include/saguaro_qfn/kernels/host_sampler.hpp)
# against the kernels' mirror (CPU, header-only).  runtime/sample/include: host_sampler.hpp reads the sampler
# chain header, which since p8-one-sampler aliases the runtime's one sampler (saguaro::sample).
add_executable(host_sampler_test ${SAGUARO_ROOT}/tests/core/host_sampler_test.cpp)
target_include_directories(host_sampler_test PRIVATE ${SAGUARO_ROOT}/include
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/sample/include)
add_test(NAME host_sampler_test COMMAND host_sampler_test)
# batch-logit-bias: a batch slot's logit_bias (the slot key's bound and ids, the redraw decision, the bias's order;
# CPU, header-only) - metal_sample_rows applies it through the same RowSampler
add_executable(slot_logit_bias_test ${SAGUARO_ROOT}/tests/core/slot_logit_bias_test.cpp)
target_include_directories(slot_logit_bias_test PRIVATE ${SAGUARO_ROOT}/include
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/sample/include)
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

# MU-8: the engine's host sources are engines/qfn's one list (cmake/qfn_host_sources.cmake, included above the
# SAGUARO_BACKEND hook) - the shared hosts, the Metal step's seat (step_metal.cpp: MU-6a's MetalStep, which wires
# strata::metal_engine behind the Step interface; step_cuda.cpp is not listed - model_step is MetalStep here) and
# the Metal-only seats.  binding_selftest.cpp rides SAGUARO_QFN_SRC_ENGINE (p3-binding-probe: generate.cpp calls
# saguaro::mem::binding_probe unconditionally and this is the one TU that defines it; it compiles under
# metal_compat like the other shared host sources and joins THIS archive beside ${SAGUARO_ROOT}/src/core/vmm.cpp,
# whose no-VMM stubs it calls).
add_library(strata_metal_host STATIC
  ${SAGUARO_QFN_SRC_CORE}
  ${SAGUARO_QFN_SRC_CONFIG}
  ${SAGUARO_QFN_SRC_ENGINE}
  ${SAGUARO_QFN_SRC_ENGINE_METAL}
  ${SAGUARO_QFN_SRC_PREFILL_HOST}
  ${SAGUARO_QFN_SRC_NGRAM}
  ${SAGUARO_QFN_SRC_SPEC}
  ${SAGUARO_QFN_SRC_TURBO}
  ${SAGUARO_QFN_SRC_SCHED}
  ${SAGUARO_QFN_SRC_SCHED_GPU}
  ${SAGUARO_QFN_SRC_PLATFORM}
  ${SAGUARO_QFN_SRC_OBS}
  ${SAGUARO_QFN_SRC_MODEL}
  ${SAGUARO_QFN_SRC_MEM}
  ${SAGUARO_QFN_SRC_SERVE}
  ${SAGUARO_QFN_SRC_CONV}
  ${SAGUARO_QFN_SRC_EXEC}
  ${SAGUARO_QFN_SRC_METAL_EXTRA})
# ${SAGUARO_ROOT}/../../include: the repo root's include/, for the generated per-arch rows header
# (saguaro/config/arch_rows_generated.hpp) that core/arch_defaults.cpp reads (PLAN-p6-arch-rows, P6 item 6).
# runtime/sample/include: since p8-one-sampler the shared host sources read the one sampler's headers
# (saguaro_qfn/kernels/sampler.hpp aliases saguaro::sample) - PUBLIC so the engine and its tests see it too.
# (The directory-scope include_directories above the hook already carry runtime/mem, runtime/mem/include,
# runtime/platform/include, the repo's include/ and runtime/sample/include into every target of this tree; the
# seats are named here as metal/CMakeLists.txt named them.)
target_include_directories(strata_metal_host PUBLIC ${SAGUARO_ROOT}/include ${SAGUARO_ROOT}/../../include
                           ${SAGUARO_ROOT}/src/core ${SAGUARO_ROOT}/third_party/ggml
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/sample/include
                           ${SAGUARO_GGML_DIR}/ggml/include ${SAGUARO_GGML_DIR}/ggml/src
                           ${SAGUARO_GGML_DIR}/ggml/src/ggml-cpu)
# P4 split's M1 (PLAN-p4-qfn-host-api step 1; the merge with qfn-mu8-one-cmake - metal/'s CMakeLists is gone, the
# path rides here): src/config/options.hpp reaches saguaro_qfn/core/settings_file.hpp, whose JSON reader
# (strata_fmt/sf_json.h) lives in the top tree's src/ - the same crossing strata_config's PUBLIC path carries on
# the CUDA / HIP side - and the host list's config/options.cpp is compiled here, so the host archive takes the
# path too
target_include_directories(strata_metal_host PRIVATE "${SAGUARO_ROOT}/../../src")
target_compile_definitions(strata_metal_host PUBLIC SAGUARO_NATIVE_EXPERTS=1)
target_compile_options(strata_metal_host PRIVATE -Wno-unused-parameter -Wno-deprecated-declarations)
target_link_libraries(strata_metal_host PUBLIC strata_gpu_metal ggml-cpu ggml-base)
# device.cu / pinned.cu are the CUDA runtime's seats compiled as host C++ here (metal_compat gives them the
# cudaX names), as metal/CMakeLists.txt set them
set_source_files_properties(${SAGUARO_ROOT}/src/core/device.cu ${SAGUARO_ROOT}/src/core/pinned.cu
  PROPERTIES LANGUAGE CXX)

# The kernel library: Metal implementations (metal/src/engine/*.cpp) and, for every entry point not ported yet, a
# stub that stops the engine with the entry point's name (metal/src/engine/stubs.cpp, generated by
# tools/gen_stubs.py).
file(GLOB SAGUARO_METAL_ENGINE_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/metal/src/engine/*.cpp)
add_library(strata_metal_kernels STATIC ${SAGUARO_METAL_ENGINE_SOURCES})
# MU-5 (1.4 P3 item 17): the arena-budget rule's new home - runtime/mem/platform/mac_facts.hpp, moved out of
# metal/src/engine/arena_budget.h; window.cpp and stream.cpp include it as "platform/mac_facts.hpp"
target_include_directories(strata_metal_kernels PRIVATE metal/src ${SAGUARO_ROOT}/third_party/ggml
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/mem)
target_compile_definitions(strata_metal_kernels PRIVATE
  SAGUARO_GGML_COMMON_DEFAULT="${GGML_COMMON}"
  SAGUARO_METAL_KERNELS_DEFAULT="${CMAKE_CURRENT_SOURCE_DIR}/metal/kernels"
  SAGUARO_METAL_ENGINE_KERNELS_DEFAULT="${CMAKE_CURRENT_SOURCE_DIR}/metal/src/engine/msl"
  SAGUARO_METAL_DATA_DEFAULT="${SAGUARO_ROOT}/data")
# the kernels' argument structs are braced from the model's sizes, variables since one binary runs both shapes
target_compile_options(strata_metal_kernels PRIVATE -Wno-c++11-narrowing)
# mtl_artifact: the engine's model container (metal/src/engine/model_file.hpp) reads the model through GgufSource
target_link_libraries(strata_metal_kernels PUBLIC strata_metal_host mtl_rt mtl_artifact)

# The program: the one list's SAGUARO_QFN_SRC_PROGRAM (generate.cpp, the evictables, the split search, the platform
# lock library's one source) beside MU-2's Mac pressure sampler - generate.cpp's fmonitor sets Samplers::mac to it
# and the arena's unified drain acts on its asks.  (evict_ple_cache.cpp and split_search.cpp are in the shared
# program list; the CUDA / HIP build has always compiled them.)
add_executable(strata ${SAGUARO_QFN_SRC_PROGRAM} ${SAGUARO_QFN_SRC_PROGRAM_METAL})
# P3 (p3-engine-settings): --settings-file's reader (saguaro_qfn/core/settings_file.hpp) takes the top tree's
# JSON reader (src/strata_fmt/sf_json.h) the way the engine takes Saguaro's shared hip_compat layer: the
# include path crosses the trees ("strata_fmt/sf_json.h")
target_include_directories(strata PRIVATE "${SAGUARO_ROOT}/../../src")
# P3 (p3-plan-at-load; CTX-3a): the plan at load's Metal facts read the engine's own macOS keep-free
# (mac_facts.hpp's arena_keep - the one place that formula lives; MU-5 moved it from metal/src/engine/arena_budget.h
# to runtime/mem/platform/), so the plan's OS allowance cannot drift from what the engine actually keeps beside macOS
target_include_directories(strata PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/mem)
# p3-evict-conversations: the conversations' evictables read the compiled give-way table from the top
# tree's include/ (the same crossing the CUDA / HIP build makes)
target_include_directories(strata PRIVATE "${SAGUARO_ROOT}/../../include")
# p3-memory-modes (MEM-11): the platform lock library's headers (saguaro/platform/lock.hpp) - the
# engine's dedicated load's wired-limit check and figures read it
target_include_directories(strata PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/platform/include")
# p3-grow-path: the glue reads the claim book from runtime/conv/include (runtime/mem/include reaches this
# target through strata_gpu_metal's PUBLIC include dirs)
target_include_directories(strata PRIVATE "${SAGUARO_ROOT}/../../runtime/conv/include")
target_link_libraries(strata PRIVATE strata_metal_kernels strata_metal_host)
set_target_properties(strata PROPERTIES OUTPUT_NAME saguaro-qfn)   # Saguaro: the program's name, as the CUDA / HIP
                                                                    # build's (the target keeps Strata's)