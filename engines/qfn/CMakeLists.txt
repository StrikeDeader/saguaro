# Strata Engine - top-level build (P1.S1).
#
# Targets (phase-1 Ă‚Â§P1.S1): `strata_artifact` (no CUDA dependency), `tests`.  `strata_plan` and the C++
# `strata-pack` are added when their sources exist - a target with no sources would make the build graph
# claim something the tree does not have, which is worse than an absent target.
#
# CUDA targets arrive in Phase 2.  The kernels were written for sm_80 and newer and the guard below refuses anything
# older than Pascal: silently building for a compute capability the kernels know nothing about would produce a binary
# that runs and is wrong about its own performance, which is the worst of both outcomes.  sm_60/61/70 (Pascal, Volta)
# are a supported Saguaro tier: asking for them in CMAKE_CUDA_ARCHITECTURES builds them, flag-free.
cmake_minimum_required(VERSION 3.24)
# the build options are SAGUARO_* since 1.2.5, with no aliases: a -DSTRATA_X (or an old build folder's cache that
# still holds one) is refused here, one line per name naming its SAGUARO_* replacement
include(cmake/saguaro_old_names.cmake)
# BLD-4 (SPEC S-18, ARCH 13.1, PLAN-migration P1 item 10): saguaro_kernel_variants() - one source compiled once per
# variant; the per-model copies' callers come with the 11 *_qwen4.cu wrappers' replacement
include(cmake/saguaro_kernel_variants.cmake)
project(strata VERSION 0.1.49.2 LANGUAGES CXX)

# One CMake (PLAN-migration P1.3): the top project adds this tree with add_subdirectory (SAGUARO_QFN=ON),
# where it used to build it as an ExternalProject with a cache of its own.  The two CMAKE_ arguments the
# ExternalProject's CMAKE_ARGS named - CMAKE_BUILD_TYPE=Release on every list, CMAKE_CUDA_ARCHITECTURES
# the top's filtered list - are set here, in this tree's scope: a normal variable in the top scope would
# reach the top's own targets at generate time too.  Standalone (this tree's own cmake - the P40's hand
# build, tools/qfn's standalone recipe): the markers are unset and nothing below changes.
if(SAGUARO_QFN_IN_PARENT)
  if(SAGUARO_QFN_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "${SAGUARO_QFN_BUILD_TYPE}")
  endif()
  if(SAGUARO_QFN_CUDA_ARCHS)
    set(CMAKE_CUDA_ARCHITECTURES "${SAGUARO_QFN_CUDA_ARCHS}")
  endif()
endif()

# p2-route-allocs (PLAN-migration P2 item 4): the Ledger's headers (runtime/mem) for
# saguaro_qfn/core/mem_route.hpp, which every routed allocation site in this tree includes. Directory scope on
# purpose: the engine, its tests and the benches all compile routed sources. The Ledger's backend source
# (runtime/mem/src/backend_cuda.cpp) is NOT compiled here yet - P2's route records allocations in the
# Ledger, it does not allocate through it (P3's DeviceArena does); the Metal build already compiles the
# backend for its own target (cmake/backend_metal.cmake).
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/mem/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/exec/include)
# MU-5 (1.4 P3 item 17): the macOS memory samplers' one copy - runtime/mem/platform/mac/mac_memory.hpp, included as
# "platform/mac/mac_memory.hpp" by the engine's host sources (conversation_memory, expert_source, host_telemetry,
# generate.cpp; stubs answering false / 0 off macOS) and by the platform lock library's source compiled here
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/mem)
# p3-memory-modes (1.4 P3 item 8; MEM-11, ARCH 5.7): the platform lock library's headers
# (runtime/platform/include/saguaro/platform/lock.hpp) - the engine's dedicated load locks the
# guarantee through it (generate.cpp's dedicated step). Directory scope on purpose, like the mem
# includes above; the source itself is compiled into the targets that need it (the `strata` target
# below, the Metal build's host sources - one source per tree's link, the backend_cuda.cpp shape).
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/platform/include)

# The per-arch default rows (PLAN-p6-arch-rows, P6 item 6): the compiled table
# include/saguaro/config/arch_rows_generated.hpp (generated from runtime/tuning/*.toml by
# tools/gen_tuning_table.py) that nv_defaults.cpp / arch_defaults.cpp read instead of their hand-written
# switches.  Directory scope on purpose, as the Ledger's above: the engine, its tests and the benches all
# compile the lookups.
# (update-stale-shadow, 12-22 mangonel: the engine's own include dir joins the path HERE, ahead of the top's
#  (../../include, just below): CMake puts the directory-scope entries on a target's compile line before the
#  target's own (target_include_directories appends), and the engine's own include is added by the targets
#  below - so a stale UNTRACKED include/strata/ left by a hand-made install at the top of the tree shadowed
#  this tree's saguaro_qfn/core/pinned.hpp through the path below (83 errors in pinned.cu).  The same dir the
#  targets carry themselves, only earlier; no header path exists in both trees, so nothing else moves.)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../include)

# The fat-binary target list (PLAN-p6-kernel-registry, P6 item 2): the build's CUDA/HIP target list
# comes from the registry's capability classes (sm_60..current, gfx11/12), so an untested card in a
# supported class gets the class's kernels - generated from the class tree by
# tools/gen_kernel_registry.py, pinned by tools/test_kernel_registry.py.  The variables land here
# for a fat-binary build to name; the default arch list stays the user's (switching it is a build
# change for every host - the list and the seam are the step's deliverable).
include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/kernel_targets_generated.cmake)

# p8-one-sampler (PLAN-migration P8 item 1, A9 2.6): the one sampler's headers (runtime/sample,
# saguaro::sample) for saguaro_qfn/kernels/sampler.hpp, which now aliases saguaro::sample's SamplerParams /
# kSampleTempFloor / sampler_greedy_request / penalty_rows onto them, and for sampler_parity.cpp's delegated
# host twins.  Directory scope on purpose, as above: the engine's kernels, its tests and the parity programs
# all compile against the alias.  Header-only - nothing here links or compiles a runtime/sample source.
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/sample/include)

# windows.h defines min/max macros that break std::min/std::max wherever it is included before <algorithm>;
# some headers set NOMINMAX themselves, but the include order cannot be relied on - set it for every target.
if(WIN32)
  add_compile_definitions(NOMINMAX)
endif()
# saguaro-model also links the other engines' MMQ (another llama.cpp's, its mmq_args one pointer longer): the same names
# there would be merged into one, so QFN's take names of their own
function(_saguaro_qfn_mmq_names)
  foreach(_t IN LISTS ARGN)
    set(_names mmq_args ggml_cuda_info ggml_cuda_error ggml_cuda_get_device ggml_backend_cuda_context ggml_cuda_pool)
    if(NOT _t STREQUAL "strata_mmq_w4a4")   # (its functions have their own already: _strata_w4a4_renames)
      list(APPEND _names mul_mat_q_case quantize_mmq_fp4_cuda quantize_mmq_q8_1_cuda quantize_row_q8_1_cuda
                         quantize_scatter_mmq_fp4_cuda quantize_scatter_mmq_q8_1_cuda)
    endif()
    foreach(_n IN LISTS _names)
      target_compile_definitions(${_t} PRIVATE ${_n}=qfn_${_n})
    endforeach()
  endforeach()
endfunction()

# EXPERIMENTAL: the Intel Arc engine, the SYCL port in sycl/ (PR #423; icpx + oneMKL, docs/INTEL_ARC.md). It is its
# own project that takes the unported sources from src/; with this on, nothing below is configured.
option(SAGUARO_ENABLE_SYCL "EXPERIMENTAL: build the Intel Arc (SYCL) engine from sycl/ - docs/INTEL_ARC.md" OFF)
if(SAGUARO_ENABLE_SYCL)
  if(SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP)
    message(FATAL_ERROR "SAGUARO_ENABLE_SYCL is a separate backend; leave SAGUARO_ENABLE_CUDA and SAGUARO_ENABLE_HIP off")
  endif()
  message(WARNING "SAGUARO_ENABLE_SYCL: the Intel Arc engine is experimental (community port, docs/INTEL_ARC.md)")
  add_subdirectory(sycl)
  return()
endif()
# One CMake (MU-8, PLAN-migration P4 item 5): engines/qfn's host sources in ONE list, with the per-backend seats
# named apart (cmake/qfn_host_sources.cmake) - the CUDA / HIP targets below and the Metal backend
# (cmake/backend_metal.cmake) both assemble their targets from it.
include(cmake/qfn_host_sources.cmake)
add_compile_definitions(STRATA_VERSION="${PROJECT_VERSION}")
# The engine build stamp (PLAN-build-stamp-1310 item 1): the top project's saguaro.py hashes engines/qfn's tree
# (tools/build_stamp.py) and hands the digest here (one CMake since PLAN-migration P1.3: the top's cache entry,
# no forwarding); compiled into saguaro-qfn and printed on its first load line.  Empty (a hand cmake of this tree
# alone): "unknown".
set(SAGUARO_BUILD_STAMP "" CACHE STRING "the engine build stamp saguaro.py computed at build time (empty: unknown)")
if(SAGUARO_BUILD_STAMP STREQUAL "")
  set(_strata_build_stamp "unknown")
else()
  set(_strata_build_stamp "${SAGUARO_BUILD_STAMP}")
endif()
add_compile_definitions(SAGUARO_BUILD_STAMP="${_strata_build_stamp}")
# One CMake (MU-8, PLAN-migration P4 item 5): SAGUARO_BACKEND=metal configures this tree's Metal backend
# (cmake/backend_metal.cmake, which replaces metal/'s own CMake project) and nothing below runs.  Empty (the
# default): this tree's own SAGUARO_ENABLE_CUDA / SAGUARO_ENABLE_HIP / SAGUARO_ENABLE_SYCL switches as they
# were.  The stamp above covers the Metal build too - metal/'s own SAGUARO_BUILD_STAMP plumbing went with its
# CMakeLists.txt.
set(SAGUARO_BACKEND "" CACHE STRING
    "this tree's backend: empty (the SAGUARO_ENABLE_* options below), or metal (cmake/backend_metal.cmake)")
if(SAGUARO_BACKEND)
  if(NOT SAGUARO_BACKEND STREQUAL "metal")
    message(FATAL_ERROR "SAGUARO_BACKEND='${SAGUARO_BACKEND}' is not a backend of this build; today it takes "
                        "'metal' - the CUDA / HIP builds keep their SAGUARO_ENABLE_CUDA / SAGUARO_ENABLE_HIP switches")
  endif()
  include(cmake/backend_metal.cmake)
  return()
endif()
# Per-object freshness (PLAN-p1-bld5-freshness / SPEC BLD-5): as the top project's switch of the same name - this
# engine's own build (a hand cmake of engines/qfn, or the top project's ExternalProject, which hands the switch
# through CMAKE_ARGS): tools/stamp_cc.py records each translation unit's include-closure + flags hash beside its
# object, tools/stamp_link.py gathers them into the binary's link manifest, tools/stamp.py verify checks them
# object by object against the tree.  Off on Windows and off with -DSAGUARO_TU_STAMPS=OFF.
option(SAGUARO_TU_STAMPS "per-object freshness: stamp each translation unit and gather a link manifest (BLD-5)" ON)
if(SAGUARO_TU_STAMPS AND NOT WIN32)
  foreach(_saguaro_lang C CXX CUDA HIP)
    set(CMAKE_${_saguaro_lang}_COMPILER_LAUNCHER "${CMAKE_CURRENT_LIST_DIR}/../../tools/stamp_cc.py")
    set(CMAKE_${_saguaro_lang}_LINKER_LAUNCHER "${CMAKE_CURRENT_LIST_DIR}/../../tools/stamp_link.py")
  endforeach()
endif()
# issue #31: release builds keep a PDB beside the exe (not shipped in it), so a minidump from a stalled engine can
# be read back to the exact source line
if(MSVC AND CMAKE_BUILD_TYPE STREQUAL "Release")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zi>)
  add_link_options(/DEBUG /OPT:REF /OPT:ICF)
endif()

# The prebuilt release (setup.py downloads it, so users need no compiler): ggml's CPU backend for any AVX2 CPU
# instead of this machine's (Strata's own AVX-512 kernels are per-file and chosen at run time either way), and
# the MSVC runtime linked in, so no Visual C++ redistributable is needed.
option(SAGUARO_PORTABLE "build for other PCs: AVX2 baseline, static MSVC runtime" OFF)
# EXPERIMENTAL, opt-in: an engine for CPUs without AVX2 (#394, #595, #623), compiled on that PC.  ggml-cpu, which then
# computes every CPU expert row, is built for this floor instead of AVX2 or the build host: "avx" (Sandy/Ivy Bridge:
# AVX, no FMA/F16C/AVX2) or "none" (SSE4.2 + POPCNT: Nehalem/Westmere).  Strata's own AVX2/AVX-512 kernels stay in the
# binary behind their CPU checks; the router lookahead gets an AVX1 kernel.  Empty (the default) changes nothing.
set(SAGUARO_ISA_FLOOR "" CACHE STRING "experimental older-CPU build: empty (default, AVX2 floor), avx, or none (SSE4.2)")
set_property(CACHE SAGUARO_ISA_FLOOR PROPERTY STRINGS "" avx none)
if(NOT SAGUARO_ISA_FLOOR STREQUAL "" AND NOT SAGUARO_ISA_FLOOR STREQUAL "avx" AND NOT SAGUARO_ISA_FLOOR STREQUAL "none")
  message(FATAL_ERROR "SAGUARO_ISA_FLOOR must be empty, avx or none (got '${SAGUARO_ISA_FLOOR}')")
endif()
if(SAGUARO_ISA_FLOOR AND SAGUARO_PORTABLE)
  message(FATAL_ERROR "SAGUARO_ISA_FLOOR (an older-CPU build) and SAGUARO_PORTABLE (the AVX2 release build) exclude each other")
endif()
if(SAGUARO_PORTABLE AND MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()

# #3202: Windows hands a program its command line in the system's ANSI code page (cp1251 / cp866 on a Russian Windows, cp1252 on an
# English one), but the engine reads every path as UTF-8 (the run configs and the server write UTF-8). A model folder with
# Cyrillic letters arrived as other bytes, or as "?" where the page has no such letter, and the model did not open. This manifest
# makes the process's ANSI code page UTF-8 (Windows 10 1903 and newer; older Windows ignores it and nothing changes), so the
# command line, fopen and std::ifstream all take UTF-8.
function(strata_utf8_manifest target)
  if(MSVC)
    target_sources(${target} PRIVATE ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/cmake/strata-utf8.manifest)
  endif()
endfunction()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(SAGUARO_ENABLE_CUDA "Build the CUDA targets (Phase 2+)" OFF)
# AMD gfx906 (MI50, wave64): the same .cu sources compiled as HIP through the gfx906 compat layer.  The CUDA runtime and
# cuBLAS names are mapped by Saguaro's one shared hip_compat layer (include/saguaro/hip_compat at the project's top -
# the SAGUARO_HIP_GFX906 branches of its headers), which go first on the include path,
# and CUDA::cudart / CUDA::cublas become aliases of HIP's targets, so every CUDA target below stays as it is.  This is
# separate from SAGUARO_ENABLE_HIP (the wave32 RDNA backend): with it on, SAGUARO_ENABLE_CUDA is on and
# SAGUARO_ENABLE_HIP stays off, so every "CUDA" branch of the tree is the one taken.
option(SAGUARO_HIP_GFX906 "Build the CUDA targets for AMD gfx906 through HIP (wave64 compat layer)" OFF)
if(SAGUARO_HIP_GFX906)
  if(SAGUARO_ENABLE_HIP)
    message(FATAL_ERROR "SAGUARO_HIP_GFX906 and SAGUARO_ENABLE_HIP are separate backends; enable only one")
  endif()
  set(SAGUARO_ENABLE_CUDA ON CACHE BOOL "" FORCE)
endif()
option(SAGUARO_ENABLE_HIP "Build the HIP targets for wave32 AMD GPUs (gfx1100, gfx1201; gfx1012/gfx1030 unvalidated)" OFF)
option(SAGUARO_PREFILL_MMQ "Build the optional GGML MMQ prefill path for HIP" OFF)
# MMQ prompt kernels for Q4_K / Q5_K / Q5_1 / Q6_K (Unsloth's UD-Q4/Q5/Q6_K_XL experts; on HIP also the dense GGUF
# projections, SAGUARO_DENSE_MMQ).  On by default since MODEL-UPDATE Phase 1: on CUDA they are their own library
# (saguaro_kq, loaded only for a model with these formats: the engine loads every kernel of its own binary at start,
# CUDA_MODULE_LOADING=EAGER, and these took ~3.8 MB of VRAM - 3 IQ3_XXS expert slots on a P100 - from every model); on
# HIP a code object loads on first use, so they cost other models nothing there (R9700: the same slots).  Used at run
# time with SAGUARO_MMQ_KQ=1 (opt-in: it changes the prompt's rounding against the FP16 path).
option(SAGUARO_MMQ_TQ_OVERLAY "Gyro trellis MMQ prompt kernels on an upstream llama.cpp: an overlay of its ggml-cuda headers written at configure time (cmake/strata_ggml_tq_overlay.cmake)" ON)
option(SAGUARO_MMQ_KQUANTS "Build the MMQ prompt kernels for Q4_K / Q5_K / Q5_1 / Q6_K: the experts of Unsloth's K-quant files, and on HIP the dense GGUF projections (SAGUARO_DENSE_MMQ)" ON)
# Q6_K gate/up in the grouped expert kernels (Unsloth's UD-Q6_K_XL, and layer 2 of UD-Q5_K_XL; docs/QUANTS.md).  On by
# default since MODEL-UPDATE Phase 1: one more instance per grouped kernel in iq_kernels.cu, +19 KB of sm_60 code,
# measured to leave every expert-cache slot count as it was (P100, R9700).  -DSAGUARO_Q6K_EXPERTS=OFF drops it.
option(SAGUARO_Q6K_EXPERTS "Build the Q6_K gate/up grouped expert kernels (UD-Q6_K_XL, UD-Q5_K_XL)" ON)
if(SAGUARO_Q6K_EXPERTS)
  add_compile_definitions(SAGUARO_Q6K_EXPERTS=1)
endif()
# The GR/HC gate family's exp form (basalt 2bf7cb03 / PR #1580, the decode write gates).  OFF (default): the fused
# read (fused_gr.cu) and the pending control-vector write (cvec.cu) fold their gate with __expf - bit-identical to
# every build before this option.  ON: the sigmoidf_ gate - the inject/hyper-connection fold, in both files - takes
# the precise expf, the form gr.cu, ref/gr.py and the tree's other gate paths use.  fused_gr.cu ALSO folds its
# lo-SILU gate inline with __expf at nine sites (188/372/752/1057/1621/1830/1947/2187 in the read kernels, plus the
# persistent-read kernel's at 2916); upstream's commit moves only the sigmoidf_ lines, so this option leaves those
# lo sites __expf on both arms - with ON the two production paths still differ on the lo gate, as today.  Moving
# them would go beyond upstream's commit; the REPORT's open questions carry that decision.  Numerics-changing: the
# ON build's folded gate bits differ, so its tokens owe the KL gate (tools/qfn/kl.py) before shipping; the parity
# gates (cvec_parity, gr_parity, fused_gr_check) hold on both arms - the moved sigmoidf_ family moves together, and
# the lo-SILU gate stays __expf on both arms (internally consistent).  The strata_kernels target builds without
# --use_fast_math (the only fast-math is the native_* adapter list, "match the pinned llama.cpp CUDA arithmetic
# contract for this adapter only"), so the two spellings are two machine codes here, as upstream's PR measured.
option(SAGUARO_GR_EXPF_GATES "Build the fused GR read's and the pending write's gate with the precise expf (numerics-changing; default off)" OFF)
if(SAGUARO_GR_EXPF_GATES)
  add_compile_definitions(SAGUARO_GR_EXPF_GATES=1)
endif()
option(SAGUARO_ORCA_Q4KS_MMQ "Build the GGML Q5_0 MMQ instance for OrcaRouter Q4_K_S" OFF)
# CUDA: the pointer-table MMQ behind SAGUARO_MMQ_DIRECT=1 (the prompt path's MMQ reads resident experts in their cache
# slots through a Strata-side copy of llama.cpp's MMQ scheduler, src/prefill/moe_mmq_tab.cuh).  Off by default, like
# the K-quant options above: the engine loads every kernel when it starts (CUDA_MODULE_LOADING=EAGER), and these nine
# instances (+15 MB of binary) take 36-38 MiB of VRAM per GPU on sm_86 - expert slots every model would lose, with
# SAGUARO_MMQ_DIRECT unset too.  They also add ~70% of the upstream MMQ instances' compile time per CUDA arch (175 s
# of CPU for the nine at sm_86 alone).  Off, the build's device code is byte for byte the one without this feature.  CUDA
# only (not HIP, not gfx906); switched off at configure time when the llama.cpp tree's mmq.cuh is not one the copy
# was verified against.
option(SAGUARO_MMQ_TAB "Build the pointer-table prompt MMQ for SAGUARO_MMQ_DIRECT=1 (CUDA; ~37 MiB VRAM per GPU)" OFF)
# Which types get a pointer table: SAGUARO_MMQ_TAB_TYPES in the engine itself (loaded at start, switch on or off), and
# SAGUARO_MMQ_TAB_KQ_TYPES in saguaro_kq_tab, a library next to saguaro_kq opened only with SAGUARO_MMQ_KQ=1 and
# SAGUARO_MMQ_DIRECT=1 (CUDA, not gfx906).  A K-quant model wants its down type there too (q8_0 for UD-Q4_K_XL) and
# may empty the engine's list: then a build with the option on costs no VRAM while the switch is off.
set(SAGUARO_MMQ_TAB_TYPES "q2_0;iq2_xxs;iq2_xs;iq2_s;iq3_xxs;iq3_s;iq4_nl;iq4_xs;q8_0" CACHE STRING
    "SAGUARO_MMQ_TAB: pointer-table MMQ types compiled into the engine (subset of the nine native-pack types)")
set(SAGUARO_MMQ_TAB_KQ_TYPES "q4_k;q5_k;q5_1;q6_k" CACHE STRING
    "SAGUARO_MMQ_TAB: pointer-table MMQ types in saguaro_kq_tab (q4_k q5_k q5_1 q6_k q8_0)")
if(SAGUARO_PREFILL_MMQ AND NOT SAGUARO_ENABLE_HIP)
  message(FATAL_ERROR "SAGUARO_PREFILL_MMQ requires SAGUARO_ENABLE_HIP=ON")
endif()
if(SAGUARO_ENABLE_CUDA AND SAGUARO_ENABLE_HIP AND NOT SAGUARO_HIP_GFX906)
  message(FATAL_ERROR "SAGUARO_ENABLE_CUDA and SAGUARO_ENABLE_HIP are separate backends; enable only one")
endif()
if(SAGUARO_ENABLE_HIP)
  include(cmake/hip_backend.cmake)
endif()
# The test suite and the micro benchmarks live in tests/ and bench/micro/, which the published source leaves out.
set(_strata_tests_default OFF)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench/micro)
  set(_strata_tests_default ON)
endif()
option(SAGUARO_BUILD_TESTS "Build the test suite" ${_strata_tests_default})
option(SAGUARO_BUILD_CONVERSATION_TESTS "Build standalone conversation cache tests" OFF)
option(SAGUARO_WERROR "Treat compiler warnings as errors" OFF)
# #2027: defined here, before the GPU section reads it to register the native-expert tests (it was defined at the
# native-experts section far below, so a first configure registered four tests fewer than the second)
option(SAGUARO_NATIVE_EXPERTS "Native (IQ) expert support through ggml-cpu" ON)

if(SAGUARO_BUILD_CONVERSATION_TESTS)
  enable_testing()
  add_executable(conversation_cache_test src/core/conversation_cache_test.cpp)
  target_include_directories(conversation_cache_test PRIVATE include)
  add_test(NAME conversation_cache_test COMMAND conversation_cache_test)
  # ConversationCache::put publishes as one transaction (Strata #9486's port of #5530): every allocation of a put
  # failed in turn (header-only, CPU)
  add_executable(conversation_cache_publication_test src/core/conversation_cache_publication_test.cpp)
  target_include_directories(conversation_cache_publication_test PRIVATE include)
  add_test(NAME conversation_cache_publication_test COMMAND conversation_cache_publication_test)
  add_executable(conversation_split_failure_test src/core/conversation_split_failure_test.cpp)
  target_include_directories(conversation_split_failure_test PRIVATE include)
  add_test(NAME conversation_split_failure_test COMMAND conversation_split_failure_test)
  # X3: the threaded host memcpy worker behind the conversation snapshot copies, CPU only
  find_package(Threads REQUIRED)
  add_executable(conversation_host_copy_test src/core/conversation_host_copy_test.cpp)
  target_include_directories(conversation_host_copy_test PRIVATE include)
  target_link_libraries(conversation_host_copy_test PRIVATE Threads::Threads)
  add_test(NAME conversation_host_copy_test COMMAND conversation_host_copy_test)
  # X3: the restore-copy micro-benchmark (host only: the worker, the 16 MiB segments, the platform NUMA queries)
  add_executable(park_copy_bench bench/micro/park_copy_bench.cpp src/platform/numa.cpp src/platform/numa_cpus.cpp)
  target_include_directories(park_copy_bench PRIVATE include)
  target_link_libraries(park_copy_bench PRIVATE Threads::Threads)
  # X3: the parked-segment NUMA placement (SAGUARO_PARK_NUMA): hooks, pool tagging, the local-first take
  add_executable(park_numa_test src/core/park_numa_test.cpp src/core/park_numa.cpp src/platform/numa.cpp src/platform/numa_cpus.cpp)
  target_include_directories(park_numa_test PRIVATE include)
  target_link_libraries(park_numa_test PRIVATE Threads::Threads)
  add_test(NAME park_numa_test COMMAND park_numa_test)
  add_executable(conversation_memory_test src/core/conversation_memory_test.cpp src/core/conversation_memory.cpp)
  target_include_directories(conversation_memory_test PRIVATE include)
  add_test(NAME conversation_memory_test COMMAND conversation_memory_test)
  add_executable(conversation_file_test src/core/conversation_file_test.cpp src/core/conversation_file.cpp)
  target_include_directories(conversation_file_test PRIVATE include)
  add_test(NAME conversation_file_test COMMAND conversation_file_test)
  # lp1-loop-adapter: the Looped adapter's host-side units (think gating, cache keys, mode isolation) - CPU only
  add_executable(loop_adapter_test src/kernels/loop_adapter_test.cpp src/core/conversation_file.cpp)
  target_include_directories(loop_adapter_test PRIVATE include)
  add_test(NAME loop_adapter_test COMMAND loop_adapter_test)
  add_executable(session_save_reclaim_test src/core/session_save_reclaim_test.cpp src/core/conversation_file.cpp)
  target_include_directories(session_save_reclaim_test PRIVATE include)
  add_test(NAME session_save_reclaim_test COMMAND session_save_reclaim_test)
  add_executable(slot_sizing_test src/core/slot_sizing_test.cpp)
  target_include_directories(slot_sizing_test PRIVATE include)
  add_test(NAME slot_sizing_test COMMAND slot_sizing_test)
  find_package(Threads REQUIRED)
  add_executable(session_dir_test src/core/session_dir_test.cpp src/core/session_dir.cpp src/core/session_log.cpp
                 src/core/conversation_file.cpp)
  target_include_directories(session_dir_test PRIVATE include)
  target_link_libraries(session_dir_test PRIVATE Threads::Threads)
  add_test(NAME session_dir_test COMMAND session_dir_test)
  # the appending session file (format v3): appends, rewinds, torn saves, limits, the old format
  add_executable(session_log_test src/core/session_log_test.cpp src/core/session_log.cpp src/core/conversation_file.cpp)
  target_include_directories(session_log_test PRIVATE include)
  target_link_libraries(session_log_test PRIVATE Threads::Threads)
  add_test(NAME session_log_test COMMAND session_log_test)
  # PLAN-session-hash-cost: the turn save's hash cost - a fixture conversation of production-like shape, timed
  # and accounted per turn (whole, append, re-read, unchanged); CPU only
  add_executable(session_log_hash_test src/core/session_log_hash_test.cpp src/core/session_log.cpp
                 src/core/conversation_file.cpp)
  target_include_directories(session_log_hash_test PRIVATE include)
  target_link_libraries(session_log_hash_test PRIVATE Threads::Threads)
  add_test(NAME session_log_hash_test COMMAND session_log_hash_test)
  # the parked conversations' release policy (header-only, CPU)
  add_executable(park_policy_test src/core/park_policy_test.cpp)
  target_include_directories(park_policy_test PRIVATE include)
  add_test(NAME park_policy_test COMMAND park_policy_test)
  # PLAN-p125y: the order of give-way under RAM pressure - expert RAM tier first, conversations second, grow back
  # while calm (header-only, CPU; it drives park::plan too, so both policy headers are covered here)
  add_executable(giveback_policy_test src/core/giveback_policy_test.cpp)
  target_include_directories(giveback_policy_test PRIVATE include)
  add_test(NAME giveback_policy_test COMMAND giveback_policy_test)
  # PLAN-repin-off-batch: the take-back's stepping and its lock holds - the step knob and the round driver
  # (ram_giveback_policy.hpp), and one threaded model of the round against the lock a batch window needs
  # (header-only, CPU)
  add_executable(take_back_test src/core/take_back_test.cpp)
  target_include_directories(take_back_test PRIVATE include)
  target_link_libraries(take_back_test PRIVATE Threads::Threads)
  add_test(NAME take_back_test COMMAND take_back_test)
  # PLAN-qe4-vram-giveway (idea 5): the VRAM give-way when another process takes the card - give in steps under the
  # trigger, grow back above the band top, the answered check (header-only, CPU)
  add_executable(vram_giveway_test src/core/vram_giveway_test.cpp)
  target_include_directories(vram_giveway_test PRIVATE include)
  add_test(NAME vram_giveway_test COMMAND vram_giveway_test)
  # PLAN-bl31: the staged host-RAM pressure response - the pure stage decision (pressure_stage) and the stage
  # actions that run on a CPU-only cache where the cache class allows: the conversation cache's hold and
  # oldest-on-disk drop, the PLE row cache's shrink (the reader against a synthetic table, CPU and a temp
  # file).  The expert tier's stage-4 relief needs a pinned complement (cudaHostAlloc, a device sync): that
  # half is the manager's card test, not this module.
  add_executable(host_pressure_test src/core/host_pressure_test.cpp src/ngram/ple_reader.cpp
                 src/platform/direct_file.cpp)
  target_include_directories(host_pressure_test PRIVATE include)
  target_link_libraries(host_pressure_test PRIVATE Threads::Threads)
  add_test(NAME host_pressure_test COMMAND host_pressure_test)
  set_tests_properties(host_pressure_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # PLAN-ple-disk-stalls item 1: --ple-io auto's decision (header-only, CPU) - the ram/direct choice and the
  # direct arm's row cache from the machine's facts; the engine's own half (generate.cpp) needs the model
  add_executable(ple_auto_test src/core/ple_auto_test.cpp)
  target_include_directories(ple_auto_test PRIVATE include)
  add_test(NAME ple_auto_test COMMAND ple_auto_test)
  # P124e: the streamed host K/V's growth sizing (header-only, CPU)
  add_executable(kv_host_growth_test src/core/kv_host_growth_test.cpp)
  target_include_directories(kv_host_growth_test PRIVATE include)
  add_test(NAME kv_host_growth_test COMMAND kv_host_growth_test)
  # paul-kv-180k (CTX-3): the configured context's whole-context K/V guaranteed at load - the room a
  # box can pin the sessions' copies in, the verdict on --max-context, the context the room holds
  # (header-only, CPU; the kv_host_growth_test pattern)
  add_executable(kv_ctx_guarantee_test src/core/kv_ctx_guarantee_test.cpp)
  target_include_directories(kv_ctx_guarantee_test PRIVATE include)
  add_test(NAME kv_ctx_guarantee_test COMMAND kv_ctx_guarantee_test)
  # paul-oom-140b6: the K/V host-copy grow's reserve (D-019), the expert RAM tier's registered share beside the
  # K/V growth, and the host's guaranteed context (header-only, CPU)
  add_executable(host_grow_room_test src/core/host_grow_room_test.cpp)
  target_include_directories(host_grow_room_test PRIVATE include)
  add_test(NAME host_grow_room_test COMMAND host_grow_room_test)
  add_executable(park_pool_rss_test src/core/park_pool_rss_test.cpp)
  target_include_directories(park_pool_rss_test PRIVATE include)
  add_test(NAME park_pool_rss_test COMMAND park_pool_rss_test)
  # docs/design/kv-vram-elastic.md: the elastic resident window's grow/shrink bookkeeping - start/step/floor/
  # ceiling, the whole-step grow target, the chunk counts, the over-carve, the giveway band's asks, the tail
  # shrink target and the coldness order (header-only, CPU; the slot_sizing_test / kv_host_growth_test pattern)
  add_executable(kv_resident_elastic_test src/core/kv_resident_elastic_test.cpp)
  target_include_directories(kv_resident_elastic_test PRIVATE include)
  add_test(NAME kv_resident_elastic_test COMMAND kv_resident_elastic_test)
  # P124e (round 6): the device-state grow's order (give way before the map) and its failure line (header-only, CPU)
  add_executable(vmm_grow_test src/core/vmm_grow_test.cpp)
  target_include_directories(vmm_grow_test PRIVATE include)
  add_test(NAME vmm_grow_test COMMAND vmm_grow_test)
  # P124e (round 8): the staging size and the read's backing order on an elastic conversation (header-only, CPU)
  add_executable(read_backing_test src/core/read_backing_test.cpp)
  target_include_directories(read_backing_test PRIVATE include)
  add_test(NAME read_backing_test COMMAND read_backing_test)
  # P124y: the VMM grow paths' chunk handover - take() must remove a mapped chunk from `got` so the
  # "release what the map did not take" loops cannot double-release a handle the range still holds
  add_executable(vmm_grow_ownership_test src/core/vmm_grow_ownership_test.cpp)
  target_include_directories(vmm_grow_ownership_test PRIVATE include)
  add_test(NAME vmm_grow_ownership_test COMMAND vmm_grow_ownership_test)
  # PLAN-p3-conv-owned-kv: the conversation-owned K/V registry - bytes charged once to the conversation's
  # Ledger row (MEM-6), one slot at a time (SCHED-3), unbind frees nothing (LIFE-I2), a captured-pointer
  # checksum survives a remap.  Fake window + fake backend, no GPU, no CUDA (the vmm_grow_test pattern)
  add_executable(conv_chunks_test src/program/conv_chunks_test.cpp src/program/conv_chunks.cpp)
  target_include_directories(conv_chunks_test PRIVATE include)
  add_test(NAME conv_chunks_test COMMAND conv_chunks_test)
  # PLAN-p3-conv-owned-kv item 2: SAGUARO_OVERRIDE's gates (CFG-3: registered names only, each with an
  # expiry, printed at start, none in production configs) and the K/V binding's verdict (PERF-7: remap only
  # where the probe's verdict says so; the binding=copy|remap override moves it for CB1's A/B, CFG-4) and
  # the VmmWindow adapter's forwarding.  Pure host logic, no GPU, no CUDA (the conv_chunks_test pattern)
  add_executable(overrides_test src/program/overrides_test.cpp src/program/overrides.cpp)
  target_include_directories(overrides_test PRIVATE include)
  add_test(NAME overrides_test COMMAND overrides_test)
  add_executable(slot_binding_test src/program/slot_binding_test.cpp src/program/slot_binding.cpp
                 src/program/overrides.cpp)
  target_include_directories(slot_binding_test PRIVATE include)
  add_test(NAME slot_binding_test COMMAND slot_binding_test)
  # P124e (round 10): the give-way crossing guard SAGUARO_DEBUG_SLOT_GUARD (header-only, CPU)
  add_executable(slot_give_guard_test src/core/slot_give_guard_test.cpp)
  target_include_directories(slot_give_guard_test PRIVATE include)
  add_test(NAME slot_give_guard_test COMMAND slot_give_guard_test)
  # ... carried out on a real conversation cache and session folder
  add_executable(park_release_test src/core/park_release_test.cpp src/core/session_dir.cpp src/core/session_log.cpp
                 src/core/conversation_file.cpp)
  target_include_directories(park_release_test PRIVATE include)
  target_link_libraries(park_release_test PRIVATE Threads::Threads)
  add_test(NAME park_release_test COMMAND park_release_test)
  # per-turn saves of a conversation that stays where it is: capture, delta, a request mid-save, a kill
  # what a turn save may leave out of a capture (header-only, CPU)
  add_executable(turn_bases_test src/program/turn_bases_test.cpp)
  target_include_directories(turn_bases_test PRIVATE include)
  add_test(NAME turn_bases_test COMMAND turn_bases_test)
  add_executable(turn_save_test src/core/turn_save_test.cpp src/core/session_dir.cpp src/core/session_log.cpp
                 src/core/conversation_file.cpp)
  target_include_directories(turn_save_test PRIVATE include)
  target_link_libraries(turn_save_test PRIVATE Threads::Threads)
  add_test(NAME turn_save_test COMMAND turn_save_test)
  # the held turn captures and the freed checkpoints' RAM: bounded, named and given back (RssAnon)
  add_executable(idle_host_ram_test src/core/idle_host_ram_test.cpp src/core/session_dir.cpp src/core/session_log.cpp
                 src/core/conversation_file.cpp)
  target_include_directories(idle_host_ram_test PRIVATE include)
  target_link_libraries(idle_host_ram_test PRIVATE Threads::Threads)
  add_test(NAME idle_host_ram_test COMMAND idle_host_ram_test)
  # issue #17 (PLAN-stop-save-backlog): a stop after 620 short requests - the fake engine's replay of that shape
  # on the session folder: the queue at the stop against one latest copy per conversation, the flush, and what
  # a superseded queued save costs (CPU only)
  add_executable(stop_save_backlog_test src/core/stop_save_backlog_test.cpp src/core/session_dir.cpp
                 src/core/session_log.cpp src/core/conversation_file.cpp)
  target_include_directories(stop_save_backlog_test PRIVATE include)
  target_link_libraries(stop_save_backlog_test PRIVATE Threads::Threads)
  add_test(NAME stop_save_backlog_test COMMAND stop_save_backlog_test)
  # issue #16 (PLAN-disk-stall-writes) item 3: the folder's writer paces the save writes - the pacer's decisions
  # on a fake clock and the wiring through SessionDir with a fake sync (CPU only)
  add_executable(write_pacer_test src/core/write_pacer_test.cpp src/core/session_dir.cpp
                 src/core/session_log.cpp src/core/conversation_file.cpp)
  target_include_directories(write_pacer_test PRIVATE include)
  target_link_libraries(write_pacer_test PRIVATE Threads::Threads)
  add_test(NAME write_pacer_test COMMAND write_pacer_test)
endif()

if(SAGUARO_HIP_GFX906)
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES gfx906 CACHE STRING "HIP architectures" FORCE)
  endif()
  # The CUDA-to-HIP names are Saguaro's one shared layer (include/saguaro/hip_compat at the project's top, the same
  # set every engine's HIP build includes; this path's variant is the layer's SAGUARO_HIP_GFX906 branches -
  # PLAN-p1-hip-compat item 2 merged the engine's own copy, include/saguaro_qfn/platform/hip_compat/, into it).
  set(_strata_gfx906_hip_compat "${CMAKE_CURRENT_SOURCE_DIR}/../../include/saguaro/hip_compat")
  if(NOT EXISTS "${_strata_gfx906_hip_compat}/cuda_runtime.h")
    message(FATAL_ERROR "engines/qfn's gfx906 build takes Saguaro's include/saguaro/hip_compat; not found at "
                        "${_strata_gfx906_hip_compat} (the tree must keep engines/qfn inside the repo)")
  endif()
  enable_language(HIP)
  find_package(hip REQUIRED)
  find_package(hipblas REQUIRED)
  add_library(CUDA::cudart INTERFACE IMPORTED)
  target_link_libraries(CUDA::cudart INTERFACE hip::host)
  target_compile_definitions(CUDA::cudart INTERFACE SAGUARO_HIP_GFX906=1 __HIP_PLATFORM_AMD__=1)
  target_include_directories(CUDA::cudart BEFORE INTERFACE ${_strata_gfx906_hip_compat})
  add_library(CUDA::cublas INTERFACE IMPORTED)
  target_link_libraries(CUDA::cublas INTERFACE roc::hipblas CUDA::cudart)
  set(CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES ${_strata_gfx906_hip_compat})
  include_directories(BEFORE ${_strata_gfx906_hip_compat})
  add_compile_definitions(SAGUARO_HIP_GFX906=1)
  message(STATUS "Strata: HIP (gfx906 compat) enabled, arch ${CMAKE_HIP_ARCHITECTURES}")
  set(_strata_gpu_runtime_target CUDA::cudart)
  set(_strata_gpu_blas_target CUDA::cublas)
  set(_strata_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
elseif(SAGUARO_ENABLE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures" FORCE)
  endif()
  # Pascal (sm_60 GP100-class, sm_61) and Volta (sm_70: V100 / Titan V, #236) are a Saguaro tier: asking for them
  # in CMAKE_CUDA_ARCHITECTURES - alone or together with newer archs - builds them, no flag.  What a pre-sm_75
  # request switches on follows the arch list, so _strata_pre75 is read from it once here and used below (the
  # MSVC CUDA runtime, the SAGUARO_PRE75_BUILD define and the pre-Turing tests).  Those cards need a CUDA 12.x
  # toolkit: CUDA 13 dropped sm_60 and sm_70 (nvcc fails CMake's compiler test with "compute_70").
  set(_strata_pre75 OFF)
  foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX REPLACE "-.*$" "" _base "${_a}")     # 120-real / 120-virtual are still 120
    if(_base MATCHES "^[0-9]+$" AND _base LESS 75)
      set(_strata_pre75 ON)
    endif()
  endforeach()
  # #585: CMake links CUDA code with the STATIC runtime by default, and the targets below also link CUDA::cudart (the
  # DLL's import library).  MSVC with a CUDA 12.x toolkit - the Pascal / Volta build - then fails with LNK1169
  # (every cudart symbol defined twice); GNU ld lets it pass.  That build links the shared runtime alone.  The
  # sm_75-and-newer build is unchanged; -DCMAKE_CUDA_RUNTIME_LIBRARY overrides.
  if(MSVC AND _strata_pre75 AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  endif()
  enable_language(CUDA)
  # (#2280: cudart and cuBLAS come from the CUDA compiler's own toolkit: without a root, FindCUDAToolkit can take
  # them from a distribution package's library root instead - Debian's nvidia-cuda-toolkit (CUDA 12.x) beside a
  # CUDA 13 nvcc - and the engine then builds, loads and runs against an older cuBLAS whose heuristics do not know
  # the newer cards.  An explicit -DCUDAToolkit_ROOT or the environment variable keeps its own selection.  In
  # the parent build (P1.3: add_subdirectory, one shared cache) the top level's toolkit selection reaches this
  # tree; standalone (this tree's own cmake process, as before) it does not.)
  if(NOT DEFINED CUDAToolkit_ROOT AND NOT DEFINED ENV{CUDAToolkit_ROOT} AND CMAKE_CUDA_COMPILER_TOOLKIT_ROOT)
    set(CUDAToolkit_ROOT "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}")
  endif()
  # `enable_language(CUDA)` gives the .cu compile rules but NOT the imported targets, so `CUDA::cudart` has to
  # be brought in explicitly for the host-side tests that call cudaMalloc themselves.
  find_package(CUDAToolkit REQUIRED)
  foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX REPLACE "-.*$" "" _base "${_a}")     # 120-real / 120-virtual are still 120
    # Turing port: developed and measured on sm_120 (RTX 50); the tf32 mma in the QSA scorer has a
    # portable fp32-FMA fallback, so RTX 20 (75), 30 (86), RTX 40 (89) and RTX 50 (120) build too.
    if(_base STREQUAL "native" OR _base STREQUAL "all" OR _base STREQUAL "all-major")
      continue()
    endif()
    if(_base LESS 60)
      message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES '${CMAKE_CUDA_ARCHITECTURES}': the oldest GPU architecture this "
                          "engine builds for is compute capability 6.0 (sm_60, Pascal GP100-class)")
    endif()
    # #220 / #224: RTX 50 engines built with CUDA 12.8 crashed in the prompt path on Linux (13.0 and newer did not)
    if(_base GREATER_EQUAL 120 AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
      message(WARNING "Building for sm_${_base} (RTX 50) with CUDA ${CMAKE_CUDA_COMPILER_VERSION}: engines built with "
                      "CUDA 12.8 crashed on long prompts on these cards (issues #220, #224). Use CUDA 13.0 or newer.")
    endif()
  endforeach()
  if(_strata_pre75)
    # every target sees it: the Pascal / Volta code paths (the Volta prompt attention, PR #600; the two intrinsics
    # they miss are replaced in include/saguaro_qfn/kernels/dp4a.hpp - `__dp4a` (6.1+) bit-exactly, `__nanosleep` (7.0+)
    # as a busy pause) are compiled into a build whose arch list asks for sm_60/61/70, so an sm_75-and-newer build
    # keeps exactly the code it had
    add_compile_definitions(SAGUARO_PRE75_BUILD=1)
  endif()
  message(STATUS "Strata: CUDA enabled, arch ${CMAKE_CUDA_ARCHITECTURES}")
  # (D-014's unknown-card path, the PTX half - the top-level CMakeLists.txt's same rule, from the same helper
  #  (this tree's copy, cmake/cuda_ptx.cmake: this tree builds standalone - tools/qfn/build_hip.sh configures it
  #  directly), for a configure of it alone: every CUDA target here also embeds PTX for the newest architecture of
  #  this list, so a card newer than every architecture named JIT-compiles that PTX at load instead of failing
  #  with no kernel image for it.  The top-level build's list already carries the entry, and the call below is
  #  then a no-op.  The w4a4 unit's own 12x -> 12xa transform reads the list after this: its 120a-virtual is the
  #  arch-specific PTX that unit is for (a card without that image falls back to W4A8 at run time, as its comment
  #  says), and the binary's generic newest-arch PTX comes from the engine's own objects.)
  include(${CMAKE_CURRENT_LIST_DIR}/cmake/cuda_ptx.cmake)
  maya_cuda_embed_ptx(CMAKE_CUDA_ARCHITECTURES CMAKE_CUDA_ARCHITECTURES label Strata)
  set(_strata_gpu_runtime_target CUDA::cudart)
  set(_strata_gpu_blas_target CUDA::cublas)
  set(_strata_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
elseif(SAGUARO_ENABLE_HIP)
  set(_strata_gpu_runtime_target strata_hip_runtime)
  set(_strata_gpu_blas_target ${SAGUARO_HIP_BLAS_TARGETS})
  set(_strata_gpu_include_directories ${SAGUARO_HIP_COMPAT_INCLUDE_DIR})
endif()

# Warnings live on an INTERFACE target the project's own code links, NOT in add_compile_options: applied
# globally they would also hit FetchContent'd Catch2, whose -W4 warnings are not this project's to fix and
# whose /WX failures would be indistinguishable from our own.
#
# Every flag is guarded by COMPILE_LANGUAGE:CXX.  Without that guard nvcc receives bare `/W4 /utf-8` and dies
# with "A single input file is required for a non-link phase" - it parses them as inputs rather than host
# flags.  Host flags for CUDA must go through -Xcompiler, which is what COMPILE_LANGUAGE:CUDA does below.
# (MSVC, not the compiler's ID: it is also true for clang-cl, where -Wall means every warning clang has - 100,000 lines a
#  build - and /W4 means clang's -Wall -Wextra.)
add_library(strata_warnings INTERFACE)
target_compile_options(strata_warnings INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${MSVC}>>:/W4>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${MSVC}>>:/utf-8>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:${MSVC}>>>:-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:${MSVC}>>>:-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${MSVC}>>:-Xcompiler=/W4>
  $<$<COMPILE_LANGUAGE:HIP>:-Wall>
  $<$<COMPILE_LANGUAGE:HIP>:-Wextra>)
if(SAGUARO_WERROR)
  target_compile_options(strata_warnings INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${MSVC}>>:/WX>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:${MSVC}>>>:-Werror>
    $<$<COMPILE_LANGUAGE:HIP>:-Werror>)
endif()

# ---- strata_artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(strata_artifact INTERFACE)
target_include_directories(strata_artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_artifact INTERFACE strata_warnings)

add_executable(strata-gguf src/artifact/gguf_reader.cpp)
target_link_libraries(strata-gguf PRIVATE strata_artifact)

add_executable(strata-dequant src/artifact/dequant.cpp)
target_link_libraries(strata-dequant PRIVATE strata_artifact)
# this file is now nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(strata-dequant PRIVATE SAGUARO_DEQUANT_SELFTEST)
if(SAGUARO_BUILD_TESTS)
  add_executable(batch_telemetry_test src/core/batch_telemetry_test.cpp)
  target_include_directories(batch_telemetry_test PRIVATE include)
  add_test(NAME batch_telemetry_test COMMAND batch_telemetry_test)
  add_executable(logit_bias_test src/core/logit_bias_test.cpp)
  target_include_directories(logit_bias_test PRIVATE include)
  add_test(NAME logit_bias_test COMMAND logit_bias_test)
  # the reader refuses a duplicate tensor name at open, naming it (a synthetic GGUF: no model, no GPU)
  if(NOT TARGET gguf_reader_test)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(gguf_reader_test src/artifact/gguf_reader_test.cpp)
    target_link_libraries(gguf_reader_test PRIVATE strata_artifact)
    add_test(NAME gguf_reader_test COMMAND gguf_reader_test)
  endif()
  # a split model's shards and their joint view: missing shard, split keys, duplicates, truncation (synthetic)
  add_executable(gguf_split_test tests/core/gguf_split_test.cpp)
  target_link_libraries(gguf_split_test PRIVATE strata_artifact)
  add_test(NAME gguf_split_test COMMAND gguf_split_test)
  # qe7: the split-K policy's tiling, combine order and CPU reference for the wide batched steps' router and
  # a/b splits (header-only, CPU; the kernels' GPU parity against the reference is the manager's card batch)
  add_executable(splitk_test src/kernels/splitk_test.cpp)
  target_include_directories(splitk_test PRIVATE include)
  add_test(NAME splitk_test COMMAND splitk_test)
  # the window router's gate (Strata #3476's STRATA_ROUTE_WIN as SAGUARO_ROUTE_WIN): the switch's answer per
  # build and env value, the batched path's predicate (header-only, CPU; the window's bitwise routing against
  # the per-token calls is route_window_parity's, on a card)
  add_executable(route_window_test tests/core/route_window_test.cpp)
  target_include_directories(route_window_test PRIVATE include)
  add_test(NAME route_window_test COMMAND route_window_test)
  # the settings-file reader (P3, p3-engine-settings; CFG-1, CTX-7): the config's "settings" block - valid,
  # unknown key, wrong type, the sentinel (header-only, CPU; a synthetic config, no model, no GPU).  The
  # reader takes the top tree's JSON reader (src/strata_fmt/sf_json.h) the way the engine takes Saguaro's
  # shared hip_compat layer: the include path crosses the trees ("strata_fmt/sf_json.h")
  add_executable(settings_file_test tests/core/settings_file_test.cpp)
  target_include_directories(settings_file_test PRIVATE include "${CMAKE_CURRENT_SOURCE_DIR}/../../src")
  add_test(NAME settings_file_test COMMAND settings_file_test)
  # gate-plan-precheck (Ken 12-19): the recorded facts' JSON - --dump-facts writes it from the real probe,
  # --facts feeds it to --plan in the probe's place (header-only, CPU: the round trip and the planner's
  # answer over the file - byte-for-byte the hand-built facts' answer, the production fixtures' figures;
  # the probe's own answer on a card host needs the driver and is the manager's)
  add_executable(recorded_facts_test tests/core/recorded_facts_test.cpp)
  target_include_directories(recorded_facts_test PRIVATE include "${CMAKE_CURRENT_SOURCE_DIR}/../../src")
  add_test(NAME recorded_facts_test COMMAND recorded_facts_test)
  # the load-time plan's glue (P3, p3-plan-at-load; CTX-3, CTX-3a, MEM-4, ERR-12): the verdict (valid /
  # over-allocated / physically infeasible - Ken 12-16: an over-allocated context is never refused), the
  # ERR-12 and warning lines, the named-overhead constants and the fact parsers (header-only, CPU; the
  # runtime/mem include directory is already on this tree's path, p2-route-allocs - no GPU, no model)
  add_executable(load_plan_test src/core/load_plan_test.cpp)
  target_include_directories(load_plan_test PRIVATE include)
  add_test(NAME load_plan_test COMMAND load_plan_test)
  # p3-memory-modes (1.4 P3 item 8; MEM-11, MEM-9 off in dedicated, D-008; UPDATE D-041): the memory
  # modes' glue - the mode parse, the dedicated load's byte plan over the real planner, the pin's
  # verdict (D-041: a failed pin continues shared, loudly - there is no force_config), the
  # pin-failed and dedicated lines, and the retag-only own give-way (Ledger::retag moves a committed
  # chunk's owner; nothing is unpinned; the HostArena's sub-allocation retag rides the same rule)
  # (header-only + the fake backend, CPU; the runtime/mem include directory is already on this tree's
  # path, p2-route-allocs - no GPU, no model; the lock library's own test is the top lock_test)
  find_package(Threads REQUIRED)
  add_executable(memory_modes_test src/core/memory_modes_test.cpp)
  target_include_directories(memory_modes_test PRIVATE include)
  target_link_libraries(memory_modes_test PRIVATE Threads::Threads)
  add_test(NAME memory_modes_test COMMAND memory_modes_test)
  # BasinKV (ported from PolyStrata, src/basinkv/): the host-side config, window partitioning, footprint
  # estimate and WHT sign generation (CPU; the pool's GPU tests - basinkv_test below - are the card's)
  add_executable(basinkv_host_test src/basinkv/basinkv_host_test.cpp src/basinkv/basinkv.cpp)
  target_compile_definitions(basinkv_host_test PRIVATE STRATA_BASINKV_HOST_ONLY=1)
  add_test(NAME basinkv_host_test COMMAND basinkv_host_test)
  # the model families (qwen4exp, qwen35moe): the guards, the geometry from metadata, the layout tables (synthetic)
  add_executable(model_family_test tests/core/model_family_test.cpp)
  target_link_libraries(model_family_test PRIVATE strata_artifact)
  add_test(NAME model_family_test COMMAND model_family_test)
  # Qwen4 (qwen4exp at other sizes): the geometry table, the dense / MoE layout tables, the QSA selection rule
  # how --batch cuts a prompt read into pieces (a layer split with no slot decoding must still reach a BYIELD)
  add_executable(batch_read_test tests/program/batch_read_test.cpp)
  target_include_directories(batch_read_test PRIVATE include)
  add_test(NAME batch_read_test COMMAND batch_read_test)
  # PR #54 review: the turn-save rest gate and the idle poll that re-ticks it (header-only, CPU)
  add_executable(turn_save_gate_test tests/program/turn_save_gate_test.cpp)
  target_include_directories(turn_save_gate_test PRIVATE include)
  add_test(NAME turn_save_gate_test COMMAND turn_save_gate_test)
  # PLAN resume-first-1212: the admission queue's rule - a returning turn's small read (at most the fast lane's
  # size of new tokens after the deepest held start) goes on its own, out of line behind a line the run cannot
  # take (header-only, CPU; the read itself and the long read's pieces are the manager's card test)
  add_executable(admit_first_test tests/program/admit_first_test.cpp)
  target_include_directories(admit_first_test PRIVATE include)
  add_test(NAME admit_first_test COMMAND admit_first_test)
  add_executable(loan_room_test tests/program/loan_room_test.cpp)
  target_include_directories(loan_room_test PRIVATE include)
  add_test(NAME loan_room_test COMMAND loan_room_test)
  # why --batch is off, the Mac refusal included (batch_gate.hpp, MP2 / audit B8): header-only rule, no GPU
  add_executable(batch_gate_test tests/program/batch_gate_test.cpp)
  target_include_directories(batch_gate_test PRIVATE include)
  add_test(NAME batch_gate_test COMMAND batch_gate_test)
  # B1: the batched read's queue gate - signalled release, live holds, and the urgent piece that goes on at once
  add_executable(br_gate_test tests/program/br_gate_test.cpp)
  target_include_directories(br_gate_test PRIVATE include)
  add_test(NAME br_gate_test COMMAND br_gate_test)
  # SAGUARO_STAGE_SERVE: the layer split's stages' cores, by their GPUs' NUMA nodes and their layers (header-only)
  add_executable(stage_cores_test tests/program/stage_cores_test.cpp)
  target_include_directories(stage_cores_test PRIVATE include)
  add_test(NAME stage_cores_test COMMAND stage_cores_test)
  # the model's geometry from its metadata, and the check against the kernels' compiled shape (synthetic)
  add_executable(gguf_geometry_test tests/core/gguf_geometry_test.cpp)
  target_link_libraries(gguf_geometry_test PRIVATE strata_artifact)
  add_test(NAME gguf_geometry_test COMMAND gguf_geometry_test)
  # --plan's geometry check on a Qwen4 file: select_geometry_for_file from the model file before the guard reads
  # it, or a 40-layer Qwen4 file is refused against Flash-Next's 48-layer compiled shape (synthetic: no model, no GPU)
  add_executable(qwen4_geometry_select_test tests/core/qwen4_geometry_select_test.cpp)
  target_link_libraries(qwen4_geometry_select_test PRIVATE strata_artifact)
  add_test(NAME qwen4_geometry_select_test COMMAND qwen4_geometry_select_test)

  # the hipBLASLt tuning header's architecture gate: RDNA4 siblings share solution IDs, RDNA3 siblings share
  # theirs, cross-family pairs and version mismatches stay rejected (synthetic tables: no model, no GPU)
  add_executable(tuning_header_arch_family_test tests/prefill/tuning_header_arch_family_test.cpp)
  target_include_directories(tuning_header_arch_family_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/prefill")
  add_test(NAME tuning_header_arch_family_test COMMAND tuning_header_arch_family_test)

  # SAGUARO_GEMM_AUTOTUNE: the first-start autotune's table - the fingerprint gate, the atomic save, the
  # write-once merge, the nearest-bucket lookup, the variant tokens, the sweep's shape list (synthetic files:
  # no model, no GPU)
  add_executable(gemm_autotune_test tests/prefill/gemm_autotune_test.cpp)
  target_include_directories(gemm_autotune_test PRIVATE include)
  add_test(NAME gemm_autotune_test COMMAND gemm_autotune_test)

  # sm61_dense_mmq_skip / prefill_mmq_skip (env-reads-1313-settings; were SAGUARO_SM61_DENSE_MMQ_SKIP /
  # SAGUARO_PREFILL_MMQ_SKIP): the class exclusion that keeps a tensor's class on the
  # prompt's FP16 route instead of the int8 MMQ (the review's KL arms): header-only rule, no GPU
  add_executable(mmq_dense_skip_test tests/prefill/mmq_dense_skip_test.cpp)
  target_include_directories(mmq_dense_skip_test PRIVATE include)
  add_test(NAME mmq_dense_skip_test COMMAND mmq_dense_skip_test)

  # the auto layer split's minimum stage size (#1616): header-only rule, no GPU
  add_executable(split_rules_test tests/program/split_rules_test.cpp)
  target_include_directories(split_rules_test PRIVATE include)
  add_test(NAME split_rules_test COMMAND split_rules_test)

  # PLAN-turbo-live: the skip's request-line value -> kernel bar mapping and its layout gates: header-only, no GPU
  add_executable(turbo_skip_map_test tests/program/turbo_skip_map_test.cpp)
  target_include_directories(turbo_skip_map_test PRIVATE include)
  add_test(NAME turbo_skip_map_test COMMAND turbo_skip_map_test)

  # the prompt planner's host-memory model (#2824): header-only, no GPU
  add_executable(prefill_plan_test tests/program/prefill_plan_test.cpp)
  target_include_directories(prefill_plan_test PRIVATE include)
  add_test(NAME prefill_plan_test COMMAND prefill_plan_test)

  # SAGUARO_SHORT_READS: the split's CPU share and the lazy refill's rules: header-only, no GPU
  add_executable(short_reads_test tests/program/short_reads_test.cpp)
  target_include_directories(short_reads_test PRIVATE include)
  add_test(NAME short_reads_test COMMAND short_reads_test)

  # the default CPU prefill share is not armed when every expert is resident (#1595): header-only rule, no GPU
  add_executable(share_rules_test tests/prefill/share_rules_test.cpp)
  target_include_directories(share_rules_test PRIVATE include)
  add_test(NAME share_rules_test COMMAND share_rules_test)

  # SAGUARO_PREFILL_HELP_MULTI: the idle card on a multi-chunk read - the schedule, the (layer, expert) share and the
  # DS4 help-guard 8d73f40 ordering rule: header-only, no GPU
  add_executable(prefill_help_test tests/prefill/prefill_help_test.cpp)
  target_include_directories(prefill_help_test PRIVATE include)
  add_test(NAME prefill_help_test COMMAND prefill_help_test)
  # SAGUARO_DECODE_WORK_STEAL: a waiting stage card taking the busy stage's expert rows - the gate, the
  # (layer, expert) share and the off-card cost model (the fleet capture's bandwidths): header-only, no GPU
  add_executable(work_steal_test tests/core/work_steal_test.cpp)
  target_include_directories(work_steal_test PRIVATE include)
  add_test(NAME work_steal_test COMMAND work_steal_test)

  # G14: the SAGUARO_GDN_CHUNK arch gate (gdn_chunk_path_of) - the launch bytes tested against the card's
  # own opt-in ceiling (cudaDevAttrMaxSharedMemoryPerBlockOptin, 49152 on sm_6x): both the 66048 B kkt tile
  # and the 86016 B wmma tile are past it, so Pascal and every non-Volta cc refuse the switch):
  # header-only, no GPU
  add_executable(gdn_chunk_arch_gate_test tests/prefill/gdn_chunk_arch_gate_test.cpp)
  target_include_directories(gdn_chunk_arch_gate_test PRIVATE include)
  add_test(NAME gdn_chunk_arch_gate_test COMMAND gdn_chunk_arch_gate_test)

  # X6: the SAGUARO_GDN_CHUNKED_SM75 host rules (gdn_chunk_sm75.hpp) - the cc gate (mma.m16n8k8 and ldmatrix
  # are Turing 7.5 instructions: 7.5+ pass, Pascal/Volta/Xavier and a failed query refuse, the occupancy half
  # of the gate stays card-side) and the token floor both chunked forces dispatch on: header-only, no GPU
  add_executable(gdn_chunk_sm75_gate_test tests/prefill/gdn_chunk_sm75_gate_test.cpp)
  target_include_directories(gdn_chunk_sm75_gate_test PRIVATE include)
  add_test(NAME gdn_chunk_sm75_gate_test COMMAND gdn_chunk_sm75_gate_test)

  # the Windows HIP auto prefill chunk cap (#1630) and the commit-limit verdict (#1607): header-only, no GPU
  add_executable(host_limits_test tests/platform/host_limits_test.cpp)
  target_include_directories(host_limits_test PRIVATE include)
  add_test(NAME host_limits_test COMMAND host_limits_test)
  # P124x (a): how much of the host the resident tier may claim (resident_policy.hpp): header-only, no GPU
  add_executable(resident_policy_test tests/program/resident_policy_test.cpp)
  target_include_directories(resident_policy_test PRIVATE include)
  add_test(NAME resident_policy_test COMMAND resident_policy_test)
  # bl30: the host-RAM plan (host_ram_plan.hpp) - every consumer sized from the machine in the fixed priority
  # order, the cut from the bottom of the order when the machine is over-committed: header-only, no GPU
  add_executable(host_ram_plan_test tests/core/host_ram_plan_test.cpp)
  target_include_directories(host_ram_plan_test PRIVATE include)
  add_test(NAME host_ram_plan_test COMMAND host_ram_plan_test)
  # PLAN-kv-elastic-vram: the resident K/V as the lowest-priority borrower of the elastic pool
  # (kv_elastic_vram.hpp) - the grow/shrink bounds, the longest-active-first order and split, the rate-limit
  # gate: header-only, no GPU
  add_executable(kv_elastic_vram_test tests/program/kv_elastic_vram_test.cpp)
  target_include_directories(kv_elastic_vram_test PRIVATE include)
  add_test(NAME kv_elastic_vram_test COMMAND kv_elastic_vram_test)
  # P124x (b): the VRAM floor the ROCm expert cache sizes against (vram_policy.hpp): header-only, no GPU
  add_executable(vram_policy_test tests/program/vram_policy_test.cpp)
  target_include_directories(vram_policy_test PRIVATE include)
  add_test(NAME vram_policy_test COMMAND vram_policy_test)
  # port-strata-mtp-vram (Strata a97fe55c7): the VRAM reserve of a start with the MTP drafter follows the chunk, the
  # context and the slots, with the start ladder (mtp_reserve.hpp): header-only, no GPU
  add_executable(mtp_reserve_test tests/core/mtp_reserve_test.cpp)
  target_include_directories(mtp_reserve_test PRIVATE include)
  add_test(NAME mtp_reserve_test COMMAND mtp_reserve_test)
  # SAGUARO_MTP_DRAFT_PASSES: the row-packing rules of the passes a batch round's MTP drafts run in over the
  # drafting slots (mtp_pass.hpp) - the per-slot path's own arithmetic, header-only, no GPU
  add_executable(mtp_pass_rows_test tests/core/mtp_pass_rows_test.cpp)
  target_include_directories(mtp_pass_rows_test PRIVATE include)
  add_test(NAME mtp_pass_rows_test COMMAND mtp_pass_rows_test)

  # X2 (SAGUARO_QFN_PREFETCH): the guess rule (recents, heat, caps, dedup, skip) and the ring's slot-reuse rule
  # (ring_pick_slot) - host bookkeeping only, no GPU and no CUDA.  std::mutex: the thread library on the strict
  # toolchains where it still lives outside libc (host_ring_test's lesson; this block runs without a GPU toolkit,
  # so it finds Threads itself).
  find_package(Threads REQUIRED)
  add_executable(qfn_prefetch_test tests/core/qfn_prefetch_test.cpp src/core/qfn_prefetch.cpp)
  target_include_directories(qfn_prefetch_test PRIVATE include)
  target_link_libraries(qfn_prefetch_test PRIVATE Threads::Threads)
  add_test(NAME qfn_prefetch_test COMMAND qfn_prefetch_test)
  set_tests_properties(qfn_prefetch_test PROPERTIES TIMEOUT 30)
  # port-basalt-speed-1211 (Basalt c6dc00aa6 / e93ed1a79 / af804272d's shapes, our own code): the ported kernel
  # shapes proven on the CPU - the router's pick (sort-once + pop against the rescan loop it replaces,
  # router_pick_parity) and the q4_0 prompt-attention gather's window reader (q4_win_parity).  Header-only, no
  # GPU and no CUDA toolkit: both run anywhere.
  add_executable(router_pick_parity src/kernels/router_pick_parity.cpp)
  target_include_directories(router_pick_parity PRIVATE include)
  add_test(NAME router_pick_parity COMMAND router_pick_parity)
  add_executable(q4_win_parity src/kernels/q4_win_parity.cpp)
  target_include_directories(q4_win_parity PRIVATE include)
  add_test(NAME q4_win_parity COMMAND q4_win_parity)
endif()

# ---- strata_plan ----------------------------------------------------------
# Also header-only.  A "planner" that hides state would be one whose decision is not inspectable, and the
# whole point of P1.S9 is that the decision is arithmetic you can check by hand.
add_library(strata_plan INTERFACE)
target_include_directories(strata_plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_plan INTERFACE strata_warnings)

add_executable(strata-plan src/plan/plan_main.cpp)
target_link_libraries(strata-plan PRIVATE strata_plan)

# ---- strata_core (GPU runtime) ---------------------------------------------
# Only built when a GPU backend is on, so the Phase 1 targets keep working without a toolkit.
if(SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP)
  # P4 split's M2 (PLAN-p4-qfn-host-api step 2; the map's platform/): R25's PCIe/pool probes + PcieAuto + the
  # warm-thread globals and R86's placement half (the NUMA_PLACE / NUMA_CARD / PARK_NUMA block) moved out of
  # generate.cpp (include/saguaro_qfn/platform/pcie_probe.hpp + numa_placement.hpp).  Not CPU-only: the probe times real
  # host->device copies and the placement asks the card's NUMA node - so they ride strata_core's PUBLIC GPU runtime
  # link exactly like graph.cpp's host translation unit does, and the `#if defined(SAGUARO_USE_HIP)` lines stay
  # verbatim (the definition rides the runtime target, as the comments beside strata_platform / strata_obs note).
  # MU-8 (the merge with qfn-mu8-one-cmake): the sources are the one list's SAGUARO_QFN_SRC_CORE
  # (cmake/qfn_host_sources.cmake), which carries the two platform seats since P4 split's M2.
  add_library(strata_core STATIC ${SAGUARO_QFN_SRC_CORE})
  target_include_directories(strata_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  # numa_placement.hpp carries strata/config/options.hpp, whose settings_file.hpp reads the top tree's JSON reader
  # (strata_fmt/sf_json.h under src/) - the same crossing strata_config takes above, so the archive takes the path
  # too (PUBLIC: the header is public, and the strata target's own copy of the path already covers generate.cpp).
  target_include_directories(strata_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/../../src")
  # the DFlash2 drafter (src/core/dflash2.cpp, src/kernels/cuda/dflash2.cu) exists in the CUDA and HIP builds; the Metal and SYCL builds compile without it
  target_compile_definitions(strata_core PUBLIC SAGUARO_HAVE_DFLASH2=1)
  if(SAGUARO_ENABLE_CUDA AND _strata_pre75)
    # the runtime device check (src/core/device.cu) admits the cards this build was made for (#236)
    target_compile_definitions(strata_core PRIVATE SAGUARO_PRE75_BUILD=1)
  endif()
  # The selected runtime is PUBLIC because graph.cpp is a HOST translation unit that calls cudaGraphLaunch and
  # cudaEventQuery: the .cu sources get cudart through the CUDA language rules, a .cpp does not, and the
  # linker error ("unresolved external symbol cudaGraphInstantiate") names the function rather than the cause.
  target_link_libraries(strata_core PUBLIC strata_plan strata_warnings ${_strata_gpu_runtime_target})

  if(NOT TARGET strata-device)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(strata-device src/core/device_main.cpp)
    target_link_libraries(strata-device PRIVATE strata_core)
    set(_strata_device_own ON)
    set(_strata_device_target strata-device)
  elseif(SAGUARO_ENABLE_HIP)
    # Under the top project on HIP the name is taken by the top's older tool (no --list-devices), which lands in
    # build/; serve's hip_auto_devices runs `strata-device --list-devices` BESIDE the engine (build/qfn/), so this
    # tree's own tool is built under another target name, same file name, in this binary dir.
    add_executable(strata-device-qfn src/core/device_main.cpp)
    target_link_libraries(strata-device-qfn PRIVATE strata_core)
    set_target_properties(strata-device-qfn PROPERTIES OUTPUT_NAME strata-device
                          RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    set(_strata_device_own ON)
    set(_strata_device_target strata-device-qfn)
  endif()

  add_executable(strata-load src/core/load_main.cpp)
  target_link_libraries(strata-load PRIVATE strata_core strata_kernels)

  add_executable(strata-concurrent src/core/concurrent_main.cpp)
  target_include_directories(strata-concurrent PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(strata-concurrent PRIVATE strata_core strata_kernels ${_strata_gpu_runtime_target})

  add_executable(strata-overlap src/core/overlap_main.cpp)
  # a .cpp that calls cudaMemcpyAsync itself needs the toolkit headers and cudart explicitly
  target_include_directories(strata-overlap PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(strata-overlap PRIVATE strata_core strata_kernels ${_strata_gpu_runtime_target})

  # The load test needs the 34 GB artifact, so it is registered ONLY where that artifact exists.  A test that
  # silently skips is a test that stops running; an absent registration is visible in the configure output.
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin)
    add_test(NAME expert_arena_load
             COMMAND strata-load --file ${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin --layers 1)
    set_tests_properties(expert_arena_load PROPERTIES PASS_REGULAR_EXPRESSION "per-layer checksums")
  else()
    message(STATUS "strata: pack/full/experts.bin absent - the expert arena load test is NOT registered")
  endif()

  # ---- strata_kernels (P2.S2) ----
  # Naive first, each with a parity test against a reference that was itself validated against ggml.  The
  # kernels link `strata_artifact` for the scalar dequantizers, because using the VALIDATED scalar path as the
  # reference is the whole point - a kernel checked against another copy of itself proves nothing.
  add_library(strata_kernels STATIC src/kernels/cuda/dequant_s2.cu src/kernels/cuda/s2_gemv.cu
                          src/kernels/cuda/s_gemv.cu
                          src/kernels/cuda/s_gemv_pair.cu
                          src/kernels/cuda/gdn_conv_fuse.cu
                          src/kernels/cuda/s2_gemv_quads.cu
                          src/kernels/cuda/s2_gemv_fast.cu
                          src/kernels/cuda/router_top10.cu
                          src/kernels/cuda/quantize_act.cu
                          src/kernels/cuda/rope.cu
    src/kernels/rope_host.cpp   # MU-11: rope.cu's host half, backend-neutral
                          src/kernels/cuda/sampler.cu
                          src/kernels/cuda/s2_gemv_q8.cu
    src/kernels/cuda/s2_expert_grouped.cu
    src/kernels/shared_expert_host.cpp   # MU-11: shared_expert.cu's host half, backend-neutral
                          src/kernels/cuda/shared_expert.cu
    src/kernels/gr_host.cpp   # MU-11: gr.cu's host half, backend-neutral
                          src/kernels/cuda/gr.cu
                          src/kernels/cuda/gdn.cu
                          src/kernels/cuda/qsa.cu
                          src/kernels/cuda/elementwise.cu
                          src/kernels/cuda/bf16_gemv.cu
                          src/kernels/cuda/native_mmvq.cu
    src/kernels/native_mmvq_host.cpp   # MU-11: native_mmvq.cu's host half (the type gate), backend-neutral
                          src/kernels/cuda/native_bf16.cu
                          src/kernels/cuda/splitk.cu
                          src/kernels/cuda/native_gr_norm.cu
                          src/kernels/cuda/native_moe.cu
    src/kernels/native_moe_host.cpp   # MU-11: native_moe.cu's host half, backend-neutral
    src/kernels/native_gdn_host.cpp   # MU-11: native_gdn.cu's host half, backend-neutral
                          src/kernels/cuda/native_gdn.cu
                          src/kernels/cuda/native_gr_postops.cu
                          src/kernels/cuda/native_router.cu
    src/kernels/native_router_host.cpp   # MU-11: native_router.cu's host half, backend-neutral
                          src/kernels/cuda/route_prior.cu
                          src/kernels/cuda/native_gdn_preprocess.cu
                          src/kernels/cuda/native_qsa.cu
    src/kernels/native_qsa_host.cpp   # MU-11: native_qsa.cu's host half, backend-neutral
                          src/kernels/cuda/native_rope.cu
    src/kernels/native_rope_host.cpp   # MU-11: native_rope.cu's host half, backend-neutral
                          src/kernels/cuda/native_ple_postops.cu
                          src/kernels/cuda/native_flash_attn.cu
                          src/kernels/cuda/native_qsa_indexer.cu
    src/kernels/native_qsa_indexer_host.cpp   # MU-11: native_qsa_indexer.cu's host half, backend-neutral
                          src/kernels/cuda/native_qsa_score.cu
                          src/kernels/cuda/ple.cu
    src/kernels/ple_host.cpp   # MU-11: ple.cu's host half, backend-neutral
                          src/kernels/cuda/kv_q8.cu
                          src/kernels/cuda/yarn_step.cu
                          src/kernels/cuda/kv_stream.cu
                          src/kernels/cuda/kv_q4.cu
                          src/kernels/cuda/fused_gr.cu
                          src/kernels/cuda/cvec.cu
                          src/kernels/cuda/loop_adapter.cu
                          src/kernels/cuda/qsa_decode_attn.cu
                          src/kernels/cuda/qsa_prompt_attn.cu
                          src/kernels/cuda/fused_gdn.cu
                          src/kernels/cuda/dequant_bf16.cu
                          src/kernels/cuda/qsa_select.cu
                          src/kernels/cuda/qsa_pattn.cu
                          src/kernels/cuda/verify_kernels.cu
                          src/kernels/cuda/dflash2.cu
                          src/kernels/cuda/dmtp.cu
                          src/kernels/cuda/mtp_head2.cu
                          src/kernels/cuda/iq_kernels.cu
                          ${SAGUARO_QFN_SRC_NGRAM})
  target_link_libraries(strata_kernels PUBLIC strata_core strata_artifact ${_strata_gpu_blas_target})
  # BasinKV (ported from PolyStrata, src/basinkv/): the pool's GPU tests - Quest/Sphere index parity, the
  # Radix Top-K + successor co-fetch + LRS eviction bijection, short-context bit-identicality, INT8/WHT-INT4
  # UVA & non-UVA gather, CUDA graph replay across block boundaries, truncate & export/import, and the QSA
  # score-plane selection (upstream PR #557's coverage).  Synthetic, no model; exits 77 (skip) without a GPU.
  # The engine's QSA-layer wiring is the follow-up (the port's REPORT maps it); until then this is the
  # subsystem's own build-and-run gate on every card class.
  if(SAGUARO_BUILD_TESTS)
    add_executable(basinkv_test src/basinkv/basinkv_test.cu src/basinkv/basinkv.cpp src/basinkv/basinkv.cu)
    target_include_directories(basinkv_test PRIVATE include)
    target_link_libraries(basinkv_test PRIVATE ${_strata_gpu_runtime_target})
    add_test(NAME basinkv_test COMMAND basinkv_test)
    set_tests_properties(basinkv_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  # bl38: hc_q8_load_bench - the SAGUARO_HC_Q8 read's two kernels (copies of fused_gr.cu's gr_down_q8_kernel /
  # gr_up_q8_kernel) with the old per-lane 2-byte Q8_0 loads against the SAGUARO_HC_Q8_COALESCED loader, timed at
  # both shapes; --check compares the two loaders' outputs bitwise.  Not built by default: the manager builds it on
  # the card host (cmake --build <dir> --target hc_q8_load_bench) and runs it on a P40 / T4.  CUDA only.
  if(SAGUARO_ENABLE_CUDA AND NOT SAGUARO_HIP_GFX906)
    add_executable(hc_q8_load_bench EXCLUDE_FROM_ALL src/kernels/cuda/hc_q8_load_bench.cu)
    target_include_directories(hc_q8_load_bench PRIVATE include)
    target_link_libraries(hc_q8_load_bench PRIVATE ${_strata_gpu_runtime_target})
  endif()
  # Exact gfx1100 prompt scorer (PR1825 method port): optional standalone test,
  # also available where the published source omits tests/.
  option(SAGUARO_PARITY_GFX1100_QSA_SCORES "Build the exact gfx1100 QSA score/ID check" OFF)
  if(SAGUARO_ENABLE_HIP AND (SAGUARO_BUILD_TESTS OR SAGUARO_PARITY_GFX1100_QSA_SCORES))
    set_source_files_properties(src/kernels/cuda/qsa_scores_gfx1100_test.cu
                                src/kernels/qsa_scores_gfx1100_parity.cpp PROPERTIES LANGUAGE HIP)
    add_executable(qsa_scores_gfx1100_parity src/kernels/qsa_scores_gfx1100_parity.cpp
                                           src/kernels/cuda/qsa_scores_gfx1100_test.cu)
    target_include_directories(qsa_scores_gfx1100_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(qsa_scores_gfx1100_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    enable_testing()
    add_test(NAME qsa_scores_gfx1100_parity COMMAND qsa_scores_gfx1100_parity --full)
    set_tests_properties(qsa_scores_gfx1100_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180
      ENVIRONMENT "SAGUARO_SCORES_THREAD=1;SAGUARO_SCORES_THREAD_TRACE=1")
  endif()
  # perf-review D-1: the tensor-core prompt attention vs the FP32 kernel and FP64 (GPU, synthetic, no model); with
  # the tests, or alone with -DSAGUARO_PARITY_PROMPT_ATTN=ON.  CUDA only: HIP compiles the tensor-core kernel out.
  if((SAGUARO_BUILD_TESTS OR SAGUARO_PARITY_PROMPT_ATTN) AND SAGUARO_ENABLE_CUDA)
    add_executable(qsa_prompt_attn_parity src/kernels/qsa_prompt_attn_parity.cpp)
    target_include_directories(qsa_prompt_attn_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_prompt_attn_parity PRIVATE strata_kernels CUDA::cudart)
  endif()
  # upstream #3943: SAGUARO_PATTN_SM60's score and value kernels against the decode kernels' output, bitwise, on random
  # int8 K/V (GPU, synthetic, no model).  Only in a build whose arch list asks for sm_60/61/70; it skips (77) without
  # the kernels.
  if(SAGUARO_BUILD_TESTS AND SAGUARO_ENABLE_CUDA AND _strata_pre75)
    add_executable(qsa_pattn_parity src/kernels/qsa_pattn_parity.cpp)
    target_include_directories(qsa_pattn_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_pattn_parity PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_pattn_parity COMMAND qsa_pattn_parity)
    set_tests_properties(qsa_pattn_parity PROPERTIES SKIP_RETURN_CODE 77)
    # the same at Qwen4-35B-A3B's shape: the exact kernels' bytes, which are the default (sm61_pattn_scores "exact");
    # then the integer-query score kernel (8 and 16 bits) against its CPU reference
    add_test(NAME qsa_pattn_parity_qwen4 COMMAND qsa_pattn_parity --qwen4)
    add_test(NAME qsa_pattn_parity_int8 COMMAND qsa_pattn_parity --bits 8)
    add_test(NAME qsa_pattn_parity_int16 COMMAND qsa_pattn_parity --bits 16)
    set_tests_properties(qsa_pattn_parity_qwen4 qsa_pattn_parity_int8 qsa_pattn_parity_int16
                         PROPERTIES SKIP_RETURN_CODE 77)
    if(UNIX)   # is sm61_pattn_scores accurate enough?  (a P40; without captures of a real read it looks for bugs only)
      add_executable(pattn_int_test tests/cuda/pattn_int/accuracy_test.cpp)
      target_include_directories(pattn_int_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
      target_link_libraries(pattn_int_test PRIVATE strata_kernels CUDA::cudart)
      foreach(_b 8 16)
        add_test(NAME pattn_int_test_${_b} COMMAND pattn_int_test --bits ${_b})
        set_tests_properties(pattn_int_test_${_b} PROPERTIES SKIP_RETURN_CODE 77)
      endforeach()
    endif()
  endif()
  # #512: the top-k's active-block bound (Turing's dispatch, forced on any card by SAGUARO_TOPK_ACTIVE_ANY) against
  # the capacity rule, selected ids bitwise
  if(SAGUARO_BUILD_TESTS AND SAGUARO_ENABLE_CUDA)
    add_executable(qsa_topk_active_parity src/kernels/qsa_topk_active_parity.cpp)
    target_include_directories(qsa_topk_active_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_topk_active_parity PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_topk_active_parity COMMAND qsa_topk_active_parity)
    set_tests_properties(qsa_topk_active_parity PROPERTIES SKIP_RETURN_CODE 77)
    # SAGUARO_QSA_SLOTS: a batch window's scores, top-k and attention as one launch over rows of different slots
    # against one call per row, bitwise (synthetic, no model)
    add_executable(qsa_slots_parity src/kernels/qsa_slots_parity.cpp)
    target_include_directories(qsa_slots_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_slots_parity PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_slots_parity COMMAND qsa_slots_parity)
    add_test(NAME qsa_slots_parity_lanecell COMMAND qsa_slots_parity)
    set_tests_properties(qsa_slots_parity qsa_slots_parity_lanecell PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(qsa_slots_parity_lanecell PROPERTIES ENVIRONMENT "SAGUARO_ATTN_LANECELL=1")
    # fork: the Daily's decode attention (SAGUARO_ATTN_DAILY=1: PR #540's chunk kernel on every card and the bounded
    # merge) against upstream's kernels, bitwise; the production entries checked with the variable off and on
    add_executable(qsa_merge_daily_parity src/kernels/qsa_merge_daily_parity.cpp)
    target_include_directories(qsa_merge_daily_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_merge_daily_parity PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_merge_daily_parity_default COMMAND qsa_merge_daily_parity)
    add_test(NAME qsa_merge_daily_parity_daily COMMAND qsa_merge_daily_parity)
    set_tests_properties(qsa_merge_daily_parity_default PROPERTIES ENVIRONMENT "SAGUARO_ATTN_DAILY=0"
                         SKIP_RETURN_CODE 77)
    set_tests_properties(qsa_merge_daily_parity_daily PROPERTIES ENVIRONMENT "SAGUARO_ATTN_DAILY=1"
                         SKIP_RETURN_CODE 77)
    # the prompt path's block scores on the thread-per-head kernel (Turing) against the warp kernel, bitwise
    add_executable(qsa_scores_parity src/kernels/qsa_scores_parity.cpp)
    target_include_directories(qsa_scores_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_scores_parity PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_scores_parity COMMAND qsa_scores_parity)
    set_tests_properties(qsa_scores_parity PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "SAGUARO_SCORES_THREAD=1")
  endif()
  # QSAROWS (docs/QSAROWS.md): what the T rows of a verification window cost in a QSA layer's decode kernels at a long
  # context (block scores, top-k, attention over each row's selection, indexer append), row by row; GPU, synthetic, no
  # model.  Not in the default build: `cmake --build <dir> --target qsa_rows_bench`.
  if(SAGUARO_ENABLE_CUDA)
    add_executable(qsa_rows_bench EXCLUDE_FROM_ALL src/kernels/qsa_rows_bench.cpp)
    target_include_directories(qsa_rows_bench PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_rows_bench PRIVATE strata_kernels CUDA::cudart)
  endif()
  # the QSA selection (block scores on the warp kernel and the tensor-core one, top-k): a GPU bench with a
  # scorer-vs-scorer comparison and an FP64 accuracy gate (synthetic, no model); the ctest runs a 32K context under a
  # 262144-cell capacity (the top-k dispatch follows the capacity) and exits non-zero on a failed gate
  if((SAGUARO_BUILD_TESTS OR SAGUARO_PARITY_PROMPT_ATTN) AND SAGUARO_ENABLE_HIP)
    add_executable(qsa_select_bench src/kernels/qsa_select_bench.cpp)
    set_source_files_properties(src/kernels/qsa_select_bench.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(qsa_select_bench PRIVATE strata_kernels strata_hip_runtime)
    add_test(NAME qsa_select_bench COMMAND qsa_select_bench 32768 256 3 262144)
    # the FP32 tiled scorer (SAGUARO_SELECT_SIMT=1) on HIP: FP64 gate and selections against the warp kernel at 131K
    add_test(NAME qsa_select_bench_fp32_tiled COMMAND qsa_select_bench 131072 256 3 262144)
    set_tests_properties(qsa_select_bench_fp32_tiled PROPERTIES ENVIRONMENT "SAGUARO_SELECT_SIMT=1")
  endif()
  # the same on CUDA: the tensor-core scorer (sm_80+) or the FP32 tiled one (below sm_80, and forced on any card by
  # SAGUARO_QSA_WARP=1 in the second test) against the warp kernel and FP64, at 32K and 131K
  if(SAGUARO_BUILD_TESTS AND SAGUARO_ENABLE_CUDA)
    add_executable(qsa_select_bench src/kernels/qsa_select_bench.cpp)
    target_include_directories(qsa_select_bench PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_select_bench PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_select_bench COMMAND qsa_select_bench 32768 256 3 262144)
    add_test(NAME qsa_select_bench_fp32_tiled COMMAND qsa_select_bench 131072 256 3 262144)
    set_tests_properties(qsa_select_bench_fp32_tiled PROPERTIES ENVIRONMENT "SAGUARO_QSA_WARP=1;SAGUARO_SELECT_SIMT=1")
    # Turing's FP16 hi/lo tensor-core scorer (SAGUARO_SELECT_SM75=1; sm_80+ cards run their 3xTF32 one): FP64 gate,
    # flips per 1000 queries at 32K-256K
    add_test(NAME qsa_select_bench_sm75 COMMAND qsa_select_bench --parity)
    set_tests_properties(qsa_select_bench_sm75 PROPERTIES ENVIRONMENT "SAGUARO_SELECT_SM75=1;SAGUARO_SCORES_THREAD=1"
                         TIMEOUT 600)
  endif()
  if(SAGUARO_BUILD_TESTS AND SAGUARO_ENABLE_CUDA)   # the prompt attention on a recorded selection (SAGUARO_QSA_DUMP)
    add_executable(pa_bench tests/cuda/pa_bench.cpp)
    target_include_directories(pa_bench PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(pa_bench PRIVATE strata_kernels CUDA::cudart)
  endif()
  # plan v0.3 P6: llama.cpp's block layouts and codebook grids for the i-quant formats (MIT, third_party/ggml)
  target_include_directories(strata_kernels PRIVATE third_party/ggml)
  # Match the pinned llama.cpp CUDA arithmetic contract for this adapter only.
  if(SAGUARO_ENABLE_CUDA)
    set_source_files_properties(src/kernels/cuda/native_mmvq.cu src/kernels/cuda/native_bf16.cu
      src/kernels/cuda/native_gr_norm.cu
      src/kernels/cuda/native_moe.cu
      src/kernels/cuda/native_gdn.cu
      src/kernels/cuda/native_gr_postops.cu
      src/kernels/cuda/native_router.cu
      src/kernels/cuda/native_gdn_preprocess.cu
      src/kernels/cuda/native_qsa.cu
      src/kernels/cuda/native_rope.cu
      src/kernels/cuda/native_ple_postops.cu
      src/kernels/cuda/native_flash_attn.cu
      src/kernels/cuda/native_qsa_indexer.cu
      src/kernels/cuda/native_qsa_score.cu
      PROPERTIES COMPILE_OPTIONS "$<IF:$<BOOL:${SAGUARO_HIP_GFX906}>,,--use_fast_math>")
  elseif(SAGUARO_ENABLE_HIP)
    # Keep Q8_K's multiply and magic-bias rounding as separate FP32 operations on HIP; contraction to an
    # FMA changes tie results. The embedding gather also relies on separately rounded operations.
    set_source_files_properties(src/kernels/cuda/elementwise.cu src/kernels/cuda/quantize_act.cu
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  endif()
  # BLD-4 (ARCH 13.1): the per-model copies of these seven - the *_qwen4.cu wrappers, now deleted - are compiled
  # by saguaro_kernel_variants() instead: the same source under SAGUARO_KGEO_QWEN4=1 (core/kernel_geo.hpp), each
  # variant's object beside the target's own, the depfile complete by construction.  Called after the flags above
  # (and the includes and links): the call reads the target's flags once, at the call.  The --use_fast_math pair
  # above is a source-file property, so native_ple_postops' variant picks it up on its own, as the wrapper had it.
  saguaro_kernel_variants(TARGET strata_kernels
      SOURCES src/kernels/cuda/s2_expert_grouped.cu
              src/kernels/cuda/native_ple_postops.cu
              src/kernels/cuda/fused_gr.cu
              src/kernels/cuda/qsa_decode_attn.cu
              src/kernels/cuda/qsa_prompt_attn.cu
              src/kernels/cuda/qsa_pattn.cu
              src/kernels/cuda/iq_kernels.cu
      VARIANT qwen4 DEFINES SAGUARO_KGEO_QWEN4=1)

  set(SAGUARO_ORACLE_SOURCE_DIR "" CACHE PATH "Pinned llama.cpp source for independent CUDA parity tests")
  set(SAGUARO_ORACLE_BUILD_DIR "" CACHE PATH "Matching existing shared llama.cpp build")
  # (the CUDA ggml oracle's native_*_parity targets lived on the vendored bench/micro sources that the
  #  prune removed: the two cache paths above stay unset and enabling them builds nothing)

  # ---- strata_engine (P2.S5) -----------------------------------------------------
  # The COMPOSED layer lives here and not in `strata_core`, because it calls kernels and `strata_kernels`
  # already links `strata_core` - putting `gdn_layer` in core would make the two mutually dependent.  A third
  # library is the honest shape of the dependency graph: core knows about devices and weights, kernels know
  # about arithmetic, and this one knows the ORDER the arithmetic happens in.
  # MU-8: the sources come from the one list (cmake/qfn_host_sources.cmake) - the shared engine hosts plus this
  # backend's seat (SAGUARO_QFN_SRC_ENGINE_CUDA: the .cu companions, the CUDA step, the CUDA-only units).  The
  # Metal backend assembles its own host archive from the same list with its seat (step_metal.cpp).
  add_library(strata_engine STATIC ${SAGUARO_QFN_SRC_ENGINE} ${SAGUARO_QFN_SRC_ENGINE_CUDA})
  target_include_directories(strata_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(strata_engine PUBLIC strata_core strata_kernels strata_kernels_cpu ${_strata_gpu_runtime_target})
  if(SAGUARO_BUILD_TESTS AND SAGUARO_ENABLE_CUDA AND NOT SAGUARO_HIP_GFX906)
    add_executable(host_graph_launch_test tests/core/host_graph_launch_test.cu)
    target_include_directories(host_graph_launch_test PRIVATE include)
    target_link_libraries(host_graph_launch_test PRIVATE CUDA::cudart Threads::Threads)
    add_test(NAME host_graph_launch_test COMMAND host_graph_launch_test)
    set_tests_properties(host_graph_launch_test PROPERTIES TIMEOUT 30)
  endif()
  if(SAGUARO_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/exchange_storage_test.cpp")
    add_executable(exchange_storage_test tests/core/exchange_storage_test.cpp)
    target_include_directories(exchange_storage_test PRIVATE include)
    target_link_libraries(exchange_storage_test PRIVATE Threads::Threads)
    add_test(NAME exchange_storage_test COMMAND exchange_storage_test)
    set_tests_properties(exchange_storage_test PROPERTIES TIMEOUT 60)
  endif()

  # available_host_bytes(): MemAvailable, cgroup limits and the operator's --memory-limit-mib cap on fixture directories
  # - no GPU, no CUDA
  if(SAGUARO_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/memory_guard_test.cpp")
    add_executable(memory_guard_test tests/core/memory_guard_test.cpp src/core/conversation_memory.cpp)
    target_include_directories(memory_guard_test PRIVATE include)
    add_test(NAME memory_guard_test COMMAND memory_guard_test)
    set_tests_properties(memory_guard_test PROPERTIES TIMEOUT 60)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/file_expert_source_test.cpp")
    enable_testing()
    if(NOT TARGET file_expert_source_test)   # (the top project defines this name too - one target per name in one CMake)
      add_executable(file_expert_source_test tests/core/file_expert_source_test.cpp)
      target_link_libraries(file_expert_source_test PRIVATE strata_engine)
      add_test(NAME file_expert_source_test COMMAND file_expert_source_test)
      set_tests_properties(file_expert_source_test PROPERTIES TIMEOUT 60)
    endif()
    add_executable(vmm_test tests/core/vmm_test.cpp)
    target_link_libraries(vmm_test PRIVATE strata_engine)
    add_test(NAME vmm_test COMMAND vmm_test)
    set_tests_properties(vmm_test PROPERTIES TIMEOUT 60)
    # P125z: which device error codes poison the context (the sticky family the serve loop exits on) and which
    # are ordinary refusals it serves through - pure value checks: no GPU, no device call.
    # P125z2: the elastic host-copy gate, its ring, and the bound the writers check (no GPU, no device call)
    add_executable(host_ring_test tests/core/host_ring_test.cpp)
    target_include_directories(host_ring_test PRIVATE include)
    # P125z2 review #11 nit 11: host_ring.hpp uses <thread> and std::hash<std::thread::id> (the tid stamp), so
    # the ring test links the thread library like host_gate_test does - a stricter toolchain (static glibc
    # before 2.34, where pthread symbols still left libc) would otherwise fail to link what compiles here.
    target_link_libraries(host_ring_test PRIVATE Threads::Threads)
    add_test(NAME host_ring_test COMMAND host_ring_test)
    set_tests_properties(host_ring_test PROPERTIES TIMEOUT 30)
    add_executable(host_gate_test tests/core/host_gate_test.cpp)
    target_include_directories(host_gate_test PRIVATE include)
    target_link_libraries(host_gate_test PRIVATE strata_engine strata_kernels strata_core Threads::Threads)
    add_test(NAME host_gate_test COMMAND host_gate_test)
    set_tests_properties(host_gate_test PROPERTIES TIMEOUT 120)
    # (--wrap puts its stand-in runtime in CUDA's place: GNU-style linkers, CUDA builds)
    if(UNIX AND NOT APPLE AND NOT SAGUARO_ENABLE_HIP AND NOT SAGUARO_HIP_GFX906)
        add_executable(host_resize_capture_test tests/core/host_resize_capture_test.cpp)
        target_link_libraries(host_resize_capture_test PRIVATE strata_engine strata_kernels strata_core Threads::Threads)
        foreach(call GetDeviceCount GetDevice SetDevice DeviceGetAttribute GetLastError HostRegister HostUnregister HostGetDevicePointer DeviceSynchronize StreamBeginCapture StreamEndCapture)
            target_link_options(host_resize_capture_test PRIVATE LINKER:--wrap=cuda${call})
        endforeach()
        foreach(mode prefix pieces)
            add_test(NAME host_resize_capture_test_${mode} COMMAND host_resize_capture_test ${mode})
            set_tests_properties(host_resize_capture_test_${mode} PROPERTIES TIMEOUT 60)
        endforeach()
    endif()
    add_executable(window_guard_test tests/core/window_guard_test.cpp)
    target_include_directories(window_guard_test PRIVATE include)
    target_link_libraries(window_guard_test PRIVATE strata_engine strata_kernels strata_core Threads::Threads)
    add_test(NAME window_guard_test COMMAND window_guard_test)
    set_tests_properties(window_guard_test PROPERTIES TIMEOUT 120)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_FOUND)
      add_test(NAME guarded_waits_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/core/guarded_waits_test.py)
      add_test(NAME capture_waits_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/core/capture_waits_test.py)
    endif()
    add_executable(device_error_test tests/core/device_error_test.cpp)
    target_link_libraries(device_error_test PRIVATE strata_engine)
    add_test(NAME device_error_test COMMAND device_error_test)
    set_tests_properties(device_error_test PROPERTIES TIMEOUT 30)
    # The resident RAM mode with a layer split: the copy keeps each stage's lend region, and the experts the
    # prompt path borrows are served from RAM (the file source reads none of them).  The device calls are
    # wrapped - conversation_transfer_test's pattern - and `pin = false` keeps the copy pageable, so this
    # runs on a CPU-only PC.
    if(NOT SAGUARO_ENABLE_HIP AND UNIX AND NOT APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      add_executable(split_lend_complement_test tests/core/split_lend_complement_test.cpp)
      target_link_libraries(split_lend_complement_test PRIVATE strata_engine)
      target_link_options(split_lend_complement_test PRIVATE
        -Wl,--wrap=cudaMalloc -Wl,--wrap=cudaFree -Wl,--wrap=cudaMemset -Wl,--wrap=cudaMemcpy
        -Wl,--wrap=cudaMemcpyAsync -Wl,--wrap=cudaStreamSynchronize -Wl,--wrap=cudaDeviceSynchronize
        -Wl,--wrap=cudaGetLastError -Wl,--wrap=cudaGetDevice -Wl,--wrap=cudaSetDevice
        -Wl,--wrap=cudaMemGetInfo -Wl,--wrap=cudaHostAlloc -Wl,--wrap=cudaFreeHost)
      add_test(NAME split_lend_complement_test COMMAND split_lend_complement_test)
      set_tests_properties(split_lend_complement_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
    endif()
  endif()
  # #477: the learned expert profile (--expert-profile-save): its order and make_profile.py's file format (CPU only)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/expert_profile_save_test.cpp")
    enable_testing()
    if(NOT TARGET expert_profile_save_test)   # (the top project defines this name too - one target per name in one CMake)
      add_executable(expert_profile_save_test tests/core/expert_profile_save_test.cpp)
      target_link_libraries(expert_profile_save_test PRIVATE strata_engine)
      add_test(NAME expert_profile_save_test COMMAND expert_profile_save_test)
      set_tests_properties(expert_profile_save_test PROPERTIES TIMEOUT 60)
    endif()
  endif()
  # the profile header's version is enforced: a version other than 1 is refused by its number (CPU only)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/expert_profile_version_test.cpp")
    enable_testing()
    if(NOT TARGET expert_profile_version_test)   # (the top project defines this name too - one target per name in one CMake)
      add_executable(expert_profile_version_test tests/core/expert_profile_version_test.cpp)
      target_link_libraries(expert_profile_version_test PRIVATE strata_engine)
      add_test(NAME expert_profile_version_test COMMAND expert_profile_version_test)
      set_tests_properties(expert_profile_version_test PROPERTIES TIMEOUT 60)
    endif()
  endif()
  # S3 (a): the residency breakdown (SAGUARO_QFN_RESIDENCY) prices every kept-out VRAM region in expert slots -
  # pure arithmetic on a host-only header (the batch_rows.hpp pattern), no GPU, no device call
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/residency_report_test.cpp")
    enable_testing()
    add_executable(residency_report_test tests/core/residency_report_test.cpp)
    target_include_directories(residency_report_test PRIVATE include)
    add_test(NAME residency_report_test COMMAND residency_report_test)
    set_tests_properties(residency_report_test PROPERTIES TIMEOUT 30)
  endif()
  # #9449: the cap on --expert-cache auto's slot count - one slot per (layer, expert) pair, and a loaded
  # profile's pairs when there is one; pure arithmetic on a host-only header, no GPU, no device call
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/expert_cache_cap_test.cpp")
    enable_testing()
    add_executable(expert_cache_cap_test tests/core/expert_cache_cap_test.cpp)
    target_include_directories(expert_cache_cap_test PRIVATE include)
    add_test(NAME expert_cache_cap_test COMMAND expert_cache_cap_test)
    set_tests_properties(expert_cache_cap_test PROPERTIES TIMEOUT 30)
  endif()
  # amd-free-vram-141: the card's real free VRAM on a Linux AMD card - the amdgpu driver's mem_info_vram_used /
  # _total read by the card's PCI address and by no index, and the smaller of that and the HIP runtime's figure;
  # pure file reads and arithmetic on a host-only header, no GPU, no device call (a fake sysfs folder)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/card_vram_test.cpp")
    enable_testing()
    add_executable(card_vram_test tests/core/card_vram_test.cpp)
    target_include_directories(card_vram_test PRIVATE include)
    add_test(NAME card_vram_test COMMAND card_vram_test)
    set_tests_properties(card_vram_test PROPERTIES TIMEOUT 30)
  endif()
  # S3 (b): the CPU / PCIe split model (SAGUARO_PCIE_BALANCE) - the plan it makes from the two measured shapes
  # (a compute-bound lane streams most misses; a busy GPU or a DRAM-bound pool streams few). Same pattern.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/pcie_model_test.cpp")
    enable_testing()
    add_executable(pcie_model_test tests/core/pcie_model_test.cpp)
    target_include_directories(pcie_model_test PRIVATE include)
    add_test(NAME pcie_model_test COMMAND pcie_model_test)
    set_tests_properties(pcie_model_test PROPERTIES TIMEOUT 30)
  endif()
  # S3 (c): the cold-quant residency plan (SAGUARO_QFN_COLD_QUANT) - coldest residents at a smaller quant,
  # the freed bytes buying more residents, KL-bounded. Same pattern; the kernels are card work.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/cold_quant_plan_test.cpp")
    enable_testing()
    add_executable(cold_quant_plan_test tests/core/cold_quant_plan_test.cpp)
    target_include_directories(cold_quant_plan_test PRIVATE include)
    add_test(NAME cold_quant_plan_test COMMAND cold_quant_plan_test)
    set_tests_properties(cold_quant_plan_test PROPERTIES TIMEOUT 30)
  endif()
  # S3 (d): counting the multi-token CPU-lane jobs (the 2+-row steps' blob reads saved) - the counter the
  # pool dispatch rides. Same pattern.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/multi_rows_test.cpp")
    enable_testing()
    add_executable(multi_rows_test tests/core/multi_rows_test.cpp)
    target_include_directories(multi_rows_test PRIVATE include)
    add_test(NAME multi_rows_test COMMAND multi_rows_test)
    set_tests_properties(multi_rows_test PROPERTIES TIMEOUT 30)
  endif()
  if(SAGUARO_BUILD_TESTS AND SAGUARO_NATIVE_EXPERTS)
    # native_experts.txt v2-v4 (the real packs' copies and the per-role shard column) and the arena filled from
    # synthetic GGUF shards at the real expert dimensions
    add_executable(expert_layout_test tests/core/expert_layout_test.cpp)
    target_link_libraries(expert_layout_test PRIVATE strata_engine)
    add_test(NAME expert_layout_test COMMAND expert_layout_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/native_experts)
    set_tests_properties(expert_layout_test PROPERTIES TIMEOUT 60)
    # #326: a native pack's BF16 (--compat-bf16) PLE key stays in the arena; a quantized key row loads as before
    add_executable(native_dense_ple_key_test tests/core/native_dense_ple_key_test.cpp)
    target_link_libraries(native_dense_ple_key_test PRIVATE strata_engine)
    add_test(NAME native_dense_ple_key_test COMMAND native_dense_ple_key_test)
    set_tests_properties(native_dense_ple_key_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    # #369: per-layer admission on a sized (native pack) cache starts each layer in its own range
    add_executable(expert_cache_per_layer_test tests/core/expert_cache_per_layer_test.cpp)
    target_link_libraries(expert_cache_per_layer_test PRIVATE strata_engine)
    add_test(NAME expert_cache_per_layer_test COMMAND expert_cache_per_layer_test)
    set_tests_properties(expert_cache_per_layer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    add_executable(expert_cache_segmented_test tests/core/expert_cache_segmented_test.cpp)
    target_link_libraries(expert_cache_segmented_test PRIVATE strata_engine)
    add_test(NAME expert_cache_segmented_test COMMAND expert_cache_segmented_test)
    set_tests_properties(expert_cache_segmented_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    # SAGUARO_MMQ_DIRECT: slot_guard / slot_room / slot_tail on the uniform and the sized cache, and the default
    # (no guard) sized layout unchanged
    add_executable(expert_cache_slot_guard_test tests/core/expert_cache_slot_guard_test.cpp)
    target_link_libraries(expert_cache_slot_guard_test PRIVATE strata_engine)
    add_test(NAME expert_cache_slot_guard_test COMMAND expert_cache_slot_guard_test)
    set_tests_properties(expert_cache_slot_guard_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  endif()
  if(SAGUARO_BUILD_CONVERSATION_TESTS)
    add_executable(conversation_snapshot_test src/core/conversation_snapshot_test.cpp)
    target_link_libraries(conversation_snapshot_test PRIVATE strata_engine)
    add_test(NAME conversation_snapshot_test COMMAND conversation_snapshot_test)
    set_tests_properties(conversation_snapshot_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
    add_executable(conversation_validation_test src/core/conversation_validation_test.cpp)
    target_link_libraries(conversation_validation_test PRIVATE strata_engine)
    add_test(NAME conversation_validation_test COMMAND conversation_validation_test)
    set_tests_properties(conversation_validation_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
    if(NOT SAGUARO_ENABLE_HIP AND UNIX AND NOT APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      add_executable(conversation_transfer_test src/core/conversation_validation_test.cpp)
      target_compile_definitions(conversation_transfer_test PRIVATE CONVERSATION_TEST_TRANSFERS)
      target_link_options(conversation_transfer_test PRIVATE
        -Wl,--wrap=cudaMemcpy -Wl,--wrap=cudaMemcpyAsync -Wl,--wrap=cudaStreamSynchronize
        -Wl,--wrap=cudaGetDevice -Wl,--wrap=cudaStreamCreateWithFlags
        -Wl,--wrap=cudaDeviceSynchronize -Wl,--wrap=cudaGetLastError)
      target_link_libraries(conversation_transfer_test PRIVATE strata_engine)
      add_test(NAME conversation_transfer_test COMMAND conversation_transfer_test)
      set_tests_properties(conversation_transfer_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
    endif()
  endif()

  # `strata generate` (P2.S6).  The FIRST user-facing program: everything under it is a component, and this is
  # what composes them into a token.  No tokenizer - the prompt arrives as ids - because Gate C1 compares logits
  # against llama.cpp on the SAME ids and a tokenizer on one side of that comparison is a second variable.
  # plan v0.3 P5: batched prompt processing (tensor-core GEMMs through cuBLAS).
  add_library(strata_prefill STATIC src/prefill/gemm.cu src/prefill/kernels.cu ${SAGUARO_QFN_SRC_PREFILL_HOST})
  if(SAGUARO_ENABLE_HIP)
    # #313: the RDNA3 WMMA GEMMs include hip_runtime.h: AMD builds only (a CUDA build never sees this file)
    target_sources(strata_prefill PRIVATE src/prefill/wmma_gemm.cu)
  endif()
  target_include_directories(strata_prefill PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
  target_link_libraries(strata_prefill PUBLIC strata_engine ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  if(SAGUARO_ENABLE_CUDA)
    # v100/gdn-chunk: the chunked Volta GDN prompt recurrence.  The dispatch (src/prefill/kernels.cu) is
    # Volta-only (cc 7.0) and only in a pre-sm_75 build (SAGUARO_PRE75_BUILD); the path itself stays opt-in (SAGUARO_GDN_CHUNK).
    target_sources(strata_prefill PRIVATE src/prefill/gdn_chunk.cu)
  endif()
  if(SAGUARO_ENABLE_HIP AND SAGUARO_HIPBLASLT_AVAILABLE)
    target_compile_definitions(strata_prefill PRIVATE SAGUARO_HIPBLASLT_AVAILABLE=1)
    target_link_libraries(strata_prefill PRIVATE roc::hipblaslt)
  endif()
  if(SAGUARO_ENABLE_HIP AND SAGUARO_ROCBLAS_AVAILABLE)
    # the prompt path's rocBLAS solution table (SAGUARO_ROCBLAS_TUNING)
    target_compile_definitions(strata_prefill PRIVATE SAGUARO_ROCBLAS_AVAILABLE=1)
    target_link_libraries(strata_prefill PRIVATE roc::rocblas)
  endif()

  # BLD-4 (ARCH 13.1): the qwen4 variant of kernels.cu / gdn_chunk.cu - the kernels_qwen4.cu /
  # gdn_chunk_qwen4.cu wrappers (deleted) were target sources here, unconditional but for gdn_chunk's CUDA
  # gate.  With SAGUARO_NATIVE_EXPERTS off - a configuration this file supports (the guards in the MMQ section
  # below only refuse the MMQ switches without it) - that section never runs, so the call there (after
  # strata_prefill's SAGUARO_PREFILL_MMQ / SAGUARO_PREFILL_FUSED definitions) never happens; here the target's
  # flags are final - those two definitions are the only flags strata_prefill ever gains after this point - so
  # the variant reads them exactly.  The generic compiles of kernels.cu / gdn_chunk.cu reference geo_qwen4::
  # entry points (core/kernel_geo.hpp's dispatch), which only the variant answers, whatever the
  # native-experts setting: the undefined-symbol class 27e2a3f0a2 patched.
  if(NOT SAGUARO_NATIVE_EXPERTS)
    set(_strata_prefill_noexp_variant_sources src/prefill/kernels.cu)
    if(SAGUARO_ENABLE_CUDA)
      list(APPEND _strata_prefill_noexp_variant_sources src/prefill/gdn_chunk.cu)
    endif()
    saguaro_kernel_variants(TARGET strata_prefill
        SOURCES ${_strata_prefill_noexp_variant_sources}
        VARIANT qwen4 DEFINES SAGUARO_KGEO_QWEN4=1)
  endif()
  # P4 item 1's twelfth unit (PLAN-p4-unit-12; the map's R35 - mem/'s now-eligible core): the chunk plan moved out
  # of generate.cpp's main() (slots_from_bytes ... host_plan_chunk, with the explicit ChunkPlanState the moved
  # lambdas' captures became).  NOT a CPU-only unit - the moved bodies call Prefill, whose header reaches
  # <cuda_runtime.h> (prefill.hpp -> session.hpp - the coupling REPORT-p4-unit-1.md section 2 names) - so it joins
  # the GPU gate beside strata_prefill, and the Metal build compiles the file under metal_compat
  # (cmake/qfn_host_sources.cmake's list).
  add_library(strata_mem STATIC ${SAGUARO_QFN_SRC_MEM})
  target_include_directories(strata_mem PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
  target_link_libraries(strata_mem PUBLIC strata_prefill)
  # P4 item 1's fifteenth unit (PLAN-p4-unit-15; the map's R67 - serve/'s line parse): the admission parse moved
  # out of generate.cpp's main() (cy_yield_line ... lent_reaches + the AdmReq/ShareScope structs, with the
  # explicit AdmissionParseState the moved lambdas' captures became).  NOT a CPU-only unit - read_share_set calls
  # Prefill::set_cpu_pool, whose header reaches <cuda_runtime.h> (prefill.hpp -> session.hpp - the coupling
  # REPORT-p4-unit-1.md section 2 names, the strata_mem note above) - so it joins the GPU gate beside strata_mem,
  # and the Metal build compiles the file under metal_compat (cmake/qfn_host_sources.cmake's list).  The unit's
  # twelve functions are header-inline templates (the state carries generate.cpp's main()-local BSlot/PfPart by
  # template parameter - REPORT-p4-unit-15.md section 2), so the .cpp is the library's seat: it includes the
  # header and the strata target instantiates the templates.
  # P4 item 1's sixteenth unit (PLAN-p4-unit-16; the map's R72 - serve/'s read-beat): the fast lane (fl_take +
  # its nested pre), the three SAGUARO_BATCH_READS_DECODE_* figures and the decode-turn gate moved out of
  # generate.cpp's main() (saguaro_qfn/serve/read_beat.hpp, with the explicit ReadBeatState the moved lambdas'
  # captures became) - the map's C7: the second file on unit 15's seat, keep-both.  Same gate and same reason
  # (the header reaches <cuda_runtime.h> through admission_parse.hpp's prefill.hpp -> session.hpp chain, and
  # through ../conv/checkpoint.hpp); fl_take is a header-inline template too (the state carries generate.cpp's
  # main()-local BSlot/PfPart/TurnHold by template parameter), so read_beat.cpp is the library's second seat:
  # it holds the unit's env reads (the map's C5 - the .cpp under src/, never the include/ header) + the gate's
  # definition, and the strata target instantiates the templates.
  add_library(strata_serve STATIC ${SAGUARO_QFN_SRC_SERVE})
  target_include_directories(strata_serve PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
  target_link_libraries(strata_serve PUBLIC strata_prefill)

  # P4 item 1's fourteenth unit (PLAN-p4-unit-14; the map's R41 - conv/'s second slice, M7's): the session identity +
  # the ckpt-usage counters + the park/spill preflight moved out of generate.cpp's main() (session_identity / ckpt_use /
  # park_ss / park_draft / disk_checks_of, with the explicit SessionIdentityState the moved lambdas' captures became;
  # include/saguaro_qfn/conv/session_identity.hpp).  NOT a CPU-only unit - disk_checks_of's state_of reads SessionState's
  # qsa_alloc through conversation_snapshot.hpp, which reaches <cuda_runtime.h> via session.hpp (the unit-12 coupling) -
  # so it joins the GPU gate beside strata_mem, and the Metal build compiles the file under metal_compat
  # (cmake/qfn_host_sources.cmake's list).  The moved body keeps generate.cpp's `#if defined(SAGUARO_USE_HIP)` backend-name
  # line verbatim, so the library must see the same SAGUARO_USE_HIP the strata target does: link the same GPU runtime
  # target strata links - when a GPU build (the strata_platform pattern).
  add_library(strata_conv STATIC ${SAGUARO_QFN_SRC_CONV})
  target_include_directories(strata_conv PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
  if(DEFINED _strata_gpu_runtime_target)
    target_link_libraries(strata_conv PRIVATE ${_strata_gpu_runtime_target})
  endif()

  # P4 item 1's seventeenth unit (PLAN-p4-unit-17; the map's M12 leaf, R16): the stage serve threads moved out of
  # generate.cpp's anonymous namespace (include/saguaro_qfn/exec/stage_serve.hpp).  NOT a CPU-only unit - the moved
  # types' serve loop calls strata::core::Verifier, whose header reaches <cuda_runtime.h> (verify.hpp - the
  # strata_mem coupling above) - and the types are templates over generate.cpp's file-local Drive (the map's
  # R14/R15 stay - qwen4-ep-build's territory), so every definition rides the header and the TU is the unit's
  # compilation seat; it joins the GPU gate beside strata_mem, and the Metal build seats the file under
  # metal_compat (cmake/qfn_host_sources.cmake's list, the unit-8/9/12 seat).
  add_library(strata_exec STATIC ${SAGUARO_QFN_SRC_EXEC})
  target_include_directories(strata_exec PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
  if(DEFINED _strata_gpu_runtime_target)
    target_link_libraries(strata_exec PRIVATE ${_strata_gpu_runtime_target})
  endif()

  # DFlash2 drafter tools (not built by default: cmake --build <dir> --target dflash2_parity dflash2_gemm_bench dflash2_attn_bench): the drafter against
  # the torch port on a synthetic case (needs the pack and a case file, tools/dflash2/mk_parity_case.py), and the timing of its Q8 GEMM and attention
  add_executable(dflash2_parity EXCLUDE_FROM_ALL src/core/dflash2_parity.cpp)
  target_include_directories(dflash2_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(dflash2_parity PRIVATE strata_engine strata_kernels ${_strata_gpu_runtime_target})
  add_executable(dflash2_gemm_bench EXCLUDE_FROM_ALL src/core/dflash2_gemm_bench.cpp)
  target_include_directories(dflash2_gemm_bench PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(dflash2_gemm_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_executable(dflash2_launch_bench EXCLUDE_FROM_ALL src/core/dflash2_launch_bench.cu)
  target_include_directories(dflash2_launch_bench PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(dflash2_launch_bench PRIVATE ${_strata_gpu_runtime_target})
  add_executable(dflash2_bw_bench EXCLUDE_FROM_ALL src/core/dflash2_bw_bench.cu)
  target_include_directories(dflash2_bw_bench PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(dflash2_bw_bench PRIVATE ${_strata_gpu_runtime_target})
  add_executable(dflash2_small_bench EXCLUDE_FROM_ALL src/core/dflash2_small_bench.cpp)
  target_include_directories(dflash2_small_bench PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(dflash2_small_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_executable(dflash2_attn_bench EXCLUDE_FROM_ALL src/core/dflash2_attn_bench.cpp)
  target_include_directories(dflash2_attn_bench PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(dflash2_attn_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})

  # MU-8: the program's sources come from the one list (cmake/qfn_host_sources.cmake, SAGUARO_QFN_SRC_PROGRAM);
  # the Metal backend's strata target adds its own seat there (SAGUARO_QFN_SRC_PROGRAM_METAL).
  add_executable(strata ${SAGUARO_QFN_SRC_PROGRAM})
  set_target_properties(strata PROPERTIES OUTPUT_NAME saguaro-qfn)   # the program's name (the target keeps its old one)
  strata_utf8_manifest(strata)
  target_include_directories(strata PRIVATE ${_strata_gpu_include_directories})
  # P3 (p3-engine-settings): --settings-file's reader (saguaro_qfn/core/settings_file.hpp) takes the top tree's
  # JSON reader (src/strata_fmt/sf_json.h) the way the engine takes Saguaro's shared hip_compat layer from
  # ../../include: the include path crosses the trees ("strata_fmt/sf_json.h"; the tree keeps engines/qfn
  # inside the repo)
  target_include_directories(strata PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../src")
  # p3-evict-experts: evict_experts.hpp -> saguaro/mem/evictable.hpp reads the give-way rank from the compiled
  # table (include/saguaro/config/tuning_table_generated.hpp; D-002 - read it, never retype it), and that table
  # lives in the top tree's include/, so the engine's give-way crosses the trees for it (the same ../../include
  # the settings reader's JSON and the HIP compat layer already reach through above).
  # p3-evict-conversations: the conversations' evictables (src/program/evict_conversations.hpp) read the
  # compiled give-way table's ids and recent_s from the top tree's include/ (the same crossing the table's
  # three runtime libraries make; Q19 pins every file that names the table directly)
  target_include_directories(strata PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
  # p3-grow-path: the glue (src/program/grow_path.hpp) reads the claim book from runtime/conv/include
  # (saguaro/conv/claims.hpp; the same crossing the table's runtime libraries make above) - runtime/mem/include
  # is directory-scoped at the top of this file (line 41)
  target_include_directories(strata PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/conv/include")
  target_link_libraries(strata PRIVATE strata_obs strata_config strata_conv strata_platform strata_engine strata_prefill strata_spec strata_turbo strata_sched strata_model strata_mem strata_exec strata_serve ${_strata_gpu_runtime_target})
  if(TARGET pattn_int_test)   # the engine that writes pattn_int_test's captures (not built by default)
    add_executable(strata_pattn_capture EXCLUDE_FROM_ALL $<TARGET_PROPERTY:strata,SOURCES> tests/cuda/pattn_int/capture.cpp)
    target_include_directories(strata_pattn_capture PRIVATE $<TARGET_PROPERTY:strata,INCLUDE_DIRECTORIES>)
    target_link_libraries(strata_pattn_capture PRIVATE $<TARGET_PROPERTY:strata,LINK_LIBRARIES>)
    target_link_options(strata_pattn_capture PRIVATE
      "-Wl,--wrap=_ZN6strata7kernels15qsa_pattn_batchEPKfRKNS0_12QsaAttnPoolsEPKiS7_lRKNS0_9QsaShapesEPfmSB_lPv")
  endif()
  # the engine for the model host (SAGUARO_QFN_HOST): the program's sources without main(), as a library
  if(SAGUARO_QFN_HOST)
    set(_qfn_host_sources ${SAGUARO_QFN_SRC_PROGRAM})
    list(REMOVE_ITEM _qfn_host_sources src/program/generate.cpp)
    add_library(saguaro_qfn_host STATIC EXCLUDE_FROM_ALL ../../models/qfn/qfn_host_engine.cpp ../../models/qfn/qfn_draft.cpp
      ../../models/qfn/qfn_shared_experts.cpp ../../models/qfn/qfn_expert_host.cpp ${_qfn_host_sources})
    # (built into the host: QfnEngine::load_args' parse gives 2 to its caller instead of ending the process)
    target_compile_definitions(saguaro_qfn_host PRIVATE SAGUARO_QFN_HOST_ENGINE=1)
    get_target_property(_qfn_program_dirs strata INCLUDE_DIRECTORIES)
    target_include_directories(saguaro_qfn_host PRIVATE ${_qfn_program_dirs})
    get_target_property(_qfn_program_libs strata LINK_LIBRARIES)
    target_link_libraries(saguaro_qfn_host PUBLIC ${_qfn_program_libs} ${_strata_gpu_runtime_target} saguaro_experts_tier)
  endif()
  if(WIN32 AND SAGUARO_ENABLE_HIP)
    # 0.2.1.2: the ROCm math libraries live in <package>\rocm\bin, which is on PATH only when the launcher starts the engine; load them on first
    # use (main() adds that folder to the DLL search first) so `strata.exe --version` works from the package folder.  amdhip64_7.dll and the
    # C++ runtime sit beside the exe (tools/hip/package_windows.py) and stay normal imports.
    target_link_libraries(strata PRIVATE delayimp)
    target_link_options(strata PRIVATE "LINKER:/DELAYLOAD:hipblas.dll" "LINKER:/DELAYLOAD:libhipblaslt.dll" "LINKER:/DELAYLOAD:rocblas.dll")
  endif()
  if(SAGUARO_BUILD_TESTS OR SAGUARO_BUILD_CONVERSATION_TESTS)
    # SAGUARO_PARALLEL_LOAD's GGUF reader against the reference one (CPU only: synthetic shards, no device call)
    add_executable(parallel_load_test src/core/parallel_load_test.cpp)
    target_include_directories(parallel_load_test PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(parallel_load_test PRIVATE strata_engine strata_prefill strata_spec ${_strata_gpu_runtime_target})
    # SAGUARO_BATCH_READS: which queued prompts share a chunk and their shares (CPU only)
    add_executable(batch_reads_test tests/prefill/batch_reads_test.cpp)
    target_include_directories(batch_reads_test PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(batch_reads_test PRIVATE strata_engine strata_prefill strata_spec ${_strata_gpu_runtime_target})
    add_test(NAME batch_reads_test COMMAND batch_reads_test)
    set_tests_properties(batch_reads_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=")
  endif()

  if(SAGUARO_ENABLE_HIP)
    enable_testing()
    set(_strata_hip_tests)
    add_executable(hip_prefill_gemm tests/hip/prefill_gemm.cpp)
    target_link_libraries(hip_prefill_gemm PRIVATE strata_prefill strata_hip_runtime)
    add_test(NAME hip_prefill_gemm COMMAND hip_prefill_gemm)
    list(APPEND _strata_hip_tests hip_prefill_gemm)
    add_executable(hip_gemm_f16_io_parity tests/hip/gemm_f16_io_parity.cpp)
    target_link_libraries(hip_gemm_f16_io_parity PRIVATE strata_prefill strata_hip_runtime)
    add_test(NAME hip_gemm_f16_io_parity COMMAND hip_gemm_f16_io_parity)
    list(APPEND _strata_hip_tests hip_gemm_f16_io_parity)
    add_executable(hip_q2_zero tests/hip/q2_zero.cpp)
    target_link_libraries(hip_q2_zero PRIVATE strata_kernels strata_hip_runtime)
    add_test(NAME hip_q2_zero COMMAND hip_q2_zero)
    list(APPEND _strata_hip_tests hip_q2_zero)
    if(NOT TARGET hip_expert_cache_staging)   # (the top project defines this name too - one target per name in one CMake)
      add_executable(hip_expert_cache_staging tests/hip/expert_cache_staging.cpp)
      target_link_libraries(hip_expert_cache_staging PRIVATE strata_engine)
      add_test(NAME hip_expert_cache_staging COMMAND hip_expert_cache_staging)
      list(APPEND _strata_hip_tests hip_expert_cache_staging)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/intrinsics.cpp")
      if(NOT TARGET hip_intrinsics)   # (the top project defines this name too - one target per name in one CMake)
        add_executable(hip_intrinsics tests/hip/intrinsics.cpp)
        target_link_libraries(hip_intrinsics PRIVATE strata_hip_runtime)
        add_test(NAME hip_intrinsics COMMAND hip_intrinsics)
        list(APPEND _strata_hip_tests hip_intrinsics)
      endif()
      # the register warp sum (lane_xor.hpp, the decode GEMVs' warp_sum on RDNA) against the shuffle, bit for bit
      add_executable(hip_lane_xor tests/hip/lane_xor_test.cpp)
      set_source_files_properties(tests/hip/lane_xor_test.cpp PROPERTIES LANGUAGE HIP)
      target_link_libraries(hip_lane_xor PRIVATE strata_hip_runtime)
      add_test(NAME hip_lane_xor COMMAND hip_lane_xor)
      list(APPEND _strata_hip_tests hip_lane_xor)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/handoff.cpp")
      if(NOT TARGET hip_handoff)   # (the top project defines this name too - one target per name in one CMake)
        add_executable(hip_handoff tests/hip/handoff.cpp)
        target_link_libraries(hip_handoff PRIVATE strata_kernels strata_hip_runtime)
        add_test(NAME hip_handoff COMMAND hip_handoff)
        list(APPEND _strata_hip_tests hip_handoff)
      endif()
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/mapped_alias.cpp")
      # #325: reports what a hipHostGetDevicePointer alias is on this stack (on Windows: the host pointer, and a
      # D2D copy into it does not land - hip_handoff's timeout there). A diagnosis: exits 0 whenever it ran.
      add_executable(hip_mapped_alias tests/hip/mapped_alias.cpp)
      target_link_libraries(hip_mapped_alias PRIVATE strata_kernels strata_hip_runtime)
      add_test(NAME hip_mapped_alias COMMAND hip_mapped_alias)
      set_tests_properties(hip_mapped_alias PROPERTIES SKIP_RETURN_CODE 77)
      list(APPEND _strata_hip_tests hip_mapped_alias)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/native_qsa_score.cpp")
      add_executable(hip_native_qsa_score tests/hip/native_qsa_score.cpp)
      target_link_libraries(hip_native_qsa_score PRIVATE strata_kernels strata_hip_runtime)
      add_test(NAME hip_native_qsa_score COMMAND hip_native_qsa_score)
      list(APPEND _strata_hip_tests hip_native_qsa_score)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/prefill_native_batch.cpp")
      add_executable(hip_prefill_native_batch tests/hip/prefill_native_batch.cpp)
      target_link_libraries(hip_prefill_native_batch PRIVATE strata_kernels strata_hip_runtime)
      add_test(NAME hip_prefill_native_batch COMMAND hip_prefill_native_batch)
      list(APPEND _strata_hip_tests hip_prefill_native_batch)
    endif()
    # Aurora: the prompt GDN recurrence's per-head kernel against the column-split + norm kernels, bitwise
    add_executable(hip_gdn_rec_head tests/hip/gdn_rec_head.cpp)
    target_link_libraries(hip_gdn_rec_head PRIVATE strata_prefill strata_hip_runtime)
    add_test(NAME hip_gdn_rec_head COMMAND hip_gdn_rec_head)
    list(APPEND _strata_hip_tests hip_gdn_rec_head)
    add_executable(hip_gdn_chunked tests/hip/gdn_chunked.cpp)
    target_link_libraries(hip_gdn_chunked PRIVATE strata_prefill strata_hip_runtime)
    add_test(NAME hip_gdn_chunked COMMAND hip_gdn_chunked)
    add_test(NAME hip_gdn_chunked_off COMMAND hip_gdn_chunked --off)
    add_test(NAME hip_gdn_chunked_default COMMAND hip_gdn_chunked --default)
    list(APPEND _strata_hip_tests hip_gdn_chunked hip_gdn_chunked_off hip_gdn_chunked_default)
    # #313: the RDNA3 / RDNA3.5 WMMA dense GEMMs (opt-in SAGUARO_WMMA_GEMM=1) against a reference
    add_executable(hip_prefill_wmma_gemm_parity tests/hip/prefill_wmma_gemm_parity.cpp)
    target_include_directories(hip_prefill_wmma_gemm_parity PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/prefill")
    target_link_libraries(hip_prefill_wmma_gemm_parity PRIVATE strata_prefill strata_hip_runtime)
    add_test(NAME hip_prefill_wmma_gemm_parity COMMAND hip_prefill_wmma_gemm_parity)
    set_tests_properties(hip_prefill_wmma_gemm_parity PROPERTIES SKIP_RETURN_CODE 77)   # no matrix cores: skipped
    list(APPEND _strata_hip_tests hip_prefill_wmma_gemm_parity)
    # S (SAGUARO_HCD_EXACT): the exact HC down kernel against hipBLASLt solution 1176 / 1177 (needs SAGUARO_HIPBLASLT_TUNING; exit 77 else)
    add_executable(hip_prefill_hcd_exact_parity tests/hip/prefill_hcd_exact_parity.cpp)
    target_link_libraries(hip_prefill_hcd_exact_parity PRIVATE strata_prefill strata_hip_runtime)
    add_test(NAME hip_prefill_hcd_exact_parity COMMAND hip_prefill_hcd_exact_parity)
    add_test(NAME hip_prefill_hcd_exact_parity_qwen4 COMMAND hip_prefill_hcd_exact_parity --qwen4)
    set_tests_properties(hip_prefill_hcd_exact_parity hip_prefill_hcd_exact_parity_qwen4 PROPERTIES SKIP_RETURN_CODE 77)
    list(APPEND _strata_hip_tests hip_prefill_hcd_exact_parity hip_prefill_hcd_exact_parity_qwen4)
    # the HC write-back kernel timed at the prompt path's shapes with an output checksum (not a ctest; SAGUARO_GRW_V picks a variant)
    add_executable(hip_prefill_gr_write_bench tests/hip/prefill_gr_write_bench.cpp)
    target_link_libraries(hip_prefill_gr_write_bench PRIVATE strata_prefill strata_hip_runtime)
    # S6: the AMD fast router against the portable kernel, bitwise
    add_executable(hip_router_fast tests/hip/router_fast.cpp)
    target_link_libraries(hip_router_fast PRIVATE strata_kernels strata_hip_runtime)
    add_test(NAME hip_router_fast COMMAND hip_router_fast)
    list(APPEND _strata_hip_tests hip_router_fast)
    # S6: the RDNA4 matrix-core prompt attention (SAGUARO_HIP_WMMA) against the FP32 kernel and FP64; skips off gfx12
    add_executable(hip_prompt_attn_wmma src/kernels/qsa_prompt_attn_parity.cpp)
    target_link_libraries(hip_prompt_attn_wmma PRIVATE strata_kernels strata_hip_runtime)
    add_test(NAME hip_prompt_attn_wmma COMMAND hip_prompt_attn_wmma 32768 2048 3)
    set_tests_properties(hip_prompt_attn_wmma PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
    list(APPEND _strata_hip_tests hip_prompt_attn_wmma)
    if(SAGUARO_HIPBLASLT_AVAILABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/prefill_hipblaslt_gemm.cpp")
      if(NOT TARGET hip_prefill_hipblaslt_gemm)   # (the top project defines this name too - one target per name in one CMake)
        add_executable(hip_prefill_hipblaslt_gemm tests/hip/prefill_hipblaslt_gemm.cpp)
        target_include_directories(hip_prefill_hipblaslt_gemm PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/prefill")
        target_link_libraries(hip_prefill_hipblaslt_gemm PRIVATE strata_prefill strata_hip_runtime roc::hipblaslt roc::hipblas)
        add_test(NAME hip_prefill_hipblaslt_gemm COMMAND hip_prefill_hipblaslt_gemm)
        set_tests_properties(hip_prefill_hipblaslt_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
        list(APPEND _strata_hip_tests hip_prefill_hipblaslt_gemm)
      endif()
    endif()
    if(SAGUARO_ROCBLAS_AVAILABLE)
      # the rocBLAS solution table of the FP16-out prompt GEMMs (gfx103x): opt-in, skips without SAGUARO_ROCBLAS_TUNING
      add_executable(hip_prefill_rocblas_gemm tests/hip/prefill_rocblas_gemm.cpp)
      target_include_directories(hip_prefill_rocblas_gemm PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/prefill")
      target_link_libraries(hip_prefill_rocblas_gemm PRIVATE strata_prefill strata_hip_runtime roc::rocblas roc::hipblas)
      add_test(NAME hip_prefill_rocblas_gemm COMMAND hip_prefill_rocblas_gemm)
      set_tests_properties(hip_prefill_rocblas_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
      list(APPEND _strata_hip_tests hip_prefill_rocblas_gemm)
    endif()
    if(_strata_hip_tests)
      set_tests_properties(${_strata_hip_tests} PROPERTIES TIMEOUT 60)
    endif()
    if(TEST hip_prefill_native_batch)
      set_tests_properties(hip_prefill_native_batch PROPERTIES TIMEOUT 120)
    endif()
    if(TEST hip_prefill_hipblaslt_gemm)
      set_tests_properties(hip_prefill_hipblaslt_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    endif()
    if(TEST hip_prefill_rocblas_gemm)
      set_tests_properties(hip_prefill_rocblas_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    endif()
  endif()

  if(NOT TARGET dequant_s2_parity)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(dequant_s2_parity src/kernels/dequant_s2_parity.cpp)
    # The tests are HOST C++ files that call cudaMalloc/cudaMemcpy themselves, so they need the toolkit headers
    # and cudart explicitly: enabling the CUDA language gives those to .cu sources automatically, but a .cpp
    # target is just a C++ target and gets neither.
    target_include_directories(dequant_s2_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(dequant_s2_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME dequant_s2_parity COMMAND dequant_s2_parity --selftest)
  endif()

  # the Pascal dp4a tiles' arithmetic (include/saguaro_qfn/kernels/dp4a_mmq.hpp): header-only CPU check - the value/byte
  # layouts against dequant.hpp and the block walk against a scalar walk.  -ffp-contract=off so the FP32 fmaf chain
  # is exactly what the kernel's __fmaf_rn computes (GNU/Clang default fast would contract stray mul+add).
  add_executable(dp4a_tile_parity src/kernels/dp4a_tile_parity.cpp)
  target_include_directories(dp4a_tile_parity PRIVATE include)
  target_compile_options(dp4a_tile_parity PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)
  add_test(NAME dp4a_tile_parity COMMAND dp4a_tile_parity)
  # the INT8 tensor-core decode experts' arithmetic (include/saguaro_qfn/kernels/sm75_mma.hpp): header-only CPU check -
  # the value/byte orders against dequant.hpp, the m8n8k16 fragment words against them, the integer bounds the
  # float steps' (float) conversions need, and the row sum against the canonical lane-strided + warp_sum walk and
  # a double reference within bounds (the float scale step regroups - not bitwise; SAGUARO_SM75_EXPERT_MMA's
  # step 3).  -ffp-contract=off as dp4a_tile_parity's (the fmaf chain is explicit; a stray mul+add must not
  # contract into a different one).
  add_executable(sm75_mma_test src/kernels/sm75_mma_test.cpp)
  target_include_directories(sm75_mma_test PRIVATE include)
  target_compile_options(sm75_mma_test PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)
  add_test(NAME sm75_mma_test COMMAND sm75_mma_test)
  add_executable(dp4a_tile_bench EXCLUDE_FROM_ALL src/kernels/dp4a_tile_bench.cpp)
  target_include_directories(dp4a_tile_bench PRIVATE include)

  if(NOT TARGET s2_gemv_parity)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(s2_gemv_parity src/kernels/s2_gemv_parity.cpp)
    target_include_directories(s2_gemv_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(s2_gemv_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME s2_gemv_parity COMMAND s2_gemv_parity --selftest)
  endif()

  if(NOT TARGET iq_parity)   # (the top project defines this name too - one target per name in one CMake; the fixture probe below serves this test alone)
    add_executable(iq_parity src/kernels/iq_parity.cpp)
    target_include_directories(iq_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(iq_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    # TODO 24: the i-quant fixtures are generated, not shipped.  tools/iq_fixture.py needs python3 + numpy
    # and the repository's vendored gguf-py (no pip installs); it writes deterministic fixtures into the
    # BUILD directory (the source tree is not touched).  The CTest fixture makes generation-to-test order
    # explicit even under parallel execution; a fixture-generation failure fails iq_parity with it.
    find_package(Python3 COMPONENTS Interpreter QUIET)
    # the generator needs an interpreter WITH numpy: probe the configured one, the setup's .venv, and the
    # system python3; -DIQ_FIXTURE_PYTHON=... overrides the search outright.
    set(_iq_python "")
    set(_iq_candidates "")
    if(IQ_FIXTURE_PYTHON)
      list(APPEND _iq_candidates ${IQ_FIXTURE_PYTHON})
    else()
      if(Python3_Interpreter_FOUND)
        list(APPEND _iq_candidates ${Python3_EXECUTABLE})
      endif()
      list(APPEND _iq_candidates "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python"
                                  "${CMAKE_CURRENT_SOURCE_DIR}/.venv/Scripts/python.exe"
                                  /usr/bin/python3
                                  python3)
    endif()
    foreach(_cand IN LISTS _iq_candidates)
      if(_cand STREQUAL "")
        continue()
      endif()
      execute_process(COMMAND ${_cand} -c "import numpy" OUTPUT_QUIET ERROR_QUIET RESULT_VARIABLE _iq_probe)
      if(_iq_probe EQUAL 0)
        set(_iq_python "${_cand}")
        break()
      endif()
    endforeach()
    if(NOT _iq_python STREQUAL "")
      add_test(NAME iq_parity_fixtures
               COMMAND ${_iq_python} ${CMAKE_CURRENT_SOURCE_DIR}/tools/iq_fixture.py
                       --out ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
      # exit 3: numpy or the vendored gguf-py is missing (a trimmed third_party) - a skip, not a failure
      set_tests_properties(iq_parity_fixtures PROPERTIES FIXTURES_SETUP iq_fixture_data SKIP_RETURN_CODE 3)
      add_test(NAME iq_parity COMMAND iq_parity ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
      set_tests_properties(iq_parity PROPERTIES FIXTURES_REQUIRED iq_fixture_data SKIP_RETURN_CODE 3)
    else()
      message(STATUS "STRATA tests: no python3 with numpy was found (the configured interpreter and .venv "
                     "were probed) - the iq_parity fixtures and its test are not registered; the fixtures "
                     "need python3 with numpy and the repository's vendored gguf-py")
    endif()
  endif()
  if(SAGUARO_ENABLE_CUDA)
    # native_mmvq's multi_exact contract, bitwise: a T-column call against T single-column calls on the same Q8_1
    # bytes, with the flag off as the negative control (synthetic, GPU, no model; the control assumes 32-lane warps)
    add_executable(mmvq_multi_parity src/kernels/mmvq_multi_parity.cpp)
    target_include_directories(mmvq_multi_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(mmvq_multi_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME mmvq_multi_parity COMMAND mmvq_multi_parity)
    if(SAGUARO_HIP_GFX906)   # the CUDA layout, where the negative control has power (the wave64 one is exact at every T)
      add_test(NAME mmvq_multi_parity_cuda_layout COMMAND mmvq_multi_parity)
      set_tests_properties(mmvq_multi_parity_cuda_layout PROPERTIES ENVIRONMENT "SAGUARO_MMVQ_WAVE=0")
    endif()
  endif()
  if(SAGUARO_ENABLE_CUDA)
    # fork F4: the 2-4 column dense projections from the interleaved q8_1 copy, bitwise vs native_mmvq (GPU, synthetic)
    add_executable(mmvq_il_parity src/kernels/mmvq_il_parity.cpp)
    target_include_directories(mmvq_il_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(mmvq_il_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME mmvq_il_parity COMMAND mmvq_il_parity)
    # the wide dequant kernels (a thread per 8 values; sm_61's default), bitwise vs the per-group ones (GPU, synthetic,
    # no model; --bench adds old/new timings)
    add_executable(dequant_wide_parity src/kernels/dequant_wide_parity.cpp)
    target_include_directories(dequant_wide_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(dequant_wide_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME dequant_wide_parity COMMAND dequant_wide_parity)
    # SAGUARO_Q8_SM60's one copy: a dense Q8_0 matrix kept only as packed planes, bitwise the two-copy layout's GEMVs
    # (1-8 columns) and prompt dequants, and the CPU's values (GPU, synthetic, no model)
    add_executable(q8_one_copy_parity src/kernels/q8_one_copy_parity.cpp)
    target_include_directories(q8_one_copy_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(q8_one_copy_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME q8_one_copy_parity COMMAND q8_one_copy_parity)
    set_tests_properties(q8_one_copy_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  # programmatic dependent launch (pdl.hpp) in a captured verify-shaped chain: bitwise vs ordinary launches over
  # replays with poisoned buffers, and only kernel-to-kernel programmatic edges (GPU, synthetic, no model; the edges
  # are only made on sm_90+, elsewhere it checks that there are none).  NVIDIA only: PDL is a CUDA feature.
  if(SAGUARO_ENABLE_CUDA AND NOT SAGUARO_HIP_GFX906)
    add_executable(pdl_parity src/kernels/pdl_parity.cpp)
    target_include_directories(pdl_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(pdl_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME pdl_parity COMMAND pdl_parity)
    # PDL is opt-in (SAGUARO_DF_PDL); the test checks the opted-in path, whose PDL capture forces programmatic launches
    set_tests_properties(pdl_parity PROPERTIES ENVIRONMENT "SAGUARO_DF_PDL=1")
  endif()
  # the IQ kernels that decode a weight part once for every column/entry, bitwise vs the per-column ones
  # (GPU, synthetic, no model; --bench adds old/new timings)
  add_executable(iq_multi_parity src/kernels/iq_multi_parity.cpp)
  target_include_directories(iq_multi_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(iq_multi_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME iq_multi_parity COMMAND iq_multi_parity)
  # the Gyro trellis decode kernels (TQ2_T / TQK6 / TQK7) on synthetic blocks: decode-once vs per-column bitwise, output
  # checksums to compare two builds byte for byte, --bench for timings (GPU, no model)
  add_executable(tq_pascal_bench src/kernels/tq_pascal_bench.cpp)
  target_include_directories(tq_pascal_bench PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(tq_pascal_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME tq_pascal_bench COMMAND tq_pascal_bench)
  set_tests_properties(iq_multi_parity PROPERTIES ENVIRONMENT "SAGUARO_KQ_SPLIT=1")   # the Q4_K / Q5_K / Q8_0 Split path against the old kernels
  # the same Split path on the other routes it can meet: the generic multi kernels (no V2K) and the fused gate/up + SwiGLU kernel, and the sub-16-row
  # gate/up route switched off (a K-quant row has 160 dots, not the 80 the sub-16 rows assume: SAGUARO_KQ_SPLIT=1 must stay bitwise on all of them)
  add_test(NAME iq_multi_parity_kq_nov2k COMMAND iq_multi_parity)
  set_tests_properties(iq_multi_parity_kq_nov2k PROPERTIES ENVIRONMENT "SAGUARO_KQ_SPLIT=1;SAGUARO_EXPERT_V2K=0")
  add_test(NAME iq_multi_parity_kq_swiglu COMMAND iq_multi_parity)
  set_tests_properties(iq_multi_parity_kq_swiglu PROPERTIES ENVIRONMENT "SAGUARO_KQ_SPLIT=1;SAGUARO_GU_SWIGLU=1")
  add_test(NAME iq_multi_parity_kq_nosub16 COMMAND iq_multi_parity)
  set_tests_properties(iq_multi_parity_kq_nosub16 PROPERTIES ENVIRONMENT "SAGUARO_KQ_SPLIT=1;SAGUARO_NO_SUB16_GU=1")
  # SAGUARO_SM75_EXPERT_MMA's gate and tolerance check (Qwen4's geometry, the switch set in-process; GPU, an sm_75+
  # card - it skips itself on older ones).  No ENVIRONMENT: the harness reads SAGUARO_SM75_EXPERT_MMA_MIN like the
  # kernel does, and the switch itself it toggles through native_expert_set_sm75_mma
  add_test(NAME iq_multi_parity_sm75_mma COMMAND iq_multi_parity --sm75-mma)
  # the prompt path's DeltaNet recurrence: gdn_rec_kh_kernel against gdn_rec_cols_pipe_kernel, bitwise (GPU,
  # synthetic, no model; --bench adds timings).  NVIDIA only: cp.async and the CUDA occupancy API (not on gfx906)
  if(SAGUARO_ENABLE_CUDA AND NOT SAGUARO_HIP_GFX906)
    # Independent pinned expert uploads: byte parity and stream/event ordering.
    add_executable(dma_batch_parity tests/core/dma_batch_parity.cu)
    target_include_directories(dma_batch_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(dma_batch_parity PRIVATE ${_strata_gpu_runtime_target})
    add_test(NAME dma_batch_parity COMMAND dma_batch_parity)
    set_tests_properties(dma_batch_parity PROPERTIES TIMEOUT 120)
    if(WIN32)
      add_test(NAME dma_batch_registered_parity COMMAND dma_batch_parity --registered)
      set_tests_properties(dma_batch_registered_parity PROPERTIES TIMEOUT 120)
    endif()
    add_executable(gdn_rec_parity src/prefill/gdn_rec_parity.cu)
    # gdn_rec_parity.cu includes gdn_chunk_sm75.cuh, which includes the host-rules header
    # saguaro_qfn/prefill/gdn_chunk_sm75.hpp from include/ - this target links only the CUDA runtime, so like
    # dma_batch_parity above it needs the include dir itself (strata_prefill's PUBLIC dir is not in its path)
    target_include_directories(gdn_rec_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(gdn_rec_parity PRIVATE ${_strata_gpu_runtime_target})
    add_test(NAME gdn_rec_parity COMMAND gdn_rec_parity)
    # the prompt path's BF16 products against cuBLAS's own BF16 GEMM, within fp32 rounding (sm_7x runs them on the
    # FP16 tensor cores; GPU, synthetic, no model; --bench adds timings)
    add_executable(gemm_bf16_parity src/prefill/gemm_bf16_parity.cu)
    target_link_libraries(gemm_bf16_parity PRIVATE strata_prefill )
    add_test(NAME gemm_bf16_parity COMMAND gemm_bf16_parity)
    # stall-132: a prompt GEMM that outgrows its conversion buffer beside a verify window's spin kernel on the same card
    # must not wait for it (a cudaFree there synchronized the device under the driver's lock: the 12-05 read stalls);
    # and a buffer reserved at init grows nothing (GPU, synthetic, no model; 77 = no conversion buffer on this card)
    add_executable(gemm_grow_beside_spin_test src/prefill/gemm_grow_beside_spin_test.cu)
    target_link_libraries(gemm_grow_beside_spin_test PRIVATE strata_prefill )
    add_test(NAME gemm_grow_beside_spin_test COMMAND gemm_grow_beside_spin_test)
    set_tests_properties(gemm_grow_beside_spin_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    # Pascal, opt-in SAGUARO_DENSE_F32=1: the dense projections' FP16 GEMMs as cublasSgemm on FP32 copies, bitwise vs
    # the cuBLAS FP16 call over a sweep of chunk sizes (GPU, synthetic, no model; --full sweeps every size, --bench
    # adds timings).  Not a ctest: whether the two agree is a property of the cuBLAS build, which this checks.
    add_executable(gemm_f32_parity src/prefill/gemm_f32_parity.cu)
    target_link_libraries(gemm_f32_parity PRIVATE strata_prefill )
    # Tesla P100, SAGUARO_HGEMM_SM60: Gemm::f16 on HFMA2 (FP16 sums over K chunks, added in FP32) against the
    # FP32-accumulate call and FP64 (GPU, synthetic, no model; --bench adds timings; forced on a card that is not a P100)
    add_executable(gemm_h16_parity src/prefill/gemm_h16_parity.cu)
    target_link_libraries(gemm_h16_parity PRIVATE strata_prefill )
    # the hyper-connection read's fused up projection + mix (gr_upmix, SAGUARO_HC_UPMIX) against cuBLAS + gr_mix_r,
    # bitwise where cuBLAS sums K in the same order, else within FP32 rounding and as close to FP64 (GPU, synthetic,
    # no model; --bench adds timings)
    add_executable(gr_upmix_parity src/prefill/gr_upmix_parity.cu)
    target_link_libraries(gr_upmix_parity PRIVATE strata_prefill )
    add_test(NAME gr_upmix_parity COMMAND gr_upmix_parity)
    set_tests_properties(gr_upmix_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  # native_expert_grouped's group stride and fused SwiGLU + q8_1, bitwise vs the launches before them (GPU, synthetic,
  # no model; --bench adds v1/new timings of a window's 48 calls in a graph)
  add_executable(native_grouped_parity src/kernels/native_grouped_parity.cpp)
  target_include_directories(native_grouped_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(native_grouped_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME native_grouped_parity COMMAND native_grouped_parity)
  add_executable(mmvf_rows_parity src/kernels/mmvf_rows_parity.cpp)
  target_include_directories(mmvf_rows_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(mmvf_rows_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME mmvf_rows_parity COMMAND mmvf_rows_parity)
  set_tests_properties(mmvf_rows_parity PROPERTIES ENVIRONMENT "SAGUARO_MMVF_ROWS=1" TIMEOUT 120)
  # SAGUARO_SM61_EXPERT_GRP's grouped dp4a expert kernel (issue #16's port): Qwen4's 2048x512 shape, the Q4_K/Q5_K/
  # Q6_K/Q8_0 gate/up and downs against the kernels they replace - the off arm dumps the reference, the on arm compares
  # (the switch is read once per process, so the arms are one binary and two ctest entries, each setting it); the bound
  # is the house activation-rounding one (relative L1 3e-2, native_expert_parity's - the fused call requantizes the
  # SwiGLU output to q8_1 between the two products, so a last-bit gate/up difference can flip a code), the declined
  # shape and uncovered type bitwise, and an unaligned expert base takes the kernel's byte-copy path to the same bits
  # (GPU, synthetic, no model; skips 77 off compute capability 6.1 / 7.5 - 7.5 (the T4) runs only with
  # SAGUARO_SM61_EXPERT_GRP_SM75=1, which the check arm's ENVIRONMENT and the binary itself set, and a P40's
  # precedence is unchanged by the switch)
  add_executable(sm61_expert_grp_parity src/kernels/sm61_expert_grp_parity.cpp)
  target_include_directories(sm61_expert_grp_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(sm61_expert_grp_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME sm61_expert_grp_parity_ref COMMAND sm61_expert_grp_parity ${CMAKE_CURRENT_BINARY_DIR}/sm61_grp_ref.bin dump)
  set_tests_properties(sm61_expert_grp_parity_ref PROPERTIES FIXTURES_SETUP sm61_grp_ref SKIP_RETURN_CODE 77 TIMEOUT 300
                       ENVIRONMENT "SAGUARO_SM61_EXPERT_GRP=0")
  add_test(NAME sm61_expert_grp_parity COMMAND sm61_expert_grp_parity ${CMAKE_CURRENT_BINARY_DIR}/sm61_grp_ref.bin check)
  set_tests_properties(sm61_expert_grp_parity PROPERTIES FIXTURES_REQUIRED sm61_grp_ref SKIP_RETURN_CODE 77 TIMEOUT 300
                       ENVIRONMENT "SAGUARO_SM61_EXPERT_GRP=1;SAGUARO_SM61_EXPERT_GRP_SM75=1")
  if(SAGUARO_HIP_GFX906)
    add_test(NAME native_grouped_fused_parity COMMAND native_grouped_parity)
    set_tests_properties(native_grouped_fused_parity PROPERTIES
      ENVIRONMENT "SAGUARO_HIP_SWIGLU_FUSED=1;SAGUARO_EXP_MODE=7" TIMEOUT 120)
    add_executable(gfx906_gdn_rec_head tests/hip/gdn_rec_head.cpp)
    target_include_directories(gfx906_gdn_rec_head PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(gfx906_gdn_rec_head PRIVATE strata_prefill ${_strata_gpu_runtime_target})
    add_test(NAME gfx906_gdn_rec_head COMMAND gfx906_gdn_rec_head)
    set_tests_properties(gfx906_gdn_rec_head PROPERTIES TIMEOUT 120)
  endif()
  if(SAGUARO_ENABLE_CUDA)
    # the Volta prompt experts (gemm_iq_f16_grouped, SAGUARO_PF_WMMA) against a double reference; skipped below sm_70
    if(NOT TARGET pf_wmma_parity)   # (the top project defines this name too - one target per name in one CMake)
      add_executable(pf_wmma_parity src/kernels/pf_wmma_parity.cpp)
      target_include_directories(pf_wmma_parity PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(pf_wmma_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
      add_test(NAME pf_wmma_parity COMMAND pf_wmma_parity)
      set_tests_properties(pf_wmma_parity PROPERTIES SKIP_RETURN_CODE 77)
    endif()
  endif()
  if(NOT TARGET shared_expert_parity)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(shared_expert_parity src/kernels/shared_expert_parity.cpp)
    target_include_directories(shared_expert_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(shared_expert_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME shared_expert_parity COMMAND shared_expert_parity --selftest)
  endif()
  # the split / batched verify-window kernels (from eddoursul's fork), bitwise vs the kernels they replace; CUDA only
  if(SAGUARO_ENABLE_CUDA)
    add_executable(verify_parity src/kernels/verify_parity.cpp)
    target_include_directories(verify_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(verify_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME verify_parity COMMAND verify_parity --selftest)
  endif()
  add_executable(fused_gr_bench src/kernels/fused_gr_bench.cpp)
  target_include_directories(fused_gr_bench PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(fused_gr_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_executable(router_chain_bench src/kernels/router_chain_bench.cpp)
  target_include_directories(router_chain_bench PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(router_chain_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  # B6: the dense projections' time per verify row at the model's shapes, default vs SAGUARO_B6_MMVQ_ROWS, bitwise
  if(SAGUARO_ENABLE_CUDA)
    add_executable(b6_mmvq_bench src/kernels/b6_mmvq_bench.cpp)
    target_include_directories(b6_mmvq_bench PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(b6_mmvq_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  endif()
  add_executable(gr_parity src/kernels/gr_parity.cpp)
  target_include_directories(gr_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(gr_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME gr_parity COMMAND gr_parity --selftest)

  add_executable(gdn_parity src/kernels/gdn_parity.cpp)
  target_include_directories(gdn_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(gdn_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME gdn_parity COMMAND gdn_parity --selftest)

  # PR #23's GDN step kernel (gdn_step_p40) against the kernel it replaces (gdn_step_norm_multi_kernel), bitwise
  # and kernel time, on real Qwen4 GDN shapes through the engine's own entry point (tests/kernels/
  # p40_gdn_step_test.cu).  CUDA only; the binary runs itself twice on the device (the gdn_p40 switch published
  # off/on per arm - env-reads-1313-settings, was SAGUARO_GDN_P40's env - the
  # same seeds) and compares the two output streams word for word, so the switch - read once per process
  # from the kernel switches' store - is honoured.  Exits 77 (skip) off a Pascal (cc 6.x) card, where the kernel PR
  # #23 adds never runs.  With no model
  # file it runs the engine's compiled Qwen4-35B-A3B config; the manager builds and runs it on the card host
  # (REPORT-pr23-kernel-check.md).
  if(SAGUARO_BUILD_TESTS AND SAGUARO_ENABLE_CUDA)
    add_executable(p40_gdn_step_test tests/kernels/p40_gdn_step_test.cu)
    target_include_directories(p40_gdn_step_test PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(p40_gdn_step_test PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME p40_gdn_step_test COMMAND p40_gdn_step_test)
    set_tests_properties(p40_gdn_step_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  endif()

  # v100/gdn-chunk: the chunked GDN prompt recurrence vs the token recurrence and a host reference (GPU,
  # synthetic, no model).  The chunked path changes the summation order - FP32-level, not bit-exact - so the
  # test asserts measured error bounds, and --selftest pins them.
  if(SAGUARO_BUILD_TESTS AND SAGUARO_ENABLE_CUDA)
    add_executable(gdn_chunk_parity src/kernels/gdn_chunk_parity.cpp)
    target_include_directories(gdn_chunk_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(gdn_chunk_parity PRIVATE strata_prefill ${_strata_gpu_runtime_target})
    add_test(NAME gdn_chunk_parity COMMAND gdn_chunk_parity --selftest)
    set_tests_properties(gdn_chunk_parity PROPERTIES SKIP_RETURN_CODE 77)

    # v100/gdn-chunk: the micro benchmark (CUDA events, real GDN shapes): chunked vs recurrent prompt path.
    add_executable(gdn_chunk_bench bench/gdn_chunk_bench.cpp)
    target_include_directories(gdn_chunk_bench PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(gdn_chunk_bench PRIVATE strata_prefill ${_strata_gpu_runtime_target})
  endif()

  if(NOT TARGET s2_gemv_q8_parity)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(s2_gemv_q8_parity src/kernels/s2_gemv_q8_parity.cpp)
    target_include_directories(s2_gemv_q8_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(s2_gemv_q8_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME s2_gemv_q8_parity COMMAND s2_gemv_q8_parity --selftest)
  endif()

  if(NOT TARGET sampler_parity)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(sampler_parity src/kernels/sampler_parity.cpp)
    target_include_directories(sampler_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(sampler_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME sampler_parity COMMAND sampler_parity --selftest)
    set_tests_properties(sampler_parity PROPERTIES ENVIRONMENT "SAGUARO_OLD_SAMPLER=0;SAGUARO_SAMPLER_ONE_BLOCK=0")
    set(_sampler_parity_own ON)
  endif()
  # the GPU verifier of probabilistic draft acceptance against the host reference (the table's rejection band, core/verify_method.hpp)
  add_executable(spec_verify_parity src/kernels/spec_verify_parity.cpp)
  target_include_directories(spec_verify_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(spec_verify_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME spec_verify_parity COMMAND spec_verify_parity)
  set_tests_properties(spec_verify_parity PROPERTIES ENVIRONMENT "SAGUARO_OLD_SAMPLER=0;SAGUARO_SAMPLER_ONE_BLOCK=0")
  # the same fixtures on the other two sampled paths: the one-block kernel and the 0.1.20 kernel
  # (only where this tree defined sampler_parity itself: yielded to the top project's, the tests below would
  #  run that binary under this tree's test names)
  if(_sampler_parity_own)
    add_test(NAME sampler_parity_one_block COMMAND sampler_parity --selftest)
    set_tests_properties(sampler_parity_one_block PROPERTIES ENVIRONMENT "SAGUARO_OLD_SAMPLER=0;SAGUARO_SAMPLER_ONE_BLOCK=1")
    add_test(NAME sampler_parity_old COMMAND sampler_parity --selftest)
    set_tests_properties(sampler_parity_old PROPERTIES ENVIRONMENT "SAGUARO_OLD_SAMPLER=1;SAGUARO_SAMPLER_ONE_BLOCK=0")
  endif()
  # S19: the decode QSA top-k and the greedy argmax on thread-block clusters (sm_90+) vs the one-CTA kernels, bitwise,
  # captured in a graph too (GPU, synthetic, no model; skips below sm_90); --bench: per-call times
  if(SAGUARO_ENABLE_CUDA)
    add_executable(decode_cluster_parity src/kernels/decode_cluster_parity.cpp)
    target_include_directories(decode_cluster_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(decode_cluster_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME decode_cluster_parity COMMAND decode_cluster_parity --selftest)
  endif()

  if(NOT TARGET rope_parity)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(rope_parity src/kernels/rope_parity.cpp)
    target_include_directories(rope_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(rope_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME rope_parity COMMAND rope_parity --selftest)
  endif()

  if(NOT TARGET quantize_act_parity)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(quantize_act_parity src/kernels/quantize_act_parity.cpp)
    target_include_directories(quantize_act_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(quantize_act_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME quantize_act_parity COMMAND quantize_act_parity --selftest)
  endif()

  # the verify window's routing in one multi-column BF16 projection + one top-k, bitwise the per-token calls
  add_executable(route_window_parity src/kernels/route_window_parity.cpp)
  target_include_directories(route_window_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(route_window_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME route_window_parity COMMAND route_window_parity)

  # SAGUARO_ROUTE_RESIDENT's swap: the warp-per-token kernel against a scalar reference of the same semantics,
  # bitwise on the ids, the weights and the four counters (GPU, synthetic, no model)
  add_executable(route_resident_parity src/kernels/route_resident_parity.cu)
  target_include_directories(route_resident_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(route_resident_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME route_resident_parity COMMAND route_resident_parity)
  set_tests_properties(route_resident_parity PROPERTIES TIMEOUT 120)

  if(NOT TARGET router_top10_parity)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(router_top10_parity src/kernels/router_top10_parity.cpp)
    target_include_directories(router_top10_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(router_top10_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME router_top10_parity COMMAND router_top10_parity --selftest)
  endif()
  # #783 PR-c: the multi-token router and the k = 10 float4 combine, bitwise against the single-token contracts
  add_executable(native_multi_parity src/kernels/native_multi_parity.cpp)
  target_include_directories(native_multi_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(native_multi_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME native_multi_parity COMMAND native_multi_parity)
  # PLAN-turbo-live: the Turbo skip against its contract - off rows bitwise, all-resident bitwise, none-resident
  # top-1 only, random residency against a host replay, the counters and the skipped-pick usage; 512x10 and 256x8
  add_executable(turbo_skip_parity src/kernels/turbo_skip_parity.cpp)
  target_include_directories(turbo_skip_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(turbo_skip_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME turbo_skip_parity COMMAND turbo_skip_parity)
  # #783 PR-d: the batched K/V append (INT8, Q4_0, the hybrid fold) against the per-cell appends, memcmp
  add_executable(kv_steps_parity src/kernels/kv_steps_parity.cpp)
  target_include_directories(kv_steps_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(kv_steps_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME kv_steps_parity COMMAND kv_steps_parity)
  # #783 PR-e: the device-built expert plan (parallel grouping + prefix scan) against a host replay of its contract
  add_executable(resident_plan_parity src/kernels/resident_plan_parity.cpp)
  target_include_directories(resident_plan_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(resident_plan_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME resident_plan_parity COMMAND resident_plan_parity)
  # #783 PR-g: the multi-token hyper-connection read/write (exact-T projections under them) against the single-token calls
  add_executable(gr_multi_parity src/kernels/gr_multi_parity.cpp)
  target_include_directories(gr_multi_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(gr_multi_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME gr_multi_parity COMMAND gr_multi_parity)
  # SAGUARO_HC_PERSIST=1: the persistent hyper-connection read against the default multi read (bounded, two runs bitwise),
  # and with the variable unset it never runs (a skip where the card cannot hold its 80 blocks, and on CUDA)
  add_executable(hc_persist_parity src/kernels/hc_persist_parity.cpp)
  target_include_directories(hc_persist_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(hc_persist_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME hc_persist_parity COMMAND hc_persist_parity)
  add_test(NAME hc_persist_default_off COMMAND hc_persist_parity --off)
  if(SAGUARO_HIP_GFX906)
    # the S6 router (SAGUARO_HIP_ROUTER_FAST=1 on gfx906) against the portable kernel, bitwise, on wave64
    add_executable(hip_router_fast tests/hip/router_fast.cpp)
    target_include_directories(hip_router_fast PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(hip_router_fast PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  endif()

  if(NOT TARGET s_gemv_parity)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(s_gemv_parity src/kernels/s_gemv_parity.cpp)
    target_include_directories(s_gemv_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(s_gemv_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME s_gemv_parity COMMAND s_gemv_parity --selftest)
  endif()

  if(NOT TARGET elementwise_parity)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(elementwise_parity src/kernels/elementwise_parity.cpp)
    target_include_directories(elementwise_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(elementwise_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME elementwise_parity COMMAND elementwise_parity --selftest)
  endif()

  if(NOT TARGET bf16_gemv_parity)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(bf16_gemv_parity src/kernels/bf16_gemv_parity.cpp)
    target_include_directories(bf16_gemv_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(bf16_gemv_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME bf16_gemv_parity COMMAND bf16_gemv_parity --selftest)
  endif()

  # the V100 fusion work: every fused kernel against its unfused pipeline, bitwise, and the before/after
  # CUDA-event timings at decode shapes (`--bench`).  It is a .cu because it carries the unfused reference
  # kernels it compares against.
  if(SAGUARO_BUILD_TESTS AND SAGUARO_ENABLE_CUDA)
    add_executable(fusions_parity bench/micro/fusions_parity.cu)
    target_include_directories(fusions_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(fusions_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME fusions_parity COMMAND fusions_parity)
  endif()

  if(NOT TARGET s_gemv_q8k_parity)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(s_gemv_q8k_parity src/kernels/s_gemv_q8k_parity.cpp)
    target_include_directories(s_gemv_q8k_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(s_gemv_q8k_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME s_gemv_q8k_parity COMMAND s_gemv_q8k_parity --selftest)
  endif()

  add_executable(qsa_parity src/kernels/qsa_parity.cpp)
  target_include_directories(qsa_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(qsa_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME qsa_parity COMMAND qsa_parity --selftest)

  # the QSA top-k the engine dispatches against the original kernel: identical ids on both sides of the register
  # kernel's reach, with tied and with equal scores (synthetic, no model)
  add_executable(qsa_topk_parity src/kernels/qsa_topk_parity.cpp)
  target_include_directories(qsa_topk_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(qsa_topk_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME qsa_topk_parity COMMAND qsa_topk_parity --selftest)
  # the register kernel from the smallest prompt batch (the line gfx1151 moves to 4096 blocks): same ids at every case
  add_test(NAME qsa_topk_parity_reg_always COMMAND qsa_topk_parity --selftest)
  set_tests_properties(qsa_topk_parity_reg_always PROPERTIES ENVIRONMENT "SAGUARO_TOPK_REG_MIN_BLOCKS=0")

  # ---- P2.S4: the PLE n-gram hash, the IQ4_NL table read, and the PLE block ----
  # `ngram.cpp` is host-only but lives in `strata_kernels` because `ple.cu` shares its geometry constants, and
  # splitting them across two libraries would only add a layer.
  #
  # The pack, the original GGUF and the ggml capture are all REQUIRED inputs: this test's oracles are real
  # artifacts, so the working directory is pinned to the source tree and a missing input is a hard error
  # INSIDE the test.  A test that passes by finding nothing to compare is the failure mode this project keeps
  # re-learning.
  add_executable(ple_parity src/kernels/ple_parity.cpp)
  target_include_directories(ple_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(ple_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  set(SAGUARO_PLE_FIXTURE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro" CACHE PATH
      "Directory containing required ple_in.bin and ple_out.bin parity fixtures")
  add_test(NAME ple_parity COMMAND ple_parity --selftest
    --in "${SAGUARO_PLE_FIXTURE_DIR}/ple_in.bin" --out "${SAGUARO_PLE_FIXTURE_DIR}/ple_out.bin"
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

  # Plan v0.3 P7: INT8 KV storage vs a host reference and vs the FP16 path (GPU, synthetic, no model).
  add_executable(kv_q8_parity src/kernels/kv_q8_parity.cpp)
  target_include_directories(kv_q8_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(kv_q8_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME kv_q8_parity COMMAND kv_q8_parity)

  # KV streaming (docs/kv-streaming-design.md): streamed vs resident attention, bitwise (GPU, synthetic, no model).
  add_executable(kv_stream_parity src/kernels/kv_stream_parity.cpp)
  target_include_directories(kv_stream_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(kv_stream_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME kv_stream_parity COMMAND kv_stream_parity)

  # #2403: the verify window's KV calls on a streamed layer and on a ring (steps appends with the host copy, batched
  # resolve + attention, plain launches and graph replays), fp16 / q4_0 / int8 / K8V4 (GPU, synthetic, no model).
  add_executable(kv_window_parity src/kernels/kv_window_parity.cpp)
  target_include_directories(kv_window_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(kv_window_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME kv_window_parity COMMAND kv_window_parity)

  # PR #120: the hybrid K8V4 KV (INT8 K + rotated Q4_0 V) vs host references (GPU, synthetic, no model).
  add_executable(kv_hybrid_parity src/kernels/kv_hybrid_parity.cpp)
  target_include_directories(kv_hybrid_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(kv_hybrid_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME kv_hybrid_parity COMMAND kv_hybrid_parity)
  # PR #21: Q4_0 KV with Walsh-Hadamard rotation vs a host reference (GPU, synthetic, no model).
  if(NOT TARGET kv_q4_parity)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(kv_q4_parity src/kernels/kv_q4_parity.cpp)
    target_include_directories(kv_q4_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(kv_q4_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME kv_q4_parity COMMAND kv_q4_parity)
  endif()
  # the verify window's one-launch forms (hyper-connection write, PLE post-ops with the commit's
  # history snapshots) vs the per-token launches they replace, bitwise (GPU, synthetic, no model)
  add_executable(verify_batch_parity src/kernels/verify_batch_parity.cpp)
  target_include_directories(verify_batch_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(verify_batch_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME verify_batch_parity COMMAND verify_batch_parity)
  # #2234: the batch window's one-launch-for-all-rows kernels vs the per-row launches, bitwise (GPU, synthetic)
  add_executable(batch_rows_parity src/kernels/batch_rows_parity.cpp)
  target_include_directories(batch_rows_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(batch_rows_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME batch_rows_parity COMMAND batch_rows_parity)
  add_executable(cvec_parity src/kernels/cvec_parity.cpp)
  target_include_directories(cvec_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(cvec_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME cvec_parity COMMAND cvec_parity)

  # The rewritten per-hit and grouped expert kernels vs the previous ones, bitwise (GPU, synthetic, no model).
  # `--bench` adds previous/new timings on engine-like shapes.
  add_executable(s2_expert_grouped_parity src/kernels/s2_expert_grouped_parity.cpp)
  target_include_directories(s2_expert_grouped_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(s2_expert_grouped_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME s2_expert_grouped_parity COMMAND s2_expert_grouped_parity --selftest)

  # Plan v0.3 P3: native MMVQ for 1..8 tokens (bitwise selftest + --bench timing); synthetic data, no model.
  if(SAGUARO_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/native_mmvq_multi.cpp")
    if(NOT TARGET native_mmvq_multi)   # (the top project defines this name too - one target per name in one CMake)
      add_executable(native_mmvq_multi bench/micro/native_mmvq_multi.cpp)
      target_include_directories(native_mmvq_multi PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(native_mmvq_multi PRIVATE strata_kernels ${_strata_gpu_runtime_target})
      add_test(NAME native_mmvq_multi COMMAND native_mmvq_multi --selftest)
    endif()
  endif()

  # Plan v0.3 P0.1: working-set lock of a host region (CPU only).
  if(NOT TARGET platform_memory_test)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(platform_memory_test src/platform/memory_test.cpp)
    target_link_libraries(platform_memory_test PRIVATE strata_core ${_strata_gpu_runtime_target})
    add_test(NAME platform_memory_test COMMAND platform_memory_test)
  endif()

  # The pinned-memory headroom (pin_budget.hpp) against a simulated ceiling; skips without a GPU.
  add_executable(pin_budget_test src/core/pin_budget_test.cpp)
  target_link_libraries(pin_budget_test PRIVATE strata_core ${_strata_gpu_runtime_target})
  add_test(NAME pin_budget_test COMMAND pin_budget_test)

  # #3350 / #3470: the conversation copy streams and events are pooled across short-lived threads (needs a device, else skips)
  add_executable(conversation_copy_streams_test src/core/conversation_copy_streams_test.cpp)
  target_include_directories(conversation_copy_streams_test PRIVATE include)
  target_link_libraries(conversation_copy_streams_test PRIVATE strata_core ${_strata_gpu_runtime_target})
  add_test(NAME conversation_copy_streams_test COMMAND conversation_copy_streams_test)
  set_tests_properties(conversation_copy_streams_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

  # #28: a failed snapshot copy reports its error and leaves the last-error slot clean (the stale "invalid argument"
  # ended the engine at the next check()).  Needs a device (the slot contract is only observable where errors are
  # clearable; with none visible the runtime latches cudaErrorNoDevice), else skips.
  add_executable(conversation_copy_fail_quiet_test src/core/conversation_copy_fail_quiet_test.cpp)
  target_include_directories(conversation_copy_fail_quiet_test PRIVATE include)
  target_link_libraries(conversation_copy_fail_quiet_test PRIVATE strata_core ${_strata_gpu_runtime_target})
  add_test(NAME conversation_copy_fail_quiet_test COMMAND conversation_copy_fail_quiet_test)
  set_tests_properties(conversation_copy_fail_quiet_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(pinned_shared_test src/core/pinned_shared_test.cpp)
    target_link_libraries(pinned_shared_test PRIVATE strata_core ${_strata_gpu_runtime_target})
    add_test(NAME pinned_shared_test COMMAND pinned_shared_test)
  endif()

  # Plan v0.3 P2: the n-gram table read straight from the SSD. The selftest needs only the CPU and a temp file.
  add_executable(ple_reader_test src/ngram/ple_reader_test.cpp)
  target_include_directories(ple_reader_test PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(ple_reader_test PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME ple_reader_selftest COMMAND ple_reader_test --selftest)

  # #3602: the same reader under load - several clients, a tiny row cache, one in-flight slot, injected delays, rows on
  # every page phase, late-writer checks, the reader after a failed read. CPU and a temp file only; 77 = no direct reads here.
  add_executable(ple_reader_stress_test src/ngram/ple_reader_stress_test.cpp)
  target_include_directories(ple_reader_stress_test PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(ple_reader_stress_test PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME ple_reader_stress COMMAND ple_reader_stress_test)
  set_tests_properties(ple_reader_stress PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  # The GPU test runs ON THE TARGET PC. `--selftest` allocates
  # and writes real VRAM, so a machine without a device fails this test rather than skipping it silently -
  # which is correct: an engine that targets one GPU should not report a pass for having no GPU.
  # (Only this tree's own strata-device: where the top project's target of the same name took the name, the
  #  test below would run that binary under this tree's test name - not registered.)
  if(_strata_device_own)
    if(SAGUARO_ENABLE_CUDA)
      add_test(NAME cuda_device_selftest COMMAND ${_strata_device_target} --selftest)
    else()
      add_test(NAME hip_device_selftest COMMAND ${_strata_device_target} --selftest)
    endif()
  endif()

  # ---- P2.S5: the GraphRegistry --------------------------------------------------
  # A .cu because the test needs real kernels to capture; it links `strata_core` and not `strata_kernels`,
  # because what it exercises is the capture machinery and not any kernel in it.
  if(SAGUARO_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/graph_registry_test.cu")
    if(NOT TARGET graph_registry_test)   # (the top project defines this name too - one target per name in one CMake)
      add_executable(graph_registry_test bench/micro/graph_registry_test.cu)
      target_include_directories(graph_registry_test PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(graph_registry_test PRIVATE strata_core ${_strata_gpu_runtime_target})
      add_test(NAME graph_registry_test COMMAND graph_registry_test)
    endif()
  endif()

  # ---- P2.S5's GATE: is a device<->pinned-memory handoff graph-capturable? --------------------
  # The doorbell protocol puts the D2H of `x_f` and the miss list INSIDE G[l] - that is the whole overlap.  The
  # phase doc says to verify this "before building on it", and this project has already lost two rounds to
  # building first (a memory-only spin that DEADLOCKS on Windows, and a `cudaEventRecord` inside a capture that
  # is SILENTLY DROPPED).  It links only cudart: it is about the capture machinery, not about any kernel.
  if(SAGUARO_ENABLE_CUDA AND SAGUARO_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/pinned_capture.cu")
    if(NOT TARGET pinned_capture)   # (the top project defines this name too - one target per name in one CMake)
      add_executable(pinned_capture bench/micro/pinned_capture.cu)
      target_include_directories(pinned_capture PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(pinned_capture PRIVATE ${_strata_gpu_runtime_target})
      add_test(NAME pinned_capture COMMAND pinned_capture)
    endif()
  endif()

  # Tells tests/CMakeLists.txt to add the CUDA-dependent Catch2 target.  It cannot be declared there
  # unconditionally: tests/ is added at the end of this file, but the flag has to be known before it runs.
  if(SAGUARO_ENABLE_CUDA)
    set(SAGUARO_CUDA_TESTS ON)
  endif()
endif()

# ---- strata_kernels_cpu (P2.S3) ----
#
# A SEPARATE LIBRARY from `strata_kernels`, and `/arch:AVX512` is set on the SOURCE rather than on the target
# so that the flag applies only to the TU that needs it.  Both parts matter:
#
#   * the CPU expert kernel uses `_mm256_dpbusd_epi32` (AVX512-VNNI) and `_mm256_multishift_epi64_epi8`
#     (AVX512-VBMI); without the flag MSVC reports undeclared intrinsics and never mentions AVX-512;
#   * a TU compiled WITH `/arch:AVX512` may use AVX-512 in ANY of its code, so the scalar fallback and the
#     test drivers must NOT be in it - otherwise the fallback is not a fallback, it is the same bet with
#     worse opt-out.  `cpu_require_expert_support()` therefore refuses at startup on a CPU without the
#     features, and the fallback exists for tests, exactly as P2.S3 specifies.
# Plan v0.3 P6: speculation components that need no GPU.
add_library(strata_spec STATIC ${SAGUARO_QFN_SRC_SPEC})
target_include_directories(strata_spec PUBLIC include)
# P4 item 1's second unit (PLAN-p4-unit-2; the map's M4): the turbo registry moved out of generate.cpp's file
# scope (R12 - the Turbo struct, the request line's parse, the drop/skip refusals, the g_turbo_* layout globals).
# CPU only: no model, no GPU - the env reads, the stdio refusals and the atomics are the whole of it.
add_library(strata_turbo STATIC ${SAGUARO_QFN_SRC_TURBO})
target_include_directories(strata_turbo PUBLIC include)
# P4 item 1's third unit (PLAN-p4-unit-3; the map's M10, sched/'s first slice): the batch-group policy moved out
# of generate.cpp's main() (R31's pure half - the Options -> batch_groups::Input adapter and the window clamp,
# with the explicit GroupPolicy state struct the moved lambdas' captures became).  CPU only: no model, no GPU -
# the two env reads, the arithmetic and the batch_groups library call are the whole of it.
add_library(strata_sched STATIC ${SAGUARO_QFN_SRC_SCHED})
target_include_directories(strata_sched PUBLIC include)
# The moved body keeps generate.cpp's `#if !defined(SAGUARO_USE_HIP)` line verbatim, so the library must see the
# same SAGUARO_USE_HIP the strata target (generate.cpp) does: the definition rides the GPU runtime target's
# INTERFACE (cmake/hip_backend.cmake:106), so link the same one strata links - when a GPU build.
if(DEFINED _strata_gpu_runtime_target)
  target_link_libraries(strata_sched PRIVATE ${_strata_gpu_runtime_target})
endif()
# P4 item 1's nineteenth unit (PLAN-p4-unit-19; the map's M10 core, R71): the ReadPipeline's read/run moved out of
# generate.cpp's main() (src/sched/read_run.hpp - the engine-private seat beside conv/checkpoint.hpp, unit 10's
# precedent: the CUDA-typed surface behind the engine's compat guards).  Not CPU-only: the moved bodies carry the
# region's ConvSyncScope/device_sync/cudaStreamSynchronize surface and call strata::prefill::Prefill, whose header
# reaches <cuda_runtime.h> - so the file joins the library behind the GPU gate, as strata_mem's did (the same
# GPU include seat and the PUBLIC strata_prefill link its Prefill symbols resolve through), and the Metal strata
# target seats it in cmake/qfn_host_sources.cmake's list.
if(DEFINED _strata_gpu_runtime_target)
  target_sources(strata_sched PRIVATE src/sched/read_run.cpp)
  target_include_directories(strata_sched PUBLIC ${_strata_gpu_include_directories})
  target_link_libraries(strata_sched PUBLIC strata_prefill)
endif()
# P4 item 1's eighth unit (PLAN-p4-unit-8; the map's M2 remainders, R18 + R19): the host-memory telemetry + the
# disk/IO probes moved out of generate.cpp's anonymous namespace (include/saguaro_qfn/platform/host_telemetry.hpp).
# CPU only: no model, no GPU - the /proc and sysfs reads, the two env reads and the stdio are the whole of it.
# ram_note reaches strata::core::memory_source_name (conversation_memory.cpp, compiled into the GPU-gated
# strata_engine), so this is a static archive the CPU build compiles but never links into an executable - only the
# GPU-gated strata target links it, ahead of strata_engine so that symbol resolves there.
add_library(strata_platform STATIC ${SAGUARO_QFN_SRC_PLATFORM})
target_include_directories(strata_platform PUBLIC include)
# launch_blocking keeps generate.cpp's `#if defined(SAGUARO_USE_HIP)` line verbatim, so the library must see the
# same SAGUARO_USE_HIP the strata target does: link the same GPU runtime target strata links - when a GPU build.
if(DEFINED _strata_gpu_runtime_target)
  target_link_libraries(strata_platform PRIVATE ${_strata_gpu_runtime_target})
endif()
# P4 item 1's ninth unit (PLAN-p4-unit-9; the map's R08 + R21's obs half): the batch stall detector + the stall
# report + the adaptive-tier readers moved out of generate.cpp's anonymous namespace
# (include/saguaro_qfn/obs/batch_stall.hpp).  CPU only: no model, no GPU - the clock reads, the env reads and the stdio
# are the whole of it (the map's "host-only", "GPU owed: none").  stall_report reaches strata::platform
# (stage_text / mem_sample / disk_wait_threads, host_telemetry.cpp) and strata::core::progress (inline), so this is
# a static archive the CPU build compiles but never links into an executable - only the GPU-gated strata target
# links it, ahead of strata_platform so those symbols resolve there.  No GPU runtime link: batch_stall.cpp carries
# no SAGUARO_USE_HIP guard (only stall_report's _WIN32 MiniDump arm).  SwapHome stays in generate.cpp - a
# cudaStream_t device type the map's R08 "obs/ + exec/" scopes to exec/, consumed only by resident_stage_swaps.
add_library(strata_obs STATIC ${SAGUARO_QFN_SRC_OBS})
target_include_directories(strata_obs PUBLIC include)
# P4 item 1's eleventh unit (PLAN-p4-unit-11; the map's M11's leaf, R24): the control vector's GGUF loader moved
# out of generate.cpp's main() (a free host function - include/saguaro_qfn/model/control_vectors.hpp).  It needs no GPU
# headers to compile (the host's GGUF file reads are its own); the one strata::kernels::cvec_upload call the moved
# body carries resolves through the strata target's strata_kernels link, exactly as it did in generate.cpp.
add_library(strata_model STATIC ${SAGUARO_QFN_SRC_MODEL})
target_include_directories(strata_model PUBLIC include)
# P4 split's M1 (PLAN-p4-qfn-host-api step 1; the map's config/ leaf): the Options struct (R85) + apply_repeatable
# (R09) + parse_i64_list (R13) + the read-once env helpers (R05) moved out of generate.cpp's anonymous namespace
# (include/saguaro_qfn/config/options.hpp + env.hpp, src/config/options.cpp + env.cpp - the env reads ride the .cpp, the
# map's C5).  CPU only: no model, no GPU - the struct's defaults, the repeatable mapping and the env reads are the
# whole of it (the map's config/ leaf).  strata_config is a static archive the CPU build compiles but never links
# into an executable - only the GPU-gated strata target links it (the strata_platform pattern; the archive is
# self-contained - every callee it reaches is inline in a header - so its link seat is free).  options.hpp reaches
# saguaro_qfn/core/settings_file.hpp, whose JSON reader (strata_fmt/sf_json.h) lives in the top tree's src/ - the same
# crossing the strata target makes above, so the archive takes the path too (PUBLIC: the header is public).
add_library(strata_config STATIC ${SAGUARO_QFN_SRC_CONFIG})
target_include_directories(strata_config PUBLIC include)
target_include_directories(strata_config PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/../../src")
if(SAGUARO_BUILD_TESTS)
  add_executable(arch_defaults_test src/core/arch_defaults_test.cpp src/core/arch_defaults.cpp)
  target_include_directories(arch_defaults_test PRIVATE include)
  add_test(NAME arch_defaults_test COMMAND arch_defaults_test)
  add_executable(grid_pad_test tests/core/grid_pad_test.cpp)
  target_include_directories(grid_pad_test PRIVATE include)
  add_test(NAME grid_pad_test COMMAND grid_pad_test)
  add_executable(uma_cache_test src/core/uma_cache_test.cpp)
  target_include_directories(uma_cache_test PRIVATE include)
  add_test(NAME uma_cache_test COMMAND uma_cache_test)
  add_executable(nv_defaults_test src/core/nv_defaults_test.cpp src/core/nv_defaults.cpp)
  target_include_directories(nv_defaults_test PRIVATE include)
  add_test(NAME nv_defaults_test COMMAND nv_defaults_test)
  add_executable(q8_one_copy_rule_test src/core/q8_one_copy_rule_test.cpp)
  target_include_directories(q8_one_copy_rule_test PRIVATE include)
  add_test(NAME q8_one_copy_rule_test COMMAND q8_one_copy_rule_test)
  add_executable(sm75_series_test src/core/sm75_series_test.cpp)
  target_include_directories(sm75_series_test PRIVATE include)
  add_test(NAME sm75_series_test COMMAND sm75_series_test)
  add_executable(image_arch_test src/core/image_arch_test.cpp)
  target_include_directories(image_arch_test PRIVATE include)
  add_test(NAME image_arch_test COMMAND image_arch_test)
  add_executable(pcie_fast_link_test src/core/pcie_fast_link_test.cpp)
  target_include_directories(pcie_fast_link_test PRIVATE include)
  add_test(NAME pcie_fast_link_test COMMAND pcie_fast_link_test)
  if(NOT TARGET suffix_drafter_test)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(suffix_drafter_test src/spec/suffix_drafter_test.cpp)
    target_link_libraries(suffix_drafter_test PRIVATE strata_spec)
    add_test(NAME suffix_drafter_test COMMAND suffix_drafter_test)
  endif()
  # Strata #9326's copy-ahead gate: the deferred DFlash2 round's decision + this tree's suffix drafter
  # (pure functions, no GPU - include/saguaro_qfn/spec/suffix_copy.hpp)
  add_executable(suffix_copy_test src/spec/suffix_copy_test.cpp)
  target_link_libraries(suffix_copy_test PRIVATE strata_spec)
  add_test(NAME suffix_copy_test COMMAND suffix_copy_test)
  if(NOT TARGET controller_test)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(controller_test src/spec/controller_test.cpp)
    target_link_libraries(controller_test PRIVATE strata_spec)
    add_test(NAME controller_test COMMAND controller_test)
  endif()
  if(NOT TARGET draft_policy_test)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(draft_policy_test src/spec/draft_policy_test.cpp)
    target_link_libraries(draft_policy_test PRIVATE strata_spec)
    add_test(NAME draft_policy_test COMMAND draft_policy_test)
  endif()
  # P4 item 1's first unit (PLAN-p4-unit-1; the map's M8 slice): the drafting glue moved out of generate.cpp's file
  # scope (R04's df2_vram_note, R11's chain_tail / extra_sources_*).  CPU only: no model, no GPU.
  add_executable(draft_glue_test src/spec/draft_glue_test.cpp)
  target_link_libraries(draft_glue_test PRIVATE strata_spec)
  add_test(NAME draft_glue_test COMMAND draft_glue_test)
  # P4 item 1's second unit (PLAN-p4-unit-2; the map's M4): the turbo registry moved out of generate.cpp's file
  # scope (R12).  CPU only: no model, no GPU.
  add_executable(registry_test src/turbo/registry_test.cpp)
  target_link_libraries(registry_test PRIVATE strata_turbo)
  add_test(NAME registry_test COMMAND registry_test)
  # P4 item 1's third unit (PLAN-p4-unit-3; the map's M10, sched/'s first slice): the batch-group policy moved out
  # of generate.cpp's main() (R31's pure half).  CPU only: no model, no GPU.  P4 item 1's fifth unit
  # (PLAN-p4-unit-5; the map's R38): the test builds ExpertPools (strata_kernels_cpu, defined below - the forward
  # target name resolves at generate time) to pin the pool selector's two arms.
  add_executable(group_policy_test src/sched/group_policy_test.cpp)
  target_link_libraries(group_policy_test PRIVATE strata_sched)
  target_link_libraries(group_policy_test PRIVATE strata_kernels_cpu)
  if(DEFINED _strata_gpu_runtime_target)   # (the same SAGUARO_USE_HIP view the library's body compiled with)
    target_link_libraries(group_policy_test PRIVATE ${_strata_gpu_runtime_target})
  endif()
  add_test(NAME group_policy_test COMMAND group_policy_test)
  add_executable(window_plan_test tests/program/window_plan_test.cpp)
  target_link_libraries(window_plan_test PRIVATE strata_spec)
  add_test(NAME window_plan_test COMMAND window_plan_test)
  add_executable(qfn_lookup_test ../../models/qfn/tests/qfn_lookup_test.cpp)   # the model host's copied drafts
  target_link_libraries(qfn_lookup_test PRIVATE strata_spec)
  add_test(NAME qfn_lookup_test COMMAND qfn_lookup_test)
  add_executable(qfn_faults_test ../../models/qfn/tests/qfn_faults_test.cpp)   # ... and who pays for a failure
  target_link_libraries(qfn_faults_test PRIVATE strata_spec)
  add_test(NAME qfn_faults_test COMMAND qfn_faults_test)
  add_executable(spec_start_test src/spec/spec_start_test.cpp)
  target_include_directories(spec_start_test PRIVATE include)
  add_test(NAME spec_start_test COMMAND spec_start_test)
endif()
if(SAGUARO_BUILD_TESTS OR SAGUARO_BUILD_CONVERSATION_TESTS)
  # SAGUARO_NUMA_PLACE's helpers (CPU only): the layer -> node map, the spans, a bound mapping read back
  add_executable(platform_numa_test src/platform/numa_test.cpp src/platform/numa.cpp src/platform/numa_cpus.cpp)
  target_include_directories(platform_numa_test PRIVATE include)
  add_test(NAME platform_numa_test COMMAND platform_numa_test)
  # SAGUARO_PARALLEL_LOAD: a node's CPUs from sysfs, a thread pinned to them (CPU only)
  add_executable(numa_cpus_test src/platform/numa_cpus_test.cpp src/platform/numa_cpus.cpp)
  target_include_directories(numa_cpus_test PRIVATE include)
  add_test(NAME numa_cpus_test COMMAND numa_cpus_test)
  # SAGUARO_NUMA_CARD: the GPU-node bind's helpers and decision (CPU only; the live section reads sysfs and pins one thread)
  add_executable(gpu_numa_test src/platform/gpu_numa_test.cpp src/platform/numa_cpus.cpp)
  target_include_directories(gpu_numa_test PRIVATE include)
  add_test(NAME gpu_numa_test COMMAND gpu_numa_test)
  add_executable(message_boundary_test src/program/message_boundary_test.cpp)
  target_include_directories(message_boundary_test PRIVATE include)
  add_test(NAME message_boundary_test COMMAND message_boundary_test)
  # Strata #9729: the system-prompt root is the end of the run of leading same-role turns (header-only, CPU)
  add_executable(root_boundary_test src/program/root_boundary_test.cpp)
  target_include_directories(root_boundary_test PRIVATE include)
  add_test(NAME root_boundary_test COMMAND root_boundary_test)
  # 1.3.11 fix (#26): a batch admission's prompt read saves the root checkpoint the solo path saves (header-only, CPU)
  add_executable(root_batch_test src/program/root_batch_test.cpp)
  target_include_directories(root_batch_test PRIVATE include)
  add_test(NAME root_batch_test COMMAND root_batch_test)
  add_executable(slot_grid_test src/program/slot_grid_test.cpp)
  target_include_directories(slot_grid_test PRIVATE include)
  add_test(NAME slot_grid_test COMMAND slot_grid_test)
  # U5b: the one progress figure of a read on a layer split (header-only, CPU): the cards' out-of-order host
  # points, the figure never going back, two reads beside each other
  add_executable(read_progress_test src/program/read_progress_test.cpp)
  target_include_directories(read_progress_test PRIVATE include)
  add_test(NAME read_progress_test COMMAND read_progress_test)
  # a layer split's ring override and the lend slots sized with it: the RAM copy must keep every borrowed slot (CPU)
  add_executable(split_ring_test src/program/split_ring_test.cpp)
  target_include_directories(split_ring_test PRIVATE include)
  add_test(NAME split_ring_test COMMAND split_ring_test)
  # the serve loop's conversation-cache retention policy (header-only, no library to link)
  if(NOT TARGET conv_cache_test)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(conv_cache_test src/program/conv_cache_test.cpp)
    target_include_directories(conv_cache_test PRIVATE include)
    add_test(NAME conv_cache_test COMMAND conv_cache_test)
  endif()
  # #28: exit(1) under a ticking VramLive beat stops the beat before the statics are destroyed (header-only, CPU; the
  # field SIGABRT was the beat's fn assigning into the destroyed VramLive's string vector after a failed save's exit)
  add_executable(vram_live_exit_test src/program/vram_live_exit_test.cpp)
  target_include_directories(vram_live_exit_test PRIVATE include)
  target_link_libraries(vram_live_exit_test PRIVATE Threads::Threads)
  add_test(NAME vram_live_exit_test COMMAND vram_live_exit_test)
  set_tests_properties(vram_live_exit_test PROPERTIES TIMEOUT 60)
  # #28: every stage-0 snapshot call site in park_body/unpark runs under an OnDevice for its stage (source
  # test, CPU: reads generate.cpp; the device is not mockable - the snapshot copies call the CUDA runtime)
  add_executable(park_stage0_device_test src/program/park_stage0_device_test.cpp)
  target_include_directories(park_stage0_device_test PRIVATE include)
  target_compile_definitions(park_stage0_device_test PRIVATE
    SAGUARO_GENERATE_CPP="${CMAKE_CURRENT_SOURCE_DIR}/src/program/generate.cpp")
  add_test(NAME park_stage0_device_test COMMAND park_stage0_device_test)
  # which window-size graph is freed when the next one does not fit (#3702; header-only, CPU)
  add_executable(window_evict_test src/core/window_evict_test.cpp)
  target_include_directories(window_evict_test PRIVATE include)
  add_test(NAME window_evict_test COMMAND window_evict_test)
  # the graph variant a verify window serves by is the one decided at its launch, not the live residency read
  # (#9342, Strata PR 9342; header-only, CPU)
  add_executable(window_graph_test src/core/window_graph_test.cpp)
  target_include_directories(window_graph_test PRIVATE include)
  add_test(NAME window_graph_test COMMAND window_graph_test)
  # which path computes the draft layer's prompt K/V, and SAGUARO_SPLIT_MTP_BATCH's parsing (header-only, CPU)
  add_executable(draft_kv_plan_test src/program/draft_kv_plan_test.cpp)
  target_include_directories(draft_kv_plan_test PRIVATE include)
  add_test(NAME draft_kv_plan_test COMMAND draft_kv_plan_test)
  # p3-evict-ple-pagecache: the PLE rows (MEM-7 rank 4) and the weight files' page cache (rank 2) as
  # Evictables - the releasable arithmetic and the DONTNEED ranges over a fake platform hook, and the
  # registry's add_to over the Broker (CPU; no GPU, no model, no engine).  The include dirs: the
  # adapter's own directory + the top's include/ for the generated tuning table the ranks are read
  # from (runtime/mem/include is directory-scoped above); the platform layer (posix_fadvise/mincore on
  # Linux) is compiled with it, no engine involved.
  add_executable(evict_ple_cache_test src/program/evict_ple_cache_test.cpp src/program/evict_ple_cache.cpp)
  target_include_directories(evict_ple_cache_test PRIVATE src/program "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
  add_test(NAME evict_ple_cache_test COMMAND evict_ple_cache_test)
  # the MTP draft layer's prefill elision plan (QEngine's MTPB_KV + MTP_1ROW): which rows get K/V, prefill K/V-only,
  # the full layer one row at a time (header-only, CPU; MtpDrafter::first_needed and Prefill::draft_kv call it)
  add_executable(mtp_prefill_elision_test src/core/mtp_prefill_elision_test.cpp)
  target_include_directories(mtp_prefill_elision_test PRIVATE include)
  add_test(NAME mtp_prefill_elision_test COMMAND mtp_prefill_elision_test)
  # #31: the drafter's prompt pass never replays a graph through a host-copy alias a prefix remap moved
  # (mtp_prefill_pass.hpp; header-only, CPU, a fake prefix-mode pool on the real HostGate)
  add_executable(mtp_prefill_pass_test tests/core/mtp_prefill_pass_test.cpp)
  target_include_directories(mtp_prefill_pass_test PRIVATE include)
  add_test(NAME mtp_prefill_pass_test COMMAND mtp_prefill_pass_test)
  # coupled draft sampling's counter and penalty-ring arithmetic (header-only, CPU)
  add_executable(coupled_draft_test src/core/coupled_draft_test.cpp)
  target_include_directories(coupled_draft_test PRIVATE include)
  add_test(NAME coupled_draft_test COMMAND coupled_draft_test)
  # probabilistic draft acceptance (core/spec_prob.hpp): rejection sampling preserves p - chi-square over 2M trials per case (CPU)
  add_executable(spec_prob_test src/core/spec_prob_test.cpp)
  target_include_directories(spec_prob_test PRIVATE include)
  add_test(NAME spec_prob_test COMMAND spec_prob_test)
  # the one temperature table (core/verify_method.hpp): the method by temperature, and greedy drafting on/off
  # token-identical on a fixture (header-only, CPU)
  add_executable(verify_method_test src/core/verify_method_test.cpp)
  target_include_directories(verify_method_test PRIVATE include)
  add_test(NAME verify_method_test COMMAND verify_method_test)
  # the per-card window cap of --draft dflash2 (header-only, CPU)
  add_executable(draft_cap_test src/core/draft_cap_test.cpp)
  target_include_directories(draft_cap_test PRIVATE include)
  add_test(NAME draft_cap_test COMMAND draft_cap_test)
  # the f32 -> bf16 rounding against ggml's, NaN included, over every f32 bit pattern (header-only, CPU)
  add_executable(bf16_bits_test src/kernels/bf16_bits_test.cpp)
  target_include_directories(bf16_bits_test PRIVATE include)
  add_test(NAME bf16_bits_test COMMAND bf16_bits_test)
  # the conv+SiLU expressions gdn_conv_fuse.cu shares with its epilogue, against transcriptions of the
  # standalone kernels: tap order, slide direction, double-precision silu (header-only, CPU)
  add_executable(gdn_conv_fuse_test src/kernels/gdn_conv_fuse_test.cpp)
  target_include_directories(gdn_conv_fuse_test PRIVATE include)
  add_test(NAME gdn_conv_fuse_test COMMAND gdn_conv_fuse_test)
  # the Q8_0 batched-row IL arithmetic against the exact per-row walk, per column 2..8 (header-only, CPU) - SAGUARO_SM61_Q8IL
  add_executable(q8il_rows_test src/kernels/q8il_rows_test.cpp)
  target_include_directories(q8il_rows_test PRIVATE include)
  add_test(NAME q8il_rows_test COMMAND q8il_rows_test)
  # the Pascal packed kernel's per-32 order against the exact kernels' walk - the SAGUARO_SM61_Q8IL not-token-
  # identical fact, q8_sm60.cuh:20-22's claim pinned numerically (header-only, CPU)
  add_executable(q8sm60_order_test src/kernels/q8sm60_order_test.cpp)
  target_include_directories(q8sm60_order_test PRIVATE include)
  add_test(NAME q8sm60_order_test COMMAND q8sm60_order_test)
  # the Pascal dp4a tiles' expert table is a kernel parameter carried BY VALUE (issue #13: the dp4a branch used to
  # hand tile_kernel the address of the prompt path's HOST WeightTab, which the device then dereferenced).  What the
  # launch holds, pinned on CPU - header-only, no CUDA, no device (header-only, CPU)
  add_executable(dp4a_tab_test src/kernels/dp4a_tab_test.cpp)
  target_include_directories(dp4a_tab_test PRIVATE include)
  add_test(NAME dp4a_tab_test COMMAND dp4a_tab_test)
  # the IL path's one-copy decline rule (#15): Q8_0 only, a registered planes key only (header-only, CPU)
  add_executable(q8il_one_copy_select_test src/kernels/q8il_one_copy_select_test.cpp)
  target_include_directories(q8il_one_copy_select_test PRIVATE include)
  add_test(NAME q8il_one_copy_select_test COMMAND q8il_one_copy_select_test)
  # the arch kernel map (arch-nv-gating step 4): the IL tables and lookup native_mmvq.cu launches with, printed and
  # pinned per architecture without a card (mmvq_il_table.hpp + nv_defaults.cpp; header-only, CPU)
  add_executable(arch_kernel_map_test src/kernels/arch_kernel_map_test.cpp src/core/nv_defaults.cpp)
  target_include_directories(arch_kernel_map_test PRIVATE include)
  add_test(NAME arch_kernel_map_test COMMAND arch_kernel_map_test)
  # the kernel registry (PLAN-p6-kernel-registry, P6 item 3): the capability-class pick - which kernel variant a
  # card's class gets, the unknown-card portable fallback - pinned without a card against the engine's own lookups
  # (kernel_registry_generated.hpp + mmvq_il_table.hpp's arch_allowed + nv/arch_defaults + gfx_arch.hpp; CPU)
  add_executable(kernel_registry_test src/kernels/kernel_registry_test.cpp src/core/nv_defaults.cpp
                                                          src/core/arch_defaults.cpp)
  target_include_directories(kernel_registry_test PRIVATE include)
  add_test(NAME kernel_registry_test COMMAND kernel_registry_test)
  # the batch window's row layout (a slot's group of proposed rows, the layer split's hand-off capacity; header-only, CPU)
  add_executable(batch_rows_test tests/core/batch_rows_test.cpp)
  target_include_directories(batch_rows_test PRIVATE include)
  add_test(NAME batch_rows_test COMMAND batch_rows_test)
  # #879: the non-finite guard's host half - the kernel's per-row flags read into the mask, the first flagged row,
  # its position (header-only, CPU)
  add_executable(nonfinite_scan_test tests/core/nonfinite_scan_test.cpp)
  target_include_directories(nonfinite_scan_test PRIVATE include)
  add_test(NAME nonfinite_scan_test COMMAND nonfinite_scan_test)
  # Strata #9485: the sampler's greedy normalization - T=0, NaN and subnormal temperatures are greedy, above
  # kSampleTempFloor the decision is unchanged (header-only, CPU; the kernel's argmax is sampler_parity's fixture 19)
  add_executable(sampler_greedy_temp_test tests/core/sampler_greedy_temp_test.cpp)
  target_include_directories(sampler_greedy_temp_test PRIVATE include)
  add_test(NAME sampler_greedy_temp_test COMMAND sampler_greedy_temp_test)
  # the shared host sampler (host_sampler.hpp, the Metal engine's): its fast RowSampler against the kernels' mirror -
  # penalties, logit_bias, NaN, +-inf, ties, top_k/top_p/min_p, greedy and Gumbel (header-only, CPU)
  add_executable(host_sampler_test tests/core/host_sampler_test.cpp)
  target_include_directories(host_sampler_test PRIVATE include)
  add_test(NAME host_sampler_test COMMAND host_sampler_test)
  # batch-logit-bias: a batch slot's logit_bias - the slot key's 1024 bound and id validation, the row decision both
  # backends' batch samplers ask (an unbiased greedy row keeps the window's pick), the bias before the penalties
  # (header-only, CPU)
  add_executable(slot_logit_bias_test tests/core/slot_logit_bias_test.cpp)
  target_include_directories(slot_logit_bias_test PRIVATE include)
  add_test(NAME slot_logit_bias_test COMMAND slot_logit_bias_test)
  # the serve watchdog's decision (progress.hpp's WatchdogState: the quiet limit, the file tier's allowance #1407,
  # a blocking step's allowance; header-only, CPU)
  add_executable(watchdog_test tests/core/watchdog_test.cpp)
  target_include_directories(watchdog_test PRIVATE include)
  add_test(NAME watchdog_test COMMAND watchdog_test)
  # ckpt-commit-event: the deferred commit's completion event rides a watch stream no capture claims - the ordering
  # and the admission's capture-legality under both readings of HIP's rule, over a model of the runtime (CPU, no device)
  add_executable(commit_watch_test tests/core/commit_watch_test.cpp)
  target_include_directories(commit_watch_test PRIVATE include)
  add_test(NAME commit_watch_test COMMAND commit_watch_test)
  # opus-capture-fix2: a kept idle slot's trim restarts its K/V residency - the streamed map's resolve over a slot pool
  # whose mapped page slots follow the grows and trims, replaying the 1.3.7 mortar soak's turns (CPU, no device)
  add_executable(slot_residency_test tests/core/slot_residency_test.cpp)
  target_include_directories(slot_residency_test PRIVATE include)
  add_test(NAME slot_residency_test COMMAND slot_residency_test)
  # qe2 idea 9: the async log - the bounded line queue (order, the cut, drop-oldest with its count) and the whole
  # --serve path with a pipe for the journal: a stalled reader drops lines instead of stalling a step (CPU, threads)
  add_executable(async_log_test tests/core/async_log_test.cpp)
  target_include_directories(async_log_test PRIVATE include)
  target_link_libraries(async_log_test PRIVATE Threads::Threads)
  add_test(NAME async_log_test COMMAND async_log_test)
  # how many pipelined slot groups --batch runs with: the 0.1.41 default, and --batch-mtp keeping it serial (header-only, CPU)
  add_executable(batch_groups_test src/program/batch_groups_test.cpp)
  target_include_directories(batch_groups_test PRIVATE include)
  add_test(NAME batch_groups_test COMMAND batch_groups_test)
  # the VLEND / VRECLAIM pause: a pending step reaches the pause in a piped decode loop, holds CUDA0, steps once quiet (header-only, CPU)
  add_executable(vlen_pause_test src/program/vlen_pause_test.cpp)
  target_include_directories(vlen_pause_test PRIVATE include)
  add_test(NAME vlen_pause_test COMMAND vlen_pause_test)
  # review 4b: a pending lend pre-empts a long read at its next piece boundary - the VLENT lands within one piece (header-only, CPU)
  add_executable(vlen_preempt_test src/program/vlen_preempt_test.cpp)
  target_include_directories(vlen_preempt_test PRIVATE include)
  add_test(NAME vlen_preempt_test COMMAND vlen_preempt_test)
  # p3-vision-loan-engine steps 1-2: the vision loan as a Broker loan - VLEND lends (in flight the loan is not
  # reclaimable: a K/V growth waits for the encode, MEM-5's exception, D-031), the encode's end reclaims (no loan
  # between encodes), VOVER is absorbed like foreign pressure (MEM-13, MEM-9) with the one vision.loan_overrun line.
  # The glue over a real Broker with fake evictables and fake free bytes (the broker_test pattern; the compiled
  # give-way table the ranks read from is the top tree's include/, the same crossing evict_conversations_test's):
  add_executable(vlen_loan_test src/program/vlen_loan_test.cpp)
  target_include_directories(vlen_loan_test PRIVATE include
                         "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
  add_test(NAME vlen_loan_test COMMAND vlen_loan_test)
  # SAGUARO_FAST_LANE: a short read's rows in the group windows, kept whole, the first token from its last row (header-only, CPU)
  add_executable(fast_lane_test src/program/fast_lane_test.cpp)
  target_link_libraries(fast_lane_test PRIVATE strata_spec)
  add_test(NAME fast_lane_test COMMAND fast_lane_test)
  # SAGUARO_PRIORITY_READS: while a high reads or decodes a lower read runs in the gaps (smaller chunk, high-protected
  # decode share) and pauses keeping what it read when a high arrives; a min share keeps a low read from starving (header-only, CPU)
  add_executable(priority_reads_test src/program/priority_reads_test.cpp)
  target_include_directories(priority_reads_test PRIVATE include)
  add_test(NAME priority_reads_test COMMAND priority_reads_test)
  # P125j: where a mid-chunk STOP pauses (the last layer pass never does, the short last chunk keeps its count,
  # a one-layer stage has no between), which run goes on with the saved rows (the whole-chunk check at the run's
  # own c0, a cross-run continuation at c0 0, a relayout's different C), the rows' byte count (saturates) (header-only, CPU)
  add_executable(layer_pause_test src/program/layer_pause_test.cpp)
  target_include_directories(layer_pause_test PRIVATE include)
  add_test(NAME layer_pause_test COMMAND layer_pause_test)
  # layer-pause-reuse-zero: a BSTOP on a read into a slot ends it at a chunk boundary and the slot keeps every token
  # read - a cut at any chunk end, a stop after the last chunk, a resumed leg cut again (header-only, CPU)
  add_executable(read_stop_test src/program/read_stop_test.cpp)
  target_include_directories(read_stop_test PRIVATE include)
  add_test(NAME read_stop_test COMMAND read_stop_test)
  # SAGUARO_READ_TURNS: a prompt read and the answers take turns where the slots wait for reads (header-only, CPU)
  add_executable(read_turns_test src/program/read_turns_test.cpp)
  target_include_directories(read_turns_test PRIVATE include)
  add_test(NAME read_turns_test COMMAND read_turns_test)
  # kept-read-plan-141: a read kept in its slot at a stop goes on with the SAME chunk plan - the keep carries the
  # segment's PromptPlan, the slot's own kept state picks it up, run() validates it and reads on in its chunks
  # (header-only, CPU; the plan rule is pipe_auto's real one)
  add_executable(kept_read_plan_test src/program/kept_read_plan_test.cpp)
  target_include_directories(kept_read_plan_test PRIVATE include)
  add_test(NAME kept_read_plan_test COMMAND kept_read_plan_test)
  # which --batch slot conversation --session-dir saves before the slot is overwritten (header-only, CPU)
  add_executable(slot_persist_test src/program/slot_persist_test.cpp)
  target_include_directories(slot_persist_test PRIVATE include)
  add_test(NAME slot_persist_test COMMAND slot_persist_test)
  # --session-dir-gib's value: "auto" its own, 0 off (no saves to disk), else the cap in GiB (header-only, CPU)
  add_executable(session_opts_test src/program/session_opts_test.cpp)
  target_include_directories(session_opts_test PRIVATE include)
  add_test(NAME session_opts_test COMMAND session_opts_test)
  add_executable(slot_idle_test src/program/slot_idle_test.cpp)
  target_include_directories(slot_idle_test PRIVATE include)
  add_test(NAME slot_idle_test COMMAND slot_idle_test)
  # qe1: the pressure-adaptive idle reclaim's decision - the fast wait (SAGUARO_ELASTIC_IDLE_FAST_S) while another
  # conversation decodes and the expert cache is short of slots, the timer else, never the moving slot; the last
  # section is the qe1 x qe4 shape (the give-way's park bar at 0, header-only, CPU)
  add_executable(idle_reclaim_test src/program/idle_reclaim_test.cpp)
  target_include_directories(idle_reclaim_test PRIVATE include)
  add_test(NAME idle_reclaim_test COMMAND idle_reclaim_test)
  # q1-rc3-fixes: which idle conversation's VRAM gives way before a VRAM refusal, the admission's own slot
  # included (one owner per conversation's K/V; header-only, CPU)
  add_executable(vram_park_pick_test src/program/vram_park_pick_test.cpp)
  target_include_directories(vram_park_pick_test PRIVATE include)
  add_test(NAME vram_park_pick_test COMMAND vram_park_pick_test)
  # hang-2111 follow-up 1: the host K/V give-way picks another victim or waits while a request that will
  # need host room right after is queued for the conversation (header-only, CPU)
  add_executable(host_give_wait_test src/program/host_give_wait_test.cpp)
  target_include_directories(host_give_wait_test PRIVATE include)
  add_test(NAME host_give_wait_test COMMAND host_give_wait_test)
  # what gives way, and in which order, before an admission is refused for memory (header-only, CPU)
  add_executable(admit_room_test src/program/admit_room_test.cpp)
  target_include_directories(admit_room_test PRIVATE include)
  add_test(NAME admit_room_test COMMAND admit_room_test)
  # p3-evict-conversations: the conversations' evictables - MEM-7's ranks (1)/(3)/(6) as the adapter the three
  # reclaim lambdas decide through (the ranks read from the compiled table, never retyped): the recent_s rank
  # split, write-before-drop, never an active or reading slot, and the return-after-give counter (one .cpp, CPU)
  add_executable(evict_conversations_test src/program/evict_conversations_test.cpp
                 src/program/evict_conversations.cpp)
  target_include_directories(evict_conversations_test PRIVATE include
                         "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
  add_test(NAME evict_conversations_test COMMAND evict_conversations_test)
  # 1.3.11 (grow-or-wait-1311): the grow-short decision - a RAM/VRAM short is a wait, `length` keeps its end,
  # and the one case a wait can never answer (RAM give-way exhausted, nothing else holding memory, nothing
  # produced) ends with the clear error before any output (header-only, CPU)
  add_executable(grow_wait_test src/program/grow_wait_test.cpp)
  target_include_directories(grow_wait_test PRIVATE include)
  add_test(NAME grow_wait_test COMMAND grow_wait_test)
  # PLAN-no-hard-stalls step 2: the batch stall detector's policy - the bar's parsing and the one-line-per-stall
  # decision (header-only, CPU)
  if(NOT TARGET stall_watch_test)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(stall_watch_test src/program/stall_watch_test.cpp)
    target_include_directories(stall_watch_test PRIVATE include)
    add_test(NAME stall_watch_test COMMAND stall_watch_test)
  endif()
  # 1.3.5 (eidle-nonblocking): the elastic-idle save's decisions - the fast wait's default off (the timer alone)
  # and the room check (no host room for the capture: KEEP the slot, never a direct-to-disk write) (header-only, CPU)
  add_executable(eidle_park_test src/program/eidle_park_test.cpp)
  target_include_directories(eidle_park_test PRIVATE include)
  add_test(NAME eidle_park_test COMMAND eidle_park_test)
  # bl33 --repeatable (level 1): the overrides and the refusals, each naming the flag it refuses (header-only, CPU)
  add_executable(repeatable_test src/program/repeatable_test.cpp)
  target_include_directories(repeatable_test PRIVATE include)
  add_test(NAME repeatable_test COMMAND repeatable_test)
  # P125v: which idle slot a batch admission beside the decoding slots takes its prefix from (header-only, CPU)
  add_executable(admit_reuse_test src/program/admit_reuse_test.cpp)
  target_include_directories(admit_reuse_test PRIVATE include)
  add_test(NAME admit_reuse_test COMMAND admit_reuse_test)
  # PLAN-solo-loop-removal step 2 / GitHub #35: the admission queue's take - a picture admission's line stays queued
  # (header-only, CPU)
  add_executable(admit_queue_test src/program/admit_queue_test.cpp)
  target_include_directories(admit_queue_test PRIVATE include)
  add_test(NAME admit_queue_test COMMAND admit_queue_test)
  # GitHub #36: what a state a slot holds owes a picture request (place and key), and the slot admission's decision
  # built on it (header-only, CPU)
  add_executable(admit_pics_test src/program/admit_pics_test.cpp)
  target_include_directories(admit_pics_test PRIVATE include)
  add_test(NAME admit_pics_test COMMAND admit_pics_test)
  # PLAN-pr-35-37 step 4: a text request takes exactly the decisions it took before GitHub #36 (old rule vs new
  # rule with empty picture keys; header-only, CPU)
  add_executable(admit_text_parity_test src/program/admit_text_parity_test.cpp)
  target_include_directories(admit_text_parity_test PRIVATE include)
  add_test(NAME admit_text_parity_test COMMAND admit_text_parity_test)
  # P5 item 5: the engine's continuation identity and placement - a request's conversation by prefix + the
  # server's hint, its mode (continue/branch/new), and the slot it takes (header-only, CPU)
  add_executable(conv_identity_test src/program/conv_identity_test.cpp)
  target_include_directories(conv_identity_test PRIVATE include)
  add_test(NAME conv_identity_test COMMAND conv_identity_test)
  # batch-primary-device: --batch's slot paths select stage 0's card through the one eslot_dev helper, and it
  # selects the primary (SAGUARO_PRIMARY_DEVICE) - a source test, CPU: reads generate.cpp; the device is not
  # mockable (the slot copies call the CUDA runtime directly, generate.cpp is one main)
  add_executable(batch_primary_device_test src/program/batch_primary_device_test.cpp)
  target_include_directories(batch_primary_device_test PRIVATE include)
  target_compile_definitions(batch_primary_device_test PRIVATE
    SAGUARO_GENERATE_CPP="${CMAKE_CURRENT_SOURCE_DIR}/src/program/generate.cpp")
  add_test(NAME batch_primary_device_test COMMAND batch_primary_device_test)
endif()

add_library(strata_kernels_cpu STATIC src/kernels/cpu/expert.cpp src/kernels/cpu/pool.cpp
            src/kernels/cpu/expert_layout.cpp src/kernels/cpu/q2_avx2.cpp src/kernels/cpu/hadamard.cpp)
target_include_directories(strata_kernels_cpu PUBLIC include)
# Plan v0.3 P6: only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
# and the engine picks the kernels at run time (cpu_avx512_ok).
if(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  # clang-cl takes MSVC's spelling but, unlike cl, checks intrinsics against the enabled features: /arch:AVX512
  # leaves VNNI / VBMI (and F16C / FMA) off, so name them through /clang: as the GCC branch does.
  set_source_files_properties(src/kernels/cpu/expert.cpp PROPERTIES COMPILE_OPTIONS
                              "/arch:AVX512;/clang:-mavx512vnni;/clang:-mavx512vbmi;/clang:-mf16c;/clang:-mfma")
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/clang:-mfma;/clang:-mf16c")
elseif(MSVC)
  set_source_files_properties(src/kernels/cpu/expert.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
  # GCC/Clang spell it differently, and `-mavx512vnni` alone is not enough: VBMI is a separate feature bit.
  set_source_files_properties(src/kernels/cpu/expert.cpp
                              PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
endif()
# AVX-VNNI (Alder Lake, Sapphire Rapids and later): the AVX-2 expert kernels' vpdpwssd / vpdpbusd copies (q2_avx2.cpp,
# iq_avx2.cpp; *_rows.inl), taken at run time where cpu_avxvnni_ok().  GCC and Clang compile only those functions with
# target("avxvnni") - never -mavxvnni on a file, which would let the compiler use it anywhere - and MSVC takes the
# intrinsics under /arch:AVX2.  A compiler without them (GCC < 11, Clang < 12) builds the files without the copies.
include(CheckCXXSourceCompiles)
if(MSVC)
  set(CMAKE_REQUIRED_FLAGS "/arch:AVX2")
else()
  set(CMAKE_REQUIRED_FLAGS "-mavx2 -mfma -mf16c")
endif()
check_cxx_source_compiles([=[
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avxvnni")))
#endif
static __m256i dots(__m256i a, __m256i b) { return _mm256_dpbusd_avx_epi32(_mm256_dpwssd_avx_epi32(a, a, b), a, b); }
int main() {
    volatile int x = 1;
    return _mm256_extract_epi32(dots(_mm256_set1_epi32(x), _mm256_set1_epi32(x)), 0) == 0;
}
]=] SAGUARO_HAVE_AVXVNNI_INTRINSICS)
unset(CMAKE_REQUIRED_FLAGS)
if(SAGUARO_HAVE_AVXVNNI_INTRINSICS)
  set(_strata_avxvnni SAGUARO_AVXVNNI=1)
else()
  set(_strata_avxvnni SAGUARO_AVXVNNI=0)
endif()
set_property(SOURCE src/kernels/cpu/q2_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS ${_strata_avxvnni})
find_package(Threads REQUIRED)
target_link_libraries(strata_kernels_cpu PUBLIC Threads::Threads)

# kernel-names-143 step 3: no strong symbol defined twice between the GPU
# kernel library and its CPU twin (strata_engine links both; the CPU side
# already lives in strata::kernels::cpu).  Same script as the top build's
# kernel_symbol_duplicates test; ELF nm output only.
if(SAGUARO_BUILD_TESTS AND TARGET strata_kernels AND UNIX AND NOT APPLE)
  find_program(SAGUARO_KERNEL_DUP_PYTHON3 python3)
  if(SAGUARO_KERNEL_DUP_PYTHON3)
    add_test(NAME kernel_symbol_duplicates
             COMMAND ${SAGUARO_KERNEL_DUP_PYTHON3}
                     ${CMAKE_CURRENT_SOURCE_DIR}/../../tools/kernel_symbol_dup.py
                     $<TARGET_FILE:strata_kernels> $<TARGET_FILE:strata_kernels_cpu>)
  endif()
endif()

# ---- plan v0.3 P6: the i-quant models' CPU experts (IQ2_XS / IQ3_XXS files) ----
#
# The CPU computes a native expert with ggml-cpu's own dot products (`ggml_get_type_traits_cpu`), so an IQ
# weight means exactly what it means in llama.cpp.  ggml is built static from a llama.cpp checkout: a local one
# with -DSAGUARO_GGML_DIR=..., otherwise the pinned upstream commit (third_party/ggml/VERSION.txt).
set(SAGUARO_GGML_DIR "" CACHE PATH "llama.cpp checkout to take ggml from (empty: fetch the pinned commit)")
if(SAGUARO_PREFILL_MMQ AND NOT SAGUARO_NATIVE_EXPERTS)
  message(FATAL_ERROR "SAGUARO_PREFILL_MMQ requires SAGUARO_NATIVE_EXPERTS=ON for GGML sources")
endif()
if(SAGUARO_ORCA_Q4KS_MMQ AND NOT SAGUARO_NATIVE_EXPERTS)
  message(FATAL_ERROR "SAGUARO_ORCA_Q4KS_MMQ requires SAGUARO_NATIVE_EXPERTS=ON for GGML sources")
endif()
if(SAGUARO_NATIVE_EXPERTS)
  enable_language(C)
  if(TARGET ggml-base)
    # (One CMake (PLAN-migration P1.3): the top project added this same checkout's ggml already, with its
    #  own GGML_* flags - GGML_NATIVE as the top build has it, not this tree's ISA-floor set below - so one
    #  ggml serves both trees, configured once.  The floor still reaches this tree's own CPU kernels through
    #  SAGUARO_ISA_FLOOR; the ggml-cpu library itself is the top build's (the ExternalProject's own ggml-cpu
    #  carried this tree's floor flags - REPORT-p1-one-cmake.md carries the difference for the G1/G3 gate).
    #  Standalone (no top project): this tree's ggml, with its flags, as always.)
  else()
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(GGML_STATIC ON CACHE BOOL "" FORCE)
    set(GGML_CUDA OFF CACHE BOOL "" FORCE)
    set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
    set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
    set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    if(SAGUARO_PORTABLE)
      set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
      foreach(_f GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2)
        set(${_f} ON CACHE BOOL "" FORCE)
      endforeach()
    elseif(SAGUARO_ISA_FLOOR)
      # the experimental older-CPU build (SAGUARO_ISA_FLOOR above): one ggml-cpu for the floor, ggml's "sandybridge"
      # feature set (SSE4.2 + AVX) or SSE4.2 alone - not the build host's, which may be newer than the PC it runs on.
      # From the Strata_Dirigo fork (rwkeyes).  ggml's defaults turn the rest on when GGML_NATIVE is off: all off here.
      set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
      set(GGML_CPU_ALL_VARIANTS OFF CACHE BOOL "" FORCE)
      set(GGML_SSE42 ON CACHE BOOL "" FORCE)
      if(SAGUARO_ISA_FLOOR STREQUAL "avx")
        set(GGML_AVX ON CACHE BOOL "" FORCE)
      else()
        set(GGML_AVX OFF CACHE BOOL "" FORCE)
      endif()
      foreach(_f GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2 GGML_AVX_VNNI GGML_AVX512 GGML_AVX512_VBMI GGML_AVX512_VNNI
                 GGML_AVX512_BF16 GGML_AMX_TILE GGML_AMX_INT8 GGML_AMX_BF16)
        set(${_f} OFF CACHE BOOL "" FORCE)
      endforeach()
    else()
      set(GGML_NATIVE ON CACHE BOOL "" FORCE)
    endif()
    if(SAGUARO_GGML_DIR)
      add_subdirectory(${SAGUARO_GGML_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
    else()
      include(FetchContent)
      FetchContent_Declare(strata_llamacpp
        GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
        GIT_TAG 3cf03257f219afbe7334045ff7c6a06ac68c627d
        GIT_SHALLOW FALSE)
      FetchContent_GetProperties(strata_llamacpp)
      if(NOT strata_llamacpp_POPULATED)
        FetchContent_Populate(strata_llamacpp)
      endif()
      add_subdirectory(${strata_llamacpp_SOURCE_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
    endif()
  endif()
  # part of strata_kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
  # one-pass static linking has no cycle to resolve)
  target_sources(strata_kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp src/kernels/cpu/iq_avx512.cpp
                                           src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/kq_avx2.cpp
                                           src/kernels/cpu/kq_avx1.cpp src/kernels/cpu/q2_avx1.cpp src/kernels/cpu/iq_avx1.cpp
                                           src/kernels/cpu/nvfp4_avx512.cpp src/kernels/cpu/nvfp4_avx2.cpp
                                           src/kernels/cpu/tq_cpu.cpp src/kernels/cpu/tq_avx2.cpp src/kernels/cpu/tq_avx512.cpp)
  target_include_directories(strata_kernels_cpu PRIVATE third_party/ggml)
  if(MSVC)
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp src/kernels/cpu/nvfp4_avx512.cpp
                                PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/kernels/cpu/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/kernels/cpu/tq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/kernels/cpu/tq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    # the router lookahead's AVX1 dot (older CPUs; called behind cpu_avx1_ok): no FMA, no 256-bit integer ops
    set_source_files_properties(src/kernels/cpu/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
    # the older CPUs' Q2_0 rows and activation quantizer (q2_avx1.cpp, issue #1699): 128-bit integer lanes,
    # no FMA/F16C, its own #error guard; called only behind cpu_avx1_ok() && !cpu_avx2_ok()
    set_source_files_properties(src/kernels/cpu/q2_avx1.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
    # the older CPUs' i-quant expert rows (iq_avx1.hpp): 128-bit SSSE3/SSE2 integer, SSE2 float, no FMA/F16C
    set_source_files_properties(src/kernels/cpu/iq_avx1.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
  else()
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp src/kernels/cpu/nvfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx512vpopcntdq;-mbmi2;-mf16c;-mfma")
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(src/kernels/cpu/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    # the trellis kernels: AVX2 + FMA, and AVX-512 F/BW/VL/VBMI/VNNI (exactly what cpu_avx512_ok() checks)
    set_source_files_properties(src/kernels/cpu/tq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(src/kernels/cpu/tq_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vnni;-mavx512vbmi;-mavx2;-mfma;-mf16c")
    # the router dot and the Q4_K/Q5_1/Q8_0 expert rows for AVX-only CPUs: no AVX2/FMA/F16C may leak in
    set_source_files_properties(src/kernels/cpu/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS
                                "-msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c")
    # the older CPUs' Q2_0 rows and activation quantizer (q2_avx1.cpp, issue #1699): SSE4.2 + AVX with
    # AVX2/FMA/F16C explicitly off, so a -march=native build host cannot leak AVX2 code into the file that
    # runs on a Sandy Bridge Xeon
    set_source_files_properties(src/kernels/cpu/q2_avx1.cpp PROPERTIES COMPILE_OPTIONS
                                "-msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c")
    # the older CPUs' i-quant expert rows (iq_avx1.hpp): SSE4.2 + AVX with AVX2/FMA/F16C explicitly off, so a
    # -march=native build host cannot leak AVX2 code into the file that runs on a Sandy Bridge Xeon
    set_source_files_properties(src/kernels/cpu/iq_avx1.cpp PROPERTIES COMPILE_OPTIONS
                                "-msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c")
  endif()
  set_property(SOURCE src/kernels/cpu/iq_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS ${_strata_avxvnni})
  if(SAGUARO_ISA_FLOOR STREQUAL "avx")
    target_compile_definitions(strata_kernels_cpu PRIVATE SAGUARO_ISA_FLOOR_AVX=1)
  elseif(SAGUARO_ISA_FLOOR STREQUAL "none")
    target_compile_definitions(strata_kernels_cpu PRIVATE SAGUARO_ISA_FLOOR_NONE=1)
  endif()
  target_link_libraries(strata_kernels_cpu PUBLIC ggml-cpu ggml-base)
  target_compile_definitions(strata_kernels_cpu PUBLIC SAGUARO_NATIVE_EXPERTS=1)
  if(SAGUARO_BUILD_TESTS)
    # the Q5_1 block dequantizer (a Q5_1 PLE table) against ggml's, synthetic blocks: no model, no GPU
    add_executable(dequant_q5_1_test tests/core/dequant_q5_1_test.cpp)
    target_link_libraries(dequant_q5_1_test PRIVATE strata_artifact ggml-base)
    add_test(NAME dequant_q5_1_test COMMAND dequant_q5_1_test)
    # SAGUARO_DF2_HEAD_Q4's re-quant (include/saguaro_qfn/kernels/df2_head_q4.hpp - the DFlash2 kernel's own arithmetic,
    # host copy) against ggml's, byte for byte: the Q4_0 quantization of random rows and the Q8_0 / Q6_K de-quant +
    # re-quant end to end, random and structured blocks.  -ffp-contract=off keeps the reference's x*id + 8.5 as the
    # two roundings ggml's source has - as ggml's own compiled reference is on this (FMA-less) build host; the test
    # names an FMA host's contracted ggml reference as the cause if it ever meets one.  No GPU, no model.
    add_executable(df2_head_q4_test tests/core/df2_head_q4_test.cpp)
    target_include_directories(df2_head_q4_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(df2_head_q4_test PRIVATE ggml-base)
    set_source_files_properties(tests/core/df2_head_q4_test.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    add_test(NAME df2_head_q4_test COMMAND df2_head_q4_test)
    if(SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP)
      # SAGUARO_MTP_HEAD2's pick (src/kernels/cuda/mtp_head2.cu, ported from PolyStrata's ef3f90eab q4_head2_*)
      # against a host reference - ggml's Q6_K decode times the input, in double - on random Q6_K rows: the planted
      # row exactly when x leans towards it, the exact best in all but 2 of 20 when x is random.  Exit 77 without a
      # device; the manager runs it on the card (the plan names no test module to run here).
      add_executable(mtp_head2_test tests/cuda/mtp_head2_test.cpp)
      target_include_directories(mtp_head2_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
      target_link_libraries(mtp_head2_test PRIVATE strata_kernels ggml-base ${_strata_gpu_runtime_target})
      add_test(NAME mtp_head2_test COMMAND mtp_head2_test)
      set_tests_properties(mtp_head2_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()
  endif()
  # the router lookahead's dot on each rung this CPU has (AVX2, the older CPUs' AVX1) against a double reference
  add_executable(router_dot_parity src/kernels/cpu/router_dot_parity.cpp)
  target_link_libraries(router_dot_parity PRIVATE strata_kernels_cpu)
  if(SAGUARO_BUILD_TESTS)
    add_executable(pool_tasks_test src/kernels/cpu/pool_tasks_test.cpp)
    target_link_libraries(pool_tasks_test PRIVATE strata_kernels_cpu)
    add_test(NAME pool_tasks_test COMMAND pool_tasks_test)
    # 900 s, not 180 (the house pattern of dc7ed6c39, a timeout sized for the hardware it runs on): the test is
    # compute-bound and ~94% of its work is the n = kMaxSplitMulti+1 section (513 experts x up to MAXT tokens, run
    # ~120 times across the pool configurations).  On a CPU without AVX-2 the Q4_0 rows fall through to ggml-cpu's
    # generic dot (~2 GMAC/s a core), so the sequential test measured 12-16 min on the 2-socket E5-2660 v2 (load
    # 25-64) and fits 180 s only where the Q4_0 kernels vectorise.  Not a hang: the test runs to completion, the
    # pool's own 60 s no-progress stall detector (pool.cpp kStall, issue #29) never fires across those ~120 heavy
    # runs, and sampled stacks show the workers computing (ggml_vec_dot_q4_0_q8_0 under native_gu_rows/native_down_rows)
    # while the host waits in wait_done.  See REPORT-pool-tests-under-load.md (committed as 9f40d57d06).
    # The two configuration matrices now run their pools concurrently - each config on its own thread over its own
    # output buffer and jobs copy, the NUMA plan globals' critical sections under a mutex - so the wall time is the
    # machine's share instead of 1-5 threads, with every comparison, message and counter unchanged (the pool's
    # partitioning is per-pool state, independent of the schedule).  Measured on the same box: 117 s at loadavg ~70,
    # 131 s at ~57, 181-187 s at ~75-90, 249 s at ~100, 760 bitwise comparisons every run.  900 s covers the
    # heaviest measured load with ~3.6x margin; the pool's 60 s stall detector stays the hang guard.
    set_tests_properties(pool_tasks_test PROPERTIES TIMEOUT 900)
    add_test(NAME router_dot_parity COMMAND router_dot_parity)
    add_test(NAME router_dot_parity_avx COMMAND ${CMAKE_COMMAND} -E env SAGUARO_FORCE_ISA=avx $<TARGET_FILE:router_dot_parity>)
  endif()
  # the AVX-2 expert kernels' variants (iq_avx2.cpp, q2_avx2.cpp) bit for bit against each other at 1..8 tokens and
  # against ggml-cpu's dot, on random blocks; --bench: ms per expert on one thread, the weights streamed from DRAM
  add_executable(iq_avx2_parity src/kernels/cpu/iq_avx2_parity.cpp)
  target_link_libraries(iq_avx2_parity PRIVATE strata_kernels_cpu)
  # MODEL-UPDATE: the pool's expert rows per format on T threads against the RAM bandwidth (a benchmark, no test)
  add_executable(kq_cpu_bench src/kernels/cpu/kq_cpu_bench.cpp)
  target_link_libraries(kq_cpu_bench PRIVATE strata_kernels_cpu)
  if(SAGUARO_BUILD_TESTS)
    add_test(NAME iq_avx2_parity COMMAND iq_avx2_parity)
    add_test(NAME iq_avx2_parity_iq3s_mt1 COMMAND ${CMAKE_COMMAND} -E env SAGUARO_IQ3S_MT1=1 $<TARGET_FILE:iq_avx2_parity>)
  endif()
  # the older CPUs' AVX1 expert rows (iq_avx1.cpp) against ggml-cpu's dots and against their own one-token
  # rows at every width; --bench: ms per expert, the weights streamed from DRAM.  Runs on any AVX CPU:
  # on an AVX2 machine it checks the older-CPU path as an AVX-only machine would run it.
  add_executable(iq_avx1_parity src/kernels/cpu/iq_avx1_parity.cpp)
  target_link_libraries(iq_avx1_parity PRIVATE strata_kernels_cpu)
  if(SAGUARO_BUILD_TESTS)
    add_test(NAME iq_avx1_parity COMMAND iq_avx1_parity)
  endif()
  # the older CPUs' Q4_K/Q5_1/Q8_0 expert rows (kq_avx1.cpp) bit for bit against ggml-cpu's __AVX__ dots
  # (SAGUARO_ISA_FLOOR=avx builds; elsewhere it has no reference and passes); --bench: old vs new, pinned threads
  add_executable(kq_avx1_parity src/kernels/cpu/kq_avx1_parity.cpp)
  target_link_libraries(kq_avx1_parity PRIVATE strata_kernels_cpu)
  if(SAGUARO_BUILD_TESTS)
    add_test(NAME kq_avx1_parity COMMAND kq_avx1_parity)
  endif()
  # the AVX-2 Q8_K activation quantizer against ggml's, byte for byte (--bench: its time)
  add_executable(q8k_quant_parity src/kernels/cpu/q8k_quant_parity.cpp)
  target_link_libraries(q8k_quant_parity PRIVATE strata_kernels_cpu)
  if(SAGUARO_BUILD_TESTS)
    add_test(NAME q8k_quant_parity COMMAND q8k_quant_parity)
    add_test(NAME q8k_quant_parity_avx COMMAND ${CMAKE_COMMAND} -E env SAGUARO_FORCE_ISA=avx $<TARGET_FILE:q8k_quant_parity>)
  endif()
  set(_strata_mmq_types q2_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0)
  if(NOT SAGUARO_MMQ_TQ_OVERLAY)
    list(APPEND _strata_mmq_types iq1_s)   # Qwen4's UD-IQ1_S gate/up (with the overlay: its own IQ1_S / IQ1_M instances)
    add_compile_definitions(SAGUARO_MMQ_IQ1S=1)
  endif()
  # APR: the agention llama.cpp fork has MMQ instances for its trellis expert types (f62fdead0); any other ggml
  # tree leaves them to the FP16 prompt path
  if(SAGUARO_GGML_DIR AND EXISTS "${SAGUARO_GGML_DIR}/ggml/src/ggml-cuda/template-instances/mmq-instance-tqk6.cu")
    list(APPEND _strata_mmq_types tq2_t tqk6 tqk7)
    set(_strata_mmq_tq ON)
  elseif(SAGUARO_MMQ_TQ_OVERLAY AND (SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP))
    # an upstream llama.cpp: the trellis MMQ instances come from an overlay of the pinned ggml-cuda headers written at
    # configure time (cmake/strata_ggml_tq_overlay.cmake); off with a message if the llama.cpp tree is not the pinned one
    if(SAGUARO_GGML_DIR)
      set(_strata_tq_llama "${SAGUARO_GGML_DIR}")
    else()
      set(_strata_tq_llama "${strata_llamacpp_SOURCE_DIR}")
    endif()
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/strata_ggml_tq_overlay.cmake)
    set(_strata_tq_overlay_dir "${CMAKE_CURRENT_BINARY_DIR}/ggml-tq-overlay")
    # + IQ1_M's MMQ (Qwen4's UD-IQ1_S / UD-IQ1_M gate/up prompts)
    strata_ggml_tq_overlay("${_strata_tq_llama}" "${_strata_tq_overlay_dir}" IQ1M)
    if(SAGUARO_TQ_OVERLAY_OK)
      configure_file(third_party/ggml/ggml-common-tq.h "${_strata_tq_overlay_dir}/ggml-common-tq.h" COPYONLY)
      configure_file(src/kernels/cuda/tq_lut_i8.cuh "${_strata_tq_overlay_dir}/tq_lut_i8.cuh" COPYONLY)
      # BLD-1 (ARCH 14.1): both copies are compiled into strata_mmq's include path; their sources are on
      # CMAKE_CONFIGURE_DEPENDS (the overlay script's own pattern) so an edit re-runs the configure that
      # copies them instead of leaving the stale copy behind.
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                   "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml/ggml-common-tq.h"
                   "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/tq_lut_i8.cuh")
      set(_strata_mmq_tq ON)
      set(_strata_mmq_tq_overlay ON)
      message(STATUS "trellis MMQ (Gyro prompts): overlay on the pinned ggml-cuda in ${_strata_tq_overlay_dir}")
      if(SAGUARO_BUILD_TESTS)
        add_test(NAME ggml_tq_overlay COMMAND ${CMAKE_COMMAND} -DLLAMA=${_strata_tq_llama}
                 -DOUT=${CMAKE_CURRENT_BINARY_DIR}/ggml-tq-overlay-test -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/ggml_tq_overlay_test.cmake)
      endif()
    endif()
  endif()
  # #296: OrcaRouter Q4_K_S's Q5_0 experts (Q4_K and Q5_1 come with SAGUARO_MMQ_KQUANTS on CUDA, S5's branch)
  if(SAGUARO_ORCA_Q4KS_MMQ)
    list(APPEND _strata_mmq_types q5_0)
  endif()
  if(SAGUARO_ENABLE_CUDA)
    # prompt-speed plan step 2b: llama.cpp's MMQ kernels (ggml-cuda, MIT) for the prompt path's experts, compiled
    # from the same checkout as ggml above - only mmq.cuh's instances for the packs' types and the quantizer, with
    # the few host symbols of ggml-cuda.cu they use in src/prefill/ggml_cuda_host.cu
    if(SAGUARO_GGML_DIR)
      set(_strata_gg ${SAGUARO_GGML_DIR}/ggml)
    else()
      set(_strata_gg ${strata_llamacpp_SOURCE_DIR}/ggml)
    endif()
    set(_strata_mmq ${_strata_gg}/src/ggml-cuda)
    set(_strata_quantize_cu ${_strata_mmq}/quantize.cu)   # the overlay's copy when the trellis overlay is on: it includes mmq.cuh
    if(_strata_mmq_tq_overlay)
      set(_strata_quantize_cu ${_strata_tq_overlay_dir}/quantize.cu)
    endif()
    # #136: the Q2_0 pack's prompt experts on Strata's own int8 kernels (moe_fused.cu, opt-in SAGUARO_PF_FUSED=1; CUDA
    # only: the HIP branch below keeps MMQ, and an sm_75 device or an sm_75-only build reports them unavailable)
    # SAGUARO_MMQ_DP4A=1: src/kernels/cuda/dp4a_mmq.cu, the sm_6x dp4a expert tiles (the P40 read path)
    add_library(strata_mmq STATIC src/prefill/moe_mmq.cu src/kernels/cuda/dp4a_mmq.cu src/prefill/moe_fused.cu src/prefill/moe_fused_iq.cu
                src/prefill/mmq_nvfp4_w4a8.cu
                src/prefill/ggml_cuda_host.cu ${_strata_quantize_cu})
    # q8_0: the drafter's matrices (E-9); SAGUARO_ORCA_Q4KS_MMQ adds q5_0 (#296, in _strata_mmq_types), and
    # SAGUARO_MMQ_KQUANTS q4_k q5_k q5_1 q6_k, the experts of Unsloth's UD-Q4/Q5/Q6_K_XL (docs/QUANTS.md; the dispatch
    # follows eddoursul/Strata 7706c1b).  MODEL-UPDATE Phase 1: on CUDA they are a library of their own, saguaro_kq
    # (below), loaded only for a model with these experts: the engine loads every kernel of its own binary at start
    # (CUDA_MODULE_LOADING=EAGER), and these four took ~3.8 MB of VRAM (3 expert slots of IQ3_XXS on a P100) from every
    # model.  gfx906 (HIP: code objects load on first use) keeps them in strata_mmq.
    set(_strata_mmq_cuda_types ${_strata_mmq_types})
    set(_saguaro_kq_types q4_k q5_k q5_1 q6_k)
    set(_saguaro_kq_dso OFF)
    if(SAGUARO_MMQ_KQUANTS AND SAGUARO_HIP_GFX906)
      list(APPEND _strata_mmq_cuda_types ${_saguaro_kq_types})
    elseif(SAGUARO_MMQ_KQUANTS)
      set(_saguaro_kq_dso ON)
    endif()
    foreach(_t IN LISTS _strata_mmq_cuda_types)
      target_sources(strata_mmq PRIVATE ${_strata_mmq}/template-instances/mmq-instance-${_t}.cu)
    endforeach()
    if(_strata_mmq_tq_overlay)
      foreach(_t tq2_t tqk6 tqk7)
        target_sources(strata_mmq PRIVATE ${_strata_tq_overlay_dir}/template-instances/mmq-instance-${_t}.cu)
      endforeach()
      target_sources(strata_mmq PRIVATE ${_strata_tq_overlay_dir}/template-instances/mmq-instance-iq1_m.cu
                                        ${_strata_tq_overlay_dir}/template-instances/mmq-instance-iq1_s.cu)
      target_compile_definitions(strata_mmq PRIVATE SAGUARO_MMQ_IQ1M=1)
      # first on the include path: the patched mmq.cuh / ggml.h shadow the pinned ones for this target only
      target_include_directories(strata_mmq BEFORE PRIVATE ${_strata_tq_overlay_dir} ${_strata_tq_overlay_dir}/include)
    endif()
    # NVFP4: W4A8 (default) in mmq_nvfp4_w4a8.cu with the plain architectures; the opt-in W4A4 needs RTX 50's FP4 MMA,
    # which exists only in the arch-specific target, so its one unit alone is built with 12x -> 12xa (the default
    # binary is unchanged and runs on sm_121; a card without that image falls back to W4A8 at run time)
    set(_strata_w4a4_archs ${CMAKE_CUDA_ARCHITECTURES})
    # (two steps: CMake before 3.29 rejects a \2 whose optional group did not match, "120" alone)
    list(TRANSFORM _strata_w4a4_archs REPLACE "^(12[0-9])$" "\\1a")
    list(TRANSFORM _strata_w4a4_archs REPLACE "^(12[0-9])-(real|virtual)$" "\\1a-\\2")
    add_library(strata_mmq_w4a4 STATIC src/prefill/mmq_nvfp4_w4a4.cu)
    set_target_properties(strata_mmq_w4a4 PROPERTIES CUDA_ARCHITECTURES "${_strata_w4a4_archs}")
    target_include_directories(strata_mmq_w4a4 PRIVATE ${_strata_gg}/include ${_strata_gg}/src ${_strata_mmq}
                               ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(strata_mmq_w4a4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
    if(MSVC)
      target_compile_options(strata_mmq_w4a4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
    endif()
    target_link_libraries(strata_mmq_w4a4 PUBLIC ggml-base ${_strata_gpu_runtime_target})
    target_link_libraries(strata_mmq PRIVATE strata_mmq_w4a4)
    _saguaro_qfn_mmq_names(strata_mmq strata_mmq_w4a4)
    # SAGUARO_MMQ_TAB: the pointer-table copy of MMQ's scheduler mirrors mmq.cuh from mul_mat_q_process_tile through
    # mul_mat_q_case (struct mmq_args included).  A fingerprint of that text instead of a compile probe: nothing is
    # compiled at configure time, and a llama.cpp tree with another scheduler turns the feature off instead of
    # failing the build.  _strata_mmq_tab_known: the hashes moe_mmq_tab.cuh was verified against (3cf03257, the
    # fetched pin; the vendored third_party/llama.cpp tree has the same mmq.cuh).
    set(_strata_mmq_tab_on OFF)
    if(SAGUARO_MMQ_TAB AND NOT SAGUARO_HIP_GFX906)   # gfx906 compiles no .cu from here (its HIP glob): no tab at all
      set(_strata_mmq_tab_known 36e4dc716c504470ec09cc0852d29a6ac5eace257f6e5e72db3805ca4f043eb0)
      set(_strata_mmq_tab_hash "")
      if(EXISTS ${_strata_mmq}/mmq.cuh)
        file(READ ${_strata_mmq}/mmq.cuh _strata_mmq_src)
        string(REPLACE "\r\n" "\n" _strata_mmq_src "${_strata_mmq_src}")
        string(FIND "${_strata_mmq_src}" "static __device__ __forceinline__ void mul_mat_q_process_tile" _strata_tab_a)
        string(FIND "${_strata_mmq_src}" "#define DECL_MMQ_CASE" _strata_tab_b)
        if(_strata_tab_a GREATER -1 AND _strata_tab_b GREATER _strata_tab_a)
          math(EXPR _strata_tab_len "${_strata_tab_b} - ${_strata_tab_a}")
          string(SUBSTRING "${_strata_mmq_src}" ${_strata_tab_a} ${_strata_tab_len} _strata_tab_region)
          string(SHA256 _strata_mmq_tab_hash "${_strata_tab_region}")
        endif()
        unset(_strata_mmq_src)
        unset(_strata_tab_region)
      endif()
      if(_strata_mmq_tab_hash AND _strata_mmq_tab_hash IN_LIST _strata_mmq_tab_known)
        set(_strata_mmq_tab_on ON)
      else()
        message(STATUS "SAGUARO_MMQ_TAB off: mmq.cuh differs from the mirrored scheduler (${_strata_mmq_tab_hash})")
      endif()
    endif()
    if(_strata_mmq_tab_on)
      set(_strata_tab_cuh ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/moe_mmq_tab.cuh)
      # the engine's instances: of the native packs' nine types (SAGUARO_MMQ_TAB_TYPES), the ones prefill_mmq_tab_test
      # checks bit for bit; the K-quants (and optionally Q8_0) go to saguaro_kq_tab below; Q5_0 keeps the gather
      set(_strata_mmq_tab_types ${SAGUARO_MMQ_TAB_TYPES})
      foreach(_t IN LISTS _strata_mmq_tab_types)
        if(NOT _t MATCHES "^(q2_0|iq2_xxs|iq2_xs|iq2_s|iq3_xxs|iq3_s|iq4_nl|iq4_xs|q8_0)$")
          message(FATAL_ERROR "SAGUARO_MMQ_TAB_TYPES: ${_t} is not one of the nine native-pack types")
        endif()
        string(TOUPPER ${_t} _strata_tab_T)
        # BLD-1 (ARCH 14.1): the instance is generated at build time by cmake/mmq_tab_instance.cmake, with the
        # template and the generator itself on DEPENDS - an edit to the template regenerates the instance (and
        # recompiles the object) at the next build.  The configure_file it replaces rewrote the instance only at
        # configure time, with nothing watching the template: the stale-object class of bug.  The output is this
        # tree's build directory: CMAKE_BINARY_DIR is the top project's since PLAN-migration P1.3 added this tree
        # with add_subdirectory - CMAKE_CURRENT_BINARY_DIR keeps the instances where the ExternalProject's build
        # had them.
        add_custom_command(
          OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/mmq_tab/mmq-tab-${_t}.cu
          COMMAND ${CMAKE_COMMAND}
                  -DIN=${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/mmq_tab_instance.cu.in
                  -DOUT=${CMAKE_CURRENT_BINARY_DIR}/mmq_tab/mmq-tab-${_t}.cu
                  -DCUH=${_strata_tab_cuh}
                  -DTYPE=${_t}
                  -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/mmq_tab_instance.cmake
          DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/mmq_tab_instance.cu.in
                  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/mmq_tab_instance.cmake
          VERBATIM)
        target_sources(strata_mmq PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/mmq_tab/mmq-tab-${_t}.cu)
        target_compile_definitions(strata_mmq PRIVATE SAGUARO_MMQ_TAB_HAS_${_strata_tab_T}=1)
      endforeach()
      target_compile_definitions(strata_mmq PRIVATE SAGUARO_MMQ_TAB=1)
      message(STATUS "SAGUARO_MMQ_TAB on: pointer-table MMQ in the engine for ${_strata_mmq_tab_types}")
    endif()
    target_include_directories(strata_mmq PRIVATE ${_strata_gg}/include ${_strata_gg}/src ${_strata_mmq}
                               PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(strata_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
    if(MSVC)
      target_compile_options(strata_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
    endif()
    # GGML's CUDA error reporting calls cuGetErrorString from the driver API.
    target_link_libraries(strata_mmq PUBLIC ggml-base ${_strata_gpu_runtime_target})
    if(TARGET CUDA::cuda_driver)   # not in the HIP (gfx906) build, whose CUDA::cudart is a stand-in
      target_link_libraries(strata_mmq PUBLIC CUDA::cuda_driver)
    endif()
    if(SAGUARO_MMQ_KQUANTS)
      target_compile_definitions(strata_mmq PRIVATE SAGUARO_MMQ_KQUANTS=1)
    endif()
    if(_saguaro_kq_dso)
      # saguaro_kq: the K-quant MMQ instances with their own copy of ggml_cuda_host.cu's symbols and the static CUDA
      # runtime, next to the engine (libsaguaro_kq.so / saguaro_kq.dll); moe_mmq.cu opens it when a model asks for one
      # of these formats (SAGUARO_MMQ_KQ=1).  Without the file the engine runs them on the FP16 prompt path, as before.
      target_compile_definitions(strata_mmq PRIVATE SAGUARO_KQ_DSO=1)
      target_sources(strata_mmq PRIVATE src/prefill/mmq_kq_loader.cpp)
      if(NOT WIN32)
        target_link_libraries(strata_mmq PUBLIC ${CMAKE_DL_LIBS})
      endif()
      add_library(saguaro_kq SHARED src/prefill/mmq_kq_lib.cu src/prefill/ggml_cuda_host.cu)
      foreach(_t IN LISTS _saguaro_kq_types)
        target_sources(saguaro_kq PRIVATE ${_strata_mmq}/template-instances/mmq-instance-${_t}.cu)
      endforeach()
      target_include_directories(saguaro_kq PRIVATE ${_strata_gg}/include ${_strata_gg}/src ${_strata_mmq}
                                 ${CMAKE_CURRENT_SOURCE_DIR}/include)
      target_compile_options(saguaro_kq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
      if(MSVC)
        target_compile_options(saguaro_kq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
      endif()
      set_target_properties(saguaro_kq PROPERTIES CUDA_RUNTIME_LIBRARY Static POSITION_INDEPENDENT_CODE ON
                            CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden)
      # ggml-base is static: position-independent so a shared library can hold it (the same code otherwise)
      set_target_properties(ggml-base PROPERTIES POSITION_INDEPENDENT_CODE ON)
      target_link_libraries(saguaro_kq PRIVATE ggml-base)
      if(TARGET CUDA::cuda_driver)
        target_link_libraries(saguaro_kq PRIVATE CUDA::cuda_driver)
      endif()
      add_dependencies(strata_mmq saguaro_kq)
      # SAGUARO_MMQ_DIRECT=1 for these types: saguaro_kq_tab, the pointer-table MMQ (moe_mmq_tab.cuh) built exactly as
      # saguaro_kq is (same mmq.cuh, flags, architectures), opened by mmq_kq_loader.cpp with saguaro_kq when the switch
      # is on; without the file those experts keep the gather
      set(_saguaro_kq_tab_types "")
      if(_strata_mmq_tab_on)
        set(_saguaro_kq_tab_types ${SAGUARO_MMQ_TAB_KQ_TYPES})
      endif()
      if(_saguaro_kq_tab_types)
        add_library(saguaro_kq_tab SHARED src/prefill/mmq_kq_tab_lib.cu src/prefill/ggml_cuda_host.cu)
        foreach(_t IN LISTS _saguaro_kq_tab_types)
          if(NOT _t MATCHES "^(q4_k|q5_k|q5_1|q6_k|q8_0)$")
            message(FATAL_ERROR "SAGUARO_MMQ_TAB_KQ_TYPES: ${_t} is not one of q4_k q5_k q5_1 q6_k q8_0")
          endif()
          string(TOUPPER ${_t} _strata_tab_T)
          # BLD-1 (ARCH 14.1): as the mmq_tab instances above - the build-time generator (cmake/mmq_tab_instance.cmake)
          # with the template and itself on DEPENDS, in place of the configure_file that watched nothing; the output
          # is this tree's build directory (CMAKE_CURRENT_BINARY_DIR), as above.
          add_custom_command(
            OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/mmq_tab_kq/mmq-tab-${_t}.cu
            COMMAND ${CMAKE_COMMAND}
                    -DIN=${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/mmq_tab_instance.cu.in
                    -DOUT=${CMAKE_CURRENT_BINARY_DIR}/mmq_tab_kq/mmq-tab-${_t}.cu
                    -DCUH=${_strata_tab_cuh}
                    -DTYPE=${_t}
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/mmq_tab_instance.cmake
            DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/mmq_tab_instance.cu.in
                    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/mmq_tab_instance.cmake
            VERBATIM)
          target_sources(saguaro_kq_tab PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/mmq_tab_kq/mmq-tab-${_t}.cu)
          target_compile_definitions(saguaro_kq_tab PRIVATE SAGUARO_KQ_TAB_HAS_${_strata_tab_T}=1)
        endforeach()
        target_include_directories(saguaro_kq_tab PRIVATE ${_strata_gg}/include ${_strata_gg}/src ${_strata_mmq}
                                   ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill)
        target_compile_options(saguaro_kq_tab PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
        if(MSVC)
          target_compile_options(saguaro_kq_tab PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
        endif()
        set_target_properties(saguaro_kq_tab PROPERTIES CUDA_RUNTIME_LIBRARY Static POSITION_INDEPENDENT_CODE ON
                              CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden)
        target_link_libraries(saguaro_kq_tab PRIVATE ggml-base)
        if(TARGET CUDA::cuda_driver)
          target_link_libraries(saguaro_kq_tab PRIVATE CUDA::cuda_driver)
        endif()
        add_dependencies(strata_mmq saguaro_kq_tab)
        message(STATUS "SAGUARO_MMQ_TAB on: pointer-table MMQ in saguaro_kq_tab for ${_saguaro_kq_tab_types}")
      endif()
    endif()
    if(SAGUARO_ORCA_Q4KS_MMQ)
      target_compile_definitions(strata_mmq PRIVATE SAGUARO_ORCA_Q4KS_MMQ=1)
    endif()
    if(_strata_mmq_tq)
      target_compile_definitions(strata_mmq PRIVATE SAGUARO_MMQ_TQ=1)
    endif()
    # BLD-4 (ARCH 13.1): moe_fused_iq_qwen4.cu (deleted) is compiled by saguaro_kernel_variants() instead - the
    # same source under SAGUARO_KGEO_QWEN4=1.  After the flags above (the MMQ tab / overlay / KQUANTS / ORCA /
    # TQ definitions and the links): the call reads the target's flags once, at the call.  gfx906: the build
    # takes this branch (SAGUARO_HIP_GFX906 forces SAGUARO_ENABLE_CUDA on) and the target's GGML_USE_HIP is
    # named by the gfx906 block at the end of this file - after the call has read the flags.  Carried into the
    # variant here so the variant object compiles with it exactly as the target's own compile does, as the
    # deleted wrapper (a target source) took it wherever the definition stood; without it common.cuh takes the
    # CUDA vendor header (cuda.h, cuda_bf16.h: not found under hip_compat, #3172).
    set(_strata_mmq_qwen4_defines SAGUARO_KGEO_QWEN4=1)
    if(SAGUARO_HIP_GFX906)
      list(APPEND _strata_mmq_qwen4_defines GGML_USE_HIP)
    endif()
    saguaro_kernel_variants(TARGET strata_mmq
        SOURCES src/prefill/moe_fused_iq.cu
        VARIANT qwen4 DEFINES ${_strata_mmq_qwen4_defines})
    # BLD-4 (ARCH 13.1, SPEC BLD-4: "P1 makes quantize.cu a shared header + one object"): mmq_nvfp4_w4a4.cu's
    # #include "quantize.cu" is gone - the TU includes quantize.cuh (declarations, renamed by the defines above
    # them) and saguaro_kernel_variants() compiles quantize.cu as this target's second object under the same seven
    # renames: the FP4 activation quantizer still sees BLACKWELL_MMA_AVAILABLE from mmq.cuh under the same compile
    # (the target's 12x -> 12xa architectures and its flags are copied to the variant), and the renames keep it
    # from folding with strata_mmq's plain-arch quantize copy.  The file compiled is the one the TU included
    # before: "${_strata_mmq}/quantize.cu", the plain pinned copy - the trellis overlay's dir is not on this
    # target's include path, as before.  Called after the w4a4 target's flags (architectures, includes, options,
    # links above) and strata_mmq's: the call reads each target's flags once, at the call.
    set(_strata_w4a4_renames
        "mul_mat_q_switch_J=strata_w4a4_mul_mat_q_switch_J"
        "mul_mat_q_case=strata_w4a4_mul_mat_q_case"
        "quantize_row_q8_1_cuda=strata_w4a4_quantize_row_q8_1_cuda"
        "quantize_mmq_q8_1_cuda=strata_w4a4_quantize_mmq_q8_1_cuda"
        "quantize_scatter_mmq_q8_1_cuda=strata_w4a4_quantize_scatter_mmq_q8_1_cuda"
        "quantize_scatter_mmq_fp4_cuda=strata_w4a4_quantize_scatter_mmq_fp4_cuda"
        "quantize_mmq_fp4_cuda=strata_w4a4_quantize_mmq_fp4_cuda")
    # gfx906: as above - the target's GGML_USE_HIP is named by the gfx906 block after this call reads the
    # flags, and quantize.cu's mmq.cuh -> common.cuh takes the CUDA vendor header without it (#3172); carried
    # into the variant so the variant object compiles with it exactly as the target's own compile does.
    set(_strata_w4a4_variant_defines ${_strata_w4a4_renames})
    if(SAGUARO_HIP_GFX906)
      list(APPEND _strata_w4a4_variant_defines GGML_USE_HIP)
    endif()
    saguaro_kernel_variants(TARGET strata_mmq_w4a4
        SOURCES "${_strata_mmq}/quantize.cu"
        VARIANT w4a4 DEFINES ${_strata_w4a4_variant_defines})
    target_link_libraries(strata_prefill PUBLIC strata_mmq)
    target_compile_definitions(strata_prefill PUBLIC SAGUARO_PREFILL_MMQ=1 SAGUARO_PREFILL_FUSED=1)
    if(SAGUARO_BUILD_TESTS)
      # #136: the fused int8 experts against a double-precision reference and the MMQ path (exit 77 below sm_80)
      add_executable(prefill_fused_moe_test tests/cuda/prefill_fused_moe_test.cpp)
      target_link_libraries(prefill_fused_moe_test PRIVATE strata_mmq ggml-base ${_strata_gpu_runtime_target})
      add_test(NAME prefill_fused_moe_test COMMAND prefill_fused_moe_test)
      set_tests_properties(prefill_fused_moe_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      # #136: the same for the native packs' formats (IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS, down Q2_0 IQ4_NL)
      add_executable(prefill_fused_iq_test tests/cuda/prefill_fused_iq_test.cpp)
      target_link_libraries(prefill_fused_iq_test PRIVATE strata_mmq ggml-base ${_strata_gpu_runtime_target})
      add_test(NAME prefill_fused_iq_test COMMAND prefill_fused_iq_test)
      set_tests_properties(prefill_fused_iq_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
      # PR 9285's Qwen4 downs on Turing: the Qwen4 shape (--geo=qwen4, the one whose n_ff 512 is a whole number of
      # 256-value super-blocks, kKqDownGeo) with the Turing opt-in.  _sm75_dn runs the IQ3_S pairs (IQ3_XXS / IQ3_S,
      # IQ3_S / IQ4_XS, and main's own IQ3_S / IQ4_NL, IQ3_S / Q2_0), _sm75_kq the K-quant family's Q5_K / Q6_K downs
      # behind a Q4_K / Q5_K gate/up.  On Turing with the switches these run against the reference; where a pair is
      # not set up (sm_80+, the downs' switch off) the test skips it, and IQ3_S / IQ4_NL and IQ3_S / Q2_0 still run
      # under the Qwen4 shape (its copy's own coverage).  Exit 77 without a device or below sm_75.
      add_test(NAME prefill_fused_iq_test_sm75_dn COMMAND prefill_fused_iq_test --geo=qwen4 --only=IQ3_S --no-timing)
      set_tests_properties(prefill_fused_iq_test_sm75_dn PROPERTIES ENVIRONMENT "SAGUARO_PF_FUSED_SM75=1" SKIP_RETURN_CODE 77 TIMEOUT 900)
      add_test(NAME prefill_fused_iq_test_sm75_kq COMMAND prefill_fused_iq_test --geo=qwen4 "--only=_K / Q" --no-timing)
      set_tests_properties(prefill_fused_iq_test_sm75_kq PROPERTIES ENVIRONMENT "SAGUARO_PF_FUSED_SM75=1;SAGUARO_PF_FUSED_KQ=1" SKIP_RETURN_CODE 77 TIMEOUT 900)
      # W8 (SAGUARO_PF_FUSED_W8, Turing opt-in): only the WW 2 launches take the warp-specialized form, and with the
      # default knobs WW 2 arises for IQ2_S alone (t75_ww's downgrade - its WW 4 instance misses 64 KB) and the K-quant
      # family; _sm75_w8 forces WW 2 (SAGUARO_PF_FUSED_TILE=128) so every set-up format takes it: on a Qwen4 T4 with
      # the switches on the reference part then covers 14 of the test's 21 pairs under W8 - the 7 Q4_K / Q5_K gate-up
      # pairs are skipped unless --only=_K / Q - and the timing part's default set (pairs 0, 1, 4, 3) hashes IQ2_S /
      # IQ2_XXS / IQ3_S / IQ3_XXS.  The manager runs it with
      # SAGUARO_PF_FUSED_W8=0 and =1 (inherited from the ctest environment) and the hashes must match; the kernels'
      # one-shot start-up line confirms the form actually ran.  --only=NAME per format family as well.
      add_test(NAME prefill_fused_iq_test_sm75_w8 COMMAND prefill_fused_iq_test --geo=qwen4)
      set_tests_properties(prefill_fused_iq_test_sm75_w8 PROPERTIES ENVIRONMENT "SAGUARO_PF_FUSED_SM75=1;SAGUARO_PF_FUSED_TILE=128" SKIP_RETURN_CODE 77 TIMEOUT 5400)
      # the MoE input quantized per token and scattered to its rows (mmq::quantize_scatter) against the per-row
      # gather: the same q8_1 bytes for every MMQ layout (--bench: both at 2K, 8K and 32K tokens)
      add_executable(prefill_mmq_scatter_test tests/cuda/prefill_mmq_scatter_test.cpp)
      target_link_libraries(prefill_mmq_scatter_test PRIVATE strata_mmq ggml-base ${_strata_gpu_runtime_target})
      add_test(NAME prefill_mmq_scatter_test COMMAND prefill_mmq_scatter_test)
      set_tests_properties(prefill_mmq_scatter_test PROPERTIES TIMEOUT 120)
    endif()
    if(SAGUARO_BUILD_TESTS AND _strata_mmq_tab_on)
      # SAGUARO_MMQ_DIRECT: the pointer-table MMQ bit for bit against the gathered MMQ (exit 77 below sm_80)
      add_executable(prefill_mmq_tab_test tests/cuda/prefill_mmq_tab_test.cu)
      target_link_libraries(prefill_mmq_tab_test PRIVATE strata_mmq ggml-base ${_strata_gpu_runtime_target})
      # the types that must have a pointer table (the engine's, and saguaro_kq_tab's when it is built)
      set(_strata_tab_test_types ${_strata_mmq_tab_types})
      if(_saguaro_kq_tab_types)
        list(APPEND _strata_tab_test_types ${_saguaro_kq_tab_types})
      endif()
      string(REPLACE ";" "," _strata_tab_test_types "${_strata_tab_test_types}")
      target_compile_definitions(prefill_mmq_tab_test PRIVATE "SAGUARO_TAB_TEST_TYPES=\"${_strata_tab_test_types}\"")
      add_test(NAME prefill_mmq_tab_test COMMAND prefill_mmq_tab_test)
      # saguaro_kq_tab opens only with both switches (and saguaro_kq next to the test)
      set_tests_properties(prefill_mmq_tab_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900
                           ENVIRONMENT "SAGUARO_MMQ_KQ=1;SAGUARO_MMQ_DIRECT=1")
    endif()
    if(SAGUARO_BUILD_TESTS AND SAGUARO_MMQ_KQUANTS)
      # the UD-Q4_K_XL expert formats through MMQ against ggml's dequantized weights (synthetic, a few seconds)
      add_executable(prefill_mmq_kquant_test tests/cuda/prefill_mmq_kquant_test.cpp)
      target_link_libraries(prefill_mmq_kquant_test PRIVATE strata_mmq ggml-base ${_strata_gpu_runtime_target})
      add_test(NAME prefill_mmq_kquant_test COMMAND prefill_mmq_kquant_test)
      # the K-quant MMQ is opt-in at run time (SAGUARO_MMQ_KQ=1), and on CUDA it is saguaro_kq next to the test
      set_tests_properties(prefill_mmq_kquant_test PROPERTIES TIMEOUT 120 ENVIRONMENT SAGUARO_MMQ_KQ=1)
    endif()
    # the NVFP4 expert products (w4a8 / w4a4, SAGUARO_PREFILL_NVFP4) against a double-precision reference
    # IQ1_S / IQ1_M (the overlay's loader) prompt MMQ at Qwen4's gate/up shape, exact activations
    add_executable(mmq_qwen4_parity src/prefill/mmq_qwen4_parity.cpp)
    target_link_libraries(mmq_qwen4_parity PRIVATE strata_mmq ggml-base CUDA::cudart)
    if(SAGUARO_BUILD_TESTS)
      add_test(NAME mmq_qwen4_parity COMMAND mmq_qwen4_parity)
    endif()
    add_executable(mmq_nvfp4_parity src/prefill/mmq_nvfp4_parity.cpp)
    target_link_libraries(mmq_nvfp4_parity PRIVATE strata_mmq ggml-base CUDA::cudart)
    if(NOT MSVC)   # its FP16 rounding helper uses the F16C intrinsics (GCC/Clang need the target flag)
      target_compile_options(mmq_nvfp4_parity PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-mf16c>)
    endif()
    # the routed-expert products (MMQ) timed at the prompt path's shapes (16 experts a launch)
    add_executable(mmq_expert_bench src/prefill/mmq_expert_bench.cpp)
    target_link_libraries(mmq_expert_bench PRIVATE strata_mmq ggml-base CUDA::cudart)
  elseif(SAGUARO_PREFILL_MMQ)
    # Compile only the pinned GGML MMQ and activation-quantizer sources used by prefill. This uses
    # common.cuh's native HIP path without enabling a second GGML HIP backend.
    if(SAGUARO_GGML_DIR)
      set(_strata_gg "${SAGUARO_GGML_DIR}/ggml")
    else()
      set(_strata_gg "${strata_llamacpp_SOURCE_DIR}/ggml")
    endif()
    set(_strata_mmq "${_strata_gg}/src/ggml-cuda")
    set(_strata_quantize_cu "${_strata_mmq}/quantize.cu")   # the overlay's copy when the trellis overlay is on: it includes mmq.cuh
    if(_strata_mmq_tq_overlay)
      set(_strata_quantize_cu "${_strata_tq_overlay_dir}/quantize.cu")
    endif()
    if(NOT EXISTS "${_strata_mmq}/common.cuh" OR NOT EXISTS "${_strata_mmq}/quantize.cu")
      message(FATAL_ERROR "The selected GGML source is missing the ggml-cuda MMQ sources: ${_strata_mmq}")
    endif()
    # Aurora: moe_fused.cu's gfx11 and moe_fused_iq.cu's gfx11 / gfx12 WMMA kernels for the prompt experts (opt-in SAGUARO_PF_FUSED=1)
    # the dp4a tiles are CUDA-only - the P40's (sm_61) int8 path.  The HIP build leaves them out: strata_mmq does not
    # take the hip_compat shim the tiles' headers need (__dp4a / __nanosleep / __forceinline__), and the path is
    # Pascal-only anyway, so moe_mmq.cu's dp4a calls sit behind the same #if !defined(GGML_USE_HIP) guard its
    # NVFP4 paths already use.
    set(_strata_mmq_sources
      src/prefill/moe_mmq.cu
      src/prefill/moe_fused.cu
      src/prefill/moe_fused_iq.cu
      src/prefill/moe_f16_kq.cu
      src/prefill/ggml_cuda_host.cu
      "${_strata_quantize_cu}")
    if(SAGUARO_MMQ_KQUANTS)
      # the same K-quant instances as the CUDA branch: on HIP they serve the dense GGUF projections
      # of Gemm::native (SAGUARO_DENSE_MMQ=1), the mixed-quant packs' attention/PLE tensors
      list(APPEND _strata_mmq_types q4_k q5_k q5_1 q6_k)
    endif()
    foreach(_t IN LISTS _strata_mmq_types)
      list(APPEND _strata_mmq_sources "${_strata_mmq}/template-instances/mmq-instance-${_t}.cu")
    endforeach()
    if(_strata_mmq_tq_overlay)
      foreach(_t tq2_t tqk6 tqk7)
        list(APPEND _strata_mmq_sources "${_strata_tq_overlay_dir}/template-instances/mmq-instance-${_t}.cu")
      endforeach()
      list(APPEND _strata_mmq_sources "${_strata_tq_overlay_dir}/template-instances/mmq-instance-iq1_m.cu"
                                      "${_strata_tq_overlay_dir}/template-instances/mmq-instance-iq1_s.cu")
    endif()
    set_source_files_properties(${_strata_mmq_sources} PROPERTIES LANGUAGE HIP)
    # moe_fused.cu is Strata's own CUDA-shaped source: it takes the HIP compat headers, ggml's MMQ sources do not
    set_source_files_properties(src/prefill/moe_fused.cu src/prefill/moe_fused_iq.cu src/prefill/moe_f16_kq.cu
                                PROPERTIES INCLUDE_DIRECTORIES "${SAGUARO_HIP_COMPAT_INCLUDE_DIR}")
    add_library(strata_mmq STATIC ${_strata_mmq_sources})
    _saguaro_qfn_mmq_names(strata_mmq)
    target_include_directories(strata_mmq
      PRIVATE "${_strata_gg}/include" "${_strata_gg}/src" "${_strata_mmq}"
      PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(_strata_mmq_tq_overlay)
      target_include_directories(strata_mmq BEFORE PRIVATE ${_strata_tq_overlay_dir} ${_strata_tq_overlay_dir}/include)
    endif()
    target_compile_definitions(strata_mmq PRIVATE GGML_USE_HIP=1)
    if(SAGUARO_MMQ_KQUANTS)
      target_compile_definitions(strata_mmq PRIVATE SAGUARO_MMQ_KQUANTS=1)
    endif()
    if(SAGUARO_ORCA_Q4KS_MMQ)
      target_compile_definitions(strata_mmq PRIVATE SAGUARO_ORCA_Q4KS_MMQ=1)
    endif()
    if(_strata_mmq_tq)
      target_compile_definitions(strata_mmq PRIVATE SAGUARO_MMQ_TQ=1)
    endif()
    if(_strata_mmq_tq_overlay)
      target_compile_definitions(strata_mmq PRIVATE SAGUARO_MMQ_IQ1M=1)
    endif()
    target_link_libraries(strata_mmq PUBLIC ggml-base hip::host roc::hipblas)
    # BLD-4 (ARCH 13.1): moe_fused_iq_qwen4.cu and moe_f16_kq_qwen4.cu (deleted) are compiled by
    # saguaro_kernel_variants() instead - the same sources under SAGUARO_KGEO_QWEN4=1.  After the flags above
    # (GGML_USE_HIP and the KQUANTS / ORCA / TQ / IQ1M definitions, the links): the call reads the target's flags
    # once, at the call.  The bases keep their LANGUAGE HIP (the _strata_mmq_sources property above) and their
    # HIP-compat INCLUDE_DIRECTORIES (source-file properties: the variant's compile of the same path gets them).
    saguaro_kernel_variants(TARGET strata_mmq
        SOURCES src/prefill/moe_fused_iq.cu src/prefill/moe_f16_kq.cu
        VARIANT qwen4 DEFINES SAGUARO_KGEO_QWEN4=1)
    target_link_libraries(strata_prefill PUBLIC strata_mmq)
    target_compile_definitions(strata_prefill PUBLIC SAGUARO_PREFILL_MMQ=1 SAGUARO_PREFILL_FUSED=1)
    # Aurora: the gfx11 fused experts against the FP64 reference and MMQ (tests/cuda's test; exit 77 off gfx11)
    add_executable(hip_prefill_fused_moe tests/cuda/prefill_fused_moe_test.cpp)
    target_include_directories(hip_prefill_fused_moe PRIVATE "${_strata_gg}/include")
    target_link_libraries(hip_prefill_fused_moe PRIVATE strata_mmq ggml-base strata_hip_runtime)
    add_test(NAME hip_prefill_fused_moe COMMAND hip_prefill_fused_moe)
    set_tests_properties(hip_prefill_fused_moe PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    list(APPEND _strata_hip_tests hip_prefill_fused_moe)
    add_executable(hip_prefill_fused_iq tests/cuda/prefill_fused_iq_test.cpp)
    target_include_directories(hip_prefill_fused_iq PRIVATE "${_strata_gg}/include")
    target_link_libraries(hip_prefill_fused_iq PRIVATE strata_mmq ggml-base strata_hip_runtime)
    add_test(NAME hip_prefill_fused_iq COMMAND hip_prefill_fused_iq)
    set_tests_properties(hip_prefill_fused_iq PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    # the same binary on F16 weights (gfx11: the covered formats take moe_f16_kq.cu / native_f16_kernel; elsewhere it is the default run again)
    add_test(NAME hip_prefill_fused_iq_f16 COMMAND hip_prefill_fused_iq)
    set_tests_properties(hip_prefill_fused_iq_f16 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 ENVIRONMENT "SAGUARO_PF_F16=1;SAGUARO_PF_F16_KQ=1")
    list(APPEND _strata_hip_tests hip_prefill_fused_iq)

    # Numerical diagnostic: synthetic layouts by default, optional first-expert IQ3_XXS/IQ4_NL check with a pack.
    if(NOT TARGET hip_prefill_mmq_parity)   # (the top project defines this name too - one target per name in one CMake)
      add_executable(hip_prefill_mmq_parity tests/hip/prefill_mmq_parity.cpp)
      target_include_directories(hip_prefill_mmq_parity PRIVATE "${_strata_gg}/include")
      target_link_libraries(hip_prefill_mmq_parity PRIVATE strata_prefill)
      add_test(NAME hip_prefill_mmq_parity COMMAND hip_prefill_mmq_parity)
      # SAGUARO_MMQ_KQ=1: the K-quant instances too (UD-Q4_K_XL's experts; opt-in at run time, as on CUDA)
      set_tests_properties(hip_prefill_mmq_parity PROPERTIES TIMEOUT 120 ENVIRONMENT SAGUARO_MMQ_KQ=1)
      list(APPEND _strata_hip_tests hip_prefill_mmq_parity)
    endif()
  endif()
  # BLD-4 (ARCH 13.1): kernels_qwen4.cu and gdn_chunk_qwen4.cu (deleted) are compiled by
  # saguaro_kernel_variants() instead - the same sources under SAGUARO_KGEO_QWEN4=1.  After the MMQ branches
  # above: strata_prefill's PUBLIC SAGUARO_PREFILL_MMQ / SAGUARO_PREFILL_FUSED definitions are part of its own
  # compile's flags, and the call reads the target's flags once, at the call.  gdn_chunk.cu is a CUDA-only
  # source (its dispatch is Volta-only), as its wrapper was; kernels.cu is in the target on every backend.
  # strata_prefill exists only with a GPU backend on (the block at the top of this file), while this section
  # runs under SAGUARO_NATIVE_EXPERTS alone (ON by default): the call carries the backend condition of its
  # own, or the CPU-only default configure fails the function's target check.  The no-native-experts
  # configuration takes the call inside that block instead - the wrappers' old place, flags final there.
  if(SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP)
    set(_strata_prefill_variant_sources src/prefill/kernels.cu)
    if(SAGUARO_ENABLE_CUDA)
      list(APPEND _strata_prefill_variant_sources src/prefill/gdn_chunk.cu)
    endif()
    saguaro_kernel_variants(TARGET strata_prefill
        SOURCES ${_strata_prefill_variant_sources}
        VARIANT qwen4 DEFINES SAGUARO_KGEO_QWEN4=1)
  endif()
  if(SAGUARO_ENABLE_HIP)
    # Optional real-model diagnostic: pass the GGUF shard containing the native PLE key.
    add_executable(hip_ple_iq4 tests/hip/ple_iq4.cpp)
    target_link_libraries(hip_ple_iq4 PRIVATE strata_kernels strata_hip_runtime ggml-base)
  endif()
  # the NVFP4 AVX-512 and AVX2 rows vs ggml-cpu's vec_dot, and their speed (CPU only; optional arg: a pack's experts.bin)
  add_executable(nvfp4_avx512_parity src/kernels/cpu/nvfp4_avx512_parity.cpp)
  target_link_libraries(nvfp4_avx512_parity PRIVATE strata_kernels_cpu)
  add_test(NAME nvfp4_cpu_parity COMMAND nvfp4_avx512_parity)   # random blocks; the AVX2 rows bit-equal to ggml's
  set_tests_properties(nvfp4_cpu_parity PROPERTIES TIMEOUT 120)
  if(SAGUARO_ENABLE_CUDA)   # the NVFP4 decode kernels vs ggml's reference
    add_executable(nvfp4_expert_gpu_parity src/kernels/nvfp4_expert_gpu_parity.cpp)
    target_link_libraries(nvfp4_expert_gpu_parity PRIVATE strata_kernels ggml-base CUDA::cudart)
    # the decode experts' weight bandwidth on random blobs of a format pair, and an output hash (bit-for-bit checks)
    add_executable(nvfp4_decode_bench src/kernels/nvfp4_decode_bench.cpp)
    target_link_libraries(nvfp4_decode_bench PRIVATE strata_kernels CUDA::cudart)
  endif()
  if(SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP)
    if(NOT TARGET native_expert_parity)   # (the top project defines this name too - one target per name in one CMake)
      add_executable(native_expert_parity src/kernels/native_expert_parity.cpp)
      target_include_directories(native_expert_parity PRIVATE ${_strata_gpu_include_directories})
      # strata_engine: the --load-check mode runs the engine's start-up checks (NativeDense, check_experts_gguf)
      target_link_libraries(native_expert_parity PRIVATE strata_engine strata_kernels strata_kernels_cpu strata_artifact ${_strata_gpu_runtime_target})
      set(_native_expert_parity_own ON)
    endif()
    # every routed-expert type of the Qwen4 quant ladder at 2048 x 512: GPU decode / multi-entry kernels against the
    # format's dot, CPU rows against ggml's vec_dot (bitwise)
    add_executable(qwen4_quant_exact src/kernels/qwen4_quant_exact.cpp)
    target_include_directories(qwen4_quant_exact PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(qwen4_quant_exact PRIVATE strata_kernels strata_kernels_cpu strata_artifact ${_strata_gpu_runtime_target})
    if(SAGUARO_BUILD_TESTS)
      add_test(NAME qwen4_quant_exact COMMAND qwen4_quant_exact)
      set_tests_properties(qwen4_quant_exact PROPERTIES TIMEOUT 900)
    endif()
    # --mtp <GGUF>: the drafter built in memory from a NextN block, against tools/mtp_from_gguf.py's folder (CPU only)
    add_executable(mtp_gguf_check src/core/mtp_gguf_check.cpp)
    target_link_libraries(mtp_gguf_check PRIVATE strata_engine strata_artifact ${_strata_gpu_runtime_target})
    add_executable(native_expert_bench src/kernels/native_expert_bench.cpp)
    target_include_directories(native_expert_bench PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(native_expert_bench PRIVATE strata_kernels strata_kernels_cpu strata_artifact ${_strata_gpu_runtime_target})
    # MODEL-UPDATE: the dense Q8_0 GEMVs at the engine's shapes against the memory bandwidth (a benchmark, no test)
    add_executable(q8_gemv_bench src/kernels/q8_gemv_bench.cpp)
    target_include_directories(q8_gemv_bench PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(q8_gemv_bench PRIVATE strata_kernels strata_artifact ${_strata_gpu_runtime_target})
    if(SAGUARO_ENABLE_CUDA)
      # EXPDEC (docs/EXPERTDEC.md): the grouped experts' default kernels against SAGUARO_EXPDEC=1 at T = 1..4, bit for bit
      # and in microseconds, on synthetic blobs read cold from DRAM
      add_executable(expdec_bench EXCLUDE_FROM_ALL src/kernels/expdec_bench.cpp)
      target_include_directories(expdec_bench PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(expdec_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    endif()
    if(SAGUARO_BUILD_TESTS AND SAGUARO_ENABLE_CUDA AND _native_expert_parity_own)   # (the tests below run this tree's native_expert_parity - where the top project's target of the same name took the name, they are not registered)
      # Unsloth UD-Q4_K_XL's three expert pairs (and Q8_0 alone, its embedding) on synthetic ggml-quantized weights
      # at 2560/640: GPU and CPU experts against the float reference, GPU dequantizers against to_float.
      # q4_K/q5_0 and q5_0/q8_0: a plain llama-quantize "_M" tier GGUF (not Unsloth's dynamic method) commonly
      # puts Q5_0 on down-projections (sometimes gate/up too) where this model's native_experts.txt had no GPU
      # kernel for it before; q5_0/q5_0 (both roles Q5_0) is left out of this list since stacking the same
      # lower-precision format on both roles pushes the GPU path over this test's 3% threshold (quantization
      # noise, not a kernel bug -- see the PR).
      # q4_0/q4_0 and q4_0/q4_1: a plain llama-quantize Q4_0 file (bartowski's Qwen3.8-Flash-Next-Q4_0: gate/up Q4_0,
      # down Q4_0 on 42 layers and Q4_1 on 6)
      # q6_K/q8_0: Unsloth UD-Q6_K_XL gate/up Q6_K with Q8_0 down (docs/UNSLOTH_Q6.md). Layer 2 is q8_0/q8_0, already listed.
      set(_strata_parity_pairs q4_K/q5_1 q4_K/q8_0 q5_K/q8_0 q8_0/q8_0 q4_K/q5_0 q5_0/q8_0 q4_0/q4_0 q4_0/q4_1)
      if(SAGUARO_Q6K_EXPERTS)
        list(APPEND _strata_parity_pairs q6_K/q8_0)
      else()   # a pair without GPU kernels (Q6_K gate/up) is refused by native_expert_supported, not run
        add_test(NAME native_expert_parity_refuses_q6_K COMMAND native_expert_parity --synthetic q6_K/q8_0)
        set_tests_properties(native_expert_parity_refuses_q6_K PROPERTIES WILL_FAIL TRUE)
      endif()
      foreach(_pair ${_strata_parity_pairs})
        string(REPLACE "/" "_" _name "${_pair}")
        add_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic ${_pair})
        set_tests_properties(native_expert_parity_${_name} PROPERTIES TIMEOUT 120)
      endforeach()
      add_test(NAME native_expert_parity_q5_1_min COMMAND native_expert_parity --q5_1-min)
      # basalt f8cefca6: the Q5_0 -16 offset against the quantized activations, vs a float64 reference
      add_test(NAME native_expert_parity_q5_0_offset COMMAND native_expert_parity --q5_0-offset)
      # APR: the trellis expert types and the Hadamard activation rotation, when ggml comes from the agention fork
      # (the only tree with these types; marked by its ggml-cuda/tq.cuh)
      if(SAGUARO_GGML_DIR AND EXISTS "${SAGUARO_GGML_DIR}/ggml/src/ggml-cuda/tq.cuh")
        foreach(_pair tqk6/tqk7 tq2_t/tq2_t)
          string(REPLACE "/" "_" _name "${_pair}")
          add_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic ${_pair})
          add_test(NAME native_expert_parity_hadamard_${_name} COMMAND native_expert_parity --synthetic-hadamard ${_pair})
          set_tests_properties(native_expert_parity_${_name} native_expert_parity_hadamard_${_name} PROPERTIES TIMEOUT 300)
        endforeach()
      endif()
      # #290: the BF16 token embedding (--embd-gguf) gathered and dequantized bit for bit
      add_test(NAME native_expert_parity_bf16_embd COMMAND native_expert_parity --bf16-embd)
    endif()
  endif()
  # #296's real-weight checks (OrcaRouter Q4_K_S files; docs/ORCA_Q4_K_S.md) - test programs, not part of a release
  if(SAGUARO_ENABLE_CUDA AND SAGUARO_BUILD_TESTS)
    add_executable(ple_q5_parity src/kernels/ple_q5_parity.cpp)
    target_link_libraries(ple_q5_parity PRIVATE strata_kernels strata_artifact ggml-base ${_strata_gpu_runtime_target})
    add_executable(q5_projection_parity src/kernels/q5_projection_parity.cpp)
    target_include_directories(q5_projection_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(q5_projection_parity PRIVATE strata_kernels strata_artifact ggml-base ${_strata_gpu_runtime_target})
    # #291: the FP8 PLE table (tools/ple_fp8_pack.py) through PleTable vs the checkpoint's own values
    add_executable(ple_fp8_parity src/kernels/ple_fp8_parity.cpp)
    target_link_libraries(ple_fp8_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  endif()
endif()

if(SAGUARO_ENABLE_CUDA AND SAGUARO_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/hit_cpu_order_parity.cu")
  if(NOT TARGET hit_cpu_order_parity)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(hit_cpu_order_parity bench/micro/hit_cpu_order_parity.cu)
    target_link_libraries(hit_cpu_order_parity PRIVATE strata_kernels strata_kernels_cpu ${_strata_gpu_runtime_target})
  endif()
endif()

if(SAGUARO_BUILD_TESTS)
  if(WIN32)
    add_executable(pool_affinity_test src/kernels/cpu/pool_affinity_test.cpp)
    target_link_libraries(pool_affinity_test PRIVATE strata_kernels_cpu)
    add_test(NAME pool_affinity_test COMMAND pool_affinity_test)
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(pool_affinity_test src/kernels/cpu/pool_affinity_linux_test.cpp)
    target_link_libraries(pool_affinity_test PRIVATE strata_kernels_cpu)
    add_test(NAME pool_affinity_test COMMAND pool_affinity_test)
  endif()
  # Plan v0.3 P6: one expert applied to several tokens, bitwise vs the single-token kernel (synthetic, CPU only).
  # plan v0.3 P5: the device dequantizers vs the artifact's CPU dequantizers on the real shards (not a ctest: needs
  # the 38 GB model; run it by hand or from tools/gpu_session.py)
  if(SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP)   # #93: it needs the device dequantizers and a GPU runtime
    if(NOT TARGET dequant_bf16_test)   # (the top project defines this name too - one target per name in one CMake)
      add_executable(dequant_bf16_test src/kernels/dequant_bf16_test.cpp)
      target_link_libraries(dequant_bf16_test PRIVATE strata_kernels strata_artifact ${_strata_gpu_runtime_target})
    endif()
  endif()

  if(NOT TARGET expert_multi_test)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(expert_multi_test src/kernels/cpu/expert_multi_test.cpp)
    target_link_libraries(expert_multi_test PRIVATE strata_kernels_cpu)
    add_test(NAME expert_multi_test COMMAND expert_multi_test)
    set_tests_properties(expert_multi_test PROPERTIES SKIP_RETURN_CODE 77)   # no AVX-512: skipped
  endif()

  # PR #706: the opt-in AVX-2 Q2_0 bit-plane kernel (SAGUARO_Q2_BITPLANE=1) against the legacy one, bitwise alone/window
  if(SAGUARO_BUILD_TESTS AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|x64|X86")
    add_executable(q2_bitplane_parity src/kernels/cpu/q2_bitplane_parity.cpp)
    target_link_libraries(q2_bitplane_parity PRIVATE strata_kernels_cpu)
    add_test(NAME q2_bitplane_parity COMMAND q2_bitplane_parity)
    set_tests_properties(q2_bitplane_parity PROPERTIES ENVIRONMENT "SAGUARO_Q2_BITPLANE=1")
  endif()

  # PLAN-sm61-q5k-q6k-experts step 1: the exact sm61_grp_kernel (row_dot's tree on the staged rows) against
  # row_dot's own tree, bit for bit per type (Q4_K / Q5_K / Q6_K / Q8_0), gate/up and down, on random blocks;
  # the fp64 oracle (strata's dequantizers) catches a mis-transcribed mirror.  Scalar: no AVX, little-endian
  # x86-64 only (the half-pair reads), -ffp-contract=off so neither mirror contracts.
  if(SAGUARO_BUILD_TESTS AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|x64|X86")
    add_executable(sm61_grp_exact_test src/kernels/cpu/sm61_grp_exact_test.cpp)
    target_include_directories(sm61_grp_exact_test PRIVATE include third_party/ggml)
    if(NOT MSVC)
      set_source_files_properties(src/kernels/cpu/sm61_grp_exact_test.cpp PROPERTIES COMPILE_OPTIONS
                                  "-ffp-contract=off;-fno-strict-aliasing")
    endif()
    add_test(NAME sm61_grp_exact_test COMMAND sm61_grp_exact_test)
    set_tests_properties(sm61_grp_exact_test PROPERTIES TIMEOUT 600)
  endif()

  if(SAGUARO_NATIVE_EXPERTS)
    # APR port: a Hadamard-folded trellis expert (TQ2_T / TQK6 / TQK7) on the CPU path vs llama.cpp's graph for the
    # same weights (synthetic; needs SAGUARO_GGML_DIR = a ggml with the trellis types, else it reports and fails)
    add_executable(native_hadamard_test src/kernels/cpu/native_hadamard_test.cpp)
    target_link_libraries(native_hadamard_test PRIVATE strata_kernels_cpu strata_artifact)
    add_test(NAME native_hadamard_test COMMAND native_hadamard_test)
    set_tests_properties(native_hadamard_test PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
    # the CPU trellis kernels (tq_cpu.hpp): AVX2 / AVX-512 vs the scalar kernel bit for bit, vs ggml-cpu's vec_dot
    # and to_float, plain and with the Hadamard rotation; `tq_cpu_parity --bench` is the micro-benchmark
    add_executable(tq_cpu_parity src/kernels/cpu/tq_cpu_parity.cpp)
    target_link_libraries(tq_cpu_parity PRIVATE strata_kernels_cpu)
    add_test(NAME tq_cpu_parity COMMAND tq_cpu_parity)
    add_test(NAME tq_cpu_parity_avx2 COMMAND ${CMAKE_COMMAND} -E env SAGUARO_FORCE_AVX2=1 $<TARGET_FILE:tq_cpu_parity>)
    set_tests_properties(tq_cpu_parity tq_cpu_parity_avx2 PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
  endif()

  if(NOT TARGET expert_parity)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(expert_parity src/kernels/cpu/expert_parity.cpp)
    target_link_libraries(expert_parity PRIVATE strata_kernels_cpu)
    # The pack is a REQUIRED input, not an optional one: this test compares against a real expert blob, and a
    # missing file would otherwise be reported as a pass by a test that skipped everything.  So the test is
    # registered ONLY where the pack exists (the expert_arena_load pattern above in this file): a test that
    # silently skips is a test that stops running; an absent registration is visible in the configure output.
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin)
      add_test(NAME expert_parity COMMAND expert_parity --selftest
               WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    else()
      message(STATUS "strata: pack/full/experts.bin absent - the expert parity test is NOT registered")
    endif()
  endif()

  if(NOT TARGET pool_test)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(pool_test src/kernels/cpu/pool_test.cpp)
    target_link_libraries(pool_test PRIVATE strata_kernels_cpu)
    add_test(NAME pool_test COMMAND pool_test --selftest WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endif()
  # where the workers are placed (one per physical core by default) and --pool-cores (real pools, no model)
  add_executable(pool_cores_test src/kernels/cpu/pool_cores_test.cpp)
  target_link_libraries(pool_cores_test PRIVATE strata_kernels_cpu)
  add_test(NAME pool_cores_test COMMAND pool_cores_test)
  # the default CPU expert worker count on mock CPUs (8c/16t, 16c/32t, 64c/128t, 2-socket 128c/256t, ...)
  add_executable(pool_plan_test src/kernels/cpu/pool_plan_test.cpp)
  target_include_directories(pool_plan_test PRIVATE include)
  add_test(NAME pool_plan_test COMMAND pool_plan_test)
  # 0.2.2: when the pool splits per NUMA node by itself (a fake sysfs node folder, mock cores; SAGUARO_NUMA_POOL=0, one node = unchanged)
  add_executable(numa_pool_test src/kernels/cpu/numa_pool_test.cpp)
  target_include_directories(numa_pool_test PRIVATE include)
  target_compile_features(numa_pool_test PRIVATE cxx_std_17)
  add_test(NAME numa_pool_test COMMAND numa_pool_test)
  # #3204: when the HIP start-up warm-up of hipBLAS may run (pure policy, no GPU)
  add_executable(warm_policy_test src/prefill/warm_policy_test.cpp)
  target_include_directories(warm_policy_test PRIVATE include)
  add_test(NAME warm_policy_test COMMAND warm_policy_test)
  # read-prefix keep: what one layer pass copies into a kept staging region, and every way the record goes stale
  # (pure bookkeeping, no GPU - include/saguaro_qfn/prefill/kv_prefix_keep.hpp)
  add_executable(kv_prefix_keep_test src/prefill/kv_prefix_keep_test.cpp)
  target_include_directories(kv_prefix_keep_test PRIVATE include)
  add_test(NAME kv_prefix_keep_test COMMAND kv_prefix_keep_test)
  # the layer split's tap mapping: which stage captures which DFlash2 / DMTP tap row, the final mixer on the last
  # stage (pure bookkeeping, no GPU - include/saguaro_qfn/prefill/tap_split.hpp, PLAN-bl36)
  add_executable(tap_split_test src/prefill/tap_split_test.cpp)
  target_include_directories(tap_split_test PRIVATE include)
  add_test(NAME tap_split_test COMMAND tap_split_test)
  # the DFlash2 pack gate and the block's geometry arithmetic: the loader's constraint predicate, conv_stride and the
  # attention's group mapping (pure functions, no GPU - include/saguaro_qfn/core/df2_pack_gate.hpp, DESIGN-qwen4-dflash2.md)
  add_executable(df2_pack_gate_test tests/core/df2_pack_gate_test.cpp)
  target_include_directories(df2_pack_gate_test PRIVATE include)
  add_test(NAME df2_pack_gate_test COMMAND df2_pack_gate_test)
  # the DFlash2 drafter's dynamic restricted vocab band: the band geometry, the index mapping and the
  # mid-vocab fallback state machine (pure functions, no GPU - include/saguaro_qfn/spec/dflash2_vocab_band.hpp)
  add_executable(dflash2_vocab_band_test tests/core/dflash2_vocab_band_test.cpp)
  target_include_directories(dflash2_vocab_band_test PRIVATE include)
  add_test(NAME dflash2_vocab_band_test COMMAND dflash2_vocab_band_test)
  # --prefill-pipe auto: the b/a estimator on synthetic stage-chunk timings (P40 pair, 4 x T4 shapes), the chunk rule
  add_executable(pipe_auto_test src/prefill/pipe_auto_test.cpp)
  target_include_directories(pipe_auto_test PRIVATE include)
  target_compile_features(pipe_auto_test PRIVATE cxx_std_17)
  add_test(NAME pipe_auto_test COMMAND pipe_auto_test)
  # SAGUARO_READ_GAP_LOG: the between-chunk host gap's summary math on synthetic timings (bl32, the k5 survey's
  # idea 11): the p90 rule, the totals / means / shares, the parts-sums-to-gap accounting, the line (pure, no GPU)
  add_executable(read_gap_test src/prefill/read_gap_test.cpp)
  target_include_directories(read_gap_test PRIVATE include)
  target_compile_features(read_gap_test PRIVATE cxx_std_17)
  add_test(NAME read_gap_test COMMAND read_gap_test)
  # issue #29: tiny batches with sleeping workers, as on a big-VRAM card; a hang fails it
  if(NOT TARGET pool_stress)   # (the top project defines this name too - one target per name in one CMake)
    add_executable(pool_stress src/kernels/cpu/pool_stress.cpp)
    target_link_libraries(pool_stress PRIVATE strata_kernels_cpu)
    add_test(NAME pool_stress COMMAND pool_stress 20)
  endif()

  # #795: nothing an AVX2-only CPU can reach may hold AVX-512 / AVX-VNNI-class instructions.  (1) the linked test binary
  # (every CPU kernel file plus ggml-cpu; on Linux, the kernel library) is disassembled and any function with such instructions must be a kernel of
  # a wide-ISA file, not a weak / COMDAT copy and not a probe or helper that every CPU runs; (2) with -DSAGUARO_SDE=<sde>
  # (Intel SDE) the CPU tests run on an emulated AVX2-only Haswell and on an Alder Lake (AVX-VNNI, no AVX-512): SDE stops
  # at the first instruction the chip does not have.
  if(TARGET iq_avx2_parity)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
      if(MSVC)
        target_link_options(iq_avx2_parity PRIVATE /MAP)
        add_test(NAME isa_guard_check COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_isa_guard.py
                 $<TARGET_FILE:iq_avx2_parity> --map $<TARGET_FILE_DIR:iq_avx2_parity>/iq_avx2_parity.map)
      else()
        # the library, not the binary: a Linux source build compiles ggml-cpu for the build machine on purpose
        add_test(NAME isa_guard_check COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_isa_guard.py
                 $<TARGET_FILE:strata_kernels_cpu>)
      endif()
      set_tests_properties(isa_guard_check PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    endif()
  endif()
  set(SAGUARO_SDE "" CACHE FILEPATH "Intel SDE (sde / sde64): also run the CPU tests on an emulated AVX2-only and an AVX-VNNI-only CPU")
  if(SAGUARO_SDE AND TARGET iq_avx2_parity)
    foreach(_chip hsw adl)
      foreach(_t iq_avx2_parity q8k_quant_parity router_dot_parity pool_tasks_test q2_bitplane_parity)
        if(TARGET ${_t})
          add_test(NAME sde_${_chip}_${_t} COMMAND ${SAGUARO_SDE} -${_chip} -- $<TARGET_FILE:${_t}>)
          set_tests_properties(sde_${_chip}_${_t} PROPERTIES TIMEOUT 900)
        endif()
      endforeach()
      if(TARGET q2_bitplane_parity)
        set_tests_properties(sde_${_chip}_q2_bitplane_parity PROPERTIES ENVIRONMENT "SAGUARO_Q2_BITPLANE=1")
      endif()
    endforeach()
  endif()

  if(UNIX AND NOT APPLE)
    if(NOT TARGET direct_file_async_test)   # (the top project defines this name too - one target per name in one CMake)
      add_executable(direct_file_async_test tests/platform/direct_file_async.cpp src/platform/direct_file.cpp)
      target_include_directories(direct_file_async_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
      target_link_libraries(direct_file_async_test PRIVATE Threads::Threads)
      add_test(NAME direct_file_async_test COMMAND direct_file_async_test)
    endif()
  endif()
  # --aux-cpus: the CPU-set derivation (pure) and the placement of live threads; header-only, no GPU
  add_executable(aux_cpus_test tests/platform/aux_cpus_test.cpp)
  target_include_directories(aux_cpus_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(aux_cpus_test PRIVATE Threads::Threads)
  add_test(NAME aux_cpus_test COMMAND aux_cpus_test)
endif()

if(SAGUARO_BUILD_TESTS)
  enable_testing()
  # Model-level checks may be absent from source distributions.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
    add_subdirectory(tests)
  endif()
endif()

# ---- HIP gfx906: every CUDA source of the tree (and the ggml-cuda MMQ sources) is compiled as HIP ----
if(SAGUARO_HIP_GFX906)
  file(GLOB_RECURSE _strata_cu CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu ${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/*.cu
       ${CMAKE_CURRENT_SOURCE_DIR}/tools/vision/*.cu)
  if(_strata_mmq)
    file(GLOB _strata_mmq_cu ${_strata_mmq}/*.cu ${_strata_mmq}/template-instances/*.cu)
    list(APPEND _strata_cu ${_strata_mmq_cu})
    target_compile_definitions(strata_mmq PRIVATE GGML_USE_HIP)
    # #3172: strata_mmq_w4a4 is built from llama.cpp's headers too; without GGML_USE_HIP its common.cuh took the CUDA vendor header
    # (cuda.h, cuda_bf16.h: not found). Here it only reports that W4A4 (RTX 50's FP4 MMA) is not available.
    if(TARGET strata_mmq_w4a4)
      target_compile_definitions(strata_mmq_w4a4 PRIVATE GGML_USE_HIP)
    endif()
    # #3271: three more link errors of a 0.1.44+ gfx906 build, all sources that strata_mmq lists but the glob above never saw:
    # the trellis overlay's quantize.cu and instances (they are generated into the build tree, so the glob missed them: CMake drops a
    # .cu source whose language is not enabled) and moe_f16_kq.cu, which moe_fused_iq.cu calls (a stub here: no gfx11 device code, so
    # f16kq::covers() answers false and the int8 kernels run, as on every other card)
    if(_strata_mmq_tq_overlay)
      set(_strata_tq_hip ${_strata_tq_overlay_dir}/quantize.cu)
      foreach(_t tq2_t tqk6 tqk7)
        list(APPEND _strata_tq_hip ${_strata_tq_overlay_dir}/template-instances/mmq-instance-${_t}.cu)
      endforeach()
      list(APPEND _strata_tq_hip ${_strata_tq_overlay_dir}/template-instances/mmq-instance-iq1_m.cu
                                 ${_strata_tq_overlay_dir}/template-instances/mmq-instance-iq1_s.cu)
      list(APPEND _strata_cu ${_strata_tq_hip})
    endif()
    target_sources(strata_mmq PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/moe_f16_kq.cu)
    # BLD-4 (ARCH 13.1): the qwen4 variant of the source above - this block's target_sources used to carry the
    # moe_f16_kq_qwen4.cu wrapper beside it (deleted).  The wave32 HIP branch's call (the MMQ section above) never
    # runs in a gfx906 build - SAGUARO_HIP_GFX906 forces SAGUARO_ENABLE_CUDA on and refuses SAGUARO_ENABLE_HIP, so
    # _strata_mmq here is the CUDA branch's, and that branch's call covers moe_fused_iq.cu alone.  The base
    # compiles here answer f16kq::covers / f16kq::covers_down - which moe_fused_iq.cu calls unconditionally -
    # through kernel_geo.hpp's dispatch, which references geo_qwen4:: entry points only the variant answers: the
    # undefined-symbol class 27e2a3f0a2 patched.  Called after the GGML_USE_HIP definition above: the call reads
    # the target's flags once, at the call.  The source's LANGUAGE HIP (the glob's property below) and the
    # directory's hip_compat include belong to the file and the directory, so the variant object takes them as
    # the base does.
    saguaro_kernel_variants(TARGET strata_mmq
        SOURCES src/prefill/moe_f16_kq.cu
        VARIANT qwen4 DEFINES SAGUARO_KGEO_QWEN4=1)
  endif()
  set_source_files_properties(${_strata_cu} PROPERTIES LANGUAGE HIP)
endif()

# clang-cl (CMake: MSVC + Clang) takes cl's /arch: spelling but, unlike cl, checks intrinsics against the enabled
# features - /arch:AVX512 leaves VNNI/VBMI off, /arch:AVX2 leaves FMA/F16C off. Give every CPU kernel file the
# same feature set the GCC/Clang branch names, read from the /arch: level its MSVC options already carry. Flags
# the P6 block above already named for the file are not repeated (review N2): the net set is the same, said once.
if(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  file(GLOB _saguaro_cpu_kernels "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cpu/*.cpp")
  foreach(_f IN LISTS _saguaro_cpu_kernels)
    get_source_file_property(_o "${_f}" COMPILE_OPTIONS)
    if(NOT _o)
      continue()
    endif()
    set(_add)
    if(_o MATCHES "/arch:AVX512")
      set(_add "/clang:-mavx512f" "/clang:-mavx512bw" "/clang:-mavx512vl" "/clang:-mavx512dq"
               "/clang:-mavx512vnni" "/clang:-mavx512vbmi" "/clang:-mavx512vpopcntdq" "/clang:-mbmi2"
               "/clang:-mf16c" "/clang:-mfma")
    elseif(_o MATCHES "/arch:AVX2")
      set(_add "/clang:-mavx2" "/clang:-mfma" "/clang:-mf16c")
    elseif(_o MATCHES "/arch:AVX")
      set(_add "/clang:-mavx")
    endif()
    foreach(_flag IN LISTS _add)   # (the P6 block may have named some already)
      if(NOT _flag IN_LIST _o)
        list(APPEND _o "${_flag}")
      endif()
    endforeach()
    set_source_files_properties("${_f}" PROPERTIES COMPILE_OPTIONS "${_o}")
  endforeach()
endif()
