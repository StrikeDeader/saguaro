# Strata Engine - top-level build (P1.S1).
#
# Targets (phase-1 Ă‚Â§P1.S1): `maya_artifact` (no CUDA dependency), `tests`.  `maya_plan` and the C++
# `strata-pack` are added when their sources exist - a target with no sources would make the build graph
# claim something the tree does not have, which is worse than an absent target.
#
# CUDA targets arrive in Phase 2.  The kernels need sm_80 or newer (tf32 mma, bf16 math) and the guard
# below refuses anything older: silently building for a pre-Ampere arch would produce a binary that runs
# and is wrong about its own performance, which is the worst of both outcomes.
cmake_minimum_required(VERSION 3.24)
# (#2312: the default build type is set from a top-level include - after reading the toolchain, before project()
# enables the languages; CMake 4.x with MSVC initializes it to Debug before project(), so the post-project() default
# never fired)
list(APPEND CMAKE_PROJECT_TOP_LEVEL_INCLUDES "${CMAKE_CURRENT_LIST_DIR}/cmake/default_build_type.cmake")
project(maya VERSION 0.1.27 LANGUAGES CXX)
list(REMOVE_ITEM CMAKE_PROJECT_TOP_LEVEL_INCLUDES "${CMAKE_CURRENT_LIST_DIR}/cmake/default_build_type.cmake")
if("${CMAKE_PROJECT_TOP_LEVEL_INCLUDES}" STREQUAL "")
  unset(CMAKE_PROJECT_TOP_LEVEL_INCLUDES)
endif()

# D-021 (ref/DECISIONS.md): on Windows, clang-cl compiles ALL the engines' C++ - MSVC's cl is only nvcc's host
# compiler (no CMAKE_CUDA_HOST_COMPILER is set below, so nvcc takes the cl of the vcvars64 environment), and a HIP
# build's C++ is ROCm's clang (cmake/hip_backend.cmake).  The pick is made by whoever passes the compiler: saguaro.py's
# compile_engine names -DCMAKE_C_COMPILER / -DCMAKE_CXX_COMPILER=clang-cl for every Windows target, and
# .github/workflows/windows.yml does the same (CI builds exactly what ships); a hand cmake that names none keeps the
# environment's cl.  Detected here: a Clang-ID compiler whose driver is clang-cl - the driver's own name at the end of
# the compiler path (the name is what every flow above passes; ROCm's clang.exe, the HIP build's compiler on Windows,
# does not carry it).  A normal variable, not a cache entry: the Linux CMakeCache.txt stays byte-for-byte the same.
set(_maya_clang_cl OFF)
if(WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  string(TOLOWER "${CMAKE_CXX_COMPILER}" _maya_cxx_compiler_lower)
  if(_maya_cxx_compiler_lower MATCHES "clang-cl(\\.exe)?$")
    set(_maya_clang_cl ON)
    message(STATUS "Saguaro: the engines' C++ is compiled by clang-cl (${CMAKE_CXX_COMPILER}); nvcc's host code stays cl")
  endif()
endif()

# the older -DSTRATA_X spelling of the build options still works (as MAYA_X, with a deprecation note)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/maya_old_names.cmake)
add_compile_definitions(MAYA_VERSION="${PROJECT_VERSION}")
# windows.h's min / max macros break std::min / std::max wherever it comes before them, and the include order
# cannot be relied on: NOMINMAX for every target, as engines/qfn sets it (tools/check_win_macros.py checks both)
if(WIN32)
  add_compile_definitions(NOMINMAX)
endif()
# The engine build stamp (PLAN-build-stamp-1310 item 1): saguaro.py hashes every input of the engine target it is
# building - the sources, the headers, the included .cu, the CMake files, the compile options and the toolkit version
# (tools/build_stamp.py) - and hands the digest here.  It is compiled into the engine and printed on its first load
# line, written to build/<target>.stamp, and --update rebuilds an engine whose stamp is not the tree's.  Empty (a
# hand cmake with no saguaro.py): the engine says "unknown" and nothing is compared.  Handed to the engines/qfn
# sub-build through its CMAKE_ARGS below, so saguaro-qfn carries the same stamp its own tree hashed.
set(SAGUARO_BUILD_STAMP "" CACHE STRING "the engine build stamp saguaro.py computed at build time (empty: unknown)")
if(SAGUARO_BUILD_STAMP STREQUAL "")
    set(_saguaro_build_stamp "unknown")
else()
    set(_saguaro_build_stamp "${SAGUARO_BUILD_STAMP}")
endif()
# Scoped to the six sources that print it (each carries its own "unknown" fallback for a hand cmake): directory-
# wide it would change every translation unit's command line whenever the tree moves, and CMake + Ninja dirty
# every object whose command moved - the 12-26 Mac run: one line in models/glimmer/glm_model.cpp recompiled all
# 65 files of saguaro-model, none of which reads the stamp.  engines/qfn carries its own definition.
set_source_files_properties(src/program/generate.cpp src/hy4/hy4_main.cpp src/mm3/mm3_main.cpp
                            src/ds4/ds4_main.cpp src/ik2/ik2_main.cu src/ling/ling_main.cu
                            PROPERTIES COMPILE_DEFINITIONS "SAGUARO_BUILD_STAMP=\"${_saguaro_build_stamp}\"")
# Per-object freshness (PLAN-p1-bld5-freshness / SPEC BLD-5): the stamp above says WHICH TREE built the engine;
# these say every object inside it is the one that tree compiles.  tools/stamp_cc.py (compiler launcher) records
# each translation unit's include-closure + flags hash in a sidecar of its object, tools/stamp_link.py (linker
# launcher) gathers them into the binary's link manifest at every link, and tools/stamp.py verify recomputes them
# object by object - --update calls it and rebuilds clean on a stale object (the 12-15 class: an incremental build
# linking an object its depfile never saw change).  Off on Windows (the launchers are python scripts CMake execs
# directly there; those builds keep the tree stamp's guard) and off with -DSAGUARO_TU_STAMPS=OFF.  The engines/qfn
# sub-build takes this switch through its CMAKE_ARGS below and sets the launchers itself.
option(SAGUARO_TU_STAMPS "per-object freshness: stamp each translation unit and gather a link manifest (BLD-5)" ON)
if(SAGUARO_TU_STAMPS AND NOT WIN32)
  foreach(_saguaro_lang C CXX CUDA HIP)
    set(CMAKE_${_saguaro_lang}_COMPILER_LAUNCHER "${CMAKE_CURRENT_LIST_DIR}/tools/stamp_cc.py")
    set(CMAKE_${_saguaro_lang}_LINKER_LAUNCHER "${CMAKE_CURRENT_LIST_DIR}/tools/stamp_link.py")
  endforeach()
endif()
# issue #31: release builds keep a PDB beside the exe (not shipped in it), so a minidump from a stalled engine can
# be read back to the exact source line.  clang-cl emits the same PDBs as cl (/Zi, and link.exe's /DEBUG - it links
# with link.exe as cl does), so the reason holds for both compilers of the Windows build (D-021).
if((MSVC OR _maya_clang_cl) AND CMAKE_BUILD_TYPE STREQUAL "Release")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zi>)
  add_link_options(/DEBUG /OPT:REF /OPT:ICF)
endif()

# The prebuilt release (setup.py downloads it, so users need no compiler): ggml's CPU backend for any AVX2 CPU
# instead of this machine's (Strata's own AVX-512 kernels are per-file and chosen at run time either way), and
# the MSVC runtime linked in, so no Visual C++ redistributable is needed.
option(MAYA_PORTABLE "build for other PCs: AVX2 baseline, static MSVC runtime" OFF)
if(MAYA_PORTABLE AND (MSVC OR _maya_clang_cl))
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# x86 gets the AVX-512/AVX2 expert kernels; other architectures (aarch64: DGX Spark / Grace) take the
# portable fallbacks and ggml-cpu's own NEON dot products for the native packs.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64|i.86")
  set(MAYA_CPU_X86 ON)
else()
  set(MAYA_CPU_X86 OFF)
endif()
if(NOT MAYA_CPU_X86 AND NOT MSVC AND NOT _maya_clang_cl)
  # ggml-cpu's reference sums must not be re-associated by the compiler (parity with the x86 kernels' order).
  # clang-cl is left out: it is MSVC mode, whose default FP model is already precise (no contraction, as cl's -
  # the same reading the /fp:strict sites below take MSVC for), so the flag is not needed there; -ffp-contract=off
  # is the GCC/Clang-in-GNU-mode spelling.
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
endif()
# The flags spelled for clang-cl (D-021; PLAN-p4-windows-clang-cl item 1).  CMAKE_MSVC_RUNTIME_LIBRARY above is
# CMake's own switch and whether it reaches clang-cl's objects depends on the CMake version, so the static runtime
# is also spelled here - /MT for the C and C++ objects and, through -Xcompiler, for CUDA's host code (cl's, so the
# binary carries one CRT); Release's /O2; and MAYA_PORTABLE's AVX2 baseline.  The same flag twice is harmless, a
# missing /MT is not (the prebuilt's "no VC redistributable needed" promise).  /arch:AVX2 goes on at directory
# level: the per-file /arch: properties of maya_kernels_cpu's sources come after it in the compile line and cl and
# clang-cl both take the last /arch, so the AVX-512 kernels keep their own level.  Guarded by MAYA_CPU_X86: /arch:
# is x86's spelling.
if(MAYA_PORTABLE AND _maya_clang_cl)
  add_compile_options(
    $<$<OR:$<COMPILE_LANGUAGE:C>,$<COMPILE_LANGUAGE:CXX>>:/MT>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/MT>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/O2>)
  if(MAYA_CPU_X86)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
  endif()
endif()
option(MAYA_ENABLE_CUDA "Build the CUDA targets (Phase 2+)" OFF)
option(MAYA_ENABLE_HIP "Build the HIP targets for gfx1100 wave32 hardware" OFF)
option(MAYA_PREFILL_MMQ "Build the GGML MMQ prompt path for HIP (a HIP build needs it)" OFF)
if(MAYA_PREFILL_MMQ AND NOT MAYA_ENABLE_HIP)
  message(FATAL_ERROR "MAYA_PREFILL_MMQ requires MAYA_ENABLE_HIP=ON")
endif()
# the GLM prompt path (src/core/glm_prefill.cu, always in maya_engine) multiplies its experts with MMQ, so a HIP
# build without it does not link (found by @boxwrench in #17)
if(MAYA_ENABLE_HIP AND NOT MAYA_PREFILL_MMQ)
  message(FATAL_ERROR "A HIP build needs -DMAYA_PREFILL_MMQ=ON: the GLM prompt path multiplies its experts with "
                      "MMQ (./saguaro.sh --backend hip sets it)")
endif()
if(MAYA_ENABLE_CUDA AND MAYA_ENABLE_HIP)
  message(FATAL_ERROR "MAYA_ENABLE_CUDA and MAYA_ENABLE_HIP are separate backends; enable only one")
endif()
if(MAYA_ENABLE_HIP)
  include(cmake/hip_backend.cmake)
endif()
# The test suite and the micro benchmarks live in tests/ and bench/micro/, which the published source leaves out.
set(_maya_tests_default OFF)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench/micro)
  set(_maya_tests_default ON)
endif()
option(MAYA_BUILD_TESTS "Build the test suite" ${_maya_tests_default})
# The engines moved onto the model host (app/model_host/families.hpp has a row for each; docs/design/<NAME>-ON-HOST.md):
# -DSAGUARO_HOST_<NAME>=ON registers the family in saguaro-model and links its engine (a GPU build; a CPU build declares
# and plans it). OFF: saguaro-model does not know the family, its own program serves it.
set(SAGUARO_HOST_FAMILIES ik2 ling ds4 mm3 glm hy4)
if(APPLE)   # (these two read their packs through src/ds4/ds4_os.hpp: Linux and Windows)
  list(REMOVE_ITEM SAGUARO_HOST_FAMILIES mm3 hy4)
endif()
foreach(_f IN LISTS SAGUARO_HOST_FAMILIES)
  string(TOUPPER ${_f} _F)
  option(SAGUARO_HOST_${_F} "saguaro-model carries the ${_f} family and its engine (not measured on a card yet)" OFF)
endforeach()
# These engines carry copies of each other's sources (src/ds4's and src/hy4's kernels and CPU rows), each built with its
# own settings.  In one program they need names of their own: saguaro_host_own_names(<family> <target>...) builds the
# targets with the namespaces below renamed (ds4 -> ds4_ling).  Nothing changes while the family's switch is off.
set(SAGUARO_HOST_NAMES_ik2 ds4 hy4)
set(SAGUARO_HOST_NAMES_ling ds4 hy4)
set(SAGUARO_HOST_NAMES_mm3 ds4)
set(SAGUARO_HOST_NAMES_hy4 ds4)
function(saguaro_host_own_names family)
  string(TOUPPER ${family} _F)
  if(SAGUARO_HOST_${_F})
    foreach(_t ${ARGN})
      foreach(_n ${SAGUARO_HOST_NAMES_${family}})
        target_compile_definitions(${_t} PRIVATE ${_n}=${_n}_${family})
      endforeach()
    endforeach()
  endif()
endfunction()
option(MAYA_WERROR "Treat compiler warnings as errors" OFF)

# Apple Silicon: maya-metal (GLM-5.3-Flash through ggml's Metal backend, cmake/metal_backend.cmake) and nothing else
option(DS4_CUDA_PEER_AR "DeepSeek TP2: build the exact peer-VRAM prompt all-reduce on CUDA (run time: SAGUARO_DS4_HIP_PEER_AR)" ON)
if(DS4_CUDA_PEER_AR)
  add_compile_definitions(DS4_CUDA_PEER_AR=1)
endif()
option(MAYA_ENABLE_METAL "Build maya-metal for Apple Silicon (GLM-5.3-Flash on the Metal GPU)" OFF)
if(MAYA_ENABLE_METAL)   # (the CUDA / AMD options do not apply to this build)
  include(cmake/metal_backend.cmake)
  return()
endif()
option(MAYA_KERNELS_METAL "Build the shared kernels' Metal backend (src/kernels/metal) beside the CPU one" OFF)
if(MAYA_KERNELS_METAL)
  include(cmake/metal_kernels.cmake)
endif()

if(MAYA_ENABLE_CUDA)
  # The default has to be set BEFORE enable_language(CUDA): that call fills CMAKE_CUDA_ARCHITECTURES with nvcc's own
  # default (sm_75 on CUDA 13) when it is unset, so a check after it never fires. A plain `cmake -S . -B build`
  # then built for sm_75 without a word, and on an RTX 3090 (sm_86) that build loaded and answered short chats but
  # gave wrong answers past a couple of thousand tokens of context.
  # The default is `native`: the GPUs of the building PC (cards below compute capability 6.0 are left out below).
  # A named architecture or a CUDAARCHS environment variable (CMake's own way, read by enable_language) is kept.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures" FORCE)
  endif()
  enable_language(CUDA)
  # (#2280: cudart and cuBLAS come from the CUDA compiler's own toolkit: without a root, FindCUDAToolkit can take
  # them from a distribution package's library root instead - Debian's nvidia-cuda-toolkit (CUDA 12.x) beside a
  # CUDA 13 nvcc - and the engine then builds, loads and runs against an older cuBLAS whose heuristics do not know
  # the newer cards.  An explicit -DCUDAToolkit_ROOT or the environment variable keeps its own selection.)
  if(NOT DEFINED CUDAToolkit_ROOT AND NOT DEFINED ENV{CUDAToolkit_ROOT} AND CMAKE_CUDA_COMPILER_TOOLKIT_ROOT)
    set(CUDAToolkit_ROOT "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}")
  endif()
  # `enable_language(CUDA)` gives the .cu compile rules but NOT the imported targets, so `CUDA::cudart` has to
  # be brought in explicitly for the host-side tests that call cudaMalloc themselves.
  find_package(CUDAToolkit REQUIRED)
  # "native" builds for every GPU in the PC that CUDA_VISIBLE_DEVICES leaves visible - at configure time and again at
  # build time (nvcc -arch=native), so a display card beside the GPUs (a Quadro P400 or a GTX 1060 next to V100s, sm_61)
  # was compiled for too and could stop the build (#56). It becomes the list of those cards' own architectures here:
  # below sm_60 is left out, and so is Pascal when a Volta or newer card is there (a Pascal-only PC keeps it:
  # experimental); none left is an error that says why. A PC with no GPU visible at all (a build server, a container
  # without the cards) is its own error, naming the flag: native cannot pick an architecture for itself there, and a
  # silent default would build for a card the PC does not have - the mistake the sm_75 default made on a 3090 box
  # (above), one card over. The cache keeps "native", so a later configure looks again.
  if(CMAKE_CUDA_ARCHITECTURES MATCHES "native")
    set(_found)
    if(CMAKE_CUDA_ARCHITECTURES_NATIVE)
      foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES_NATIVE)
        string(REGEX REPLACE "-.*$" "" _base "${_a}")
        if(_base MATCHES "^[0-9]+$")
          list(APPEND _found "${_base}")
        endif()
      endforeach()
    endif()
    list(REMOVE_DUPLICATES _found)
    if(NOT _found)
      message(FATAL_ERROR
        "CMAKE_CUDA_ARCHITECTURES=native, but no GPU of this PC's was detected (nvcc's native detection returned "
        "'${CMAKE_CUDA_ARCHITECTURES_NATIVE}'): name the architecture, e.g. -DCMAKE_CUDA_ARCHITECTURES=70 "
        "(or CUDAARCHS=70).")
    endif()
    set(_volta OFF)
    foreach(_base IN LISTS _found)
      if(NOT _base LESS 70)
        set(_volta ON)
      endif()
    endforeach()
    set(_kept)
    set(_left)
    foreach(_base IN LISTS _found)
      if(_base LESS 60 OR (_volta AND _base LESS 70))
        list(APPEND _left "sm_${_base}")
      else()
        list(APPEND _kept "${_base}")
      endif()
    endforeach()
    if(NOT _kept)
      message(FATAL_ERROR
        "CMAKE_CUDA_ARCHITECTURES=native, but none of this PC's GPUs (${CMAKE_CUDA_ARCHITECTURES_NATIVE}) is one Saguaro "
        "builds for (compute capability 6.0 or newer): name the architecture, e.g. -DCMAKE_CUDA_ARCHITECTURES=70.")
    endif()
    if(_left)
      list(JOIN _left ", " _left_s)
      message(STATUS "Saguaro: CMAKE_CUDA_ARCHITECTURES=native left out ${_left_s} (a display card beside the GPUs)")
    endif()
    set(CMAKE_CUDA_ARCHITECTURES "${_kept}")
  endif()
  foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX REPLACE "-.*$" "" _base "${_a}")     # 120-real / 120-virtual are still 120
    # Developed on sm_120 (RTX 50) and Volta (sm_70: GLM, maya-ds4 and maya-mm3 run on V100s); GLM also builds for
    # Pascal (sm_6x, experimental - saguaro.py's MIN_CC).  Below sm_60 is refused.  maya-mm3 is built for sm_70 and
    # newer only (its kernels take more than Pascal's 4 KB of parameters: _mm3_archs below).
    if(_base STREQUAL "native" OR _base STREQUAL "all" OR _base STREQUAL "all-major")
      continue()
    endif()
    if(_base LESS 60)
      message(FATAL_ERROR
        "Saguaro needs an NVIDIA GPU of compute capability 6.0 or newer (Pascal experimental, Volta / V100 and the "
        "RTX 20 / 30 / 40 / 50 series), but CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}'.")
    endif()
  endforeach()
  message(STATUS "Saguaro: CUDA enabled, arch ${CMAKE_CUDA_ARCHITECTURES}")
  # (D-014's unknown-card path, the PTX half: every CUDA target of this build also embeds PTX - a compute image,
  #  no SASS - for the newest architecture of this list, so a card newer than every architecture named here JIT-
  #  compiles that PTX at load instead of failing with no kernel image for it.  cmake/cuda_ptx.cmake's helper is
  #  the rule in one place - the per-target arch filters below (maya-mm3's, saguaro-ik2's, saguaro-ling's,
  #  engines/qfn's) call it again on their own lists, where a filter can drop the entry: saguaro-ik2's 90 becomes
  #  90a there, whose compute_90a PTX no newer card can JIT, and the generic 90-virtual beside it is what an
  #  sm_100-and-newer card compiles.)
  include(${CMAKE_CURRENT_LIST_DIR}/cmake/cuda_ptx.cmake)
  maya_cuda_embed_ptx(CMAKE_CUDA_ARCHITECTURES CMAKE_CUDA_ARCHITECTURES)
  # Pascal (sm_6x - a "native" build on a Tesla P40, as saguaro.py's arch_setting() asks for below sm_75): GP102 / GP104
  # cache global loads in L2 only unless the code is compiled to cache them in L1 as well, and the decode's GEMVs - many
  # small loads of weights, scales and the q8_1 activations every warp of a block reads - starve there (Maya-L's Q6_K
  # dense GEMV ran at a quarter of a P40's bandwidth or less).  -dlcm=ca caches them in L1, as Volta and newer do by
  # default: two P40s, decode 9.7 -> 16.9 tok/s with Maya-L and 9.4 -> 28.0 with Maya-S24, the same answers (#212).
  # A build for sm_70 and newer only is unchanged.  The flag is a per-target option of the Maya engines' targets -
  # the ones #212 measured - applied by the block after their definitions below, NOT a global CMAKE_CUDA_FLAGS
  # append: since beta.2 engines/qfn joins this build with add_subdirectory and a global flag leaks into it
  # (issue #30 - on two P40s the flag alone cost QFN ~5 %, decode and prompt reads; p40_down_q6's 80 -> 81
  # registers loses a block per SM), and a mixed-arch build must not slow the sm_70+ code either
  # (docs/design/arch14/arch14-kernel-libs.md heads the per-target property).
  set(_maya_pascal_dlcm OFF)
  set(_maya_archs "${CMAKE_CUDA_ARCHITECTURES}")
  if(_maya_archs MATCHES "native")
    set(_maya_archs "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
  endif()
  foreach(_a IN LISTS _maya_archs)
    string(REGEX REPLACE "-.*$" "" _base "${_a}")
    if(_base MATCHES "^6[0-9]$")
      set(_maya_pascal_dlcm ON)
      message(STATUS "Saguaro: Pascal (sm_${_base}): global loads cached in L1 (-Xptxas -dlcm=ca, per Maya target)")
      break()
    endif()
  endforeach()
  # CMake links CUDA code with the static runtime (CMAKE_CUDA_RUNTIME_LIBRARY's default); on Windows the same runtime
  # must be named here too - MSVC's linker refuses cudart_static.lib and cudart.lib (the DLL's) in one program,
  # where Linux's takes the first of the duplicates
  if(WIN32)
    set(_maya_gpu_runtime_target CUDA::cudart_static)
  else()
    set(_maya_gpu_runtime_target CUDA::cudart)
  endif()
  set(_maya_gpu_blas_target CUDA::cublas)
  set(_maya_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
elseif(MAYA_ENABLE_HIP)
  set(_maya_gpu_runtime_target maya_hip_runtime)
  set(_maya_gpu_blas_target roc::hipblas)
  set(_maya_gpu_include_directories ${MAYA_HIP_COMPAT_INCLUDE_DIR})
endif()

# Warnings live on an INTERFACE target the project's own code links, NOT in add_compile_options: applied
# globally they would also hit FetchContent'd Catch2, whose -W4 warnings are not this project's to fix and
# whose /WX failures would be indistinguishable from our own.
#
# Every flag is guarded by COMPILE_LANGUAGE:CXX.  Without that guard nvcc receives bare `/W4 /utf-8` and dies
# with "A single input file is required for a non-link phase" - it parses them as inputs rather than host
# flags.  Host flags for CUDA must go through -Xcompiler, which is what COMPILE_LANGUAGE:CUDA does below.
add_library(maya_warnings INTERFACE)
if(_maya_clang_cl)
  # clang-cl (D-021): MSVC's warning spellings - /W4 /utf-8, /WX under MAYA_WERROR - the one compiler family's own
  # dialect, the levels the MSVC half of this build already uses.  (-Wall / -Wextra do compile under clang-cl too -
  # engines/qfn's Windows build passes them through strata_warnings' compiler-ID genex - but they are the GCC and
  # Clang-in-GNU-mode spellings, and /W4 is cl's own.)  CUDA's host code is cl whatever compiles the C++, so
  # -Xcompiler=/W4 stands as under MSVC.  HIP keeps -Wall / -Wextra: ROCm's clang compiles those files, not
  # clang-cl.
  target_compile_options(maya_warnings INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:/W4>
    $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4>
    $<$<COMPILE_LANGUAGE:HIP>:-Wall>
    $<$<COMPILE_LANGUAGE:HIP>:-Wextra>)
  if(MAYA_WERROR)
    target_compile_options(maya_warnings INTERFACE
      $<$<COMPILE_LANGUAGE:CXX>:/WX>
      $<$<COMPILE_LANGUAGE:HIP>:-Werror>)
  endif()
else()
  target_compile_options(maya_warnings INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wall>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wextra>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/W4>
    $<$<COMPILE_LANGUAGE:HIP>:-Wall>
    $<$<COMPILE_LANGUAGE:HIP>:-Wextra>)
  if(MAYA_WERROR)
    target_compile_options(maya_warnings INTERFACE
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/WX>
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Werror>
      $<$<COMPILE_LANGUAGE:HIP>:-Werror>)
  endif()
endif()

# ---- maya_artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(maya_artifact INTERFACE)
target_include_directories(maya_artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(maya_artifact INTERFACE maya_warnings)

# ---- maya_mem_planner --------------------------------------------------------
# The pure mem::Planner (PLAN-migration P2 item 8; CTX-3, CTX-3a, MEM-4), moved here by the P2 integration
# (PLAN-int-14b step 3, ref/P3-BREAKDOWN.md Q3): the header now lives at
# runtime/mem/include/saguaro/mem/planner.hpp under namespace saguaro::mem, with the rest of the runtime/mem
# libraries.  Defined OUT of the MAYA_BUILD_TESTS guard so P3's load - the runtime's first consumer - links it
# without tests.  The mem-plan CLI and the table test stay under the guard (dev tools / a test).
add_library(maya_mem_planner INTERFACE)
target_include_directories(maya_mem_planner INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/runtime/mem/include)
target_link_libraries(maya_mem_planner INTERFACE maya_warnings)

# ---- saguaro_mem_mac_pressure ------------------------------------------------
# 1.4 P3 item 19 / MU-3 (ref/DESIGN-metal-unify.md 4's "macOS pressure", 6's MU-3 row; ref/SPEC-saguaro.md
# MEM-9, MEM-14): PressureMonitor's Mac sampler - the thin adapter
# (runtime/mem/platform/mac/mac_pressure.cpp), which maps macOS's figures
# (kern.memorystatus_vm_pressure_level, kern.memorystatus_level, hw.memsize, task_vm_info.phys_footprint,
# iogpu.wired_limit_mb, vm.swapusage) to MacUseFigures; the reads themselves are
# runtime/mem/platform/mac/mac_memory.hpp's (MU-5: one sampler per fact, the Metal engine's too).  Every
# decision is the pure header (saguaro/mem/mac_pressure.hpp), driven on Linux by mac_pressure_test's
# recorded Mac-like samples; the adapter is macOS-only, so the target exists only under APPLE - the Linux
# build never compiles it and the Mac build verifies it (REPORT-mu-3-mac-pressure.md lists the checks).
if(APPLE)
  add_library(saguaro_mem_mac_pressure STATIC runtime/mem/platform/mac/mac_pressure.cpp)
  target_include_directories(saguaro_mem_mac_pressure PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/mem/include ${CMAKE_CURRENT_SOURCE_DIR}/runtime/mem)
  target_link_libraries(saguaro_mem_mac_pressure PUBLIC maya_warnings)
endif()

# ---- saguaro_platform_lock ---------------------------------------------------
# p3-memory-modes (1.4 P3 item 8; ref/ARCH-saguaro.md 5.7 "Host locking per OS"; ref/SPEC-saguaro.md
# MEM-11, ERR-12; ref/DECISIONS.md D-008, D-020): the platform lock library -
# runtime/platform/include/saguaro/platform/lock.hpp + runtime/platform/src/lock.cpp.  Defined OUT
# of the MAYA_BUILD_TESTS guard so P3's load links it without tests (the maya_mem_planner pattern):
# Linux mlock of 2 MiB-aligned arenas then DMA registration via the Ledger backend, ROCm
# hipHostMalloc within TTM (a lock counted only when VmPin shows it), Windows
# SetProcessWorkingSetSizeEx + VirtualLock (compile-only off Windows), macOS the wired-limit check
# (the Metal heaps are P10 - the load line says so).  The pin check reads /proc/self/status's
# VmLck / VmPin and RLIMIT_MEMLOCK - the fix line's numbers (D-020's stop with the numbers and
# the fix).  The CPU unit test (runtime/platform/tests/lock_test.cpp, below) runs it against fake
# /proc/self/status and fake rlimits - no GPU, no root, no real lock.
add_library(saguaro_platform_lock STATIC runtime/platform/src/lock.cpp)
target_include_directories(saguaro_platform_lock PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime/platform/include
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime/mem/include)
# (MU-5: lock.cpp's macOS arm reads the wired limit through runtime/mem/platform/mac/mac_memory.hpp)
target_include_directories(saguaro_platform_lock PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/runtime/mem)
target_link_libraries(saguaro_platform_lock PUBLIC maya_warnings)

# ---- saguaro_conv_claims --------------------------------------------------
# P3 item 1 (PLAN-p3-claims-lib): the conversation claim book (SPEC MEM-6, CTX-1, CTX-2, SCHED-3;
# ARCH 5.4; D-001) - runtime/conv/include/saguaro/conv/claims.hpp, namespace saguaro::conv.
# Header-only and pure like maya_artifact (ARCH 0's library rule; P3-BREAKDOWN Q3's ledger-lib
# pattern: header-only + a CPU test from the first commit); it reads the compiled tuning table's
# answer_reserve (include/saguaro/config/tuning_table_generated.hpp) and nothing else.  P3's grow
# path (p3-grow-path, wave C) links it; main() only calls it (PLAN P3 item 14).
add_library(saguaro_conv_claims INTERFACE)
target_include_directories(saguaro_conv_claims INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime/conv/include
  ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(saguaro_conv_claims INTERFACE maya_warnings)
# ---- saguaro_experts_residency ------------------------------------------------
# PLAN-rt-experts-residency step 2 (1.4.x; the second-stage ports wait on it): experts::Residency, the one
# place that decides where each expert lives (ARCH 1's `experts/` row; ARCH 2.1's residency thread) -
# runtime/experts/include/saguaro/experts/residency.hpp + src/residency.cpp, namespace saguaro::experts.
# Pure host policy: no device call, no engine, no GPU.  The bytes move through Mover (upload / drop /
# compute on the CPU) that the engine or the arena implements; it depends on that interface, never on
# mem::DeviceArena (which saguaro/q1-rt-device-arena is writing).  Defined OUT of the MAYA_BUILD_TESTS
# guard like maya_mem_planner and saguaro_conv_claims, so the second-stage ports link it without tests;
# its CPU tests (runtime/experts/tests/) sit beside it under the guard.
add_library(saguaro_experts_residency STATIC runtime/experts/src/residency.cpp)
target_include_directories(saguaro_experts_residency PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime/experts/include)
target_link_libraries(saguaro_experts_residency PUBLIC maya_warnings)
# ---- saguaro_experts_tier -----------------------------------------------------
# The bytes behind the residency rules (docs/design/EXPERTS-ON-HOST.md): the RAM store and the drive behind one
# ExpertSource, the upload ring's bookkeeping and the CPU lane's split.  Host code, no device call.  Only host_mem.cpp
# sees the QFN engine's headers (its NUMA mappings and address ranges), as saguaro_artifact's gguf_source.cpp does.
add_library(saguaro_experts_tier STATIC runtime/experts/src/source.cpp runtime/experts/src/ram_store.cpp
  runtime/experts/src/file_tier.cpp runtime/experts/src/host_mem.cpp runtime/experts/src/upload_ring.cpp
  runtime/experts/src/cpu_lane.cpp engines/qfn/src/platform/numa.cpp)
target_include_directories(saguaro_experts_tier PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/runtime/mem/include
  ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(saguaro_experts_tier PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engines/qfn/include)
find_package(Threads REQUIRED)
target_link_libraries(saguaro_experts_tier PUBLIC saguaro_experts_residency Threads::Threads)
# ---- maya_exec_choose --------------------------------------------------------
# The pure exec::choose (PLAN-migration P9 item 1; PLAT-3): one parallel plan for every engine - the layer
# split / tensor parallel / expert parallel per card set, the link each step's traffic takes (NVLink, P2P on
# one socket, the host bounce across sockets, none), and the expected per-step cost, from probed topology
# facts.  The measured rules are data (runtime/exec/include/saguaro/exec/rules.hpp's table), not code.
# Header-only and defined OUT of the MAYA_BUILD_TESTS guard like maya_mem_planner: P9 item 3 switches the
# engines one at a time, each only where its G3 is at least today's speed, and each links this without
# tests.  No engine reads it yet.
add_library(maya_exec_choose INTERFACE)
target_include_directories(maya_exec_choose INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/runtime/exec/include)
target_link_libraries(maya_exec_choose INTERFACE maya_warnings)

# ---- maya_exec_comm ---------------------------------------------------------
# The exec::Comm implementations (PLAN-migration P9 item 2; ARCH 6): one interface, the implementations
# chosen per link - NCCL/RCCL for the collectives (SAGUARO_EXEC_NCCL), cudaMemcpyPeerAsync /
# hipMemcpyPeerAsync where the pair has P2P (SAGUARO_EXEC_CUDA / SAGUARO_EXEC_HIP), the pinned host bounce
# across sockets or without it, and NullComm for the one-card case.  Header-only; the toolkit layers are
# behind their build flags, so a CPU-only build compiles the interface, the per-pair pick and the bounce
# path's chunking with no toolkit at all (the tests do exactly that).  No engine links it yet: P9 item 3
# switches them one at a time, each only where its G3 is at least today's speed.
add_library(maya_exec_comm INTERFACE)
target_include_directories(maya_exec_comm INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/runtime/exec/include)
target_link_libraries(maya_exec_comm INTERFACE maya_exec_choose)

# ---- comm_bench ----------------------------------------------------------------
# The bench that decides where each engine switches to exec::Comm (PLAN-p9-comm-bench; PLAN-migration P9 item
# 3's "each engine switched only where its G3 is at least today's"): for each card pair the box has, the
# engines' real message sizes (tools/bench/comm_bench/sizes.hpp - every figure cited to the engine code it is
# read from) timed through each exec::Comm implementation AND through the engine's current path where it can
# be called standalone, median of 200 with warm-up 20, table + JSON.  The toolkit layers sit behind the
# bench's own flags so a CPU-only configure still builds the --fake flow (the CPU tests' shape); the card
# runs are the manager's (exact commands in REPORT-p9-comm-bench.md).  Built unconditionally - it is a tool,
# and the fake run is its own test's flow.
option(MAYA_COMM_BENCH_CUDA "Build comm_bench against the CUDA device layer (SAGUARO_EXEC_CUDA)" OFF)
option(MAYA_COMM_BENCH_HIP "Build comm_bench against the HIP device layer (SAGUARO_EXEC_HIP)" OFF)
option(MAYA_COMM_BENCH_NCCL "Build comm_bench's collectives against NCCL/RCCL (SAGUARO_EXEC_NCCL)" OFF)
if(MAYA_COMM_BENCH_CUDA AND MAYA_COMM_BENCH_HIP)
  message(FATAL_ERROR "MAYA_COMM_BENCH_CUDA and MAYA_COMM_BENCH_HIP are separate backends; enable only one")
endif()
find_package(Threads REQUIRED)
add_executable(comm_bench tools/bench/comm_bench/comm_bench.cpp src/ds4/ds4_host_ar.cpp)
target_link_libraries(comm_bench PRIVATE maya_exec_comm maya_warnings Threads::Threads)
if(MAYA_COMM_BENCH_CUDA)
  find_package(CUDAToolkit REQUIRED)
  target_compile_definitions(comm_bench PRIVATE SAGUARO_EXEC_CUDA=1)
  target_link_libraries(comm_bench PRIVATE CUDA::cudart)
endif()
if(MAYA_COMM_BENCH_HIP)
  find_package(hip CONFIG REQUIRED)
  target_compile_definitions(comm_bench PRIVATE SAGUARO_EXEC_HIP=1 MAYA_USE_HIP=1)
  target_link_libraries(comm_bench PRIVATE hip::host)
endif()
if(MAYA_COMM_BENCH_NCCL)
  find_path(NCCL_INCLUDE_DIR nccl.h)
  find_library(NCCL_LIBRARY nccl)
  if(NOT NCCL_INCLUDE_DIR OR NOT NCCL_LIBRARY)
    message(FATAL_ERROR "MAYA_COMM_BENCH_NCCL needs NCCL/RCCL (nccl.h + libnccl)")
  endif()
  target_compile_definitions(comm_bench PRIVATE SAGUARO_EXEC_NCCL=1)
  target_include_directories(comm_bench PRIVATE ${NCCL_INCLUDE_DIR})
  target_link_libraries(comm_bench PRIVATE ${NCCL_LIBRARY})
endif()

# ---- saguaro_artifact --------------------------------------------------------
# The artifact leaf (PLAN-migration P8 item 3, ref/ARCH-saguaro.md section 11): artifact::Source, the one
# artifact reader, and its first adapters - GgufSource (over the engine's multi-shard GGUF reader) and
# QfnSource (over the QFN pack folder the engine reads today).  A leaf utility like runtime/mem: defined out
# of the MAYA_BUILD_TESTS guard so P3's load links it without tests.  The engines' own readers stay as they
# are until each engine's switch-over job (P8 item 3 switches nothing); the parity test in
# runtime/artifact/tests/ pins QfnSource's bytes against the engine's current reader.  GgufSource's adapter
# is the only piece that sees the engine's headers (saguaro_qfn/artifact/gguf_reader.hpp), and it sees them
# behind a pimpl in its .cpp, so the PUBLIC include path stays free of engines/qfn.
add_library(saguaro_artifact STATIC runtime/artifact/src/source.cpp runtime/artifact/src/gguf_source.cpp
                                                       runtime/artifact/src/qfn_source.cpp)
target_include_directories(saguaro_artifact PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/runtime/artifact/include)
# GgufSource wraps the engine's GGUF reader (saguaro_qfn/artifact/gguf_reader.hpp) behind a pimpl, so only this
# library's own translation units see engines/qfn - the PUBLIC include path stays free of it.
target_include_directories(saguaro_artifact PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engines/qfn/include)
target_link_libraries(saguaro_artifact PUBLIC maya_warnings)

# ---- maya_sample -----------------------------------------------------------
# The one sampler (PLAN-migration P8 item 1, A9 2.6; ref/ARCH-saguaro.md 3.1 and 8): header-only under
# runtime/sample/include/saguaro/sample/, namespace saguaro::sample - the chain (types, rng, mask, chain,
# accept) and the Sampler dispatch (host reference now, engine backend table for the device path).  Params
# is field-for-field QFN's SamplerParams, which P7 aliases onto this.  Defined OUT of the MAYA_BUILD_TESTS
# guard like maya_mem_planner: the engines link it without tests.  recorded_logits.inc pins the reference
# math's picks bit-for-bit against the tree's own host twins.
add_library(maya_sample INTERFACE)
target_include_directories(maya_sample INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/runtime/sample/include)
target_link_libraries(maya_sample INTERFACE maya_warnings)

if(MAYA_BUILD_TESTS)
  add_executable(exl3_hip_scalar_policy_test tests/exl3_hip_scalar_policy_test.cpp)
  add_test(NAME exl3_hip_scalar_policy_test COMMAND exl3_hip_scalar_policy_test)
  add_executable(ds4_path_policy_test tests/ds4_path_policy_test.cpp)
  add_test(NAME ds4_path_policy_test COMMAND ds4_path_policy_test)
  # shared-mode-134 S3: the RAM give-back rule every engine shares (include/saguaro/platform/give_back.hpp; no GPU)
  add_executable(give_back_policy_test tests/give_back_policy_test.cpp)
  target_include_directories(give_back_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME give_back_policy_test COMMAND give_back_policy_test)
  # p3-displace-policy: displacement by base rank and the equal-rank deadlock break (SCHED-9, SCHED-9a;
  # D-030, D-032): the victim pick and the break, plus ARCH 5.4's termination property, on CPU
  # (runtime/sched/include/saguaro/sched/displace.hpp; no GPU, no CUDA)
  add_executable(displace_test runtime/sched/tests/displace_test.cpp)
  target_include_directories(displace_test PRIVATE runtime/sched/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(displace_test PRIVATE maya_warnings)
  add_test(NAME displace_test COMMAND displace_test)
  # rt-scheduler: sched::Scheduler - the one decision per step (SCHED-1..6, SCHED-8, SCHED-11; LIFE-5;
  # ARCH 2.2, 2.5, 7; D-004, D-018, D-032; Ken 12-10's no-solo-path): admission order + aging, the
  # read-slice order, the stop, the draft split, the waits - every rule the plan names, on a simulated
  # clock (runtime/sched/tests/scheduler_test.cpp; no GPU, no CUDA)
  add_executable(scheduler_test runtime/sched/tests/scheduler_test.cpp)
  target_include_directories(scheduler_test PRIVATE runtime/sched/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(scheduler_test PRIVATE maya_warnings)
  add_test(NAME scheduler_test COMMAND scheduler_test)
  add_executable(draft_width_test runtime/sched/tests/draft_width_test.cpp runtime/sched/src/draft_width.cpp)
  target_include_directories(draft_width_test PRIVATE runtime/sched/include)
  target_link_libraries(draft_width_test PRIVATE maya_warnings)
  add_test(NAME draft_width_test COMMAND draft_width_test)
  # port-cgroup-free-mem: the one RAM helper for the src/ engines' decisions - MemAvailable under the cgroup
  # limits, v2 and v1, on fixture directories standing in for /proc and /sys/fs/cgroup (no GPU, no CUDA)
  add_executable(host_ram_test tests/host_ram_test.cpp)
  target_include_directories(host_ram_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(host_ram_test PRIVATE maya_warnings)
  add_test(NAME host_ram_test COMMAND host_ram_test)
  # p2-ledger-lib: the runtime/mem Ledger (MEM-1, MEM-2, observe-only): owner tags, per device + host views,
  # reserve/commit/release/retag, named overheads - the whole ledger on CPU against a fake device backend
  # (runtime/mem/tests/ledger_test.cpp; no GPU, no CUDA)
  find_package(Threads REQUIRED)
  add_executable(mem_ledger_test runtime/mem/tests/ledger_test.cpp)
  target_include_directories(mem_ledger_test PRIVATE runtime/mem/include)
  target_link_libraries(mem_ledger_test PRIVATE maya_warnings Threads::Threads)
  add_test(NAME mem_ledger_test COMMAND mem_ledger_test)
  # mu-1-metal-ledger (1.4 P3; ref/DESIGN-metal-unify.md MU-1): the mtl_rt recording route's host unit test -
  # a fake context drives the route (alloc -> a Ledger entry with the owner and the bytes, free -> the entry
  # gone) on CPU (engines/qfn/metal/tests/mtl_ledger_test.cpp; no GPU, no Metal, no macOS)
  add_executable(mtl_ledger_test engines/qfn/metal/tests/mtl_ledger_test.cpp)
  target_include_directories(mtl_ledger_test PRIVATE engines/qfn/metal/src runtime/mem/include runtime/mem engines/qfn/include)
  target_link_libraries(mtl_ledger_test PRIVATE maya_warnings)
  add_test(NAME mtl_ledger_test COMMAND mtl_ledger_test)
  # PERF-9 on the Mac (metal-unify Q7 (a), the P3 exit's g3-metrics): the Metal K/V growth's pure half - the
  # low-water mark, the growth target, the step's decision and the stall rule (engines/qfn/metal/src/engine/kv_grow.hpp)
  add_executable(kv_grow_test engines/qfn/metal/tests/kv_grow_test.cpp)
  target_include_directories(kv_grow_test PRIVATE engines/qfn/metal/src)
  target_link_libraries(kv_grow_test PRIVATE maya_warnings)
  add_test(NAME kv_grow_test COMMAND kv_grow_test)
  # p3-memory-modes (1.4 P3 item 8; MEM-11, ARCH 5.7 "Host locking per OS", D-020): the platform
  # lock library's CPU test - lock success, the partial-lock stop's numbers and fix (the plan's fake
  # seams: a fake /proc/self/status file and a fake rlimit reader), the ROCm VmPin rule (a lock
  # counts only when VmPin shows it), the Windows / macOS arms' checks and lines, the status
  # parser, the lock arena's refusal and release order, and the ROCm pinned-alloc shape (runtime/
  # platform/tests/lock_test.cpp; no GPU, no CUDA, no root - the real-mlock arm skips itself when
  # the box's RLIMIT_MEMLOCK is under 2 MiB)
  add_executable(lock_test runtime/platform/tests/lock_test.cpp)
  target_link_libraries(lock_test PRIVATE saguaro_platform_lock maya_warnings)
  add_test(NAME lock_test COMMAND lock_test)
  # p2-overheads: the named overheads measured at load (MEM-3, D-007, PLAN-migration P2 item 2): the
  # OverheadMeter's begin/end free-memory-delta windows over the fake backend - the whole measurement path
  # on CPU (runtime/mem/tests/overheads_test.cpp; no GPU, no CUDA)
  add_executable(mem_overheads_test runtime/mem/tests/overheads_test.cpp)
  target_include_directories(mem_overheads_test PRIVATE runtime/mem/include)
  target_link_libraries(mem_overheads_test PRIVATE maya_warnings)
  add_test(NAME mem_overheads_test COMMAND mem_overheads_test)
  # p2-reconcile: the MEM-3 reconcile + the leak detector (ARCH 5.1's per-platform table; observe-only):
  # the reconcile's math, the leak detector and the platform parsers on CPU against a fake backend
  # (runtime/mem/tests/reconcile_test.cpp + runtime/mem/src/platform_use.cpp; no GPU, no CUDA)
  add_executable(mem_reconcile_test runtime/mem/tests/reconcile_test.cpp runtime/mem/src/platform_use.cpp)
  target_include_directories(mem_reconcile_test PRIVATE runtime/mem/include runtime/mem)   # (MU-5: platform/mac/mac_memory.hpp)
  target_link_libraries(mem_reconcile_test PRIVATE maya_warnings)
  add_test(NAME mem_reconcile_test COMMAND mem_reconcile_test)
  # mu-5-mac-facts (1.4 P3 item 17; DESIGN-metal-unify MU-5): the Mac arena-budget arithmetic - keep-free, the
  # footprint cap, the pressure hysteresis, the stepped fill - moved out of the Metal tree (engine/arena_budget.h)
  # into runtime/mem/platform/mac_facts.hpp, pure over plain inputs; its test (the sizes of the Macs the rule was
  # measured on) runs here on CPU (no GPU, no Metal, no macOS - the policy is Linux-tested)
  add_executable(mac_facts_test runtime/mem/tests/mac_facts_test.cpp)
  target_include_directories(mac_facts_test PRIVATE runtime/mem)
  target_link_libraries(mac_facts_test PRIVATE maya_warnings)
  add_test(NAME mac_facts_test COMMAND mac_facts_test)
  # mu-6b (1.4 P4 item 3; DESIGN-metal-unify section 2 rule 2): the Metal decode window's eight state parts,
  # DECLARED as the runtime's ModelSpec::state (saguaro_qfn/core/metal_state.hpp) - the declaration the conversation
  # store saves and restores through mem copies.  Pure header, CPU only: no GPU, no CUDA, no engine, no Metal -
  # the fixed figures are the window's slot_alloc / checkpoint_save byte counts off the compiled geometry, both
  # shapes (Qwen4-35B-A3B, Flash-Next) pinned here (the metal_state_test pattern)
  add_executable(metal_state_test engines/qfn/tests/core/metal_state_test.cpp)
  target_include_directories(metal_state_test PRIVATE
    engines/qfn/include runtime/exec/include runtime/mem/include runtime/sample/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(metal_state_test PRIVATE maya_warnings)
  add_test(NAME metal_state_test COMMAND metal_state_test)
  # p3-broker-lib: the give-way library (MEM-5, MEM-7, MEM-9, MEM-12; D-002, D-008, D-031): the Evictable
  # interface and the Broker over the compiled give-way table (config::kGiveWayOrder, read never retyped),
  # the order's pin (MEM-7: "The order is pinned by a test") and the broker's CPU test
  # (runtime/mem/tests/{giveway_order,broker}_test.cpp; no GPU, no CUDA)
  add_executable(giveway_order_test runtime/mem/tests/giveway_order_test.cpp)
  target_include_directories(giveway_order_test PRIVATE runtime/mem/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(giveway_order_test PRIVATE maya_warnings)
  add_test(NAME giveway_order_test COMMAND giveway_order_test)
  add_executable(broker_test runtime/mem/tests/broker_test.cpp)
  target_include_directories(broker_test PRIVATE runtime/mem/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(broker_test PRIVATE maya_warnings)
  add_test(NAME broker_test COMMAND broker_test)
  # p3-grow-path (PLAN-migration P3 items 1, 2, 3; wave C; ref/ARCH-saguaro.md 5.3 + 5.4; SPEC MEM-5,
  # MEM-6, MEM-7, SCHED-3, CTX-1, CTX-2; D-001, D-002): the glue between the conversation claim book
  # (saguaro::conv::ClaimBook), the give-way broker (saguaro::mem::Broker over config::kGiveWayOrder) and
  # the slot-fit decision - engines/qfn/src/program/grow_path.hpp - pinned on fake evictables: the table's
  # order (ranks 1..7, cost breaking ties inside a rank only), wait instead of end (a shortfall the table
  # cannot serve WAITS, kWaitMemory; an in-flight vision loan WAITS for the encode, kWaitVision; the ONLY
  # end is kAtMaxContext - CTX-1 / Q13: a running answer is never ended for memory), claim growth (inside
  # the claim nothing waits and the broker is not asked, MEM-6; beyond it the same broker call; at max the
  # `length` end) and the conversation adapter's face (HookEvictable).  CPU only: no GPU, no CUDA, no
  # engine (the broker_test pattern); the top `include` is for the compiled give-way table + answer_reserve.
  add_executable(grow_path_test engines/qfn/tests/core/grow_path_test.cpp)
  target_include_directories(grow_path_test PRIVATE
    engines/qfn/src/program runtime/conv/include runtime/mem/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(grow_path_test PRIVATE maya_warnings)
  add_test(NAME grow_path_test COMMAND grow_path_test)
  # q1-fix-140b4-pair: the v1.4.0-beta.4 long-ctx "pair" failure on mortar replayed on a fake 16 GB card
  # (gpu::fake chunks): two conversations to 131072 tokens each through ClaimBook + Broker + the engine's own
  # per-card fit (engines/qfn/src/program/slot_fit_card.hpp) - the fix answers every turn, the beta.4 shape
  # (per-cell ask, no give in the fit) refuses the 16K turn with the expert cache still full.  CPU only.
  add_executable(slot_fit_pair_test engines/qfn/tests/core/slot_fit_pair_test.cpp)
  target_include_directories(slot_fit_pair_test PRIVATE
    engines/qfn/src/program engines/qfn/include src/gpu/fake runtime/conv/include runtime/mem/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(slot_fit_pair_test PRIVATE maya_gpu_fake maya_warnings Threads::Threads)
  add_test(NAME slot_fit_pair_test COMMAND slot_fit_pair_test)
  # batch-slots-regrow (PLAN-batch-slots-regrow): the owed-slot book - engines/qfn/src/program/
  # slot_regrow.hpp - pinned on gpu::fake, the plan's own test: a card that starts short and frees
  # later places every owed slot one at a time (the foreign grab and the engine's carves both count
  # against the fake card), the placed-late line is the plan's verbatim, a request waits for room and
  # is served on a LATE slot, the periodic retry carries the gives that post no event, and a load
  # that placed everything (or nothing) changes nothing.  CPU only: no GPU, no CUDA, no engine
  # (the slot_fit_pair_test pattern); the engine-integrated behaviour is proven by the manager's cards.
  add_executable(slot_regrow_test engines/qfn/tests/core/slot_regrow_test.cpp)
  target_include_directories(slot_regrow_test PRIVATE
    engines/qfn/src/program engines/qfn/include src/gpu/fake ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(slot_regrow_test PRIVATE maya_gpu_fake maya_warnings Threads::Threads)
  add_test(NAME slot_regrow_test COMMAND slot_regrow_test)
  # p3-pause-engine (PLAN-migration P3 item 4; wave C; ref/ARCH-saguaro.md 1.2 + 5.4; SPEC LIFE-8,
  # LIFE-9, SCHED-9, SCHED-9a, MEM-7 steps (8)/(9), DRAFT-3, DET-4; D-001, D-030, D-032): the
  # pause/resume mechanism at the grow path's tail - engines/qfn/src/program/pause_path.hpp -
  # pinned on FAKE park/restore hooks: the broker's needs_pause consults the victim pick first
  # (SCHED-9) then the deadlock break (SCHED-9a), the pick is DEFERRED to the next step boundary
  # (the park runs only there), BPAUSE/sched.pause/sched.deadlock_break go out with it, the resumed
  # one returns to the SAME slot (Q8) at the FRONT of its rank after config::kResumeGraceS of grace
  # (D-032), a seeded request draws the same token at the same position across the pause (Q18/
  # DET-4), and the pinned SCHED-9a shape: two equal-rank growers into a tight (FORCED-style) pool
  # BOTH finish.  CPU only: no GPU, no CUDA, no engine (the grow_path_test pattern).
  add_executable(pause_path_test engines/qfn/tests/core/pause_path_test.cpp)
  target_include_directories(pause_path_test PRIVATE
    engines/qfn/src/program runtime/conv/include runtime/mem/include runtime/sched/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(pause_path_test PRIVATE maya_warnings)
  add_test(NAME pause_path_test COMMAND pause_path_test)
  # p3-binding-probe: the K/V binding probe's selection logic (PLAN-p3-binding-probe step 1; ARCH 5.5, PERF-7,
  # D-025, Q11): choose()'s truth table + the compiled per-backend/OS verdict table on CPU - pure, no GPU, no CUDA
  # (runtime/mem/tests/binding_test.cpp includes only saguaro/mem/binding.hpp)
  add_executable(mem_binding_test runtime/mem/tests/binding_test.cpp)
  target_include_directories(mem_binding_test PRIVATE runtime/mem/include)
  target_link_libraries(mem_binding_test PRIVATE maya_warnings)
  add_test(NAME mem_binding_test COMMAND mem_binding_test)

  # p8-artifact-source: the artifact::Source interface + GgufSource (the engine's multi-shard GGUF reader
  # wrapped, not rewritten) + the open() sniff + files_identity, on tiny synthetic GGUF fixtures
  # (runtime/artifact/tests/source_test.cpp; no GPU, no CUDA, no engine, no model files)
  add_executable(artifact_source_test runtime/artifact/tests/source_test.cpp)
  target_include_directories(artifact_source_test PRIVATE runtime/artifact/include)
  target_link_libraries(artifact_source_test PRIVATE saguaro_artifact maya_warnings)
  add_test(NAME artifact_source_test COMMAND artifact_source_test)
  # the fixtures go under $TMPDIR (the suite runs with TMPDIR=scratch); run from the source root so that
  # resolves to <root>/scratch whatever the build dir is (the glm_layer_parity / mem_planner_test precedent)
  set_tests_properties(artifact_source_test PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # p8-artifact-source step 4: QfnSource's parity proof - the engine's OWN reader (engines/qfn's weights.cpp,
  # compiled unmodified against the gpu::fake shim - the gpu_fake_expert_cache pattern: src/gpu/fake/compat
  # first on the include path) and QfnSource over the SAME tiny fixture pack, proving they list the same
  # tensors and read the same bytes.  No GPU, no CUDA toolkit, no engine binary, no model files.
  add_executable(artifact_qfn_source_test
    runtime/artifact/tests/qfn_source_test.cpp
    engines/qfn/src/core/weights.cpp
    engines/qfn/src/platform/memory.cpp)
  target_include_directories(artifact_qfn_source_test PRIVATE
    src/gpu/fake/compat src/gpu/fake engines/qfn/include runtime/mem/include)
  target_link_libraries(artifact_qfn_source_test PRIVATE
    saguaro_artifact maya_gpu_fake maya_warnings Threads::Threads)
  add_test(NAME artifact_qfn_source_test COMMAND artifact_qfn_source_test)
  set_tests_properties(artifact_qfn_source_test PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                         TIMEOUT 120)
  # p8-one-sampler: the one sampler's chain and its recorded-logits bit-identity proof (PLAN-migration P8
  # item 1, A9 2.6): sample_chain_test.cpp replays recorded_logits.inc - the reference math's picks, recorded
  # from the tree's own host twins (sampler_parity.cpp's mirrors) - plus the chain order's observability, the
  # penalty shape, the mask hook, the greedy floor's edges and the Sampler's host dispatch (no GPU, no CUDA)
  add_executable(sample_chain_test runtime/sample/tests/sample_chain_test.cpp)
  target_link_libraries(sample_chain_test PRIVATE maya_sample)
  add_test(NAME sample_chain_test COMMAND sample_chain_test)
  # host-logprobs-142: the model host's log-probabilities - the port's host reference (src/ds4's) against a plain
  # log-softmax in double, the penalties and the bias as the sampler applies them, the top list's order and the k's
  # clamp, and the blp's fields read back as the server reads them (no GPU, no model)
  add_executable(sample_logprobs_test runtime/sample/tests/sample_logprobs_test.cpp)
  target_link_libraries(sample_logprobs_test PRIVATE maya_sample)
  add_test(NAME sample_logprobs_test COMMAND sample_logprobs_test)
  # p8-one-sampler: the speculative-acceptance step - saguaro::sample against the engine's own twin
  # (engines/qfn/include/saguaro_qfn/core/spec_prob.hpp) bit for bit over a 20000-case battery, the point-mass /
  # prefix / method rules, and the distribution-invariance chi-square at temperatures {0, 0.6, 1.0, 1.5}
  # against two adversarial drafters (no GPU, no CUDA)
  add_executable(sample_accept_test runtime/sample/tests/sample_accept_test.cpp)
  target_include_directories(sample_accept_test PRIVATE engines/qfn/include)
  target_link_libraries(sample_accept_test PRIVATE maya_sample)
  add_test(NAME sample_accept_test COMMAND sample_accept_test)
  if(NOT WIN32)   # gguf_lite.cpp / ref_quant.cpp map with mmap (POSIX); the Windows build sets MAYA_BUILD_TESTS=OFF
    # p8-metal-gguf-readers step 1b/1d: the QM parity proof - the Metal tree's OWN GGUF reader, kept frozen at
    # tests/ref/gguf_lite.cpp after step 1d moved it out of engines/qfn/metal/src (it is the old parser the
    # engine switched off, compiled here on Linux beside the REAL ref:: block geometry it uses for tensor byte
    # counts), and the shared GgufSource over the SAME tiny synthetic GGUF, proving they list the same tensors
    # (names, shapes, types, byte counts, file offsets) and the same metadata, and that the engine's model
    # container (model_file.hpp) reproduces the old parser's view.  No GPU, no Metal, no model files.
    add_executable(metal_gguf_lite_parity_test
      tests/metal_gguf_lite_parity_test.cpp
      tests/ref/gguf_lite.cpp
      engines/qfn/metal/src/ref_quant.cpp)
    target_include_directories(metal_gguf_lite_parity_test PRIVATE
      tests/ref engines/qfn/metal/src engines/qfn/include)
    # the ggml block-geometry headers ref_quant.cpp transcribes from: SYSTEM, so their own warnings stay out
    # of a -Wall -Wextra (maya_warnings) build
    target_include_directories(metal_gguf_lite_parity_test SYSTEM PRIVATE engines/qfn/third_party/ggml)
    target_link_libraries(metal_gguf_lite_parity_test PRIVATE saguaro_artifact maya_warnings m)
    add_test(NAME metal_gguf_lite_parity_test COMMAND metal_gguf_lite_parity_test)
    set_tests_properties(metal_gguf_lite_parity_test PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    # PLAN-mac-chain-tools step 3: the engine's model-LOADING rules shared with the timing tools
    # (engines/qfn/metal/src/engine/chain_load.hpp) pinned on Linux - tensor lookup by name over a
    # synthetic single and SPLIT GGUF (the UD-Q4_K_XL shape: shard 1 metadata-only), the chunked wrap's
    # span / moe_rebase / chunk-index rules and their fit property, and the HC read's Q8_0 rule (the
    # zero-byte buffer: a file whose HC matrices are Q8_0 already, plus the stale dq unit and the v2
    # expert tiles).  No GPU, no Metal, no model files; ref_quant.cpp supplies the real block geometry.
    add_executable(chain_load_test
      tests/chain_load_test.cpp
      engines/qfn/metal/src/ref_quant.cpp)
    target_include_directories(chain_load_test PRIVATE engines/qfn/metal/src engines/qfn/include)
    target_include_directories(chain_load_test SYSTEM PRIVATE engines/qfn/third_party/ggml)
    target_link_libraries(chain_load_test PRIVATE saguaro_artifact maya_warnings m)
    add_test(NAME chain_load_test COMMAND chain_load_test)
    set_tests_properties(chain_load_test PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endif()
  # the X14 layer-major chunk grouping behind SAGUARO_DS4_READ_GROUP: the group order (a permutation of the run's
  # (chunk, layer) units for every size) and the byte maths (src/ds4/ds4_read_group.hpp; no GPU, no CUDA)
  add_executable(ds4_read_group_test tests/ds4_read_group_test.cpp)
  add_test(NAME ds4_read_group_test COMMAND ds4_read_group_test)
  add_executable(ds4_tp_kind_test tests/ds4_tp_kind_test.cpp)
  add_test(NAME ds4_tp_kind_test COMMAND ds4_tp_kind_test)
  # (bl20) the elastic take's tensor-parallel group arithmetic: the even-split check (the members' tails lay out
  # identically, one granule index covering the same slots on each) and the group granule count - the header
  # ds4_elastic_group.hpp uses, no GPU, no CUDA
  add_executable(ds4_elastic_group_test tests/ds4_elastic_group_test.cpp)
  add_test(NAME ds4_elastic_group_test COMMAND ds4_elastic_group_test)
  add_executable(ds4_draft_placement_test tests/ds4_draft_placement_test.cpp)
  add_test(NAME ds4_draft_placement_test COMMAND ds4_draft_placement_test)
  # SAGUARO_DS4_READER_PIN's rule: which CPUs a GPU's prompt-path readers pin to - its NUMA node's physical cores
  # (src/ds4/ds4_reader_pin.hpp; no GPU, no CUDA - as the lines above)
  if(NOT APPLE)   # (ds4_os.hpp reads with O_DIRECT and posix_fadvise: no Mac build of that engine)
    add_executable(ds4_reader_pin_test tests/ds4_reader_pin_test.cpp)
    add_test(NAME ds4_reader_pin_test COMMAND ds4_reader_pin_test)
  endif()
  # a verify window's shared-expert stream rule (DS4_STREAM_SHARED, off by default): tokens per expert, the threshold
  # prefix and its slot cap, the counter's histogram - the header lane_take_win uses, no GPU, no engine
  add_executable(ds4_win_shared_test tests/ds4_win_shared_test.cpp)
  add_test(NAME ds4_win_shared_test COMMAND ds4_win_shared_test)
  add_executable(ds4_prefill_stats_test tests/ds4_prefill_stats_test.cpp)
  add_test(NAME ds4_prefill_stats_test COMMAND ds4_prefill_stats_test)
  # saguaro-ds4's CPU worker pool + IoQueue (src/ds4/ds4_pool.hpp; no GPU): run() with one caller and two at once (#1421)
  find_package(Threads REQUIRED)
  if(NOT APPLE)   # (ds4_os.hpp reads with O_DIRECT and posix_fadvise: no Mac build of that engine)
    add_executable(ds4_pool_test tests/ds4_pool_test.cpp)
    target_include_directories(ds4_pool_test PRIVATE src/ds4)
    target_link_libraries(ds4_pool_test PRIVATE Threads::Threads)
    add_test(NAME ds4_pool_test COMMAND ds4_pool_test 5000)
  endif()
  add_executable(ds4_pcie_test tests/ds4_pcie_test.cpp)
  add_test(NAME ds4_pcie_test COMMAND ds4_pcie_test)
  # the engines' VRAM reserve held for the whole run: the measured figure, the default reserve's rule (#1026)
  add_executable(vram_late_test tests/vram_late_test.cpp)
  add_test(NAME vram_late_test COMMAND vram_late_test)
  add_executable(ds4_ram_slice_test tests/ds4_ram_slice_test.cpp)
  add_test(NAME ds4_ram_slice_test COMMAND ds4_ram_slice_test)
  # maya-ds4 --serve's watchdog: it fires on a request that stopped moving, never on a long one still moving (#539)
  add_executable(ds4_watchdog_test tests/ds4_watchdog_test.cpp)
  add_test(NAME ds4_watchdog_test COMMAND ds4_watchdog_test)
  # the shared background save writer for the src/ engines (include/saguaro/program/bg_writer.hpp, bl10): QFN's
  # SessionDir writer's rules engine-neutral - the delay, claim/urge/wait, the held-bytes cap, flush_until +
  # drop_queued, drain_done (host code only, no GPU, no CUDA - as the tests above)
  add_executable(bg_writer_test tests/bg_writer_test.cpp)
  target_include_directories(bg_writer_test PRIVATE include)
  target_link_libraries(bg_writer_test PRIVATE maya_warnings)
  find_package(Threads REQUIRED)
  target_link_libraries(bg_writer_test PRIVATE Threads::Threads)
  add_test(NAME bg_writer_test COMMAND bg_writer_test)
  # the batch stall detector's policy and state (include/saguaro/program/stall_watch.hpp, PLAN-nhs-other-engines):
  # the no-hard-stalls rule's port from QFN (saguaro/q1-no-hard-stalls) - the bar's parsing, the one-line-per-stall
  # decision, the watch's arm/latch/reset (host code only, no GPU, no CUDA - as the tests above)
  add_executable(stall_watch_test tests/stall_watch_test.cpp)
  target_include_directories(stall_watch_test PRIVATE include)
  target_link_libraries(stall_watch_test PRIVATE maya_warnings Threads::Threads)
  add_test(NAME stall_watch_test COMMAND stall_watch_test)
  # maya-ds4's conversation slot table and its state rules (src/ds4/ds4_slots.hpp, bl11): ram -> writing -> disk,
  # take and drop while writing (claim), the cap loop's pick skipping a writing slot - against a real BgWriter
  # (host code only, no GPU, no CUDA - as the tests above)
  add_executable(ds4_slots_test tests/ds4_slots_test.cpp)
  target_include_directories(ds4_slots_test PRIVATE include)
  target_link_libraries(ds4_slots_test PRIVATE maya_warnings)
  target_link_libraries(ds4_slots_test PRIVATE Threads::Threads)
  add_test(NAME ds4_slots_test COMMAND ds4_slots_test)
  # saguaro-ik2's kept conversations and their folder (src/ik2/ik2_convs.hpp, bl12): the file's round trip,
  # ram -> writing -> folder, unpark and trim while a write is in flight, the synchronous write over the
  # held cap, the engine end's save_all (host code only, no GPU, no CUDA - as the tests above)
  add_executable(ik2_convs_test tests/ik2_convs_test.cpp)
  target_include_directories(ik2_convs_test PRIVATE include src/ik2)
  target_link_libraries(ik2_convs_test PRIVATE maya_warnings Threads::Threads)
  add_test(NAME ik2_convs_test COMMAND ik2_convs_test)
  # maya-ds4's restore points: the one a prompt goes back to, the ones a read keeps (marks= / shared=), the cases
  add_executable(ds4_marks_test tests/ds4_marks_test.cpp)
  target_link_libraries(ds4_marks_test PRIVATE maya_warnings)
  add_test(NAME ds4_marks_test COMMAND ds4_marks_test)
  # maya-ds4 --serve's control lines: STOP / STOP <rid> / PAUSE / PAUSE keep / PAUSE <rid> [keep], the one pure
  # rule the stdin reader calls (src/ds4/ds4_serve_wire.hpp; no GPU, no CUDA - as tests/ling_unit_test.cpp's part 9)
  add_executable(ds4_serve_wire_test tests/ds4_serve_wire_test.cpp)
  target_link_libraries(ds4_serve_wire_test PRIVATE maya_warnings)
  add_test(NAME ds4_serve_wire_test COMMAND ds4_serve_wire_test)
  # DS4_EP's load-time arithmetic (SAGUARO_DS4_EP, X10): the share, the pairs, the pool's greedy pick and the rule
  # the expert-moving engines follow beside it (src/ds4/ds4_ep.hpp; no GPU, no CUDA - as the line above)
  add_executable(ds4_ep_test tests/ds4_ep_test.cpp)
  target_link_libraries(ds4_ep_test PRIVATE maya_warnings)
  add_test(NAME ds4_ep_test COMMAND ds4_ep_test)
  # the per-architecture defaults tables (src/ds4/ds4_arch_defaults.cpp; PLAN-ds4-arch-tables.md, Brief 2 of
  # ref/REPORT-ds4-qfn-ideas.md): the table contents per arch, the user-wins rule and the off-switches -
  # QFN's engines/qfn/src/core/nv_defaults_test.cpp / arch_defaults_test.cpp's shape (host code only, no GPU,
  # no CUDA - as the tests above).  The tables are rows of runtime/tuning/ds4.toml now (PLAN-p6-arch-rows,
  # P6 item 6): the test compiles ds4_arch_defaults.cpp, which reads the generated
  # include/saguaro/config/arch_rows_generated.hpp, so `include` joins the target's path
  add_executable(ds4_arch_defaults_test tests/ds4_arch_defaults_test.cpp src/ds4/ds4_arch_defaults.cpp)
  target_include_directories(ds4_arch_defaults_test PRIVATE include)
  target_link_libraries(ds4_arch_defaults_test PRIVATE maya_warnings)
  add_test(NAME ds4_arch_defaults_test COMMAND ds4_arch_defaults_test)
  # saved conversations' disk reads off the serve thread, one helper for every engine (include/saguaro/program/restore.hpp;
  # no GPU: the reads are file reads and the reader is handed in)
  add_executable(restore_test tests/restore_test.cpp)
  target_include_directories(restore_test PRIVATE include)
  target_link_libraries(restore_test PRIVATE maya_warnings Threads::Threads)
  add_test(NAME restore_test COMMAND restore_test)
  set_tests_properties(restore_test PROPERTIES TIMEOUT 120)
  # the exit save's estimate/budget and the start's .tmp cleanup, one helper for every engine
  # (include/saguaro/program/exit_save.hpp; no GPU)
  add_executable(exit_save_test tests/exit_save_test.cpp)
  target_include_directories(exit_save_test PRIVATE include)
  target_link_libraries(exit_save_test PRIVATE maya_warnings)
  add_test(NAME exit_save_test COMMAND exit_save_test)
  # PLAN-p1-stdout-swap: the engine's stdout carries only protocol lines - the swap (the real stdout's dup for the
  # writer, fd 1 onto stderr), the writer bypassing stdio, the pre-init fallback (include/saguaro/platform/protocol_out.hpp):
  # an engine-like harness prints junk to stdout and the protocol stream stays clean (no GPU)
  add_executable(stdout_swap_test tests/stdout_swap_test.cpp)
  target_include_directories(stdout_swap_test PRIVATE include)
  target_link_libraries(stdout_swap_test PRIVATE maya_warnings)
  add_test(NAME stdout_swap_test COMMAND stdout_swap_test)
  # the saved-conversation folder's cap, one policy for every engine (include/saguaro/program/session_cap.hpp, QFN's
  # session_dir policy; no GPU: real files measured through the stat and disk seams)
  add_executable(session_cap_test tests/session_cap_test.cpp)
  target_include_directories(session_cap_test PRIVATE include)
  target_link_libraries(session_cap_test PRIVATE maya_warnings)
  add_test(NAME session_cap_test COMMAND session_cap_test)
  # PF1: the equal prompt chunks every engine reads in, against QFN's own rule (include/saguaro/program/prompt_chunks.hpp)
  add_executable(prompt_chunks_test tests/prompt_chunks_test.cpp)
  target_include_directories(prompt_chunks_test PRIVATE include engines/qfn/include)
  target_link_libraries(prompt_chunks_test PRIVATE maya_warnings)
  add_test(NAME prompt_chunks_test COMMAND prompt_chunks_test)
  # the elastic take's format rule (PLAN-bl21): which expert formats (a GGUF's MXFP4, native EXL3) may move out of
  # VRAM given the CPU lane's EXL3 kernels (src/ds4/ds4_take_fmt.hpp; no GPU, no CUDA - as the line above)
  add_executable(ds4_take_fmt_test tests/ds4_take_fmt_test.cpp)
  target_link_libraries(ds4_take_fmt_test PRIVATE maya_warnings)
  add_test(NAME ds4_take_fmt_test COMMAND ds4_take_fmt_test)
  # saguaro-ds4's elastic pool's HIP port arithmetic: the 2 MiB allocation step a grow asks the driver for (hy4's
  # G15) and the whole-backed-prefix grant range (hy4's G16), against the shapes grow / release / tail take /
  # tail take-back produce (src/ds4/ds4_elastic_hip.hpp forwards runtime/mem's saguaro/mem/vmm_step.hpp -
  # MANAGER RULING 12-21 Q3 moved the two helpers beside the Backend VMM family; no GPU, no CUDA - as the line above)
  add_executable(ds4_elastic_test tests/ds4_elastic_test.cpp)
  target_include_directories(ds4_elastic_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/runtime/mem/include)
  target_link_libraries(ds4_elastic_test PRIVATE maya_warnings)
  add_test(NAME ds4_elastic_test COMMAND ds4_elastic_test)
  # the pipelined decode's round decisions (SAGUARO_DS4_PIPE, bl41; upstream 1c39385e1): the two-group scheduler's
  # action for every shape of a round - the minimum's bar, the tick's precedence, the hold, the split, the submit
  # (src/ds4/ds4_pipe_sched.hpp; no GPU, no CUDA - as the line above)
  add_executable(ds4_pipe_sched_test tests/ds4_pipe_sched_test.cpp)
  target_link_libraries(ds4_pipe_sched_test PRIVATE maya_warnings)
  add_test(NAME ds4_pipe_sched_test COMMAND ds4_pipe_sched_test)
  # maya-mm3 --serve's control lines: STOP / STOP <rid> / PAUSE / PAUSE keep / PAUSE <rid> [keep] / WRAP, the one
  # pure rule the stdin reader calls (src/mm3/mm3_serve_wire.hpp; no GPU, no CUDA - as tests/ling_unit_test.cpp's
  # pause part, buildable on the tests.yml g++ line)
  add_executable(mm3_serve_wire_test tests/mm3_serve_wire_test.cpp)
  target_link_libraries(mm3_serve_wire_test PRIVATE maya_warnings)
  add_test(NAME mm3_serve_wire_test COMMAND mm3_serve_wire_test)
  # PLAN-pa10: the shared read beat the six non-QFN engines print from inside their chunk loops
  # (include/saguaro/program/read_beat.hpp): the line's format, the ~four-a-second rate limit per rid, the done=
  # belt - host only, no GPU, no CUDA
  add_executable(read_beat_test tests/read_beat_test.cpp)
  target_include_directories(read_beat_test PRIVATE include)   # (read_beat.hpp's saguaro/platform/protocol_out.hpp - p1-stdout-swap's include; the test's own ../include/... path does not put `include` on the search path)
  target_link_libraries(read_beat_test PRIVATE maya_warnings)
  add_test(NAME read_beat_test COMMAND read_beat_test)
  # int-134: the read beat WITHIN a chunk - the engines' layer passes tick, the read's scope beats (no GPU)
  add_executable(read_layers_test tests/read_layers_test.cpp)
  target_include_directories(read_layers_test PRIVATE include)   # (read_layers.hpp -> read_beat.hpp -> saguaro/platform/protocol_out.hpp, as read_beat_test's)
  target_link_libraries(read_layers_test PRIVATE maya_warnings Threads::Threads)
  add_test(NAME read_layers_test COMMAND read_layers_test)
  # GLM's verify-window commit rule (include/saguaro/core/glm_verify_commit.hpp; no GPU - tests.yml builds it too)
  add_executable(glm_verify_commit_test tests/glm_verify_commit_test.cpp)
  target_include_directories(glm_verify_commit_test PRIVATE include)
  target_link_libraries(glm_verify_commit_test PRIVATE maya_warnings)
  add_test(NAME glm_verify_commit_test COMMAND glm_verify_commit_test)
  # maya-ds4's log-probabilities (GEN logprobs=): the reference, the penalties, ties, the kernel's pieces, the LP line
  add_executable(ds4_logprobs_test tests/ds4_logprobs_test.cpp)
  target_link_libraries(ds4_logprobs_test PRIVATE maya_warnings)
  add_test(NAME ds4_logprobs_test COMMAND ds4_logprobs_test)
  # the reader refuses a duplicate tensor name at open, naming it (a synthetic GGUF: no model, no GPU)
  add_executable(gguf_reader_test src/artifact/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE maya_artifact)
  add_test(NAME gguf_reader_test COMMAND gguf_reader_test)
  # --ablate's direction loader: what it takes and what it refuses (synthetic GGUFs: no model, no GPU)
  add_executable(ds4_ablate_test tests/ds4_ablate_test.cpp)
  target_link_libraries(ds4_ablate_test PRIVATE maya_artifact)
  add_test(NAME ds4_ablate_test COMMAND ds4_ablate_test)
   # saguaro-hy4's --kv auto and its pictures' room: what is tried, in which order (src/hy4/hy4_plan.hpp; no GPU)
   add_executable(hy4_plan_test tests/hy4_plan_test.cpp)
   add_test(NAME hy4_plan_test COMMAND hy4_plan_test)
   # saguaro-hy4's HY4_LEND: a lent slot's address, why lending is off, the prompt carve's staging slots, which lent
   # records a prompt carve keeps (src/hy4/hy4_lend.hpp; no GPU)
   add_executable(hy4_lend_test tests/hy4_lend_test.cpp)
   add_test(NAME hy4_lend_test COMMAND hy4_lend_test)
   # saguaro-mm3's saved conversations: which loaded engine may save (neither layout is asked - streamed and
   # resident both), what a refusal says, and the .bin's / a park image's one byte rule (mm3_state_gate.hpp; no GPU)
   add_executable(mm3_state_gate_test tests/mm3_state_gate_test.cpp)
   target_include_directories(mm3_state_gate_test PRIVATE src/mm3)
   add_test(NAME mm3_state_gate_test COMMAND mm3_state_gate_test)
   # saguaro-ik2's offload tier: whole layers by visits a byte, the pools sized in that order, the decode mode's
  # estimate (src/ik2/ik2_tier.hpp; no GPU)
  add_executable(ik2_tier_test tests/ik2_tier_test.cpp)
  add_test(NAME ik2_tier_test COMMAND ik2_tier_test)
  # saguaro-ik2's slot saves under --parallel: which slot conversation SAGUARO_IK2_SLOT_DIR saves before its slot
  # is overwritten (include/saguaro/program/slot_persist.hpp, QFN's slot_persist rule ported; no GPU)
  add_executable(ik2_slot_persist_test tests/ik2_slot_persist_test.cpp)
  target_include_directories(ik2_slot_persist_test PRIVATE include)
  add_test(NAME ik2_slot_persist_test COMMAND ik2_slot_persist_test)
  # saguaro-ik2's CPU lane's size trial: a block's value, the first round's climb cut, the sizes that leave, the
  # trial's end and the size kept, on synthetic block timings (src/ik2/ik2_lane_tune.hpp; no GPU, no clock)
  add_executable(ik2_lane_tune_test tests/ik2_lane_tune_test.cpp)
  add_test(NAME ik2_lane_tune_test COMMAND ik2_lane_tune_test)
  # the Metal engine's CPU reference: every op and block type against a hand-worked value, and (on an x86 that builds
  # it) the NVFP4 row dots and the whole routed expert against the CPU lane (src/ik2/metal/ik2_metal_ref.hpp; no GPU)
  add_executable(ik2_metal_ref_test tests/ik2_metal_ref_test.cpp)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_sources(ik2_metal_ref_test PRIVATE src/ik2/ik2_cpu.cpp)
    target_compile_definitions(ik2_metal_ref_test PRIVATE IK2_MREF_HAVE_CPU_LANE=1)
  endif()
  find_package(Threads REQUIRED)
  target_link_libraries(ik2_metal_ref_test PRIVATE Threads::Threads)
  add_test(NAME ik2_metal_ref_test COMMAND ik2_metal_ref_test)
  # the Metal engine's GGUF reader: arrays, the aligned data start, the quant types' byte counts, the refusals
  # (src/ik2/metal/gguf_ik2.hpp + tests/gguf_synth.hpp; no GPU)
  add_executable(ik2_gguf_ik2_test tests/ik2_gguf_ik2_test.cpp)
  add_test(NAME ik2_gguf_ik2_test COMMAND ik2_gguf_ik2_test)
  # p8-metal-gguf-readers step 2a: the IK2 parity proof - the Metal engine's OWN GGUF reader (gguf_ik2.hpp,
  # header-only plain C++, frozen at tests/ref/ in step 2c) against the shared GgufSource over the SAME tiny
  # synthetic GGUF: the same tensors (names, shapes, types, data-relative offsets, byte counts, payload bytes)
  # and the same metadata - every kind gguf_ik2's rd_val reads (value types 0..9: the small ints, u32, f32,
  # bool, string, and arrays of both), which is the superset GgufSource adds (u64 / i64 / f64) disclosed in the
  # REPORT.  gguf_ik2 maps with mmap (POSIX), so NOT WIN32.  No GPU, no Metal, no model files.
  if(NOT WIN32)
    add_executable(ik2_gguf_parity_test tests/ik2_gguf_parity_test.cpp)
    target_link_libraries(ik2_gguf_parity_test PRIVATE saguaro_artifact maya_warnings m)
    add_test(NAME ik2_gguf_parity_test COMMAND ik2_gguf_parity_test)
    set_tests_properties(ik2_gguf_parity_test PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endif()
  # the Metal engine's host end to end on the CPU ops: a synthetic inkling2_loop GGUF - sliding and full layers,
  # the looped core, NVFP4 and Q8_0 experts - loaded, prompted and decoded (src/ik2/metal/ik2_metal_engine.hpp; no GPU).
  # p8-metal-gguf-readers step 2b: the engine reads its GGUF through the shared artifact reader now (its model
  # container src/ik2/metal/model_file.hpp over GgufSource), so this links saguaro_artifact (its PUBLIC maya_warnings
  # brings -Wall -Wextra); the synthetic model still writes with tests/gguf_synth.hpp's writer.
  add_executable(ik2_metal_engine_test tests/ik2_metal_engine_test.cpp)
  target_link_libraries(ik2_metal_engine_test PRIVATE saguaro_artifact m)
  add_test(NAME ik2_metal_engine_test COMMAND ik2_metal_engine_test)
  # saguaro-hy4's HY4_EG_POPULATE: a mapping's pages walked (src/mm3/mm3_os.hpp; no GPU)
  if(NOT APPLE)   # (ds4_os.hpp reads with O_DIRECT and posix_fadvise: no Mac build of that engine)
    add_executable(hy4_populate_test tests/hy4_populate_test.cpp)
    target_include_directories(hy4_populate_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME hy4_populate_test COMMAND hy4_populate_test)
  endif()
  # saguaro-hy4's rings after rewinds: a resume only where its window's rows are still held (src/hy4/hy4_ring.hpp)
  add_executable(hy4_ring_test tests/hy4_ring_test.cpp)
  add_test(NAME hy4_ring_test COMMAND hy4_ring_test)
  # saguaro-hy4's elastic K/V: the host pin step's byte spans and the VRAM backing regions (src/hy4/hy4_elastic.hpp)
  add_executable(hy4_elastic_test tests/hy4_elastic_test.cpp)
  add_test(NAME hy4_elastic_test COMMAND hy4_elastic_test)
  # maya-hy4's HY4_PSTREAM: the passes, the order their copies and kernels are queued in, the swaps
  # (src/hy4/hy4_pstream.hpp; no GPU)
  add_executable(hy4_pstream_test tests/hy4_pstream_test.cpp)
  add_test(NAME hy4_pstream_test COMMAND hy4_pstream_test)
  # saguaro-hy4's restore points: a prompt that leaves the sequence beyond the rings reads from the latest point before it,
  # every row it reads right (src/hy4/hy4_snap.hpp; no GPU)
  add_executable(hy4_snap_test tests/hy4_snap_test.cpp)
  add_test(NAME hy4_snap_test COMMAND hy4_snap_test)
  # saguaro-hy4's saved conversations: the window the file carries, the header gate a start puts on it, and a
  # streamed layer's rows gathered from tier and drive by position and scattered back (src/hy4/hy4_conv.hpp; no GPU)
  add_executable(hy4_conv_test tests/hy4_conv_test.cpp)
  add_test(NAME hy4_conv_test COMMAND hy4_conv_test)
  # maya-hy4's tensor-parallel Summer: immediate first dispatch after construction must not miss gen=1 (src/hy4/hy4_tp.cpp;
  # no GPU)
  add_executable(hy4_tp_summer_test tests/hy4_tp_summer_test.cpp src/hy4/hy4_tp.cpp)
  target_compile_definitions(hy4_tp_summer_test PRIVATE HY4_TP_HOST_ONLY)
  find_package(Threads REQUIRED)
  target_link_libraries(hy4_tp_summer_test PRIVATE Threads::Threads)
  add_test(NAME hy4_tp_summer_test COMMAND hy4_tp_summer_test)
  # p3-claims-lib item 2: the claim book's property tests over random prompt/max_new/max_context
  # sequences - claim never exceeds max_context, growth inside a claim always succeeds, sum of
  # claims == charged bytes, release returns all, at_max_context only at max_context, and no
  # refusal outcome exists in the API (runtime/conv/tests/claims_test.cpp; no GPU, no CUDA).  This
  # is the registration the plan names "beside mem_ledger_test": the P2 ledger library
  # (runtime/mem) is not on this base yet - it merges with the P2 integration (int-14b,
  # P3-BREAKDOWN Q3/Q4) - and claims_test sits beside it once it lands.
  add_executable(claims_test runtime/conv/tests/claims_test.cpp)
  target_link_libraries(claims_test PRIVATE saguaro_conv_claims)
  add_test(NAME claims_test COMMAND claims_test)
  # Store::settle's three limits (resident, keep / keep_bytes, saved files) name the limit they hit
  # (runtime/conv/tests/store_test.cpp; no GPU, no CUDA).
  add_executable(store_test runtime/conv/tests/store_test.cpp runtime/conv/src/store.cpp runtime/conv/src/session_io.cpp
                            runtime/conv/src/session_log.cpp)
  target_include_directories(store_test PRIVATE include runtime/conv/include runtime/mem/include
    runtime/exec/include runtime/sample/include runtime/artifact/include)
  target_link_libraries(store_test PRIVATE Threads::Threads)
  add_test(NAME store_test COMMAND store_test)
  # hunt-store-143: the conversation store's random stress - a seeded mix of open (create, two chats with one
  # beginning, a shared opening kept as a root and mounted, a fork), extend, edit an earlier turn, park and
  # restore, card and RAM limits that rise and fall, a slow or failing disk, a stop and a new start on the same
  # folder; after every step the state equals a fresh read of the tokens, no cell is counted twice or leaked and
  # no record nobody can free (runtime/conv/tests/store_stress_test.cpp; no GPU, no engine).  The suite runs a
  # fixed set of seeds under 20 s; off the suite --seeds N [--start K] runs N seeds and prints the seed on a
  # failure.  The folders stay under the build tree - inside the worktree, never a temp folder outside it.
  add_executable(store_stress_test runtime/conv/tests/store_stress_test.cpp runtime/conv/src/store.cpp
                            runtime/conv/src/session_io.cpp runtime/conv/src/session_log.cpp)
  target_include_directories(store_stress_test PRIVATE include runtime/conv/include runtime/mem/include
    runtime/exec/include runtime/sample/include runtime/artifact/include)
  target_link_libraries(store_stress_test PRIVATE Threads::Threads)
  target_compile_definitions(store_stress_test PRIVATE STRESS_TEST_DIR="${CMAKE_CURRENT_BINARY_DIR}/store_stress_test_files")
  add_test(NAME store_stress_test COMMAND store_stress_test)
  set_tests_properties(store_stress_test PROPERTIES TIMEOUT 120)
  # PLAN-rt-experts-residency step 3: the five rules each pinned by a test - never an expert skipped
  # (no Turbo here), a step's experts never dropped while it runs, the same input gives the same
  # placement, a give-up of N bytes frees >= N or says how much it could, and the profile file formats
  # of today's engines (STRP, DS4's raw counts, nemochonk's text, GLM's records, --dump-routing traces)
  # read as they are (runtime/experts/tests/residency_test.cpp; no GPU, no CUDA; the fixtures are
  # written under the build tree - inside the worktree, never a temp folder outside it).
  add_executable(experts_residency_test runtime/experts/tests/residency_test.cpp)
  target_link_libraries(experts_residency_test PRIVATE saguaro_experts_residency)
  target_compile_definitions(experts_residency_test PRIVATE
    RESIDENCY_TEST_DIR="${CMAKE_CURRENT_BINARY_DIR}/experts_residency_test_fixtures")
  add_test(NAME experts_residency_test COMMAND experts_residency_test)
  # PLAN-rt-experts-residency step 4: the replay simulator - a synthetic Zipf workload (no recorded
  # routing trace is in the tree, so the plan's fallback applies) replayed through each engine's
  # current residency rule and through experts::Residency at the same slot count; the plan's bar
  # (not worse than QFN's) is the test's own check.  No GPU, no engine, no file I/O: a fake Mover
  # stands in for the byte movement and a fixed-seed LCG makes the trace reproducible.
  add_executable(experts_residency_sim_test runtime/experts/tests/residency_sim_test.cpp)
  target_link_libraries(experts_residency_sim_test PRIVATE saguaro_experts_residency)
  add_test(NAME experts_residency_sim_test COMMAND experts_residency_sim_test)
  # the RAM store and the drive behind one ExpertSource: made-up experts in small files, and what goes wrong (a short
  # file, no memory, a refused pin, a stop in the middle, readers beside give-ways)
  add_executable(experts_source_test runtime/experts/tests/source_test.cpp)
  target_link_libraries(experts_source_test PRIVATE saguaro_experts_tier)
  target_compile_definitions(experts_source_test PRIVATE
    EXPERTS_TEST_DIR="${CMAKE_CURRENT_BINARY_DIR}/experts_source_test_files")
  add_test(NAME experts_source_test COMMAND experts_source_test)
  set_tests_properties(experts_source_test PROPERTIES TIMEOUT 120)
  # the upload ring, the stream ring, the CPU lane's plan and its row split, against copies the test lands itself
  add_executable(experts_ring_lane_test runtime/experts/tests/ring_lane_test.cpp)
  target_link_libraries(experts_ring_lane_test PRIVATE saguaro_experts_tier)
  add_test(NAME experts_ring_lane_test COMMAND experts_ring_lane_test)
  set_tests_properties(experts_ring_lane_test PROPERTIES TIMEOUT 60)
endif()
# maya-ds4's Engram reader: a batch read ahead (a prompt's next part's rows) waits behind the others, every read the
# file's bytes (src/ds4/ds4_engram_io.hpp; a file in the temp folder, host code only)
if(NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ds4_engram_reader_test.cpp")
  add_executable(ds4_engram_reader_test EXCLUDE_FROM_ALL tests/ds4_engram_reader_test.cpp)
  target_link_libraries(ds4_engram_reader_test PRIVATE maya_warnings Threads::Threads)
  add_test(NAME ds4_engram_reader_test COMMAND ds4_engram_reader_test)
endif()
# maya-ds4 --parallel, DS4_MULTI_ATTN: a multi step's window buffers side by side and the attention's launches over them
# (src/ds4/ds4_multi_attn.hpp; host code only, so a build without the suite builds it by name)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ds4_multi_attn_plan_test.cpp")
  add_executable(ds4_multi_attn_plan_test EXCLUDE_FROM_ALL tests/ds4_multi_attn_plan_test.cpp)
  target_link_libraries(ds4_multi_attn_plan_test PRIVATE maya_warnings)
  add_test(NAME ds4_multi_attn_plan_test COMMAND ds4_multi_attn_plan_test)
endif()
# DeepSeek's prompt-path and memory rules (src/ds4/ds4_prompt_mem.hpp; pure functions, CPU only, so a build without
# the suite builds it by name)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ds4_prompt_mem_test.cpp")
  add_executable(ds4_prompt_mem_test EXCLUDE_FROM_ALL tests/ds4_prompt_mem_test.cpp)
  target_link_libraries(ds4_prompt_mem_test PRIVATE maya_warnings)
  add_test(NAME ds4_prompt_mem_test COMMAND ds4_prompt_mem_test)
endif()
# DeepSeek CPU-row startup selection policy and native-experts OFF symbol (no GPU or ggml dependency).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ds4_cpu_prepare_rows_test.cpp")
  add_executable(ds4_cpu_prepare_rows_test EXCLUDE_FROM_ALL tests/ds4_cpu_prepare_rows_test.cpp)
  target_link_libraries(ds4_cpu_prepare_rows_test PRIVATE maya_warnings)
  add_test(NAME ds4_cpu_prepare_rows_test COMMAND ds4_cpu_prepare_rows_test)
  add_executable(ds4_cpu_prepare_stub_test EXCLUDE_FROM_ALL tests/ds4_cpu_prepare_rows_test.cpp src/ds4/ds4_iq_cpu.cpp)
  target_compile_definitions(ds4_cpu_prepare_stub_test PRIVATE DS4_CPU_PREPARE_STUB_TEST=1)
  target_link_libraries(ds4_cpu_prepare_stub_test PRIVATE maya_warnings)
  add_test(NAME ds4_cpu_prepare_stub_test COMMAND ds4_cpu_prepare_stub_test)
endif()
# MAYA_HIPBLASLT_TUNING's table list: ':' on Linux, ';' on Windows with drive letters kept (host code only, so a
# build without HIP builds it by name)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hipblaslt_table_list_test.cpp")
  add_executable(hipblaslt_table_list_test EXCLUDE_FROM_ALL tests/hipblaslt_table_list_test.cpp)
  target_include_directories(hipblaslt_table_list_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/prefill")
  target_link_libraries(hipblaslt_table_list_test PRIVATE maya_warnings)
  add_test(NAME hipblaslt_table_list_test COMMAND hipblaslt_table_list_test)
endif()
# the engine's start-up line of the GLM settings set in the environment (include/saguaro/platform/env_report.hpp; host
# code only, so a build without the suite builds it by name)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/env_report_test.cpp")
  add_executable(env_report_test EXCLUDE_FROM_ALL tests/env_report_test.cpp)
  target_include_directories(env_report_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_link_libraries(env_report_test PRIVATE maya_warnings)
  add_test(NAME env_report_test COMMAND env_report_test)
endif()
# the NO_* on/off switches (include/saguaro/platform/env_switch.hpp, #860: =0 / off / false / no is off); host code only
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/env_switch_test.cpp")
  add_executable(env_switch_test EXCLUDE_FROM_ALL tests/env_switch_test.cpp)
  target_include_directories(env_switch_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_link_libraries(env_switch_test PRIVATE maya_warnings)
  add_test(NAME env_switch_test COMMAND env_switch_test)
endif()

# ---- idle_gate_test --------------------------------------------------------
# The gate an idle engine's service threads sleep on, and a request's line wakes (saguaro/platform/idle_gate.hpp):
# host code only, like env_report_test above.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/idle_gate_test.cpp")
  add_executable(idle_gate_test EXCLUDE_FROM_ALL tests/idle_gate_test.cpp)
  target_include_directories(idle_gate_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_link_libraries(idle_gate_test PRIVATE maya_warnings)
  find_package(Threads)
  if(Threads_FOUND)
    target_link_libraries(idle_gate_test PRIVATE Threads::Threads)
  endif()
  add_test(NAME idle_gate_test COMMAND idle_gate_test)
endif()

# ---- glm_live_pf_test ------------------------------------------------------
# The SAGUARO_GLM_IDLE_PREFETCH pass's rules (include/saguaro/core/glm_live_pf.hpp): the link's credit bucket and the
# idle pass's free-slot hands (host code only, like idle_gate_test above; PLAN-x8-glm-prefetch).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/glm_live_pf_test.cpp")
  add_executable(glm_live_pf_test EXCLUDE_FROM_ALL tests/glm_live_pf_test.cpp)
  target_include_directories(glm_live_pf_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(glm_live_pf_test PRIVATE maya_warnings)
  add_test(NAME glm_live_pf_test COMMAND glm_live_pf_test)
endif()

# ---- granule_arena_test --------------------------------------------------
# The lazy pinned host arena (include/saguaro/core/granule_arena.hpp): a reserved range whose granules
# cudaHostRegister on first write and give the pages back on release - the bookkeeping, with a recording
# fake for the driver's pin (host code only, like idle_gate_test above; PLAN-p125g).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/granule_arena_test.cpp")
  add_executable(granule_arena_test EXCLUDE_FROM_ALL tests/granule_arena_test.cpp)
  target_include_directories(granule_arena_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(granule_arena_test PRIVATE maya_warnings)
  find_package(Threads)
  if(Threads_FOUND)
    target_link_libraries(granule_arena_test PRIVATE Threads::Threads)
  endif()
  add_test(NAME granule_arena_test COMMAND granule_arena_test)
  # The same test with the HIP-on-Linux lock on (SAGUARO_RANGE_LOCK): release() must leave the granule
  # PROT_NONE and ensure() must open it again (PLAN-locked-ram-audit-142).
  add_executable(granule_arena_lock_test EXCLUDE_FROM_ALL tests/granule_arena_test.cpp)
  target_include_directories(granule_arena_lock_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(granule_arena_lock_test PRIVATE maya_warnings)
  target_compile_definitions(granule_arena_lock_test PRIVATE SAGUARO_USE_HIP=1)
  if(Threads_FOUND)
    target_link_libraries(granule_arena_lock_test PRIVATE Threads::Threads)
  endif()
  add_test(NAME granule_arena_lock_test COMMAND granule_arena_lock_test)
endif()

# ---- maya_plan ----------------------------------------------------------
# Also header-only.  A "planner" that hides state would be one whose decision is not inspectable, and the
# whole point of P1.S9 is that the decision is arithmetic you can check by hand.
add_library(maya_plan INTERFACE)
target_include_directories(maya_plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(maya_plan INTERFACE maya_warnings)

# ---- maya_core (GPU runtime) ---------------------------------------------
# Only built when a GPU backend is on, so the Phase 1 targets keep working without a toolkit.
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  add_library(maya_core STATIC src/core/device.cu src/core/pinned.cu src/platform/memory.cpp src/core/graph.cpp src/core/weights.cpp
                               src/core/layout.cpp)
  target_include_directories(maya_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  # The selected runtime is PUBLIC because graph.cpp is a HOST translation unit that calls cudaGraphLaunch and
  # cudaEventQuery: the .cu sources get cudart through the CUDA language rules, a .cpp does not, and the
  # linker error ("unresolved external symbol cudaGraphInstantiate") names the function rather than the cause.
  target_link_libraries(maya_core PUBLIC maya_plan maya_warnings ${_maya_gpu_runtime_target})

  add_executable(strata-device src/core/device_main.cpp)
  target_link_libraries(strata-device PRIVATE maya_core)

  # ---- maya_kernels (P2.S2) ----
  # Naive first, each with a parity test against a reference that was itself validated against ggml.  The
  # kernels link `maya_artifact` for the scalar dequantizers, because using the VALIDATED scalar path as the
  # reference is the whole point - a kernel checked against another copy of itself proves nothing.
  # P7 GLM kernels merge (A9 2.1): the source list below is filtered through the ONE compile-time list in
  # cmake/glm_kernel_merge.cmake - the GLM-side per-model copies whose ops the shared set already carries
  # leave the build there, and a G3 per-file fallback (R5) is deleting one entry from that list, not an
  # edit here.  The files stay on disk until the card batch confirms the merge.
  include(cmake/glm_kernel_merge.cmake)
  set(_maya_kernel_sources
                          src/kernels/cuda/dequant_s2.cu src/kernels/cuda/s2_gemv.cu
                          src/kernels/cuda/s_gemv.cu
                          src/kernels/cuda/s2_gemv_quads.cu
                          src/kernels/cuda/s2_gemv_fast.cu
                          src/kernels/cuda/router_top10.cu
                          src/kernels/cuda/router_sigmoid.cu
                          src/kernels/cuda/quantize_act.cu
                          src/kernels/cuda/rope.cu
                          src/kernels/cuda/sampler.cu
                          src/kernels/cuda/s2_gemv_q8.cu
    src/kernels/cuda/s2_expert_grouped.cu
                          src/kernels/cuda/shared_expert.cu
                          src/kernels/cuda/glm_hc.cu
                          src/kernels/cuda/glm_kda.cu
                          src/kernels/cuda/glm_ffn.cu
                          src/kernels/cuda/glm_dsa.cu
                          src/kernels/cuda/glimmer_linear.cu
                          src/kernels/cuda/elementwise.cu
                          src/kernels/cuda/bf16_gemv.cu
                          src/kernels/cuda/native_mmvq.cu
                          src/kernels/cuda/mmvq_tc.cu
                          src/kernels/cuda/native_bf16.cu
                          src/kernels/cuda/native_moe.cu
                          src/kernels/cuda/native_router.cu
                          src/kernels/cuda/native_rope.cu
                          src/kernels/cuda/native_flash_attn.cu
                          src/kernels/cuda/glimmer_attn.cu
                          src/kernels/cuda/glimmer_prefill.cu
                          src/kernels/cuda/kv_q8.cu
                          src/kernels/cuda/kv_stream.cu
                          src/kernels/cuda/kv_q4.cu
                          src/kernels/cuda/cvec.cu
                          src/kernels/cuda/dequant_bf16.cu
                          src/kernels/cuda/verify_kernels.cu
                          src/kernels/cuda/iq_kernels.cu
                          src/kernels/cuda/glm_fast.cu
                          src/kernels/cuda/glm_batch.cu
                          src/kernels/cuda/exl3.cu
                          src/kernels/cuda/exl3_legacy.cu
                          src/kernels/cuda/glm_kv_stream.cu
                          src/platform/direct_file.cpp)
  foreach(_glm_merge_kernel IN LISTS MAYA_GLM_MERGE_EXCLUDED_KERNELS)
    list(FILTER _maya_kernel_sources EXCLUDE REGEX "src/kernels/cuda/${_glm_merge_kernel}\\.cu$")
  endforeach()
  add_library(maya_kernels STATIC ${_maya_kernel_sources})
  # kernel-names-143: the GPU backend's explicit choice - glimmer_* headers declare
  # maya::kernels::* directly here, and a TU linking both this and maya_kernels_cpu
  # takes the GPU names (the CPU-only define below loses when this one is present).
  target_compile_definitions(maya_kernels PUBLIC MAYA_KERNELS_GPU_IMPL=1)
  target_link_libraries(maya_kernels PUBLIC maya_core maya_artifact)
  if(MAYA_BUILD_TESTS AND (MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP))
    add_executable(glm_layer_graph_test tests/glm_layer_graph_test.cu)
    target_link_libraries(glm_layer_graph_test PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME glm_layer_graph_test COMMAND glm_layer_graph_test)
    set_tests_properties(glm_layer_graph_test PROPERTIES TIMEOUT 60)
    # the EXL3 kernels against the scalar CPU reference (random matrices, no model)
    add_executable(exl3_test tests/exl3_test.cu)
    target_link_libraries(exl3_test PRIVATE maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target})
    add_test(NAME exl3_test COMMAND exl3_test)
    set_tests_properties(exl3_test PROPERTIES TIMEOUT 120)
    if(MAYA_ENABLE_HIP)
      # exl3_test exercises the default. Check explicit enable and rollback too, including mixed-row fallback.
      add_test(NAME exl3_mv1_test COMMAND ${CMAKE_COMMAND} -E env DS4_EXL3_MV1=1 $<TARGET_FILE:exl3_test>)
      add_test(NAME exl3_mv_generic_test COMMAND ${CMAKE_COMMAND} -E env DS4_EXL3_MV1=0 $<TARGET_FILE:exl3_test>)
      set_tests_properties(exl3_mv1_test exl3_mv_generic_test PROPERTIES TIMEOUT 120)
    endif()
    # the same decoders against exllamav3 itself (tools/exl3_exllamav3_fixture.py's tiles): the same bits
    add_test(NAME exl3_exllamav3 COMMAND exl3_test --exllamav3 ${CMAKE_CURRENT_SOURCE_DIR}/data/exl3-exllamav3)
    set_tests_properties(exl3_exllamav3 PROPERTIES TIMEOUT 60)
  endif()
  # the batched rows' MoE pieces (the fused wait / fetch, the rows' CPU-lane waits, a group's experts each once)
  # against the per-row kernels (random Q8_0 experts, no model)
  if(MAYA_BUILD_TESTS AND MAYA_ENABLE_CUDA)
    add_executable(glm_moe_rows_test tests/glm_moe_rows_test.cu)
    target_link_libraries(glm_moe_rows_test PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME glm_moe_rows_test COMMAND glm_moe_rows_test)
    set_tests_properties(glm_moe_rows_test PROPERTIES TIMEOUT 60)
  endif()
  # the batched rows' one-launch kernels (hc_rows, kda_layers over the rows, mv_nt) against the per-row kernels, bitwise
  # (random inputs, no model)
  if(MAYA_BUILD_TESTS AND MAYA_ENABLE_CUDA)
    add_executable(glm_rows_kernels_test tests/glm_rows_kernels_test.cu)
    target_link_libraries(glm_rows_kernels_test PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME glm_rows_kernels_test COMMAND glm_rows_kernels_test)
    set_tests_properties(glm_rows_kernels_test PROPERTIES TIMEOUT 120)
    # the rows' DSA attention in one launch (SAGUARO_GLM_ROWS_ATTN) against mla() a row, resident and streamed caches
    add_executable(glm_rows_attn_test tests/glm_rows_attn_test.cu)
    target_link_libraries(glm_rows_attn_test PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME glm_rows_attn_test COMMAND glm_rows_attn_test)
    set_tests_properties(glm_rows_attn_test PROPERTIES TIMEOUT 300)
  endif()
  # the INT8 latent records' FP16 reads against the plain conversion, every code x every scale (GPU, no model)
  if(MAYA_BUILD_TESTS)
    add_executable(glm_lat8_test tests/glm_lat8_test.cu)
    target_link_libraries(glm_lat8_test PRIVATE ${_maya_gpu_runtime_target})
    add_test(NAME glm_lat8_test COMMAND glm_lat8_test)
    set_tests_properties(glm_lat8_test PROPERTIES TIMEOUT 60)
  endif()
  # the split-K decode's TC path against its warp path on the one FP16-precision ring input - the
  # partials' contract 2ffaaaf4f fixed (the unnormalised O per split) is what this pins; both kernel
  # bodies launch direct, every shared K/V format, lengths 1 / 2 / 17 / 2048 / 2049, rows 1 and 4,
  # the real 32 Q : 2 KV geometry (GPU, synthetic, no model); skips with 77 where the device has no
  # FP16 matrix cores (the warp path's half needs a card too - the manager's card batch runs it)
  if(MAYA_BUILD_TESTS)
    add_executable(glm_tc_decode_parity_test tests/glm_tc_decode_parity_test.cu)
    target_link_libraries(glm_tc_decode_parity_test PRIVATE maya_artifact ${_maya_gpu_runtime_target})
    add_test(NAME glm_tc_decode_parity_test COMMAND glm_tc_decode_parity_test)
    set_tests_properties(glm_tc_decode_parity_test PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77 LABELS glimmer)
  endif()
  # __dp4a as the kernels see it (sm_60: kernels/dp4a.hpp's vmad fallback) against the byte-wise form (GPU, no model)
  if(MAYA_BUILD_TESTS AND MAYA_ENABLE_CUDA)
    add_executable(dp4a_sm60_test tests/dp4a_sm60_test.cu)
    target_link_libraries(dp4a_sm60_test PRIVATE ${_maya_gpu_runtime_target})
    add_test(NAME dp4a_sm60_test COMMAND dp4a_sm60_test)
    set_tests_properties(dp4a_sm60_test PROPERTIES TIMEOUT 60)
  endif()
  # the Volta grouped-WMMA prompt experts (MAYA_PF_WMMA) against a double reference over the same FP16 weights
  # (GPU, synthetic, no model); skips with 77 below sm_70
  if(MAYA_BUILD_TESTS AND MAYA_ENABLE_CUDA)
    add_executable(pf_wmma_parity src/kernels/pf_wmma_parity.cpp)
    target_include_directories(pf_wmma_parity PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(pf_wmma_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME pf_wmma_parity COMMAND pf_wmma_parity)
    # (its double reference is the long part: ~1 min on a 3 GHz desktop CPU since it reads the FP16 values once;
    # the bound leaves room for a slower CPU under ctest -j)
    set_tests_properties(pf_wmma_parity PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
  endif()
  # plan v0.3 P6: llama.cpp's block layouts and codebook grids for the i-quant formats (MIT, third_party/ggml)
  target_include_directories(maya_kernels PRIVATE third_party/ggml)
  # Match the pinned llama.cpp CUDA arithmetic contract for this adapter only.
  if(MAYA_ENABLE_CUDA)
    set_source_files_properties(src/kernels/cuda/native_mmvq.cu src/kernels/cuda/mmvq_tc.cu src/kernels/cuda/native_bf16.cu
      src/kernels/cuda/native_moe.cu
      src/kernels/cuda/native_router.cu
      src/kernels/cuda/native_rope.cu
      src/kernels/cuda/native_flash_attn.cu
      PROPERTIES COMPILE_OPTIONS "--use_fast_math")
  elseif(MAYA_ENABLE_HIP)
    # Keep Q8_K's multiply and magic-bias rounding as separate FP32 operations on HIP; contraction to an
    # FMA changes tie results. The embedding gather also relies on separately rounded operations.
    set_source_files_properties(src/kernels/cuda/elementwise.cu src/kernels/cuda/quantize_act.cu
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    # EXL3: multiply-adds fused where the source writes them, not after inlining - otherwise a kernel's rounding
    # depends on where the compiler inlined its GEMV, and a verify window's bits stop matching the token path's
    set_source_files_properties(src/kernels/cuda/exl3.cu PROPERTIES COMPILE_OPTIONS "-ffp-contract=on")
  endif()

  set(MAYA_ORACLE_SOURCE_DIR "" CACHE PATH "Pinned llama.cpp source for independent CUDA parity tests")
  set(MAYA_ORACLE_BUILD_DIR "" CACHE PATH "Matching existing shared llama.cpp build")
  # This oracle is a CUDA ggml build; do not pull CUDA libraries into a HIP build.
  if(MAYA_ENABLE_CUDA AND MAYA_ORACLE_SOURCE_DIR AND MAYA_ORACLE_BUILD_DIR)
    foreach(parity IN ITEMS native_mmvq native_bf16 native_shared native_moe native_router native_rope native_flash_attn)
    add_executable(${parity}_parity bench/micro/${parity}_parity.cpp)
    target_include_directories(${parity}_parity PRIVATE
      "${MAYA_ORACLE_SOURCE_DIR}/ggml/include" ${_maya_gpu_include_directories})
    target_compile_definitions(${parity}_parity PRIVATE GGML_SHARED GGML_BACKEND_SHARED)
    target_link_libraries(${parity}_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    foreach(component IN ITEMS ggml ggml-base ggml-cpu ggml-cuda)
      string(REPLACE "-" "_" variable "MAYA_ORACLE_${component}")
      find_library(${variable} NAMES ${component} PATHS
        "${MAYA_ORACLE_BUILD_DIR}/ggml/src" "${MAYA_ORACLE_BUILD_DIR}/ggml/src/${component}"
        "${MAYA_ORACLE_BUILD_DIR}/bin" NO_DEFAULT_PATH REQUIRED)
      target_link_libraries(${parity}_parity PRIVATE "${${variable}}")
    endforeach()
    add_test(NAME ${parity}_parity COMMAND ${parity}_parity --selftest)
    if(WIN32)
      set_tests_properties(${parity}_parity PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${MAYA_ORACLE_BUILD_DIR}/bin")
    endif()
    endforeach()
  endif()

  # ---- maya_engine (P2.S5) -----------------------------------------------------
  # The COMPOSED layer lives here and not in `maya_core`, because it calls kernels and `maya_kernels`
  # already links `maya_core` - putting `gdn_layer` in core would make the two mutually dependent.  A third
  # library is the honest shape of the dependency graph: core knows about devices and weights, kernels know
  # about arithmetic, and this one knows the ORDER the arithmetic happens in.
  add_library(maya_engine STATIC src/core/expert_source.cpp src/core/remote_experts.cpp
    src/core/expert_cache.cpp
    src/core/glm_model.cu src/core/glm_fast_path.cu src/core/glm_prefill.cu src/core/glm_multi.cu src/core/glm_host.cu src/core/glm_rows.cu
    src/core/glm_window.cu src/core/glm_dflash.cu src/core/glm_mtp.cu src/core/glm_mtp_rows.cu)
  target_include_directories(maya_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  # maya_spec since int-136: glm_dflash.cu's lookup block (port-maya-1166, PR #1166) calls SuffixDrafter's
  # append/propose, which live in maya_spec - without it on this interface every target that pulls glm_dflash.o
  # out of the archive (the five glm_*_test binaries, maya_prefill's consumers) fails to link. The maya
  # executable already named maya_spec next to maya_engine; the library interface was missing it.
  target_link_libraries(maya_engine PUBLIC maya_core maya_kernels maya_kernels_cpu maya_spec ${_maya_gpu_runtime_target})
  if(WIN32 AND MAYA_ENABLE_CUDA)
    target_link_libraries(maya_engine PRIVATE dxgi)
  endif()
  if(MAYA_ENABLE_HIP)   # (G20, PLAN-g20-glm-amd-elastic: the elastic state and the elastic expert pool (src/core/
                        #  glm_multi.cu) grow on hipMemAddressReserve / hipMemCreate / hipMemMap when this ROCm
                        #  ships them, as saguaro-hy4's and saguaro-ik2's growing K / V do; where a piece is
                        #  missing GLM keeps the static carve it has always kept on AMD and says so at the load)
    set(_glm_hip_vmm OFF)
    if(TARGET hip::host)
      include(CheckCXXSourceCompiles)
      get_target_property(_glm_hip_inc hip::host INTERFACE_INCLUDE_DIRECTORIES)
      if(NOT _glm_hip_inc OR _glm_hip_inc MATCHES "NOTFOUND")
        set(_glm_hip_inc)
      endif()
      set(_glm_req_inc "${CMAKE_REQUIRED_INCLUDES}")
      set(_glm_req_libs "${CMAKE_REQUIRED_LIBRARIES}")
      set(CMAKE_REQUIRED_INCLUDES "${_glm_hip_inc}")
      set(CMAKE_REQUIRED_LIBRARIES hip::host)
      check_cxx_source_compiles("
#include <hip/hip_runtime.h>
int main() {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned; p.location.type = hipMemLocationTypeDevice; p.location.id = 0;
    size_t g = 0; hipMemGetAllocationGranularity(&g, &p, hipMemAllocationGranularityRecommended);
    hipDeviceptr_t d = 0; hipMemGenericAllocationHandle_t h = 0; int vm = 0;
    hipDeviceGetAttribute(&vm, hipDeviceAttributeVirtualMemoryManagementSupported, 0);
    hipMemAddressReserve(&d, g, 0, 0, 0); hipMemCreate(&h, g, &p, 0); hipMemMap(d, g, 0, h, 0);
    hipMemAccessDesc a{}; a.location.type = hipMemLocationTypeDevice; a.location.id = 0;
    a.flags = hipMemAccessFlagsProtReadWrite; hipMemSetAccess(d, g, &a, 1);
    hipMemUnmap(d, g); hipMemRelease(h); hipMemAddressFree(d, g); return vm;
}" GLM_HIP_HAS_VMM)
      set(CMAKE_REQUIRED_INCLUDES "${_glm_req_inc}")
      set(CMAKE_REQUIRED_LIBRARIES "${_glm_req_libs}")
      set(_glm_hip_vmm ${GLM_HIP_HAS_VMM})
    endif()
    if(_glm_hip_vmm)
      target_compile_definitions(maya_engine PRIVATE SAGUARO_GLM_HIP_VMM=1)
      message(STATUS "Saguaro: saguaro-glm grows its state on HIP virtual memory")
    else()
      message(STATUS "Saguaro: this ROCm has no hipMemCreate / hipMemMap - saguaro-glm keeps its state one carve")
    endif()
  endif()
  if(MAYA_BUILD_TESTS AND (MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP))
    # the DFlash2 drafter against a CPU float forward of the same GGUF (glm_dflash_test <draft.gguf>; needs a GPU)
    add_executable(glm_dflash_test tests/glm_dflash_test.cu)
    target_include_directories(glm_dflash_test PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_dflash_test PRIVATE maya_engine ${_maya_gpu_runtime_target})
    # (maya_prefill after maya_engine, as the engines link: on HIP glm_prefill.cu uses its Gemm - #355)
    if(MAYA_ENABLE_HIP)
      target_link_libraries(glm_dflash_test PRIVATE maya_prefill)
    endif()
  endif()
  if(MAYA_BUILD_TESTS AND MAYA_ENABLE_CUDA)
    # the fast path's multi-column GEMV: every column against the single-column call, and its time (needs a GPU)
    # (AMD builds its own glm_mv_bench from tests/hip/)
    add_executable(glm_mv_bench tests/glm_mv_bench.cu)
    target_include_directories(glm_mv_bench PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_mv_bench PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_executable(glm_pack_graph_test tests/glm_pack_graph_test.cpp)
    target_include_directories(glm_pack_graph_test PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_pack_graph_test PRIVATE maya_engine ${_maya_gpu_runtime_target})
    # Full-pack diagnostic: compare batched prefill with the token-at-a-time reference on one GPU.
    add_executable(glm_prefill_probe tests/glm_prefill_probe.cpp)
    target_include_directories(glm_prefill_probe PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_prefill_probe PRIVATE maya_engine ${_maya_gpu_runtime_target})
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/file_expert_source_test.cpp")
    enable_testing()
    add_executable(file_expert_source_test tests/core/file_expert_source_test.cpp)
    target_link_libraries(file_expert_source_test PRIVATE maya_engine)
    add_test(NAME file_expert_source_test COMMAND file_expert_source_test)
    set_tests_properties(file_expert_source_test PROPERTIES TIMEOUT 60)
  endif()
  # the expert cache's tail lent to the on-demand vision encoder and taken back (needs a GPU: 77 skips)
  if(MAYA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/expert_cache_lend_test.cpp")
    enable_testing()
    add_executable(expert_cache_lend_test tests/core/expert_cache_lend_test.cpp)
    target_include_directories(expert_cache_lend_test PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(expert_cache_lend_test PRIVATE maya_engine ${_maya_gpu_runtime_target})
    add_test(NAME expert_cache_lend_test COMMAND expert_cache_lend_test)
    set_tests_properties(expert_cache_lend_test PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
  endif()
  # --expert-profile-save's profile (rank_learned_profile, write_expert_profile) and the profile header's version
  # (a version other than 1 is refused by its number); the split decode's groups (split_groups); the EXL3 prompt
  # experts' tensor-core switch by chunk length (exl3_mma_rows): CPU only
  # (a version other than 1 is refused by its number); the split decode's groups (split_groups); where a read cuts to
  # keep its system prompt's state (prefix_cut): CPU only
  # (a version other than 1 is refused by its number); the split decode's groups (split_groups): CPU only
  # (a version other than 1 is refused by its number); the split decode's groups (split_groups); the pieces a prompt is
  # read in between decode steps (prefill_pieces): CPU only
  foreach(_t expert_profile_save_test expert_profile_version_test split_groups_test exl3_mma_rows_test prefix_cut_test mtp_rows_test prefill_pieces_test glm_residency_report_test glm_lane_report_test glm_cold_quant_plan_test glm_win_merge_test)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/${_t}.cpp")
      enable_testing()
      add_executable(${_t} tests/core/${_t}.cpp)
      # (maya_prefill after maya_engine, as the engines link: on HIP glm_prefill.cu uses its Gemm - #355)
      target_link_libraries(${_t} PRIVATE maya_engine maya_prefill)
      add_test(NAME ${_t} COMMAND ${_t})
      set_tests_properties(${_t} PROPERTIES TIMEOUT 60)
    endif()
  endforeach()

  # the CPU lane's cal file's format and parse (glm_cal: cal_vals / cal_parse / cal_put), with and without the prompt
  # row's " row <ms>" field: CPU only, header-only (saguaro/core/glm_cal.hpp), no engine and no GPU linked
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/glm_cal_test.cpp")
    enable_testing()
    add_executable(glm_cal_test tests/core/glm_cal_test.cpp)
    target_include_directories(glm_cal_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME glm_cal_test COMMAND glm_cal_test)
    set_tests_properties(glm_cal_test PROPERTIES TIMEOUT 60)
  endif()

  # `strata generate` (P2.S6).  The FIRST user-facing program: everything under it is a component, and this is
  # what composes them into a token.  No tokenizer - the prompt arrives as ids - because Gate C1 compares logits
  # against llama.cpp on the SAME ids and a tokenizer on one side of that comparison is a second variable.
  # plan v0.3 P5: batched prompt processing (tensor-core GEMMs through cuBLAS).
  add_library(maya_prefill STATIC src/prefill/gemm.cu src/prefill/kernels.cu)
  target_include_directories(maya_prefill PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_maya_gpu_include_directories})
  target_link_libraries(maya_prefill PUBLIC maya_engine ${_maya_gpu_blas_target} ${_maya_gpu_runtime_target})
  if(MAYA_ENABLE_HIP AND MAYA_HIPBLASLT_AVAILABLE)
    target_compile_definitions(maya_prefill PRIVATE MAYA_HIPBLASLT_AVAILABLE=1)
    target_link_libraries(maya_prefill PRIVATE roc::hipblaslt)

    add_executable(tune_hipblaslt tools/hip/tune_hipblaslt.cpp)
    target_link_libraries(tune_hipblaslt PRIVATE hip::host roc::hipblas roc::hipblaslt)
  endif()

  add_executable(maya src/program/generate.cpp)
  set_target_properties(maya PROPERTIES OUTPUT_NAME saguaro-glm)   # the program's name (the target keeps its old one)
  target_include_directories(maya PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(maya PRIVATE maya_engine maya_prefill maya_spec ${_maya_gpu_runtime_target})

  # DeepSeek-V4.1-Flash (EXL3, tools/ds4/pack.py; or a GGUF, tools/ds4/pack_gguf.py): its own engine over the kernel
  # libraries (src/ds4)
  # (CUDA, or HIP through include/saguaro/hip_compat as the GLM engine; Linux and Windows)
  # NVIDIA Pascal (sm_61) is a second-class tier since 1.2.8 (P3), like saguaro-glm's: the target builds for the
  # archs the PC names with no filter of its own, and every sm_70+ instruction in the sources it compiles sits in
  # a guard a Pascal pass does not compile (ds4_iq.cu / ds4_gguf.cu trap in their WMMA kernels below sm_70, the
  # wmma / mma attention and indexer kernels of ds4_kernels.cu are per-arch, the TP waits spin plainly, the PDL
  # PTX is sm_90) - and none of them is launched on a 6.1 card: tc_ok, attn_v7 / attn_v7t4 / attn_mma and the
  # indexer's TC / PDL gates read the compute capability per device, so a Pascal card takes the FP32 / DP4A
  # kernels (6.0 has no DP4A and stays refused: saguaro.py's DS4_MIN_CC / DS4_GGUF_MIN_CC). An sm_61 build needs
  # CUDA 12.x (13 dropped Pascal). tools/check_pre75.py reads these sources as the build gate.
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    add_executable(maya-ds4 src/ds4/ds4_main.cpp src/ds4/ds4_model.cu src/ds4/ds4_kernels.cu src/ds4/ds4_vision.cu
                              src/ds4/ds4_gguf.cu src/ds4/ds4_gguf_cpu.cpp src/ds4/ds4_iq.cu src/ds4/ds4_iq_cpu.cpp
                              src/ds4/ds4_lt.cu src/ds4/ds4_host_ar.cpp src/ds4/ds4_packinfo.cpp
                              src/ds4/ds4_arch_defaults.cpp src/ds4/ds4_module_warm.cpp src/ds4/ds4_startup.cpp
                              # (fix pass 3, the review's item 5: the elastic pool's VMM calls are the runtime's -
                              # the pool holds a saguaro::mem::Backend* and calls the family (MANAGER RULING 12-21
                              # Q3); CudaBackend's implementation (the one source of the CUDA driver-entry and the
                              # HIP hipMem* forms) compiles into the engine, its HIP half behind the probe's
                              # SAGUARO_MEM_HIP_VMM below)
                              runtime/mem/src/backend_cuda.cpp)
    set_target_properties(maya-ds4 PROPERTIES OUTPUT_NAME saguaro-ds4)   # the program's name (the target keeps its old one)
    # `include`: ds4_arch_defaults.cpp reads the generated per-arch rows
    # (include/saguaro/config/arch_rows_generated.hpp; PLAN-p6-arch-rows, P6 item 6)
    target_include_directories(maya-ds4 PRIVATE include ${_maya_gpu_include_directories} third_party/ggml
                          # (PLAN-p7-ds4-port-1 unit 1: the Ledger route - src/ds4/ds4_mem_route.hpp reads
                          # runtime/mem's headers; src/ds4 seats the family's Model - models/ds4/; models/
                          # seats the family's declaration - models/ds4/ds4_spec.hpp; the runtime's seats
                          # saguaro/model/model.hpp reaches - the planner, the exec plan, the sampler's type)
                          ${CMAKE_CURRENT_SOURCE_DIR}/runtime/mem/include ${CMAKE_CURRENT_SOURCE_DIR}/models
                          ${CMAKE_CURRENT_SOURCE_DIR}/src/ds4 ${CMAKE_CURRENT_SOURCE_DIR}/runtime/exec/include
                          ${CMAKE_CURRENT_SOURCE_DIR}/runtime/sample/include
                          # (PLAN-p7-ds4-port-3 step 2: the Broker driver - src/ds4/ds4_broker.hpp -
                          #  reads the conversation claim book, runtime/conv's header-only library)
                          ${CMAKE_CURRENT_SOURCE_DIR}/runtime/conv/include)
    # the commit and the release `maya-ds4 --version` and --verbose name, written at every build (cmake/build_id.cmake:
    # git's commit, a source archive's BUILD_ID file, or -DMAYA_BUILD_ID=...; the release from VERSION)
    set(MAYA_BUILD_ID "" CACHE STRING "maya-ds4 --version's build id (empty: git's commit, or the BUILD_ID file)")
    # BLD-1 (ARCH 14.1): the header's dependencies are on the target - the generator itself and the two files it
    # reads when no id is given - so the build graph records what the header is made of and
    # tools/build/touch_each_input.py can test them.  The target still runs at every build (a commit made since the
    # last build must be seen without configuring again); the generator rewrites the header only when it changes
    # (build_id.cmake's ONLY_IF_DIFFERENT), so ds4_main.cpp is recompiled only when the id really moved.
    set(_maya_build_id_deps "${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_id.cmake")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/BUILD_ID")
      list(APPEND _maya_build_id_deps "${CMAKE_CURRENT_SOURCE_DIR}/BUILD_ID")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION")
      list(APPEND _maya_build_id_deps "${CMAKE_CURRENT_SOURCE_DIR}/VERSION")
    endif()
    add_custom_target(maya_build_id
      COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR}
              -DOUT=${CMAKE_CURRENT_BINARY_DIR}/generated/maya_build_id.h -DID=${MAYA_BUILD_ID}
              -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_id.cmake
      DEPENDS ${_maya_build_id_deps}
      BYPRODUCTS ${CMAKE_CURRENT_BINARY_DIR}/generated/maya_build_id.h
      VERBATIM)
    add_dependencies(maya-ds4 maya_build_id)
    target_include_directories(maya-ds4 PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
    target_link_libraries(maya-ds4 PRIVATE maya_kernels maya_kernels_cpu maya_spec ${_maya_gpu_runtime_target}
                          ${_maya_gpu_blas_target})
    # the DS4 family's Model on the model host (models/ds4/ds4_runtime.cpp), built with the engine it wraps; this
    # program's own path never calls it (SAGUARO_HOST_DS4=ON links these objects into saguaro-model)
    set_source_files_properties(models/ds4/register.cpp PROPERTIES COMPILE_DEFINITIONS SAGUARO_HOST_DS4=1)
    target_sources(maya-ds4 PRIVATE models/ds4/ds4_runtime.cpp models/ds4/register.cpp)
    if(MAYA_ENABLE_HIP AND MAYA_HIPBLASLT_AVAILABLE)   # (the prompt path's dense GEMMs: ds4_lt.cu)
      set_source_files_properties(src/ds4/ds4_lt.cu PROPERTIES COMPILE_DEFINITIONS MAYA_HIPBLASLT_AVAILABLE=1)
      target_link_libraries(maya-ds4 PRIVATE roc::hipblaslt)
    endif()
    if(DS4_CUDA_PEER_AR AND NOT MAYA_ENABLE_HIP)
      target_sources(maya-ds4 PRIVATE src/ds4/ds4_peer_calibrate.cu)
      add_executable(ds4_peer_allreduce_test EXCLUDE_FROM_ALL tests/ds4_peer_allreduce_test.cu
                     src/ds4/ds4_kernels.cu src/ds4/ds4_host_ar.cpp src/ds4/ds4_peer_calibrate.cu)
      target_include_directories(ds4_peer_allreduce_test PRIVATE ${_maya_gpu_include_directories} third_party/ggml)
      target_link_libraries(ds4_peer_allreduce_test PRIVATE maya_kernels_cpu ${_maya_gpu_runtime_target})
    endif()
    if(MAYA_ENABLE_HIP)
      target_sources(maya-ds4 PRIVATE src/ds4/ds4_peer_calibrate.cu)
      target_link_libraries(maya-ds4 PRIVATE maya_mmq)
    endif()
    if(MAYA_ENABLE_HIP)   # (fix pass 3, the review's item 5 / MANAGER RULING 12-21 Q3: the elastic pool
                           #  (src/ds4/ds4_elastic.hpp) is one source now - it calls the runtime's VMM family
                           #  through a Backend* - and CudaBackend (runtime/mem/src/backend_cuda.cpp, compiled
                           #  into the engine above) carries the two implementations: the CUDA driver-entry form
                           #  and, on HIP, ROCm's own hipMemAddressReserve / hipMemCreate / hipMemMap /
                           #  hipMemSetAccess where this ROCm ships them, as saguaro-hy4's, saguaro-ik2's,
                           #  saguaro-ling's and saguaro-glm's growing caches do.  This probe decides which the
                           #  HIP build carries (SAGUARO_MEM_HIP_VMM guards backend_cuda.cpp's hipMem* branch);
                           #  where a piece is missing the stub branch refuses, the pool's init refuses, and
                           #  every conversation's KV is allocated whole, as it always was on AMD - el_open's
                           #  NOTE is the one message)
      set(_ds4_hip_vmm OFF)
      if(TARGET hip::host)
        include(CheckCXXSourceCompiles)
        get_target_property(_ds4_hip_inc hip::host INTERFACE_INCLUDE_DIRECTORIES)
        if(NOT _ds4_hip_inc OR _ds4_hip_inc MATCHES "NOTFOUND")
          set(_ds4_hip_inc)
        endif()
        set(_ds4_req_inc "${CMAKE_REQUIRED_INCLUDES}")
        set(_ds4_req_libs "${CMAKE_REQUIRED_LIBRARIES}")
        set(CMAKE_REQUIRED_INCLUDES "${_ds4_hip_inc}")
        set(CMAKE_REQUIRED_LIBRARIES hip::host)
        check_cxx_source_compiles("
#include <hip/hip_runtime.h>
int main() {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned; p.location.type = hipMemLocationTypeDevice; p.location.id = 0;
    size_t g = 0; hipMemGetAllocationGranularity(&g, &p, hipMemAllocationGranularityRecommended);
    hipDeviceptr_t d = 0; hipMemGenericAllocationHandle_t h = 0; int vm = 0;
    hipDeviceGetAttribute(&vm, hipDeviceAttributeVirtualMemoryManagementSupported, 0);
    hipMemAddressReserve(&d, g, 0, 0, 0); hipMemCreate(&h, g, &p, 0); hipMemMap(d, g, 0, h, 0);
    hipMemAccessDesc a{}; a.location.type = hipMemLocationTypeDevice; a.location.id = 0;
    a.flags = hipMemAccessFlagsProtReadWrite; hipMemSetAccess(d, g, &a, 1);
    hipMemUnmap(d, g); hipMemRelease(h); hipMemAddressFree(d, g); return vm;
}" DS4_HIP_HAS_VMM)
        set(CMAKE_REQUIRED_INCLUDES "${_ds4_req_inc}")
        set(CMAKE_REQUIRED_LIBRARIES "${_ds4_req_libs}")
        set(_ds4_hip_vmm ${DS4_HIP_HAS_VMM})
      endif()
      if(_ds4_hip_vmm)
        target_compile_definitions(maya-ds4 PRIVATE SAGUARO_MEM_HIP_VMM=1)
        message(STATUS "Saguaro: saguaro-ds4's mem backend grows its conversations' KV on HIP virtual memory")
      else()
        message(STATUS "Saguaro: this ROCm has no hipMemCreate / hipMemMap - saguaro-ds4 keeps its conversations' KV whole")
      endif()
    endif()
    if(NOT WIN32)   # mmap / mbind (NUMA)
      add_executable(ds4_cpu_bench tests/ds4_cpu_bench.cpp)
      target_link_libraries(ds4_cpu_bench PRIVATE maya_kernels_cpu)
      # the CPU lane's EXL3 experts: flow against steps bit for bit, and their time (no GPU, no model)
      add_executable(ds4_cpu_flow_test tests/ds4_cpu_flow_test.cpp)
      target_link_libraries(ds4_cpu_flow_test PRIVATE maya_kernels_cpu)
    endif()
    # the CPU lane's MXFP4 rows: every tier this CPU runs (and ggml-cpu's dot) at the experts' real size (no GPU)
    add_executable(ds4_mx_bench tests/ds4_mx_bench.cpp src/ds4/ds4_gguf_cpu.cpp)
    target_link_libraries(ds4_mx_bench PRIVATE maya_kernels_cpu)
    # the CPU lane's int8 MXFP4 rows: every vector tier this CPU runs against the scalar tier, bit for bit (no GPU)
    add_executable(ds4_mx_rows_test tests/ds4_mx_rows_test.cpp src/ds4/ds4_gguf_cpu.cpp)
    target_link_libraries(ds4_mx_rows_test PRIVATE maya_kernels_cpu)
    add_test(NAME ds4_mx_rows COMMAND ds4_mx_rows_test)
    set_tests_properties(ds4_mx_rows PROPERTIES TIMEOUT 300)
    # the CPU lane's time an expert by format, as the PCIe lane's calibration times it (no GPU), and the split it plans
    add_executable(ds4_lane_bench tests/ds4_lane_bench.cpp src/ds4/ds4_gguf_cpu.cpp src/ds4/ds4_iq_cpu.cpp)
    target_include_directories(ds4_lane_bench PRIVATE third_party/ggml)
    target_link_libraries(ds4_lane_bench PRIVATE maya_kernels_cpu)
    # a GGUF layer's real experts on the CPU lane: us an expert at 1-8 tokens (glm_cpu_bench for ds4, no GPU)
    add_executable(ds4_gguf_expert_bench tests/ds4_gguf_expert_bench.cpp src/ds4/ds4_gguf_cpu.cpp src/ds4/ds4_iq_cpu.cpp)
    target_include_directories(ds4_gguf_expert_bench PRIVATE third_party/ggml)
    target_link_libraries(ds4_gguf_expert_bench PRIVATE maya_kernels_cpu)
    # the CPU lane's exact AVX-512 rows without VBMI (src/ds4/ds4_iq512_kern.inc: IQ2_XS, IQ3_XXS, IQ1_M) bit for bit
    # against ggml-cpu's dot, one thread, no GPU: forced on (any CPU with AVX-512 F/BW/VL/DQ and BMI2), and this CPU's
    # default choice; --bench times the rows
    enable_testing()
    add_executable(ds4_iq512_rows_test tests/ds4_iq512_rows_test.cpp src/ds4/ds4_iq_cpu.cpp)
    target_include_directories(ds4_iq512_rows_test PRIVATE third_party/ggml)
    target_link_libraries(ds4_iq512_rows_test PRIVATE maya_kernels_cpu)
    add_test(NAME ds4_iq512_rows COMMAND ds4_iq512_rows_test)
    set_tests_properties(ds4_iq512_rows PROPERTIES ENVIRONMENT DS4_IQ512=1 TIMEOUT 120)
    add_test(NAME ds4_iq512_rows_default COMMAND ds4_iq512_rows_test)
    set_tests_properties(ds4_iq512_rows_default PROPERTIES TIMEOUT 120)
    # the CPU lane's AVX1 rows (iq_avx1_kern.inc, AVX without AVX2) bit for bit against ggml-cpu's dot, one thread, no
    # GPU: forced on, and this CPU's default choice; --bench times the rows.  ds4_iq_avx1_bench: ours against ggml's
    # dot at the DeepSeek expert shapes, 1 and N pinned threads
    add_executable(ds4_iq_avx1_rows_test tests/ds4_iq_avx1_rows_test.cpp src/ds4/ds4_iq_cpu.cpp)
    target_include_directories(ds4_iq_avx1_rows_test PRIVATE third_party/ggml)
    target_link_libraries(ds4_iq_avx1_rows_test PRIVATE maya_kernels_cpu)
    add_test(NAME ds4_iq_avx1_rows COMMAND ds4_iq_avx1_rows_test)
    set_tests_properties(ds4_iq_avx1_rows PROPERTIES ENVIRONMENT DS4_IQ_OWN=1 TIMEOUT 300)
    add_test(NAME ds4_iq_avx1_rows_default COMMAND ds4_iq_avx1_rows_test)
    set_tests_properties(ds4_iq_avx1_rows_default PROPERTIES TIMEOUT 300)
    if(NOT WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
      add_executable(ds4_iq_avx1_bench tests/ds4_iq_avx1_bench.cpp)
      target_include_directories(ds4_iq_avx1_bench PRIVATE third_party/ggml)
      target_link_libraries(ds4_iq_avx1_bench PRIVATE maya_kernels_cpu)
    endif()
    # the i-quant pieces on the host (no GPU): IQ1_M's code table (ds4_iq1_codes.hpp, the persistent device kernels'
    # decode) and IQ1_S's codes against ggml's own values bit for bit, IQ4_NL experts on the CPU lane against ggml-cpu's
    # dot bit for bit
    add_executable(ds4_iq_host_test tests/ds4_iq_host_test.cpp src/ds4/ds4_iq_cpu.cpp)
    target_include_directories(ds4_iq_host_test PRIVATE third_party/ggml)
    target_link_libraries(ds4_iq_host_test PRIVATE maya_kernels_cpu)
    add_test(NAME ds4_iq_host_test COMMAND ds4_iq_host_test)
    # X11: the tuned dense Q6_K mat-vec's bits (ds4_q6k_mmv.hpp, SAGUARO_DS4_Q6K_MMV): the two bodies' codes, their
    # per-value ggml-order decode, whole rows through the lane walk and the warp butterfly, and the lane invariants,
    # bit for bit - host code only, no GPU, no model, no ggml.  -ffp-contract=off pins the roundings (the device pins
    # the same steps with __fmul_rn / fmaf)
    add_executable(ds4_q6k_mmv_test tests/ds4_q6k_mmv_test.cpp)
    # (ds4_q6k_mmv.hpp reaches saguaro/kernels/f16_bits.hpp by an angle-include: the test links no target whose PUBLIC
    #  include would supply it, so add include/ itself)
    target_include_directories(ds4_q6k_mmv_test PRIVATE include)
    if(NOT MSVC AND NOT _maya_clang_cl)
      target_compile_options(ds4_q6k_mmv_test PRIVATE -ffp-contract=off)
    else()
      target_compile_options(ds4_q6k_mmv_test PRIVATE /fp:strict)
    endif()
    add_test(NAME ds4_q6k_mmv_test COMMAND ds4_q6k_mmv_test)
    set_tests_properties(ds4_q6k_mmv_test PROPERTIES TIMEOUT 120)
    # the GGUF kernels (BF16 matrices, MXFP4 experts) against a double-precision reference, and the packed KV caches
    # against the BF16 rows bit for bit (needs a GPU, no model)
    add_executable(ds4_gguf_test tests/ds4_gguf_test.cu src/ds4/ds4_gguf.cu src/ds4/ds4_gguf_cpu.cpp src/ds4/ds4_iq.cu
                                 src/ds4/ds4_iq_cpu.cpp src/ds4/ds4_kernels.cu
                                 src/ds4/ds4_host_ar.cpp)
    target_include_directories(ds4_gguf_test PRIVATE ${_maya_gpu_include_directories} third_party/ggml)
    target_link_libraries(ds4_gguf_test PRIVATE maya_kernels_cpu ${_maya_gpu_runtime_target})
    if(MAYA_ENABLE_HIP)
      target_link_libraries(ds4_gguf_test PRIVATE maya_mmq)
    endif()
    # X11: the tuned dense Q6_K GEMV (q6k_mmv_kernel, SAGUARO_DS4_Q6K_MMV) against the generic low-bit GEMV on the
    # card: the outputs bit for bit and each arm's time at the DS4 dense shapes (needs a GPU, no model; built by
    # name - the manager's T4 / P40 check for the plan)
    add_executable(ds4_q6k_mmv_bench EXCLUDE_FROM_ALL tests/ds4_q6k_mmv_bench.cu tests/ds4_q6k_mmv_bench_pdl.cpp src/ds4/ds4_iq.cu)
    # include/ for ds4_iq.cu's and ds4_q6k_mmv.hpp's maya/ headers (lane_xor, f16_bits, the HIP arm's moe_mmq -
    # nothing linked supplies them: maya_mmq's include dirs are PRIVATE), src/ds4 for the ds4 headers by name
    target_include_directories(ds4_q6k_mmv_bench PRIVATE ${_maya_gpu_include_directories} third_party/ggml
                               include src/ds4)
    target_link_libraries(ds4_q6k_mmv_bench PRIVATE ${_maya_gpu_runtime_target})
    if(MAYA_ENABLE_HIP)
      target_link_libraries(ds4_q6k_mmv_bench PRIVATE maya_mmq)
    endif()
    # DS4_MULTI_ATTN: a multi step's attention for all its rows in one launch a step against each conversation's run
    # alone (attn_core's launches), bit for bit on random rings and caches - decode rows, verify windows, drafter
    # blocks (needs a GPU, no model; built by name)
    add_executable(ds4_multi_attn_test EXCLUDE_FROM_ALL tests/ds4_multi_attn_test.cu src/ds4/ds4_kernels.cu
                                       src/ds4/ds4_host_ar.cpp)
    target_include_directories(ds4_multi_attn_test PRIVATE ${_maya_gpu_include_directories} include)
    target_link_libraries(ds4_multi_attn_test PRIVATE ${_maya_gpu_runtime_target})
    # the indexer's tensor-core scores against the CUDA cores' (DS4_INDEX_TC / DS4_INDEX_TC_SM75) and the prompt's
    # router rows (DS4_ROUTER_T / RW) bit for bit (need a GPU, no model; built by name - the project's CPU flags)
    foreach(_t ds4_index_score_tc ds4_router_rows_test)
      add_executable(${_t} EXCLUDE_FROM_ALL tests/${_t}.cu src/ds4/ds4_kernels.cu src/ds4/ds4_host_ar.cpp)
      target_include_directories(${_t} PRIVATE ${_maya_gpu_include_directories} include src/ds4)
      target_link_libraries(${_t} PRIVATE ${_maya_gpu_runtime_target})
    endforeach()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ds4_packinfo_test.cpp")
      # maya-ds4 --pack-info on packs written for it (healthy, dead, short, a type no kernel takes, a drafter its
      # metadata leaves out, a profile of another size): host code only, no GPU
      enable_testing()
      add_executable(ds4_packinfo_test tests/ds4_packinfo_test.cpp src/ds4/ds4_packinfo.cpp)
      add_test(NAME ds4_packinfo_test COMMAND ds4_packinfo_test)
      set_tests_properties(ds4_packinfo_test PROPERTIES TIMEOUT 60)
    endif()
  endif()

  # MiniMax-M3.1-Flash (EXL3, tools/mm3/pack.py): its own engine (src/mm3), with its own copy of the EXL3 device kernels
  # (swigluoai) - none of the other engines' code but maya-ds4's OS helpers (src/ds4/ds4_os.hpp).  CUDA and AMD (HIP),
  # on Linux and Windows.  CUDA: sm_70 and newer only - its EXL3 kernels take more than the 4 KB of parameters before Volta allows
  # (a "native" build on a PC with an older display card beside its GPUs - a Quadro P400 - leaves that card out).
  set(_mm3_archs)
  set(_mm3_filter OFF)
  if(MAYA_ENABLE_CUDA AND _maya_archs)
    set(_mm3_filter ON)
    foreach(_a IN LISTS _maya_archs)
      string(REGEX REPLACE "-.*$" "" _base "${_a}")
      if(NOT _base MATCHES "^[0-9]+$")
        set(_mm3_filter OFF)   # ("all" / "all-major": as CMake gives them)
      elseif(NOT _base LESS 70)
        list(APPEND _mm3_archs "${_a}")
      endif()
    endforeach()
    if(_mm3_filter AND NOT _mm3_archs)
      message(STATUS "Saguaro: maya-mm3 not built - it needs sm_70 or newer, arch ${_maya_archs}")
    endif()
    if(_mm3_filter)
      maya_cuda_embed_ptx(_mm3_archs _mm3_archs)   # (D-014: this engine's own list carries the PTX entry too)
    endif()
  endif()
  if((MAYA_ENABLE_CUDA AND (_mm3_archs OR NOT _mm3_filter)) OR MAYA_ENABLE_HIP)
    # (a GGUF's weights - tools/mm3/pack_gguf.py, MiniMax's Maya quants: maya-ds4's ggml block-type kernels, src/ds4/ds4_iq,
    #  on the device and its CPU rows on the CPU lane - mm3_gguf.cu, mm3_cpu_gg.cpp)
    set(_mm3_gguf_sources src/mm3/mm3_gguf.cu src/mm3/mm3_gv.cu src/ds4/ds4_iq.cu src/ds4/ds4_lt.cu)   # (ds4_lt: mm3_gguf.cu's AMD GEMMs)
    set(_mm3_gguf_cpu_sources src/mm3/mm3_cpu_gg.cpp src/ds4/ds4_iq_cpu.cpp src/ds4/ds4_gguf_cpu.cpp)
    # (AMD (HIP) builds the same engine: the EXL3 kernels' HIP paths as the shared exl3.cu's, tensor parallel over
    #  peer copies, the DSpark draft and the vision tower through hipBLAS - include/saguaro/hip_compat)
    set(_mm3_nv_sources src/mm3/mm3_exl3.cu src/mm3/mm3_dspark.cu src/mm3/mm3_vision.cu src/mm3/mm3_tp.cu)
    # (the engine as a library: saguaro-mm3's program and the model host's family - models/mm3 - link the same objects)
    add_library(mm3_engine STATIC src/mm3/mm3_model.cu src/mm3/mm3_kernels.cu src/mm3/mm3_cpu.cpp
                            src/mm3/mm3_host.cpp ${_mm3_nv_sources} ${_mm3_gguf_sources} ${_mm3_gguf_cpu_sources})
    add_executable(maya-mm3 src/mm3/mm3_main.cpp)
    set_target_properties(maya-mm3 PROPERTIES OUTPUT_NAME saguaro-mm3)   # the program's name (the target keeps its old one)
    target_include_directories(mm3_engine PRIVATE ${_maya_gpu_include_directories} include src/mm3 third_party/ggml)
    target_include_directories(maya-mm3 PRIVATE ${_maya_gpu_include_directories} include src/mm3 third_party/ggml)
    # (the CPU lane: the shared CPU EXL3 kernels, used as they are; ggml-cpu's dots for a GGUF's experts)
    target_link_libraries(mm3_engine PUBLIC maya_kernels_cpu maya_spec ${_maya_gpu_runtime_target}
                                            ${_maya_gpu_blas_target})
    target_link_libraries(maya-mm3 PRIVATE mm3_engine)
    # (ds4_iq.cu without the rest of maya-ds4: its dependent launch (src/ds4/ds4_pdl.cuh) and its AMD prompt experts'
    #  MMQ (MAYA_DS4_EXPERT_MMQ) left out - MiniMax's kernels launch as before)
    target_compile_definitions(mm3_engine PRIVATE MAYA_DS4_IQ_ONLY)
    saguaro_host_own_names(mm3 mm3_engine maya-mm3)
    if(MAYA_ENABLE_HIP AND MAYA_HIPBLASLT_AVAILABLE)   # (the prompt path's dense GEMMs on AMD: ds4_lt.cu, measured)
      set_source_files_properties(src/ds4/ds4_lt.cu PROPERTIES COMPILE_DEFINITIONS MAYA_HIPBLASLT_AVAILABLE=1)
      target_link_libraries(mm3_engine PUBLIC roc::hipblaslt)
    endif()
    # Tencent's Hy4-flash (a GGUF set, tools/hy4/pack_gguf.py): its own engine (src/hy4) on the ggml block-type kernels
    # and CPU rows of src/hy4/ds4 (upstream Maya v1.1.72's src/ds4/ds4_iq* + our AVX1 rows; the other engines keep
    # src/ds4's) and saguaro-mm3's OS helpers
    if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
      set(_hy4_iq_sources src/hy4/ds4/ds4_iq.cu src/hy4/ds4/ds4_lt.cu)
      set(_hy4_iq_cpu_sources src/hy4/ds4/ds4_iq_cpu.cpp src/hy4/ds4/ds4_gguf_cpu.cpp)
      add_executable(maya-hy4 src/hy4/hy4_main.cpp src/hy4/hy4_model.cu src/hy4/hy4_vision.cu src/hy4/hy4_kernels.cu
                              src/hy4/hy4_lane.cpp src/hy4/hy4_tp.cpp ${_hy4_iq_sources} ${_hy4_iq_cpu_sources})
      set_target_properties(maya-hy4 PROPERTIES OUTPUT_NAME saguaro-hy4)   # the program's name (the target keeps its old one)
      if(MAYA_ENABLE_HIP AND MAYA_HIPBLASLT_AVAILABLE)
        set_source_files_properties(src/hy4/ds4/ds4_lt.cu PROPERTIES COMPILE_DEFINITIONS MAYA_HIPBLASLT_AVAILABLE=1)
        target_link_libraries(maya-hy4 PRIVATE roc::hipblaslt)
      endif()
      # (src/hy4/ds4 before src/ds4: the copies' own headers first, the unchanged ones from src/ds4)
      target_include_directories(maya-hy4 PRIVATE ${_maya_gpu_include_directories} include src/hy4 src/hy4/ds4 src/ds4
                                                  src/mm3 third_party/ggml)
      target_link_libraries(maya-hy4 PRIVATE maya_kernels_cpu ${_maya_gpu_runtime_target} ${_maya_gpu_blas_target}
                                             Threads::Threads)
      target_compile_definitions(maya-hy4 PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS)
      saguaro_host_own_names(hy4 maya-hy4)
      if(MAYA_ENABLE_HIP)   # (G12: the elastic K / V of the whole-context rows (src/hy4/hy4_elastic.hpp) grows on
                            #  hipMemAddressReserve / hipMemCreate / hipMemMap when this ROCm ships them, as
                            #  saguaro-ik2's does; where a piece is missing the engine allocates the rows whole for
                            #  the start and says so once at the load)
        set(_hy4_hip_vmm OFF)
        if(TARGET hip::host)
          include(CheckCXXSourceCompiles)
          get_target_property(_hy4_hip_inc hip::host INTERFACE_INCLUDE_DIRECTORIES)
          if(NOT _hy4_hip_inc OR _hy4_hip_inc MATCHES "NOTFOUND")
            set(_hy4_hip_inc)
          endif()
          set(_hy4_req_inc "${CMAKE_REQUIRED_INCLUDES}")
          set(_hy4_req_libs "${CMAKE_REQUIRED_LIBRARIES}")
          set(CMAKE_REQUIRED_INCLUDES "${_hy4_hip_inc}")
          set(CMAKE_REQUIRED_LIBRARIES hip::host)
          check_cxx_source_compiles("
#include <hip/hip_runtime.h>
int main() {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned; p.location.type = hipMemLocationTypeDevice; p.location.id = 0;
    size_t g = 0; hipMemGetAllocationGranularity(&g, &p, hipMemAllocationGranularityRecommended);
    hipDeviceptr_t d = 0; hipMemGenericAllocationHandle_t h = 0; int vm = 0;
    hipDeviceGetAttribute(&vm, hipDeviceAttributeVirtualMemoryManagementSupported, 0);
    hipMemAddressReserve(&d, g, 0, 0, 0); hipMemCreate(&h, g, &p, 0); hipMemMap(d, g, 0, h, 0);
    hipMemAccessDesc a{}; a.location.type = hipMemLocationTypeDevice; a.location.id = 0;
    a.flags = hipMemAccessFlagsProtReadWrite; hipMemSetAccess(d, g, &a, 1);
    hipMemUnmap(d, g); hipMemRelease(h); hipMemAddressFree(d, g); return vm;
}" HY4_HIP_HAS_VMM)
          set(CMAKE_REQUIRED_INCLUDES "${_hy4_req_inc}")
          set(CMAKE_REQUIRED_LIBRARIES "${_hy4_req_libs}")
          set(_hy4_hip_vmm ${HY4_HIP_HAS_VMM})
        endif()
        if(_hy4_hip_vmm)
          target_compile_definitions(maya-hy4 PRIVATE SAGUARO_HY4_HIP_VMM=1)
          message(STATUS "Saguaro: saguaro-hy4 grows its K / V on HIP virtual memory")
        else()
          message(STATUS "Saguaro: this ROCm has no hipMemCreate / hipMemMap - saguaro-hy4 keeps its K / V one allocation")
        endif()
      endif()
      # the CPU lane kernels' build: a hash of their sources (the engine remembers per PC whether its 4-bit expert
      # copies pay, by this too)
      file(GLOB _hy4_lane_src src/hy4/hy4_lane.cpp src/hy4/hy4_lane.hpp src/hy4/ds4/ds4_iq_cpu.* src/ds4/ds4_iq512_kern.inc
           src/kernels/cpu/iq*.cpp src/kernels/cpu/iq*.inc include/saguaro/kernels/cpu/iq*.hpp
           include/saguaro/kernels/cpu/iq*.inc)
      list(SORT _hy4_lane_src)
      set(_hy4_lane_sum "")
      foreach(_f IN LISTS _hy4_lane_src)
        file(MD5 "${_f}" _h)
        string(APPEND _hy4_lane_sum "${_h}")
      endforeach()
      string(MD5 _hy4_lane_sum "${_hy4_lane_sum}")
      string(SUBSTRING "${_hy4_lane_sum}" 0 12 _hy4_lane_sum)
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_hy4_lane_src})
      set_property(SOURCE src/hy4/hy4_lane.cpp APPEND PROPERTY COMPILE_DEFINITIONS HY4_LANE_KERNELS=k${_hy4_lane_sum})
      # the CPU lane alone (no GPU, no model): a call's time / GB/s by expert format and a hash of its outputs
      add_executable(hy4_lane_bench EXCLUDE_FROM_ALL tests/hy4_lane_bench.cpp src/hy4/hy4_lane.cpp ${_hy4_iq_cpu_sources})
      target_include_directories(hy4_lane_bench PRIVATE include src/hy4 src/hy4/ds4 src/ds4 third_party/ggml)
      target_link_libraries(hy4_lane_bench PRIVATE maya_kernels_cpu Threads::Threads)
      target_compile_definitions(hy4_lane_bench PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS)
      if(MAYA_BUILD_TESTS)
        # the routed experts (no model): token, window and prompt forms against per-matrix GEMVs (GPU)
        add_executable(hy4_experts_test tests/hy4_experts_test.cu src/hy4/hy4_kernels.cu src/hy4/hy4_lane.cpp
                                        src/hy4/ds4/ds4_iq.cu ${_hy4_iq_cpu_sources})
        target_include_directories(hy4_experts_test PRIVATE ${_maya_gpu_include_directories} include src/hy4
                                                           src/hy4/ds4 src/ds4 third_party/ggml)
        target_link_libraries(hy4_experts_test PRIVATE maya_kernels_cpu ${_maya_gpu_runtime_target})
        target_compile_definitions(hy4_experts_test PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS)
        add_test(NAME hy4_experts_test COMMAND hy4_experts_test)
        set_tests_properties(hy4_experts_test PROPERTIES TIMEOUT 300)
        # the engine's own kernels (no model) against double-precision host references (GPU)
        add_executable(hy4_kernels_test tests/hy4_kernels_test.cu src/hy4/hy4_kernels.cu)
        target_include_directories(hy4_kernels_test PRIVATE ${_maya_gpu_include_directories} include src/hy4)
        target_link_libraries(hy4_kernels_test PRIVATE ${_maya_gpu_runtime_target})
        add_test(NAME hy4_kernels_test COMMAND hy4_kernels_test)
        # ... HY4_LEND's lent slots through group_experts' other two kernels (its choice is read from the environment)
        add_test(NAME hy4_kernels_test_lend_par COMMAND hy4_kernels_test lend)
        set_tests_properties(hy4_kernels_test_lend_par PROPERTIES ENVIRONMENT "SAGUARO_HY4_GROUP_PAR2=0")
        add_test(NAME hy4_kernels_test_lend_serial COMMAND hy4_kernels_test lend)
        set_tests_properties(hy4_kernels_test_lend_serial PROPERTIES ENVIRONMENT "SAGUARO_HY4_GROUP_SERIAL=1")
        add_executable(hy4_vision_test tests/hy4_vision_test.cu)
        target_include_directories(hy4_vision_test PRIVATE ${_maya_gpu_include_directories} include src/hy4)
        target_link_libraries(hy4_vision_test PRIVATE ${_maya_gpu_runtime_target} ${_maya_gpu_blas_target})
        add_test(NAME hy4_vision_test COMMAND hy4_vision_test)
      endif()
    endif()
    if(MAYA_BUILD_TESTS)
      # maya-mm3's EXL3 kernels against the scalar CPU reference (random matrices, no model): exl3_test's cases with
      # swigluoai, the Volta / Turing tensor-core tiles and the FP16 GEMM path before sm_80
      add_executable(mm3_exl3_test tests/mm3_exl3_test.cu src/mm3/mm3_exl3.cu ${_mm3_gguf_sources})
      target_include_directories(mm3_exl3_test PRIVATE ${_maya_gpu_include_directories} include src/mm3 third_party/ggml)
      target_link_libraries(mm3_exl3_test PRIVATE maya_kernels_cpu ${_maya_gpu_runtime_target}
                            ${_maya_gpu_blas_target})
      if(MAYA_ENABLE_HIP AND MAYA_HIPBLASLT_AVAILABLE)
        target_link_libraries(mm3_exl3_test PRIVATE roc::hipblaslt)
      endif()
      target_compile_definitions(mm3_exl3_test PRIVATE MAYA_DS4_IQ_ONLY)
      add_test(NAME mm3_exl3_test COMMAND mm3_exl3_test)
      set_tests_properties(mm3_exl3_test PROPERTIES TIMEOUT 300)
      # the GGUF weights (no model): the dense types' values, rows and GEMVs against ggml's dequantize_row_*, the GEMMs,
      # the routed experts with swigluoai (gate and up of one type and of two) on the token / window / prompt paths
      # against a double reference and each other, and the CPU lane's GGUF experts against the device's
      add_executable(mm3_gguf_test tests/mm3_gguf_test.cu src/mm3/mm3_exl3.cu src/mm3/mm3_cpu.cpp
                                   ${_mm3_gguf_sources} ${_mm3_gguf_cpu_sources})
      target_include_directories(mm3_gguf_test PRIVATE ${_maya_gpu_include_directories} include src/mm3 third_party/ggml)
      target_link_libraries(mm3_gguf_test PRIVATE maya_kernels_cpu ${_maya_gpu_runtime_target}
                            ${_maya_gpu_blas_target})
      if(MAYA_ENABLE_HIP AND MAYA_HIPBLASLT_AVAILABLE)
        target_link_libraries(mm3_gguf_test PRIVATE roc::hipblaslt)
      endif()
      target_compile_definitions(mm3_gguf_test PRIVATE MAYA_DS4_IQ_ONLY)
      add_test(NAME mm3_gguf_test COMMAND mm3_gguf_test)
      set_tests_properties(mm3_gguf_test PROPERTIES TIMEOUT 600)
      # iq_mmvq's multi-column path against single-column calls: every supported IQ format and width, compared
      # in raw bits (no model).  The block index is outermost there, so a batch reads each weight block once.
      add_executable(iq_mmvq_parity_test tests/iq_mmvq_parity_test.cu)
      target_include_directories(iq_mmvq_parity_test PRIVATE ${_maya_gpu_include_directories} include)
      target_link_libraries(iq_mmvq_parity_test PRIVATE maya_kernels ${_maya_gpu_runtime_target})
      add_test(NAME iq_mmvq_parity_test COMMAND iq_mmvq_parity_test)
      set_tests_properties(iq_mmvq_parity_test PROPERTIES TIMEOUT 300)

      # the K / V caches in every format (BF16, INT8, FP8, FP4, mixed; rows rotated or not) and the sparse attention
      # over them: exact over the decoded rows, KV streaming the same bits, each format's error (no model)
      add_executable(mm3_kv_test tests/mm3_kv_test.cu src/mm3/mm3_kernels.cu)
      target_include_directories(mm3_kv_test PRIVATE ${_maya_gpu_include_directories} include src/mm3)
      target_link_libraries(mm3_kv_test PRIVATE ${_maya_gpu_runtime_target})
      add_test(NAME mm3_kv_test COMMAND mm3_kv_test)
      set_tests_properties(mm3_kv_test PROPERTIES TIMEOUT 600)
      if(NOT WIN32 OR MAYA_ENABLE_HIP)
        # maya-mm3's kernels against F64 host references: the candidates' top-k, the INT8 / rotated K / V attention and
        # its split, the sampled draft step, the pipeline's waits (no model)
        add_executable(mm3_kernels_test tests/mm3_kernels_test.cu src/mm3/mm3_kernels.cu)
        target_include_directories(mm3_kernels_test PRIVATE ${_maya_gpu_include_directories} include src/mm3)
        target_link_libraries(mm3_kernels_test PRIVATE ${_maya_gpu_runtime_target})
        add_test(NAME mm3_kernels_test COMMAND mm3_kernels_test)
        set_tests_properties(mm3_kernels_test PROPERTIES TIMEOUT 600)
        # the copies between two GPUs (src/mm3/mm3_link.cuh: peer only where tested, else the driver's, else host
        # memory) both ways in every mode, against the bytes written (no model; one GPU: skipped)
        add_executable(mm3_link_test tests/mm3_link_test.cu)
        target_include_directories(mm3_link_test PRIVATE ${_maya_gpu_include_directories} include src/mm3)
        target_link_libraries(mm3_link_test PRIVATE ${_maya_gpu_runtime_target})
        add_test(NAME mm3_link_test COMMAND mm3_link_test)
        set_tests_properties(mm3_link_test PROPERTIES TIMEOUT 300 LABELS gpu)
      endif()
      if(NOT WIN32)
        # the CPU lane's one-dispatch schedule against its four phases on random EXL3 sub-experts: the same bits
        # (its own stubs of expert_layout.cpp / pool.cpp: the shared CPU EXL3 kernels' source alone, not the library)
        add_executable(mm3_lane_test tests/mm3_lane_test.cpp src/mm3/mm3_cpu.cpp src/kernels/cpu/exl3_cpu.cpp)
        target_include_directories(mm3_lane_test PRIVATE include src/mm3)
        target_compile_options(mm3_lane_test PRIVATE -mavx2 -mfma -mf16c)
        target_link_libraries(mm3_lane_test PRIVATE Threads::Threads)
        add_test(NAME mm3_lane_test COMMAND mm3_lane_test)
        set_tests_properties(mm3_lane_test PROPERTIES TIMEOUT 600)
        # the sampler (mm3_sample.hpp): candidates' distributions, penalties, speculative sampling's exactness
        add_executable(mm3_sampler_test tests/mm3_sampler_test.cpp)
        target_include_directories(mm3_sampler_test PRIVATE include src/mm3)
        add_test(NAME mm3_sampler_test COMMAND mm3_sampler_test)
        set_tests_properties(mm3_sampler_test PROPERTIES TIMEOUT 300)
        # the CPU lane's arithmetic (mm3_lane_plan.hpp): default workers with / without SMT, decode's re-timing
        add_executable(mm3_lane_plan_test tests/mm3_lane_plan_test.cpp)
        target_include_directories(mm3_lane_plan_test PRIVATE src/mm3)
        add_test(NAME mm3_lane_plan_test COMMAND mm3_lane_plan_test)
        # --parallel's choice of conversation (mm3_slots.hpp): a short shared start never takes a long one's cache
        add_executable(mm3_slots_test tests/mm3_slots_test.cpp)
        target_include_directories(mm3_slots_test PRIVATE src/mm3)
        add_test(NAME mm3_slots_test COMMAND mm3_slots_test)
        # the streamed host K / V's growth rule (mm3_kv_host_growth.hpp): a conversation pays for the positions
        # it reached - one step at the start, doubling, whole registrations back at a trim, every trim boundary
        # a registration base (CPU-only arithmetic)
        add_executable(mm3_kv_host_growth_test tests/mm3_kv_host_growth_test.cpp)
        target_include_directories(mm3_kv_host_growth_test PRIVATE src/mm3)
        add_test(NAME mm3_kv_host_growth_test COMMAND mm3_kv_host_growth_test)
        # a parked conversation's staging RAM and its worker (mm3_park.hpp): the pool is opened once and its blocks
        # reused, nothing is leased past its cap, and a block a copy may still write is never given back while that
        # copy is pending (the host-memory rule); the worker's waits name one park, not the queue behind it.  Plus the
        # .meta staged behind a park's state image (mm3_meta.hpp): its bytes and the offset its tokens are read from
        add_executable(mm3_park_test tests/mm3_park_test.cpp)
        target_include_directories(mm3_park_test PRIVATE src/mm3)
        target_link_libraries(mm3_park_test PRIVATE Threads::Threads)
        add_test(NAME mm3_park_test COMMAND mm3_park_test)
        set_tests_properties(mm3_park_test PROPERTIES TIMEOUT 120)
      endif()
    endif()
    if(_mm3_filter)
      foreach(_t mm3_engine maya-mm3 mm3_exl3_test mm3_gguf_test mm3_kv_test mm3_kernels_test)
        if(TARGET ${_t})
          set_target_properties(${_t} PROPERTIES CUDA_ARCHITECTURES "${_mm3_archs}")
        endif()
      endforeach()
      message(STATUS "Saguaro: maya-mm3 for ${_mm3_archs}")
    endif()
  endif()

  # src/strata_fmt: Strata's .strata packs (reader + codecs as block types; Inkling's view) - host code, zstd for the
  # manifest (without it a pack is refused with a message); tests/strata_fmt_test checks a pack against Strata's decode
  if(NOT TARGET strata_fmt)
    add_library(strata_fmt STATIC src/strata_fmt/strata_pack.cpp src/strata_fmt/strata_inkling.cpp)
    target_include_directories(strata_fmt PUBLIC src/strata_fmt include)
    find_path(SAGUARO_ZSTD_INCLUDE zstd.h)
    find_library(SAGUARO_ZSTD_LIB zstd)
    if(SAGUARO_ZSTD_INCLUDE AND SAGUARO_ZSTD_LIB)
      target_include_directories(strata_fmt PRIVATE ${SAGUARO_ZSTD_INCLUDE})
      target_compile_definitions(strata_fmt PRIVATE SF_HAVE_ZSTD)
      target_link_libraries(strata_fmt PRIVATE ${SAGUARO_ZSTD_LIB})
    else()
      message(STATUS "Saguaro: no zstd - Strata packs not read")
    endif()
    add_executable(strata_fmt_test tests/strata_fmt_test.cpp)
    target_link_libraries(strata_fmt_test PRIVATE strata_fmt)
  endif()
  # saguaro-ik2: Inkling 2 (docs/INKLING2.md) from unsloth's GGUFs in place.  CUDA on Linux, Volta on: Ampere's kernels
  # (mma.sync m16n8k16, cp.async), Turing's (m16n8k8) and Volta's own (mma.m8n8k4).  A 90 in the list builds 90a
  # (Hopper's prefill attention takes wgmma); "all" / "all-major": the compiler's list from sm_70 on.
  set(_ik2_archs "")
  set(_ik2_filter OFF)
  if(MAYA_ENABLE_CUDA AND _maya_archs)
    set(_ik2_filter ON)
    set(_ik2_in "${_maya_archs}")
    if(_ik2_in STREQUAL "all" AND CMAKE_CUDA_ARCHITECTURES_ALL)
      set(_ik2_in "${CMAKE_CUDA_ARCHITECTURES_ALL}")
    elseif(_ik2_in STREQUAL "all-major" AND CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR)
      set(_ik2_in "${CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR}")
    endif()
    foreach(_a IN LISTS _ik2_in)
      string(REGEX REPLACE "-.*$" "" _base "${_a}")
      if(NOT _base MATCHES "^[0-9]+a?$")
        set(_ik2_filter OFF)   # (anything else: as CMake gives it)
      elseif(_base STREQUAL "90")
        list(APPEND _ik2_archs "90a")
      elseif(NOT _base LESS 60)   # (Pascal: the FP32 kernels of its own - k::arch_class 60)
        list(APPEND _ik2_archs "${_a}")
      endif()
    endforeach()
    list(REMOVE_DUPLICATES _ik2_archs)
    if(_ik2_filter AND NOT _ik2_archs)
      message(STATUS "Saguaro: saguaro-ik2 not built - it needs sm_60 or newer, arch ${_maya_archs}")
    endif()
    if(_ik2_filter)
      # (D-014: the 90 -> 90a mapping above turns a 90-virtual entry into 90a as well (its base is 90), and
      #  compute_90a PTX is Hopper's alone - no newer card JITs it.  The helper puts the generic entry back:
      #  an sm_100-and-newer card compiles compute_90, and a 90a card keeps the sm_90a image it was built for.)
      maya_cuda_embed_ptx(_ik2_archs _ik2_archs)
    endif()
  endif()
  # (AMD: HIP through include/saguaro/hip_compat as the other engines - Linux and Windows (Windows: it builds there, not yet run with a graphics card); RDNA's prompt attention and experts on its matrix cores, the prompt's GEMMs on
  #  hipBLASLt; no offload path there: ik2_off_test is NVIDIA's)
  set(_ik2_hip OFF)
  if(MAYA_ENABLE_HIP)
    set(_ik2_hip ON)
  endif()
  if((MAYA_ENABLE_CUDA AND (_ik2_archs OR NOT _ik2_filter)) OR _ik2_hip)
    # (ik2_off.cu: the offload token path's GPU fetch - a tier of the experts in VRAM, the rest copied in by the GPU)
    add_library(ik2_kernels STATIC src/ik2/ik2_kernels.cu src/ik2/ik2_off.cu)
    target_include_directories(ik2_kernels PUBLIC ${_maya_gpu_include_directories} include src/ik2 src/strata_fmt third_party/ggml)
    target_link_libraries(ik2_kernels PUBLIC ${_maya_gpu_runtime_target})
    if(NOT _ik2_hip)   # (Pascal's token-path kernels - k::arch_class 60 only)
      target_sources(ik2_kernels PRIVATE src/ik2/ik2_pascal.cu)
      target_compile_definitions(ik2_kernels PUBLIC SAGUARO_IK2_PASCAL=1)
    endif()
    # (the offload path's exact CPU lane, ik2_lane.cpp, on saguaro-hy4's lane threads and src/hy4/ds4's CPU rows, as
    #  saguaro-hy4 builds them; built without contraction)
    set(_ik2_lane_sources src/ik2/ik2_lane.cpp src/hy4/hy4_lane.cpp src/hy4/ds4/ds4_iq_cpu.cpp src/hy4/ds4/ds4_gguf_cpu.cpp)
    if(MSVC OR _maya_clang_cl)   # (no contraction either way: the CPU lane's rows must match the GPU's bit for bit, as saguaro-ling's)
      set_source_files_properties(src/ik2/ik2_lane.cpp PROPERTIES COMPILE_OPTIONS "/fp:strict")
    else()
      set_source_files_properties(src/ik2/ik2_lane.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    endif()
    add_executable(saguaro-ik2 src/ik2/ik2_main.cu src/ik2/ik2_draft.cu src/ik2/ik2_cpu.cpp ${_ik2_lane_sources})
    target_include_directories(saguaro-ik2 PRIVATE include src/hy4 src/hy4/ds4 src/ds4 src/mm3 third_party/ggml)
    target_link_libraries(saguaro-ik2 PRIVATE ik2_kernels maya_kernels_cpu ${_maya_gpu_blas_target}
                          Threads::Threads maya_spec strata_fmt)
    target_compile_definitions(saguaro-ik2 PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS)
    # (--drafting auto's remembered choice is this build's: maya-ds4's maya_build_id.h, written at every build)
    if(TARGET maya_build_id)
      add_dependencies(saguaro-ik2 maya_build_id)
      target_include_directories(saguaro-ik2 PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
    endif()
    if(_ik2_hip)   # (the growable K / V of the elastic start (P125o a2, src/ik2/ik2_vmm.hpp): hipMemAddressReserve /
                   #  hipMemCreate / hipMemMap when this ROCm ships them; where a piece is missing the engine keeps
                   #  today's plain commit for the start step and says so once at the load)
      set(_ik2_hip_vmm OFF)
      if(TARGET hip::host)
        include(CheckCXXSourceCompiles)
        get_target_property(_ik2_hip_inc hip::host INTERFACE_INCLUDE_DIRECTORIES)
        if(NOT _ik2_hip_inc OR _ik2_hip_inc MATCHES "NOTFOUND")
          set(_ik2_hip_inc)
        endif()
        set(_ik2_req_inc "${CMAKE_REQUIRED_INCLUDES}")
        set(_ik2_req_libs "${CMAKE_REQUIRED_LIBRARIES}")
        set(CMAKE_REQUIRED_INCLUDES "${_ik2_hip_inc}")
        set(CMAKE_REQUIRED_LIBRARIES hip::host)
        check_cxx_source_compiles("
#include <hip/hip_runtime.h>
int main() {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned; p.location.type = hipMemLocationTypeDevice; p.location.id = 0;
    size_t g = 0; hipMemGetAllocationGranularity(&g, &p, hipMemAllocationGranularityMinimum);
    hipDeviceptr_t d = 0; hipMemGenericAllocationHandle_t h = 0; hipDevice_t cd; int vm = 0;
    hipDeviceGetAttribute(&vm, hipDeviceAttributeVirtualMemoryManagementSupported, 0);
    hipDeviceGet(&cd, 0);
    hipMemAddressReserve(&d, g, g, 0, 0); hipMemCreate(&h, g, &p, 0); hipMemMap(d, g, 0, h, 0);
    hipMemAccessDesc a{}; a.location.type = hipMemLocationTypeDevice; a.location.id = 0;
    a.flags = hipMemAccessFlagsProtReadWrite; hipMemSetAccess(d, g, &a, 1);
    hipMemUnmap(d, g); hipMemRelease(h); hipMemAddressFree(d, g); return vm;
}" IK2_HIP_HAS_VMM)
        set(CMAKE_REQUIRED_INCLUDES "${_ik2_req_inc}")
        set(CMAKE_REQUIRED_LIBRARIES "${_ik2_req_libs}")
        set(_ik2_hip_vmm ${IK2_HIP_HAS_VMM})
      endif()
      if(_ik2_hip_vmm)
        target_compile_definitions(saguaro-ik2 PRIVATE SAGUARO_IK2_HIP_VMM=1)
        message(STATUS "Saguaro: saguaro-ik2 grows its K / V on HIP virtual memory")
      else()
        message(STATUS "Saguaro: this ROCm has no hipMemCreate / hipMemMap - saguaro-ik2 keeps its K / V one allocation")
      endif()
    endif()
    if(_ik2_hip)   # (clang's default -ffp-contract=fast fuses moe_combine_conv's sums unlike the window's kernels: drafting changed answers)
      set_source_files_properties(src/ik2/ik2_kernels.cu src/ik2/ik2_off.cu src/ik2/ik2_main.cu src/ik2/ik2_draft.cu
                                  PROPERTIES COMPILE_OPTIONS "-ffp-contract=on")
    endif()
    if(_ik2_hip)   # (the prompt's FP16 GEMMs on hipBLASLt, each shape's kernel measured and kept - ds4_lt.cu)
      target_sources(saguaro-ik2 PRIVATE src/hy4/ds4/ds4_lt.cu)
      if(MAYA_HIPBLASLT_AVAILABLE)
        set_source_files_properties(src/hy4/ds4/ds4_lt.cu PROPERTIES COMPILE_DEFINITIONS MAYA_HIPBLASLT_AVAILABLE=1)
        target_link_libraries(saguaro-ik2 PRIVATE roc::hipblaslt)
      endif()
    endif()
    # (the same engine as a library for the model host, src/ik2/ik2_host.hpp: models/ik2 links it)
    if(SAGUARO_HOST_IK2)
    get_target_property(_ik2_eng_src saguaro-ik2 SOURCES)
    get_target_property(_ik2_eng_inc saguaro-ik2 INCLUDE_DIRECTORIES)
    get_target_property(_ik2_eng_def saguaro-ik2 COMPILE_DEFINITIONS)
    get_target_property(_ik2_eng_lib saguaro-ik2 LINK_LIBRARIES)
    add_library(ik2_engine STATIC ${_ik2_eng_src})
    target_include_directories(ik2_engine PRIVATE ${_ik2_eng_inc})
    target_compile_definitions(ik2_engine PRIVATE ${_ik2_eng_def} SAGUARO_IK2_HOSTED=1)
    target_link_libraries(ik2_engine PRIVATE ${_ik2_eng_lib})
    if(TARGET maya_build_id)
      add_dependencies(ik2_engine maya_build_id)
    endif()
    saguaro_host_own_names(ik2 ik2_engine)
    endif()
    # (the kernels against a double reference, no model: the card check tools/ik2/t4_check.sh runs it)
    add_executable(ik2_kernels_test tests/ik2_kernels_test.cu)
    target_link_libraries(ik2_kernels_test PRIVATE ik2_kernels)
    # (in ctest's list too, as the Intel build's is above: built but unregistered here, its failures could hide -
    #  moe_rows_combine's NVFP4 case ran only by hand and stayed red on mortar's gfx1201.  The card check's own
    #  1800 s for the whole run, as its timeout)
    add_test(NAME ik2_kernels_test COMMAND ik2_kernels_test)
    set_tests_properties(ik2_kernels_test PROPERTIES TIMEOUT 1800)
    # (a Strata pack's weights through the kernels against Strata's own decode: tests/strata_fmt_gpu_test.cu)
    add_executable(strata_fmt_gpu_test tests/strata_fmt_gpu_test.cu)
    target_link_libraries(strata_fmt_gpu_test PRIVATE ik2_kernels strata_fmt)
    set(_ik2_targets ik2_kernels saguaro-ik2 ik2_kernels_test strata_fmt_gpu_test)
    if(TARGET ik2_engine)
      list(APPEND _ik2_targets ik2_engine)
    endif()
    # (the probe's exact dot comparison is a special build: RQ_PROBE=1 compiles experts_rdna_iq_probe into
    #  ik2_kernels and the test's probe block in, and the test runs it under IK2_RQ_PROBE=1.  OFF by default -
    #  the standard ik2_rdna_iq_test is the generic bit-compare and carries no probe, so this changes nothing
    #  unless a build asks for it)
    option(IK2_RDNA_IQ_PROBE "Build ik2_kernels and ik2_rdna_iq_test with -DRQ_PROBE=1 (the probe's exact dot comparison; run the test with IK2_RQ_PROBE=1)" OFF)
    if(_ik2_hip)   # (AMD: ik2_rdna_iq.inc's IQ1_S / IQ2_XXS expert kernels against the generic ones)
      add_executable(ik2_rdna_iq_test tests/ik2_rdna_iq_test.cu)
      target_link_libraries(ik2_rdna_iq_test PRIVATE ik2_kernels)
      if(IK2_RDNA_IQ_PROBE)
        target_compile_definitions(ik2_kernels PRIVATE RQ_PROBE=1)
        target_compile_definitions(ik2_rdna_iq_test PRIVATE RQ_PROBE=1)
      endif()
      add_test(NAME ik2_rdna_iq_test COMMAND ik2_rdna_iq_test)
      set_tests_properties(ik2_rdna_iq_test PROPERTIES TIMEOUT 900)
      list(APPEND _ik2_targets ik2_rdna_iq_test)
      # (AMD: ik2_rdna_pf.inc's prompt expert kernels against the kernel they stand in for, bit for bit)
      add_executable(ik2_rdna_pf_test tests/ik2_rdna_pf_test.cu)
      target_link_libraries(ik2_rdna_pf_test PRIVATE ik2_kernels)
      add_test(NAME ik2_rdna_pf_test COMMAND ik2_rdna_pf_test)
      set_tests_properties(ik2_rdna_pf_test PROPERTIES TIMEOUT 900)
      list(APPEND _ik2_targets ik2_rdna_pf_test)
      # (AMD: ik2_rdna_at.inc's prompt attention against the one-head kernel it stands in for, bit for bit)
      add_executable(ik2_rdna_at_test tests/ik2_rdna_at_test.cu)
      target_link_libraries(ik2_rdna_at_test PRIVATE ik2_kernels)
      add_test(NAME ik2_rdna_at_test COMMAND ik2_rdna_at_test)
      set_tests_properties(ik2_rdna_at_test PROPERTIES TIMEOUT 900)
      list(APPEND _ik2_targets ik2_rdna_at_test)
    endif()
    # (the load-time sizing decision: the committed start step of the global layers' K / V against the ceiling, no GPU)
    add_executable(ik2_plan_test tests/ik2_plan_test.cpp)
    # (the Pascal block path's keep-or-off decision: every GPU a real Pascal, the exact window, the switch, no GPU)
    add_executable(ik2_block_test tests/ik2_block_test.cpp)
    # (the drafting window by the drafter's probability: the pure decision - the drafts' probabilities and the record
    #  of the judged give the width, no GPU)
    add_executable(ik2_conf_window_test tests/ik2_conf_window_test.cpp)
    # (the Hopper prefill path's keep-or-off decision: the switch, the card, and the loaded image's own code as the
    #  probe kernel reports it - fa_wgmma's rule, no GPU)
    add_executable(ik2_wgmma_test tests/ik2_wgmma_test.cpp)
    add_test(NAME ik2_wgmma_test COMMAND ik2_wgmma_test)
    if(NOT _ik2_hip)
    # (the offload path's exact lane: the GPU's rows against the CPU's forms bit for bit; the staging plan, the fetch)
    add_executable(ik2_off_test tests/ik2_off_test.cu ${_ik2_lane_sources})
    target_include_directories(ik2_off_test PRIVATE include src/hy4 src/hy4/ds4 src/ds4 third_party/ggml)
    target_link_libraries(ik2_off_test PRIVATE ik2_kernels maya_kernels_cpu Threads::Threads)
    target_compile_definitions(ik2_off_test PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS)
    target_compile_options(ik2_off_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>)
    # (the CPU lane's rows against the format's definition: no GPU)
    add_executable(ik2_cpu_test tests/ik2_cpu_test.cpp src/ik2/ik2_cpu.cpp)
    target_link_libraries(ik2_cpu_test PRIVATE Threads::Threads)
    # (the Pascal kernels against the generic ones at Inkling-2-Mini's sizes, and their GB/s: run by hand on a P40)
    add_executable(ik2_pascal_bench EXCLUDE_FROM_ALL tests/ik2_pascal_bench.cu)
    target_link_libraries(ik2_pascal_bench PRIVATE ik2_kernels ${_maya_gpu_blas_target})
    # (the verify window's rows' attention against the per-row path at Inkling-2-Mini's sizes (bl37): a GPU's, the
    #  rows kernel's own check a Pascal card's)
    add_executable(ik2_attn_rows_test tests/ik2_attn_rows_test.cu)
    target_link_libraries(ik2_attn_rows_test PRIVATE ik2_kernels)
    set_target_properties(ik2_attn_rows_test PROPERTIES CXX_STANDARD 20)
    add_test(NAME ik2_attn_rows_test COMMAND ik2_attn_rows_test)
    list(APPEND _ik2_targets ik2_off_test ik2_pascal_bench ik2_attn_rows_test)
    endif()
    if(_ik2_filter)
      set_property(TARGET ${_ik2_targets} PROPERTY CUDA_ARCHITECTURES ${_ik2_archs})
      message(STATUS "Saguaro: saguaro-ik2 for ${_ik2_archs}")
    endif()
  endif()

  # saguaro-ling: Ling-3.2-air (llama.cpp's bailingmoe3): its own engine (src/ling) on the ggml block-type GEMVs of
  # this tree's src/ds4 (ds4_iq.cu: its mixed gate / up of two types works with kActSwiglu, as Ling's GGUFs ask, and it
  # carries the MAYA_LING_SWIGLU clamp) and of src/hy4/ds4's CPU lane (ds4_iq_cpu.cpp / ds4_gguf_cpu.cpp: the
  # iq_cpu_q4x_* rows and iq_cpu_row_hint that src/hy4/hy4_lane.cpp calls live only in that copy), plus saguaro-hy4's
  # small kernels and maya_kernels' GLM KDA pieces; NVIDIA sm_61+ on Linux and
  # Windows (Pascal on its own kernels, L3, guarded for real for 1.2.8 (L5): the tensor-core kernels are per-device gated at
  # sm_70+ and a Pascal device pass compiles out of them - ds4_iq.cu's wg F32 kernels and the DP4A rows,
  # ling_kernels.cu's mla_dec falling back to glmd::mla_dec, glmd_batch's mla_prompt_f32, hy4_kernels.cu's attn_tc /
  # attn_flash trapping in a Pascal device pass (never launched there: attn_tc_on / attn_flash want major >= 7, the
  # windows take attn2_kernel's F32 sums and the prompt path its two GEMMs) and its TP wait spinning without
  # __nanosleep; an sm_61 build needs a CUDA older than 13, which dropped Pascal), AMD
  # (HIP, through include/saguaro/hip_compat as saguaro-hy4 / saguaro-ds4; the tensor-core MLA decode
  # kernel is CUDA's, AMD's decode attention is glmd::mla_dec) on Linux and Windows.  Windows: built by default,
  # NVIDIA with MSVC + CUDA and AMD with the HIP SDK (ROCm's clang for the host code too, and its ROCm root and
  # device-library flags, as the setup hands them to the whole build - saguaro.py's compile_engine_hip), as saguaro-hy4 -
  # SAGUARO_LING_WINDOWS=OFF leaves it out; its Windows OS layer: src/ling/ling_sys.hpp
  option(SAGUARO_LING_WINDOWS "Build saguaro-ling on Windows (NVIDIA and AMD)" ON)
  # All seven ling targets are in the default build (as upstream v1.1.84's maya-ling block had them) since L0 - the
  # engine, U84b's four tests, and the two mv_heads tests the review round added (ling_mv_heads_test, which holds the
  # head offsets to their units with no card, and ling_mv_heads_parity_test, which compares the calls on one):
  # the CUDA sm_75 build gets through 14 of 15 objects and links (REPORT-l0-ling-build.md, which also carries the two
  # port items - the two ds4 copies above with src/ling/ds4_iq.cuh and src/ling/ds4_gguf_cpu.hpp routing each engine's
  # own files to them, and upstream v1.1.84's MAYA_LING_SWIGLU clamp hooks in src/hy4/ds4/ds4_iq_cpu.cpp, added as
  # guarded regions and byte-equal to it, so saguaro-hy4's objects are the code they were - and iq::mv_heads, which
  # src/ling/ling_ds4_compat.cu builds on src/ds4's mv()).
  # Nothing here is EXCLUDE_FROM_ALL; if a target breaks again, exclude it and say why here, the way U84b step 3 had
  # to.  The HIP path of src/ling has been compiled and run since L6 (1.2.8): tools/hip_syntax_check.py covers the
  # whole build's configs (gfx1100 / gfx1201), an RX 9070 XT built it in build-hip and ran the setup end to end, and
  # saguaro.py offers a Ling setup on one AMD GPU under Linux - and on Windows too since 1.3.6, builds on Windows, not yet run there with a graphics card.
  set(_ling_os OFF)
  if(NOT WIN32 OR SAGUARO_LING_WINDOWS)
    set(_ling_os ON)
  endif()
  set(_ling_archs "")
  set(_ling_filter OFF)
  if(MAYA_ENABLE_CUDA AND _ling_os AND _maya_archs)
    set(_ling_filter ON)
    set(_ling_in "${_maya_archs}")
    if(_ling_in STREQUAL "all" AND CMAKE_CUDA_ARCHITECTURES_ALL)
      set(_ling_in "${CMAKE_CUDA_ARCHITECTURES_ALL}")
    elseif(_ling_in STREQUAL "all-major" AND CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR)
      set(_ling_in "${CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR}")
    endif()
    foreach(_a IN LISTS _ling_in)
      string(REGEX REPLACE "-.*$" "" _base "${_a}")
      if(NOT _base MATCHES "^[0-9]+[a-z]?$")
        set(_ling_filter OFF)
      else()
        string(REGEX REPLACE "[^0-9].*$" "" _num "${_base}")
        if(NOT _num LESS 61)
          list(APPEND _ling_archs "${_a}")
        endif()
      endif()
    endforeach()
    list(REMOVE_DUPLICATES _ling_archs)
    if(_ling_filter AND NOT _ling_archs)
      message(STATUS "Saguaro: saguaro-ling not built - it needs sm_61 or newer, arch ${_maya_archs}")
    endif()
    if(_ling_filter)
      maya_cuda_embed_ptx(_ling_archs _ling_archs)   # (D-014: this engine's own list carries the PTX entry too)
    endif()
  elseif(MAYA_ENABLE_CUDA AND NOT _ling_os)
    message(STATUS "Saguaro: saguaro-ling not built on Windows (SAGUARO_LING_WINDOWS=OFF)")
  endif()
  # (AMD on Windows since 1.3.6: the HIP build's ROCm clang and its HIP flags reach every target from the one
  #  configure - saguaro.py's compile_engine_hip passes them for the whole build - so saguaro-ling needs no
  #  forwarding of its own, the way engines/qfn's ExternalProject does)
  if(_ling_os AND ((MAYA_ENABLE_CUDA AND (_ling_archs OR NOT _ling_filter)) OR MAYA_ENABLE_HIP))
    # (ling_engine: everything but the program's main, for saguaro-ling and for the model host's family, models/ling)
    add_library(ling_engine OBJECT src/ling/ling_model.cu src/ling/ling_kernels.cu src/ling/ling_vision.cu
                                src/ling/ling_parity.cpp src/ling/ling_ds4_compat.cu
                                src/hy4/hy4_kernels.cu src/hy4/hy4_lane.cpp src/hy4/hy4_tp.cpp
                                src/kernels/cuda/glmd_dec.cu src/kernels/cuda/glmd_batch.cu
                                src/ds4/ds4_iq.cu src/hy4/ds4/ds4_iq_cpu.cpp src/ds4/ds4_lane_parity.cpp
                                src/hy4/ds4/ds4_gguf_cpu.cpp src/ds4/ds4_lt.cu)
    add_executable(saguaro-ling src/ling/ling_main.cu)
    target_link_libraries(saguaro-ling PRIVATE ling_engine)
    if(MSVC OR _maya_clang_cl)   # (no contraction either way: the CPU lane's rows must match the GPU's bit for bit)
      set_source_files_properties(src/ling/ling_parity.cpp PROPERTIES COMPILE_OPTIONS "/fp:strict")
    else()
      set_source_files_properties(src/ling/ling_parity.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    endif()
    # (src/ling first is where the engine's own two routing headers live - ds4_iq.cuh -> src/ds4's lane + mv_heads,
    #  ds4_gguf_cpu.hpp -> src/hy4/ds4's CPU lane - so each of the engine's files reads the copy whose definitions it
    #  links, and ling_parity.cpp's TU, which reads ds4_gguf_cpu.hpp directly and hy4_lane.hpp's copy of it, sees the
    #  entities once; the unchanged ones (ds4_os.hpp, ds4_watchdog.hpp, ds4_lane_parity.hpp, ds4_par_exp.h,
    #  ds4_cpu_prepare_rows.hpp, ds4_iq1_codes.hpp, ds4_pdl.cuh, ds4_mx_kern.inc) come from src/ds4)
    target_include_directories(ling_engine PUBLIC ${_maya_gpu_include_directories} include src/ling src/hy4
                                                    src/ds4 src/mm3 src/kernels/cuda third_party/ggml)
    target_link_libraries(ling_engine PUBLIC maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target}
                                               ${_maya_gpu_blas_target} Threads::Threads)
    # MAYA_LING_SWIGLU: the post-SiLU clamp (a negative limit) in the shared kernel sources (ds4_iq.cu, ds4_iq_cpu.cpp,
    # ds4_lane_parity.cpp, ds4_par_exp.h) - defined for this target ONLY, so every other engine compiles exactly the
    # sources it had before Ling
    target_compile_definitions(ling_engine PUBLIC MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS MAYA_LING_SWIGLU)
    saguaro_host_own_names(ling ling_engine saguaro-ling)
    if(MAYA_ENABLE_HIP)   # (L11, PLAN-l11-ling-hip-elastic: the elastic K/V and the give-way expert pool (src/ling/
                          #  ling_model.cu over src/ling/ling_vmm.hpp) grow on hipMemAddressReserve / hipMemCreate /
                          #  hipMemMap when this ROCm ships them, as saguaro-hy4's, saguaro-ik2's and saguaro-glm's
                          #  growing caches do; where a piece is missing the engine keeps the static per-layer
                          #  caches it has always kept on AMD and the startup line says why)
      set(_ling_hip_vmm OFF)
      if(WIN32)
        # (1.3.6: HIP on Windows ships no hipMemCreate / hipMemMap - the GPU-VMM K/V growth has no API there - so
        #  the check is not run and the engine keeps the whole-carve static caches it has always kept on AMD; the
        #  configure line below and the engine's own startup line say why)
        message(STATUS "Saguaro: HIP on Windows has no hipMemCreate / hipMemMap - saguaro-ling keeps its K / V one carve")
      elseif(TARGET hip::host)
        include(CheckCXXSourceCompiles)
        get_target_property(_ling_hip_inc hip::host INTERFACE_INCLUDE_DIRECTORIES)
        if(NOT _ling_hip_inc OR _ling_hip_inc MATCHES "NOTFOUND")
          set(_ling_hip_inc)
        endif()
        set(_ling_req_inc "${CMAKE_REQUIRED_INCLUDES}")
        set(_ling_req_libs "${CMAKE_REQUIRED_LIBRARIES}")
        set(CMAKE_REQUIRED_INCLUDES "${_ling_hip_inc}")
        set(CMAKE_REQUIRED_LIBRARIES hip::host)
        check_cxx_source_compiles("
#include <hip/hip_runtime.h>
int main() {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned; p.location.type = hipMemLocationTypeDevice; p.location.id = 0;
    size_t g = 0; hipMemGetAllocationGranularity(&g, &p, hipMemAllocationGranularityRecommended);
    hipDeviceptr_t d = 0; hipMemGenericAllocationHandle_t h = 0; int vm = 0;
    hipDeviceGetAttribute(&vm, hipDeviceAttributeVirtualMemoryManagementSupported, 0);
    hipMemAddressReserve(&d, g, 0, 0, 0); hipMemCreate(&h, g, &p, 0); hipMemMap(d, g, 0, h, 0);
    hipMemAccessDesc a{}; a.location.type = hipMemLocationTypeDevice; a.location.id = 0;
    a.flags = hipMemAccessFlagsProtReadWrite; hipMemSetAccess(d, g, &a, 1);
    hipMemUnmap(d, g); hipMemRelease(h); hipMemAddressFree(d, g); return vm;
}" LING_HIP_HAS_VMM)
        set(CMAKE_REQUIRED_INCLUDES "${_ling_req_inc}")
        set(CMAKE_REQUIRED_LIBRARIES "${_ling_req_libs}")
        set(_ling_hip_vmm ${LING_HIP_HAS_VMM})
      endif()
      if(_ling_hip_vmm)
        target_compile_definitions(ling_engine PUBLIC SAGUARO_LING_HIP_VMM=1)
        message(STATUS "Saguaro: saguaro-ling grows its K / V on HIP virtual memory")
      elseif(NOT WIN32)   # (Windows said so above; here a ROCm that ships no VMM)
        message(STATUS "Saguaro: this ROCm has no hipMemCreate / hipMemMap - saguaro-ling keeps its K / V one carve")
      endif()
    endif()
    if(_ling_filter)
      set_target_properties(ling_engine saguaro-ling PROPERTIES CUDA_ARCHITECTURES "${_ling_archs}")
    endif()
    if(MAYA_ENABLE_HIP AND MAYA_HIPBLASLT_AVAILABLE)   # (ds4_lt.cu's dense GEMMs on AMD, as saguaro-hy4's)
      set_source_files_properties(src/ds4/ds4_lt.cu PROPERTIES COMPILE_DEFINITIONS MAYA_HIPBLASLT_AVAILABLE=1)
      target_link_libraries(ling_engine PUBLIC roc::hipblaslt)
    endif()
    if(MAYA_BUILD_TESTS)
      add_executable(ling_kernels_test tests/ling_kernels_test.cu src/ling/ling_kernels.cu)
      target_include_directories(ling_kernels_test PRIVATE ${_maya_gpu_include_directories} include src/ling src/hy4)
      target_link_libraries(ling_kernels_test PRIVATE ${_maya_gpu_runtime_target})
      if(_ling_filter)
        set_target_properties(ling_kernels_test PROPERTIES CUDA_ARCHITECTURES "${_ling_archs}")
      endif()
      add_test(NAME ling_kernels_test COMMAND ling_kernels_test)
      # the routed experts whose gate and up are of different types (Maya-M / Maya-L), ds4_iq.cu built as saguaro-ling
      # builds it: the token / window / prompt-set paths against a double reference on ggml's dequantized rows (no model)
      add_executable(ling_mixed_gu_test tests/ling_mixed_gu_test.cu src/ds4/ds4_iq.cu)
      target_include_directories(ling_mixed_gu_test PRIVATE ${_maya_gpu_include_directories} include src/ds4
                                                            third_party/ggml)
      target_link_libraries(ling_mixed_gu_test PRIVATE maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target})
      target_compile_definitions(ling_mixed_gu_test PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS MAYA_LING_SWIGLU)
      if(_ling_filter)
        set_target_properties(ling_mixed_gu_test PROPERTIES CUDA_ARCHITECTURES "${_ling_archs}")
      endif()
      add_test(NAME ling_mixed_gu_test COMMAND ling_mixed_gu_test)
      set_tests_properties(ling_mixed_gu_test PROPERTIES TIMEOUT 600)
      # mv_heads (src/ling/ling_ds4_compat.cu, built as saguaro-ling builds it) against the same H jobs built by hand
      # the callers' way - w / xq in bytes, xd / y in float elements: bit for bit, and every head writing its own rows
      # of the output and nothing else (a poison buffer shows both).  Needs a card: the build only proves it compiles.
      add_executable(ling_mv_heads_parity_test tests/ling_mv_heads_parity_test.cu src/ds4/ds4_iq.cu
                                               src/ling/ling_ds4_compat.cu)
      target_include_directories(ling_mv_heads_parity_test PRIVATE ${_maya_gpu_include_directories} include src/ling
                                                                   src/ds4 third_party/ggml)
      target_link_libraries(ling_mv_heads_parity_test PRIVATE maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target})
      target_compile_definitions(ling_mv_heads_parity_test PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS MAYA_LING_SWIGLU)
      if(_ling_filter)
        set_target_properties(ling_mv_heads_parity_test PROPERTIES CUDA_ARCHITECTURES "${_ling_archs}")
      endif()
      add_test(NAME ling_mv_heads_parity_test COMMAND ling_mv_heads_parity_test)
      set_tests_properties(ling_mv_heads_parity_test PROPERTIES TIMEOUT 600)
    endif()
  endif()
  if(MAYA_BUILD_TESTS AND _ling_os)
    add_executable(ling_unit_test tests/ling_unit_test.cpp)
    target_include_directories(ling_unit_test PRIVATE include src/ling src/ds4)
    target_link_libraries(ling_unit_test PRIVATE Threads::Threads)
    add_test(NAME ling_unit_test COMMAND ling_unit_test)
    # mv_heads' head offsets (src/ling/ling_mv_heads.hpp, which src/ling/ling_ds4_compat.cu fills its jobs from): each
    # stride counts what its member points at - w / xq bytes, xd / y float elements - so the heads of a k_b / v_b fill
    # their output back to back instead of overwriting one another.  No GPU: the offsets are host arithmetic, and the
    # device side of the same contract is the parity test above.
    add_executable(ling_mv_heads_test tests/ling_mv_heads_test.cpp)
    target_include_directories(ling_mv_heads_test PRIVATE src/ling)
    add_test(NAME ling_mv_heads_test COMMAND ling_mv_heads_test)
    # a failed first capture must end the capture, drop the half graph and run the segment
    # again without recording (src/ling/ling_capture.hpp, driven by a fake of the capture calls)
    add_executable(ling_capture_test tests/ling_capture_test.cpp)
    target_include_directories(ling_capture_test PRIVATE src/ling)
    add_test(NAME ling_capture_test COMMAND ling_capture_test)
    # elastic YaRN (L1): the mirror test of the kernels' formulas - the level rotation is the plain rotation bit
    # for bit at scale 1 (the "exact below the trained context" claim) and the level step composes into the
    # direct level rotation.  It does not model the half-precision k_pe store (the kernel round-trips a row
    # through __half twice; the kernels vs. these numbers is the card check the report lists) and it does not
    # check the engine's factor = ctx / ctx_train (that is ling_model.cu's arithmetic).  Host only - no GPU.
    add_executable(ling_yarn_test tests/ling_yarn_test.cpp)
    add_test(NAME ling_yarn_test COMMAND ling_yarn_test)
  endif()

  if(MAYA_ENABLE_HIP)
    enable_testing()
    set(_maya_hip_tests)
    # Optional real-weight fixture test; see docs/EXL3-HELPER.md for the fixture format and invocation.
    add_executable(hip_ds4_exl3_helper EXCLUDE_FROM_ALL tests/hip/ds4_exl3_helper.cpp)
    target_link_libraries(hip_ds4_exl3_helper PRIVATE maya_kernels maya_hip_runtime)
    add_executable(ds4_peer_allreduce_test EXCLUDE_FROM_ALL tests/ds4_peer_allreduce_test.cu
                       src/ds4/ds4_kernels.cu src/ds4/ds4_host_ar.cpp src/ds4/ds4_peer_calibrate.cu)
    target_include_directories(ds4_peer_allreduce_test PRIVATE ${_maya_gpu_include_directories} third_party/ggml)
    target_link_libraries(ds4_peer_allreduce_test PRIVATE maya_kernels_cpu ${_maya_gpu_runtime_target})
    add_executable(hip_expert_kernel_bench tests/hip/expert_kernel_bench.cpp)
    target_include_directories(hip_expert_kernel_bench PRIVATE third_party/ggml)
    target_link_libraries(hip_expert_kernel_bench PRIVATE maya_kernels maya_hip_runtime)
    add_test(NAME hip_expert_kernel_parity COMMAND hip_expert_kernel_bench --parity-only)
    set_tests_properties(hip_expert_kernel_parity PROPERTIES TIMEOUT 120)
    # the dense GEMV (mv) at the decode shapes: the RDNA3 kernel against the originals, bit for bit
    add_executable(glm_mv_bench tests/hip/glm_mv_bench.cu)
    target_include_directories(glm_mv_bench PRIVATE third_party/ggml)
    target_link_libraries(glm_mv_bench PRIVATE maya_kernels maya_hip_runtime)
    add_test(NAME glm_mv_parity COMMAND glm_mv_bench --parity-only)
    set_tests_properties(glm_mv_parity PROPERTIES TIMEOUT 120)
    # the decode attention's indexer scores and MLA split attention: the take-two kernels against the originals, bit for bit
    add_executable(glm_attn_bench tests/hip/glm_attn_bench.cu)
    target_link_libraries(glm_attn_bench PRIVATE maya_kernels maya_hip_runtime)
    add_test(NAME glm_attn_parity COMMAND glm_attn_bench --parity-only)
    set_tests_properties(glm_attn_parity PROPERTIES TIMEOUT 120)
    add_executable(ds4_attention_layout_bench EXCLUDE_FROM_ALL tests/ds4_attention_layout_bench.cu src/ds4/ds4_kernels.cu)
    target_include_directories(ds4_attention_layout_bench PRIVATE ${_maya_gpu_include_directories} third_party/ggml)
    target_link_libraries(ds4_attention_layout_bench PRIVATE maya_kernels_cpu ${_maya_gpu_runtime_target})
    add_executable(mm3_attn_bench EXCLUDE_FROM_ALL tests/hip/mm3_attn_bench.cu src/mm3/mm3_kernels.cu)
    target_include_directories(mm3_attn_bench PRIVATE ${_maya_gpu_include_directories} include src/mm3 third_party/ggml)
    target_link_libraries(mm3_attn_bench PRIVATE maya_kernels_cpu ${_maya_gpu_runtime_target})
    add_executable(hip_expert_cache_staging tests/hip/expert_cache_staging.cpp)
    target_link_libraries(hip_expert_cache_staging PRIVATE maya_engine)
    add_test(NAME hip_expert_cache_staging COMMAND hip_expert_cache_staging)
    list(APPEND _maya_hip_tests hip_expert_cache_staging)
    add_executable(hip_glm_expert_helper tests/hip/glm_expert_helper.cpp)
    target_include_directories(hip_glm_expert_helper PRIVATE third_party/ggml)
    target_link_libraries(hip_glm_expert_helper PRIVATE maya_engine)
    add_test(NAME hip_glm_expert_helper COMMAND hip_glm_expert_helper)
    set_tests_properties(hip_glm_expert_helper PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/intrinsics.cpp")
      add_executable(hip_intrinsics tests/hip/intrinsics.cpp)
      target_link_libraries(hip_intrinsics PRIVATE maya_hip_runtime)
      add_test(NAME hip_intrinsics COMMAND hip_intrinsics)
      list(APPEND _maya_hip_tests hip_intrinsics)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/handoff.cpp")
      add_executable(hip_handoff tests/hip/handoff.cpp)
      target_link_libraries(hip_handoff PRIVATE maya_kernels maya_hip_runtime)
      add_test(NAME hip_handoff COMMAND hip_handoff)
      list(APPEND _maya_hip_tests hip_handoff)
      add_executable(hip_glm_handoff tests/hip/glm_handoff.cpp)
      target_link_libraries(hip_glm_handoff PRIVATE maya_kernels maya_hip_runtime)
      add_test(NAME hip_glm_handoff COMMAND hip_glm_handoff)
      list(APPEND _maya_hip_tests hip_glm_handoff)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/glm_prefill_attention.cpp")
      add_executable(hip_glm_prefill_attention tests/hip/glm_prefill_attention.cpp)
      target_link_libraries(hip_glm_prefill_attention PRIVATE maya_kernels maya_hip_runtime)
      add_test(NAME hip_glm_prefill_attention COMMAND hip_glm_prefill_attention)
      list(APPEND _maya_hip_tests hip_glm_prefill_attention)
    endif()
    if(MAYA_HIPBLASLT_AVAILABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/prefill_hipblaslt_gemm.cpp")
      add_executable(hip_prefill_hipblaslt_gemm tests/hip/prefill_hipblaslt_gemm.cpp)
      target_include_directories(hip_prefill_hipblaslt_gemm PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/prefill")
      target_link_libraries(hip_prefill_hipblaslt_gemm PRIVATE maya_prefill maya_hip_runtime roc::hipblaslt roc::hipblas)
      add_test(NAME hip_prefill_hipblaslt_gemm COMMAND hip_prefill_hipblaslt_gemm)
      set_tests_properties(hip_prefill_hipblaslt_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
      list(APPEND _maya_hip_tests hip_prefill_hipblaslt_gemm)
    endif()
    if(_maya_hip_tests)
      set_tests_properties(${_maya_hip_tests} PROPERTIES TIMEOUT 60)
    endif()
    if(TARGET hip_prefill_hipblaslt_gemm)
      set_tests_properties(hip_prefill_hipblaslt_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    endif()
  endif()

  # (the eight harnesses below exist only for the merge-excluded kernels - cmake/glm_kernel_merge.cmake -
  #  and are gated with them: a harness for an unbuilt kernel cannot link)
  if(NOT dequant_s2_parity IN_LIST MAYA_GLM_MERGE_EXCLUDED_PARITY)
  add_executable(dequant_s2_parity src/kernels/dequant_s2_parity.cpp)
  # The tests are HOST C++ files that call cudaMalloc/cudaMemcpy themselves, so they need the toolkit headers
  # and cudart explicitly: enabling the CUDA language gives those to .cu sources automatically, but a .cpp
  # target is just a C++ target and gets neither.
  target_include_directories(dequant_s2_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(dequant_s2_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME dequant_s2_parity COMMAND dequant_s2_parity --selftest)
  endif()

  if(NOT s2_gemv_parity IN_LIST MAYA_GLM_MERGE_EXCLUDED_PARITY)
  add_executable(s2_gemv_parity src/kernels/s2_gemv_parity.cpp)
  target_include_directories(s2_gemv_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(s2_gemv_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME s2_gemv_parity COMMAND s2_gemv_parity --selftest)
  endif()

  add_executable(iq_parity src/kernels/iq_parity.cpp)
  target_include_directories(iq_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(iq_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_executable(iq1_s_parity src/kernels/iq1_s_parity.cpp)
  target_include_directories(iq1_s_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(iq1_s_parity PRIVATE maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target})
  add_test(NAME iq1_s_parity COMMAND iq1_s_parity)
  # not a ctest: needs 2 GPUs + peer access; run by hand when a driver wedges on P2P (see NEXT-STEPS.md)
  add_executable(peer_probe src/kernels/peer_probe.cu)
  target_include_directories(peer_probe PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(peer_probe PRIVATE ${_maya_gpu_runtime_target})
  if(NOT shared_expert_parity IN_LIST MAYA_GLM_MERGE_EXCLUDED_PARITY)
  add_executable(shared_expert_parity src/kernels/shared_expert_parity.cpp)
  target_include_directories(shared_expert_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(shared_expert_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME shared_expert_parity COMMAND shared_expert_parity --selftest)
  endif()

  add_executable(glm_hc_parity src/kernels/glm_hc_parity.cpp)
  target_include_directories(glm_hc_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(glm_hc_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME glm_hc_parity COMMAND glm_hc_parity --selftest)

  add_executable(router_sigmoid_parity src/kernels/router_sigmoid_parity.cpp)
  target_include_directories(router_sigmoid_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(router_sigmoid_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME router_sigmoid_parity COMMAND router_sigmoid_parity --selftest)

  add_executable(glm_kda_parity src/kernels/glm_kda_parity.cpp)
  target_include_directories(glm_kda_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(glm_kda_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME glm_kda_parity COMMAND glm_kda_parity --selftest)

  add_executable(glm_ffn_parity src/kernels/glm_ffn_parity.cpp)
  target_include_directories(glm_ffn_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(glm_ffn_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME glm_ffn_parity COMMAND glm_ffn_parity --selftest)

  add_executable(glm_dsa_parity src/kernels/glm_dsa_parity.cpp)
  target_include_directories(glm_dsa_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(glm_dsa_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME glm_dsa_parity COMMAND glm_dsa_parity --selftest)

  # KV streaming of the DSA latent cache (glm_kv_stream.hpp): streamed vs resident attention, bitwise (GPU, synthetic)
  add_executable(glm_kv_stream_parity src/kernels/glm_kv_stream_parity.cpp)
  target_include_directories(glm_kv_stream_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(glm_kv_stream_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME glm_kv_stream_parity COMMAND glm_kv_stream_parity --selftest)

  add_executable(glm_layer_parity src/kernels/glm_layer_parity.cpp)
  target_include_directories(glm_layer_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(glm_layer_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME glm_layer_parity COMMAND glm_layer_parity --selftest)
  set_tests_properties(glm_layer_parity PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

  # On HIP the GLM prompt GEMMs can go through maya::prefill::Gemm (hipBLASLt), so the GLM binaries link
  # maya_prefill after maya_engine, as `strata` does.
  if(MAYA_ENABLE_HIP)
    set(_maya_gpu_glm_libs maya_engine maya_prefill)
  else()
    set(_maya_gpu_glm_libs maya_engine)
  endif()
  add_executable(glm_model_test src/core/glm_model_test.cpp)
  target_include_directories(glm_model_test PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(glm_model_test PRIVATE ${_maya_gpu_glm_libs} ${_maya_gpu_runtime_target})
  add_test(NAME glm_model_test COMMAND glm_model_test --selftest)
  set_tests_properties(glm_model_test PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

  # the 45-layer big fixture: its 1.2 GB GGUF is generated into the build tree by a ctest
  # fixture (far too large to commit); the f64 expectation IS committed (data/glm5-big-dumps)
  add_executable(glm_model_big_test src/core/glm_model_big_test.cpp)
  if(NOT WIN32)   # pread / unistd.h
    add_executable(glm_cpu_bench src/core/glm_cpu_bench.cpp)
    target_link_libraries(glm_cpu_bench PRIVATE maya_kernels_cpu)
  endif()
  # the unified-memory pool/RAM-tier sizing policy (host only)
  add_executable(glm_memory_test tests/glm_memory_test.cpp)
  target_include_directories(glm_memory_test PRIVATE include)   # (glm_memory.hpp takes the house env switch)
  add_test(NAME glm_memory_test COMMAND glm_memory_test)
  # the devices of a layer split beside the expert helper (host only)
  add_executable(glm_split_devices_test tests/glm_split_devices_test.cpp)
  target_include_directories(glm_split_devices_test PRIVATE include)
  add_test(NAME glm_split_devices_test COMMAND glm_split_devices_test)
  # the slot writer's queue (glm_slot_writer.hpp): push / wait(path) / cancel / flush order, the failed-write list,
  # the queue cap, the buffer's hand-back - host only, no CUDA (the engine's writer is its
  # SlotWriterQ<HostBuf, &hostbuf_put> instantiation, glm_fast_path.cu)
  add_executable(glm_slot_writer_test tests/glm_slot_writer_test.cpp)
  target_include_directories(glm_slot_writer_test PRIVATE src/core)
  target_link_libraries(glm_slot_writer_test PRIVATE Threads::Threads)
  add_test(NAME glm_slot_writer_test COMMAND glm_slot_writer_test)
  set_tests_properties(glm_slot_writer_test PROPERTIES TIMEOUT 120)
  # the fused win_cpu_merged tail's completion counters and token waits (host only)
  find_package(Threads REQUIRED)
  add_executable(glm_win_tail_test tests/glm_win_tail_test.cpp)
  target_link_libraries(glm_win_tail_test PRIVATE Threads::Threads)
  add_test(NAME glm_win_tail_test COMMAND glm_win_tail_test)
  add_executable(glm_pack_test src/core/glm_pack_test.cpp)
  target_include_directories(glm_pack_test PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(glm_pack_test PRIVATE ${_maya_gpu_glm_libs} ${_maya_gpu_runtime_target})
  target_include_directories(glm_model_big_test PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(glm_model_big_test PRIVATE ${_maya_gpu_glm_libs} ${_maya_gpu_runtime_target})
  find_program(MAYA_PYTHON3 python3)
  if(MAYA_PYTHON3)
    add_test(NAME glm_model_big_gen
             COMMAND ${MAYA_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/glm_big_fixture.py
                     --out ${CMAKE_CURRENT_BINARY_DIR}/glm5-big-fixture.gguf)
    set_tests_properties(glm_model_big_gen PROPERTIES FIXTURES_SETUP glm5_big_gguf)
    add_test(NAME glm_model_big_test
             COMMAND glm_model_big_test ${CMAKE_CURRENT_BINARY_DIR}/glm5-big-fixture.gguf)
    set_tests_properties(glm_model_big_test PROPERTIES
                         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                         FIXTURES_REQUIRED glm5_big_gguf)
  endif()

  if(NOT s2_gemv_q8_parity IN_LIST MAYA_GLM_MERGE_EXCLUDED_PARITY)
  add_executable(s2_gemv_q8_parity src/kernels/s2_gemv_q8_parity.cpp)
  target_include_directories(s2_gemv_q8_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(s2_gemv_q8_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME s2_gemv_q8_parity COMMAND s2_gemv_q8_parity --selftest)
  endif()

  add_executable(sampler_parity src/kernels/sampler_parity.cpp)
  target_include_directories(sampler_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(sampler_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME sampler_parity COMMAND sampler_parity --selftest)

  if(NOT rope_parity IN_LIST MAYA_GLM_MERGE_EXCLUDED_PARITY)
  add_executable(rope_parity src/kernels/rope_parity.cpp)
  target_include_directories(rope_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(rope_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME rope_parity COMMAND rope_parity --selftest)
  endif()

  add_executable(quantize_act_parity src/kernels/quantize_act_parity.cpp)
  target_include_directories(quantize_act_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(quantize_act_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME quantize_act_parity COMMAND quantize_act_parity --selftest)

  add_executable(router_top10_parity src/kernels/router_top10_parity.cpp)
  target_include_directories(router_top10_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(router_top10_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME router_top10_parity COMMAND router_top10_parity --selftest)

  if(NOT s_gemv_parity IN_LIST MAYA_GLM_MERGE_EXCLUDED_PARITY)
  add_executable(s_gemv_parity src/kernels/s_gemv_parity.cpp)
  target_include_directories(s_gemv_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(s_gemv_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME s_gemv_parity COMMAND s_gemv_parity --selftest)
  endif()

  add_executable(elementwise_parity src/kernels/elementwise_parity.cpp)
  target_include_directories(elementwise_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(elementwise_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME elementwise_parity COMMAND elementwise_parity --selftest)

  if(NOT bf16_gemv_parity IN_LIST MAYA_GLM_MERGE_EXCLUDED_PARITY)
  add_executable(bf16_gemv_parity src/kernels/bf16_gemv_parity.cpp)
  target_include_directories(bf16_gemv_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(bf16_gemv_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME bf16_gemv_parity COMMAND bf16_gemv_parity --selftest)
  endif()

  if(NOT s_gemv_q8k_parity IN_LIST MAYA_GLM_MERGE_EXCLUDED_PARITY)
  add_executable(s_gemv_q8k_parity src/kernels/s_gemv_q8k_parity.cpp)
  target_include_directories(s_gemv_q8k_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(s_gemv_q8k_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME s_gemv_q8k_parity COMMAND s_gemv_q8k_parity --selftest)
  endif()

  # PR #21: Q4_0 KV with Walsh-Hadamard rotation vs a host reference (GPU, synthetic, no model).
  add_executable(kv_q4_parity src/kernels/kv_q4_parity.cpp)
  target_include_directories(kv_q4_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(kv_q4_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME kv_q4_parity COMMAND kv_q4_parity)

  # Plan v0.3 P3: native MMVQ for 1..8 tokens (bitwise selftest + --bench timing); synthetic data, no model.
  if(MAYA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/native_mmvq_multi.cpp")
  add_executable(native_mmvq_multi bench/micro/native_mmvq_multi.cpp)
  target_include_directories(native_mmvq_multi PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(native_mmvq_multi PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME native_mmvq_multi COMMAND native_mmvq_multi --selftest)
  endif()

  # Plan v0.3 P0.1: working-set lock of a host region (CPU only).
  add_executable(platform_memory_test src/platform/memory_test.cpp)
  target_link_libraries(platform_memory_test PRIVATE maya_core ${_maya_gpu_runtime_target})
  add_test(NAME platform_memory_test COMMAND platform_memory_test)

  # The GPU test runs ON THE TARGET PC. `--selftest` allocates
  # and writes real VRAM, so a machine without a device fails this test rather than skipping it silently -
  # which is correct: an engine that targets one GPU should not report a pass for having no GPU.
  if(MAYA_ENABLE_CUDA)
    add_test(NAME cuda_device_selftest COMMAND strata-device --selftest)
  else()
    add_test(NAME hip_device_selftest COMMAND strata-device --selftest)
  endif()

  # ---- P2.S5: the GraphRegistry --------------------------------------------------
  # A .cu because the test needs real kernels to capture; it links `maya_core` and not `maya_kernels`,
  # because what it exercises is the capture machinery and not any kernel in it.
  if(MAYA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/graph_registry_test.cu")
    add_executable(graph_registry_test bench/micro/graph_registry_test.cu)
    target_include_directories(graph_registry_test PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(graph_registry_test PRIVATE maya_core ${_maya_gpu_runtime_target})
    add_test(NAME graph_registry_test COMMAND graph_registry_test)
  endif()

  # ---- P2.S5's GATE: is a device<->pinned-memory handoff graph-capturable? --------------------
  # The doorbell protocol puts the D2H of `x_f` and the miss list INSIDE G[l] - that is the whole overlap.  The
  # phase doc says to verify this "before building on it", and this project has already lost two rounds to
  # building first (a memory-only spin that DEADLOCKS on Windows, and a `cudaEventRecord` inside a capture that
  # is SILENTLY DROPPED).  It links only cudart: it is about the capture machinery, not about any kernel.
  if(MAYA_ENABLE_CUDA AND MAYA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/pinned_capture.cu")
    add_executable(pinned_capture bench/micro/pinned_capture.cu)
    target_include_directories(pinned_capture PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(pinned_capture PRIVATE ${_maya_gpu_runtime_target})
    add_test(NAME pinned_capture COMMAND pinned_capture)
  endif()

  # Tells tests/CMakeLists.txt to add the CUDA-dependent Catch2 target.  It cannot be declared there
  # unconditionally: tests/ is added at the end of this file, but the flag has to be known before it runs.
  if(MAYA_ENABLE_CUDA)
    set(MAYA_CUDA_TESTS ON)
  endif()
endif()

# ---- maya_kernels_cpu (P2.S3) ----
#
# A SEPARATE LIBRARY from `maya_kernels`, and `/arch:AVX512` is set on the SOURCE rather than on the target
# so that the flag applies only to the TU that needs it.  Both parts matter:
#
#   * the CPU expert kernel uses `_mm256_dpbusd_epi32` (AVX512-VNNI) and `_mm256_multishift_epi64_epi8`
#     (AVX512-VBMI); without the flag MSVC reports undeclared intrinsics and never mentions AVX-512;
#   * a TU compiled WITH `/arch:AVX512` may use AVX-512 in ANY of its code, so the scalar fallback and the
#     test drivers must NOT be in it - otherwise the fallback is not a fallback, it is the same bet with
#     worse opt-out.  `cpu_require_expert_support()` therefore refuses at startup on a CPU without the
#     features, and the fallback exists for tests, exactly as P2.S3 specifies.
# Plan v0.3 P6: speculation components that need no GPU.
add_library(maya_spec STATIC src/spec/suffix_drafter.cpp src/spec/controller.cpp src/spec/draft_policy.cpp)
target_include_directories(maya_spec PUBLIC include)
if(MAYA_BUILD_TESTS)
  add_executable(suffix_drafter_test src/spec/suffix_drafter_test.cpp)
  target_link_libraries(suffix_drafter_test PRIVATE maya_spec)
  add_test(NAME suffix_drafter_test COMMAND suffix_drafter_test)
  add_executable(glm_lookup_test tests/glm_lookup_test.cpp)   # SAGUARO_GLM_LOOKUP (host only)
  target_link_libraries(glm_lookup_test PRIVATE maya_spec)
  add_test(NAME glm_lookup_test COMMAND glm_lookup_test)
  add_executable(controller_test src/spec/controller_test.cpp)
  target_link_libraries(controller_test PRIVATE maya_spec)
  add_test(NAME controller_test COMMAND controller_test)
  add_executable(draft_policy_test src/spec/draft_policy_test.cpp)
  target_link_libraries(draft_policy_test PRIVATE maya_spec)
  add_test(NAME draft_policy_test COMMAND draft_policy_test)
  # the cost-aware window (maya-ds4's DS4_DRAFT_COST=1): synthetic round times and acceptance, the lookup unchanged
  add_executable(draft_cost_test src/spec/draft_cost_test.cpp)
  target_link_libraries(draft_cost_test PRIVATE maya_spec)
  add_test(NAME draft_cost_test COMMAND draft_cost_test)
  # SAGUARO_DS4_SFX_SKIP's round decision (src/ds4/ds4_sfx_skip.hpp; Basalt #2403's port): which rounds skip the
  # DSpark draft launch, the match floor, the window's own room, the policy's trust - host code only, no GPU
  add_executable(ds4_sfx_skip_test tests/ds4_sfx_skip_test.cpp)
  target_link_libraries(ds4_sfx_skip_test PRIVATE maya_spec)
  add_test(NAME ds4_sfx_skip_test COMMAND ds4_sfx_skip_test)
  # the serve loop's conversation-cache retention policy (header-only, no library to link)
  add_executable(conv_cache_test src/program/conv_cache_test.cpp)
  target_include_directories(conv_cache_test PRIVATE include)
  add_test(NAME conv_cache_test COMMAND conv_cache_test)
  # the allocation failures the recovery recognizes: a prompt-path failure ends the request, not the process
  # (header-only, no library to link)
  add_executable(prefill_failure_test src/prefill/failure_test.cpp)
  target_include_directories(prefill_failure_test PRIVATE include)
  add_test(NAME prefill_failure_test COMMAND prefill_failure_test)
  # gpu::fake (PLAN-p1-gpu-fake item 1, P1 item 8): the fake device backend - allocations with a configurable VRAM
  # size, NUMA nodes, a TTM-style pinned limit on the fake host, timed no-op kernels, fault injection and immediate
  # streams - behind the CUDA runtime's names through src/gpu/fake/compat (the metal_compat pattern: the engines'
  # memory code compiles unchanged against it).  ARCH's gpu::fake is maya::gpu::fake in today's tree; the library
  # target leaves this guard when the runtime's first consumer lands (P2/P3).  No GPU, no CUDA toolkit.
  add_library(maya_gpu_fake STATIC src/gpu/fake/gpu_fake.cpp src/gpu/fake/compat/cuda_compat.cpp)
  target_include_directories(maya_gpu_fake PUBLIC src/gpu/fake)
  target_link_libraries(maya_gpu_fake PRIVATE maya_warnings Threads::Threads)
  add_executable(gpu_fake_test tests/gpu_fake_test.cpp)
  target_include_directories(gpu_fake_test PRIVATE src/gpu/fake/compat src/gpu/fake)
  target_link_libraries(gpu_fake_test PRIVATE maya_gpu_fake maya_warnings)
  add_test(NAME gpu_fake_test COMMAND gpu_fake_test)
  set_tests_properties(gpu_fake_test PROPERTIES TIMEOUT 120)
  # MU-4 (1.4 P3 item 16; DESIGN-metal-unify's MU-4 row, Ken 12-18): gpu::fake's unified-memory mode - the
  # "as a Mac" device the L1 scenario tests run on Linux.  One pool shared by the device and the host
  # allocations, capacity from the MetalFacts-style input (the planner's unified_capacity rule); the
  # footprint cap enforced as a ceiling; over-allocation reported, never refused (D-041).  The test also
  # runs the REAL Ledger over the fake's one pool - the mem:: backend (runtime/mem/src/backend_cuda.cpp,
  # the one source of the CUDA/HIP/Metal builds, ARCH 14) compiled against the fake's compat shim, the
  # metal_compat pattern - and the planner over the same facts (the UnifiedFacts mirror pinned field for
  # field).  No GPU, no CUDA toolkit, no Metal code, no SAGUARO_* env knobs.
  add_executable(gpu_fake_unified_test
    tests/gpu_fake_unified_test.cpp runtime/mem/src/backend_cuda.cpp)
  target_include_directories(gpu_fake_unified_test PRIVATE
    src/gpu/fake/compat src/gpu/fake runtime/mem/include engines/qfn/include)
  target_link_libraries(gpu_fake_unified_test PRIVATE maya_gpu_fake maya_warnings Threads::Threads)
  add_test(NAME gpu_fake_unified_test COMMAND gpu_fake_unified_test)
  set_tests_properties(gpu_fake_unified_test PROPERTIES TIMEOUT 120)
  # (fix pass 3, the review's item 5 / MANAGER RULING 12-21 Q3: the rewired elastic pool - src/ds4/ds4_elastic.hpp
  #  calls the runtime's VMM family through a saguaro::mem::Backend* (CudaBackend, runtime/mem/src/backend_cuda.cpp,
  #  the one source of the CUDA driver-entry and the HIP hipMem* forms) over gpu::fake's driver surface, the
  #  gpu_fake_unified_test pattern above - so the pool's whole path runs on CPU: init's granularity and refusals,
  #  add/fill/grow/release, grow's all-or-nothing rollback against a failing map / grant (a FlakyBackend wrapper),
  #  the tail's give / take-back with the bytes kept, audit, the destructor.  No GPU, no CUDA toolkit.)
  add_executable(ds4_elastic_pool_test
    tests/ds4_elastic_pool_test.cpp runtime/mem/src/backend_cuda.cpp)
  target_include_directories(ds4_elastic_pool_test PRIVATE
    src/gpu/fake/compat src/gpu/fake runtime/mem/include src/ds4)
  target_link_libraries(ds4_elastic_pool_test PRIVATE maya_gpu_fake maya_warnings Threads::Threads)
  add_test(NAME ds4_elastic_pool_test COMMAND ds4_elastic_pool_test)
  set_tests_properties(ds4_elastic_pool_test PROPERTIES TIMEOUT 120)
  # (PLAN-p7-ds4-port-3 step 2: the DS4 engine's Broker driver - src/ds4/ds4_broker.hpp - over fake
  #  engine hooks: the claim book + the Broker's table walk + the settle give-back + the growth
  #  queue, on the compiled give-way table.  CPU only: no GPU, no CUDA, no engine - the driver is
  #  header-only and touches no device call; the grow_path_test pattern.  The top `include` is for
  #  the compiled give-way table + answer_reserve.)
  add_executable(ds4_broker_test tests/ds4_broker_test.cpp)
  target_include_directories(ds4_broker_test PRIVATE
    src/ds4 runtime/conv/include runtime/mem/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(ds4_broker_test PRIVATE maya_warnings)
  add_test(NAME ds4_broker_test COMMAND ds4_broker_test)
  # p3-step-overhead (1.4 P3 item 7; SPEC PERF-9, ref/ARCH-saguaro.md 2.2 + 2.4, ref/P3-BREAKDOWN.md):
  # the hot-path budget's CI micro-benchmark - the P3 per-step library calls (the claim/growth
  # comparison, the broker's anything-queued flag, the displacement check, the pre-grow watermark,
  # the event enqueue) at 1/4/16 rows, 10,000 steps, on gpu::fake with zero-cost kernels; fails at 2x
  # the ARCH 2.4 budget, the bar scaled by the test's own calibration loop so CI hosts compare fairly.
  # RELEASE ONLY: a timing bar means nothing under a debug build's unoptimized library calls, so the
  # seat exists only for CMAKE_BUILD_TYPE=Release (the cpu-ctest job configures exactly that).  The
  # ledger-mutex hook (-DSAGUARO_MEM_LEDGER_TEST_HOOKS) is the item 2 assertion's counter; the test
  # refuses to build without it.  No GPU, no CUDA toolkit (the gpu_fake_test pattern).
  if(CMAKE_BUILD_TYPE STREQUAL "Release")
    add_executable(step_overhead tests/perf/step_overhead.cpp)
    target_include_directories(step_overhead PRIVATE
      src/gpu/fake runtime/mem/include runtime/conv/include runtime/sched/include
      ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(step_overhead PRIVATE SAGUARO_MEM_LEDGER_TEST_HOOKS=1)
    target_link_libraries(step_overhead PRIVATE maya_gpu_fake maya_warnings Threads::Threads)
    add_test(NAME step_overhead COMMAND step_overhead)
    set_tests_properties(step_overhead PROPERTIES TIMEOUT 300)
  endif()
  # PLAN-p1-gpu-fake item 3: the two GPU-only expert-cache tests - #369's per-layer admission and #533's
  # segmented cache (the give-way's segments: a shrink gives the tail's VRAM back to the driver, a grow maps it
  # again at the same addresses) - run on gpu::fake.  The ORIGINAL test sources (engines/qfn/tests/core/),
  # compiled against the fake's compat shim (src/gpu/fake/compat first on the include path) with engines/qfn's
  # expert_cache.cpp and vmm.cpp: the tests' code is untouched, and the fake IS the card - cudaGetDeviceCount
  # answers 1, so the tests' own no-device skip never fires, and their cudaMalloc / cudaMemGetInfo / cuMem* calls
  # land on the fake's capacity-accounted memory.  No GPU, no CUDA toolkit.
  set(_gpu_fake_ec_sources engines/qfn/src/core/expert_cache.cpp engines/qfn/src/core/vmm.cpp)
  add_executable(gpu_fake_expert_cache_per_layer_test
    engines/qfn/tests/core/expert_cache_per_layer_test.cpp ${_gpu_fake_ec_sources})
  target_include_directories(gpu_fake_expert_cache_per_layer_test PRIVATE
    src/gpu/fake/compat src/gpu/fake engines/qfn/include runtime/mem/include)
  target_link_libraries(gpu_fake_expert_cache_per_layer_test PRIVATE maya_gpu_fake maya_warnings Threads::Threads)
  add_test(NAME gpu_fake_expert_cache_per_layer_test COMMAND gpu_fake_expert_cache_per_layer_test)
  set_tests_properties(gpu_fake_expert_cache_per_layer_test PROPERTIES TIMEOUT 120)
  add_executable(gpu_fake_expert_cache_segmented_test
    engines/qfn/tests/core/expert_cache_segmented_test.cpp ${_gpu_fake_ec_sources})
  target_include_directories(gpu_fake_expert_cache_segmented_test PRIVATE
    src/gpu/fake/compat src/gpu/fake engines/qfn/include runtime/mem/include)
  target_link_libraries(gpu_fake_expert_cache_segmented_test PRIVATE maya_gpu_fake maya_warnings Threads::Threads)
  add_test(NAME gpu_fake_expert_cache_segmented_test COMMAND gpu_fake_expert_cache_segmented_test)
  set_tests_properties(gpu_fake_expert_cache_segmented_test PROPERTIES TIMEOUT 120)
  # PLAN-p3-evict-experts: the expert VRAM cache as an Evictable (MEM-7 rank 7) - the give-way mechanism
  # (engines/qfn/src/program/evict_experts.cpp) run on gpu::fake beside the same expert_cache.cpp + vmm.cpp
  # the two tests above use.  The three properties the plan names: releasable never cuts the staging ring
  # (MEM-8), coldest-first order (MEM-7), release/offer round trip keeps the bytes (D-008).  No GPU, no
  # CUDA toolkit; the top `include` is for the compiled give-way table the Evictable's rank is read from.
  add_executable(evict_experts_test
    engines/qfn/tests/core/evict_experts_test.cpp engines/qfn/src/program/evict_experts.cpp ${_gpu_fake_ec_sources})
  target_include_directories(evict_experts_test PRIVATE
    src/gpu/fake/compat src/gpu/fake engines/qfn/include runtime/mem/include engines/qfn/src/program include)
  target_link_libraries(evict_experts_test PRIVATE maya_gpu_fake maya_warnings Threads::Threads)
  add_test(NAME evict_experts_test COMMAND evict_experts_test)
  set_tests_properties(evict_experts_test PROPERTIES TIMEOUT 120)
  # PLAN-relief-reader-fence-142 step 4: the RAM tier's reader fence on gpu::fake - the give-way waits for the
  # CPU readers inside a trimmed blob instead of sleeping a guessed 250 ms.  The three properties the plan
  # names: a reader holding a blob keeps its bytes across the relief, reads beside trim/restore reliefs never
  # see a zeroed or wrong page, and a never-ending reader makes the relief give up (a later one succeeds once
  # the take-back restores the tier).  The fake-shim shape of the expert-cache tests above plus the seats
  # expert_source.cpp pulls in (the pool, the NUMA placement, the pinned arena); pinned.cu compiles as C++
  # against the compat shim - the property is set in this directory's scope only, so strata_core's CUDA
  # compile of the same file (the SAGUARO_QFN=ON build) is untouched.  No GPU, no CUDA toolkit.
  if(MAYA_CPU_X86 AND NOT APPLE)   # (pinned.cu needs linux/mman.h, the CPU expert kernels an x86-64 CPU)
    set_source_files_properties(engines/qfn/src/core/pinned.cu PROPERTIES LANGUAGE CXX)
    add_executable(relief_fence_test
      engines/qfn/tests/core/relief_fence_test.cpp
      engines/qfn/src/core/expert_source.cpp engines/qfn/src/core/expert_cache.cpp engines/qfn/src/core/vmm.cpp
      engines/qfn/src/core/pinned.cu
      engines/qfn/src/core/qfn_prefetch.cpp engines/qfn/src/core/conversation_memory.cpp
      engines/qfn/src/platform/memory.cpp engines/qfn/src/platform/numa_cpus.cpp engines/qfn/src/platform/numa.cpp
      engines/qfn/src/platform/numa_placement.cpp engines/qfn/src/core/numa_place.cpp
      engines/qfn/src/kernels/cpu/expert_layout.cpp engines/qfn/src/kernels/cpu/hadamard.cpp
      engines/qfn/src/kernels/cpu/pool.cpp)
    target_include_directories(relief_fence_test PRIVATE
      src/gpu/fake/compat src/gpu/fake engines/qfn/include include
      runtime/mem/include runtime/mem runtime/platform/include runtime/sample/include runtime/conv/include src)
    target_link_libraries(relief_fence_test PRIVATE maya_gpu_fake maya_warnings Threads::Threads)
    # The test never reaches the pool's GEMM compute (relief / trim / restore / blob reads only), so the
    # unreachable expert kernels are trimmed at link time rather than dragging the whole kernel layer into a
    # fence test: per-function / per-data sections plus dead-section stripping.  GNU ld / lld (the Linux
    # cpu-ctest job) spells it this way; MSVC never builds this block (Windows CI sets MAYA_BUILD_TESTS=OFF).
    if(NOT MSVC)
      target_compile_options(relief_fence_test PRIVATE -ffunction-sections -fdata-sections)
      target_link_options(relief_fence_test PRIVATE -Wl,--gc-sections)
    endif()
    add_test(NAME relief_fence_test COMMAND relief_fence_test)
    set_tests_properties(relief_fence_test PROPERTIES TIMEOUT 120)
  endif()
  # MU-7 (ref/DESIGN-metal-unify.md P4 item 4; ref/PLAN-migration.md P4 item 4): the shared host's "weights
  # mapped, own residency" branches on gpu::fake - the session-state carve and the weight upload's pinned staging.
  # Declaration set: no device carve (untouched address space, the fake records nothing) and no pinned staging (the
  # pair left null, the fake records nothing); left unset (the default, what CUDA/HIP never change): the plan is the
  # one it always was - a routed device carve and the two pinned staging buffers.  Drives the SAME code the host
  # runs (saguaro_qfn/core/host_residency.hpp).  No GPU, no CUDA toolkit (the gpu_fake_test pattern).
  add_executable(mu7_host_residency_test tests/mu7_host_residency_test.cpp)
  target_include_directories(mu7_host_residency_test PRIVATE
    src/gpu/fake/compat src/gpu/fake engines/qfn/include runtime/mem/include)
  target_link_libraries(mu7_host_residency_test PRIVATE maya_gpu_fake maya_warnings Threads::Threads)
  add_test(NAME mu7_host_residency_test COMMAND mu7_host_residency_test)
  set_tests_properties(mu7_host_residency_test PROPERTIES TIMEOUT 120)
  # p3-host-arena (1.4 P3 item 7; ref/ARCH-saguaro.md 5.6 + 2.4, ref/SPEC-saguaro.md CTX-3a, MEM-1,
  # PERF-9): the HostArena's CPU test on gpu::fake - per-NUMA-node placement, the TTM pinned bound,
  # the bounce ring past it, and the rule the job exists for: alloc() makes no registration, so
  # cudaHostRegister never runs on the decode path.  The runtime/mem library against the fake's host
  # memory (NUMA nodes + the TTM cap); no GPU, no CUDA (the gpu_fake_test pattern).
  add_executable(host_arena_test runtime/mem/tests/host_arena_test.cpp)
  target_include_directories(host_arena_test PRIVATE runtime/mem/include)
  target_link_libraries(host_arena_test PRIVATE maya_gpu_fake maya_warnings)
  add_test(NAME host_arena_test COMMAND host_arena_test)
  set_tests_properties(host_arena_test PROPERTIES TIMEOUT 120)
  # PLAN-rt-device-arena item 4: the DeviceArena's CPU test on gpu::fake - grow, shrink, reuse, the
  # addresses staying, fragmentation over 10K random grow / release, a refusal answered by the give-way,
  # a release that waits for the step's fence, and the accounting equal to what is backed.  Two things
  # make it more than a bookkeeping test: the ops are the REAL backends (runtime/mem/src/
  # device_arena_backend.cpp) compiled against the fake's compat shim first on the include path (the
  # gpu_fake_binding_selftest_test pattern), so the driver's entry-point resolution and the granule's
  # map / access / unmap / release are the code the card would run; and every write and read goes
  # THROUGH the arena's addresses, which the fake resolves only where a granule is actually mapped.
  # No GPU, no CUDA toolkit, no engine (the host_arena_test pattern); the top `include` is for the
  # compiled give-way table the Broker reads.
  add_executable(device_arena_test runtime/mem/tests/device_arena_test.cpp
    runtime/mem/src/device_arena.cpp runtime/mem/src/device_arena_backend.cpp)
  target_include_directories(device_arena_test PRIVATE
    src/gpu/fake/compat src/gpu/fake runtime/mem/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(device_arena_test PRIVATE maya_gpu_fake maya_warnings Threads::Threads)
  add_test(NAME device_arena_test COMMAND device_arena_test)
  set_tests_properties(device_arena_test PROPERTIES TIMEOUT 120)
  # PLAN-rt-device-arena-cardtest item 2: the DeviceArena's card test - one program, CUDA and HIP from
  # the same source, run on a card (the seat below).  Item 4: the CPU run of the SAME program's steps on
  # gpu::fake, so the program's own logic is tested without a card.  The fake's streams are immediate,
  # so the busy-stream half of the fence step is not modelled here (the step says so on its line) and
  # the kernels are compiled out (SAGUARO_ARENA_CARDTEST_FAKE compiles the file as plain C++).  The fake
  # seat is CPU-builds-only: a GPU build compiles the one source as CUDA / HIP for the card seat, and a
  # source file carries one language per configure.  No card, no CUDA toolkit, no engine here (the
  # device_arena_test pattern); the limit is small so the run stays quick (the fake's granule is 64 KiB).
  if(NOT MAYA_ENABLE_CUDA AND NOT MAYA_ENABLE_HIP)
    add_executable(rt_device_arena_card_test_fake runtime/mem/tests/rt_device_arena_card_test.cu
      runtime/mem/src/device_arena.cpp runtime/mem/src/device_arena_backend.cpp)
    set_source_files_properties(runtime/mem/tests/rt_device_arena_card_test.cu PROPERTIES LANGUAGE CXX)
    target_compile_definitions(rt_device_arena_card_test_fake PRIVATE SAGUARO_ARENA_CARDTEST_FAKE=1)
    target_include_directories(rt_device_arena_card_test_fake PRIVATE
      src/gpu/fake/compat src/gpu/fake runtime/mem/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(rt_device_arena_card_test_fake PRIVATE maya_gpu_fake maya_warnings Threads::Threads)
    add_test(NAME rt_device_arena_card_test_fake COMMAND rt_device_arena_card_test_fake --max-mib 256)
    set_tests_properties(rt_device_arena_card_test_fake PROPERTIES TIMEOUT 300)
  endif()
  # PLAN-rt-device-arena-cardtest item 2's card seat: the manager runs it on a card (one card; the ctest
  # label gpu; SKIP_RETURN_CODE 77 - the program prints SKIP and exits 77 when no card is visible, which
  # ctest reads as a skip, not a failure).  --max-mib defaults to the plan's 2048; --remap-ab is the
  # plan's item 3 (the remap A/B under 60 s).  The AMD build compiles the one source through
  # include/saguaro/hip_compat (maya_hip_runtime puts it first on the path and force-includes it), so every
  # cuda* name maps to its hip one; the .cu suffix is not in the HIP glob's roots (runtime/ is not
  # src/ bench/ tests/), so the HIP build names the file's language here.
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    add_executable(rt_device_arena_card_test runtime/mem/tests/rt_device_arena_card_test.cu
      runtime/mem/src/device_arena.cpp runtime/mem/src/device_arena_backend.cpp)
    target_include_directories(rt_device_arena_card_test PRIVATE
      runtime/mem/include ${CMAKE_CURRENT_SOURCE_DIR}/include ${_maya_gpu_include_directories})
    target_link_libraries(rt_device_arena_card_test PRIVATE
      ${_maya_gpu_runtime_target} maya_warnings Threads::Threads)
    if(MAYA_ENABLE_HIP)
      set_source_files_properties(runtime/mem/tests/rt_device_arena_card_test.cu PROPERTIES LANGUAGE HIP)
    endif()
    add_test(NAME rt_device_arena_card_test COMMAND rt_device_arena_card_test)
    set_tests_properties(rt_device_arena_card_test PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77 LABELS gpu)
  endif()
  # p3-foreign-pressure step 4 (PLAN-migration P3 item 11; MEM-9, MEM-11, SCHED-11; D-008, D-038): the
  # pressure path's CPU test on gpu::fake - the fake foreign process (grab_vram / release_vram) is the
  # game-pressure case the plan names.  The pure decisions (the foreign figure, qe4's shrink restated on
  # the card-use figure, the answered rule, the host bars with the pinned bytes counted, item A's
  # compiled host give order), the monitor posting a PressureRequest off the fake card and the serve
  # loop's drain running it through Broker::external_pressure (give order) / regrow (K/V first then
  # experts), the exhaustion the "game" heartbeat reason names, nothing in dedicated mode, and item A
  # step 3 (HostArena::set_pin_paused keeps NEW K/V host chunks pageable).  No GPU, no CUDA (the
  # host_arena_test / gpu_fake_test pattern); the top `include` matches broker_test's.
  add_executable(pressure_test runtime/mem/tests/pressure_test.cpp)
  target_include_directories(pressure_test PRIVATE runtime/mem/include src/gpu/fake ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(pressure_test PRIVATE maya_gpu_fake maya_warnings Threads::Threads)
  add_test(NAME pressure_test COMMAND pressure_test)
  set_tests_properties(pressure_test PROPERTIES TIMEOUT 120)
  # 1.4 P3 item 19 / MU-3 (ref/DESIGN-metal-unify.md 4's "macOS pressure", 6's MU-3 row; ref/SPEC-saguaro.md
  # MEM-9, MEM-14): the Mac pressure path's CPU test - the pure decision table (runtime/mem/platform/mac_facts.hpp's
  # pressure_step / pressure_regrow_fits restated: warn 1.5 GB, critical half the pool in use, the 2 s
  # same-level window, the share-rising counted rule, the 10 s hold and the hysteresis regrow room) and
  # the monitor's Mac beat over RECORDED Mac-like sample sequences (pressure rising, a game starting,
  # pressure falling -> regrow), posted as Where::unified asks that the drain runs through
  # Broker::external_pressure (give order) / regrow (K/V first then experts).  No Apple API, no Mac, no
  # GPU: the sampler is a script; the adapter (saguaro_mem_mac_pressure, APPLE-gated above) is the
  # Mac build's check, listed in REPORT-mu-3-mac-pressure.md.  The top `include` matches broker_test's
  # (evictable.hpp reads the compiled give-way table).
  add_executable(mac_pressure_test runtime/mem/tests/mac_pressure_test.cpp)
  target_include_directories(mac_pressure_test PRIVATE runtime/mem/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mac_pressure_test PRIVATE maya_warnings Threads::Threads)
  add_test(NAME mac_pressure_test COMMAND mac_pressure_test)
  set_tests_properties(mac_pressure_test PROPERTIES TIMEOUT 120)
  # MU-2 (PLAN-mu-2-mac-drain step 2; ref/DESIGN-metal-unify 6's MU-2 row): the unified pool's drain on
  # mu-4's fake unified-memory host - the arena as the table's rank-7 Evictable (runtime/mem's
  # unified_drain.hpp), the monitor's Mac beat posting Where::unified asks, UnifiedGiveDrain's two gates
  # (skip while the available share is high; stop after a give that freed NOTHING until the CLEAR), and
  # the plan's four cases end to end: warn -> give, clear -> regrow bounded by the pool's capacity, no
  # thrash (the counted rule + both gates), and the K/V growing beside the arena with D-019's reserve
  # (the capacity - the OS working set counted once - refusing past it).  gpu::fake's unified mode is
  # the "as a Mac" pool (the gpu_fake_unified_test pattern); no Apple API, no Mac, no GPU.  The top
  # `include` matches mac_pressure_test's (evictable.hpp reads the compiled give-way table).
  # The P3 exit's two further DESIGN-metal-unify 4 cases run here on the REAL Ledger over the fake's
  # one pool (runtime/mem/src/backend_cuda.cpp against the fake's compat shim, gpu_fake_unified_test's
  # seat): two conversations with one growing to its end and the arena back at its target after one
  # regrow (the bytes checked in the Ledger), and an idle conversation's K/V parking before the arena
  # gives (MEM-7's unified wording, D-045).
  add_executable(unified_drain_test
    runtime/mem/tests/unified_drain_test.cpp runtime/mem/src/backend_cuda.cpp)
  target_include_directories(unified_drain_test PRIVATE
    src/gpu/fake/compat src/gpu/fake runtime/mem/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(unified_drain_test PRIVATE maya_gpu_fake maya_warnings Threads::Threads)
  add_test(NAME unified_drain_test COMMAND unified_drain_test)
  set_tests_properties(unified_drain_test PROPERTIES TIMEOUT 120)
  # rocm-pressure-swap: the host readers (pswpout, amdgpu GTT) on a fake tree - pure, no GPU.
  add_executable(host_signals_test runtime/mem/tests/host_signals_test.cpp)
  target_include_directories(host_signals_test PRIVATE runtime/mem/include)
  target_link_libraries(host_signals_test PRIVATE maya_warnings)
  add_test(NAME host_signals_test COMMAND host_signals_test)
  # p3-mem-thread-pregrow (1.4 P3 item 7; ref/ARCH-saguaro.md 2.1's `mem` thread + 2.2's step loop +
  # 5.6's host arena, ref/SPEC-saguaro.md PERF-9/OBS-3): the mem worker's CPU test on gpu::fake -
  # jobs run off the caller's thread, completions come back, the pregrow watermark posts instead of
  # stalling and grow_stall_total() moves only when the step must wait, a full queue drops rather than
  # blocking the step, stop() drains, and the arena's ensure (both shapes) runs on the worker's thread.
  # No GPU, no CUDA (the host_arena_test pattern).
  add_executable(mem_worker_test runtime/mem/tests/mem_worker_test.cpp)
  target_include_directories(mem_worker_test PRIVATE runtime/mem/include)
  target_link_libraries(mem_worker_test PRIVATE maya_gpu_fake maya_warnings Threads::Threads)
  add_test(NAME mem_worker_test COMMAND mem_worker_test)
  set_tests_properties(mem_worker_test PROPERTIES TIMEOUT 120)
  # p3-l1-scenarios (PLAN-p3-l1-scenarios step 1; ref/ARCH-saguaro.md 15's L1 list; ref/P3-BREAKDOWN.md
  # Q9; PLAN-migration.md's P3 exit): the P3 L1 scenario suite on gpu::fake - the P3 libraries driven
  # the way the engine will call them (the claim book, the give-way Broker over fake evictables,
  # displacement and the equal-rank break, the pause bookkeeping, the planner and the memory modes,
  # the HostArena, the vision loan): the Paul 164K case, two growing to exhaustion, the equal-rank
  # break forced and unforced, a paused resume with no duplicate token, no refusal outcome anywhere,
  # an impossible config rejected, a dedicated pin failure, forced continues shared, game pressure
  # with continuous heartbeats, vision wait + overrun.  Q9's answer: main() runs on the fakes only
  # after P4 (ARCH 0: P3's code is libraries called from main()), so this is the libraries' L1, not
  # the engine's.  No GPU, no CUDA, no engine (the host_arena_test / gpu_fake_test pattern).
  add_executable(p3_scenarios_test runtime/tests/p3_scenarios_test.cpp)
  target_include_directories(p3_scenarios_test PRIVATE
    engines/qfn/src/program engines/qfn/include runtime/conv/include runtime/mem/include
    runtime/sched/include src/gpu/fake ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(p3_scenarios_test PRIVATE maya_gpu_fake maya_warnings Threads::Threads)
  add_test(NAME p3_scenarios_test COMMAND p3_scenarios_test)
  set_tests_properties(p3_scenarios_test PROPERTIES TIMEOUT 120)
  # p3-binding-probe: the engine's remap self-test (runtime/mem/src/binding_selftest.cpp, the shared core in
  # binding_selftest_core.hpp) + vmm.cpp run on gpu::fake - the 10-iteration map/checksum/unmap loop the load runs on
  # a card, on CPU against the fake's capacity-accounted VMM (no GPU, no CUDA toolkit).  The fake's compat shim goes
  # first on the include path so vmm.cpp and the self-test compile unchanged; the fake answers the VMM-support
  # attribute with 1, so the probe's VMM condition holds and the self-test exercises the real map/unmap path.
  add_executable(gpu_fake_binding_selftest_test
    runtime/mem/tests/binding_selftest_fake_test.cpp
    runtime/mem/src/binding_selftest.cpp
    engines/qfn/src/core/vmm.cpp)
  target_include_directories(gpu_fake_binding_selftest_test PRIVATE
    src/gpu/fake/compat src/gpu/fake engines/qfn/include runtime/mem/include)
  target_link_libraries(gpu_fake_binding_selftest_test PRIVATE maya_gpu_fake maya_warnings Threads::Threads)
  add_test(NAME gpu_fake_binding_selftest_test COMMAND gpu_fake_binding_selftest_test)
  set_tests_properties(gpu_fake_binding_selftest_test PROPERTIES TIMEOUT 120)
  # The planner's CLI and table test.  The planner library itself (maya_mem_planner -
  # runtime/mem/include/saguaro/mem/planner.hpp, namespace saguaro::mem) is defined above, out of this guard,
  # per PLAN-int-14b step 3 / ref/P3-BREAKDOWN.md Q3: the planner moved out of src/mem and is no longer
  # test-only, so P3's load links it without MAYA_BUILD_TESTS.
  # the `mem-plan` CLI: the planner on its own, CPU-only - ARCH 3's `saguaro-<family> --plan <config>` until
  # the engine binaries carry the flag (P3/P4); it reads the tests/fixtures/mem_planner/ fixture format.
  add_executable(mem_plan runtime/mem/src/plan_main.cpp)
  target_link_libraries(mem_plan PRIVATE maya_mem_planner)
  # the planner's table test (the plan p2-planner's "Table tests: the four production configs ... as fixtures"):
  # the arithmetic's unit checks - ARCH 5.2's own three among them (the 8 x 1M config on a fake 8 GB GPU +
  # 16 GB RAM host, the asymmetric two-node host, the ROCm TTM limit) - and the four fixtures from
  # tests/fixtures/mem_planner/ with their verdicts and numbers pinned.  CPU-only; it runs from the source
  # root to find the fixtures.
  add_executable(mem_planner_test tests/mem_planner_test.cpp)
  target_link_libraries(mem_planner_test PRIVATE maya_mem_planner)
  add_test(NAME mem_planner_test COMMAND mem_planner_test)
  set_tests_properties(mem_planner_test PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # p9-exec-choose: the pure exec::choose (PLAN-migration P9 item 1; PLAT-3 - multi-GPU designs are N-way
  # and topology-aware): the five topologies of the plan as fake facts (mangonel's 4xT4 two-socket box,
  # mortar's one card, Paul's P40 + GTX 1080 without P2P, a fake 4xV100 NVLink box, a fake 8-card box), the
  # rule table's rows and the cost model's arithmetic (runtime/exec/tests/choose_test.cpp; no GPU, no CUDA)
  add_executable(exec_choose_test runtime/exec/tests/choose_test.cpp)
  target_link_libraries(exec_choose_test PRIVATE maya_exec_choose)
  add_test(NAME exec_choose_test COMMAND exec_choose_test)
  # p9-exec-comm: the exec::Comm implementations (PLAN-migration P9 item 2; PLAT-3): the plan's five
  # topologies as fake facts over a fake device layer - the per-pair pick and its agreement with choose()'s
  # answers, the bounce path's chunking (bounce_plan's arithmetic, the ring's slot rotation, the copy
  # sequence), the peer copy's gate and its fallback, the NCCL/RCCL verbs over a fake backend, the factory's
  # refusals (runtime/exec/tests/comm_test.cpp; no GPU, no CUDA, no NCCL)
  add_executable(exec_comm_test runtime/exec/tests/comm_test.cpp)
  target_link_libraries(exec_comm_test PRIVATE maya_exec_comm)
  add_test(NAME exec_comm_test COMMAND exec_comm_test)
  # p9-comm-bench: the bench's --fake flow (PLAN-p9-comm-bench; PLAT-3 - multi-GPU designs are N-way and
  # topology-aware): the size table's figures against the engine code they cite, the fake box's pair rule
  # (pairs of cards are the P2P pairs), the row set per pair (impls x ops x sizes), the two verification
  # rows landing, the JSON's keys and the CPU build's refusal - all on the CPU fake device
  # (tools/bench/comm_bench/fake_test.cpp; no GPU, no CUDA, no NCCL)
  add_executable(comm_bench_fake_test tools/bench/comm_bench/fake_test.cpp src/ds4/ds4_host_ar.cpp)
  target_link_libraries(comm_bench_fake_test PRIVATE maya_exec_comm maya_warnings)
  add_test(NAME comm_bench_fake_test COMMAND comm_bench_fake_test)
  # the bench binary's own --fake run as a ctest entry (the manager's card runs are the same binary without
  # --fake; exact commands in REPORT-p9-comm-bench.md)
  add_test(NAME comm_bench_fake COMMAND comm_bench --fake --iters 5 --warmup 2)
endif()

set(_maya_cpu_sources src/kernels/cpu/pool.cpp src/kernels/cpu/expert_layout.cpp
                        src/kernels/cpu/exl3_ref.cpp src/kernels/cpu/glimmer_attn.cpp
                        src/kernels/cpu/glimmer_linear.cpp
                        src/kernels/cpu/glimmer_prefill.cpp)
if(MAYA_CPU_X86)
  list(APPEND _maya_cpu_sources src/kernels/cpu/expert.cpp src/kernels/cpu/q2_avx2.cpp
       src/kernels/cpu/exl3_cpu.cpp)
else()
  list(APPEND _maya_cpu_sources src/kernels/cpu/portable.cpp)
endif()
add_library(maya_kernels_cpu STATIC ${_maya_cpu_sources})
# kernel-names-143: the CPU backend's explicit choice - its glimmer_* entry points
# live in maya::kernels::cpu (headers forward maya::kernels::* to them only when
# this define is present without MAYA_KERNELS_GPU_IMPL).
target_compile_definitions(maya_kernels_cpu PUBLIC MAYA_KERNELS_CPU_IMPL=1)
target_include_directories(maya_kernels_cpu PUBLIC include)
# Plan v0.3 P6: only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
# and the engine picks the kernels at run time (cpu_avx512_ok).  clang-cl takes the MSVC branch's /arch: spelling
# (D-021); the block below the source lists gives it the /clang: feature flags cl does not need named.
if(MAYA_CPU_X86 AND (MSVC OR _maya_clang_cl))
  set_source_files_properties(src/kernels/cpu/expert.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
elseif(MAYA_CPU_X86)
  # GCC/Clang spell it differently, and `-mavx512vnni` alone is not enough: VBMI is a separate feature bit.
  # A toolchain whose assembler has no VNNI (#535: Rocky Linux 9's GCC 11 + binutils 2.35, "unsupported instruction
  # `vpdpbusd'") builds the kernel with AVX512-BW's u8 x s8 dot products instead - the same sums (expert.cpp) - and
  # MAYA_CPU_VNNI_EMULATE=ON chooses that on any toolchain (tests)
  option(MAYA_CPU_VNNI_EMULATE "CPU expert kernel: AVX512-BW in place of VNNI's dot products" OFF)
  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_FLAGS "-mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx512vbmi -mf16c -mfma")
  check_cxx_source_compiles([=[
#include <immintrin.h>
__m256i f(__m256i a, __m256i b, __m256i c) { return _mm256_dpbusd_epi32(a, b, c); }
__m512i g(__m512i a, __m512i b, __m512i c) { return _mm512_dpbusd_epi32(a, b, c); }
int main() { return 0; }
]=] MAYA_CPU_VNNI_ASM)
  unset(CMAKE_REQUIRED_FLAGS)
  if(MAYA_CPU_VNNI_ASM AND NOT MAYA_CPU_VNNI_EMULATE)
    set_source_files_properties(src/kernels/cpu/expert.cpp
                                PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  else()
    if(NOT MAYA_CPU_VNNI_EMULATE)
      message(STATUS "Saguaro: the compiler or its assembler has no AVX512-VNNI - the CPU expert kernel uses AVX512-BW's "
                     "dot products (the same sums)")
    endif()
    set_source_files_properties(src/kernels/cpu/expert.cpp
                                PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vbmi;-mf16c;-mfma"
                                           COMPILE_DEFINITIONS "MAYA_CPU_DPBUSD_BW=1")
  endif()
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
endif()
find_package(Threads REQUIRED)
target_link_libraries(maya_kernels_cpu PUBLIC Threads::Threads)

# ---- plan v0.3 P6: the i-quant models' CPU experts (IQ2_XS / IQ3_XXS files) ----
#
# The CPU computes a native expert with ggml-cpu's own dot products (`ggml_get_type_traits_cpu`), so an IQ
# weight means exactly what it means in llama.cpp.  ggml is built static from a llama.cpp checkout: a local one
# with -DMAYA_GGML_DIR=..., otherwise the pinned upstream commit (third_party/ggml/VERSION.txt).
option(MAYA_NATIVE_EXPERTS "Native (IQ) expert support through ggml-cpu" ON)
set(MAYA_GGML_DIR "" CACHE PATH "llama.cpp checkout to take ggml from (empty: fetch the pinned commit)")
if(MAYA_PREFILL_MMQ AND NOT MAYA_NATIVE_EXPERTS)
  message(FATAL_ERROR "MAYA_PREFILL_MMQ requires MAYA_NATIVE_EXPERTS=ON for GGML sources")
endif()
if(MAYA_NATIVE_EXPERTS)
  enable_language(C)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(GGML_STATIC ON CACHE BOOL "" FORCE)
  set(GGML_CUDA OFF CACHE BOOL "" FORCE)
  set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  if(NOT MAYA_CPU_X86)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    if(NOT GGML_CPU_ARM_ARCH)
      set(GGML_CPU_ARM_ARCH "armv8.6-a+dotprod+i8mm+fp16" CACHE STRING "ggml-cpu ARM arch flags" FORCE)
    endif()
  elseif(MAYA_PORTABLE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    foreach(_f GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2)
      set(${_f} ON CACHE BOOL "" FORCE)
    endforeach()
  else()
    set(GGML_NATIVE ON CACHE BOOL "" FORCE)
    if((MSVC OR _maya_clang_cl) AND MAYA_CPU_X86)
      # ggml-cpu's AVX2/FMA choice from the CPU itself, not from test programs Smart App Control can block
      include(cmake/win_cpu_guard.cmake)
      maya_win_cpu_guard_seed()
    endif()
  endif()
  if(MAYA_GGML_DIR)
    add_subdirectory(${MAYA_GGML_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  else()
    include(FetchContent)
    FetchContent_Declare(maya_llamacpp
      GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
      GIT_TAG 3cf03257f219afbe7334045ff7c6a06ac68c627d
      GIT_SHALLOW FALSE)
    FetchContent_GetProperties(maya_llamacpp)
    if(NOT maya_llamacpp_POPULATED)
      FetchContent_Populate(maya_llamacpp)
    endif()
    add_subdirectory(${maya_llamacpp_SOURCE_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  endif()
  if(COMMAND maya_win_cpu_guard_check)
    maya_win_cpu_guard_check()
  endif()
  # part of maya_kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
  # one-pass static linking has no cycle to resolve)
  if(MAYA_CPU_X86)
    target_sources(maya_kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp src/kernels/cpu/iq_avx512.cpp
                                             src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/kq_avx512.cpp src/kernels/cpu/iq_avx1.cpp
                                             src/kernels/cpu/iq_avx512_one.cpp src/kernels/cpu/iq2v_rows.cpp
                                             src/kernels/cpu/iq3v_rows.cpp)
  else()
    target_sources(maya_kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp)
  endif()
  target_include_directories(maya_kernels_cpu PRIVATE third_party/ggml)
  if(MAYA_CPU_X86 AND (MSVC OR _maya_clang_cl))
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(src/kernels/cpu/kq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    # Match the non-MSVC no-contraction mode: IQ1_M's subnormal-scale parity checks need it too.
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:strict")
    set_source_files_properties(src/kernels/cpu/iq_avx512_one.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    # (the second-generation IQ2 rows: VEX encodings throughout - without /arch the compiler's own SSE code beside
    #  them cost a third of their speed on Golden Cove.  Their AVX-512 forms are compiled on their own under
    #  /arch:AVX512 (saguaro_kernel_variants' avx512 variant below, MAYA_IQV_SPLIT): under /arch:AVX2 they ran at
    #  about half their speed, so the CPU's pick took AVX2 forms that lose once every thread runs - Windows decode
    #  -40% on a 48-thread Xeon, #1235.  The caller runs each form only where the CPU takes it)
    set_source_files_properties(src/kernels/cpu/iq2v_rows.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:strict"
                                COMPILE_DEFINITIONS "MAYA_IQV_SPLIT=1")
    # (the second-generation IQ3_XXS / IQ4_XS / 4-bit IQ2_XXS rows: the same, for the same reason)
    set_source_files_properties(src/kernels/cpu/iq3v_rows.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:strict"
                                COMPILE_DEFINITIONS "MAYA_IQV_SPLIT=1")
  elseif(MAYA_CPU_X86)
    # (the second-generation IQ2 / IQ3 rows: each function's instruction set its own, no contraction; run only
    #  where the caller's CPU check says so - saguaro-hy4's src/hy4/ds4/ds4_iq_cpu.cpp)
    set_source_files_properties(src/kernels/cpu/iq2v_rows.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    set_source_files_properties(src/kernels/cpu/iq3v_rows.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    # (no VNNI / VBMI needed - cpu_avx512bw_ok() is enough to run them; no FP contraction: their sums must take
    # ggml-cpu's float steps exactly, see iq_avx512.cpp)
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mf16c;-mfma;-ffp-contract=off")
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    # (the AVX1 rows set their ISA per function: target("avx,sse4.2,ssse3"))
    set_source_files_properties(src/kernels/cpu/iq_avx1.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    # the one-token IQ2_XXS rows: VBMI's multishift and BMI2's pdep (run only where cpu_avx512_ok() and BMI2 say so)
    set_source_files_properties(src/kernels/cpu/iq_avx512_one.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vbmi;-mbmi2;-mf16c;-mfma;-ffp-contract=off")
    # (AVX-512F/BW only: Skylake-SP Xeons have no VNNI, and this kernel does not need it)
    set_source_files_properties(src/kernels/cpu/kq_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mf16c;-mfma")
  endif()
  target_link_libraries(maya_kernels_cpu PUBLIC ggml-cpu ggml-base)
  target_compile_definitions(maya_kernels_cpu PUBLIC MAYA_NATIVE_EXPERTS=1)
  if(MAYA_CPU_X86 AND (MSVC OR _maya_clang_cl))
    # BLD-4 (SPEC S-18, ARCH 13.1, PLAN-migration P1 item 10): the AVX-512 forms' own compile - the *_z.cpp
    # wrappers (deleted) were the base .cpp under IQ?V_PART=2 and /arch:AVX512; saguaro_kernel_variants()
    # (engines/qfn/cmake/, included below for the pool's use) compiles each base under its PART=2 define instead,
    # a variant object beside the target's own.  COPY_SOURCES: the bases' /arch:AVX2 is a source-file property
    # (above), a source-file property has no per-target scope, and CMake puts those after the target's options -
    # a same-file variant would compile the AVX-512 forms under /arch:AVX2 (cl takes the last /arch).  The
    # variant compiles a build-tree copy (add_custom_command, the base its full DEPENDS - BLD-1's shape) carrying
    # no per-file properties, and its OPTIONS name the ISA exactly as the wrappers' property did.  clang-cl:
    # /arch:AVX512 leaves VNNI/VBMI off there, so the variant carries the same /clang: feature flags the
    # clang-cl block in engines/qfn/CMakeLists.txt (the one that globs engines/qfn's own src/kernels/cpu tree)
    # adds to a file with the /arch:AVX512 property - the copies live in the build tree, outside that block's
    # glob.  Not the block below in this file: that is the MAYA_ENABLE_SYCL-gated icx block, which adds only
    # vnni+vbmi.  The ten /clang: flags in the list below are engines/qfn's, duplicated deliberately - an edit
    # to either belongs in both.  Called after the links and MAYA_NATIVE_EXPERTS: the call reads the target's
    # flags once, at the call.
    include(${CMAKE_CURRENT_SOURCE_DIR}/engines/qfn/cmake/saguaro_kernel_variants.cmake)
    if(_maya_clang_cl)
      set(_maya_iqv_z_opts "/arch:AVX512;/fp:strict;/clang:-mavx512f;/clang:-mavx512bw;/clang:-mavx512vl"
                           "/clang:-mavx512dq;/clang:-mavx512vnni;/clang:-mavx512vbmi;/clang:-mavx512vpopcntdq"
                           "/clang:-mbmi2;/clang:-mf16c;/clang:-mfma")
    else()
      set(_maya_iqv_z_opts "/arch:AVX512;/fp:strict")
    endif()
    saguaro_kernel_variants(TARGET maya_kernels_cpu
        SOURCES src/kernels/cpu/iq2v_rows.cpp
        VARIANT avx512 DEFINES IQ2V_PART=2 OPTIONS ${_maya_iqv_z_opts}
        COPY_SOURCES)
    saguaro_kernel_variants(TARGET maya_kernels_cpu
        SOURCES src/kernels/cpu/iq3v_rows.cpp
        VARIANT avx512 DEFINES IQ3V_PART=2 OPTIONS ${_maya_iqv_z_opts}
        COPY_SOURCES)
  endif()
  # DeepSeek's DSpark markov head as Q8_0 blocks (DS4_MARKOV_Q8, src/ds4/ds4_markov_q8.hpp) byte for byte against
  # ggml's quantize_row_q8_0_ref, a head group member's rows against the whole head's (no GPU)
  add_executable(ds4_markov_q8_test tests/ds4_markov_q8_test.cpp)
  target_include_directories(ds4_markov_q8_test PRIVATE include)
  target_link_libraries(ds4_markov_q8_test PRIVATE ggml-base)
  if(MAYA_BUILD_TESTS)
    add_test(NAME ds4_markov_q8_test COMMAND ds4_markov_q8_test)
    # GLM's split-base expert rows (the CPU lane on a GGUF's own gate/up/down tensors) vs the contiguous blob path
    add_executable(native_split_test src/kernels/cpu/native_split_test.cpp)
    target_link_libraries(native_split_test PRIVATE maya_kernels_cpu)
    add_test(NAME native_split_test COMMAND native_split_test)
    # the multi-token expert rows (iq_avx512 / iq_avx2) bit for bit against ggml-cpu's dot, and GLM's split rows for a
    # window of tokens against the same tokens one at a time
    if(MAYA_CPU_X86)   # (#471: x86-only kernels - native rows, the IQ1_S rows without pdep)
      add_executable(native_rows_exact_test src/kernels/cpu/native_rows_exact_test.cpp)
      target_link_libraries(native_rows_exact_test PRIVATE maya_kernels_cpu)
      add_test(NAME native_rows_exact_test COMMAND native_rows_exact_test)
      # DeepSeek's CPU-lane IQ1_S rows (src/ds4/ds4_iq_cpu.cpp) bit for bit against ggml-cpu's dot: the form without pdep
      # (AMD Zen / Zen+ / Zen 2's default) forced on any CPU, and the measured choice
      add_executable(ds4_iq1_rows_test tests/ds4_iq1_rows_test.cpp src/ds4/ds4_iq_cpu.cpp)
      target_include_directories(ds4_iq1_rows_test PRIVATE third_party/ggml)
      target_link_libraries(ds4_iq1_rows_test PRIVATE maya_kernels_cpu)
      add_test(NAME ds4_iq1_rows_nopdep COMMAND ds4_iq1_rows_test)
      set_tests_properties(ds4_iq1_rows_nopdep PROPERTIES ENVIRONMENT DS4_IQ1_PDEP=0)
      add_test(NAME ds4_iq1_rows_measured COMMAND ds4_iq1_rows_test)
      set_tests_properties(ds4_iq1_rows_measured PROPERTIES ENVIRONMENT DS4_IQ1_PDEP=1)
      # saguaro-ling's CPU lane (the post-SiLU clamp: iq_cpu_gate_up / iq_cpu_q4x_gate_up with a negative limit, built
      # with MAYA_LING_SWIGLU as saguaro-ling builds that file) against ggml-cpu's dot, bit for bit.  No GPU.
      add_executable(ling_gu_clamp_test tests/ling_gu_clamp_test.cpp src/hy4/ds4/ds4_iq_cpu.cpp)
      target_include_directories(ling_gu_clamp_test PRIVATE include src/hy4/ds4 src/ds4 third_party/ggml)
      target_compile_definitions(ling_gu_clamp_test PRIVATE MAYA_LING_SWIGLU)
      target_link_libraries(ling_gu_clamp_test PRIVATE maya_kernels_cpu)
      add_test(NAME ling_gu_clamp_test COMMAND ling_gu_clamp_test)
    endif()
    # hy4::Lane::parallel_for's thread safety under concurrent callers (e.g. Ling's 2-GPU stage_worker threads
    # staging unpinned experts at once; src/hy4/hy4_lane.cpp over the CPU rows; no GPU, no model)
    add_executable(hy4_lane_concurrent_test tests/hy4_lane_concurrent_test.cpp src/hy4/hy4_lane.cpp
                        src/hy4/ds4/ds4_iq_cpu.cpp src/hy4/ds4/ds4_gguf_cpu.cpp)
    target_include_directories(hy4_lane_concurrent_test PRIVATE include src/hy4 src/hy4/ds4 src/ds4 third_party/ggml)
    find_package(Threads REQUIRED)
    target_link_libraries(hy4_lane_concurrent_test PRIVATE maya_kernels_cpu Threads::Threads)
    target_compile_definitions(hy4_lane_concurrent_test PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS)
    add_test(NAME hy4_lane_concurrent_test COMMAND hy4_lane_concurrent_test)
    # (the pre-fix race's test-side failure mode is a hang - a caller's `done` crossing another's job - so a
    # regression that removes the lock fails here as a timeout, not as a six-hour CI job)
    set_tests_properties(hy4_lane_concurrent_test PROPERTIES TIMEOUT 120)
  endif()
  if(MAYA_BUILD_TESTS AND (MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP))
    # the dense GEMV for several conversations at once (mv_nt) against the one-conversation GEMV, bit for bit; the
    # second run with the generic kernel alone (synthetic weights from ggml's quantizers)
    add_executable(glm_mv_nt_test tests/glm_mv_nt_test.cu)
    target_include_directories(glm_mv_nt_test PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_mv_nt_test PRIVATE maya_kernels ggml-base ${_maya_gpu_runtime_target})
    add_test(NAME glm_mv_nt_test COMMAND glm_mv_nt_test)
    add_test(NAME glm_mv_nt_generic COMMAND glm_mv_nt_test)
    set_tests_properties(glm_mv_nt_generic PROPERTIES ENVIRONMENT SAGUARO_GLM_MV_GENERIC=1)
    set_tests_properties(glm_mv_nt_test glm_mv_nt_generic PROPERTIES TIMEOUT 300)
  endif()
  if(MAYA_ENABLE_CUDA)
    # prompt-speed plan step 2b: llama.cpp's MMQ kernels (ggml-cuda, MIT) for the prompt path's experts, compiled
    # from the same checkout as ggml above - only mmq.cuh's instances for the packs' types and the quantizer, with
    # the few host symbols of ggml-cuda.cu they use in src/prefill/ggml_cuda_host.cu
    if(MAYA_GGML_DIR)
      set(_maya_gg ${MAYA_GGML_DIR}/ggml)
    else()
      set(_maya_gg ${maya_llamacpp_SOURCE_DIR}/ggml)
    endif()
    # The build-tree copy of ggml-cuda gets third_party/ggml/mmq-fused-swiglu.patch: fused expert SwiGLU and
    # explicit IQ1_S/IQ2_S/IQ3_S register-byte extraction. NVCC 13.2 on Windows can miscompile local byte-pointer
    # aliases into out-of-bounds codebook reads (covered by the independent CPU-dot regression).
    # Padded destination IDs in partial expert tiles are also guarded before loading shared memory.
    # The checkout stays untouched. The copy is redone when the checkout, its mmq.cuh or the patch changes. A checkout the patch
    # does not apply to builds from its own sources, and the prompt path keeps the separate SwiGLU kernel.
    set(_maya_mmq_patch ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml/mmq-fused-swiglu.patch)
    set(_maya_mmq_copy ${CMAKE_BINARY_DIR}/strata-ggml-cuda)
    file(SHA256 ${_maya_mmq_patch} _maya_mmq_patch_sha)
    file(SHA256 ${_maya_gg}/src/ggml-cuda/mmq.cuh _maya_mmq_src_sha)
    set(_maya_mmq_stamp "${_maya_gg}|${_maya_mmq_src_sha}|${_maya_mmq_patch_sha}")
    set(_maya_mmq_done "")
    if(EXISTS ${_maya_mmq_copy}/.strata-stamp)
      file(READ ${_maya_mmq_copy}/.strata-stamp _maya_mmq_done)
    endif()
    set(_maya_mmq_glu ON)
    if(NOT _maya_mmq_done STREQUAL _maya_mmq_stamp)
      find_package(Git)
    endif()
    if(NOT _maya_mmq_done STREQUAL _maya_mmq_stamp AND NOT GIT_FOUND)
      # (a source zip without git - docs/WINDOWS.md offers one: the checkout's own MMQ sources, as for a patch that
      # does not apply)
      message(WARNING "git was not found to apply third_party/ggml/mmq-fused-swiglu.patch: the pinned MMQ sources are "
                      "built as they are, and the prompt path keeps the separate SwiGLU kernel")
      set(_maya_mmq_glu OFF)
    elseif(NOT _maya_mmq_done STREQUAL _maya_mmq_stamp)
      file(REMOVE_RECURSE ${_maya_mmq_copy})
      file(COPY ${_maya_gg}/src/ggml-cuda/ DESTINATION ${_maya_mmq_copy})
      # (GIT_CEILING_DIRECTORIES: git applies the patch as a plain patch tool, not inside the repository holding the
      # build tree)
      execute_process(COMMAND ${CMAKE_COMMAND} -E env GIT_CEILING_DIRECTORIES=${CMAKE_BINARY_DIR}
                              ${GIT_EXECUTABLE} apply --ignore-whitespace ${_maya_mmq_patch}
                      WORKING_DIRECTORY ${_maya_mmq_copy} RESULT_VARIABLE _maya_mmq_rc ERROR_VARIABLE _maya_mmq_err)
      if(_maya_mmq_rc EQUAL 0)
        file(WRITE ${_maya_mmq_copy}/.strata-stamp "${_maya_mmq_stamp}")
      else()
        message(WARNING "third_party/ggml/mmq-fused-swiglu.patch (made for the pinned ggml, third_party/ggml/VERSION.txt) "
                        "does not apply to ${_maya_gg}/src/ggml-cuda - its own MMQ sources are built and "
                        "the prompt path keeps the separate SwiGLU kernel:\n${_maya_mmq_err}")
        file(REMOVE_RECURSE ${_maya_mmq_copy})
        set(_maya_mmq_glu OFF)
      endif()
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_maya_mmq_patch} ${_maya_gg}/src/ggml-cuda/mmq.cuh)
    if(_maya_mmq_glu)
      set(_maya_mmq ${_maya_mmq_copy})
    else()
      set(_maya_mmq ${_maya_gg}/src/ggml-cuda)
    endif()
    add_library(maya_mmq STATIC src/prefill/moe_mmq.cu src/prefill/ggml_cuda_host.cu ${_maya_mmq}/quantize.cu
                ${_maya_mmq}/convert.cu)
    if(_maya_mmq_glu)
      target_compile_definitions(maya_mmq PRIVATE MAYA_MMQ_GLU=1)
    endif()
    foreach(_t q2_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0 iq1_s q2_k q3_k q4_k q5_k q6_k q5_0)   # q8_0: the drafter's matrices (E-9); iq1_s, k-quants: GLM experts (docs/QUANT-PLAN.md)
      target_sources(maya_mmq PRIVATE ${_maya_mmq}/template-instances/mmq-instance-${_t}.cu)
    endforeach()
    target_include_directories(maya_mmq PRIVATE ${_maya_gg}/include ${_maya_gg}/src ${_maya_mmq}
                               PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(maya_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
    if(MSVC OR _maya_clang_cl)   # (nvcc's host code is cl's whatever compiles the C++ - D-021 - so the big-object
                                 #  host flag stands under clang-cl as under MSVC)
      target_compile_options(maya_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
    endif()
    target_link_libraries(maya_mmq PUBLIC ggml-base ${_maya_gpu_runtime_target})
    target_link_libraries(maya_prefill PUBLIC maya_mmq)
    target_compile_definitions(maya_prefill PUBLIC MAYA_PREFILL_MMQ=1)
    # the GLM fast path's prompt path (src/core/glm_prefill.cu) multiplies its experts with MMQ too
    target_link_libraries(maya_engine PUBLIC maya_mmq ${_maya_gpu_blas_target})
    if(MAYA_BUILD_TESTS)
      # the fused gate/up + SwiGLU product against the plain product + the SwiGLU kernel, bit for bit (synthetic
      # weights from ggml's quantizers)
      add_executable(glm_mmq_glu_test tests/glm_mmq_glu_test.cu)
      target_include_directories(glm_mmq_glu_test PRIVATE ${_maya_gpu_include_directories})
      target_link_libraries(glm_mmq_glu_test PRIVATE maya_mmq maya_kernels ggml-base ${_maya_gpu_runtime_target})
      add_test(NAME glm_mmq_glu_test COMMAND glm_mmq_glu_test)
      set_tests_properties(glm_mmq_glu_test PROPERTIES TIMEOUT 300)
    endif()
  elseif(MAYA_PREFILL_MMQ)
    # Compile only the pinned GGML MMQ and activation-quantizer sources used by prefill. This uses
    # common.cuh's native HIP path without enabling a second GGML HIP backend.
    if(MAYA_GGML_DIR)
      set(_maya_gg "${MAYA_GGML_DIR}/ggml")
    else()
      set(_maya_gg "${maya_llamacpp_SOURCE_DIR}/ggml")
    endif()
    set(_maya_mmq "${_maya_gg}/src/ggml-cuda")
    if(NOT EXISTS "${_maya_mmq}/common.cuh" OR NOT EXISTS "${_maya_mmq}/quantize.cu")
      message(FATAL_ERROR "The selected GGML source is missing the ggml-cuda MMQ sources: ${_maya_mmq}")
    endif()
    set(_maya_mmq_sources
      src/prefill/moe_mmq.cu
      src/prefill/moe_fused_rdna4.cu
      src/prefill/ggml_cuda_host.cu
      "${_maya_mmq}/quantize.cu"
      "${_maya_mmq}/convert.cu")
    target_compile_definitions(maya_engine PRIVATE MAYA_HIP_PREFILL_FUSED=1)
    foreach(_t q2_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0 iq1_s q2_k q3_k q4_k q5_k q6_k)
      list(APPEND _maya_mmq_sources "${_maya_mmq}/template-instances/mmq-instance-${_t}.cu")
    endforeach()
    set_source_files_properties(${_maya_mmq_sources} PROPERTIES LANGUAGE HIP)
    add_library(maya_mmq STATIC ${_maya_mmq_sources})
    target_include_directories(maya_mmq
      PRIVATE "${_maya_gg}/include" "${_maya_gg}/src" "${_maya_mmq}"
      PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(maya_mmq PRIVATE GGML_USE_HIP=1)
    target_link_libraries(maya_mmq PUBLIC ggml-base hip::host roc::hipblas)
    target_link_libraries(maya_prefill PUBLIC maya_mmq)
    target_compile_definitions(maya_prefill PUBLIC MAYA_PREFILL_MMQ=1)

    # Maya's GLM batched prompt path calls MMQ and BLAS directly, as on CUDA.
    target_link_libraries(maya_engine PUBLIC maya_mmq ${_maya_gpu_blas_target})
    # Numerical diagnostic: synthetic layouts by default, optional first-expert IQ3_XXS/IQ4_NL check with a pack.
    add_executable(hip_prefill_mmq_parity tests/hip/prefill_mmq_parity.cpp)
    target_include_directories(hip_prefill_mmq_parity PRIVATE "${_maya_gg}/include")
    target_link_libraries(hip_prefill_mmq_parity PRIVATE maya_prefill)
    add_test(NAME hip_prefill_mmq_parity COMMAND hip_prefill_mmq_parity)
    set_tests_properties(hip_prefill_mmq_parity PROPERTIES TIMEOUT 120)
    list(APPEND _maya_hip_tests hip_prefill_mmq_parity)
    add_executable(hip_prefill_fused_parity tests/hip/prefill_fused_parity.cpp)
    target_include_directories(hip_prefill_fused_parity PRIVATE "${_maya_gg}/include")
    target_link_libraries(hip_prefill_fused_parity PRIVATE maya_prefill maya_kernels)
    add_test(NAME hip_prefill_fused_parity COMMAND hip_prefill_fused_parity)
    set_tests_properties(hip_prefill_fused_parity PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)
    list(APPEND _maya_hip_tests hip_prefill_fused_parity)
    # the fused experts' speed at a layer's shape (not a test: hip_prefill_fused_bench [tokens] [reps] [gu] [down] [ds4])
    add_executable(hip_prefill_fused_bench EXCLUDE_FROM_ALL tests/hip/prefill_fused_bench.cpp)
    target_include_directories(hip_prefill_fused_bench PRIVATE "${_maya_gg}/include")
    target_link_libraries(hip_prefill_fused_bench PRIVATE maya_prefill maya_kernels)
  endif()
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    add_executable(native_expert_parity src/kernels/native_expert_parity.cpp)
    target_include_directories(native_expert_parity PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(native_expert_parity PRIVATE maya_kernels maya_kernels_cpu maya_artifact ${_maya_gpu_runtime_target})
  endif()
endif()

# clang-cl (D-021): it takes cl's /arch: spelling but, unlike cl, checks intrinsics against the enabled features -
# /arch:AVX512 leaves VNNI / VBMI (and F16C / FMA) off, /arch:AVX2 leaves FMA / F16C off - so every CPU kernel file
# carrying an /arch: level gets the same feature set the GCC/Clang branches above name through their -m flags,
# spelled /clang:.  The same shape as the closing block of engines/qfn/CMakeLists.txt (the one that globs engines/qfn's
# own src/kernels/cpu tree); a flag the file's options already carry is not repeated.  The AVX-512 superset matches
# what cl's /arch:AVX512 enables today (the GCC branch's narrower iq_avx512 set is about the assembler's #535, not
# about what may run).  Files without a per-file /arch: level (the pool, the probe, exl3_cpu.cpp and the AVX1 rows,
# whose ISAs are per-function target attributes) are left alone.  The saguaro_kernel_variants() copies are build-tree
# files outside this glob and carry their own explicit OPTIONS list.  Here, past the MAYA_NATIVE_EXPERTS section, so
# expert.cpp and q2_avx2.cpp - whose /arch: levels the block above maya_kernels_cpu sets with or without it - are
# covered too.
if(_maya_clang_cl)
  file(GLOB _maya_cpu_kernel_files "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cpu/*.cpp")
  foreach(_f IN LISTS _maya_cpu_kernel_files)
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
    foreach(_flag IN LISTS _add)
      if(NOT _flag IN_LIST _o)
        list(APPEND _o "${_flag}")
      endif()
    endforeach()
    set_source_files_properties("${_f}" PROPERTIES COMPILE_OPTIONS "${_o}")
  endforeach()
endif()

if(MAYA_ENABLE_CUDA AND MAYA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/hit_cpu_order_parity.cu")
  add_executable(hit_cpu_order_parity bench/micro/hit_cpu_order_parity.cu)
  target_link_libraries(hit_cpu_order_parity PRIVATE maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target})
endif()

if(MAYA_BUILD_TESTS)
  # Plan v0.3 P6: one expert applied to several tokens, bitwise vs the single-token kernel (synthetic, CPU only).
  # plan v0.3 P5: the device dequantizers vs the artifact's CPU dequantizers on the real shards (not a ctest: needs
  # the 38 GB model; run it by hand or from tools/gpu_session.py)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)   # #93: it needs the device dequantizers and a GPU runtime
    add_executable(dequant_bf16_test src/kernels/dequant_bf16_test.cpp)
    target_link_libraries(dequant_bf16_test PRIVATE maya_kernels maya_artifact ${_maya_gpu_runtime_target})
  endif()

  add_executable(expert_multi_test src/kernels/cpu/expert_multi_test.cpp)
  target_link_libraries(expert_multi_test PRIVATE maya_kernels_cpu)
  add_test(NAME expert_multi_test COMMAND expert_multi_test)

  add_executable(expert_parity src/kernels/cpu/expert_parity.cpp)
  target_link_libraries(expert_parity PRIVATE maya_kernels_cpu)
  # The pack is a REQUIRED input, not an optional one: this test compares against a real expert blob, and a
  # missing file would otherwise be reported as a pass by a test that skipped everything.  So the test is
  # registered ONLY where the pack exists (the expert_arena_load pattern in engines/qfn/CMakeLists.txt): a
  # test that silently skips is a test that stops running; an absent registration is visible in the
  # configure output.
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin)
    add_test(NAME expert_parity COMMAND expert_parity --selftest
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  else()
    message(STATUS "saguaro: pack/full/experts.bin absent - the expert parity test is NOT registered")
  endif()

  # GL0.4-shared: the five shared rows' CPU backend against the frozen family-local version (GL0.4 as
  # delivered), bitwise entry for entry - the move's pin (no GPU)
  add_executable(glimmer_linear_parity src/kernels/glimmer_linear_parity.cpp)
  target_link_libraries(glimmer_linear_parity PRIVATE maya_kernels_cpu maya_warnings)
  add_test(NAME glimmer_linear_parity COMMAND glimmer_linear_parity)

  add_executable(pool_test src/kernels/cpu/pool_test.cpp)
  target_link_libraries(pool_test PRIVATE maya_kernels_cpu)
  add_test(NAME pool_test COMMAND pool_test --selftest WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # issue #29: tiny batches with sleeping workers, as on a big-VRAM card; a hang fails it
  add_executable(pool_stress src/kernels/cpu/pool_stress.cpp)
  target_link_libraries(pool_stress PRIVATE maya_kernels_cpu)
  add_test(NAME pool_stress COMMAND pool_stress 20)
  # the shared attention-decode kernels' CPU backend (GL0.3a) against a naive reference written from the
  # layout and order documents: synthetic, no fixtures, no GPU - and CPU-only in every build (it links
  # maya_kernels_cpu alone, so a GPU build runs it unchanged; the device kernels' parity is the family's
  # golden test on the card, the manager's)
  add_executable(glimmer_attn_parity src/kernels/glimmer_attn_parity.cpp)
  target_link_libraries(glimmer_attn_parity PRIVATE maya_kernels_cpu maya_warnings)
  add_test(NAME glimmer_attn_parity COMMAND glimmer_attn_parity)
  set_tests_properties(glimmer_attn_parity PROPERTIES TIMEOUT 120)
  # the shared attention-PREFILL kernels' CPU backend (GL0.3b) against a naive reference written from
  # ref.py's mask and order documents: the causal + sliding-window mask at the plan's chunk numbers and
  # prompt lengths across the window edge, on all three shared formats - synthetic, no fixtures, no GPU,
  # and CPU-only in every build (it links maya_kernels_cpu alone, so a GPU build runs it unchanged; the
  # device kernels' parity is the family's golden test on the card, the manager's)
  add_executable(glimmer_prefill_parity src/kernels/glimmer_prefill_parity.cpp)
  target_link_libraries(glimmer_prefill_parity PRIVATE maya_kernels_cpu maya_warnings)
  add_test(NAME glimmer_prefill_parity COMMAND glimmer_prefill_parity)
  set_tests_properties(glimmer_prefill_parity PROPERTIES TIMEOUT 600)
  # the EXL3 CPU lane's tiers on random experts: a band's compute speed, and an expert's time on T threads from DRAM
  # in the engine's jobs (what the start-up timing compares with a copy over PCIe) - a benchmark, not a test
  if(MAYA_CPU_X86)
    add_executable(exl3_cpu_bench src/kernels/cpu/exl3_cpu_bench.cpp)
    target_link_libraries(exl3_cpu_bench PRIVATE maya_kernels_cpu)
  endif()

  if(WIN32)
    add_executable(ds4_copy_cache_windows_test tests/ds4_copy_cache_windows_test.cpp)
    target_include_directories(ds4_copy_cache_windows_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME ds4_copy_cache_windows_test COMMAND ds4_copy_cache_windows_test)
  endif()

  if(UNIX AND NOT APPLE)
    add_executable(direct_file_async_test tests/platform/direct_file_async.cpp src/platform/direct_file.cpp)
    target_include_directories(direct_file_async_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(direct_file_async_test PRIVATE Threads::Threads)
    add_test(NAME direct_file_async_test COMMAND direct_file_async_test)
  endif()
  # maya-ds4's RAM expert store (--ssd-cache, src/ds4/ds4_store.hpp) over files of fake experts written in the build
  # directory (~2 MB, removed): reads, where they land, eviction, the read queue, giving RAM back, preload, the miss
  # split's order, put, slots of each layer's own size - host code only, no GPU
  if(NOT APPLE)   # (ds4_os.hpp reads with O_DIRECT and posix_fadvise: no Mac build of that engine)
    add_executable(ds4_store_test tests/ds4_store_test.cpp)
    target_include_directories(ds4_store_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/ds4)
    target_link_libraries(ds4_store_test PRIVATE maya_warnings Threads::Threads)
    add_test(NAME ds4_store_test COMMAND ds4_store_test ${CMAKE_CURRENT_BINARY_DIR})
    set_tests_properties(ds4_store_test PROPERTIES TIMEOUT 120)
  endif()
endif()

if(MAYA_BUILD_TESTS)
  enable_testing()
endif()
# The Pascal L1-caching flag (#212's P40 decode fix, detected above as _maya_pascal_dlcm) is a per-target option
# of the Maya engines' targets - the ones it was measured on - and of nothing else (issue #30).  engines/qfn
# joins this build with add_subdirectory below and must not carry it: on two P40s the flag alone cost QFN ~5 %,
# decode and prompt reads (p40_down_q6 80 -> 81 registers loses a block per SM), and the flag was never measured
# on its kernels.  Nor do the model families' libraries below, nor the test programs.  A global CMAKE_CUDA_FLAGS
# append - what beta.2's add_subdirectory of engines/qfn turned into a leak - reached every CUDA target of this
# build and every sub-build; docs/design/arch14/arch14-kernel-libs.md heads the per-target property for this.
# The option carries the flag string the append used to carry, so a Maya target compiles on a Pascal build with
# the same flags as before (after the gencode flags now, not before them - the same code); the genex keeps it off
# the HIP pass and off every C++ file.
if(_maya_pascal_dlcm)
  foreach(_t maya_core maya_kernels maya_engine maya_prefill maya maya-ds4 mm3_engine maya-hy4
             ik2_kernels saguaro-ik2 ik2_engine ling_engine saguaro-ling maya_mmq)
    if(TARGET ${_t})
      target_compile_options(${_t} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas -dlcm=ca>)
    endif()
  endforeach()
endif()
# NemoChonk (Mistral 5 Nano): the family's N0 libraries and their CPU tests
add_subdirectory(models/nemochonk)
# Muse Glimmer: the family's GL0.1 reference fixtures and their ctest
add_subdirectory(models/glimmer)
# DS4 (DeepSeek-V4.1-Flash + ERNIE-5.5): the ARCH 3 family's declaration + the Ledger route's CPU tests
# (PLAN-p7-ds4-port-1 unit 1; the runtime Model + the registration compile into maya-ds4 below)
add_subdirectory(models/ds4)

# GLM-5.3-Flash (glm5-next's engine; PLAN-p7-glm-port-1 unit 1): the family's ARCH 3 declaration's two CPU
# tests (the declaration's arithmetic, the Ledger route). The Model is over maya_engine
# (src/core/glm_*.cu) where that is built.
add_subdirectory(models/glm)
# QFN (engines/qfn's two shapes - Qwen3.8-Flash-Next / Qwen4-35B-A3B; PLAN-p4-qfn-model-1 part 1 / MU-6):
# the family's ARCH 3 declaration (qfn_spec.hpp - the eight state parts in the runtime's form), the Model
# seat over today's engine (qfn_model.cpp - refuses by name until MU-6's routing unit extracts the
# engine's host API) and their ctest. The library is CPU code; it links into saguaro-model below.
add_subdirectory(models/qfn)
# The families of SAGUARO_HOST_FAMILIES: their declaration, plan and CPU tests in every build
add_subdirectory(models/ik2)   # Inkling 2 over src/ik2's engine
add_subdirectory(models/ling)   # Ling-3.2-air over src/ling's engine
if(NOT APPLE)
  add_subdirectory(models/mm3)   # MiniMax-M3.1-Flash over src/mm3's engine
endif()
foreach(_f IN LISTS SAGUARO_HOST_FAMILIES)
  foreach(_t ${_f}_model hy4_host_check ik2_card_test)   # (the family over its engine, and the card checks that read its headers)
    if(TARGET ${_t} AND _t MATCHES "^${_f}_")
      saguaro_host_own_names(${_f} ${_t})
    endif()
  endforeach()
endforeach()
if(NOT APPLE)
  add_subdirectory(models/hy4)   # Hy4-Flash over src/hy4's engine
endif()

# kernel-names-143 step 3: no strong symbol defined twice among the kernel
# libraries one program links (saguaro-model links maya_kernels_cpu and
# nemochonk_kernels on CPU, maya_kernels and nemochonk_kernels on CUDA/HIP,
# and both backends' libraries on a GPU build).  The script reads the built
# archives' symbol tables; it runs only where nm's ELF output is understood.
if(MAYA_BUILD_TESTS AND UNIX AND NOT APPLE)
  find_program(MAYA_KERNEL_DUP_PYTHON3 python3)
  if(MAYA_KERNEL_DUP_PYTHON3)
    if(TARGET maya_kernels)
      add_test(NAME kernel_symbol_duplicates
               COMMAND ${MAYA_KERNEL_DUP_PYTHON3}
                       ${CMAKE_CURRENT_SOURCE_DIR}/tools/kernel_symbol_dup.py
                       $<TARGET_FILE:maya_kernels> $<TARGET_FILE:maya_kernels_cpu>
                       $<TARGET_FILE:nemochonk_kernels>)
    else()
      add_test(NAME kernel_symbol_duplicates
               COMMAND ${MAYA_KERNEL_DUP_PYTHON3}
                       ${CMAKE_CURRENT_SOURCE_DIR}/tools/kernel_symbol_dup.py
                       $<TARGET_FILE:maya_kernels_cpu> $<TARGET_FILE:nemochonk_kernels>)
    endif()
  endif()
endif()

# The model host (PLAN-migration P4 item 3 / MU-6; ref/ARCH-saguaro.md 1-3): `saguaro-model` serves any family
# registered on include/saguaro/model/model.hpp over wire 3. saguaro_wire: the generated codec + the handshake
# (runtime/wire, from wire/schema.toml); saguaro_host: the conversation store (runtime/conv), the step loop
# (runtime/sched), the wire session (runtime/serve), the host seat of the part memory; the device seat
# (part_memory_device.cpp + mem's backend_cuda.cpp, MEM-1) is compiled into the GPU program.
find_package(Threads REQUIRED)
add_library(saguaro_wire STATIC runtime/wire/wire_gen.cpp runtime/wire/handshake.cpp)
target_include_directories(saguaro_wire PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/runtime/wire)
target_link_libraries(saguaro_wire PRIVATE maya_warnings)
add_library(saguaro_host STATIC runtime/conv/src/store.cpp runtime/conv/src/session_io.cpp runtime/conv/src/session_log.cpp
                                runtime/sched/src/host_loop.cpp
                                runtime/sched/src/watchdog.cpp
                                runtime/sched/src/draft_width.cpp
                                runtime/serve/src/engine_server.cpp runtime/mem/src/part_memory_host.cpp
                                app/model_host/host_main.cpp)
target_include_directories(saguaro_host PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/runtime/conv/include
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime/sched/include ${CMAKE_CURRENT_SOURCE_DIR}/runtime/serve/include
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime/mem/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
# host_main.cpp's --settings-file reader (PLAN-model-host-plan-141): the tree's own JSON reader
# (src/strata_fmt/sf_json.h), included as "strata_fmt/sf_json.h" - the include path the engines/qfn tree
# takes for the same reader (engines/qfn/CMakeLists.txt's settings_file_test).  PRIVATE: the header is
# host_main.cpp's alone, no saguaro_host header carries it.
target_include_directories(saguaro_host PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(saguaro_host PUBLIC saguaro_wire maya_sample maya_mem_planner maya_exec_choose maya_artifact
                                          Threads::Threads PRIVATE maya_warnings)
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  # the picks on the head's card (saguaro/sample/picker.hpp) over QFN's sampler kernels
  add_library(saguaro_sample_gpu STATIC runtime/sample/src/device_picker.cpp engines/qfn/src/kernels/cuda/sampler.cu)
  target_include_directories(saguaro_sample_gpu PUBLIC engines/qfn/include ${CMAKE_CURRENT_SOURCE_DIR}/runtime/mem/include
    PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(saguaro_sample_gpu PUBLIC maya_sample ${_maya_gpu_runtime_target})
  if(MAYA_ENABLE_HIP)
    set_source_files_properties(engines/qfn/src/kernels/cuda/sampler.cu PROPERTIES LANGUAGE HIP)
    target_link_libraries(saguaro_sample_gpu PRIVATE maya_hip_runtime)
  endif()
endif()
add_executable(saguaro-model app/model_host/main.cpp)
target_link_libraries(saguaro-model PRIVATE saguaro_host nemochonk_model glimmer_model qfn_model maya_warnings)
foreach(_f IN LISTS SAGUARO_HOST_FAMILIES)
  string(TOUPPER ${_f} _F)
  if(SAGUARO_HOST_${_F})
    target_link_libraries(saguaro-model PRIVATE ${_f}_model)
    target_compile_definitions(saguaro-model PRIVATE SAGUARO_HOST_${_F}=1)
  endif()
endforeach()
# DeepSeek-V4.1's engine (docs/design/DS4-ON-HOST.md) is maya-ds4's own objects but its main
if(SAGUARO_HOST_DS4 AND TARGET maya-ds4)
  target_sources(saguaro-model PRIVATE
                 $<FILTER:$<TARGET_OBJECTS:maya-ds4>,EXCLUDE,ds4_main|backend_cuda|device_arena_backend>)
  target_link_libraries(saguaro-model PRIVATE maya_kernels maya_kernels_cpu maya_spec ${_maya_gpu_blas_target})
endif()
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  # (PLAN-rt-device-arena item 3: the DeviceArena's backends - the CUDA VMM ops and the HIP dynamic pool -
  # compile in every GPU build, so the HIP syntax check and the CUDA build see them; nothing calls them
  # yet, the library only, as the plan says.)
  target_sources(saguaro-model PRIVATE runtime/mem/src/part_memory_device.cpp runtime/mem/src/backend_cuda.cpp
                   runtime/mem/src/device_arena_backend.cpp)
  target_compile_definitions(saguaro-model PRIVATE SAGUARO_HOST_DEVICE=1)
  target_include_directories(saguaro-model PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(saguaro-model PRIVATE saguaro_sample_gpu ${_maya_gpu_runtime_target})
  if(MAYA_ENABLE_HIP)
    target_link_libraries(saguaro-model PRIVATE maya_hip_runtime)
    target_compile_definitions(saguaro-model PRIVATE SAGUARO_HOST_HIP=1)
  endif()
elseif(MAYA_KERNELS_METAL)
  target_sources(saguaro-model PRIVATE runtime/mem/src/part_memory_device.cpp)
  target_compile_definitions(saguaro-model PRIVATE SAGUARO_HOST_DEVICE=1)
  target_link_libraries(saguaro-model PRIVATE maya_metal_runtime)
endif()
if(MAYA_BUILD_TESTS AND (MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP))
  # the card's picks against the host reference; 77: no card (skipped)
  add_executable(device_picker_test runtime/sample/tests/device_picker_test.cpp runtime/mem/src/part_memory_device.cpp
                                    runtime/mem/src/backend_cuda.cpp)
  target_include_directories(device_picker_test PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(device_picker_test PRIVATE saguaro_sample_gpu Threads::Threads maya_warnings)
  if(MAYA_ENABLE_HIP)
    target_link_libraries(device_picker_test PRIVATE maya_hip_runtime)
  endif()
  add_test(NAME device_picker_test COMMAND device_picker_test)
  set_tests_properties(device_picker_test PROPERTIES LABELS device SKIP_RETURN_CODE 77 TIMEOUT 300)
  # Glimmer on a real pack (skipped without --pack): the wide prompt read against the walk and the shared drafter pass
  # against single ones; a read beside steps against the same in turn
  foreach(_t glm_read_device_test glm_read_beside_test)
    add_executable(${_t} models/glimmer/tests/${_t}.cpp runtime/mem/src/part_memory_device.cpp
                         runtime/mem/src/backend_cuda.cpp)
    target_include_directories(${_t} PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(${_t} PRIVATE saguaro_host glimmer_model ${_maya_gpu_runtime_target} maya_warnings)
    if(MAYA_ENABLE_HIP)
      target_link_libraries(${_t} PRIVATE maya_hip_runtime)
    endif()
    add_test(NAME ${_t} COMMAND ${_t})
    set_tests_properties(${_t} PROPERTIES LABELS glimmer-device SKIP_RETURN_CODE 77 TIMEOUT 300)
  endforeach()
elseif(MAYA_BUILD_TESTS AND MAYA_KERNELS_METAL)
  add_executable(glm_read_beside_test models/glimmer/tests/glm_read_beside_test.cpp runtime/mem/src/part_memory_device.cpp)
  target_link_libraries(glm_read_beside_test PRIVATE saguaro_host glimmer_model maya_metal_runtime maya_warnings)
  add_test(NAME glm_read_beside_test COMMAND glm_read_beside_test)   # (skipped without a Q4_K --pack)
  set_tests_properties(glm_read_beside_test PROPERTIES LABELS glimmer-device SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
if(MAYA_BUILD_TESTS)
  # the toy family (app/model_host/tests): the loop's CPU tests, on the host seat and on the device seat over
  # gpu::fake, and `saguaro-model-toy` for the server's end-to-end test (serve/test_model_host.py)
  add_library(saguaro_toy_family STATIC app/model_host/tests/toy_family.cpp)
  target_include_directories(saguaro_toy_family PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                             ${CMAKE_CURRENT_SOURCE_DIR}/runtime/sched/include)
  target_link_libraries(saguaro_toy_family PUBLIC maya_sample maya_mem_planner maya_exec_choose PRIVATE maya_warnings)
  add_executable(saguaro-model-toy app/model_host/tests/toy_main.cpp)
  target_link_libraries(saguaro-model-toy PRIVATE saguaro_host saguaro_toy_family maya_warnings)
  add_executable(host_loop_test app/model_host/tests/host_loop_test.cpp runtime/mem/src/part_memory_device.cpp
                                runtime/mem/src/backend_cuda.cpp)
  target_include_directories(host_loop_test PRIVATE src/gpu/fake/compat src/gpu/fake)
  target_link_libraries(host_loop_test PRIVATE saguaro_host saguaro_toy_family maya_gpu_fake maya_warnings)
  add_test(NAME host_loop_test COMMAND host_loop_test)
  set_tests_properties(host_loop_test PROPERTIES TIMEOUT 120 LABELS host)
  # hunt-loop-143: the seeded random stress - 1-16 chats, follow-up turns, cancels at any moment, card memory
  # refused for reads and steps (a window, a while, for ever), failed calls, parked chats, pictures waiting;
  # every run must end each request exactly once, answer whole, idle in time, and leave the Store at rest.
  add_executable(host_stress_test app/model_host/tests/host_stress_test.cpp runtime/mem/src/part_memory_device.cpp
                                runtime/mem/src/backend_cuda.cpp)
  target_include_directories(host_stress_test PRIVATE src/gpu/fake/compat src/gpu/fake)
  target_link_libraries(host_stress_test PRIVATE saguaro_host saguaro_toy_family maya_gpu_fake maya_warnings)
  add_test(NAME host_stress_test COMMAND host_stress_test)
  set_tests_properties(host_stress_test PROPERTIES TIMEOUT 120 LABELS host)
  # rt-scheduler step 4: the replay - host_loop.cpp's decisions recorded on the toy family for the
  # plan's four mixes (1 chat; 2 chats + a long read; 4 chats + a stop; a grow refused), and the
  # Scheduler's first-token times and tokens/s in the simulation shown not worse
  # (app/model_host/tests/scheduler_replay_test.cpp; CPU only, host seat)
  add_executable(scheduler_replay_test app/model_host/tests/scheduler_replay_test.cpp)
  target_link_libraries(scheduler_replay_test PRIVATE saguaro_host saguaro_toy_family maya_warnings)
  add_test(NAME scheduler_replay_test COMMAND scheduler_replay_test)
  set_tests_properties(scheduler_replay_test PROPERTIES TIMEOUT 120 LABELS host)
  # host-pictures-141 step 1: the picture step over the toy family's synthetic tower - the request's IMG1
  # blob encoded by the tower, the rows at the image tokens' places in every read path (first read, beside
  # other chats, resumed and saved, two at once), a text answer running beside an encode, the refusals.
  add_executable(host_pictures_test app/model_host/tests/host_pictures_test.cpp runtime/mem/src/part_memory_device.cpp
                                runtime/mem/src/backend_cuda.cpp)
  target_include_directories(host_pictures_test PRIVATE src/gpu/fake/compat src/gpu/fake)
  # (gl-pictures-141 review F1) the picture step's regression case runs the real seat adapter
  # (GlimmerTower over the fake program - the toy's own set_gpu is a lock-free store)
  target_compile_definitions(host_pictures_test PRIVATE FAKE_VISION_READER="$<TARGET_FILE:fake_vision_reader>")
  target_link_libraries(host_pictures_test PRIVATE saguaro_host saguaro_toy_family glimmer_vision maya_gpu_fake
                                               maya_warnings)
  add_test(NAME host_pictures_test COMMAND host_pictures_test)
  set_tests_properties(host_pictures_test PROPERTIES TIMEOUT 300 LABELS host)
  # a CPU-only build with --devices: the refusal, and the toy pack that still runs (host seat only)
  add_executable(host_devices_test app/model_host/tests/host_devices_test.cpp)
  target_link_libraries(host_devices_test PRIVATE saguaro_host saguaro_toy_family maya_warnings)
  add_test(NAME host_devices_test COMMAND host_devices_test)
  set_tests_properties(host_devices_test PROPERTIES TIMEOUT 120 LABELS host)
  # every family's experts' RAM through the one booking (Placement::expert_ram_bytes)
  add_executable(expert_ram_test app/model_host/tests/expert_ram_test.cpp)
  target_link_libraries(expert_ram_test PRIVATE saguaro_host maya_warnings)
  add_test(NAME expert_ram_test COMMAND expert_ram_test)
  set_tests_properties(expert_ram_test PROPERTIES LABELS host)
  # the device set: the families' placement reports, the per-card plan, a refusal, the parts on their cards (gpu::fake)
  add_executable(host_place_test app/model_host/tests/host_place_test.cpp runtime/mem/src/part_memory_device.cpp
                                 runtime/mem/src/backend_cuda.cpp)
  target_include_directories(host_place_test PRIVATE src/gpu/fake/compat src/gpu/fake)
  target_link_libraries(host_place_test PRIVATE saguaro_host saguaro_toy_family nemochonk_model nemochonk_ref
                                               glimmer_model glimmer_ref maya_gpu_fake maya_warnings)
  add_test(NAME host_place_test COMMAND host_place_test)
  set_tests_properties(host_place_test PROPERTIES TIMEOUT 120 LABELS host
                       FIXTURES_REQUIRED "nemochonk_fixtures;glimmer_fixtures")
  if(NOT (MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP))
    # PLAN-gl-dflash2-e2e: Glimmer's DFlash-2 draft/verify loop end to end through the sm::DraftKind
    # machinery - the HostLoop over the family's tiny model + drafter on the host seat: greedy drafted ==
    # undrafted on the fixed set, the loop drafts, the acceptance per position is booked, two rows in one
    # step, the ring across a continuation.  The model's kernels are the CPU backend's here (a GPU build's
    # are the card's - the served run is the manager's), so the test is a CPU-build one.
    add_executable(glm_draft_loop_test models/glimmer/tests/glm_draft_loop_test.cpp)
    target_link_libraries(glm_draft_loop_test PRIVATE saguaro_host glimmer_model glimmer_ref maya_warnings)
    if(MAYA_KERNELS_METAL)   # (the state where the GPU reaches it, as saguaro-model has it)
      target_sources(glm_draft_loop_test PRIVATE runtime/mem/src/part_memory_device.cpp)
      target_compile_definitions(glm_draft_loop_test PRIVATE DRAFT_LOOP_DEVICE=1)
      target_link_libraries(glm_draft_loop_test PRIVATE maya_metal_runtime)
    endif()
    add_test(NAME glm_draft_loop_test COMMAND glm_draft_loop_test)
    set_tests_properties(glm_draft_loop_test PROPERTIES TIMEOUT 600 LABELS glimmer
                         FIXTURES_REQUIRED glimmer_fixtures)

    # `saguaro-model-fake`: the host over NemoChonk on gpu::fake's cards (the family compiled against the fake, as
    # nemochonk_model_place_fake_test is) - the multi-card end-to-end test's engine (serve/test_model_host.py)
    add_executable(saguaro-model-fake app/model_host/tests/fake_main.cpp runtime/mem/src/part_memory_device.cpp
                   runtime/mem/src/backend_cuda.cpp models/nemochonk/model/nc_dev.cpp models/nemochonk/model/nc_state.cpp
                   models/nemochonk/model/nc_model.cpp models/nemochonk/model/nc_experts.cpp
                   models/nemochonk/model/nc_graph.cpp models/nemochonk/model/nc_vision.cpp
                   models/nemochonk/model/nc_ops_cpu.cpp models/nemochonk/model/register.cpp)
    target_compile_definitions(saguaro-model-fake PRIVATE NEMOCHONK_MODEL_GPU=1 NEMOCHONK_MODEL_FAKE=1)
    target_include_directories(saguaro-model-fake PRIVATE src/gpu/fake/compat src/gpu/fake ${CMAKE_CURRENT_SOURCE_DIR}/models
                               ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml)
    target_link_libraries(saguaro-model-fake PRIVATE saguaro_host maya_gpu_fake glimmer_model nemochonk_mtp nemochonk_kernels nemochonk_moe
                          nemochonk_vision maya_artifact maya_sample maya_mem_planner maya_exec_comm maya_warnings)
    foreach(_f IN LISTS SAGUARO_HOST_FAMILIES)   # (every ported family's plan on the fake cards, whatever the switches say)
      string(TOUPPER ${_f} _F)
      target_link_libraries(saguaro-model-fake PRIVATE ${_f}_model)
      target_compile_definitions(saguaro-model-fake PRIVATE SAGUARO_HOST_${_F}=1)
    endforeach()
    # DeepSeek-V4.1's plan on a fake 24 GiB card, from a made-up pack ds4_pack_test writes
    add_test(NAME ds4_pack_write COMMAND ds4_pack_test --write ${PROJECT_BINARY_DIR}/ds4-fixtures/Made-Up/maya-ds4)
    set_tests_properties(ds4_pack_write PROPERTIES FIXTURES_SETUP ds4_fixtures LABELS host)
    add_test(NAME ds4_host_plan COMMAND saguaro-model-fake --plan --family ds4 --pack
             ${PROJECT_BINARY_DIR}/ds4-fixtures/Made-Up/maya-ds4 --devices 0 --max-context 1048576 --parallel 2)
    set_tests_properties(ds4_host_plan PROPERTIES FIXTURES_REQUIRED ds4_fixtures LABELS host
                         ENVIRONMENT "MODEL_HOST_TEST_FAKE_CARDS=1;MODEL_HOST_TEST_FAKE_MIB=24576"
                         PASS_REGULAR_EXPRESSION "card 0: must")
  endif()
  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(NAME host_e2e_py COMMAND ${Python3_EXECUTABLE} -m unittest serve.test_model_host
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(host_e2e_py PROPERTIES TIMEOUT 300 LABELS host
                         ENVIRONMENT "MODEL_HOST_TEST_TOY=$<TARGET_FILE:saguaro-model-toy>")
    if(NOT (MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP))
      # NemoChonk TINY on two (and four) gpu::fake cards through the host + its driver: greedy equals one card's
      # + Glimmer TINY over two and four (host-seat) cards: the layer split and exec's TP2 x 2 equal one card
      # (two tests: the first is skipped, and says why, when saguaro-model-fake is not built)
      add_test(NAME host_fake_cards_py COMMAND ${Python3_EXECUTABLE} -m unittest -v serve.test_model_host.HostFakeCardsTest
               WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
      set_tests_properties(host_fake_cards_py PROPERTIES SKIP_REGULAR_EXPRESSION "saguaro-model-fake is not built")
      add_test(NAME host_glimmer_cards_py COMMAND ${Python3_EXECUTABLE} -m unittest serve.test_model_host.HostGlimmerCardsTest
               serve.test_model_host.HostGlimmerConfigTest WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
      set_tests_properties(host_fake_cards_py host_glimmer_cards_py PROPERTIES TIMEOUT 1200 LABELS host
                           FIXTURES_REQUIRED "nemochonk_fixtures;glimmer_fixtures"
                           ENVIRONMENT "MODEL_HOST_TEST_FAKE=$<TARGET_FILE:saguaro-model-fake>;MODEL_HOST_TEST_FAKE_PACK=${PROJECT_BINARY_DIR}/nemochonk-fixtures/tiny-mx.blk.gguf;MODEL_HOST_TEST_NC_RUN=$<TARGET_FILE:nemochonk_model_run>;MODEL_HOST_TEST_GLM_BIN=$<TARGET_FILE:saguaro-model>;MODEL_HOST_TEST_GLM_PACK=${PROJECT_BINARY_DIR}/glimmer-fixtures/tiny-glimmer.gguf")
      if(MAYA_KERNELS_METAL)   # (two and four cards: the CPU build's gpu::fake; Metal has one)
        set_tests_properties(host_place_test host_fake_cards_py host_glimmer_cards_py PROPERTIES DISABLED TRUE)
      endif()
    endif()
  endif()
endif()

if(MAYA_BUILD_TESTS)
  # Model-level checks may be absent from source distributions.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
    add_subdirectory(tests)
  endif()
endif()

# ---- saguaro-qfn: Qwen3.8-Flash-Next's engine (engines/qfn, Strata's tree with its own CMake project - its targets
# share names with this project's, so the tree yields the ones this project defines first: one target name per CMake
# instance) with the live QFN build's options (tools/qfn/build.sh; the same compiler, flags, ggml checkout and
# kq-library types, so the same compiled code). Since PLAN-migration P1.3 it joins this build with
# add_subdirectory, where it used to be an ExternalProject with a cache of its own. Output in <build>/qfn:
# saguaro-qfn (the strata target's OUTPUT_NAME - no renaming), libsaguaro_kq.so + libsaguaro_kq_tab.so (one set, loaded
# from the binary's folder).
option(SAGUARO_QFN "Build the QFN engine (engines/qfn) as saguaro-qfn" OFF)
# QFN inside saguaro-model (models/qfn/qfn_host.hpp).  Off: every saguaro-model build would compile the QFN engine.
option(SAGUARO_QFN_HOST "Link the QFN engine into saguaro-model (needs SAGUARO_QFN; served with SAGUARO_QFN_HOST=1 set)" OFF)
set(SAGUARO_QFN_GGML_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp" CACHE PATH "the llama.cpp checkout engines/qfn takes ggml from")
set(SAGUARO_QFN_ISA_FLOOR "" CACHE STRING "CPU floor for an all-pre-Turing engines/qfn build: empty (this host), avx or none (issue #1: the setup names it on an AVX1-only PC)")
if(SAGUARO_QFN)
  # the sub-build's ninja: this build's own when it is made with ninja too, else (a build made with make: one from before
  # 1.2.1, its generator kept in its build folder) ninja beside this cmake - the setup's, none on PATH - or the PATH's.
  # Never this build's make program as it is: make handed to a Ninja sub-build ("Ninja 1.3 or newer") failed an update.
  if(CMAKE_GENERATOR MATCHES "Ninja")
    set(_qfn_ninja "${CMAKE_MAKE_PROGRAM}")
  else()
    get_filename_component(_cmake_dir "${CMAKE_COMMAND}" DIRECTORY)
    find_program(SAGUARO_QFN_NINJA NAMES ninja ninja-build HINTS "${_cmake_dir}")
    mark_as_advanced(SAGUARO_QFN_NINJA)
    set(_qfn_ninja "${SAGUARO_QFN_NINJA}")
  endif()
  if(_qfn_ninja)
    set(_qfn_make "-DCMAKE_MAKE_PROGRAM=${_qfn_ninja}")
  else()
    set(_qfn_make)
  endif()
endif()
if(SAGUARO_QFN AND MAYA_ENABLE_CUDA)
  # (Pascal / Volta are a supported tier of engines/qfn since 1.2.5: its build takes the sm_6x / sm_70 archs when its
  #  arch list names them (CUDA 12.x) - for those archs, with this build's generator and compilers;
  #  any other arch list builds the engine for the 75+ archs of that list itself, its generator, ISA floor, tests and
  #  compilers kept as the live T4 build's)
  set(_qfn_gen Ninja)
  set(_qfn_archs 75)
  set(_qfn_old)
  set(_qfn_new OFF)
  set(_qfn_new_archs)
  # ("all" / "all-major" expand to the compiler's own list before the filter below sees them, as the saguaro-ik2
  #  and saguaro-ling arch filters do: the word would otherwise reach engines/qfn verbatim - a build for every
  #  arch the toolkit knows - where the sibling sub-builds are handed the concrete list.  With no list to expand
  #  to, the word goes through as those filters hand it on.)
  set(_qfn_in "${_maya_archs}")
  if(_qfn_in STREQUAL "all" AND CMAKE_CUDA_ARCHITECTURES_ALL)
    set(_qfn_in "${CMAKE_CUDA_ARCHITECTURES_ALL}")
  elseif(_qfn_in STREQUAL "all-major" AND CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR)
    set(_qfn_in "${CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR}")
  endif()
  foreach(_a IN LISTS _qfn_in)
    string(REGEX REPLACE "-.*$" "" _base "${_a}")
    if(_base MATCHES "^[0-9]+$" AND _base LESS 75)
      list(APPEND _qfn_old "${_base}")
    else()
      set(_qfn_new ON)
      list(APPEND _qfn_new_archs "${_a}")
    endif()
  endforeach()
  set(_qfn_isa -DSAGUARO_ISA_FLOOR=avx)   # (the T4 box's Ivy Bridge)
  set(_qfn_tests -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_BUILD_CONVERSATION_TESTS=ON)
  if(WIN32)
    # (Windows: engines/qfn's default AVX2 floor with its run-time AVX-512 checks, as the other Windows engines; its
    #  test programs are Linux-only (fork, /proc, sched_setaffinity) and the setup never runs them)
    set(_qfn_isa)
    set(_qfn_tests -DSAGUARO_BUILD_TESTS=OFF -DSAGUARO_BUILD_CONVERSATION_TESTS=OFF)
  endif()
  set(_qfn_extra)
  # (U4: the host compiler the outer build was given (--host-compiler, or the setup's pick) goes to the sub-build
  #  on every arch list, as tools/qfn/build.sh always passed it: before, the T4 path left engines/qfn's nvcc on
  #  the default g++ while the outer build pinned g++-N - 'unsupported GNU version' mid-compile)
  if(CMAKE_CUDA_HOST_COMPILER)
    list(APPEND _qfn_extra -DCMAKE_CUDA_HOST_COMPILER=${CMAKE_CUDA_HOST_COMPILER})
  endif()
  # (the C and C++ compilers go to the sub-build the same way: ExternalProject does not pass them down by itself -
  #  unnamed here, engines/qfn configures itself fresh in the build environment and self-detects.  Windows: the
  #  setup's clang-cl pick (the 12-08 hand build's split - the engine's C++ by clang-cl, nvcc's host by cl) must
  #  reach the sub-build on every arch list, a Turing-or-newer card included; elsewhere only on the all-pre-Turing
  #  list, as before)
  if(WIN32 OR (_qfn_old AND NOT _qfn_new))
    list(APPEND _qfn_extra -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
                           -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER})
  endif()
  set(_qfn_build ${CMAKE_COMMAND} --build <BINARY_DIR> --target strata saguaro_kq saguaro_kq_tab)
  if(_qfn_old AND NOT _qfn_new)
    list(JOIN _qfn_old "$<SEMICOLON>" _qfn_archs)
    set(_qfn_gen "${CMAKE_GENERATOR}")
    set(_qfn_isa)   # (this CPU's ISA: engines/qfn's default floor)
    # (issue #1 item 1: on an AVX1-only CPU - the P40 box's Ivy Bridge - the build host's own flags would build
    #  fine on the box itself, but a floor named by the setup pins it: ggml and the engine stay correct even when
    #  the build happens on a newer PC, and the line matches the hand-made P40 recipe's -DSAGUARO_ISA_FLOOR=avx)
    if(SAGUARO_QFN_ISA_FLOOR)
      set(_qfn_isa -DSAGUARO_ISA_FLOOR=${SAGUARO_QFN_ISA_FLOOR})
    endif()
    message(STATUS "Saguaro: saguaro-qfn for sm_${_qfn_old} (engines/qfn's Pascal / Volta tier)")
  elseif(_qfn_new)
    # (This build's own 75+ arch list, not the hardcoded sm_75: engines/qfn used to be built for sm_75 alone on any
    #  list with a 75-or-newer card, and an sm_86 card then ran the compute_75 PTX its driver JIT-compiles - whose
    #  copy of the kernels gated on __CUDA_ARCH__ >= 800 is a trap (qsa_block_scores_tc's "unspecified launch
    #  failure" before the first token, the RTX 3070 / sm_86 Windows report).  A mixed list keeps its pre-Turing
    #  cards out of the engine, as before - saguaro.py warns about that list when it picks it.)
    list(JOIN _qfn_new_archs "$<SEMICOLON>" _qfn_archs)
    message(STATUS "Saguaro: saguaro-qfn for sm_${_qfn_new_archs} (this build's arch list)")
  endif()
  if(_qfn_gen MATCHES "Makefiles")   # (the outer make's jobserver: `cmake --build` would start a serial make)
    set(_qfn_build $(MAKE) strata saguaro_kq saguaro_kq_tab)
  endif()
  # (One CMake (PLAN-migration P1.3): engines/qfn joins this build with add_subdirectory, where the
  #  ExternalProject's CMAKE_ARGS used to go - the same arguments, one by one.  The SAGUARO_* options are
  #  directory-scope variables engines/qfn reads before anything looks at a cache; the two CMAKE_ arguments
  #  (CMAKE_BUILD_TYPE=Release on every list, CMAKE_CUDA_ARCHITECTURES the filtered list) go as
  #  SAGUARO_QFN_* markers and are set inside engines/qfn's own scope - a normal variable set here would
  #  reach this build's own targets at generate time too.  The compilers need no forwarding - one CMake
  #  instance shares one cache, so CMAKE_CUDA_COMPILER, CMAKE_CUDA_HOST_COMPILER and, on the lists that
  #  named them, CMAKE_C_COMPILER / CMAKE_CXX_COMPILER are already engines/qfn's; _qfn_extra is applied on
  #  top, the same values again.  SAGUARO_BUILD_STAMP is this build's cache entry already.  EXCLUDE_FROM_ALL
  #  as the ExternalProject's: engines/qfn's own targets stay out of this build's default target - the
  #  saguaro-qfn target below names the three the old BUILD_COMMAND built.)
  set(SAGUARO_QFN_IN_PARENT ON)
  set(SAGUARO_QFN_BUILD_TYPE Release)
  string(REPLACE "$<SEMICOLON>" ";" _qfn_archs_value "${_qfn_archs}")   # (the joined list as the sub-build's cache had it)
  set(SAGUARO_QFN_CUDA_ARCHS "${_qfn_archs_value}")
  set(SAGUARO_ENABLE_CUDA ON)
  set(SAGUARO_GGML_DIR "${SAGUARO_QFN_GGML_DIR}")
  set(SAGUARO_MMQ_TAB ON)
  set(SAGUARO_MMQ_TAB_TYPES "")
  set(SAGUARO_MMQ_TAB_KQ_TYPES "q4_k;q5_k;q5_1;q6_k;q8_0")
  set(SAGUARO_ISA_FLOOR "")
  foreach(_x IN ITEMS ${_qfn_tests} ${_qfn_isa} ${_qfn_extra})
    string(REGEX REPLACE "^-D([^=]+)=(.*)$" "\\1" _qfn_name "${_x}")
    string(REGEX REPLACE "^-D[^=]+=(.*)$" "\\1" _qfn_value "${_x}")
    set(${_qfn_name} "${_qfn_value}")
  endforeach()
  add_subdirectory(engines/qfn ${CMAKE_CURRENT_BINARY_DIR}/qfn EXCLUDE_FROM_ALL)
  add_custom_target(saguaro-qfn DEPENDS strata saguaro_kq saguaro_kq_tab)
elseif(SAGUARO_QFN AND MAYA_ENABLE_HIP)
  # AMD: the same tree through engines/qfn's own HIP backend (Strata's wave32 RDNA path), for this build's HIP
  # architectures, compiler and ROCm, with the same ggml checkout. No kq libraries on HIP: the K-quant MMQ stays in the
  # engine. It used to be part of the default build on HIP (the ExternalProject had no EXCLUDE_FROM_ALL), so a HIP
  # compile break showed up in every HIP build; since P1.3 the saguaro-qfn target names it, as in the CUDA branch
  # below - the builds that name the target keep that property.
  # (One CMake (PLAN-migration P1.3), as the CUDA branch above: the ExternalProject's CMAKE_ARGS become
  #  variables.  CMAKE_HIP_COMPILER, CMAKE_HIP_ARCHITECTURES and CMAKE_PREFIX_PATH named this build's own
  #  values - cache entries engines/qfn reads directly now - and the Windows extras (the compilers, the ROCm
  #  root, the device-library flags) are cache entries too, so nothing is forwarded: one CMake instance
  #  shares one cache.  EXCLUDE_FROM_ALL as the CUDA branch's: the old BUILD_COMMAND built strata alone.)
  set(SAGUARO_QFN_IN_PARENT ON)
  set(SAGUARO_QFN_BUILD_TYPE Release)
  set(SAGUARO_ENABLE_HIP ON)
  set(SAGUARO_PREFILL_MMQ ON)
  set(SAGUARO_BUILD_TESTS ${MAYA_BUILD_TESTS})
  set(SAGUARO_BUILD_CONVERSATION_TESTS OFF)
  set(SAGUARO_GGML_DIR "${SAGUARO_QFN_GGML_DIR}")
  set(SAGUARO_ISA_FLOOR "")
  add_subdirectory(engines/qfn ${CMAKE_CURRENT_BINARY_DIR}/qfn EXCLUDE_FROM_ALL)
  # (strata-device: the server's automatic HIP card choice runs its --list-devices BESIDE the engine; without it an
  #  integrated chip stayed visible to every start - 1.3.11 hip-hide-igpu.  engines/qfn builds its own as
  #  strata-device-qfn -> qfn/strata-device, since the top project's strata-device is another tool in build/)
  add_custom_target(saguaro-qfn DEPENDS strata strata-device-qfn)
endif()

if(TARGET saguaro_qfn_host)
  target_link_libraries(saguaro-model PRIVATE saguaro_qfn_host)
  target_compile_definitions(saguaro-model PRIVATE SAGUARO_QFN_HOST_ENGINE=1)
endif()
# Every library on saguaro-model's link line, host functions and kernel stubs too: a borrowed source that two engines
# build must have names of its own in one of them (name=name_<engine>, as saguaro_host_own_names does), or the linker
# keeps one of the two versions without a word.
if(TARGET saguaro-model AND MAYA_KERNEL_DUP_PYTHON3 AND CMAKE_GENERATOR MATCHES "Ninja")
  add_test(NAME program_symbol_duplicates
           COMMAND ${MAYA_KERNEL_DUP_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/kernel_symbol_dup.py
                   --program ${CMAKE_BINARY_DIR} saguaro-model)
endif()

# the glm-dsa (GLM-5.3) sources and tests, kept in their own file
include(cmake/glm_dsa.cmake OPTIONAL)
