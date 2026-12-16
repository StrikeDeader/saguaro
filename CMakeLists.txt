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

# the older -DSTRATA_X spelling of the build options still works (as MAYA_X, with a deprecation note)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/maya_old_names.cmake)
add_compile_definitions(MAYA_VERSION="${PROJECT_VERSION}")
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
add_compile_definitions(SAGUARO_BUILD_STAMP="${_saguaro_build_stamp}")
# issue #31: release builds keep a PDB beside the exe (not shipped in it), so a minidump from a stalled engine can
# be read back to the exact source line
if(MSVC AND CMAKE_BUILD_TYPE STREQUAL "Release")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zi>)
  add_link_options(/DEBUG /OPT:REF /OPT:ICF)
endif()

# The prebuilt release (setup.py downloads it, so users need no compiler): ggml's CPU backend for any AVX2 CPU
# instead of this machine's (Strata's own AVX-512 kernels are per-file and chosen at run time either way), and
# the MSVC runtime linked in, so no Visual C++ redistributable is needed.
option(MAYA_PORTABLE "build for other PCs: AVX2 baseline, static MSVC runtime" OFF)
if(MAYA_PORTABLE AND MSVC)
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
if(NOT MAYA_CPU_X86 AND NOT MSVC)
  # ggml-cpu's reference sums must not be re-associated by the compiler (parity with the x86 kernels' order).
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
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
# Intel GPUs: the CUDA-shaped kernel sources through include/maya/sycl_compat with oneAPI DPC++ (icx /
# icpx -fsycl, Level Zero).  Today: the compat layer's own GPU test, maya-ik2's kernels and their two unit tests.
option(MAYA_ENABLE_SYCL "Build the Intel GPU (SYCL) targets" OFF)
if(MAYA_ENABLE_SYCL)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    message(FATAL_ERROR "MAYA_ENABLE_SYCL is its own backend; enable only one of CUDA, HIP and SYCL")
  endif()
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    message(FATAL_ERROR "MAYA_ENABLE_SYCL needs the oneAPI DPC++ compiler (-DCMAKE_CXX_COMPILER=icx on Windows, icpx on Linux)")
  endif()
  add_library(maya_sycl_runtime INTERFACE)
  target_include_directories(maya_sycl_runtime INTERFACE include include/maya/sycl_compat)
  target_compile_definitions(maya_sycl_runtime INTERFACE MAYA_USE_SYCL=1)
  target_compile_options(maya_sycl_runtime INTERFACE -fsycl)
  target_link_options(maya_sycl_runtime INTERFACE -fsycl)
  # (the compiler's default is fast math: every engine result is compared with a reference, so keep IEEE rules;
  #  no contraction: with it on, the B580 fused some a*b+c and not others - a fused step is written as fmaf;
  #  F16C: the host side of the FP16 conversions, cuda_fp16.h)
  if(MSVC)
    target_compile_options(maya_sycl_runtime INTERFACE /fp:precise /clang:-ffp-contract=off /clang:-mf16c)
  else()
    target_compile_options(maya_sycl_runtime INTERFACE -fp-model=precise -ffp-contract=off -mf16c)
  endif()
  # (measured on an Arc B580: the driver's own float division is not rounded to nearest - 27% of random quotients a
  #  bit off the CPU's; this asks the driver's compiler for IEEE division and square root in every kernel)
  target_link_options(maya_sycl_runtime INTERFACE
                      "SHELL:-Xsycl-target-backend=spir64 \"-cl-fp32-correctly-rounded-divide-sqrt\"")
  # maya-ik2's kernels and their unit tests (the .cu sources as C++; a kernel a device image: only what a run uses is
  # compiled by the driver)
  # oneMKL, when it is installed (optional): its SYCL gemm is the engine's product path (MAYA_SYCL_GEMM=mkl names it).  Not found, or
  # -DMAYA_SYCL_ONEMKL=OFF: the compat layer's own product kernels alone - the build never needs oneMKL.
  option(MAYA_SYCL_ONEMKL "Intel GPUs: link oneMKL's SYCL BLAS when it is installed" ON)
  if(MAYA_SYCL_ONEMKL)
    find_path(MAYA_MKL_INCLUDE oneapi/mkl/blas.hpp HINTS ENV MKLROOT PATH_SUFFIXES include)
    set(_maya_mkl_libs "")
    foreach(_l mkl_sycl_blas mkl_intel_ilp64 mkl_tbb_thread mkl_core)
      find_library(MAYA_MKL_${_l} NAMES ${_l}_dll ${_l} HINTS ENV MKLROOT PATH_SUFFIXES lib lib/intel64)
      list(APPEND _maya_mkl_libs "${MAYA_MKL_${_l}}")
    endforeach()
    if(MAYA_MKL_INCLUDE AND NOT "${_maya_mkl_libs}" MATCHES "NOTFOUND")
      message(STATUS "Intel GPUs: oneMKL found (${MAYA_MKL_INCLUDE}) - the product path where its libraries are found at run time")
      if(NOT WIN32)
        # (Linux: a program linked against oneMKL does not start without its .so files, so the engine links none of
        #  it.  oneMKL's calls are a small library of our own beside the engine, libmaya-onemkl.so, which the engine
        #  loads before its first product when oneMKL's libraries are found - in a folder mkl beside the engine, on
        #  the library path, in MKLROOT's lib or in the folder noted here - and runs its own kernels when not.)
        set(_maya_mkl_so "")
        foreach(_l mkl_core mkl_tbb_thread mkl_intel_ilp64 mkl_sycl_blas)
          get_filename_component(_maya_mkl_real "${MAYA_MKL_${_l}}" REALPATH)
          get_filename_component(_maya_mkl_lib "${_maya_mkl_real}" DIRECTORY)
          file(GLOB _maya_mkl_f "${_maya_mkl_lib}/lib${_l}.so.[0-9]*")
          if(_maya_mkl_f)
            list(GET _maya_mkl_f 0 _maya_mkl_f)
            get_filename_component(_maya_mkl_f "${_maya_mkl_f}" NAME)
            string(APPEND _maya_mkl_so "${_maya_mkl_f}:")
          endif()
        endforeach()
        add_library(maya-onemkl SHARED src/platform/sycl_onemkl_shim.cpp)
        target_include_directories(maya-onemkl SYSTEM PRIVATE "${MAYA_MKL_INCLUDE}")
        target_compile_definitions(maya-onemkl PRIVATE MAYA_SYCL_ONEMKL=1 MKL_ILP64)
        target_link_libraries(maya-onemkl PRIVATE maya_sycl_runtime ${_maya_mkl_libs})
        set_target_properties(maya-onemkl PROPERTIES CXX_STANDARD 20 CXX_VISIBILITY_PRESET hidden SKIP_BUILD_RPATH ON
                              LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
        target_compile_definitions(maya_sycl_runtime INTERFACE
                                   "MAYA_SYCL_ONEMKL_SHIM=\"libmaya-onemkl.so\""
                                   "MAYA_SYCL_ONEMKL_SO=\"${_maya_mkl_so}\""
                                   "MAYA_SYCL_ONEMKL_LIB=\"${_maya_mkl_lib}\"")
        target_link_libraries(maya_sycl_runtime INTERFACE ${CMAKE_DL_LIBS})
      else()
      target_include_directories(maya_sycl_runtime SYSTEM INTERFACE "${MAYA_MKL_INCLUDE}")
      target_compile_definitions(maya_sycl_runtime INTERFACE MAYA_SYCL_ONEMKL=1 MKL_ILP64)
      target_link_libraries(maya_sycl_runtime INTERFACE ${_maya_mkl_libs})
      endif()
      if(WIN32)
        # (Windows: oneMKL's DLL is linked delay-loaded - an engine built with oneMKL starts without its DLLs and
        #  without their folder on PATH; they are loaded before the first product, from the folder noted here
        #  when they are neither beside the engine nor on PATH)
        get_filename_component(_maya_mkl_root "${MAYA_MKL_INCLUDE}" DIRECTORY)
        file(GLOB _maya_mkl_dll "${_maya_mkl_root}/bin/mkl_sycl_blas.[0-9]*.dll")
        if(_maya_mkl_dll)
          list(GET _maya_mkl_dll 0 _maya_mkl_dll)
          get_filename_component(_maya_mkl_dll_name "${_maya_mkl_dll}" NAME)
          target_compile_definitions(maya_sycl_runtime INTERFACE
                                     "MAYA_SYCL_ONEMKL_DLL=\"${_maya_mkl_dll_name}\""
                                     "MAYA_SYCL_ONEMKL_BIN=\"${_maya_mkl_root}/bin\"")
          target_link_options(maya_sycl_runtime INTERFACE "LINKER:/DELAYLOAD:${_maya_mkl_dll_name}")
          target_link_libraries(maya_sycl_runtime INTERFACE delayimp)
        endif()
      endif()
    else()
      message(STATUS "Intel GPUs: oneMKL not found - the compat layer's own product kernels")
    endif()
  endif()
  set(_ik2_sycl_cu src/ik2/ik2_kernels.cu src/ik2/ik2_off.cu tests/ik2_kernels_test.cu tests/ik2_off_test.cu
                   src/ik2/ik2_main.cu src/ik2/ik2_draft.cu)
  set_source_files_properties(${_ik2_sycl_cu} PROPERTIES LANGUAGE CXX)
  if(MSVC)
    set_source_files_properties(${_ik2_sycl_cu} PROPERTIES COMPILE_OPTIONS "/TP")
  else()
    set_source_files_properties(${_ik2_sycl_cu} PROPERTIES COMPILE_OPTIONS "-xc++")
  endif()
  target_compile_options(maya_sycl_runtime INTERFACE -fsycl-device-code-split=per_kernel)
  target_link_options(maya_sycl_runtime INTERFACE -fsycl-device-code-split=per_kernel)
  add_library(ik2_kernels STATIC src/ik2/ik2_kernels.cu src/ik2/ik2_off.cu)
  target_include_directories(ik2_kernels PUBLIC include src/ik2 third_party/ggml)
  target_link_libraries(ik2_kernels PUBLIC maya_sycl_runtime)
  set_target_properties(ik2_kernels PROPERTIES CXX_STANDARD 20)
  add_executable(ik2_kernels_test tests/ik2_kernels_test.cu)
  target_link_libraries(ik2_kernels_test PRIVATE ik2_kernels)
  set_target_properties(ik2_kernels_test PROPERTIES CXX_STANDARD 20)
  add_test(NAME ik2_kernels_test COMMAND ik2_kernels_test)
  # (the offload path's exact lane and the GPU fetch, as the NVIDIA build's test below)
  # (the CPU lane: src/hy4/ds4's rows, the copy saguaro-ik2 links - hy4_lane.hpp includes its header)
  set(_ik2_sycl_lane src/ik2/ik2_lane.cpp src/hy4/hy4_lane.cpp src/hy4/ds4/ds4_iq_cpu.cpp src/hy4/ds4/ds4_gguf_cpu.cpp)
  add_executable(ik2_off_test tests/ik2_off_test.cu ${_ik2_sycl_lane})
  target_include_directories(ik2_off_test PRIVATE include src/hy4 src/hy4/ds4 src/ds4 third_party/ggml)
  target_link_libraries(ik2_off_test PRIVATE ik2_kernels maya_kernels_cpu Threads::Threads)
  target_compile_definitions(ik2_off_test PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS)
  set_target_properties(ik2_off_test PROPERTIES CXX_STANDARD 20)
  add_test(NAME ik2_off_test COMMAND ik2_off_test)
  # maya-ik2 itself: one Intel GPU and the offload path (the experts in RAM, a tier of them in VRAM).  The BLAS calls
  # are the compat layer's own kernels (include/maya/sycl_compat/cublas_v2.h); no second GPU, no graphs.
  add_executable(maya-ik2 src/ik2/ik2_main.cu src/ik2/ik2_draft.cu src/ik2/ik2_cpu.cpp ${_ik2_sycl_lane})
  target_include_directories(maya-ik2 PRIVATE include src/hy4 src/hy4/ds4 src/ds4 src/mm3 third_party/ggml)
  target_link_libraries(maya-ik2 PRIVATE ik2_kernels maya_kernels_cpu Threads::Threads maya_spec)
  if(TARGET maya-onemkl)   # (Linux: the oneMKL library beside the engine is built with it)
    add_dependencies(maya-ik2 maya-onemkl)
  endif()
  target_compile_definitions(maya-ik2 PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS)
  set_target_properties(maya-ik2 PROPERTIES CXX_STANDARD 20)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl_compat_test.cpp")
    add_executable(sycl_compat_test tests/sycl_compat_test.cpp)
    target_link_libraries(sycl_compat_test PRIVATE maya_sycl_runtime)
    if(TARGET maya-onemkl)
      add_dependencies(sycl_compat_test maya-onemkl)
    endif()
    set_target_properties(sycl_compat_test PROPERTIES CXX_STANDARD 20)
    add_test(NAME sycl_compat_test COMMAND sycl_compat_test)
  endif()
endif()
# The test suite and the micro benchmarks live in tests/ and bench/micro/, which the published source leaves out.
set(_maya_tests_default OFF)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench/micro)
  set(_maya_tests_default ON)
endif()
option(MAYA_BUILD_TESTS "Build the test suite" ${_maya_tests_default})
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
  # Pascal (sm_6x - a "native" build on a Tesla P40, as saguaro.py's arch_setting() asks for below sm_75): GP102 / GP104
  # cache global loads in L2 only unless the code is compiled to cache them in L1 as well, and the decode's GEMVs - many
  # small loads of weights, scales and the q8_1 activations every warp of a block reads - starve there (Maya-L's Q6_K
  # dense GEMV ran at a quarter of a P40's bandwidth or less).  -dlcm=ca caches them in L1, as Volta and newer do by
  # default: two P40s, decode 9.7 -> 16.9 tok/s with Maya-L and 9.4 -> 28.0 with Maya-S24, the same answers (#212).
  # A build for sm_70 and newer only is unchanged.
  set(_maya_archs "${CMAKE_CUDA_ARCHITECTURES}")
  if(_maya_archs MATCHES "native")
    set(_maya_archs "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
  endif()
  foreach(_a IN LISTS _maya_archs)
    string(REGEX REPLACE "-.*$" "" _base "${_a}")
    if(_base MATCHES "^6[0-9]$")
      string(APPEND CMAKE_CUDA_FLAGS " -Xptxas -dlcm=ca")
      message(STATUS "Saguaro: Pascal (sm_${_base}): global loads cached in L1 (-Xptxas -dlcm=ca)")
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

# ---- maya_artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(maya_artifact INTERFACE)
target_include_directories(maya_artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(maya_artifact INTERFACE maya_warnings)

if(MAYA_BUILD_TESTS)
  add_executable(exl3_hip_scalar_policy_test tests/exl3_hip_scalar_policy_test.cpp)
  add_test(NAME exl3_hip_scalar_policy_test COMMAND exl3_hip_scalar_policy_test)
  add_executable(ds4_path_policy_test tests/ds4_path_policy_test.cpp)
  add_test(NAME ds4_path_policy_test COMMAND ds4_path_policy_test)
  # shared-mode-134 S3: the RAM give-back rule every engine shares (include/maya/platform/give_back.hpp; no GPU)
  add_executable(give_back_policy_test tests/give_back_policy_test.cpp)
  target_include_directories(give_back_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME give_back_policy_test COMMAND give_back_policy_test)
  # port-cgroup-free-mem: the one RAM helper for the src/ engines' decisions - MemAvailable under the cgroup
  # limits, v2 and v1, on fixture directories standing in for /proc and /sys/fs/cgroup (no GPU, no CUDA)
  add_executable(host_ram_test tests/host_ram_test.cpp)
  target_include_directories(host_ram_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(host_ram_test PRIVATE maya_warnings)
  add_test(NAME host_ram_test COMMAND host_ram_test)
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
  add_executable(ds4_reader_pin_test tests/ds4_reader_pin_test.cpp)
  add_test(NAME ds4_reader_pin_test COMMAND ds4_reader_pin_test)
  # a verify window's shared-expert stream rule (DS4_STREAM_SHARED, off by default): tokens per expert, the threshold
  # prefix and its slot cap, the counter's histogram - the header lane_take_win uses, no GPU, no engine
  add_executable(ds4_win_shared_test tests/ds4_win_shared_test.cpp)
  add_test(NAME ds4_win_shared_test COMMAND ds4_win_shared_test)
  add_executable(ds4_prefill_stats_test tests/ds4_prefill_stats_test.cpp)
  add_test(NAME ds4_prefill_stats_test COMMAND ds4_prefill_stats_test)
  # saguaro-ds4's CPU worker pool + IoQueue (src/ds4/ds4_pool.hpp; no GPU): run() with one caller and two at once (#1421)
  find_package(Threads REQUIRED)
  add_executable(ds4_pool_test tests/ds4_pool_test.cpp)
  target_include_directories(ds4_pool_test PRIVATE src/ds4)
  target_link_libraries(ds4_pool_test PRIVATE Threads::Threads)
  add_test(NAME ds4_pool_test COMMAND ds4_pool_test 5000)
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
  # the shared background save writer for the src/ engines (include/maya/program/bg_writer.hpp, bl10): QFN's
  # SessionDir writer's rules engine-neutral - the delay, claim/urge/wait, the held-bytes cap, flush_until +
  # drop_queued, drain_done (host code only, no GPU, no CUDA - as the tests above)
  add_executable(bg_writer_test tests/bg_writer_test.cpp)
  target_include_directories(bg_writer_test PRIVATE include)
  target_link_libraries(bg_writer_test PRIVATE maya_warnings)
  find_package(Threads REQUIRED)
  target_link_libraries(bg_writer_test PRIVATE Threads::Threads)
  add_test(NAME bg_writer_test COMMAND bg_writer_test)
  # the batch stall detector's policy and state (include/maya/program/stall_watch.hpp, PLAN-nhs-other-engines):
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
  # no CUDA - as the tests above)
  add_executable(ds4_arch_defaults_test tests/ds4_arch_defaults_test.cpp src/ds4/ds4_arch_defaults.cpp)
  target_link_libraries(ds4_arch_defaults_test PRIVATE maya_warnings)
  add_test(NAME ds4_arch_defaults_test COMMAND ds4_arch_defaults_test)
  # saved conversations' disk reads off the serve thread, one helper for every engine (include/maya/program/restore.hpp;
  # no GPU: the reads are file reads and the reader is handed in)
  add_executable(restore_test tests/restore_test.cpp)
  target_include_directories(restore_test PRIVATE include)
  target_link_libraries(restore_test PRIVATE maya_warnings Threads::Threads)
  add_test(NAME restore_test COMMAND restore_test)
  set_tests_properties(restore_test PROPERTIES TIMEOUT 120)
  # the exit save's estimate/budget and the start's .tmp cleanup, one helper for every engine
  # (include/maya/program/exit_save.hpp; no GPU)
  add_executable(exit_save_test tests/exit_save_test.cpp)
  target_include_directories(exit_save_test PRIVATE include)
  target_link_libraries(exit_save_test PRIVATE maya_warnings)
  add_test(NAME exit_save_test COMMAND exit_save_test)
  # the saved-conversation folder's cap, one policy for every engine (include/maya/program/session_cap.hpp, QFN's
  # session_dir policy; no GPU: real files measured through the stat and disk seams)
  add_executable(session_cap_test tests/session_cap_test.cpp)
  target_include_directories(session_cap_test PRIVATE include)
  target_link_libraries(session_cap_test PRIVATE maya_warnings)
  add_test(NAME session_cap_test COMMAND session_cap_test)
  # PF1: the equal prompt chunks every engine reads in, against QFN's own rule (include/maya/program/prompt_chunks.hpp)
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
  # tail take-back produce (src/ds4/ds4_elastic_hip.hpp; no GPU, no CUDA - as the line above)
  add_executable(ds4_elastic_test tests/ds4_elastic_test.cpp)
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
  # (include/maya/program/read_beat.hpp): the line's format, the ~four-a-second rate limit per rid, the done=
  # belt - host only, no GPU, no CUDA
  add_executable(read_beat_test tests/read_beat_test.cpp)
  target_link_libraries(read_beat_test PRIVATE maya_warnings)
  add_test(NAME read_beat_test COMMAND read_beat_test)
  # int-134: the read beat WITHIN a chunk - the engines' layer passes tick, the read's scope beats (no GPU)
  add_executable(read_layers_test tests/read_layers_test.cpp)
  target_link_libraries(read_layers_test PRIVATE maya_warnings Threads::Threads)
  add_test(NAME read_layers_test COMMAND read_layers_test)
  # GLM's verify-window commit rule (include/maya/core/glm_verify_commit.hpp; no GPU - tests.yml builds it too)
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
   # bl1 (GLM: a long prompt read BESIDE running answers also under --kv-streaming): the beside-read gate's decision
   # core - a part's truth table and the split's walk (include/maya/core/glm_beside_stream.hpp; no GPU)
   add_executable(glm_beside_stream_test tests/glm_beside_stream_test.cpp)
   target_include_directories(glm_beside_stream_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
   add_test(NAME glm_beside_stream_test COMMAND glm_beside_stream_test)
  # saguaro-ik2's offload tier: whole layers by visits a byte, the pools sized in that order, the decode mode's
  # estimate (src/ik2/ik2_tier.hpp; no GPU)
  add_executable(ik2_tier_test tests/ik2_tier_test.cpp)
  add_test(NAME ik2_tier_test COMMAND ik2_tier_test)
  # saguaro-ik2's slot saves under --parallel: which slot conversation SAGUARO_IK2_SLOT_DIR saves before its slot
  # is overwritten (include/maya/program/slot_persist.hpp, QFN's slot_persist rule ported; no GPU)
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
  # the Metal engine's host end to end on the CPU ops: a synthetic inkling2_loop GGUF - sliding and full layers,
  # the looped core, NVFP4 and Q8_0 experts - loaded, prompted and decoded (src/ik2/metal/ik2_metal_engine.hpp; no GPU)
  add_executable(ik2_metal_engine_test tests/ik2_metal_engine_test.cpp)
  add_test(NAME ik2_metal_engine_test COMMAND ik2_metal_engine_test)
  # saguaro-hy4's HY4_EG_POPULATE: a mapping's pages walked (src/mm3/mm3_os.hpp; no GPU)
  add_executable(hy4_populate_test tests/hy4_populate_test.cpp)
  target_include_directories(hy4_populate_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME hy4_populate_test COMMAND hy4_populate_test)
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
# the engine's start-up line of the GLM settings set in the environment (include/maya/platform/env_report.hpp; host
# code only, so a build without the suite builds it by name)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/env_report_test.cpp")
  add_executable(env_report_test EXCLUDE_FROM_ALL tests/env_report_test.cpp)
  target_include_directories(env_report_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_link_libraries(env_report_test PRIVATE maya_warnings)
  add_test(NAME env_report_test COMMAND env_report_test)
endif()
# the NO_* on/off switches (include/maya/platform/env_switch.hpp, #860: =0 / off / false / no is off); host code only
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/env_switch_test.cpp")
  add_executable(env_switch_test EXCLUDE_FROM_ALL tests/env_switch_test.cpp)
  target_include_directories(env_switch_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_link_libraries(env_switch_test PRIVATE maya_warnings)
  add_test(NAME env_switch_test COMMAND env_switch_test)
endif()

# ---- idle_gate_test --------------------------------------------------------
# The gate an idle engine's service threads sleep on, and a request's line wakes (maya/platform/idle_gate.hpp):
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
# The SAGUARO_GLM_IDLE_PREFETCH pass's rules (include/maya/core/glm_live_pf.hpp): the link's credit bucket and the
# idle pass's free-slot hands (host code only, like idle_gate_test above; PLAN-x8-glm-prefetch).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/glm_live_pf_test.cpp")
  add_executable(glm_live_pf_test EXCLUDE_FROM_ALL tests/glm_live_pf_test.cpp)
  target_include_directories(glm_live_pf_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(glm_live_pf_test PRIVATE maya_warnings)
  add_test(NAME glm_live_pf_test COMMAND glm_live_pf_test)
endif()

# ---- granule_arena_test --------------------------------------------------
# The lazy pinned host arena (include/maya/core/granule_arena.hpp): a reserved range whose granules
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
  add_library(maya_kernels STATIC src/kernels/cuda/dequant_s2.cu src/kernels/cuda/s2_gemv.cu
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
                          src/kernels/cuda/elementwise.cu
                          src/kernels/cuda/bf16_gemv.cu
                          src/kernels/cuda/native_mmvq.cu
                          src/kernels/cuda/native_bf16.cu
                          src/kernels/cuda/native_moe.cu
                          src/kernels/cuda/native_router.cu
                          src/kernels/cuda/native_rope.cu
                          src/kernels/cuda/native_flash_attn.cu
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
    set_source_files_properties(src/kernels/cuda/native_mmvq.cu src/kernels/cuda/native_bf16.cu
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
    src/core/glm_model.cu src/core/glm_fast_path.cu src/core/glm_prefill.cu src/core/glm_multi.cu src/core/glm_rows.cu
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
  # row's " row <ms>" field: CPU only, header-only (maya/core/glm_cal.hpp), no engine and no GPU linked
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
  # (CUDA, or HIP through include/maya/hip_compat as the GLM engine; Linux and Windows)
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
                              src/ds4/ds4_arch_defaults.cpp)
    set_target_properties(maya-ds4 PROPERTIES OUTPUT_NAME saguaro-ds4)   # the program's name (the target keeps its old one)
    target_include_directories(maya-ds4 PRIVATE ${_maya_gpu_include_directories} third_party/ggml)
    # the commit and the release `maya-ds4 --version` and --verbose name, written at every build (cmake/build_id.cmake:
    # git's commit, a source archive's BUILD_ID file, or -DMAYA_BUILD_ID=...; the release from VERSION)
    set(MAYA_BUILD_ID "" CACHE STRING "maya-ds4 --version's build id (empty: git's commit, or the BUILD_ID file)")
    add_custom_target(maya_build_id
      COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR}
              -DOUT=${CMAKE_CURRENT_BINARY_DIR}/generated/maya_build_id.h -DID=${MAYA_BUILD_ID}
              -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_id.cmake
      BYPRODUCTS ${CMAKE_CURRENT_BINARY_DIR}/generated/maya_build_id.h
      VERBATIM)
    add_dependencies(maya-ds4 maya_build_id)
    target_include_directories(maya-ds4 PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
    target_link_libraries(maya-ds4 PRIVATE maya_kernels maya_kernels_cpu maya_spec ${_maya_gpu_runtime_target}
                          ${_maya_gpu_blas_target})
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
    if(MAYA_ENABLE_HIP)   # (PLAN-bl22-ds4-elastic-hip: the elastic pool (src/ds4/ds4_elastic.hpp over
                          #  src/ds4/ds4_elastic_hip.hpp) grows the conversations' KV on hipMemAddressReserve /
                          #  hipMemCreate / hipMemMap / hipMemSetAccess when this ROCm ships them, as saguaro-hy4's,
                          #  saguaro-ik2's, saguaro-ling's and saguaro-glm's growing caches do; where a piece is
                          #  missing the pool keeps refusing and every conversation's KV is allocated whole, as it
                          #  always was on AMD - el_open's NOTE is the one message)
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
        target_compile_definitions(maya-ds4 PRIVATE SAGUARO_DS4_HIP_VMM=1)
        message(STATUS "Saguaro: saguaro-ds4 grows its conversations' KV on HIP virtual memory")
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
    # (ds4_q6k_mmv.hpp reaches maya/kernels/f16_bits.hpp by an angle-include: the test links no target whose PUBLIC
    #  include would supply it, so add include/ itself)
    target_include_directories(ds4_q6k_mmv_test PRIVATE include)
    if(NOT MSVC)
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
  endif()
  if((MAYA_ENABLE_CUDA AND (_mm3_archs OR NOT _mm3_filter)) OR MAYA_ENABLE_HIP)
    # (a GGUF's weights - tools/mm3/pack_gguf.py, MiniMax's Maya quants: maya-ds4's ggml block-type kernels, src/ds4/ds4_iq,
    #  on the device and its CPU rows on the CPU lane - mm3_gguf.cu, mm3_cpu_gg.cpp)
    set(_mm3_gguf_sources src/mm3/mm3_gguf.cu src/mm3/mm3_gv.cu src/ds4/ds4_iq.cu src/ds4/ds4_lt.cu)   # (ds4_lt: mm3_gguf.cu's AMD GEMMs)
    set(_mm3_gguf_cpu_sources src/mm3/mm3_cpu_gg.cpp src/ds4/ds4_iq_cpu.cpp src/ds4/ds4_gguf_cpu.cpp)
    # (AMD (HIP) builds the same engine: the EXL3 kernels' HIP paths as the shared exl3.cu's, tensor parallel over
    #  peer copies, the DSpark draft and the vision tower through hipBLAS - include/maya/hip_compat)
    set(_mm3_nv_sources src/mm3/mm3_exl3.cu src/mm3/mm3_dspark.cu src/mm3/mm3_vision.cu src/mm3/mm3_tp.cu)
    add_executable(maya-mm3 src/mm3/mm3_main.cpp src/mm3/mm3_model.cu src/mm3/mm3_kernels.cu src/mm3/mm3_cpu.cpp
                            src/mm3/mm3_host.cpp ${_mm3_nv_sources} ${_mm3_gguf_sources} ${_mm3_gguf_cpu_sources})
    set_target_properties(maya-mm3 PROPERTIES OUTPUT_NAME saguaro-mm3)   # the program's name (the target keeps its old one)
    target_include_directories(maya-mm3 PRIVATE ${_maya_gpu_include_directories} include src/mm3 third_party/ggml)
    # (the CPU lane: the shared CPU EXL3 kernels, used as they are; ggml-cpu's dots for a GGUF's experts)
    target_link_libraries(maya-mm3 PRIVATE maya_kernels_cpu maya_spec ${_maya_gpu_runtime_target}
                                           ${_maya_gpu_blas_target})
    # (ds4_iq.cu without the rest of maya-ds4: its dependent launch (src/ds4/ds4_pdl.cuh) and its AMD prompt experts'
    #  MMQ (MAYA_DS4_EXPERT_MMQ) left out - MiniMax's kernels launch as before)
    target_compile_definitions(maya-mm3 PRIVATE MAYA_DS4_IQ_ONLY)
    if(MAYA_ENABLE_HIP AND MAYA_HIPBLASLT_AVAILABLE)   # (the prompt path's dense GEMMs on AMD: ds4_lt.cu, measured)
      set_source_files_properties(src/ds4/ds4_lt.cu PROPERTIES COMPILE_DEFINITIONS MAYA_HIPBLASLT_AVAILABLE=1)
      target_link_libraries(maya-mm3 PRIVATE roc::hipblaslt)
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
           src/kernels/cpu/iq*.cpp src/kernels/cpu/iq*.inc include/maya/kernels/cpu/iq*.hpp
           include/maya/kernels/cpu/iq*.inc)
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
      foreach(_t maya-mm3 mm3_exl3_test mm3_gguf_test mm3_kv_test mm3_kernels_test)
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
  endif()
  # (AMD: HIP through include/maya/hip_compat as the other engines - Linux and Windows (Windows: written for it, not
  #  yet built or run on a Windows PC); RDNA's prompt attention and experts on its matrix cores, the prompt's GEMMs on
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
    if(MSVC)   # (no contraction either way: the CPU lane's rows must match the GPU's bit for bit, as saguaro-ling's)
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
  # (HIP, through include/maya/hip_compat as saguaro-hy4 / saguaro-ds4; the tensor-core MLA decode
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
  # saguaro.py offers a Ling setup on one AMD GPU under Linux - and on Windows too since 1.3.6, written for Windows,
  # not yet built or run on a Windows PC.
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
  elseif(MAYA_ENABLE_CUDA AND NOT _ling_os)
    message(STATUS "Saguaro: saguaro-ling not built on Windows (SAGUARO_LING_WINDOWS=OFF)")
  endif()
  # (AMD on Windows since 1.3.6: the HIP build's ROCm clang and its HIP flags reach every target from the one
  #  configure - saguaro.py's compile_engine_hip passes them for the whole build - so saguaro-ling needs no
  #  forwarding of its own, the way engines/qfn's ExternalProject does)
  if(_ling_os AND ((MAYA_ENABLE_CUDA AND (_ling_archs OR NOT _ling_filter)) OR MAYA_ENABLE_HIP))
    add_executable(saguaro-ling src/ling/ling_main.cu src/ling/ling_model.cu src/ling/ling_kernels.cu src/ling/ling_vision.cu
                                src/ling/ling_parity.cpp src/ling/ling_ds4_compat.cu
                                src/hy4/hy4_kernels.cu src/hy4/hy4_lane.cpp src/hy4/hy4_tp.cpp
                                src/kernels/cuda/glmd_dec.cu src/kernels/cuda/glmd_batch.cu
                                src/ds4/ds4_iq.cu src/hy4/ds4/ds4_iq_cpu.cpp src/ds4/ds4_lane_parity.cpp
                                src/hy4/ds4/ds4_gguf_cpu.cpp src/ds4/ds4_lt.cu)
    if(MSVC)   # (no contraction either way: the CPU lane's rows must match the GPU's bit for bit)
      set_source_files_properties(src/ling/ling_parity.cpp PROPERTIES COMPILE_OPTIONS "/fp:strict")
    else()
      set_source_files_properties(src/ling/ling_parity.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    endif()
    # (src/ling first is where the engine's own two routing headers live - ds4_iq.cuh -> src/ds4's lane + mv_heads,
    #  ds4_gguf_cpu.hpp -> src/hy4/ds4's CPU lane - so each of the engine's files reads the copy whose definitions it
    #  links, and ling_parity.cpp's TU, which reads ds4_gguf_cpu.hpp directly and hy4_lane.hpp's copy of it, sees the
    #  entities once; the unchanged ones (ds4_os.hpp, ds4_watchdog.hpp, ds4_lane_parity.hpp, ds4_par_exp.h,
    #  ds4_cpu_prepare_rows.hpp, ds4_iq1_codes.hpp, ds4_pdl.cuh, ds4_mx_kern.inc) come from src/ds4)
    target_include_directories(saguaro-ling PRIVATE ${_maya_gpu_include_directories} include src/ling src/hy4
                                                    src/ds4 src/mm3 src/kernels/cuda third_party/ggml)
    target_link_libraries(saguaro-ling PRIVATE maya_kernels maya_kernels_cpu ${_maya_gpu_runtime_target}
                                               ${_maya_gpu_blas_target} Threads::Threads)
    # MAYA_LING_SWIGLU: the post-SiLU clamp (a negative limit) in the shared kernel sources (ds4_iq.cu, ds4_iq_cpu.cpp,
    # ds4_lane_parity.cpp, ds4_par_exp.h) - defined for this target ONLY, so every other engine compiles exactly the
    # sources it had before Ling
    target_compile_definitions(saguaro-ling PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS MAYA_LING_SWIGLU)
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
        target_compile_definitions(saguaro-ling PRIVATE SAGUARO_LING_HIP_VMM=1)
        message(STATUS "Saguaro: saguaro-ling grows its K / V on HIP virtual memory")
      elseif(NOT WIN32)   # (Windows said so above; here a ROCm that ships no VMM)
        message(STATUS "Saguaro: this ROCm has no hipMemCreate / hipMemMap - saguaro-ling keeps its K / V one carve")
      endif()
    endif()
    if(_ling_filter)
      set_target_properties(saguaro-ling PROPERTIES CUDA_ARCHITECTURES "${_ling_archs}")
    endif()
    if(MAYA_ENABLE_HIP AND MAYA_HIPBLASLT_AVAILABLE)   # (ds4_lt.cu's dense GEMMs on AMD, as saguaro-hy4's)
      set_source_files_properties(src/ds4/ds4_lt.cu PROPERTIES COMPILE_DEFINITIONS MAYA_HIPBLASLT_AVAILABLE=1)
      target_link_libraries(saguaro-ling PRIVATE roc::hipblaslt)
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

  add_executable(dequant_s2_parity src/kernels/dequant_s2_parity.cpp)
  # The tests are HOST C++ files that call cudaMalloc/cudaMemcpy themselves, so they need the toolkit headers
  # and cudart explicitly: enabling the CUDA language gives those to .cu sources automatically, but a .cpp
  # target is just a C++ target and gets neither.
  target_include_directories(dequant_s2_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(dequant_s2_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME dequant_s2_parity COMMAND dequant_s2_parity --selftest)

  add_executable(s2_gemv_parity src/kernels/s2_gemv_parity.cpp)
  target_include_directories(s2_gemv_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(s2_gemv_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME s2_gemv_parity COMMAND s2_gemv_parity --selftest)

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
  add_executable(shared_expert_parity src/kernels/shared_expert_parity.cpp)
  target_include_directories(shared_expert_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(shared_expert_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME shared_expert_parity COMMAND shared_expert_parity --selftest)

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

  add_executable(s2_gemv_q8_parity src/kernels/s2_gemv_q8_parity.cpp)
  target_include_directories(s2_gemv_q8_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(s2_gemv_q8_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME s2_gemv_q8_parity COMMAND s2_gemv_q8_parity --selftest)

  add_executable(sampler_parity src/kernels/sampler_parity.cpp)
  target_include_directories(sampler_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(sampler_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME sampler_parity COMMAND sampler_parity --selftest)

  add_executable(rope_parity src/kernels/rope_parity.cpp)
  target_include_directories(rope_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(rope_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME rope_parity COMMAND rope_parity --selftest)

  add_executable(quantize_act_parity src/kernels/quantize_act_parity.cpp)
  target_include_directories(quantize_act_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(quantize_act_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME quantize_act_parity COMMAND quantize_act_parity --selftest)

  add_executable(router_top10_parity src/kernels/router_top10_parity.cpp)
  target_include_directories(router_top10_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(router_top10_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME router_top10_parity COMMAND router_top10_parity --selftest)

  add_executable(s_gemv_parity src/kernels/s_gemv_parity.cpp)
  target_include_directories(s_gemv_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(s_gemv_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME s_gemv_parity COMMAND s_gemv_parity --selftest)

  add_executable(elementwise_parity src/kernels/elementwise_parity.cpp)
  target_include_directories(elementwise_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(elementwise_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME elementwise_parity COMMAND elementwise_parity --selftest)

  add_executable(bf16_gemv_parity src/kernels/bf16_gemv_parity.cpp)
  target_include_directories(bf16_gemv_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(bf16_gemv_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME bf16_gemv_parity COMMAND bf16_gemv_parity --selftest)

  add_executable(s_gemv_q8k_parity src/kernels/s_gemv_q8k_parity.cpp)
  target_include_directories(s_gemv_q8k_parity PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(s_gemv_q8k_parity PRIVATE maya_kernels ${_maya_gpu_runtime_target})
  add_test(NAME s_gemv_q8k_parity COMMAND s_gemv_q8k_parity --selftest)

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
endif()

set(_maya_cpu_sources src/kernels/cpu/pool.cpp src/kernels/cpu/expert_layout.cpp
                        src/kernels/cpu/exl3_ref.cpp)
if(MAYA_CPU_X86)
  list(APPEND _maya_cpu_sources src/kernels/cpu/expert.cpp src/kernels/cpu/q2_avx2.cpp
       src/kernels/cpu/exl3_cpu.cpp)
else()
  list(APPEND _maya_cpu_sources src/kernels/cpu/portable.cpp)
endif()
add_library(maya_kernels_cpu STATIC ${_maya_cpu_sources})
target_include_directories(maya_kernels_cpu PUBLIC include)
# Plan v0.3 P6: only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
# and the engine picks the kernels at run time (cpu_avx512_ok).
if(MAYA_CPU_X86 AND MSVC)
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
    if(MSVC AND MAYA_CPU_X86)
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
  if(MAYA_CPU_X86 AND MSVC)
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(src/kernels/cpu/kq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    # Match the non-MSVC no-contraction mode: IQ1_M's subnormal-scale parity checks need it too.
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:strict")
    set_source_files_properties(src/kernels/cpu/iq_avx512_one.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    # (the second-generation IQ2 rows: VEX encodings throughout - without /arch the compiler's own SSE code beside
    #  them cost a third of their speed on Golden Cove.  Their AVX-512 forms are compiled on their own under
    #  /arch:AVX512 (the *_z.cpp files, MAYA_IQV_SPLIT): under /arch:AVX2 they ran at about half their speed, so the
    #  CPU's pick took AVX2 forms that lose once every thread runs - Windows decode -40% on a 48-thread Xeon, #1235.
    #  The caller runs each form only where the CPU takes it)
    target_sources(maya_kernels_cpu PRIVATE src/kernels/cpu/iq2v_rows_z.cpp src/kernels/cpu/iq3v_rows_z.cpp)
    set_source_files_properties(src/kernels/cpu/iq2v_rows.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:strict"
                                COMPILE_DEFINITIONS "MAYA_IQV_SPLIT=1")
    set_source_files_properties(src/kernels/cpu/iq2v_rows_z.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/fp:strict")
    # (the second-generation IQ3_XXS / IQ4_XS / 4-bit IQ2_XXS rows: the same, for the same reason)
    set_source_files_properties(src/kernels/cpu/iq3v_rows.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:strict"
                                COMPILE_DEFINITIONS "MAYA_IQV_SPLIT=1")
    set_source_files_properties(src/kernels/cpu/iq3v_rows_z.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/fp:strict")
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
    if(MSVC)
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
    message(STATUS "maya: pack/full/experts.bin absent - the expert parity test is NOT registered")
  endif()

  add_executable(pool_test src/kernels/cpu/pool_test.cpp)
  target_link_libraries(pool_test PRIVATE maya_kernels_cpu)
  add_test(NAME pool_test COMMAND pool_test --selftest WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # issue #29: tiny batches with sleeping workers, as on a big-VRAM card; a hang fails it
  add_executable(pool_stress src/kernels/cpu/pool_stress.cpp)
  target_link_libraries(pool_stress PRIVATE maya_kernels_cpu)
  add_test(NAME pool_stress COMMAND pool_stress 20)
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
  add_executable(ds4_store_test tests/ds4_store_test.cpp)
  target_include_directories(ds4_store_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/ds4)
  target_link_libraries(ds4_store_test PRIVATE maya_warnings Threads::Threads)
  add_test(NAME ds4_store_test COMMAND ds4_store_test ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(ds4_store_test PROPERTIES TIMEOUT 120)
endif()

if(MAYA_BUILD_TESTS)
  enable_testing()
  # Model-level checks may be absent from source distributions.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
    add_subdirectory(tests)
  endif()
endif()

# ---- saguaro-qfn: Qwen3.8-Flash-Next's engine (engines/qfn, Strata's tree with its own CMake project - its targets share
# names with this project's, so it builds as an external project) with the live QFN build's options (tools/qfn/build.sh;
# the same compiler, flags, ggml checkout and kq-library types, so the same compiled code). Output in <build>/qfn:
# saguaro-qfn (the strata target's OUTPUT_NAME - no renaming), libsaguaro_kq.so + libsaguaro_kq_tab.so (one set, loaded
# from the binary's folder).
option(SAGUARO_QFN "Build the QFN engine (engines/qfn) as saguaro-qfn" OFF)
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
  include(ExternalProject)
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
  if(_qfn_gen MATCHES "Ninja")
    set(_qfn_make_arg ${_qfn_make})
  else()
    set(_qfn_make_arg)   # (make finds itself; this build's compilers are in _qfn_extra)
  endif()
  ExternalProject_Add(qfn_engine
    SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/engines/qfn
    BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/qfn
    CMAKE_GENERATOR ${_qfn_gen}
    CMAKE_ARGS -DCMAKE_BUILD_TYPE=Release ${_qfn_make_arg}
               -DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER} -DCMAKE_CUDA_ARCHITECTURES=${_qfn_archs}
               -DSAGUARO_ENABLE_CUDA=ON ${_qfn_isa} ${_qfn_tests}
               -DSAGUARO_GGML_DIR=${SAGUARO_QFN_GGML_DIR} -DSAGUARO_MMQ_TAB=ON
               -DSAGUARO_BUILD_STAMP=${SAGUARO_BUILD_STAMP}
               -DSAGUARO_MMQ_TAB_TYPES= "-DSAGUARO_MMQ_TAB_KQ_TYPES=q4_k$<SEMICOLON>q5_k$<SEMICOLON>q5_1$<SEMICOLON>q6_k$<SEMICOLON>q8_0"
               ${_qfn_extra}
    BUILD_COMMAND ${_qfn_build}
    INSTALL_COMMAND ""          # (its strata target's OUTPUT_NAME is saguaro-qfn: nothing to copy or rename)
    BUILD_ALWAYS ON
    EXCLUDE_FROM_ALL ON)
  add_custom_target(saguaro-qfn DEPENDS qfn_engine)
elseif(SAGUARO_QFN AND MAYA_ENABLE_HIP)
  # AMD: the same tree through engines/qfn's own HIP backend (Strata's wave32 RDNA path), for this build's HIP
  # architectures, compiler and ROCm, with the same ggml checkout. No kq libraries on HIP: the K-quant MMQ stays in the
  # engine. Part of the default build on HIP, so a HIP compile break shows up in every HIP build.
  include(ExternalProject)
  string(REPLACE ";" "$<SEMICOLON>" _saguaro_qfn_hip_archs "${CMAKE_HIP_ARCHITECTURES}")
  string(REPLACE ";" "$<SEMICOLON>" _saguaro_qfn_prefix "${CMAKE_PREFIX_PATH}")
  set(_qfn_hip_extra)
  if(WIN32)
    # (Windows, the HIP SDK: CMake refuses to mix cl.exe with Clang HIP, so the sub-build takes this build's
    #  compilers - the setup's ROCm clang - and its ROCm root and device-library flags, as the setup handed them here)
    list(APPEND _qfn_hip_extra -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER} -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER})
    if(CMAKE_HIP_COMPILER_ROCM_ROOT)
      list(APPEND _qfn_hip_extra -DCMAKE_HIP_COMPILER_ROCM_ROOT=${CMAKE_HIP_COMPILER_ROCM_ROOT})
    endif()
    if(CMAKE_HIP_FLAGS)
      list(APPEND _qfn_hip_extra "-DCMAKE_HIP_FLAGS=${CMAKE_HIP_FLAGS}")
    endif()
  endif()
  ExternalProject_Add(qfn_engine
    SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/engines/qfn
    BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/qfn
    CMAKE_GENERATOR Ninja
    CMAKE_ARGS -DCMAKE_BUILD_TYPE=Release ${_qfn_make} -DCMAKE_HIP_COMPILER=${CMAKE_HIP_COMPILER}
               -DCMAKE_HIP_ARCHITECTURES=${_saguaro_qfn_hip_archs} -DCMAKE_PREFIX_PATH=${_saguaro_qfn_prefix}
               -DSAGUARO_ENABLE_HIP=ON -DSAGUARO_PREFILL_MMQ=ON -DSAGUARO_BUILD_TESTS=${MAYA_BUILD_TESTS}
               -DSAGUARO_GGML_DIR=${SAGUARO_QFN_GGML_DIR} -DSAGUARO_BUILD_STAMP=${SAGUARO_BUILD_STAMP}
               ${_qfn_hip_extra}
    BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target strata
    INSTALL_COMMAND ""
    BUILD_ALWAYS ON)
  add_custom_target(saguaro-qfn DEPENDS qfn_engine)
endif()

# the glm-dsa (GLM-5.3) sources and tests, kept in their own file
include(cmake/glm_dsa.cmake OPTIONAL)
if(MAYA_CPU_X86 AND MSVC AND MAYA_ENABLE_SYCL)
  # (icx on Windows takes MSVC's switches but, as clang, wants each instruction set named: /arch:AVX512 has no VNNI / VBMI)
  #  - every CPU kernel file built with /arch:AVX512 gets them)
  get_target_property(_maya_cpu_srcs maya_kernels_cpu SOURCES)
  foreach(_f IN LISTS _maya_cpu_srcs)
    get_source_file_property(_o ${_f} COMPILE_OPTIONS)
    if(_o MATCHES "/arch:AVX512")
      set_property(SOURCE ${_f} APPEND PROPERTY COMPILE_OPTIONS "/clang:-mavx512vnni" "/clang:-mavx512vbmi")
    elseif(_o MATCHES "/arch:AVX2")
      set_property(SOURCE ${_f} APPEND PROPERTY COMPILE_OPTIONS "/clang:-mavxvnni")
    endif()
  endforeach()
endif()
