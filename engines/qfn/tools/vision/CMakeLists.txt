# tools/vision - strata-vision, the image encoder for Strata's multimodal path (optional; setup.py builds it when
# the vision encoder is chosen).  Uses llama.cpp's mtmd library at the same pinned commit as the engine's ggml.
#
#   cmake -S tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=third_party/llama.cpp
#         [-DSAGUARO_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native] [-DSAGUARO_PORTABLE=OFF]
#         [-DSAGUARO_VISION_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx (oneAPI sourced; Linux)]
#         [-DSAGUARO_VISION_HIP=ON -DSAGUARO_VISION_HIP_ARCHS="gfx1200;gfx1201" + the HIP compiler the engine build uses]
#   cmake --build build-vision --target strata-vision
#
# Portable (AVX2 baseline) is the default, so an encoder built without extra flags runs on any AVX2 PC: the 0.1.32
# release's encoder was built native on an AVX-512 machine and stopped with an illegal instruction elsewhere
# (#411 #412 #419).  setup.py, which builds for the PC it runs on, passes -DSAGUARO_PORTABLE=OFF.  The option is
# kept in CMakeCache.txt, so a build folder configured before this default still needs the flag (or a fresh folder).
cmake_minimum_required(VERSION 3.21)
# the options of 1.2.5 lost their old STRATA_ names with no aliases: one clear refusal, naming the SAGUARO_* one
include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/saguaro_old_names.cmake)
project(strata_vision C CXX)

set(LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/llama.cpp" CACHE PATH "llama.cpp checkout")
option(SAGUARO_VISION_CUDA "run the vision encoder on the GPU (builds ggml-cuda)" OFF)
option(SAGUARO_VISION_HIP "run the vision encoder on an AMD GPU (builds ggml-hip); the program is named strata-vision-hip" OFF)
option(SAGUARO_VISION_SYCL "run the vision encoder on an Intel GPU (builds ggml-sycl, needs the oneAPI icx/icpx compilers); the program is named strata-vision-sycl" OFF)
set(SAGUARO_VISION_HIP_ARCHS "" CACHE STRING "the gfx architectures strata-vision-hip is compiled for (';'-separated)")
if(SAGUARO_VISION_HIP AND SAGUARO_VISION_CUDA)
  message(FATAL_ERROR "strata-vision: SAGUARO_VISION_CUDA and SAGUARO_VISION_HIP are two different programs")
endif()
if(SAGUARO_VISION_SYCL AND (SAGUARO_VISION_CUDA OR SAGUARO_VISION_HIP))
  message(FATAL_ERROR "strata-vision: SAGUARO_VISION_SYCL is its own program: not together with CUDA or HIP")
endif()
if(SAGUARO_VISION_HIP AND NOT SAGUARO_VISION_HIP_ARCHS)
  message(FATAL_ERROR "strata-vision: SAGUARO_VISION_HIP needs SAGUARO_VISION_HIP_ARCHS, for example \"gfx1200;gfx1201\"")
endif()
option(SAGUARO_VISION_METAL "a Mac: ggml's Metal backend in the program, so --gpu reads pictures on the Mac's GPU (OFF: CPU only)" ON)
option(SAGUARO_PORTABLE "build for other PCs: AVX2 baseline, static MSVC runtime" ON)
if(SAGUARO_PORTABLE AND MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
if(SAGUARO_PORTABLE)
  set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
  set(GGML_OPENMP OFF CACHE BOOL "" FORCE)        # no vcomp140.dll / libgomp needed on the user's PC
  foreach(_f GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2)
    set(${_f} ON CACHE BOOL "" FORCE)
  endforeach()
  # nothing above AVX2 either, even when a -D asks for it (a 9900K or a Zen 3 has neither AVX-512 nor AVX-VNNI)
  foreach(_f GGML_AVX512 GGML_AVX512_VBMI GGML_AVX512_VNNI GGML_AVX512_BF16 GGML_AVX_VNNI
             GGML_AMX_TILE GGML_AMX_INT8 GGML_AMX_BF16)
    set(${_f} OFF CACHE BOOL "" FORCE)
  endforeach()
  message(STATUS "strata-vision: portable build (AVX2 baseline, runs on other PCs)")
else()
  # this PC's instruction set; a build folder that was portable before gets a fresh native build's settings back
  set(GGML_NATIVE ON CACHE BOOL "" FORCE)
  set(GGML_OPENMP ON CACHE BOOL "" FORCE)
  foreach(_f GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2)
    set(${_f} OFF CACHE BOOL "" FORCE)
  endforeach()
  message(STATUS "strata-vision: native build for this CPU (SAGUARO_PORTABLE=OFF) - not for other PCs")
endif()
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_CUDA ${SAGUARO_VISION_CUDA} CACHE BOOL "" FORCE)
set(GGML_HIP ${SAGUARO_VISION_HIP} CACHE BOOL "" FORCE)
if(APPLE)
  # One program for both readers: strata-vision --gpu runs the encoder on the Metal GPU, without --gpu on the CPU (Apple Silicon always
  # has the Metal framework, the engine needs it too).  The Metal shaders are embedded in the binary and compiled by macOS when the
  # reader starts, so nothing but the program has to be shipped.  No -march flag: the default target (an M1) runs on every Apple
  # Silicon Mac, and ggml's CPU path has no BF16 vector kernel on ARM (measured on an M4: the same ~50 s for a 260-token picture with
  # -march=armv8.6-a+bf16+i8mm as without), so a faster target would only risk the M1.
  set(GGML_METAL ${SAGUARO_VISION_METAL} CACHE BOOL "" FORCE)
  set(GGML_METAL_EMBED_LIBRARY ${SAGUARO_VISION_METAL} CACHE BOOL "" FORCE)
endif()
set(GGML_SYCL ${SAGUARO_VISION_SYCL} CACHE BOOL "" FORCE)
if(SAGUARO_VISION_SYCL)
  set(GGML_SYCL_TARGET "INTEL" CACHE STRING "" FORCE)
endif()
if(SAGUARO_VISION_HIP)
  # the engine's HIP build says the same (cmake/hip_backend.cmake); ggml-hip reads AMDGPU_TARGETS / CMAKE_HIP_ARCHITECTURES
  set(AMDGPU_TARGETS "${SAGUARO_VISION_HIP_ARCHS}" CACHE STRING "" FORCE)
  set(GPU_TARGETS "${SAGUARO_VISION_HIP_ARCHS}" CACHE STRING "" FORCE)
  set(CMAKE_HIP_ARCHITECTURES "${SAGUARO_VISION_HIP_ARCHS}" CACHE STRING "" FORCE)
  # #3359: a Linux toolchain links a PIE; ggml-hip's objects must be position independent (the engine's HIP build says the same in
  # cmake/hip_backend.cmake).  Only for the HIP reader: the other readers' builds stay as they were.
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

if(SAGUARO_VISION_CUDA)
  # (D-014's unknown-card path, the PTX half - the engine's two CMakeLists carry the same rule, from the same
  #  helper (engines/qfn's copy, ../../cmake - the tree builds standalone): the reader's ggml-cuda targets also
  #  embed PTX for the newest architecture of the list the setup hands them (the engine's archs), so a card
  #  newer than that list JIT-compiles instead of failing with no kernel image for it.  A concrete list only -
  #  saguaro.py passes the engine's architectures; "native" / "all" cannot be resolved here, CUDA not being
  #  enabled in this project yet (llama.cpp's subdirectory enables it), and with no list at all ggml-cuda's own
  #  default - which already carries -virtual entries - stands.)
  if(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/cuda_ptx.cmake)
    maya_cuda_embed_ptx(CMAKE_CUDA_ARCHITECTURES CMAKE_CUDA_ARCHITECTURES label strata-vision)
  endif()
endif()

add_subdirectory(${LLAMA_DIR} llama EXCLUDE_FROM_ALL)

# Qwen4's pictures (its qwen3vl_merger tower) are stretched to the smart_resize size, not padded: the HF processor's rule,
# upstream llama.cpp's since the pin (image_resize_pad = PAD_NONE).  The pin pads a picture whose sides are not multiples
# of 32 and Qwen4's rows move off the reference (cosine 0.18 on some cells of a 600 x 440 picture).  mtmd builds from a
# copy of clip.cpp with that line added behind SAGUARO_VISION_QWENVL_NO_PAD=1, which strata_vision.cpp sets only with
# --no-pad-resize (Qwen4's config, "no_pad_resize"): every other model's pictures (Qwen3.8-Flash-Next's, whose GGUF is
# qwen4exp too) are read as the pin reads them.  The pin's tree
# is not touched.
set(_clip_src "${LLAMA_DIR}/tools/mtmd/clip.cpp")
set(_clip_anchor "get_u32(KEY_WIN_ATTN_PATTERN, hparams.n_wa_pattern, model.proj_type == PROJECTOR_TYPE_QWEN25VL);")
set(_clip "")
if(EXISTS "${_clip_src}")
  file(READ "${_clip_src}" _clip)
  # BLD-1 (ARCH 14.1): the pinned clip.cpp is the copy's only input - watching it re-runs the configure that
  # writes the copy (and swaps it into mtmd's sources) when the pin's tree changes, instead of compiling the
  # stale copy.
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_clip_src}")
endif()
string(FIND "${_clip}" "${_clip_anchor}" _clip_at)
string(FIND "${_clip}" "hparams.image_resize_pad  = PAD_NONE; // the HF processor resizes" _clip_has)
if(_clip_at GREATER -1 AND _clip_has EQUAL -1)
  string(REPLACE "${_clip_anchor}"
    "if (const char * nopad = getenv(\"SAGUARO_VISION_QWENVL_NO_PAD\"); nopad && nopad[0] == '1') { hparams.image_resize_pad = PAD_NONE; } ${_clip_anchor}"
    _clip "${_clip}")
  file(WRITE "${CMAKE_BINARY_DIR}/mtmd-qwenvl/clip.cpp.new" "${_clip}")
  file(COPY_FILE "${CMAKE_BINARY_DIR}/mtmd-qwenvl/clip.cpp.new" "${CMAKE_BINARY_DIR}/mtmd-qwenvl/clip.cpp" ONLY_IF_DIFFERENT)
  get_target_property(_mtmd_srcs mtmd SOURCES)
  list(TRANSFORM _mtmd_srcs REPLACE "^clip\\.cpp$" "${CMAKE_BINARY_DIR}/mtmd-qwenvl/clip.cpp")
  set_target_properties(mtmd PROPERTIES SOURCES "${_mtmd_srcs}")
  target_include_directories(mtmd PRIVATE "${LLAMA_DIR}/tools/mtmd")   # (the copy's own headers)
  message(STATUS "strata-vision: Qwen4 pictures resized without padding (mtmd's clip.cpp copy, SAGUARO_VISION_QWENVL_NO_PAD)")
elseif(_clip_at EQUAL -1 AND EXISTS "${_clip_src}")
  message(WARNING "strata-vision: the Qwen VL resize line was not found in ${_clip_src} - Qwen4 pictures padded as the pin does")
endif()

add_executable(strata-vision strata_vision.cpp)
if(MSVC)   # #3202: the ANSI code page of the process is UTF-8, so a Cyrillic model folder reaches the reader intact (see ../../CMakeLists.txt)
  target_sources(strata-vision PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/strata-utf8.manifest)
endif()
target_link_libraries(strata-vision PRIVATE mtmd llama)
target_compile_features(strata-vision PRIVATE cxx_std_17)
set_target_properties(strata-vision PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set_target_properties(strata-vision PROPERTIES OUTPUT_NAME vision-qfn)   # the program's name (the target keeps its old one)
if(SAGUARO_VISION_HIP)
  # beside strata (and, in a component, the CPU reader "strata-vision"): the GPU reader is its own program, so a PC where
  # the HIP runtime does not load still has the CPU one to fall back on
  set_target_properties(strata-vision PROPERTIES OUTPUT_NAME vision-qfn-hip)
  string(REPLACE ";" "," _hip_archs "${SAGUARO_VISION_HIP_ARCHS}")
  target_compile_definitions(strata-vision PRIVATE SAGUARO_VISION_HIP SAGUARO_VISION_HIP_ARCHS="${_hip_archs}")
endif()
if(APPLE AND SAGUARO_VISION_METAL)
  target_compile_definitions(strata-vision PRIVATE SAGUARO_VISION_METAL)
endif()
if(SAGUARO_VISION_SYCL)
  # the Intel GPU reader is its own program too, beside the CPU reader "strata-vision" it falls back on
  set_target_properties(strata-vision PROPERTIES OUTPUT_NAME vision-qfn-sycl)
  target_compile_definitions(strata-vision PRIVATE SAGUARO_VISION_SYCL)
endif()
if(WIN32 AND SAGUARO_VISION_HIP)
  # hipblas.dll (and rocblas.dll behind it) live in rocm\bin of the engine package: loaded on first use, after main() has put that folder on
  # the DLL search path, so the reader starts from any PATH and says "no GPU" itself where there is none
  target_link_libraries(strata-vision PRIVATE delayimp)
  target_link_options(strata-vision PRIVATE -Wl,/delayload:hipblas.dll)
endif()
if(UNIX AND NOT APPLE)
  # the libraries it needs are the ones in its own folder (a component folder is relocatable): RUNPATH $ORIGIN
  set_target_properties(strata-vision PROPERTIES BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "$ORIGIN")
  target_link_options(strata-vision PRIVATE -Wl,--enable-new-dtags)
endif()
if(SAGUARO_VISION_SYCL AND UNIX AND NOT APPLE)
  # libsycl and the OpenMP runtime live in the oneAPI compiler's lib folder, which only a sourced setvars.sh puts on the search path:
  # recorded in the program, it starts from a plain shell (the server starts it with the PC's own environment)
  get_filename_component(_icpx_bin "${CMAKE_CXX_COMPILER}" REALPATH)
  get_filename_component(_icpx_bin "${_icpx_bin}" DIRECTORY)
  get_filename_component(_icpx_lib "${_icpx_bin}/../lib" ABSOLUTE)
  set_target_properties(strata-vision PROPERTIES INSTALL_RPATH "$ORIGIN;${_icpx_lib}")
endif()

# opens a GGUF that has tensor types llama.cpp does not know (a Gyro quantization's TQK6 / TQK7) for its vocabulary only
add_executable(strata-vision-gguf-test EXCLUDE_FROM_ALL gguf_meta_test.cpp)
target_link_libraries(strata-vision-gguf-test PRIVATE llama)
target_compile_features(strata-vision-gguf-test PRIVATE cxx_std_17)
set_target_properties(strata-vision-gguf-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# the HIP reader's architecture check (gpu_arch.h), without a GPU
add_executable(strata-vision-arch-test EXCLUDE_FROM_ALL gpu_arch_test.cpp)
target_compile_features(strata-vision-arch-test PRIVATE cxx_std_17)
set_target_properties(strata-vision-arch-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
