# tools/glimmer/vision - vision-glimmer: Glimmer's picture reader (gl-pictures-141 step 1; optional; setup.py
# builds it when the family's vision is chosen).  Uses llama.cpp's mtmd library at the same pinned commit as
# the engine's ggml (setup.py's LLAMA_CPP_COMMIT - the pin carries PROJECTOR_TYPE_MUSE_GLIMMER).  The shape is
# QFN's reader's (engines/qfn/tools/vision/CMakeLists.txt - the reference RULES names); the Qwen4 pad-resize
# patch and the Metal / SYCL readers are QFN's, not Glimmer's, and stay there.
#
#   cmake -S tools/glimmer/vision -B build-vision-glimmer -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=third_party/llama.cpp
#         [-DSAGUARO_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75;61] [-DSAGUARO_VISION_HIP=ON -DSAGUARO_VISION_HIP_ARCHS=gfx1201]
#         [-DSAGUARO_PORTABLE=OFF]
#   cmake --build build-vision-glimmer --target glimmer-vision
cmake_minimum_required(VERSION 3.21)
project(glimmer_vision C CXX)

set(LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/llama.cpp" CACHE PATH "llama.cpp checkout")
option(SAGUARO_VISION_CUDA "run the vision encoder on an NVIDIA GPU (builds ggml-cuda)" OFF)
option(SAGUARO_VISION_HIP "run the vision encoder on an AMD GPU (builds ggml-hip)" OFF)
set(SAGUARO_VISION_HIP_ARCHS "" CACHE STRING "the gfx architectures vision-glimmer is compiled for (';'-separated)")
option(SAGUARO_PORTABLE "build for other PCs: AVX2 baseline, static MSVC runtime" ON)
if(SAGUARO_VISION_HIP AND SAGUARO_VISION_CUDA)
  message(FATAL_ERROR "vision-glimmer: SAGUARO_VISION_CUDA and SAGUARO_VISION_HIP are two different builds")
endif()
if(SAGUARO_VISION_HIP AND NOT SAGUARO_VISION_HIP_ARCHS)
  message(FATAL_ERROR "vision-glimmer: SAGUARO_VISION_HIP needs SAGUARO_VISION_HIP_ARCHS, for example \"gfx1201\"")
endif()
if(SAGUARO_PORTABLE AND MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded" CACHE STRING "" FORCE)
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
  set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
  foreach(_f GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2)
    set(${_f} ON CACHE BOOL "" FORCE)
  endforeach()
else()
  set(GGML_NATIVE ON CACHE BOOL "" FORCE)
  set(GGML_OPENMP ON CACHE BOOL "" FORCE)
endif()
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_CUDA ${SAGUARO_VISION_CUDA} CACHE BOOL "" FORCE)
set(GGML_HIP ${SAGUARO_VISION_HIP} CACHE BOOL "" FORCE)
if(SAGUARO_VISION_HIP)
  set(AMDGPU_TARGETS "${SAGUARO_VISION_HIP_ARCHS}" CACHE STRING "" FORCE)
  set(GPU_TARGETS "${SAGUARO_VISION_HIP_ARCHS}" CACHE STRING "" FORCE)
  set(CMAKE_HIP_ARCHITECTURES "${SAGUARO_VISION_HIP_ARCHS}" CACHE STRING "" FORCE)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON CACHE BOOL "" FORCE)   # #3359: the engine's HIP build's rule
endif()

add_subdirectory(${LLAMA_DIR} llama EXCLUDE_FROM_ALL)

# Glimmer 1.5's picture file names its projector "muse-glimmer-1.5" and has a second patch kernel (a still picture is both
# halves of a frame pair).  llama.cpp knows both since its b4db4ebf88 (2026-12-18, MIT), the pin does not yet: mtmd is built
# from patched copies here, the checkout stays as it is.  Drop this when the pin moves past that commit.
file(READ "${LLAMA_DIR}/tools/mtmd/clip-impl.h" _impl)
string(FIND "${_impl}" "\"muse-glimmer-1.5\"" _known)
if(_known EQUAL -1)
  set(_mtmd "${LLAMA_DIR}/tools/mtmd")
  set(_own "${CMAKE_BINARY_DIR}/mtmd-glimmer-1.5")
  function(glimmer_patched file)   # (then pairs: the text there, the text for it)
    file(READ "${_mtmd}/${file}" _text)
    math(EXPR _last "${ARGC} - 1")
    foreach(_i RANGE 1 ${_last} 2)
      math(EXPR _j "${_i} + 1")
      set(_from "${ARGV${_i}}")
      string(FIND "${_text}" "${_from}" _at)
      if(_at EQUAL -1)
        message(FATAL_ERROR "vision-glimmer: ${file} of this llama.cpp has not the line the Glimmer 1.5 change replaces: ${_from}")
      endif()
      string(REPLACE "${_from}" "${ARGV${_j}}" _text "${_text}")
    endforeach()
    get_filename_component(_name "${file}" NAME)
    set(_was "")
    if(EXISTS "${_own}/${_name}")
      file(READ "${_own}/${_name}" _was)
    endif()
    if(NOT _was STREQUAL _text)
      file(WRITE "${_own}/${_name}" "${_text}")
    endif()
  endfunction()
  glimmer_patched(clip.cpp "clip_projector_type_from_string(proj_type)"
                  "clip_projector_type_from_string(proj_type == \"muse-glimmer-1.5\" ? \"muse-glimmer\" : proj_type)")
  # the server writes the markers around a picture, so none here: the reader has no vocabulary for them
  glimmer_patched(mtmd.cpp "case PROJECTOR_TYPE_MUSE_GLIMMER:
                {
                    img_beg = \"<|image_start|>\";
                    img_end = \"<|image_end|>\";
" "case PROJECTOR_TYPE_MUSE_GLIMMER:
                {
")
  glimmer_patched(models/muse-glimmer.cpp "ggml_tensor * x = build_inp(); " "ggml_tensor * x = nullptr;
    if (model.patch_embeddings_1) {
        ggml_tensor * raw = build_inp_raw();
        x = ggml_add(ctx0, ggml_conv_2d(ctx0, model.patch_embeddings_0, raw, patch_size, patch_size, 0, 0, 1, 1),
                     ggml_conv_2d(ctx0, model.patch_embeddings_1, raw, patch_size, patch_size, 0, 0, 1, 1));
        x = ggml_reshape_2d(ctx0, x, n_tok, n_embd);
        x = ggml_cont(ctx0, ggml_transpose(ctx0, x));
    } else {
        x = build_inp();
    } "
                  "return gf;" "for (int i = 0; i < ggml_graph_n_nodes(gf); ++i)
        if (ggml_graph_node(gf, i)->op == GGML_OP_MUL_MAT) ggml_prec_set_acc(ggml_graph_node(gf, i), GGML_PREC_BF16);   // (FP16 sums overflow: its d01252fb5e)
    return gf;")
  get_target_property(_src mtmd SOURCES)
  list(TRANSFORM _src REPLACE "^clip\\.cpp$" "${_own}/clip.cpp")
  list(TRANSFORM _src REPLACE "^mtmd\\.cpp$" "${_own}/mtmd.cpp")
  list(TRANSFORM _src REPLACE "^models/muse-glimmer\\.cpp$" "${_own}/muse-glimmer.cpp")
  set_target_properties(mtmd PROPERTIES SOURCES "${_src}")
  target_include_directories(mtmd PRIVATE "${_mtmd}/models")   # (the copies' #include "models.h")
endif()

# The family's host side (models/glimmer/vision/glm_vision.cpp - the IMG1 reader, the SVE1 writer, the limits
# and the grid rule) is compiled into the program: the cap, the blob and the answer are the same code the
# host's picture step runs (glm_vision.hpp's header).  It is host code - no ggml, no device - and pulls the
# seat header (include/saguaro/model/model.hpp) and its four header-only dependencies with it.
add_executable(glimmer-vision
  glimmer_vision.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../models/glimmer/vision/glm_vision.cpp)
target_include_directories(glimmer-vision PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../models
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../include
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../runtime/exec/include
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../runtime/mem/include
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../runtime/sample/include)
target_link_libraries(glimmer-vision PRIVATE mtmd llama)
target_compile_features(glimmer-vision PRIVATE cxx_std_20)   # the seat header's std::span
set_target_properties(glimmer-vision PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set_target_properties(glimmer-vision PROPERTIES OUTPUT_NAME vision-glimmer)
if(SAGUARO_VISION_HIP)
  string(REPLACE ";" "," _hip_archs "${SAGUARO_VISION_HIP_ARCHS}")
  target_compile_definitions(glimmer-vision PRIVATE SAGUARO_VISION_HIP SAGUARO_VISION_HIP_ARCHS="${_hip_archs}")
endif()
if(WIN32 AND SAGUARO_VISION_HIP)
  # hipblas.dll lives in rocm\bin of the engine package (engines/qfn/tools/vision/CMakeLists.txt's rule)
  target_link_libraries(glimmer-vision PRIVATE delayimp)
  target_link_options(glimmer-vision PRIVATE -Wl,/delayload:hipblas.dll)
endif()
if(UNIX AND NOT APPLE)
  set_target_properties(glimmer-vision PROPERTIES BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "$ORIGIN")
  target_link_options(glimmer-vision PRIVATE -Wl,--enable-new-dtags)
endif()