# The shared kernels on Metal, the third GPU choice beside CUDA and HIP: the same entry points (include/saguaro/kernels),
# implemented in src/kernels/metal over QFN's Metal runtime (engines/qfn/metal/src/gpu/runtime.cpp).
#
#   -DMAYA_KERNELS_METAL=ON -DMETAL_CPP_DIR=<metal-cpp>
#
# models/glimmer runs on it; the other families of saguaro-model have no Metal kernels here.
if(NOT APPLE)
  message(FATAL_ERROR "MAYA_KERNELS_METAL builds on macOS only")
endif()
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  message(FATAL_ERROR "MAYA_KERNELS_METAL, MAYA_ENABLE_CUDA and MAYA_ENABLE_HIP are separate backends; enable only one")
endif()
set(METAL_CPP_DIR "" CACHE PATH "metal-cpp headers (https://developer.apple.com/metal/cpp/)")
if(NOT EXISTS "${METAL_CPP_DIR}/Metal/Metal.hpp")
  message(FATAL_ERROR "MAYA_KERNELS_METAL needs -DMETAL_CPP_DIR=<metal-cpp>")
endif()

set(_qfn_metal ${PROJECT_SOURCE_DIR}/engines/qfn/metal)
# the device runtime, and the CUDA names over it (metal_compat, first on the include path)
add_library(maya_metal_runtime STATIC ${_qfn_metal}/src/gpu/runtime.cpp ${PROJECT_SOURCE_DIR}/runtime/mem/src/backend_cuda.cpp)
target_include_directories(maya_metal_runtime BEFORE PUBLIC ${_qfn_metal}/include/metal_compat ${_qfn_metal}/include
                           ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/runtime/mem/include ${PROJECT_SOURCE_DIR}/runtime/mem)
target_include_directories(maya_metal_runtime SYSTEM PUBLIC ${METAL_CPP_DIR})
target_compile_definitions(maya_metal_runtime PUBLIC SAGUARO_GPU_METAL=1)
target_link_libraries(maya_metal_runtime PUBLIC "-framework Metal" "-framework Foundation" "-framework QuartzCore")

set(_maya_gpu_runtime_target maya_metal_runtime)   # (what the families' GPU tests link)

add_library(maya_kernels_metal STATIC ${PROJECT_SOURCE_DIR}/src/kernels/metal/glimmer_linear.cpp
                                      ${PROJECT_SOURCE_DIR}/src/kernels/metal/glimmer_attn.cpp)
# kernel-names-143: Metal is a GPU backend - declare maya::kernels::* directly
# (the CPU library's define loses when this one is present).
target_compile_definitions(maya_kernels_metal PUBLIC MAYA_KERNELS_GPU_IMPL=1)
target_link_libraries(maya_kernels_metal PUBLIC maya_metal_runtime)

if(MAYA_BUILD_TESTS)
  enable_testing()
  add_executable(glimmer_linear_metal_test ${PROJECT_SOURCE_DIR}/src/kernels/metal/glimmer_linear_metal_test.cpp)
  target_link_libraries(glimmer_linear_metal_test PRIVATE maya_kernels_metal)
  add_test(NAME glimmer_linear_metal_compile COMMAND glimmer_linear_metal_test --compile)   # (runs nothing on the GPU)
  add_test(NAME glimmer_linear_metal_test COMMAND glimmer_linear_metal_test)
  # (the family's Metal attention, built here until models/glimmer switches to Metal as a whole)
  add_executable(glm_attn_metal_test ${PROJECT_SOURCE_DIR}/models/glimmer/tests/glm_attn_metal_test.cpp
                 ${PROJECT_SOURCE_DIR}/models/glimmer/tests/glm_attn_metal_ref.cpp
                 ${PROJECT_SOURCE_DIR}/models/glimmer/kernels/glm_attn_metal.cpp
                 ${PROJECT_SOURCE_DIR}/models/glimmer/kernels/glm_read_metal.cpp)
  target_include_directories(glm_attn_metal_test PRIVATE ${PROJECT_SOURCE_DIR}/models)
  target_link_libraries(glm_attn_metal_test PRIVATE maya_kernels_metal)
  add_executable(glm_read_metal_test ${PROJECT_SOURCE_DIR}/models/glimmer/tests/glm_read_metal_test.cpp
                 ${PROJECT_SOURCE_DIR}/models/glimmer/kernels/glm_attn_metal.cpp
                 ${PROJECT_SOURCE_DIR}/models/glimmer/kernels/glm_read_metal.cpp)
  target_include_directories(glm_read_metal_test PRIVATE ${PROJECT_SOURCE_DIR}/models)
  target_link_libraries(glm_read_metal_test PRIVATE maya_kernels_metal)
  add_test(NAME glm_read_metal_test COMMAND glm_read_metal_test)
  add_executable(glm_head_metal_test ${PROJECT_SOURCE_DIR}/models/glimmer/tests/glm_head_metal_test.cpp
                 ${PROJECT_SOURCE_DIR}/models/glimmer/kernels/head_metal.cpp)
  target_include_directories(glm_head_metal_test PRIVATE ${PROJECT_SOURCE_DIR}/models)
  target_link_libraries(glm_head_metal_test PRIVATE maya_kernels_metal)
  add_test(NAME glm_head_metal_test COMMAND glm_head_metal_test)
  # (the family's Metal drafter, built here until models/glimmer switches to Metal as a whole)
  add_library(glm_drafter_cpu_ref OBJECT ${PROJECT_SOURCE_DIR}/models/glimmer/tests/glm_dflash2_metal_ref.cpp
              ${PROJECT_SOURCE_DIR}/models/glimmer/kernels/dflash2_cpu.cpp ${PROJECT_SOURCE_DIR}/models/glimmer/kernels/head_cpu.cpp
              ${PROJECT_SOURCE_DIR}/src/kernels/cpu/glimmer_linear.cpp)
  # kernel-names-143: the CPU reference's glimmer_linear.cpp defines
  # maya_cpu::kernels::cpu::*; the CPU_IMPL define makes the headers declare
  # exactly that (with forwarders) under the maya -> maya_cpu rename.
  target_compile_definitions(glm_drafter_cpu_ref PRIVATE maya=maya_cpu glimmer=glimmer_cpu MAYA_KERNELS_CPU_IMPL=1)
  target_include_directories(glm_drafter_cpu_ref PRIVATE ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/include)
  add_executable(glm_dflash2_metal_test ${PROJECT_SOURCE_DIR}/models/glimmer/tests/glm_dflash2_metal_test.cpp
                 $<TARGET_OBJECTS:glm_drafter_cpu_ref>
                 ${PROJECT_SOURCE_DIR}/models/glimmer/kernels/dflash2_metal.cpp
                 ${PROJECT_SOURCE_DIR}/models/glimmer/kernels/head_metal.cpp)
  target_include_directories(glm_dflash2_metal_test PRIVATE ${PROJECT_SOURCE_DIR}/models)
  target_link_libraries(glm_dflash2_metal_test PRIVATE maya_kernels_metal)
  add_test(NAME glm_dflash2_metal_test COMMAND glm_dflash2_metal_test)
  add_test(NAME glm_attn_metal_compile COMMAND glm_attn_metal_test --compile)
  add_test(NAME glm_attn_metal_test COMMAND glm_attn_metal_test)
endif()
