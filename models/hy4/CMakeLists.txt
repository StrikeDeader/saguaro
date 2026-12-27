# models/hy4/CMakeLists.txt - Hy4-Flash on the model host (docs/design/HY4-ON-HOST.md): the declaration on every build,
# the engine's own objects (target maya-hy4, without its main) on a GPU build with SAGUARO_HOST_HY4=ON.
add_library(hy4_model STATIC hy4_family.cpp)
# (src/hy4 for the pack's reader and the state's shape, src/mm3 + src/ds4 for the OS helpers it includes)
set(_hy4_family_inc ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src/hy4
                    ${PROJECT_SOURCE_DIR}/src/mm3 ${PROJECT_SOURCE_DIR}/src/ds4)
target_include_directories(hy4_model PRIVATE ${_hy4_family_inc})
target_link_libraries(hy4_model PUBLIC maya_artifact maya_sample maya_mem_planner maya_exec_choose PRIVATE maya_warnings)
if(TARGET maya-hy4 AND SAGUARO_HOST_HY4)
  target_compile_definitions(hy4_model PRIVATE HY4_FAMILY_ENGINE=1)
  target_sources(hy4_model PRIVATE $<FILTER:$<TARGET_OBJECTS:maya-hy4>,EXCLUDE,hy4_main>)
  target_link_libraries(hy4_model PUBLIC $<TARGET_PROPERTY:maya-hy4,LINK_LIBRARIES>)
endif()

if(MAYA_BUILD_TESTS)
  add_executable(hy4_spec_test tests/hy4_spec_test.cpp hy4_family.cpp ${PROJECT_SOURCE_DIR}/runtime/conv/src/store.cpp
                               ${PROJECT_SOURCE_DIR}/runtime/conv/src/session_io.cpp ${PROJECT_SOURCE_DIR}/runtime/conv/src/session_log.cpp
                               ${PROJECT_SOURCE_DIR}/runtime/mem/src/part_memory_host.cpp)
  target_include_directories(hy4_spec_test PRIVATE ${_hy4_family_inc} ${PROJECT_SOURCE_DIR}/runtime/conv/include)
  target_link_libraries(hy4_spec_test PRIVATE maya_artifact maya_sample maya_mem_planner maya_exec_choose
                                              Threads::Threads maya_warnings)
  add_test(NAME hy4_spec_test COMMAND hy4_spec_test)
endif()
if(TARGET maya-hy4 AND SAGUARO_HOST_HY4)
  # the card test (a GPU and a packed model; run by hand: REPORT-hy4-host-143.md), today's engine against the host path
  add_executable(hy4_host_check EXCLUDE_FROM_ALL tests/hy4_host_check.cpp ${PROJECT_SOURCE_DIR}/runtime/conv/src/store.cpp
                                ${PROJECT_SOURCE_DIR}/runtime/conv/src/session_io.cpp ${PROJECT_SOURCE_DIR}/runtime/conv/src/session_log.cpp
                                ${PROJECT_SOURCE_DIR}/runtime/mem/src/part_memory_host.cpp
                                ${PROJECT_SOURCE_DIR}/runtime/mem/src/part_memory_device.cpp
                                ${PROJECT_SOURCE_DIR}/runtime/mem/src/backend_cuda.cpp)
  target_include_directories(hy4_host_check PRIVATE ${_hy4_family_inc} ${PROJECT_SOURCE_DIR}/runtime/conv/include
                                                    ${_maya_gpu_include_directories})
  target_link_libraries(hy4_host_check PRIVATE hy4_model Threads::Threads maya_warnings)
  if(MAYA_ENABLE_HIP)
    target_link_libraries(hy4_host_check PRIVATE maya_hip_runtime)
  endif()
endif()
