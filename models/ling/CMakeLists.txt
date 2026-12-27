# models/ling/CMakeLists.txt - Ling-3.2-air (bailingmoe3) on the model host: the declaration (ling_spec.hpp), the
# registration, and over ling_engine (src/ling, the root CMakeLists) the Model.  A build without ling_engine declares
# and plans; its bind() refuses by name.
set(_ling_inc ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/src/ling ${PROJECT_SOURCE_DIR}/include
              ${PROJECT_SOURCE_DIR}/runtime/mem/include ${PROJECT_SOURCE_DIR}/runtime/exec/include
              ${PROJECT_SOURCE_DIR}/runtime/sample/include)
add_library(ling_model STATIC register.cpp)
target_include_directories(ling_model PRIVATE ${_ling_inc} INTERFACE ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(ling_model PRIVATE maya_warnings)
if(TARGET ling_engine)
  target_sources(ling_model PRIVATE ling_host.cu)
  target_compile_definitions(ling_model PRIVATE LING_HOST_ENGINE=1)
  target_link_libraries(ling_model PRIVATE ling_engine)
  if(MAYA_ENABLE_HIP)   # (the root's HIP GLOB covers src/ bench/ tests/ only)
    set_source_files_properties(ling_host.cu PROPERTIES LANGUAGE HIP)
    target_link_libraries(ling_model PRIVATE maya_hip_runtime)
  endif()
  get_target_property(_ling_cuda_archs ling_engine CUDA_ARCHITECTURES)
  if(_ling_cuda_archs)
    set_target_properties(ling_model PROPERTIES CUDA_ARCHITECTURES "${_ling_cuda_archs}")
  endif()
endif()

if(MAYA_BUILD_TESTS)
  # a made-up GGUF (headers and a few KB of rows): the geometry, the parts, the placement, the plan, the refusals; the
  # parts through the conversation store (grow, checkpoint, park, save, load)
  add_executable(ling_spec_test tests/ling_spec_test.cpp register.cpp ${PROJECT_SOURCE_DIR}/runtime/conv/src/store.cpp
                                ${PROJECT_SOURCE_DIR}/runtime/conv/src/session_io.cpp ${PROJECT_SOURCE_DIR}/runtime/conv/src/session_log.cpp
                                ${PROJECT_SOURCE_DIR}/runtime/mem/src/part_memory_host.cpp)
  target_include_directories(ling_spec_test PRIVATE ${_ling_inc} ${PROJECT_SOURCE_DIR}/runtime/conv/include)
  find_package(Threads REQUIRED)
  target_link_libraries(ling_spec_test PRIVATE Threads::Threads)
  add_test(NAME ling_spec_test COMMAND ling_spec_test)
endif()
