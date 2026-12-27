# models/ik2/CMakeLists.txt - Inkling 2 on the model host (docs/design/IK2-ON-HOST.md): the declaration and the Model
# over today's engine. ik2_engine (the root CMakeLists, CUDA and HIP builds) is src/ik2's engine built as a library;
# without it the family declares and plans, and bind() refuses.
add_library(ik2_model STATIC ik2_model.cpp ik2_state.cpp ik2_experts.cpp)
if(APPLE)   # (for "src/ik2/..." alone: on a file system that ignores case, <version> would be the VERSION file)
  target_compile_options(ik2_model PUBLIC "SHELL:-iquote ${PROJECT_SOURCE_DIR}")
else()
  target_include_directories(ik2_model PUBLIC ${PROJECT_SOURCE_DIR})
endif()
target_include_directories(ik2_model PUBLIC ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/include
                                            ${PROJECT_SOURCE_DIR}/runtime/mem/include ${PROJECT_SOURCE_DIR}/runtime/exec/include
                                            ${PROJECT_SOURCE_DIR}/runtime/sample/include)
target_link_libraries(ik2_model PUBLIC saguaro_artifact saguaro_experts_tier PRIVATE maya_warnings)
if(TARGET ik2_engine)
  target_compile_definitions(ik2_model PUBLIC IK2_MODEL_ENGINE=1)
  target_link_libraries(ik2_model PUBLIC ik2_engine)
endif()

if(MAYA_BUILD_TESTS AND NOT WIN32)
  # the geometry, the parts, the visits' addresses, the placement and the refusals over a synthetic GGUF: no GPU
  add_executable(ik2_host_test tests/ik2_host_test.cpp)
  target_link_libraries(ik2_host_test PRIVATE ik2_model maya_warnings)
  add_test(NAME ik2_host_test COMMAND ik2_host_test)
  # a conversation's save and restore through the host's store, in host memory
  add_executable(ik2_store_test tests/ik2_store_test.cpp ${PROJECT_SOURCE_DIR}/runtime/conv/src/store.cpp
                 ${PROJECT_SOURCE_DIR}/runtime/conv/src/session_io.cpp ${PROJECT_SOURCE_DIR}/runtime/conv/src/session_log.cpp ${PROJECT_SOURCE_DIR}/runtime/mem/src/part_memory_host.cpp)
  target_include_directories(ik2_store_test PRIVATE ${PROJECT_SOURCE_DIR}/runtime/conv/include)
  target_link_libraries(ik2_store_test PRIVATE ik2_model Threads::Threads maya_warnings)
  add_test(NAME ik2_store_test COMMAND ik2_store_test)
  # the hosted engine's calls: one that throws ends in an error, a read's stop flag
  add_executable(ik2_hosted_call_test tests/ik2_hosted_call_test.cpp)
  target_link_libraries(ik2_hosted_call_test PRIVATE Threads::Threads maya_warnings)
  add_test(NAME ik2_hosted_call_test COMMAND ik2_hosted_call_test)
  if(TARGET ik2_engine)   # (a card check, run by hand: REPORT-ik2-host-143.md)
    add_executable(ik2_card_test tests/ik2_card_test.cpp)
    target_link_libraries(ik2_card_test PRIVATE ik2_model ${_maya_gpu_runtime_target} maya_warnings)
  endif()
endif()
