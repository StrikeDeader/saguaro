# models/mm3 - MiniMax-M3.1-Flash on the model host (docs/design/MM3-ON-HOST.md): plain C++ over the engine's headers
# without a GPU include; the engine itself is the root's mm3_engine, linked where that is built.
add_library(mm3_model STATIC mm3_runtime.cpp register.cpp)
target_include_directories(mm3_model PUBLIC ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/include
                                             ${PROJECT_SOURCE_DIR}/runtime/mem/include
                                             ${PROJECT_SOURCE_DIR}/runtime/exec/include
                                             ${PROJECT_SOURCE_DIR}/runtime/sample/include
                                      PRIVATE ${PROJECT_SOURCE_DIR}/src/mm3)
target_link_libraries(mm3_model PRIVATE maya_warnings)
if(TARGET mm3_engine)
  target_compile_definitions(mm3_model PRIVATE SAGUARO_MM3_ENGINE=1)
  target_link_libraries(mm3_model PUBLIC mm3_engine)
endif()

if(MAYA_BUILD_TESTS)
  # a made-up small pack: the declaration, the placement, the state parts as the engine's per-layer caches, and a chat
  # through the runtime's store with a K/V window
  add_executable(mm3_spec_test tests/mm3_spec_test.cpp ${PROJECT_SOURCE_DIR}/runtime/conv/src/store.cpp
                 ${PROJECT_SOURCE_DIR}/runtime/conv/src/session_io.cpp ${PROJECT_SOURCE_DIR}/runtime/conv/src/session_log.cpp
                 ${PROJECT_SOURCE_DIR}/runtime/mem/src/part_memory_host.cpp)
  target_include_directories(mm3_spec_test PRIVATE ${PROJECT_SOURCE_DIR}/src/mm3 ${PROJECT_SOURCE_DIR}/runtime/conv/include)
  target_link_libraries(mm3_spec_test PRIVATE mm3_model Threads::Threads maya_warnings)
  add_test(NAME mm3_spec_test COMMAND mm3_spec_test)
endif()
