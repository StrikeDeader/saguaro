# models/ds4/CMakeLists.txt - the DS4 family (DeepSeek-V4.1-Flash + ERNIE-5.5's engine; PLAN-p7-ds4-port-1
# unit 1): the ARCH 3 declaration (ds4_spec.hpp - pure), the Model implementation over today's engine
# (ds4_runtime.cpp) and the registration (register.cpp). The runtime Model and the registration compile
# into maya-ds4 - the root CMakeLists adds them there (target_sources), since the Model implementation
# needs the engine's objects. What is here: the family's two CPU tests (the declaration's arithmetic +
# the Ledger route), no GPU, no engine.
if(MAYA_BUILD_TESTS)
  # the declaration: the state parts, the caps, the compiled answer_reserve, the KV arithmetic (the
  # engine's ds4_kernels.cuh:33 rows re-derived), the pack's ds4.txt parser - synthetic geometry + a
  # fixture ds4.txt (no GPU, no engine, no pack)
  add_executable(ds4_spec_test tests/ds4_spec_test.cpp)
  # the declaration's headers reach the runtime's seats through saguaro/model/model.hpp (the planner's
  # verdict, the exec plan, the sampler's window type) - the include seats the runtime targets carry
  target_include_directories(ds4_spec_test PRIVATE ${PROJECT_SOURCE_DIR}/models
                           ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/runtime/mem/include
                           ${PROJECT_SOURCE_DIR}/runtime/exec/include ${PROJECT_SOURCE_DIR}/runtime/sample/include)
  target_link_libraries(ds4_spec_test PRIVATE maya_warnings)
  add_test(NAME ds4_spec_test COMMAND ds4_spec_test)

  # the Ledger route (src/ds4/ds4_mem_route.hpp): the record/un-record pairing against the Ledger
  # (the owner rows, the per-slot backed bytes, the ambient scope's tag) - no GPU, no engine (the fake
  # is the route's own refusing backend; the pointers are integers, never touched)
  add_executable(ds4_mem_route_test tests/ds4_mem_route_test.cpp)
  target_include_directories(ds4_mem_route_test PRIVATE ${PROJECT_SOURCE_DIR}/src/ds4
                           ${PROJECT_SOURCE_DIR}/runtime/mem/include ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(ds4_mem_route_test PRIVATE maya_warnings)
  add_test(NAME ds4_mem_route_test COMMAND ds4_mem_route_test)

  # the `ds4-describe` CLI (PLAN-p7-ds4-port-2 unit 2; MANAGER RULING 12-21 Q2): the DS4 ModelSpec's pure
  # describe()/to_json() over a pack's ds4.txt, CPU-only - ARCH 3's `saguaro-<family> --describe <pack>`
  # until the engine binary carries the flag. The engine needs a GPU toolkit to build, so the CLI lands
  # here first (the mem-plan precedent: runtime/mem/src/plan_main.cpp). The same include seats ds4_spec_test
  # carries (the declaration reaches the runtime's seats through saguaro/model/model.hpp); no GPU, no engine.
  add_executable(ds4_describe describe_main.cpp)
  target_include_directories(ds4_describe PRIVATE ${PROJECT_SOURCE_DIR}/models
                           ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/runtime/mem/include
                           ${PROJECT_SOURCE_DIR}/runtime/exec/include ${PROJECT_SOURCE_DIR}/runtime/sample/include)
  target_link_libraries(ds4_describe PRIVATE maya_warnings)
  # the CLI's own end-to-end check: a synthetic pack's ds4.txt -> the ModelSpec JSON (the same fixture the
  # declaration's test writes), asserting the JSON's family / answer_reserve / KV rows and the exit code.
  add_test(NAME ds4_describe_test COMMAND ds4_describe --describe ${PROJECT_SOURCE_DIR}/models/ds4/tests/fixture)
  set_tests_properties(ds4_describe_test PROPERTIES PASS_REGULAR_EXPRESSION "\"family\": \"ds4\"")
endif()