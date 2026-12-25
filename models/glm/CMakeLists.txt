# models/glm/CMakeLists.txt - the GLM family (glm5-next's engine; PLAN-p7-glm-port-1 unit 1): the ARCH 3
# declaration (glm_spec.hpp - pure), the Model implementation over today's engine (glm_runtime.cpp) and the
# registration (register.cpp). The runtime Model and the registration compile into maya (the GLM engine's
# target - the root CMakeLists adds them there via target_sources, since the Model implementation needs the
# engine's objects). What is here: the family's two CPU tests (the declaration's arithmetic + the Ledger
# route), no GPU, no engine.
if(MAYA_BUILD_TESTS)
  # the declaration: the state parts, the caps, the compiled answer_reserve, the KV arithmetic (the engine's
  # kv_row_bytes / lat8_rec_bytes / the pool's rows re-derived), the GGUF geometry (fill_geometry + a fixture
  # GGUF) - synthetic geometry + a fixture header (no GPU, no engine, no pack)
  add_executable(glm_spec_test tests/glm_spec_test.cpp)
  # the declaration's headers reach the runtime's seats through saguaro/model/model.hpp (the planner's
  # verdict, the exec plan, the sampler's window type) - the include seats the runtime targets carry
  target_include_directories(glm_spec_test PRIVATE ${PROJECT_SOURCE_DIR}/models
                           ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/runtime/mem/include
                           ${PROJECT_SOURCE_DIR}/runtime/exec/include ${PROJECT_SOURCE_DIR}/runtime/sample/include)
  target_link_libraries(glm_spec_test PRIVATE maya_warnings)
  add_test(NAME glm_spec_test COMMAND glm_spec_test)

  # the Ledger route (src/core/glm_mem_route.hpp): the record/un-record pairing against the Ledger
  # (the owner rows, the per-slot backed bytes, the ambient scope's tag) - no GPU, no engine (the fake
  # is the route's own refusing backend; the pointers are integers, never touched)
  add_executable(glm_mem_route_test tests/glm_mem_route_test.cpp)
  target_include_directories(glm_mem_route_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core
                           ${PROJECT_SOURCE_DIR}/runtime/mem/include ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(glm_mem_route_test PRIVATE maya_warnings)
  add_test(NAME glm_mem_route_test COMMAND glm_mem_route_test)
endif()