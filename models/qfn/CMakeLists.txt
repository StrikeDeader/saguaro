# models/qfn/CMakeLists.txt - the QFN family (engines/qfn's two shapes, Qwen3.8-Flash-Next and
# Qwen4-35B-A3B; PLAN-p4-qfn-model-1 part 1): the ARCH 3 declaration (qfn_spec.hpp - pure, header-only:
# the engine's own geometry reader + the eight state parts in the runtime's form), the Model seat over
# the engine (qfn_model.cpp behind SAGUARO_QFN_HOST=1; the engine itself behind qfn_host.hpp) and the registration (register.cpp). The qfn_model library links into saguaro-model (the root
# CMakeLists' target_link_libraries; it is CPU code - the declaration and the seat touch no device, so
# the family declares, plans and registers on every build). What is here: the declaration's CPU test,
# no GPU, no engine.
add_library(qfn_model STATIC qfn_model.cpp qfn_host.cpp qfn_tower.cpp register.cpp)
# the family's headers seat each other as "qfn/..." (the nemochonk pattern: models/ is an include root);
# the declaration reaches the engine's geometry reader (engines/qfn/include) and the runtime's seats
# through saguaro/model/model.hpp (the planner's verdict, the exec plan, the sampler's window type) -
# the include seats the runtime targets carry (the ds4_spec_test pattern)
target_include_directories(qfn_model PUBLIC ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/include
                                             ${PROJECT_SOURCE_DIR}/engines/qfn/include
                                             ${PROJECT_SOURCE_DIR}/runtime/mem/include
                                             ${PROJECT_SOURCE_DIR}/runtime/exec/include
                                             ${PROJECT_SOURCE_DIR}/runtime/sample/include)
target_include_directories(qfn_model PRIVATE ${PROJECT_SOURCE_DIR}/src   # strata_fmt/sf_json.h
                                             ${PROJECT_SOURCE_DIR}/runtime/sched/include)   # img1.hpp
target_link_libraries(qfn_model PRIVATE glimmer_vision)   # (the external reader's process: glm_proc.hpp)
target_link_libraries(qfn_model PRIVATE maya_warnings)

if(MAYA_BUILD_TESTS)
  # the declaration: the eight state parts (the design's rule 2 names and order, the session's figures
  # for both shapes - Qwen4-35B-A3B and Flash-Next - pinned as explicit constants), the caps, the
  # compiled answer_reserve (the table's qfn row), the describe()/describe_config() totality (the empty
  # spec on a pack that will not read; the drafter off drops mtp_kv) - synthetic geometry, no GPU, no
  # engine, no pack file (the metal_state_test pattern for a pure declaration)
  add_executable(qfn_spec_test tests/qfn_spec_test.cpp)
  target_include_directories(qfn_spec_test PRIVATE ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/include
                                                   ${PROJECT_SOURCE_DIR}/engines/qfn/include
                                                   ${PROJECT_SOURCE_DIR}/runtime/mem/include
                                                   ${PROJECT_SOURCE_DIR}/runtime/exec/include
                                                   ${PROJECT_SOURCE_DIR}/runtime/sample/include)
  target_link_libraries(qfn_spec_test PRIVATE maya_warnings)
  add_test(NAME qfn_spec_test COMMAND qfn_spec_test)

  # the Model over a fake engine: the switch, the refusals, the reads and steps, the sizes from a GGUF header
  add_executable(qfn_engine_test tests/qfn_engine_test.cpp)
  target_link_libraries(qfn_engine_test PRIVATE qfn_model maya_warnings)
  add_test(NAME qfn_engine_test COMMAND qfn_engine_test)

  # the store unit's CPU half (qfn-mu6b-2 step 2): the family's eight declared state parts driven end to end
  # through runtime/conv's Store - create -> ensure_cells -> feed -> write -> checkpoint -> restore -> park ->
  # make_resident -> save -> a NEW store load_dir -> make_resident -> every part byte-identical (the G4 gate's
  # CPU proof), plus the file identity and the Tier::both window slide/unslide.  The store's two self-contained
  # seats (store.cpp, the host part memory) compile into the target directly (the mem_reconcile_test pattern -
  # saguaro_host, which carries them, is defined below this subdirectory); no device, no engine, no pack file.
  add_executable(qfn_store_test tests/qfn_store_test.cpp ${PROJECT_SOURCE_DIR}/runtime/conv/src/store.cpp
                 ${PROJECT_SOURCE_DIR}/runtime/conv/src/session_io.cpp ${PROJECT_SOURCE_DIR}/runtime/conv/src/session_log.cpp
                 ${PROJECT_SOURCE_DIR}/runtime/mem/src/part_memory_host.cpp)
  target_include_directories(qfn_store_test PRIVATE ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/include
                                                     ${PROJECT_SOURCE_DIR}/engines/qfn/include
                                                     ${PROJECT_SOURCE_DIR}/runtime/mem/include
                                                     ${PROJECT_SOURCE_DIR}/runtime/exec/include
                                                     ${PROJECT_SOURCE_DIR}/runtime/sample/include
                                                     ${PROJECT_SOURCE_DIR}/runtime/conv/include)
  target_link_libraries(qfn_store_test PRIVATE Threads::Threads maya_warnings)
  add_test(NAME qfn_store_test COMMAND qfn_store_test)
endif()
