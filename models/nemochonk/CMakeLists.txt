# NemoChonk (Mistral 5 Nano) family. N0.1: the reference fixtures every N0 kernel test reads.
add_library(nemochonk_ref INTERFACE)
target_include_directories(nemochonk_ref INTERFACE ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(nemochonk_ref INTERFACE maya_artifact)
target_compile_definitions(nemochonk_ref INTERFACE NEMOCHONK_FIXTURE_DIR="${PROJECT_BINARY_DIR}/nemochonk-fixtures")

# N0.2: the loader + describe() + --describe CLI. The library is the header under loader/ (reachable
# through nemochonk_ref's include path, like ref/fixture.hpp); this is the family's one executable.
add_executable(nemochonk_describe loader/describe_main.cpp)
target_link_libraries(nemochonk_describe PRIVATE nemochonk_ref)
# N0.3 + N0.4 + N0.5 + N0.9: the family's kernel library - one API per component (kernels/gdp.hpp's GDP step,
# kernels/gdp_chunk.hpp's chunked WY prefill; kernels/dsa.hpp's DSA indexer; kernels/mm.hpp's matmuls,
# squared-ReLU dense FFN and FP32 head logits; kernels/hc.hpp's wide residual read / write), one
# implementation per build: the CPU backends (kernels/*_cpu.cpp, what the parity tests run) or the CUDA/HIP
# single sources (kernels/*.cu). The backend macro tells the header's gdp_chunk_tile_max() (and the tests
# that read it) which tiers this build has - PUBLIC so a test reads the library's own answer.
# DSA keeps its arithmetic inline in kernels/dsa.hpp (host and device alike) and its host side in
# kernels/dsa.cpp on every build; kernels/dsa.cu (the kernels over that core) and kernels/dsa_launch.cu (the
# one file that spells the launch syntax) join only with a backend on.  N0.6 adds the MQA library the same
# way (kernels/mqa.hpp's core, kernels/mqa.cpp the host side, kernels/mqa.cu + kernels/mqa_launch.cu the
# device half).  The mm library takes the same split (kernels/mm.cu the kernels over the shared
# mm_body.inc, kernels/mm_launch.cu the launch syntax's one home), as the family's off-card device test
# (tests/device) needs of the kernels it drives.
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  set(NEMOCHONK_KERNELS_GPU_SRC kernels/gdp.cu kernels/gdp_scan.cu kernels/read_attn.cu kernels/step_tab.cu kernels/gdp_chunk.cu kernels/mm.cu kernels/mm_launch.cu
                                kernels/hc.cu kernels/dsa.cu kernels/dsa_launch.cu kernels/mqa.cu
                                kernels/mqa_launch.cu)
  set(NEMOCHONK_KERNELS_SRC ${NEMOCHONK_KERNELS_GPU_SRC} kernels/dsa.cpp kernels/mqa.cpp)
else()
  set(NEMOCHONK_KERNELS_SRC kernels/gdp_cpu.cpp kernels/gdp_chunk_cpu.cpp kernels/mm_cpu.cpp kernels/hc_cpu.cpp
                            kernels/dsa.cpp kernels/mqa.cpp)
endif()
add_library(nemochonk_kernels STATIC ${NEMOCHONK_KERNELS_SRC})
target_include_directories(nemochonk_kernels PUBLIC ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(nemochonk_kernels PRIVATE maya_warnings)
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)   # cudart, or HIP's runtime + hip_compat's cuda_runtime.h
  target_link_libraries(nemochonk_kernels PRIVATE ${_maya_gpu_runtime_target})
endif()
if(MAYA_ENABLE_CUDA)
  target_compile_definitions(nemochonk_kernels PUBLIC NEMOCHONK_BACKEND_CUDA=1)
elseif(MAYA_ENABLE_HIP)
  target_compile_definitions(nemochonk_kernels PUBLIC NEMOCHONK_BACKEND_HIP=1)
  # the root's HIP GLOB covers src/ bench/ tests/ only; the family's sources name their own language, and
  # maya_hip_runtime brings the compat cuda_runtime.h (-include) and the HIP runtime
  set_source_files_properties(${NEMOCHONK_KERNELS_GPU_SRC} PROPERTIES LANGUAGE HIP)
  target_link_libraries(nemochonk_kernels PRIVATE maya_hip_runtime)
else()
  target_compile_definitions(nemochonk_kernels PUBLIC NEMOCHONK_BACKEND_CPU=1)
endif()

# N0.7: the family's MoE library - the CPU core is the header nemochonk/moe/moe.hpp; moe_buffers.cpp is the
# device buffer plan (empty without a backend), moe_gpu.cu the kernels.  One target, as the plan binds.
# N0.8: moe_cpu_lane.cpp the CPU lane - the RAM experts' rows on the x86 tiers (moe_lane_kern.inc one
# body per tier), bit-identical across tiers and to the core for MXFP4; the Q8_K-activation types take
# QFN's vector rows (nc-lane-vector-142, see moe_cpu_lane.hpp) - the shared AVX1 include
# (include/saguaro/kernels/cpu/iq_avx1_kern.inc) and engines/qfn's iq / kq kernel TUs below, the same
# files engines/qfn/CMakeLists.txt compiles for strata_kernels_cpu, per-file ISA flags as there.
# third_party/ggml: the block layouts and codebook grids (llama.cpp MIT) the core and the kernels read.
add_library(nemochonk_moe STATIC moe/moe_buffers.cpp moe/moe_cpu_lane.cpp)
target_include_directories(nemochonk_moe PUBLIC ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/third_party/ggml
                                                ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/engines/qfn/include)
target_link_libraries(nemochonk_moe PUBLIC maya_warnings saguaro_experts_tier)
# the QFN vector rows (x86, GCC / Clang: their per-function / per-file ISA spellings).  MSVC / other
# hosts compile none of them and the lane takes the scalar rows (moe_cpu_lane.cpp's NL_VECTOR guard).
# iq_avx2.cpp's VNNI forms are off (SAGUARO_AVXVNNI=0: the plain, non-VNNI forms - the same bits
# as the plain iq256_rows, not the ggml-order iq256x_rows; the vector rows are within the test's
# q8k_close bound, not bit-for-bit); iq256_variant()'s gather probes are provided by moe_cpu_lane.cpp
# (expert_layout.cpp itself is not compiled here - its other entry points pull hadamard / q2_0 /
# act_quant TUs).  The AVX-512 TU takes -ffp-contract=off as a conservative lane choice (engines/qfn's
# strata_kernels_cpu build does not set it): no mul+add in that TU contracts into an FMA.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64|i.86" AND CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
  set(NEMOCHONK_QFN_CPU ${PROJECT_SOURCE_DIR}/engines/qfn/src/kernels/cpu/iq_avx2.cpp
                        ${PROJECT_SOURCE_DIR}/engines/qfn/src/kernels/cpu/iq_avx512.cpp
                        ${PROJECT_SOURCE_DIR}/engines/qfn/src/kernels/cpu/kq_avx2.cpp
                        ${PROJECT_SOURCE_DIR}/engines/qfn/src/kernels/cpu/kq_avx1.cpp)
  target_sources(nemochonk_moe PRIVATE ${NEMOCHONK_QFN_CPU})
  set_source_files_properties(${PROJECT_SOURCE_DIR}/engines/qfn/src/kernels/cpu/iq_avx2.cpp PROPERTIES
                              COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(${PROJECT_SOURCE_DIR}/engines/qfn/src/kernels/cpu/iq_avx512.cpp PROPERTIES
                              COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx512vpopcntdq;-mbmi2;-mf16c;-mfma;-ffp-contract=off")
  set_source_files_properties(${PROJECT_SOURCE_DIR}/engines/qfn/src/kernels/cpu/kq_avx2.cpp PROPERTIES
                              COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(${PROJECT_SOURCE_DIR}/engines/qfn/src/kernels/cpu/kq_avx1.cpp PROPERTIES
                              COMPILE_OPTIONS "-msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c")
  # saguaro-model also links QFN's own build of these files (VNNI on): the same names would be merged into one
  set_property(SOURCE moe/moe_cpu_lane.cpp ${NEMOCHONK_QFN_CPU} APPEND PROPERTY COMPILE_DEFINITIONS
               strata=strata_nemochonk ggml_table_f32_f16=ggml_table_f32_f16_nemochonk)
  set_property(SOURCE ${PROJECT_SOURCE_DIR}/engines/qfn/src/kernels/cpu/iq_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS
               SAGUARO_AVXVNNI=0)
endif()
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  target_compile_definitions(nemochonk_moe PUBLIC NEMOCHONK_MOE_GPU=1)
  target_sources(nemochonk_moe PRIVATE moe/moe_gpu.cu)
  target_include_directories(nemochonk_moe PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(nemochonk_moe PRIVATE ${_maya_gpu_runtime_target})
  if(MAYA_ENABLE_HIP)   # (the root's HIP GLOB covers src/ bench/ tests/ only)
    set_source_files_properties(moe/moe_gpu.cu PROPERTIES LANGUAGE HIP)
  endif()
endif()

# N0.10: the family's MTP head library - mtp/mtp.hpp the API and the inline core (the attention over the picked
# rows, the rms norm), mtp/mtp.cpp the host backend the parity tests run, mtp/mtp.cu the CUDA / HIP single
# source carrying the layer's own device kernels.  It builds on the DSA (kernels/dsa.hpp) and MoE (moe/moe.hpp)
# libraries, so it links them; third_party/ggml for the block layouts the MoE core reads.
add_library(nemochonk_mtp STATIC mtp/mtp.cpp)
target_include_directories(nemochonk_mtp PUBLIC ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/third_party/ggml)
target_link_libraries(nemochonk_mtp PUBLIC nemochonk_kernels nemochonk_moe maya_warnings)
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  target_sources(nemochonk_mtp PRIVATE mtp/mtp.cu)
  target_include_directories(nemochonk_mtp PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(nemochonk_mtp PRIVATE ${_maya_gpu_runtime_target})
  if(MAYA_ENABLE_HIP)   # (the root's HIP GLOB covers src/ bench/ tests/ only)
    set_source_files_properties(mtp/mtp.cu PROPERTIES LANGUAGE HIP)
  endif()
endif()

# N1.1: the family's Model (ARCH 3's plug-in): model/nc_model.cpp the bind / prefill / decode / MTP draft over the
# N0 libraries, model/nc_state.cpp the state parts' layout and views, model/nc_dev.cpp the memory seat,
# model/register.cpp the registry entry; the composite ops one implementation per build - model/nc_ops_cpu.cpp
# (the parity tests' backend) or model/nc_ops_gpu.cu (CUDA / HIP single source).
set(NEMOCHONK_MODEL_SRC model/nc_dev.cpp model/nc_state.cpp model/nc_model.cpp model/nc_experts.cpp model/nc_graph.cpp
                        model/nc_vision.cpp model/register.cpp)
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  list(APPEND NEMOCHONK_MODEL_SRC model/nc_ops_gpu.cu)
else()
  list(APPEND NEMOCHONK_MODEL_SRC model/nc_ops_cpu.cpp)
endif()
add_library(nemochonk_model STATIC ${NEMOCHONK_MODEL_SRC})
target_include_directories(nemochonk_model PUBLIC ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/include
                                                  ${PROJECT_SOURCE_DIR}/third_party/ggml)
target_link_libraries(nemochonk_model PUBLIC nemochonk_mtp nemochonk_kernels nemochonk_moe nemochonk_vision
                                             maya_artifact maya_sample
                                             maya_mem_planner maya_exec_comm maya_warnings)
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  target_compile_definitions(nemochonk_model PUBLIC NEMOCHONK_MODEL_GPU=1)
  target_include_directories(nemochonk_model PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(nemochonk_model PUBLIC ${_maya_gpu_runtime_target})
  # PLAN-nc-ud-fast-routes: the native MMVQ family (src/kernels/cuda/native_mmvq.cu - the kernels
  # nc_ops_gpu.cu's dense route lands on; the glimmer_kernels link's shape, models/glimmer/
  # CMakeLists.txt)
  target_link_libraries(nemochonk_model PUBLIC maya_kernels)
  if(MAYA_ENABLE_HIP)   # (the root's HIP GLOB covers src/ bench/ tests/ only)
    set_source_files_properties(model/nc_ops_gpu.cu PROPERTIES LANGUAGE HIP)
    target_link_libraries(nemochonk_model PRIVATE maya_hip_runtime)
  endif()
  if(TARGET maya_mmq AND MAYA_ENABLE_CUDA)   # QFN's prompt MMQ (llama.cpp mmq.cuh, int8 tensor cores) for the Q8_0 rows
    target_link_libraries(nemochonk_model PRIVATE maya_mmq)
    target_compile_definitions(nemochonk_model PRIVATE NEMOCHONK_MMQ=1)
  endif()
  if(TARGET maya_mmq AND MAYA_ENABLE_CUDA AND _maya_mmq_glu)   # (the patched copy's tile loaders)
    # the reads' grouped experts over the MMQ tiles (its include paths and flags are the MMQ library's)
    add_library(nemochonk_moe_read STATIC moe/moe_read.cu moe/moe_pick.cu)
    target_include_directories(nemochonk_moe_read PRIVATE ${PROJECT_SOURCE_DIR}/models
                                                          $<TARGET_PROPERTY:maya_mmq,INCLUDE_DIRECTORIES>)
    target_compile_options(nemochonk_moe_read PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
    target_link_libraries(nemochonk_moe_read PUBLIC maya_mmq)
    target_link_libraries(nemochonk_model PRIVATE nemochonk_moe_read)
    target_compile_definitions(nemochonk_model PRIVATE NEMOCHONK_MOE_READ=1)
  endif()
endif()

# the Model alone on one conversation - the owed card checks' entry (G1 / G2's logits / the 32K smoke)
if(MAYA_ENABLE_CUDA)   # null streams are the calling thread's: a step's launches can be recorded (nc_dev.hpp record())
  foreach(_t nemochonk_kernels nemochonk_moe nemochonk_mtp nemochonk_model)
    target_compile_options(${_t} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread>)
    target_compile_definitions(${_t} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:CUDA_API_PER_THREAD_DEFAULT_STREAM>)
  endforeach()
endif()
add_executable(nemochonk_model_run model/run_main.cpp)
target_link_libraries(nemochonk_model_run PRIVATE nemochonk_model)
add_executable(nemochonk_speed_ab EXCLUDE_FROM_ALL tests/speed_ab_main.cpp)
target_link_libraries(nemochonk_speed_ab PRIVATE nemochonk_model ${CMAKE_DL_LIBS})
target_include_directories(nemochonk_speed_ab PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

if(TARGET nemochonk_moe_read)   # the experts' card paths against the CPU rows, by weight type
  add_executable(nemochonk_moe_read_device_test EXCLUDE_FROM_ALL tests/moe_read_device_test.cpp)
  target_link_libraries(nemochonk_moe_read_device_test PRIVATE nemochonk_model)
endif()

# N1.6: the family's vision tower - the Pixtral encoder and its preprocessing, read from the published mmproj GGUF.
# vision/vit_shared.hpp is the file the two parallel vision jobs (this one and gl1-5-vision) share: the ViT ops that
# are literally the same operation in both towers, kept in one file so the integration can join them (REPORT names
# each item).  vision/pixtral.hpp is the tower's API and geometry, vision/mmproj.hpp reads the file (maya_artifact's
# GGUF reader), vision/img1.hpp reads the picture blob (serve/img1.py's ABI), vision/model_handoff.hpp is the stub
# seam N1.1's Model meets the tower at.  pixtral.cpp is the host backend - the reference, and what the CPU tests run;
# pixtral.cu is the CUDA / HIP single source carrying the same graph over the device (the family's rule: one source,
# one op order, the pointer space following the backend).
add_library(nemochonk_vision STATIC vision/pixtral.cpp)
target_include_directories(nemochonk_vision PUBLIC ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(nemochonk_vision PUBLIC maya_artifact maya_warnings)
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  target_sources(nemochonk_vision PRIVATE vision/pixtral.cu)
  target_include_directories(nemochonk_vision PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(nemochonk_vision PRIVATE ${_maya_gpu_runtime_target})
  if(MAYA_ENABLE_HIP)   # (the root's HIP GLOB covers src/ bench/ tests/ only)
    set_source_files_properties(vision/pixtral.cu PROPERTIES LANGUAGE HIP)
    target_link_libraries(nemochonk_vision PRIVATE maya_hip_runtime)
  endif()
endif()

if(MAYA_BUILD_TESTS)
  # N1.6: the vision tower's CPU test - a synthetic tower, no fixtures, no device: the whole graph against an
  # independent transcription of it, the preprocessing against its own definition, IMG1 against the blob
  # serve/img1.py writes, and the refusals (geometry, weights shapes, sides).
  add_executable(nemochonk_vision_test tests/vision_test.cpp)
  target_link_libraries(nemochonk_vision_test PRIVATE nemochonk_vision)
  add_test(NAME nemochonk_vision_test COMMAND nemochonk_vision_test)
  set_tests_properties(nemochonk_vision_test PROPERTIES LABELS nemochonk)

  # N0.3's kernel tests: the synthetic ones (rollback by update count, the rows dimension, the element
  # ops) need no fixtures; the golden-parity ones read the tiny goldens like nemochonk_ref_test does.
  add_executable(nemochonk_gdp_test tests/gdp_test.cpp)
  target_link_libraries(nemochonk_gdp_test PRIVATE nemochonk_kernels)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    target_link_libraries(nemochonk_gdp_test PRIVATE ${_maya_gpu_runtime_target})
  endif()
  add_test(NAME nemochonk_gdp_test COMMAND nemochonk_gdp_test)
  set_tests_properties(nemochonk_gdp_test PROPERTIES LABELS nemochonk)
  # PLAN-nc-speed-gdp-fused: the fused decode chain's bit-identity test (the plan's unit test) - every
  # fused entry against the plain chain it replaces, byte for byte, on random inputs, with the rows /
  # positions / checkpoint / window dimensions, the declines and the NR2 draft-rollback identity through
  # the fused step's in-kernel slots.  On a CUDA / HIP build the same binary runs the device kernels over
  # host vectors like nemochonk_gdp_test does (NEMOCHONK_SYNC=1 below).
  add_executable(nemochonk_gdp_fused_test tests/gdp_fused_test.cpp)
  target_link_libraries(nemochonk_gdp_fused_test PRIVATE nemochonk_kernels)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    target_link_libraries(nemochonk_gdp_fused_test PRIVATE ${_maya_gpu_runtime_target})
  endif()
  add_test(NAME nemochonk_gdp_fused_test COMMAND nemochonk_gdp_fused_test)
  set_tests_properties(nemochonk_gdp_fused_test PROPERTIES LABELS nemochonk)
  # N0.9's kernel tests: the synthetic ones (the rounding's tie / idempotence rules, the rows
  # dimension, the no-op contracts) need no fixtures; the golden-parity one walks the tiny model's
  # trunk with the library's own kernels and reads the tiny goldens like nemochonk_ref_test does.
  add_executable(nemochonk_dense_test tests/dense_test.cpp)
  target_link_libraries(nemochonk_dense_test PRIVATE nemochonk_kernels)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    target_link_libraries(nemochonk_dense_test PRIVATE ${_maya_gpu_runtime_target})
  endif()
  add_test(NAME nemochonk_dense_test COMMAND nemochonk_dense_test)
  set_tests_properties(nemochonk_dense_test PROPERTIES LABELS nemochonk)

  # N1.x: the mm library's K-quant path (Q4_K / Q5_K / Q6_K - the UD-Q4_K_XL file's dense tensors,
  # PLAN-nc-dense-kquant-gpu) against the pinned ggml's own rows and the MoE library's (no fixtures; the
  # device kernels' half of the same arithmetic is tests/device/mm_device_test.cpp)
  if(TARGET ggml-cpu)
    add_executable(nemochonk_mm_kquant_test tests/mm_kquant_test.cpp)
    target_link_libraries(nemochonk_mm_kquant_test PRIVATE nemochonk_kernels nemochonk_moe ggml-cpu ggml-base
                                                           maya_warnings)
    add_test(NAME nemochonk_mm_kquant_test COMMAND nemochonk_mm_kquant_test)
    set_tests_properties(nemochonk_mm_kquant_test PROPERTIES LABELS nemochonk)
  endif()

  # N0.4's chunked WY prefill tests: the parity one (vs the step kernel, the f64 recurrence, the rows
  # dimension and the chunk boundaries) needs no fixtures; the gate one pins the dispatch rules alone
  # (no device); the fixture one walks the tiny goldens' GDP blocks through the chunk prefill.
  add_executable(nemochonk_gdp_chunk_test tests/gdp_chunk_test.cpp)
  target_link_libraries(nemochonk_gdp_chunk_test PRIVATE nemochonk_kernels)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    target_link_libraries(nemochonk_gdp_chunk_test PRIVATE ${_maya_gpu_runtime_target})
  endif()
  add_test(NAME nemochonk_gdp_chunk_test COMMAND nemochonk_gdp_chunk_test)
  set_tests_properties(nemochonk_gdp_chunk_test PROPERTIES LABELS nemochonk)

  add_executable(nemochonk_gdp_chunk_gate_test tests/gdp_chunk_gate_test.cpp)
  target_link_libraries(nemochonk_gdp_chunk_gate_test PRIVATE nemochonk_kernels)
  add_test(NAME nemochonk_gdp_chunk_gate_test COMMAND nemochonk_gdp_chunk_gate_test)
  set_tests_properties(nemochonk_gdp_chunk_gate_test PROPERTIES LABELS nemochonk)

  # PLAN-nc-speed-mmvq: the GEMV rows-a-warp tables off card - the map per card key (sm_75 / sm_61 /
  # gfx1201) and the dispatch's rules: the tables, the one switch (NEMOCHONK_MMVQ_IL), the env rows
  # (NEMOCHONK_MMVQ_IL_ROWS), the tune hook and the rows-cover guard; no card, no GPU (the tables are the
  # pure header the launchers read)
  add_executable(nemochonk_mm_il_table_test tests/mm_il_table_test.cpp)
  target_link_libraries(nemochonk_mm_il_table_test PRIVATE nemochonk_kernels)
  add_test(NAME nemochonk_mm_il_table_test COMMAND nemochonk_mm_il_table_test)
  set_tests_properties(nemochonk_mm_il_table_test PROPERTIES LABELS nemochonk)

  # PLAN-nc-ud-fast-routes: the dense route's decision off card - mm_route.hpp (the family's acceptance
  # set over glm_mmvq.hpp's route(), the gl-fast-routes merge's helper) per type x rows x card x
  # alignment, the switch's off arm, the row groups and the consistency with the helper; no card, no
  # GPU (the decision is the pure header model/nc_ops_gpu.cu's matmul / matmul_multi read).  The
  # include directory is the root's (glm_mmvq.hpp lives under include/saguaro/kernels/)
  add_executable(nemochonk_mm_route_test tests/mm_route_test.cpp)
  target_include_directories(nemochonk_mm_route_test PRIVATE ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(nemochonk_mm_route_test PRIVATE nemochonk_kernels)
  add_test(NAME nemochonk_mm_route_test COMMAND nemochonk_mm_route_test)
  set_tests_properties(nemochonk_mm_route_test PROPERTIES LABELS nemochonk)

  # PLAN-nc-paths-prep-142 step 5: the dev::settle capability gate off card - the pure
  # speed_path_runnable / measured_cards table over sm_75 / sm_61 / gfx1201 / fake / CPU, and
  # settle() itself on the CPU build (explicit requests forced off, the unset default).  nc_dev.cpp
  # is compiled in directly, CPU backend; no card, no GPU.
  add_executable(nemochonk_nc_dev_settle_test tests/nc_dev_settle_test.cpp model/nc_dev.cpp)
  target_include_directories(nemochonk_nc_dev_settle_test PRIVATE ${PROJECT_SOURCE_DIR}/models)
  add_test(NAME nemochonk_nc_dev_settle_test COMMAND nemochonk_nc_dev_settle_test)
  set_tests_properties(nemochonk_nc_dev_settle_test PROPERTIES LABELS nemochonk)

  # PLAN-nc-speed-ep: the family's TP group Comm off card - nc_tp_comm.hpp (the port of gl-speed-tp's
  # GlmTpComm, saguaro/q1-gl-speed-tp) over a fake device layer whose copies move the bytes: the plan's
  # "the Comm's fake ranks".  The member-order sum bitwise, the two phases, the seq / slot parity, the
  # two link forms (Peer / HostBounce), the P2P fallback, the refusals, the one-card group, the stall
  # (D-054: refused and logged, never hung on), and the split plan's arithmetic (the head cut, the GDP
  # k/v's r whole segments, the FFN cut) on Nano's and the tiny fixture's geometry; no card, no GPU
  add_executable(nemochonk_nc_tp_comm_test tests/nc_tp_comm_test.cpp)
  target_link_libraries(nemochonk_nc_tp_comm_test PRIVATE nemochonk_model)
  add_test(NAME nemochonk_nc_tp_comm_test COMMAND nemochonk_nc_tp_comm_test)
  set_tests_properties(nemochonk_nc_tp_comm_test PROPERTIES LABELS nemochonk)

  # PLAN-nc-speed-ep part 3: DS4_EP's arithmetic as the family ports it (nc_ep.hpp, src/ds4/ds4_ep.hpp
  # cited) - the share's limit, the pool's greedy pick against a transcription of DS4's own, the
  # owner-side swappable rule; no card, no GPU, no pack
  add_executable(nemochonk_nc_ep_test tests/nc_ep_test.cpp)
  target_link_libraries(nemochonk_nc_ep_test PRIVATE nemochonk_model)
  add_test(NAME nemochonk_nc_ep_test COMMAND nemochonk_nc_ep_test)
  set_tests_properties(nemochonk_nc_ep_test PROPERTIES LABELS nemochonk)

  # PLAN-nc-dense-k-types step 1: the loader-level dense-type check, no card.  Over the committed fixture
  # (tests/dense_k_types_fixture.hpp - the six published files' dense tensor name + type lists) it asks every
  # type test the load path uses whether it takes each type: ops::mat_supported's gate (the `mat` lambda /
  # head / MTP; the CPU build's agrees with the card build's mm_type on every type the fixture carries),
  # moe::type_supported's (the embedding reader's gate, row_bytes, the CPU dense_mm fallback), moe::row_bytes
  # (the upload size every path indexes by), the embedding reader's decode_row, and the mm library's K-quant
  # support (mm_act_of / mm_row_bytes).  The contract: the six dense types (F32 / BF16 / Q8_0 / Q4_K / Q5_K /
  # Q6_K) taken, IQ4_XS - UD-IQ2_XXS's one layer's ffn - refused (the seam step 2 leaves; the MoE library
  # carries no kTypeIQ4_XS).  No card, no GPU, no fixtures (the type tests are the pure predicates the load
  # path calls); the card build's own mm_type is compiled in the CUDA / HIP build.
  add_executable(nemochonk_dense_k_types_test tests/dense_k_types_test.cpp)
  target_link_libraries(nemochonk_dense_k_types_test PRIVATE nemochonk_model nemochonk_kernels nemochonk_moe
                                                             maya_warnings)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)   # which backend's mat_supported the test holds to
    target_compile_definitions(nemochonk_dense_k_types_test PRIVATE NEMOCHONK_TEST_GPU_OPS=1)
  endif()
  add_test(NAME nemochonk_dense_k_types_test COMMAND nemochonk_dense_k_types_test)
  set_tests_properties(nemochonk_dense_k_types_test PROPERTIES LABELS nemochonk)

  find_program(MAYA_PYTHON3 python3)
  if(MAYA_PYTHON3)
    # the tiny GGUFs (sha256-checked) + the goldens = committed llama.cpp seams + ref.py, in the build dir
    add_test(NAME nemochonk_fixtures
             COMMAND ${MAYA_PYTHON3} ${PROJECT_SOURCE_DIR}/tools/nemochonk/goldens.py check
                     --out ${PROJECT_BINARY_DIR}/nemochonk-fixtures)
    set_tests_properties(nemochonk_fixtures PROPERTIES FIXTURES_SETUP nemochonk_fixtures LABELS nemochonk)
    add_executable(nemochonk_ref_test tests/ref_fixture_test.cpp)
    target_link_libraries(nemochonk_ref_test PRIVATE nemochonk_ref)
    add_test(NAME nemochonk_ref_test COMMAND nemochonk_ref_test)
    set_tests_properties(nemochonk_ref_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
    # N0.2: the loader's C++ test and the CLI's Python test (the CLI path is passed in; the test writes its
    # own tiny + nano-metadata GGUFs, so it needs no fixtures)
    add_executable(nemochonk_loader_test tests/loader_test.cpp)
    target_link_libraries(nemochonk_loader_test PRIVATE nemochonk_ref)
    add_test(NAME nemochonk_loader_test COMMAND nemochonk_loader_test)
    set_tests_properties(nemochonk_loader_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
    add_test(NAME nemochonk_loader_py
             COMMAND ${MAYA_PYTHON3} ${PROJECT_SOURCE_DIR}/tools/nemochonk/test_loader.py
                     --describe-bin $<TARGET_FILE:nemochonk_describe>)
    set_tests_properties(nemochonk_loader_py PROPERTIES LABELS nemochonk)

    add_executable(nemochonk_gdp_fixture_test tests/gdp_fixture_test.cpp)
    target_link_libraries(nemochonk_gdp_fixture_test PRIVATE nemochonk_ref nemochonk_kernels)
    if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
      target_link_libraries(nemochonk_gdp_fixture_test PRIVATE ${_maya_gpu_runtime_target})
    endif()
    add_test(NAME nemochonk_gdp_fixture_test COMMAND nemochonk_gdp_fixture_test)
    set_tests_properties(nemochonk_gdp_fixture_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures
                     LABELS nemochonk)
    add_executable(nemochonk_dense_fixture_test tests/dense_fixture_test.cpp)
    target_link_libraries(nemochonk_dense_fixture_test PRIVATE nemochonk_ref nemochonk_kernels)
    if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
      target_link_libraries(nemochonk_dense_fixture_test PRIVATE ${_maya_gpu_runtime_target})
    endif()
    add_test(NAME nemochonk_dense_fixture_test COMMAND nemochonk_dense_fixture_test)
    set_tests_properties(nemochonk_dense_fixture_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures
                     LABELS nemochonk)

    add_executable(nemochonk_gdp_chunk_fixture_test tests/gdp_chunk_fixture_test.cpp)
    target_link_libraries(nemochonk_gdp_chunk_fixture_test PRIVATE nemochonk_ref nemochonk_kernels)
    if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
      target_link_libraries(nemochonk_gdp_chunk_fixture_test PRIVATE ${_maya_gpu_runtime_target})
    endif()
    add_test(NAME nemochonk_gdp_chunk_fixture_test COMMAND nemochonk_gdp_chunk_fixture_test)
    set_tests_properties(nemochonk_gdp_chunk_fixture_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures
                     LABELS nemochonk)

    # N0.5: the DSA test reads the same fixtures (llama.cpp's indexer seams) and the synthetic half needs none
    add_executable(nemochonk_dsa_test tests/dsa_index_test.cpp)
    target_link_libraries(nemochonk_dsa_test PRIVATE nemochonk_kernels nemochonk_ref maya_warnings)
    add_test(NAME nemochonk_dsa_test COMMAND nemochonk_dsa_test)
    set_tests_properties(nemochonk_dsa_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
    # N0.6: the MQA test reads the same fixtures (the DSA blocks' q / K / V / picks / kqv seams) and the
    # synthetic half - the nano geometry, the split-K merges, the ubatch > 64 rows - needs none
    add_executable(nemochonk_mqa_test tests/mqa_test.cpp)
    target_link_libraries(nemochonk_mqa_test PRIVATE nemochonk_kernels nemochonk_ref)
    add_test(NAME nemochonk_mqa_test COMMAND nemochonk_mqa_test)
    set_tests_properties(nemochonk_mqa_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)

    # N0.7: the MoE library's CPU parity test against the tiny goldens
    add_executable(nemochonk_moe_parity_test tests/moe_parity_test.cpp)
    target_link_libraries(nemochonk_moe_parity_test PRIVATE nemochonk_moe nemochonk_ref maya_warnings)
    add_test(NAME nemochonk_moe_parity_test COMMAND nemochonk_moe_parity_test)
    set_tests_properties(nemochonk_moe_parity_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
    # N0.7: the buffer plan on gpu::fake - the compat shim first, the plan's source compiled in (the ds4
    # lane-test pattern): no kernel runs off card, the copies and the plan are what this proves
    add_executable(nemochonk_moe_fake_test tests/moe_fake_test.cpp moe/moe_buffers.cpp)
    target_compile_definitions(nemochonk_moe_fake_test PRIVATE NEMOCHONK_MOE_GPU=1)
    target_include_directories(nemochonk_moe_fake_test PRIVATE ${PROJECT_SOURCE_DIR}/src/gpu/fake/compat
                                                               ${PROJECT_SOURCE_DIR}/src/gpu/fake)
    target_link_libraries(nemochonk_moe_fake_test PRIVATE maya_gpu_fake nemochonk_ref maya_warnings)
    add_test(NAME nemochonk_moe_fake_test COMMAND nemochonk_moe_fake_test)
    set_tests_properties(nemochonk_moe_fake_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
    # N0.7: the quantised rows (Q2_K / IQ3_S / MXFP4 / Q8_0) against the pinned ggml's own (no fixtures)
    if(TARGET ggml-cpu)
      add_executable(nemochonk_moe_ggml_test tests/moe_ggml_test.cpp)
      target_link_libraries(nemochonk_moe_ggml_test PRIVATE nemochonk_moe nemochonk_ref ggml-cpu ggml-base maya_warnings)
      add_test(NAME nemochonk_moe_ggml_test COMMAND nemochonk_moe_ggml_test)
      set_tests_properties(nemochonk_moe_ggml_test PROPERTIES LABELS nemochonk)
    endif()
    # N0.10: the MTP head's whole step against the tiny goldens' MTP seams (the picks by the near-tie rule)
    add_executable(nemochonk_mtp_parity_test tests/mtp_parity_test.cpp)
    target_link_libraries(nemochonk_mtp_parity_test PRIVATE nemochonk_mtp nemochonk_ref maya_warnings)
    add_test(NAME nemochonk_mtp_parity_test COMMAND nemochonk_mtp_parity_test)
    set_tests_properties(nemochonk_mtp_parity_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
    # N0.10: the draft chain, the state's grow / rollback and the draft head over a vocabulary subset
    add_executable(nemochonk_mtp_chain_test tests/mtp_chain_test.cpp)
    target_link_libraries(nemochonk_mtp_chain_test PRIVATE nemochonk_mtp nemochonk_ref maya_warnings)
    add_test(NAME nemochonk_mtp_chain_test COMMAND nemochonk_mtp_chain_test)
    set_tests_properties(nemochonk_mtp_chain_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
    # N0.8: the CPU lane - the RAM experts' rows on the x86 tiers, bit for bit against the CPU core
    add_executable(nemochonk_moe_cpu_lane_test tests/moe_cpu_lane_test.cpp)
    target_link_libraries(nemochonk_moe_cpu_lane_test PRIVATE nemochonk_moe nemochonk_ref maya_warnings)
    add_test(NAME nemochonk_moe_cpu_lane_test COMMAND nemochonk_moe_cpu_lane_test)
    # NEMOCHONK_LANE_VECTOR defaults off (nc-lane-fix-142 step 2); the test's vs_double runs the
    # production widths against the double sum, so ctest turns the vector rows on for it
    set_tests_properties(nemochonk_moe_cpu_lane_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk
                            ENVIRONMENT "NEMOCHONK_LANE_VECTOR=1")
    # job 141 (PLAN-speed-single-card-141 step 3): the lane's persistent workers - moe_lane_pool.hpp's dispatch
    # protocol on its own (the claim loop's shape, an escaping exception, the sleep arm, the model's lifecycle)
    add_executable(nemochonk_lane_pool_test tests/lane_pool_test.cpp)
    target_link_libraries(nemochonk_lane_pool_test PRIVATE nemochonk_moe maya_warnings)
    add_test(NAME nemochonk_lane_pool_test COMMAND nemochonk_lane_pool_test)
    set_tests_properties(nemochonk_lane_pool_test PROPERTIES LABELS nemochonk)
    # nc-lane-fix-142 step 3: the row-split dispatch (moe_lane_split.hpp) with an allocation
    # failing in one worker, pooled and spawned, under a watchdog
    add_executable(nemochonk_lane_split_test tests/lane_split_test.cpp)
    target_link_libraries(nemochonk_lane_split_test PRIVATE nemochonk_moe maya_warnings)
    add_test(NAME nemochonk_lane_split_test COMMAND nemochonk_lane_split_test)
    set_tests_properties(nemochonk_lane_split_test PROPERTIES LABELS nemochonk)

    # N1.1: the Model end to end on the tiny goldens (prefill / decode / a 1-draft verify step / the MTP head,
    # the f32 reference store at the f32 bar and the int8 store, both name schemes, the parts' save / restore)
    add_executable(nemochonk_model_test tests/model_test.cpp)
    target_link_libraries(nemochonk_model_test PRIVATE nemochonk_model nemochonk_ref maya_warnings)
    add_test(NAME nemochonk_model_test COMMAND nemochonk_model_test)
    set_tests_properties(nemochonk_model_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
    # N2: the verify rollback's replay arm against the snapshot arm's - the accepted state bit-identical on
    # random inputs (the kernel's premise through the staged layout, the two arms over one golden's flow, the
    # save / restore under the replay arm, the mode refusal)
    add_executable(nemochonk_gdp_replay_test tests/gdp_replay_test.cpp)
    target_link_libraries(nemochonk_gdp_replay_test PRIVATE nemochonk_model nemochonk_ref maya_warnings)
    add_test(NAME nemochonk_gdp_replay_test COMMAND nemochonk_gdp_replay_test)
    set_tests_properties(nemochonk_gdp_replay_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures
                     LABELS nemochonk)
    # nc-flash-geometry: the Model-side code over the tiny Flash fixture (the 52-block block map at the tiny
    # dimensions) - the block count and the roles, the head counts and the GDP / indexer shapes, the per-block
    # expert types in the booking, the placement's cut over 52 trunk blocks, the dense FFN's clamp off the file
    add_executable(nemochonk_flash_geometry_test tests/flash_geometry_test.cpp)
    target_link_libraries(nemochonk_flash_geometry_test PRIVATE nemochonk_model nemochonk_ref maya_warnings)
    add_test(NAME nemochonk_flash_geometry_test COMMAND nemochonk_flash_geometry_test)
    set_tests_properties(nemochonk_flash_geometry_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures
                     LABELS nemochonk)

    add_executable(nemochonk_lanes_test tests/lanes_test.cpp)
    target_include_directories(nemochonk_lanes_test PRIVATE ${PROJECT_SOURCE_DIR}/models)
    target_link_libraries(nemochonk_lanes_test PRIVATE maya_warnings)
    add_test(NAME nemochonk_lanes_test COMMAND nemochonk_lanes_test)
    set_tests_properties(nemochonk_lanes_test PROPERTIES LABELS nemochonk)

    # N1.2: the placement, pure - the pack's prices, exec::choose's rows mapped to the family's stages, the cut
    add_executable(nemochonk_place_test tests/place_test.cpp)
    target_link_libraries(nemochonk_place_test PRIVATE saguaro_experts_tier nemochonk_ref maya_artifact maya_exec_comm maya_mem_planner maya_sample
                                                    maya_warnings)
    target_include_directories(nemochonk_place_test PRIVATE ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/include
                                                            ${PROJECT_SOURCE_DIR}/third_party/ggml)
    # G1's bisection: a read's seams against the golden's (a debugging entry, run by hand on a card)
    add_executable(nemochonk_model_seams tests/model_seams.cpp)
    target_link_libraries(nemochonk_model_seams PRIVATE nemochonk_model nemochonk_ref)
    add_test(NAME nemochonk_place_test COMMAND nemochonk_place_test)
    set_tests_properties(nemochonk_place_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
    # N1.2-N1.4: the Model on gpu::fake's cards - the host kernels over the fake's device memory (host memory
    # underneath), the Model's memory seat on the fake's per-card allocator: the CPU build only (a card build's
    # kernel libraries read real device memory)
    if(NOT (MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP))
      set(NEMOCHONK_MODEL_FAKE_SRC model/nc_dev.cpp model/nc_state.cpp model/nc_model.cpp model/nc_experts.cpp model/nc_graph.cpp model/nc_vision.cpp model/nc_ops_cpu.cpp)
      add_executable(nemochonk_model_place_fake_test tests/model_place_fake_test.cpp ${NEMOCHONK_MODEL_FAKE_SRC})
      target_compile_definitions(nemochonk_model_place_fake_test PRIVATE NEMOCHONK_MODEL_GPU=1 NEMOCHONK_MODEL_FAKE=1)
      target_include_directories(nemochonk_model_place_fake_test PRIVATE ${PROJECT_SOURCE_DIR}/src/gpu/fake/compat
                                 ${PROJECT_SOURCE_DIR}/src/gpu/fake ${PROJECT_SOURCE_DIR}/models
                                 ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/third_party/ggml)
      target_link_libraries(nemochonk_model_place_fake_test PRIVATE maya_gpu_fake nemochonk_mtp nemochonk_kernels
                            nemochonk_moe nemochonk_vision nemochonk_ref maya_artifact maya_sample maya_mem_planner
                            maya_exec_comm maya_warnings)
      add_test(NAME nemochonk_model_place_fake_test COMMAND nemochonk_model_place_fake_test)
      set_tests_properties(nemochonk_model_place_fake_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures
                           LABELS nemochonk)
      # job 141: the same end-to-end run with the lane's persistent workers (NEMOCHONK_LANE_POOL=1) - the
      # residency section's lane runs through moe_lane_pool.hpp's dispatch, the goldens' bits unchanged
      add_test(NAME nemochonk_model_place_fake_test_pooled COMMAND nemochonk_model_place_fake_test)
      set_tests_properties(nemochonk_model_place_fake_test_pooled PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures
                           LABELS nemochonk ENVIRONMENT "NEMOCHONK_LANE_POOL=1")
      # nc-ram-experts-142 step 3: the row-split lane (NEMOCHONK_LANE_SPLIT=1) over the same residency
      # mixes - 1, 2 and the default worker counts, and on the persistent pool - the logits bit-identical
      foreach(_split_arm "nemochonk_model_place_fake_test_split" "nemochonk_model_place_fake_test_split_1"
                         "nemochonk_model_place_fake_test_split_2" "nemochonk_model_place_fake_test_split_pooled")
        add_test(NAME ${_split_arm} COMMAND nemochonk_model_place_fake_test)
        set_tests_properties(${_split_arm} PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk
                        ENVIRONMENT "NEMOCHONK_LANE_SPLIT=1")
      endforeach()
      set_tests_properties(nemochonk_model_place_fake_test_split_1 PROPERTIES
                           ENVIRONMENT "NEMOCHONK_LANE_SPLIT=1;NEMOCHONK_LANE_THREADS=1")
      set_tests_properties(nemochonk_model_place_fake_test_split_2 PROPERTIES
                           ENVIRONMENT "NEMOCHONK_LANE_SPLIT=1;NEMOCHONK_LANE_THREADS=2")
      set_tests_properties(nemochonk_model_place_fake_test_split_pooled PROPERTIES
                           ENVIRONMENT "NEMOCHONK_LANE_SPLIT=1;NEMOCHONK_LANE_POOL=1")
      # the experts through runtime/experts' RAM store and read cache: the same logits, with either lane
      foreach(_tier_arm "" "_split")
        add_test(NAME nemochonk_model_place_fake_test_tier${_tier_arm} COMMAND nemochonk_model_place_fake_test)
        set_tests_properties(nemochonk_model_place_fake_test_tier${_tier_arm} PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures
                             LABELS nemochonk ENVIRONMENT "SAGUARO_NC_EXPERT_TIER=1")
      endforeach()
      set_tests_properties(nemochonk_model_place_fake_test_tier_split PROPERTIES
                           ENVIRONMENT "SAGUARO_NC_EXPERT_TIER=1;NEMOCHONK_LANE_SPLIT=1;NEMOCHONK_LANE_THREADS=2")
      # nc-read-ram-142 step 4: partial streaming past a small stream cap (the same residency
      # mixes, a 160-token read; copies counted, logits bit-identical)
      add_test(NAME nemochonk_model_place_fake_test_stream_partial COMMAND nemochonk_model_place_fake_test)
      set_tests_properties(nemochonk_model_place_fake_test_stream_partial PROPERTIES
                           FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk
                           ENVIRONMENT "NEMOCHONK_STREAM_PARTIAL=1")
      # PLAN-rc2-merge-review item 1: the rollback's replay arm against the snapshot arm's under a TP group
      # (the begin() rewind's merge resolution reads the member's staged inputs with the member's shapes) -
      # the two arms over one tp-stages placement, every call's logits and parts bit for bit
      add_executable(nemochonk_gdp_replay_tp_test tests/gdp_replay_tp_test.cpp ${NEMOCHONK_MODEL_FAKE_SRC})
      target_compile_definitions(nemochonk_gdp_replay_tp_test PRIVATE NEMOCHONK_MODEL_GPU=1 NEMOCHONK_MODEL_FAKE=1)
      target_include_directories(nemochonk_gdp_replay_tp_test PRIVATE ${PROJECT_SOURCE_DIR}/src/gpu/fake/compat
                                 ${PROJECT_SOURCE_DIR}/src/gpu/fake ${PROJECT_SOURCE_DIR}/models
                                 ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/third_party/ggml)
      target_link_libraries(nemochonk_gdp_replay_tp_test PRIVATE maya_gpu_fake nemochonk_mtp nemochonk_kernels
                            nemochonk_moe nemochonk_vision nemochonk_ref maya_artifact maya_sample maya_mem_planner
                            maya_exec_comm maya_warnings)
      add_test(NAME nemochonk_gdp_replay_tp_test COMMAND nemochonk_gdp_replay_tp_test)
      set_tests_properties(nemochonk_gdp_replay_tp_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures
                           LABELS nemochonk)
      # PLAN-nc-tp-col-cut: K-quant dense weights under a card pair - the fault's card-free stand-in first
      # (the stock tiny's Q6_K column-cut tensors: the planner picks the pair, bind refuses at the cut),
      # then the fix's arms (the planner refuses a pair it cannot cut by name; the TP-aligned tiny's
      # Q4_K / Q5_K / Q6_K / IQ4_XS cut tensors run greedy-identical to the single card's; the booking
      # counts the cut bytes exactly; the split head's Q6_K rows run bit-identical under the layer split)
      add_executable(nemochonk_tp_kq_test tests/tp_kq_test.cpp ${NEMOCHONK_MODEL_FAKE_SRC})
      target_compile_definitions(nemochonk_tp_kq_test PRIVATE NEMOCHONK_MODEL_GPU=1 NEMOCHONK_MODEL_FAKE=1)
      target_include_directories(nemochonk_tp_kq_test PRIVATE ${PROJECT_SOURCE_DIR}/src/gpu/fake/compat
                                 ${PROJECT_SOURCE_DIR}/src/gpu/fake ${PROJECT_SOURCE_DIR}/models
                                 ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/third_party/ggml)
      target_link_libraries(nemochonk_tp_kq_test PRIVATE maya_gpu_fake nemochonk_mtp nemochonk_kernels
                            nemochonk_moe nemochonk_vision nemochonk_ref maya_artifact maya_sample maya_mem_planner
                            maya_exec_comm maya_warnings)
      add_test(NAME nemochonk_tp_kq_test COMMAND nemochonk_tp_kq_test)
      set_tests_properties(nemochonk_tp_kq_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures
                           LABELS nemochonk)
      # PLAN-nc-speed-graphs step 3: the decode step's graph capture mechanism on gpu::fake - the cache's key,
      # the re-capture on a key change, the invalidation a placement change calls, and the count / byte caps are
      # backend-independent and are exercised here (the capturing itself is the manager's card A/B, see
      # REPORT-nc-speed-graphs.md).  The fake backend's begin / launch are no-ops (nc_graph.cpp): this tests the
      # cache, not the device.  Only nc_graph.cpp is compiled (the mechanism has no other dependency under the
      # fake), so this needs no fixtures and no device library.
      add_executable(nemochonk_graph_fake_test tests/graph_fake_test.cpp model/nc_graph.cpp)
      target_compile_definitions(nemochonk_graph_fake_test PRIVATE NEMOCHONK_MODEL_FAKE=1)
      target_include_directories(nemochonk_graph_fake_test PRIVATE ${PROJECT_SOURCE_DIR}/models
                             ${PROJECT_SOURCE_DIR}/include)
      target_link_libraries(nemochonk_graph_fake_test PRIVATE maya_warnings)
      add_test(NAME nemochonk_graph_fake_test COMMAND nemochonk_graph_fake_test)
      set_tests_properties(nemochonk_graph_fake_test PROPERTIES LABELS nemochonk)
      # host-pictures-141 step 2: the family's vision tower over the runtime's seat on gpu::fake - the synthetic
      # mmproj's loan and rows (the host's sve1_read reads them back), describe()'s vision fact from cfg.mmproj,
      # bind()'s refusals by name, and the read's splice (the rows replace the pad tokens' embeddings at the
      # picture's positions; the wrong width refuses the read; a picture past the prompt is left alone)
      add_executable(nemochonk_vision_seat_test tests/vision_seat_test.cpp ${NEMOCHONK_MODEL_FAKE_SRC})
      target_compile_definitions(nemochonk_vision_seat_test PRIVATE NEMOCHONK_MODEL_GPU=1 NEMOCHONK_MODEL_FAKE=1)
      target_include_directories(nemochonk_vision_seat_test PRIVATE ${PROJECT_SOURCE_DIR}/src/gpu/fake/compat
                                 ${PROJECT_SOURCE_DIR}/src/gpu/fake ${PROJECT_SOURCE_DIR}/models
                                 ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/third_party/ggml
                                 ${PROJECT_SOURCE_DIR}/runtime/sched/include)
      target_link_libraries(nemochonk_vision_seat_test PRIVATE maya_gpu_fake nemochonk_mtp nemochonk_kernels
                            nemochonk_moe nemochonk_vision nemochonk_ref maya_artifact maya_sample maya_mem_planner
                            maya_exec_comm maya_warnings)
      add_test(NAME nemochonk_vision_seat_test COMMAND nemochonk_vision_seat_test)
      set_tests_properties(nemochonk_vision_seat_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures
                           LABELS nemochonk)
    endif()
    # nc-mtp-second-file: the two-file layout on the tiny goldens - the main pack without the MTP block + the
    # MTP block's own GGUF (either name map) give the one-file pack's logits, entries, greedy stream and drafts
    # bit for bit; the drafter-off arm, the pack-carries-the-MTP arm, the declaration and the refusals
    add_executable(nemochonk_model_mtp_split_test tests/model_mtp_split_test.cpp)
    target_link_libraries(nemochonk_model_mtp_split_test PRIVATE nemochonk_model nemochonk_ref maya_warnings)
    add_test(NAME nemochonk_model_mtp_split_test COMMAND nemochonk_model_mtp_split_test)
    set_tests_properties(nemochonk_model_mtp_split_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures
                     LABELS nemochonk)
  else()
    message(WARNING "nemochonk: python3 not found - nemochonk_fixtures, nemochonk_ref_test, "
                    "nemochonk_loader_test, nemochonk_loader_py, nemochonk_gdp_fixture_test, "
                    "nemochonk_dense_fixture_test, nemochonk_gdp_chunk_fixture_test, nemochonk_dsa_test, "
                    "nemochonk_mqa_test, nemochonk_moe_parity_test, nemochonk_moe_fake_test, "
                    "nemochonk_mtp_parity_test, nemochonk_mtp_chain_test, nemochonk_moe_cpu_lane_test, "
                    "nemochonk_model_test and nemochonk_model_mtp_split_test are NOT registered")
  endif()
  # N1.1: the state parts on gpu::fake - the compat shim first, the parts' layout / views / arena compiled in
  # with the device memory seat (no kernel runs off card): the round trip of every part's bytes through device
  # memory, the views' binding rules, the layout's sizes against section 3's arithmetic
  add_executable(nemochonk_model_state_fake_test tests/model_state_fake_test.cpp model/nc_state.cpp model/nc_dev.cpp)
  target_compile_definitions(nemochonk_model_state_fake_test PRIVATE NEMOCHONK_MODEL_GPU=1 NEMOCHONK_MODEL_FAKE=1)
  target_include_directories(nemochonk_model_state_fake_test PRIVATE ${PROJECT_SOURCE_DIR}/src/gpu/fake/compat
                                                                     ${PROJECT_SOURCE_DIR}/src/gpu/fake
                                                                     ${PROJECT_SOURCE_DIR}/models
                                                                     ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(nemochonk_model_state_fake_test PRIVATE maya_gpu_fake maya_artifact maya_sample
                                                                maya_mem_planner maya_exec_choose maya_warnings)
  add_test(NAME nemochonk_model_state_fake_test COMMAND nemochonk_model_state_fake_test)
  set_tests_properties(nemochonk_model_state_fake_test PROPERTIES LABELS nemochonk)
  # PLAN-nc-n0-fixes B1: the pick kernel at its REAL launch shape - topk_device's <<<T, kTopkBlock>>> (1024 threads
  # a row) over the radix path - against the CPU core's select_picks.  tests/device's dsa test drives the same kernel
  # one thread at a time, where a block's __shared__ and a local one are the same thing; this is the check that runs
  # the block's real thread count, so it is the one that sees the radix state every thread reads each pass.  It needs
  # a card: label nemochonk-device, the manager runs it (a CPU-only build never registers it).
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    add_executable(nemochonk_dsa_topk_launch_test tests/dsa_topk_launch_test.cu)
    target_link_libraries(nemochonk_dsa_topk_launch_test PRIVATE nemochonk_kernels ${_maya_gpu_runtime_target}
                                                                  maya_warnings)
    if(MAYA_ENABLE_HIP)   # (the root's HIP GLOB covers src/ bench/ tests/ only, not models/)
      set_source_files_properties(tests/dsa_topk_launch_test.cu PROPERTIES LANGUAGE HIP)
    endif()
    add_test(NAME nemochonk_dsa_topk_launch_test COMMAND nemochonk_dsa_topk_launch_test)
    set_tests_properties(nemochonk_dsa_topk_launch_test PROPERTIES LABELS nemochonk-device)
    # EP's merge on a card (the int-nc-14 review's H1): a pick neither card of the pair holds keeps the lane's slot
    add_executable(nemochonk_ep_merge_device_test tests/ep_merge_device_test.cpp)
    target_link_libraries(nemochonk_ep_merge_device_test PRIVATE nemochonk_model maya_warnings)
    add_test(NAME nemochonk_ep_merge_device_test COMMAND nemochonk_ep_merge_device_test)
    set_tests_properties(nemochonk_ep_merge_device_test PROPERTIES LABELS nemochonk-device)
    # PLAN-nc-speed-mmvq: the GEMV rows-a-warp geometries on a card - every R / RPW the tables and the tune
    # hook can name runs bit for bit the card's default run's output (the dense Q8_0 GEMVs' mm / mm_q8_multi,
    # the experts' per-row and rows kernels over moe's own plan), the tables' "only speed" rule
    # (docs/MMVQ_IL_TABLE.md:6-8) on the card's own bits.  It needs a card: label nemochonk-device, the
    # manager runs it (a CPU-only build never registers it)
    add_executable(nemochonk_mm_gemv_parity_device_test tests/mm_gemv_parity_device_test.cpp)
    target_include_directories(nemochonk_mm_gemv_parity_device_test PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(nemochonk_mm_gemv_parity_device_test PRIVATE nemochonk_model ${_maya_gpu_runtime_target}
                                                                      maya_warnings)
    add_test(NAME nemochonk_mm_gemv_parity_device_test COMMAND nemochonk_mm_gemv_parity_device_test)
    set_tests_properties(nemochonk_mm_gemv_parity_device_test PROPERTIES LABELS nemochonk-device)
    # PLAN-nc-ud-fast-routes: the native MMVQ route's values on a card - the accepted K-quants' dense rows
    # through the model's own entries (NEMOCHONK_MMVQ=1) against the CPU core's dense_mm, the group walk's
    # layout bitwise, and the IL kernels bitwise native_mmvq where the card's table has a cell.  It needs a
    # card: label nemochonk-device, the manager runs it (a CPU-only build never registers it)
    add_executable(nemochonk_mm_native_route_device_test tests/mm_native_route_device_test.cpp)
    target_include_directories(nemochonk_mm_native_route_device_test PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(nemochonk_mm_native_route_device_test PRIVATE nemochonk_model ${_maya_gpu_runtime_target}
                                                                        maya_warnings)
    add_test(NAME nemochonk_mm_native_route_device_test COMMAND nemochonk_mm_native_route_device_test)
    set_tests_properties(nemochonk_mm_native_route_device_test PROPERTIES LABELS nemochonk-device)
  endif()
  # N0.5: the device kernels' bodies on the CPU (their own subdirectory: it compiles kernels/dsa.cu as C++)
  add_subdirectory(tests/device)
endif()

# the kernel tests hand the GPU entries host vectors (read through the driver's HMM): a null-stream call no
# longer waits for its kernels (the model orders them on the stream), so these run with the debug host sync
foreach(_t nemochonk_gdp_test nemochonk_gdp_fused_test nemochonk_dense_test nemochonk_gdp_chunk_test nemochonk_gdp_fixture_test nemochonk_dense_fixture_test nemochonk_gdp_chunk_fixture_test)
  if(TEST ${_t})
    set_property(TEST ${_t} APPEND PROPERTY ENVIRONMENT NEMOCHONK_SYNC=1)
  endif()
endforeach()
