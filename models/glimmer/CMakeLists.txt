# (MAYA_KERNELS_METAL: the family's third GPU backend, cmake/metal_kernels.cmake.  One GPU, so glimmer_tp keeps its CPU twin,
# which a single member never calls.)
# Muse Glimmer family. GL0.1: the reference fixtures every GL0 kernel test reads.
add_library(glimmer_ref INTERFACE)
target_include_directories(glimmer_ref INTERFACE ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(glimmer_ref INTERFACE maya_artifact)
target_compile_definitions(glimmer_ref INTERFACE GLIMMER_FIXTURE_DIR="${PROJECT_BINARY_DIR}/glimmer-fixtures")

# GL0.2: the loader + describe() + --describe CLI. The library is the header under loader/ (reachable through
# glimmer_ref's include path, like ref/fixture.hpp); this is the family's one executable.
add_executable(glimmer_describe loader/describe_main.cpp)
target_link_libraries(glimmer_describe PRIVATE glimmer_ref)

# GL0.3a: the family's attention kernel library - one API (kernels/glm_attn.hpp), one implementation per
# build: the CUDA / HIP single source (kernels/glm_attn.cu) or the CPU twin (kernels/glm_attn_cpu.cpp),
# the nemochonk_kernels pattern.  The shared pieces the family routes to (the QK-norm, the output gate,
# the non-INT4 decode - src/kernels) come from maya_kernels / maya_kernels_cpu; the trained INT4-g32
# format, the stores, the RoPE and the append are this family's (DESIGN-glimmer-shared.md).
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  set(GLIMMER_KERNELS_SRC kernels/glm_attn.cu kernels/glm_read.cu)
elseif(MAYA_KERNELS_METAL)
  set(GLIMMER_KERNELS_SRC kernels/glm_attn_metal.cpp kernels/glm_read_metal.cpp)
else()
  set(GLIMMER_KERNELS_SRC kernels/glm_attn_cpu.cpp kernels/glm_read_cpu.cpp)
endif()
add_library(glimmer_kernels ${GLIMMER_KERNELS_SRC})
target_include_directories(glimmer_kernels PUBLIC ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(glimmer_kernels PRIVATE maya_warnings)
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  target_link_libraries(glimmer_kernels PUBLIC maya_kernels)
elseif(MAYA_KERNELS_METAL)
  target_link_libraries(glimmer_kernels PUBLIC maya_kernels_metal)
else()
  target_link_libraries(glimmer_kernels PUBLIC maya_kernels_cpu)
endif()
if(MAYA_ENABLE_HIP)
  # the root's HIP GLOB covers src/ bench/ tests/ only; the family's source names its own language, and
  # maya_hip_runtime brings the compat cuda_runtime.h (-include) and the HIP runtime
  set_source_files_properties(kernels/glm_attn.cu kernels/glm_read.cu PROPERTIES LANGUAGE HIP)
  target_link_libraries(glimmer_kernels PRIVATE maya_hip_runtime)
endif()

# GL0.4-shared: the dense linear layers and norms live in the shared lane - include/saguaro/kernels/
# glimmer_linear.hpp + glimmer_linear_body.inc, src/kernels/cpu/glimmer_linear.cpp,
# src/kernels/cuda/glimmer_linear.cu (Q15: "what both need goes in the shared registry, not the family";
# DESIGN-glimmer-shared's registry mechanics: "models/glimmer links it through its own target, never the
# reverse").  The CUDA / HIP build gets them from maya_kernels, the CPU build from maya_kernels_cpu; the
# family's copies left the tree with the move, and src/kernels/glimmer_linear_parity.cpp pins the shared
# CPU backend bitwise against the frozen family-local version (src/kernels/glimmer_linear_local_ref.hpp).
add_library(glimmer_linear INTERFACE)
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  target_link_libraries(glimmer_linear INTERFACE maya_kernels)
elseif(MAYA_KERNELS_METAL)
  target_link_libraries(glimmer_linear INTERFACE maya_kernels_metal)
else()
  target_link_libraries(glimmer_linear INTERFACE maya_kernels_cpu)
endif()
# maya_artifact carries include/ for the tests' maya::dequantize_* references (linear_test.cpp); the GPU
# build already reaches it through maya_kernels, the CPU one not - linked here so both builds are uniform.
target_link_libraries(glimmer_linear INTERFACE maya_artifact)

# GL0.5: the output head - one API (kernels/head.hpp: the GEMV over the vocab with the logit scale +
# tanh softcap epilogue fused, into the runtime's LogitsWindow layout, vocab rows split for TP), one
# implementation per build: the CPU backend (kernels/head_cpu.cpp) or the CUDA / HIP single source
# (kernels/head.cu).  Both run the same body (glimmer_linear_body.inc - the GEMV dot and the
# epilogue live there; the shared lane's, since gl0-4-shared).
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  set(GLIMMER_HEAD_SRC kernels/head.cu)
elseif(MAYA_KERNELS_METAL)
  set(GLIMMER_HEAD_SRC kernels/head_metal.cpp)
else()
  set(GLIMMER_HEAD_SRC kernels/head_cpu.cpp)
endif()
add_library(glimmer_head ${GLIMMER_HEAD_SRC})
target_include_directories(glimmer_head PUBLIC ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(glimmer_head PUBLIC maya_artifact)
target_link_libraries(glimmer_head PRIVATE maya_warnings)
if(MAYA_KERNELS_METAL)
  target_link_libraries(glimmer_head PUBLIC maya_kernels_metal)
endif()
if(MAYA_ENABLE_HIP)
  set_source_files_properties(kernels/head.cu PROPERTIES LANGUAGE HIP)
  target_link_libraries(glimmer_head PRIVATE maya_hip_runtime)
endif()

# GL0.6: the family's tensor-parallel library (Q7: a family-local Comm behind the runtime's exec::Comm) -
# the split geometry + the group sums + the group Comm (kernels/glm_tp.hpp, kernels/glm_tp_comm.hpp),
# one implementation per build: the CUDA / HIP single source (kernels/glm_tp.cu) or the CPU twin
# (kernels/glm_tp_cpu.cpp), both running the one body (kernels/glm_tp_sum.inc) with the reduction order
# fixed in member order.  The Comm header is host code over the runtime's device layer (maya_exec_comm);
# the device layer is a vtable, so the CPU tests run the Comm with a fake device layer and no toolkit.
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  set(GLIMMER_TP_SRC kernels/glm_tp.cu)
else()
  set(GLIMMER_TP_SRC kernels/glm_tp_cpu.cpp)
endif()
add_library(glimmer_tp ${GLIMMER_TP_SRC})
target_include_directories(glimmer_tp PUBLIC ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(glimmer_tp PUBLIC maya_exec_comm maya_artifact)
target_link_libraries(glimmer_tp PRIVATE maya_warnings)
if(MAYA_ENABLE_HIP)
  set_source_files_properties(kernels/glm_tp.cu PROPERTIES LANGUAGE HIP)
  target_link_libraries(glimmer_tp PRIVATE maya_hip_runtime)
endif()

# GL0.7: the DFlash-2 drafter - one API (kernels/dflash2.hpp), one implementation per build: the CPU
# backend (kernels/dflash2_cpu.cpp, the backend every test in this job runs) or the CUDA / HIP single
# source (kernels/dflash2.cu - nvcc sm_75+ and hipcc wave32).  Both run the same body
# (kernels/dflash2_body.inc), down to the shared scratch plan, and the selection is the same as
# glimmer_linear's and glimmer_head's.
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  set(GLIMMER_DFLASH2_SRC kernels/dflash2.cu)
elseif(MAYA_KERNELS_METAL)
  set(GLIMMER_DFLASH2_SRC kernels/dflash2_metal.cpp)
else()
  set(GLIMMER_DFLASH2_SRC kernels/dflash2_cpu.cpp)
endif()
add_library(glimmer_dflash2 ${GLIMMER_DFLASH2_SRC})
target_include_directories(glimmer_dflash2 PUBLIC ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(glimmer_dflash2 PUBLIC glimmer_linear glimmer_head maya_artifact)
target_link_libraries(glimmer_dflash2 PRIVATE maya_warnings)
if(MAYA_ENABLE_HIP)
  # the root's HIP GLOB covers src/ bench/ tests/ only; the family's source names its own language
  set_source_files_properties(kernels/dflash2.cu PROPERTIES LANGUAGE HIP)
  target_link_libraries(glimmer_dflash2 PRIVATE maya_hip_runtime)
endif()

# GL1.1: the family's Model (ARCH 3's seat, include/saguaro/model/model.hpp) - glm_model.cpp (bind /
# prefill / decode over the GL0 libraries, the state parts through the SeqView, drafter() over GL0.7's
# Dflash2), register.cpp (describe / factory / the registration) and the Model's backend memory
# (glm_mem.hpp: glm_mem.cu on CUDA / HIP, glm_mem_cpu.cpp on the CPU backend).  Nothing outside
# models/glimmer links it yet - the engine binary is GL1.2's.
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  set(GLIMMER_MEM_SRC glm_mem.cu)
elseif(MAYA_KERNELS_METAL)
  set(GLIMMER_MEM_SRC glm_mem.cu)   # plain C++ over metal_compat's CUDA names
  set_source_files_properties(glm_mem.cu PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-xc++")
else()
  set(GLIMMER_MEM_SRC glm_mem_cpu.cpp)
endif()
add_library(glimmer_model glm_model.cpp register.cpp ${GLIMMER_MEM_SRC})
target_include_directories(glimmer_model PUBLIC ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(glimmer_model PUBLIC glimmer_kernels glimmer_head glimmer_linear glimmer_dflash2
                      glimmer_tp glimmer_cpu_slice glimmer_vision maya_artifact maya_mem_planner maya_exec_choose
                      maya_exec_comm maya_sample)
target_link_libraries(glimmer_model PRIVATE maya_warnings)
if(MAYA_ENABLE_HIP)
  set_source_files_properties(glm_mem.cu PROPERTIES LANGUAGE HIP)
  target_link_libraries(glimmer_model PRIVATE maya_hip_runtime)
endif()

# GL0.8: the dense CPU slice - the host's share of a dense FFN, computed beside the card's.  One body
# (kernels/cpu_slice_body.inc) compiled once an x86 tier (scalar / AVX1 / AVX2 / AVX-512) in
# kernels/cpu_slice.cpp; the weight dequant, the q8_1 form and silu are linear_body.inc's (the CPU
# reference's), so a block's decode is the same bits here as in glimmer_linear.  CPU-only: there is no
# GPU counterpart (the card computes its own share with its own kernels).
add_library(glimmer_cpu_slice kernels/cpu_slice.cpp)
target_include_directories(glimmer_cpu_slice PUBLIC ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(glimmer_cpu_slice PUBLIC maya_artifact)
target_link_libraries(glimmer_cpu_slice PRIVATE maya_warnings Threads::Threads)
# The tiers' dot is a multiply then an add; the scalar tier's `acc += w * x` must stay those two
# roundings too, or a tier would differ from the others by an FMA.  -ffp-contract=off keeps every tier
# (and the CPU reference's order) on the same bits.  MSVC / clang-cl are already precise (no contraction).
if(NOT MSVC AND NOT _maya_clang_cl)
  target_compile_options(glimmer_cpu_slice PRIVATE -ffp-contract=off)
endif()

# GL1.5: the family's vision process side (vision/glm_vision.hpp + tower.hpp) - the vision::Tower seat's
# stub, the two ports of the pinned mtmd, the video's frame plan, the loan and the per-encode place, the
# IMG1 / SVE1 files.  Host code only: no ggml, no device, no fixtures.
# (gl-pictures-141 step 1: glm_tower.cpp + glm_proc.cpp - the family's seat adapter over the external vision
#  program (vision-glimmer, tools/glimmer/vision) and the host's minimal child-process wrapper for it; the
#  loan figure is glm_place.hpp's kVisionLoanEstimate, the one glm_spec.hpp's vision fact counts.)
add_library(glimmer_vision vision/glm_vision.cpp vision/glm_tower.cpp vision/glm_proc.cpp)
target_include_directories(glimmer_vision PUBLIC ${PROJECT_SOURCE_DIR}/models)
# (host-pictures-141 step 1: vision/tower.hpp is the seat's definition now - include/saguaro/model/model.hpp -
# so the library carries the seat's own include path and its headers' dependencies)
target_link_libraries(glimmer_vision PUBLIC maya_artifact maya_exec_choose maya_mem_planner maya_sample
                        PRIVATE maya_warnings)

if(MAYA_BUILD_TESTS)
  # GL1.2's placement arithmetic (glm_place.hpp): the real 30B geometry on exec's fake topologies - the
  # layout rows per host, the block-aligned cuts, the CPU share, the fit at 256K / 1M, the vision route.
  # Pure (no device, no pack), so it runs in every build.
  add_executable(glimmer_place_test tests/glm_place_test.cpp)
  target_link_libraries(glimmer_place_test PRIVATE glimmer_model maya_warnings)
  add_test(NAME glimmer_place_test COMMAND glimmer_place_test)
  set_tests_properties(glimmer_place_test PROPERTIES LABELS glimmer)

  # GL0.3a's kernel tests.  The CPU backend is compiled into each test's TU unmodified (the
  # artifact_qfn_source_test pattern), so they run in every build - including a GPU build, where
  # glimmer_kernels is the device source: the tests hold the CPU reference the goldens pin, and the
  # device kernels' own parity is the card batch's (G2's KL, the manager's).
  # the format round-trip: Meta's INT4-g32 formula (the job's listed input) transcribed in the test, the
  # INT8 setting's symmetric formula, the record layouts and the plan's byte figures
  add_executable(glm_kv_fmt_test tests/glm_kv_fmt_test.cpp)
  target_link_libraries(glm_kv_fmt_test PRIVATE glimmer_ref maya_warnings)
  add_test(NAME glm_kv_fmt_test COMMAND glm_kv_fmt_test)
  set_tests_properties(glm_kv_fmt_test PROPERTIES LABELS glimmer)

  # the ring: the plan's capacity (window + 16 = 2,064), the slot wrap, the view's unwrap into two spans,
  # the append path through the CPU backend, and the refusals
  add_executable(glm_ring_test tests/glm_ring_test.cpp kernels/glm_attn_cpu.cpp)
  target_link_libraries(glm_ring_test PRIVATE glimmer_ref maya_kernels_cpu maya_warnings)
  add_test(NAME glm_ring_test COMMAND glm_ring_test)
  set_tests_properties(glm_ring_test PROPERTIES LABELS glimmer TIMEOUT 300)

  # the wide read's host-side pieces: the side -> ring copy's segments and the ring view over them
  add_executable(glm_read_host_test tests/glm_read_host_test.cpp)
  target_link_libraries(glm_read_host_test PRIVATE glimmer_ref maya_warnings)
  add_test(NAME glm_read_host_test COMMAND glm_read_host_test)
  set_tests_properties(glm_read_host_test PROPERTIES LABELS glimmer TIMEOUT 60)

  # the split global read: its arithmetic, and the kernel's source on the host (ucontext: not on Windows)
  if(NOT WIN32)
    add_executable(glm_read_split_test tests/glm_read_split_test.cpp)
    target_link_libraries(glm_read_split_test PRIVATE glimmer_ref maya_warnings)
    if(APPLE)   # (its lanes are ucontext's, which macOS declares only so)
      target_compile_definitions(glm_read_split_test PRIVATE _XOPEN_SOURCE=700 _DARWIN_C_SOURCE)
      target_compile_options(glm_read_split_test PRIVATE -Wno-deprecated-declarations)
    endif()
    add_test(NAME glm_read_split_test COMMAND glm_read_split_test)
    set_tests_properties(glm_read_split_test PROPERTIES LABELS glimmer TIMEOUT 120)
  endif()

  # when a read stands back for steps: no kernels, no cards
  add_executable(glm_stage_gate_test tests/glm_stage_gate_test.cpp)
  target_link_libraries(glm_stage_gate_test PRIVATE glimmer_ref maya_warnings)
  add_test(NAME glm_stage_gate_test COMMAND glm_stage_gate_test)
  set_tests_properties(glm_stage_gate_test PROPERTIES LABELS glimmer TIMEOUT 60)

  # the rows dimension: rows 1 / 4 / 16 with per-row K/V views give the batched rows bit-for-bit the
  # alone runs', over all four formats, both layer kinds and both split counts
  add_executable(glm_rows_test tests/glm_rows_test.cpp kernels/glm_attn_cpu.cpp)
  target_link_libraries(glm_rows_test PRIVATE glimmer_ref maya_kernels_cpu maya_warnings)
  add_test(NAME glm_rows_test COMMAND glm_rows_test)
  set_tests_properties(glm_rows_test PROPERTIES LABELS glimmer TIMEOUT 300)

  # the fake backend's host run: the store resolution and the append's placement over cudaMalloc'd fake
  # device memory (the gpu_fake_expert_cache pattern), plus the one-span / two-span decode equivalence
  add_executable(glm_fake_host_test tests/glm_fake_host_test.cpp kernels/glm_attn_cpu.cpp)
  target_include_directories(glm_fake_host_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/gpu/fake/compat ${PROJECT_SOURCE_DIR}/src/gpu/fake)
  target_link_libraries(glm_fake_host_test PRIVATE glimmer_ref maya_gpu_fake maya_kernels_cpu maya_warnings)
  add_test(NAME glm_fake_host_test COMMAND glm_fake_host_test)
  set_tests_properties(glm_fake_host_test PROPERTIES LABELS glimmer TIMEOUT 300)

  # GL0.4's kernel tests: the synthetic ones need no fixtures, the golden-parity one reads the tiny goldens
  add_executable(glimmer_linear_test tests/linear_test.cpp)
  target_link_libraries(glimmer_linear_test PRIVATE glimmer_linear)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP OR MAYA_KERNELS_METAL)
    target_link_libraries(glimmer_linear_test PRIVATE ${_maya_gpu_runtime_target})
  endif()
  add_test(NAME glimmer_linear_test COMMAND glimmer_linear_test)
  set_tests_properties(glimmer_linear_test PROPERTIES LABELS glimmer)

  # PLAN-gl-speed-mmvq step 2's two parity tests.  The route test is the decision's pure half (the decode GEMV
  # route onto native_mmvq / IL: include/saguaro/kernels/glm_mmvq.hpp's route / rows_for / mmvq_type_covered), so
  # it needs no device and runs in every build under the glimmer label.  The device test is the kernels' half -
  # the IL output is bitwise native_mmvq's - which only a card can show: it is built on a GPU build, labelled
  # glimmer-device (never the CPU ctest's glimmer label), and run on the manager's cards (T4 / P40), not here.
  add_executable(glm_mmvq_route_test tests/glm_mmvq_route_test.cpp)
  target_link_libraries(glm_mmvq_route_test PRIVATE maya_artifact)
  add_test(NAME glm_mmvq_route_test COMMAND glm_mmvq_route_test)
  set_tests_properties(glm_mmvq_route_test PROPERTIES LABELS glimmer)

  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    add_executable(glm_mmvq_device_test tests/glm_mmvq_device_test.cpp)
    target_include_directories(glm_mmvq_device_test PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_mmvq_device_test PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME glm_mmvq_device_test COMMAND glm_mmvq_device_test)
    # returns 77 to skip where there is no card (the manager runs it on a T4 / P40)
    set_tests_properties(glm_mmvq_device_test PROPERTIES LABELS glimmer-device SKIP_RETURN_CODE 77 TIMEOUT 300)

    # The weight multiply over Glimmer's shapes: microseconds a call, and mmvq_tc against native_mmvq within rounding
    add_executable(glm_rows_bench tests/glm_rows_bench.cpp)
    target_include_directories(glm_rows_bench PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_rows_bench PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME glm_rows_bench COMMAND glm_rows_bench)
    set_tests_properties(glm_rows_bench PROPERTIES LABELS glimmer-device SKIP_RETURN_CODE 77 TIMEOUT 300)

    # The prompt read's attention and weight kernels: microseconds a call, and the walk's kernels within rounding
    add_executable(glm_read_bench tests/glm_read_bench.cpp)
    target_include_directories(glm_read_bench PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_read_bench PRIVATE glimmer_kernels maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME glm_read_bench COMMAND glm_read_bench)
    set_tests_properties(glm_read_bench PROPERTIES LABELS glimmer-device SKIP_RETURN_CODE 77 TIMEOUT 300)
    add_executable(glm_read_split_bench tests/glm_read_split_bench.cpp)
    target_include_directories(glm_read_split_bench PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_read_split_bench PRIVATE glimmer_kernels maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME glm_read_split_bench COMMAND glm_read_split_bench)
    set_tests_properties(glm_read_split_bench PROPERTIES LABELS glimmer-device SKIP_RETURN_CODE 77 TIMEOUT 300)

    # The decode step's attention over a long chat: microseconds a call, against the kernels before it and the exact sum
    add_executable(glm_decode_bench tests/glm_decode_bench.cpp)
    target_include_directories(glm_decode_bench PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_decode_bench PRIVATE glimmer_kernels maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME glm_decode_bench COMMAND glm_decode_bench)
    set_tests_properties(glm_decode_bench PROPERTIES LABELS glimmer-device SKIP_RETURN_CODE 77 TIMEOUT 300)

    # PLAN-gl-fast-routes.md's on-card parity: the routed kernels against the old kernels' arithmetic,
    # per type at rows 1, 4, 5, 16, 64, for gemv_q, the drafter's gemv and the head (the tolerance is
    # stated in the test's note).  Same label and skip as above - built on a GPU build, run on the
    # manager's cards, never in the CPU ctest's glimmer label.
    add_executable(glm_fast_routes_device_test tests/glm_fast_routes_device_test.cpp)
    target_include_directories(glm_fast_routes_device_test PRIVATE ${_maya_gpu_include_directories})
    target_link_libraries(glm_fast_routes_device_test PRIVATE maya_kernels ${_maya_gpu_runtime_target})
    add_test(NAME glm_fast_routes_device_test COMMAND glm_fast_routes_device_test)
    set_tests_properties(glm_fast_routes_device_test PROPERTIES LABELS glimmer-device
                         SKIP_RETURN_CODE 77 TIMEOUT 900)
  endif()

  # PLAN-gl-speed-graphs's decision test: the graph route's pure half (glm_graphs.hpp's switch / mode /
  # segment plan / key / entry-state simulation - the decisions glm_model.cpp's graph path takes), so it
  # needs no device and runs in every build under the glimmer label (the glm_mmvq_route_test pattern).
  # The device half (the captured graphs' own replay on a card) is the manager's card A/B,
  # REPORT-gl-speed-graphs.md's.
  add_executable(glm_graphs_test tests/glm_graphs_test.cpp)
  target_link_libraries(glm_graphs_test PRIVATE glimmer_ref maya_warnings)
  add_test(NAME glm_graphs_test COMMAND glm_graphs_test)
  set_tests_properties(glm_graphs_test PROPERTIES LABELS glimmer)

  # PLAN-gl-grow-fail-141: a failed growth (DevBufT::ensure / WorkT::owned, the grow() and
  # ensure_lanes() places) keeps the old buffers, the old cap and live p[] pointers.  Header-only
  # with an injected failing allocator, so it runs in every build under the glimmer label.
  add_executable(glm_grow_fail_test tests/glm_grow_fail_test.cpp)
  target_link_libraries(glm_grow_fail_test PRIVATE glimmer_ref maya_warnings)
  add_test(NAME glm_grow_fail_test COMMAND glm_grow_fail_test)
  set_tests_properties(glm_grow_fail_test PROPERTIES LABELS glimmer)

  # GL0.5's kernel tests: the synthetic ones (incl. the runtime's sampler over the head's window) need
  # no fixtures; the golden-parity one reads the tiny goldens
  add_executable(glimmer_head_test tests/head_test.cpp)
  target_link_libraries(glimmer_head_test PRIVATE glimmer_head glimmer_linear maya_sample)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP OR MAYA_KERNELS_METAL)
    target_link_libraries(glimmer_head_test PRIVATE ${_maya_gpu_runtime_target})
  endif()
  add_test(NAME glimmer_head_test COMMAND glimmer_head_test)
  set_tests_properties(glimmer_head_test PROPERTIES LABELS glimmer)

  # GL0.6's tests: the split geometry (the plan's cut, the head / K/V mapping, the vocab ranges, the
  # refusals), the group Comm over a fake device layer (2 and 4 members, Peer / HostBounce / mangonel's
  # mixed links, the member-order sums bitwise, a stalled member refused and logged per D-054), and the
  # CPU reference of the split (the TP2 / TP4 layer sums against the unsplit layer at the 1e-5 bar,
  # bitwise where the reduction order is fixed)
  add_executable(glm_tp_split_test tests/glm_tp_split_test.cpp)
  target_link_libraries(glm_tp_split_test PRIVATE glimmer_tp maya_warnings)
  add_test(NAME glm_tp_split_test COMMAND glm_tp_split_test)
  set_tests_properties(glm_tp_split_test PROPERTIES LABELS glimmer)

  add_executable(glm_tp_comm_test tests/glm_tp_comm_test.cpp)
  target_link_libraries(glm_tp_comm_test PRIVATE glimmer_tp maya_warnings)
  add_test(NAME glm_tp_comm_test COMMAND glm_tp_comm_test)
  set_tests_properties(glm_tp_comm_test PROPERTIES LABELS glimmer TIMEOUT 120)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    # the real backend's launches need a card (it links the runtime statically, so ldd shows none): a GPU test there
    set_property(TEST glm_tp_comm_test APPEND PROPERTY LABELS gpu)
  endif()

  add_executable(glm_tp_layer_test tests/glm_tp_layer_test.cpp)
  target_link_libraries(glm_tp_layer_test PRIVATE glimmer_tp glimmer_linear maya_warnings)
  add_test(NAME glm_tp_layer_test COMMAND glm_tp_layer_test)
  set_tests_properties(glm_tp_layer_test PROPERTIES LABELS glimmer TIMEOUT 300)

  # GL0.7's synthetic test: the gate, the load-time widening, the entries against plainly-written
  # references, and a full draft round over small random weights (no fixtures - the golden parity
  # comes with the job's steps 2-4)
  add_executable(glimmer_dflash2_test tests/dflash2_test.cpp)
  target_link_libraries(glimmer_dflash2_test PRIVATE glimmer_dflash2)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP OR MAYA_KERNELS_METAL)
    target_link_libraries(glimmer_dflash2_test PRIVATE ${_maya_gpu_runtime_target})
  endif()
  add_test(NAME glimmer_dflash2_test COMMAND glimmer_dflash2_test)
  set_tests_properties(glimmer_dflash2_test PROPERTIES LABELS glimmer)

  # GL0.3b's prefill-decode consistency: prefill-then-decode equals decode-only on the CPU reference in
  # both K/V formats the plan names (the trained INT4-g32 through the routing entry, the INT8 setting),
  # the K/V appended through the global store's append (the decode's quantise) - synthetic, no fixtures,
  # no GPU; the CPU backend TU-compiles so it runs in every build (the glm_ring_test pattern)
  add_executable(glm_prefill_decode_test tests/glm_prefill_decode_test.cpp kernels/glm_attn_cpu.cpp)
  target_link_libraries(glm_prefill_decode_test PRIVATE glimmer_ref maya_kernels_cpu maya_warnings)
  add_test(NAME glm_prefill_decode_test COMMAND glm_prefill_decode_test)
  set_tests_properties(glm_prefill_decode_test PROPERTIES LABELS glimmer TIMEOUT 300)

  # GL0.10's synthetic kernel test: the per-token INT8 activation entries (act_i8 format, the integer
  # and dequant gemv / mmq paths, the fused entries), no fixtures needed
  add_executable(glimmer_act_int8_test tests/act_int8_test.cpp)
  target_link_libraries(glimmer_act_int8_test PRIVATE glimmer_linear)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP OR MAYA_KERNELS_METAL)
    target_link_libraries(glimmer_act_int8_test PRIVATE ${_maya_gpu_runtime_target})
  endif()
  add_test(NAME glimmer_act_int8_test COMMAND glimmer_act_int8_test)
  set_tests_properties(glimmer_act_int8_test PROPERTIES LABELS glimmer)

  # GL1.5: the family's vision process side - the vision::Tower seat's stub, the two ports of the pinned
  # mtmd (the picture's grid under the 4,096-token cap and the graph's host inputs), the video's frame
  # plan (2 fps, 600 frames, 256 tokens a frame), the accumulation's width per arch (GR5), the encode's
  # loan (Q9 / D-031) and the per-encode place (R1), the IMG1 / SVE1 files, and the encode itself on a
  # synthetic tower.  Host code only: no ggml, no device, no fixtures - it runs in every build.
  add_executable(glm_vision_test tests/glm_vision_test.cpp)
  target_link_libraries(glm_vision_test PRIVATE glimmer_vision maya_warnings)
  add_test(NAME glm_vision_test COMMAND glm_vision_test)
  set_tests_properties(glm_vision_test PROPERTIES LABELS glimmer TIMEOUT 300)

  # gl-pictures-141 step 1: the family's seat adapter over the external vision program - the lifecycle
  # (the lazy start, the READY width check, the ENC round trip, QUIT), the answer file, the refusals, a
  # program that dies and is started again, and the seat's facts (the loan pinned against glm_place.hpp's
  # figure, so the tower and the planner cannot drift).  The program is a fake (deterministic records, no
  # mtmd, no mmproj, no device) - it runs in every build.
  add_executable(fake_vision_reader tests/fake_vision_reader.cpp)
  target_compile_features(fake_vision_reader PRIVATE cxx_std_17)
  add_executable(glm_tower_test tests/glm_tower_test.cpp)
  target_link_libraries(glm_tower_test PRIVATE glimmer_vision maya_warnings)
  target_compile_definitions(glm_tower_test PRIVATE FAKE_VISION_READER="$<TARGET_FILE:fake_vision_reader>")
  add_test(NAME glm_tower_test COMMAND glm_tower_test)
  set_tests_properties(glm_tower_test PROPERTIES LABELS glimmer TIMEOUT 300)

  # Review S1: the split-K decode with more splits than positions at gqa 4 / 8 - an empty split writes its gqa
  # rows only (a canary tail past the partials), the answer against an f64 softmax.  No fixtures; on a card
  # build the device kernels run it (the TC path where the card has matrix cores).
  add_executable(glm_decode_split_test tests/glm_decode_split_test.cpp)
  target_link_libraries(glm_decode_split_test PRIVATE glimmer_model maya_warnings)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP OR MAYA_KERNELS_METAL)
    target_link_libraries(glm_decode_split_test PRIVATE ${_maya_gpu_runtime_target})
  endif()
  add_test(NAME glm_decode_split_test COMMAND glm_decode_split_test)
  set_tests_properties(glm_decode_split_test PROPERTIES LABELS glimmer)

  # Review S2 / F1: the trunk's RoPE (glm_rope_step - the device kernel on a card build) against the CPU
  # twin: cos / sin within 1 f32 ulp, the rotation bit for bit; a card sweeps every position to 1M, the CPU
  # backend 9.  No fixtures.
  add_executable(glm_rope_bits_test tests/glm_rope_bits_test.cpp)
  target_link_libraries(glm_rope_bits_test PRIVATE glimmer_model maya_warnings)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP OR MAYA_KERNELS_METAL)
    target_link_libraries(glm_rope_bits_test PRIVATE ${_maya_gpu_runtime_target})
  endif()
  add_test(NAME glm_rope_bits_test COMMAND glm_rope_bits_test)
  set_tests_properties(glm_rope_bits_test PROPERTIES LABELS glimmer)

  find_program(MAYA_PYTHON3 python3)
  if(MAYA_PYTHON3)
    # the tiny GGUFs (sha256-checked) + the 2-block slice + the goldens = committed llama.cpp seams +
    # ref.py, in the build dir
    add_test(NAME glimmer_fixtures
             COMMAND ${MAYA_PYTHON3} ${PROJECT_SOURCE_DIR}/tools/glimmer/goldens.py check
                     --out ${PROJECT_BINARY_DIR}/glimmer-fixtures)
    set_tests_properties(glimmer_fixtures PROPERTIES FIXTURES_SETUP glimmer_fixtures LABELS glimmer)
    add_executable(glimmer_ref_test tests/ref_fixture_test.cpp)
    target_link_libraries(glimmer_ref_test PRIVATE glimmer_ref)
    add_test(NAME glimmer_ref_test COMMAND glimmer_ref_test)
    set_tests_properties(glimmer_ref_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures LABELS glimmer)

    # GL0.2: the loader's C++ test (the tiny + slice fixtures, the real geometry at the plan's section 3
    # numbers, the mmproj, the unsupported-type lines, the refusals) and the CLI's Python test (synthetic
    # real-geometry headers: every published type maps or is refused with one line naming tensor and type)
    add_executable(glimmer_loader_test tests/loader_test.cpp)
    target_link_libraries(glimmer_loader_test PRIVATE glimmer_ref)
    add_test(NAME glimmer_loader_test COMMAND glimmer_loader_test)
    set_tests_properties(glimmer_loader_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures LABELS glimmer)
    add_test(NAME glimmer_loader_py
             COMMAND ${MAYA_PYTHON3} ${PROJECT_SOURCE_DIR}/tools/glimmer/test_loader.py
                     --describe-bin $<TARGET_FILE:glimmer_describe>)
    set_tests_properties(glimmer_loader_py PROPERTIES LABELS glimmer)

    # GL0.3a's golden parity: the CPU reference against gl0-1's goldens on the tiny model - the QK-norm,
    # RoPE, decode (ring + the host-tier / VRAM-window global store), gate and the fused step, per layer,
    # at the manifest's 1e-5 bar.  (The plan's "and the slice": the real 5-layer slice's goldens are the
    # manager's check - the slice lives outside this worktree and the Q4_K dequantizer has not landed.)
    add_executable(glm_attn_ref_test tests/glm_attn_ref_test.cpp kernels/glm_attn_cpu.cpp)
    target_link_libraries(glm_attn_ref_test PRIVATE glimmer_ref maya_kernels_cpu maya_warnings)
    add_test(NAME glm_attn_ref_test COMMAND glm_attn_ref_test)
    set_tests_properties(glm_attn_ref_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures LABELS glimmer
                             TIMEOUT 600)
    # GL0.4's golden parity: the linear layers' seams on the tiny model and the 2-block slice
    add_executable(glimmer_linear_fixture_test tests/linear_fixture_test.cpp)
    target_link_libraries(glimmer_linear_fixture_test PRIVATE glimmer_ref glimmer_linear)
    if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP OR MAYA_KERNELS_METAL)
      target_link_libraries(glimmer_linear_fixture_test PRIVATE ${_maya_gpu_runtime_target})
    endif()
    add_test(NAME glimmer_linear_fixture_test COMMAND glimmer_linear_fixture_test)
    set_tests_properties(glimmer_linear_fixture_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures
                     LABELS glimmer)
    # GL0.5's golden parity: the head's seams (logits_head / logits_scaled / logits) on the tiny model
    # and the 2-block slice, the split bitwise and the sampler's picks
    add_executable(glimmer_head_fixture_test tests/head_fixture_test.cpp)
    target_link_libraries(glimmer_head_fixture_test PRIVATE glimmer_ref glimmer_head glimmer_linear
                     maya_sample)
    if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP OR MAYA_KERNELS_METAL)
      target_link_libraries(glimmer_head_fixture_test PRIVATE ${_maya_gpu_runtime_target})
    endif()
    add_test(NAME glimmer_head_fixture_test COMMAND glimmer_head_fixture_test)
    set_tests_properties(glimmer_head_fixture_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures
                     LABELS glimmer)
    # GL0.7's golden parity: the drafter against the committed tiny-dflash goldens - the final norm,
    # the head's window, the proposed block, the probabilities from the lattice's walk, and the
    # shared head's TP2 / TP4 split
    add_executable(glimmer_dflash2_fixture_test tests/dflash2_fixture_test.cpp)
    target_link_libraries(glimmer_dflash2_fixture_test PRIVATE glimmer_ref glimmer_dflash2)
    if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP OR MAYA_KERNELS_METAL)
      target_link_libraries(glimmer_dflash2_fixture_test PRIVATE ${_maya_gpu_runtime_target})
    endif()
    add_test(NAME glimmer_dflash2_fixture_test COMMAND glimmer_dflash2_fixture_test)
    set_tests_properties(glimmer_dflash2_fixture_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures
                         LABELS glimmer)

    # GL1.1: the family's declaration - the describe() bridge (glm_spec.hpp) against the tiny pack's
    # known numbers (the caps, the must weights re-derived from the tiny geometry, the state parts per
    # the plan's section 3 table, the scratch estimate, E1 + the compiled answer_reserve), the no-
    # drafter pack's shape and the empty spec's totality.  The runtime's seats reach the test through
    # the planner / exec / sample INTERFACE targets (the seat's includes).
    add_executable(glimmer_spec_test tests/glm_spec_test.cpp)
    target_link_libraries(glimmer_spec_test PRIVATE glimmer_ref maya_mem_planner maya_exec_choose
                          maya_sample maya_warnings)
    add_test(NAME glimmer_spec_test COMMAND glimmer_spec_test)
    set_tests_properties(glimmer_spec_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures LABELS glimmer)

    # GL1.1: the Model on the tiny goldens - prefill, decode and a 1 + d verify step against the golden
    # logits, the rows dimension, the drafter's proposals against the dflash golden through the Model,
    # the state parts' save / restore round trip on gpu::fake (CPU builds: the fake's device memory is
    # what the CPU kernels read), the refusals, the declaration and the registration.  A GPU build
    # registers the test too; the device kernels' run of it is the manager's card batch.
    add_executable(glimmer_model_test tests/glm_model_test.cpp)
    target_link_libraries(glimmer_model_test PRIVATE glimmer_model glimmer_ref maya_warnings)
    if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP OR MAYA_KERNELS_METAL)
      target_link_libraries(glimmer_model_test PRIVATE ${_maya_gpu_runtime_target})
    else()
      target_link_libraries(glimmer_model_test PRIVATE maya_gpu_fake)
      target_compile_definitions(glimmer_model_test PRIVATE GLIMMER_MODEL_TEST_FAKE=1)
    endif()
    add_test(NAME glimmer_model_test COMMAND glimmer_model_test)
    # GL1.2: every layout on 1 / 2 / 4 fake cards against the one-card run (the CPU build's gpu::fake; on a
    # card the layouts are the manager's G3 rows)
    if(NOT (MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP OR MAYA_KERNELS_METAL))
      add_executable(glimmer_layout_test tests/glm_layout_test.cpp)
      target_link_libraries(glimmer_layout_test PRIVATE glimmer_model glimmer_ref maya_gpu_fake maya_warnings)
      target_compile_definitions(glimmer_layout_test PRIVATE GLIMMER_MODEL_TEST_FAKE=1)
      add_test(NAME glimmer_layout_test COMMAND glimmer_layout_test)
      set_tests_properties(glimmer_layout_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures LABELS glimmer
                           TIMEOUT 900)
      # GL1.3: the global K/V host tier (elastic growth, the window + host rows, park / restore, the decode
      # across the window edge vs all-VRAM)
      add_executable(glimmer_kv_tier_test tests/glm_kv_tier_test.cpp)
      target_link_libraries(glimmer_kv_tier_test PRIVATE glimmer_model glimmer_ref maya_gpu_fake maya_warnings)
      add_test(NAME glimmer_kv_tier_test COMMAND glimmer_kv_tier_test)
      set_tests_properties(glimmer_kv_tier_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures LABELS glimmer
                           TIMEOUT 900)
    else()
      # two steps under way over cards against the direct walk (77: no card); layouts of pairs only
      add_executable(glm_lanes_device_test tests/glm_lanes_device_test.cpp)
      target_include_directories(glm_lanes_device_test PRIVATE ${_maya_gpu_include_directories})
      target_link_libraries(glm_lanes_device_test PRIVATE glimmer_model glimmer_ref ${_maya_gpu_runtime_target})
      add_test(NAME glm_lanes_device_test COMMAND glm_lanes_device_test)
      set_tests_properties(glm_lanes_device_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures LABELS glimmer-device
                           SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()
    set_tests_properties(glimmer_model_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures LABELS glimmer
                         TIMEOUT 600)

    # GL0.3b's golden parity: the CPU prefill reference against gl0-1's goldens on the tiny model - the
    # whole prompt prefilled in chunks (and chunked with a partial last chunk) through the ring (local) /
    # the host-tier + VRAM-window global store, held to the golden attn_out at the manifest's 1e-5 bar.
    # (The window edge and the plan's large chunk numbers are glimmer_prefill_parity's, synthetic; the
    # real 5-layer slice's goldens are the manager's check - the slice lives outside this worktree.)
    add_executable(glm_prefill_ref_test tests/glm_prefill_ref_test.cpp kernels/glm_attn_cpu.cpp)
    target_link_libraries(glm_prefill_ref_test PRIVATE glimmer_ref maya_kernels_cpu maya_warnings)
    add_test(NAME glm_prefill_ref_test COMMAND glm_prefill_ref_test)
    set_tests_properties(glm_prefill_ref_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures LABELS glimmer
                             TIMEOUT 600)
    # GL0.8's CPU slice: the tiers' bit-identity and the card+cpu split on synthetic weights (no fixtures
    # needed for those), and the FFN share against the tiny goldens.  Registered with the fixture so the
    # golden half has its files; the synthetic half runs regardless.
    add_executable(glimmer_cpu_slice_test tests/cpu_slice_test.cpp)
    target_link_libraries(glimmer_cpu_slice_test PRIVATE glimmer_cpu_slice glimmer_ref)
    if(NOT MSVC AND NOT _maya_clang_cl)
      target_compile_options(glimmer_cpu_slice_test PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME glimmer_cpu_slice_test COMMAND glimmer_cpu_slice_test)
    set_tests_properties(glimmer_cpu_slice_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures
                     LABELS glimmer)

    # GL0.10's fixture test: the per-token INT8 activation path's GEMV / MMQ variants on the tiny model and
    # the 2-block slice, against the goldens (format bar) and an independent float model (tight bar)
    add_executable(glimmer_act_int8_fixture_test tests/act_int8_fixture_test.cpp)
    target_link_libraries(glimmer_act_int8_fixture_test PRIVATE glimmer_ref glimmer_linear)
    if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP OR MAYA_KERNELS_METAL)
      target_link_libraries(glimmer_act_int8_fixture_test PRIVATE ${_maya_gpu_runtime_target})
    endif()
    add_test(NAME glimmer_act_int8_fixture_test COMMAND glimmer_act_int8_fixture_test)
    set_tests_properties(glimmer_act_int8_fixture_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures
                         LABELS glimmer)
  else()
    message(WARNING "glimmer: python3 not found - glimmer_fixtures, glimmer_ref_test, glimmer_loader_test, "
                    "glimmer_loader_py, glm_attn_ref_test, glm_prefill_ref_test, "
                    "glimmer_linear_fixture_test, glimmer_head_fixture_test, glimmer_dflash2_fixture_test, "
                    "glimmer_cpu_slice_test, glimmer_act_int8_fixture_test, glimmer_spec_test and "
                    "glimmer_model_test are NOT registered")
  endif()
  # The synthetic half of the CPU slice's tests (tiers bit-identical, the split) needs no fixtures, so it
  # is also registered on its own for a build without python3.
  if(NOT MAYA_PYTHON3)
    add_executable(glimmer_cpu_slice_synth_test tests/cpu_slice_test.cpp)
    target_link_libraries(glimmer_cpu_slice_synth_test PRIVATE glimmer_cpu_slice)
    if(NOT MSVC AND NOT _maya_clang_cl)
      target_compile_options(glimmer_cpu_slice_synth_test PRIVATE -ffp-contract=off)
    endif()
    target_compile_definitions(glimmer_cpu_slice_synth_test PRIVATE GLIMMER_CPU_SLICE_NO_FIXTURES=1)
    add_test(NAME glimmer_cpu_slice_synth_test COMMAND glimmer_cpu_slice_synth_test)
    set_tests_properties(glimmer_cpu_slice_synth_test PROPERTIES LABELS glimmer)
  endif()
  if(MAYA_KERNELS_METAL)
    # These hand ordinary host memory to the kernels and read it back without a wait, or want the CPU twin's bits or its
    # per-token INT8 rows: the CPU build's tests.  On Metal the glm_*_metal tests, glimmer_model_test and
    # glm_lanes_device_test cover the same kernels.
    foreach(_t glimmer_linear_test glimmer_head_test glimmer_dflash2_test glimmer_act_int8_test glm_tp_layer_test
               glimmer_linear_fixture_test glimmer_head_fixture_test glimmer_dflash2_fixture_test
               glimmer_act_int8_fixture_test)
      if(TEST ${_t})
        set_tests_properties(${_t} PROPERTIES DISABLED TRUE)
      endif()
    endforeach()
    foreach(_t glm_rope_bits_test glimmer_model_test)
      if(TARGET ${_t})
        target_compile_definitions(${_t} PRIVATE GLIMMER_TEST_METAL=1)
      endif()
    endforeach()
  endif()
endif()
