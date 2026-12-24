// tests/mu7_host_residency_test.cpp - MU-7 (ref/DESIGN-metal-unify.md P4 item 4; ref/PLAN-migration.md P4 item 4):
// the shared host's "weights mapped, own residency" branches, driven on gpu::fake.  No GPU, no card: the fake IS
// the device, and the test runs the SAME code the host runs - saguaro_qfn/core/host_residency.hpp's carve_session_state
// and alloc_weight_upload_staging - so what is checked here is what generate.cpp / weights.cpp call.
//
//   The declaration SET  (spec.weights_mapped_own_residency = true):  no device carve (the session-state carve
//                         becomes untouched address space the process unmaps with itself - the fake records no
//                         device allocation) and no pinned host staging (the backend maps the weights, so the
//                         upload's staging pair is left null - the fake records no pinned allocation).
//   The declaration UNSET (the default, and what CUDA/HIP never change):  the plan is the one it always was -
//                         a routed device carve (the fake's device figure grows by the carve) and the two pinned
//                         staging buffers (the fake's pinned figure grows by the chunk and its double).
//
//   cmake: mu7_host_residency_test   (or:  c++ -std=c++20 -Isrc/gpu/fake/compat -Isrc/gpu/fake
//             -Iengines/qfn/include -Iruntime/mem/include  tests/mu7_host_residency_test.cpp
//             src/gpu/fake/gpu_fake.cpp src/gpu/fake/compat/cuda_compat.cpp -pthread -o mu7_host_residency_test)

#include <cuda_runtime.h>   // the fake's compat shim (src/gpu/fake/compat), first on the include path

#include "gpu_fake.hpp"

#include "saguaro_qfn/core/host_residency.hpp"   // the branches under test (carve_session_state, alloc_weight_upload_staging)
#include "saguaro_qfn/core/model_spec.hpp"       // ModelSpec: the declaration's seat

#include <cstdio>
#include <cstdlib>

namespace gf = maya::gpu::fake;

static int checks = 0;
static void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}
static constexpr size_t M = 1ull << 20;

int main() {
    // ---- the session-state carve, declaration UNSET: the routed device allocation the host has always made
    {
        gf::configure(gf::Config{});
        const uint64_t carve = 64 * M;
        const uint64_t before = gf::allocated_bytes();
        strata::core::ModelSpec spec;   // the default: false - CUDA/HIP never set it
        void* buf = nullptr;
        check(strata::core::carve_session_state(spec, carve, &buf) == cudaSuccess, "unset: the carve succeeds");
        check(buf != nullptr, "unset: the carve is a real device buffer");
        check(gf::allocated_bytes() == before + carve, "unset: the fake's device figure grew by the carve");
        check(cudaFree(buf) == cudaSuccess, "unset: the carve is given back");
    }

    // ---- the session-state carve, declaration SET: untouched address space, NO device allocation
    {
        gf::configure(gf::Config{});
        const uint64_t carve = 64 * M;
        const uint64_t before = gf::allocated_bytes();
        strata::core::ModelSpec spec;
        spec.weights_mapped_own_residency = true;
        void* buf = nullptr;
        check(strata::core::carve_session_state(spec, carve, &buf) == cudaSuccess, "set: the carve succeeds");
        check(buf != nullptr, "set: the carve is untouched address space (a real pointer)");
        check(gf::allocated_bytes() == before, "set: the fake records NO device allocation for the carve");
        strata::core::release_untouched_carve(buf, carve);   // the process unmaps it with itself; the test gives it back
    }

    // ---- the weight upload's pinned staging, declaration UNSET: the two pinned buffers, as before
    {
        gf::configure(gf::Config{});
        const size_t chunk = 4 * M;
        const uint64_t before = gf::pinned_bytes();
        strata::core::ModelSpec spec;   // the default: false
        void* stage_in = nullptr;
        void* stage_out = nullptr;
        check(strata::core::alloc_weight_upload_staging(spec, chunk, &stage_in, &stage_out),
              "unset: the staging allocates");
        check(stage_in != nullptr && stage_out != nullptr, "unset: both staging buffers are live");
        // stage_in is the chunk, stage_out the chunk's double (weights.cpp's stage_in / stage_out)
        check(gf::pinned_bytes() == before + 3 * chunk, "unset: the fake's pinned figure grew by the pair");
        check(cudaFreeHost(stage_in) == cudaSuccess, "unset: stage_in is given back");
        check(cudaFreeHost(stage_out) == cudaSuccess, "unset: stage_out is given back");
    }

    // ---- the weight upload's pinned staging, declaration SET: none - the backend maps the weights
    {
        gf::configure(gf::Config{});
        const size_t chunk = 4 * M;
        const uint64_t before = gf::pinned_bytes();
        strata::core::ModelSpec spec;
        spec.weights_mapped_own_residency = true;
        int poison = 0;
        void* stage_in = &poison;   // a non-null sentinel: the declaration leaves the pair null
        void* stage_out = &poison;
        check(strata::core::alloc_weight_upload_staging(spec, chunk, &stage_in, &stage_out),
              "set: the staging call still reports success (nothing to allocate)");
        check(stage_in == nullptr && stage_out == nullptr, "set: the staging pair is left null");
        check(gf::pinned_bytes() == before, "set: the fake records NO pinned allocation for the staging");
    }

    std::printf("mu7_host_residency_test: %d checks OK\n", checks);
    return 0;
}