// engines/qfn/include/saguaro_qfn/core/host_residency.hpp - MU-7's host branches: the allocations the shared QFN
// host makes for a backend, and the ones it stops making when the backend declares "weights mapped, own
// residency" (saguaro_qfn/core/model_spec.hpp; ref/DESIGN-metal-unify.md P4 item 4, ref/PLAN-migration.md P4 item 4).
//
// The declaration says the backend maps the weights (the GGUF is mmapped by the backend, no device weight
// copies) and owns the residency (its decode window / arena owns the session state, the experts and the prompt
// buffers).  When it is set the shared host then:
//   - carves no session-state device buffer (the carve becomes untouched address space - the mechanism the
//     Metal decode window has always used - which the process unmaps with itself),
//   - allocates no pinned host staging for a weight upload and uploads no device weight copies,
//   - sizes no expert cache (the backend's own residency owns the experts),
//   - lends the prompt path no expert-cache slots.
// CUDA and HIP never set the declaration, so every branch below takes its former path for them, byte for byte.
//
// The carve and the staging live here (not inline in generate.cpp / weights.cpp) so the gpu::fake unit test
// drives the SAME code the host runs: tests/mu7_host_residency_test.cpp sets the declaration and checks the
// fake records no carve and no staging, and leaves it unset and checks the plan is the one it always was.
#pragma once

#include "saguaro_qfn/core/model_spec.hpp"
#include "saguaro_qfn/core/mem_route.hpp"   // routed_cudaMalloc / routed_cudaHostAlloc (the Ledger's route)

#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/mman.h>
#endif

namespace strata::core {

// ---- the untouched address space a carved session state becomes under the declaration -------------------

// Address space the process never charges to the device: on POSIX an anonymous mapping (committed lazily,
// unmapped with the process), on Windows a reserved-then-committed region.  This is exactly what the Metal
// decode window's session-state carve already is (generate.cpp's SAGUARO_GPU_METAL arm); MU-7 gives it a name
// and a trigger.  nullptr on failure.
inline void* untouched_carve_bytes(uint64_t bytes) {
#if defined(_WIN32)
    // (dead on Windows today - no Windows backend declares own residency - but it compiles: a reserved and
    //  committed region is writable, matching the POSIX mapping's semantics.)
    void* p = ::VirtualAlloc(nullptr, static_cast<SIZE_T>(bytes), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    return p;
#else
    void* p = ::mmap(nullptr, static_cast<size_t>(bytes), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
#endif
}

// Give untouched address space back (the batch slot's failure path; the solo carve rides with the process, as
// the Metal build has always left it).  A no-op on a null pointer.
inline void release_untouched_carve(void* buf, uint64_t bytes) {
    if (buf == nullptr) return;
#if defined(_WIN32)
    ::VirtualFree(buf, 0, MEM_RELEASE);
    (void) bytes;
#else
    ::munmap(buf, static_cast<size_t>(bytes));
#endif
}

// ---- the session-state carve ----------------------------------------------------------------------------

// The shared host's session-state carve.  Under the declaration (or, for today's Metal build, which already
// owns its residency at compile time) the carve is untouched address space and NO device allocation is made;
// otherwise it is the routed device allocation the host has always made - CUDA/HIP never set the declaration,
// so their carve is byte for byte this call's routed_cudaMalloc.  Returns the routed allocation's error code
// (cudaSuccess when the carve is whole); `buf` is set either way (null on failure).
inline cudaError_t carve_session_state(const ModelSpec& spec, uint64_t bytes, void** buf) {
#if defined(SAGUARO_GPU_METAL)
    (void) spec;   // (the Metal build's decode window owns its own residency; MU-7 leaves its carve untouched)
    *buf = untouched_carve_bytes(bytes);
    return *buf != nullptr ? cudaSuccess : cudaErrorMemoryAllocation;
#else
    if (spec.weights_mapped_own_residency) {
        *buf = untouched_carve_bytes(bytes);
        return *buf != nullptr ? cudaSuccess : cudaErrorMemoryAllocation;
    }
    return strata::mem_route::routed_cudaMalloc(buf, static_cast<size_t>(bytes));
#endif
}

// ---- the weight upload's pinned host staging --------------------------------------------------------------

// The two pinned staging buffers a weight upload reuses (weights.cpp's stage_in / stage_out).  Under the
// declaration the backend maps the weights itself and the shared host uploads no device weight copies, so no
// staging is allocated and the pair is left null (the upload is skipped); otherwise the two pinned buffers are
// allocated exactly as before and `true` is returned.  On failure the pair is left null and `false` is returned
// (the caller reports, as the inline allocation it replaces did).
inline bool alloc_weight_upload_staging(const ModelSpec& spec, size_t chunk, void** stage_in, void** stage_out) {
    *stage_in = nullptr;
    *stage_out = nullptr;
    if (spec.weights_mapped_own_residency)
        return true;   // MU-7: weights mapped by the backend - no pinned staging, no device weight copies
    if (strata::mem_route::routed_cudaHostAlloc(stage_in, chunk, cudaHostAllocDefault) != cudaSuccess ||
        strata::mem_route::routed_cudaHostAlloc(stage_out, chunk * 2, cudaHostAllocDefault) != cudaSuccess) {
        if (*stage_in != nullptr) strata::mem_route::routed_cudaFreeHost(*stage_in);
        if (*stage_out != nullptr) strata::mem_route::routed_cudaFreeHost(*stage_out);
        *stage_in = nullptr;
        *stage_out = nullptr;
        return false;
    }
    return true;
}

}  // namespace strata::core