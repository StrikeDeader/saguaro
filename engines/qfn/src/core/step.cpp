// engines/qfn/src/core/step.cpp - MU-6a: the process's one model step (saguaro_qfn/core/step.hpp).
//
// model_step() returns the Step the shared host runs: MetalStep on the Metal build (the decode window, wired in
// saguaro_qfn/core/step_metal.cpp), CudaStep on CUDA/HIP (the layer-graph seat, saguaro_qfn/core/step_cuda.hpp).  CUDA and
// HIP are one step - the same layer graphs, the same kernels - so they share CudaStep.
//
// The seam call sites reach the active step here instead of calling strata::metal_engine::* directly, so the seam
// is one interface with two implementations rather than a per-file #if.  On a CUDA/HIP build the seam's
// #if defined(SAGUARO_GPU_METAL) arms are compiled out, so those call sites do not run there; routing the CUDA/HIP
// host code through CudaStep is the rest of MU-6 (REPORT-mu-6a-step-seam.md).
#include "saguaro_qfn/core/step.hpp"
#include "saguaro_qfn/core/step_cuda.hpp"
#if defined(SAGUARO_GPU_METAL)
#include "saguaro_qfn/core/step_metal.hpp"
#endif

namespace strata::core {

Step& model_step() {
#if defined(SAGUARO_GPU_METAL)
    static MetalStep step;   // the Metal decode window; one per process, as the seam's window was
    return step;
#else
    static CudaStep step;    // the CUDA/HIP layer-graph seat; one per process
    return step;
#endif
}

Step* make_step(StepKind kind) {
#if defined(SAGUARO_GPU_METAL)
    if (kind == StepKind::kMetal) return new MetalStep();
    return nullptr;   // CUDA/HIP is not a step on the Metal build (one Metal runtime, DECISIONS Q8)
#else
    if (kind == StepKind::kCuda) return new CudaStep();
    return nullptr;   // Metal is not built on CUDA/HIP; the Mac agent builds MetalStep as mu-6b
#endif
}

}  // namespace strata::core