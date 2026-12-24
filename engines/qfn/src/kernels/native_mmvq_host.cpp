// src/kernels/native_mmvq_host.cpp - the host half of src/kernels/cuda/native_mmvq.cu (MU-11, PLAN-migration P4
// item 7): the dense projections' type gate, moved verbatim out of the .cu.  Backend-neutral: CUDA, HIP and the
// later Metal build share this file.  The rest of the host half stays in native_mmvq.cu for now: validate_shape
// and the block tables are file-internal and shared with the launch wrappers that remain there, and the
// interleaved-path functions carry CUDA/HIP #if variants a once-compiled .cpp cannot express (the cleanup
// phase's mapping is in REPORT-mu-11-host-halves.md).
#include "saguaro_qfn/kernels/native_mmvq.hpp"

namespace strata::kernels {

bool native_mmvq_supported(int ggml_type) noexcept {
    return ggml_type == 2 || ggml_type == 6 || ggml_type == 7 || ggml_type == 8 || ggml_type == 11 ||
           ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 20 ||
           ggml_type == 23 || ggml_type == 42 || ggml_type == 16 || ggml_type == 17 || ggml_type == 18 ||
           ggml_type == 21 || ggml_type == 22 || ggml_type == 29;
}

}  // namespace strata::kernels
