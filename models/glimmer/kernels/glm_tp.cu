// models/glimmer/kernels/glm_tp.cu - the family's TP library's CUDA / HIP backend (GL0.6), ONE source
// for nvcc (sm_75+) and hipcc (wave32), the tree's nemochonk / hy4 pattern: the group sum's two entries
// as kernels over glm_tp_sum.inc's one body (the linear.cu pattern), so an element's op order is the
// same on every backend.  The launch shape is ik2's tp_sum4_kernel's (grid-stride, float4 on the F32
// path where the pointers allow it - its buffers are dalloc'd and its sums whole multiples of 4); the
// F16 path is element-wise (the wire's dtype, DS4's host-mapped all-reduce's arithmetic).  The CPU
// twin (glm_tp_cpu.cpp) carries the same API; the contracts live in glm_tp.hpp.
//
// Compile-only here (no GPU runs in this job): the card batch measures the sum against the CPU twin's
// bits (the order is fixed, so the bits must match - the Comm's member-order invariant) and times it
// against ik2's (the plan's all-reduce figures: ~15 us a pair, ~40 us across sockets).
#include "glimmer/kernels/glm_tp.hpp"

#include "glm_tp_sum.inc"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace glimmer::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("glimmer tp sum: ") + what + ": " + cudaGetErrorString(e));
}

// the tree's stream convention (glimmer_linear.cu's sync): a null stream is the synchronous form - the
// sum has landed when the entry returns, so a caller reading `out` on the host (the Comm driven with no
// stream, the tests) sees the sum, not the partial
void sync_null(void* stream) {
    if (stream != nullptr) return;
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) throw std::runtime_error(std::string("glimmer tp sum: sync: ") + cudaGetErrorString(e));
}

bool aligned16(const void* p) { return ((reinterpret_cast<uintptr_t>(p)) & 0xFu) == 0; }

__global__ void glm_tp_sum4_f32_kernel(GlmTpPartsF32 parts, int64_t nm, int64_t n4, int64_t n, float* __restrict__ out) {
    const float* const* p = static_cast<const float* const*>(parts.p);
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        float4 a = ((const float4*) p[0])[i];
        for (int64_t j = 1; j < nm; ++j) {
            const float4 b = ((const float4*) p[j])[i];
            a.x += b.x, a.y += b.y, a.z += b.z, a.w += b.w;
        }
        ((float4*) out)[i] = a;
    }
    // the tail (n % 4), scalar - ik2's sums are whole multiples of 4 and carry none; ours may
    for (int64_t i = n4 * 4 + blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[i] = detail::tp_sum_f32_body(p, nm, i);
}

__global__ void glm_tp_sum4_f32_scalar_kernel(GlmTpPartsF32 parts, int64_t nm, int64_t n, float* __restrict__ out) {
    const float* const* p = static_cast<const float* const*>(parts.p);
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[i] = detail::tp_sum_f32_body(p, nm, i);
}

__global__ void glm_tp_sum16_f16_kernel(GlmTpPartsF16 parts, int64_t nm, int64_t n, uint16_t* __restrict__ out) {
    const uint16_t* const* p = static_cast<const uint16_t* const*>(parts.p);
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[i] = detail::tp_sum_f16_body(p, nm, i);
}

unsigned sum_blocks(int64_t units) {
    return (unsigned) std::min<int64_t>((units + 255) / 256, 1024);
}

}  // namespace

void glm_tp_sum_f32(const GlmTpPartsF32& parts, int64_t nm, float* out, int64_t n, void* stream) {
    if (nm < 1 || nm > kGlmTpMax)
        throw std::invalid_argument("glimmer tp sum: needs 1 to 8 members");
    if (n < 0) throw std::invalid_argument("glimmer tp sum: a negative element count");
    if (out == nullptr) throw std::invalid_argument("glimmer tp sum: null out");
    for (int64_t j = 0; j < nm; ++j)
        if (parts.p[j] == nullptr) throw std::invalid_argument("glimmer tp sum: a null partial");
    if (n == 0) return;
    bool vec = (n % 4 == 0) && aligned16(out);
    for (int64_t j = 0; j < nm; ++j) vec = vec && aligned16(parts.p[j]);
    if (vec) {
        const int64_t n4 = n / 4;
        glm_tp_sum4_f32_kernel<<<sum_blocks(n4), 256, 0, (cudaStream_t) stream>>>(parts, nm, n4, n, out);
    } else {
        glm_tp_sum4_f32_scalar_kernel<<<sum_blocks(n), 256, 0, (cudaStream_t) stream>>>(parts, nm, n, out);
    }
    check("launch");
    sync_null(stream);
}

void glm_tp_sum_f16(const GlmTpPartsF16& parts, int64_t nm, uint16_t* out, int64_t n, void* stream) {
    if (nm < 1 || nm > kGlmTpMax)
        throw std::invalid_argument("glimmer tp sum: needs 1 to 8 members");
    if (n < 0) throw std::invalid_argument("glimmer tp sum: a negative element count");
    if (out == nullptr) throw std::invalid_argument("glimmer tp sum: null out");
    for (int64_t j = 0; j < nm; ++j)
        if (parts.p[j] == nullptr) throw std::invalid_argument("glimmer tp sum: a null partial");
    if (n == 0) return;
    glm_tp_sum16_f16_kernel<<<sum_blocks(n), 256, 0, (cudaStream_t) stream>>>(parts, nm, n, out);
    check("launch");
    sync_null(stream);
}

}  // namespace glimmer::kernels