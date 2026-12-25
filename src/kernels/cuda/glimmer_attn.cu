// src/kernels/cuda/glimmer_attn.cu - the shared attention-decode kernels of the gated-attention dense
// families (GL0.3a), ONE source for CUDA (nvcc) and HIP (hipcc): the QK RMS-norm, the sigmoid output
// gate and the split-K decode over a K/V store view (the kernel bodies are glimmer_decode_body.cuh's,
// templated on the record loader - this TU's loader reads the F32 / FP16 / INT8-g32 formats; the family's
// INT4-g32 decode instantiates the same bodies with Meta's loader in models/glimmer/kernels).
//
// Arch paths (the plan's list): the warp path is plain FP32 + the wave32-safe shuffles, so it runs on
// every class - sm_61 and sm_60 (FP16 is 1/64 rate there: CFG-5's own example), RDNA2 and any class the
// registry cannot name; the TC path (FP16 matrix cores, F32 sums) is compiled for the sm_70+ device
// passes (nvcuda::wmma) and the gfx11 / gfx12 device passes (rdna_wmma.hpp's builtins), and the host
// routes to it only where the device has them (glm_decode_tc_ok: the compute capability / gcnArchName
// probes glmd_batch.cu's rdna_wmma_device carries).  Unknown capability = the portable kernel + one log
// line at the engine's pick (D-005, CFG-5); the registry's attn_decode_splitk entries say the same.
//
// Numerics: the CPU twin (src/kernels/cpu/glimmer_attn.cpp) is the reference tools/glimmer's goldens
// hold (ref.py's order: the f64 score/softmax statistics, the ggml-cpu rms_norm order, ref.py's sigmoid);
// this TU's reductions are the house's per-backend ones (the f32 warp-summed dot, the f32 online softmax,
// the TC path's FP16-staged operands with F32 sums) and agree with it to within the golden bar's slack at
// the tiny model's sizes - the card batch (G2's KL) measures the real-model gap, as the plan says.
//
// The score's op order follows tools/glimmer/ref.py (our transcription of llama.cpp 3cf03257's
// muse-glimmer graph); the kernel shapes follow the tree's own fattn-vec and attn_p40 precedents
// (native_flash_attn.cu, attn_p40.cuh).  No llama.cpp source is lifted here, so this file carries no
// MIT notice (the native_flash_attn.cu rule: a lifted kernel keeps its notice).
#include "saguaro/kernels/glimmer_attn.hpp"
#include "saguaro/kernels/glimmer_decode_body.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace maya::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void sync(const char* what, void* stream) {
    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

void need_dims(const GlmAttnShapes& s) {
    if (s.rows < 1 || s.n_kv < 1 || s.n_heads < s.n_kv || s.n_heads % s.n_kv != 0 || s.head_dim < 32 ||
        s.head_dim > 256 || s.head_dim % 32 != 0)
        throw std::invalid_argument(
            "glimmer attention: needs rows >= 1, n_kv >= 1, n_heads a multiple of n_kv and head_dim a "
            "multiple of 32 in [32, 256]");
}

// The views array is checked host-side only where the host can read it: a caller that staged its views in
// device memory (glm_attn_decode_step's backend copy) checked the host staging it copied from, and a host
// read of device memory faults.  Pinned, managed and plain host memory read fine (the tests' vectors).
bool views_host_readable(const void* p) {
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        (void) cudaGetLastError();   // an unregistered host pointer on an older runtime: host memory
        return true;
    }
    return a.type != cudaMemoryTypeDevice;
}

void need_views(const GlmKvView* views, int64_t units, GlmKvFmt fmt, int64_t head_dim) {
    if (!views) throw std::invalid_argument("glimmer attention: null views");
    if (!views_host_readable(views)) return;
    const int64_t rec = glm_kv_record_bytes(fmt, head_dim);
    for (int64_t u = 0; u < units; ++u) {
        const GlmKvView& v = views[u];
        if (v.len < 1) throw std::invalid_argument("glimmer attention: an empty view (a decode step's len is >= 1)");
        if (v.k[0].count + v.k[1].count != v.len || v.v[0].count + v.v[1].count != v.len)
            throw std::invalid_argument("glimmer attention: a view's spans do not tile its len");
        for (int side = 0; side < 2; ++side)
            for (int i = 0; i < 2; ++i) {
                const GlmKvSpan& s = side == 0 ? v.k[i] : v.v[i];
                if (s.count > 0 && (!s.base || s.stride < rec))
                    throw std::invalid_argument("glimmer attention: a view span is null or its stride is under one record");
            }
    }
}

// The FP16-matrix-core devices, once per device (glmd_batch.cu's rdna_wmma_device's shape): CUDA takes
// the compute capability, HIP the gcnArchName against the gfx11 / gfx12 lists the WMMA bodies exist for.
bool tc_device_ok() {
#if defined(MAYA_USE_HIP)
#if !defined(MAYA_HAS_WMMA) || !MAYA_HAS_WMMA
    return false;   // (an RDNA2-only build: no WMMA bodies compiled)
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    static std::atomic<int> cache[64]{};
    int c = cache[dev].load(std::memory_order_relaxed);
    if (c == 0) {
        c = 2;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
            for (const char* arch : {"gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151", "gfx1200", "gfx1201"})
                if (std::strncmp(prop.gcnArchName, arch, 7) == 0 &&
                    (prop.gcnArchName[7] == '\0' || prop.gcnArchName[7] == ':'))
                    c = 1;
        cache[dev].store(c, std::memory_order_relaxed);
    }
    return c == 1;
#endif
#else
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    return major >= 7;
#endif
}

// ---- the QK RMS-norm: one warp per head_dim vector, the double sum of f32 squares by a shuffle tree ----
__global__ void glm_qk_norm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
                                   int64_t vecs, int64_t head_dim, float eps) {
    const int64_t v = (int64_t) blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (v >= vecs) return;
    const int64_t lane = threadIdx.x & 31;
    const float* p = x + v * head_dim;
    float* o = out + v * head_dim;
    double acc = 0.0;
    for (int64_t i = lane; i < head_dim; i += 32) acc += (double) p[i] * (double) p[i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    const float mean = (float) (acc / (double) head_dim);
    const float scale = 1.0f / sqrtf(mean + eps);
    for (int64_t i = lane; i < head_dim; i += 32) o[i] = (p[i] * scale) * w[i];
}

// ---- the merge: one q row per thread, the splits in order (glimmer_splitk.hpp's contract) ----
__global__ void glm_attn_merge_kernel(const float* __restrict__ partials, float* __restrict__ out,
                                      int64_t n_heads, int64_t n_kv, int64_t hd, int64_t gqa, int64_t splits) {
    // one warp per q row, the lanes over its dimensions: glm_splitk_merge_row's operations in its order
    const int64_t unit = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
    const int64_t row = unit / n_kv, kv = unit % n_kv;
    const int64_t stride = glm_splitk_partial_stride(gqa, hd);
    const float* p = partials + unit * splits * stride + r * (2 + hd);
    float* o = out + (row * n_heads + kv * gqa + r) * hd;
    __shared__ float wt[kGlmMaxSplits];
    float m = p[0];
    for (int64_t s = 1; s < splits; ++s) m = fmaxf(m, p[s * stride]);
    for (int64_t s = lane; s < splits; s += 32) wt[s] = expf(p[s * stride] - m);
    __syncthreads();
    float l = 0.0f;
    for (int64_t s = 0; s < splits; ++s) l += p[s * stride + 1] * wt[s];
    for (int64_t d = lane; d < hd; d += 32) {
        float a = 0.0f;
        for (int64_t s = 0; s < splits; ++s) a += p[s * stride + 2 + d] * wt[s];
        o[d] = l > 0.0f ? a / l : 0.0f;
    }
}

// ---- the sigmoid output gate: element-wise, ref.py's sigmoid (the device side's expf) ----
__global__ void glm_out_gate_kernel(const float* __restrict__ attn, const float* __restrict__ gate,
                                    float* __restrict__ sig_out, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float s = 1.0f / (1.0f + expf(-gate[i]));
    if (sig_out) sig_out[i] = s;
    out[i] = attn[i] * s;
}

}  // namespace

void glimmer_qk_rms_norm(const float* x, const float* w, float* out, int64_t vecs, int64_t head_dim, float eps,
                         void* stream) {
    if (vecs <= 0) return;
    if (!x || !w || !out || head_dim < 32 || head_dim > 256 || head_dim % 32 != 0 || !std::isfinite(eps) || eps < 0.0f)
        throw std::invalid_argument("glimmer_qk_rms_norm: needs non-null buffers, head_dim a multiple of 32 in [32, 256] and a finite eps");
    const int warps = 4;
    const int64_t blocks = (vecs + warps - 1) / warps;
    if (blocks > 2147483647LL) throw std::invalid_argument("glimmer_qk_rms_norm: too many vectors");
    glm_qk_norm_kernel<<<(unsigned) blocks, 32 * warps, 0, (cudaStream_t) stream>>>(x, w, out, vecs, head_dim, eps);
    check("glimmer_qk_rms_norm");
    sync("glimmer_qk_rms_norm", stream);
}

void glimmer_out_gate(const float* attn, const float* gate, float* sig_out, float* out, int64_t n, void* stream) {
    if (n <= 0) return;
    if (!attn || !gate || !out || (sig_out && sig_out == attn) || (sig_out && sig_out == gate) || out == attn ||
        out == gate)
        throw std::invalid_argument("glimmer_out_gate: needs distinct non-null buffers (sig_out may be null)");
    const int64_t blocks = (n + 255) / 256;
    if (blocks > 2147483647LL) throw std::invalid_argument("glimmer_out_gate: too many elements");
    glm_out_gate_kernel<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(attn, gate, sig_out, out, n);
    check("glimmer_out_gate");
    sync("glimmer_out_gate", stream);
}

void glimmer_attn_decode_splitk(const GlmKvView* views, const float* q, float* out, const GlmAttnShapes& shapes,
                                GlmKvFmt fmt, int64_t splits, float* partials, void* stream) {
    need_dims(shapes);
    if (!q || !out) throw std::invalid_argument("glimmer_attn_decode_splitk: null q or out");
    if (splits < 1 || splits > kGlmMaxSplits)
        throw std::invalid_argument("glimmer_attn_decode_splitk: splits outside [1, kGlmMaxSplits]");
    const int64_t units = shapes.rows * shapes.n_kv;
    need_views(views, units, fmt, shapes.head_dim);
    if (!partials) throw std::invalid_argument("glimmer_attn_decode_splitk: null partials");
    const float scale = (float) (1.0 / std::sqrt((double) shapes.head_dim));
    const bool tc = fmt != kGlmKvF32 && tc_device_ok();
    if (tc) {
        if (units > 2147483647LL || splits > 65535)
            throw std::invalid_argument("glimmer_attn_decode_splitk: grid too large");
        if (shapes.head_dim <= 128)
            glm_decode_tc_kernel<glm_decode_detail::StdLoader, 128><<<dim3((unsigned) units, (unsigned) splits), 32, 0,
                (cudaStream_t) stream>>>(views, q, partials, shapes.n_heads, shapes.n_kv, shapes.head_dim,
                                         shapes.gqa(), splits, scale, fmt);
        else
            glm_decode_tc_kernel<glm_decode_detail::StdLoader, 256><<<dim3((unsigned) units, (unsigned) splits), 32, 0,
                (cudaStream_t) stream>>>(views, q, partials, shapes.n_heads, shapes.n_kv, shapes.head_dim,
                                         shapes.gqa(), splits, scale, fmt);
    } else {
        const int64_t rows_units = units * shapes.gqa();
        if (rows_units > 2147483647LL || splits > 65535)
            throw std::invalid_argument("glimmer_attn_decode_splitk: grid too large");
        glm_decode_warp_kernel<glm_decode_detail::StdLoader><<<dim3((unsigned) rows_units, (unsigned) splits),
            32, 0, (cudaStream_t) stream>>>(views, q, partials, shapes.n_heads, shapes.n_kv, shapes.head_dim,
                                            shapes.gqa(), splits, scale, fmt);
    }
    check("glimmer_attn_decode_splitk");
    glm_attn_merge_kernel<<<dim3((unsigned) units, (unsigned) shapes.gqa()), 32, 0, (cudaStream_t) stream>>>(partials, out, shapes.n_heads,
                                                                               shapes.n_kv, shapes.head_dim,
                                                                               shapes.gqa(), splits);
    check("glimmer_attn_decode_splitk:merge");
    sync("glimmer_attn_decode_splitk", stream);
}

}  // namespace maya::kernels