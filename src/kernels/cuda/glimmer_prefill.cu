// src/kernels/cuda/glimmer_prefill.cu - the shared attention-PREFILL kernels of the gated-attention dense
// families (GL0.3b), ONE source for CUDA (nvcc) and HIP (hipcc): the prefill tile over a chunk of query
// positions (the kernel bodies are glimmer_prefill_body.cuh's, templated on the record loader - this TU's
// loader reads the F32 / FP16 / INT8-g32 formats; the family's INT4-g32 prefill instantiates the same
// bodies with Meta's loader in models/glimmer/kernels).
//
// Arch paths (the plan's list): the warp path is plain FP32 + the wave32-safe shuffles, so it runs on
// every class - sm_61 and sm_60 (FP16 is 1/64 rate there: CFG-5's own example), RDNA2 and any class the
// registry cannot name; the TC path (FP16 matrix cores, F32 sums) is compiled for the sm_70+ device
// passes (nvcuda::wmma) and the gfx11 / gfx12 device passes (rdna_wmma.hpp's builtins), and the host
// routes to it only where the device has them, the format stages and the GQA group fits the 16-row tile
// (glm_prefill_tc_ok).  Unknown capability = the portable kernel + one log line at the engine's pick
// (D-005, CFG-5); the registry's attn_prefill entries say the same.
//
// The gfx1201 hazard the plan names (llama.cpp #35129's chunk / ubatch > 64 class): the TC path's key
// range streams in 16-key tiles with a simple per-tile loop and no cross-tile software pipelining, so a
// long window (the real model's 2,048 = 128 tiles) is one straightforward loop; the on-card gfx1201 batch
// (the manager's) is what confirms the WMMA path's bits at chunk > 64, as the plan says.
//
// Numerics: the CPU twin (src/kernels/cpu/glimmer_prefill.cpp) is the reference tools/glimmer's goldens
// hold (ref.py's order: the f64 score / softmax, the causal + is_masked_swa mask); this TU's reductions
// are the house's per-backend ones (the f32 warp-summed dot, the f32 online softmax, the TC path's
// FP16-staged operands with F32 sums) and agree with it to within the golden bar's slack - the card batch
// (G2's KL) measures the real-model gap.
//
// No llama.cpp source is lifted here, so this file carries no MIT notice (the native_flash_attn.cu
// rule: a lifted kernel keeps its notice).
#include "saguaro/kernels/glimmer_prefill.hpp"
#include "saguaro/kernels/glimmer_prefill_body.cuh"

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

void need_prefill_dims(const GlmPrefillShapes& s) {
    if (s.rows < 1 || s.n_kv < 1 || s.n_heads < s.n_kv || s.n_heads % s.n_kv != 0 || s.head_dim < 32 ||
        s.head_dim > 256 || s.head_dim % 32 != 0 || s.chunk < 1)
        throw std::invalid_argument(
            "glimmer prefill: needs rows >= 1, n_kv >= 1, n_heads a multiple of n_kv, head_dim a multiple "
            "of 32 in [32, 256] and chunk >= 1");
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

void need_prefill_views(const GlmKvView* views, int64_t units, GlmKvFmt fmt, int64_t head_dim, int64_t base,
                        int64_t chunk) {
    if (!views) throw std::invalid_argument("glimmer prefill: null views");
    if (!views_host_readable(views)) return;
    const int64_t rec = glm_kv_record_bytes(fmt, head_dim);
    const int64_t need = base + chunk;
    for (int64_t u = 0; u < units; ++u) {
        const GlmKvView& v = views[u];
        if (v.len < need)
            throw std::invalid_argument(
                "glimmer prefill: a view does not cover the chunk (len < base + chunk: the chunk's K/V "
                "must be appended before the call)");
        if (v.k[0].count + v.k[1].count != v.len || v.v[0].count + v.v[1].count != v.len)
            throw std::invalid_argument("glimmer prefill: a view's spans do not tile its len");
        for (int side = 0; side < 2; ++side)
            for (int i = 0; i < 2; ++i) {
                const GlmKvSpan& s = side == 0 ? v.k[i] : v.v[i];
                if (s.count > 0 && (!s.base || s.stride < rec))
                    throw std::invalid_argument(
                        "glimmer prefill: a view span is null or its stride is under one record");
            }
    }
}

// The FP16-matrix-core devices, once per device (gl0-3a's tc_device_ok's shape): CUDA takes the compute
// capability, HIP the gcnArchName against the gfx11 / gfx12 lists the WMMA bodies exist for.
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

}  // namespace

void glimmer_attn_prefill(const GlmKvView* views, const float* q, float* out, const GlmPrefillShapes& shapes,
                          GlmKvFmt fmt, int64_t base, int64_t window, void* stream) {
    need_prefill_dims(shapes);
    if (!q || !out) throw std::invalid_argument("glimmer_attn_prefill: null q or out");
    if (base < 0) throw std::invalid_argument("glimmer_attn_prefill: a negative base position");
    if (window < 0) throw std::invalid_argument("glimmer_attn_prefill: a negative window (0 is causal-only)");
    const int64_t units = shapes.rows * shapes.n_kv;
    need_prefill_views(views, units, fmt, shapes.head_dim, base, shapes.chunk);
    const float scale = (float) (1.0 / std::sqrt((double) shapes.head_dim));
    const int64_t gqa = shapes.gqa();
    // the TC path needs the FP16 matrix cores, a staging format and a GQA group that fits the 16-row tile
    const bool tc = fmt != kGlmKvF32 && gqa <= 16 && tc_device_ok();
    if (tc) {
        if (units > 2147483647LL || shapes.chunk > 65535)
            throw std::invalid_argument("glimmer_attn_prefill: grid too large");
        glm_prefill_tc_kernel<glm_decode_detail::StdLoader>
            <<<dim3((unsigned) units, (unsigned) shapes.chunk), 32, 0, (cudaStream_t) stream>>>(
                views, q, out, shapes.n_heads, shapes.n_kv, shapes.head_dim, gqa, shapes.chunk, base, window,
                scale, fmt);
    } else {
        const int64_t qrows = units * shapes.chunk * gqa;
        if (qrows > 2147483647LL)
            throw std::invalid_argument("glimmer_attn_prefill: grid too large");
        glm_prefill_warp_kernel<glm_decode_detail::StdLoader>
            <<<dim3((unsigned) qrows), 32, 0, (cudaStream_t) stream>>>(
                views, q, out, shapes.n_heads, shapes.n_kv, shapes.head_dim, gqa, shapes.chunk, base, window,
                scale, fmt);
    }
    check("glimmer_attn_prefill");
    sync("glimmer_attn_prefill", stream);
}

}  // namespace maya::kernels