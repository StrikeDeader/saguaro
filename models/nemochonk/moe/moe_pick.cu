// models/nemochonk/moe/moe_pick.cu - moe_pick.hpp's kernels.  The block products (vec_dot_*) are llama.cpp's (ggml-cuda
// vecdotq.cuh, MIT) and so is the walk over a row's blocks (mmvq.cu); the picks and the write-back are this file's.
#include "nemochonk/moe/moe_pick.hpp"

#include "common.cuh"
#include "vecdotq.cuh"

#include <stdexcept>
#include <string>

namespace nemochonk::moe::rd {
namespace {

static_assert(sizeof(block_q8_1) == 36);
constexpr int kWarps = 8, kRows = 2;   // a block: 8 warps of two output rows

__global__ void __launch_bounds__(256) quant_kernel(const float* x, block_q8_1* y, size_t blocks) {
    const size_t b = (size_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= blocks) return;
    const int lane = threadIdx.x & 31;
    const float v = x[b * 32 + lane];
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float d = m / 127.0f;
    const int q = d > 0.0f ? (int) roundf(v / d) : 0;
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    y[b].qs[lane] = (int8_t) q;
    if (lane == 0) y[b].ds = make_half2(__float2half(d), __float2half(d * sum));
}

template <ggml_type T> struct Dot;
#define NC_DOT(T, fn, vdr_) \
    template <> struct Dot<T> { \
        static constexpr int vdr = vdr_; \
        static __device__ __forceinline__ float at(const void* w, const block_q8_1* y, int kbx, int iqs) { return fn(w, y, kbx, iqs); } \
    };
NC_DOT(GGML_TYPE_Q2_K, vec_dot_q2_K_q8_1, VDR_Q2_K_Q8_1_MMVQ)
NC_DOT(GGML_TYPE_Q3_K, vec_dot_q3_K_q8_1, VDR_Q3_K_Q8_1_MMVQ)
NC_DOT(GGML_TYPE_Q4_K, vec_dot_q4_K_q8_1, VDR_Q4_K_Q8_1_MMVQ)
NC_DOT(GGML_TYPE_Q5_K, vec_dot_q5_K_q8_1, VDR_Q5_K_Q8_1_MMVQ)
NC_DOT(GGML_TYPE_Q6_K, vec_dot_q6_K_q8_1, VDR_Q6_K_Q8_1_MMVQ)
NC_DOT(GGML_TYPE_IQ1_S, vec_dot_iq1_s_q8_1, VDR_IQ1_S_Q8_1_MMVQ)
NC_DOT(GGML_TYPE_IQ2_XXS, vec_dot_iq2_xxs_q8_1, VDR_IQ2_XXS_Q8_1_MMVQ)
NC_DOT(GGML_TYPE_IQ2_XS, vec_dot_iq2_xs_q8_1, VDR_IQ2_XS_Q8_1_MMVQ)
NC_DOT(GGML_TYPE_IQ2_S, vec_dot_iq2_s_q8_1, VDR_IQ2_S_Q8_1_MMVQ)
NC_DOT(GGML_TYPE_IQ3_XXS, vec_dot_iq3_xxs_q8_1, VDR_IQ3_XXS_Q8_1_MMVQ)
NC_DOT(GGML_TYPE_IQ3_S, vec_dot_iq3_s_q8_1, VDR_IQ3_S_Q8_1_MMVQ)
NC_DOT(GGML_TYPE_IQ4_XS, vec_dot_iq4_xs_q8_1, VDR_IQ4_XS_Q8_1_MMVQ)
#undef NC_DOT

template <ggml_type T, int EPI>
__global__ void __launch_bounds__(32 * kWarps) pick_kernel(const PickArgs a) {
    const int warp = threadIdx.x >> 5, tid = threadIdx.x & 31, i = (int) blockIdx.y;
    const int o0 = ((int) blockIdx.x * kWarps + warp) * kRows;
    if (o0 >= a.out) return;
    const uint8_t* w = a.w;
    if (a.ids) {
        const int e = a.ids[i];
        if (e < 0) return;
        w = a.tab ? a.tab[e] : a.w + (size_t) e * a.w_e;
        if (!w) return;
    }
    using D = Dot<T>;
    constexpr int qk = ggml_cuda_type_traits<T>::qk, qi = ggml_cuda_type_traits<T>::qi, step = D::vdr * 32 / qi;
    const block_q8_1* y = static_cast<const block_q8_1*>(a.xq) + (size_t) (i / a.per_x) * (a.in / 32);
    const int blocks = a.in / qk, iqs = D::vdr * (tid % (qi / D::vdr)), nrow = min(kRows, a.out - o0);
    float acc[kRows] = {0.0f};
    for (int b = tid / (qi / D::vdr); b < blocks; b += step)
#pragma unroll
        for (int r = 0; r < kRows; ++r)
            if (r < nrow) acc[r] += D::at(w + (size_t) (o0 + r) * a.w_row, y + (size_t) b * (qk / 32), b, iqs);
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (tid != 0 || r >= nrow) continue;
        const size_t at = (size_t) i * a.out + o0 + r;
        if constexpr (EPI == 1) {
            v = tanhf(v / a.clamp) * a.clamp;
            v = v > 0.0f ? v * v : 0.0f;
        }
        if constexpr (EPI == 2) v += a.add[at];
        a.y[at] = v;
    }
}

template <ggml_type T>
void launch(int epi, const PickArgs& a, int items, cudaStream_t s) {
    const dim3 g((unsigned) ((a.out + kWarps * kRows - 1) / (kWarps * kRows)), (unsigned) items);
    if (epi == 0) pick_kernel<T, 0><<<g, 32 * kWarps, 0, s>>>(a);
    else if (epi == 1) pick_kernel<T, 1><<<g, 32 * kWarps, 0, s>>>(a);
    else pick_kernel<T, 2><<<g, 32 * kWarps, 0, s>>>(a);
}

// null is the calling thread's stream, as in the library that calls (the legacy one cannot be recorded into a step)
cudaStream_t own(void* s) {
#if defined(__CUDACC__)
    if (!s) return cudaStreamPerThread;
#endif
    return (cudaStream_t) s;
}
bool type(uint32_t t, int in) {
    switch ((ggml_type) t) {
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_XS: return in % 256 == 0;
        default: return false;
    }
}
void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk moe picks: ") + what + ": " + cudaGetErrorString(e));
}
void quant(const float* x, void* xq, size_t values, void* stream) {
    const size_t n = values / 32;
    quant_kernel<<<(unsigned) ((n + 7) / 8), 256, 0, own(stream)>>>(x, static_cast<block_q8_1*>(xq), n);
    ck("quant");
}
void run(uint32_t t, int epi, const PickArgs& a, int items, void* stream) {
    const cudaStream_t s = own(stream);
    switch ((ggml_type) t) {
        case GGML_TYPE_Q2_K: launch<GGML_TYPE_Q2_K>(epi, a, items, s); break;
        case GGML_TYPE_Q3_K: launch<GGML_TYPE_Q3_K>(epi, a, items, s); break;
        case GGML_TYPE_Q4_K: launch<GGML_TYPE_Q4_K>(epi, a, items, s); break;
        case GGML_TYPE_Q5_K: launch<GGML_TYPE_Q5_K>(epi, a, items, s); break;
        case GGML_TYPE_Q6_K: launch<GGML_TYPE_Q6_K>(epi, a, items, s); break;
        case GGML_TYPE_IQ1_S: launch<GGML_TYPE_IQ1_S>(epi, a, items, s); break;
        case GGML_TYPE_IQ2_XXS: launch<GGML_TYPE_IQ2_XXS>(epi, a, items, s); break;
        case GGML_TYPE_IQ2_XS: launch<GGML_TYPE_IQ2_XS>(epi, a, items, s); break;
        case GGML_TYPE_IQ2_S: launch<GGML_TYPE_IQ2_S>(epi, a, items, s); break;
        case GGML_TYPE_IQ3_XXS: launch<GGML_TYPE_IQ3_XXS>(epi, a, items, s); break;
        case GGML_TYPE_IQ3_S: launch<GGML_TYPE_IQ3_S>(epi, a, items, s); break;
        case GGML_TYPE_IQ4_XS: launch<GGML_TYPE_IQ4_XS>(epi, a, items, s); break;
        default: throw std::runtime_error("nemochonk moe picks: no product for type " + std::to_string(t));
    }
    ck("run");
}

}  // namespace

void install_picks() { pick_hooks() = {type, quant, run}; }

}  // namespace nemochonk::moe::rd
