// src/kernels/cuda/mmvq_tc.cu - see include/saguaro/kernels/mmvq_tc.hpp.  A HIP build takes mmvq_tc_rdna4.cuh instead.
#include "saguaro/kernels/mmvq_tc.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#if !defined(__HIPCC__)
#include <cuda_fp16.h>
#endif

namespace maya::kernels {

#if !defined(__HIPCC__)
namespace {

int g_ksplit = 0, g_groups = 0; // mmvq_tc_tune

struct Q81 {
    half2 ds;
    int qs[8];
};
static_assert(sizeof(Q81) == 36);

// The copy, per group of 8 columns and per 32-value block: 64 code words (two mma B fragments: lane l holds column
// l / 4, fragment i the block's word 2 (l % 4) + i - the weights' order below), then 4 float4 {d[2q], d[2q+1], d * sum[2q], d * sum[2q+1]}.
constexpr int kCodeWords = 64, kGroupBytes = 64 * 4 + 4 * 16;

struct Act {
    const int* codes;
    const float4* scales;
};
__host__ __device__ inline Act act_parts(const void* p, int nb, int groups) {
    const int* c = static_cast<const int*>(p);
    return {c, reinterpret_cast<const float4*>(c + std::size_t(groups) * nb * kCodeWords)};
}

/// One warp per (group, 32-value block).
__global__ void prepare_kernel(const Q81* __restrict__ x, void* __restrict__ out, int nb, int ncols, int groups) {
    const int id = int(blockIdx.x) * int(blockDim.x >> 5) + int(threadIdx.x >> 5);
    if (id >= groups * nb) return;
    const int l = int(threadIdx.x) & 31, g = id / nb, b = id % nb, c = 8 * g + l / 4, q = l & 3;
    const Act a = act_parts(out, nb, groups);
    int w0 = 0, w1 = 0;
    float d = 0.0f;
    if (c < ncols) {
        const Q81& k = x[std::size_t(c) * nb + b];
        w0 = k.qs[2 * q];
        w1 = k.qs[2 * q + 1];
        d = __low2float(k.ds);
    }
    int* codes = const_cast<int*>(a.codes) + std::size_t(id) * kCodeWords;
    codes[l] = w0;
    codes[32 + l] = w1;
#if __CUDA_ARCH__ >= 610
    int s = __dp4a(w0, 0x01010101, __dp4a(w1, 0x01010101, 0));
#else
    int s = 0;   // never launched below 7.5
#endif
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    if (q == 0) {
        float* sc = const_cast<float*>(reinterpret_cast<const float*>(a.scales + std::size_t(id) * 4 + (l / 8)));
        const int o = (l / 4) & 1;
        sc[o] = d;
        sc[2 + o] = d * float(s);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
/// d += A (16 rows x 16 u8) * B (16 s8 x 8 columns); lane l: rows l / 4 and l / 4 + 8, columns 2 (l % 4) and + 1.
/// Two m8n8k16: the int8 m16 forms start at compute capability 8.0.
__device__ __forceinline__ void mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(b));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
        : "+r"(d[2]), "+r"(d[3])
        : "r"(a1), "r"(b));
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
/// d = A (16 rows x 8 f16) * B (8 f16 x 8 columns) in f32; the lanes hold rows and columns as in mma16.
__device__ __forceinline__ void mma8f(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b));
}
__device__ __forceinline__ uint32_t f16_pair(float a, float b) {
    const half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ half sat_half(float v) { return __float2half(fmaxf(-65504.0f, fminf(65504.0f, v))); }
/// 1.5 * 2^23: an integer sum below 2^22 added to these bits is that sum as a float, plus 1.5 * 2^23.  A plain add
/// takes it off again, cheaper than the conversion instruction.
constexpr int kIntBase = 0x4b400000;
__device__ __forceinline__ float int_sum(int d) { return __int_as_float(d) - 12582912.0f; }
/// A 6-bit scale or min as a float, the same way.
__device__ __forceinline__ float byte_float(uint32_t v) { return __int_as_float(int(v | 0x4b000000u)) - 8388608.0f; }
#endif

// A weight row's 256-value block: the 16-byte head (d, dmin, 6-bit scales and mins) and the code words.  A lane takes
// two neighbouring words of a 32-byte group in one load: an mma sums over k in any order both sides agree on.
struct Q4K {
    static constexpr int kInts = 36;
    __device__ static uint2 load(const uint32_t* b, int p, int q) {
        return *reinterpret_cast<const uint2*>(b + 4 + 8 * p + 2 * q);
    }
    __device__ static uint32_t codes(uint32_t v, int h, uint32_t, int) {
        return (v >> (4 * h)) & 0x0f0f0f0fu;
    }
    __device__ static uint2 high(const uint32_t*, int) { return {0u, 0u}; }
};
struct Q5K {
    static constexpr int kInts = 44;
    __device__ static uint2 load(const uint32_t* b, int p, int q) {
        return *reinterpret_cast<const uint2*>(b + 12 + 8 * p + 2 * q);
    }
    // the fifth bits: bit j of byte i is value i of the block's j-th 32
    __device__ static uint2 high(const uint32_t* b, int q) { return *reinterpret_cast<const uint2*>(b + 4 + 2 * q); }
    __device__ static uint32_t codes(uint32_t v, int h, uint32_t hi, int j) {
        return ((v >> (4 * h)) & 0x0f0f0f0fu) | (((hi >> j) & 0x01010101u) << 4);
    }
};

/// A warp takes 16 rows and every ks-th 256-value block of them; the ks warps' sums meet in shared memory.  The ks warps
/// so read neighbouring blocks at the same time: with each on its own run of blocks a T4 reads up to a third slower.
/// G groups of 8 columns, W warps a block, R blocks an SM (512 threads of 128 registers fill it).
template <typename F, int G, int W, int R>
__global__ __launch_bounds__(W * 32, R) void mmvq_tc_kernel(const uint32_t* __restrict__ w, const int* __restrict__ codes,
                                                            const float4* __restrict__ scales, float* __restrict__ y,
                                                            int n_in, int n_out, int ncols, int ks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int kAcc = 4 * G;   // a lane's sums: rows l / 4 and l / 4 + 8, two columns a group
    __shared__ float part[W][kAcc][32];
    const int l = int(threadIdx.x) & 31, wid = int(threadIdx.x) >> 5, q = l & 3;
    const int gw = int(blockIdx.x) * W + wid, kpart = gw % ks, row0 = gw / ks * 16;
    const bool live = row0 < n_out;
    const int nb = n_in / 32, bpr = n_in / 256;
    float acc[G][2][2];
#pragma unroll
    for (int g = 0; g < G; ++g) acc[g][0][0] = acc[g][0][1] = acc[g][1][0] = acc[g][1][1] = 0.0f;
    if (live) {
        const uint32_t* b = w + (std::size_t(row0 + l / 4 < n_out ? row0 + l / 4 : n_out - 1) * bpr + kpart) * F::kInts;
        // from a lane's first row to its second; past the end: the last row again
        const std::ptrdiff_t down = std::ptrdiff_t(max(0, min(8, n_out - 1 - (row0 + l / 4)))) * bpr * F::kInts;
        const int* cp = codes + std::size_t(8 * kpart) * kCodeWords + l;
        const float4* sp = scales + std::size_t(8 * kpart) * 4 + q;
        for (int kb = kpart; kb < bpr; kb += ks) {
            uint2 v[4][2], hi[2];
            uint32_t sc[2][2], mn[2][2];
            float ds[2], dm[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint32_t* at = r ? b + down : b;
                const uint4 h = *reinterpret_cast<const uint4*>(at);
                hi[r] = F::high(at, q);
#pragma unroll
                for (int p = 0; p < 4; ++p) v[p][r] = F::load(at, p, q);
                const half2 dd = *reinterpret_cast<const half2*>(&h.x);
                ds[r] = __low2float(dd);
                dm[r] = __high2float(dd);
                sc[r][0] = h.y & 0x3f3f3f3fu;
                mn[r][0] = h.z & 0x3f3f3f3fu;
                sc[r][1] = (h.w & 0x0f0f0f0fu) | ((h.y & 0xc0c0c0c0u) >> 2);
                mn[r][1] = ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z & 0xc0c0c0c0u) >> 2);
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int j = 2 * p + h;
                    uint32_t a[2][2];
                    float fs[2], fm[2];
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        a[r][0] = F::codes(v[p][r].x, h, hi[r].x, j);
                        a[r][1] = F::codes(v[p][r].y, h, hi[r].y, j);
                        fs[r] = ds[r] * byte_float((sc[r][p >> 1] >> (8 * (j & 3))) & 0xffu);
                        fm[r] = dm[r] * byte_float((mn[r][p >> 1] >> (8 * (j & 3))) & 0xffu);
                    }
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        const int* c = cp + (std::size_t(g) * nb + j) * kCodeWords;
                        const float4 s = sp[(std::size_t(g) * nb + j) * 4];
                        int d[4] = {kIntBase, kIntBase, kIntBase, kIntBase};
                        mma16(d, a[0][0], a[1][0], c[0]);
                        mma16(d, a[0][1], a[1][1], c[32]);
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            acc[g][r][0] += fs[r] * s.x * int_sum(d[2 * r]) - fm[r] * s.z;
                            acc[g][r][1] += fs[r] * s.y * int_sum(d[2 * r + 1]) - fm[r] * s.w;
                        }
                    }
                }
            }
            b += ks * F::kInts;
            cp += ks * 8 * kCodeWords;
            sp += ks * 8 * 4;
        }
    }
    float* f = &acc[0][0][0];
    if (ks > 1) {
#pragma unroll
        for (int i = 0; i < kAcc; ++i) part[wid][i][l] = f[i];
        __syncthreads();
        if (kpart != 0) return;
        for (int k = 1; k < ks; ++k)
#pragma unroll
            for (int i = 0; i < kAcc; ++i) f[i] += part[wid + k][i][l];
    }
    if (!live) return;
#pragma unroll
    for (int i = 0; i < kAcc; ++i) {
        const int g = i / 4, row = row0 + 8 * ((i / 2) & 1) + l / 4, c = 8 * g + 2 * q + (i & 1);
        if (row < n_out && c < ncols) y[std::size_t(c) * n_out + row] = f[i];
    }
#endif
}

/// The wide form, for the prompt reads: a block is W tiles of 16 rows over G groups of 8 columns.  The columns' codes
/// and scales of one 256-value step go through shared memory once for all its rows, a weight block is read once for
/// all its columns.  Blocks of one row range lie side by side, so the weights come from L2 after the first.
/// 512 threads of 128 registers fill a T4's SM: the launch bound holds the compiler to that.  S: the 256-value steps
/// staged at a time.  Against the narrow form the minimums' term is rounded to FP16 (~5e-4 of the output's RMS).
template <typename F, int W, int G, int S>
__global__ __launch_bounds__(W * 32, 16 / W) void mmq_tc_kernel(const uint32_t* __restrict__ w, const int* __restrict__ codes,
                              const float4* __restrict__ scales, float* __restrict__ y, int n_in, int n_out,
                              int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ int4 s_codes[S][8 * G * 16];   // [step][block j][group][lane]: its two words
    __shared__ float2 s_scales[S][8 * G * 4];
    __shared__ half s_sums[S][G * 8 * 8];     // [group][column][block j]: d * sum
    const int l = int(threadIdx.x) & 31, wid = int(threadIdx.x) >> 5, q = l & 3;
    const int g0 = int(blockIdx.x) * G, row0 = (int(blockIdx.y) * W + wid) * 16;
    const int nb = n_in / 32, bpr = n_in / 256;
    const bool live = row0 < n_out;
    float acc[G][2][2];
#pragma unroll
    for (int g = 0; g < G; ++g) acc[g][0][0] = acc[g][0][1] = acc[g][1][0] = acc[g][1][1] = 0.0f;
    const uint32_t* base[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) base[r] = w + std::size_t(min(row0 + 8 * r + l / 4, n_out - 1)) * bpr * F::kInts;
    const int t = int(threadIdx.x), nt = 32 * W;
    for (int kb = 0; kb < bpr; ++kb) {
        // the weight block first: its loads are under way while the columns are staged
        uint2 v[4][2], hi[2];
        uint4 head[2];
        const std::size_t wb = std::size_t(kb) * F::kInts;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            head[r] = *reinterpret_cast<const uint4*>(base[r] + wb);
            hi[r] = F::high(base[r] + wb, q);
#pragma unroll
            for (int p = 0; p < 4; ++p) v[p][r] = F::load(base[r] + wb, p, q);
        }
        const int at_s = kb % S;
        if (at_s == 0) {   // the next S steps of the columns
            const int ns = min(S, bpr - kb);
            __syncthreads();
            for (int i = t; i < ns * G * 64; i += nt) {
                const int st = i / (G * 64), g = (i >> 6) % G, j = (i >> 3) & 7, r = i & 7;
                const int4* const c = reinterpret_cast<const int4*>(codes + ((std::size_t(g0 + g) * nb + 8 * (kb + st) + j) * kCodeWords));
                const int4 x = c[r], y1 = c[8 + r];
                int4* const o = s_codes[st] + (j * G + g) * 16 + 2 * r;
                o[0] = make_int4(x.x, y1.x, x.y, y1.y);
                o[1] = make_int4(x.z, y1.z, x.w, y1.w);
            }
            for (int i = t; i < ns * G * 32; i += nt) {
                const int st = i / (G * 32), g = (i >> 5) % G, r = i & 31;
                const float4 s = scales[(std::size_t(g0 + g) * nb + 8 * (kb + st)) * 4 + r];
                s_scales[st][((r >> 2) * G + g) * 4 + (r & 3)] = make_float2(s.x, s.y);
                s_sums[st][(g * 8 + 2 * (r & 3)) * 8 + (r >> 2)] = sat_half(s.z);
                s_sums[st][(g * 8 + 2 * (r & 3) + 1) * 8 + (r >> 2)] = sat_half(s.w);
            }
            __syncthreads();
        }
        if (!live) continue;
        uint32_t sc[2][2], mn[2][2];
        float ds[2], dm[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint4 h = head[r];
            const half2 dd = *reinterpret_cast<const half2*>(&h.x);
            ds[r] = __low2float(dd);
            dm[r] = __high2float(dd);
            sc[r][0] = h.y & 0x3f3f3f3fu;
            mn[r][0] = h.z & 0x3f3f3f3fu;
            sc[r][1] = (h.w & 0x0f0f0f0fu) | ((h.y & 0xc0c0c0c0u) >> 2);
            mn[r][1] = ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z & 0xc0c0c0c0u) >> 2);
        }
        // the minimums of all 8 blocks at once
        uint32_t am[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint32_t m2 = mn[r][q >> 1] >> (16 * (q & 1));
            am[r] = f16_pair(float(m2 & 0xffu), float((m2 >> 8) & 0xffu));
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float pm[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma8f(pm, am[0], am[1], reinterpret_cast<const uint32_t*>(s_sums[at_s])[g * 32 + l]);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[g][i >> 1][i & 1] -= dm[i >> 1] * pm[i];
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int j = 2 * p + h;
                uint32_t a[2][2];
                float fs[2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    a[r][0] = F::codes(v[p][r].x, h, hi[r].x, j);
                    a[r][1] = F::codes(v[p][r].y, h, hi[r].y, j);
                    fs[r] = ds[r] * float((sc[r][p >> 1] >> (8 * (j & 3))) & 0xffu);
                }
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const int2 c = reinterpret_cast<const int2*>(s_codes[at_s])[(j * G + g) * 32 + l];
                    const float2 s = s_scales[at_s][(j * G + g) * 4 + q];
                    int d[4] = {kIntBase, kIntBase, kIntBase, kIntBase};
                    mma16(d, a[0][0], a[1][0], c.x);
                    mma16(d, a[0][1], a[1][1], c.y);
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        acc[g][r][0] += fs[r] * s.x * int_sum(d[2 * r]);
                        acc[g][r][1] += fs[r] * s.y * int_sum(d[2 * r + 1]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = row0 + 8 * (i / 2) + l / 4, c = 8 * (g0 + g) + 2 * q + (i & 1);
            if (row < n_out && c < ncols) y[std::size_t(c) * n_out + row] = acc[g][i / 2][i & 1];
        }
#endif
}

struct Call {
    const void* w;
    const int* codes;
    const float4* scales;
    float* y;
    int n_in, n_out, ncols, ks;
    cudaStream_t s;
};

template <typename F, int G, int W>
void launch(const Call& c) {
    const unsigned blocks = unsigned(((c.n_out + 15) / 16 * c.ks + W - 1) / W);
    mmvq_tc_kernel<F, G, W, 16 / W><<<blocks, W * 32, 0, c.s>>>(static_cast<const uint32_t*>(c.w), c.codes, c.scales,
                                                               c.y, c.n_in, c.n_out, c.ncols, c.ks);
}

template <typename F>
void launch_g(int g, const Call& c) {
    if (c.ks == 8) g == 1 ? launch<F, 1, 8>(c) : launch<F, 2, 8>(c);
    else g == 1 ? launch<F, 1, 4>(c) : launch<F, 2, 4>(c);
}

void launch_check() {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mmvq_tc launch: ") + cudaGetErrorString(e));
}

void require_shape(int n_in, int ncols) {
    if (n_in <= 0 || n_in % 256 != 0 || ncols < 1 || ncols > kMmvqTcMaxRows)
        throw std::invalid_argument("mmvq_tc: n_in must be a multiple of 256 and ncols 1..64");
}

/// Past this many columns the prompt reads' kernel, whose block takes 32 or 64 at once, beats a launch for every 16 (not
/// for q and gate: too few rows).  Its minimums go through FP16: ~5e-4 of the RMS off native_mmvq, the others ~1e-6.
constexpr int kNarrowCols = 16;
/// The groups of 8 columns an activation copy holds: whole blocks of the wide form past the narrow one.
int act_groups(int ncols) { return ncols > 32 ? 8 : ncols > kNarrowCols ? 4 : (ncols + 7) / 8; }

template <typename F>
void launch_wide(const void* w, const Act& a, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const auto go = [&]<int W, int G, int S>() {
        const dim3 grid(unsigned((ncols + 8 * G - 1) / (8 * G)), unsigned((n_out + 16 * W - 1) / (16 * W)));
        mmq_tc_kernel<F, W, G, S><<<grid, W * 32, 0, s>>>(static_cast<const uint32_t*>(w), a.codes, a.scales, y, n_in,
                                                      n_out, ncols);
    };
    // Measured on a T4 at 256 rows (glm_read_bench): one block an SM with the columns staged two steps at a time; the
    // narrow k / v take small blocks, to have enough of them.  To 32 columns (a verify window of several chats, the
    // drafter's blocks): the block of 32, 0.55-0.75 of two narrow launches
    const int form = g_ksplit ? g_ksplit : n_out < 1024 ? 442 : ncols > 32 ? 1682 : n_out < 8192 ? 441 : 841;
    if (form == 442) go.template operator()<4, 4, 2>();
    else if (form == 441) go.template operator()<4, 4, 1>();
    else if (form == 841) go.template operator()<8, 4, 1>();
    else if (form == 881) go.template operator()<8, 8, 1>();
    else go.template operator()<16, 8, 2>();
}

enum Units { kNone = 0, kDp4a = 1, kMma = 2 };   // INT8 dot products from 6.1, integer tensor cores from 7.5
Units device_units() {
    static int cc[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return kNone;
    if (cc[dev] == 0) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
            return kNone;
        cc[dev] = maj * 10 + mnr;
    }
    return cc[dev] >= 75 ? kMma : cc[dev] >= 61 ? kDp4a : kNone;
}

#include "mmvq_tc_dp4a.cuh"

}  // namespace

bool mmvq_tc_supported(int type, const void* weights, int n_in, int ncols) {
    return (type == 12 || type == 13) && n_in > 0 && n_in % 256 == 0 && ncols >= 1 && ncols <= kMmvqTcMaxRows &&
           reinterpret_cast<std::uintptr_t>(weights) % 16 == 0 && device_units() != kNone;
}

std::size_t mmvq_tc_act_bytes(int n_in, int ncols) {
    require_shape(n_in, ncols);
    return std::size_t(act_groups(ncols)) * std::size_t(n_in / 32) * kGroupBytes;
}

void mmvq_tc_prepare(const void* x_q8_1, void* x_tc, int n_in, int ncols, void* stream) {
    require_shape(n_in, ncols);
    const int nb = n_in / 32, groups = act_groups(ncols);
    if (device_units() == kDp4a) {
        dp4a::prepare(x_q8_1, x_tc, n_in, ncols, 8 * groups, static_cast<cudaStream_t>(stream));
        return launch_check();
    }
    prepare_kernel<<<unsigned((groups * nb + 3) / 4), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const Q81*>(x_q8_1), x_tc, nb, ncols, groups);
    launch_check();
}

void mmvq_tc(int type, const void* weights, const void* x_tc, float* y, int n_in, int n_out, int ncols,
             void* stream) {
    require_shape(n_in, ncols);
    // Measured on a T4 (glm_rows_bench --tune): a few long rows want the K split to fill the card.  The narrow form
    // takes 16 columns a launch: a third group no longer fits the registers.
    const int ks = g_ksplit ? g_ksplit : n_out < 1024 ? 8 : 4;
    if (type != 12 && type != 13) throw std::invalid_argument("mmvq_tc: Q4_K or Q5_K");
    if (device_units() == kDp4a) {
        dp4a::run(type, weights, x_tc, y, n_in, n_out, ncols, static_cast<cudaStream_t>(stream));
        return launch_check();
    }
    const int nb = n_in / 32, all = act_groups(ncols), step = g_groups ? g_groups : 2;
    const Act act = act_parts(x_tc, nb, all);
    if (ncols > kNarrowCols && n_out >= 4096 && g_groups == 0) {
        const auto wide = type == 12 ? launch_wide<Q4K> : launch_wide<Q5K>;
        wide(weights, act, y, n_in, n_out, ncols, static_cast<cudaStream_t>(stream));
        launch_check();
        return;
    }
    for (int g = 0; 8 * g < ncols; g += step) {
        const int left = ncols - 8 * g, n = left < 8 * step ? left : 8 * step;
        const Call c{weights, act.codes + std::size_t(g) * nb * kCodeWords, act.scales + std::size_t(g) * nb * 4,
                     y + std::size_t(8 * g) * n_out, n_in, n_out, n, ks, static_cast<cudaStream_t>(stream)};
        if (type == 12) launch_g<Q4K>(act_groups(n), c);
        else launch_g<Q5K>(act_groups(n), c);
    }
    launch_check();
}

bool mmq_tc_supported(int type, const void* weights, int n_in) { return mmvq_tc_supported(type, weights, n_in, 1); }

std::size_t mmq_tc_act_bytes(int n_in, int ncols) {
    return std::size_t((ncols + 63) / 64 * 8) * std::size_t(n_in / 32) * kGroupBytes;
}

void mmq_tc_prepare(const void* x_q8_1, void* x_tc, int n_in, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 256 != 0 || ncols < 1) throw std::invalid_argument("mmq_tc: n_in must be a multiple of 256");
    const int nb = n_in / 32, groups = (ncols + 63) / 64 * 8;
    if (device_units() == kDp4a) {
        dp4a::prepare(x_q8_1, x_tc, n_in, ncols, 8 * groups, static_cast<cudaStream_t>(stream));
        return launch_check();
    }
    prepare_kernel<<<unsigned((groups * nb + 3) / 4), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const Q81*>(x_q8_1), x_tc, nb, ncols, groups);
    launch_check();
}

void mmq_tc(int type, const void* weights, const void* x_tc, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 256 != 0 || ncols < 1 || (type != 12 && type != 13))
        throw std::invalid_argument("mmq_tc: Q4_K or Q5_K, n_in a multiple of 256");
    if (device_units() == kDp4a) {
        dp4a::run(type, weights, x_tc, y, n_in, n_out, ncols, static_cast<cudaStream_t>(stream));
        return launch_check();
    }
    const Act act = act_parts(x_tc, n_in / 32, (ncols + 63) / 64 * 8);
    if (type == 12) launch_wide<Q4K>(weights, act, y, n_in, n_out, ncols, static_cast<cudaStream_t>(stream));
    else launch_wide<Q5K>(weights, act, y, n_in, n_out, ncols, static_cast<cudaStream_t>(stream));
    launch_check();
}

void mmvq_tc_tune(int ksplit, int groups) {
    g_ksplit = ksplit;
    g_groups = groups;
}

#endif

}  // namespace maya::kernels

#if defined(__HIPCC__)
#include "mmvq_tc_rdna4.cuh"
#endif
