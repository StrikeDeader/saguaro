// src/kernels/cuda/mmvq_tc_rdna4.cuh - mmvq_tc.hpp's entries on RDNA 4 (gfx12, wave32), included by mmvq_tc.cu in a HIP
// build.  v_wmma_i32_16x16x16_iu8: the 16 weight rows are the B operand (lane l: row l % 16, codes 8 (l / 16) .. + 7 of
// each 16), 16 activation columns the A operand, so a lane's 8 results share one weight row and a GGUF block's bytes
// are read in their own order.  Other AMD generations keep native_mmvq.
#include "saguaro/kernels/rdna_device.hpp"
#include "saguaro/kernels/rdna_wmma.hpp"

namespace maya::kernels {
namespace {

constexpr int kWarps = 8;       // warps a block of the narrow form
int g_ksplit = 0, g_groups = 0; // mmvq_tc_tune

struct Q81 {
    uint16_t d, s;
    uint32_t qs[8];
};
static_assert(sizeof(Q81) == 36);

// The copy, per group of 16 columns: the codes in fragment order, uint2 [block of 32][two k16 halves][lane]; d, float
// [block][column]; d * the code sum, FP16 [256-value step][lane][block of the step], lanes 16.. the rounding rest of
// lanes 0..'s (one 16-wide product then carries the sum in two parts).
constexpr int kGroupBytes = 512 + 64 + 64;   // a block of 32

struct Act {
    const uint2* codes;
    const float* d;
    const uint4* sums;
};
__host__ __device__ inline Act act_parts(const void* p, int nb, int groups) {
    const uint2* c = static_cast<const uint2*>(p);
    const float* d = reinterpret_cast<const float*>(c + std::size_t(groups) * nb * 64);
    return {c, d, reinterpret_cast<const uint4*>(d + std::size_t(groups) * nb * 16)};
}

/// One warp per (group, 32-value block).
__global__ void prepare_kernel(const Q81* __restrict__ x, void* __restrict__ out, int nb, int ncols, int groups) {
#if defined(__GFX12__)
    const int id = int(blockIdx.x) * int(blockDim.x >> 5) + int(threadIdx.x >> 5);
    if (id >= groups * nb) return;
    const int l = int(threadIdx.x) & 31, g = id / nb, b = id % nb, r = l & 15, hi = l >> 4, c = 16 * g + r;
    const Act a = act_parts(out, nb, groups);
    uint2 v[2] = {make_uint2(0u, 0u), make_uint2(0u, 0u)};
    float d = 0.0f;
    if (c < ncols) {
        const Q81& k = x[std::size_t(c) * nb + b];
        v[0] = make_uint2(k.qs[2 * hi], k.qs[2 * hi + 1]);
        v[1] = make_uint2(k.qs[4 + 2 * hi], k.qs[4 + 2 * hi + 1]);
        d = float(__builtin_bit_cast(_Float16, k.d));
    }
    uint2* const codes = const_cast<uint2*>(a.codes) + std::size_t(id) * 64;
    codes[l] = v[0];
    codes[32 + l] = v[1];
    int s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = i & 1 ? v[i >> 1].y : v[i >> 1].x;
        s += int(int8_t(w)) + int(int8_t(w >> 8)) + int(int8_t(w >> 16)) + int(int8_t(w >> 24));
    }
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    if (hi == 0) const_cast<float*>(a.d)[std::size_t(id) * 16 + r] = d;
    const float sum = d * float(s);
    const _Float16 top = _Float16(fmaxf(-65504.0f, fminf(65504.0f, sum)));
    const _Float16 part = hi == 0 ? top : _Float16(sum - float(top));
    auto* const sums = reinterpret_cast<_Float16*>(const_cast<uint4*>(a.sums) + (std::size_t(g) * (nb / 8) + b / 8) * 32 + l);
    sums[b & 7] = part;
#endif
}

#if defined(__GFX12__)
using i2v = int __attribute__((ext_vector_type(2)));
using i8v = int __attribute__((ext_vector_type(8)));
using h8v = _Float16 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ i8v mma_i8(uint2 a, uint2 b, i8v c) {   // a signed, b unsigned
    const i2v x = {int(a.x), int(a.y)}, y = {int(b.x), int(b.y)};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, x, false, y, c, false);
}
#endif

// A weight row's 256-value block: the lane's 8 bytes of either half (s) of the p-th 32 bytes, two blocks of 32 to a
// byte pair (h: the nibble).
struct Q4K {
    static constexpr int kInts = 36;
    __device__ static uint2 load(const uint32_t* b, int p, int s, int hi) {
        return *reinterpret_cast<const uint2*>(b + 4 + 8 * p + 4 * s + 2 * hi);
    }
    __device__ static uint2 high(const uint32_t*, int, int) { return make_uint2(0u, 0u); }
    __device__ static uint32_t codes(uint32_t v, int h, uint32_t, int) { return (v >> (4 * h)) & 0x0f0f0f0fu; }
};
struct Q5K {
    static constexpr int kInts = 44;
    __device__ static uint2 load(const uint32_t* b, int p, int s, int hi) {
        return *reinterpret_cast<const uint2*>(b + 12 + 8 * p + 4 * s + 2 * hi);
    }
    // the fifth bits: bit j of byte i is value i of the block's j-th 32
    __device__ static uint2 high(const uint32_t* b, int s, int hi) {
        return *reinterpret_cast<const uint2*>(b + 4 + 4 * s + 2 * hi);
    }
    __device__ static uint32_t codes(uint32_t v, int h, uint32_t hb, int j) {
        return ((v >> (4 * h)) & 0x0f0f0f0fu) | (((hb >> j) & 0x01010101u) << 4);
    }
};

#if defined(__GFX12__)
/// A lane's part of one weight block (its row's), loaded, and the block's sums added over G groups of 16 columns.
template <typename F>
struct Block {
    uint4 head;
    uint2 v[4][2], hb[2];
    __device__ __forceinline__ void load(const uint32_t* b, int hi) {
        head = *reinterpret_cast<const uint4*>(b);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            hb[s] = F::high(b, s, hi);
#pragma unroll
            for (int p = 0; p < 4; ++p) v[p][s] = F::load(b, p, s, hi);
        }
    }
    /// codes(g, j, s), d(g, j) (the lane's 8 columns'), sums(g): the activation's fragments
    template <int G, typename C, typename D, typename S>
    __device__ __forceinline__ void add(wmma_f8 (&acc)[G], const C& codes, const D& dcol, const S& sums) const {
        const float ds = float(__builtin_bit_cast(_Float16, (unsigned short) head.x));
        const float dm = float(__builtin_bit_cast(_Float16, (unsigned short) (head.x >> 16)));
        const uint32_t sc[2] = {head.y & 0x3f3f3f3fu, (head.w & 0x0f0f0f0fu) | ((head.y & 0xc0c0c0c0u) >> 2)};
        const uint32_t mn[2] = {head.z & 0x3f3f3f3fu, ((head.w >> 4) & 0x0f0f0f0fu) | ((head.z & 0xc0c0c0c0u) >> 2)};
        h8v m;
#pragma unroll
        for (int j = 0; j < 8; ++j) m[j] = _Float16(float((mn[j >> 2] >> (8 * (j & 3))) & 0xffu));
#pragma unroll
        for (int g = 0; g < G; ++g)
            acc[g] -= dm * __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(h8v, sums(g)), m, wmma_f8{});
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = j >> 1, h = j & 1;
            uint2 w[2];
#pragma unroll
            for (int s = 0; s < 2; ++s)
                w[s] = make_uint2(F::codes(v[p][s].x, h, hb[s].x, j), F::codes(v[p][s].y, h, hb[s].y, j));
            const float fs = ds * float((sc[j >> 2] >> (8 * (j & 3))) & 0xffu);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                i8v t = {0, 0, 0, 0, 0, 0, 0, 0};
                t = mma_i8(codes(g, j, 0), w[0], t);
                t = mma_i8(codes(g, j, 1), w[1], t);
                acc[g] += (fs * __builtin_convertvector(t, wmma_f8)) * dcol(g, j);
            }
        }
    }
};
#endif

/// Warp v of a block takes the tile of 16 rows (block * 8 + v) / ks and every ks-th 256-value block of it; the ks
/// warps' sums meet in shared memory.  G groups of 16 columns.
template <typename F, int G>
__global__ __launch_bounds__(kWarps * 32) void mmvq_tc_kernel(const uint32_t* __restrict__ w, const uint2* __restrict__ codes,
                                                              const float* __restrict__ dx, const uint4* __restrict__ sums,
                                                              float* __restrict__ y, int n_in, int n_out, int ncols, int ks) {
#if defined(__GFX12__)
    __shared__ wmma_f8 part[kWarps][G][32];
    const int l = int(threadIdx.x) & 31, wid = int(threadIdx.x) >> 5, r = l & 15, hi = l >> 4;
    const int gw = int(blockIdx.x) * kWarps + wid, kpart = gw % ks, row0 = gw / ks * 16;
    const bool live = row0 < n_out;
    const int nb = n_in / 32, bpr = n_in / 256;
    wmma_f8 acc[G];
#pragma unroll
    for (int g = 0; g < G; ++g) acc[g] = wmma_f8{};
    if (live && kpart < bpr) {
        const uint32_t* const base = w + std::size_t(min(row0 + r, n_out - 1)) * bpr * F::kInts;   // past the end: the last row again
        Block<F> next;
        next.load(base + std::size_t(kpart) * F::kInts, hi);
        for (int kb = kpart; kb < bpr; kb += ks) {
            const Block<F> b = next;
            if (kb + ks < bpr) next.load(base + std::size_t(kb + ks) * F::kInts, hi);   // in flight under this one's sums
            b.add(acc, [&](int g, int j, int s) { return codes[(std::size_t(g) * nb + 8 * kb + j) * 64 + 32 * s + l]; },
                  [&](int g, int j) { return *reinterpret_cast<const wmma_f8*>(dx + (std::size_t(g) * nb + 8 * kb + j) * 16 + 8 * hi); },
                  [&](int g) { return sums[(std::size_t(g) * bpr + kb) * 32 + l]; });
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) part[wid][g][l] = acc[g];
    lds_sync();
    if (kpart != 0 || !live) return;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        for (int k = 1; k < ks; ++k) acc[g] += part[wid + k][g][l];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = 16 * g + 8 * hi + i;
            if (row0 + r < n_out && c < ncols) y[std::size_t(c) * n_out + row0 + r] = acc[g][i];
        }
    }
#endif
}

/// The wide form, for the prompt reads: a block is W tiles of 16 rows over G groups of 16 columns, whose fragments go
/// through shared memory once for all its rows, S steps of 256 values at a time.  Blocks of one row range lie side by
/// side, so the weights come from the cache after the first.
template <typename F, int W, int G, int S>
__global__ __launch_bounds__(W * 32) void mmq_tc_kernel(const uint32_t* __restrict__ w, const uint2* __restrict__ codes,
                                                        const float* __restrict__ dx, const uint4* __restrict__ sums,
                                                        float* __restrict__ y, int n_in, int n_out, int ncols) {
#if defined(__GFX12__)
    __shared__ uint4 s_codes[S][G][256];   // [step][group]: 8 blocks x 2 halves x 32 lanes of uint2
    __shared__ uint4 s_d[S][G][32];        // 8 blocks x 16 columns
    __shared__ uint4 s_sums[S][G][32];
    const int l = int(threadIdx.x) & 31, wid = int(threadIdx.x) >> 5, r = l & 15, hi = l >> 4;
    const int g0 = int(blockIdx.x) * G, row0 = (int(blockIdx.y) * W + wid) * 16;
    const int nb = n_in / 32, bpr = n_in / 256;
    const bool live = row0 < n_out;
    wmma_f8 acc[G];
#pragma unroll
    for (int g = 0; g < G; ++g) acc[g] = wmma_f8{};
    const uint32_t* const base = w + std::size_t(min(row0 + r, n_out - 1)) * bpr * F::kInts;
    const int t = int(threadIdx.x), nt = 32 * W;
    Block<F> next;
    next.load(base, hi);
    for (int kb = 0; kb < bpr; ++kb) {
        const Block<F> b = next;
        if (kb + 1 < bpr) next.load(base + std::size_t(kb + 1) * F::kInts, hi);
        const int at = kb % S;
        if (at == 0) {   // the next S steps of the columns
            const int ns = min(S, bpr - kb);
            lds_sync();
            for (int i = t; i < ns * G * 256; i += nt) {
                const int st = i / (G * 256), g = (i / 256) % G;
                s_codes[st][g][i & 255] = reinterpret_cast<const uint4*>(codes + (std::size_t(g0 + g) * nb + 8 * (kb + st)) * 64)[i & 255];
            }
            for (int i = t; i < ns * G * 32; i += nt) {
                const int st = i / (G * 32), g = (i / 32) % G;
                s_d[st][g][i & 31] = reinterpret_cast<const uint4*>(dx + (std::size_t(g0 + g) * nb + 8 * (kb + st)) * 16)[i & 31];
                s_sums[st][g][i & 31] = sums[(std::size_t(g0 + g) * bpr + kb + st) * 32 + (i & 31)];
            }
            lds_sync();
        }
        if (!live) continue;
        b.add(acc, [&](int g, int j, int s) { return reinterpret_cast<const uint2*>(s_codes[at][g])[j * 64 + 32 * s + l]; },
              [&](int g, int j) { return *reinterpret_cast<const wmma_f8*>(reinterpret_cast<const float*>(s_d[at][g]) + j * 16 + 8 * hi); },
              [&](int g) { return s_sums[at][g][l]; });
    }
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = 16 * (g0 + g) + 8 * hi + i;
            if (row0 + r < n_out && c < ncols) y[std::size_t(c) * n_out + row0 + r] = acc[g][i];
        }
#endif
}

void launch_check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void require_shape(int n_in, int ncols) {
    if (n_in <= 0 || n_in % 256 != 0 || ncols < 1 || ncols > kMmvqTcMaxRows)
        throw std::invalid_argument("mmvq_tc: n_in must be a multiple of 256 and ncols 1..64");
}

int narrow_groups(int ncols) { return (ncols + 15) / 16; }
int wide_groups(int ncols) { return (ncols + 63) / 64 * 4; }

void prepare(const void* x, void* xt, int n_in, int ncols, int groups, void* stream) {
    const int nb = n_in / 32;
    prepare_kernel<<<unsigned((groups * nb + 3) / 4), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const Q81*>(x), xt, nb, ncols, groups);
    launch_check("mmvq_tc prepare");
}

template <typename F>
void launch_narrow(const void* w, const Act& a, float* y, int n_in, int n_out, int ncols, int ks, cudaStream_t s) {
    const unsigned blocks = unsigned(((n_out + 15) / 16 * ks + kWarps - 1) / kWarps);
    const auto go = [&]<int G>() {
        mmvq_tc_kernel<F, G><<<blocks, kWarps * 32, 0, s>>>(static_cast<const uint32_t*>(w), a.codes, a.d, a.sums, y,
                                                           n_in, n_out, ncols, ks);
    };
    switch (narrow_groups(ncols)) {
        case 1: go.template operator()<1>(); break;
        case 2: go.template operator()<2>(); break;
        case 3: go.template operator()<3>(); break;
        default: go.template operator()<4>(); break;
    }
}

template <typename F>
void launch_wide(const void* w, const Act& a, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const auto go = [&]<int W, int G, int S>() {
        const dim3 grid(unsigned((ncols + 16 * G - 1) / (16 * G)), unsigned((n_out + 16 * W - 1) / (16 * W)));
        mmq_tc_kernel<F, W, G, S><<<grid, W * 32, 0, s>>>(static_cast<const uint32_t*>(w), a.codes, a.d, a.sums, y,
                                                      n_in, n_out, ncols);
    };
    switch (g_ksplit ? g_ksplit : 841) {   // warps, groups of 16 columns, steps staged
        case 421: go.template operator()<4, 2, 1>(); break;
        case 441: go.template operator()<4, 4, 1>(); break;
        case 1641: go.template operator()<16, 4, 1>(); break;
        case 842: go.template operator()<8, 4, 2>(); break;
        default: go.template operator()<8, 4, 1>(); break;
    }
}

bool type_ok(int type) { return type == 12 || type == 13; }

}  // namespace

bool mmvq_tc_supported(int type, const void* weights, int n_in, int ncols) {
    return type_ok(type) && n_in > 0 && n_in % 256 == 0 && ncols >= 1 && ncols <= kMmvqTcMaxRows &&
           reinterpret_cast<std::uintptr_t>(weights) % 16 == 0 && rdna4_device();
}
std::size_t mmvq_tc_act_bytes(int n_in, int ncols) {
    require_shape(n_in, ncols);
    return std::size_t(narrow_groups(ncols)) * std::size_t(n_in / 32) * kGroupBytes;
}
void mmvq_tc_prepare(const void* x_q8_1, void* x_tc, int n_in, int ncols, void* stream) {
    require_shape(n_in, ncols);
    prepare(x_q8_1, x_tc, n_in, ncols, narrow_groups(ncols), stream);
}
void mmvq_tc(int type, const void* weights, const void* x_tc, float* y, int n_in, int n_out, int ncols, void* stream) {
    require_shape(n_in, ncols);
    if (!type_ok(type)) throw std::invalid_argument("mmvq_tc: Q4_K or Q5_K");
    const int ks = g_ksplit ? g_ksplit : n_out < 1024 ? 8 : 4, all = narrow_groups(ncols), nb = n_in / 32;
    const int step = g_groups > 1 ? g_groups / 2 : g_groups ? 1 : 4;
    const Act a = act_parts(x_tc, nb, all);
    for (int g = 0; g < all; g += step) {
        const int left = ncols - 16 * g, n = left < 16 * step ? left : 16 * step;
        const Act at{a.codes + std::size_t(g) * nb * 64, a.d + std::size_t(g) * nb * 16, a.sums + std::size_t(g) * (nb / 8) * 32};
        float* const yg = y + std::size_t(16 * g) * n_out;
        if (type == 12) launch_narrow<Q4K>(weights, at, yg, n_in, n_out, n, ks, static_cast<cudaStream_t>(stream));
        else launch_narrow<Q5K>(weights, at, yg, n_in, n_out, n, ks, static_cast<cudaStream_t>(stream));
    }
    launch_check("mmvq_tc launch");
}

bool mmq_tc_supported(int type, const void* weights, int n_in) { return mmvq_tc_supported(type, weights, n_in, 1); }
std::size_t mmq_tc_act_bytes(int n_in, int ncols) {
    return std::size_t(wide_groups(ncols)) * std::size_t(n_in / 32) * kGroupBytes;
}
void mmq_tc_prepare(const void* x_q8_1, void* x_tc, int n_in, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 256 != 0 || ncols < 1) throw std::invalid_argument("mmq_tc: n_in must be a multiple of 256");
    prepare(x_q8_1, x_tc, n_in, ncols, wide_groups(ncols), stream);
}
void mmq_tc(int type, const void* weights, const void* x_tc, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 256 != 0 || ncols < 1 || !type_ok(type))
        throw std::invalid_argument("mmq_tc: Q4_K or Q5_K, n_in a multiple of 256");
    const Act a = act_parts(x_tc, n_in / 32, wide_groups(ncols));
    if (type == 12) launch_wide<Q4K>(weights, a, y, n_in, n_out, ncols, static_cast<cudaStream_t>(stream));
    else launch_wide<Q5K>(weights, a, y, n_in, n_out, ncols, static_cast<cudaStream_t>(stream));
    launch_check("mmq_tc launch");
}
void mmvq_tc_tune(int ksplit, int groups) {
    g_ksplit = ksplit;
    g_groups = groups;
}

}  // namespace maya::kernels
