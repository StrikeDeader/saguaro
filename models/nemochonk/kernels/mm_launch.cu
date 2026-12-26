// models/nemochonk/kernels/mm_launch.cu - the matmul family's launchers (the dsa / mqa split): the one
// place in the family that spells CUDA's / HIP's launch syntax, so kernels/mm.cu - the kernels
// themselves - stays ordinary C++ that a tree with no toolkit can compile and run (tests/device drives
// them one thread at a time).  mm_device.hpp declares the kernels, so a signature that drifts is a
// compile error, not a silent one.  The API's contracts live in mm.hpp.  The host-side scratch lives
// here too (the Q8_0 codes + scales and the pre-rounded activations, per card per host thread):
// mm.cu carries no runtime calls, so the off-card device test compiles the kernels without them.
// The kernels only the launchers call - the tiled F32 / BF16 form and the decode GEMVs' row
// templates (PLAN-nc-speed-mmvq) - are defined here too (the dsa_launch.cu shape): a __global__
// template the launcher instantiates must have its definition in the launching translation unit.
#include "nemochonk/kernels/mm.hpp"

#include "nemochonk/kernels/mm_device.hpp"
#include "nemochonk/kernels/mm_il_table.hpp"
#include "nemochonk/kernels/nc_fuse.hpp"
#include "nemochonk/kernels/scratch_moves.hpp"

#include "mm_body.inc"

#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace nemochonk::kernels {
namespace {

constexpr int kThreads = 256;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// the null stream orders every launch already; a host sync after each call is a debugging aid (NEMOCHONK_SYNC=1)
void sync(const char* what, void* stream) {
    static const bool dbg = std::getenv("NEMOCHONK_SYNC") != nullptr;
    if (stream == nullptr && dbg) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

// The card's table key for mm_il_table.hpp's lookup (QFN's il_cc, engines/qfn/src/kernels/cuda/native_mmvq.cu:3451-3468):
// the compute capability major * 10 + minor on CUDA (the T4's 75, the P40's 61); the 9070 XT's gfx1201 on HIP
// (the gcn name's family - gdp_chunk.hpp's gdp_chunk_path_of_hip's matching - the plan's gfx1201 table's key).
// 0 - the old fixed dispatch - on any card without a table (and a cardless query's answer).  Cached per device
// ordinal, unlocked as QFN's il_cc is: the query is idempotent and the race benign.
int il_cc() {
    static int cc[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        cudaGetLastError();
        return 0;
    }
    if (cc[dev] == 0) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
#if defined(__HIPCC__)
        cc[dev] = std::strncmp(p.gcnArchName, "gfx1201", 7) == 0 ? 1201 : 0;
#else
        cc[dev] = p.major * 10 + p.minor;
#endif
        cudaGetLastError();
    }
    return cc[dev];
}

struct Q8Scratch {
    int8_t* c = nullptr;
    float* d = nullptr;
    size_t n = 0;
    ~Q8Scratch() {
        if (c) cudaFree(c);
        if (d) cudaFree(d);
    }
};
Q8Scratch* q8_scratch(size_t n) {
    static thread_local Q8Scratch b[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        cudaGetLastError();
        return nullptr;
    }
    Q8Scratch& s = b[dev];
    if (s.n < n) {
        ++scratch_moves();
        if (s.c) cudaFree(s.c);
        if (s.d) cudaFree(s.d);
        s.c = nullptr, s.d = nullptr, s.n = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&s.c), n) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&s.d), n / 32 * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            if (s.c) cudaFree(s.c);
            s.c = nullptr, s.d = nullptr;
            return nullptr;
        }
        s.n = n;
    }
    return &s;
}

// the pre-rounded activations, a grow-only buffer per (thread, card) - mm's calls on one stream are ordered
float* round_scratch(size_t n) {
    struct Buf {
        float* p = nullptr;
        size_t n = 0;
        ~Buf() {
            if (p) cudaFree(p);
        }
    };
    static thread_local Buf b[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        cudaGetLastError();
        return nullptr;
    }
    Buf& s = b[dev];
    if (s.n < n) {
        ++scratch_moves();
        if (s.p) cudaFree(s.p);
        s.p = nullptr;
        s.n = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&s.p), n * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            s.p = nullptr;
            return nullptr;
        }
        s.n = n;
    }
    return s.p;
}

// ---- the kernels only these launchers call (the dsa_launch.cu shape: defined in the launching TU -
// the #pragma-unroll'd Q8_0 int paths and the row templates stay out of mm.cu, the ordinary C++ the
// off-card device test compiles; mm.cu's K-quants' two shapes and the rounding kernels are
// mm_device.hpp's cross-TU ones) ----

__device__ __forceinline__ int mm_dp4a(int a, int b, int c) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610) || defined(MAYA_USE_HIP)
    return __dp4a(a, b, c);   // as nc_dp4a's (moe/moe_gpu.cu): the toolkit's on CUDA sm_61+, hip_compat's on
                              // HIP - the same int32 as the loop below on any of them
#else
    for (int i = 0; i < 4; ++i) c += (int) (int8_t) (a >> (8 * i)) * (int) (int8_t) (b >> (8 * i));
    return c;
#endif
}

// ---- the Q8_0 weights' int form (PLAN-nc-speed-mmvq): the activations as their Q8_0 codes + f16 scales
// (mm_round_q8_kernel's values: x_r = code * dh exactly), a block per 128 outputs x 16 rows, the 8-block slabs
// of the W rows and the rows' codes in shared, the 32-value block's exact int dot (dp4a) times dw * da added
// in double in block order.  Per element the old sum added the exact products w_k x_k in double; a block's sum
// dw da sum(q_w q_a) is the same real number exactly, so the double sums differ by at most an ulp of double -
// the f32 result only at a tie 2^-29 wide.
__global__ void mm_q8_codes_kernel(const float* x, int8_t* codes, float* dh, size_t nblocks) {
    const size_t b = (size_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (b >= nblocks) return;
    const float v = x[b * 32 + lane];
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = nc_f16_to_f32(nc_f32_to_f16(amax / 127.0f));
    const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
    codes[b * 32 + lane] = (int8_t) (d != 0.0f ? (int) std::nearbyint(v * id) : 0);
    if (lane == 0) dh[b] = d;
}

constexpr int kQO = 128, kQR = 16, kQS = 8, kQRSW = ((kQS * 34 + 3) / 4) | 1;
__global__ void __launch_bounds__(kQO) mm_q8_tiled_kernel(const uint8_t* W, const int8_t* codes, const float* dh,
                                                          float* y, int64_t rows, int64_t out_dim, int64_t in_dim,
                                                          int64_t rb) {
    __shared__ uint32_t wsh[kQO * kQRSW];
    __shared__ int32_t csh[kQR][kQS * 8];
    __shared__ float dsh[kQR][kQS];   // f32 sums (the G2 KL gate is this path's bar; FP64 is 1/32 rate on a T4)
    const int tid = threadIdx.x;
    const int64_t o0 = (int64_t) blockIdx.x * kQO, r0 = (int64_t) blockIdx.y * kQR, o = o0 + tid;
    const int nr = rows - r0 < kQR ? (int) (rows - r0) : kQR;
    const int nb = (int) (in_dim / 32);
    float acc[kQR];
#pragma unroll
    for (int r = 0; r < kQR; ++r) acc[r] = 0.0f;
    const uint8_t* wsb = reinterpret_cast<const uint8_t*>(wsh);
    const bool wal = (rb & 3) == 0 && ((uintptr_t) W & 3) == 0;
    for (int b0 = 0; b0 < nb; b0 += kQS) {
        const int sb = nb - b0 < kQS ? nb - b0 : kQS, bytes = sb * 34;
        __syncthreads();
        if (wal) {   // the slabs in words (8 blocks of 34 bytes keep a slab 4-byte aligned)
            const int wds = bytes / 4, rem = bytes & 3;
            for (int e = tid; e < kQO * wds; e += kQO) {
                const int r = e / wds, c = e % wds;
                wsh[r * kQRSW + c] =
                    o0 + r < out_dim ? reinterpret_cast<const uint32_t*>(W + (o0 + r) * rb + (int64_t) b0 * 34)[c] : 0u;
            }
            for (int e = tid; e < kQO * rem; e += kQO) {
                const int r = e / rem, c = wds * 4 + e % rem;
                reinterpret_cast<uint8_t*>(wsh)[r * kQRSW * 4 + c] =
                    o0 + r < out_dim ? W[(o0 + r) * rb + (int64_t) b0 * 34 + c] : 0;
            }
        } else {
            for (int e = tid; e < kQO * bytes; e += kQO) {
                const int r = e / bytes, c = e % bytes;
                reinterpret_cast<uint8_t*>(wsh)[r * kQRSW * 4 + c] =
                    o0 + r < out_dim ? W[(o0 + r) * rb + (int64_t) b0 * 34 + c] : 0;
            }
        }
        for (int e = tid; e < nr * sb * 8; e += kQO) {
            const int rr = e / (sb * 8), wd = e % (sb * 8);
            csh[rr][wd] = reinterpret_cast<const int32_t*>(codes + (r0 + rr) * in_dim + (int64_t) b0 * 32)[wd];
        }
        for (int e = tid; e < nr * sb; e += kQO) {
            const int rr = e / sb, bb = e % sb;
            dsh[rr][bb] = dh[(r0 + rr) * nb + b0 + bb];
        }
        __syncthreads();
        if (o < out_dim) {
            for (int bb = 0; bb < sb; ++bb) {
                const uint8_t* bp = wsb + tid * kQRSW * 4 + bb * 34;
                const float dw = nc_f16_to_f32((uint16_t) (bp[0] | ((uint16_t) bp[1] << 8)));
                int wv[8];
#pragma unroll
                for (int w = 0; w < 8; ++w)
                    wv[w] = (int) ((uint32_t) bp[2 + 4 * w] | ((uint32_t) bp[3 + 4 * w] << 8) |
                                   ((uint32_t) bp[4 + 4 * w] << 16) | ((uint32_t) bp[5 + 4 * w] << 24));
#pragma unroll
                for (int r = 0; r < kQR; ++r) {
                    if (r < nr) {
                        int dot = 0;
#pragma unroll
                        for (int w = 0; w < 8; ++w) dot = mm_dp4a(wv[w], csh[r][bb * 8 + w], dot);
                        acc[r] += (float) dot * (dw * dsh[r][bb]);
                    }
                }
            }
        }
    }
    if (o >= out_dim) return;
#pragma unroll
    for (int r = 0; r < kQR; ++r)
        if (r < nr) y[(r0 + r) * out_dim + o] = acc[r];
}

constexpr int kTileO = 128, kTileK = 32;

/// The tiled form of mm_kernel, the same numbers: a block owns 128 outputs x TR rows, stages a 32-wide k slab
/// of the W rows (dequantised exactly as mm_deq does) and of the pre-rounded activations in shared - the W
/// reads coalesced, each W element used for TR rows - and each thread keeps one output's TR double sums,
/// accumulated over k in ascending order: mm_dot's op order, so the result is bit-identical to mm_kernel's.
template <int TR>
__global__ void __launch_bounds__(kTileO) mm_tiled_kernel(const char* W, int wtype, const float* xr, float* y,
                                                          int64_t rows, int64_t out_dim, int64_t in_dim, int64_t rb) {
    __shared__ double ws[kTileO][kTileK + 1];   // staged as doubles: one double FMA a product in the loop
    __shared__ double xs[TR][kTileK];
    const int tid = threadIdx.x;
    const int64_t o0 = (int64_t) blockIdx.x * kTileO, r0 = (int64_t) blockIdx.y * TR;
    const int64_t o = o0 + tid;
    double acc[TR];
#pragma unroll
    for (int r = 0; r < TR; ++r) acc[r] = 0.0;
    const MmWeight wt = (MmWeight) wtype;
    for (int64_t k0 = 0; k0 < in_dim; k0 += kTileK) {
        const int kn = in_dim - k0 < kTileK ? (int) (in_dim - k0) : kTileK;
        __syncthreads();
        for (int e = tid; e < kTileO * kTileK; e += kTileO) {   // k fastest: a W row's slab is contiguous
            const int oo = e / kTileK, kk = e % kTileK;
            float w = 0.0f;
            if (o0 + oo < out_dim && kk < kn) w = mm_deq(W + (o0 + oo) * rb, wt, (size_t) (k0 + kk));
            ws[oo][kk] = (double) w;
        }
        for (int e = tid; e < TR * kTileK; e += kTileO) {
            const int rr = e / kTileK, kk = e % kTileK;
            xs[rr][kk] = (r0 + rr < rows && kk < kn) ? (double) xr[(r0 + rr) * in_dim + k0 + kk] : 0.0;
        }
        __syncthreads();
        for (int kk = 0; kk < kn; ++kk) {
            const double w = ws[tid][kk];
#pragma unroll
            for (int r = 0; r < TR; ++r) acc[r] += w * xs[r][kk];
        }
    }
    if (o >= out_dim) return;
#pragma unroll
    for (int r = 0; r < TR; ++r)
        if (r0 + r < rows) y[(r0 + r) * out_dim + o] = (float) acc[r];
}

// the decode GEMV (QFN's MMVQ shape): a warp an output row, 4 lanes a 32-block, dp4a on the activations' Q8_0
// codes, f32 sums (the G2 KL gate, not bit-exactness, is this path's bar).  The rows a warp is the card's
// table's (kernels/mm_il_table.hpp, PLAN-nc-speed-mmvq): 1 / 4 / 8 by the row count unless the card's cell
// names another - every cell bitwise this kernel's output (the geometry changes how many rows share a warp).
// FUSE: the rows are rounded into shared memory first (mm_q8_codes_kernel's rule), no launch of their own
constexpr int kGvRows = 8, kGvWarps = 4;
template <int R, bool FUSE>
__global__ void __launch_bounds__(32 * kGvWarps) mm_q8_gemv_kernel(const uint8_t* W, const int8_t* codes,
                                                                   const float* dh, float* y, int rows, int out_dim,
                                                                   int in_dim, int64_t rb, const float* x) {
    extern __shared__ unsigned char smem[];
    int8_t* sc = (int8_t*) smem;                          // the rows' codes, (rows, in_dim)
    float* sd = (float*) (smem + (size_t) rows * in_dim);  // the rows' scales, (rows, in_dim / 32)
    if constexpr (FUSE) {
        const size_t nblocks = (size_t) rows * (size_t) (in_dim / 32);
        const size_t nw = (size_t) (blockDim.x >> 5);
        for (size_t b = threadIdx.x >> 5; b < nblocks; b += nw) {
            const float v = x[b * 32 + (threadIdx.x & 31)];
            float amax = fabsf(v);
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const float d = nc_f16_to_f32(nc_f32_to_f16(amax / 127.0f));
            const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
            sc[b * 32 + (threadIdx.x & 31)] = (int8_t) (d != 0.0f ? (int) std::nearbyint(v * id) : 0);
            if ((threadIdx.x & 31) == 0) sd[b] = d;
        }
        __syncthreads();
    }
    const int8_t* cc = FUSE ? sc : codes;
    const float* dd = FUSE ? sd : dh;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int o = (int) blockIdx.x * kGvWarps + warp;
    if (o >= out_dim) return;
    const uint8_t* row = W + (int64_t) o * rb;
    const int nb = in_dim / 32, sub = lane & 3;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int b = lane >> 2; b < nb; b += 8) {
        const uint16_t* hp = reinterpret_cast<const uint16_t*>(row + (int64_t) b * 34);
        const float ws = nc_f16_to_f32(hp[0]);
        const uint16_t* qp = hp + 1 + 4 * sub;
        const int w0 = (int) ((uint32_t) qp[0] | ((uint32_t) qp[1] << 16));
        const int w1 = (int) ((uint32_t) qp[2] | ((uint32_t) qp[3] << 16));
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r >= rows) break;
            const int2 c = *reinterpret_cast<const int2*>(cc + (int64_t) r * in_dim + (int64_t) b * 32 + 8 * sub);
            const int dot = mm_dp4a(w1, c.y, mm_dp4a(w0, c.x, 0));
            acc[r] += (float) dot * (ws * dd[(int64_t) r * nb + b]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        acc[r] = v;
    }
    if (lane != 0) return;
#pragma unroll
    for (int r = 0; r < R; ++r)
        if (r < rows) y[(int64_t) r * out_dim + o] = acc[r];
}

struct MmMultiArgs {
    const uint8_t* W[kMmSegMax];
    float* y[kMmSegMax];
    int out[kMmSegMax], ldy[kMmSegMax], b0[kMmSegMax + 1];   // b0: each weight's first block of the grid
    int n;
};
template <int R>
__global__ void __launch_bounds__(32 * kGvWarps) mm_q8_multi_kernel(const MmMultiArgs a, const int8_t* codes,
                                                                    const float* dh, int rows, int in_dim, int64_t rb) {
    int s = 0;
    while (s + 1 < a.n && (int) blockIdx.x >= a.b0[s + 1]) ++s;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int o = ((int) blockIdx.x - a.b0[s]) * kGvWarps + warp;
    if (o >= a.out[s]) return;
    const uint8_t* row = a.W[s] + (int64_t) o * rb;
    const int nb = in_dim / 32, sub = lane & 3;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int b = lane >> 2; b < nb; b += 8) {
        const uint16_t* hp = reinterpret_cast<const uint16_t*>(row + (int64_t) b * 34);
        const float ws = nc_f16_to_f32(hp[0]);
        const uint16_t* qp = hp + 1 + 4 * sub;
        const int w0 = (int) ((uint32_t) qp[0] | ((uint32_t) qp[1] << 16));
        const int w1 = (int) ((uint32_t) qp[2] | ((uint32_t) qp[3] << 16));
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r >= rows) break;
            const int2 c = *reinterpret_cast<const int2*>(codes + (int64_t) r * in_dim + (int64_t) b * 32 + 8 * sub);
            const int dot = mm_dp4a(w1, c.y, mm_dp4a(w0, c.x, 0));
            acc[r] += (float) dot * (ws * dh[(int64_t) r * nb + b]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        acc[r] = v;
    }
    if (lane != 0) return;
#pragma unroll
    for (int r = 0; r < R; ++r)
        if (r < rows) a.y[s][(int64_t) r * a.ldy[s] + o] = acc[r];
}

}  // namespace

size_t mm_row_bytes(MmWeight w, size_t in) {
    switch (w) {
    case MmWeight::F32: return in * 4;
    case MmWeight::BF16: return in * 2;
    case MmWeight::Q8_0: return in / 32 * 34;
    case MmWeight::Q4_K: return in / 256 * 144;
    case MmWeight::Q5_K: return in / 256 * 176;
    case MmWeight::Q6_K: return in / 256 * 210;
    }
    return 0;
}

void mm_round_act(const float* x, float* y, size_t rows, size_t in, MmAct act, void* stream) {
    const size_t n = rows * in;
    if (n == 0) return;
    if (act == MmAct::None) {
        if (x == y) return;
        mm_round_el_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, (cudaStream_t) stream>>>(
            x, y, n, 0);
    } else if (act == MmAct::BF16) {
        mm_round_el_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, (cudaStream_t) stream>>>(
            x, y, n, 1);
    } else if (act == MmAct::Q8_K) {
        if (in % 256 != 0) return;   // the contract: Q8_K needs whole blocks per row
        mm_round_q8k_kernel<<<(unsigned) ((n / 256 + kThreads - 1) / kThreads), kThreads, 0,
                              (cudaStream_t) stream>>>(x, y, n / 256);
    } else {
        if (in % 32 != 0) return;   // the contract: Q8_0 needs whole blocks per row
        const size_t nblocks = n / 32, warps = kThreads / 32;
        mm_round_q8_kernel<<<(unsigned) ((nblocks + warps - 1) / warps), kThreads, 0, (cudaStream_t) stream>>>(
            x, y, nblocks);
    }
    // a null stream is the tree's synchronous convention (the caller reads y next)
    check("mm_round_act");
    sync("mm_round_act", stream);
}

void mm(const void* W, MmWeight w, const float* x, float* y, size_t rows, size_t out_dim, size_t in_dim,
        void* stream) {
    if (rows == 0 || out_dim == 0 || in_dim == 0) return;
    const MmAct act = mm_act_of(w);
    if (act == MmAct::Q8_0 && in_dim % 32 != 0) return;   // the contract: whole blocks per row
    if (act == MmAct::Q8_K && in_dim % 256 != 0) return;  // the contract: whole blocks per row
    if (act == MmAct::Q8_K) {   // the K-quants: the decode GEMV (rows == 1) or the prefill GEMM (one
                                // block a row), the Q8_K activations staged into shared memory
        const size_t nb = in_dim / 256;
        const size_t shm = in_dim + nb * sizeof(float);
        const int64_t rb = (int64_t) mm_row_bytes(w, in_dim);
        if (rows == 1)
            mm_kquant_gemv_kernel<<<(unsigned) ((out_dim + kThreads - 1) / kThreads), kThreads, shm,
                                    (cudaStream_t) stream>>>((const char*) W, (int) w, rb, x, y,
                                                             (int64_t) out_dim, (int64_t) in_dim);
        else
            mm_kquant_gemm_kernel<<<(unsigned) rows, kThreads, shm, (cudaStream_t) stream>>>(
                (const char*) W, (int) w, rb, x, y, (int64_t) out_dim, (int64_t) in_dim);
        check("mm");
        sync("mm", stream);
        return;
    }
    const int64_t n = (int64_t) rows * (int64_t) out_dim;
    const int64_t rb = (int64_t) mm_row_bytes(w, in_dim);
    // the activations rounded once (mm_act_at's values: the rounding is per element / per 32-block), then the
    // tiled dot; without the scratch the per-thread form (the same bits, ~20x slower)
    if (w == MmWeight::Q8_0) {
        // fused: the GEMV rounds x itself (kernels/nc_fuse.hpp)
        if (rows <= (size_t) kGvRows && (rb & 1) == 0 && ((uintptr_t) W & 1) == 0 && fuse_quant_on()) {
            const size_t nb = in_dim / 32, shm = (size_t) rows * in_dim + (size_t) rows * nb * sizeof(float);
            if (shm <= kFuseShmMax) {
                const unsigned g = (unsigned) ((out_dim + kGvWarps - 1) / kGvWarps);
                const uint8_t* Wb = (const uint8_t*) W;
                const int r = il_table::gemv_rows(il_cc(), il_table::kTypeQ8_0, (int) rows, (int) out_dim);
                const int rr = r != 0 ? r : (rows == 1 ? 1 : rows <= 4 ? 4 : kGvRows);
                cudaStream_t cs = (cudaStream_t) stream;
                if (rr == 1)
                    mm_q8_gemv_kernel<1, true><<<g, 32 * kGvWarps, shm, cs>>>(Wb, nullptr, nullptr, y, 1,
                                                                             (int) out_dim, (int) in_dim, rb, x);
                else if (rr == 4)
                    mm_q8_gemv_kernel<4, true><<<g, 32 * kGvWarps, shm, cs>>>(Wb, nullptr, nullptr, y, (int) rows,
                                                                             (int) out_dim, (int) in_dim, rb, x);
                else
                    mm_q8_gemv_kernel<kGvRows, true><<<g, 32 * kGvWarps, shm, cs>>>(Wb, nullptr, nullptr, y,
                                                                                    (int) rows, (int) out_dim,
                                                                                    (int) in_dim, rb, x);
                check("mm");
                sync("mm", stream);
                return;
            }
        }
        if (Q8Scratch* q = q8_scratch(rows * in_dim)) {
            const size_t nblocks = rows * in_dim / 32;
            cudaStream_t cs = (cudaStream_t) stream;
            mm_q8_codes_kernel<<<(unsigned) ((nblocks + 7) / 8), 256, 0, cs>>>(x, q->c, q->d, nblocks);
            if (rows <= (size_t) kGvRows && (rb & 1) == 0 && ((uintptr_t) W & 1) == 0) {
                const unsigned g = (unsigned) ((out_dim + kGvWarps - 1) / kGvWarps);
                const uint8_t* Wb = (const uint8_t*) W;
                // the card's table (kernels/mm_il_table.hpp, QFN's native_mmvq_il's decline shape,
                // native_mmvq.cu:3530-3535): the rows a warp the table names for this shape win; 0 - no
                // table, the switch off, or a cell that does not cover the rows - the old per-row-count
                // choice (mm.cu's 1 / 4 / 8).  Every cell is bitwise this kernel's output whatever it says
                const int r = il_table::gemv_rows(il_cc(), il_table::kTypeQ8_0, (int) rows, (int) out_dim);
                const int rr = r != 0 ? r : (rows == 1 ? 1 : rows <= 4 ? 4 : kGvRows);
                if (rr == 1)
                    mm_q8_gemv_kernel<1, false><<<g, 32 * kGvWarps, 0, cs>>>(Wb, q->c, q->d, y, 1, (int) out_dim,
                                                                            (int) in_dim, rb, nullptr);
                else if (rr == 4)
                    mm_q8_gemv_kernel<4, false><<<g, 32 * kGvWarps, 0, cs>>>(Wb, q->c, q->d, y, (int) rows,
                                                                            (int) out_dim, (int) in_dim, rb,
                                                                            nullptr);
                else
                    mm_q8_gemv_kernel<kGvRows, false><<<g, 32 * kGvWarps, 0, cs>>>(Wb, q->c, q->d, y, (int) rows,
                                                                                 (int) out_dim, (int) in_dim, rb,
                                                                                 nullptr);
                check("mm");
                sync("mm", stream);
                return;
            }
            mm_q8_tiled_kernel<<<dim3((unsigned) ((out_dim + kQO - 1) / kQO), (unsigned) ((rows + kQR - 1) / kQR)),
                                 kQO, 0, cs>>>((const uint8_t*) W, q->c, q->d, y, (int64_t) rows, (int64_t) out_dim,
                                               (int64_t) in_dim, rb);
            check("mm");
            sync("mm", stream);
            return;
        }
    }
    const float* xr = x;
    if (act != MmAct::None) {
        float* sc = round_scratch(rows * in_dim);
        if (sc) {
            mm_round_act(x, sc, rows, in_dim, act, stream);
            xr = sc;
        }
    }
    if (xr != x || act == MmAct::None) {
        const unsigned gx = (unsigned) ((out_dim + kTileO - 1) / kTileO);
        cudaStream_t cs = (cudaStream_t) stream;
        if (rows >= 16)
            mm_tiled_kernel<16><<<dim3(gx, (unsigned) ((rows + 15) / 16)), kTileO, 0, cs>>>(
                (const char*) W, (int) w, xr, y, (int64_t) rows, (int64_t) out_dim, (int64_t) in_dim, rb);
        else if (rows >= 4)
            mm_tiled_kernel<4><<<dim3(gx, (unsigned) ((rows + 3) / 4)), kTileO, 0, cs>>>(
                (const char*) W, (int) w, xr, y, (int64_t) rows, (int64_t) out_dim, (int64_t) in_dim, rb);
        else
            mm_tiled_kernel<1><<<dim3(gx, (unsigned) rows), kTileO, 0, cs>>>(
                (const char*) W, (int) w, xr, y, (int64_t) rows, (int64_t) out_dim, (int64_t) in_dim, rb);
    } else {
        mm_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, (cudaStream_t) stream>>>(
            (const char*) W, (int) w, x, y, n, (int64_t) out_dim, (int64_t) in_dim, rb, (int) act);
    }
    check("mm");
    sync("mm", stream);
}

bool mm_q8_multi(const MmSeg* segs, int n, const float* x, size_t rows, size_t in_dim, void* stream) {
    if (n < 1 || n > kMmSegMax || rows == 0 || rows > (size_t) kGvRows || in_dim % 32) return false;
    MmMultiArgs a{};
    a.n = n;
    int blocks = 0;
    int out_max = 0;
    for (int i = 0; i < n; ++i) {
        if (((uintptr_t) segs[i].W & 1) || segs[i].out_dim == 0) return false;
        a.W[i] = (const uint8_t*) segs[i].W;
        a.y[i] = segs[i].y;
        a.out[i] = (int) segs[i].out_dim;
        a.ldy[i] = (int) (segs[i].ldy ? segs[i].ldy : segs[i].out_dim);
        a.b0[i] = blocks;
        blocks += (int) ((segs[i].out_dim + kGvWarps - 1) / kGvWarps);
        out_max = a.out[i] > out_max ? a.out[i] : out_max;
    }
    a.b0[n] = blocks;
    Q8Scratch* q = q8_scratch(rows * in_dim);
    if (!q) return false;
    const size_t nblocks = rows * in_dim / 32;
    const int64_t rb = (int64_t) mm_row_bytes(MmWeight::Q8_0, in_dim);
    cudaStream_t cs = (cudaStream_t) stream;
    mm_q8_codes_kernel<<<(unsigned) ((nblocks + 7) / 8), 256, 0, cs>>>(x, q->c, q->d, nblocks);
    // the card's table (kernels/mm_il_table.hpp, as mm's GEMV branch): one launch, one geometry - the group's
    // cell is the widest segment's n_out class; 0 the old per-row-count choice
    const int r = il_table::gemv_rows(il_cc(), il_table::kTypeQ8_0, (int) rows, out_max);
    const int rr = r != 0 ? r : (rows == 1 ? 1 : rows <= 4 ? 4 : kGvRows);
    if (rr == 1)
        mm_q8_multi_kernel<1><<<(unsigned) blocks, 32 * kGvWarps, 0, cs>>>(a, q->c, q->d, 1, (int) in_dim, rb);
    else if (rr == 4)
        mm_q8_multi_kernel<4><<<(unsigned) blocks, 32 * kGvWarps, 0, cs>>>(a, q->c, q->d, (int) rows, (int) in_dim, rb);
    else
        mm_q8_multi_kernel<kGvRows><<<(unsigned) blocks, 32 * kGvWarps, 0, cs>>>(a, q->c, q->d, (int) rows,
                                                                                (int) in_dim, rb);
    check("mm_q8_multi");
    sync("mm_q8_multi", stream);
    return true;
}

void ffn_relu2_clamp(float* x, size_t n, float limit, void* stream) {
    if (n == 0) return;
    ffn_relu2_clamp_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0,
                             (cudaStream_t) stream>>>(x, n, limit);
    check("ffn_relu2_clamp");
    sync("ffn_relu2_clamp", stream);
}

void ffn_dense(const void* Wup, MmWeight wup, const void* Wdown, MmWeight wdown, const float* x,
               float* scratch, float* y, size_t rows, size_t E, size_t H, void* stream) {
    mm(Wup, wup, x, scratch, rows, H, E, stream);
    ffn_relu2_clamp(scratch, rows * H, 16.0f, stream);
    mm(Wdown, wdown, scratch, y, rows, E, H, stream);
}

size_t mm_scratch_bytes(size_t n) { return n + n / 32 * sizeof(float) + n * sizeof(float); }
bool mm_scratch_reserve(size_t n) { return n == 0 || (q8_scratch(n) && round_scratch(n)); }

}  // namespace nemochonk::kernels