// src/kernels/cuda/q8_sm60.cuh - a Q8_0 decode GEMV for Pascal GP100 (compute capability 6.0), on by default on
// the sm_6x cards since PA9 (SAGUARO_Q8_SM60; =0 off).  Included by native_mmvq.cu, and by a standalone parity/speed
// check, so both run this code.
//
// Reads the packed planes of SAGUARO_Q8_PACKED (the SAME int8 values row-major, n_in bytes per row, then one fp16 scale
// per 32 of them) for every Q8_0 dense matrix and the head, whatever their shape.  Why the packed kernel above is slow
// on a GP100 die (measured on PH402, 1050 MHz: ~137 GB/s for the dense projections, ~160 for the head, against
// 220-270 for this layout): one workgroup per row, eight bytes per thread per pass and a __syncthreads() per row - a
// 2560-wide row is 80 blocks, so the reduction costs more than the row - and the window's activations read as single
// ints, because a q8_1 block is 36 bytes and its values start at byte 4.
//
// Here:
//   * a workgroup first copies the window's activations into shared memory as an int8 plane per column and a float
//     scale per 32 (once; the workgroup then loops over rows), so every activation read is a 16-byte shared load;
//   * TPR threads own a row (a whole warp for n_in >= 2048, a half or a quarter for narrower rows) and read its
//     weights 16 bytes at a time through the read-only cache; the dot of 4 ints is STRATA_DP4A (vmad on sm_60);
//   * the sum is a shuffle within those TPR lanes - no shared memory, no barrier per row.
// The per-32 products are added in another order than the exact kernels', so outputs are not bitwise theirs (float
// rounding only; the int8 dots are exact).
#pragma once

namespace q8sm60 {

constexpr int THREADS = 256;
constexpr std::size_t MAX_SMEM = 48 * 1024;   // a Pascal workgroup's static + dynamic limit

inline std::size_t smem_bytes(int ncols, int n_in) {
    return std::size_t(ncols) * std::size_t(n_in) + std::size_t(ncols) * std::size_t(n_in / 32) * sizeof(float);
}

template<int NCOLS, int TPR>
__launch_bounds__(THREADS)
__global__ void kernel(const int8_t* __restrict__ qs, const half* __restrict__ dpl, const Q81Block* __restrict__ x,
                       float* __restrict__ y, int n_in, int n_out) {
    extern __shared__ int4 q8sm60_smem[];
    int8_t* sx = reinterpret_cast<int8_t*>(q8sm60_smem);                         // [NCOLS][n_in]
    float* sd = reinterpret_cast<float*>(sx + std::size_t(NCOLS) * n_in);       // [NCOLS][n_in / 32]
    const int nb = n_in / 32;
    for (int b = int(threadIdx.x); b < NCOLS * nb; b += THREADS) {               // column j = b / nb, block b % nb
        const Q81Block* xb = x + b;
        const int* src = reinterpret_cast<const int*>(xb->qs);
        int* dst = reinterpret_cast<int*>(sx + std::size_t(b) * 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = src[i];
        sd[b] = __low2float(xb->ds);
    }
    __syncthreads();

    constexpr int RPB = THREADS / TPR;
    const int lane = int(threadIdx.x) % TPR;
    const int rloc = int(threadIdx.x) / TPR;
    const int nch = n_in / 16;                                                   // 16-byte chunks, two per block
    const int groups = (n_out + RPB - 1) / RPB;
    for (int g = int(blockIdx.x); g < groups; g += int(gridDim.x)) {
        const int row = g * RPB + rloc;
        float acc[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;
        if (row < n_out) {
            const int4* w = reinterpret_cast<const int4*>(qs + std::size_t(row) * n_in);
            const half* d = dpl + std::size_t(row) * nb;
            for (int c = lane; c < nch; c += TPR) {
                const int4 wv = __ldg(w + c);
                const float dw = __half2float(d[c >> 1]);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const int4 xv = reinterpret_cast<const int4*>(sx + std::size_t(j) * n_in)[c];
                    int s = STRATA_DP4A(wv.x, xv.x, 0);
                    s = STRATA_DP4A(wv.y, xv.y, s);
                    s = STRATA_DP4A(wv.z, xv.z, s);
                    s = STRATA_DP4A(wv.w, xv.w, s);
                    acc[j] += dw * sd[j * nb + (c >> 1)] * float(s);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {                                       // every lane takes part, row or not
            float v = acc[j];
#pragma unroll
            for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
            if (lane == 0 && row < n_out) y[std::size_t(j) * n_out + row] = v;
        }
    }
}

// A launch that runs beside another stream's small kernels asks for fewer workgroups an SM (native_q8_sm60_beside): four take
// every slot of a Pascal SM for the whole product, and the small kernels wait in the queue behind it.  The same rows either way.
inline int& beside_bps() { static thread_local int v = 0; return v; }

// One workgroup per SM would leave too few rows in flight on a 48-SM die; four per SM is what the shapes of
// Qwen3.8-Flash-Next measured best (SAGUARO_Q8_SM60_BPS overrides it).
inline int blocks_per_sm() {
    static const int v = [] {
        const char* e = std::getenv("SAGUARO_Q8_SM60_BPS");
        const int n = e ? std::atoi(e) : 0;
        return n > 0 ? n : 4;
    }();
    const int b = beside_bps();
    return b > 0 && b < v ? b : v;
}

inline int sm_count() {
    int dev = 0, n = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
        return 48;
    return n > 0 ? n : 48;
}

template<int NCOLS, int TPR>
void launch_one(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    constexpr int RPB = THREADS / TPR;
    const int groups = (n_out + RPB - 1) / RPB;
    const int grid = (std::min)(groups, sm_count() * blocks_per_sm());
    kernel<NCOLS, TPR><<<unsigned(grid), THREADS, smem_bytes(NCOLS, n_in), s>>>(qs, d, x, y, n_in, n_out);
}

template<int NCOLS>
void launch_cols(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if (n_in >= 2048) launch_one<NCOLS, 32>(qs, d, x, y, n_in, n_out, s);
    else if (n_in >= 1024) launch_one<NCOLS, 16>(qs, d, x, y, n_in, n_out, s);
    else launch_one<NCOLS, 8>(qs, d, x, y, n_in, n_out, s);
}

// false: a shape this kernel does not take (the caller runs its usual kernel)
inline bool launch(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, int ncols,
                   cudaStream_t s) {
    if (n_in % 32 != 0 || n_in < 128 || ncols < 1 || ncols > 8 || smem_bytes(ncols, n_in) > MAX_SMEM) return false;
    switch (ncols) {
        case 1: launch_cols<1>(qs, d, x, y, n_in, n_out, s); break;
        case 2: launch_cols<2>(qs, d, x, y, n_in, n_out, s); break;
        case 3: launch_cols<3>(qs, d, x, y, n_in, n_out, s); break;
        case 4: launch_cols<4>(qs, d, x, y, n_in, n_out, s); break;
        case 5: launch_cols<5>(qs, d, x, y, n_in, n_out, s); break;
        case 6: launch_cols<6>(qs, d, x, y, n_in, n_out, s); break;
        case 7: launch_cols<7>(qs, d, x, y, n_in, n_out, s); break;
        default: launch_cols<8>(qs, d, x, y, n_in, n_out, s); break;
    }
    return true;
}

// The same planes and shared activations with the GGUF-layout kernel's order of additions, so its bits (n_in a multiple of
// 1024). There part p of a row (8 bytes and their scale) belongs to lane p % 32 of warp p / 32 % 4: a thread folds its parts
// in ascending order, a lane adds the four warps in order, and the warp's tree pairs lanes 16, 8, 4, 2 and 1 apart. Here a
// thread stands for two neighbouring lanes - the 16 bytes it loads are theirs - and the tree's last step adds its own two sums.
constexpr int XT = 16;   // threads a row
template<int NCOLS>
__launch_bounds__(THREADS)
__global__ void kernel_exact(const int8_t* __restrict__ qs, const half* __restrict__ dpl, const Q81Block* __restrict__ x,
                             float* __restrict__ y, int n_in, int n_out) {
    extern __shared__ int4 q8sm60_smem[];
    int8_t* sx = reinterpret_cast<int8_t*>(q8sm60_smem);
    float* sd = reinterpret_cast<float*>(sx + std::size_t(NCOLS) * n_in);
    const int nb = n_in / 32;
    for (int b = int(threadIdx.x); b < NCOLS * nb; b += THREADS) {
        const Q81Block* xb = x + b;
        const int* src = reinterpret_cast<const int*>(xb->qs);
        int* dst = reinterpret_cast<int*>(sx + std::size_t(b) * 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = src[i];
        sd[b] = __low2float(xb->ds);
    }
    __syncthreads();
    constexpr int RPB = THREADS / XT;
    const int lane = int(threadIdx.x) % XT, rloc = int(threadIdx.x) / XT;
    const int its = n_in / 1024;
    const int groups = (n_out + RPB - 1) / RPB;
    for (int g = int(blockIdx.x); g < groups; g += int(gridDim.x)) {
        const int row = g * RPB + rloc;
        float r0[NCOLS], r1[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) r0[j] = r1[j] = 0.0f;
        if (row < n_out) {
            const int4* w = reinterpret_cast<const int4*>(qs + std::size_t(row) * n_in) + lane;
            const half* d = dpl + std::size_t(row) * nb + (lane >> 1);
            for (int v = 0; v < 4; ++v) {
                float t0[NCOLS], t1[NCOLS];
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) t0[j] = t1[j] = 0.0f;
                for (int it = 0; it < its; ++it) {
                    const int c = XT * v + 4 * XT * it;
                    const int4 wv = __ldg(w + c);
                    const float dw = __half2float(d[c >> 1]);
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        const int4 xv = reinterpret_cast<const int4*>(sx + std::size_t(j) * n_in)[lane + c];
                        const float dd = __fmul_rn(dw, sd[j * nb + ((lane + c) >> 1)]);
                        t0[j] = __fmaf_rn(dd, float(STRATA_DP4A(wv.y, xv.y, STRATA_DP4A(wv.x, xv.x, 0))), t0[j]);
                        t1[j] = __fmaf_rn(dd, float(STRATA_DP4A(wv.w, xv.w, STRATA_DP4A(wv.z, xv.z, 0))), t1[j]);
                    }
                }
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) { r0[j] += t0[j]; r1[j] += t1[j]; }
            }
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float a = r0[j], b = r1[j];
#pragma unroll
            for (int o = XT / 2; o > 0; o >>= 1) { a += __shfl_xor_sync(0xffffffffu, a, o, 32); b += __shfl_xor_sync(0xffffffffu, b, o, 32); }
            if (lane == 0 && row < n_out) y[std::size_t(j) * n_out + row] = a + b;
        }
    }
}

template<int NCOLS>
void launch_exact_n(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    const int groups = (n_out + THREADS / XT - 1) / (THREADS / XT);
    const int grid = (std::min)(groups, sm_count() * blocks_per_sm());
    kernel_exact<NCOLS><<<unsigned(grid), THREADS, smem_bytes(NCOLS, n_in), s>>>(qs, d, x, y, n_in, n_out);
}
// false: a shape kernel_exact does not take
inline bool launch_exact(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, int ncols,
                         cudaStream_t s) {
    if (n_in % 1024 != 0 || ncols < 1 || ncols > 8 || smem_bytes(ncols, n_in) > MAX_SMEM) return false;
    switch (ncols) {
        case 1: launch_exact_n<1>(qs, d, x, y, n_in, n_out, s); break;
        case 2: launch_exact_n<2>(qs, d, x, y, n_in, n_out, s); break;
        case 3: launch_exact_n<3>(qs, d, x, y, n_in, n_out, s); break;
        case 4: launch_exact_n<4>(qs, d, x, y, n_in, n_out, s); break;
        case 5: launch_exact_n<5>(qs, d, x, y, n_in, n_out, s); break;
        case 6: launch_exact_n<6>(qs, d, x, y, n_in, n_out, s); break;
        case 7: launch_exact_n<7>(qs, d, x, y, n_in, n_out, s); break;
        default: launch_exact_n<8>(qs, d, x, y, n_in, n_out, s); break;
    }
    return true;
}

// GGUF Q8_0 blocks (34 bytes, 2-byte aligned) -> the packed planes, on the device (the head's 0.6 GiB stays off the host)
__global__ void pack_kernel(const Q80Block* __restrict__ blocks, int8_t* __restrict__ qs, half* __restrict__ d,
                            std::size_t count) {
    const std::size_t b = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const Q80Block& src = blocks[b];
    const uint16_t* in = reinterpret_cast<const uint16_t*>(src.qs);
    uint16_t* out = reinterpret_cast<uint16_t*>(qs + b * 32);
#pragma unroll
    for (int i = 0; i < 16; ++i) out[i] = in[i];
    d[b] = src.d;
}

} // namespace q8sm60
