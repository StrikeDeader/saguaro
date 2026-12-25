// src/kernels/cuda/mmvq_tc_dp4a.cuh - mmvq_tc's work on cards with INT8 dot products but no integer tensor cores
// (compute capability 6.1 .. 7.2), included by mmvq_tc.cu.  A block takes a tile of rows and a tile of columns: the
// weights are unpacked once into shared memory for all its columns, and a thread holds an R x C piece of the result.
// Few columns take the narrow form instead.  The same integer sums as native_mmvq's; only the order of the float sums differs.
namespace dp4a {

constexpr int kColBytes = 320;  // the activation copy, a column's 256 values: the codes, then 8 float2 {d, code sum}

__global__ void prepare_kernel(const Q81* __restrict__ x, char* __restrict__ out, int nb, int ncols, int cols) {
    const int id = int(blockIdx.x) * int(blockDim.x >> 3) + int(threadIdx.x >> 3);   // 8 threads a 32-value block
    if (id >= cols * nb) return;
    const int l = int(threadIdx.x) & 7, c = id / nb, b = id % nb;
    char* const o = out + (std::size_t(c) * (nb / 8) + b / 8) * kColBytes;
    const int w = c < ncols ? x[std::size_t(c) * nb + b].qs[l] : 0;
    reinterpret_cast<int*>(o)[8 * (b & 7) + l] = w;
    if (l != 0) return;
    float d = 0.0f;
    int s = 0;
    if (c < ncols) {
        const Q81& k = x[std::size_t(c) * nb + b];
        d = __low2float(k.ds);
#if __CUDA_ARCH__ >= 610
        for (int i = 0; i < 8; ++i) s = __dp4a(k.qs[i], 0x01010101, s);
#endif
    }
    reinterpret_cast<float2*>(o + 256)[b & 7] = make_float2(d, float(s));
}

// A 256-value block: its bytes, where the code quads start; the fifth bits stand at byte 16
struct Q4 {
    static constexpr int kBytes = 144, kData = 16;
    static constexpr bool kHigh = false;
};
struct Q5 {
    static constexpr int kBytes = 176, kData = 48;
    static constexpr bool kHigh = true;
};

__device__ __forceinline__ uint32_t low4(uint32_t v, uint32_t hi, int j, bool high) {
    return (v & 0x0f0f0f0fu) | (high ? ((hi >> j) & 0x01010101u) << 4 : 0u);
}

/// S: the 32-value blocks a step.  The next step's global loads are under way while this one is computed.
template <typename F, int R, int TR, int C, int TC, int S>
__global__ __launch_bounds__(TR * TC, 2) void mm_kernel(const char* __restrict__ w, const char* __restrict__ act,
                                                        float* __restrict__ y, int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 750
    constexpr int kT = TR * TC, kRows = R * TR, kCols = C * TC;
    // neighbouring lanes read neighbouring 16 bytes: no bank conflicts
    __shared__ int4 s_w[S * 2 * kRows];      // [block, quad][row in thread][thread row]
    __shared__ int4 s_a[S * 2 * kCols];
    __shared__ float2 s_wf[S * kRows];       // {scale, minimum}
    __shared__ float2 s_af[S * kCols];       // {d, code sum}
    constexpr float kBase = 12582912.0f;     // 1.5 * 2^23: an integer sum added to these bits is a float
    const int t = int(threadIdx.x), tr = t / TC, tc = t % TC, bpr = n_in / 256;
    const int row0 = int(blockIdx.y) * kRows, col0 = int(blockIdx.x) * kCols;
    // what this thread stages a step: weight quads, row heads, column quads, column scales (two blocks each)
    constexpr int nw = (S * kRows + kT - 1) / kT, nh = (kRows + kT - 1) / kT, na = (2 * S * kCols + kT - 1) / kT,
                  nf = (S / 2 * kCols + kT - 1) / kT;
    const char *pw[nw], *ph[nh], *pa[na], *pf[nf];
    const auto row_at = [&](int row) { return w + std::size_t(min(row0 + row, n_out - 1)) * (std::size_t(bpr) * F::kBytes); };
    const auto col_at = [&](int c) { return act + std::size_t(col0 + (c % TC) * C + c / TC) * (std::size_t(bpr) * kColBytes); };
#pragma unroll
    for (int i = 0; i < nw; ++i) pw[i] = row_at((t + i * kT) % kRows);
#pragma unroll
    for (int i = 0; i < nh; ++i) ph[i] = row_at((t + i * kT) % kRows);
#pragma unroll
    for (int i = 0; i < na; ++i) pa[i] = col_at((t + i * kT) % kCols) + 16 * ((t + i * kT) / kCols % (2 * S));
#pragma unroll
    for (int i = 0; i < nf; ++i) pf[i] = col_at((t + i * kT) % kCols) + 256 + 16 * ((t + i * kT) / kCols % (S / 2));
    uint4 gw[nw], gx[nw], gh[nh];
    int4 ga[na];
    float4 gf[nf];
    const auto fetch = [&](int st) {
        const int kb = st / (8 / S), part = st % (8 / S);
#pragma unroll
        for (int i = 0; i < nh; ++i) gh[i] = *reinterpret_cast<const uint4*>(ph[i] + kb * F::kBytes);
#pragma unroll
        for (int i = 0; i < nw; ++i) {
            const int q = (t + i * kT) / kRows % S;
            gw[i] = *reinterpret_cast<const uint4*>(pw[i] + (kb * F::kBytes + F::kData + part * (16 * S)) + 16 * q);
            gx[i] = F::kHigh ? *reinterpret_cast<const uint4*>(pw[i] + kb * F::kBytes + 16 + 16 * (q & 1)) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < na; ++i) ga[i] = *reinterpret_cast<const int4*>(pa[i] + kb * kColBytes + part * (32 * S));
#pragma unroll
        for (int i = 0; i < nf; ++i) gf[i] = *reinterpret_cast<const float4*>(pf[i] + kb * kColBytes + part * (8 * S));
    };
    float acc[C][R];
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[c][r] = 0.0f;
    const int steps = bpr * (8 / S);
    fetch(0);
    for (int st = 0; st < steps; ++st) {
        const int part = st % (8 / S);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < nw; ++i) {   // a quad of a 32-byte group is two blocks' quads
            const int u = t + i * kT, row = u % kRows, q = u / kRows % S, h = q & 1, p = q >> 1, j = part * S + 2 * p;
            if (u >= S * kRows) break;
            const uint4 v = gw[i], x = gx[i];
            s_w[(4 * p + h) * kRows + row] = make_int4(low4(v.x, x.x, j, F::kHigh), low4(v.y, x.y, j, F::kHigh),
                                                       low4(v.z, x.z, j, F::kHigh), low4(v.w, x.w, j, F::kHigh));
            s_w[(4 * p + 2 + h) * kRows + row] =
                make_int4(low4(v.x >> 4, x.x, j + 1, F::kHigh), low4(v.y >> 4, x.y, j + 1, F::kHigh),
                          low4(v.z >> 4, x.z, j + 1, F::kHigh), low4(v.w >> 4, x.w, j + 1, F::kHigh));
        }
#pragma unroll
        for (int i = 0; i < nh; ++i) {
            const int row = t + i * kT;
            if (row >= kRows) break;
            const uint4 h = gh[i];
            const half2 dd = *reinterpret_cast<const half2*>(&h.x);
            const float ds = __low2float(dd), dm = __high2float(dd);
            const bool up = part * S >= 4;
            const uint32_t sc = up ? (h.w & 0x0f0f0f0fu) | ((h.y & 0xc0c0c0c0u) >> 2) : h.y & 0x3f3f3f3fu;
            const uint32_t mn = up ? ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z & 0xc0c0c0c0u) >> 2) : h.z & 0x3f3f3f3fu;
#pragma unroll
            for (int j = 0; j < S; ++j) {
                const int at = 8 * ((part * S + j) & 3);
                s_wf[j * kRows + row] = make_float2(ds * float((sc >> at) & 0xffu), dm * float((mn >> at) & 0xffu));
            }
        }
#pragma unroll
        for (int i = 0; i < na; ++i)
            if (t + i * kT < 2 * S * kCols) s_a[t + i * kT] = ga[i];
#pragma unroll
        for (int i = 0; i < nf; ++i) {
            const int u = t + i * kT, c = u % kCols, j = 2 * (u / kCols);
            if (u >= S / 2 * kCols) break;
            s_af[j * kCols + c] = make_float2(gf[i].x, gf[i].y);
            s_af[(j + 1) * kCols + c] = make_float2(gf[i].z, gf[i].w);
        }
        __syncthreads();
        if (st + 1 < steps) fetch(st + 1);
#pragma unroll
        for (int j = 0; j < S; ++j) {
            int4 wq[R][2];
            float2 f[R];
            float base[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                wq[r][0] = s_w[(2 * j * R + r) * TR + tr];
                wq[r][1] = s_w[((2 * j + 1) * R + r) * TR + tr];
                f[r] = s_wf[(j * R + r) * TR + tr];
                base[r] = f[r].x * kBase;   // exact: 17 bits times 2
            }
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const int4 a0 = s_a[(2 * j * C + c) * TC + tc], a1 = s_a[((2 * j + 1) * C + c) * TC + tc];
                const float2 s = s_af[(j * C + c) * TC + tc];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int d = 0x4b400000;
                    d = __dp4a(wq[r][0].x, a0.x, d);
                    d = __dp4a(wq[r][0].y, a0.y, d);
                    d = __dp4a(wq[r][0].z, a0.z, d);
                    d = __dp4a(wq[r][0].w, a0.w, d);
                    d = __dp4a(wq[r][1].x, a1.x, d);
                    d = __dp4a(wq[r][1].y, a1.y, d);
                    d = __dp4a(wq[r][1].z, a1.z, d);
                    d = __dp4a(wq[r][1].w, a1.w, d);
                    const float v = fmaf(f[r].x, __int_as_float(d), -base[r]);
                    acc[c][r] = fmaf(s.x, fmaf(-f[r].y, s.y, v), acc[c][r]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r * TR + tr, col = col0 + tc * C + c;
            if (row < n_out && col < ncols) y[std::size_t(col) * n_out + row] = acc[c][r];
        }
#endif
}

/// The narrow form: a warp takes R whole rows, a lane 64 values of each at a time, times C columns.  The rows stream
/// through the registers, so the weights' bandwidth is the limit up to about 8 columns.
template <typename F, int R, int C>
__global__ void mv_kernel(const char* __restrict__ w, const char* __restrict__ act, float* __restrict__ y, int n_in,
                          int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 750
    constexpr float kBase = 12582912.0f;
    const int l = int(threadIdx.x) & 31, bpr = n_in / 256;
    const int row0 = (int(blockIdx.x) * int(blockDim.x >> 5) + int(threadIdx.x >> 5)) * R;
    if (row0 >= n_out) return;
    float acc[C][R];
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[c][r] = 0.0f;
    const int row_bytes = bpr * F::kBytes, col_bytes = bpr * kColBytes;
    const char* pw[R];
#pragma unroll
    for (int r = 0; r < R; ++r) pw[r] = w + std::size_t(min(row0 + r, n_out - 1)) * row_bytes;   // past the end: the last row again
    for (int at = l; at < 4 * bpr; at += 32) {
        const int kb = at >> 2, p = at & 3, wo = kb * F::kBytes, ao = kb * kColBytes;
        uint4 v[R][2], hi[R][2], hd[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            hd[r] = *reinterpret_cast<const uint4*>(pw[r] + wo);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                v[r][h] = *reinterpret_cast<const uint4*>(pw[r] + wo + F::kData + 32 * p + 16 * h);
                hi[r][h] = F::kHigh ? *reinterpret_cast<const uint4*>(pw[r] + wo + 16 + 16 * h) : make_uint4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int4 a[C][2];
            float2 s[C];
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const char* const x = act + std::size_t(c) * col_bytes + ao;
                a[c][0] = *reinterpret_cast<const int4*>(x + 64 * p + 32 * j);
                a[c][1] = *reinterpret_cast<const int4*>(x + 64 * p + 32 * j + 16);
                s[c] = *reinterpret_cast<const float2*>(x + 256 + 16 * p + 8 * j);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const half2 dd = *reinterpret_cast<const half2*>(&hd[r].x);
                const uint32_t sc = p >= 2 ? (hd[r].w & 0x0f0f0f0fu) | ((hd[r].y & 0xc0c0c0c0u) >> 2) : hd[r].y & 0x3f3f3f3fu;
                const uint32_t mn = p >= 2 ? ((hd[r].w >> 4) & 0x0f0f0f0fu) | ((hd[r].z & 0xc0c0c0c0u) >> 2) : hd[r].z & 0x3f3f3f3fu;
                const int bit = 8 * (2 * (p & 1) + j);
                const float fs = __low2float(dd) * float((sc >> bit) & 0xffu), fm = -(__high2float(dd) * float((mn >> bit) & 0xffu));
                const float base = -(fs * kBase);
                int q[8];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    q[4 * h] = low4(v[r][h].x >> (4 * j), hi[r][h].x, 2 * p + j, F::kHigh);
                    q[4 * h + 1] = low4(v[r][h].y >> (4 * j), hi[r][h].y, 2 * p + j, F::kHigh);
                    q[4 * h + 2] = low4(v[r][h].z >> (4 * j), hi[r][h].z, 2 * p + j, F::kHigh);
                    q[4 * h + 3] = low4(v[r][h].w >> (4 * j), hi[r][h].w, 2 * p + j, F::kHigh);
                }
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    int d = 0x4b400000;
                    d = __dp4a(q[0], a[c][0].x, d);
                    d = __dp4a(q[1], a[c][0].y, d);
                    d = __dp4a(q[2], a[c][0].z, d);
                    d = __dp4a(q[3], a[c][0].w, d);
                    d = __dp4a(q[4], a[c][1].x, d);
                    d = __dp4a(q[5], a[c][1].y, d);
                    d = __dp4a(q[6], a[c][1].z, d);
                    d = __dp4a(q[7], a[c][1].w, d);
                    acc[c][r] = fmaf(s[c].x, fmaf(fm, s[c].y, fmaf(fs, __int_as_float(d), base)), acc[c][r]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc[c][r] += __shfl_xor_sync(0xffffffffu, acc[c][r], off);
        }
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (l == ((c * R + r) & 31) && c < ncols && row0 + r < n_out) y[std::size_t(c) * n_out + row0 + r] = acc[c][r];
#endif
}

/// The form for one to two groups of 16 columns, where the weights' bandwidth still counts: a step is a whole 256-value
/// block, so the weights come in runs of 128 bytes a row (in mm_kernel's runs of 32 they come at a fraction of the
/// card's rate).  They stand packed in shared memory.
template <typename F, int R, int TR, int C, int TC>
__global__ void tile_kernel(const char* __restrict__ w, const char* __restrict__ act,
                                                        float* __restrict__ y, int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 750
    constexpr int kT = TR * TC, kRows = R * TR, kCols = C * TC, kHi = F::kHigh ? 2 : 0;
    __shared__ int4 s_w[(8 + kHi) * kRows];   // [quad][row in thread][thread row], packed; the fifth bits last
    __shared__ float2 s_wf[8 * kRows];        // [block][row]: {scale, minimum}
    __shared__ int4 s_a[16 * kCols];          // [quad][column in thread][thread column]
    __shared__ float2 s_af[8 * kCols];        // [block][column]: {d, code sum}
    constexpr float kBase = 12582912.0f;
    const int t = int(threadIdx.x), tr = t / TC, tc = t % TC, bpr = n_in / 256;
    const int row0 = int(blockIdx.y) * kRows, col0 = int(blockIdx.x) * kCols;
    const auto row_at = [&](int row) { return w + std::size_t(min(row0 + row, n_out - 1)) * (std::size_t(bpr) * F::kBytes); };
    const auto col_at = [&](int c) { return act + std::size_t(col0 + c) * (std::size_t(bpr) * kColBytes); };
    // what this thread stages: neighbouring threads take neighbouring bytes
    constexpr int nw = (8 * kRows + kT - 1) / kT, nx = (kHi * kRows + kT - 1) / kT, nh = (kRows + kT - 1) / kT,
                  na = (20 * kCols + kT - 1) / kT;
    uint4 gw[nw], gx[nx + 1], gh[nh];
    int4 ga[na];
    const char *pw[nw], *ph[nh], *pa[na];
#pragma unroll
    for (int i = 0; i < nw; ++i) pw[i] = row_at((t + i * kT) / 8 % kRows) + F::kData + 16 * ((t + i * kT) & 7);
#pragma unroll
    for (int i = 0; i < nh; ++i) ph[i] = row_at((t + i * kT) % kRows);
#pragma unroll
    for (int i = 0; i < na; ++i) pa[i] = col_at((t + i * kT) / 20 % kCols) + 16 * ((t + i * kT) % 20);
    const auto fetch = [&](int kb) {
#pragma unroll
        for (int i = 0; i < nw; ++i) gw[i] = *reinterpret_cast<const uint4*>(pw[i] + kb * F::kBytes);
#pragma unroll
        for (int i = 0; i < nh; ++i) gh[i] = *reinterpret_cast<const uint4*>(ph[i] + kb * F::kBytes);
#pragma unroll
        for (int i = 0; i < nx; ++i)
            gx[i] = *reinterpret_cast<const uint4*>(row_at((t + i * kT) / 2 % kRows) + kb * F::kBytes + 16 + 16 * ((t + i * kT) & 1));
#pragma unroll
        for (int i = 0; i < na; ++i) ga[i] = *reinterpret_cast<const int4*>(pa[i] + kb * kColBytes);
    };
    float acc[C][R];
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[c][r] = 0.0f;
    fetch(0);
    for (int kb = 0; kb < bpr; ++kb) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < nw; ++i)
            if (t + i * kT < 8 * kRows) s_w[((t + i * kT) & 7) * kRows + (t + i * kT) / 8] = make_int4(gw[i].x, gw[i].y, gw[i].z, gw[i].w);
#pragma unroll
        for (int i = 0; i < nx; ++i)
            if (t + i * kT < kHi * kRows) s_w[(8 + ((t + i * kT) & 1)) * kRows + (t + i * kT) / 2] = make_int4(gx[i].x, gx[i].y, gx[i].z, gx[i].w);
#pragma unroll
        for (int i = 0; i < nh; ++i) {
            const int row = t + i * kT;
            if (row >= kRows) break;
            const uint4 h = gh[i];
            const half2 dd = *reinterpret_cast<const half2*>(&h.x);
            const float ds = __low2float(dd), dm = __high2float(dd);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t sc = j >= 4 ? (h.w & 0x0f0f0f0fu) | ((h.y & 0xc0c0c0c0u) >> 2) : h.y & 0x3f3f3f3fu;
                const uint32_t mn = j >= 4 ? ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z & 0xc0c0c0c0u) >> 2) : h.z & 0x3f3f3f3fu;
                s_wf[j * kRows + row] = make_float2(ds * float((sc >> 8 * (j & 3)) & 0xffu), -(dm * float((mn >> 8 * (j & 3)) & 0xffu)));
            }
        }
#pragma unroll
        for (int i = 0; i < na; ++i) {
            const int u = t + i * kT, q = u % 20, c = u / 20;
            if (c >= kCols) break;
            const int at = (c / C) + (c % C) * TC;
            if (q < 16) s_a[q * kCols + at] = ga[i];
            else {
                s_af[2 * (q - 16) * kCols + at] = make_float2(__int_as_float(ga[i].x), __int_as_float(ga[i].y));
                s_af[(2 * (q - 16) + 1) * kCols + at] = make_float2(__int_as_float(ga[i].z), __int_as_float(ga[i].w));
            }
        }
        __syncthreads();
        if (kb + 1 < bpr) fetch(kb + 1);
        for (int p = 0; p < 4; ++p) {   // a real loop: unrolled it is past the instruction cache
            uint4 v[R][2], hi[R][2];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int4 a = s_w[((2 * p + h) * R + r) * TR + tr], b = F::kHigh ? s_w[((8 + h) * R + r) * TR + tr] : make_int4(0, 0, 0, 0);
                    v[r][h] = make_uint4(a.x, a.y, a.z, a.w), hi[r][h] = make_uint4(b.x, b.y, b.z, b.w);
                }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int q[R][8];
                float2 f[R];
                float base[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    f[r] = s_wf[((2 * p + j) * R + r) * TR + tr];
                    base[r] = -(f[r].x * kBase);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        q[r][4 * h] = low4(v[r][h].x >> (4 * j), hi[r][h].x, 2 * p + j, F::kHigh);
                        q[r][4 * h + 1] = low4(v[r][h].y >> (4 * j), hi[r][h].y, 2 * p + j, F::kHigh);
                        q[r][4 * h + 2] = low4(v[r][h].z >> (4 * j), hi[r][h].z, 2 * p + j, F::kHigh);
                        q[r][4 * h + 3] = low4(v[r][h].w >> (4 * j), hi[r][h].w, 2 * p + j, F::kHigh);
                    }
                }
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    const int4 a0 = s_a[((4 * p + 2 * j) * C + c) * TC + tc], a1 = s_a[((4 * p + 2 * j + 1) * C + c) * TC + tc];
                    const float2 s = s_af[((2 * p + j) * C + c) * TC + tc];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int d = 0x4b400000;
                        d = __dp4a(q[r][0], a0.x, d);
                        d = __dp4a(q[r][1], a0.y, d);
                        d = __dp4a(q[r][2], a0.z, d);
                        d = __dp4a(q[r][3], a0.w, d);
                        d = __dp4a(q[r][4], a1.x, d);
                        d = __dp4a(q[r][5], a1.y, d);
                        d = __dp4a(q[r][6], a1.z, d);
                        d = __dp4a(q[r][7], a1.w, d);
                        acc[c][r] = fmaf(s.x, fmaf(f[r].y, s.y, fmaf(f[r].x, __int_as_float(d), base[r])), acc[c][r]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r * TR + tr, col = col0 + tc * C + c;
            if (row < n_out && col < ncols) y[std::size_t(col) * n_out + row] = acc[c][r];
        }
#endif
}

struct Form {
    int r, tr, c, tc, s;
};
// Measured on a Tesla P40 (glm_read_bench): the first for most matrices, the other for k / v's few rows
constexpr Form kForms[] = {{4, 16, 8, 4, 2}, {2, 16, 8, 4, 2}};
constexpr int kFormCount = int(sizeof(kForms) / sizeof(Form));

template <typename F, int I = 0>
void launch(int form, const void* w, const char* act, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    if constexpr (I < kFormCount) {
        if (form != I) return launch<F, I + 1>(form, w, act, y, n_in, n_out, ncols, s);
        constexpr Form f = kForms[I];
        const dim3 grid(unsigned((ncols + f.c * f.tc - 1) / (f.c * f.tc)), unsigned((n_out + f.r * f.tr - 1) / (f.r * f.tr)));
        mm_kernel<F, f.r, f.tr, f.c, f.tc, f.s><<<grid, unsigned(f.tr * f.tc), 0, s>>>(static_cast<const char*>(w), act, y,
                                                                                 n_in, n_out, ncols);
    }
}

template <typename F, int C>
void launch_narrow(const void* w, const char* act, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    constexpr int kR = 4, kW = 4;   // rows a warp, warps a block
    mv_kernel<F, kR, C><<<unsigned((n_out + kR * kW - 1) / (kR * kW)), kW * 32, 0, s>>>(static_cast<const char*>(w), act, y,
                                                                                   n_in, n_out, ncols);
}

void prepare(const void* xq, void* xt, int n_in, int ncols, int cols, cudaStream_t s) {
    const int nb = n_in / 32;
    prepare_kernel<<<unsigned((cols * nb + 31) / 32), 256, 0, s>>>(static_cast<const Q81*>(xq), static_cast<char*>(xt), nb,
                                                                 ncols, cols);
}

template <typename F>
void launch_tile(const void* w, const char* act, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    constexpr int R = 2, TR = 32, C = 8, TC = 2;
    const dim3 grid(unsigned((ncols + C * TC - 1) / (C * TC)), unsigned((n_out + R * TR - 1) / (R * TR)));
    tile_kernel<F, R, TR, C, TC><<<grid, TR * TC, 0, s>>>(static_cast<const char*>(w), act, y, n_in, n_out, ncols);
}

template <typename F>
void run_as(const void* w, const char* act, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    // Measured on a Tesla P40 (glm_rows_bench): up to 8 columns the narrow form, to 32 the packed tile, then the wide
    // tile; a matrix of few rows has no work for the tiles below 33 columns
    const bool few = n_out < 1024;
    if (g_ksplit > 0 || ncols > 32) {
        const int form = g_ksplit > 0 ? min(g_ksplit, kFormCount) - 1 : few ? 1 : 0;
        return launch<F>(form, w, act, y, n_in, n_out, ncols, s);
    }
    if (ncols > 8 && !few) return launch_tile<F>(w, act, y, n_in, n_out, ncols, s);
    for (int c = 0; c < ncols; c += 8) {
        const int n = min(8, ncols - c);
        const auto go = n == 1 ? launch_narrow<F, 1> : n == 2 ? launch_narrow<F, 2> : n <= 4 ? launch_narrow<F, 4> : launch_narrow<F, 8>;
        go(w, act + std::size_t(c) * (n_in / 256) * kColBytes, y + std::size_t(c) * n_out, n_in, n_out, n, s);
    }
}

void run(int type, const void* w, const void* xt, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const char* const act = static_cast<const char*>(xt);
    if (type == 12) run_as<Q4>(w, act, y, n_in, n_out, ncols, s);
    else run_as<Q5>(w, act, y, n_in, n_out, ncols, s);
}

}  // namespace dp4a
