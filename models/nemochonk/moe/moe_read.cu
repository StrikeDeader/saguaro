// models/nemochonk/moe/moe_read.cu - moe_read.hpp's kernels.  The tile loaders, the tile product and the q8_1
// activations are llama.cpp's (ggml-cuda mmq.cuh, MIT); the block's walk over the active experts (a pointer a
// expert, only the tiles that hold picks) and the squared-relu write-back are this file's.
#include "nemochonk/moe/moe_read.hpp"

#include "saguaro/prefill/moe_mmq.hpp"

#include "common.cuh"
#include "mmq.cuh"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace nemochonk::moe::rd {
namespace {

namespace mmq = maya::prefill::mmq;

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk moe read: ") + what + ": " + cudaGetErrorString(e));
}
unsigned blocks_of(int64_t n, int64_t t) { return (unsigned) ((n + t - 1) / t); }

// the card's own picks grouped by expert: bounds (ne + 1), item (T k: pick i = t k + j a position, the rest 0),
// row (T k: item / k), inv (T k: the pick's position, -1 not here)
__global__ void group_kernel(const int32_t* ids, const uint8_t* const* tab, int32_t* bounds, int32_t* row,
                             int32_t* inv, int n, int k, int ne) {
    extern __shared__ int32_t cur[];
    const int tid = threadIdx.x, nt = blockDim.x;
    for (int e = tid; e < ne; e += nt) cur[e] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += nt) {
        const int e = ids[i];
        row[i] = 0;
        if (e >= 0 && tab[e]) atomicAdd(&cur[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int off = 0;
        for (int e = 0; e < ne; ++e) {
            const int c = cur[e];
            bounds[e] = off;
            cur[e] = off;
            off += c;
        }
        bounds[ne] = off;
    }
    __syncthreads();
    for (int i = tid; i < n; i += nt) {
        const int e = ids[i];
        int p = -1;
        if (e >= 0 && tab[e]) {
            p = atomicAdd(&cur[e], 1);
            row[p] = i / k;
        }
        inv[i] = p;
    }
}

// the batch's column tiles: tb[e] the first tile of expert e's rows inside [lo, hi)
__global__ void tiles_kernel(const int32_t* bounds, int32_t* tb, int ne, int lo, int hi, int J) {
    int32_t t = 0;
    for (int e = 0; e < ne; ++e) {
        tb[e] = t;
        const int a = max(bounds[e], lo), z = min(bounds[e + 1], hi);
        if (z > a) t += (z - a + J - 1) / J;
    }
    tb[ne] = t;
}

template <ggml_type type, int J, bool relu2>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(type, J, false), 1)
__global__ void product_kernel(const uint8_t* const* tab, const int* y, const int32_t* bounds, const int32_t* tb,
                               float* dst, int ne, int lo, int hi, int nrows, int stride_row_x, int ncols_y,
                               int kblocks, float clamp) {
    if constexpr (ggml_cuda_mmq_get_config(type, J, false).type == GGML_TYPE_COUNT) {
        return;
    } else {
        const int job = blockIdx.y;
        if (job >= tb[ne]) return;
        int e = 0;
        for (int l = 0, r = ne; r - l > 1;) {   // the last expert whose first tile is at or before the job
            const int m = (l + r) >> 1;
            if (tb[m] <= job) l = m;
            else r = m;
            e = l;
        }
        constexpr int warp_size = ggml_cuda_get_physical_warp_size();
        constexpr int nwarps = ggml_cuda_mmq_get_nthreads(type, J, false) / warp_size;
        constexpr int qk = ggml_cuda_type_traits<type>::qk;
        constexpr int I = ggml_cuda_mmq_get_I(type, J, false);
        constexpr ggml_cuda_mmq_load_tiles_t load_tiles = ggml_cuda_mmq_get_load_tiles<type, J, false, false>();
        constexpr ggml_cuda_mmq_vec_dot_t vec_dot = ggml_cuda_mmq_get_vec_dot<type, J, false>();
        constexpr ggml_cuda_mmq_write_back_t write_back = ggml_cuda_mmq_get_write_back<type, J, false, false>();
        constexpr int sz = sizeof(block_q8_1_mmq) / sizeof(int);
        constexpr int per_iter = ggml_cuda_mmq_get_K_vram(type, J, false) / qk;

        extern __shared__ int data_mul_mat_q[];
        int* ids = data_mul_mat_q;
        int* tile_y = data_mul_mat_q + J;
        int* tile_x = tile_y + GGML_PAD(J * MMQ_TILE_Y_K, nwarps * warp_size);
        const int tid = threadIdx.y * warp_size + threadIdx.x;
        for (int j = tid; j < J; j += nwarps * warp_size) ids[j] = j;

        const char* x = reinterpret_cast<const char*>(tab[e]);
        const int c0 = max(bounds[e], lo) - lo + (job - tb[e]) * J, c1 = min(bounds[e + 1], hi) - lo;
        const int it = blockIdx.x, max_i = nrows - it * I - 1, max_j = c1 - c0 - 1;
        const int off_x = it * I * stride_row_x;
        y += c0 * sz;
        float sum[J * I / (nwarps * warp_size)] = {0.0f};
        for (int kb0 = 0; kb0 < kblocks; kb0 += per_iter) {
            load_tiles(x, nullptr, tile_x, off_x + kb0, max_i, stride_row_x);
            for (int half = 0; half < 2; ++half) {
                const int* by0 = y + ncols_y * ((kb0 * qk / QK8_1_MMQ) * sz + half * sz);
#pragma unroll
                for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) tile_y[l0 + tid] = by0[l0 + tid];
                __syncthreads();
                vec_dot(tile_x, tile_y, sum, half * MMQ_TILE_NE_K);
                __syncthreads();
            }
        }
        if constexpr (relu2) {
            const float ic = 1.0f / clamp;
#pragma unroll
            for (int n = 0; n < J * I / (nwarps * warp_size); ++n) {
                float t = tanhf(sum[n] * ic) * clamp;
                t = t > 0.0f ? t : 0.0f;
                sum[n] = t * t;
            }
        }
        write_back(sum, ids, dst + (size_t) c0 * nrows + it * I, nullptr, nrows, max_i, max_j, 0.0f);
    }
}

// sum[t] (+)= weights * the picks' rows that lie in the batch
__global__ void __launch_bounds__(256) acc_kernel(const float* y, const float* w, const int32_t* inv, float* sum, int T,
                                                  int k, int lat, int lo, int hi, int first) {
    const int t = blockIdx.x;
    for (int c = threadIdx.x; c < lat; c += blockDim.x) {
        float s = first ? 0.0f : sum[(size_t) t * lat + c];
        for (int j = 0; j < k; ++j) {
            const int p = inv[t * k + j];
            if (p >= lo && p < hi) s += w[t * k + j] * y[(size_t) (p - lo) * lat + c];
        }
        sum[(size_t) t * lat + c] = s;
    }
}

__global__ void __launch_bounds__(256) merge_norm_kernel(float* sum, const float* far, const float* w, float* y,
                                                         int lat, float eps) {
    __shared__ double part[8];
    __shared__ float inv;
    float* s = sum + (size_t) blockIdx.x * lat;
    const float* f = far ? far + (size_t) blockIdx.x * lat : nullptr;
    double a = 0.0;
    for (int c = threadIdx.x; c < lat; c += 256) {
        if (f) s[c] += f[c];
        a += (double) s[c] * s[c];
    }
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xFFFFFFFFu, a, off);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = a;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        for (int i = 0; i < 8; ++i) t += part[i];
        inv = 1.0f / sqrtf((float) (t / (double) lat) + eps);
    }
    __syncthreads();
    for (int c = threadIdx.x; c < lat; c += 256) y[(size_t) blockIdx.x * lat + c] = s[c] * inv * w[c];
}

struct Prod {
    const uint8_t* const* tab;
    const void* xq;
    const int32_t *bounds, *tb;
    float* dst;
    int ne, lo, hi;
    int64_t rows, cols, ncols_y;
    float clamp;
    int jobs;   // the most column tiles the batch can hold
};

template <ggml_type type, int J, bool relu2>
bool launch(const Prod& p, cudaStream_t s) {
    const int dev = ggml_cuda_get_device(), cc = ggml_cuda_info().devices[dev].cc;
    const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config(type, J, false, cc);
    if (c.type == GGML_TYPE_COUNT) return false;
    const int warp = ggml_cuda_info().devices[dev].warp_size;
    const size_t shm = mmq_get_nbytes_shared(c, cc);
    const int bpr = (int) (p.cols / ggml_cuda_type_traits<type>::qk);
    CUDA_SET_SHARED_MEMORY_LIMIT((product_kernel<type, J, relu2>), shm);   // Q2_K and the IQ rows need more than the default 48 KiB
    product_kernel<type, J, relu2><<<dim3((unsigned) ((p.rows + c.I - 1) / c.I), (unsigned) p.jobs),
                                     dim3(warp, c.nthreads / warp), shm, s>>>(
        p.tab, (const int*) p.xq, p.bounds, p.tb, p.dst, p.ne, p.lo, p.hi, (int) p.rows, bpr, (int) p.ncols_y, bpr,
        p.clamp);
    return true;
}
template <bool relu2, int J>
bool launch_t(ggml_type t, const Prod& p, cudaStream_t s) {
    switch (t) {
        case GGML_TYPE_MXFP4: return launch<GGML_TYPE_MXFP4, J, relu2>(p, s);
        case GGML_TYPE_Q8_0: return launch<GGML_TYPE_Q8_0, J, relu2>(p, s);
        case GGML_TYPE_Q2_K: return launch<GGML_TYPE_Q2_K, J, relu2>(p, s);
        case GGML_TYPE_Q3_K: return launch<GGML_TYPE_Q3_K, J, relu2>(p, s);
        case GGML_TYPE_Q4_K: return launch<GGML_TYPE_Q4_K, J, relu2>(p, s);
        case GGML_TYPE_Q5_K: return launch<GGML_TYPE_Q5_K, J, relu2>(p, s);
        case GGML_TYPE_Q6_K: return launch<GGML_TYPE_Q6_K, J, relu2>(p, s);
        case GGML_TYPE_IQ1_S: return launch<GGML_TYPE_IQ1_S, J, relu2>(p, s);
        case GGML_TYPE_IQ2_XXS: return launch<GGML_TYPE_IQ2_XXS, J, relu2>(p, s);
        case GGML_TYPE_IQ2_XS: return launch<GGML_TYPE_IQ2_XS, J, relu2>(p, s);
        case GGML_TYPE_IQ2_S: return launch<GGML_TYPE_IQ2_S, J, relu2>(p, s);
        case GGML_TYPE_IQ3_XXS: return launch<GGML_TYPE_IQ3_XXS, J, relu2>(p, s);
        case GGML_TYPE_IQ3_S: return launch<GGML_TYPE_IQ3_S, J, relu2>(p, s);
        case GGML_TYPE_IQ4_XS: return launch<GGML_TYPE_IQ4_XS, J, relu2>(p, s);
        default: return false;
    }
}
template <bool relu2>
void product(uint32_t t, int J, const Prod& p, cudaStream_t s) {
    const ggml_type g = (ggml_type) t;
    const bool ok = J == 64 ? launch_t<relu2, 64>(g, p, s) : J == 32 ? launch_t<relu2, 32>(g, p, s)
                                                                      : launch_t<relu2, 16>(g, p, s);
    if (!ok) throw std::runtime_error("nemochonk moe read: no product for expert type " + std::to_string(t));
    ck("product");
}

bool type_ok(uint32_t t) {
    switch ((ggml_type) t) {
        case GGML_TYPE_MXFP4: case GGML_TYPE_Q8_0: case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_XS: return true;
        default: return false;
    }
}

// llama.cpp sums a block's activations before their rounding; IQ1_S's grid (0, 1, 2 about -1) then keeps the rounding of
// the offset's part (2.4 % off instead of 1.4).  The sums from the rounded values, as its one-row kernel has them
__global__ void sums_kernel(block_q8_1_mmq* y, int64_t blocks) {
    const int64_t at = (int64_t) blockIdx.x * (blockDim.x / 4) + threadIdx.x / 4;
    if (at >= blocks) return;
    const int i = threadIdx.x % 4;
    const int8_t* q = reinterpret_cast<const int8_t*>(y[at].qs) + 32 * i;
    int sum = 0;
    for (int j = 0; j < 32; ++j) sum += q[j];
    const float d = __half2float(y[at].ds4[i].x);
    y[at].ds4[i] = make_half2(d, d * (float) sum);
}
void round_rows(const float* x, const int32_t* row, void* q, uint32_t t, int64_t n, int64_t rows, cudaStream_t s) {
    mmq::quantize(x, row, q, (int) t, n, n, rows, s);
    if (t != GGML_TYPE_IQ1_S) return;
    const int64_t blocks = n / 128 * rows;
    sums_kernel<<<(unsigned) ((blocks + 63) / 64), 256, 0, s>>>(static_cast<block_q8_1_mmq*>(q), blocks);
}

struct Lay {   // the scratch's parts
    size_t bounds, tb, row, inv, xl, xa, total;
};
Lay lay(int64_t T, int64_t k, int64_t ne, int64_t lat, int64_t ffn, int64_t batch) {
    const int64_t n = T * k, nb = std::min(n, batch);
    Lay L{};
    size_t at = 0;
    auto put = [&](size_t b) {
        const size_t o = at;
        at += (b + 255) & ~(size_t) 255;
        return o;
    };
    L.bounds = put((size_t) (ne + 1) * 4), L.tb = put((size_t) (ne + 1) * 4);
    L.row = put((size_t) n * 4), L.inv = put((size_t) n * 4);
    L.xl = put(mmq::q8_bytes(nb + 128, lat));   // (a block's tile reads whole columns of J rows)
    L.xa = put(mmq::q8_bytes(nb + 128, ffn));
    L.total = at;
    return L;
}

}  // namespace

bool supported(uint32_t t_up, uint32_t t_down, int64_t lat, int64_t ffn) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    return false;   // (its MXFP4 products read another activation format)
#endif
    if (!type_ok(t_up) || !type_ok(t_down) || lat % 256 || ffn % 256) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    const int cc = ggml_cuda_info().devices[dev].cc;
    for (int J : {16, 32, 64})
        for (uint32_t t : {t_up, t_down}) {
            const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config((ggml_type) t, J, false, cc);
            if (c.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(c, cc) > ggml_cuda_info().devices[dev].smpbo)
                return false;
        }
    return true;
}

size_t scratch_bytes(int64_t T, int64_t k, int64_t ne, int64_t lat, int64_t ffn, int64_t batch) {
    return lay(T, k, ne, lat, ffn, batch).total;
}

void run(const Part& p, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    const Lay L = lay(p.T, p.k, p.ne, p.lat, p.ffn, p.batch);
    char* base = static_cast<char*>(p.scratch);
    int32_t* bounds = reinterpret_cast<int32_t*>(base + L.bounds);
    int32_t* tb = reinterpret_cast<int32_t*>(base + L.tb);
    int32_t* row = reinterpret_cast<int32_t*>(base + L.row);
    int32_t* inv = reinterpret_cast<int32_t*>(base + L.inv);
    const int64_t n = p.T * p.k;
    group_kernel<<<1, 1024, (size_t) p.ne * 4, s>>>(p.ids, p.up_tab, bounds, row, inv, (int) n, (int) p.k, (int) p.ne);
    const int64_t avg = n / p.ne;
    const int J = avg >= 24 ? 64 : avg >= 8 ? 32 : 16;
    for (int64_t lo = 0; lo < n; lo += p.batch) {
        const int64_t nb = std::min(p.batch, n - lo), hi = lo + nb;
        tiles_kernel<<<1, 1, 0, s>>>(bounds, tb, (int) p.ne, (int) lo, (int) hi, J);
        const int jobs = (int) std::min<int64_t>(nb, p.ne + nb / J);
        round_rows(p.latent, row + lo, base + L.xl, p.t_up, p.lat, nb, s);
        product<true>(p.t_up, J, {p.up_tab, base + L.xl, bounds, tb, p.a, (int) p.ne, (int) lo, (int) hi, p.ffn, p.lat, nb,
                                  p.clamp, jobs}, s);
        round_rows(p.a, nullptr, base + L.xa, p.t_down, p.ffn, nb, s);
        product<false>(p.t_down, J, {p.down_tab, base + L.xa, bounds, tb, p.y, (int) p.ne, (int) lo, (int) hi, p.lat, p.ffn,
                                     nb, 0.0f, jobs}, s);
        acc_kernel<<<(unsigned) p.T, 256, 0, s>>>(p.y, p.weights, inv, p.sum, (int) p.T, (int) p.k, (int) p.lat, (int) lo,
                                                  (int) hi, lo == 0);
    }
    ck("run");
}

void merge_norm(float* sum, const float* far, const float* w, float* y, int64_t T, int64_t lat, float eps, void* stream) {
    if (T <= 0) return;
    merge_norm_kernel<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(sum, far, w, y, (int) lat, eps);
    ck("merge_norm");
}

}  // namespace nemochonk::moe::rd
