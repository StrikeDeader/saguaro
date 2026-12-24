// models/nemochonk/vision/pixtral.cu - NemoChonk's Pixtral tower on the device, ONE source for CUDA (nvcc) and
// HIP (hipcc): plain FP32, no WMMA, no arch-specific feature, wave32-safe (32-thread blocks; the norms' reduction
// is a shared-memory tree that degenerates to the CPU's sequential order at blockDim.x == 1, the family's trick -
// the one tests/device's dsa.cu / mqa.cu arms exploit by compiling those files as C++ one thread at a time.  This
// file has no such arm and does not claim one: its kernels sit in an anonymous namespace and its launches are in
// line, so that pattern would need the launches split out (kernels/dsa_launch.cu's way) and the kernels exposed by
// a device header.  The arithmetic's check against pixtral.cpp is the device-parity test the manager owes on a
// card (REPORT's owed list), not a tree-side harness.)
//
// THE SAME GRAPH AS pixtral.cpp, STEP FOR STEP.  The patch pack, the patch convolution and its pre-norm, the 2-D
// rotary, the 30 blocks (pre-norm, q / k / v, the rotary, the full bidirectional attention, the out projection and
// the residual, the pre-FFN norm, the SwiGLU FFN and the residual), the pre-mm-projector norm, the merger's unfold
// and its matmul, and the GELU-tanh adapter.  The ops that are the same in more than one family's tower are not
// restated here either: vit_shared.hpp carries them and this file calls them (its NEMOCHONK_HD bodies are the
// device's).  What is here is the graph's own kernels and the launches.
//
// OP ORDER.  Every matmul is one thread per (row, output) accumulating in double over the contraction in the same
// order as pixtral.cpp's matmul, so a row's value is bit-identical between the two backends.  The attention is one
// thread per (head, query) with the CPU's two-pass softmax (the job's score row recomputed per pass and never
// staged, f32 dots, a double denominator, an f32 weighted sum).  The per-backend differences are two: the softmax reciprocal (1.0f / sum here, (float) (1.0 / sum) there, up to 1 ulp) and the rms norm's sum of squares: pixtral.cpp sums sequentially, this file
// sums with a stride of blockDim.x and then a shared-memory tree - the same order at blockDim.x == 1, and the
// family's bars (1e-5 f32, the NC BAR's 1.5e-2) absorb the rest, as they do for gdp.cu's and mtp.cu's norms.
//
// MEMORY.  The weights are the caller's: dev_upload copies a Weights view into a device buffer once (the Model,
// N1.1 / N1.3, owns its lifetime - 3.34 GB at BF16 for the published file, dev_room says how much) and the encode
// allocates only its own scratch, sized by room_for.  Nothing of the tower is kept between pictures.
//
// The launch shapes are the correctness-first ones (the N0 rule the family's jobs follow): no tiling, no shared
// staging, one thread per output element where the output is small.  Tuning is N0.11's gfx1201 pass and the N1.8
// card rows, not this job's.
#include "nemochonk/vision/pixtral.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace nemochonk::vision {
namespace {

constexpr int kNormBlock = 256;   // the rms norm's block; the shared tree is sized by it

/// A launch-error check: false when the last launch failed (the caller turns that into a refusal).  Kernel-execution
/// errors are not this function's to see; the family's rule is that the launches themselves are checked here and the
/// arithmetic is checked against pixtral.cpp by the device-parity test (owed to the card job; REPORT's owed list -
/// no tree-side harness runs this file's kernels).
bool check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "pixtral.cu: %s: %s\n", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

__global__ void pack_patches_kernel(const float* chw, int64_t w, int64_t h, int64_t ps, float* patches) {
    const int64_t ph = h / ps;
    const int64_t pw = w / ps;
    const int64_t patch_in = 3 * ps * ps;
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= ph * pw) return;
    const int64_t pr = gid / pw;
    const int64_t pc = gid % pw;
    float* dst = patches + gid * patch_in;
    int64_t idx = 0;
    for (int64_t c = 0; c < 3; ++c) {
        const float* plane = chw + c * h * w;
        for (int64_t ky = 0; ky < ps; ++ky) {
            const float* row = plane + (pr * ps + ky) * w + pc * ps;
            for (int64_t kx = 0; kx < ps; ++kx) dst[idx++] = row[kx];
        }
    }
}

/// One block per row: the sum of squares with a stride of blockDim.x, then a shared-memory tree, then the scale
/// and the weight.  At blockDim.x == 1 the tree does nothing and the sum is pixtral.cpp's sequential one.
__global__ void rms_norm_rows_kernel(const float* x, const float* w, float* y, int64_t nrows, int64_t dim, float eps) {
    __shared__ double s[kNormBlock];
    const int64_t row = blockIdx.x;
    if (row >= nrows) return;
    const float* xp = x + row * dim;
    float* yp = y + row * dim;
    double acc = 0.0;
    for (int64_t i = threadIdx.x; i < dim; i += blockDim.x) acc += (double) xp[i] * (double) xp[i];
    s[threadIdx.x] = acc;
    __syncthreads();
    for (int off = (int) blockDim.x >> 1; off > 0; off >>= 1) {
        if ((int) threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf((float) (s[0] / (double) dim) + eps);
    for (int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = xp[i] * inv;
        yp[i] = w ? v * w[i] : v;
    }
}

/// One thread per patch: that patch's q and k rows rotated (vit_shared.hpp's apply_rope2d).
__global__ void rope2d_kernel(float* q, float* k, const float* cos_t, const float* sin_t, int64_t n, int64_t d,
                              int64_t heads, int64_t hd) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    const float* cs = cos_t + gid * (hd / 2);
    const float* sn = sin_t + gid * (hd / 2);
    apply_rope2d(q + gid * d, cs, sn, heads, hd);
    apply_rope2d(k + gid * d, cs, sn, heads, hd);
}

/// One thread per (row, output): the dot in double over the contraction, in the contraction's own order, so the
/// value is pixtral.cpp's matmul's bit for bit.
__global__ void gemv_kernel(const void* wdata, int wtype, const float* x, float* y, int64_t rows, int64_t n_out,
                            int64_t k, const float* bias) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= rows * n_out) return;
    const int64_t t = gid / n_out;
    const int64_t o = gid % n_out;
    const int64_t rb = o * k;
    double s = 0.0;
    if (wtype == (int) WType::BF16) {
        const uint16_t* wr = (const uint16_t*) wdata + rb;
        const float* xt = x + t * k;
        for (int64_t i = 0; i < k; ++i) {
            const uint32_t bits = (uint32_t) wr[i] << 16;
            float wv;
            std::memcpy(&wv, &bits, 4);
            s += (double) wv * (double) xt[i];
        }
    } else {
        const float* wr = (const float*) wdata + rb;
        const float* xt = x + t * k;
        for (int64_t i = 0; i < k; ++i) s += (double) wr[i] * (double) xt[i];
    }
    float v = (float) s;
    if (bias) v += bias[o];
    y[gid] = v;
}

/// One thread per element: the block's residual, x += proj.
__global__ void add_kernel(float* x, const float* proj, int64_t n) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    x[gid] += proj[gid];
}

/// The attention's dot: one head's hd entries, f32, ascending - the CPU matmul's contraction order.
__device__ inline float attn_dot(const float* a, const float* b, int64_t hd) {
    float dot = 0.0f;
    for (int64_t i = 0; i < hd; ++i) dot += a[i] * b[i];
    return dot;
}

/// One thread per (head, query): the picture's own patches, the CPU's two-pass softmax.  The job's score row is
/// NEVER STAGED: each pass recomputes the row's dots (the same f32 dots in the same ascending order, so every
/// value is the staged version's bit for bit - same dot, same scale product, same expf argument).  Staging one
/// row per concurrent job would need heads * n * n floats (at the public geometry's cap, ~9.4 GB), so the kernel
/// indexes no score buffer at all and the encode's scratch holds none; the per-job op order is the CPU's: f32
/// dots, a two-pass softmax with a double denominator, an f32 weighted sum.
__global__ void attn_kernel(const float* q, const float* k, const float* v, float* attn, int64_t n, int64_t d,
                            int64_t heads, int64_t hd, float scale) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= heads * n) return;
    const int64_t hi = gid / n;
    const int64_t qi = gid % n;
    const float* qv = q + qi * d + hi * hd;
    // pass 1: the row's maximum
    float mx = -INFINITY;
    for (int64_t ki = 0; ki < n; ++ki) {
        const float s = attn_dot(qv, k + ki * d + hi * hd, hd) * scale;
        if (s > mx) mx = s;
    }
    // pass 2: the denominator, summed in double over the exp of the recomputed dots
    double sum = 0.0;
    for (int64_t ki = 0; ki < n; ++ki) {
        sum += (double) expf(attn_dot(qv, k + ki * d + hi * hd, hd) * scale - mx);
    }
    const float inv = sum > 0.0f ? 1.0f / (float) sum : 0.0f;
    float* ov = attn + qi * d + hi * hd;
    for (int64_t i = 0; i < hd; ++i) ov[i] = 0.0f;
    // pass 3: the weighted sum, accumulated in f32 (the exp recomputed again - deterministic, the same value)
    for (int64_t ki = 0; ki < n; ++ki) {
        const float p = expf(attn_dot(qv, k + ki * d + hi * hd, hd) * scale - mx) * inv;
        const float* vv = v + ki * d + hi * hd;
        for (int64_t i = 0; i < hd; ++i) ov[i] += p * vv[i];
    }
}

__global__ void swiglu_kernel(float* gate, const float* up, int64_t n) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    gate[gid] = silu(gate[gid]) * up[gid];
}

__global__ void gelu_kernel(float* x, int64_t n, int tanh_approx) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    x[gid] = gelu_sel(x[gid], tanh_approx != 0);
}

/// One thread per (merged row, channel): the 2 x 2 block's merge^2 entries, channel-major.
__global__ void merge_unfold_kernel(const float* x, int64_t ph, int64_t pw, int64_t d, int64_t merge, float* merged) {
    const int64_t m2 = merge * merge;
    const int64_t nx = pw / merge;
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (ph / merge) * nx * d) return;
    const int64_t mi = gid / d;
    const int64_t dd = gid % d;
    const int64_t rm = mi / nx;
    const int64_t cm = mi % nx;
    float* dst = merged + mi * (d * m2) + dd * m2;
    for (int64_t dr = 0; dr < merge; ++dr) {
        for (int64_t dc = 0; dc < merge; ++dc) {
            const int64_t p = (rm * merge + dr) * pw + (cm * merge + dc);
            dst[dr * merge + dc] = x[p * d + dd];
        }
    }
}

}  // namespace

// ---------------------------------------------------------------- the device side's view of the weights

namespace {

size_t mat_bytes(const Mat& m) {
    return m.nil() ? 0u
                   : static_cast<size_t>(m.out) * static_cast<size_t>(m.in) * (m.type == WType::BF16 ? 2u : 4u);
}

size_t vec_bytes(const std::vector<float>& v) { return v.size() * sizeof(float); }

}  // namespace

size_t dev_room(const Weights& w) {
    size_t n = mat_bytes(w.patch_conv) + mat_bytes(w.merger) + mat_bytes(w.adapter_in) + mat_bytes(w.adapter_out);
    n += vec_bytes(w.ln_pre) + vec_bytes(w.pre_proj) + vec_bytes(w.adapter_b_in) + vec_bytes(w.adapter_b_out);
    for (const Layer& l : w.layers) {
        n += mat_bytes(l.wq) + mat_bytes(l.wk) + mat_bytes(l.wv) + mat_bytes(l.wo) + mat_bytes(l.w1) +
             mat_bytes(l.w2) + mat_bytes(l.w3);
        n += vec_bytes(l.attn_norm) + vec_bytes(l.ffn_norm);
    }
    return n;
}

bool dev_upload(const Weights& src, DevWeights& dst, uint8_t* room, std::string& err) {
    if (!room) {
        err = "pixtral: dev_upload needs a device buffer";
        return false;
    }
    const size_t need = dev_room(src);
    dst.room = room;
    dst.room_bytes = need;
    size_t off = 0;
    auto take = [&](size_t n) -> uint8_t* {
        if (off + n > need) {
            err = "pixtral: the device buffer is too small for the weights";
            return nullptr;
        }
        uint8_t* p = room + off;
        off += n;
        return p;
    };
    auto put_mat = [&](const Mat& m, Mat& out) -> bool {
        out = m;
        if (m.nil()) {
            out.data = nullptr;
            return true;
        }
        const size_t n = mat_bytes(m);
        uint8_t* p = take(n);
        if (!p) return false;
        out.data = p;
        if (cudaMemcpy(p, m.data, n, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "pixtral: a weight copy failed";
            return false;
        }
        return true;
    };
    auto put_vec = [&](const std::vector<float>& v, const float*& out) -> bool {
        out = nullptr;
        if (v.empty()) return true;
        const size_t n = vec_bytes(v);
        uint8_t* p = take(n);
        if (!p) return false;
        out = reinterpret_cast<const float*>(p);
        if (cudaMemcpy(p, v.data(), n, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "pixtral: a norm copy failed";
            return false;
        }
        return true;
    };

    if (!put_mat(src.patch_conv, dst.patch_conv)) return false;
    if (!put_vec(src.ln_pre, dst.ln_pre)) return false;
    if (!put_vec(src.pre_proj, dst.pre_proj)) return false;
    if (!put_mat(src.merger, dst.merger)) return false;
    if (!put_mat(src.adapter_in, dst.adapter_in)) return false;
    if (!put_mat(src.adapter_out, dst.adapter_out)) return false;
    if (!put_vec(src.adapter_b_in, dst.adapter_b_in)) return false;
    if (!put_vec(src.adapter_b_out, dst.adapter_b_out)) return false;
    dst.layers.resize(src.layers.size());
    for (size_t i = 0; i < src.layers.size(); ++i) {
        const Layer& s = src.layers[i];
        DevLayer& d = dst.layers[i];
        if (!put_vec(s.attn_norm, d.attn_norm)) return false;
        if (!put_vec(s.ffn_norm, d.ffn_norm)) return false;
        if (!put_mat(s.wq, d.wq) || !put_mat(s.wk, d.wk) || !put_mat(s.wv, d.wv) || !put_mat(s.wo, d.wo) ||
            !put_mat(s.w1, d.w1) || !put_mat(s.w3, d.w3) || !put_mat(s.w2, d.w2)) {
            return false;
        }
    }
    if (!check("dev_upload")) {
        err = "pixtral: a weight copy failed";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------- the encode

size_t room_for(const Geo& geo, int width, int height) {
    if (!geo.valid()) return 0;   // (a degenerate hand-built geometry: patch or merge 0)
    const int64_t factor = geo.factor();
    if (width <= 0 || height <= 0 || width % factor != 0 || height % factor != 0) return 0;
    const int64_t ps = geo.patch;
    const int64_t ph = height / ps;
    const int64_t pw = width / ps;
    const int64_t n = ph * pw;
    const int64_t d = geo.n_embd;
    const int64_t hd = geo.d_head;
    const int64_t f = geo.n_ff;
    const int64_t merge = geo.merge;
    const int64_t nm = (ph / merge) * (pw / merge);
    auto fl = [](int64_t x) -> size_t { return static_cast<size_t>(x) * sizeof(float); };
    size_t n_bytes = 0;
    n_bytes += fl(n * geo.patch_in());                 // the patch matrix
    n_bytes += fl(n * d);                              // x
    n_bytes += fl(n * d);                              // h
    n_bytes += fl(n * d);                              // q
    n_bytes += fl(n * d);                              // k
    n_bytes += fl(n * d);                              // v
    n_bytes += fl(n * d);                              // attn
    n_bytes += fl(n * d);                              // proj
    n_bytes += fl(n * f);                              // gate
    n_bytes += fl(n * f);                              // up
    n_bytes += fl(n * (hd / 2) * 2);                   // the rotary's cos and sin (the bump's own size: hd / 2 a side)
    // no scores region: the attention kernel recomputes its dots per pass and stages nothing (attn_kernel)
    if (merge > 1) {
        n_bytes += fl(nm * d * merge * merge);         // the merger's unfold
        n_bytes += fl(nm * d);                         // the merger's output
    }
    n_bytes += fl(nm * geo.n_out);                     // the adapter's middle
    return n_bytes;
}

bool encode_device(const DevWeights& w, const Geo& geo, const float* d_chw, int width, int height, float* d_rows,
                   void* stream, std::string& err) {
    if (!d_chw || !d_rows || width <= 0 || height <= 0) {
        err = "pixtral: encode_device needs pixels and a rows buffer";
        return false;
    }
    // the public entry point guards itself the way the CPU path does (Tower::load): a hand-built DevWeights with a
    // geometry the tower cannot run, or with fewer layers than the geometry indexes, is refused here - not an
    // out-of-bounds w.layers[il] or a zero factor dividing by zero below
    if (!geo.valid()) {
        err = "pixtral: encode_device's geometry is not one the tower runs";
        return false;
    }
    const int factor = geo.factor();
    if (width % factor != 0 || height % factor != 0 || width > geo.max_side || height > geo.max_side) {
        err = "pixtral: encode_device wants sides that are multiples of " + std::to_string(factor) + " and at most " +
              std::to_string(geo.max_side) + ", got " + std::to_string(width) + " x " + std::to_string(height);
        return false;
    }
    if (w.layers.empty() || w.patch_conv.nil()) {
        err = "pixtral: encode_device has no weights";
        return false;
    }
    if (geo.merge > 1 && w.merger.nil()) {   // (Tower::load's refusal: no merger with merge > 1)
        err = "pixtral: encode_device's geometry merges " + std::to_string(geo.merge) + " x " +
              std::to_string(geo.merge) + " patches and its weights carry no merger";
        return false;
    }
    if (static_cast<int>(w.layers.size()) < geo.n_layer) {
        err = "pixtral: encode_device's weights carry " + std::to_string(w.layers.size()) +
              " layers, the geometry says " + std::to_string(geo.n_layer);
        return false;
    }
    const size_t scratch = room_for(geo, width, height);
    if (scratch == 0) {
        err = "pixtral: the picture's room cannot be sized";
        return false;
    }
    uint8_t* mem = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&mem), scratch) != cudaSuccess) {
        err = "pixtral: the encode's scratch could not be allocated";
        return false;
    }

    const int64_t ps = geo.patch;
    const int64_t merge = geo.merge;
    const int64_t D = geo.n_embd;
    const int64_t F = geo.n_ff;
    const int64_t H = geo.n_head;
    const int64_t hd = geo.d_head;
    const int64_t ph = height / ps;
    const int64_t pw = width / ps;
    const int64_t N = ph * pw;
    const int64_t nx = pw / merge;
    const int64_t ny = ph / merge;
    const int64_t Nm = nx * ny;

    size_t off = 0;
    auto bump = [&](size_t n) -> float* {
        float* p = reinterpret_cast<float*>(mem + off);
        off += n;
        return p;
    };
    float* patches = bump(static_cast<size_t>(N) * geo.patch_in() * sizeof(float));
    float* x = bump(static_cast<size_t>(N) * D * sizeof(float));
    float* h = bump(static_cast<size_t>(N) * D * sizeof(float));
    float* q = bump(static_cast<size_t>(N) * D * sizeof(float));
    float* k = bump(static_cast<size_t>(N) * D * sizeof(float));
    float* v = bump(static_cast<size_t>(N) * D * sizeof(float));
    float* attn = bump(static_cast<size_t>(N) * D * sizeof(float));
    float* proj = bump(static_cast<size_t>(N) * D * sizeof(float));
    float* gate = bump(static_cast<size_t>(N) * F * sizeof(float));
    float* up = bump(static_cast<size_t>(N) * F * sizeof(float));
    float* rope_cos = bump(static_cast<size_t>(N) * (hd / 2) * sizeof(float));
    float* rope_sin = bump(static_cast<size_t>(N) * (hd / 2) * sizeof(float));
    float* merged = nullptr;
    float* feat = nullptr;
    if (merge > 1) {
        merged = bump(static_cast<size_t>(Nm) * D * merge * merge * sizeof(float));
        feat = bump(static_cast<size_t>(Nm) * D * sizeof(float));
    }
    float* mid = bump(static_cast<size_t>(Nm) * geo.n_out * sizeof(float));

    const int block = 256;
    auto grid = [](int64_t total) -> dim3 { return dim3(static_cast<unsigned>((total + block - 1) / block)); };
    // the launch's stream argument is cudaStream_t (CUstream_st*); the API takes an opaque void* (the host header
    // carries no cuda_runtime.h), so each launch casts - mtp.cu's pattern
    const cudaStream_t sh = static_cast<cudaStream_t>(stream);

    // 1. the patch matrix, the patch convolution and its pre-norm
    pack_patches_kernel<<<grid(N), block, 0, sh>>>(d_chw, width, height, ps, patches);
    gemv_kernel<<<grid(N * D), block, 0, sh>>>(w.patch_conv.data, (int) w.patch_conv.type, patches, h, N, D,
                                                   geo.patch_in(), nullptr);
    rms_norm_rows_kernel<<<dim3(static_cast<unsigned>(N)), kNormBlock, 0, sh>>>(h, w.ln_pre, x, N, D, geo.eps);

    // 2. the rotary table for this picture's grid, built on the host in the same doubles as the CPU backend's
    std::vector<double> freqs;
    rope2d_freqs(geo.rope_theta, hd, freqs);
    {
        std::vector<float> cs(static_cast<size_t>(N) * (hd / 2)), sn(static_cast<size_t>(N) * (hd / 2));
        rope2d_table(ph, pw, hd, freqs, cs, sn);
        if (cudaMemcpy(rope_cos, cs.data(), cs.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(rope_sin, sn.data(), sn.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(mem);
            err = "pixtral: the rotary table could not be copied";
            return false;
        }
    }

    // 3. the blocks
    const float attn_scale = 1.0f / sqrtf((float) hd);
    for (int il = 0; il < geo.n_layer; ++il) {
        const DevLayer& l = w.layers[static_cast<size_t>(il)];
        rms_norm_rows_kernel<<<dim3(static_cast<unsigned>(N)), kNormBlock, 0, sh>>>(x, l.attn_norm, h, N, D,
                                                                                         geo.eps);
        gemv_kernel<<<grid(N * D), block, 0, sh>>>(l.wq.data, (int) l.wq.type, h, q, N, D, D, nullptr);
        gemv_kernel<<<grid(N * D), block, 0, sh>>>(l.wk.data, (int) l.wk.type, h, k, N, D, D, nullptr);
        gemv_kernel<<<grid(N * D), block, 0, sh>>>(l.wv.data, (int) l.wv.type, h, v, N, D, D, nullptr);
        rope2d_kernel<<<grid(N), block, 0, sh>>>(q, k, rope_cos, rope_sin, N, D, H, hd);
        attn_kernel<<<grid(H * N), block, 0, sh>>>(q, k, v, attn, N, D, H, hd, attn_scale);
        gemv_kernel<<<grid(N * D), block, 0, sh>>>(l.wo.data, (int) l.wo.type, attn, proj, N, D, D, nullptr);
        add_kernel<<<grid(N * D), block, 0, sh>>>(x, proj, N * D);
        rms_norm_rows_kernel<<<dim3(static_cast<unsigned>(N)), kNormBlock, 0, sh>>>(x, l.ffn_norm, h, N, D,
                                                                                         geo.eps);
        gemv_kernel<<<grid(N * F), block, 0, sh>>>(l.w1.data, (int) l.w1.type, h, gate, N, F, D, nullptr);
        gemv_kernel<<<grid(N * F), block, 0, sh>>>(l.w3.data, (int) l.w3.type, h, up, N, F, D, nullptr);
        swiglu_kernel<<<grid(N * F), block, 0, sh>>>(gate, up, N * F);
        gemv_kernel<<<grid(N * D), block, 0, sh>>>(l.w2.data, (int) l.w2.type, gate, proj, N, D, F, nullptr);
        add_kernel<<<grid(N * D), block, 0, sh>>>(x, proj, N * D);
    }

    // 4. the pre-mm-projector norm, the merger, the adapter
    const float* adapter_in = x;
    if (w.pre_proj) {
        rms_norm_rows_kernel<<<dim3(static_cast<unsigned>(N)), kNormBlock, 0, sh>>>(x, w.pre_proj, proj, N, D,
                                                                                         geo.eps);
        adapter_in = proj;
    }
    if (merge > 1 && !w.merger.nil()) {
        merge_unfold_kernel<<<grid(Nm * D), block, 0, sh>>>(adapter_in, ph, pw, D, merge, merged);
        gemv_kernel<<<grid(Nm * D), block, 0, sh>>>(w.merger.data, (int) w.merger.type, merged, feat, Nm, D,
                                                        D * merge * merge, nullptr);
        adapter_in = feat;
    }
    gemv_kernel<<<grid(Nm * geo.n_out), block, 0, sh>>>(w.adapter_in.data, (int) w.adapter_in.type, adapter_in,
                                                            mid, Nm, geo.n_out, D, w.adapter_b_in);
    gelu_kernel<<<grid(Nm * geo.n_out), block, 0, sh>>>(mid, Nm * geo.n_out, geo.gelu_tanh ? 1 : 0);
    gemv_kernel<<<grid(Nm * geo.n_out), block, 0, sh>>>(w.adapter_out.data, (int) w.adapter_out.type, mid, d_rows,
                                                            Nm, geo.n_out, geo.n_out, w.adapter_b_out);

    const bool launched = check("encode_device");
    cudaFree(mem);
    if (!launched) {
        err = "pixtral: a kernel launch failed";
        return false;
    }
    return true;
}

}  // namespace nemochonk::vision