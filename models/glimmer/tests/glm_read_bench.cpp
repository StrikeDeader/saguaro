// The prompt reads' attention (glm_read_attn against glm_kv_prefill: ring + side buffer, and the global store) and
// weight multiply (mmq_tc) over Glimmer's shapes (tp 2) on one card: microseconds a call, TMAC/s and
// the largest difference from native_mmvq over the output's RMS.  glm_read_bench [rows]
#include "glimmer/kernels/glm_attn.hpp"
#include "glimmer/kernels/glm_read.hpp"
#include "saguaro/kernels/mmvq_tc.hpp"
#include "saguaro/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <tuple>
#include <vector>

using namespace maya::kernels;

namespace gk = glimmer::kernels;

// One layer's chunk of m positions at pos0 over a conversation of random records; the largest difference over the RMS.
double attn(bool local, int64_t pos0, int64_t m) {
    const int64_t hd = 128, heads = 16, window = local ? 2048 : 0, n = pos0 + m, cap = gk::glm_ring_capacity(2048);
    const int fmt = local ? (int) kGlmKvF16 : gk::kGlmKvInt4G32;
    const int64_t stride = local ? 256 : gk::glm_int4_record_bytes(hd);
    std::mt19937 rng(3);
    std::normal_distribution<float> g;
    std::vector<float> h((size_t) (n * hd));
    float *k, *v, *q, *o0, *o1;
    char *fk, *fv, *rk, *rv, *sk, *sv;
    GlmKvView* views;
    for (float** p : {&k, &v}) cudaMalloc((void**) p, n * hd * 4);
    for (float** p : {&q, &o0, &o1}) cudaMalloc((void**) p, m * heads * hd * 4);
    for (char** p : {&fk, &fv}) cudaMalloc((void**) p, n * stride);
    for (char** p : {&rk, &rv}) cudaMalloc((void**) p, cap * stride);
    for (char** p : {&sk, &sv}) cudaMalloc((void**) p, m * stride);
    cudaMallocHost((void**) &views, sizeof(GlmKvView));
    for (float* p : {k, v}) {
        for (float& x : h) x = g(rng);
        cudaMemcpy(p, h.data(), n * hd * 4, cudaMemcpyHostToDevice);
    }
    h.resize((size_t) (m * heads * hd));
    for (float& x : h) x = g(rng);
    cudaMemcpy(q, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    gk::glm_read_append(k, v, gk::glm_read_side_dst(fk, fv, 0, stride, fmt), 0, n, 1, hd, nullptr);
    gk::GlmReadKv kv;
    if (local) {
        const gk::GlmRingStore st{rk, rv, cap, 2048, fmt};
        for (int64_t p = 0; p < pos0; p += 512) {
            const int64_t c = std::min<int64_t>(512, pos0 - p);
            gk::glm_read_append(k + p * hd, v + p * hd, gk::glm_read_ring_dst(st, stride), p, c, 1, hd, nullptr);
            cudaDeviceSynchronize();
        }
        gk::glm_read_append(k + pos0 * hd, v + pos0 * hd, gk::glm_read_side_dst(sk, sv, pos0, stride, fmt), pos0, m, 1, hd, nullptr);
        kv = gk::glm_read_ring_kv(st, sk, sv, pos0, m, stride);
    } else {
        gk::GlmGlobalStore st;   // the split inside the chunk's reach: both regions are read
        st.split = pos0 / 3;
        st.host_k = fk, st.host_v = fv, st.vram_k = fk + st.split * stride, st.vram_v = fv + st.split * stride;
        st.fmt = fmt;
        kv = gk::glm_read_global_kv(st, n, stride);
    }
    GlmKvView w;
    w.k[0] = {fk, stride, n}, w.k[1] = {fk, stride, 0}, w.v[0] = {fv, stride, n}, w.v[1] = {fv, stride, 0}, w.len = n;
    *views = w;
    GlmPrefillShapes ps;
    ps.rows = 1, ps.n_heads = heads, ps.n_kv = 1, ps.head_dim = hd, ps.chunk = m;
    const auto t0 = std::chrono::steady_clock::now();
    gk::glm_kv_prefill(views, q, o0, ps, fmt, pos0, window, nullptr);
    cudaDeviceSynchronize();
    const auto t1 = std::chrono::steady_clock::now();
    gk::glm_read_attn(kv, q, o1, pos0, m, heads, 1, hd, window, nullptr);
    cudaDeviceSynchronize();
    const auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < 4; ++i) gk::glm_read_attn(kv, q, o1, pos0, m, heads, 1, hd, window, nullptr);
    cudaDeviceSynchronize();
    const auto t3 = std::chrono::steady_clock::now();
    std::vector<float> a(h.size()), b(h.size());
    cudaMemcpy(a.data(), o0, a.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), o1, b.size() * 4, cudaMemcpyDeviceToHost);
    double ss = 0, mx = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        ss += (double) a[i] * a[i];
        mx = std::isfinite(b[i]) ? std::max(mx, std::fabs((double) a[i] - b[i])) : 1e30;
    }
    const double rel = mx / std::sqrt(ss / (double) a.size());
    if (local && n < 300) {   // both against the exact softmax over the stored FP16 records
        std::vector<float> hk((size_t) (n * hd)), hv(hk.size());
        cudaMemcpy(hk.data(), k, hk.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hv.data(), v, hv.size() * 4, cudaMemcpyDeviceToHost);
        for (auto* x : {&hk, &hv})
            for (float& f : *x) f = f32_from_f16(f16_from_f32(f));
        double e0 = 0, e1 = 0;
        std::vector<double> w((size_t) n), y((size_t) hd);
        for (int64_t t = 0; t < m * heads; ++t) {
            const int64_t len = pos0 + t / heads + 1;
            double top = -1e300, sum = 0;
            for (int64_t i = 0; i < len; ++i) {
                double d = 0;
                for (int64_t j = 0; j < hd; ++j) d += (double) h[(size_t) (t * hd + j)] * hk[(size_t) (i * hd + j)];
                top = std::max(top, w[(size_t) i] = d / std::sqrt((double) hd));
            }
            std::fill(y.begin(), y.end(), 0.0);
            for (int64_t i = 0; i < len; ++i) {
                const double p = std::exp(w[(size_t) i] - top);
                sum += p;
                for (int64_t j = 0; j < hd; ++j) y[(size_t) j] += p * hv[(size_t) (i * hd + j)];
            }
            for (int64_t j = 0; j < hd; ++j) {
                e0 = std::max(e0, std::fabs(y[(size_t) j] / sum - a[(size_t) (t * hd + j)]));
                e1 = std::max(e1, std::fabs(y[(size_t) j] / sum - b[(size_t) (t * hd + j)]));
            }
        }
        const double rms = std::sqrt(ss / (double) a.size());
        std::printf("  against the exact sum: prefill %.2e, read %.2e\n", e0 / rms, e1 / rms);
    }
    const auto us = [](auto x, auto y) { return std::chrono::duration<double, std::micro>(y - x).count(); };
    std::printf("attention %-6s pos %6lld + %4lld: prefill %9.1f us, read %8.1f us, max diff / rms %.2e, %s\n",
                local ? "local" : "global", (long long) pos0, (long long) m, us(t0, t1), us(t2, t3) / 4, rel,
                cudaGetErrorString(cudaGetLastError()));
    for (void* p : {(void*) k, (void*) v, (void*) q, (void*) o0, (void*) o1, (void*) fk, (void*) fv, (void*) rk, (void*) rv, (void*) sk, (void*) sv}) cudaFree(p);
    cudaFreeHost(views);
    return rel;
}

// One decode step's attention, `rows` conversations of `len` random records in either format: the routed entry against the
// portable split-K kernels it replaces on some cards.
double decode(int fmt, int64_t len, int64_t rows) {
    const int64_t hd = 128, heads = 32, n_kv = 2, units = rows * n_kv, stride = fmt == kGlmKvF16 ? 256 : gk::glm_int4_record_bytes(hd);
    std::mt19937 rng(5);
    std::normal_distribution<float> g;
    std::vector<float> h((size_t) (len * hd));
    float *k, *q, *o0, *o1, *part;
    char *fk, *fv;
    GlmKvView* views;
    cudaMalloc((void**) &k, len * hd * 4);
    cudaMalloc((void**) &fk, len * stride);
    cudaMalloc((void**) &fv, len * stride);
    for (float** p : {&q, &o0, &o1}) cudaMalloc((void**) p, rows * heads * hd * 4);
    const int64_t splits = glimmer_attn_splits_for(len);
    cudaMalloc((void**) &part, glimmer_attn_partials_elems(rows, n_kv, splits, heads / n_kv, hd) * 4);
    cudaMallocHost((void**) &views, (size_t) units * sizeof(GlmKvView));
    for (char* dst : {fk, fv}) {
        for (float& x : h) x = g(rng);
        cudaMemcpy(k, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        gk::glm_read_append(k, k, gk::glm_read_side_dst(dst, dst, 0, stride, fmt), 0, len, 1, hd, nullptr);
        cudaDeviceSynchronize();
    }
    h.resize((size_t) (rows * heads * hd));
    for (float& x : h) x = g(rng);
    cudaMemcpy(q, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    const int64_t a = len / 3;   // two spans, as a ring that has wrapped
    for (int64_t u = 0; u < units; ++u) {
        views[u].k[0] = {fk, stride, a}, views[u].k[1] = {fk + a * stride, stride, len - a};
        views[u].v[0] = {fv, stride, a}, views[u].v[1] = {fv + a * stride, stride, len - a}, views[u].len = len;
    }
    const GlmAttnShapes sh{rows, heads, n_kv, hd};
    double us[2] = {1e30, 1e30};
    for (int rep = 0; rep < 4; ++rep)
        for (int w = 0; w < 2; ++w) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 8; ++i) {
                if (w == 1) gk::glm_kv_decode_splitk(views, q, o1, sh, fmt, splits, part, cudaStreamLegacy);
                else if (fmt == kGlmKvF16) glimmer_attn_decode_splitk(views, q, o0, sh, kGlmKvF16, splits, part, cudaStreamLegacy);
                else gk::glm_int4_decode_splitk(views, q, o0, sh, splits, part, cudaStreamLegacy);
            }
            cudaDeviceSynchronize();
            us[w] = std::min(us[w], std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 8);
        }
    std::vector<float> x(h.size()), y(h.size());
    cudaMemcpy(x.data(), o0, x.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(y.data(), o1, y.size() * 4, cudaMemcpyDeviceToHost);
    double ss = 0, mx = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        ss += (double) x[i] * x[i];
        mx = std::isfinite(y[i]) ? std::max(mx, std::fabs((double) x[i] - y[i])) : 1e30;
    }
    const double rel = mx / std::sqrt(ss / (double) x.size());
    std::printf("decode %s len %6lld rows %2lld: portable %8.1f us, routed %7.1f us, max diff / rms %.2e, %s\n",
                fmt == kGlmKvF16 ? "fp16" : "int4", (long long) len, (long long) rows, us[0], us[1], rel, cudaGetErrorString(cudaGetLastError()));
    for (void* p : {(void*) k, (void*) fk, (void*) fv, (void*) q, (void*) o0, (void*) o1, (void*) part}) cudaFree(p);
    cudaFreeHost(views);
    return rel;
}

int main(int argc, char** argv) {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd == 0) {
        std::printf("no CUDA device - skipped\n");
        return 77;
    }
    const int rows = argc > 1 ? std::atoi(argv[1]) : 256;
    struct Shape { const char* name; int in, out; };
    const Shape shapes[] = {{"q/gate", 6656, 2048}, {"k/v", 6656, 128}, {"o", 2048, 6656},
                            {"up/gg", 6656, 9984}, {"down", 9984, 6656}};
    // launch shapes to try, 0 the default: each backend codes its own (mmvq_tc.cu, mmvq_tc_rdna4.cuh)
#if defined(MAYA_USE_HIP)
    const int tunes[] = {0, 421, 441, 1641, 842};
#else
    const int tunes[] = {0, 881, 442, 1682};
#endif
    int bad = 0;
    const char what = argc > 2 ? argv[2][0] : 0;   // a: the attention alone, w: the weights alone
    if (what != 'w' && gk::glm_read_supported(16, 128, kGlmKvF16, gk::kGlmKvInt4G32))
        for (const auto& [local, pos0, m] : {std::tuple<bool, int64_t, int64_t>{true, 0, 512}, {true, 100, 77},
                                            {true, 7001, 512}, {true, 2000, 256}, {false, 0, 512}, {false, 7001, 512},
                                            {false, 32003, 256}})
            if (!(attn(local, pos0, m) < 3e-3)) ++bad;   // FP16 score weights on both sides: each is ~1e-3 off the exact sum
    if (what != 'w')
        for (const int fmt : {(int) kGlmKvF16, (int) gk::kGlmKvInt4G32})
            for (const auto& [len, r] : {std::pair<int64_t, int64_t>{5, 1}, {200, 1}, {2047, 1}, {2047, 4}, {2047, 16}, {8000, 1}, {8000, 16}})
                if (!(decode(fmt, len, r) < 3e-3)) ++bad;
    if (what == 'a') return bad;
    for (int type : {12, 13}) {
        const std::size_t bb = type == 12 ? 144 : 176, wmax = std::size_t(9984) * 26 * bb;
        std::mt19937 rng(7);
        std::vector<uint32_t> hw(wmax / 4);
        for (auto& v : hw) v = rng();
        for (std::size_t b = 0; b < wmax / bb; ++b) hw[b * bb / 4] = 0x1c001400u + (rng() & 0x01ff01ffu);
        std::normal_distribution<float> gauss;
        std::vector<float> hx(std::size_t(rows) * 9984);
        for (auto& v : hx) v = gauss(rng);
        const std::size_t ny = std::size_t(rows) * 9984;
        void *w = nullptr, *xq = nullptr, *xt = nullptr;
        float *x = nullptr, *y0 = nullptr, *y1 = nullptr;
        cudaMalloc(&w, wmax);
        cudaMalloc((void**) &x, hx.size() * 4);
        cudaMalloc(&xq, native_q8_1_bytes(9984, 1) * (rows + 8));
        cudaMalloc(&xt, std::max<std::size_t>(1, mmq_tc_act_bytes(9984, rows)));
        cudaMalloc((void**) &y0, ny * 4);
        cudaMalloc((void**) &y1, ny * 4);
        cudaMemcpy(w, hw.data(), wmax, cudaMemcpyHostToDevice);
        cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
        if (!mmq_tc_supported(type, w, 6656)) {
            std::printf("mmq_tc does not run here - skipped\n");
            return 77;
        }
        std::vector<float> a(ny), b(ny);
        for (const Shape& sh : shapes) {
            const std::size_t xr = std::size_t(sh.in / 32) * 36;
            for (int c = 0; c < rows; c += 8) {
                const int n = std::min(8, rows - c);
                native_quantize_q8_1(x + std::size_t(c) * sh.in, (char*) xq + c * xr, sh.in, n, cudaStreamLegacy);
                native_mmvq(type, w, (char*) xq + c * xr, y0 + std::size_t(c) * sh.out, sh.in, sh.out, n, cudaStreamLegacy);
            }
            mmq_tc_prepare(xq, xt, sh.in, rows, nullptr);
            cudaDeviceSynchronize();
            std::printf("type %d %-7s", type, sh.name);
            for (int k : tunes) {
                mmvq_tc_tune(k, 0);
                double best = 1e30;
                for (int rep = 0; rep < 4; ++rep) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < 4; ++i) mmq_tc(type, w, xt, y1, sh.in, sh.out, rows, nullptr);
                    cudaDeviceSynchronize();
                    best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 4);
                }
                std::printf("  [%d] %8.1f us %5.2f T", k, best, double(rows) * sh.in * sh.out / best * 1e-6);
                const std::size_t n = std::size_t(rows) * sh.out;
                cudaMemcpy(a.data(), y0, n * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(b.data(), y1, n * 4, cudaMemcpyDeviceToHost);
                double ss = 0, mx = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    ss += double(a[i]) * a[i];
                    mx = std::isfinite(b[i]) ? std::max(mx, std::fabs(double(a[i]) - b[i])) : 1e30;
                }
                const double rel = mx / std::sqrt(ss / double(n));
                if (k == 0) std::printf(" %.1e", rel);
                if (!(rel < 1e-3)) ++bad;   // the minimums' term goes through FP16
            }
            mmvq_tc_tune(0, 0);
            std::printf("\n");
        }
        for (void* p : {w, (void*) x, xq, xt, (void*) y0, (void*) y1}) cudaFree(p);
    }
    std::printf("%s\n", bad ? "FAIL: beyond rounding" : "ok");
    return bad ? 1 : 0;
}
