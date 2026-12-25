// The decode step's split-K attention on one card: glm_kv_decode_splitk against the one-cell-a-warp kernels it replaced
// (glm_int4_decode_splitk / glimmer_attn_decode_splitk) and, for a few cells, the exact f64 softmax over the stored
// records.  Global stores (INT4, split over two regions) and rings (FP16), one chat's cells and several chats' mixed.
#include "glimmer/kernels/glm_attn.hpp"
#include "glimmer/kernels/glm_read.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>

using namespace maya::kernels;
namespace gk = glimmer::kernels;

namespace {
constexpr int64_t kHd = 128, kHeads = 16, kWindow = 2048;
int bad = 0;

struct Case { const char* name; bool local; int64_t pos0; std::vector<int> chat; };   // the chat each cell belongs to

void run(const Case& c) {
    const int64_t m = (int64_t) c.chat.size(), cap = c.local ? gk::glm_ring_capacity(kWindow) : c.pos0 + 64;
    const int fmt = c.local ? (int) kGlmKvF16 : gk::kGlmKvInt4G32;
    const int64_t stride = c.local ? 256 : gk::glm_int4_record_bytes(kHd);
    const int chats = 1 + *std::max_element(c.chat.begin(), c.chat.end());
    std::mt19937 rng(3);
    std::normal_distribution<float> g;
    // a chat's records as the store holds them, made on the host
    std::vector<std::vector<uint8_t>> hk((size_t) chats), hv((size_t) chats);
    std::vector<float> src((size_t) kHd);
    for (int i = 0; i < chats; ++i)
        for (auto* h : {&hk[(size_t) i], &hv[(size_t) i]}) {
            h->resize((size_t) (cap * stride));
            for (int64_t p = 0; p < cap; ++p) {
                uint8_t* r = h->data() + p * stride;
                for (float& x : src) x = g(rng);
                if (c.local)
                    for (int64_t d = 0; d < kHd; ++d) ((uint16_t*) r)[d] = f16_from_f32(src[(size_t) d]);
                else
                    for (int64_t e = 0; e < kHd / 32; ++e)
                        gk::glm_int4_quant_group(src.data() + e * 32, r + e * 16, gk::glm_int4_meta(r, kHd, e));
            }
        }
    std::vector<char*> dk((size_t) chats), dv((size_t) chats);
    for (int i = 0; i < chats; ++i)
        for (auto [d, h] : {std::pair{&dk[(size_t) i], &hk[(size_t) i]}, {&dv[(size_t) i], &hv[(size_t) i]}}) {
            cudaMalloc((void**) d, h->size());
            cudaMemcpy(*d, h->data(), h->size(), cudaMemcpyHostToDevice);
        }
    const GlmAttnShapes s{m, kHeads, 1, kHd};
    std::vector<int64_t> pos((size_t) m);
    std::vector<GlmKvView> views((size_t) m);
    std::vector<int64_t> next((size_t) chats, c.pos0);
    int64_t longest = 1;
    for (int64_t r = 0; r < m; ++r) {
        const size_t i = (size_t) c.chat[(size_t) r];
        pos[(size_t) r] = next[i]++;
        if (c.local) {
            views[(size_t) r] = gk::glm_ring_view(gk::GlmRingStore{dk[i], dv[i], cap, kWindow, fmt}, s, pos[(size_t) r], 0);
        } else {
            gk::GlmGlobalStore st;
            st.split = i % 2 ? 0 : c.pos0 / 3, st.host_k = dk[i], st.host_v = dv[i];
            st.vram_k = dk[i] + st.split * stride, st.vram_v = dv[i] + st.split * stride;
            st.fmt = fmt, st.n = pos[(size_t) r] + 1;
            views[(size_t) r] = gk::glm_global_view(st, s, 0);
        }
        longest = std::max(longest, views[(size_t) r].len);
    }
    const int64_t splits = glimmer_attn_splits_for(longest) <= 16 ? 16 : kGlmMaxSplits;
    std::vector<float> hq((size_t) (m * kHeads * kHd));
    for (float& x : hq) x = g(rng);
    float *q, *o0, *o1, *part;
    GlmKvView* dviews;
    for (float** p : {&q, &o0, &o1}) cudaMalloc((void**) p, hq.size() * 4);
    cudaMalloc((void**) &part, glm_splitk_partials_elems(m, splits, kHeads, kHd) * 4);
    cudaMalloc((void**) &dviews, m * sizeof(GlmKvView));
    cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dviews, views.data(), m * sizeof(GlmKvView), cudaMemcpyHostToDevice);
    cudaStream_t st;
    cudaStreamCreate(&st);
    const auto time = [&](auto&& f) {   // bursts of a few calls with rests: a T4 under steady load drops its clock
        f(), cudaStreamSynchronize(st);
        double best = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 3; ++i) f();
            cudaStreamSynchronize(st);
            best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 3);
        }
        return best;
    };
    const double t0 = time([&] {
        if (c.local) glimmer_attn_decode_splitk(dviews, q, o0, s, kGlmKvF16, splits, part, st);
        else gk::glm_int4_decode_splitk(dviews, q, o0, s, splits, part, st);
    });
    const double t1 = time([&] { gk::glm_kv_decode_splitk(dviews, q, o1, s, fmt, splits, part, st); });
    std::vector<float> a(hq.size()), b(hq.size());
    cudaMemcpy(a.data(), o0, a.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), o1, b.size() * 4, cudaMemcpyDeviceToHost);
    double ss = 0, mx = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        ss += (double) a[i] * a[i];
        mx = std::isfinite(b[i]) ? std::max(mx, std::fabs((double) a[i] - b[i])) : 1e30;
    }
    const double rms = std::sqrt(ss / (double) a.size());
    // the exact sum over the last cell's keys (the one furthest into a shared run)
    double e0 = 0, e1 = 0;
    const int64_t r = m - 1, len = views[(size_t) r].len, i = c.chat[(size_t) r];
    std::vector<float> kf((size_t) (len * kHd)), vf(kf.size());
    for (int64_t p = 0; p < len; ++p) {
        const int64_t at = (pos[(size_t) r] + 1 - len + p) % cap;
        for (int64_t d = 0; d < kHd; ++d)
            for (auto [f, h] : {std::pair{&kf, &hk[(size_t) i]}, {&vf, &hv[(size_t) i]}}) {
                const uint8_t* rec = h->data() + at * stride;
                (*f)[(size_t) (p * kHd + d)] = c.local ? f32_from_f16(((const uint16_t*) rec)[d]) : gk::glm_int4_g32_load(rec, kHd, d);
            }
    }
    std::vector<double> w((size_t) len);
    for (int64_t h = 0; h < kHeads; ++h) {
        const size_t row = (size_t) ((r * kHeads + h) * kHd);
        double top = -1e300, sum = 0, y[kHd] = {};
        for (int64_t p = 0; p < len; ++p) {
            double d = 0;
            for (int64_t j = 0; j < kHd; ++j) d += (double) hq[row + (size_t) j] * kf[(size_t) (p * kHd + j)];
            top = std::max(top, w[(size_t) p] = d / std::sqrt((double) kHd));
        }
        for (int64_t p = 0; p < len; ++p) {
            const double x = std::exp(w[(size_t) p] - top);
            sum += x;
            for (int64_t j = 0; j < kHd; ++j) y[j] += x * vf[(size_t) (p * kHd + j)];
        }
        for (int64_t j = 0; j < kHd; ++j) {
            e0 = std::max(e0, std::fabs(y[j] / sum - a[row + (size_t) j]));
            e1 = std::max(e1, std::fabs(y[j] / sum - b[row + (size_t) j]));
        }
    }
    const cudaError_t err = cudaGetLastError();
    const bool ok = e1 / rms < 3e-3 && mx / rms < 4e-3 && err == cudaSuccess;   // FP16 score weights: ~1e-3 off the exact sum
    if (!ok) ++bad;
    std::printf("%-22s %6lld keys %2lld cells %2lld splits: before %8.1f us, now %7.1f us; now-before / rms %.1e, off the exact sum "
                "before %.1e now %.1e %s\n", c.name, (long long) longest, (long long) m, (long long) splits, t0, t1, mx / rms,
                e0 / rms, e1 / rms, ok ? "" : err != cudaSuccess ? cudaGetErrorString(err) : "FAIL");
    for (char* p : dk) cudaFree(p);
    for (char* p : dv) cudaFree(p);
    for (void* p : {(void*) q, (void*) o0, (void*) o1, (void*) part, (void*) dviews}) cudaFree(p);
    cudaStreamDestroy(st);
}
}  // namespace

int main() {
    if (!gk::glm_decode_supported(GlmAttnShapes{1, kHeads, 1, kHd}, gk::kGlmKvInt4G32)) {
        std::printf("this card keeps the one-cell kernels - skipped\n");
        return 77;
    }
    const auto one = [](int m) { return std::vector<int>((size_t) m, 0); };
    for (int64_t len : {200, 2100, 18000, 60000})
        for (int m : {1, 2, 8, 16}) run({"global", false, len, one(m)});
    for (int64_t pos : {100, 5000})
        for (int m : {1, 2, 8, 16}) run({"ring", true, pos, one(m)});
    const int64_t cap = gk::glm_ring_capacity(kWindow);
    for (int64_t at : {2 * cap - 4, 2 * cap + kWindow - 5, 2 * cap + kWindow - 1}) run({"ring, over its end", true, at, one(8)});
    run({"global, 3 chats", false, 18000, {0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2}});
    run({"global, 8 chats", false, 18000, {0, 1, 2, 3, 4, 5, 6, 7}});
    run({"ring, 3 chats", true, 2 * cap + kWindow - 5, {0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2}});
    run({"ring, 8 chats", true, 5000, {0, 1, 2, 3, 4, 5, 6, 7}});
    std::printf("%s\n", bad ? "FAIL: beyond rounding" : "ok");
    return bad ? 1 : 0;
}
