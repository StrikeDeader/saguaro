// A global layer's prompt-read attention, the read's kernel (glm_read_attn) against the split one (glm_read_attn_split), on one
// card with random INT4-g32 records and Glimmer's shape on a card of a pair (one K/V head, 16 query heads): microseconds a pass,
// TMAC/s and each one's difference from the exact softmax.  Under a minute.  glm_read_split_bench [seconds of the sustained part]
#include "glimmer/kernels/glm_kv_fmt.hpp"
#include "glimmer/kernels/glm_read.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

namespace gk = glimmer::kernels;

static void ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
template <class T>
static T* card(size_t n) {
    void* p = nullptr;
    ok(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    return (T*) p;
}

constexpr int64_t kHd = 128, kHeads = 16, kTop = 380000, kPass = 256;

struct Bench {
    int64_t rec = gk::glm_int4_record_bytes(kHd), room = gk::glm_split_room(kPass, 1);
    float *q = card<float>(2 * kPass * kHeads * kHd), *out = card<float>(2 * kPass * kHeads * kHd);
    float* part = (float*) card<char>(gk::glm_split_bytes(kPass, 1, kHeads, kHd));
    char *k = card<char>((size_t) ((kTop + 2 * kPass) * rec)), *v = card<char>((size_t) ((kTop + 2 * kPass) * rec));
    std::vector<float> hq = std::vector<float>((size_t) (2 * kPass * kHeads * kHd));

    Bench() {
        std::mt19937 rng(11);
        std::normal_distribution<float> g;
        for (float& x : hq) x = g(rng);
        ok(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "queries");
        std::vector<float> pool((size_t) (1 << 22));
        for (float& x : pool) x = g(rng);
        float* const src = card<float>(pool.size());
        ok(cudaMemcpy(src, pool.data(), pool.size() * 4, cudaMemcpyHostToDevice), "records");
        const int64_t chunk = 4096, n = kTop + 2 * kPass, span = (int64_t) pool.size() - chunk * kHd;
        const gk::GlmReadDst dst = gk::glm_read_side_dst(k, v, 0, rec, gk::kGlmKvInt4G32);
        for (int64_t p = 0; p < n; p += chunk)   // (another place of the pool each time)
            gk::glm_read_append(src + p * 7919 % span, src + (p * 104729 + 12345) % span, dst, p, std::min(chunk, n - p), 1, kHd, nullptr);
        ok(cudaDeviceSynchronize(), "the records");
        cudaFree(src);
    }
    gk::GlmReadKv kv(int64_t n) const {
        gk::GlmGlobalStore st;
        st.vram_k = k, st.vram_v = v, st.split = 0, st.fmt = gk::kGlmKvInt4G32;
        return gk::glm_read_global_kv(st, n, rec);
    }
    void run(bool split, int64_t pos0, int64_t m) const {
        if (split) gk::glm_read_attn_split(kv(pos0 + m), q, out, part, room, pos0, m, kHeads, 1, kHd, nullptr);
        else gk::glm_read_attn(kv(pos0 + m), q, out, pos0, m, kHeads, 1, kHd, 0, nullptr);
    }
    double us(bool split, int64_t pos0, int64_t m, int n) const {
        ok(cudaDeviceSynchronize(), "before");
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) run(split, pos0, m);
        ok(cudaDeviceSynchronize(), "the pass");
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
    }
    std::vector<float> answer(bool split, int64_t pos0, int64_t m) const {
        std::vector<float> h((size_t) (m * kHeads * kHd));
        run(split, pos0, m);
        ok(cudaMemcpy(h.data(), out, h.size() * 4, cudaMemcpyDeviceToHost), "the answer");
        return h;
    }
    // position pos0 + row by the exact softmax over the stored records
    std::vector<double> exact(int64_t pos0, int64_t row) const {
        const int64_t n = pos0 + row + 1;
        std::vector<uint8_t> hk((size_t) (n * rec)), hv(hk.size());
        ok(cudaMemcpy(hk.data(), k, hk.size(), cudaMemcpyDeviceToHost), "K");
        ok(cudaMemcpy(hv.data(), v, hv.size(), cudaMemcpyDeviceToHost), "V");
        std::vector<double> top((size_t) kHeads, -1e300), sum((size_t) kHeads), o((size_t) (kHeads * kHd));
        for (int64_t i = 0; i < n; ++i) {
            float ke[kHd], ve[kHd];
            for (int64_t e = 0; e < 4; ++e) {
                gk::glm_int4_dequant_group(&hk[(size_t) (i * rec + 16 * e)], gk::glm_int4_meta(&hk[(size_t) (i * rec)], kHd, e), ke + 32 * e);
                gk::glm_int4_dequant_group(&hv[(size_t) (i * rec + 16 * e)], gk::glm_int4_meta(&hv[(size_t) (i * rec)], kHd, e), ve + 32 * e);
            }
            for (int64_t h = 0; h < kHeads; ++h) {
                double s = 0;
                const float* const qh = &hq[(size_t) ((row * kHeads + h) * kHd)];
                for (int64_t d = 0; d < kHd; ++d) s += (double) qh[d] * ke[d];
                s /= std::sqrt((double) kHd);
                double* const oh = &o[(size_t) (h * kHd)];
                double &t = top[(size_t) h], &l = sum[(size_t) h];
                if (s > t) {
                    const double re = std::exp(t - s);
                    t = s, l *= re;
                    for (int64_t d = 0; d < kHd; ++d) oh[d] *= re;
                }
                const double w = std::exp(s - t);
                l += w;
                for (int64_t d = 0; d < kHd; ++d) oh[d] += w * ve[d];
            }
        }
        for (int64_t h = 0; h < kHeads; ++h)
            for (int64_t d = 0; d < kHd; ++d) o[(size_t) (h * kHd + d)] /= sum[(size_t) h];
        return o;
    }
};

static double off(const std::vector<float>& a, const std::vector<double>& want, int64_t row) {
    double e = 0, s = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double x = a[(size_t) (row * kHeads * kHd) + i] - want[i];
        e = std::isfinite(x) ? e + x * x : 1e30, s += want[i] * want[i];
    }
    return std::sqrt(e / s);
}

int main(int argc, char** argv) try {
    if (!gk::glm_read_split_supported(gk::kGlmKvInt4G32, gk::kGlmKvInt4G32)) {
        std::printf("the split read does not run on this card - skipped\n");
        return 77;
    }
    const double seconds = argc > 1 ? std::atof(argv[1]) : 6.0;
    const Bench b;
    int bad = 0;
    const auto rate = [](int64_t pos0, int64_t m, double us) { return (double) m * ((double) pos0 + (double) (m + 1) / 2) * kHeads * kHd * 2 / us * 1e-6; };
    std::printf("%8s %5s %12s %12s %7s %8s %8s  %s\n", "keys", "rows", "old us", "split us", "ratio", "old T/s", "split", "rms off the exact softmax, old / split");
    // 379999, not 380000: a last tile of 31 keys, so the partial tile is exercised on a card, not only on the host.
    for (const int64_t keys : {int64_t(4096), int64_t(32768), int64_t(131072), int64_t(379999)})
        for (const int64_t m : {int64_t(22), kPass}) {
            const int64_t pos0 = keys - m;
            const int n = keys < 40000 ? 20 : 5;
            b.us(false, pos0, m, 2), b.us(true, pos0, m, 2);
            double t[2] = {1e30, 1e30};
            for (int i = 0; i < 3; ++i)
                for (int s = 0; s < 2; ++s) t[s] = std::min(t[s], b.us(s != 0, pos0, m, n));
            // first and last rows: the last sees every tile, the first sees one fewer position than the pass.
            const std::vector<float> a0 = b.answer(false, pos0, m), a1 = b.answer(true, pos0, m);
            const double e0 = off(a0, b.exact(pos0, m - 1), m - 1), e1 = off(a1, b.exact(pos0, m - 1), m - 1);
            const double f0 = off(a0, b.exact(pos0, 0), 0), f1 = off(a1, b.exact(pos0, 0), 0);
            const bool fine = e1 < 5e-3 && e1 < 2.0 * e0 + 2e-4 && f1 < 5e-3 && f1 < 2.0 * f0 + 2e-4;
            bad += !fine;
            std::printf("%8lld %5lld %12.0f %12.0f %7.2f %8.2f %8.2f  %.1e / %.1e (first row %.1e / %.1e)%s\n", (long long) keys, (long long) m, t[0], t[1], t[0] / t[1],
                        rate(pos0, m, t[0]), rate(pos0, m, t[1]), e0, e1, f0, f1, fine ? "" : "  TOO FAR OFF");
            std::fflush(stdout);
        }
    // the old kernel at twice the blocks: how much of its time is an idle card
    {
        const double u = b.us(false, 131072 - 512, 512, 5);
        std::printf("old, 512 rows at 131072 keys: %.0f us, %.2f T/s\n", u, rate(131072 - 512, 512, u));
    }
    // long enough for the power limit to settle: the last third counts
    for (int s = 0; s < 2 && seconds > 0; ++s) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto at = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
        double sum = 0;
        int n = 0;
        while (at() < seconds) {
            const double u = b.us(s != 0, 131072 - kPass, kPass, 5);
            if (at() > seconds * 2 / 3) sum += u, ++n;
        }
        std::printf("sustained %.0f s, 131072 keys, 256 rows, %s: %.0f us, %.2f T/s\n", seconds, s ? "split" : "old", sum / std::max(n, 1),
                    rate(131072 - kPass, kPass, sum / std::max(n, 1)));
        std::fflush(stdout);
    }
    std::printf(bad ? "%d of 8 cases TOO FAR OFF\n" : "answers fine (%d off)\n", bad);
    return bad ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "glm_read_split_bench: %s\n", e.what());
    return 1;
}
