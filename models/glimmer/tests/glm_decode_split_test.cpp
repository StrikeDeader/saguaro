// The split-K decode with more splits than positions at a small GQA group (review S1): an empty split's
// partial covers the unit's gqa rows only - the TC path wrote 16 rows, past its slot and past the buffer's
// end when gqa < 16.  FP16 K/V (the TC path on a card with matrix cores; the CPU backend otherwise), the
// partials buffer followed by a canary tail, the answer against an f64 softmax.  CPU, CUDA and HIP builds.
#include "glimmer/glm_mem.hpp"
#include "saguaro/kernels/glimmer_attn.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace mk = maya::kernels;
namespace gm = glimmer::model;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                 \
    do {                                                              \
        ++g_checks;                                                   \
        if (!(c)) {                                                   \
            ++g_fail;                                                 \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                               \
        }                                                             \
    } while (0)

// f32 -> f16 bits for values exactly representable (the test's data: small multiples of 1/16)
static uint16_t f16_bits(float f) {
    if (f == 0.0f) return 0;
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t exp = (int32_t) ((u >> 23) & 0xFF) - 127 + 15;
    const uint32_t mant = (u >> 13) & 0x3FFu;
    return (uint16_t) (sign | ((uint32_t) exp << 10) | mant);
}

int main() {
    const float kCanary = 12345.0f;
    for (const int64_t gqa : {4, 8}) {
        for (const int64_t len : {1, 3, 5}) {
            const int64_t hd = 64, n_kv = 2, n_heads = n_kv * gqa, splits = 8;
            mk::GlmAttnShapes s;
            s.rows = 1;
            s.n_heads = n_heads;
            s.n_kv = n_kv;
            s.head_dim = hd;
            const int64_t units = s.rows * n_kv;
            std::vector<float> k((size_t) (units * len * hd)), v(k.size()), q((size_t) (n_heads * hd));
            for (size_t i = 0; i < k.size(); ++i) {
                k[i] = (float) ((int) (i * 7 % 17) - 8) / 16.0f;
                v[i] = (float) ((int) (i * 5 % 13) - 6) / 16.0f;
            }
            for (size_t i = 0; i < q.size(); ++i) q[i] = (float) ((int) (i * 3 % 11) - 5) / 16.0f;
            std::vector<uint16_t> kh(k.size()), vh(v.size());
            for (size_t i = 0; i < k.size(); ++i) {
                kh[i] = f16_bits(k[i]);
                vh[i] = f16_bits(v[i]);
            }
            const size_t kv_bytes = kh.size() * 2;
            auto* dk = (uint16_t*) gm::dev_alloc(kv_bytes);
            auto* dv = (uint16_t*) gm::dev_alloc(kv_bytes);
            gm::h2d(dk, kh.data(), kv_bytes);
            gm::h2d(dv, vh.data(), kv_bytes);
            auto* views = (mk::GlmKvView*) gm::pinned_alloc(sizeof(mk::GlmKvView) * (size_t) units);
            const int64_t rec = mk::glm_kv_record_bytes(mk::kGlmKvF16, hd);
            for (int64_t u = 0; u < units; ++u) {
                views[u] = mk::GlmKvView{};
                views[u].k[0] = {dk + u * len * hd, rec, len};
                views[u].v[0] = {dv + u * len * hd, rec, len};
                views[u].len = len;
            }
            const int64_t elems = mk::glimmer_attn_partials_elems(1, n_kv, splits, gqa, hd);
            const int64_t tail = 16 * (2 + hd);
            std::vector<float> host_parts((size_t) (elems + tail), kCanary);
            auto* dparts = (float*) gm::dev_alloc(host_parts.size() * 4);
            gm::h2d(dparts, host_parts.data(), host_parts.size() * 4);
            auto* dq = (float*) gm::dev_alloc(q.size() * 4);
            auto* dout = (float*) gm::dev_alloc(q.size() * 4);
            gm::h2d(dq, q.data(), q.size() * 4);
            mk::glimmer_attn_decode_splitk(views, dq, dout, s, mk::kGlmKvF16, splits, dparts, nullptr);
            gm::sync();
            std::vector<float> out(q.size());
            gm::d2h(out.data(), dout, out.size() * 4);
            gm::d2h(host_parts.data(), dparts, host_parts.size() * 4);
            int64_t touched = 0;
            for (int64_t i = elems; i < elems + tail; ++i) touched += host_parts[(size_t) i] != kCanary;
            CHECK(touched == 0, "gqa %lld len %lld: %lld floats past the partials written",
                  (long long) gqa, (long long) len, (long long) touched);
            double worst = 0;
            for (int64_t h = 0; h < n_heads; ++h) {
                const int64_t u = h / gqa;
                std::vector<double> sc((size_t) len);
                double m = -INFINITY;
                for (int64_t p = 0; p < len; ++p) {
                    double d = 0;
                    for (int64_t e = 0; e < hd; ++e) d += (double) q[(size_t) (h * hd + e)] * k[(size_t) ((u * len + p) * hd + e)];
                    sc[(size_t) p] = d / std::sqrt((double) hd);
                    m = std::fmax(m, sc[(size_t) p]);
                }
                double l = 0;
                for (double& x : sc) l += (x = std::exp(x - m));
                for (int64_t e = 0; e < hd; ++e) {
                    double o = 0;
                    for (int64_t p = 0; p < len; ++p) o += sc[(size_t) p] * v[(size_t) ((u * len + p) * hd + e)];
                    worst = std::fmax(worst, std::fabs(o / l - out[(size_t) (h * hd + e)]));
                }
            }
            CHECK(worst < 2e-3, "gqa %lld len %lld: the answer is off by %.3g", (long long) gqa, (long long) len,
                  worst);
            gm::dev_free(dk);
            gm::dev_free(dv);
            gm::dev_free(dparts);
            gm::dev_free(dq);
            gm::dev_free(dout);
            gm::pinned_free(views);
        }
    }
    std::printf("glm_decode_split_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
