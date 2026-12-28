// The trunk's RoPE against the CPU twin (review S2 / F1): glm_rope_step - the device kernel on a card build,
// the CPU backend otherwise - against glm_rope_table + glm_rope_rotate on the host, both head_dims the tree
// carries.  No fixtures.  The bar:
//   the trig: each pair's cos / sin within 1 f32 ulp of the twin's.  Device f64 cos / sin are not correctly
//     rounded (CUDA documents 2 f64 ulp), so their f32 rounding can land one ulp from glibc's where the f64
//     results straddle an f32 midpoint (~2^-28 a value).  Measured by rotating (1, 0): the result is
//     (cos, sin) exactly.  The count of 1-ulp values is printed; more than 1 ulp fails.
//   the rotation: bit for bit the twin's arithmetic on the kernel's own cos / sin (products rounded before
//     the add, no FMA contraction).
// A card build sweeps every position 0 .. 1048575 x every pair; the CPU backend (the twin's own code, so
// close to tautological) the 9 positions below, or every one with --all.
#include "glimmer/glm_mem.hpp"
#include "glimmer/kernels/glm_attn.hpp"
#include "glimmer/kernels/glm_rope.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace gk = glimmer::kernels;
namespace gm = glimmer::model;

// The f32 ulps between a and b (a monotone integer map of the bits; +0 and -0 are 0 apart).
static int64_t ulps(float a, float b) {
    auto ord = [](float f) {
        int32_t i;
        std::memcpy(&i, &f, 4);
        return i < 0 ? (int64_t) INT32_MIN - (int64_t) i : (int64_t) i;
    };
    const int64_t d = ord(a) - ord(b);
    return d < 0 ? -d : d;
}

// One glm_rope_step over `rows` positions x `heads` heads of `x` (host), the result back in `x`.
static void rope_on_backend(std::vector<float>& x, const int64_t* positions, int64_t rows, int64_t heads, int64_t hd,
                            float base) {
    const size_t n = x.size();
    auto* dx = (float*) gm::dev_alloc(n * 4);
    auto* pos = (int64_t*) gm::pinned_alloc((size_t) rows * 8);
    std::memcpy(pos, positions, (size_t) rows * 8);
    gm::h2d(dx, x.data(), n * 4);
    gk::glm_rope_step(dx, pos, rows, heads, hd, base, nullptr);
    gm::sync();
    gm::d2h(x.data(), dx, n * 4);
    gm::dev_free(dx);
    gm::pinned_free(pos);
}

int main(int argc, char** argv) {
    int fail = 0, checks = 0;
    const bool card = gm::device_backend();
    const bool all = card || (argc > 1 && std::strcmp(argv[1], "--all") == 0);
    const int64_t few[] = {0, 1, 7, 2047, 2048, 65535, 262143, 999983, 1048575};
    const int64_t n_pos = all ? 1048576 : (int64_t) (sizeof(few) / sizeof(few[0]));
    const int64_t chunk = 65536;
    const float base = 10000.0f;
    for (const int64_t hd : {64, 128}) {
        const int64_t pairs = hd / 2;
        const float ts = gk::glm_rope_theta_scale(base, hd);
        int64_t one_ulp = 0, worse = 0, rot_off = 0, values = 0;
        std::vector<float> ct((size_t) pairs), st((size_t) pairs);
        for (int64_t at = 0; at < n_pos; at += chunk) {
            const int64_t rows = std::min(chunk, n_pos - at);
            std::vector<int64_t> pos((size_t) rows);
            for (int64_t r = 0; r < rows; ++r) pos[(size_t) r] = all ? at + r : few[at + r];
            // the trig: (1, 0) in every pair, one head
            std::vector<float> trig((size_t) (rows * hd), 0.0f);
            for (int64_t i = 0; i < rows * pairs; ++i) trig[(size_t) (2 * i)] = 1.0f;
            rope_on_backend(trig, pos.data(), rows, 1, hd, base);
            // the rotation: 3 heads of values, against the twin's rotation on the kernel's own cos / sin
            const int64_t heads = 3;
            std::vector<float> x((size_t) (rows * heads * hd));
            for (size_t i = 0; i < x.size(); ++i)
                x[i] = (float) ((int) ((i + (size_t) at * 7) * 2654435761u % 2001) - 1000) / 337.0f;
            std::vector<float> want = x;
            rope_on_backend(x, pos.data(), rows, heads, hd, base);
            for (int64_t r = 0; r < rows; ++r) {
                gk::glm_rope_table(ct.data(), st.data(), hd, ts, (float) pos[(size_t) r]);
                std::vector<float> dc((size_t) pairs), ds((size_t) pairs);
                for (int64_t i = 0; i < pairs; ++i) {
                    dc[(size_t) i] = trig[(size_t) (r * hd + 2 * i)];
                    ds[(size_t) i] = trig[(size_t) (r * hd + 2 * i + 1)];
#ifdef GLIMMER_TEST_METAL   // (Metal's cos / sin: near a zero many ulps, never more than 1.2e-7 off at any position)
                    worse += std::fabs(dc[(size_t) i] - ct[(size_t) i]) > 1.5e-7f || std::fabs(ds[(size_t) i] - st[(size_t) i]) > 1.5e-7f;
#endif
                    for (const int64_t u : {ulps(dc[(size_t) i], ct[(size_t) i]), ulps(ds[(size_t) i], st[(size_t) i])}) {
                        one_ulp += u == 1;
#ifndef GLIMMER_TEST_METAL
                        worse += u > 1;
#endif
                    }
                }
                for (int64_t h = 0; h < heads; ++h) {
                    float* w = want.data() + (r * heads + h) * hd;
                    gk::glm_rope_rotate(w, dc.data(), ds.data(), hd);
#ifdef GLIMMER_TEST_METAL   // (its products are fused)
                    for (int64_t d = 0; d < hd; ++d) rot_off += std::fabs(w[d] - x[(size_t) ((r * heads + h) * hd + d)]) > 5e-7f;
#else
                    for (int64_t d = 0; d < hd; ++d) rot_off += std::memcmp(w + d, x.data() + (r * heads + h) * hd + d, 4) != 0;
#endif
                }
            }
            values += rows * pairs * 2;
        }
        checks += 2;
        if (worse) {
            ++fail;
            std::fprintf(stderr, "FAIL head_dim %lld: %lld of %lld cos / sin values too far from the CPU twin's\n",
                         (long long) hd, (long long) worse, (long long) values);
        }
        if (rot_off) {
            ++fail;
            std::fprintf(stderr, "FAIL head_dim %lld: %lld rotated values differ from the twin's rotation on the same cos / sin\n",
                         (long long) hd, (long long) rot_off);
        }
        std::printf("head_dim %lld: %lld positions x %lld pairs: %lld of %lld cos / sin 1 ulp from the twin, the rotation %s\n",
                    (long long) hd, (long long) n_pos, (long long) pairs, (long long) one_ulp, (long long) values,
                    rot_off ? "DIFFERENT" : "as the twin's");
    }
    std::printf("glm_rope_bits_test: %d checks, %d failed%s\n", checks, fail,
                card ? " (the device kernel, every position)" : all ? " (the CPU backend, every position)"
                                                                    : " (the CPU backend, 9 positions)");
    return fail ? 1 : 0;
}
