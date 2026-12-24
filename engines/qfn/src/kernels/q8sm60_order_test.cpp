// src/kernels/q8sm60_order_test.cpp - the Pascal packed kernel's per-32 order against the exact kernels' walk, on
// the CPU: the fact under SAGUARO_SM61_Q8IL's "not token-identical to the default" documentation.
//
// On a Pascal card SAGUARO_Q8_SM60 (on by default) packs every eligible Q8_0 matrix, and native_q8_0_mmvq on a
// registered key runs q8sm60::launch - the Pascal kernel (q8_sm60.cuh) - wherever that kernel takes the shape. The
// interleaved Q8_0 kernel (IlQ8_0, SAGUARO_SM61_Q8IL=1) is bitwise the EXACT kernels' walk (q8il_rows_test pins it,
// mmvq_il_parity's Q8_0 cases on the card), and the exact packed kernel is bitwise the GGUF-layout kernels too -
// but the Pascal kernel's own header says its per-32 products are added in another order than the exact kernels',
// so its outputs are not bitwise theirs (q8_sm60.cuh:20-22). That is why =1 is not token-identical to the default
// on a registered-not-declined key (the head's separate packed copy at T 2..8; the two-copy packed dense class):
// the default arm runs the Pascal order, the =1 arm the exact order, and a last-bit head logit can flip a greedy
// argmax on a near-tie (card batch 12-13's one differing two-chat answer; REPORT-q8il-not-exact.md).
//
// This test emulates both walks over random Q8_0 data - the exact multi-column kernel's (q8il_rows_test.cpp's
// ref_row verbatim: 4 warps, lane-strided kbx, four ordered partials, the 32-lane xor tree) and the Pascal
// kernel's (q8_sm60.cuh:54-83 at TPR = 32, the n_in >= 2048 case every head and dense projection of the P40's
// models is: lane-strided 16-byte chunks, the four-dp4a int chain, acc += dw * sd * float(s) per chunk, the
// TPR-wide xor tree) - and pins (1) the two orders produce different float bits on the same data, and (2) the
// difference is wide enough to flip a greedy pick between two logits inside it. The int8 dots are exact in both
// (the byte-wise signed dp4a form, q8il.hpp:47-53); everything below is float addition order, and the runs use
// -ffp-contract=off so no FMA stands in for the card's contraction choice (which stays the card's gate -
// mmvq_il_parity and the engine's identity gate; q8il.hpp:16-22). No GPU, header-only.
#include "saguaro_qfn/kernels/q8il.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using strata::kernels::f32_from_f16;
using strata::kernels::q8il_dot;

int bad = 0;
void report(const char* what, bool ok) {
    std::printf("  %-76s %s\n", what, ok ? "ok" : "*** FAIL ***");
    if (!ok) ++bad;
}

uint16_t le16(const uint8_t* p) { return (uint16_t) (p[0] | (p[1] << 8)); }
int32_t le32(const uint8_t* p) {
    return (int32_t) ((uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24));
}
uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) ((((r >> 31) << 15)) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));   // finite, non-zero
}

// a Q8_0 weight row: n_blocks * 34 bytes (half d, 32 int8), random bytes with sane scales (q8il_rows_test's)
std::vector<uint8_t> make_row(std::mt19937& rng, int n_blocks) {
    std::vector<uint8_t> w((std::size_t) n_blocks * 34);
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    for (int b = 0; b < n_blocks; ++b) {
        const uint16_t h = sane_half(rng);
        std::memcpy(&w[(std::size_t) b * 34], &h, 2);
    }
    return w;
}

// one column's plain q8_1 blocks: n_blocks * 36 bytes (half2 ds, 32 int8); the low half of ds is the scale both
// walks read (q8il_rows_test's)
std::vector<uint8_t> make_col(std::mt19937& rng, int n_blocks) {
    std::vector<uint8_t> x((std::size_t) n_blocks * 36);
    for (auto& b : x) b = (uint8_t) (rng() & 0xff);
    for (int b = 0; b < n_blocks; ++b) {
        const uint16_t h = sane_half(rng);
        std::memcpy(&x[(std::size_t) b * 36], &h, 2);
    }
    return x;
}

// The exact multi-column kernel's row walk - q8il_rows_test.cpp's ref_row verbatim (native_mmvq_multi_kernel,
// exact layout): 4 warps of 32 lanes, warp w lane l on kbx = 8w + l/4 + 32m, the activation's two words per
// block at kqs = 2*(l%4), q8il_dot's own expression per 8-value slice, the four partials added in warp order,
// then the xor tree. This is the walk IlQ8_0 is pinned bitwise to (q8il_rows_test) and what the default arm
// runs for a key the packed registry does not know (small_mmvq<Q80Block, 8>).
float exact_row(const std::vector<uint8_t>& w, const std::vector<uint8_t>& xcol, int n_blocks) {
    float v[32];
    for (int l = 0; l < 32; ++l) {
        float s[4];
        for (int wp = 0; wp < 4; ++wp) {
            float acc = 0.0f;
            const int kbx0 = 8 * wp + l / 4;
            const int kqs = 2 * (l % 4);
            for (int kbx = kbx0; kbx < n_blocks; kbx += 32) {
                const uint8_t* wb = &w[(std::size_t) kbx * 34];
                const uint8_t* xb = &xcol[(std::size_t) kbx * 36];
                const float d0 = f32_from_f16(le16(wb));
                const float d1 = f32_from_f16(le16(xb));
                acc += q8il_dot(le32(wb + 2 + 4 * kqs), le32(wb + 2 + 4 * (kqs + 1)),
                                le32(xb + 4 + 4 * kqs), le32(xb + 4 + 4 * (kqs + 1)), d0, d1);
            }
            s[wp] = acc;
        }
        v[l] = ((s[0] + s[1]) + s[2]) + s[3];
    }
    for (int o = 16; o > 0; o >>= 1) {
        float t[32];
        for (int l = 0; l < 32; ++l) t[l] = v[l] + v[l ^ o];
        for (int l = 0; l < 32; ++l) v[l] = t[l];
    }
    return v[0];
}

// The q8sm60 Pascal kernel's row walk (q8_sm60.cuh:54-83) at TPR = 32 - the n_in >= 2048 case (:114), which is
// every head and dense projection of the P40's models (the smallest is 2048). The workgroup first stages the
// window's activations into shared memory as an int8 plane per column plus one float scale per 32 (:39-46);
// here TPR threads own the row, lane-strided over its 16-byte chunks (:62), each chunk a four-dp4a int chain
// (:68-71) times dw * sd accumulated into the lane's float acc (:72), then the TPR-wide xor tree (:77-81). The
// weight side reads the packed planes - the lossless reorder of the GGUF row (the same int8 values row-major,
// one fp16 scale per 32; native_q8_0_pack_host), extracted here from the GGUF-layout row.
float pascal_row(const std::vector<uint8_t>& w, const std::vector<uint8_t>& xcol, int n_blocks) {
    const int nch = n_blocks * 2;   // 16-byte chunks, two per 32-value block
    std::vector<int8_t> qs((std::size_t) n_blocks * 32);
    std::vector<uint16_t> dpl((std::size_t) n_blocks);
    for (int b = 0; b < n_blocks; ++b) {
        std::memcpy(&dpl[(std::size_t) b], &w[(std::size_t) b * 34], 2);
        std::memcpy(&qs[(std::size_t) b * 32], &w[(std::size_t) b * 34 + 2], 32);
    }
    std::vector<int8_t> xs((std::size_t) n_blocks * 32);
    std::vector<float> sd((std::size_t) n_blocks);
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* xb = &xcol[(std::size_t) b * 36];
        std::memcpy(&xs[(std::size_t) b * 32], xb + 4, 32);
        sd[(std::size_t) b] = f32_from_f16(le16(xb));
    }
    float v[32];
    for (int l = 0; l < 32; ++l) {
        float acc = 0.0f;
        for (int c = l; c < nch; c += 32) {
            const int b = c >> 1;
            const int off = (c & 1) * 16;
            int s = 0;
            for (int i = 0; i < 4; ++i) {   // the kernel's chain: dp4a(wv.x,xv.x,0), then wv.y/.z/.w onto s
                int32_t wv, xv;
                std::memcpy(&wv, &qs[(std::size_t) c * 16 + (std::size_t) i * 4], 4);
                std::memcpy(&xv, &xs[(std::size_t) b * 32 + off + (std::size_t) i * 4], 4);
                s = STRATA_Q8IL_DP4A(wv, xv, i == 0 ? 0 : s);
            }
            const float dw = f32_from_f16(dpl[(std::size_t) b]);
            acc += dw * sd[(std::size_t) b] * (float) s;
        }
        v[l] = acc;
    }
    for (int o = 16; o > 0; o >>= 1) {
        float t[32];
        for (int l = 0; l < 32; ++l) t[l] = v[l] + v[l ^ o];
        for (int l = 0; l < 32; ++l) v[l] = t[l];
    }
    return v[0];
}
}  // namespace

int main() {
    std::mt19937 rng(20261213u);
    std::printf("q8sm60 order: the Pascal packed kernel's walk against the exact kernels' walk, per row\n");
    std::printf("(the SAGUARO_SM61_Q8IL not-token-identical fact: the default arm's kernel on a registered key\n");
    std::printf("is this one on the P40, the =1 arm's is the exact walk q8il_rows_test pins IlQ8_0 to)\n");

    // (1) the two orders differ, bitwise, on the same data - the head's and the dense projections' n_in shapes,
    // two columns as a 2-row window reads them (the per-column walks are independent)
    int total_diff = 0, total_rows = 0;
    bool have_flip_seed = false;
    float flip_e = 0.0f, flip_p = 0.0f;
    for (int n_blocks : {64, 80, 100}) {   // n_in 2048 / 2560 / 3200 - all TPR = 32
        for (int c = 0; c < 2; ++c) {
            const std::vector<uint8_t> xcol = make_col(rng, n_blocks);
            int diff = 0;
            const int rows = 64;
            for (int r = 0; r < rows; ++r) {
                const std::vector<uint8_t> w = make_row(rng, n_blocks);
                const float e = exact_row(w, xcol, n_blocks);
                const float p = pascal_row(w, xcol, n_blocks);
                if (bits(e) != bits(p)) ++diff;
                if (!have_flip_seed) {   // keep the first pair at least 2 ulps apart for part (2)
                    const float lo = std::fmin(e, p), hi = std::fmax(e, p);
                    const float mid = std::nextafter(lo, hi);
                    if (mid != lo && mid != hi) {
                        have_flip_seed = true;
                        flip_e = e;
                        flip_p = p;
                    }
                }
            }
            total_diff += diff;
            total_rows += rows;
            char name[96];
            std::snprintf(name, sizeof name, "Pascal != exact, n_in %d, column %d: %d of %d rows differ", n_blocks * 32,
                          c, diff, rows);
            report(name, diff > 0);
        }
    }

    // (2) the difference is wide enough to flip a greedy pick: two logits inside the kernel-order difference are
    // picked differently by the two walks. Row a's logit is E (exact) / P (Pascal); row b's is a float L strictly
    // between them (E and P at least 2 ulps apart, so L exists and is distinct from both): the exact walk picks
    // the larger of (E, L), the Pascal walk the larger of (P, L) - opposite rows.
    if (have_flip_seed) {
        const float lo = std::fmin(flip_e, flip_p), hi = std::fmax(flip_e, flip_p);
        const float L = std::nextafter(lo, hi);
        const int pick_exact = (flip_e >= L) ? 0 : 1;   // row a vs row b under the exact walk
        const int pick_pascal = (flip_p >= L) ? 0 : 1;  // row a vs row b under the Pascal walk
        char name[128];
        std::snprintf(name, sizeof name, "a greedy pick inside the order difference flips (L = nextafter, %g vs %g)",
                      (double) flip_e, (double) flip_p);
        report(name, pick_exact != pick_pascal && L > lo && L < hi);
    } else {
        report("a greedy pick inside the order difference flips (no >= 2-ulp pair found)", false);
    }

    std::printf("  %d of %d rows differ bitwise between the two orders\n", total_diff, total_rows);
    std::printf("%s\n", bad ? "q8sm60_order_test: FAILED" : "q8sm60_order_test: OK");
    return bad ? 1 : 0;
}