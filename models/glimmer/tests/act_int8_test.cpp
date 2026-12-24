// The per-token INT8 activation entries on synthetic tensors (GL0.10): the act_i8 format against an
// independent re-quantisation, the integer-dot gemv / mmq against a per-value transcription of the
// pinned block walks AND against a float model (maya's decodes x the expanded activation, dotted in
// double), the dequant path against the same float model bit for bit, and the fused entries against
// the compositions they fuse.  No fixtures: random activations and structured random blocks, so this
// runs wherever the library does.
#include "saguaro/kernels/glimmer_linear.hpp"

#include "saguaro/kernels/glimmer_linear_body.inc"

#include "saguaro/artifact/dequant.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace maya::kernels;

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

static std::mt19937 g_rng(20261220);

static float urand() { return (float) ((double) (g_rng() % 2000000) / 1000000.0 - 1.0); }
static float urand01() { return (float) ((double) (g_rng() % 1000000) / 1000000.0); }

static const int kTypes[] = {0, 1, 2, 6, 8, 11, 12, 13, 14, 20, 23, 42};
static const int kNTypes = (int) (sizeof(kTypes) / sizeof(kTypes[0]));

static const char* type_name(int t) {
    switch (t) {
        case 0: return "F32";
        case 1: return "F16";
        case 2: return "Q4_0";
        case 6: return "Q5_0";
        case 8: return "Q8_0";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 20: return "IQ4_NL";
        case 23: return "IQ4_XS";
        case 42: return "Q2_0";
        default: return "?";
    }
}

// ---- references, none of them this library's own walks

// maya's scalar decode of one block (linear_test.cpp's ref_block, same table).
static void ref_block(int t, const uint8_t* blk, float* out) {
    switch (t) {
        case 2: maya::dequantize_q4_0(blk, out); break;
        case 6: maya::dequantize_q5_0(blk, out); break;
        case 8: maya::dequantize_q8_0(blk, out); break;
        case 42: maya::dequantize_q2_0(blk, out); break;
        case 11: maya::dequantize_q3_K(blk, out); break;
        case 12: maya::dequantize_q4_K(blk, out); break;
        case 13: maya::dequantize_q5_K(blk, out); break;
        case 14: maya::dequantize_q6_K(blk, out); break;
        case 20: maya::dequantize_iq4_nl(blk, out); break;
        case 23: maya::dequantize_iq4_xs(blk, out); break;
        default: break;
    }
}

static void ref_dequant_row(int type, const uint8_t* w, float* out, int64_t n) {
    if (type == 0) {
        std::memcpy(out, w, (size_t) n * 4);
        return;
    }
    if (type == 1) {
        maya::dequantize_f16(w, out, (int) n);
        return;
    }
    const int64_t be = detail::block_elems(type);
    const int64_t bb = detail::block_bytes(type);
    for (int64_t k = 0; k < n; k += be) ref_block(type, w + (k / be) * bb, out + k);
}

// The act_i8 row's scale, read independently of the library (a plain memcpy of the f32 at the row's
// tail - the layout glimmer_linear.hpp states).
static float ref_row_scale(const uint8_t* xrow, int64_t n_in) {
    float d;
    std::memcpy(&d, xrow + n_in, 4);
    return d;
}

// One weight row's code, one value at a time, transcribed from the block layouts (the bytes
// dequant_q4_K / q5_K / q6_K / q8_0 read) - no word packing, no dp4a, plain int arithmetic.  Q6_K's
// code is the RAW 6-bit value (0..63); its -32 bias is folded at the combine, as dp4a_mmq.hpp does.
static int ref_code(int t, const uint8_t* blk, int64_t v) {
    switch (t) {
        case 12: {  // Q4_K: qs at 16, sub-block g's 32 bytes at 32*(g/2), low / high nibble
            const int g = (int) (v / 32), l = (int) (v % 32);
            const uint8_t q = blk[16 + (g / 2) * 32 + l];
            return (g & 1) ? (q >> 4) : (q & 0x0F);
        }
        case 13: {  // Q5_K: ql at 48, the 5th bit at qh[l] & (1 << g)
            const int g = (int) (v / 32), l = (int) (v % 32);
            const uint8_t ql = blk[48 + (g / 2) * 32 + l];
            int code = (g & 1) ? (ql >> 4) : (ql & 0x0F);
            if (blk[16 + l] & (1 << g)) code += 16;
            return code;
        }
        case 14: {  // Q6_K: ql at 0, qh at 128; dequant_q6_K's per-value walk
            const int half = (int) (v / 128), r = (int) (v % 128), cls = r / 32, l = r % 32;
            const int qlbyte = 64 * half + (cls & 1) * 32 + l;
            const int qhbyte = 128 + 32 * half + l;
            const int qlshift = (cls >= 2) * 4, qhshift = cls * 2;
            return (int) (((blk[qlbyte] >> qlshift) & 0x0F) | ((blk[qhbyte] >> qhshift) & 3) << 4);
        }
        case 8: return (int) (int8_t) blk[2 + v];  // Q8_0: d at 0, 32 signed codes at 2
        default: return 0;
    }
}

// The pinned integer-dot gemv, transcribed per value: the same groups, the same combine expression and
// order (dp4a_mmq.hpp's fma_combine), the codes extracted one value at a time.  Bit-identical to the
// library's walk by construction of the products (exact ints), which is what makes the comparison a
// check of the word packing rather than of the arithmetic.
static void ref_gemv_q_i8_int(int t, const uint8_t* w, const uint8_t* xq, float* y, int64_t n_in,
                              int64_t n_out, int64_t rows) {
    const std::size_t wr = weight_bytes(t, n_in, 1), xr = act_i8_row_bytes(n_in);
    for (int64_t o = 0; o < n_out; ++o) {
        const uint8_t* wrow = w + (std::size_t) o * wr;
        for (int64_t r = 0; r < rows; ++r) {
            const uint8_t* xrow = xq + (size_t) r * xr;
            const float d_row = ref_row_scale(xrow, n_in);
            const int8_t* aq = (const int8_t*) xrow;
            float acc = 0.0f;
            if (t == 8) {
                for (int64_t b = 0; b < n_in / 32; ++b) {
                    const uint8_t* blk = wrow + (std::size_t) b * 34;
                    const float d = maya::kernels::f32_from_f16(
                        (uint16_t) (blk[0] | ((uint16_t) blk[1] << 8)));
                    int32_t i32 = 0;
                    for (int j = 0; j < 32; ++j)
                        i32 += (int) (int8_t) blk[2 + j] * (int) aq[b * 32 + j];
                    acc = fmaf(d_row * d, (float) i32, acc);
                }
            } else if (t == 14) {
                for (int64_t g = 0; g < n_in / 16; ++g) {
                    const uint8_t* blk = wrow + (std::size_t) (g / 16) * 210;
                    const int sc = (int) (int8_t) blk[192 + (g % 16)];
                    const float d = maya::kernels::f32_from_f16(
                        (uint16_t) (blk[208] | ((uint16_t) blk[209] << 8)));
                    int32_t i16 = 0, sa = 0;
                    for (int j = 0; j < 16; ++j) {
                        const int64_t v = g * 16 + j;
                        i16 += ref_code(14, blk, v % 256) * (int) aq[v];  // the code is per block
                        sa += (int) aq[v];
                    }
                    acc = fmaf(d_row * (d * (float) sc), (float) (i16 - 32 * sa), acc);
                }
            } else {  // 12, 13: eight sub-blocks of 32 per 256-value block, the q term then the min term
                const std::size_t bb = weight_bytes(t, 256, 1);  // 144 (Q4_K) or 176 (Q5_K)
                for (int64_t g = 0; g < n_in / 32; ++g) {
                    const uint8_t* blk = wrow + (std::size_t) (g / 8) * bb;
                    const int gb = (int) (g % 8);  // the sub-block's index WITHIN its block
                    const uint8_t* q = blk + 4;
                    int sc = 0, mn = 0;
                    if (gb < 4) {
                        sc = q[gb] & 63;
                        mn = q[gb + 4] & 63;
                    } else {
                        sc = (q[gb + 4] & 0x0F) | ((q[gb - 4] >> 6) << 4);
                        mn = (q[gb + 4] >> 4) | ((q[gb] >> 6) << 4);
                    }
                    const float d = maya::kernels::f32_from_f16(
                        (uint16_t) (blk[0] | ((uint16_t) blk[1] << 8)));
                    const float dmin = maya::kernels::f32_from_f16(
                        (uint16_t) (blk[2] | ((uint16_t) blk[3] << 8)));
                    int32_t i32 = 0, sa = 0;
                    for (int j = 0; j < 32; ++j) {
                        const int64_t v = g * 32 + j;
                        i32 += ref_code(t, blk, v % 256) * (int) aq[v];  // the code is per block
                        sa += (int) aq[v];
                    }
                    acc = fmaf(d_row * (d * (float) sc), (float) i32, acc);
                    acc = fmaf(-(d_row * (dmin * (float) mn)), (float) sa, acc);
                }
            }
            y[(size_t) r * (size_t) n_out + (std::size_t) o] = acc;
        }
    }
}

// The float model: maya's decode of the weight row against the activation expanded code * scale, the
// products accumulated in double ascending k - the dequant path's contract, and the reference the
// integer path is held to within its rounding.
static void ref_gemv_q_i8(int t, const uint8_t* w, const uint8_t* xq, float* y, int64_t n_in, int64_t n_out,
                          int64_t rows) {
    const std::size_t wr = weight_bytes(t, n_in, 1), xr = act_i8_row_bytes(n_in);
    std::vector<float> wrow((size_t) n_in), xa((size_t) n_in);
    for (int64_t o = 0; o < n_out; ++o) {
        ref_dequant_row(t, w + (std::size_t) o * wr, wrow.data(), n_in);
        for (int64_t r = 0; r < rows; ++r) {
            const uint8_t* xrow = xq + (size_t) r * xr;
            const float d_row = ref_row_scale(xrow, n_in);
            for (int64_t j = 0; j < n_in; ++j)
                xa[(size_t) j] = (float) (int8_t) xrow[j] * d_row;
            double s = 0.0;
            for (int64_t k = 0; k < n_in; ++k)
                s += (double) wrow[(size_t) k] * (double) xa[(std::size_t) k];
            y[(size_t) r * (size_t) n_out + (std::size_t) o] = (float) s;
        }
    }
}

// ---- a structured random block: the scales land on sane f16 values (no NaN, no denormal), the codes
// random, so the float model's reference is finite and the walks see real magnitudes
static void fill_block(int t, uint8_t* blk) {
    auto f16w = [&](int off, float v) {
        const uint16_t h = maya::kernels::f16_from_f32(v);
        blk[off] = (uint8_t) (h & 0xFF);
        blk[off + 1] = (uint8_t) (h >> 8);
    };
    auto bytes = [&](int off, int n) {
        for (int i = 0; i < n; ++i) blk[(std::size_t) off + i] = (uint8_t) (g_rng() & 0xFF);
    };
    switch (t) {
        case 12: f16w(0, 0.02f + urand01() * 0.2f); f16w(2, 0.001f + urand01() * 0.03f); bytes(4, 12); bytes(16, 128); break;
        case 13: f16w(0, 0.02f + urand01() * 0.2f); f16w(2, 0.001f + urand01() * 0.03f); bytes(4, 12); bytes(16, 32); bytes(48, 128); break;
        case 14: f16w(208, 0.02f + urand01() * 0.2f); bytes(0, 128); bytes(128, 64); bytes(192, 16); break;
        case 8: f16w(0, 0.02f + urand01() * 0.2f); bytes(2, 32); break;
        default: break;
    }
}

static std::vector<uint8_t> make_weights(int t, int64_t n_in, int64_t n_out) {
    const std::size_t wr = weight_bytes(t, n_in, 1);
    std::vector<uint8_t> w(wr * (size_t) n_out);
    if (!act_int8_types(t)) return w;  // the dequant path's types are filled by the caller's own bytes
    const int64_t bb = detail::block_bytes(t);
    for (int64_t o = 0; o < n_out; ++o)
        for (int64_t k = 0; k < n_in; k += 256) fill_block(t, w.data() + (std::size_t) o * wr + (k / 256) * bb);
    return w;
}

// ---- 1. the type table and the compiled default: what runs the integer walk, what the act path is
static void test_act_path() {
    for (int t = 0; t < 64; ++t) {
        const bool want = (t == 8 || t == 12 || t == 13 || t == 14);
        CHECK(act_int8_types(t) == want, "type %d: act_int8_types() = %d, want %d", t, act_int8_types(t),
              want ? 1 : 0);
    }
    CHECK(act_i8_row_bytes(256) == 260 && act_i8_row_bytes(32) == 36 && act_i8_bytes(256, 4) == 1040,
          "the row layout: codes then one f32 scale");
    CHECK(act_path_for_class(nullptr) == kActPathQ8_1, "a null class must read q8_1, not abort");
    CHECK(act_path_for_class("sm_90") == kActPathQ8_1 && act_path_for_class("gfx1201") == kActPathQ8_1 &&
              act_path_for_class("m3-ultra") == kActPathQ8_1,
          "an undecided class must read q8_1");
    // Pinned until G2 runs: no class has decided per-token INT8 yet, so the table is empty and every
    // class reads q8_1.  G2 flips entries here AND updates this pin - the plan gives the decision to
    // G2's KL bar, not to this job.
    CHECK(kActPathInt8Classes[0] == nullptr, "the INT8 class table must be empty until G2 decides");
}

// ---- 2. the act_i8 format: the scale, the codes, the ties, the zero row
static void test_quantize_format() {
    const int64_t n = 256, rows = 3;
    std::vector<float> x((size_t) rows * (size_t) n);
    for (auto& v : x) v = urand() * 4.0f;
    std::vector<uint8_t> xq(act_i8_bytes(n, rows));
    quantize_act_i8(x.data(), xq.data(), n, rows, nullptr);

    for (int64_t r = 0; r < rows; ++r) {
        const float* src = x.data() + (size_t) r * (size_t) n;
        const uint8_t* row = xq.data() + (size_t) r * act_i8_row_bytes(n);
        float amax = 0.0f;
        for (int i = 0; i < (int) n; ++i) amax = std::fmax(amax, std::fabs(src[i]));
        const float d32 = amax / 127.0f;
        CHECK(ref_row_scale(row, n) == d32, "row %d: scale %.9g vs %.9g", (int) r, ref_row_scale(row, n),
              d32);
        size_t bad = 0;
        for (int64_t i = 0; i < n; ++i) {
            int want = (int) std::nearbyint((double) src[i] / (double) d32);
            if (want > 127) want = 127;
            if (want < -128) want = -128;
            if ((int) (int8_t) row[i] != want) ++bad;
        }
        CHECK(bad == 0, "row %d: %zu of %lld codes differ from the rule", (int) r, bad, (long long) n);
        // the round trip: the codes times the scale land back on the row's values within half a scale
        // (the absolute bound - a value near zero has an unbounded RELATIVE error by construction)
        float worst = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            const float got = (float) (int8_t) row[i] * d32;
            worst = std::fmax(worst, std::fabs(got - src[i]));
        }
        CHECK(worst <= d32 * 0.5f + 1e-6f, "row %d: round trip off by %.3g (scale %.3g)", (int) r, worst,
              d32);
    }

    // the ties and the edges: a row whose amax is 127.0 has scale exactly 1.0, so the codes are the
    // values rounded half to even - the rounding PLAN-glimmer Q4 separates from llama.cpp's q8_1
    const float edge[] = {2.5f, 3.5f, -2.5f, -3.5f, 127.0f, -127.0f, 0.0f, 0.5f, 1.5f, -0.5f, -1.5f};
    std::vector<float> xe((size_t) n, 0.0f);
    for (size_t i = 0; i < sizeof(edge) / sizeof(edge[0]); ++i) xe[i] = edge[i];
    xe[n - 1] = 127.0f;  // the amax
    std::vector<uint8_t> xeq(act_i8_bytes(n, 1));
    quantize_act_i8(xe.data(), xeq.data(), n, 1, nullptr);
    const int want_edge[] = {2, 4, -2, -4, 127, -127, 0, 0, 2, 0, -2};
    for (size_t i = 0; i < sizeof(edge) / sizeof(edge[0]); ++i)
        CHECK((int) (int8_t) xeq[i] == want_edge[i], "code %zu: %d vs %d (ties to even, clamped)", i,
              (int) (int8_t) xeq[i], want_edge[i]);
    CHECK(ref_row_scale(xeq.data(), n) == 1.0f, "the amax-127 row's scale");

    // the all-zero row: scale 0, codes 0 (no NaN, no divide by zero)
    std::vector<float> xz((size_t) n, 0.0f);
    std::vector<uint8_t> xzq(act_i8_bytes(n, 1));
    quantize_act_i8(xz.data(), xzq.data(), n, 1, nullptr);
    bool zero_ok = ref_row_scale(xzq.data(), n) == 0.0f;
    for (int64_t i = 0; i < n; ++i) zero_ok = zero_ok && xzq[(size_t) i] == 0;
    CHECK(zero_ok, "the all-zero row must store scale 0 and zero codes");
}

// ---- 3. the integer path: bit-identical to the per-value transcription, and within the integer
// path's rounding of the float model
static void test_gemv_q_i8_int() {
    const int64_t n_in = 512, n_out = 8, rows = 5;
    const int int_types[] = {8, 12, 13, 14};
    for (int ti = 0; ti < 4; ++ti) {
        const int t = int_types[ti];
        const std::vector<uint8_t> w = make_weights(t, n_in, n_out);
        std::vector<float> x((size_t) rows * (size_t) n_in);
        for (auto& v : x) v = urand() * 2.0f;
        std::vector<uint8_t> xq(act_i8_bytes(n_in, rows));
        quantize_act_i8(x.data(), xq.data(), n_in, rows, nullptr);

        std::vector<float> got((size_t) rows * (size_t) n_out), ref((size_t) rows * (size_t) n_out),
            fmod((size_t) rows * (size_t) n_out);
        gemv_q_i8(t, w.data(), xq.data(), got.data(), n_in, n_out, rows, nullptr);
        ref_gemv_q_i8_int(t, w.data(), xq.data(), ref.data(), n_in, n_out, rows);
        ref_gemv_q_i8(t, w.data(), xq.data(), fmod.data(), n_in, n_out, rows);

        size_t bad = 0;
        float worst_f = 0.0f;
        for (size_t i = 0; i < got.size(); ++i) {
            if (got[i] != ref[i]) ++bad;
            const float den = std::fmax(std::fabs(fmod[i]), 1e-6f);
            worst_f = std::fmax(worst_f, std::fabs(got[i] - fmod[i]) / den);
        }
        CHECK(bad == 0, "%s gemv_q_i8: %zu of %zu differ from the per-value transcription", type_name(t),
              bad, got.size());
        // the integer path rounds once per sub-block (the fmaf combine); the float model once at the
        // end - the gap is that rounding, bounded by the partial sums' magnitude.  Measured on this
        // seed well under 1e-4; the pin leaves it room.
        CHECK(worst_f <= 1e-3f, "%s gemv_q_i8 vs the float model: worst rel %.3g", type_name(t), worst_f);
        std::fprintf(stderr, "  %s gemv_q_i8: worst rel vs float model %.3g\n", type_name(t), worst_f);

        // mmq_i8 is the same walk on the CPU - bit for bit
        std::vector<float> mq((size_t) rows * (size_t) n_out);
        mmq_i8(t, w.data(), xq.data(), mq.data(), n_in, n_out, rows, nullptr);
        CHECK(std::memcmp(got.data(), mq.data(), got.size() * 4) == 0, "%s mmq_i8 != gemv_q_i8", type_name(t));
    }
}

// ---- 4. the dequant path: the other supported types, bit-identical to the float model (the same
// expression: maya's decode, code * scale, double accumulation ascending k)
static void test_gemv_q_i8_dequant() {
    const int64_t n_in = 512, n_out = 4, rows = 3;
    const int deq_types[] = {0, 1, 2, 6, 11, 20, 23, 42};
    for (int ti = 0; ti < 8; ++ti) {
        const int t = deq_types[ti];
        std::vector<uint8_t> w(weight_bytes(t, n_in, 1) * (size_t) n_out);
        if (t == 0) {
            std::vector<float> wf((size_t) n_in * (size_t) n_out);
            for (auto& v : wf) v = urand();
            std::memcpy(w.data(), wf.data(), w.size());
        } else if (t == 1) {
            std::vector<uint8_t> h((size_t) n_in * (size_t) n_out * 2);
            for (auto& v : h) v = (uint8_t) (g_rng() & 0xFF);
            // finite, sane f16 values: rebuild from floats so no NaN lands in the reference
            std::vector<float> wf((size_t) n_in * (size_t) n_out);
            for (auto& v : wf) v = urand();
            for (size_t i = 0; i < wf.size(); ++i) {
                const uint16_t f = maya::kernels::f16_from_f32(wf[i]);
                h[2 * i] = (uint8_t) (f & 0xFF);
                h[2 * i + 1] = (uint8_t) (f >> 8);
            }
            w.assign(h.begin(), h.end());
        } else {
            for (auto& v : w) v = (uint8_t) (g_rng() & 0xFF);
        }
        std::vector<float> x((size_t) rows * (size_t) n_in);
        for (auto& v : x) v = urand() * 2.0f;
        std::vector<uint8_t> xq(act_i8_bytes(n_in, rows));
        quantize_act_i8(x.data(), xq.data(), n_in, rows, nullptr);

        std::vector<float> got((size_t) rows * (size_t) n_out), ref((size_t) rows * (size_t) n_out);
        gemv_q_i8(t, w.data(), xq.data(), got.data(), n_in, n_out, rows, nullptr);
        ref_gemv_q_i8(t, w.data(), xq.data(), ref.data(), n_in, n_out, rows);
        size_t bad = 0;
        for (size_t i = 0; i < got.size(); ++i)
            if (!(got[i] == ref[i]) && !(std::isnan(got[i]) && std::isnan(ref[i]))) ++bad;
        CHECK(bad == 0, "%s gemv_q_i8: %zu of %zu differ from the float model", type_name(t), bad,
              got.size());
    }
}

// ---- 5. the fused entries against the compositions they fuse, bit for bit
static void test_fused() {
    const int64_t n_in = 512, rows = 4;
    const int n_q = 64, n_gate = 96, n_k = 32, n_v = 32;

    // qkv_gate_i8: the activation quantised ONCE, all four reading that one buffer
    const std::vector<uint8_t> wq = make_weights(12, n_in, n_q), wg = make_weights(12, n_in, n_gate),
                             wk = make_weights(12, n_in, n_k), wv = make_weights(12, n_in, n_v);
    std::vector<float> x((size_t) rows * (size_t) n_in);
    for (auto& v : x) v = urand() * 2.0f;
    std::vector<uint8_t> xq(act_i8_bytes(n_in, rows));
    std::vector<float> yq((size_t) rows * n_q), yg((size_t) rows * n_gate), yk((size_t) rows * n_k),
        yv((size_t) rows * n_v);
    qkv_gate_i8(12, wq.data(), wg.data(), wk.data(), wv.data(), x.data(), xq.data(), yq.data(), yg.data(),
                yk.data(), yv.data(), n_in, n_q, n_gate, n_k, n_v, rows, nullptr);

    std::vector<uint8_t> uq(act_i8_bytes(n_in, rows));
    quantize_act_i8(x.data(), uq.data(), n_in, rows, nullptr);
    CHECK(std::memcmp(xq.data(), uq.data(), xq.size()) == 0, "qkv_gate_i8 quantised differently");
    std::vector<float> uqo((size_t) rows * n_q), ugo((size_t) rows * n_gate), uko((size_t) rows * n_k),
        uvo((size_t) rows * n_v);
    gemv_q_i8(12, wq.data(), uq.data(), uqo.data(), n_in, n_q, rows, nullptr);
    gemv_q_i8(12, wg.data(), uq.data(), ugo.data(), n_in, n_gate, rows, nullptr);
    gemv_q_i8(12, wk.data(), uq.data(), uko.data(), n_in, n_k, rows, nullptr);
    gemv_q_i8(12, wv.data(), uq.data(), uvo.data(), n_in, n_v, rows, nullptr);
    CHECK(std::memcmp(yq.data(), uqo.data(), yq.size() * 4) == 0, "qkv_gate_i8's q differs");
    CHECK(std::memcmp(yg.data(), ugo.data(), yg.size() * 4) == 0, "qkv_gate_i8's gate differs");
    CHECK(std::memcmp(yk.data(), uko.data(), yk.size() * 4) == 0, "qkv_gate_i8's k differs");
    CHECK(std::memcmp(yv.data(), uvo.data(), yv.size() * 4) == 0, "qkv_gate_i8's v differs");

    // swiglu_i8: silu * up, then the per-token quantisation of act
    const int64_t n = 256;
    std::vector<float> gate((size_t) rows * (size_t) n), up((size_t) rows * (size_t) n);
    for (auto& v : gate) v = urand() * 3.0f;
    for (auto& v : up) v = urand() * 3.0f;
    std::vector<float> act((size_t) rows * (size_t) n);
    std::vector<uint8_t> actq(act_i8_bytes(n, rows));
    swiglu_i8(gate.data(), up.data(), act.data(), actq.data(), n, rows, nullptr);
    std::vector<float> act_u((size_t) rows * (size_t) n);
    silu_mul(gate.data(), up.data(), act_u.data(), rows * n, nullptr);
    std::vector<uint8_t> actq_u(act_i8_bytes(n, rows));
    quantize_act_i8(act_u.data(), actq_u.data(), n, rows, nullptr);
    CHECK(std::memcmp(act.data(), act_u.data(), act.size() * 4) == 0, "swiglu_i8's act differs");
    CHECK(std::memcmp(actq.data(), actq_u.data(), actq.size()) == 0, "swiglu_i8's quantised act differs");
    // and the quantised act is what ffn_down's gemv_q_i8 reads: down(act) == down(quantise(act))
    const std::vector<uint8_t> wd = make_weights(12, n, 6);
    std::vector<float> dn((size_t) rows * 6), dnu((size_t) rows * 6);
    gemv_q_i8(12, wd.data(), actq.data(), dn.data(), n, 6, rows, nullptr);
    gemv_q_i8(12, wd.data(), actq_u.data(), dnu.data(), n, 6, rows, nullptr);
    CHECK(std::memcmp(dn.data(), dnu.data(), dn.size() * 4) == 0, "the down reads differ");

    // sandwich_i8: the norms and the residual against sandwich's, preq against quantize_act_i8's
    std::vector<float> y((size_t) rows * (size_t) n), xin((size_t) rows * (size_t) n);
    std::vector<float> post_w((size_t) n), pre_w((size_t) n);
    for (auto& v : y) v = urand();
    for (auto& v : xin) v = urand();
    for (auto& v : post_w) v = 1.0f + urand() * 0.2f;
    for (auto& v : pre_w) v = 1.0f + urand() * 0.2f;
    const float eps_post = 1e-5f, eps = 1e-5f;
    std::vector<float> res((size_t) rows * (size_t) n), pre((size_t) rows * (size_t) n);
    std::vector<uint8_t> preq(act_i8_bytes(n, rows));
    sandwich_i8(y.data(), xin.data(), post_w.data(), pre_w.data(), eps_post, eps, res.data(), pre.data(),
                preq.data(), n, rows, nullptr);
    std::vector<float> res_u((size_t) rows * (size_t) n), pre_u((size_t) rows * (size_t) n);
    std::vector<uint8_t> preq_u(act_i8_bytes(n, rows));
    sandwich(y.data(), xin.data(), post_w.data(), pre_w.data(), eps_post, eps, res_u.data(), pre_u.data(),
             nullptr, n, rows, nullptr);
    quantize_act_i8(pre_u.data(), preq_u.data(), n, rows, nullptr);
    CHECK(std::memcmp(res.data(), res_u.data(), res.size() * 4) == 0, "sandwich_i8's residual differs");
    CHECK(std::memcmp(pre.data(), pre_u.data(), pre.size() * 4) == 0, "sandwich_i8's pre-norm differs");
    CHECK(std::memcmp(preq.data(), preq_u.data(), preq.size()) == 0, "sandwich_i8's quantise differs");
}

// ---- 6. the error paths: an unsupported type and a short n_in throw, as gemv_q's do
static void test_throws() {
    const int64_t n_in = 512;
    std::vector<uint8_t> xq(act_i8_bytes(n_in, 1));
    std::vector<float> y(4);
    bool threw = false;
    try {
        gemv_q_i8(3, nullptr, xq.data(), y.data(), n_in, 4, 1, nullptr);
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw, "gemv_q_i8 must throw on an unsupported type");
    threw = false;
    try {
        gemv_q_i8(12, nullptr, xq.data(), y.data(), 100, 4, 1, nullptr);
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw, "gemv_q_i8 must throw on an n_in below the type's minimum");
}

int main() {
    test_act_path();
    test_quantize_format();
    test_gemv_q_i8_int();
    test_gemv_q_i8_dequant();
    test_fused();
    test_throws();
    std::fprintf(stderr, "%d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}