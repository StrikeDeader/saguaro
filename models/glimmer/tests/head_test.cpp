// The head on synthetic tensors: every accepted quant type through a synthetic head, the epilogue's
// op order (the cap saturating through the entry as well as at the synthetic edges), the rows
// dimension, the vocab TP split concatenated bitwise to the unsplit head, the padded-vocab and
// rows-past-vocab addressing, and the sampler seeing identical logits either way.
//
// No fixtures: the weights are random blocks and the activations random floats, so this runs wherever
// the library does.  Two references, neither of them this library's own: the dots against maya's
// decode dotted in double (the decodes themselves are pinned against maya's in linear_test.cpp),
// and the fused entries against the composition of the entries they compose with.  The sampler is
// the runtime's own (saguaro::sample), over a real LogitsWindow built on what the head wrote.
#include "glimmer/kernels/head.hpp"

#include "saguaro/kernels/glimmer_linear_body.inc"

#include "saguaro/artifact/dequant.hpp"

#include "saguaro/sample/sampler.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// gl0-4-shared moved the linear body's detail to maya::kernels::detail; the head's detail:: calls
// stay as the job wrote them.
namespace glimmer::kernels::detail {
using maya::kernels::detail::block_bytes;
using maya::kernels::detail::block_elems;
using maya::kernels::detail::q81_expand;
using maya::kernels::detail::Q81Block;
}  // namespace glimmer::kernels::detail

using namespace glimmer::kernels;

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

// maya's scalar decode of one block: the reference this library's own decode is held to.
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

// One weight row through maya's decoders, block by block.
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

// The epilogue transcribed from ref.py's head chain, independently of the library: the scale in
// f32, the cap's reciprocal in f32, tanh in double rounded once to f32, the cap back in f32.
static float ref_epilogue(float raw, float logit_scale, float softcap) {
    const float scaled = raw * logit_scale;
    if (softcap > 0.0f) {
        const float z = scaled * (1.0f / softcap);
        return (float) std::tanh((double) z) * softcap;
    }
    return scaled;
}

// The reference a head row is held to: maya's decode of the weight row against the activation
// (rebuilt from its q8_1 blocks for the quantised path), dotted in double, then the epilogue.
static void ref_head(int type, const uint8_t* w, const float* x, const uint8_t* xq, float* win,
                     int64_t n_in, int64_t vocab, int64_t rows, int64_t width, int64_t vocab_off,
                     int64_t vocab_len, float logit_scale, float softcap, bool quant) {
    const std::size_t wr = weight_bytes(type, n_in, 1);
    const std::size_t xr = q8_1_row_bytes(n_in);
    std::vector<float> wrow((size_t) n_in), xa(32);
    std::vector<float> xhat((size_t) rows * (size_t) n_in);
    if (quant) {
        for (int64_t r = 0; r < rows; ++r) {
            const detail::Q81Block* col = (const detail::Q81Block*) (xq + (size_t) r * xr);
            for (int64_t b = 0; b < n_in / 32; ++b) {
                detail::q81_expand(col + b, xa.data());
                for (int j = 0; j < 32; ++j)
                    xhat[(size_t) r * (size_t) n_in + (size_t) b * 32 + (size_t) j] = xa[(size_t) j];
            }
        }
    }
    for (int64_t o = 0; o < vocab_len; ++o) {
        ref_dequant_row(type, w + (size_t) o * wr, wrow.data(), n_in);
        for (int64_t r = 0; r < rows; ++r) {
            double s = 0.0;
            for (int64_t k = 0; k < n_in; ++k) {
                const float a = quant
                                    ? xhat[(size_t) r * (size_t) n_in + (size_t) k]
                                    : x[(size_t) r * (size_t) n_in + (size_t) k];
                s += (double) wrow[(size_t) k] * (double) a;
            }
            win[((size_t) r * (size_t) width) * (size_t) vocab + (size_t) vocab_off + (size_t) o] =
                ref_epilogue((float) s, logit_scale, softcap);
        }
    }
}

// A synthetic weight tensor of one type, as linear_test.cpp's: the payload random, the block's fp16
// scale pinned to a representable value so every decoded block is finite.
static void ref_weights(int type, int64_t n_in, int64_t n_out, std::vector<uint8_t>& w) {
    const std::size_t total = weight_bytes(type, n_in, n_out);
    w.assign(total, 0);
    if (type == 0) {
        std::vector<float> f((size_t) n_in * (size_t) n_out);
        for (auto& v : f) v = urand();
        std::memcpy(w.data(), f.data(), total);
        return;
    }
    if (type == 1) {
        std::vector<uint16_t> h((size_t) n_in * (size_t) n_out);
        for (auto& v : h) v = maya::kernels::f16_from_f32(urand());
        std::memcpy(w.data(), h.data(), total);
        return;
    }
    for (auto& v : w) v = (uint8_t) (g_rng() & 0xFF);
    const std::size_t stride = weight_bytes(type, n_in, 1);
    const int64_t be = detail::block_elems(type), bb = detail::block_bytes(type);
    const uint16_t one = 0x3C00;  // fp16 1.0
    for (int64_t o = 0; o < n_out; ++o) {
        uint8_t* row = w.data() + (size_t) o * stride;
        for (int64_t k = 0; k < n_in; k += be) {
            uint8_t* blk = row + (k / be) * (std::size_t) bb;
            blk[0] = (uint8_t) (one & 0xFF);
            blk[1] = (uint8_t) (one >> 8);
            if (type == 12 || type == 13) {  // Q4_K / Q5_K carry a second fp16 (dmin) at offset 2
                blk[2] = 0;
                blk[3] = 0;
            }
        }
    }
}

static double rel_err(const float* got, const float* want, size_t n, size_t* bad_out, double tol = 1e-9) {
    size_t bad = 0;
    double worst = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const bool gf = std::isfinite(got[i]), wf = std::isfinite(want[i]);
        if (gf != wf) {
            ++bad;
            continue;
        }
        if (!gf) continue;
        const double e = std::fabs((double) got[i] - (double) want[i]);
        const double sc = std::fmax(1.0, std::fabs((double) want[i]));
        if (e / sc > tol) ++bad;
        worst = std::fmax(worst, e / sc);
    }
    *bad_out = bad;
    return worst;
}

// ---- 1. the guards: what the entries refuse, and the no-op
static void test_guards() {
    const int64_t n_in = 256, vocab = 8;
    std::vector<uint8_t> w;
    ref_weights(0, n_in, vocab, w);
    std::vector<float> x((size_t) n_in), win((size_t) vocab, 0.0f);
    std::vector<uint8_t> xq(q8_1_bytes(n_in, 1));

    bool threw = false;
    try {
        head(3, w.data(), x.data(), win.data(), n_in, vocab, 1, 1, 0, vocab, 1.0f, 0.0f, nullptr);
    } catch (const std::exception&) { threw = true; }
    CHECK(threw, "head accepted an unsupported type");

    threw = false;
    try {
        head(12, w.data(), x.data(), win.data(), 128, vocab, 1, 1, 0, vocab, 1.0f, 0.0f, nullptr);
    } catch (const std::exception&) { threw = true; }
    CHECK(threw, "head accepted n_in below Q4_K's minimum");

    threw = false;
    try {
        head(0, w.data(), x.data(), win.data(), 33, vocab, 1, 1, 0, vocab, 1.0f, 0.0f, nullptr);
    } catch (const std::exception&) { threw = true; }
    CHECK(threw, "head accepted an n_in that is not a multiple of 32");

    const int64_t bad_off[][2] = {{6, 3}, {0, 9}, {-1, 4}, {0, 0}};
    for (auto& b : bad_off) {
        threw = false;
        try {
            head(0, w.data(), x.data(), win.data(), n_in, vocab, 1, 1, b[0], b[1], 1.0f, 0.0f, nullptr);
        } catch (const std::exception&) { threw = true; }
        CHECK(threw, "head accepted shard [%lld, %lld) of a vocab of %lld", (long long) b[0],
              (long long) b[1], (long long) vocab);
    }

    threw = false;
    try {
        head(0, w.data(), x.data(), win.data(), n_in, vocab, 1, 0, 0, vocab, 1.0f, 0.0f, nullptr);
    } catch (const std::exception&) { threw = true; }
    CHECK(threw, "head accepted a window width below 1");

    // rows <= 0 is a no-op, not an error, and writes nothing
    const std::vector<float> sentinel(win);
    head(0, w.data(), x.data(), win.data(), n_in, vocab, 0, 1, 0, vocab, 1.0f, 20.0f, nullptr);
    head(0, w.data(), x.data(), win.data(), n_in, vocab, -3, 1, 0, vocab, 1.0f, 20.0f, nullptr);
    CHECK(std::memcmp(win.data(), sentinel.data(), win.size() * 4) == 0, "rows <= 0 wrote the window");

    // head_q guards the same way
    threw = false;
    try {
        head_q(3, w.data(), xq.data(), win.data(), n_in, vocab, 1, 1, 0, vocab, 1.0f, 0.0f, nullptr);
    } catch (const std::exception&) { threw = true; }
    CHECK(threw, "head_q accepted an unsupported type");
}

// ---- 2. every accepted type through a synthetic head, both activation forms
static void test_types() {
    const int64_t n_in = 512, vocab = 7, rows = 3;
    const float scale = 0.1961161345243454f, cap = 20.0f;
    for (int ti = 0; ti < kNTypes; ++ti) {
        const int t = kTypes[ti];
        std::vector<uint8_t> w;
        ref_weights(t, n_in, vocab, w);
        std::vector<float> x((size_t) rows * (size_t) n_in);
        for (auto& v : x) v = urand() * 2.0f;
        std::vector<uint8_t> xq(q8_1_bytes(n_in, rows));
        quantize_q8_1(x.data(), xq.data(), n_in, rows, nullptr);

        std::vector<float> got((size_t) rows * (size_t) vocab), want((size_t) rows * (size_t) vocab);
        head_q(t, w.data(), xq.data(), got.data(), n_in, vocab, rows, 1, 0, vocab, scale, cap, nullptr);
        ref_head(t, w.data(), nullptr, xq.data(), want.data(), n_in, vocab, rows, 1, 0, vocab, scale, cap,
                 true);
        size_t bad = 0;
        double e = rel_err(got.data(), want.data(), got.size(), &bad);
        CHECK(bad == 0, "%s head_q: %zu of %zu differ (worst rel %.3g)", type_name(t), bad, got.size(), e);

        head(t, w.data(), x.data(), got.data(), n_in, vocab, rows, 1, 0, vocab, scale, cap, nullptr);
        ref_head(t, w.data(), x.data(), nullptr, want.data(), n_in, vocab, rows, 1, 0, vocab, scale, cap,
                 false);
        bad = 0;
        e = rel_err(got.data(), want.data(), got.size(), &bad);
        CHECK(bad == 0, "%s head: %zu of %zu differ (worst rel %.3g)", type_name(t), bad, got.size(), e);
    }
}

// ---- 3. the epilogue: fused against its composition, and the off cases
static void test_epilogue() {
    const int64_t n_in = 256, vocab = 11, rows = 2;
    const float scale = 0.1961161345243454f;
    std::vector<uint8_t> w;
    ref_weights(0, n_in, vocab, w);
    std::vector<float> x((size_t) rows * (size_t) n_in);
    for (auto& v : x) v = urand() * 8.0f;

    // scale only, cap off: the raw dot scaled (ref.py's logits_scaled)
    std::vector<float> raw((size_t) rows * (size_t) vocab), scaled((size_t) rows * (size_t) vocab);
    head(0, w.data(), x.data(), raw.data(), n_in, vocab, rows, 1, 0, vocab, 1.0f, 0.0f, nullptr);
    head(0, w.data(), x.data(), scaled.data(), n_in, vocab, rows, 1, 0, vocab, scale, 0.0f, nullptr);
    for (size_t i = 0; i < raw.size(); ++i)
        CHECK(scaled[i] == raw[i] * scale, "scaled[%zu]: %.9g vs %.9g", i, scaled[i], raw[i] * scale);

    // the full head against the composition: gemv's raw dot, then the epilogue element by element
    for (float cap : {20.0f, 1.0f, 30.0f}) {
        std::vector<float> capped((size_t) rows * (size_t) vocab), want((size_t) rows * (size_t) vocab);
        head(0, w.data(), x.data(), capped.data(), n_in, vocab, rows, 1, 0, vocab, scale, cap, nullptr);
        for (size_t i = 0; i < raw.size(); ++i) want[i] = ref_epilogue(raw[i], scale, cap);
        CHECK(std::memcmp(capped.data(), want.data(), capped.size() * 4) == 0, "head != composition at cap %g",
              cap);
    }

    // the cap saturates: a huge scaled logit lands at +/- cap, and the softcap's bound holds for
    // every input (the sampler downstream never sees a logit past the cap)
    const float big = 1e30f;
    std::vector<float> edge(4);
    edge[0] = ref_epilogue(big, scale, 20.0f);
    edge[1] = ref_epilogue(-big, scale, 20.0f);
    edge[2] = ref_epilogue(0.0f, scale, 20.0f);
    edge[3] = ref_epilogue(1.0f, scale, 20.0f);
    CHECK(edge[0] == 20.0f && edge[1] == -20.0f && edge[2] == 0.0f, "softcap edges: %.9g %.9g %.9g",
          edge[0], edge[1], edge[2]);
    CHECK(std::fabs(edge[3]) < 20.0f, "a finite logit past the cap: %.9g", edge[3]);

    // the cap saturates through the library's own entry, not only the synthetic edges above: a
    // weight row (a vocab entry) with one huge element, against an activation row with a huge
    // element at the same position, lands that output at exactly +/- cap (the dot stays finite in
    // f32: 1e19 * 1e19 = 1e38), a moderate output stays strictly inside, and nothing the head
    // writes passes the cap
    {
        const int64_t n_in = 256, vocab = 4, rows = 3;
        std::vector<uint8_t> w;
        ref_weights(0, n_in, vocab, w);
        float* wf = (float*) w.data();
        // weight rows 0 and 1 sparse: row 0's huge element at 0, row 1's mirror at 1; rows 2, 3
        // stay the random moderate weights ref_weights made
        for (int64_t k = 0; k < n_in; ++k) {
            wf[(size_t) k] = 0.0f;
            wf[(size_t) n_in + k] = 0.0f;
        }
        wf[0] = 1e19f;
        wf[(size_t) n_in + 1] = -1e19f;
        std::vector<float> x((size_t) rows * n_in, 0.0f);
        for (int64_t k = 0; k < n_in; ++k) x[(size_t) 2 * n_in + k] = urand();   // row 2 moderate
        x[0] = 1e19f;                  // row 0: the huge activation at position 0 ...
        x[(size_t) n_in + 1] = 1e19f;  // row 1: ... row 1's at position 1
        std::vector<float> got((size_t) rows * vocab);
        head(0, w.data(), x.data(), got.data(), n_in, vocab, rows, 1, 0, vocab, scale, 20.0f, nullptr);
        CHECK(got[0] == 20.0f, "head() does not saturate at +cap: %.9g", got[0]);
        CHECK(got[(size_t) vocab + 1] == -20.0f, "head() does not saturate at -cap: %.9g",
              got[(size_t) vocab + 1]);
        CHECK(std::fabs(got[(size_t) 2 * vocab + 2]) < 20.0f, "the moderate output saturates too: %.9g",
              got[(size_t) 2 * vocab + 2]);
        bool within = true;
        for (size_t i = 0; i < got.size(); ++i)
            if (!(std::fabs(got[i]) <= 20.0f)) within = false;
        CHECK(within, "the head wrote a logit past the cap");
    }

    // head_inv_cap: the f32 reciprocal the epilogue runs with, 0 when the cap is off
    CHECK(head_inv_cap(0.0f) == 0.0f && head_inv_cap(-1.0f) == 0.0f, "head_inv_cap off");
    CHECK(head_inv_cap(20.0f) == 1.0f / 20.0f, "head_inv_cap(20) = %.9g", head_inv_cap(20.0f));
}

// ---- 4. the vocab TP split: the members' shards concatenate to the unsplit head bitwise
static void test_split() {
    const int64_t n_in = 256, vocab = 64, rows = 3;
    const float scale = 0.1961161345243454f, cap = 20.0f;
    for (int ti = 0; ti < kNTypes; ++ti) {
        const int t = kTypes[ti];
        std::vector<uint8_t> w;
        ref_weights(t, n_in, vocab, w);
        std::vector<float> x((size_t) rows * (size_t) n_in);
        for (auto& v : x) v = urand();

        const std::size_t wr = weight_bytes(t, n_in, 1);
        // the unsplit head, and the window a verify step would use: width 3, cells 1..2 a sentinel
        std::vector<float> full((size_t) rows * 3 * (size_t) vocab, -7.0f),
            split((size_t) rows * 3 * (size_t) vocab, -7.0f);
        head(t, w.data(), x.data(), full.data(), n_in, vocab, rows, 3, 0, vocab, scale, cap, nullptr);

        // 2-way, 4-way and one uneven split, each member writing its shard into the same window
        const int64_t cuts[3][5] = {{0, 32, 64, 0, 0}, {0, 16, 32, 48, 64}, {0, 10, 42, 64, 0}};
        const int ncut[3] = {3, 5, 3};
        for (int ci = 0; ci < 3; ++ci) {
            const int nsh = ncut[ci] - 1;
            for (int s = 0; s < nsh; ++s) {
                const int64_t off = cuts[ci][s], len = cuts[ci][s + 1] - cuts[ci][s];
                head(t, w.data() + (size_t) off * wr, x.data(), split.data(), n_in, vocab, rows, 3, off,
                     len, scale, cap, nullptr);
            }
            CHECK(std::memcmp(full.data(), split.data(), full.size() * 4) == 0,
                  "%s: a %d-way split does not concatenate bitwise", type_name(t), nsh);
        }
        // cell 0 of every row was written, cells 1..2 untouched (the head writes cell 0 only)
        bool cells_ok = true;
        for (int64_t r = 0; r < rows; ++r) {
            const float* row = split.data() + (size_t) r * 3 * (size_t) vocab;
            for (int64_t c = 1; c < 3; ++c)
                for (int64_t o = 0; o < vocab; ++o)
                    if (row[(size_t) c * (size_t) vocab + (size_t) o] != -7.0f) cells_ok = false;
        }
        CHECK(cells_ok, "the head wrote a window cell other than cell 0");
    }
}

// ---- 5. the padded vocab: a window whose vocab span is padded past the logits the head writes,
// and a rows dimension past the vocab - the addressing writes rows * vocab_len values at
// (r * width) * vocab + vocab_off + o, the padding and the shard's outside untouched
static void test_padded_vocab() {
    const int64_t n_in = 256, vocab = 5, stride = 8, rows = 10;   // rows > vocab; the span padded
    const float scale = 0.1961161345243454f, cap = 20.0f;
    std::vector<uint8_t> w;
    ref_weights(0, n_in, vocab, w);
    std::vector<float> x((size_t) rows * n_in);
    for (auto& v : x) v = urand();

    // the tight run: stride == vocab, the reference for the values
    std::vector<float> tight((size_t) rows * (size_t) vocab);
    head(0, w.data(), x.data(), tight.data(), n_in, vocab, rows, 1, 0, vocab, scale, cap, nullptr);

    // the padded window: the head's 5 logits at [0, 5) of each row's 8-float span
    std::vector<float> win((size_t) rows * (size_t) stride, -7.0f);
    head(0, w.data(), x.data(), win.data(), n_in, stride, rows, 1, 0, vocab, scale, cap, nullptr);
    bool pad_ok = true, same = true;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t o = 0; o < vocab; ++o)
            if (win[(size_t) r * (size_t) stride + (size_t) o] !=
                tight[(size_t) r * (size_t) vocab + (size_t) o])
                same = false;
        for (int64_t o = vocab; o < stride; ++o)
            if (win[(size_t) r * (size_t) stride + (size_t) o] != -7.0f) pad_ok = false;
    }
    CHECK(same, "the padded window's logits differ from the tight run's");
    CHECK(pad_ok, "the head wrote the padded span past vocab_len");

    // a shard of the padded vocab: weight rows [2, 5) into the span's [2, 5), the rest untouched
    const std::size_t wr = weight_bytes(0, n_in, 1);
    std::vector<float> shard((size_t) rows * (size_t) stride, -7.0f);
    head(0, w.data() + (size_t) 2 * wr, x.data(), shard.data(), n_in, stride, rows, 1, 2, 3, scale, cap,
         nullptr);
    bool shard_ok = true;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t o = 0; o < 3; ++o)
            if (shard[(size_t) r * (size_t) stride + (size_t) (2 + o)] !=
                tight[(size_t) r * (size_t) vocab + (size_t) (2 + o)])
                shard_ok = false;
        for (int64_t o = 0; o < 2; ++o)
            if (shard[(size_t) r * (size_t) stride + (size_t) o] != -7.0f) shard_ok = false;
        for (int64_t o = 5; o < stride; ++o)
            if (shard[(size_t) r * (size_t) stride + (size_t) o] != -7.0f) shard_ok = false;
    }
    CHECK(shard_ok, "the padded shard's addressing differs");
}

// ---- 6. the rows dimension: a multi-row call must agree with one row at a time, row for row
static void test_rows() {
    const int64_t n_in = 256, vocab = 9, maxr = 16;
    const float scale = 0.5f, cap = 7.0f;
    std::vector<uint8_t> w;
    ref_weights(0, n_in, vocab, w);
    std::vector<float> x((size_t) maxr * (size_t) n_in);
    for (auto& v : x) v = urand();
    std::vector<uint8_t> xq(q8_1_bytes(n_in, maxr));
    quantize_q8_1(x.data(), xq.data(), n_in, maxr, nullptr);

    std::vector<float> one((size_t) vocab), many((size_t) maxr * (size_t) vocab);
    head(0, w.data(), x.data(), many.data(), n_in, vocab, maxr, 1, 0, vocab, scale, cap, nullptr);
    for (int64_t r = 0; r < maxr; ++r) {
        head(0, w.data(), x.data() + (size_t) r * (size_t) n_in, one.data(), n_in, vocab, 1, 1, 0, vocab,
             scale, cap, nullptr);
        for (int64_t o = 0; o < vocab; ++o)
            CHECK(one[(size_t) o] == many[(size_t) r * (size_t) vocab + (size_t) o], "head row %d col %d",
                  (int) r, (int) o);
    }

    // the same through the quantised path
    std::vector<uint8_t> oneq(q8_1_bytes(n_in, 1));
    head_q(0, w.data(), xq.data(), many.data(), n_in, vocab, maxr, 1, 0, vocab, scale, cap, nullptr);
    for (int64_t r = 0; r < maxr; ++r) {
        quantize_q8_1(x.data() + (size_t) r * (size_t) n_in, oneq.data(), n_in, 1, nullptr);
        const uint8_t* col = xq.data() + (size_t) r * q8_1_row_bytes(n_in);
        CHECK(std::memcmp(oneq.data(), col, oneq.size()) == 0, "head_q row %d: quantised differently",
              (int) r);
        head_q(0, w.data(), oneq.data(), one.data(), n_in, vocab, 1, 1, 0, vocab, scale, cap, nullptr);
        for (int64_t o = 0; o < vocab; ++o)
            CHECK(one[(size_t) o] == many[(size_t) r * (size_t) vocab + (size_t) o], "head_q row %d col %d",
                  (int) r, (int) o);
    }
}

// ---- 7. head_q against the composition it composes with, bitwise, and against the f32 path
static void test_q81() {
    const int64_t n_in = 512, vocab = 7, rows = 2;
    const float scale = 0.1961161345243454f, cap = 20.0f;
    for (int ti = 0; ti < kNTypes; ++ti) {
        const int t = kTypes[ti];
        std::vector<uint8_t> w;
        ref_weights(t, n_in, vocab, w);
        std::vector<float> x((size_t) rows * (size_t) n_in);
        for (auto& v : x) v = urand() * 2.0f;
        std::vector<uint8_t> xq(q8_1_bytes(n_in, rows));
        quantize_q8_1(x.data(), xq.data(), n_in, rows, nullptr);

        // the composition: the linear layers' gemv_q over the same quantised activation, then the
        // epilogue - the fused head_q has to land on the very same bits
        std::vector<float> raw((size_t) rows * (size_t) vocab), got((size_t) rows * (size_t) vocab);
        gemv_q(t, w.data(), xq.data(), raw.data(), n_in, vocab, rows, nullptr);
        for (auto& v : raw) v = ref_epilogue(v, scale, cap);
        head_q(t, w.data(), xq.data(), got.data(), n_in, vocab, rows, 1, 0, vocab, scale, cap, nullptr);
        CHECK(std::memcmp(raw.data(), got.data(), raw.size() * 4) == 0, "%s head_q != gemv_q + epilogue",
              type_name(t));

        // and the quantised path lands near the f32 path at the format's own error.  The per-element
        // metric would be the wrong one here - the softcap saturates most logits to +/- cap, and a
        // q8_1 input error near a zero crossing is a large relative error on a small output - so this
        // is the goldens' own seam rule (max|diff| / max|want|), loose: it proves the two paths are
        // in the same ballpark, the fixture test holds the quantised path to the golden at 0.1.
        std::vector<float> f32((size_t) rows * (size_t) vocab);
        head(t, w.data(), x.data(), f32.data(), n_in, vocab, rows, 1, 0, vocab, scale, cap, nullptr);
        double max_abs = 0.0, max_want = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            max_abs = std::fmax(max_abs, std::fabs((double) got[i] - (double) f32[i]));
            max_want = std::fmax(max_want, std::fabs((double) f32[i]));
        }
        CHECK(max_abs <= 0.5 * std::fmax(max_want, 1.0),
              "%s head_q vs head: max abs %.3g vs max want %.3g", type_name(t), max_abs, max_want);
    }
}

// ---- 8. the sampler sees identical logits: the runtime's own sampler over a real LogitsWindow,
// unsplit against split-concatenated, greedy and sampled
static void test_sampler() {
    const int64_t n_in = 256, vocab = 256, rows = 5;
    const float scale = 0.1961161345243454f, cap = 20.0f;
    for (int ti = 0; ti < kNTypes; ++ti) {
        const int t = kTypes[ti];
        std::vector<uint8_t> w;
        ref_weights(t, n_in, vocab, w);
        std::vector<float> x((size_t) rows * (size_t) n_in);
        for (auto& v : x) v = urand();

        std::vector<float> full((size_t) rows * (size_t) vocab), split((size_t) rows * (size_t) vocab);
        head(t, w.data(), x.data(), full.data(), n_in, vocab, rows, 1, 0, vocab, scale, cap, nullptr);
        const std::size_t wr = weight_bytes(t, n_in, 1);
        head(t, w.data(), x.data(), split.data(), n_in, vocab, rows, 1, 0, vocab / 2, scale, cap, nullptr);
        head(t, w.data() + (size_t) (vocab / 2) * wr, x.data(), split.data(), n_in, vocab, rows, 1,
             vocab / 2, vocab / 2, scale, cap, nullptr);
        CHECK(std::memcmp(full.data(), split.data(), full.size() * 4) == 0, "%s: sampler split differs",
              type_name(t));

        // the runtime's sampler over a real LogitsWindow on each buffer
        saguaro::sample::LogitsWindow win_full{full.data(), (int) rows, 1, (int) vocab,
                                               saguaro::sample::Where::kHost};
        saguaro::sample::LogitsWindow win_split{split.data(), (int) rows, 1, (int) vocab,
                                                saguaro::sample::Where::kHost};
        saguaro::sample::Sampler sampler;
        std::vector<int32_t> pick_full((size_t) rows), pick_split((size_t) rows);

        saguaro::sample::Params greedy;
        greedy.greedy = true;
        sampler.sample(win_full, {&greedy, 1}, nullptr, 0, pick_full);
        sampler.sample(win_split, {&greedy, 1}, nullptr, 0, pick_split);
        CHECK(pick_full == pick_split, "%s: greedy picks differ", type_name(t));
        // and the greedy pick is the row's argmax - the window plumbing reads the cells the head wrote
        for (int64_t r = 0; r < rows; ++r) {
            const float* row = full.data() + (size_t) r * (size_t) vocab;
            float best = row[0];
            for (int64_t o = 1; o < vocab; ++o) best = std::fmax(best, row[(size_t) o]);
            CHECK(row[(size_t) pick_full[(size_t) r]] == best, "%s row %d: the greedy pick is not the max",
                  type_name(t), (int) r);
        }

        saguaro::sample::Params sampled;
        sampled.temperature = 1.0f;
        sampled.top_k = 64;
        sampled.seed = 42;
        sampled.counter = 0;
        sampler.sample(win_full, {&sampled, 1}, nullptr, 0, pick_full);
        sampler.sample(win_split, {&sampled, 1}, nullptr, 0, pick_split);
        CHECK(pick_full == pick_split, "%s: sampled picks differ", type_name(t));
    }
}

int main() {
    test_guards();
    test_types();
    test_epilogue();
    test_split();
    test_padded_vocab();
    test_rows();
    test_q81();
    test_sampler();
    std::printf("glimmer_head_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
