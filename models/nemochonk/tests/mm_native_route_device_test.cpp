// models/nemochonk/tests/mm_native_route_device_test.cpp - the native MMVQ route on a card
// (PLAN-nc-ud-fast-routes.md's on-card parity binary): the accepted K-quants' dense rows through the
// model's own entries (ops::matmul / ops::matmul_multi with NEMOCHONK_MMVQ=1, set on main's first line
// before the read-once static - mm_gemv_parity_device_test's NEMOCHONK_MMVQ_IL pattern) onto
// native_mmvq / native_mmvq_il, against the CPU core's dense_mm on the same weights and the same
// activations.  BUILT, NOT RUN in the plan's worktree (no GPU use there): the manager's card run is
// the first run and holds the bars stated below.  Label nemochonk-device; a CPU-only build never
// registers it.
//
// The route being pinned is QFN's call shape (the plan's "QFN is the reference: quote what you port"):
// quantise the input once (engines/qfn/src/core/verify.cpp:1784-1804's quant_in, column groups of
// kVerifyMaxT = 8), then native_mmvq per row group, or native_q8_1_interleave + native_mmvq_il where
// the rows-a-warp table has a cell (verify.cpp:1812-1826's mm lambda); the one-column shape is
// engines/qfn/src/core/layer.cpp:211-213; the row-group walk is gl-fast-routes' gemv_q's
// (src/kernels/cuda/glimmer_linear.cu).  The decision is kernels/mm_route.hpp's (the family's
// acceptance set over glm_mmvq.hpp's route()); tests/mm_route_test.cpp pins it off-card per type x
// rows - this binary is the card's half: the values the decision's launches produce.  Unlike
// gl-fast-routes' on-card binary (its nit N1: it replicated the entries' call shape), this one calls
// the model's entries themselves - the wiring is part of what it pins.
//
// The bars, stated (glm_fast_routes_device_test's pattern):
//   - route vs the CPU core (dense_mm): NOT bitwise - rel 1e-1.  The routed side rounds the
//     activations to q8_1 (32-value blocks: an fp16 scale and an fp16 warp sum of the ORIGINAL
//     floats, then int8 codes); the CPU core rounds them to Q8_K (256-value blocks - moe.hpp's
//     act_q8_K for the K-quants) and dots exact-int.  Both activations' roundings and the dot's own
//     arithmetic are in the difference - the family's documented q8_1 bar's shape (the same 1e-1
//     gl-fast-routes' drafter arm carries, itself glimmer_linear_fixture_test's 0.1).  The card run
//     holds this bar; a tighter measured one is the manager's to pin after the first run.
//   - native_mmvq_il vs native_mmvq, where this card's table has a cell: BITWISE - the family's rule
//     ("every cell's output is bitwise native_mmvq's - a table is only speed",
//     include/saguaro/kernels/native_mmvq.hpp:107-109; docs/MMVQ_IL_TABLE.md).
//   - the group walk's layout: matmul_multi's per-weight walk bitwise the singles' walks, and a
//     rows-5 call bitwise five rows-1 calls - native_mmvq's default exact layout ("true (default):
//     the ncols == 1 layout, every column bitwise equal to a single-column call",
//     native_mmvq.hpp:31-34; nothing in the tree sets it false - only QFN's own parity test moves it,
//     and it moves it back).
//
// The synthetic weights and activations are deterministic (one LCG), every fp16-shaped field finite
// by construction (the glm_fast_routes_device_test pattern), so every output is finite and the
// comparison is the strict one it looks like.  n_in is 3072 - nano's dim, mm_gemv_parity_device_test's
// - a multiple of the K-quants' 256 block; the outs {512, 3072, 4096, 12288} are the rows-a-warp
// table's four n_out classes' representatives (the head's 262144 stays out - mm_gemv_parity_device_test's
// "an 855 MB matrix is no test's business"; here 553 MB of Q5_K).  Nothing here reads a fixture or a
// real file.
//
// The switch's off arm is not in this binary (the static reads once per process): with NEMOCHONK_MMVQ
// unset the same entries refuse the K-quants at bind as today - the manager's unset run is that arm
// (mm_gemv_parity_device_test's NEMOCHONK_MMVQ_IL=0 pattern).  On a HIP build the IL arm skips itself
// (native_mmvq_il_supported is false - the HIP stubs, native_mmvq.hpp:104-107) and the rest runs on
// native_mmvq's own kernels, the route's HIP answer (route_cc is 0 there).
#include "saguaro/kernels/native_mmvq.hpp"

#include "nemochonk/moe/moe.hpp"
#include "nemochonk/model/nc_dev.hpp"
#include "nemochonk/model/nc_ops.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <vector>

namespace dev = nemochonk::model::dev;
namespace ops = nemochonk::model::ops;
namespace m = nemochonk::moe;
namespace nm = maya::kernels;

namespace {
int checks = 0, fails = 0;

constexpr double kBar = 1e-1;   // route vs the CPU core: both sides' activation roundings are in the difference

// one LCG (uint32 wrap is defined): the same bytes on every run and every card
uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

// one buffer's bits against the reference's; the first differing byte is reported once (as its f32 too)
void check_bits(const char* what, int tag, const void* a, const void* b, size_t n) {
    ++checks;
    const uint8_t* pa = (const uint8_t*) a;
    const uint8_t* pb = (const uint8_t*) b;
    for (size_t i = 0; i < n; ++i)
        if (pa[i] != pb[i]) {
            const size_t w = i & ~(size_t) 3;
            float fa = 0, fb = 0;
            std::memcpy(&fa, pa + w, 4);
            std::memcpy(&fb, pb + w, 4);
            std::printf("FAIL: %s #%d: byte %zu: %02x vs %02x (f32 at %zu: %g vs %g)\n", what, tag, i, pa[i], pb[i], w,
                        fa, fb);
            ++fails;
            return;
        }
}

// rel = max |got - want| / max |want| over want's finite entries; a non-finite on one side and a
// finite on the other is INFINITY (non-finite must match - models/nemochonk/ref/fixture.hpp's Diff's
// rule, the goldens' comparison; mirrored inline here as glm_fast_routes_device_test mirrors its own)
struct Cmp {
    double rel = 0;
};

Cmp compare(const float* got, const float* want, size_t n) {
    Cmp c;
    double max_abs = 0, max_want = 0;
    for (size_t k = 0; k < n; ++k) {
        const bool fg = std::isfinite(got[k]), fw = std::isfinite(want[k]);
        if (!fg || !fw) {
            if (fg != fw) c.rel = INFINITY;
            continue;
        }
        const double e = std::fabs((double) got[k] - (double) want[k]);
        if (e > max_abs) max_abs = e;
        max_want = std::fmax(max_want, std::fabs((double) want[k]));
    }
    c.rel = max_want > 0 ? max_abs / max_want : max_abs;
    return c;
}

// the activation pattern: 17 distinct values over any 32 consecutive (no all-zero activation block),
// small enough that no dot approaches an overflow and every q8_1 block scale / sum is fp16-representable
void act_fill(float* x, size_t n, int phase) {
    for (size_t i = 0; i < n; ++i) x[i] = 0.05f * (float) (((int) (i + phase)) % 17 - 8);
}

// ---- the weight blocks: one GGUF block of a K-quant, random codes under finite scales.  The layouts
// are moe.hpp's decode's (the CPU core reads the same bytes native_mmvq reads - "weights remain
// unmodified row-major GGUF blocks", native_mmvq.hpp:19-21): Q4_K 144 B (f16 d, f16 dmin, the 12
// packed 6-bit scale / min bytes, qs[128]); Q5_K 176 B (+ qh[32], the fifth bit, before qs); Q6_K
// 210 B (ql[128], qh[64], the 16 int8 scales, f16 d last).  Any code byte decodes finite under a
// finite scale (the codes are 4 / 6 bit fields; the scales a bounded int8 / 6-bit field), and the
// scales below are small positive fp16s, so every dequantized value is finite and none is zero.
void block_fill(uint8_t* blk, uint32_t t, uint32_t& st) {
    if (t == m::kTypeQ6_K) {
        for (int i = 0; i < 208; ++i) blk[i] = (uint8_t) lcg(st);
        const uint16_t d = m::f32_to_f16(0.02f + 0.001f * (float) (lcg(st) & 63u));
        blk[208] = (uint8_t) (d & 0xff);
        blk[209] = (uint8_t) (d >> 8);
        return;
    }
    const bool five = t == m::kTypeQ5_K;
    const uint16_t d = m::f32_to_f16(0.02f + 0.001f * (float) (lcg(st) & 63u));
    const uint16_t dmin = m::f32_to_f16(0.004f * (float) (lcg(st) & 31u));
    blk[0] = (uint8_t) (d & 0xff);
    blk[1] = (uint8_t) (d >> 8);
    blk[2] = (uint8_t) (dmin & 0xff);
    blk[3] = (uint8_t) (dmin >> 8);
    for (int i = 4; i < 16; ++i) blk[i] = (uint8_t) lcg(st);   // the packed scale / min pairs: any bytes decode finite
    const int qh_end = five ? 48 : 16;
    for (int i = 16; i < qh_end; ++i) blk[i] = (uint8_t) lcg(st);   // Q5_K's fifth bit
    const int qs_end = five ? 176 : 144;
    for (int i = qh_end; i < qs_end; ++i) blk[i] = (uint8_t) lcg(st);   // the 4-bit codes
}

// one weight tensor's rows, host-built: out rows of row_bytes(type, in), in a multiple of 256
std::vector<uint8_t> weight_blob(uint32_t t, size_t in, size_t out, uint32_t seed) {
    const size_t rb = m::row_bytes(t, in);
    std::vector<uint8_t> w((size_t) out * rb);
    uint32_t st = seed;
    for (size_t o = 0; o < (size_t) out; ++o)
        for (size_t b = 0; b < in / 256; ++b) block_fill(w.data() + (o * (in / 256) + b) * rb, t, st);
    return w;
}

// a strided read of the device y into a contiguous vector (matmul_multi's segments: rows ldy apart)
void destride(std::vector<float>& dst, const float* src, int64_t rows, int64_t width, int64_t pitch) {
    dst.assign((size_t) rows * (size_t) width, 0.f);
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < width; ++c) dst[(size_t) r * (size_t) width + (size_t) c] = src[(size_t) r * (size_t) pitch + (size_t) c];
}

// ---- the route's values against the CPU core: every accepted type x the row counts that exercise the
// walk (1: the single GEMV; 2 / 4: the interleaved kernel's rows where the card's table has a cell;
// 5: the first multi-column group; 8: the family's column ceiling; 13: a group of 8 and a remainder of
// 5; 16: two groups of 8) x the table's four n_out classes
void route_parity() {
    std::printf("route vs the CPU core (dense_mm): Q4_K / Q5_K / Q6_K, in 3072, out 512 / 3072 / 4096 / 12288, rows 1 / 2 / 4 / 5 / 8 / 13 / 16\n");
    const size_t in = 3072;
    const uint32_t types[] = {m::kTypeQ4_K, m::kTypeQ5_K, m::kTypeQ6_K};
    const int64_t rows_set[] = {1, 2, 4, 5, 8, 13, 16};
    const int outs[] = {512, 3072, 4096, 12288};
    double worst = 0;
    for (const uint32_t t : types)
        for (const int out : outs) {
            const std::vector<uint8_t> w = weight_blob(t, in, (size_t) out, 9000u + t * 31u + (uint32_t) out);
            dev::Buf dW(w.size());
            dev::h2d(dW.get(), w.data(), w.size());
            const ops::Mat mat{dW.get(), t, (int64_t) in, (int64_t) out};
            for (const int64_t rows : rows_set) {
                std::vector<float> x((size_t) rows * in);
                act_fill(x.data(), x.size(), (int) rows);
                dev::Buf dX(x.size() * 4);
                dev::h2d(dX.get(), x.data(), x.size() * 4);
                dev::Buf dY((size_t) rows * (size_t) out * 4);
                dev::zero(dY.get(), dY.size());
                ops::matmul(mat, dX.as<float>(), dY.as<float>(), rows);
                dev::sync();
                std::vector<float> got((size_t) rows * (size_t) out);
                dev::d2h(got.data(), dY.get(), got.size() * 4);
                std::vector<float> want((size_t) rows * (size_t) out);
                m::dense_mm(t, w.data(), in, (size_t) out, x.data(), want.data(), (size_t) rows);
                const Cmp c = compare(got.data(), want.data(), got.size());
                worst = std::fmax(worst, c.rel);
                ++checks;
                if (!(c.rel <= kBar)) {
                    std::printf("FAIL: route t%u rows%lld out%d: rel %.3g > %.3g\n", t, (long long) rows, out, c.rel,
                                kBar);
                    ++fails;
                }
            }
        }
    std::printf("  worst rel %.3g (bar %.3g: the q8_1 vs Q8_K activation roundings and the dot's arithmetic)\n", worst,
                kBar);
}

// ---- the group's shape: three Q5_K weights over one input at ldy 1536 (the gdp projection's q / k / v
// columns), rows 1 and 4 - the activation quantised once for the group, each weight's own walk staging
// its rows into the strided y (route_walk's ldy arm)
void route_multi_parity() {
    std::printf("route's group (matmul_multi): Q5_K x3 over one input, out 512 each at ldy 1536, rows 1 / 4\n");
    const size_t in = 3072, out = 512, ldy = 1536;
    const uint32_t t = m::kTypeQ5_K;
    std::vector<dev::Buf> dW(3);
    std::vector<std::vector<uint8_t>> w(3);
    std::vector<ops::Mat> mats(3);
    for (int i = 0; i < 3; ++i) {
        w[i] = weight_blob(t, in, out, 7100u + (uint32_t) i);
        dW[i] = dev::Buf(w[i].size());
        dev::h2d(dW[i].get(), w[i].data(), w[i].size());
        mats[i] = ops::Mat{dW[i].get(), t, (int64_t) in, (int64_t) out};
    }
    double worst = 0;
    for (const int64_t rows : {1, 4}) {
        std::vector<float> x((size_t) rows * in);
        act_fill(x.data(), x.size(), (int) rows);
        dev::Buf dX(x.size() * 4);
        dev::h2d(dX.get(), x.data(), x.size() * 4);
        dev::Buf dY((size_t) rows * ldy * 4);
        dev::zero(dY.get(), dY.size());
        ops::MatOut outs[3];
        for (int i = 0; i < 3; ++i) {
            outs[i].m = &mats[i];
            outs[i].y = dY.as<float>() + (size_t) i * out;
            outs[i].ldy = (int64_t) ldy;
        }
        ops::matmul_multi(outs, 3, dX.as<float>(), rows);
        dev::sync();
        for (int i = 0; i < 3; ++i) {
            std::vector<float> got;
            destride(got, dY.as<float>() + (size_t) i * out, rows, (int64_t) out, (int64_t) ldy);
            std::vector<float> want((size_t) rows * out);
            m::dense_mm(t, w[i].data(), in, out, x.data(), want.data(), (size_t) rows);
            const Cmp c = compare(got.data(), want.data(), got.size());
            worst = std::fmax(worst, c.rel);
            ++checks;
            if (!(c.rel <= kBar)) {
                std::printf("FAIL: multi t%u rows%lld seg%d: rel %.3g > %.3g\n", t, (long long) rows, i, c.rel, kBar);
                ++fails;
            }
        }
    }
    std::printf("  worst rel %.3g (bar %.3g)\n", worst, kBar);
}

// ---- the group walk's layout, bitwise: matmul_multi's per-weight walk against the singles' walks, and
// a rows-5 call against five rows-1 calls (native_mmvq's default exact layout - every column of an
// ncols > 1 call bitwise its single-column twin)
void route_exact_bits() {
    std::printf("the group walk's layout: multi == singles and rows-5 == 5x rows-1, bitwise (native_mmvq's default exact layout)\n");
    const size_t in = 3072, out = 512, ldy = 1536;
    const int64_t rows = 5;
    const uint32_t t = m::kTypeQ5_K;
    std::vector<dev::Buf> dW(3);
    std::vector<ops::Mat> mats(3);
    for (int i = 0; i < 3; ++i) {
        const std::vector<uint8_t> w = weight_blob(t, in, out, 7300u + (uint32_t) i);
        dW[i] = dev::Buf(w.size());
        dev::h2d(dW[i].get(), w.data(), w.size());
        mats[i] = ops::Mat{dW[i].get(), t, (int64_t) in, (int64_t) out};
    }
    std::vector<float> x((size_t) rows * in);
    act_fill(x.data(), x.size(), (int) rows);
    dev::Buf dX(x.size() * 4);
    dev::h2d(dX.get(), x.data(), x.size() * 4);

    // (a) the group: three weights over the one input at ldy 1536
    dev::Buf dYm((size_t) rows * ldy * 4);
    dev::zero(dYm.get(), dYm.size());
    ops::MatOut outs[3];
    for (int i = 0; i < 3; ++i) {
        outs[i].m = &mats[i];
        outs[i].y = dYm.as<float>() + (size_t) i * out;
        outs[i].ldy = (int64_t) ldy;
    }
    ops::matmul_multi(outs, 3, dX.as<float>(), rows);

    // (b) the singles: each weight on its own rows-5 call
    std::vector<dev::Buf> dYs(3);
    for (int i = 0; i < 3; ++i) {
        dYs[i] = dev::Buf((size_t) rows * out * 4);
        dev::zero(dYs[i].get(), dYs[i].size());
        ops::matmul(mats[i], dX.as<float>(), dYs[i].as<float>(), rows);
    }
    dev::sync();

    // (c) the five single-row calls of weight 0 - the exact layout's claim at rows 5
    dev::Buf dY1((size_t) rows * out * 4);
    dev::zero(dY1.get(), dY1.size());
    for (int64_t r = 0; r < rows; ++r)
        ops::matmul(mats[0], dX.as<float>() + (size_t) r * in, dY1.as<float>() + (size_t) r * out, 1);
    dev::sync();

    for (int i = 0; i < 3; ++i) {
        std::vector<float> got;
        destride(got, dYm.as<float>() + (size_t) i * out, rows, (int64_t) out, (int64_t) ldy);
        char tag[64];
        std::snprintf(tag, sizeof(tag), "multi vs single seg%d", i);
        check_bits(tag, 0, got.data(), dYs[i].as<float>(), got.size() * 4);
    }
    std::vector<float> five;
    destride(five, dYs[0].as<float>(), rows, (int64_t) out, (int64_t) out);
    check_bits("rows-5 vs 5x rows-1", 0, dY1.as<float>(), five.data(), five.size() * 4);
}

// ---- the IL kernels against native_mmvq where this card's table has a cell: bitwise, the family's rule
// ("a table is only speed").  On a HIP build (or any card without a cell for the shape) every line
// skips itself - native_mmvq_il_supported is the card's own answer
void route_il_bits() {
    std::printf("native_mmvq_il vs native_mmvq where this card's table has a cell: bitwise (a table is only speed)\n");
    const size_t in = 3072;
    const uint32_t types[] = {m::kTypeQ4_K, m::kTypeQ5_K, m::kTypeQ6_K};
    const int rows_set[] = {2, 3, 4};   // the interleaved kernel's rows (glm_mmvq.hpp's kRouteMaxRows)
    const int outs[] = {512, 3072};     // the table's class-0 and class-1 representatives
    void* const stream = (void*) cudaStreamLegacy;   // native_mmvq's contract: an explicit non-null stream
    for (const uint32_t t : types)
        for (const int rows : rows_set)
            for (const int out : outs) {
                if (!nm::native_mmvq_il_supported((int) t, rows, out)) {
                    std::printf("  skip: t%u rows%d out%d - no cell on this card's table\n", t, rows, out);
                    continue;
                }
                const std::vector<uint8_t> w = weight_blob(t, in, (size_t) out, 7500u + t * 17u + (uint32_t) out);
                dev::Buf dW(w.size());
                dev::h2d(dW.get(), w.data(), w.size());
                std::vector<float> x((size_t) rows * in);
                act_fill(x.data(), x.size(), rows);
                dev::Buf dX(x.size() * 4);
                dev::h2d(dX.get(), x.data(), x.size() * 4);

                const size_t xqr = nm::native_q8_1_bytes((int) in, 1);
                dev::Buf dXq((size_t) rows * xqr);
                nm::native_quantize_q8_1(dX.as<float>(), dXq.get(), (int) in, rows, stream);
                dev::Buf dYp((size_t) rows * out * 4), dYi((size_t) rows * out * 4);
                dev::zero(dYp.get(), dYp.size());
                dev::zero(dYi.get(), dYi.size());
                nm::native_mmvq((int) t, dW.get(), dXq.get(), dYp.as<float>(), (int) in, out, rows, stream);
                const size_t ilb = nm::native_q8_1_il_bytes((int) in, rows);
                dev::Buf dXi(ilb);
                nm::native_q8_1_interleave(dXq.get(), dXi.get(), (int) in, rows, stream);
                nm::native_mmvq_il((int) t, dW.get(), dXq.get(), dXi.get(), dYi.as<float>(), (int) in, out, rows,
                                   stream);
                dev::sync();
                std::vector<float> yp((size_t) rows * out), yi((size_t) rows * out);
                dev::d2h(yp.data(), dYp.get(), yp.size() * 4);
                dev::d2h(yi.data(), dYi.get(), yi.size() * 4);
                char tag[64];
                std::snprintf(tag, sizeof(tag), "IL vs plain t%u rows%d out%d", t, rows, out);
                check_bits(tag, 0, yi.data(), yp.data(), yi.size() * 4);
            }
}

// ---- the bind's acceptance with the route on: the accepted K-quants load (the route is their card
// kernel), the named seam stays refused, and the mm family's types are untouched
void supported_pins() {
    std::printf("mat_supported with the route on: the accepted K-quants load, the seam stays refused, the mm family is untouched\n");
    const struct Pin {
        uint32_t t;
        bool want;
        const char* why;
    } pins[] = {
        {m::kTypeQ4_K, true, "accepted: the route is their card kernel"},
        {m::kTypeQ5_K, true, "accepted: the UD files' dense rows"},
        {m::kTypeQ6_K, true, "accepted: the UD files' dense rows"},
        {m::kTypeIQ4_XS, false, "the named seam (nc-dense-k-types left it): refused even with the route on"},
        {m::kTypeQ3_K, false, "no offered file carries a Q3_K dense row; the seam stays"},
        {m::kTypeQ8_0, true, "the mm family's own path (the measured 22 tok/s MXFP4 file's)"},
        {m::kTypeF32, true, "the mm family"},
        {m::kTypeBF16, true, "the mm family (element types are not the route's - glm_mmvq.hpp's fallback list)"},
    };
    for (const Pin& p : pins) {
        ++checks;
        const bool got = ops::mat_supported(p.t);
        if (got != p.want) {
            std::printf("FAIL: mat_supported(%u) = %d, want %d (%s)\n", p.t, (int) got, (int) p.want, p.why);
            ++fails;
        }
    }
}

}  // namespace

int main() {
    // first, before any entry's read-once static (mm_gemv_parity_device_test's NEMOCHONK_MMVQ_IL pattern)
    setenv("NEMOCHONK_MMVQ", "1", 1);
    std::printf("nemochonk_mm_native_route_device_test: the native MMVQ route's values on this card, against the CPU core\n");
    route_parity();
    route_multi_parity();
    route_exact_bits();
    route_il_bits();
    supported_pins();
    std::printf("nemochonk_mm_native_route_device_test: %d checks, %d wrong\n", checks, fails);
    return fails ? 1 : 0;
}