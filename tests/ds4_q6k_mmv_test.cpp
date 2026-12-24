// tests/ds4_q6k_mmv_test.cpp - the tuned dense Q6_K mat-vec's arithmetic (SAGUARO_DS4_Q6K_MMV, src/ds4/
// ds4_q6k_mmv.hpp) bit for bit against the generic low-bit GEMV it replaces for that type (ds4_iq.cu's
// decode<kQ6_K> + sub_dot through mv_kernel's lane walk and warp butterfly).  Both bodies run on the host, over all
// 32 lanes, in the device's orders: per-sub-block codes, per-value ggml-order decode (q6k_values' products), whole
// rows for many shapes and alignments, the edge blocks (a zero scale, a subnormal one, every code, every scale, NaN
// bits), and the row's value against a double-precision reference within the accumulation's rounding.  No GPU, no
// model; --bench times the two host emulations (informational: the GPU numbers are tests/ds4_q6k_mmv_bench's).
//
// Build the accumulation pins: -ffp-contract=off, so no multiply here fuses into an fma (the device pins the same
// steps: __fmul_rn's multiply, the mv kernel's fmaf).
#include "../src/ds4/ds4_q6k_mmv.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <random>
#include <vector>

namespace qk = maya::ds4::q6k;

namespace {

int g_fail = 0;
int g_shifts_seen[4] = {0, 0, 0, 0};

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("  FAIL: %s\n", what);
        ++g_fail;
    }
}

bool same_bits(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

// ---------------------------------------------------------------- ggml's own row decode (the contract both bodies
// must keep): ggml's dequantize_row_q6_K as ds4_q6k.cuh's q6k_values - (d * scale) * (q - 32) - copied from that
// host function's loop shape, byte extraction from the block layout, sharing no code with the kernel bodies
std::vector<float> ggml_row(const uint8_t* b, int nblk) {
    std::vector<float> y((size_t) nblk * 256);
    for (int n = 0; n < nblk; ++n, b += 210) {
        const float d = maya::kernels::f32_from_f16((uint16_t) (b[208] | b[209] << 8));
        const uint8_t* ql = b;
        const uint8_t* qh = b + 128;
        const int8_t* sc = (const int8_t*) (b + 192);
        for (int o = 0; o < 256; o += 128, ql += 64, qh += 32, sc += 8)
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                y[n * 256 + o + l] = (d * (float) sc[is]) *
                                     (float) ((int) ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) - 32);
                y[n * 256 + o + l + 32] = (d * (float) sc[is + 2]) *
                                          (float) ((int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                y[n * 256 + o + l + 64] = (d * (float) sc[is + 4]) *
                                          (float) ((int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                y[n * 256 + o + l + 96] = (d * (float) sc[is + 6]) *
                                          (float) ((int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
            }
    }
    return y;
}

// xq/xd as the engine's q8_quant rule makes them (ds4_gguf.cu's: amax / 127 a 32-block) from an F32 row - and the
// double reference GEMV, the engine's Q5_K/Q6_K host rule (ds4_model.cu's shared_host: the int8 input against the
// ggml-decoded values, exact accumulation)
struct Row {
    std::vector<uint8_t> block;   // (nblk superblocks)
    std::vector<float> f;         // (the F32 source of the activations)
    std::vector<int8_t> xq;
    std::vector<float> xd;
};

Row make_row(std::mt19937& rng, int nblk, int kind) {
    Row r;
    const int k = nblk * 256;
    r.block.resize((size_t) nblk * 210);
    uint8_t* b = r.block.data();
    for (int n = 0; n < nblk; ++n, b += 210) {
        switch (kind) {
            case 0:   // random bits (every pattern: NaN and subnormal scales included, the bit-exactness case)
                for (int i = 0; i < 210; ++i) b[i] = (uint8_t) rng();
                break;
            case 1:   // a zero block scale (d = 0): every code, zero output
                for (int i = 0; i < 208; ++i) b[i] = (uint8_t) rng();
                b[208] = b[209] = 0;
                break;
            case 2:   // a subnormal d and the largest finite one, scales at their extremes
                for (int i = 0; i < 192; ++i) b[i] = (uint8_t) rng();
                for (int i = 192; i < 208; ++i) b[i] = (uint8_t) ((i & 1) ? 0x80 : 0x7F);   // -128 / +127
                b[208] = (uint8_t) (nblk & 1);
                b[209] = (nblk & 1) ? 0 : 0x7B;   // F16 0x0001 / 0x7BFF (65504)
                break;
            default:  // all-0 and all-63 codes alternating
                for (int i = 0; i < 128; ++i) b[i] = (i & 1) ? 0x00 : 0xFF;
                for (int i = 128; i < 192; ++i) b[i] = (i & 1) ? 0x00 : 0xFF;
                for (int i = 192; i < 208; ++i) b[i] = 0x0F;
                b[208] = 0x00;
                b[209] = 0x3C;   // 1.0f
                break;
        }
    }
    r.f.resize(k);
    for (auto& v : r.f) v = (float) ((int) (rng() % 2001) - 1000) / 500.0f;
    r.xq.resize(k);
    r.xd.resize(k / 32);
    for (size_t bl = 0; bl < r.xd.size(); ++bl) {
        float am = 0.0f;
        for (int j = 0; j < 32; ++j) am = std::max(am, std::fabs(r.f[bl * 32 + j]));
        const float sc = am / 127.0f;
        r.xd[bl] = sc;
        for (int j = 0; j < 32; ++j)
            r.xq[bl * 32 + j] = (int8_t) (am > 0.0f ? (int) std::nearbyint(r.f[bl * 32 + j] / sc) : 0);
    }
    return r;
}

// the matrix image with a chosen misalignment: rows are nsb/8 * 210 apart, so both a base offset and the row index
// move the lane's shift around; +8 of headroom and a tail copy for the windows' envelope reads
struct Image {
    std::vector<uint8_t> mem;
    const uint8_t* base;
};

Image place(const std::vector<uint8_t>& block, int off) {
    Image im;
    im.mem.assign((size_t) 16 + block.size() + 16 + off, 0xA5);
    std::memcpy(im.mem.data() + 8 + off, block.data(), block.size());
    im.base = im.mem.data() + 8 + off;
    return im;
}

// ---------------------------------------------------------------- test 1: sub-block codes, both bodies
void test_codes(std::mt19937& rng) {
    std::printf("sub-block codes (tuned lane walk vs the generic windows):\n");
    int checked = 0;
    for (int kind = 0; kind < 4; ++kind) {
        for (int nblk : {1, 2, 5}) {
            Row r = make_row(rng, nblk, kind);
            for (int off = 0; off < 4; ++off) {
                Image im = place(r.block, off);
                const int nsb = nblk * 8;
                for (int lane = 0; lane < 32; ++lane) {
                    qk::Q6kLane ln = qk::q6k_lane(im.base + (size_t) (lane >> 3) * 210, lane & 7);
                    g_shifts_seen[ln.sh >> 3]++;
                    for (int kb = lane; kb < nsb; kb += 32) {
                        qk::Q6kSub g, t;
                        qk::q6k_sub_generic(im.base, kb, g);
                        qk::q6k_sub_tuned(ln, t);
                        bool ok = g.s0 == t.s0 && g.s1 == t.s1 && same_bits(g.d, t.d);
                        for (int j = 0; j < 8 && ok; ++j) ok = g.q[j] == t.q[j];
                        if (!ok) {
                            std::printf("  FAIL: kind %d, nblk %d, off %d, lane %d, kb %d\n", kind, nblk, off, lane,
                                        kb);
                            ++g_fail;
                        }
                        ++checked;
                        qk::q6k_lane_step(ln);
                    }
                }
            }
        }
    }
    std::printf("  %d sub-blocks bit-identical; shifts seen: 0:%d 8:%d 16:%d 24:%d\n", checked, g_shifts_seen[0],
                g_shifts_seen[1], g_shifts_seen[2], g_shifts_seen[3]);
    check(g_shifts_seen[0] > 0 && g_shifts_seen[2] > 0, "both real shifts (0 and 16) exercised");
    check(g_fail == 0, "codes");
}

// ---------------------------------------------------------------- test 2: per-value decode vs ggml's
void test_values(std::mt19937& rng) {
    std::printf("per-value decode (sub-block codes vs ggml's dequantize_row_q6_K order):\n");
    int checked = 0;
    for (int kind : {1, 2, 3}) {   // (kind 0's random bits hold NaN scales: no comparison there, only bit-exactness)
        Row r = make_row(rng, 3, kind);
        Image im = place(r.block, 2);
        const std::vector<float> want = ggml_row(im.base, 3);
        for (int kb = 0; kb < 24; ++kb) {
            qk::Q6kSub s;
            qk::q6k_sub_tuned(qk::q6k_lane(im.base + (size_t) (kb >> 3) * 210, kb & 7), s);
            for (int t = 0; t < 8; ++t) {
                for (int j = 0; j < 4; ++j) {
                    const int at = 4 * t + j;
                    const int qi = (int) (int8_t) (uint8_t) ((uint32_t) s.q[t] >> (8 * j));
                    const float scale = (at < 16) ? (float) s.s0 : (float) s.s1;
                    const float v = (s.d * scale) * (float) qi;   // ((d * s) * q): ggml's two products, this order
                    const int idx = kb * 32 + at;
                    // exact ggml order means equality of the F32 bits; the tolerance is a hair against a contract
                    // -math build, nothing a scale/code/slot mix-up could hide behind
                    const double d = std::fabs((double) v - (double) want[idx]);
                    const double m = std::fabs((double) want[idx]);
                    if (d > 1e-9 * (m + 1e-30)) {
                        std::printf("  FAIL: kind %d value %d (block %d, kb %d, slot %d): %g vs %g\n", kind, idx,
                                    kb >> 3, kb, at, v, want[idx]);
                        ++g_fail;
                    }
                    ++checked;
                }
            }
        }
    }
    std::printf("  %d values match ggml's decode\n", checked);
    check(g_fail == 0, "values");
}

// ---------------------------------------------------------------- test 3: whole rows, both bodies and the reference
void test_rows(std::mt19937& rng) {
    std::printf("whole rows (lane walk + butterfly, tuned vs generic bit-exact, vs a double reference in tolerance):\n");
    int rows = 0;
    for (int kind = 0; kind < 4; ++kind) {
        for (int nblk : {1, 4, 13}) {   // (nsb 8, 32 (one pass a lane), 104 (four passes))
            Row r = make_row(rng, nblk, kind);
            const int nsb = nblk * 8;
            for (int off : {0, 2}) {
                Image im = place(r.block, off);
                for (float alpha : {1.0f, 0.5f}) {
                    const float bias = alpha > 1.0f ? 1.0f : 0.0f;
                    const float g = qk::q6k_row_generic(im.base, r.xq.data(), r.xd.data(), nsb, alpha, bias);
                    const float t = qk::q6k_row_tuned(im.base, r.xq.data(), r.xd.data(), nsb, alpha, bias);
                    check(same_bits(g, t), "tuned row bit-identical to the generic row");
                    // the reference: the engine's own host rule (ds4_model.cu's shared_host for kq rows), the double
                    // dot of the int8 input against the ggml-decoded values, block scale a 32-block
                    if (kind != 0) {   // (kind 0: NaN scales - bit-exactness only)
                        const std::vector<float> w = ggml_row(im.base, nblk);
                        double acc = 0.0, bound = 0.0;
                        for (int bl = 0; bl < nsb; ++bl) {
                            double sum = 0.0;
                            for (int j = 0; j < 32; ++j) {
                                sum += (double) w[bl * 32 + j] * (double) r.xq[bl * 32 + j];
                                bound += std::fabs((double) w[bl * 32 + j] * (double) r.xq[bl * 32 + j] * r.xd[bl]);
                            }
                            acc += (double) r.xd[bl] * sum;
                        }
                        const double want = (double) alpha * acc + (double) bias;
                        const double got = (double) t;
                        // 104 block adds in F32, a warp tree of 32: ~1e-6 relative per step against the sum of the
                        // |terms| (bound), never against the cancellations
                        const bool ok = std::fabs(got - want) <= 1e-4 * bound + 1e-6 * std::fabs(want) + 1e-6;
                        if (!ok)
                            std::printf("  FAIL: reference: kind %d nblk %d off %d: got %.9g want %.9g (bound %.3g)\n",
                                        kind, nblk, off, got, want, bound);
                        check(ok, "row within the accumulation's rounding of the reference");
                    }
                    ++rows;
                }
            }
        }
    }
    std::printf("  %d rows\n", rows);
    check(g_fail == 0, "rows");
}

// ---------------------------------------------------------------- test 4: the lane-state invariants the kernel leans on
void test_invariants(std::mt19937& rng) {
    std::printf("lane invariants (kb = lane + 32t keeps the quarter, the shift and the scale pair):\n");
    Row r = make_row(rng, 40, 0);
    for (int off : {0, 1, 2, 3}) {
        Image im = place(r.block, off);
        for (int lane = 0; lane < 32; ++lane) {
            qk::Q6kLane ln = qk::q6k_lane(im.base + (size_t) (lane >> 3) * 210, lane & 7);
            for (int kb = lane; kb < 40 * 8; kb += 32) {
                // the generic body's addresses, recomputed here and now, must be the lane's carried ones
                const uint8_t* b = im.base + (size_t) (kb >> 3) * 210;
                const int ib = kb & 7;
                const uint8_t* ql = b + 64 * (ib >> 2) + 32 * (ib & 1);
                const uint8_t* qh = b + 128 + 32 * (ib >> 2);
                check(ln.qt == (ib & 3), "quarter constant along the lane");
                check(ln.sh == 8u * (uint32_t) ((uintptr_t) ql & 3u), "shift constant along the lane");
                check((const void*) ln.la == (const void*) ((uintptr_t) ql & ~(uintptr_t) 3u), "ql window address");
                check((const void*) ln.ha == (const void*) ((uintptr_t) qh & ~(uintptr_t) 3u), "qh window address");
                check(ln.scp == b + 192 + 8 * (ib >> 2) + 2 * (ib & 3), "scale pair address");
                check(ln.dp == b + 208, "block scale address");
                qk::q6k_lane_step(ln);
            }
        }
    }
    check(g_fail == 0, "invariants");
}

void bench(std::mt19937& rng) {
    std::printf("bench (host emulations of both bodies, informational - the card numbers are ds4_q6k_mmv_bench's):\n");
    Row r = make_row(rng, 24, 1);   // (k 6144: the DS4 dense rows' neighbourhood)
    Image im = place(r.block, 0);
    const int nsb = 24 * 8, reps = 3000;
    volatile float sink = 0.0f;
    for (int pass = 0; pass < 2; ++pass) {   // (warm, then time)
        auto t0 = std::clock();
        for (int i = 0; i < reps; ++i) sink += qk::q6k_row_generic(im.base, r.xq.data(), r.xd.data(), nsb, 1.0f, 0.0f);
        const double gms = (double) (std::clock() - t0) / CLOCKS_PER_SEC * 1000.0 / reps;
        t0 = std::clock();
        for (int i = 0; i < reps; ++i) sink += qk::q6k_row_tuned(im.base, r.xq.data(), r.xd.data(), nsb, 1.0f, 0.0f);
        const double tms = (double) (std::clock() - t0) / CLOCKS_PER_SEC * 1000.0 / reps;
        if (pass) std::printf("  generic %.2f us, tuned %.2f us per row (CPU emulation)\n", gms * 1000.0, tms * 1000.0);
    }
    (void) sink;
}

}  // namespace

int main(int argc, char** argv) {
    std::mt19937 rng(20261203u);
    std::printf("ds4_q6k_mmv_test: the tuned dense Q6_K mat-vec vs the generic GEMV, bit for bit\n");
    test_codes(rng);
    test_values(rng);
    test_rows(rng);
    test_invariants(rng);
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) bench(rng);
    std::printf("%s\n", g_fail ? "FAIL" : "OK");
    return g_fail ? 1 : 0;
}
