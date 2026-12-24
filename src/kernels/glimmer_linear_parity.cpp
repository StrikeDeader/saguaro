// src/kernels/glimmer_linear_parity.cpp - the five shared rows' move, pinned bitwise: the shared CPU
// backend (src/kernels/cpu/glimmer_linear.cpp, maya::kernels, what every backend build now links) against
// the frozen family-local version (glimmer_linear_local_ref.hpp - models/glimmer/kernels/ as GL0.4
// delivered it, glimmer::kernels), entry for entry on identical inputs, memcmp on every output.
//
// THE CHECK IS ON THE BYTES.  The move's whole claim is that the shared library computes the same bits
// as the family library it replaced - a value comparison would pass a reordered sum or a changed rounding
// and the goldens' 1e-5 bar would never see it; the memcmp catches that directly (the house pattern:
// quantize_act_parity.cpp's "THE CHECK IS ON THE BYTES, not on the round-tripped values").
//
// What this covers and what it does not: the CPU backend of both sides, every entry (quantize_q8_1,
// gemv, gemv_q, qkv_gate, swiglu, silu_mul, rms_norm, sandwich, embd_norm), all twelve accepted weight
// types, the rows dimension (1 / 2 / 16 / 17 - the 17 crosses the GPU's <=16-row launch boundary, though
// the CPU backend runs every row in one loop), the fused entries' shared buffers, and the null-weight
// sandwich cases the family's golden-parity test passes (pre_w null at l_out - the CPU backend's
// tolerated weightless semantics both sides must keep).  The GPU backend's parity against the same is a
// card check (REPORT-gl0-4-shared.md); no GPU runs here.
#include "saguaro/kernels/glimmer_linear.hpp"

// The shared body's detail:: for the fixture generator below (the family's linear_test.cpp includes its
// body the same way).  The frozen reference carries its own body under glimmer::kernels::detail, and the
// two bodies' macros are named apart (GLM_LINEAR_DEVICE / GL_DEVICE), so both fit this one TU.
#include "saguaro/kernels/glimmer_linear_body.inc"

#include "glimmer_linear_local_ref.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_checks = 0, g_fail = 0;

// One memcmp per output buffer: the shared side's bytes against the frozen side's.
void cmp(const void* shared, const void* local, std::size_t n, const char* what) {
    ++g_checks;
    if (std::memcmp(shared, local, n) != 0) {
        ++g_fail;
        std::fprintf(stderr, "FAIL %s:%d: %s: the shared backend's bytes differ from the frozen "
                             "family-local version's\n",
                     __FILE__, __LINE__, what);
    }
}

std::mt19937 g_rng(20261220);

float urand() { return (float) ((double) (g_rng() % 2000000) / 1000000.0 - 1.0); }

static const int kTypes[] = {0, 1, 2, 6, 8, 11, 12, 13, 14, 20, 23, 42};
static const int kNTypes = (int) (sizeof(kTypes) / sizeof(kTypes[0]));

// A synthetic weight tensor, as the family's linear_test.cpp builds it: the payload random, the block's
// fp16 scale pinned to 1.0 so every decoded block is finite and the bytes below mean something.
void ref_weights(int type, int64_t n_in, int64_t n_out, std::vector<uint8_t>& w) {
    const std::size_t total = maya::kernels::weight_bytes(type, n_in, n_out);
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
    const std::size_t stride = maya::kernels::weight_bytes(type, n_in, 1);
    const int64_t be = maya::kernels::detail::block_elems(type), bb = maya::kernels::detail::block_bytes(type);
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

// ---- 1. quantize_q8_1: every size, the rows dimension, and the edges the scale's clamp and the
// butterfly's clamped sum live at (all-zero blocks, huge values, tiny values)
void test_quantize() {
    const int64_t ns[] = {32, 256, 512};
    const int64_t rows_list[] = {1, 2, 3, 16, 17};
    for (int64_t n : ns) {
        for (int64_t rows : rows_list) {
            std::vector<float> x((size_t) rows * (size_t) n);
            for (auto& v : x) v = urand() * 4.0f;
            std::vector<uint8_t> qs(maya::kernels::q8_1_bytes(n, rows)),
                qf(maya::kernels::q8_1_bytes(n, rows));
            maya::kernels::quantize_q8_1(x.data(), qs.data(), n, rows, nullptr);
            glimmer::kernels::quantize_q8_1(x.data(), qf.data(), n, rows, nullptr);
            cmp(qs.data(), qf.data(), qs.size(), "quantize_q8_1 random");
        }
    }
    // the edges: all-zero blocks (amax == 0), values past the fp16 clamp (the scale and the butterfly sum
    // both clamp to +/-65504), and values down at the subnormal end
    const int64_t n = 256, rows = 2;
    std::vector<float> x((size_t) rows * (size_t) n, 0.0f);
    for (int64_t r = 0; r < rows; ++r) {
        float* p = x.data() + (size_t) r * (size_t) n;
        for (int64_t i = 0; i < n; ++i) {
            const double m = (double) (i % 3);
            p[i] = m == 0.0 ? 0.0f : (m == 1.0 ? 1e30f * ((i & 1) ? 1.0f : -1.0f) : 1e-30f * ((i & 2) ? 1.0f : -1.0f));
        }
    }
    std::vector<uint8_t> qs(maya::kernels::q8_1_bytes(n, rows)), qf(maya::kernels::q8_1_bytes(n, rows));
    maya::kernels::quantize_q8_1(x.data(), qs.data(), n, rows, nullptr);
    glimmer::kernels::quantize_q8_1(x.data(), qf.data(), n, rows, nullptr);
    cmp(qs.data(), qf.data(), qs.size(), "quantize_q8_1 edges");
    // a row quantised alone must equal its slice of the batch (the block never spans rows)
    std::vector<uint8_t> one(maya::kernels::q8_1_row_bytes(n)), one_f(maya::kernels::q8_1_row_bytes(n));
    maya::kernels::quantize_q8_1(x.data(), one.data(), n, 1, nullptr);
    glimmer::kernels::quantize_q8_1(x.data(), one_f.data(), n, 1, nullptr);
    cmp(one.data(), one_f.data(), one.size(), "quantize_q8_1 single row");
    cmp(one.data(), qs.data(), one.size(), "quantize_q8_1 row 0 of the batch");
}

// ---- 2. gemv / gemv_q: every accepted type, the rows dimension across the GPU's launch boundary
void test_gemv() {
    const int64_t n_in = 512, n_out = 5;
    const int64_t rows_list[] = {1, 2, 16, 17};
    for (int ti = 0; ti < kNTypes; ++ti) {
        const int t = kTypes[ti];
        std::vector<uint8_t> w;
        ref_weights(t, n_in, n_out, w);
        for (int64_t rows : rows_list) {
            std::vector<float> x((size_t) rows * (size_t) n_in);
            for (auto& v : x) v = urand();
            std::vector<uint8_t> xq(maya::kernels::q8_1_bytes(n_in, rows));
            maya::kernels::quantize_q8_1(x.data(), xq.data(), n_in, rows, nullptr);

            std::vector<float> ys((size_t) rows * (size_t) n_out), yf((size_t) rows * (size_t) n_out);
            maya::kernels::gemv(t, w.data(), x.data(), ys.data(), n_in, n_out, rows, nullptr);
            glimmer::kernels::gemv(t, w.data(), x.data(), yf.data(), n_in, n_out, rows, nullptr);
            cmp(ys.data(), yf.data(), ys.size() * 4, "gemv");

            std::vector<float> qs((size_t) rows * (size_t) n_out), qf((size_t) rows * (size_t) n_out);
            maya::kernels::gemv_q(t, w.data(), xq.data(), qs.data(), n_in, n_out, rows, nullptr);
            glimmer::kernels::gemv_q(t, w.data(), xq.data(), qf.data(), n_in, n_out, rows, nullptr);
            cmp(qs.data(), qf.data(), qs.size() * 4, "gemv_q");
        }
    }
}

// ---- 3. qkv_gate: the one quantisation + the four projections, all five buffers
void test_qkv_gate() {
    const int64_t n_in = 256, nq = 8, ng = 6, nk = 4, nv = 4, rows = 2;
    std::vector<uint8_t> wq, wg, wk, wv;
    ref_weights(0, n_in, nq, wq);
    ref_weights(0, n_in, ng, wg);
    ref_weights(0, n_in, nk, wk);
    ref_weights(0, n_in, nv, wv);
    std::vector<float> x((size_t) rows * (size_t) n_in);
    for (auto& v : x) v = urand();

    std::vector<uint8_t> xq_s(maya::kernels::q8_1_bytes(n_in, rows)),
        xq_f(maya::kernels::q8_1_bytes(n_in, rows));
    std::vector<float> yq_s((size_t) rows * nq), yg_s((size_t) rows * ng), yk_s((size_t) rows * nk),
        yv_s((size_t) rows * nv), yq_f((size_t) rows * nq), yg_f((size_t) rows * ng), yk_f((size_t) rows * nk),
        yv_f((size_t) rows * nv);
    maya::kernels::qkv_gate(0, wq.data(), wg.data(), wk.data(), wv.data(), x.data(), xq_s.data(),
                            yq_s.data(), yg_s.data(), yk_s.data(), yv_s.data(), n_in, nq, ng, nk, nv, rows,
                            nullptr);
    glimmer::kernels::qkv_gate(0, wq.data(), wg.data(), wk.data(), wv.data(), x.data(), xq_f.data(),
                               yq_f.data(), yg_f.data(), yk_f.data(), yv_f.data(), n_in, nq, ng, nk, nv,
                               rows, nullptr);
    cmp(xq_s.data(), xq_f.data(), xq_s.size(), "qkv_gate xq");
    cmp(yq_s.data(), yq_f.data(), yq_s.size() * 4, "qkv_gate q");
    cmp(yg_s.data(), yg_f.data(), yg_s.size() * 4, "qkv_gate gate");
    cmp(yk_s.data(), yk_f.data(), yk_s.size() * 4, "qkv_gate k");
    cmp(yv_s.data(), yv_f.data(), yv_s.size() * 4, "qkv_gate v");
}

// ---- 4. swiglu / silu_mul: with and without the quantised act
void test_swiglu() {
    const int64_t n = 64, rows = 2;
    std::vector<float> gate((size_t) rows * (size_t) n), up((size_t) rows * n);
    for (auto& v : gate) v = urand() * 3.0f;
    for (auto& v : up) v = urand() * 3.0f;

    std::vector<float> as((size_t) rows * n), af((size_t) rows * n);
    std::vector<uint8_t> aqs(maya::kernels::q8_1_bytes(n, rows)), aqf(maya::kernels::q8_1_bytes(n, rows));
    maya::kernels::swiglu(gate.data(), up.data(), as.data(), aqs.data(), n, rows, nullptr);
    glimmer::kernels::swiglu(gate.data(), up.data(), af.data(), aqf.data(), n, rows, nullptr);
    cmp(as.data(), af.data(), as.size() * 4, "swiglu act");
    cmp(aqs.data(), aqf.data(), aqs.size(), "swiglu actq");

    std::vector<float> us((size_t) rows * n), uf((size_t) rows * n);
    maya::kernels::silu_mul(gate.data(), up.data(), us.data(), rows * n, nullptr);
    glimmer::kernels::silu_mul(gate.data(), up.data(), uf.data(), rows * n, nullptr);
    cmp(us.data(), uf.data(), us.size() * 4, "silu_mul");

    // the no-quantise form (actq null)
    std::vector<float> as2((size_t) rows * n), af2((size_t) rows * n);
    maya::kernels::swiglu(gate.data(), up.data(), as2.data(), nullptr, n, rows, nullptr);
    glimmer::kernels::swiglu(gate.data(), up.data(), af2.data(), nullptr, n, rows, nullptr);
    cmp(as2.data(), af2.data(), as2.size() * 4, "swiglu actq null");
}

// ---- 5. sandwich: weighted, the null-weight cases the family's golden-parity test passes (pre_w null
// at l_out, and both null), and the no-quantise form
void test_sandwich() {
    const int64_t m = 128, rows = 2;
    std::vector<float> y((size_t) rows * (size_t) m), xin((size_t) rows * m);
    std::vector<float> post_w((size_t) m), pre_w((size_t) m);
    for (auto& v : y) v = urand();
    for (auto& v : xin) v = urand();
    for (auto& v : post_w) v = 1.0f + urand() * 0.1f;
    for (auto& v : pre_w) v = 1.0f + urand() * 0.1f;

    struct Case {
        const char* name;
        const float* pw;
        const float* praw;
        bool quant;
    } cases[] = {
        {"weighted", post_w.data(), pre_w.data(), true},
        {"post_w null", nullptr, pre_w.data(), true},
        {"pre_w null (the l_out case)", post_w.data(), nullptr, true},
        {"both null", nullptr, nullptr, true},
        {"no quantise", post_w.data(), pre_w.data(), false},
    };
    for (const Case& c : cases) {
        std::vector<float> res_s((size_t) rows * (size_t) m), pre_s((size_t) rows * m),
            res_f((size_t) rows * (size_t) m), pre_f((size_t) rows * m);
        std::vector<uint8_t> pq_s(c.quant ? maya::kernels::q8_1_bytes(m, rows) : 0),
            pq_f(c.quant ? maya::kernels::q8_1_bytes(m, rows) : 0);
        maya::kernels::sandwich(y.data(), xin.data(), c.pw, c.praw, 1e-8f, 1e-5f, res_s.data(),
                                pre_s.data(), c.quant ? (void*) pq_s.data() : nullptr, m, rows, nullptr);
        glimmer::kernels::sandwich(y.data(), xin.data(), c.pw, c.praw, 1e-8f, 1e-5f, res_f.data(),
                                   pre_f.data(), c.quant ? (void*) pq_f.data() : nullptr, m, rows, nullptr);
        cmp(res_s.data(), res_f.data(), res_s.size() * 4, c.name);
        cmp(pre_s.data(), pre_f.data(), pre_s.size() * 4, c.name);
        if (c.quant) cmp(pq_s.data(), pq_f.data(), pq_s.size(), c.name);
    }
}

// ---- 6. rms_norm: weighted and weightless
void test_rms_norm() {
    const int64_t m = 128, rows = 3;
    std::vector<float> x((size_t) rows * (size_t) m), w((size_t) m);
    for (auto& v : x) v = urand();
    for (auto& v : w) v = 1.0f + urand() * 0.1f;
    std::vector<float> ys((size_t) rows * (size_t) m), yf((size_t) rows * (size_t) m);
    maya::kernels::rms_norm(x.data(), w.data(), 1e-5f, m, rows, ys.data(), nullptr);
    glimmer::kernels::rms_norm(x.data(), w.data(), 1e-5f, m, rows, yf.data(), nullptr);
    cmp(ys.data(), yf.data(), ys.size() * 4, "rms_norm weighted");
    maya::kernels::rms_norm(x.data(), nullptr, 1e-8f, m, rows, ys.data(), nullptr);
    glimmer::kernels::rms_norm(x.data(), nullptr, 1e-8f, m, rows, yf.data(), nullptr);
    cmp(ys.data(), yf.data(), ys.size() * 4, "rms_norm weightless");
}

// ---- 7. embd_norm: every accepted type, the host dequant + weightless norm
void test_embd() {
    const float eps = 1e-5f;
    const std::int32_t toks[5] = {3, 1, 39, 0, 17};
    for (int ti = 0; ti < kNTypes; ++ti) {
        const int t = kTypes[ti];
        const int64_t n_embd = 256, vocab = 40;
        std::vector<uint8_t> w;
        ref_weights(t, n_embd, vocab, w);
        std::vector<float> os((size_t) 5 * (size_t) n_embd), of((size_t) 5 * (size_t) n_embd);
        maya::kernels::embd_norm(t, w.data(), toks, eps, n_embd, 5, os.data(), nullptr);
        glimmer::kernels::embd_norm(t, w.data(), toks, eps, n_embd, 5, of.data(), nullptr);
        cmp(os.data(), of.data(), os.size() * 4, "embd_norm");
    }
}

}  // namespace

int main() {
    test_quantize();
    test_gemv();
    test_qkv_gate();
    test_swiglu();
    test_sandwich();
    test_rms_norm();
    test_embd();
    std::printf("glimmer_linear_parity: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}