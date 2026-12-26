// The mm library's K-quant path against llama.cpp's own (ctest `nemochonk_mm_kquant_test`, linked with
// the pinned ggml-base / ggml-cpu): Q4_K / Q5_K / Q6_K weights' matmuls - the UD-Q4_K_XL file's dense
// tensors (PLAN-nc-dense-kquant-gpu).  The Q8_K activation codes and the Q8_K round trip vs the MoE
// library's (which moe_ggml_test pins against ggml's quantize_row_q8_K_ref), and mm()'s outputs vs
// ggml-cpu's generic vec_dot_q{4,5,6}_K_q8_K rows composed over the rows and the MoE library's
// dense_mm over the same weights (the generic rows are ggml-cpu's -march=native build: bit-exact where
// that build does not fuse mul into add, within the stated fused-site bound where it does - see the
// bound comment at the comparison; bit-exact vs dense_mm everywhere), the ffn_dense composition, and the
// contracts (the row bytes, the activation rounding the types imply, the no-ops).  The device kernels'
// half of the same arithmetic is tests/device/mm_device_test.cpp.  No GPU.
#include "nemochonk/kernels/mm.hpp"

#include "nemochonk/moe/moe.hpp"

#include "ggml-cpu.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define NC_GGML_GENERIC 1
extern "C" {
void ggml_vec_dot_q4_K_q8_K_generic(int n, float* s, size_t bs, const void* vx, size_t bx, const void* vy, size_t by,
                                    int nrc);
void ggml_vec_dot_q5_K_q8_K_generic(int n, float* s, size_t bs, const void* vx, size_t bx, const void* vy, size_t by,
                                    int nrc);
void ggml_vec_dot_q6_K_q8_K_generic(int n, float* s, size_t bs, const void* vx, size_t bx, const void* vy, size_t by,
                                    int nrc);
}
#endif

using namespace nemochonk::kernels;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                  \
    do {                                                               \
        ++g_checks;                                                    \
        if (!(c)) {                                                    \
            ++g_fail;                                                  \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);  \
            std::fprintf(stderr, __VA_ARGS__);                         \
            std::fprintf(stderr, "\n");                                \
        }                                                              \
    } while (0)

static uint32_t g_st = 20261220;
static float rndf() {
    g_st = g_st * 1664525u + 1013904223u;
    return (float)((int)(g_st >> 8) % 20001) / 10000.0f - 1.0f;
}
static std::vector<float> rnd_vec(size_t n, float scale) {
    std::vector<float> v(n);
    for (auto& x : v) x = scale * rndf();
    return v;
}

static ggml_type gtype(uint32_t t) { return (ggml_type)t; }

// rows of `in` values quantised by ggml itself (ggml_quantize_chunk, no imatrix - the K-quants'
// quantizers need none); sized by ggml's own row size so the ground truth bounds the buffer
static std::vector<uint8_t> ggml_rows(uint32_t t, const std::vector<float>& w, size_t rows, size_t in) {
    std::vector<uint8_t> raw(rows * ggml_row_size(gtype(t), (int64_t)in));
    const size_t n = ggml_quantize_chunk(gtype(t), w.data(), raw.data(), 0, (int64_t)rows, (int64_t)in, nullptr);
    CHECK(n == raw.size(), "ggml_quantize_chunk(%u) bytes %zu != %zu", t, n, raw.size());
    return raw;
}

// the activation row as ggml-cpu hands it to vec_dot: the vec_dot_type's from_float_ref (Q8_K's is
// quantize_row_q8_K_ref - the codes and scales the library's mm() quantizes with)
static std::vector<uint8_t> ggml_act(uint32_t wt, const float* x, size_t in) {
    const ggml_type vt = ggml_get_type_traits_cpu(gtype(wt))->vec_dot_type;
    std::vector<uint8_t> q(ggml_row_size(vt, (int64_t)in));
    ggml_get_type_traits_cpu(vt)->from_float(x, q.data(), (int64_t)in);
    return q;
}

#if NC_GGML_GENERIC
static float generic_dot(uint32_t wt, const uint8_t* row, const uint8_t* act, size_t in) {
    float s = 0;
    if (wt == nemochonk::moe::kTypeQ4_K) ggml_vec_dot_q4_K_q8_K_generic((int)in, &s, 0, row, 0, act, 0, 1);
    else if (wt == nemochonk::moe::kTypeQ5_K) ggml_vec_dot_q5_K_q8_K_generic((int)in, &s, 0, row, 0, act, 0, 1);
    else ggml_vec_dot_q6_K_q8_K_generic((int)in, &s, 0, row, 0, act, 0, 1);
    return s;
}
#endif

static MmWeight mmw(uint32_t t) {
    if (t == nemochonk::moe::kTypeQ4_K) return MmWeight::Q4_K;
    if (t == nemochonk::moe::kTypeQ5_K) return MmWeight::Q5_K;
    return MmWeight::Q6_K;
}

// one weight type's matmuls: mm() vs the generic rows composed over the rows, vs the MoE library's
// dense_mm over the same weights, the Q8_K round trip and the contracts
static void kquant_vs_ggml(uint32_t wt, const char* name) {
    const MmWeight w = mmw(wt);
    CHECK(mm_act_of(w) == MmAct::Q8_K, "%s: the K-quants take Q8_K activations", name);
    for (size_t in : {256, 512, 768, 3072})
        CHECK(mm_row_bytes(w, in) == nemochonk::moe::row_bytes(wt, in),
              "%s: mm_row_bytes == the MoE library's at in %zu", name, in);

    const size_t rows = 3, out = 7;
    for (size_t in : {512, 768, 3072}) {
        const auto wf = rnd_vec(out * in, 0.05f);   // W is (out, in): one weight row per output
        const auto raw = ggml_rows(wt, wf, out, in);
        const size_t rb = mm_row_bytes(w, in);
        for (int trial = 0; trial < 3; ++trial) {
            auto x = rnd_vec(rows * in, trial == 2 ? 1e-3f : 3.0f);
            if (trial == 1) x[17] = -40.0f;   // a negative max: the codes' sign follows it
            std::vector<float> got(rows * out, 0.0f), want(rows * out, 0.0f);
            mm(raw.data(), w, x.data(), got.data(), rows, out, in, nullptr);
#if NC_GGML_GENERIC
            for (size_t r = 0; r < rows; ++r) {
                const auto act = ggml_act(wt, x.data() + r * in, in);
                for (size_t o = 0; o < out; ++o)
                    want[r * out + o] = generic_dot(wt, raw.data() + o * rb, act.data(), in);
            }
            // ggml-cpu's generic rows are that library's -march=native build: on an FMA machine GCC fuses
            // their `sums[l] += d * aux32[l]` and `sumf -= dmin * sumi` sites into one rounding, while this
            // library's rows (built without -march) round twice - the same exact integer products either
            // way.  A fused site moves the row by at most u*(|term| + 2*|partial|), u = 2^-24, so a row by
            // (1 + 2*N_sites)*u*den, N_sites = 9*(in/256) for these types, den = sum |w_dec * a_round|
            // (at in=3072 that worst case is ~1.3e-5*den; the measured worst over this test's data is
            // 3.6e-8*den - scratch/fma_bound).  1e-4*den is >5x the bound and ~1e4 below a transcription
            // bug's O(den); where ggml-cpu does not fuse, the rows stay bit-exact and 0 <= bound.
            std::vector<float> wd(out * in), xd(rows * in);
            for (size_t o = 0; o < out; ++o)
                nemochonk::moe::decode_row(wt, raw.data() + o * rb, in, wd.data() + o * in);
            for (size_t r = 0; r < rows; ++r)
                nemochonk::moe::round_act(wt, x.data() + r * in, xd.data() + r * in, in);
            double worst = 0;
            size_t worst_r = 0, worst_o = 0;
            for (size_t r = 0; r < rows; ++r) {
                for (size_t o = 0; o < out; ++o) {
                    double den = 0;
                    for (size_t k = 0; k < in; ++k)
                        den += std::fabs((double)wd[o * in + k] * xd[r * in + k]);
                    const double rel = den > 0 ? std::fabs((double)got[r * out + o] - want[r * out + o]) / den
                                               : std::fabs((double)got[r * out + o] - want[r * out + o]);
                    if (rel > worst) {
                        worst = rel;
                        worst_r = r;
                        worst_o = o;
                    }
                }
            }
            CHECK(worst <= 1e-4, "%s in %zu trial %d: mm() vs the generic rows: row %zu out %zu rel %.3g "
                                 "(bound 1e-4)", name, in, trial, worst_r, worst_o, worst);
#endif
            std::vector<float> dmm(rows * out, 0.0f);
            nemochonk::moe::dense_mm(wt, raw.data(), in, out, x.data(), dmm.data(), rows);
            CHECK(std::memcmp(got.data(), dmm.data(), rows * out * 4) == 0,
                  "%s in %zu trial %d: mm() vs the MoE library's dense_mm", name, in, trial);
        }
    }

    // the Q8_K round trip: mm_round_act vs the MoE library's round_q8_K, the zero block, the contract
    {
        std::vector<float> x = rnd_vec(3 * 512, 2.0f);
        for (int j = 0; j < 256; ++j) x[512 + j] = 0.0f;   // a zero block (the second row)
        std::vector<float> got(3 * 512), want(3 * 512);
        mm_round_act(x.data(), got.data(), 3, 512, MmAct::Q8_K, nullptr);
        nemochonk::moe::round_q8_K(x.data(), want.data(), 3 * 512);
        CHECK(got == want, "%s: mm_round_act(Q8_K) vs the MoE library's round_q8_K", name);
        bool zeroed = true;
        for (int j = 0; j < 256; ++j) zeroed &= got[512 + j] == 0.0f;
        CHECK(zeroed, "%s: the zero block rounds to zero", name);
        std::vector<float> bad(3 * 511), by(3 * 511, -1.0f);
        mm_round_act(bad.data(), by.data(), 3, 511, MmAct::Q8_K, nullptr);
        bool untouched = true;
        for (float f : by) untouched &= f == -1.0f;
        CHECK(untouched, "%s: Q8_K partial row no-op", name);
    }
    // the no-op contract: K-quant weights with in_dim not a whole number of blocks
    {
        std::vector<float> got(2, -1.0f);
        mm(nullptr, w, got.data(), got.data(), 1, 2, 511, nullptr);
        CHECK(got[0] == -1.0f && got[1] == -1.0f, "%s: K-quant weights partial row no-op", name);
    }

    // the dense FFN over K-quant weights (the UD-Q4_K_XL file's trunk shape): up -> relu2 clamp -> down,
    // ffn_dense vs the same two matmuls composed
    {
        const size_t E = 512, H = 256, fr = 2;
        const auto up = ggml_rows(nemochonk::moe::kTypeQ4_K, rnd_vec(H * E, 0.05f), H, E);
        const auto dn = ggml_rows(nemochonk::moe::kTypeQ6_K, rnd_vec(E * H, 0.05f), E, H);
        auto x = rnd_vec(fr * E, 1.5f);
        std::vector<float> upy(fr * H), got(fr * E, 0.0f), ffn(fr * E, 0.0f), scratch(fr * H);
        mm(up.data(), MmWeight::Q4_K, x.data(), upy.data(), fr, H, E, nullptr);
        ffn_relu2_clamp(upy.data(), fr * H, 16.0f, nullptr);
        mm(dn.data(), MmWeight::Q6_K, upy.data(), got.data(), fr, E, H, nullptr);
        ffn_dense(up.data(), MmWeight::Q4_K, dn.data(), MmWeight::Q6_K, x.data(), scratch.data(), ffn.data(),
                  fr, E, H, nullptr);
        CHECK(got == ffn, "%s: ffn_dense over K-quant weights == the two matmuls composed", name);
    }
}

int main() {
    ggml_cpu_init();
    CHECK(ggml_get_type_traits_cpu(GGML_TYPE_Q4_K)->vec_dot_type == GGML_TYPE_Q8_K &&
              ggml_get_type_traits_cpu(GGML_TYPE_Q5_K)->vec_dot_type == GGML_TYPE_Q8_K &&
              ggml_get_type_traits_cpu(GGML_TYPE_Q6_K)->vec_dot_type == GGML_TYPE_Q8_K,
          "ggml: Q4_K / Q5_K / Q6_K take Q8_K activations");
    CHECK(mm_row_bytes(MmWeight::Q4_K, 256) == ggml_row_size(GGML_TYPE_Q4_K, 256) &&
              mm_row_bytes(MmWeight::Q5_K, 256) == ggml_row_size(GGML_TYPE_Q5_K, 256) &&
              mm_row_bytes(MmWeight::Q6_K, 256) == ggml_row_size(GGML_TYPE_Q6_K, 256),
          "mm_row_bytes == ggml_row_size (the K-quants)");
    kquant_vs_ggml(nemochonk::moe::kTypeQ4_K, "Q4_K");
    kquant_vs_ggml(nemochonk::moe::kTypeQ5_K, "Q5_K");
    kquant_vs_ggml(nemochonk::moe::kTypeQ6_K, "Q6_K");
    std::printf("nemochonk_mm_kquant_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}