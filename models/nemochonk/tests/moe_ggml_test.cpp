// The N0.7 / N0.7b MoE library's quantised rows against llama.cpp's own (ctest `nemochonk_moe_ggml_test`,
// linked with the pinned ggml-base / ggml-cpu): the Q2_K, IQ3_S and the unsloth UD-IQ2_XXS / UD-IQ3_XXS expert
// types' (IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ3_XXS) decodes vs ggml's to_float, the Q8_K activation codes vs
// quantize_row_q8_K_ref, and the row dots of Q2_K / IQ3_S / IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ3_XXS (Q8_K)
// and MXFP4 / Q8_0 (Q8_0) vs ggml-cpu's generic vec_dot rows (that library's -march=native build: bit-exact
// where it does not fuse mul into add, within the stated fused-site bound where it does - see the bound
// comment at rows_vs_ggml's comparison) and its runtime vec_dot (the SIMD path llama.cpp runs; rel 1e-5), on
// weights quantised by ggml itself.  The experts' up -> down on the Q2_K file's mixed types, Q2_K up with
// MXFP4 down and the reverse, and on the unsloth files' mixed IQ types, against the same rows composed from
// ggml's.  nc-gl-quant-types adds Q3_K and IQ4_XS (UD-IQ3_XXS's experts, the UD-IQ2_XXS file's dense
// tensors).  No GPU.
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
void ggml_vec_dot_q2_K_q8_K_generic(int n, float* s, size_t bs, const void* vx, size_t bx, const void* vy, size_t by,
                                    int nrc);
void ggml_vec_dot_iq3_s_q8_K_generic(int n, float* s, size_t bs, const void* vx, size_t bx, const void* vy,
                                     size_t by, int nrc);
void ggml_vec_dot_iq2_xxs_q8_K_generic(int n, float* s, size_t bs, const void* vx, size_t bx, const void* vy,
                                       size_t by, int nrc);
void ggml_vec_dot_iq2_xs_q8_K_generic(int n, float* s, size_t bs, const void* vx, size_t bx, const void* vy,
                                      size_t by, int nrc);
void ggml_vec_dot_iq2_s_q8_K_generic(int n, float* s, size_t bs, const void* vx, size_t bx, const void* vy,
                                     size_t by, int nrc);
void ggml_vec_dot_iq3_xxs_q8_K_generic(int n, float* s, size_t bs, const void* vx, size_t bx, const void* vy,
                                       size_t by, int nrc);
void ggml_vec_dot_iq1_s_q8_K_generic(int n, float* s, size_t bs, const void* vx, size_t bx, const void* vy,
                                     size_t by, int nrc);
void ggml_vec_dot_mxfp4_q8_0_generic(int n, float* s, size_t bs, const void* vx, size_t bx, const void* vy,
                                     size_t by, int nrc);
void ggml_vec_dot_q8_0_q8_0_generic(int n, float* s, size_t bs, const void* vx, size_t bx, const void* vy,
                                    size_t by, int nrc);
void ggml_vec_dot_q4_K_q8_K_generic(int n, float* s, size_t bs, const void* vx, size_t bx, const void* vy, size_t by,
                                    int nrc);
void ggml_vec_dot_q5_K_q8_K_generic(int n, float* s, size_t bs, const void* vx, size_t bx, const void* vy,
                                    size_t by, int nrc);
void ggml_vec_dot_q6_K_q8_K_generic(int n, float* s, size_t bs, const void* vx, size_t bx, const void* vy,
                                    size_t by, int nrc);
void ggml_vec_dot_q3_K_q8_K_generic(int n, float* s, size_t bs, const void* vx, size_t bx, const void* vy,
                                    size_t by, int nrc);
void ggml_vec_dot_iq4_xs_q8_K_generic(int n, float* s, size_t bs, const void* vx, size_t bx, const void* vy,
                                      size_t by, int nrc);
}
#endif

using namespace nemochonk::moe;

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

static uint32_t g_st = 20261219;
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

// rows of `in` values quantised by ggml itself (ggml_quantize_chunk, no imatrix; IQ2_XXS / IQ2_XS / IQ1_S's
// quantizers require one - uniform weights leave their searches as they are)
static std::vector<uint8_t> ggml_rows(uint32_t t, const std::vector<float>& w, size_t rows, size_t in) {
    std::vector<uint8_t> raw(rows * row_bytes(t, in));
    std::vector<float> iw;
    const float* im = nullptr;
    if (t == kTypeIQ2_XXS || t == kTypeIQ2_XS || t == kTypeIQ1_S) {
        iw.assign(in, 1.0f);
        im = iw.data();
    }
    const size_t n = ggml_quantize_chunk(gtype(t), w.data(), raw.data(), 0, (int64_t)rows, (int64_t)in, im);
    CHECK(n == raw.size(), "ggml_quantize_chunk(%u) bytes %zu != %zu", t, n, raw.size());
    return raw;
}

// the activation row as ggml-cpu hands it to vec_dot: the vec_dot_type's from_float_ref (Q8_K / Q8_0 _ref;
// x86's quantize_row_q8_K is the _ref, its quantize_row_q8_0 the SIMD id = 127/amax one - the library's)
static std::vector<uint8_t> ggml_act(uint32_t wt, const float* x, size_t in) {
    const ggml_type vt = ggml_get_type_traits_cpu(gtype(wt))->vec_dot_type;
    std::vector<uint8_t> q(ggml_row_size(vt, (int64_t)in));
    ggml_get_type_traits_cpu(vt)->from_float(x, q.data(), (int64_t)in);
    return q;
}

#if NC_GGML_GENERIC
static float generic_dot(uint32_t wt, const uint8_t* row, const uint8_t* act, size_t in) {
    float s = 0;
    if (wt == kTypeQ2_K) ggml_vec_dot_q2_K_q8_K_generic((int)in, &s, 0, row, 0, act, 0, 1);
    else if (wt == kTypeIQ3_S) ggml_vec_dot_iq3_s_q8_K_generic((int)in, &s, 0, row, 0, act, 0, 1);
    else if (wt == kTypeIQ2_XXS) ggml_vec_dot_iq2_xxs_q8_K_generic((int)in, &s, 0, row, 0, act, 0, 1);
    else if (wt == kTypeIQ2_XS) ggml_vec_dot_iq2_xs_q8_K_generic((int)in, &s, 0, row, 0, act, 0, 1);
    else if (wt == kTypeIQ2_S) ggml_vec_dot_iq2_s_q8_K_generic((int)in, &s, 0, row, 0, act, 0, 1);
    else if (wt == kTypeIQ3_XXS) ggml_vec_dot_iq3_xxs_q8_K_generic((int)in, &s, 0, row, 0, act, 0, 1);
    else if (wt == kTypeIQ1_S) ggml_vec_dot_iq1_s_q8_K_generic((int)in, &s, 0, row, 0, act, 0, 1);
    else if (wt == kTypeMXFP4) ggml_vec_dot_mxfp4_q8_0_generic((int)in, &s, 0, row, 0, act, 0, 1);
    else if (wt == kTypeQ4_K) ggml_vec_dot_q4_K_q8_K_generic((int)in, &s, 0, row, 0, act, 0, 1);
    else if (wt == kTypeQ5_K) ggml_vec_dot_q5_K_q8_K_generic((int)in, &s, 0, row, 0, act, 0, 1);
    else if (wt == kTypeQ6_K) ggml_vec_dot_q6_K_q8_K_generic((int)in, &s, 0, row, 0, act, 0, 1);
    else if (wt == kTypeQ3_K) ggml_vec_dot_q3_K_q8_K_generic((int)in, &s, 0, row, 0, act, 0, 1);
    else if (wt == kTypeIQ4_XS) ggml_vec_dot_iq4_xs_q8_K_generic((int)in, &s, 0, row, 0, act, 0, 1);
    else ggml_vec_dot_q8_0_q8_0_generic((int)in, &s, 0, row, 0, act, 0, 1);
    return s;
}
#endif
static float runtime_dot(uint32_t wt, const uint8_t* row, const uint8_t* act, size_t in) {
    float s = 0;
    ggml_get_type_traits_cpu(gtype(wt))->vec_dot((int)in, &s, 0, row, 0, act, 0, 1);
    return s;
}

// one weight type: decode, activation codes, and the row dots
static void rows_vs_ggml(uint32_t wt, const char* name, size_t in, size_t rows) {
    const auto w = rnd_vec(rows * in, 0.05f);
    const auto raw = ggml_rows(wt, w, rows, in);
    const size_t rb = row_bytes(wt, in);

    std::vector<float> mine(in), theirs(in);
    bool dec_ok = true;
    for (size_t r = 0; r < rows; ++r) {
        decode_row(wt, raw.data() + r * rb, in, mine.data());
        ggml_get_type_traits(gtype(wt))->to_float(raw.data() + r * rb, theirs.data(), (int64_t)in);
        dec_ok &= std::memcmp(mine.data(), theirs.data(), in * 4) == 0;
    }
    CHECK(dec_ok, "%s decode_row == ggml to_float (bit-exact)", name);

    int exact = 0;
    double worst = 0;
    for (int trial = 0; trial < 4; ++trial) {
        auto x = rnd_vec(in, trial == 3 ? 1e-3f : 3.0f);
        if (trial == 2) x[17] = -40.0f;   // a negative max: d's sign follows it
        const auto act = ggml_act(wt, x.data(), in);
        std::vector<int8_t> ac(in);
        std::vector<float> ad(act_blocks(wt, in));
        act_quant(wt, x.data(), in, ac.data(), ad.data());
        bool act_ok = true;
        if (act_q8_K(wt)) {
            const block_q8_K* q = (const block_q8_K*)act.data();
            for (size_t b = 0; b < in / 256; ++b)
                act_ok &= q[b].d == ad[b] && std::memcmp(q[b].qs, ac.data() + 256 * b, 256) == 0;
        } else {
            const block_q8_0* q = (const block_q8_0*)act.data();
            for (size_t b = 0; b < in / 32; ++b)
                act_ok &= ggml_fp16_to_fp32(q[b].d) == ad[b] && std::memcmp(q[b].qs, ac.data() + 32 * b, 32) == 0;
        }
        CHECK(act_ok, "%s activation codes == ggml's %s (trial %d)", name, act_q8_K(wt) ? "quantize_row_q8_K_ref"
                                                                                       : "quantize_row_q8_0",
              trial);
        for (size_t r = 0; r < rows; ++r) {
            const float y = qrow_dot(wt, raw.data() + r * rb, in, ac.data(), ad.data());
            const float s = runtime_dot(wt, raw.data() + r * rb, act.data(), in);
            double den = 0;
            {
                std::vector<float> wd(in), xd(in);
                decode_row(wt, raw.data() + r * rb, in, wd.data());
                round_act(wt, x.data(), xd.data(), in);
                for (size_t k = 0; k < in; ++k) den += std::fabs((double)wd[k] * xd[k]);
            }
#if NC_GGML_GENERIC
            const float g = generic_dot(wt, raw.data() + r * rb, act.data(), in);
            exact += std::memcmp(&y, &g, 4) == 0;
            // ggml-cpu's generic rows are that library's -march=native build: on an FMA machine GCC fuses
            // their mul-into-add sites (sums[l] += d*aux32[l], sumf -= dmin*sumi, acc += d*bsum, ...) into
            // one rounding, while this library's rows (built without -march) round twice - the same exact
            // integer products either way.  A fused site moves the row by at most u*(|term| + 2*|partial|),
            // u = 2^-24, so a row by (1 + 2*N_sites)*u*den (+ O(u^2)): N_sites is 9*(in/256) for the
            // K-quants, 8*(in/256) for IQ4_XS, 2*(in/256) for Q2_K, in/32 for the Q8_0 / MXFP4 shape - at
            // in=4096 that worst case is ~3.4e-5*den and the measured worst over this test's data is
            // 3.6e-8*den (scratch/fma_bound).  1e-4*den is >2x the worst case and ~1e3 below a
            // transcription bug's O(den); where ggml-cpu does not fuse, the rows stay bit-exact.
            const double grel = den > 0 ? std::fabs((double)y - g) / den : std::fabs((double)y - g);
            CHECK(grel <= 1e-4, "%s row %zu trial %d: %.9g vs ggml generic %.9g, rel %.3g (bound 1e-4)", name, r,
                  trial, (double)y, (double)g, grel);
#endif
            const double rel = den > 0 ? std::fabs((double)y - s) / den : std::fabs((double)y - s);
            worst = std::fmax(worst, rel);
        }
    }
    CHECK(worst <= 1e-5, "%s rows vs ggml's runtime vec_dot: rel %.3g", name, worst);
    std::printf("%-6s in %4zu: decode exact, codes exact, %d/%zu rows bit-exact vs the generic row, runtime rel %.3g\n",
                name, in, exact, 4 * rows, worst);
}

// one expert's up -> down on (tu, td), the library vs ggml's rows composed (relu^2 clamp between)
static void expert_vs_ggml(uint32_t tu, uint32_t td, const char* name) {
    const size_t lat = 768, fexp = 512;   // nano's latent 768 = 3 x 256; an expert inner of 2 x 256
    const auto up = ggml_rows(tu, rnd_vec(fexp * lat, 0.05f), fexp, lat);
    const auto dn = ggml_rows(td, rnd_vec(lat * fexp, 0.05f), lat, fexp);
    const auto v = rnd_vec(lat, 2.0f);
    std::vector<float> a(fexp), slot(lat);
    expert_up(tu, up.data(), lat, fexp, v.data(), a.data(), 16.0f);
    expert_down(td, dn.data(), fexp, lat, a.data(), slot.data());

    const auto va = ggml_act(tu, v.data(), lat);
    std::vector<float> ga(fexp), gs(lat);
    for (size_t o = 0; o < fexp; ++o) {
#if NC_GGML_GENERIC
        const float d = generic_dot(tu, up.data() + o * row_bytes(tu, lat), va.data(), lat);
#else
        const float d = runtime_dot(tu, up.data() + o * row_bytes(tu, lat), va.data(), lat);
#endif
        relu2_one(d, ga.data() + o, 16.0f);
    }
    const auto aa = ggml_act(td, ga.data(), fexp);
    for (size_t l = 0; l < lat; ++l)
#if NC_GGML_GENERIC
        gs[l] = generic_dot(td, dn.data() + l * row_bytes(td, fexp), aa.data(), fexp);
#else
        gs[l] = runtime_dot(td, dn.data() + l * row_bytes(td, fexp), aa.data(), fexp);
#endif
#if NC_GGML_GENERIC
    // The generic rows are ggml-cpu's -march=native build: on an FMA machine they fuse their mul-into-add
    // sites (one rounding), this library's rows do not (two) - the same exact integer products, a
    // double-rounding difference of at most (1 + 2*N_sites)*2^-24*den per row (rows_vs_ggml's bound
    // comment), composed here through relu^2 and the second quantisation.  The same 1e-4*mx bound the
    // non-x86 branch puts on the runtime-SIMD difference - a strictly larger perturbation on the same
    // data - covers it with ~1e3 measured margin; where ggml-cpu does not fuse, the vectors stay
    // bit-exact (0 <= bound).
    double worst_a = 0, mx_a = 0, worst = 0, mx = 0;
    for (size_t o = 0; o < fexp; ++o) {
        worst_a = std::fmax(worst_a, std::fabs((double)a[o] - ga[o]));
        mx_a = std::fmax(mx_a, std::fabs((double)ga[o]));
    }
    CHECK(worst_a <= 1e-4 * mx_a, "%s expert up vs ggml's rows + relu^2: %.3g of %.3g", name, worst_a, mx_a);
    for (size_t l = 0; l < lat; ++l) {
        worst = std::fmax(worst, std::fabs((double)slot[l] - gs[l]));
        mx = std::fmax(mx, std::fabs((double)gs[l]));
    }
    CHECK(worst <= 1e-4 * mx, "%s expert slot vs ggml's rows: %.3g of %.3g", name, worst, mx);
#else
    double worst = 0, mx = 0;
    for (size_t l = 0; l < lat; ++l) {
        worst = std::fmax(worst, std::fabs((double)slot[l] - gs[l]));
        mx = std::fmax(mx, std::fabs((double)gs[l]));
    }
    CHECK(worst <= 1e-4 * mx, "%s expert slot vs ggml's rows: %.3g of %.3g", name, worst, mx);
#endif
    bool nz = false;
    for (const float f : slot) nz |= f != 0.0f && std::isfinite(f);
    CHECK(nz, "%s expert slot finite and non-zero", name);
}

int main() {
    ggml_cpu_init();
    ggml_quantize_init(GGML_TYPE_IQ3_S);
    CHECK(ggml_get_type_traits_cpu(GGML_TYPE_Q2_K)->vec_dot_type == GGML_TYPE_Q8_K &&
              ggml_get_type_traits_cpu(GGML_TYPE_IQ3_S)->vec_dot_type == GGML_TYPE_Q8_K,
          "ggml: Q2_K / IQ3_S take Q8_K activations (act_q8_K)");
    CHECK(ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot_type == GGML_TYPE_Q8_0 &&
              ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->vec_dot_type == GGML_TYPE_Q8_0,
          "ggml: MXFP4 / Q8_0 take Q8_0 activations");
    CHECK(row_bytes(kTypeQ2_K, 256) == ggml_row_size(GGML_TYPE_Q2_K, 256) &&
              row_bytes(kTypeIQ3_S, 256) == ggml_row_size(GGML_TYPE_IQ3_S, 256) &&
              row_bytes(kTypeMXFP4, 256) == ggml_row_size(GGML_TYPE_MXFP4, 256),
          "row_bytes == ggml_row_size");
    CHECK(ggml_get_type_traits_cpu(GGML_TYPE_IQ2_XXS)->vec_dot_type == GGML_TYPE_Q8_K &&
              ggml_get_type_traits_cpu(GGML_TYPE_IQ2_XS)->vec_dot_type == GGML_TYPE_Q8_K &&
              ggml_get_type_traits_cpu(GGML_TYPE_IQ2_S)->vec_dot_type == GGML_TYPE_Q8_K &&
              ggml_get_type_traits_cpu(GGML_TYPE_IQ1_S)->vec_dot_type == GGML_TYPE_Q8_K &&
              ggml_get_type_traits_cpu(GGML_TYPE_IQ3_XXS)->vec_dot_type == GGML_TYPE_Q8_K,
          "ggml: the unsloth UD-IQ2_XXS / UD-IQ3_XXS expert types take Q8_K activations (act_q8_K)");
    CHECK(row_bytes(kTypeIQ2_XXS, 256) == ggml_row_size(GGML_TYPE_IQ2_XXS, 256) &&
              row_bytes(kTypeIQ2_XS, 256) == ggml_row_size(GGML_TYPE_IQ2_XS, 256) &&
              row_bytes(kTypeIQ2_S, 256) == ggml_row_size(GGML_TYPE_IQ2_S, 256) &&
              row_bytes(kTypeIQ1_S, 256) == ggml_row_size(GGML_TYPE_IQ1_S, 256) &&
              row_bytes(kTypeIQ3_XXS, 256) == ggml_row_size(GGML_TYPE_IQ3_XXS, 256),
          "row_bytes == ggml_row_size (the iq expert types)");
    rows_vs_ggml(kTypeQ2_K, "Q2_K", 768, 16);
    rows_vs_ggml(kTypeQ2_K, "Q2_K", 4096, 4);
    rows_vs_ggml(kTypeIQ3_S, "IQ3_S", 768, 16);
    rows_vs_ggml(kTypeMXFP4, "MXFP4", 768, 16);
    rows_vs_ggml(kTypeQ8_0, "Q8_0", 768, 16);
    rows_vs_ggml(kTypeIQ2_XXS, "IQ2_XXS", 768, 16);
    rows_vs_ggml(kTypeIQ2_XS, "IQ2_XS", 768, 16);
    rows_vs_ggml(kTypeIQ2_S, "IQ2_S", 768, 16);
    rows_vs_ggml(kTypeIQ1_S, "IQ1_S", 768, 16);
    rows_vs_ggml(kTypeIQ3_XXS, "IQ3_XXS", 768, 16);
    // N1.1: the UD-Q4_K_XL file's K-quants (Q8_K activations, ggml-cpu's eight-lane rows)
    CHECK(ggml_get_type_traits_cpu(GGML_TYPE_Q4_K)->vec_dot_type == GGML_TYPE_Q8_K &&
              ggml_get_type_traits_cpu(GGML_TYPE_Q5_K)->vec_dot_type == GGML_TYPE_Q8_K &&
              ggml_get_type_traits_cpu(GGML_TYPE_Q6_K)->vec_dot_type == GGML_TYPE_Q8_K,
          "ggml: Q4_K / Q5_K / Q6_K take Q8_K activations (act_q8_K)");
    CHECK(row_bytes(kTypeQ4_K, 256) == ggml_row_size(GGML_TYPE_Q4_K, 256) &&
              row_bytes(kTypeQ5_K, 256) == ggml_row_size(GGML_TYPE_Q5_K, 256) &&
              row_bytes(kTypeQ6_K, 256) == ggml_row_size(GGML_TYPE_Q6_K, 256),
          "row_bytes == ggml_row_size (the K-quants)");
    rows_vs_ggml(kTypeQ4_K, "Q4_K", 768, 16);
    rows_vs_ggml(kTypeQ4_K, "Q4_K", 4096, 4);
    rows_vs_ggml(kTypeQ5_K, "Q5_K", 768, 16);
    rows_vs_ggml(kTypeQ6_K, "Q6_K", 768, 16);
    rows_vs_ggml(kTypeQ6_K, "Q6_K", 4096, 4);
    // nc-gl-quant-types: unsloth UD-IQ3_XXS's Q3_K experts and the UD-IQ2_XXS file's IQ4_XS dense tensors
    CHECK(ggml_get_type_traits_cpu(GGML_TYPE_Q3_K)->vec_dot_type == GGML_TYPE_Q8_K &&
              ggml_get_type_traits_cpu(GGML_TYPE_IQ4_XS)->vec_dot_type == GGML_TYPE_Q8_K,
          "ggml: Q3_K / IQ4_XS take Q8_K activations (act_q8_K)");
    CHECK(row_bytes(kTypeQ3_K, 256) == ggml_row_size(GGML_TYPE_Q3_K, 256) &&
              row_bytes(kTypeIQ4_XS, 256) == ggml_row_size(GGML_TYPE_IQ4_XS, 256),
          "row_bytes == ggml_row_size (Q3_K / IQ4_XS)");
    rows_vs_ggml(kTypeQ3_K, "Q3_K", 768, 16);
    rows_vs_ggml(kTypeQ3_K, "Q3_K", 4096, 4);
    rows_vs_ggml(kTypeIQ4_XS, "IQ4_XS", 768, 16);
    rows_vs_ggml(kTypeIQ4_XS, "IQ4_XS", 4096, 4);
    expert_vs_ggml(kTypeQ4_K, kTypeQ6_K, "Q4_K up / Q6_K down");
    expert_vs_ggml(kTypeQ5_K, kTypeQ4_K, "Q5_K up / Q4_K down");
    expert_vs_ggml(kTypeQ4_K, kTypeMXFP4, "Q4_K up / MXFP4 down");
    expert_vs_ggml(kTypeQ2_K, kTypeMXFP4, "Q2_K up / MXFP4 down");
    expert_vs_ggml(kTypeMXFP4, kTypeQ2_K, "MXFP4 up / Q2_K down");
    expert_vs_ggml(kTypeQ2_K, kTypeQ2_K, "Q2_K up / Q2_K down");
    expert_vs_ggml(kTypeIQ2_XXS, kTypeIQ2_XXS, "IQ2_XXS up / IQ2_XXS down");
    expert_vs_ggml(kTypeIQ1_S, kTypeIQ3_XXS, "IQ1_S up / IQ3_XXS down");
    expert_vs_ggml(kTypeIQ2_S, kTypeIQ2_XS, "IQ2_S up / IQ2_XS down");
    expert_vs_ggml(kTypeQ3_K, kTypeIQ3_S, "Q3_K up / IQ3_S down");
    expert_vs_ggml(kTypeIQ4_XS, kTypeQ4_K, "IQ4_XS up / Q4_K down");
    ggml_quantize_free();
    std::printf("nemochonk_moe_ggml_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
