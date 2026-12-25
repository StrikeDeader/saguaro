// tests/glm_tc_decode_parity_test.cu - the split-K decode's TC path against its warp path on the one
// FP16-precision ring input (PLAN-gl-tc-decode-parity-test): both kernel bodies of
// include/saguaro/kernels/glimmer_decode_body.cuh launched direct over the same views - the TC path's
// two passes with the GQA group as the M = 16 tile, the warp path's register streaming - each
// path's partials merged with the shared policy's glm_splitk_merge_row and the two outputs
// compared.  This is the check that was missing when 2ffaaaf4f fixed the TC path's partials (it
// wrote O / l where the merge and the warp path take the unnormalised O): glimmer_attn_parity is
// CPU-only and the tiny pack's F32 ring only runs the warp path, so nothing ran the TC path's
// side of the partials' contract on a card.
//
// The battery: every K/V format the shared kernels read (F32, FP16, INT8-g32), view lengths
// 1 / 2 / 17 / 2048 / 2049 (the minimal view, the bug's threshold, one past the 16-key tile, the
// split ceiling and the ring window's edge), rows 1 and 4, the real 32 Q : 2 KV geometry at
// head_dim 128, two-span views (the ring unwrap's shape), the production split shape (the longest
// view decides, the shorter units' tails inert) beside the per-length split counts.  The inputs are
// FP16-precision values in every format - q included - so a format's quantisation is the same data
// for both paths and the comparison isolates the two paths' arithmetic, not the record's (the TC
// path's FP16 staging of q is then lossless; the warp path reads the same values in f32).
//
// The bars: the warp path against the naive f64 reference (glimmer_attn_parity's, over the same
// records) at that test's bar, 1e-5 * max(1, |want|); the TC path against the warp path at
// 5e-3 * max(1, |warp|).  The TC path stages P to FP16 (its documented contract - the P x V product
// runs as FP16 wmma), which leaves ~1e-3 of legitimate gap (INT8's dequant-then-stage adds a
// little); 2ffaaaf4f's bug (the partials' O / l) lands at ~0.8 against the same comparison, so the
// TC-vs-warp bar passes the fixed code with margin and fails the pre-fix code.  A CPU simulation of
// both paths' arithmetic over this battery put the worst TC-vs-warp gap at 3.1e-4 (F32 / FP16) and
// 1.0e-3 (INT8), the worst warp-vs-f64 gap at 3.9e-7, and the pre-fix TC-vs-warp gap at 0.78.
//
// The TC path needs the FP16 matrix cores: the device probe mirrors glimmer_attn.cu's
// tc_device_ok (the compute capability / gcnArchName lists the WMMA bodies exist for), and the test
// skips with 77 (ctest's SKIP_RETURN_CODE) where the device has none.  The warp path's half needs a
// card too, so the whole test is the manager's card batch's (a T4's).  Synthetic data, no fixtures,
// no model; the INT4-g32 format stays family-local (the family's decode runs the same two bodies
// with Meta's loader - models/glimmer/kernels/glm_attn.cu).
#include "saguaro/kernels/glimmer_decode_body.cuh"
#include "saguaro/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace maya::kernels;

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

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// The TC path's device probe, glimmer_attn.cu's tc_device_ok mirrored (the compute capability /
// gcnArchName lists): where it says no, the TC kernel's body is not compiled for the device's
// passes and launching it would trap, so the test skips instead.
static bool tc_supported() {
#if defined(MAYA_USE_HIP)
#if !defined(MAYA_HAS_WMMA) || !MAYA_HAS_WMMA
    return false;   // (an RDNA2-only build: no WMMA bodies compiled)
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;
    for (const char* arch : {"gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151", "gfx1200", "gfx1201"})
        if (std::strncmp(prop.gcnArchName, arch, 7) == 0 &&
            (prop.gcnArchName[7] == '\0' || prop.gcnArchName[7] == ':'))
            return true;
    return false;
#endif
#else
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    return major >= 7;
#endif
}

// The test's own record writers, the reader and the naive reference: glimmer_attn_parity.cpp's,
// transcribed (the layout note in glimmer_attn.hpp, not the library's code paths)
static void write_record_f32(std::vector<uint8_t>& buf, int64_t stride, int64_t pos, const float* v, int64_t hd) {
    float* p = (float*) (buf.data() + (size_t) pos * stride);
    for (int64_t d = 0; d < hd; ++d) p[d] = v[d];
}
static void write_record_f16(std::vector<uint8_t>& buf, int64_t stride, int64_t pos, const float* v, int64_t hd) {
    uint16_t* p = (uint16_t*) (buf.data() + (size_t) pos * stride);
    for (int64_t d = 0; d < hd; ++d) p[d] = f16_from_f32(v[d]);
}
static void write_record_int8(std::vector<uint8_t>& buf, int64_t stride, int64_t pos, const float* v, int64_t hd) {
    // symmetric, one FP16 scale per (token, head, side), rtne, clamp +-127, the 2^-24 floor
    float amax = 0.0f;
    for (int64_t d = 0; d < hd; ++d) amax = std::fmax(amax, std::fabs(v[d]));
    float s = amax / 127.0f;
    if (s < std::ldexp(1.0f, -24)) s = std::ldexp(1.0f, -24);
    s = f32_from_f16(f16_from_f32(s));
    int8_t* codes = (int8_t*) (buf.data() + (size_t) pos * stride);
    for (int64_t d = 0; d < hd; ++d) {
        float q = std::nearbyintf(v[d] / s);
        q = q > 127.0f ? 127.0f : (q < -127.0f ? -127.0f : q);
        codes[d] = (int8_t) q;
    }
    uint16_t* sc = (uint16_t*) (buf.data() + (size_t) pos * stride + hd);
    sc[0] = f16_from_f32(s);
}
static double read_record(const uint8_t* rec, GlmKvFmt fmt, int64_t hd, int64_t d) {
    switch (fmt) {
        case kGlmKvF32: return ((const float*) rec)[d];
        case kGlmKvF16: return f32_from_f16(((const uint16_t*) rec)[d]);
        case kGlmKvInt8G32: {
            const float s = f32_from_f16(((const uint16_t*) (rec + hd))[0]);
            return (double) ((const int8_t*) rec)[d] * (double) s;
        }
    }
    return 0.0;
}
static void naive_decode(const std::vector<uint8_t>& kbuf, const std::vector<uint8_t>& vbuf, int64_t stride,
                         GlmKvFmt fmt, int64_t len, int64_t hd, const float* qrow, double scale, float* out) {
    std::vector<double> s((size_t) len);
    double m = -INFINITY;
    for (int64_t p = 0; p < len; ++p) {
        const uint8_t* krec = kbuf.data() + (size_t) p * stride;
        double dot = 0.0;
        for (int64_t d = 0; d < hd; ++d) dot += (double) qrow[d] * read_record(krec, fmt, hd, d);
        s[(size_t) p] = dot * scale;
        if (s[(size_t) p] > m) m = s[(size_t) p];
    }
    double l = 0.0;
    std::vector<double> o((size_t) hd, 0.0);
    for (int64_t p = 0; p < len; ++p) {
        const double pw = std::exp(s[(size_t) p] - m);
        l += pw;
        const uint8_t* vrec = vbuf.data() + (size_t) p * stride;
        for (int64_t d = 0; d < hd; ++d) o[(size_t) d] += pw * read_record(vrec, fmt, hd, d);
    }
    for (int64_t d = 0; d < hd; ++d) out[d] = (float) (o[(size_t) d] / l);
}

struct CaseGaps {
    double tc_vs_warp = 0.0;
    double warp_vs_f64 = 0.0;
};

// One case: the two paths over the one input (the lens per unit, the split count), the shared
// merge over each path's partials, and the two bars.  The launch shapes are
// glimmer_attn.cu's glimmer_attn_decode_splitk's; the merge is glm_splitk_merge_row on the host
// (the shared policy's, the device merge kernel's six lines over it).
static CaseGaps run_case(GlmKvFmt fmt, const char* fn, int64_t rows, const std::vector<int64_t>& lens,
                         int64_t splits, std::mt19937& rng) {
    const int64_t hd = 128, n_kv = 2, gqa = 16, n_heads = n_kv * gqa, units = rows * n_kv;
    const int64_t rec = glm_kv_record_bytes(fmt, hd);
    const float scale = (float) (1.0 / std::sqrt((double) hd));
    auto unif = std::uniform_real_distribution<float>(-2.0f, 2.0f);

    // q: FP16-precision values (both paths and the reference read the one q)
    std::vector<float> q((size_t) rows * n_heads * hd);
    for (auto& v : q) v = f32_from_f16(f16_from_f32(unif(rng)));

    // the ring: one K and V buffer per unit, the FP16-precision source values in the format's record
    std::vector<std::vector<uint8_t>> kb(units), vb(units);
    std::vector<void*> dk(units), dv(units);
    std::vector<GlmKvView> views(units);
    for (int64_t u = 0; u < units; ++u) {
        const int64_t len = lens[(size_t) u];
        kb[(size_t) u].resize((size_t) len * rec);
        vb[(size_t) u].resize((size_t) len * rec);
        for (int64_t p = 0; p < len; ++p) {
            std::vector<float> kv((size_t) hd), vv((size_t) hd);
            for (int64_t d = 0; d < hd; ++d) {
                kv[(size_t) d] = f32_from_f16(f16_from_f32(unif(rng)));
                vv[(size_t) d] = f32_from_f16(f16_from_f32(unif(rng)));
            }
            if (fmt == kGlmKvF32) {
                write_record_f32(kb[(size_t) u], rec, p, kv.data(), hd);
                write_record_f32(vb[(size_t) u], rec, p, vv.data(), hd);
            } else if (fmt == kGlmKvF16) {
                write_record_f16(kb[(size_t) u], rec, p, kv.data(), hd);
                write_record_f16(vb[(size_t) u], rec, p, vv.data(), hd);
            } else {
                write_record_int8(kb[(size_t) u], rec, p, kv.data(), hd);
                write_record_int8(vb[(size_t) u], rec, p, vv.data(), hd);
            }
        }
        // the device's records and the two-span view over them (the ring unwrap's shape: span 0
        // the first min(10, len) positions, span 1 the rest)
        ck(cudaMalloc(&dk[(size_t) u], (size_t) len * rec), "cudaMalloc K");
        ck(cudaMalloc(&dv[(size_t) u], (size_t) len * rec), "cudaMalloc V");
        ck(cudaMemcpy(dk[(size_t) u], kb[(size_t) u].data(), (size_t) len * rec, cudaMemcpyHostToDevice), "K H2D");
        ck(cudaMemcpy(dv[(size_t) u], vb[(size_t) u].data(), (size_t) len * rec, cudaMemcpyHostToDevice), "V H2D");
        const int64_t n0 = std::min<int64_t>(10, len);
        GlmKvView& v = views[(size_t) u];
        v.len = len;
        v.k[0] = {dk[(size_t) u], rec, n0};
        v.k[1] = {(const char*) dk[(size_t) u] + (size_t) n0 * rec, rec, len - n0};
        v.v[0] = {dv[(size_t) u], rec, n0};
        v.v[1] = {(const char*) dv[(size_t) u] + (size_t) n0 * rec, rec, len - n0};
    }

    // q, the views array and the two partials buffers to the device
    float* dq = nullptr;
    GlmKvView* dviews = nullptr;
    float *d_pw = nullptr, *d_pt = nullptr;
    ck(cudaMalloc((void**) &dq, (size_t) q.size() * sizeof(float)), "cudaMalloc q");
    ck(cudaMemcpy(dq, q.data(), (size_t) q.size() * sizeof(float), cudaMemcpyHostToDevice), "q H2D");
    ck(cudaMalloc((void**) &dviews, (size_t) units * sizeof(GlmKvView)), "cudaMalloc views");
    ck(cudaMemcpy(dviews, views.data(), (size_t) units * sizeof(GlmKvView), cudaMemcpyHostToDevice), "views H2D");
    const int64_t pe = glimmer_attn_partials_elems(rows, n_kv, splits, gqa, hd);
    ck(cudaMalloc((void**) &d_pw, (size_t) pe * sizeof(float)), "cudaMalloc partials");
    ck(cudaMalloc((void**) &d_pt, (size_t) pe * sizeof(float)), "cudaMalloc partials");

    // the two paths over the one input
    glm_decode_warp_kernel<glm_decode_detail::StdLoader>
        <<<dim3((unsigned) (units * gqa), (unsigned) splits), 32>>>(
            dviews, dq, d_pw, n_heads, n_kv, hd, gqa, splits, scale, fmt);
    ck(cudaGetLastError(), "the warp path's launch");
    glm_decode_tc_kernel<glm_decode_detail::StdLoader, 256>
        <<<dim3((unsigned) units, (unsigned) splits), 32>>>(
            dviews, dq, d_pt, n_heads, n_kv, hd, gqa, splits, scale, fmt);
    ck(cudaGetLastError(), "the TC path's launch");
    ck(cudaDeviceSynchronize(), "the decode's sync");

    // the partials back, the shared merge over each
    std::vector<float> pw((size_t) pe), pt((size_t) pe);
    ck(cudaMemcpy(pw.data(), d_pw, (size_t) pe * sizeof(float), cudaMemcpyDeviceToHost), "partials D2H");
    ck(cudaMemcpy(pt.data(), d_pt, (size_t) pe * sizeof(float), cudaMemcpyDeviceToHost), "partials D2H");
    const int64_t stride = glm_splitk_partial_stride(gqa, hd);
    std::vector<float> out_w((size_t) rows * n_heads * hd), out_t((size_t) rows * n_heads * hd);
    for (int64_t u = 0; u < units; ++u) {
        const int64_t row = u / n_kv, kv = u % n_kv;
        for (int64_t r = 0; r < gqa; ++r) {
            const size_t oi = ((size_t) row * n_heads + kv * gqa + r) * hd;
            glm_splitk_merge_row(pw.data() + (size_t) u * splits * stride + r * (2 + hd), stride, splits, hd,
                                 out_w.data() + oi);
            glm_splitk_merge_row(pt.data() + (size_t) u * splits * stride + r * (2 + hd), stride, splits, hd,
                                 out_t.data() + oi);
        }
    }

    // the two bars, over every element
    CaseGaps gaps;
    for (int64_t u = 0; u < units; ++u) {
        const int64_t row = u / n_kv, kv = u % n_kv, len = lens[(size_t) u];
        for (int64_t r = 0; r < gqa; ++r) {
            const size_t qi = ((size_t) row * n_heads + kv * gqa + r) * hd;
            std::vector<float> want((size_t) hd);
            naive_decode(kb[(size_t) u], vb[(size_t) u], rec, fmt, len, hd, q.data() + qi, scale, want.data());
            for (int64_t d = 0; d < hd; ++d) {
                const size_t oi = qi + (size_t) d;
                const double g = out_w[oi], t = out_t[oi], wv = want[d];
                const double dw = std::fabs(g - wv), dt = std::fabs(t - g);
                CHECK(dw <= 1e-5 * std::fmax(1.0, std::fabs(wv)),
                      "%s row=%lld unit=%lld h=%lld d=%lld: warp %.6g vs f64 %.6g", fn, (long long) row,
                      (long long) u, (long long) r, (long long) d, g, wv);
                CHECK(dt <= 5e-3 * std::fmax(1.0, std::fabs(g)),
                      "%s row=%lld unit=%lld h=%lld d=%lld: TC %.6g vs warp %.6g", fn, (long long) row,
                      (long long) u, (long long) r, (long long) d, t, g);
                gaps.warp_vs_f64 = std::fmax(gaps.warp_vs_f64, dw / std::fmax(1.0, std::fabs(wv)));
                gaps.tc_vs_warp = std::fmax(gaps.tc_vs_warp, dt / std::fmax(1.0, std::fabs(g)));
            }
        }
    }

    for (int64_t u = 0; u < units; ++u) {
        ck(cudaFree(dk[(size_t) u]), "cudaFree K");
        ck(cudaFree(dv[(size_t) u]), "cudaFree V");
    }
    ck(cudaFree(dq), "cudaFree q");
    ck(cudaFree(dviews), "cudaFree views");
    ck(cudaFree(d_pw), "cudaFree partials");
    ck(cudaFree(d_pt), "cudaFree partials");
    return gaps;
}

int main() {
    try {
        if (!tc_supported()) {
            std::printf("glm_tc_decode_parity_test: skipping - the device has no FP16 matrix cores (the TC "
                        "path's body); the warp path's half of the check needs a card too\n");
            return 77;
        }
        std::mt19937 rng(20261221);   // this job's own battery
        const GlmKvFmt fmts[3] = {kGlmKvF32, kGlmKvF16, kGlmKvInt8G32};
        const char* fns[3] = {"f32", "f16", "int8"};
        for (int fi = 0; fi < 3; ++fi) {
            double ftw = 0.0, fwn = 0.0;
            const auto note = [&](const char* desc, int64_t rows, const std::vector<int64_t>& lens,
                                  int64_t splits) {
                const CaseGaps g = run_case(fmts[fi], fns[fi], rows, lens, splits, rng);
                ftw = std::fmax(ftw, g.tc_vs_warp);
                fwn = std::fmax(fwn, g.warp_vs_f64);
                std::printf("%s %s rows=%lld splits=%lld: TC-vs-warp %.3e, warp-vs-f64 %.3e\n", fns[fi], desc,
                            (long long) rows, (long long) splits, g.tc_vs_warp, g.warp_vs_f64);
            };
            for (int64_t rows : {1, 4})
                for (int64_t len : {1, 2, 17, 2048, 2049}) {
                    const std::string d = "len=" + std::to_string(len);
                    note(d.c_str(), rows, std::vector<int64_t>((size_t) rows * 2, len),
                         glimmer_attn_splits_for(len));
                }
            // the production split shape: the longest view decides, the shorter units' tails inert
            note("mixed lens 1/2/17/2048/2049", 4, {1, 2, 17, 2048, 2049, 1, 2, 17}, 3);
            std::printf("%s worst: TC-vs-warp %.3e (bar 5e-3), warp-vs-f64 %.3e (bar 1e-5)\n", fns[fi], ftw, fwn);
        }
        std::printf("glm_tc_decode_parity_test: %d checks, %d failed\n", g_checks, g_fail);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return g_fail ? 1 : 0;
}
