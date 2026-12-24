// src/kernels/gdn_conv_fuse_test.cpp - the conv+SiLU expressions `gdn_conv_fuse.cu` shares, against
// transcriptions of the standalone kernels (CPU only).
//
// The fused kernel computes the causal conv step and the SiLU from `saguaro_qfn/kernels/gdn_conv_dev.cuh` -
// ONE copy of each standalone kernel's expressions, the same arrangement `s_rowdev.cuh` is for the GEMV
// rows and for the same reason: the fused and unfused pipelines must agree BITWISE.  This test pins that
// copy against transcriptions of `gdn_conv_kernel` (gdn.cu) and `silu_kernel` (elementwise.cu) over many
// steps and every d_conv the engine could name, which is the CPU half of the bitwise claim; the GPU half
// (`fusions_parity`) checks the whole kernel - shuffles, trees, the lot - against the standalone kernels
// on a card.
//
// What the transcription pins, beyond the arithmetic itself:
//   * the tap order: kernel[0] reads the OLDEST state row, the new input lands in the LAST tap;
//   * the slide: drop the oldest, append the newest - a wrong direction passes one step and fails the
//     second, so every case runs several steps against the same sliding state;
//   * the state layout: channel-major, d_conv-1 floats per channel, updated in place;
//   * the SiLU's DOUBLE precision: `v / (1 + exp(-v))` in double then cast - the float form differs in
//     the last bits, and here "the last bits" is the whole contract, so part 3 proves the sample set can
//     see them (a zero difference count would make parts 1-2 vacuous and fails the test).
//
// d_conv == 1 is not tested: it is ill-defined in BOTH the standalone kernel (it reads st[-1]) and the
// fused one (which declines it), and no artifact this repo knows uses it - d_conv is 4.
#include "saguaro_qfn/kernels/gdn_conv_dev.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// A fixed-seed LCG: the run is deterministic, so a failure is reproducible and the sensitivity count in
// part 3 is a pinned number, not a lottery.
uint64_t g_seed = 0x9E3779B97F4A7C15ull;
uint64_t rnd() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return g_seed >> 11;
}
float unif(float lo, float hi) { return lo + (hi - lo) * ((float) (rnd() % 16777216u) / 16777216.0f); }

/// `gdn_conv_kernel`'s body (gdn.cu), transcribed here from the kernel source - NOT from
/// `gdn_conv_dev.cuh`, which is what this test checks: one thread per channel, the serial d_conv-tap dot
/// and the unrolled shift.  The reference the fused epilogue is matched against, bit for bit.
void ref_conv_channel(float* cs, const float* x, const float* kW, float* out, int C, int dc) {
    for (int c = 0; c < C; ++c) {
        float* st = cs + (size_t) c * (dc - 1);
        const float* w = kW + (size_t) c * dc;
        float acc = 0.0f;
        for (int i = 0; i < dc - 1; ++i) acc += st[i] * w[i];   // kernel[0] reads the OLDEST state row
        acc += x[c] * w[dc - 1];                                // the new input lands in the LAST tap
        out[c] = acc;
        for (int i = 0; i < dc - 2; ++i) st[i] = st[i + 1];     // slide: drop the oldest, append the newest
        st[dc - 2] = x[c];
    }
}

/// `silu_kernel`'s expression (elementwise.cu), transcribed: DOUBLE then cast.
void ref_silu(float* x, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        const double v = (double) x[i];
        x[i] = (float) (v / (1.0 + exp(-v)));
    }
}

}  // namespace

int main() {
    int fail = 0;

    // ---- 1. multi-step, every d_conv: the shared expressions, fused the way the kernel's epilogue does
    //         it (tap then silu per channel, straight off the row value), against the transcribed
    //         standalone sequence (conv over all channels, THEN silu over all channels), bitwise - the
    //         output AND the slid state, at every step.
    for (int dc : {2, 3, 4, 5}) {
        const int C = 512, T = 8;
        std::vector<float> st_a((size_t) C * (dc - 1)), st_b((size_t) C * (dc - 1));
        std::vector<float> w((size_t) C * dc), x(C), out_a(C), out_b(C);
        for (auto& v : st_a) v = unif(-2.0f, 2.0f);
        st_b = st_a;
        for (auto& v : w) v = unif(-0.5f, 0.5f);
        bool ok = true;
        for (int t = 0; t < T && ok; ++t) {
            for (auto& v : x) v = unif(-4.0f, 4.0f);
            if (t == T / 2)
                for (int c = 0; c < C; c += 97) x[(size_t) c] = unif(-40.0f, 40.0f);  // a few large ones
            ref_conv_channel(st_a.data(), x.data(), w.data(), out_a.data(), C, dc);
            ref_silu(out_a.data(), C);
            for (int c = 0; c < C; ++c)
                out_b[(size_t) c] =
                    strata::kernels::silu_f32(strata::kernels::gdn_conv_tap(
                        st_b.data() + (size_t) c * (dc - 1), dc, x[(size_t) c], w.data() + (size_t) c * dc));
            if (std::memcmp(out_a.data(), out_b.data(), (size_t) C * sizeof(float)) != 0 ||
                std::memcmp(st_a.data(), st_b.data(), (size_t) C * (dc - 1) * sizeof(float)) != 0)
                ok = false;
        }
        std::printf("  dc=%d, %d steps x %d channels, output + slid state bitwise: %s\n", dc, T, C,
                    ok ? "identical" : "DIFFERS");
        if (!ok) ++fail;
    }

    // ---- 2. the tap order and the slide direction pinned WITHOUT the transcription (tolerance, not
    //         bitwise: this part is about ORDER - part 1 is about bits).  One channel, two steps, so a
    //         wrong direction or a reversed tap shows up as an O(1) difference, not a last-bits one.
    {
        const int dc = 4;
        float st[3] = {1.0f, 2.0f, 3.0f};  // s0, s1, s2 - oldest first
        const float w[4] = {0.25f, -0.5f, 1.0f, 2.0f};
        const float x1 = 4.0f, x2 = -8.0f;
        const float out1 = strata::kernels::gdn_conv_tap(st, dc, x1, w);
        const float want1 = 1.0f * 0.25f + 2.0f * (-0.5f) + 3.0f * 1.0f + 4.0f * 2.0f;  // window [s0,s1,s2,x1]
        bool ok = std::fabs(out1 - want1) <= 1e-4f * (1.0f + std::fabs(want1));
        const float st_want[3] = {2.0f, 3.0f, 4.0f};  // the slide is a pure copy, so bitwise is safe here
        ok = ok && std::memcmp(st, st_want, sizeof st) == 0;
        const float out2 = strata::kernels::gdn_conv_tap(st, dc, x2, w);
        const float want2 = 2.0f * 0.25f + 3.0f * (-0.5f) + 4.0f * 1.0f + (-8.0f) * 2.0f;  // [s1,s2,x1,x2]
        ok = ok && std::fabs(out2 - want2) <= 1e-4f * (1.0f + std::fabs(want2));
        std::printf("  tap order + slide direction (one channel, two steps): %s\n", ok ? "pinned" : "WRONG");
        if (!ok) ++fail;
    }

    // ---- 3. the SiLU's precision is the contract: the double form must differ from the float form on
    //         real inputs, or "double then cast" would be untestable.  Deterministic sample; the count
    //         is reported so a vacuous sample set is visible, and zero differences fails the test.
    {
        long long differ = 0;
        const long long N = 1000000;
        for (long long k = 0; k < N; ++k) {
            const float v = unif(-30.0f, 30.0f);
            const float got = strata::kernels::silu_f32(v);
            const float flt = (float) (v / (1.0f + expf(-v)));
            if (std::memcmp(&got, &flt, sizeof got) != 0) ++differ;
        }
        std::printf("  silu double vs float form over %lld samples: %lld differ in the last bits%s\n", N, differ,
                    differ ? "" : "   <-- VACUOUS, widen the sample");
        if (differ == 0) ++fail;
    }

    std::printf("\ngdn_conv_fuse_test %s\n", fail ? "FAILED" : "OK");
    return fail ? 1 : 0;
}