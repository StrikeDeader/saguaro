// models/nemochonk/moe/moe_cpu_lane.cpp - the CPU lane (moe_cpu_lane.hpp): the tier detection, the
// scalar reference's MXFP4 row dots, the shared finish (the core's f32 steps, one baseline function no
// tier re-contracts), the IQ rows (the core's qrow_dot on every tier) and the dispatch.  The MXFP4 int
// dots are moe/moe_lane_kern.inc's, one body per x86 tier (DS4's ds4_mx_kern.inc pattern).
#include "nemochonk/moe/moe_cpu_lane.hpp"

#include "nemochonk/moe/moe.hpp"

#include <stdexcept>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define NL_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

// a function's instruction set (GCC / Clang, clang-cl too; MSVC compiles any intrinsic as it is): the
// file is built for the baseline x86-64, and each tier's code runs only where detect() says it can
#if defined(NL_X86) && (defined(__GNUC__) || defined(__clang__))
#define NL_TARGET(s) __attribute__((target(s)))
#else
#define NL_TARGET(s)
#endif

namespace nemochonk::moe::lane {
namespace {

constexpr int kBlockBytes = 17;

#if defined(__GNUC__) || defined(__clang__)
#define NL_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define NL_NOINLINE __declspec(noinline)
#else
#define NL_NOINLINE
#endif

// ---- the shared finish: the core's f32 steps in ONE baseline function (no target attribute, noinline:
// no tier's FMA-enabled body re-contracts it, and every tier gets the same bits)

// MXFP4: moe.hpp's wblock32 + qrow_dot's loop op for op - (float)D * (ad * ws) in f32, summed in f32
// in block order; D the tiers' exact int dots, ws the block's E8M0 scale; relu the core's relu2_one
NL_NOINLINE float finish_mx(const int32_t* D, int nb, const float* ad, const uint8_t* row, bool relu, float clamp) {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float ws = e8m0_half(row[(size_t) b * kBlockBytes]);
        acc += (float) D[b] * (ad[b] * ws);
    }
    if (relu) relu2_one(acc, &acc, clamp);
    return acc;
}

// ---- the scalar reference's MXFP4 row dots (moe_lane_kern.inc's row<N>): the core's wcode32 decode
// and an exact int dot - every tier gives the same ints, so the same bits (the test's check)
template <int N>
void row_mx_scalar(const uint8_t* p, int nb, const int8_t* const* ac, int32_t* D) {
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = p + (size_t) b * kBlockBytes;
        int8_t c[32];
        for (int j = 0; j < 16; ++j) {
            c[j] = kvalues_fp4[blk[1 + j] & 15];
            c[j + 16] = kvalues_fp4[blk[1 + j] >> 4];
        }
        for (int i = 0; i < N; ++i) {
            const int8_t* x = ac[i] + 32 * b;
            int dot = 0;
            for (int j = 0; j < 32; ++j) dot += (int) c[j] * (int) x[j];
            D[(size_t) i * nb + b] = dot;
        }
    }
}

// ---- which tiers this CPU runs (DS4's ds4_gguf_cpu.cpp's detect(), without the VNNI / measurement
// parts: the lane's tiers are integer-only and the pick below is deterministic)
struct Cpu {
    bool avx1 = false, avx2 = false, avx512 = false;
};
Cpu detect() {
    Cpu c;
#if defined(NL_X86)
    unsigned r[4] = {0, 0, 0, 0};
    auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
        int x[4];
        __cpuidex(x, (int) leaf, (int) sub);
        for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
        __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
    };
    cpuid(0, 0);
    if (r[0] < 7) return c;
    cpuid(1, 0);
    const bool fma = (r[2] >> 12) & 1u, osxsave = (r[2] >> 27) & 1u, avx = (r[2] >> 28) & 1u;
    const bool ssse3 = (r[2] >> 9) & 1u;
    if (!osxsave || !avx) return c;
#if defined(_MSC_VER)
    const unsigned long long xcr0 = _xgetbv(0);
#else
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
    if ((xcr0 & 0x6) != 0x6) return c;   // the OS saves the YMM state
    c.avx1 = ssse3;
    if (!fma) return c;
    cpuid(7, 0);
    const unsigned b7 = r[1];
    c.avx2 = (b7 >> 5) & 1u;
    const bool zmm_os = (xcr0 & 0xE6) == 0xE6;
    c.avx512 = c.avx2 && zmm_os && ((b7 >> 16) & 1u) && ((b7 >> 30) & 1u);   // F, BW
#endif
    return c;
}
const Cpu& cpu() {
    static const Cpu c = detect();
    return c;
}

#if defined(NL_X86)
#define NL_NS nl_avx1
#define NL_ATTR NL_TARGET("avx")
#define NL_128 1
#include "moe_lane_kern.inc"
#define NL_NS nl_avx2
#define NL_ATTR NL_TARGET("avx2")
#define NL_256 1
#include "moe_lane_kern.inc"
#define NL_NS nl_avx512
#define NL_ATTR NL_TARGET("avx512f,avx512bw")
#define NL_512 1
#include "moe_lane_kern.inc"
#endif

// ---- the dispatch

template <int N>
void mx_row(const uint8_t* p, int nb, const int8_t* const* ac, int32_t* D, int t) {
#if defined(NL_X86)
    switch (t) {
        case kAvx512: return nl_avx512::row<N>(p, nb, ac, D);
        case kAvx2: return nl_avx2::row<N>(p, nb, ac, D);
        case kAvx1: return nl_avx1::row<N>(p, nb, ac, D);
        default: break;
    }
#endif
    (void) t;
    row_mx_scalar<N>(p, nb, ac, D);
}

template <int N>
void mx_rows_n(const uint8_t* wrow, size_t rb, int nb, int r0, int r1, const int8_t* const* ac,
               const float* const* ad, int t, float* const* y, bool relu, float clamp, int32_t* D) {
    for (int r = r0; r < r1; ++r) {
        const uint8_t* p = wrow + (size_t) r * rb;
        mx_row<N>(p, nb, ac, D, t);
        for (int i = 0; i < N; ++i) y[i][r - r0] = finish_mx(D + (size_t) i * nb, nb, ad[i], p, relu, clamp);
    }
}

void guard(int t, uint32_t wt, size_t in, size_t out, int nt, int r0, int r1) {
    if (t < 0 || t >= kTiers) throw std::runtime_error("nemochonk cpu lane: bad tier");
    if (wt != kTypeMXFP4 && !act_q8_K(wt))   // MXFP4, and every Q8_K-activation K-quant / IQ type (N1.3)
        throw std::runtime_error("nemochonk cpu lane: the expert type is the CPU core's (F32 / F16 / BF16 / Q8_0)");
    if (in == 0 || out == 0) throw std::runtime_error("nemochonk cpu lane: empty geometry");
    if (wt == kTypeMXFP4 ? in % 32 != 0 : in % 256 != 0)
        throw std::runtime_error("nemochonk cpu lane: the contraction must be a multiple of the block");
    if (nt < 1 || nt > kMaxN) throw std::runtime_error("nemochonk cpu lane: nt out of range");
    if (r0 < 0 || r0 > r1 || (size_t) r1 > out) throw std::runtime_error("nemochonk cpu lane: row range");
}

void rows_tier(int t, uint32_t wt, const uint8_t* wrow, size_t in, size_t out, const int8_t* const* ac,
               const float* const* ad, int nt, float* const* y, bool relu, float clamp, int r0, int r1) {
    guard(t, wt, in, out, nt, r0, r1);
    if (!tier_ok(t)) t = kScalar;   // (the bits are the same either way)
    const size_t rb = row_bytes(wt, in);
    if (act_q8_K(wt)) {   // the K-quants / IQ types: the core's qrow_dot on every tier, vector rows a follow-up
        for (int r = r0; r < r1; ++r) {
            const uint8_t* p = wrow + (size_t) r * rb;
            for (int i = 0; i < nt; ++i) {
                float acc = qrow_dot(wt, p, in, ac[i], ad[i]);
                if (relu) relu2_one(acc, &acc, clamp);
                y[i][r - r0] = acc;
            }
        }
        return;
    }
    const int nb = (int) (in / 32);
    int32_t Dstack[8 * 256];
    std::vector<int32_t> Dheap;
    int32_t* Dp = Dstack;
    if ((size_t) nt * (size_t) nb > sizeof Dstack / sizeof Dstack[0]) {
        Dheap.resize((size_t) nt * (size_t) nb);
        Dp = Dheap.data();
    }
    switch (nt) {
        case 1: mx_rows_n<1>(wrow, rb, nb, r0, r1, ac, ad, t, y, relu, clamp, Dp); break;
        case 2: mx_rows_n<2>(wrow, rb, nb, r0, r1, ac, ad, t, y, relu, clamp, Dp); break;
        case 3: mx_rows_n<3>(wrow, rb, nb, r0, r1, ac, ad, t, y, relu, clamp, Dp); break;
        case 4: mx_rows_n<4>(wrow, rb, nb, r0, r1, ac, ad, t, y, relu, clamp, Dp); break;
        case 5: mx_rows_n<5>(wrow, rb, nb, r0, r1, ac, ad, t, y, relu, clamp, Dp); break;
        case 6: mx_rows_n<6>(wrow, rb, nb, r0, r1, ac, ad, t, y, relu, clamp, Dp); break;
        case 7: mx_rows_n<7>(wrow, rb, nb, r0, r1, ac, ad, t, y, relu, clamp, Dp); break;
        default: mx_rows_n<8>(wrow, rb, nb, r0, r1, ac, ad, t, y, relu, clamp, Dp); break;
    }
}

}  // namespace

bool tier_ok(int t) {
    switch (t) {
        case kScalar: return true;
        case kAvx1: return cpu().avx1;
        case kAvx2: return cpu().avx2;
        case kAvx512: return cpu().avx512;
        default: return false;
    }
}
const char* tier_name(int t) {
    switch (t) {
        case kScalar: return "scalar";
        case kAvx1: return "avx1";
        case kAvx2: return "avx2";
        case kAvx512: return "avx512";
        default: return "?";
    }
}
int tier() {
    static const int t = []() -> int {
        for (int c : {kAvx512, kAvx2, kAvx1})
            if (tier_ok(c)) return c;
        return kScalar;
    }();
    return t;
}

void up_tier(int t, uint32_t wt, const uint8_t* wrow, size_t in, size_t out, const int8_t* const* ac,
             const float* const* ad, int nt, float* const* y, float clamp, int r0, int r1) {
    rows_tier(t, wt, wrow, in, out, ac, ad, nt, y, true, clamp, r0, r1);
}
void down_tier(int t, uint32_t wt, const uint8_t* wrow, size_t in, size_t out, const int8_t* const* ac,
               const float* const* ad, int nt, float* const* y, int r0, int r1) {
    rows_tier(t, wt, wrow, in, out, ac, ad, nt, y, false, 0.0f, r0, r1);
}

}  // namespace nemochonk::moe::lane