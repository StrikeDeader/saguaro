// models/nemochonk/moe/moe_cpu_lane.cpp - the CPU lane (moe_cpu_lane.hpp): the tier detection, the
// scalar reference's MXFP4 row dots, the shared finish (the core's f32 steps, one baseline function no
// tier re-contracts), the IQ rows (the core's qrow_dot on every tier) and the dispatch.  The MXFP4 int
// dots are moe/moe_lane_kern.inc's, one body per x86 tier (DS4's ds4_mx_kern.inc pattern).
#include "nemochonk/moe/moe_cpu_lane.hpp"

#include "nemochonk/moe/moe.hpp"

#include <cstdio>
#include <cstdlib>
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

// the QFN vector rows' declarations (file scope: their strata::kernels::cpu namespace must not nest
// inside the lane's anonymous namespace below)
#if defined(NL_X86) && (defined(__GNUC__) || defined(__clang__))
#define NL_VECTOR 1
#include "saguaro_qfn/kernels/cpu/iq_avx2.hpp"
#include "saguaro_qfn/kernels/cpu/iq_avx512.hpp"
#include "saguaro_qfn/kernels/cpu/kq_avx1.hpp"
#include "saguaro_qfn/kernels/cpu/kq_avx2.hpp"
#endif

// kq_avx1.cpp's h2f reads ggml-cpu.c's f16 table; ggml-cpu is not linked into this library (the lane's
// builds use MAYA_NATIVE_EXPERTS=OFF), so provide it here at file scope (an extern "C" variable inside a
// namespace is not the C symbol), weak (a ggml-cpu link's strong definition wins), and filled once before
// main from moe.hpp's f16_to_f32 - the same conversion, bit for bit
#if defined(NL_VECTOR)
extern "C" __attribute__((weak)) float ggml_table_f32_f16[1 << 16] = {};
namespace {
struct F16TableInit {
    F16TableInit() {
        for (int i = 0; i < (1 << 16); ++i) ggml_table_f32_f16[i] = nemochonk::moe::f16_to_f32((uint16_t) i);
    }
};
static F16TableInit g_f16_table_init;
}  // namespace

// iq_avx2.cpp's iq256_variant() (used by its iq256_rows / iq256_variants entry points, not by the
// lane's iq256_rows_v(0, ...) plain form) reads expert_layout.cpp's two probes.  expert_layout.cpp is
// not compiled into this library (its other entry points pull hadamard / q2_0 / act_quant TUs), so the
// probes live here: iq256_gather_setting is QFN's SAGUARO_IQ256_GATHER read, and cpu_gather_fast_here
// answers no - the plain scalar grid decode, correct on every core (QFN's probe says yes only on
// Alder Lake+ P-cores, where the gathered decode is faster).  Both are weak: expert_layout.cpp
// defines the same two as strong symbols for strata_kernels_cpu, and a link taking both libraries
// must resolve to QFN's, not fail on a duplicate
namespace strata::kernels::cpu {
__attribute__((weak)) int iq256_gather_setting() {
    static const int s = [] {
        const char* v = std::getenv("SAGUARO_IQ256_GATHER");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    return s;
}
__attribute__((weak)) bool cpu_gather_fast_here() { return false; }
}  // namespace strata::kernels::cpu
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

// ---- which tiers this CPU runs (DS4's ds4_gguf_cpu.cpp's detect(), without the measurement parts:
// the pick below is deterministic).  Two gates, because the two tier families do not need the same
// ISA: the MXFP4 tiers (moe_lane_kern.inc, avx / avx2 / avx512f,avx512bw) need only SSSE3 / AVX2 /
// AVX-512F+BW, while the Q8_K vector rows are QFN's TUs, compiled for -mavx2;-mfma;-mf16c (iq_avx2 /
// kq_avx2) and -mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx512vpopcntdq
// (iq_avx512) and use _mm_cvtph_ps (F16C), _mm512_permutexvar_epi16 (VBMI) and _mm512_dpwssd_epi32
// (VNNI) plus 256-bit popcount (VL + VPOPCNTDQ, the latter re-checked by iq512x_supported()).  So
// vec_* is the QFN set: engines/qfn's cpu_avx2_ok() (FMA + F16C + AVX2 + YMM state) and
// cpu_avx512_ok() (F + BW + VL + VNNI + VBMI + ZMM state), plus F16C for iq_avx512.cpp's h2f and
// SSE4.2 + SSSE3 for the AVX1 include / kq_avx1.cpp.  tier_ok() keeps the MXFP4 gate; the Q8_K
// dispatch uses vec_* (vector_tier_for below), so a CPU with F+BW but no VBMI/VNNI falls through
// to AVX2/AVX1 instead of faulting on the first AVX-512 row.
struct Cpu {
    bool avx1 = false, avx2 = false, avx512 = false;
    bool vec_avx1 = false, vec_avx2 = false, vec_avx512 = false;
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
    const bool f16c = (r[2] >> 29) & 1u, ssse3 = (r[2] >> 9) & 1u, sse42 = (r[2] >> 19) & 1u;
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
    c.vec_avx1 = ssse3 && sse42;
    if (!fma) return c;
    cpuid(7, 0);
    const unsigned b7 = r[1], c7 = r[2];
    c.avx2 = (b7 >> 5) & 1u;
    c.vec_avx2 = c.avx2 && f16c;
    const bool zmm_os = (xcr0 & 0xE6) == 0xE6;
    c.avx512 = c.avx2 && zmm_os && ((b7 >> 16) & 1u) && ((b7 >> 30) & 1u);   // F, BW
    c.vec_avx512 = c.avx512 && f16c && ((b7 >> 31) & 1u) && ((c7 >> 11) & 1u) && ((c7 >> 1) & 1u);  // VL, VNNI, VBMI
#endif
    return c;
}
const Cpu& cpu() {
    static const Cpu c = detect();
    return c;
}
bool vector_tier_ok(int t) {
    switch (t) {
        case kScalar: return true;
        case kAvx1: return cpu().vec_avx1;
        case kAvx2: return cpu().vec_avx2;
        case kAvx512: return cpu().vec_avx512;
        default: return false;
    }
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

// ---- the Q8_K-activation vector rows (QFN's kernels, the same files, no second copy): the shared AVX1
// include (include/saguaro/kernels/cpu/iq_avx1_kern.inc, DS4 / GLM's) and engines/qfn's iq_avx2.cpp /
// iq_avx512.cpp / kq_avx2.cpp / kq_avx1.cpp (CMakeLists.txt compiles those TUs into this library, one
// -mavx* level each, as engines/qfn/CMakeLists.txt does for strata_kernels_cpu).  They take ggml's
// block_q8_K activations; the lane's ac / ad are packed into one scratch block_q8_K array per call below
// (bsums derived from the codes, as moe.hpp's wblock256 derives them).  GCC / Clang only: the includes'
// per-function target attributes are GNU/Clang spelling (MSVC takes the scalar rows, as it does the MXFP4
// tiers' baseline)
#if defined(NL_VECTOR)
namespace {
#include "saguaro/kernels/cpu/iq_avx1_kern.inc"
}  // namespace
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

// ---- the Q8_K vector rows' dispatch (NL_VECTOR): which tiers have a QFN kernel for a type, mirroring
// engines/qfn/src/kernels/cpu/native_expert.cpp:57-72's supported() lists (iq512: 16, 17, 18, 21, 22;
// iq256: those plus IQ4_XS 23 - IQ1_S 19 only on Qwen4 builds, so the lane takes the AVX1 rows for it;
// kq256 / kq128: Q4_K 12, Q6_K 14; the AVX1 include: Q2_K 10, Q5_K 13 and the iq formats).  Q3_K (11) has
// no QFN iq / kq kernel in engines/qfn and stays scalar on every tier.  A requested tier with no kernel
// for the type falls through to the next tier down that has one (an AVX-512 CPU's Q2_K rows run the AVX1
// kernel, as DS4's do), and only then to the scalar row
#if defined(NL_VECTOR)
// NEMOCHONK_LANE_VECTOR: off until its KL check on a card has passed (ref/RULES.md:7 - the
// vector rows are not bit-identical to the scalar row; P40 speed is measured, 304 -> 162 ms
// a step, the KL is still owed).  The KL check, on a card, with the lane forced (VRAM
// experts 0, a prompt under 64 tokens so the read goes through the lane, not the stream
// stage), run twice with the switch off (reference, then floor) and once with it on:
//   NEMOCHONK_LANE_VECTOR=0 nemochonk_model_run --pack <GGUF> --tokens <tokens> --devices 0 \
//       --vram-experts 0 --ram-experts -1 --dump-positions <all positions> \
//       --dump-logits scratch/kl_ref.bin --decode 48
//   (same, =1 -> scratch/kl_vec.bin; =0 again -> scratch/kl_floor.bin)
//   /opt/llm/saguaro/.venv/bin/python tools/card_tests/p100_kl.py --ref scratch/kl_ref.bin \
//       --test scratch/kl_vec.bin --floor scratch/kl_floor.bin
// One log line whenever it is on; off (unset / 0) prints nothing.
bool vector_on() {
    static const bool on = [] {
        const char* e = std::getenv("NEMOCHONK_LANE_VECTOR");
        const bool v = e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
        if (v)
            std::fprintf(stderr, "nemochonk: NEMOCHONK_LANE_VECTOR=%s: the Q8_K vector rows are on\n", e);
        return v;
    }();
    return on;
}
bool iq512_vec(uint32_t wt) { return wt == 16 || wt == 17 || wt == 18 || wt == 21 || wt == 22; }
bool iq256_vec(uint32_t wt) { return iq512_vec(wt) || wt == 23; }
bool iq256x_vec(uint32_t wt) { return iq512_vec(wt); }
bool kq256_vec(uint32_t wt) { return wt == 12 || wt == 14; }
bool avx1_vec(uint32_t wt) {
    return wt == 10 || wt == 13 || wt == 16 || wt == 17 || wt == 18 || wt == 19 || wt == 21 || wt == 22 || wt == 23;
}
bool kq128_vec(uint32_t wt, size_t in) { return kq256_vec(wt) && in > 0 && in <= 256 * 32; }
// vector_tier_for() itself is defined at lane scope below (the public declaration in the header):
// it reads the helpers above through the anonymous namespace.
// the vector rows for one call: the activations packed once into block_q8_K blocks, the QFN rows, then the
// relu^2 clamp in the scalar path's order.  QFN's iq / kq rows write out[t][r] for the absolute row r
// (a full `out`-row buffer); the AVX1 include writes out[t][r - r0] (window-relative, y itself)
bool vector_rows(int t, uint32_t wt, const uint8_t* wrow, size_t in, size_t out, const int8_t* const* ac,
                 const float* const* ad, int nt, float* const* y, bool relu, float clamp, int r0, int r1) {
    (void) out;
    if (t == kScalar) return false;
    const int nb = (int) (in / 256);
    const size_t rb = row_bytes(wt, in);
    std::vector<block_q8_K> acts((size_t) nt * (size_t) nb);
    const void* ap[kMaxN];
    // QFN's iq / kq rows write out[t][r] for the absolute row r, so they want a full `out`-row buffer;
    // the lane's y is window-relative (r1 - r0 values).  r0 == 0 needs no copy; otherwise one full-size
    // scratch per call, the window copied back after the kernel
    std::vector<float> full;
    float* const* outp = y;
    float* fp[kMaxN];
    if (r0 != 0) {
        full.resize((size_t) nt * out);
        for (int i = 0; i < nt; ++i) fp[i] = full.data() + (size_t) i * out;
        outp = fp;
    }
    for (int i = 0; i < nt; ++i) {
        ap[i] = &acts[(size_t) i * (size_t) nb];
        for (int b = 0; b < nb; ++b) {
            block_q8_K& blk = acts[(size_t) i * (size_t) nb + (size_t) b];
            blk.d = ad[i][b];
            std::memcpy(blk.qs, ac[i] + 256 * b, 256);
            for (int g = 0; g < 16; ++g) {
                int32_t s = 0;
                for (int l = 0; l < 16; ++l) s += ac[i][256 * b + 16 * g + l];
                blk.bsums[g] = (int16_t) s;
            }
        }
    }
    namespace qfn = ::strata::kernels::cpu;
    if (t == kAvx512) {
        if (qfn::iq512x_supported((int) wt)) qfn::iq512x_rows((int) wt, wrow, rb, (int) in, ap, nt, outp, r0, r1);
        else qfn::iq512_rows((int) wt, wrow, rb, (int) in, ap, nt, outp, r0, r1);
    } else if (t == kAvx2) {
        if (iq256_vec(wt)) {
            if (iq256x_vec(wt)) qfn::iq256x_rows((int) wt, wrow, rb, (int) in, ap, nt, outp, r0, r1);
            else qfn::iq256_rows_v(0, (int) wt, wrow, rb, (int) in, ap, nt, outp, r0, r1);   // plain form (variant 0, no gather/VNNI)
        } else
            qfn::kq256_rows((int) wt, wrow, rb, (int) in, ap, nt, outp, r0, r1);
    } else {
        if (avx1_vec(wt)) avx1::rows((int) wt, wrow, rb, (int) in, ap, nt, y, r0, r1);
        else qfn::kq128_rows((int) wt, wrow, rb, (int) in, ap, nt, outp, r0, r1, false);
    }
    if (r0 != 0 && !(t == kAvx1 && avx1_vec(wt)))   // the AVX1 include wrote y itself
        for (int i = 0; i < nt; ++i)
            for (int r = r0; r < r1; ++r) y[i][r - r0] = fp[i][r];
    if (relu)
        for (int i = 0; i < nt; ++i)
            for (int r = r0; r < r1; ++r) relu2_one(y[i][r - r0], &y[i][r - r0], clamp);
    return true;
}
#endif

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
    if (act_q8_K(wt)) {   // the K-quants / IQ types: QFN's vector rows where a tier has one for the type
        // (NL_VECTOR), else the core's qrow_dot - the scalar row, also the comparison the tests run against
#if defined(NL_VECTOR)
        if (vector_rows(vector_tier_for(t, wt, in), wt, wrow, in, out, ac, ad, nt, y, relu, clamp, r0, r1)) return;
#endif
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

#if defined(NL_VECTOR)
int vector_tier_for(int requested, uint32_t wt, size_t in) {
    if (!vector_on()) return kScalar;
    for (int t = requested; t >= kAvx1; --t) {
        if (!vector_tier_ok(t)) continue;   // the QFN ISA set, not the MXFP4 tier_ok() gate
        if (t == kAvx512 && iq512_vec(wt)) return t;
        if (t == kAvx2 && (iq256_vec(wt) || kq256_vec(wt))) return t;
        if (t == kAvx1 && (avx1_vec(wt) || kq128_vec(wt, in))) return t;
    }
    return kScalar;
}
#else
int vector_tier_for(int, uint32_t, size_t) { return kScalar; }
#endif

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