// models/glimmer/kernels/cpu_slice.cpp - GL0.8's CPU slice: the host's share of a dense FFN.
//
// One body (cpu_slice_body.inc) is compiled once a tier - scalar, AVX1, AVX2, AVX-512 - and a CPUID
// check picks the tier this CPU runs, so the tier never changes an answer (DS4's rule).  The weight
// dequant, the q8_1 form and silu are linear_body.inc's (the CPU reference's), shared by every tier.
// The orchestration - the gate/up columns, the SwiGLU, the down's slice - is the same on every tier;
// only the dot's vector width differs.
//
// -ffp-contract=off is set for this target (models/glimmer/CMakeLists.txt), so no tier contracts a
// multiply-add and the scalar tier's `acc += w * x` stays two roundings, like the vectors' mul-then-add.
#include "glimmer/kernels/cpu_slice.hpp"

#include "saguaro/kernels/glimmer_linear_body.inc"

// gl0-4-shared moved the linear body's detail to maya::kernels::detail; the slice's detail:: calls
// stay as the job wrote them.
namespace glimmer::kernels::detail {
using maya::kernels::detail::block_bytes;
using maya::kernels::detail::block_elems;
using maya::kernels::detail::dequant_block;
using maya::kernels::detail::dequant_f16;
using maya::kernels::detail::dequant_f32;
using maya::kernels::detail::dequant_row;
using maya::kernels::detail::Q81Block;
using maya::kernels::detail::q81_expand;
using maya::kernels::detail::quantize_q81_block;
using maya::kernels::detail::silu_f;
}  // namespace glimmer::kernels::detail

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define CSK_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#if defined(__GNUC__) || defined(__clang__)
#define CSK_TARGET(s) __attribute__((target(s)))
#else
#define CSK_TARGET(s)
#endif
#endif

namespace glimmer::kernels {
namespace {

// ---- the one body, once a tier.  Each gets its own namespace; the scalar one is the order the rest
// reproduce, and the one a CPU without any of these runs (so it is built everywhere, intrinsics-free).
#define CSK_NS csk_scalar
#define CSK_ATTR
#define CSK_SCALAR 1
#include "cpu_slice_body.inc"
#ifdef CSK_X86
#define CSK_NS csk_avx1
#define CSK_ATTR CSK_TARGET("avx")
#define CSK_128 1
#include "cpu_slice_body.inc"
#define CSK_NS csk_avx2
#define CSK_ATTR CSK_TARGET("avx2,fma")
#define CSK_256 1
#include "cpu_slice_body.inc"
#define CSK_NS csk_avx512
#define CSK_ATTR CSK_TARGET("avx512f,avx512bw")
#define CSK_512 1
#include "cpu_slice_body.inc"
#endif  // CSK_X86

// ---- which tiers this CPU runs (the DS4 detect, narrowed to the slice's four)
struct SliceCpu {
    bool avx1 = false, avx2 = false, avx512 = false;
};

SliceCpu detect() {
    SliceCpu c;
#ifdef CSK_X86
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
    if (!osxsave || !avx) return c;
#if defined(_MSC_VER)
    const unsigned long long xcr0 = _xgetbv(0);
#else
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
    if ((xcr0 & 0x6) != 0x6) return c;  // the OS saves the YMM state
    c.avx1 = true;
    if (!fma) return c;
    cpuid(7, 0);
    c.avx2 = (r[1] >> 5) & 1u;
    const bool zmm_os = (xcr0 & 0xE6) == 0xE6;
    c.avx512 = c.avx2 && zmm_os && ((r[1] >> 16) & 1u) && ((r[1] >> 30) & 1u);  // F, BW
#endif
    return c;
}

const SliceCpu& slice_cpu() {
    static const SliceCpu c = detect();
    return c;
}

// ---- a row's slice [j0, j1) dequantised to f32.  The element types are one pass; the block types
// walk the blocks the slice covers and keep the elements inside it, so a share that does not land on a
// block boundary still reads the right values (the dequant is linear_body.inc's, block for block).
void dequant_row_range(int type, const uint8_t* w, int64_t j0, int64_t j1, float* out) {
    if (type == 0) {
        detail::dequant_f32(w + (size_t) j0 * 4, out, j1 - j0);
        return;
    }
    if (type == 1) {
        detail::dequant_f16(w + (size_t) j0 * 2, out, j1 - j0);
        return;
    }
    const int64_t be = detail::block_elems(type), bb = detail::block_bytes(type);
    const int64_t b0 = j0 / be, b1 = (j1 + be - 1) / be;
    std::vector<float> blk((size_t) be);
    for (int64_t b = b0; b < b1; ++b) {
        detail::dequant_block(type, w + (size_t) b * bb, blk.data());
        const int64_t lo = std::max(j0, b * be), hi = std::min(j1, (b + 1) * be);
        for (int64_t j = lo; j < hi; ++j) out[(size_t) (j - j0)] = blk[(size_t) (j - b * be)];
    }
}

// `rows` rows of `n` f32 quantised to q8_1 - linear_cpu.cpp's quantize_q8_1's row walk over the same
// detail::quantize_q81_block, kept local so the slice links nothing but the body (in a CUDA / HIP build
// linear_cpu.cpp is not even compiled).
void quantize_q81_rows(const float* x, uint8_t* xq, int64_t n, int64_t rows) {
    if (rows <= 0 || n <= 0 || n % 32 != 0) return;
    const int64_t nb = n / 32;
    detail::Q81Block* out = (detail::Q81Block*) xq;
    for (int64_t r = 0; r < rows; ++r) {
        const float* src = x + (size_t) r * (size_t) n;
        detail::Q81Block* dst = out + (size_t) r * (size_t) nb;
        for (int64_t b = 0; b < nb; ++b) detail::quantize_q81_block(src + b * 32, dst + b);
    }
}

// A q8_1 activation (rows, n) expanded to f32, row-major - linear_cpu.cpp's gemv_q expands a block at
// a time into the same values; doing the whole row at once feeds the f32 dot the same numbers.
void q81_expand_row(const uint8_t* xq, float* out, int64_t n) {
    const int64_t nb = n / 32;
    const detail::Q81Block* col = (const detail::Q81Block*) xq;
    for (int64_t b = 0; b < nb; ++b) detail::q81_expand(col + b, out + (size_t) b * 32);
}

// Run f over [0, count) cut into `threads` equal ranges.  One thread (the default) is the calling
// thread; more are std::threads, each with its own scratch, writing disjoint outputs - so the thread
// count never changes a bit.  The runtime places these threads (NUMA pinning is GL1.2's); the weights
// are read from ordinary host RAM, never pinned.
template <typename F>
void parallel_for(int64_t count, int64_t threads, F&& f) {
    if (threads <= 1 || count <= 1) {
        f(0, count);
        return;
    }
    const int64_t chunk = (count + threads - 1) / threads;
    std::vector<std::thread> ts;
    for (int64_t a = 0; a < count; a += chunk) {
        const int64_t b = std::min(count, a + chunk);
        ts.emplace_back([&, a, b] { f(a, b); });
    }
    for (auto& t : ts) t.join();
}

void require_slice(int type, int64_t n_embd, int64_t n_ff, int64_t j0, int64_t j1, int64_t rows) {
    if (!supported(type))
        throw std::runtime_error("glimmer::kernels: unsupported ggml type " + std::to_string(type));
    if (n_embd < min_n_in(type) || n_embd % 32 != 0)
        throw std::runtime_error("glimmer::kernels: cpu_slice n_embd " + std::to_string(n_embd) +
                                 " invalid for type " + std::to_string(type));
    if (j0 < 0 || j1 <= j0 || j1 > n_ff)
        throw std::runtime_error("glimmer::kernels: cpu_slice share [" + std::to_string(j0) + ", " +
                                 std::to_string(j1) + ") outside [0, " + std::to_string(n_ff) + ")");
    if (rows <= 0)
        throw std::runtime_error("glimmer::kernels: cpu_slice rows " + std::to_string(rows));
}

int resolve_tier(int tier) {
    if (tier != kCpuSliceAuto) {
        if (!ffn_share_tier_ok(tier))
            throw std::runtime_error("glimmer::kernels: cpu_slice tier " + std::to_string(tier) +
                                     " does not run on this CPU");
        return tier;
    }
    const SliceCpu& c = slice_cpu();
#ifdef CSK_X86
    if (c.avx512) return kCpuSliceAvx512;
    if (c.avx2) return kCpuSliceAvx2;
    if (c.avx1) return kCpuSliceAvx1;
#endif
    return kCpuSliceScalar;
}

// ---- the orchestration, one instantiation a tier.  Dot is that tier's eight-accumulator dot.
template <auto Dot>
void run_ffn_share(int type, const uint8_t* gate_w, const uint8_t* up_w, const uint8_t* down_w,
                   const float* x, float* act, float* down_partial, int64_t n_embd, int64_t n_ff,
                   int64_t j0, int64_t j1, int64_t rows, int64_t threads, CpuSliceStats* stats) {
    const int64_t share = j1 - j0;
    const std::size_t wr_gu = weight_bytes(type, n_embd, 1);
    const std::size_t wr_dn = weight_bytes(type, n_ff, 1);

    std::vector<float> act_local;
    float* actp = act;
    if (actp == nullptr) {
        act_local.resize((size_t) rows * (size_t) share);
        actp = act_local.data();
    }

    // gate/up columns + the SwiGLU.  A column j dequantises its gate and up rows once and reads them
    // against every conversation row; act is written column by column, so each thread owns its columns.
    parallel_for(share, threads, [&](int64_t ja, int64_t jb) {
        std::vector<float> wrow((size_t) n_embd), gcol((size_t) rows), ucol((size_t) rows);
        for (int64_t j = j0 + ja; j < j0 + jb; ++j) {
            const int64_t jj = j - j0;
            detail::dequant_row(type, gate_w + (size_t) j * wr_gu, wrow.data(), n_embd);
            for (int64_t i = 0; i < rows; ++i)
                gcol[(size_t) i] = (float) Dot(wrow.data(), x + (size_t) i * (size_t) n_embd, n_embd);
            detail::dequant_row(type, up_w + (size_t) j * wr_gu, wrow.data(), n_embd);
            for (int64_t i = 0; i < rows; ++i)
                ucol[(size_t) i] = (float) Dot(wrow.data(), x + (size_t) i * (size_t) n_embd, n_embd);
            for (int64_t i = 0; i < rows; ++i)
                actp[(size_t) i * (size_t) share + (size_t) jj] =
                    detail::silu_f(gcol[(size_t) i]) * ucol[(size_t) i];
        }
    });

    // the down's slice.  Each output row dequantises its own slice of down_w once and reads it against
    // every conversation row's act; the rows are disjoint, so the threads never share an output.
    parallel_for(n_embd, threads, [&](int64_t ka, int64_t kb) {
        std::vector<float> wslice((size_t) share);
        for (int64_t k = ka; k < kb; ++k) {
            dequant_row_range(type, down_w + (size_t) k * wr_dn, j0, j1, wslice.data());
            for (int64_t i = 0; i < rows; ++i)
                down_partial[(size_t) i * (size_t) n_embd + (size_t) k] =
                    (float) Dot(wslice.data(), actp + (size_t) i * (size_t) share, share);
        }
    });

    if (stats != nullptr) stats->macs = 3 * share * n_embd * rows;
}

// The q8_1 share: the activation is expanded to f32 for the gate/up, the SwiGLU's act is quantised to
// actq (the form the card's down of the CPU's act would read), and the down reads that quantised act -
// so the share carries the same q8_1 error the real run does.
template <auto Dot>
void run_ffn_share_q(int type, const uint8_t* gate_w, const uint8_t* up_w, const uint8_t* down_w,
                     const uint8_t* xq, uint8_t* actq, float* down_partial, int64_t n_embd, int64_t n_ff,
                     int64_t j0, int64_t j1, int64_t rows, int64_t threads, CpuSliceStats* stats) {
    const int64_t share = j1 - j0;
    const std::size_t wr_gu = weight_bytes(type, n_embd, 1);
    const std::size_t wr_dn = weight_bytes(type, n_ff, 1);

    std::vector<float> xf((size_t) rows * (size_t) n_embd);
    for (int64_t i = 0; i < rows; ++i)
        q81_expand_row(xq + (size_t) i * q8_1_row_bytes(n_embd), xf.data() + (size_t) i * (size_t) n_embd,
                       n_embd);

    std::vector<float> actf((size_t) rows * (size_t) share);
    parallel_for(share, threads, [&](int64_t ja, int64_t jb) {
        std::vector<float> wrow((size_t) n_embd), gcol((size_t) rows), ucol((size_t) rows);
        for (int64_t j = j0 + ja; j < j0 + jb; ++j) {
            const int64_t jj = j - j0;
            detail::dequant_row(type, gate_w + (size_t) j * wr_gu, wrow.data(), n_embd);
            for (int64_t i = 0; i < rows; ++i)
                gcol[(size_t) i] = (float) Dot(wrow.data(), xf.data() + (size_t) i * (size_t) n_embd,
                                               n_embd);
            detail::dequant_row(type, up_w + (size_t) j * wr_gu, wrow.data(), n_embd);
            for (int64_t i = 0; i < rows; ++i)
                ucol[(size_t) i] = (float) Dot(wrow.data(), xf.data() + (size_t) i * (size_t) n_embd,
                                               n_embd);
            for (int64_t i = 0; i < rows; ++i)
                actf[(size_t) i * (size_t) share + (size_t) jj] =
                    detail::silu_f(gcol[(size_t) i]) * ucol[(size_t) i];
        }
    });

    // the down reads the quantised act when the caller wants actq (the real run's form), else the f32 act
    std::vector<float> down_act;
    const float* down_in = actf.data();
    if (actq != nullptr) {
        quantize_q81_rows(actf.data(), actq, share, rows);
        down_act.resize((size_t) rows * (size_t) share);
        for (int64_t i = 0; i < rows; ++i)
            q81_expand_row(actq + (size_t) i * q8_1_row_bytes(share),
                           down_act.data() + (size_t) i * (size_t) share, share);
        down_in = down_act.data();
    }

    parallel_for(n_embd, threads, [&](int64_t ka, int64_t kb) {
        std::vector<float> wslice((size_t) share);
        for (int64_t k = ka; k < kb; ++k) {
            dequant_row_range(type, down_w + (size_t) k * wr_dn, j0, j1, wslice.data());
            for (int64_t i = 0; i < rows; ++i)
                down_partial[(size_t) i * (size_t) n_embd + (size_t) k] =
                    (float) Dot(wslice.data(), down_in + (size_t) i * (size_t) share, share);
        }
    });

    if (stats != nullptr) stats->macs = 3 * share * n_embd * rows;
}

}  // namespace

bool ffn_share_tier_ok(int tier) {
    switch (tier) {
        case kCpuSliceScalar:
            return true;
        case kCpuSliceAvx1:
#ifdef CSK_X86
            return slice_cpu().avx1;
#else
            return false;
#endif
        case kCpuSliceAvx2:
#ifdef CSK_X86
            return slice_cpu().avx2;
#else
            return false;
#endif
        case kCpuSliceAvx512:
#ifdef CSK_X86
            return slice_cpu().avx512;
#else
            return false;
#endif
        default:
            return false;
    }
}

int ffn_share_best_tier() { return resolve_tier(kCpuSliceAuto); }

void ffn_share(int type, const void* gate_w, const void* up_w, const void* down_w, const float* x,
               float* act, float* down_partial, int64_t n_embd, int64_t n_ff, int64_t j0, int64_t j1,
               int64_t rows, int64_t threads, CpuSliceStats* stats, int tier) {
    require_slice(type, n_embd, n_ff, j0, j1, rows);
    const int t = resolve_tier(tier);
    const uint8_t* gw = (const uint8_t*) gate_w;
    const uint8_t* uw = (const uint8_t*) up_w;
    const uint8_t* dw = (const uint8_t*) down_w;
    const auto t0 = std::chrono::steady_clock::now();
#ifdef CSK_X86
    switch (t) {
        case kCpuSliceAvx512:
            run_ffn_share<csk_avx512::dot>(type, gw, uw, dw, x, act, down_partial, n_embd, n_ff, j0, j1,
                                           rows, threads, stats);
            break;
        case kCpuSliceAvx2:
            run_ffn_share<csk_avx2::dot>(type, gw, uw, dw, x, act, down_partial, n_embd, n_ff, j0, j1,
                                         rows, threads, stats);
            break;
        case kCpuSliceAvx1:
            run_ffn_share<csk_avx1::dot>(type, gw, uw, dw, x, act, down_partial, n_embd, n_ff, j0, j1,
                                         rows, threads, stats);
            break;
        default:
            run_ffn_share<csk_scalar::dot>(type, gw, uw, dw, x, act, down_partial, n_embd, n_ff, j0, j1,
                                           rows, threads, stats);
            break;
    }
#else
    run_ffn_share<csk_scalar::dot>(type, gw, uw, dw, x, act, down_partial, n_embd, n_ff, j0, j1, rows,
                                   threads, stats);
#endif
    if (stats != nullptr) {
        const auto t1 = std::chrono::steady_clock::now();
        stats->ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
}

void ffn_share_q(int type, const void* gate_w, const void* up_w, const void* down_w, const void* xq,
                 void* actq, float* down_partial, int64_t n_embd, int64_t n_ff, int64_t j0, int64_t j1,
                 int64_t rows, int64_t threads, CpuSliceStats* stats, int tier) {
    require_slice(type, n_embd, n_ff, j0, j1, rows);
    // actq's q8_1 blocks are 32 values, so a share that is not a multiple of 32 cannot be quantised into
    // it (quantize_q81_rows would skip it and the down would read untouched memory).  The share is the
    // planner's, so the constraint is refused here rather than handled silently; without actq the down
    // reads the f32 act and any share works (the dequant clamps its block bounds).
    if (actq != nullptr && (j1 - j0) % 32 != 0)
        throw std::runtime_error("glimmer::kernels: cpu_slice_q actq needs a share that is a multiple of 32, got " +
                                 std::to_string(j1 - j0));
    const int t = resolve_tier(tier);
    const uint8_t* gw = (const uint8_t*) gate_w;
    const uint8_t* uw = (const uint8_t*) up_w;
    const uint8_t* dw = (const uint8_t*) down_w;
    const uint8_t* xqp = (const uint8_t*) xq;
    uint8_t* aqp = (uint8_t*) actq;
    const auto t0 = std::chrono::steady_clock::now();
#ifdef CSK_X86
    switch (t) {
        case kCpuSliceAvx512:
            run_ffn_share_q<csk_avx512::dot>(type, gw, uw, dw, xqp, aqp, down_partial, n_embd, n_ff, j0,
                                             j1, rows, threads, stats);
            break;
        case kCpuSliceAvx2:
            run_ffn_share_q<csk_avx2::dot>(type, gw, uw, dw, xqp, aqp, down_partial, n_embd, n_ff, j0,
                                           j1, rows, threads, stats);
            break;
        case kCpuSliceAvx1:
            run_ffn_share_q<csk_avx1::dot>(type, gw, uw, dw, xqp, aqp, down_partial, n_embd, n_ff, j0,
                                           j1, rows, threads, stats);
            break;
        default:
            run_ffn_share_q<csk_scalar::dot>(type, gw, uw, dw, xqp, aqp, down_partial, n_embd, n_ff, j0,
                                             j1, rows, threads, stats);
            break;
    }
#else
    run_ffn_share_q<csk_scalar::dot>(type, gw, uw, dw, xqp, aqp, down_partial, n_embd, n_ff, j0, j1,
                                     rows, threads, stats);
#endif
    if (stats != nullptr) {
        const auto t1 = std::chrono::steady_clock::now();
        stats->ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
}

}  // namespace glimmer::kernels