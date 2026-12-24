// tests/core/df2_head_q4_test.cpp - SAGUARO_DF2_HEAD_Q4's re-quant, the CPU reference against ggml's, byte for
// byte: include/saguaro_qfn/kernels/df2_head_q4.hpp (the very functions the DFlash2 kernel in src/kernels/cuda/dflash2.cu
// runs on the device, host and device from one source) vs ggml's quantize_row_q4_0_ref over random rows, and
// dequantize_row_q8_0 / dequantize_row_q6_K + quantize_row_q4_0_ref end to end over random and structured blocks.
// No GPU, no model.
//
// The translation unit is compiled -ffp-contract=off (engines/qfn/CMakeLists.txt), so the reference's x*id + 8.5
// stays the two roundings ggml's source has - as is ggml's own compiled reference on this build host, which has no
// FMA to contract them into.  On an FMA host ggml's -march=native reference may fuse the pair into one
// (GCC 14 does, checked), and a byte comparison against it would differ at a boundary value: the test names that
// cause instead of leaving a bare byte offset (it re-runs the mismatching block with the multiply fused).  The
// device kernel never contracts (__fmul_rn / __fadd_rn), so what it writes is always the strict pair's bits.
#include "saguaro_qfn/kernels/df2_head_q4.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

// ggml-quants.h (ggml-base, private): the scalar references, declared here the way q8k_quant_parity.cpp declares
// quantize_row_q8_K_ref (the block pointers as void*; the bytes are all this reads and compares).
extern "C" void quantize_row_q4_0_ref(const float* x, void* y, int64_t k);
extern "C" void dequantize_row_q8_0(const void* x, float* y, int64_t k);
extern "C" void dequantize_row_q6_K(const void* x, float* y, int64_t k);

namespace {

using strata::kernels::df2_q4_block;
using strata::kernels::df2_quant_q4_0_block;
using strata::kernels::df2_dq_q8_0_block;
using strata::kernels::df2_dq_q6_k_group;

// The same block with the multiply and the add fused into one rounding - what ggml's reference compiles to where
// the host has FMA.  Only the mismatch diagnosis below runs it.
void fma_quant_q4_0_block(const float* x, df2_q4_block* y) {
    float amax = 0.0f, max = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float v = x[j];
        const float a = std::fabs(v);
        if (amax < a) {
            amax = a;
            max = v;
        }
    }
    const float d = max / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    y->d = strata::kernels::f16_from_f32(d);
    for (int j = 0; j < 16; ++j) {
        const int q0 = (int) std::fma(x[j], id, 8.5f);
        const int q1 = (int) std::fma(x[j + 16], id, 8.5f);
        y->qs[j] = (uint8_t) ((q0 < 0 ? 0 : (q0 > 15 ? 15 : q0)) | ((q1 < 0 ? 0 : (q1 > 15 ? 15 : q1)) << 4));
    }
}

std::mt19937 g_rng(20261206);

// A random finite fp16 pattern (an inf/NaN d would make a de-quantized row non-finite, and the reference's code
// cast is undefined on those - the head's scales are finite, and so are the blocks below).
uint16_t finite_f16() {
    for (;;) {
        const uint16_t d = (uint16_t) (g_rng() & 0xFFFFu);
        if (((d >> 10) & 0x1Fu) != 0x1Fu) return d;
    }
}

// Random float rows, the cases q8k_quant_parity.cpp uses, minus its NaN and inf ones (a Q4_0 block's code is a
// truncation of x/d + 8.5 that ggml's reference casts to int8 - undefined for a non-finite x; a head row is
// finite).  n is a multiple of 32.
std::vector<std::vector<float>> cases(int n) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(-100.f, 100.f);
    std::vector<std::vector<float>> c;
    auto add = [&](auto fill) {
        std::vector<float> x((size_t) n);
        for (int j = 0; j < n; ++j) x[(size_t) j] = fill(j);
        c.push_back(std::move(x));
    };
    add([&](int) { return nd(g_rng); });
    add([&](int) { return nd(g_rng) * 1e-3f; });
    add([&](int) { return nd(g_rng) * 1e4f; });
    add([&](int) { return ud(g_rng); });
    add([&](int) { return 0.f; });                                          // every block zero: d = -0, codes 8
    add([&](int j) { return j % 64 < 32 ? nd(g_rng) : 0.f; });              // zero blocks between random ones
    add([&](int j) { return j % 32 == 5 ? nd(g_rng) : 0.f; });              // one value per block
    add([&](int j) {                                                         // the largest magnitude twice, the
        const int k = j % 32;                                                // FIRST one's sign wins (ggml's scan)
        return k == 3 ? 5.f : k == 20 ? -5.f : nd(g_rng);
    });
    add([&](int j) {                                                         // ... and the other order
        const int k = j % 32;
        return k == 3 ? -5.f : k == 20 ? 5.f : nd(g_rng);
    });
    add([&](int j) { return j % 32 == 9 ? 3e38f : nd(g_rng); });            // extremes beside ordinary values:
    add([&](int j) { return j % 32 == 9 ? -3e38f : nd(g_rng) * 1e30f; });   // d overflows fp16 to +-inf, as ggml's
    add([&](int j) { return nd(g_rng) * 1e-40f; });                         // denormals
    add([&](int j) { return 1.5f; });                                        // one value everywhere: every code 0
    add([&](int j) { return -2.25f; });
    add([&](int j) { return (float) ((j % 255) - 127) / 127.f; });          // the grid itself, and its ties
    add([&](int j) { return ((float) ((j * 37) % 509) - 254.f) / 508.f; });
    return c;
}

int g_failures = 0, g_checked = 0;

// one block: mine vs ggml's 18 bytes; on a difference, name the cause (an FMA host's contracted ggml reference,
// or a real mismatch with the first differing byte)
void same_block(const char* tag, int64_t b, const float* x, const df2_q4_block& mine, const uint8_t* gg) {
    ++g_checked;
    if (std::memcmp(&mine, gg, 18) == 0) return;
    ++g_failures;
    df2_q4_block fused;
    fma_quant_q4_0_block(x, &fused);
    if (std::memcmp(&fused, gg, 18) == 0) {
        std::printf("  %s block %lld: ggml's compiled reference fused x*id + 8.5 into an FMA here (an FMA host "
                    "contracting its -march=native build); the strict kernel keeps the two roundings ggml's source "
                    "has - rebuild ggml without GGML_NATIVE (SAGUARO_PORTABLE) to pin it here\n",
                    tag, (long long) b);
    } else {
        size_t at = 0;
        while (at < 18 && ((const uint8_t*) &mine)[at] == gg[at]) ++at;
        std::printf("  %s block %lld: MISMATCH at byte %zu of 18 (input's first values %a %a)\n", tag, (long long) b, at,
                    (double) x[0], (double) x[1]);
    }
}

void quantize_stage() {
    for (const int n : {32, 256, 2560, 8192}) {
        const auto cs = cases(n);
        for (size_t ci = 0; ci < cs.size(); ++ci) {
            const std::vector<float>& x = cs[ci];
            const int64_t nb = n / 32;
            std::vector<uint8_t> gg((size_t) nb * 18, 0xAB);
            quantize_row_q4_0_ref(x.data(), gg.data(), n);
            char tag[64];
            std::snprintf(tag, sizeof tag, "quantize n=%d case %zu", n, ci);
            for (int64_t b = 0; b < nb; ++b) {
                df2_q4_block mine;
                df2_quant_q4_0_block(x.data() + (size_t) b * 32, &mine);
                same_block(tag, b, x.data() + (size_t) b * 32, mine, gg.data() + (size_t) b * 18);
            }
        }
    }
}

// The structured fp16 scales the random-byte blocks below also carry now and then: zero, -zero, the subnormal
// ends, the normal ends, +-the largest finite.
const uint16_t kDs[] = {0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x7BFF, 0xFBFF, 0x8001};

void q8_0_end_to_end() {
    const int kBlocks = 4096;
    std::vector<uint8_t> blocks((size_t) kBlocks * 34);
    for (int b = 0; b < kBlocks; ++b) {
        uint8_t* blk = blocks.data() + (size_t) b * 34;
        for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t) (g_rng() & 0xFF);       // every int8 code
        const uint16_t d = b % 256 == 0 ? kDs[(b / 256) % (sizeof kDs / sizeof kDs[0])] : finite_f16();
        blk[0] = (uint8_t) (d & 0xFF);
        blk[1] = (uint8_t) (d >> 8);
        if (b % 512 == 7) std::memset(blk + 2, b % 1024 == 7 ? 0x80 : 0x7F, 32);    // the extreme codes, -128 / 127
    }
    std::vector<float> want((size_t) kBlocks * 32), got((size_t) kBlocks * 32);
    dequantize_row_q8_0(blocks.data(), want.data(), (int64_t) want.size());
    std::vector<uint8_t> gg((size_t) kBlocks * 18, 0xAB);
    quantize_row_q4_0_ref(want.data(), gg.data(), (int64_t) want.size());
    size_t dq_bad = 0;
    for (int b = 0; b < kBlocks; ++b) {
        float x[32];
        df2_dq_q8_0_block(blocks.data() + (size_t) b * 34, x);
        if (std::memcmp(x, want.data() + (size_t) b * 32, 32 * sizeof(float)) != 0) ++dq_bad;
        df2_q4_block mine;
        df2_quant_q4_0_block(x, &mine);
        same_block("q8_0 end-to-end", b, x, mine, gg.data() + (size_t) b * 18);
    }
    if (dq_bad) {
        ++g_failures;
        std::printf("  q8_0 de-quant: %zu of %d blocks differ from ggml's dequantize_row_q8_0\n", dq_bad, kBlocks);
    }
}

void q6_k_end_to_end() {
    const int kSupers = 512;                                    // 512 superblocks = 4096 groups of 32 values
    std::vector<uint8_t> blocks((size_t) kSupers * 210);
    for (int s = 0; s < kSupers; ++s) {
        uint8_t* blk = blocks.data() + (size_t) s * 210;
        for (int j = 0; j < 128; ++j) blk[j] = (uint8_t) (g_rng() & 0xFF);          // ql: every 4-bit pair
        for (int j = 0; j < 64; ++j) blk[128 + j] = (uint8_t) (g_rng() & 0xFF);     // qh: every 2-bit pair
        for (int j = 0; j < 16; ++j) blk[192 + j] = (uint8_t) (g_rng() & 0xFF);     // the int8 scales
        const uint16_t d = s % 64 == 0 ? kDs[(s / 64) % (sizeof kDs / sizeof kDs[0])] : finite_f16();
        blk[208] = (uint8_t) (d & 0xFF);
        blk[209] = (uint8_t) (d >> 8);
        if (s % 128 == 5) {                                                            // the extreme codes: 0 and 63
            const uint8_t fill = (uint8_t) (s % 256 == 5 ? 0xFF : 0x00);
            std::memset(blk, fill, 128);
            std::memset(blk + 128, fill, 64);
        }
    }
    std::vector<float> want((size_t) kSupers * 256);
    dequantize_row_q6_K(blocks.data(), want.data(), (int64_t) want.size());
    std::vector<uint8_t> gg((size_t) kSupers * 8 * 18, 0xAB);
    quantize_row_q4_0_ref(want.data(), gg.data(), (int64_t) want.size());
    size_t dq_bad = 0;
    for (int g = 0; g < kSupers * 8; ++g) {
        float x[32];
        df2_dq_q6_k_group(blocks.data() + (size_t) (g / 8) * 210, g % 8, x);
        if (std::memcmp(x, want.data() + (size_t) g * 32, 32 * sizeof(float)) != 0) ++dq_bad;
        df2_q4_block mine;
        df2_quant_q4_0_block(x, &mine);
        same_block("q6_k end-to-end", g, x, mine, gg.data() + (size_t) g * 18);
    }
    if (dq_bad) {
        ++g_failures;
        std::printf("  q6_k de-quant: %zu of %d groups differ from ggml's dequantize_row_q6_K\n", dq_bad, kSupers * 8);
    }
}

}  // namespace

int main() {
    quantize_stage();
    q8_0_end_to_end();
    q6_k_end_to_end();
    std::printf("df2_head_q4_test: %d blocks, quantize stage + Q8_0 + Q6_K end to end vs ggml: %s\n", g_checked,
                g_failures ? "FAILED" : "identical");
    return g_failures ? 1 : 0;
}