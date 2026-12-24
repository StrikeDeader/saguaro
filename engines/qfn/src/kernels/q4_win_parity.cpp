// src/kernels/q4_win_parity.cpp - the mode-4 (q4_0) prompt-attention gather's window reader against the shape
// it replaces, bitwise, on the CPU (host-only: no CUDA, no GPU, runs anywhere).
//
// The rewrite (Basalt af804272d's shape, our own code - see q4_win.hpp) replaced, per 18-byte q4_0 block, the
// nine 2-byte __ldg's (the fp16 scale, then the code bytes as sixteen 16-bit pairs) with two aligned uint4
// window loads - the row's pieces B and B + 1, which always cover the block's 18 bytes at the in-window offset
// 2 * B - and a constant-indexed extraction per case.  The claim is that the gather lands on the same 32 codes
// and the same scale bits for every block of every row, so this test runs both shapes over the same rows and
// compares their outputs bit for bit.
//
// WHAT IS CHECKED.  (1) The window covers the block for every B: 18 * B >= 16 * B and 18 * B + 18 <= 16 * B + 32.
// (2) q4_extract<B> against the byte-at-a-time reference - the block's own 18 bytes read straight out of the
// row, which is what the old gather's loads read - over random rows and adversarial ones (all-zero, all-0xFF,
// walking bytes, nibble-alternating).  (3) The whole gather: the old shape (the reference's words through the
// nibble decode) against the new one (the window through q4_extract and the same decode) - the 32 codes and
// the scale's bits equal for every block.  (4) The item mapping the kernel's fetch, switch and decode loop run
// against the old gather's: the same four (K or V, cell, block) items per thread, in the same order, for all
// 128 threads.  What is NOT here: the device's __ldg, the shared-memory stores and the launch details, and the
// kernel-vs-spec question (qsa_prompt_attn_parity carries that on the card, A/B-ing SAGUARO_PA_Q4_PREFETCH;
// this test's baseline is the gather that ships today).

#include "saguaro_qfn/kernels/q4_win.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

using strata::kernels::q4_extract;
using strata::kernels::q4_win;

namespace {

constexpr int HD = 256;
constexpr int BLKS = HD / 32;   // q4_0 blocks per head row
constexpr int ROW = BLKS * 18;  // 144 bytes per row
constexpr int THREADS = 128;

// The reference: what the old gather's nine 2-byte loads read out of the row - the block's fp16 scale's bits
// and its four qs words, little-endian, straight from the block's 18 bytes.  The scale goes through a uint16_t
// first: d16 is a uint32 holding the fp16 bits zero-extended, as every q4_extract case produces them.
q4_win ref_block(const uint8_t* row, int B) {
    q4_win r;
    uint16_t d;
    std::memcpy(&d, row + 18 * B, 2);
    r.d16 = d;
    for (int m = 0; m < 4; ++m) std::memcpy(&r.o[m], row + 18 * B + 2 + 4 * m, 4);
    return r;
}

// The window the fetch loads for block B: the row's pieces B and B + 1.
void window_of(const uint8_t* row, int B, uint4& lo, uint4& hi) {
    std::memcpy(&lo, row + 16 * B, 16);
    std::memcpy(&hi, row + 16 * B + 16, 16);
}

// The gather's nibble decode, as the kernel runs it: element j is the low nibble of qs byte j minus 8, element
// j + 16 the high one.
void nibble_decode(const q4_win& x, int8_t* codes) {
    for (int m = 0; m < 4; ++m)
        for (int k = 0; k < 4; ++k) {
            const uint8_t b = (uint8_t) (x.o[m] >> (8 * k));
            codes[4 * m + k] = (int8_t) ((b & 0x0F) - 8);
            codes[16 + 4 * m + k] = (int8_t) (((b >> 4) & 0x0F) - 8);
        }
}

int check_coverage() {
    int bad = 0;
    for (int B = 0; B < BLKS; ++B)
        if (!(18 * B >= 16 * B && 18 * B + 18 <= 16 * B + 32)) {
            std::printf("coverage FAILED at B = %d\n", B);
            ++bad;
        }
    std::printf("window covers the block:  B 0..%d OK\n", BLKS - 1);
    return bad;
}

// One row of every shape the extraction could trip on: the random rows, then the adversarial ones.
int check_extract(const char* tag, std::mt19937_64& rng, int rows) {
    int bad = 0;
    for (int i = 0; i < rows; ++i) {
        uint8_t row[ROW];
        if (i < rows / 2) {
            for (int j = 0; j < ROW; ++j) row[j] = (uint8_t) (rng() & 0xFF);
        } else {
            switch ((i - rows / 2) % 5) {
            case 0: std::memset(row, 0x00, ROW); break;
            case 1: std::memset(row, 0xFF, ROW); break;
            case 2: for (int j = 0; j < ROW; ++j) row[j] = (uint8_t) (1u << (j % 8)); break;
            case 3: for (int j = 0; j < ROW; ++j) row[j] = (uint8_t) ((j % 2) ? 0xF0 : 0x0F); break;
            default: std::memset(row, 0x80, ROW);
                     for (int B = 0; B < BLKS; ++B) row[18 * B] ^= 0x7F, row[18 * B + 1] ^= 0x5A;
                     break;
            }
        }
        for (int B = 0; B < BLKS; ++B) {
            const q4_win want = ref_block(row, B);
            uint4 lo, hi;
            window_of(row, B, lo, hi);
            const q4_win got = [&] {
                switch (B) {
                case 0: return q4_extract<0>(lo, hi);
                case 1: return q4_extract<1>(lo, hi);
                case 2: return q4_extract<2>(lo, hi);
                case 3: return q4_extract<3>(lo, hi);
                case 4: return q4_extract<4>(lo, hi);
                case 5: return q4_extract<5>(lo, hi);
                case 6: return q4_extract<6>(lo, hi);
                default: return q4_extract<7>(lo, hi);
                }
            }();
            if (got.d16 != want.d16 || std::memcmp(got.o, want.o, sizeof want.o) != 0) {
                if (bad < 5)
                    std::printf("%s FAILED at row %d, B = %d: d16 %08x vs %08x, o %08x %08x %08x %08x vs %08x %08x %08x %08x\n",
                                tag, i, B, got.d16, want.d16, got.o[0], got.o[1], got.o[2], got.o[3],
                                want.o[0], want.o[1], want.o[2], want.o[3]);
                ++bad;
            }
        }
    }
    std::printf("%s: %d rows x %d blocks, extraction bitwise vs the reference\n", tag, rows, BLKS);
    return bad;
}

int check_gather(std::mt19937_64& rng, int rows) {
    int bad = 0;
    for (int i = 0; i < rows; ++i) {
        uint8_t row[ROW];
        for (int j = 0; j < ROW; ++j) row[j] = (uint8_t) (rng() & 0xFF);
        for (int B = 0; B < BLKS; ++B) {
            uint4 lo, hi;
            window_of(row, B, lo, hi);
            int8_t old_codes[32], new_codes[32];
            const q4_win old_x = ref_block(row, B);
            const q4_win new_x = [&] {
                switch (B) {
                case 0: return q4_extract<0>(lo, hi);
                case 1: return q4_extract<1>(lo, hi);
                case 2: return q4_extract<2>(lo, hi);
                case 3: return q4_extract<3>(lo, hi);
                case 4: return q4_extract<4>(lo, hi);
                case 5: return q4_extract<5>(lo, hi);
                case 6: return q4_extract<6>(lo, hi);
                default: return q4_extract<7>(lo, hi);
                }
            }();
            nibble_decode(old_x, old_codes);
            nibble_decode(new_x, new_codes);
            if (old_x.d16 != new_x.d16 || std::memcmp(old_codes, new_codes, 32) != 0) {
                if (bad < 5) std::printf("gather FAILED at row %d, B = %d\n", i, B);
                ++bad;
            }
        }
    }
    std::printf("gather: %d rows, the 32 codes and the scale bitwise old vs new\n", rows);
    return bad;
}

// The old gather's items for thread t: i = t + 128 * j over 2 * CH * BLKS items, (kv, cell, block) decoded
// from i.  The new one: the fetch and the decode loop's i = 0..3.  The same four items per thread, in the
// same order - the claim the switch's fixed b = t % BLKS and the cell t / 8 + 16 * (i & 1) rest on.
int check_mapping() {
    int bad = 0;
    for (int t = 0; t < THREADS; ++t)
        for (int j = 0; j < 4; ++j) {
            const int i = t + j * THREADS;
            const int old_kv = i / (256), old_c = (i % 256) / 8, old_b = i % 8;
            const int new_kv = j >> 1, new_c = (t >> 3) + (j & 1) * 16, new_b = t % 8;
            if (old_kv != new_kv || old_c != new_c || old_b != new_b) {
                if (bad < 5) std::printf("mapping FAILED at t = %d, j = %d: (%d,%d,%d) vs (%d,%d,%d)\n",
                                         t, j, old_kv, old_c, old_b, new_kv, new_c, new_b);
                ++bad;
            }
        }
    std::printf("mapping: %d threads x 4 items, (K or V, cell, block) identical old vs new\n", THREADS);
    return bad;
}

}  // namespace

int main() {
    int bad = 0;
    std::mt19937_64 rng(20261211);
    bad += check_coverage();
    bad += check_extract("extract random + adversarial", rng, 20000);
    bad += check_gather(rng, 20000);
    bad += check_mapping();
    if (bad) {
        std::printf("q4_win_parity FAILED: %d\n", bad);
        return 1;
    }
    std::printf("q4_win_parity OK: the window reader is bitwise the gather it replaces\n");
    return 0;
}