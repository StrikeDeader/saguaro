// src/kernels/q8il_rows_test.cpp - the Q8_0 batched-row arithmetic of SAGUARO_SM61_Q8IL, on the CPU, bit for bit.
//
// The P40 kernel (native_mmvq.cu's IlQ8_0, run by native_mmvq_il_kernel for 2..8 rows) loads each Q8_0 weight block
// once and dp4as it against every column of the interleaved q8_1 copy; the per-row path it must not move is
// native_mmvq's exact multi-column kernel (SmallTraits<Q80Block, 8>, the small_q8_dot expression).  This test
// emulates both walks over random bytes - the exact kernel's four warps with their lane-strided kbx and cross-warp
// partials, the IL kernel's single warp with its 8-block chunks, per-virtual-warp accumulators and warp-order
// sum - over the very indexing the interleave writer and Q81Il::u/scales use, and requires the float output of each
// row to be bit-identical between them for every column count 2..8 and every blocks-per-row shape (including the
// guarded partial chunks: bpr % 8 != 0 and bpr < 32).  The dot itself is additionally pinned against a byte-wise
// scalar reference independent of the header.  No GPU: the manager runs the same arithmetic on the card with
// mmvq_il_parity (Q8_0 cases, T 1-8, bitwise).
#include "saguaro_qfn/kernels/q8il.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using strata::kernels::f32_from_f16;
using strata::kernels::q8il_dot;

int bad = 0;
void report(const char* what, bool same) {
    std::printf("  %-72s %s\n", what, same ? "bitwise" : "*** DIFFERS ***");
    if (!same) ++bad;
}

uint16_t le16(const uint8_t* p) { return (uint16_t) (p[0] | (p[1] << 8)); }
int32_t le32(const uint8_t* p) { return (int32_t) ((uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24)); }
uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) ((((r >> 31) << 15)) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));   // finite, non-zero
}
uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// a Q8_0 weight row: n_blocks * 34 bytes (half d, 32 int8), random bytes with sane scales
std::vector<uint8_t> make_row(std::mt19937& rng, int n_blocks) {
    std::vector<uint8_t> w((std::size_t) n_blocks * 34);
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    for (int b = 0; b < n_blocks; ++b) {
        const uint16_t h = sane_half(rng);
        std::memcpy(&w[(std::size_t) b * 34], &h, 2);
    }
    return w;
}

// one column's plain q8_1 blocks: n_blocks * 36 bytes (half2 ds, 32 int8).  The IL copy's d[] holds the LOW half
// of ds, so that one is sane; the high half is never read (Q81One::scales / the interleave writer take __low2float).
std::vector<uint8_t> make_col(std::mt19937& rng, int n_blocks) {
    std::vector<uint8_t> x((std::size_t) n_blocks * 36);
    for (auto& b : x) b = (uint8_t) (rng() & 0xff);
    for (int b = 0; b < n_blocks; ++b) {
        const uint16_t h = sane_half(rng);
        std::memcpy(&x[(std::size_t) b * 36], &h, 2);
    }
    return x;
}

// the exact multi-column kernel's row walk (native_mmvq_multi_kernel, exact layout): 4 warps of 32 lanes, warp w
// lane l on kbx = 8w + l/4 + 32m (guarded < n_blocks), 4 words of the activation per block read as the two dp4a
// pairs of kqs = 2*(l%4); cross-warp partials added in warp order, then the xor tree; lane 0's result is the row.
float ref_row(const std::vector<uint8_t>& w, const std::vector<uint8_t>& xcol, int n_blocks) {
    float v[32];
    for (int l = 0; l < 32; ++l) {
        float s[4];
        for (int wp = 0; wp < 4; ++wp) {
            float acc = 0.0f;
            const int kbx0 = 8 * wp + l / 4;
            const int kqs = 2 * (l % 4);
            for (int kbx = kbx0; kbx < n_blocks; kbx += 32) {
                const uint8_t* wb = &w[(std::size_t) kbx * 34];
                const uint8_t* xb = &xcol[(std::size_t) kbx * 36];
                const float d0 = f32_from_f16(le16(wb));
                const float d1 = f32_from_f16(le16(xb));
                acc += q8il_dot(le32(wb + 2 + 4 * kqs), le32(wb + 2 + 4 * (kqs + 1)),
                                le32(xb + 4 + 4 * kqs), le32(xb + 4 + 4 * (kqs + 1)), d0, d1);
            }
            s[wp] = acc;
        }
        v[l] = ((s[0] + s[1]) + s[2]) + s[3];
    }
    for (int o = 16; o > 0; o >>= 1) {
        float t[32];
        for (int l = 0; l < 32; ++l) t[l] = v[l] + v[l ^ o];
        for (int l = 0; l < 32; ++l) v[l] = t[l];
    }
    return v[0];
}

// the IL kernel's row walk (native_mmvq_il_kernel): one warp, chunks of SUB = 32/4 = 8 weight blocks a pass,
// 4 passes a round with their own accumulator added in warp (v) order, the interleaved copy read through
// bm[(b*8+p)*cp + c] / d[b*cp + c] (native_q8_1_interleave_kernel's layout, Q81Il<NC, false>'s reads); xor tree.
float il_row(const std::vector<uint8_t>& w, const std::vector<int>& bm, const std::vector<float>& d,
             int n_blocks, int c, int cp) {
    const int sub = 8, nm = (n_blocks + sub - 1) / sub;
    float v[32];
    for (int l = 0; l < 32; ++l) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int kqs = 2 * (l % 4);
        for (int m0 = 0; m0 < nm; m0 += 4)
            for (int i = 0; i < 4; ++i) {
                const int kbx = sub * (m0 + i) + l / 4;
                if (kbx >= n_blocks) continue;
                const uint8_t* wb = &w[(std::size_t) kbx * 34];
                const float d0 = f32_from_f16(le16(wb));
                const float d1 = d[(std::size_t) kbx * cp + c];
                acc[i] += q8il_dot(le32(wb + 2 + 4 * kqs), le32(wb + 2 + 4 * (kqs + 1)),
                                   bm[((std::size_t) kbx * 8 + kqs) * cp + c],
                                   bm[((std::size_t) kbx * 8 + kqs + 1) * cp + c], d0, d1);
            }
        v[l] = ((acc[0] + acc[1]) + acc[2]) + acc[3];
    }
    for (int o = 16; o > 0; o >>= 1) {
        float t[32];
        for (int l = 0; l < 32; ++l) t[l] = v[l] + v[l ^ o];
        for (int l = 0; l < 32; ++l) v[l] = t[l];
    }
    return v[0];
}

// scalar reference for the dot, byte extraction written out here (independent of the header's helper)
long long scalar_sumi(int w0, int w1, int u0, int u1) {
    long long s = 0;
    const int ws[8] = {(int) (signed char) (w0 & 0xff), (int) (signed char) ((w0 >> 8) & 0xff),
                       (int) (signed char) ((w0 >> 16) & 0xff), (int) (signed char) ((w0 >> 24) & 0xff),
                       (int) (signed char) (w1 & 0xff), (int) (signed char) ((w1 >> 8) & 0xff),
                       (int) (signed char) ((w1 >> 16) & 0xff), (int) (signed char) ((w1 >> 24) & 0xff)};
    const int us[8] = {(int) (signed char) (u0 & 0xff), (int) (signed char) ((u0 >> 8) & 0xff),
                       (int) (signed char) ((u0 >> 16) & 0xff), (int) (signed char) ((u0 >> 24) & 0xff),
                       (int) (signed char) (u1 & 0xff), (int) (signed char) ((u1 >> 8) & 0xff),
                       (int) (signed char) ((u1 >> 16) & 0xff), (int) (signed char) ((u1 >> 24) & 0xff)};
    for (int i = 0; i < 4; ++i) s += (long long) ws[i] * us[i];
    s += (long long) ws[4] * us[4];   // second dp4a: accumulate after the first, in the int32 domain
    for (int i = 5; i < 8; ++i) s += (long long) ws[i] * us[i];
    return s;
}

int cp_of(int nc) { return nc <= 2 ? 2 : nc <= 4 ? 4 : 8; }

void rows_case(int nc, int n_blocks, std::mt19937& rng) {
    const int cp = cp_of(nc);
    const std::vector<uint8_t> w = make_row(rng, n_blocks);
    std::vector<std::vector<uint8_t>> cols(nc);
    for (int c = 0; c < nc; ++c) cols[c] = make_col(rng, n_blocks);
    // the interleaved copy (native_q8_1_interleave_kernel's writes) and, from it, one row per column both ways
    std::vector<int> bm((std::size_t) n_blocks * 8 * cp, 0);
    std::vector<float> d((std::size_t) n_blocks * cp, 0.0f);
    for (int c = 0; c < nc; ++c)
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* xb = &cols[c][(std::size_t) b * 36];
            for (int p = 0; p < 8; ++p) bm[((std::size_t) b * 8 + p) * cp + c] = le32(xb + 4 + 4 * p);
            d[(std::size_t) b * cp + c] = f32_from_f16(le16(xb));
        }
    bool same = true;
    for (int c = 0; c < nc; ++c) {
        const float r = ref_row(w, cols[c], n_blocks);
        const float i = il_row(w, bm, d, n_blocks, c, cp);
        if (bits(r) != bits(i)) { same = false; break; }
    }
    char name[96];
    std::snprintf(name, sizeof name, "IL rows == per-row walk, %d columns, %d blocks/row (n_in %d)", nc, n_blocks, n_blocks * 32);
    report(name, same);
}
}  // namespace

int main() {
    std::mt19937 rng(20261203u);
    std::printf("q8il rows (SAGUARO_SM61_Q8IL): the IL multi-row walk against the exact per-row walk, per column\n");
    for (int nc : {2, 3, 4, 5, 6, 7, 8})
        for (int n_blocks : {1, 7, 31, 32, 33, 65, 100, 128, 129, 256})
            rows_case(nc, n_blocks, rng);

    // the dot against a byte-wise scalar reference (the __dp4a definition): 1e6 random pairs
    long long diff = 0;
    for (long long t = 0; t < 1000000; ++t) {
        const int w0 = (int) rng(), w1 = (int) rng(), u0 = (int) rng(), u1 = (int) rng();
        const int s2 = (int) scalar_sumi(w0, w1, u0, u1);   // int64 domain is safe here: the true sum fits int32
        const float f = q8il_dot(w0, w1, u0, u1, 1.0f, 1.0f);
        if (bits(f) != bits((float) s2)) ++diff;
    }
    report("q8il_dot == byte-wise scalar reference (1e6 pairs)", diff == 0);
    if (diff != 0) std::printf("  %lld differ\n", diff);

    std::printf("%s\n", bad ? "q8il_rows_test: FAILED" : "q8il_rows_test: OK");
    return bad ? 1 : 0;
}
