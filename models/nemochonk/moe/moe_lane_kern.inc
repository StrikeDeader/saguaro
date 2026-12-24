// models/nemochonk/moe/moe_lane_kern.inc - the CPU lane's MXFP4 int dots (moe_cpu_lane.cpp), one body
// for the x86 tiers.  moe_cpu_lane.cpp includes it once a tier, inside its unnamed namespace, after
// <immintrin.h>, with
//   NL_NS    the tier's namespace
//   NL_ATTR  the tier's instruction set as a function attribute (GCC / Clang: target(...); MSVC: nothing -
//            it takes any intrinsic) on every function here, so the file is built for the baseline and
//            each tier's code runs only where moe_cpu_lane.cpp's CPU check says it can
//   NL_128 / NL_256 / NL_512  the register width
// and gets NL_NS::decode32, NL_NS::dot32 and NL_NS::row<N>(...); the macros are undefined at the end.
//
// The arithmetic is the CPU core's (moe.hpp's wcode32 / wblock32) with the dot's order free: a 32-value
// block's dot of the kvalues_fp4 codes (sign-extended to int16, so the products are exact and need no
// offset correction) against the int8 activation codes is an exact int32 (|D| <= 48768), so every width
// - the scalar one included - gives the same number.  The f32 epilogue and the block-order accumulation
// are moe_cpu_lane.cpp's shared finish, outside any tier (DS4's rule: the tier never changes an answer,
// ds4_mx_kern.inc).
namespace NL_NS {

constexpr int kBlockBytes = 17;   // E8M0 scale + 16 code bytes

// one block (its 16 code bytes at blk[1..17), blk[0] the E8M0 scale) -> 32 signed codes: the lo nibble
// values 0..15 at c[0..16), the hi the values 16..31 (the kvalues_fp4 grid)
NL_ATTR inline void decode32(const uint8_t* blk, int8_t* c) {
#if defined(NL_512)
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    const __m512i m4 = _mm512_set1_epi8(0x0f);
    const __m512i z = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*) (blk + 1)));
    const __m512i lo = _mm512_shuffle_epi8(lut, _mm512_and_si512(z, m4));
    const __m512i hi = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(z, 4), m4));
    _mm256_storeu_si256((__m256i*) c,
                        _mm256_inserti128_si256(_mm256_castsi128_si256(_mm512_castsi512_si128(lo)),
                                                _mm512_castsi512_si128(hi), 1));
#else
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m128i q = _mm_loadu_si128((const __m128i*) (blk + 1));
    _mm_storeu_si128((__m128i*) c, _mm_shuffle_epi8(lut, _mm_and_si128(q, m4)));
    _mm_storeu_si128((__m128i*) (c + 16),
                     _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), m4)));
#endif
}

// the exact int32 dot of 32 codes against 32 activation codes (every width: the same number)
NL_ATTR inline int32_t dot32(const int8_t* c, const int8_t* x) {
#if defined(NL_512)
    __m512i v = _mm512_madd_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*) c)),
                                  _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*) x)));
    v = _mm512_add_epi32(v, _mm512_shuffle_epi32(v, (_MM_PERM_ENUM) 0xB1));   // the pairs within 128-bit lanes
    v = _mm512_add_epi32(v, _mm512_shuffle_epi32(v, (_MM_PERM_ENUM) 0x4E));   // the lanes' totals, each x4
    // (AVX512F only: each lane's total out, the four summed - exact ints, any order the same)
    const int32_t s0 = _mm_cvtsi128_si32(_mm512_castsi512_si128(v));
    const int32_t s1 = _mm_cvtsi128_si32(_mm512_extracti32x4_epi32(v, 1));
    const int32_t s2 = _mm_cvtsi128_si32(_mm512_extracti32x4_epi32(v, 2));
    const int32_t s3 = _mm_cvtsi128_si32(_mm512_extracti32x4_epi32(v, 3));
    return s0 + s1 + s2 + s3;
#elif defined(NL_256)
    __m256i v = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*) c)),
                          _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*) x))),
        _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*) (c + 16))),
                          _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*) (x + 16)))));
    v = _mm256_hadd_epi32(v, v);
    v = _mm256_hadd_epi32(v, v);
    return _mm_cvtsi128_si32(
        _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
#else
    __m128i v[4];
    for (int h = 0; h < 4; ++h) {   // 32 values as 4 x 8 (cvtepi8_epi16 takes an xmm's low 8 bytes)
        v[h] = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i*) (c + 8 * h))),
                              _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i*) (x + 8 * h))));
    }
    __m128i a = _mm_add_epi32(_mm_hadd_epi32(v[0], v[1]), _mm_hadd_epi32(v[2], v[3]));
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0xB1));
    return _mm_cvtsi128_si32(a);
#endif
}

// one row (p at the row's first block): D[i * nb + b] = the exact int dot of block b against activation
// i's codes, for i < N.  The row's blocks decode once, however many activations ride the call
template <int N>
NL_ATTR inline void row(const uint8_t* p, int nb, const int8_t* const* ac, int32_t* D) {
    for (int b = 0; b < nb; ++b) {
        int8_t c[32];
        decode32(p + (size_t) b * kBlockBytes, c);
        for (int i = 0; i < N; ++i) D[(size_t) i * nb + b] = dot32(c, ac[i] + 32 * b);
    }
}

}  // namespace NL_NS

#undef NL_NS
#undef NL_ATTR
#undef NL_128
#undef NL_256
#undef NL_512