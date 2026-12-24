// models/glimmer/kernels/cpu_slice_body.inc - the CPU slice's dot product in ONE body, compiled once per
// x86 tier.  cpu_slice.cpp includes it once a tier, after <immintrin.h>, with
//   CSK_NS    the tier's namespace
//   CSK_ATTR  the tier's instruction set as a function attribute (GCC / Clang: target(...); MSVC: nothing)
// and one of CSK_SCALAR / CSK_128 / CSK_256 / CSK_512; it gets CSK_NS::dot(w, x, n) and the macros are
// undefined at the end.  The file is built for the baseline x86-64, so a tier's code runs only where
// cpu_slice.cpp's CPUID check says it can.
//
// DS4's rule (ds4_mx_kern.inc): ONE order for every tier, the scalar one included, so every tier gives
// the same bits and the tier a CPU runs never changes an answer.  The order is a strided eight-
// accumulator dot:
//   * eight accumulators; a group of 8 elements adds w[m+j] * x[m+j] into accumulator j (j = 0..7), the
//     groups in turn.  Each product is an f32 x f32 taken exactly into double, and each accumulator's
//     adds happen in group order - so accumulator j's value is the same on every tier, lane for lane;
//   * the row is the eight accumulators added in order, acc0 + acc1 + ... + acc7;
//   * a tail of n % 8 elements is added after, in order.
// The vector tiers keep that lane assignment: AVX-512's one __m512d is the eight accumulators, AVX2's
// two __m256d are 0..3 and 4..7, AVX1's four __m128d are 0..1, 2..3, 4..5, 6..7 - each group is one
// vector multiply-add per accumulator vector, the products and the adds the same doubles the scalar
// tier makes.  The final eight-way add and the tail are scalar on every tier, over the same values.
//
// -ffp-contract=off is set for this library's target, so no tier contracts a multiply-add into an FMA
// and the scalar tier's `acc += w * x` stays two roundings like the vectors' mul-then-add.
//
// The weight dequant and the q8_1 form are NOT here: they are linear_body.inc's (the CPU reference's),
// shared by every tier, so a block's decode is the same bits on every tier and on the card's library.
namespace CSK_NS {

CSK_ATTR inline double dot(const float* w, const float* x, int64_t n) {
#if defined(CSK_512)
    __m512d acc = _mm512_setzero_pd();
    int64_t m = 0;
    for (; m + 8 <= n; m += 8) {
        const __m512d wd = _mm512_cvtps_pd(_mm256_loadu_ps(w + m));
        const __m512d xd = _mm512_cvtps_pd(_mm256_loadu_ps(x + m));
        acc = _mm512_add_pd(acc, _mm512_mul_pd(wd, xd));
    }
    alignas(64) double a[8];
    _mm512_store_pd(a, acc);
    double s = a[0];
    for (int j = 1; j < 8; ++j) s += a[j];
    for (; m < n; ++m) s += (double) w[m] * (double) x[m];
    return s;
#elif defined(CSK_256)
    __m256d lo = _mm256_setzero_pd();   // accumulators 0..3
    __m256d hi = _mm256_setzero_pd();   // accumulators 4..7
    int64_t m = 0;
    for (; m + 8 <= n; m += 8) {
        const __m256d wlo = _mm256_cvtps_pd(_mm_loadu_ps(w + m));
        const __m256d whi = _mm256_cvtps_pd(_mm_loadu_ps(w + m + 4));
        const __m256d xlo = _mm256_cvtps_pd(_mm_loadu_ps(x + m));
        const __m256d xhi = _mm256_cvtps_pd(_mm_loadu_ps(x + m + 4));
        lo = _mm256_add_pd(lo, _mm256_mul_pd(wlo, xlo));
        hi = _mm256_add_pd(hi, _mm256_mul_pd(whi, xhi));
    }
    alignas(32) double a[8];
    _mm256_storeu_pd(a, lo);
    _mm256_storeu_pd(a + 4, hi);
    double s = a[0];
    for (int j = 1; j < 8; ++j) s += a[j];
    for (; m < n; ++m) s += (double) w[m] * (double) x[m];
    return s;
#elif defined(CSK_128)
    // 128-bit: two doubles a vector, so the eight accumulators are four __m128d.  A group of 8 f32 is
    // two __m128 loads; each load's low and high f32 pair is widened to two doubles and multiplied into
    // the accumulator vector that holds that pair's two lanes - the same w[m+j] * x[m+j] into acc[j]
    // the scalar tier does, two doubles at a time.
    __m128d a0 = _mm_setzero_pd();   // accumulators 0..1 (the low pair of the first load)
    __m128d a1 = _mm_setzero_pd();   // 2..3 (the high pair of the first load)
    __m128d a2 = _mm_setzero_pd();   // 4..5 (the low pair of the second load)
    __m128d a3 = _mm_setzero_pd();   // 6..7 (the high pair of the second load)
    int64_t m = 0;
    for (; m + 8 <= n; m += 8) {
        const __m128 wl = _mm_loadu_ps(w + m), wh = _mm_loadu_ps(w + m + 4);
        const __m128 xl = _mm_loadu_ps(x + m), xh = _mm_loadu_ps(x + m + 4);
        // 0xE moves a vector's f32 pair {2,3} into lanes {0,1}, where _mm_cvtps_pd reads it
        const __m128d wl0 = _mm_cvtps_pd(wl), wl1 = _mm_cvtps_pd(_mm_shuffle_ps(wl, wl, 0xE));
        const __m128d wh0 = _mm_cvtps_pd(wh), wh1 = _mm_cvtps_pd(_mm_shuffle_ps(wh, wh, 0xE));
        const __m128d xl0 = _mm_cvtps_pd(xl), xl1 = _mm_cvtps_pd(_mm_shuffle_ps(xl, xl, 0xE));
        const __m128d xh0 = _mm_cvtps_pd(xh), xh1 = _mm_cvtps_pd(_mm_shuffle_ps(xh, xh, 0xE));
        a0 = _mm_add_pd(a0, _mm_mul_pd(wl0, xl0));
        a1 = _mm_add_pd(a1, _mm_mul_pd(wl1, xl1));
        a2 = _mm_add_pd(a2, _mm_mul_pd(wh0, xh0));
        a3 = _mm_add_pd(a3, _mm_mul_pd(wh1, xh1));
    }
    alignas(16) double a[8];
    _mm_store_pd(a, a0);
    _mm_store_pd(a + 2, a1);
    _mm_store_pd(a + 4, a2);
    _mm_store_pd(a + 6, a3);
    double s = a[0];
    for (int j = 1; j < 8; ++j) s += a[j];
    for (; m < n; ++m) s += (double) w[m] * (double) x[m];
    return s;
#else
    double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t m = 0;
    for (; m + 8 <= n; m += 8) {
        for (int j = 0; j < 8; ++j) acc[j] += (double) w[m + j] * (double) x[m + j];
    }
    double s = acc[0];
    for (int j = 1; j < 8; ++j) s += acc[j];
    for (; m < n; ++m) s += (double) w[m] * (double) x[m];
    return s;
#endif
}

}  // namespace CSK_NS

#undef CSK_NS
#undef CSK_ATTR
#undef CSK_SCALAR
#undef CSK_128
#undef CSK_256
#undef CSK_512