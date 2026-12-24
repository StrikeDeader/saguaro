// tests/ling_mv_heads_test.cpp - the head offsets iq::mv_heads hands its jobs (src/ling/ling_mv_heads.hpp, which
// src/ling/ling_ds4_compat.cu builds the adapter on), no GPU: the four strides count what their member points at -
// w_stride and xq_stride in bytes, xd_stride and y_stride in float elements - the way mv_heads_kernel's own
// b.w += blockIdx.y * w_st ... b.y += blockIdx.y * y_st moves them (src/ling/ling_mv_heads.hpp's header), and the way
// src/hy4/hy4_model.cu:5543-5556 builds the same H jobs by hand.  The shapes are the engine's own calls
// (src/ling/ling_model.cu:2126-2127 the k_b decode and :4107-4108 its window form, :2140-2142 the v_b decode and
// :4129-4130 its window form), where y_stride is the head's own output - KL or v_head floats - so what the checks say
// is: head h's output starts exactly y_stride floats past head h - 1's, no two heads' writes touch the same float, and
// nothing lands past the buffer the call sizes.  A stride taken in the wrong units breaks all three at once - round 1's
// review found the adapter moving y in bytes, which put every head after the first on top of the previous heads'.
// No GPU: the offsets are host arithmetic (the device side is ling_mv_heads_parity_test, which needs a card).
#include "ling_mv_heads.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

static int g_fail = 0;
#define EXPECT(cond, msg, ...)                                                                  \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_fail;                                                                           \
        }                                                                                       \
    } while (0)

namespace iq = maya::ds4::gguf::iq;

namespace {

// one mv_heads call's shape: the four strides as the engine passes them, plus what one job writes -
// y[c * ycs + row] for c < ncol, row < n, off the head's own y (src/ds4/ds4_iq.cu:1414)
struct Shape {
    const char* what;
    int H;
    size_t w_stride, xq_stride, xd_stride, y_stride;
    int n, ncol;
    size_t ycs;   // (MvJob::ycs) the activations' row stride, in floats
};

size_t buffer_floats(const Shape& s) {   // the floats a call of this shape covers, head H-1's last row included
    return (size_t) (s.H - 1) * s.y_stride + (size_t) (s.ncol - 1) * s.ycs + (size_t) s.n;
}

struct Buf {
    std::vector<uint8_t> w;
    std::vector<int8_t> xq;
    std::vector<float> xd, y;
    explicit Buf(const Shape& s)
        : w((size_t) s.H * s.w_stride, 0x5a), xq((size_t) s.H * s.xq_stride, 1), xd((size_t) s.H * s.xd_stride, 1.0f),
          y(buffer_floats(s), 0.0f) {}
    iq::MvHeadPtrs head(const Shape& s, int h) const {
        return iq::mv_head_ptrs(w.data(), xq.data(), xd.data(), const_cast<float*>(y.data()), h, s.w_stride,
                                s.xq_stride, s.xd_stride, s.y_stride);
    }
};

// the engine's calls: a head's y_stride is its own n output floats, the window's ycs = H * n (so the heads tile the
// buffer inside each activation), and the "padded" rows are a caller that leaves slack between them
const Shape kCases[] = {
    {"k_b decode", 32, 512 * 32, 128, 4, 512, 512, 1, 512},       // (ling_model.cu:2126-2127) KL 512, qk_nope 128
    {"v_b decode", 32, 128 * 64, 512, 16, 128, 128, 1, 128},      // (ling_model.cu:2140-2142) v_head 128
    {"k_b window", 8, 512 * 32, 4 * 128, 16, 512, 512, 4, 8 * 512},    // (ling_model.cu:4107-4108) W 4
    {"v_b window", 8, 128 * 64, 4 * 512, 64, 128, 128, 4, 8 * 128},    // (ling_model.cu:4129-4130) W 4
    {"padded decode", 9, 64 * 16, 32, 1, 72, 64, 1, 64},          // (slack a caller leaves after each head's 64 rows)
    {"padded window", 64, 16 * 8, 8, 1, 56, 16, 2, 32},           // (64 heads: the most jobs mv() takes a call)
};

void test_offsets_count_what_the_member_points_at() {
    const Shape& s = kCases[0];
    const Buf b(s);
    EXPECT(b.head(s, 0).w == b.w.data() && b.head(s, 0).xq == b.xq.data() && b.head(s, 0).xd == b.xd.data() &&
               b.head(s, 0).y == b.y.data(),
           "head 0 is the job it was handed");
    for (int h = 0; h < s.H; ++h) {
        const iq::MvHeadPtrs p = b.head(s, h);
        EXPECT(p.w - b.w.data() == (ptrdiff_t) ((size_t) h * s.w_stride), "head %d: w moves %zu bytes a head", h,
               s.w_stride);
        EXPECT(p.xq - b.xq.data() == (ptrdiff_t) ((size_t) h * s.xq_stride), "head %d: xq moves %zu bytes a head", h,
               s.xq_stride);
        EXPECT(p.xd - b.xd.data() == (ptrdiff_t) ((size_t) h * s.xd_stride), "head %d: xd moves %zu floats a head", h,
               s.xd_stride);
        EXPECT(p.y - b.y.data() == (ptrdiff_t) ((size_t) h * s.y_stride),
               "head %d: y moves %zu floats a head (bytes would give %zu)", h, s.y_stride,
               (size_t) h * s.y_stride / 4);
    }
    std::printf("PASS test_offsets_count_what_the_member_points_at (H=%d)\n", s.H);
}

void test_heads_fill_the_output_back_to_back() {
    for (const Shape& s : kCases) {
        const Buf b(s);
        for (int h = 0; h + 1 < s.H; ++h) {
            const iq::MvHeadPtrs a = b.head(s, h), c = b.head(s, h + 1);
            EXPECT(c.y - a.y == (ptrdiff_t) s.y_stride, "%s: head %d's y is %zu floats past head %d's (got %td)",
                   s.what, h + 1, s.y_stride, h, c.y - a.y);
            EXPECT(c.xd - a.xd == (ptrdiff_t) s.xd_stride, "%s: head %d's xd is %zu floats past head %d's", s.what,
                   h + 1, s.xd_stride, h);
            EXPECT(c.w - a.w == (ptrdiff_t) s.w_stride && c.xq - a.xq == (ptrdiff_t) s.xq_stride,
                   "%s: head %d's w / xq are %zu / %zu bytes past head %d's", s.what, h + 1, s.w_stride, s.xq_stride, h);
        }
        if (s.y_stride == (size_t) s.n && s.ncol == 1) {   // (the decode calls: head h starts where head h - 1 ends)
            for (int h = 1; h < s.H; ++h)
                EXPECT(b.head(s, h).y == b.head(s, h - 1).y + s.n,
                       "%s: head %d starts on the float after head %d's last row", s.what, h, h - 1);
        }
    }
    std::printf("PASS test_heads_fill_the_output_back_to_back (%zu shapes)\n", sizeof(kCases) / sizeof(kCases[0]));
}

void test_no_two_heads_write_the_same_float() {
    for (const Shape& s : kCases) {
        const Buf b(s);
        std::vector<int> marks(buffer_floats(s), -1);
        size_t written = 0, outside = 0;
        for (int h = 0; h < s.H; ++h) {
            const ptrdiff_t base = b.head(s, h).y - b.y.data();
            EXPECT(base == (ptrdiff_t) ((size_t) h * s.y_stride), "%s: head %d's y is %zu floats in (got %td)", s.what,
                   h, (size_t) h * s.y_stride, base);
            if (base < 0 || (size_t) base + (size_t) (s.ncol - 1) * s.ycs + (size_t) s.n > marks.size()) {
                ++outside;
                continue;
            }
            for (int c = 0; c < s.ncol; ++c)
                for (int row = 0; row < s.n; ++row) {
                    const size_t at = (size_t) base + (size_t) c * s.ycs + (size_t) row;
                    EXPECT(marks[at] < 0, "%s: head %d writes a float head %d wrote (index %zu)", s.what, h, marks[at],
                           at);
                    marks[at] = h;
                    ++written;
                }
        }
        EXPECT(outside == 0, "%s: %zu head(s) write outside the %zu floats the call sizes", s.what, outside,
               buffer_floats(s));
        EXPECT(written == (size_t) s.H * (size_t) s.ncol * (size_t) s.n, "%s: %zu of %zu output floats written", s.what,
               written, (size_t) s.H * (size_t) s.ncol * (size_t) s.n);
    }
    std::printf("PASS test_no_two_heads_write_the_same_float (%zu shapes)\n", sizeof(kCases) / sizeof(kCases[0]));
}

}  // namespace

int main() {
    test_offsets_count_what_the_member_points_at();
    test_heads_fill_the_output_back_to_back();
    test_no_two_heads_write_the_same_float();
    if (g_fail != 0) {
        std::fprintf(stderr, "ling_mv_heads_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ALL ling_mv_heads_test PASSED\n");
    return 0;
}
