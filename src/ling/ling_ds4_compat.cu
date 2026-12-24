// src/ling/ling_ds4_compat.cu - the one ds4_iq symbol upstream's maya-ling calls and this tree's src/ds4 copy does not
// carry: maya::ds4::gguf::iq::mv_heads, the heads of a 3D matrix (an attention k_b / v_b) as H jobs that differ only in
// their offsets.  src/ds4's lane has mv(), which takes an array of jobs and launches them kMaxJobs (8) at a time, each
// row's sums its own - and mv_heads is defined as exactly that ("H jobs alike but for their offsets ... each row's sums
// as mv's", v1.1.84:src/ds4/ds4_iq.cuh:166), so this is the H offset jobs handed to mv(): the same kernels, the same
// bits, a launch per 8 heads instead of the heads kernel's one.  An adapter here rather than new kernels in src/ds4, so
// the engine DeepSeek runs keeps the object code it has; if the heads GEMV ever needs its speed back, the kernel to
// take is v1.1.84:src/ds4/ds4_iq.cu's mv_heads_kernel family.
// The offsets each head gets are src/ling/ling_mv_heads.hpp's - w_stride and xq_stride in bytes, xd_stride and y_stride
// in float elements, the units mv_heads_kernel's own pointer arithmetic gives them - and the head is filled from them
// member by member; tests/ling_mv_heads_test.cpp holds that to it without a card, tests/ling_mv_heads_parity_test.cu
// bit-compares the calls with a card.
#include "ds4_iq.cuh"    // (this folder's: src/ds4/ds4_iq.cuh and the declaration defined below)
#include "ling_mv_heads.hpp"

#include <algorithm>

namespace maya::ds4::gguf::iq {
namespace {
constexpr int kMvChunk = 64;   // (mv()'s own ceiling: more than 64 jobs a call it refuses (src/ds4/ds4_iq.cu:2572-2573)
                               //  and inside one call it splits by type into kMaxJobs a launch - so this loop chunks
                               //  only at what mv takes, exactly as the hand-built reference does (hy4_model.cu:5560),
                               //  rather than duplicating kMaxJobs here)
}  // namespace

bool mv_heads(const MvJob& b, int H, size_t w_stride, size_t xq_stride, size_t xd_stride, size_t y_stride,
              cudaStream_t s) {
    if (H <= 0 || b.n <= 0) return false;
    for (int h0 = 0; h0 < H; h0 += kMvChunk) {
        MvJob jobs[kMvChunk];
        const int nh = std::min(H - h0, kMvChunk);
        for (int i = 0; i < nh; ++i) {   // (job h = b with the h-th head's offsets, each in its member's units)
            MvJob j = b;
            const MvHeadPtrs p = mv_head_ptrs(b.w, b.xq, b.xd, b.y, h0 + i, w_stride, xq_stride, xd_stride, y_stride);
            j.w = p.w, j.xq = p.xq, j.xd = p.xd, j.y = p.y;
            jobs[i] = j;
        }
        if (!mv(jobs, nh, s)) return false;   // (a type or size mv refuses: the same false mv_heads gives)
    }
    return true;
}

}  // namespace maya::ds4::gguf::iq
