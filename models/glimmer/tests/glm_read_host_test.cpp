// models/glimmer/tests/glm_read_host_test.cpp - the wide read's host-side pieces, no card: the
// side -> ring copy's segment math (glm_read.hpp's glm_ring_copy_segments, what GLM_READ_RING_COPY's
// device copies move) and the ring view over the copied records.  The device copy itself is a
// d2d_async per segment; this test moves the same bytes with memcpy and holds the ring slot-for-slot
// against the direct layout, wrap and no-wrap.
#include "glimmer/kernels/glm_read.hpp"
#include "glimmer/kernels/glm_store.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

namespace gk = glimmer::kernels;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                  \
    do {                                               \
        ++g_checks;                                    \
        if (!(c)) {                                    \
            ++g_fail;                                  \
            std::fprintf(stderr, "FAIL %d: ", __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);         \
            std::fprintf(stderr, "\n");                \
        }                                              \
    } while (0)

// Move `m` records from a side buffer into a ring buffer, segment by segment, as read_attention does.
static void copy_side_to_ring(const void* side, void* ring, int64_t pos0, int64_t m, int64_t capacity, int64_t stride) {
    gk::GlmRingCopySeg segs[2];
    const int64_t nseg = gk::glm_ring_copy_segments(pos0, m, capacity, segs);
    if (nseg <= 0) return;
    int64_t src = 0;
    for (int64_t i = 0; i < nseg; ++i) {
        std::memcpy((char*) ring + (size_t) (segs[i].dst_slot * stride), (const char*) side + (size_t) (src * stride),
                    (size_t) (segs[i].count * stride));
        src += segs[i].count;
    }
}

int main() {
    // ---- the segment math: no wrap, wrap, exact fill, refusal shapes
    gk::GlmRingCopySeg segs[2];
    CHECK(gk::glm_ring_copy_segments(0, 256, 2064, segs) == 1 && segs[0].dst_slot == 0 && segs[0].count == 256,
          "from the start: one run");
    CHECK(gk::glm_ring_copy_segments(1808, 256, 2064, segs) == 1 && segs[0].dst_slot == 1808 && segs[0].count == 256,
          "ending exactly at the capacity: one run");
    CHECK(gk::glm_ring_copy_segments(1809, 256, 2064, segs) == 2 && segs[0].dst_slot == 1809 && segs[0].count == 255 &&
              segs[1].dst_slot == 0 && segs[1].count == 1,
          "one past the end: two runs, 255 + 1");
    CHECK(gk::glm_ring_copy_segments(2063, 256, 2064, segs) == 2 && segs[0].count == 1 && segs[1].count == 255,
          "starting on the last slot: 1 + 255");
    CHECK(gk::glm_ring_copy_segments(100, 2064, 2064, segs) == 2 && segs[0].count == 1964 && segs[1].count == 100,
          "a whole capacity: two runs");
    CHECK(gk::glm_ring_copy_segments(0, 2065, 2064, segs) == 0, "past the capacity: refused");
    CHECK(gk::glm_ring_copy_segments(-1, 16, 2064, segs) == 0, "negative pos0: refused");
    CHECK(gk::glm_ring_copy_segments(0, 0, 2064, segs) == 0, "empty chunk: refused");
    CHECK(gk::glm_ring_copy_segments(0, 16, 0, segs) == 0, "no capacity: refused");

    // ---- the moved bytes land on the positions the ring view reads
    const int64_t capacity = 32, stride = 4;   // stride here is in bytes
    for (const int64_t pos0 : {int64_t{0}, int64_t{7}, int64_t{30}, int64_t{31}, int64_t{32}, int64_t{100}}) {
        for (const int64_t m : {int64_t{1}, int64_t{2}, int64_t{5}, int64_t{32}}) {
            if (m > capacity) continue;
            std::vector<uint8_t> side((size_t) (m * stride));
            for (int64_t i = 0; i < m * stride; ++i) side[(size_t) i] = (uint8_t) (i * 7 + 1);
            std::vector<uint8_t> ring((size_t) (capacity * stride), 0);
            copy_side_to_ring(side.data(), ring.data(), pos0, m, capacity, stride);
            for (int64_t c = 0; c < m; ++c) {
                const int64_t slot = (pos0 + c) % capacity;
                CHECK(std::memcmp(ring.data() + (size_t) (slot * stride), side.data() + (size_t) (c * stride),
                                  (size_t) stride) == 0,
                      "pos0 %lld m %lld: chunk offset %lld lands on slot %lld", (long long) pos0, (long long) m,
                      (long long) c, (long long) slot);
            }
        }
    }

    // ---- the ring view over a copied chunk reads the chunk's records, in position order
    {
        const int64_t cap = 16, window = 14, nkv = 2, hd2 = 32;
        std::vector<uint8_t> kbuf((size_t) (cap * nkv * hd2 * 4), 0), vbuf((size_t) (cap * nkv * hd2 * 4), 0);
        gk::GlmRingStore st;
        st.k = kbuf.data(), st.v = vbuf.data(), st.capacity = cap, st.window = window;
        st.fmt = maya::kernels::kGlmKvF32;
        // side records for positions 12..15, one distinct byte per record, stride = nkv * 32 * 4 bytes
        const int64_t stride = nkv * hd2 * 4;
        std::vector<uint8_t> side_k((size_t) (4 * stride)), side_v((size_t) (4 * stride));
        for (int64_t c = 0; c < 4; ++c) {
            side_k[(size_t) (c * stride)] = (uint8_t) (0x40 + c);
            side_v[(size_t) (c * stride)] = (uint8_t) (0x80 + c);
        }
        copy_side_to_ring(side_k.data(), kbuf.data(), 12, 4, cap, stride);
        copy_side_to_ring(side_v.data(), vbuf.data(), 12, 4, cap, stride);
        // a view ending at position 15 spans [2, 15]: the copied positions 12..15 are its last four
        maya::kernels::GlmKvView v = gk::glm_ring_view(st, maya::kernels::GlmAttnShapes{1, nkv * 2, nkv, hd2}, 15, 0);
        CHECK(v.len == 14, "the view spans the window, not the capacity");
        for (int64_t c = 0; c < 4; ++c) {
            const uint8_t* rec = (const uint8_t*) v.k[0].base + (size_t) ((10 + c) * v.k[0].stride);
            CHECK(rec[0] == (uint8_t) (0x40 + c), "copied position %lld sits at its offset in the view",
                  (long long) (12 + c));
        }
        (void) vbuf;
    }

    // ---- the timing line and its predicate
    CHECK(gk::glm_read_timing_on("1") && !gk::glm_read_timing_on("0") && !gk::glm_read_timing_on(nullptr) &&
              !gk::glm_read_timing_on("yes"),
          "GLM_READ_TIMING is on for \"1\" only");
    CHECK(gk::glm_read_chunk_timing_line(1024, 256, 1, 512.0) == "glimmer read: pos 1024 n 256 passes 1 512.0 ms 500 tok/s",
          "the timing line carries positions, passes, wall clock and tok/s");
    CHECK(gk::glm_read_chunk_timing_line(0, 0, 0, 0.0).find("0 tok/s") != std::string::npos,
          "a degenerate chunk reports 0 tok/s, not a division by zero");

    if (g_fail) {
        std::fprintf(stderr, "glm_read_host_test: %d of %d checks FAILED\n", g_fail, g_checks);
        return 1;
    }
    std::printf("glm_read_host_test: %d checks passed\n", g_checks);
    return 0;
}
