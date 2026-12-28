// A failed growth must leave a usable state (PLAN-gl-grow-fail-141): DevBufT::ensure and WorkT::owned
// allocate the new buffer before freeing the old one, keep cap at the old size until every buffer holds
// the new one, and re-point p[] as each buffer grows - so a throw mid-growth keeps every pointer live
// and the next growth retries.  The allocator is injected (glm_devbuf.hpp's trait), failing on a chosen
// allocation call; without the fix the old buffer is freed first, cap advances with p[] dangling, and
// these checks fail.  CPU only: no device, no pack, no fixtures.
#include "glimmer/glm_work.hpp"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <cstring>
#include <set>
#include <stdexcept>

namespace sg = saguaro::model::glimmer;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                 \
    do {                                                              \
        ++g_checks;                                                   \
        if (!(c)) {                                                   \
            ++g_fail;                                                 \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                                \
        }                                                              \
    } while (0)

// An allocator that tracks live pointers (a double free or a free of a foreign pointer fails the test)
// and refuses the allocation call numbered fail_at (0: never; the count is absolute, so a test can fail
// the Nth allocation of a growth, not just the first).
struct FailAlloc {
    static inline int calls = 0;
    static inline int fail_at = 0;
    static inline std::set<void*> live;
    static inline int bad_free = 0;
    static void reset() { calls = 0, fail_at = 0, live.clear(), bad_free = 0; }
    static void* alloc(size_t bytes) {
        ++calls;
        if (calls == fail_at) throw std::runtime_error("injected allocation failure");
        void* p = std::malloc(bytes ? bytes : 1);
        if (!p) throw std::runtime_error("malloc refused");
        live.insert(p);
        return p;
    }
    static void free(void* p) {
        if (!p) return;
        if (live.erase(p) != 1) ++bad_free;
        std::free(p);
    }
};

using FailBuf = sg::DevBufT<FailAlloc>;
using FailWork = sg::WorkT<FailAlloc, FailAlloc>;

bool throws(std::function<void()> fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

sg::Dims dims() {
    sg::Dims d;
    d.E = 16, d.hd = 4, d.heads = 2, d.kv_n = 1, d.qdim = 8, d.kdim = 8, d.f_n = 4, d.ff = 8;
    return d;
}

void check_synced(const FailWork& w, const char* what) {
    for (int b = 0; b < sg::kNBuf; ++b) {
        CHECK(w.p[b] == w.own[b].p, "%s: p[%d] not synced with own[%d].p", what, b, b);
        if (w.own[b].p) CHECK(FailAlloc::live.count(w.own[b].p) == 1, "%s: own[%d].p not live", what, b);
    }
}

int main() {
    // 1. DevBufT::ensure (the step_logits place in ensure_lanes, and every Work buffer in grow()):
    //    a failed growth keeps the old pointer, the old bytes and the old contents.
    {
        FailAlloc::reset();
        FailBuf logits;
        logits.ensure(256);
        CHECK(logits.p != nullptr && logits.bytes == 256, "initial ensure");
        std::memset(logits.p, 0x5A, 256);
        void* const old = logits.p;
        FailAlloc::fail_at = FailAlloc::calls + 1;   // the next allocation refuses
        CHECK(throws([&] { logits.ensure(512); }), "a failed ensure throws");
        CHECK(logits.p == old && logits.bytes == 256, "failed ensure keeps the old buffer and bytes");
        CHECK((unsigned char*) logits.p != nullptr && ((unsigned char*) logits.p)[0] == 0x5A &&
                  ((unsigned char*) logits.p)[255] == 0x5A,
              "failed ensure keeps the old contents");
        FailAlloc::fail_at = 0;
        logits.ensure(512);
        CHECK(logits.p != old && logits.bytes == 512 && FailAlloc::live.count(logits.p) == 1,
              "the retry after a failure grows");
        logits.ensure(512);
        logits.ensure(128);
        CHECK(logits.bytes == 512, "ensure at or below the held size is a no-op");
        CHECK(FailAlloc::bad_free == 0, "no bad free");
    }

    // 2. WorkT::owned (grow()): failure on the second buffer of a growth leaves cap at the old size and
    //    p[] on live buffers - the first buffer already grew, the rest did not.
    {
        FailAlloc::reset();
        FailWork w;
        w.d = dims();
        w.owned(1);
        CHECK(w.cap == 1 && w.pos != nullptr && w.pos_cap == 1, "initial owned(1)");
        check_synced(w, "owned(1)");
        FailAlloc::fail_at = FailAlloc::calls + 2;   // B_X grows, B_X2 refuses
        CHECK(throws([&] { w.owned(2); }), "a failed owned throws");
        CHECK(w.cap == 1, "failed owned keeps the old cap");
        CHECK(w.own[sg::B_X].bytes == sg::buf_bytes(sg::B_X, w.d, 2) && w.p[sg::B_X] == w.own[sg::B_X].p,
              "the grown buffer's p[] follows it, not the freed old base");
        CHECK(w.own[sg::B_X2].bytes == sg::buf_bytes(sg::B_X2, w.d, 1), "the refused buffer keeps its old size");
        check_synced(w, "failed owned(2)");
        FailAlloc::fail_at = 0;
        w.owned(2);
        CHECK(w.cap == 2 && w.pos_cap == 2, "the retry after a failure grows");
        check_synced(w, "owned(2) retry");
        CHECK(FailAlloc::bad_free == 0, "no bad free");
    }

    // 3. WorkT::owned with the stage route: failure on step_in (after every own[] buffer) likewise
    //    keeps the old cap with p[] synced.
    {
        FailAlloc::reset();
        FailWork w;
        w.d = dims();
        w.staged = true, w.layers = 1;
        w.owned(1);
        CHECK(w.cap == 1 && w.step_in.bytes == sg::staged_bytes(w.d, 1, 1), "staged owned(1)");
        int growing = 0;   // every own[] buffer that will allocate, then step_in refuses
        for (int b = 0; b < sg::kNBuf; ++b)
            if (sg::buf_bytes(b, w.d, 33) > w.own[b].bytes) ++growing;
        FailAlloc::fail_at = FailAlloc::calls + growing + 1;
        CHECK(throws([&] { w.owned(33); }), "a failed staged owned throws");
        CHECK(w.cap == 1, "failed staged owned keeps the old cap");
        check_synced(w, "failed staged owned(33)");
        FailAlloc::fail_at = 0;
        w.owned(33);
        CHECK(w.cap == 33 && w.step_in.bytes == sg::staged_bytes(w.d, 1, 33), "the staged retry grows");
        CHECK(FailAlloc::bad_free == 0, "no bad free");
    }

    // 4. WorkT::host: a refused pinned allocation keeps the old pos and pos_cap.
    {
        FailAlloc::reset();
        FailWork w;
        w.d = dims();
        w.host(1);
        CHECK(w.pos != nullptr && w.pos_cap == 1, "initial host(1)");
        void* const old = w.pos;
        FailAlloc::fail_at = FailAlloc::calls + 1;
        CHECK(throws([&] { w.host(2); }), "a failed host throws");
        CHECK(w.pos == old && w.pos_cap == 1, "failed host keeps the old pos and pos_cap");
        FailAlloc::fail_at = 0;
        w.host(2);
        CHECK(w.pos_cap == 2 && FailAlloc::live.count(w.pos) == 1, "the host retry grows");
        CHECK(FailAlloc::bad_free == 0, "no bad free");
    }

    if (g_fail)
        std::printf("glm_grow_fail_test: %d of %d checks failed\n", g_fail, g_checks);
    else
        std::printf("glm_grow_fail_test: OK (%d checks)\n", g_checks);
    return g_fail != 0;
}
