// models/glimmer/glm_devbuf.hpp - a growable buffer over glm_mem's allocator (glm_model.cpp's DevBuf).
//
// Growth allocates the new buffer FIRST and frees the old one only after the new one is in hand, so an
// allocation that throws leaves the buffer (and its bytes) exactly as it was: a caller that keeps its old
// cap / generation then still points at live memory, and the next growth retries instead of reading a
// freed base.  The allocator is a trait so a CPU test can inject a failing one (glm_grow_fail_test).
#pragma once

#include "glimmer/glm_mem.hpp"

#include <cstddef>

namespace saguaro::model::glimmer {

template <typename Alloc>
struct DevBufT {
    void* p = nullptr;
    size_t bytes = 0;
    DevBufT() = default;
    DevBufT(const DevBufT&) = delete;   // (it owns p)
    DevBufT& operator=(const DevBufT&) = delete;
    void ensure(size_t want) {
        if (want <= bytes) return;
        void* np = Alloc::alloc(want);
        Alloc::free(p);
        p = np;
        bytes = want;
    }
    ~DevBufT() { Alloc::free(p); }
    float* f() const { return (float*) p; }
};

struct GlmDevAlloc {
    static void* alloc(size_t bytes) { return ::glimmer::model::dev_alloc(bytes); }
    static void free(void* p) { ::glimmer::model::dev_free(p); }
};
struct GlmPinnedAlloc {
    static void* alloc(size_t bytes) { return ::glimmer::model::pinned_alloc(bytes); }
    static void free(void* p) { ::glimmer::model::pinned_free(p); }
};

using DevBuf = DevBufT<GlmDevAlloc>;

}  // namespace saguaro::model::glimmer
