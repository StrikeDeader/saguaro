// src/mm3/mm3_kv_relief.hpp - the K/V growth's relief hook: the caches a growing conversation's K/V takes from
// before a request is refused (Ken 12-07 RULE memory: context-wins-over-caches).
//
// QFN's design, ported (engines/qfn/src/core/layer.cpp:1656-1680 set_host_relief/host_relief; the relief callback
// the serve loop registers, saguaro/q1-int-135d's engines/qfn/src/program/generate.cpp:7512; GLM's twin
// include/saguaro/core/kv_relief.hpp): a host K/V grow that cannot pin for lack of RAM asks HERE first, and the
// answer walks the EVICTABLE consumers in order of cheapest to refetch - never by refusing while a cache could
// still give way.  MM3's seam is the elastic host K/V's registration (src/mm3/mm3_model.cu's kvh_ensure, where
// QFN's host_make_room - engines/qfn/src/core/layer.cpp:1135 - sits before its grow pins).
//
// The serve loop registers the walk (src/mm3/mm3_main.cpp: the parked conversations' host K/V, least recently
// used first, each reading from token 0 - or its saved file - when it comes back); a build without a
// registration answers 0 and the pin refuses as it always did.  Header-only host code (no CUDA dependency), the
// house way of the small policy headers, so a CPU test can hold it.
#pragma once

#include <cstdint>
#include <functional>
#include <mutex>
#include <utility>

namespace mm3 {

/// The relief: `bytes` of pinned RAM a growing conversation's K/V could not pin, `growing` the sequence whose
/// K/V is growing (the walk never takes from it); the answer is the bytes the evictable consumers handed back
/// (0 when none could - the caller then refuses, with the numbers).
using KvRelief = std::function<uint64_t(uint64_t bytes, int growing)>;

inline std::mutex& kv_relief_mu() {
    static std::mutex m;
    return m;
}

inline KvRelief& kv_relief_fn() {
    static KvRelief f;
    return f;
}

/// The serve loop's walk, installed for the engine's life (QFN's set_host_relief); nullptr removes it.
inline void set_kv_relief(KvRelief f) {
    std::lock_guard<std::mutex> lk(kv_relief_mu());
    kv_relief_fn() = std::move(f);
}

/// What the registered walk hands back for `bytes` (0 with none registered).  The caller holds no lock across
/// the call: the walk runs the engine's own consumers, on the thread that asked (QFN's shape).
inline uint64_t kv_relief(uint64_t bytes, int growing) {
    KvRelief f;
    {
        std::lock_guard<std::mutex> lk(kv_relief_mu());
        f = kv_relief_fn();
    }
    return f ? f(bytes, growing) : 0;
}

}  // namespace mm3