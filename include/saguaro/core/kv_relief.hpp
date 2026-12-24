// include/saguaro/core/kv_relief.hpp - the K/V growth's relief hook: the caches a growing conversation's K/V takes
// from before a request is refused (Ken 12-07 RULE memory: context-wins-over-caches).
//
// QFN's design, ported (engines/qfn/src/core/layer.cpp:1656-1680 set_host_relief/host_relief, declared
// engines/qfn/include/saguaro_qfn/core/layer.hpp:521-522; the relief callback the serve loop registers,
// engines/qfn/src/program/generate.cpp:7512): a K/V host copy that cannot pin for lack of RAM asks HERE
// first, and the answer walks the EVICTABLE consumers in order of cheapest to refetch - never by
// refusing while a cache could still give way.  The GLM engine's seam is the same one QFN's is: the
// granule pin of the latent cache's host copy (src/core/glm_model.cu's kv_pin, where QFN's
// host_make_room - engines/qfn/src/core/layer.cpp:1135 - sits before its grow pins).
//
// The serve loop registers the walk (src/program/generate.cpp: the expert RAM tier's pieces, the parked
// conversations, the checkpoints - each down to its floor); a build without a registration answers 0
// and the pin refuses as it always did.  Header-only host code (no CUDA dependency), the house way of
// the small policy headers, so a CPU test can hold it.
#pragma once

#include <cstdint>
#include <functional>
#include <mutex>
#include <utility>

namespace maya::core {

/// The relief: `bytes` of pinned RAM a growing conversation's K/V could not pin; the answer is the bytes
/// the evictable consumers handed back (0 when none could - the caller then refuses, with the numbers).
using KvRelief = std::function<uint64_t(uint64_t bytes)>;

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

/// What the registered walk hands back for `bytes` (0 with none registered).  The caller holds no lock
/// across the call: the walk runs the engine's own consumers, on the thread that asked (QFN's shape).
inline uint64_t kv_relief(uint64_t bytes) {
    KvRelief f;
    {
        std::lock_guard<std::mutex> lk(kv_relief_mu());
        f = kv_relief_fn();
    }
    return f ? f(bytes) : 0;
}

}  // namespace maya::core