// runtime/mem/include/saguaro/mem/binding_selftest_core.hpp - the shared remap-probe core (p3-binding-probe
// step 2; ref/ARCH-saguaro.md 5.5 condition 3 + section 20). ARCH 20: the bench `tools/bench/vmm_remap_bench.cu`
// and the engine's 10-iteration load-time self-test are "the same code" - this header holds that code so the bench
// (P2.5) and the engine's self-test share it instead of copying it (PLAN-p3-binding-probe step 2: "move the shared
// code into a header both use rather than copy it").
//
// The loop: reserve a VA window once - the stable addresses a captured graph keeps pointers into - then for each of
// `iterations` cycles map fresh physical chunks under it, write a deterministic pattern, read it back (the replay
// step), checksum it, and unmap. A checksum mismatch fails the probe. The VA window is reserved once and the physical
// chunks cycle under it, which is exactly the remap a conversation's row binding runs, so the loop proves the
// map/unmap cycle keeps the window's bytes intact at stable addresses.
//
// On gpu::fake (the CPU test) the replay step is a direct read-back: the fake resolves a range's addresses through
// its mapped chunks (src/gpu/fake/gpu_fake.hpp), and graph capture records nothing - no graph launch exists
// off-card. The real card's bench adds ARCH 20's items 2/3/5a - a captured attention-like graph replayed across a
// remap with a bitwise checksum, and the D-025 concurrent-kernel stall check - which is GPU work left to the manager
// (CB1); this core is the correctness skeleton both share.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "saguaro_qfn/core/vmm.hpp"

#include <cuda_runtime.h>

namespace saguaro::mem {
namespace binding_selftest_detail {

// A deterministic byte for chunk position (seed, i): an exact splitmix-style mix, so two chunks or two iterations
// never collide by construction and the check is bitwise.
inline uint8_t pattern_byte(uint64_t seed, uint64_t i) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + i * 0xD1B54A32D192ED03ull + 0x165667B19E3779F9ull;
    x ^= x >> 29;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 32;
    return (uint8_t) x;
}

inline uint64_t checksum(const uint8_t* p, size_t n) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001B3ull;
    }
    return h;
}

// One map / write / read-back / checksum / unmap cycle over the window's first `chunks` chunks. The window `r` is
// already reserved (its VA is stable); this maps fresh chunks under it, checks the bytes survive the cycle, and
// gives them back. False + `why` on the first failure; `host`/`back` are scratch buffers the caller keeps across
// cycles (no per-cycle allocation).
inline bool selftest_cycle(strata::core::VmmRange& r, uint64_t gran, int64_t chunks, uint64_t seed, std::string& why,
                           std::vector<uint8_t>& host, std::vector<uint8_t>& back) {
    const size_t bytes = (size_t) chunks * gran;
    host.resize(bytes);
    for (size_t i = 0; i < host.size(); ++i) host[i] = pattern_byte(seed, i);
    // map fresh physical chunks under the stable VA window (a take of 0 makes map_range allocate each chunk)
    if (!r.map_range(0, chunks, [] { return (strata::core::VmmChunk) 0; })) {
        why = std::string("map_range failed: ") + strata::core::vmm_last_error();
        return false;
    }
    if (cudaMemcpy(r.base(), host.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        why = "the host-to-device write into the window failed";
        return false;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        why = "the device sync after the write failed";
        return false;
    }
    // the replay step: read the window back through its (stable) addresses - the checksum the graph would write
    back.resize(bytes);
    if (cudaMemcpy(back.data(), r.base(), bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        why = "the device-to-host read-back of the window failed";
        return false;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        why = "the device sync after the read-back failed";
        return false;
    }
    const uint64_t got = checksum(back.data(), back.size());
    const uint64_t want = checksum(host.data(), host.size());
    if (got != want) {
        why = "the checksum changed across map/replay/unmap - the remap corrupted the window's bytes";
        return false;
    }
    // unmap: give the physical chunks back (the VA window stays reserved for the next cycle - the remap)
    for (int64_t i = 0; i < chunks; ++i) strata::core::vmm_chunk_free(r.unmap(i));
    return true;
}

}  // namespace binding_selftest_detail

// The shared core: `iterations` map/checksum/unmap cycles on device `dev`. True when every iteration's checksum
// matched; false + `why` on the first failure. `done` (optional) receives how many cycles completed (the load logs
// it); the bench (P2.5) wraps this same loop in ARCH 20's timing harness.
//
// Device pin (REVIEW-RESULT finding 4): the cycle's cudaMemcpy/cudaDeviceSynchronize run against the *current*
// device while the window is reserved on `dev`, and the load probes every visible device in turn - so with dev >= 0
// the current device is set to `dev` for the duration and the previous one restored on every exit path. dev < 0
// means "the current device" and changes nothing. Dormant today (the verdict table ships Unknown everywhere, so
// the self-test never runs); this makes it right when the manager fills the verdicts from REPORT-vmm-remap.md
// after CB0.
//
// A pin that cannot be taken fails the probe fast (REVIEW-RESULT nit 3): proceeding unpinned is not just a worse
// error - on a real multi-GPU card a peer-access copy could then succeed against the wrong current device and
// "pass" the checksum, so the cycles must only run with the pin held or with dev < 0. Failing here is the
// conservative direction either way (the probe answers pointer_table/copy, never remap, on a failed self-test).
inline bool binding_selftest_map_checksum_unmap(int dev, int iterations, int* done, std::string& why) {
    if (done != nullptr) *done = 0;
    if (iterations <= 0) {
        why = "the self-test was asked for no iterations";
        return false;
    }
    struct DeviceGuard {
        int prev = -1;
        bool held = false;
        ~DeviceGuard() {
            if (held) (void) cudaSetDevice(prev);
        }
    } dg;
    if (dev >= 0) {
        int cur = -1;
        if (cudaGetDevice(&cur) != cudaSuccess) {
            why = "could not read the current device, so the self-test cannot be pinned";
            return false;
        }
        if (cur != dev && cudaSetDevice(dev) != cudaSuccess) {
            why = "could not pin the self-test to device " + std::to_string(dev);
            return false;
        }
        if (cur != dev) {
            dg.prev = cur;
            dg.held = true;
        }
    }
    if (!strata::core::vmm_available(dev)) {
        why = std::string("VMM is not available on this device: ") + strata::core::vmm_reason(dev);
        return false;
    }
    const uint64_t gran = strata::core::vmm_granularity(dev);
    if (gran == 0) {
        why = "the VMM chunk granularity is 0";
        return false;
    }
    constexpr int64_t kChunks = 4;   // a few chunks per cycle (8 MiB at the cards' 2 MiB granularity)
    strata::core::VmmRange r;
    r.set_va_tag("binding selftest");
    if (!r.reserve((uint64_t) kChunks * gran, dev)) {
        why = std::string("reserving the self-test window failed: ") + strata::core::vmm_last_error();
        return false;
    }
    std::vector<uint8_t> host, back;
    for (int it = 0; it < iterations; ++it) {
        if (!binding_selftest_detail::selftest_cycle(r, gran, kChunks, (uint64_t) it + 1, why, host, back))
            return false;
        if (done != nullptr) *done = it + 1;
    }
    r.release();
    return true;
}

}  // namespace saguaro::mem