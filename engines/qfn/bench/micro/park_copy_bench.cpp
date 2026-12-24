// bench/micro/park_copy_bench.cpp - X3 (12-03): the QFN conversation RESTORE's host copy, reproduced off the
// engine: one parked image of `--layers` K/V states, each part split into the engine's 16 MiB segments
// (ConversationBuffer), copied into contiguous pinned-pool stand-ins through the engine's own worker
// (saguaro_qfn/core/host_copy.hpp).  No CUDA, no GPU: the restore's host side is std::memcpy on threads.
//
// Scenarios (all move the same bytes):
//   single      - one memcpy per segment job: the engine's fallback for a part under the threaded threshold
//   per-part    - today's shape: one threaded call per big part (threads spawned per call), small parts single
//   batch-layer - SAGUARO_RESTORE_BATCH's shape: one threaded call per layer over all five parts
//   batch-all   - one threaded call for the whole image (the upper bound the batch is reaching for)
// plus a thread sweep, a cold (first-touch) vs warm pair, and the NUMA placement of the parked side.
#include "saguaro_qfn/core/host_copy.hpp"
#include "saguaro_qfn/core/conversation_buffer.hpp"
#include "saguaro_qfn/platform/numa.hpp"
#include "saguaro_qfn/platform/numa_cpus.hpp"

#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace strata::core;
using strata::core::conversation_detail::CopyJob;
using strata::core::conversation_detail::memcpy_jobs_on_threads;

namespace {
int64_t arg_i(int argc, char** argv, const char* name, int64_t dflt) {
    for (int a = 1; a + 1 < argc; ++a)
        if (std::strcmp(argv[a], name) == 0) return std::atoll(argv[a + 1]);
    return dflt;
}
bool has_flag(int argc, char** argv, const char* name) {
    return std::any_of(argv + 1, argv + argc, [name](char* a) { return std::strcmp(a, name) == 0; });
}

struct Part {
    ConversationBuffer img;              // the parked side (16 MiB segments, the engine's allocator)
    std::vector<uint8_t> pool;           // the pinned host K/V copy stand-in (contiguous, touched at build)
    size_t bytes = 0;
};
struct State { std::vector<Part> parts; };   // one QSA layer's five parts: k, v, k_scale, v_scale, pooled

uint64_t mix(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33;
    return x;
}

// the image's bytes, written once: a park's copy IS the parked page's first touch (SAGUARO_PARK_FAST)
void seed(ConversationBuffer& b, uint64_t seed) {
    b.visit(0, b.size(), [&](uint8_t* p, size_t n, size_t at) {
        for (size_t i = 0; i < n; ++i) p[i] = (uint8_t)(mix(seed + at + i) >> ((at + i) % 32));
        return true;
    });
}

std::vector<CopyJob> gather(Part& part) {
    std::vector<CopyJob> jobs;
    part.img.visit(0, part.bytes, [&](const uint8_t* p, size_t n, size_t at) {
        jobs.push_back({part.pool.data() + at, p, n});
        return true;
    });
    return jobs;
}

void add_residency(const ConversationBuffer& b, std::vector<uint64_t>& acc, size_t step) {
    b.visit(0, b.size(), [&](const uint8_t* p, size_t n, size_t) {
        const std::vector<uint64_t> v = strata::platform::numa_resident_by_node(p, n, step);
        if (acc.size() < v.size()) acc.resize(v.size(), 0);
        for (size_t k = 0; k < v.size(); ++k) acc[k] += v[k];
        return true;
    });
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
void report(const char* name, double ms, size_t bytes) {
    std::printf("%-12s %6.2f GB in %8.0f ms = %5.2f GB/s\n", name, (double) bytes / 1073741824.0, ms,
                ms > 0 ? (double) bytes / 1073741824.0 / (ms / 1000.0) : 0.0);
}
} // namespace

int main(int argc, char** argv) {
    const int64_t layers = arg_i(argc, argv, "--layers", 13);
    const int64_t kb = arg_i(argc, argv, "--kb", 96);             // MiB, per k and per v part
    const int64_t small = arg_i(argc, argv, "--small", 2);        // MiB, per scale part
    const int64_t thr = arg_i(argc, argv, "--threads", 8);        // SAGUARO_SNAPSHOT_COPY_THREADS' default
    const int64_t iters = arg_i(argc, argv, "--iters", 1);
    const int64_t build_node = arg_i(argc, argv, "--build-node", -1);
    const bool sweep = has_flag(argc, argv, "--sweep");
    const bool numa = has_flag(argc, argv, "--numa");

    const size_t big = (size_t) kb << 20, sm = (size_t) small << 20, tiny = (size_t) 256 << 10;
    size_t total = 0;

    // the parked side: pin THIS thread to `build_node` so the image's first touch (the seed below) lands there -
    // the engine parks from its serve thread, wherever that thread happens to run.
    if (build_node >= 0 && !strata::platform::pin_this_thread(strata::platform::numa_node_cpus((int) build_node)))
        std::printf("build-node %lld: pin refused\n", (long long) build_node);

    std::vector<State> image((size_t) layers);
    for (int64_t l = 0; l < layers; ++l) {
        const size_t sizes[5] = {big, big, sm, sm, tiny};
        State& state = image[(size_t) l];
        state.parts.resize(5);
        for (int p = 0; p < 5; ++p) {
            Part& part = state.parts[p];
            part.bytes = sizes[p];
            part.pool.resize(sizes[p]);                 // the pinned target: touched at load, as the engine's is
            part.img.resize_for_overwrite(sizes[p]);    // untouched pages: the seed is their first touch
            seed(part.img, 0x51f00dull + (uint64_t)(l * 8 + p));
        }
        total += 2 * big + 2 * sm + tiny;
    }
    if (build_node >= 0) {   // unpin again: the copy's threads spread over the whole box, as the engine's do
        cpu_set_t all;
        CPU_ZERO(&all);
        for (int c = 0; c < CPU_SETSIZE; ++c) CPU_SET(c, &all);
        if (sched_setaffinity(0, sizeof all, &all) != 0) std::printf("unpin refused\n");
    }

    std::printf("shape: %lld layers x {k,v: %lld MiB; scales: %lld MiB; pooled: 256 KiB} = %.2f GB, %lld parts\n",
                (long long) layers, (long long) kb, (long long) small, (double) total / 1073741824.0,
                (long long) layers * 5);

    auto copy_single = [&] {   // transfer's fallback: one runtime memcpy per segment job
        for (auto& st : image) for (auto& part : st.parts)
            for (const CopyJob& j : gather(part)) std::memcpy(j.dst, j.src, j.n);
    };
    const size_t kThreaded = (size_t) 4 << 20;   // park_fast's threshold: under it, one thread
    auto copy_per_part = [&] {
        for (auto& st : image) for (auto& part : st.parts) {
            if (part.bytes < kThreaded)
                for (const CopyJob& j : gather(part)) std::memcpy(j.dst, j.src, j.n);
            else
                memcpy_jobs_on_threads(gather(part), (int) thr, true);
        }
    };
    auto copy_batch_layer = [&] {
        for (auto& st : image) {
            std::vector<CopyJob> jobs;
            for (auto& part : st.parts) for (const CopyJob& j : gather(part)) jobs.push_back(j);
            memcpy_jobs_on_threads(jobs, (int) thr, true);
        }
    };
    auto copy_batch_all = [&] {
        std::vector<CopyJob> jobs;
        for (auto& st : image) for (auto& part : st.parts) for (const CopyJob& j : gather(part)) jobs.push_back(j);
        memcpy_jobs_on_threads(jobs, (int) thr, true);
    };
    auto copy_pool_layer = [&] {   // SAGUARO_RESTORE_BATCH's exact shape: batch per layer, on the persistent pool
        for (auto& st : image) {
            std::vector<CopyJob> jobs;
            for (auto& part : st.parts) for (const CopyJob& j : gather(part)) jobs.push_back(j);
            memcpy_jobs_pooled(jobs, (int) thr);
        }
    };

    for (int64_t it = 0; it < iters; ++it) {
        auto t0 = std::chrono::steady_clock::now(); copy_per_part();  report("cold perpart", ms_since(t0), total);
        t0 = std::chrono::steady_clock::now(); copy_batch_all();      report("cold b-all", ms_since(t0), total);
        auto t0p = std::chrono::steady_clock::now(); copy_pool_layer(); report("pool layer", ms_since(t0p), total);
        for (int64_t r = 0; r < 2; ++r) {
            t0 = std::chrono::steady_clock::now(); copy_single();      report("single", ms_since(t0), total);
            t0 = std::chrono::steady_clock::now(); copy_per_part();    report("warm perpart", ms_since(t0), total);
            t0 = std::chrono::steady_clock::now(); copy_batch_layer(); report("batch-layer", ms_since(t0), total);
            t0 = std::chrono::steady_clock::now(); copy_batch_all();   report("warm b-all", ms_since(t0), total);
            t0 = std::chrono::steady_clock::now(); copy_pool_layer();  report("pool layer", ms_since(t0), total);
        }
    }

    if (sweep) {
        std::vector<CopyJob> jobs;
        for (auto& st : image) for (auto& part : st.parts) for (const CopyJob& j : gather(part)) jobs.push_back(j);
        for (int n : {1, 2, 4, 6, 8, 12, 16, 24}) {
            const auto t0 = std::chrono::steady_clock::now();
            memcpy_jobs_on_threads(jobs, n, true);
            report(("sweep" + std::to_string(n)).c_str(), ms_since(t0), total);
        }
    }

    if (numa) {
        std::vector<uint64_t> acc;
        for (auto& st : image) for (auto& part : st.parts) add_residency(part.img, acc, (size_t) 2 << 20);
        std::printf("image pages per node (2 MiB samples):");
        for (size_t k = 0; k < acc.size(); ++k) std::printf(" %zu=%.0f MB", k, (double) acc[k] / 1048576.0);
        acc.assign((size_t) strata::platform::numa_node_count() + 1, 0);
        for (auto& st : image) for (auto& part : st.parts) {
            const std::vector<uint64_t> v =
                strata::platform::numa_resident_by_node(part.pool.data(), part.bytes, (size_t) 2 << 20);
            for (size_t k = 0; k < v.size() && k < acc.size(); ++k) acc[k] += v[k];
        }
        std::printf("\npool pages per node:");
        for (size_t k = 0; k < acc.size(); ++k) std::printf(" %zu=%.0f MB", k, (double) acc[k] / 1048576.0);
        std::printf("\n");
    }
    return 0;
}
