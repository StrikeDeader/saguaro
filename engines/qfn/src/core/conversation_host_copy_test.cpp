// src/core/conversation_host_copy_test.cpp - the threaded host memcpy worker (saguaro_qfn/core/host_copy.hpp), CPU only:
// the bytes a park/restore K/V copy moves, job split, thread count, and two callers at once (X3, 12-03).
#include "saguaro_qfn/core/host_copy.hpp"
#include "saguaro_qfn/core/conversation_buffer.hpp"
#include "saguaro_qfn/core/progress.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

using namespace strata::core;
using strata::core::conversation_detail::CopyJob;
using strata::core::conversation_detail::memcpy_jobs_on_threads;
using strata::core::conversation_detail::memcpy_jobs_pooled;
using strata::core::conversation_detail::copy_pool_threads;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

uint64_t mix(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33;
    return x;
}

// `n` bytes at `p`, from a position-dependent pattern (each job's own start matters)
void fill(uint8_t* p, size_t n, uint64_t seed) {
    for (size_t i = 0; i < n; ++i) p[i] = (uint8_t)(mix(seed + i) >> ((i & 7) * 5));
}
bool match(const uint8_t* p, const uint8_t* q, size_t n) { return std::memcmp(p, q, n) == 0; }
} // namespace

int main() {
    // (a) the restore shape: 16 MiB-ish segments plus odd tails, spread over threads, both wake shapes
    std::vector<uint8_t> src, dst;
    std::vector<CopyJob> jobs;
    const size_t segs = 6, tail = 3 * 1024 * 1024 + 777;
    size_t total = 0;
    for (size_t s = 0; s < segs; ++s) total += 4u << 20;
    total += tail;
    src.resize(total);
    dst.assign(total, 0);
    fill(src.data(), total, 20261203ull);
    size_t at = 0;
    for (size_t s = 0; s < segs; ++s) {
        jobs.push_back({dst.data() + at, src.data() + at, 4u << 20});
        at += 4u << 20;
    }
    jobs.push_back({dst.data() + at, src.data() + at, tail});

    const uint64_t beats0 = progress().beats.load();
    memcpy_jobs_on_threads(jobs, 8, true);
    check(match(dst.data(), src.data(), total), "segmented copy (wake on completion)");
    check(progress().beats.load() > beats0, "the copy beats for the watchdog");

    std::fill(dst.begin(), dst.end(), (uint8_t) 0);
    memcpy_jobs_on_threads(jobs, 8, false);
    check(match(dst.data(), src.data(), total), "segmented copy (20 ms ticks)");

    // more threads than jobs (the non-park-fast shape) and one thread (off)
    std::fill(dst.begin(), dst.end(), (uint8_t) 0);
    memcpy_jobs_on_threads(jobs, 16, false);
    check(match(dst.data(), src.data(), total), "more threads than jobs");
    std::fill(dst.begin(), dst.end(), (uint8_t) 0);
    memcpy_jobs_on_threads(jobs, 1, true);
    check(match(dst.data(), src.data(), total), "one thread");

    // a copy whose segments come from many buffers into one target (the image <-> pinned pool direction): the
    // segments of ONE part are separate blocks of ONE range, and the copy lands them back in place
    {
        std::vector<uint8_t> one(total), target(total, 0);
        fill(one.data(), total, 99ull);
        std::vector<std::vector<uint8_t>> blocks;
        std::vector<CopyJob> j2;
        size_t left = total, b = 0;
        while (left) {
            const size_t n = left > (1u << 20) ? (1u << 20) : left;
            blocks.emplace_back();
            blocks.back().assign(one.begin() + (std::ptrdiff_t)b, one.begin() + (std::ptrdiff_t)(b + n));
            j2.push_back({target.data() + b, blocks.back().data(), n});
            b += n; left -= n;
        }
        memcpy_jobs_on_threads(j2, 8, true);
        check(match(target.data(), one.data(), total), "gathered blocks land in place");
    }

    // two callers at once (a park's checkpoint copy racing a restore: each call has its own counters)
    {
        std::vector<uint8_t> sa(8u << 20), sb(8u << 20), da(8u << 20, 0), db(8u << 20, 0);
        fill(sa.data(), sa.size(), 1ull);
        fill(sb.data(), sb.size(), 2ull);
        std::vector<CopyJob> ja{{da.data(), sa.data(), sa.size()}}, jb{{db.data(), sb.data(), sb.size()}};
        std::thread ta([&] { memcpy_jobs_on_threads(ja, 4, true); });
        std::thread tb([&] { memcpy_jobs_on_threads(jb, 4, false); });
        ta.join();
        tb.join();
        check(match(da.data(), sa.data(), sa.size()) && match(db.data(), sb.data(), sb.size()),
              "two threaded copies at once");
    }

    // empty: returns at once (transfer_jobs never calls it empty, but a caller must not hang)
    memcpy_jobs_on_threads({}, 8, true);
    memcpy_jobs_pooled({}, 8);
    check(true, "empty job list returns");

    // (b) the persistent pool (SAGUARO_RESTORE_BATCH): same bytes, threads reused, the batched gather shape
    {
        std::fill(dst.begin(), dst.end(), (uint8_t) 0);
        memcpy_jobs_pooled(jobs, 4);
        check(match(dst.data(), src.data(), total), "pooled copy");
        const long threads1 = copy_pool_threads();
        std::fill(dst.begin(), dst.end(), (uint8_t) 0);
        memcpy_jobs_pooled(jobs, 8);          // grows the pool once; the next calls reuse it
        check(match(dst.data(), src.data(), total), "pooled copy after growing");
        std::fill(dst.begin(), dst.end(), (uint8_t) 0);
        memcpy_jobs_pooled(jobs, 8);
        check(match(dst.data(), src.data(), total), "pooled copy reuses the pool");
        check(copy_pool_threads() == std::max(threads1, 8L), "the pool keeps its threads");
        check(copy_pool_threads() < 100, "no threads leak per call");

        // two callers at once: one holds the pool, the other takes fresh threads (fallback), both land
        std::vector<uint8_t> s2(16u << 20), d2(16u << 20, 0);
        fill(s2.data(), s2.size(), 41ull);
        std::vector<CopyJob> jp{{d2.data(), s2.data(), s2.size()}};
        std::vector<uint8_t> d3(16u << 20, 0);
        std::vector<CopyJob> jq{{d3.data(), s2.data(), s2.size()}};
        std::thread ta([&] { memcpy_jobs_pooled(jp, 4); });
        std::this_thread::sleep_for(std::chrono::milliseconds(5));   // (ta holds the pool: tb must take the fallback)
        memcpy_jobs_pooled(jq, 4);
        ta.join();
        check(match(d2.data(), s2.data(), s2.size()) && match(d3.data(), s2.data(), s2.size()),
              "pool caller and fallback caller both land");

        // the batched RESTORE shape at the gather level: five parts of different sizes, ONE job list -
        // the small parts ride the threads with the big ones (the 39 single memcpys batch away)
        {
            std::vector<ConversationBuffer> parts(5);
            std::vector<std::vector<uint8_t>> pool(5);
            const size_t sz[5] = {(4u << 20) + 12345, 4u << 20, 2u << 20, 2u << 20, 256u << 10};
            std::vector<CopyJob> batch;
            size_t bt = 0;
            for (size_t i = 0; i < parts.size(); ++i) {
                parts[i].resize_for_overwrite(sz[i]);
                pool[i].assign(sz[i], 0);
                bt += sz[i];
            }
            // write the image bytes THROUGH the buffers (their segments), then gather
            for (size_t i = 0; i < parts.size(); ++i)
                parts[i].visit(0, sz[i], [&](uint8_t* p, size_t n, size_t at) {
                    fill(p, n, 7700ull + i * 1000003ull + at);
                    return true;
                });
            for (size_t i = 0; i < parts.size(); ++i)
                parts[i].visit(0, sz[i], [&](const uint8_t* p, size_t n, size_t at) {
                    batch.push_back({pool[i].data() + at, p, n});
                    return true;
                });
            memcpy_jobs_pooled(batch, 8);
            bool ok = true;
            for (size_t i = 0; i < parts.size(); ++i) {
                std::vector<uint8_t> want(sz[i]);
                fill(want.data(), sz[i], 7700ull + i * 1000003ull);
                size_t o = 0;
                parts[i].visit(0, sz[i], [&](const uint8_t* p, size_t n, size_t) {
                    if (std::memcmp(pool[i].data() + o, p, n) != 0) ok = false;
                    o += n;
                    return true;
                });
            }
            check(ok && bt > 0, "batched layer parts land in place");
        }
    }

    std::printf("conversation_host_copy_test: %d checks passed\n", checks);
    return 0;
}
