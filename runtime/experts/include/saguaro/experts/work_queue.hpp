// runtime/experts/include/saguaro/experts/work_queue.hpp - jobs 0..n-1 handed out to threads, one batch after another.
// QFN's claim (engines/qfn/src/prefill/prefill.cpp Stager::claim, src/kernels/cpu/pool.cpp ExpertPool::claim): batch
// number, count and next job in one word, so that a thread late from the last batch can never take a job of this one.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace saguaro::experts {

class WorkQueue {
public:
    static constexpr int kMaxJobs = 0xffff;
    /// Opens a batch of `n` jobs and returns its number; every job of the last batch must be done.  0: n is out of range.
    uint32_t open(int n) {
        if (n < 0 || n > kMaxJobs) return 0;
        uint32_t e = (uint32_t) (head_.load(std::memory_order_relaxed) >> 32) + 1;
        if (e == 0) e = 1;
        head_.store((uint64_t) e << 32 | (uint64_t) n << 16, std::memory_order_release);
        return e;
    }
    /// Up to `want` jobs in a row of batch `epoch`: the first one, `got` of them; -1: none left, or another batch.
    int claim(uint32_t epoch, int want, int& got) {
        uint64_t h = head_.load(std::memory_order_acquire);
        for (;;) {
            if ((uint32_t) (h >> 32) != epoch) return -1;
            const int n = (int) (h >> 16 & 0xffff), i = (int) (h & 0xffff);
            if (i >= n) return -1;
            got = std::min(std::max(want, 1), n - i);
            if (head_.compare_exchange_weak(h, h + (uint64_t) got, std::memory_order_acq_rel, std::memory_order_acquire)) return i;
        }
    }

private:
    std::atomic<uint64_t> head_{0};
};

}  // namespace saguaro::experts
