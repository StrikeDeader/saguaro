// src/core/park_numa_test.cpp - SAGUARO_PARK_NUMA (X3): the enable gate, the pool unchanged with the hooks off,
// and - on a multi-node box - fresh binding, the block tags and the local-first take.  CPU only; the pool and the
// hooks are the ones in conversation_buffer.hpp, the placement is raw syscalls (src/platform/numa.cpp).
#include "saguaro_qfn/core/park_numa.hpp"
#include "saguaro_qfn/core/conversation_buffer.hpp"
#include "saguaro_qfn/platform/numa.hpp"
#include "saguaro_qfn/platform/numa_cpus.hpp"

#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace strata::core;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
void stats(unsigned long long& takes, unsigned long long& local, unsigned long long& binds) {
    parked_block_pool_numa_stats(takes, local, binds);
}
constexpr size_t kBlock = 16u << 20;
} // namespace

int main() {
    // (1) the gate: unset and 0 keep everything off, with the hooks never installed
    ::unsetenv("SAGUARO_PARK_NUMA");
    std::string why;
    check(!park_numa_enable(why) && why.find("unset") != std::string::npos, "unset: off, and it says so");
    check(!park_numa_hooks_in(), "unset: no hooks installed");
    ::setenv("SAGUARO_PARK_NUMA", "0", 1);
    check(!park_numa_enable(why), "0: off");

    // (2) hooks off: the pool is the old LIFO through the buffer allocator
    {
        uint8_t* pb = nullptr;
        { ConversationBuffer a; a.resize_for_overwrite(kBlock);
          a.visit(0, kBlock, [&](uint8_t* p, size_t n, size_t) { std::memset(p, 1, n); return true; }); }
        { ConversationBuffer b; b.resize_for_overwrite(kBlock);
          b.visit(0, kBlock, [&](uint8_t* p, size_t n, size_t) { std::memset(p, 2, n); return true; });
          b.visit(0, 1, [&](uint8_t* p, size_t, size_t) { pb = p; return true; }); }
        unsigned long long t0, l0, b0, t1, l1, b1;
        stats(t0, l0, b0);
        ConversationBuffer c;
        c.resize_for_overwrite(kBlock);
        uint8_t* pc = nullptr;
        c.visit(0, 1, [&](uint8_t* p, size_t, size_t) { pc = p; return true; });
        stats(t1, l1, b1);
        check(t1 == t0 + 1, "pool take counted");
        check(pc == pb, "hooks off: the pool is the old LIFO");
    }

    // (3) the switch on
    ::setenv("SAGUARO_PARK_NUMA", "1", 1);
    const bool ok = park_numa_enable(why);
    if (strata::platform::numa_node_count() < 2) {
        check(!ok && why.find("one NUMA node") != std::string::npos, "single-node box: the switch says one node");
        std::printf("park_numa_test: %d checks passed (single NUMA node)\n", checks);
        return 0;
    }
    check(ok, "multi-node box: the switch turns on");
    check(park_numa_on() && park_numa_hooks() != nullptr, "hooks installed");
    std::printf("enable: %s\n", why.c_str());

    // (4) fresh segments bind local: park on node 0's CPUs, the first-touch pages land there
    const int nn = strata::platform::numa_node_count();
    const std::vector<int> n0 = strata::platform::numa_node_cpus(0);
    const std::vector<int> n1 = strata::platform::numa_node_cpus(nn - 1);
    if (!strata::platform::pin_this_thread(n0)) { std::printf("node cpus unavailable: skipping the node checks\n"); }
    else {
        parked_block_pool_trim(0);   // (drain the pool: the buffers above parked on the un-pinned thread's node)
        {
            ConversationBuffer a;
            a.resize_for_overwrite(kBlock);
            a.visit(0, kBlock, [&](uint8_t* p, size_t n, size_t) { std::memset(p, 7, n); return true; });   // first touch
            uint8_t* pa = nullptr;
            a.visit(0, 1, [&](uint8_t* p, size_t, size_t) { pa = p; return true; });
            // (sampled inside the block: the mbind range starts page-aligned, the allocator pointer need not be)
            const std::vector<uint64_t> ra = strata::platform::numa_resident_by_node(pa + (1u << 20), 14u << 20, 2u << 20);
            check(ra[0] > (7ull << 20) && ra[1] == 0, "a fresh segment parked on node 0 lands on node 0");
        }
        // (5) the pool aims takes at the taker: one block per node given back, a node-N taker takes its own first
        parked_block_pool_trim(0);   // (the block from (4) is a heap block: park one block per node and ONLY those)
        void* p0 = strata::platform::numa_map(kBlock, 0, false);
        void* p1 = strata::platform::numa_map(kBlock, nn - 1, false);
        if (p0 == nullptr || p1 == nullptr) check(false, "numa_map for the pool test");
        std::memset(p0, 0, 4096); std::memset(p1, 0, 4096);   // (tags are page-truth: an untouched block's node probe lies)
        parked_block_pool_give(p0);
        parked_block_pool_give(p1);
        if (!strata::platform::pin_this_thread(n1)) check(false, "pin to the far node");
        unsigned long long t0, l0, b0, t1, l1, b1;
        stats(t0, l0, b0);
        void* got = parked_block_pool_take();
        stats(t1, l1, b1);
        check(got == p1, "a take on the far node gets the far-node block first");
        check(t1 == t0 + 1 && l1 == l0 + 1, "the take and its local hit are counted");
        void* got2 = parked_block_pool_take();
        check(got2 == p0, "the leftover block still comes to a taker (the pool is not starved)");
        strata::platform::numa_unmap(p0);
        strata::platform::numa_unmap(p1);

        // (6) a ConversationBuffer parked on the far node: fresh (pool empty) -> bound far
        ConversationBuffer b;
        b.resize_for_overwrite(kBlock);
        b.visit(0, kBlock, [&](uint8_t* p, size_t n, size_t) { std::memset(p, 9, n); return true; });
        uint8_t* pb = nullptr;
        b.visit(0, 1, [&](uint8_t* p, size_t, size_t) { pb = p; return true; });
        const std::vector<uint64_t> res = strata::platform::numa_resident_by_node(pb + (1u << 20), 14u << 20, 2u << 20);
        check(res.size() > (size_t)(nn - 1) && res[(size_t)(nn - 1)] > (7ull << 20) && res[0] == 0,
              "a segment parked on the far node lands there");
    }

    std::printf("park_numa_test: %d checks passed (%d nodes)\n", checks, strata::platform::numa_node_count());
    return 0;
}
