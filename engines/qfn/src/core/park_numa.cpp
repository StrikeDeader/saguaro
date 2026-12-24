// src/core/park_numa.cpp - see include/saguaro_qfn/core/park_numa.hpp (X3, 12-03).
#include "saguaro_qfn/core/park_numa.hpp"
#include "saguaro_qfn/core/conversation_buffer.hpp"
#include "saguaro_qfn/platform/numa.hpp"
#include "saguaro_qfn/platform/numa_cpus.hpp"

#include <atomic>
#include <cstdlib>
#include <cstdio>
#include <mutex>
#include <vector>

#if defined(__linux__)
#include <linux/mempolicy.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace strata::core {
namespace {

int node_of(const void* p) {
#if defined(__linux__)
    // the node of the RESIDENT page under `p` (the same move_pages family the park/restore figures use);
    // a hole or an unmapped address: -1
    int mode = -1;
    if (syscall(SYS_get_mempolicy, &mode, nullptr, 0ul, (unsigned long)p, MPOL_F_NODE | MPOL_F_ADDR) != 0)
        return -1;
    return mode;
#else
    (void) p;
    return -1;
#endif
}

int this_node() {
#if defined(__linux__)
    // the node of the CPU this thread is ON now (its stack page would lie after a migration)
    const int cpu = sched_getcpu();
    if (cpu >= 0) {
        static std::mutex mu;
        static std::vector<signed char> by_cpu;   // cpu -> node, built once from the node cpulists
        std::lock_guard<std::mutex> g(mu);
        if (by_cpu.empty()) {
            const int nn = strata::platform::numa_node_count();
            by_cpu.assign(1024, (signed char) -1);
            for (int n = 0; n < nn; ++n)
                for (const int c : strata::platform::numa_node_cpus(n))
                    if (c >= 0 && c < (int) by_cpu.size()) by_cpu[(size_t) c] = (signed char) n;
        }
        if (cpu < (int) by_cpu.size() && by_cpu[(size_t) cpu] >= 0) return by_cpu[(size_t) cpu];
    }
    const char local_stack_byte = 0;   // (fallback: the thread's own stack page, resident on its node)
    return node_of(&local_stack_byte);
#else
    return -1;
#endif
}

bool bind_local(void* p, size_t n) {
    const int nd = this_node();
    if (nd < 0) return false;
    // preferred, and MPOL_MF_MOVE: an off-pool block handed back by the allocator can carry pages that are
    // already resident on another node - move them (rare; the pool covers the common path)
    return strata::platform::numa_bind(p, (uint64_t) n, nd, false, nullptr, true);
}

ParkNumaHooks hooks() {
    return ParkNumaHooks{&node_of, &bind_local, &this_node};
}

std::atomic<bool> g_on{false};

} // namespace

bool park_numa_enable(std::string& why) {
    why.clear();
    const char* e = std::getenv("SAGUARO_PARK_NUMA");
    if (e == nullptr || std::atoi(e) == 0) { why = "off (SAGUARO_PARK_NUMA unset)"; return false; }
    if (strata::platform::numa_node_count() < 2) { why = "off: one NUMA node"; return false; }
    if (this_node() < 0) { why = "off: this box answers no NUMA node for a thread"; return false; }
    static const ParkNumaHooks h = hooks();
    park_numa_install(&h);
    g_on = true;
    why = "fresh 16 MiB parked segments bound to the parking thread's node, pool blocks tagged by node, takes local-first";
    return true;
}

bool park_numa_on() { return g_on.load(); }

} // namespace strata::core
