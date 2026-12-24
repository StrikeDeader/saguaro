// src/platform/gpu_numa_test.cpp - SAGUARO_NUMA_CARD's pure helpers and the bind decision (CPU only, no sysfs),
// and (Linux, 2+ nodes) the live read-back: the node CPUs the process may use, the decision on them, and a thread
// pinned to the chosen node and read back.  The matrix is PR 607's (cpu_topology_test.cpp's test_linux_numa_helpers /
// test_decide_linux_numa_node) minus the page-cache branch this tree does not port: every shape that must refuse the
// bind, and the one that must make it.
#include "saguaro_qfn/platform/gpu_numa.hpp"
#include "saguaro_qfn/platform/numa_cpus.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

namespace {
int fails = 0;
#define CHECK(c)                                                                    \
    do {                                                                            \
        if (!(c)) {                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);       \
            ++fails;                                                                \
        }                                                                           \
    } while (0)
}  // namespace

static void test_helpers() {
    using namespace strata::platform;
    // normalize_pci_sysfs_bdf: 8-digit/4-digit/>16-bit domains, lowercase hex, real function preserved, strict validation.
    CHECK(normalize_pci_sysfs_bdf("00000000:B8:00.0") == "0000:b8:00.0");
    CHECK(normalize_pci_sysfs_bdf("0000:3b:00.1") == "0000:3b:00.1");
    CHECK(normalize_pci_sysfs_bdf("00010000:00:00.2") == "10000:00:00.2");
    CHECK(normalize_pci_sysfs_bdf("0:AF:1F.7") == "0000:af:1f.7");
    CHECK(normalize_pci_sysfs_bdf("1a:01:02.3") == "001a:01:02.3");
    CHECK(normalize_pci_sysfs_bdf("  000012AB:3C:1F.7 \n") == "12ab:3c:1f.7");
    for (const char* bad : {
             static_cast<const char*>(nullptr),
             "",
             "   ",
             "0000:00:00",
             "0000:0:00.0",
             "0000:00:0.0",
             "0000:00:00.00",
             ":00:00.0",
             "000000000:00:00.0",
             "0000:GG:00.0",
             "000g:00:00.0",
             "0000:00:20.0",
             "0000:00:ff.0",
             "0000:00:00.8",
             "0000:00:00.a",
             "0000:00:00.0:1",
         }) {
        CHECK(normalize_pci_sysfs_bdf(bad).empty());
    }

    // is_gpu_numa_card_on: exactly "1" (whitespace around it ignored); everything else off.
    CHECK(!is_gpu_numa_card_on(nullptr));
    CHECK(!is_gpu_numa_card_on(""));
    CHECK(!is_gpu_numa_card_on("   "));
    CHECK(!is_gpu_numa_card_on("0"));
    CHECK(!is_gpu_numa_card_on("off"));
    CHECK(!is_gpu_numa_card_on("on"));
    CHECK(!is_gpu_numa_card_on("true"));
    CHECK(!is_gpu_numa_card_on("12"));
    CHECK(!is_gpu_numa_card_on("01"));
    CHECK(is_gpu_numa_card_on("1"));
    CHECK(is_gpu_numa_card_on(" 1 "));
    CHECK(is_gpu_numa_card_on("\t1\n"));

    // parse_linux_numa_node: non-negative in [0, 4096) with optional surrounding whitespace only.
    CHECK(parse_linux_numa_node("0\n") == 0);
    CHECK(parse_linux_numa_node("1") == 1);
    CHECK(parse_linux_numa_node(" 2 \n") == 2);
    CHECK(parse_linux_numa_node("4095\r\n") == 4095);
    CHECK(parse_linux_numa_node("4096") == -1);
    CHECK(parse_linux_numa_node("-1\n") == -1);
    CHECK(parse_linux_numa_node("") == -1);
    CHECK(parse_linux_numa_node(nullptr) == -1);
    CHECK(parse_linux_numa_node(" \t\n") == -1);
    CHECK(parse_linux_numa_node("abc") == -1);
    CHECK(parse_linux_numa_node("1abc") == -1);
    CHECK(parse_linux_numa_node("0 1") == -1);
    CHECK(parse_linux_numa_node("99999") == -1);
    CHECK(parse_linux_numa_node("99999999999999999999999") == -1);

    // parse_proc_status_mems_allowed: strict parsing of Mems_allowed_list.
    std::vector<int> mems = {99};
    CHECK(parse_proc_status_mems_allowed("Name:\tstrata-poly\nMems_allowed:\t00000003\nMems_allowed_list:\t0-1\n", mems));
    CHECK((mems == std::vector<int>{0, 1}));

    CHECK(parse_proc_status_mems_allowed("Mems_allowed_list:\t1\n", mems));
    CHECK((mems == std::vector<int>{1}));

    CHECK(parse_proc_status_mems_allowed("Name:\tapp\nMems_allowed_list: 0,2\r\nThreads:\t8\n", mems));
    CHECK((mems == std::vector<int>{0, 2}));

    // Missing line clears out and returns false.
    mems = {0, 1};
    CHECK(!parse_proc_status_mems_allowed("Name:\tstrata-poly\nCpus_allowed_list:\t0-207\n", mems));
    CHECK(mems.empty());

    // Prefix must match start of line.
    CHECK(!parse_proc_status_mems_allowed("OtherMems_allowed_list:\t0-1\n", mems));
    CHECK(mems.empty());

    // Malformed / hostile values return false and clear out.
    for (const char* bad : {
             "Mems_allowed_list:\t\n",
             "Mems_allowed_list:\tabc\n",
             "Mems_allowed_list:\t0,abc\n",
             "Mems_allowed_list:\t0-1-2\n",
             "Mems_allowed_list:\t5-2\n",
             "Mems_allowed_list:\t-1\n",
             "Mems_allowed_list:\t0,,1\n",
             "Mems_allowed_list:\t0,1,\n",
             "Mems_allowed_list:\t4096\n",
         }) {
        mems = {0};
        CHECK(!parse_proc_status_mems_allowed(bad, mems));
        CHECK(mems.empty());
    }
    CHECK(!parse_proc_status_mems_allowed(nullptr, mems));
    CHECK(mems.empty());

    // parse_linux_id_list loose: the cpulist shape keeps what parses, skips the rest.
    std::vector<int> ids;
    CHECK(parse_linux_id_list("0-3,x,8-9", 1024, 1024, 1024, false, ids));
    CHECK((ids == std::vector<int>{0, 1, 2, 3, 8, 9}));
    CHECK(!parse_linux_id_list("x", 1024, 1024, 1024, false, ids));
    CHECK(ids.empty());
}

static void test_decision() {
    using namespace strata::platform;
    auto make_cpus = [](int base, int count) {
        std::vector<int> v;
        v.reserve(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) v.push_back(base + i);
        return v;
    };
    auto base_two_node = [&]() {
        GpuNumaBindInput in{};
        in.enabled = true;
        in.threads = 8;
        in.node_allowed_cpus = {make_cpus(0, 16), make_cpus(16, 16)};
        in.mems_known = true;
        in.mems_allowed = {0, 1};
        return in;
    };

    // 1. Single NUMA node -> kNone (the single-socket box: a no-op).
    {
        GpuNumaBindInput in = base_two_node();
        in.node_allowed_cpus = {make_cpus(0, 16)};
        in.gpu_nodes = {0};
        const GpuNumaBindDecision d = decide_gpu_numa_bind(in);
        CHECK(d.node == -1 && d.reason == GpuNumaBindReason::kNone);
    }

    // 2. The switch off (SAGUARO_NUMA_CARD unset or not "1") -> kNone whatever the cards say.
    {
        GpuNumaBindInput in = base_two_node();
        in.enabled = false;
        in.gpu_nodes = {1};
        const GpuNumaBindDecision d = decide_gpu_numa_bind(in);
        CHECK(d.node == -1 && d.reason == GpuNumaBindReason::kNone);
    }

    // 3. Already constrained to 1 node (external taskset/numactl/cpuset) -> kNone (do not override).
    {
        GpuNumaBindInput in = base_two_node();
        in.node_allowed_cpus = {make_cpus(0, 16), {}};
        in.gpu_nodes = {0};
        const GpuNumaBindDecision d = decide_gpu_numa_bind(in);
        CHECK(d.node == -1 && d.reason == GpuNumaBindReason::kNone);
    }

    // 4. Two nodes, one card on node 1 -> {1, kGpuNode}.
    {
        GpuNumaBindInput in = base_two_node();
        in.gpu_nodes = {1};
        const GpuNumaBindDecision d = decide_gpu_numa_bind(in);
        CHECK(d.node == 1 && d.reason == GpuNumaBindReason::kGpuNode);
    }

    // 5. No cards at all (the node list empty) -> kNone.
    {
        GpuNumaBindInput in = base_two_node();
        in.gpu_nodes = {};
        const GpuNumaBindDecision d = decide_gpu_numa_bind(in);
        CHECK(d.node == -1 && d.reason == GpuNumaBindReason::kNone);
    }

    // 6. Multi-GPU on one node {0, 0} -> {0, kGpuNode}.
    {
        GpuNumaBindInput in = base_two_node();
        in.gpu_nodes = {0, 0};
        const GpuNumaBindDecision d = decide_gpu_numa_bind(in);
        CHECK(d.node == 0 && d.reason == GpuNumaBindReason::kGpuNode);
    }

    // 7. Multi-GPU cross-NUMA {0, 1} -> refuses the bind (stays unbound).
    {
        GpuNumaBindInput in = base_two_node();
        in.gpu_nodes = {0, 1};
        const GpuNumaBindDecision d = decide_gpu_numa_bind(in);
        CHECK(d.node == -1 && d.reason == GpuNumaBindReason::kNone);
    }

    // 8. Unknown GPU node {-1} or {1, -1} -> refuses the bind.
    {
        GpuNumaBindInput in = base_two_node();
        in.gpu_nodes = {-1};
        const GpuNumaBindDecision d1 = decide_gpu_numa_bind(in);
        CHECK(d1.node == -1 && d1.reason == GpuNumaBindReason::kNone);

        in.gpu_nodes = {1, -1};
        const GpuNumaBindDecision d2 = decide_gpu_numa_bind(in);
        CHECK(d2.node == -1 && d2.reason == GpuNumaBindReason::kNone);
    }

    // 9. Mems_allowed_list enforced: a node the cpuset will not allocate on is refused.
    {
        GpuNumaBindInput in = base_two_node();
        in.gpu_nodes = {1};
        in.mems_known = true;
        in.mems_allowed = {0};
        const GpuNumaBindDecision d1 = decide_gpu_numa_bind(in);
        CHECK(d1.node == -1 && d1.reason == GpuNumaBindReason::kNone);

        // When mems is unknown (unreadable), the bind is still permitted.
        in.mems_known = false;
        const GpuNumaBindDecision d2 = decide_gpu_numa_bind(in);
        CHECK(d2.node == 1 && d2.reason == GpuNumaBindReason::kGpuNode);
    }

    // 10. Insufficient CPUs on the GPU node -> refuses the bind.
    {
        GpuNumaBindInput in = base_two_node();
        in.threads = 8;
        in.node_allowed_cpus = {make_cpus(0, 16), make_cpus(16, 4)};
        in.gpu_nodes = {1};
        const GpuNumaBindDecision d = decide_gpu_numa_bind(in);
        CHECK(d.node == -1 && d.reason == GpuNumaBindReason::kNone);
    }

    // 10b. threads 0 or negative still needs at least one CPU on the node.
    {
        GpuNumaBindInput in = base_two_node();
        in.threads = 0;
        in.node_allowed_cpus = {make_cpus(0, 16), {}};
        in.gpu_nodes = {1};
        const GpuNumaBindDecision d = decide_gpu_numa_bind(in);
        CHECK(d.node == -1 && d.reason == GpuNumaBindReason::kNone);

        in.node_allowed_cpus = {make_cpus(0, 16), make_cpus(16, 1)};
        const GpuNumaBindDecision d2 = decide_gpu_numa_bind(in);
        CHECK(d2.node == 1 && d2.reason == GpuNumaBindReason::kGpuNode);
    }

    // 11. Sparse NUMA node IDs (node 0 and node 2 populated, node 1 empty) -> picks node 2.
    {
        GpuNumaBindInput in = base_two_node();
        in.node_allowed_cpus = {make_cpus(0, 16), {}, make_cpus(16, 16)};
        in.mems_known = true;
        in.mems_allowed = {0, 2};
        in.gpu_nodes = {2};
        const GpuNumaBindDecision d = decide_gpu_numa_bind(in);
        CHECK(d.node == 2 && d.reason == GpuNumaBindReason::kGpuNode);
    }

    // 12. A node id past the node list (a card whose node sysfs does not list) -> refuses.
    {
        GpuNumaBindInput in = base_two_node();
        in.gpu_nodes = {5};
        const GpuNumaBindDecision d = decide_gpu_numa_bind(in);
        CHECK(d.node == -1 && d.reason == GpuNumaBindReason::kNone);
    }
}

#if defined(__linux__)
static void test_live() {
    using namespace strata::platform;
    const std::vector<std::vector<int>> nodes = numa_allowed_cpus_by_node();
    size_t active = 0;
    for (const auto& cpus : nodes)
        if (!cpus.empty()) ++active;
    std::printf("gpu_numa_test: %zu node(s), %zu with the process's CPUs\n", nodes.size(), active);
    if (nodes.size() < 2 || active < 2) {
        std::printf("gpu_numa_test: single-node (or hidden): the decision's no-op shape\n");
        GpuNumaBindInput in{};
        in.enabled = true;
        in.gpu_nodes = {0};
        in.node_allowed_cpus = nodes;
        const GpuNumaBindDecision d = decide_gpu_numa_bind(in);
        CHECK(d.node == -1 && d.reason == GpuNumaBindReason::kNone);
        return;
    }
    // the decision on this machine's own nodes, and a bind read back (the mask put back after: the test owns nothing)
    cpu_set_t may;
    if (sched_getaffinity(0, sizeof may, &may) != 0) {
        std::printf("gpu_numa_test: sched_getaffinity refused: skipping the live checks\n");
        return;
    }
    const int node = active >= 2 && !nodes[1].empty() ? 1 : 0;
    GpuNumaBindInput in{};
    in.enabled = true;
    in.threads = 1;
    in.gpu_nodes = {node};
    in.node_allowed_cpus = nodes;
    {
        std::string status;
        std::FILE* f = std::fopen("/proc/self/status", "r");
        if (f != nullptr) {
            char buf[4096];
            while (std::fgets(buf, sizeof buf, f)) status.append(buf);
            std::fclose(f);
        }
        in.mems_known = parse_proc_status_mems_allowed(status.c_str(), in.mems_allowed);
    }
    const GpuNumaBindDecision d = decide_gpu_numa_bind(in);
    if (d.node == -1) {
        std::printf("gpu_numa_test: the decision refused node %d on this machine (Mems_allowed_list?): the no-op shape\n", node);
        CHECK(d.reason == GpuNumaBindReason::kNone);
        return;
    }
    CHECK(d.node == node && d.reason == GpuNumaBindReason::kGpuNode);
    CHECK(pin_this_thread(nodes[(size_t) node]));
    cpu_set_t now;
    CHECK(sched_getaffinity(0, sizeof now, &now) == 0);
    bool all_on_node = CPU_COUNT(&now) >= 1;
    for (int cpu = 0; cpu < CPU_SETSIZE && all_on_node; ++cpu)
        if (CPU_ISSET(cpu, &now)) {
            bool on = false;
            for (int c : nodes[(size_t) node]) on = on || c == cpu;
            all_on_node = on;
        }
    CHECK(all_on_node);
    CHECK(sched_setaffinity(0, sizeof may, &may) == 0);   // put the mask back
    std::printf("gpu_numa_test: pinned to node %d's %d CPU(s), read back, mask restored\n", node, CPU_COUNT(&now));
}
#endif

int main() {
    test_helpers();
    test_decision();
#if defined(__linux__)
    test_live();
#endif
    std::printf("gpu_numa_test: %s\n", fails == 0 ? "ok" : "FAILED");
    return fails == 0 ? 0 : 1;
}