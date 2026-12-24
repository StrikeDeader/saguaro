#include "../src/ds4/ds4_reader_pin.hpp"

#include <cstdio>
#include <cstdlib>

static void require(bool ok) {
    if (!ok) { std::fputs("reader pin check failed\n", stderr); std::exit(1); }
}

int main() {
    using maya::ds4::os::Core;
    using maya::ds4::reader_node_cpus;
    // a two-node host's view (the boot's own: each core's logical CPUs, the first one first)
    const std::vector<std::vector<Core>> two{{{Core{{0, 32}, 0}, Core{{1, 33}, 1}},
                                              {Core{{2, 34}, 0}, Core{{3, 35}, 0}}}};
    require(two.size() == 2);
    // each node's physical cores, by their first logical CPU, in order
    require(reader_node_cpus(two, 0) == std::vector<int>({0, 1}));
    require(reader_node_cpus(two, 1) == std::vector<int>({2, 3}));
    // a one-node host: nothing pinned, as before
    const std::vector<std::vector<Core>> one{{{Core{{0, 32}, 0}, Core{{1, 33}, 0}}}};
    require(reader_node_cpus(one, 0).empty());
    // an empty topology (no sysfs answer): nothing pinned
    require(reader_node_cpus({}, 0).empty());
    require(reader_node_cpus({}, 1).empty());
    // an unknown node (-1: a VM, no NUMA, not Linux) or one past the topology: nothing pinned
    require(reader_node_cpus(two, -1).empty());
    require(reader_node_cpus(two, 2).empty());
    std::puts("reader pin node -> core set mapping checks passed");
}