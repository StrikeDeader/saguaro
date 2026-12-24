// tests/give_back_policy_test.cpp - shared-mode-134 S3: the RAM give-back rule every engine shares
// (include/saguaro/platform/give_back.hpp): DeepSeek's 8/4 store rule, PSI, the readers. No GPU.
#include "saguaro/platform/give_back.hpp"

#include <cstdio>
#include <sstream>

namespace gb = maya::platform::give_back;

static int fails = 0;
#define CHECK(x)                                                         \
    do {                                                                 \
        if (!(x)) std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #x), ++fails; \
    } while (0)

int main() {
    const uint64_t G = 1ull << 30, chunk = 1 * G;
    const gb::Rule u;   // (floor 4, grow 8, PSI 10)
    {   // plenty free: grow, give nothing
        const auto s = gb::decide({20 * G, 0.0}, u, 10 * G, chunk);
        CHECK(s.grow_ok && s.give == 0);
    }
    {   // between the floor and grow room: hold
        const auto s = gb::decide({6 * G, 0.0}, u, 10 * G, chunk);
        CHECK(!s.grow_ok && s.give == 0);
    }
    {   // 8 GiB free exactly is not 8 beside a chunk: hold
        CHECK(!gb::decide({8 * G, std::nullopt}, u, 10 * G, chunk).grow_ok);
        CHECK(gb::decide({9 * G, std::nullopt}, u, 10 * G, chunk).grow_ok);
    }
    {   // 2.5 GiB free: 1.5 short of the floor -> 2 whole chunks back
        const auto s = gb::decide({5 * G / 2, std::nullopt}, u, 10 * G, chunk);
        CHECK(s.give == 2 * G && !s.grow_ok);
    }
    {   // PSI high with RAM free: a chunk a tick, no growing
        const auto s = gb::decide({20 * G, 25.0}, u, 10 * G, chunk);
        CHECK(s.give == chunk && !s.grow_ok);
    }
    {   // PSI off by the rule
        gb::Rule v = u;
        v.psi_high = 0;
        CHECK(gb::decide({20 * G, 99.0}, v, 10 * G, chunk).give == 0);
    }
    {   // never below the core
        gb::Rule v = u;
        v.min_held = 9 * G;
        CHECK(gb::decide({0, std::nullopt}, v, 10 * G, chunk).give == 1 * G);
        CHECK(gb::decide({0, std::nullopt}, v, 9 * G, chunk).give == 0);
    }
    {   // unknown free: hold
        const auto s = gb::decide({std::nullopt, 50.0}, u, 10 * G, chunk);
        CHECK(s.give == 0 && !s.grow_ok);
    }
    {   // readers
        std::istringstream mi("MemTotal: 100 kB\nMemFree: 5 kB\nMemAvailable:   2048 kB\n");
        CHECK(gb::mem_available(mi) == 2048ull * 1024);
        std::istringstream bad("MemTotal: 100 kB\n");
        CHECK(!gb::mem_available(bad));
        std::istringstream ps("some avg10=12.50 avg60=3.00 avg300=1.00 total=99\nfull avg10=1.00 avg60=0 avg300=0 total=1\n");
        CHECK(gb::psi_some10(ps) == 12.5);
        CHECK(gb::cgroup_room("max", "100") == std::nullopt);
        CHECK(gb::cgroup_room("1000", "400") == 600u);
        CHECK(gb::cgroup_room("400", "1000") == 0u);
    }
    if (fails) return 1;
    std::printf("give_back_policy_test: OK\n");
    return 0;
}
