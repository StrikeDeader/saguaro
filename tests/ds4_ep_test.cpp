// tests/ds4_ep_test.cpp - DS4_EP's load-time arithmetic (SAGUARO_DS4_EP, X10): the share's limit, the pairs' parsing
// and the pool's greedy pick the load runs through src/ds4/ds4_ep.hpp (ds4_borrow.hpp's shape: pure functions, no
// GPU, no CUDA - as tests/ds4_serve_wire_test.cpp), plus the rule the engines that move experts follow beside EP.
#include "../src/ds4/ds4_ep.hpp"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using maya::ds4::ep_parse_pairs;
using maya::ds4::ep_select_pool;
using maya::ds4::ep_share_ok;
using maya::ds4::ep_swappable;
using maya::ds4::EpCand;

static int g_fail = 0;
#define EXPECT(cond, msg, ...)                                                                    \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
            ++g_fail;                                                                             \
        }                                                                                         \
    } while (0)

static void test_share() {
    EXPECT(ep_share_ok("0.5"), "the default share 0.5 is fine");
    EXPECT(ep_share_ok("0.05"), "the bar 0.05 is on it");
    EXPECT(ep_share_ok("0.95"), "the bar 0.95 is on it");
    EXPECT(!ep_share_ok("1"), "0.95 is the top: share 1, every expert to the partner, is refused");
    EXPECT(!ep_share_ok("0.04"), "share 0.04 is under the floor");
    EXPECT(!ep_share_ok("abc"), "not a number at all");
    EXPECT(!ep_share_ok("0.5x"), "trailing junk is not a share");
    EXPECT(!ep_share_ok(""), "an empty value is not a share");
}

static void test_pairs() {
    // the engine's four layer devices: CUDA ids 0..3 at the same devs indices
    auto di = [](int id) { return (id >= 0 && id < 4) ? id : -1; };
    std::vector<std::pair<int, int>> out;
    std::string err;
    EXPECT(ep_parse_pairs("0:1,2:3", di, out, err) && out.size() == 2 && out[0].first == 0 && out[0].second == 1 &&
               out[1].first == 2 && out[1].second == 3,
           "the default 0:1,2:3 pairs the two same-socket couples (err: %s)", err.c_str());
    EXPECT(ep_parse_pairs("1:0", di, out, err) && out.size() == 1 && out[0].first == 1 && out[0].second == 0,
           "one pair reversed is one pair (err: %s)", err.c_str());
    err.clear();
    EXPECT(!ep_parse_pairs("0-1", di, out, err) && !err.empty(), "a:b is the form, a dash is refused");
    err.clear();
    EXPECT(!ep_parse_pairs("1:1", di, out, err) && !err.empty(), "a device is not its own partner");
    err.clear();
    EXPECT(!ep_parse_pairs("0:1,1:2", di, out, err) && !err.empty(), "a device in two pairs is refused");
    err.clear();
    EXPECT(!ep_parse_pairs("0:4", di, out, err) && !err.empty(), "CUDA4 is not in this engine");
    err.clear();
    EXPECT(!ep_parse_pairs("", di, out, err) && !err.empty(), "an empty pairs list is refused");
}

static void test_pool() {
    // three experts: the hottest does not fit beside the second, the smallest still takes its room after it
    const std::vector<EpCand> c = {{5, 7, 0.9, 400}, {5, 2, 0.5, 200}, {6, 0, 0.5, 100}};
    std::vector<EpCand> got = ep_select_pool(c, 350);
    EXPECT(got.size() == 2 && got[0].e == 2 && got[1].e == 0,
           "the most-routed first, a too-big one skipped, a smaller hot one still fills (got %zu)", got.size());
    got = ep_select_pool(c, 1000);
    EXPECT(got.size() == 3 && got[0].e == 7 && got[1].e == 2 && got[2].e == 0, "all fit: the order is the share's, ties the scan's");
    EXPECT(ep_select_pool(c, 99).empty(), "a pool under every expert holds none");
    got = ep_select_pool(c, 700);
    EXPECT(got.size() == 3, "exactly 700 of 700: all three fit on the bar");
    got = ep_select_pool(c, 650);
    EXPECT(got.size() == 2 && got[0].e == 7 && got[1].e == 2, "600 of 650: the two hottest fit, the third finds no room");
    EXPECT(ep_select_pool({}, 4096).empty(), "no candidates, no pool");
}

static void test_swappable() {
    EXPECT(ep_swappable(false), "the owner's own CPU-lane experts are the swaps' and the ring's as ever");
    EXPECT(!ep_swappable(true), "a partner-held expert takes no owner slot, no ring map, no lane pull");
}

int main() {
    test_share();
    test_pairs();
    test_pool();
    test_swappable();
    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_ep_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("ds4_ep_test: all checks passed\n");
    return 0;
}
