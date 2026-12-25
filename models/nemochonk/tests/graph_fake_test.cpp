// models/nemochonk/tests/graph_fake_test.cpp - PLAN-nc-speed-graphs step 3: the decode step's graph capture
// mechanism on gpu::fake.  The cache's logic - the key, the re-capture on a key change, the invalidation a
// placement change calls, the count and byte caps - is backend-independent, and this is where it is exercised; the
// capturing itself (cudaGraph / hipGraph) is the manager's card A/B (REPORT-nc-speed-graphs.md).  The fake backend's
// begin / launch are no-ops (nc_graph.cpp), so what this test pins is the cache: a step run under a new key
// re-captures, a step run under the same key replays, an EP on/off toggle (a key change) re-captures, an
// invalidation (what give_way / take_back / a refill call) forces the next step to re-capture, and the caps evict.
#include "nemochonk/model/nc_graph.hpp"

#include <cstdio>
#include <functional>
#include <string>

using namespace nemochonk::model::graph;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                \
    do {                                                             \
        ++g_checks;                                                  \
        if (!(c)) {                                                  \
            ++g_fail;                                                \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                       \
            std::fprintf(stderr, "\n");                              \
        }                                                            \
    } while (0)

// a body that counts its runs: the fake's begin() runs it once per capture, launch() (a replay) never does
struct Counter {
    int runs = 0;
    std::function<void()> fn() {
        return [this] { ++runs; };
    }
};

int main() {
    // ---- the key: ordering, equality, the string the logs carry
    {
        StepKey a{1, 1, false, false}, b{1, 1, true, false}, c{2, 1, false, false}, d{1, 1, false, false};
        CHECK(a == d, "the same shape is the same key");
        CHECK(!(a == b), "ep on / off is a different key");
        CHECK(a < b, "the key orders by (rows, width, ep, split)");
        CHECK(a < c, "rows order first");
        StepKey e{1, 4, false, false};
        CHECK(a < e, "width orders below rows");
        CHECK(a.str().find("rows=1") != std::string::npos, "the key's string names its rows");
        CHECK(a.str().find("ep=0") != std::string::npos, "the key's string names ep");
    }

    // ---- a key change re-captures; the same key replays (the point of a registry)
    {
        GraphCache cache;
        Counter k1, k2;
        std::string err;
        StepKey a{1, 1, false, false};
        CHECK(cache.run(a, nullptr, k1.fn(), err), "the first step captures: %s", err.c_str());
        CHECK(cache.captures() == 1 && cache.replays() == 1, "capture then its replay: %llu / %llu",
              (unsigned long long) cache.captures(), (unsigned long long) cache.replays());
        CHECK(k1.runs == 1, "the body ran once (the capture)");
        CHECK(cache.run(a, nullptr, k1.fn(), err), "the same key replays: %s", err.c_str());
        CHECK(cache.captures() == 1 && cache.replays() == 2, "a hit replays, no new capture: %llu / %llu",
              (unsigned long long) cache.captures(), (unsigned long long) cache.replays());
        CHECK(k1.runs == 1, "a replay does not run the body");
        // a different key (a different shape) captures its own graph
        StepKey other{2, 1, false, false};
        CHECK(cache.run(other, nullptr, k2.fn(), err), "another shape captures: %s", err.c_str());
        CHECK(cache.captures() == 2 && cache.count() == 2, "two graphs cached: %llu captures, %zu count",
              (unsigned long long) cache.captures(), cache.count());
        CHECK(k2.runs == 1, "the second shape's body ran once");
    }

    // ---- an EP on/off toggle is a key change: a step under ep=off then ep=on re-captures (step 3's "a toggle
    // between steps re-captures")
    {
        GraphCache cache;
        Counter off, on;
        std::string err;
        StepKey ep_off{1, 1, false, true}, ep_on{1, 1, true, true};
        CHECK(cache.run(ep_off, nullptr, off.fn(), err), "ep off captures");
        CHECK(cache.run(ep_on, nullptr, on.fn(), err), "ep on is a new key: it captures");
        CHECK(cache.captures() == 2, "the EP toggle re-captured: %llu", (unsigned long long) cache.captures());
        CHECK(off.runs == 1 && on.runs == 1, "each arm's body ran once");
        CHECK(cache.run(ep_off, nullptr, off.fn(), err), "ep off replays");
        CHECK(cache.captures() == 2 && cache.replays() == 3, "the toggle's first arm is still cached: %llu / %llu",
              (unsigned long long) cache.captures(), (unsigned long long) cache.replays());
    }

    // ---- speed-int-141's graph-key audit: the two GDP switches the newer code put on the captured path are part
    // of the key.  A fused / replay toggle re-captures (the plan: "a graph key that misses one gives wrong text"),
    // so the cache never replays the plain chain under the fused arm, and a replay-rollback window never reuses a
    // plain window's graph
    {
        GraphCache cache;
        Counter plain, fused;
        std::string err;
        StepKey gdp_plain{1, 1, false, false, false, false}, gdp_fused_on{1, 1, false, false, true, false};
        CHECK(cache.run(gdp_plain, nullptr, plain.fn(), err), "the plain chain captures");
        CHECK(cache.run(gdp_fused_on, nullptr, fused.fn(), err), "the fused chain is a new key: it captures");
        CHECK(cache.captures() == 2, "the GDP-fused toggle re-captured: %llu", (unsigned long long) cache.captures());
        CHECK(plain.runs == 1 && fused.runs == 1, "each arm's body ran once");
        CHECK(cache.run(gdp_plain, nullptr, plain.fn(), err), "the plain chain replays");
        CHECK(cache.captures() == 2 && cache.replays() == 3, "the fused graph is still cached beside it: %llu / %llu",
              (unsigned long long) cache.captures(), (unsigned long long) cache.replays());
        // the replay-rollback arm is its own key dimension
        StepKey replay_off{1, 4, false, false, false, false}, replay_on{1, 4, false, false, false, true};
        CHECK(!(replay_off == replay_on), "the GDP-replay toggle is a different key");
        CHECK(replay_off < replay_on, "the key orders gdp_replay last");
        CHECK(gdp_fused_on.str().find("gdp_fused=1") != std::string::npos, "the key's string names gdp_fused");
        CHECK(replay_on.str().find("gdp_replay=1") != std::string::npos, "the key's string names gdp_replay");
    }

    // ---- an invalidation (what give_way / take_back / a refill call) forces the next step to re-capture
    {
        GraphCache cache;
        Counter c1;
        std::string err;
        StepKey a{1, 1, false, false};
        CHECK(cache.run(a, nullptr, c1.fn(), err), "captures");
        CHECK(cache.count() == 1, "one graph cached");
        cache.invalidate();
        CHECK(cache.count() == 0 && cache.bytes() == 0, "invalidate drops every graph");
        CHECK(cache.invalidations() == 1, "the invalidation is counted");
        CHECK(cache.run(a, nullptr, c1.fn(), err), "after the invalidation the step re-captures");
        CHECK(cache.captures() == 2 && c1.runs == 2, "re-captured after the invalidation: %llu captures, %d runs",
              (unsigned long long) cache.captures(), c1.runs);
        cache.invalidate_if(false);
        CHECK(cache.invalidations() == 1, "invalidate_if(false) is a no-op");
        cache.invalidate_if(true);
        CHECK(cache.invalidations() == 2, "invalidate_if(true) invalidates");
    }

    // ---- the caps: the count cap evicts the least recently inserted; the byte cap evicts too
    {
        GraphCache::Options o;
        o.max_graphs = 2;
        o.max_bytes = (size_t) -1;   // only the count cap binds
        GraphCache cache{o};
        std::string err;
        Counter c;
        for (int i = 1; i <= 3; ++i) {
            StepKey k{i, 1, false, false};
            CHECK(cache.run(k, nullptr, c.fn(), err), "key %d captures", i);
        }
        CHECK(cache.count() == 2, "the count cap holds at max_graphs: %zu", cache.count());
        CHECK(cache.evictions() == 1, "one evicted: %llu", (unsigned long long) cache.evictions());
        // the least recently inserted (key 1) is gone; keys 2 and 3 remain
        StepKey k1{1, 1, false, false}, k2{2, 1, false, false};
        CHECK(cache.run(k2, nullptr, c.fn(), err), "a surviving key replays");
        CHECK(cache.run(k1, nullptr, c.fn(), err), "the evicted key re-captures");
        CHECK(cache.captures() == 4, "the evicted key re-captured: %llu", (unsigned long long) cache.captures());
    }
    {
        // the byte cap evicts the least recently inserted once the cached bytes would pass it: room for one graph
        // holds one, a second capture drops the first (the cap is the backend's per-graph figure, probed here)
        GraphCache probe;
        std::string err;
        Counter pc;
        StepKey p{99, 1, false, false};
        CHECK(probe.run(p, nullptr, pc.fn(), err), "the probe captures");
        const size_t one = probe.bytes();   // one graph's bytes under this backend
        CHECK(one > 0, "a graph books bytes");
        GraphCache::Options o;
        o.max_graphs = 100;
        o.max_bytes = one;   // room for exactly one graph
        GraphCache cache{o};
        Counter c;
        StepKey a{1, 1, false, false}, b{2, 1, false, false};
        CHECK(cache.run(a, nullptr, c.fn(), err), "the first graph fits the byte cap");
        CHECK(cache.count() == 1 && cache.bytes() == one, "one cached at the cap: %zu bytes", cache.bytes());
        CHECK(cache.run(b, nullptr, c.fn(), err), "the second captures");
        CHECK(cache.count() == 1, "the byte cap evicted the first: %zu graphs", cache.count());
        CHECK(cache.bytes() <= one, "the cached bytes stay under the cap: %zu <= %zu", cache.bytes(), one);
    }

    // ---- the backend's policy: gpu::fake replays nothing, so graphs are not taken there and the cache is not
    // supported (the model's can_capture() checks this and runs the step eagerly)
    {
        GraphCache cache;
        CHECK(!cache.supported(), "gpu::fake does not support graphs");
        CHECK(!graphs_supported(0), "graphs_supported is false under gpu::fake");
        int major = 7, minor = 5;
        compute_capability(0, &major, &minor);
        CHECK(major == -1 && minor == -1, "the fake answers no compute capability");
    }

    if (g_fail) {
        std::fprintf(stderr, "nemochonk_graph_fake_test: %d of %d checks FAILED\n", g_fail, g_checks);
        return 1;
    }
    std::fprintf(stderr, "nemochonk_graph_fake_test: all %d checks passed\n", g_checks);
    return 0;
}