// The rule by which a read stands back for steps (glm_stage_gate.hpp): only for one in its own stage, and for its share.
#include "glimmer/glm_stage_gate.hpp"

#include <atomic>
#include <cstdio>

using saguaro::model::glimmer::StageGate;
using Clock = std::chrono::steady_clock;

namespace {
int g_fail = 0;
#define CHECK(c) \
    do { \
        if (!(c)) ++g_fail, std::printf("FAIL %d: %s\n", __LINE__, #c); \
    } while (0)

bool done(void* e) { return static_cast<std::atomic<bool>*>(e)->load(); }
void nap(double ms) { std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms)); }
double took(StageGate& g, size_t stage) {
    const auto t0 = Clock::now();
    g.stand_back(stage);
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
}  // namespace

int main() {
    std::atomic<bool> s0{false}, s1{false};
    StageGate g(done);
    auto after = [](std::atomic<bool>& e, double ms) { return std::thread([&e, ms] { nap(ms), e = true; }); };
    g.open(2, 1.0);
    nap(200);                       // the read ran this long: it may stand back as long
    g.enter(0, 0, nullptr, &s0);    // a step in stage 0, on its way to stage 1
    g.enter(0, 1, &s0, &s1);
    CHECK(took(g, 1) < 20);         // not there yet
    {
        std::thread t = after(s0, 40);
        const double ms = took(g, 0);
        CHECK(ms >= 30 && g.held_ms(0) >= 30 && g.held_ms(1) == 0);
        t.join();
    }
    CHECK(took(g, 0) < 20);         // the step has moved on ...
    {
        std::thread t = after(s1, 40);
        CHECK(took(g, 1) >= 30);    // ... into stage 1
        t.join();
    }
    g.leave(0);
    s0 = false;
    g.enter(-1, 0, nullptr, nullptr);   // the drafter: until it leaves
    {
        std::thread t([&] { nap(40), g.leave(-1); });
        CHECK(took(g, 0) >= 30);
        t.join();
    }
    for (const double share : {0.0, -1.0, 0.25}) {   // no share, no gate, a small share
        g.open(2, share);
        g.enter(1, 0, nullptr, &s0);
        nap(20);
        if (share <= 0) {
            CHECK(took(g, 0) < 20 && g.held_ms(0) == 0);
        } else {   // steps without a gap: the read keeps its part of the time
            std::atomic<bool> stop{false};
            std::thread steps([&] {
                while (!stop) nap(5), s0 = true, g.leave(1), s0 = false, g.enter(1, 0, nullptr, &s0);
                s0 = true;
            });
            const auto t0 = Clock::now();
            double ran = 0;
            while (ran < 300) nap(2), ran += 2, g.stand_back(0);
            const double all = std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), held = g.held_ms(0);
            stop = true;
            steps.join();
            CHECK(held > 0.1 * (all - held) && held < 0.45 * (all - held));
        }
        g.leave(1);
        s0 = false;
    }
    {   // both lanes of a stage wait at once: the time counts once
        g.open(1, 1.0);
        nap(200);
        g.enter(0, 0, nullptr, &s0);
        std::thread a([&] { g.stand_back(0); }), b([&] { g.stand_back(0); }), t = after(s0, 50);
        a.join(), b.join(), t.join();
        CHECK(g.held_ms(0) >= 40 && g.held_ms(0) < 95);
    }
    std::printf(g_fail ? "glm_stage_gate_test: %d failures\n" : "glm_stage_gate_test: OK\n", g_fail);
    return g_fail != 0;
}
