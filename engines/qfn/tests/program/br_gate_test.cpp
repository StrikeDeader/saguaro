// br_gate.hpp (B1, the 12-02 23:47 stall): the batched-read queue gate that used to poll a flag only the pump
// could flip, with a hold counter that had lost its decrement. CPU-only: no model, no device - it drives the
// pump-vs-stage interleaving with threads. The latency and holds assertions are the lost-signal pin: a gate
// whose release is missed would only ever open on its cap, and the old br_holds never came back to zero.
#include "saguaro_qfn/program/br_gate.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

using strata::program::BrGate;
using strata::program::br_urgent_queued;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static int64_t ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t).count();
}

int main() {
    // the open rule: no machine driving, or no turn pending
    CHECK(BrGate::open(false, 0) && BrGate::open(false, 1) && BrGate::open(false, 2));
    CHECK(BrGate::open(true, 0));
    CHECK(!BrGate::open(true, 1) && !BrGate::open(true, 2));

    {   // an open gate does not park: zero wait, zero holds
        BrGate g;
        g.set_live(true);
        CHECK(g.wait_open(5000.0) == 0);
        CHECK(g.holds.load() == 0);
        BrGate off;   // live stays false: a stage between admission runs never waits
        off.set_turn(2);
        CHECK(off.wait_open(5000.0) == 0);
    }

    {   // signalled release: a parked stage wakes on set_turn(0), far inside its cap, and leaves holds back at 0
        BrGate g;
        g.set_live(true);
        g.set_turn(1);
        g.set_turn(2);
        std::atomic<bool> parked{false};
        int64_t waited = -1;
        std::thread stage([&] {
            parked.store(true);
            waited = g.wait_open(20000.0);
        });
        while (!parked.load()) std::this_thread::yield();
        while (g.holds.load() == 0) std::this_thread::yield();   // it counted itself: the lost protocol, restored
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        CHECK(g.holds.load() == 1);                              // parked where the old br_holds said nothing
        const auto t_sig = std::chrono::steady_clock::now();
        g.set_turn(0);
        stage.join();
        CHECK(ms_since(t_sig) < 2000);                           // a missed signal would sleep to the 20 s cap
        CHECK(waited >= 0 && waited < 19000);
        CHECK(g.holds.load() == 0);                              // (the old counter never came back down: +1 forever)
    }

    {   // the cap stays the backstop: a gate nobody opens still lets the stage go
        BrGate g;
        g.set_live(true);
        g.set_turn(1);
        const int64_t waited = g.wait_open(150.0);
        CHECK(waited >= 100 && waited < 5000);
        CHECK(g.holds.load() == 0);
    }

    {   // an admission run's end (GateOff: live false, turn 0) wakes parked stages - a drain must never wait on a gate
        BrGate g;
        g.set_live(true);
        g.set_turn(2);
        std::thread stage([&] { g.wait_open(20000.0); });
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        const auto t_off = std::chrono::steady_clock::now();
        g.set_live(false);
        g.set_turn(0);
        stage.join();
        CHECK(ms_since(t_off) < 2000);
        CHECK(g.holds.load() == 0);
    }

    {   // the urgent rule: never-started goes on at once; a read a batch sliced goes on while its REST still
        // fits the FAST share (exactly what plan_batch puts in the next chunk's fast list); the old
        // `urgent && taken == 0` test gated that one, and a read with nothing left is not waiting for anything
        CHECK(br_urgent_queued(false, 0, 512, 512) == false);
        CHECK(br_urgent_queued(true, 0, 512, 512) == true);
        CHECK(br_urgent_queued(true, 100, 300, 512) == true);    // sliced, 200 left: fast - the B1 fix
        CHECK(br_urgent_queued(true, 100, 4000, 512) == false);  // sliced, 3900 left: not in the fast list
        CHECK(br_urgent_queued(true, 100, 4000, 0) == false);    // FAST off: only never-started skips the gate
        CHECK(br_urgent_queued(true, 512, 512, 512) == false);   // fully taken: nothing queued left
    }

    {   // the interleaving the stall showed: stages cross a chunk boundary while the pump runs turns, an urgent
        // sliced read must not wait the turn out, and NO crossing may park to its cap (a lost signal would).
        // The pump holds turn 1 and 2 for ~3 ms each per round against 100 us stage crossings, so a parked stage
        // is the rule, not a race: parked >= 1 proves the signalled path actually ran.
        BrGate g;
        std::atomic<int> in_gate{0};        // stages currently parked in the hook
        std::atomic<bool> urgent_gated{false}, stuck{false}, pump_done{false};
        std::atomic<int> gated{0}, parked{0};
        std::vector<std::thread> stages;
        for (int s = 0; s < 4; ++s)
            stages.emplace_back([&, s] {
                (void) s;
                for (int r = 0; r < 40; ++r) {
                    const bool urgent = (r % 5) == 3;   // this stage crosses on a sliced FAST read's rest
                    // the queue worker's hook shape (prefill.cpp): skip the gate for a queued urgent read
                    // (br_urgent_queued, the B1 fix: sliced pieces count too), wait it out for the others
                    if (urgent && br_urgent_queued(true, 100, 400, 512)) continue;   // goes on at once
                    if (urgent) urgent_gated.store(true);                            // (the old taken==0 rule)
                    in_gate.fetch_add(1);
                    if (!BrGate::open(g.live.load(std::memory_order_acquire), g.turn.load(std::memory_order_acquire)))
                        parked.fetch_add(1);
                    if (g.wait_open(3000.0) >= 2900) stuck.store(true);   // parked to the cap: a missed signal
                    in_gate.fetch_sub(1);
                    gated.fetch_add(1);
                    std::this_thread::sleep_for(std::chrono::microseconds(100));
                }
            });
        std::thread pump([&] {
            g.set_live(true);
            for (int r = 0; r < 40; ++r) {
                g.set_turn(1);
                std::this_thread::sleep_for(std::chrono::milliseconds(3));
                g.set_turn(2);
                std::this_thread::sleep_for(std::chrono::milliseconds(3));
                g.set_turn(0);   // the wake-up the old poll waited 500 us to notice
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            g.set_live(false);
            g.set_turn(0);
            pump_done.store(true);
        });
        for (auto& t : stages) t.join();
        pump.join();
        CHECK(urgent_gated.load() == false);
        CHECK(stuck.load() == false);
        CHECK(pump_done.load());
        CHECK(parked.load() >= 1);                             // the signalled release really was exercised
        CHECK(gated.load() == 4 * (40 - 40 / 5));              // the urgent crossings never entered the gate
        CHECK(in_gate.load() == 0);
        CHECK(g.holds.load() == 0);
    }

    if (fails == 0) std::printf("br_gate_test: ok\n");
    return fails == 0 ? 0 : 1;
}
