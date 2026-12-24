// include/saguaro_qfn/program/br_gate.hpp - the SAGUARO_BATCH_READS_DECODE_WINDOWS queue gate (B1, the 12-02 23:47 stall).
//
// While batched prompt reads run beside the decoding slots, decode TURNS: the pumping thread raises the gate
// (turn 1: the stages finish their chunks; turn 2: the slots decode alone) and every stage's between-chunks hook
// waits it out. Before B1 that wait was a poll - 500 us sleeps around a flag only the pump could flip, with a
// hold counter whose decrement and reader had both been lost - the one wait of the batched-read chunk finish
// without a wake-up of its own (a parked stage was invisible to the pump, and the pump's own turn logic could
// park behind that same stage). This is the signalled version: every turn/live change stores under the gate's
// mutex and notifies, and a parked stage is counted (holds) so the engine can say so. Pure C++:
// tests/program/br_gate_test.cpp drives the pump-vs-stage interleaving with threads and no device.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace strata::program {

struct BrGate {
    std::atomic<bool> live{false};   ///< false: no decode-turn machine is driving (never wait)
    std::atomic<int> turn{0};        ///< 0 reads, 1 the stages finish their chunks, 2 the slots decode alone
    std::atomic<int64_t> holds{0};   ///< stages parked in wait_open right now
    std::mutex mu;
    std::condition_variable cv;

    /// The gate lets a stage through when no machine drives it, or no turn is pending.
    static bool open(bool live_now, int turn_now) { return !live_now || turn_now == 0; }

    /// Wait out the turn, at most `cap_ms`: the wait stays bounded as it was (the cap is the backstop, the
    /// signal is the way out). Returns the ms spent parked (0: it did not park).
    int64_t wait_open(double cap_ms) {
        if (open(live.load(std::memory_order_acquire), turn.load(std::memory_order_acquire))) return 0;
        const auto t0 = std::chrono::steady_clock::now();
        holds.fetch_add(1, std::memory_order_relaxed);
        {
            std::unique_lock<std::mutex> lk(mu);
            // The predicate reads the flags under the mutex the setters hold for their store: a change can
            // never slip between the predicate check and parking - that race is the lost wake-up itself.
            cv.wait_for(lk, std::chrono::duration<double>(cap_ms / 1000.0), [&] {
                return open(live.load(std::memory_order_acquire), turn.load(std::memory_order_acquire));
            });
        }
        holds.fetch_sub(1, std::memory_order_relaxed);
        return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();
    }

    /// The turn changes (the pumping thread): store under the lock, then wake every parked stage.
    void set_turn(int t) {
        std::lock_guard<std::mutex> lk(mu);
        turn.store(t, std::memory_order_release);
        cv.notify_all();
    }
    /// The machine comes and goes (an admission run's scope): same rule - no parked waiter may miss it.
    void set_live(bool b) {
        std::lock_guard<std::mutex> lk(mu);
        live.store(b, std::memory_order_release);
        cv.notify_all();
    }
};

/// The between-chunks gate skips its wait for a queued read that is urgent: one never started (the whole read
/// waits for its FIRST token) or one a batch has already sliced and that still fits the FAST share (exactly
/// what plan_batch puts in the next chunk's fast list - B1: it used to gate those, so a short chat read whose
/// first tokens had gone into a long shared chunk waited a whole decode turn for the rest).
inline bool br_urgent_queued(bool urgent, int64_t taken, int64_t tokens, int64_t fast_tokens) {
    if (!urgent || tokens <= taken) return false;   // (one with nothing queued left is not waiting for anything)
    if (taken == 0) return true;
    return fast_tokens > 0 && tokens - taken <= fast_tokens;
}

}  // namespace strata::program
