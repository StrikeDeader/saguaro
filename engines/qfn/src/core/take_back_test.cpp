// PLAN-repin-off-batch: the expert RAM tier's take-back runs off the serve loop now - on the source's own
// background thread, in steps (the 1.3.5 gate stall: 587 experts / 1.15 GiB re-read whole on the batch thread,
// 2676 ms with a slot answering, "stall 2676 ms: park tick").  This module pins the two things the plan asks
// for, pure and on one CPU (no GPU, no engine, no card):
//   1) the STEPPING - the step knob's parsing and giveback::take_back_round's round driver: every step asks for
//      at most one step's bytes, a step that answers less ends the round, the cancel ends it early, and the
//      bytes landed are the sum of the steps;
//   2) the LOCK HOLD - one threaded model of the round against the lock a batch window needs (the source holds
//      complement_mu_ per expert around the offset flip and the working-set lock, and runs the file read - the
//      slow part - OUTSIDE it): a batch-side thread that fights the worker for that lock never waits over the
//      plan's ~50 ms bar, and gets the lock throughout the round.  The real source's byte-level path (the
//      re-read, the flip, the mlock, the registration) is the manager's card test, not this module.
#include "saguaro_qfn/core/ram_giveback_policy.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

using namespace strata::core;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

constexpr uint64_t MIB = 1ull << 20;

// ---- 1) the step knob: SAGUARO_REPIN_STEP_MIB's parsing, as stall_warn_ms does SAGUARO_STALL_WARN_MS's

void check_step_knob() {
    check(giveback::repin_step_bytes(nullptr) == giveback::kRepinStepBytesDefault, "unset: the 64 MiB default");
    check(giveback::kRepinStepBytesDefault == 64 * MIB, "the default is 64 MiB");
    check(giveback::repin_step_bytes("128") == 128 * MIB, "128: 128 MiB");
    check(giveback::repin_step_bytes("1") == MIB, "1: 1 MiB");
    check(giveback::repin_step_bytes("0") == giveback::kRepinStepBytesDefault, "0: the default, not a zero step");
    check(giveback::repin_step_bytes("-5") == giveback::kRepinStepBytesDefault, "below zero: the default");
    check(giveback::repin_step_bytes("") == giveback::kRepinStepBytesDefault, "unparsable: the default");
}

// ---- 2) the round driver: the stepping, the endings, the cancel

void check_round_stepping() {
    // a full-answer source: 300 bytes asked of a 64-byte step lands in 64,64,64,64,44 - five steps, each at
    // most one step's bytes, the sum the ask
    std::vector<uint64_t> asks;
    uint64_t left = 300;
    const uint64_t got = giveback::take_back_round(
        300, 64,
        [&](uint64_t ask) {
            asks.push_back(ask);
            const uint64_t g = ask < left ? ask : left;
            left -= g;
            return g;
        },
        [] { return false; });
    check(got == 300, "the round lands the whole ask");
    check(asks.size() == 5, "300 of 64 is five steps");
    for (size_t i = 0; i < asks.size(); ++i) check(asks[i] <= 64, "no step asks more than the step");
    check(asks[4] == 44, "the last step asks the remainder");
}

void check_round_endings() {
    // a short step ends the round: the trims ran out mid-ask (the source re-homed places, a guard refused)
    std::vector<uint64_t> asks;
    uint64_t capacity = 100;
    const uint64_t got = giveback::take_back_round(
        300, 64,
        [&](uint64_t ask) {
            asks.push_back(ask);
            const uint64_t g = ask < capacity ? ask : capacity;
            capacity -= g;
            return g;
        },
        [] { return false; });
    check(got == 100, "the round lands what the source could answer");
    check(asks.size() == 2, "a step answering less ends the round");
    // a source that answers nothing: one step, zero landed
    asks.clear();
    check(giveback::take_back_round(300, 64, [&](uint64_t) { asks.push_back(1); return 0u; },
                                    [] { return false; }) == 0,
          "a zero step lands nothing");
    check(asks.size() == 1, "a zero step is asked once");
    // nothing asked, no step: no calls at all
    asks.clear();
    check(giveback::take_back_round(0, 64, [&](uint64_t) { asks.push_back(1); return 1u; },
                                    [] { return false; }) == 0,
          "want 0 lands nothing");
    check(giveback::take_back_round(300, 0, [&](uint64_t) { asks.push_back(1); return 1u; },
                                    [] { return false; }) == 0,
          "step 0 lands nothing");
    check(asks.empty(), "want 0 / step 0 never call the source");
}

void check_round_cancel() {
    // the cancel lands between steps: the give-way wins over the growth, close() stops the worker
    std::vector<uint64_t> asks;
    int calls = 0;
    const uint64_t got = giveback::take_back_round(
        1000, 64,
        [&](uint64_t ask) {
            asks.push_back(ask);
            ++calls;
            return ask;
        },
        [&] { return calls >= 2; });
    check(got == 128, "a cancelled round keeps what it landed");
    check(calls == 2, "the cancel ends the round between steps");
    // a cancel before the first step: nothing is asked at all
    calls = 0;
    check(giveback::take_back_round(1000, 64, [&](uint64_t) { ++calls; return 64u; }, [] { return true; }) == 0,
          "a cancel before the round lands nothing");
    check(calls == 0, "a cancel before the first step asks nothing");
}

// ---- 3) the lock hold: the round against a batch-side thread, on the model of the source's lock pattern

void check_lock_hold() {
    // The model of FileExpertSource::restore_resident's per-expert pattern: the file read (the slow part) runs
    // OUTSIDE complement_mu_, and the critical section inside it (the offset check/flip, the working-set lock,
    // the record drop) is one expert's worth of bookkeeping.  The worker thread runs the round on this pattern;
    // a batch-side thread - the model of a batch window's ram_install / commit_flip, which take the same lock -
    // fights it for the lock throughout the round.  The plan's bar: no single step holds the lock the batch
    // needs for more than ~50 ms.
    constexpr uint64_t kBlob = 1000;        // one "expert"'s bytes in the model
    constexpr uint64_t kStep = 8 * kBlob;   // one step: eight experts
    constexpr int kReadUs = 1000;           // the modelled file read: 1 ms, outside the lock
    std::mutex shared_mu;                   // the model of complement_mu_
    std::atomic<bool> round_done{false};
    std::atomic<int64_t> batch_waits_over_50ms{0};
    std::atomic<int64_t> batch_got{0};
    int64_t worker_max_hold_us = 0;

    std::thread worker([&] {
        uint64_t left = 40 * kBlob;   // five steps of eight experts
        const uint64_t got = giveback::take_back_round(
            40 * kBlob, kStep,
            [&](uint64_t ask) {
                const size_t experts = (size_t) (ask / kBlob);
                for (size_t e = 0; e < experts; ++e) {
                    std::this_thread::sleep_for(std::chrono::microseconds(kReadUs));   // (the read: no lock)
                    const auto t0 = std::chrono::steady_clock::now();
                    {
                        std::lock_guard<std::mutex> lk(shared_mu);   // (the critical section: one expert's bookkeeping)
                        std::atomic_thread_fence(std::memory_order_acq_rel);
                    }
                    const int64_t hold_us =
                        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0)
                            .count();
                    if (hold_us > worker_max_hold_us) worker_max_hold_us = hold_us;
                }
                left -= ask;
                return ask;
            },
            [] { return false; });
        check(got == 40 * kBlob, "the modelled round lands the whole ask");
        round_done.store(true);
    });

    std::thread batch([&] {
        while (!round_done.load(std::memory_order_acquire)) {
            const auto t0 = std::chrono::steady_clock::now();
            {
                std::lock_guard<std::mutex> lk(shared_mu);
            }
            const auto waited_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                       std::chrono::steady_clock::now() - t0)
                                       .count();
            if (waited_us > 50000) batch_waits_over_50ms.fetch_add(1);
            batch_got.fetch_add(1);
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    });

    worker.join();
    batch.join();

    check(batch_waits_over_50ms.load() == 0, "the batch-side thread never waits over the 50 ms bar");
    check(worker_max_hold_us < 50000, "no critical section holds the lock over the 50 ms bar");
    check(batch_got.load() >= 5, "the batch-side thread gets the lock throughout the round (never locked out)");
}

}  // namespace

int main() {
    check_step_knob();
    check_round_stepping();
    check_round_endings();
    check_round_cancel();
    check_lock_hold();
    std::printf("take_back_test: PASS (%d checks)\n", checks);
    return 0;
}