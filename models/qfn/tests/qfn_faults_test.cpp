// models/qfn/tests/qfn_faults_test.cpp - a failure costs its own chat only (qfn_faults.hpp). No GPU.
#include "../qfn_faults.hpp"

#include <cstdio>
#include <memory>
#include <vector>

using namespace saguaro::model::qfn;

namespace {
struct Drafter {   // a stream that captures fails when it is waited for, as the driver's does
    bool capturing = false;
    int waits = 0;
    bool idle(std::string& err) {
        ++waits;
        if (capturing) err = "mtp: its stream failed";
        return !capturing;
    }
};
struct Seat {
    std::unique_ptr<Drafter> d = std::make_unique<Drafter>();
    std::atomic<uint64_t> conv{0};
};
struct Run {
    std::string err, held;
    int64_t fed = 0;
};
}  // namespace

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) ++failures, std::printf("FAIL: %s\n", what);
    };
    // settling chat 1 beside a prompt of chat 2 whose first chunk captures its graph
    std::vector<Seat> seats(3);
    for (size_t i = 0; i < 3; ++i) seats[i].conv = i + 1;
    seats[1].d->capturing = true;
    std::string err;
    check(idle_seat_of(seats, 1, err) && err.empty(), "a chat is settled beside another's capture");
    check(seats[0].d->waits == 1 && seats[1].d->waits == 0 && seats[2].d->waits == 0, "only its own drafter is waited for");
    check(idle_seat_of(seats, 9, err), "a chat without a seat has nothing to wait for");
    check(!idle_seat_of(seats, 2, err) && !err.empty(), "its own drafter's error is told");

    check(refused_for_memory("verify: capture: out of memory"), "a graph the card has no room for");
    check(refused_for_memory("slot 3's K/V " + std::string(strata::core::host_grow::kRefusalMarker)), "a host copy that may not grow");
    check(!refused_for_memory("verify: batch launch: out of memory"), "a window that may run in part is no refusal");
    check(!refused_for_memory("an illegal memory access was encountered"), "a fault is no refusal");

    // a window with tokens 8..10 of prompt 0 and 0..1 of prompt 2; 3 had failed before, 1 is not in it
    auto four = [] {
        std::vector<Run> r(4);
        r[0].fed = 11, r[1].fed = 8, r[2].fed = 2, r[3].fed = 1;
        r[3].err = "before";
        return r;
    };
    const int in[8] = {0, 0, 0, 2, 2, 3};
    const size_t cell[8] = {8, 9, 10, 0, 1, 0};
    std::vector<Run> a = four(), b = four();
    refuse_runs([&](int t) -> Run& { return a[in[t]]; }, cell, 6, true, "out of memory");
    check(a[0].err.empty() && !a[0].held.empty() && a[0].fed == 8 && a[2].err.empty() && !a[2].held.empty() && a[2].fed == 0,
          "nothing of it ran: its prompts stand where it began");
    check(a[1].held.empty() && a[1].fed == 8 && a[3].err == "before" && a[3].held.empty(), "the others are as they were");
    refuse_runs([&](int t) -> Run& { return b[in[t]]; }, cell, 6, false, "out of memory");
    check(!b[0].err.empty() && !b[2].err.empty() && b[1].err.empty() && b[3].err == "before", "a stage had run it: only its prompts end");

    DraftFault f;
    check(!f.stands(100), "a new prompt drafts");
    f.set();
    check(f.on() && f.stands(100), "the rest of the prompt and its answer go without");
    check(!f.stands(260) && !f.on(), "the chat's next prompt tries again");
    f.set();
    f.other_chat();
    check(!f.on() && !f.stands(260), "another chat in the seat is not held back");

    check(drive_cache_bytes(0, 10, true) == 640 && drive_cache_bytes(5000, 10, true) == 640, "all in RAM: room for concurrent reads of what is given back");
    check(drive_cache_bytes(0, 10, false) == 640 && drive_cache_bytes(5000, 10, false) == 5000, "else as asked");

    int rounds = 0;
    for (int64_t seen = 0; seen < 32; seen += 1) rounds += round_due(seen, 1, 4);
    check(rounds == 8, "a round every 4 windows");
    rounds = 0;
    for (int64_t seen = 0; seen < 32; seen += 2) rounds += round_due(seen, 2, 4);
    check(rounds == 8, "... also with two windows a step");
    check(!round_due(8, 0, 4) && !round_due(8, 3, 0), "none without windows, none when off");
    std::printf(failures == 0 ? "qfn_faults_test: OK\n" : "qfn_faults_test: %d FAILED\n", failures);
    return failures != 0;
}
