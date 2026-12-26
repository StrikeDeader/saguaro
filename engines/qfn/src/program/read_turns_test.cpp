#include "saguaro_qfn/program/read_turns.hpp"

#include <cstdio>

// read_turns.hpp's rules, and a simulated long read beside answers: who runs when, with 3.4 s chunks (M2 Max).
namespace rt = strata::program::read_turns;

static int checks = 0, bad = 0;
static void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { ++bad; std::printf("FAILED: %s\n", what); }
}

struct Run { double read_end = 0, first_answer = -1, answer_end = 0, longest_gap = 0; };

// a read of `chunks` chunks; an answer of `need` ms of decoding is there from the start (`running`) or asked at `asked`
static Run simulate(bool turns, int chunks, double chunk_ms, double need, double asked, bool running) {
    Run r;
    double t = 0, last = 0, used = 0;
    bool active = running, fresh = false, waiting = !running && need > 0;
    int left = chunks;
    while (left > 0) {
        double leg = 0;
        bool give = false;
        while (left > 0 && !give) {
            t += chunk_ms; leg += chunk_ms; --left; used = 0;
            give = left > 0 && (rt::read_gives_way(turns, active, leg) || (waiting && t >= asked));
        }
        if (waiting && t >= asked) { waiting = false; active = fresh = true; }   // (its own short read: taken as 0 ms)
        if (left == 0 || !turns || !active) continue;
        const double ms = std::min(need, rt::answer_ms(fresh, leg, used));
        fresh = false;
        if (ms > 0) {
            if (r.first_answer < 0) r.first_answer = t;
            r.longest_gap = std::max(r.longest_gap, t - last);
            t += ms; used += ms; need -= ms; last = t;
        }
        if (need <= 0) { active = false; r.answer_end = t; }
    }
    r.read_end = t;
    if (need > 0) { r.longest_gap = std::max(r.longest_gap, t - last); if (r.first_answer < 0) r.first_answer = t; r.answer_end = t + need; }
    return r;
}

int main() {
    check(rt::default_on(false, false) && !rt::default_on(true, false) && !rt::default_on(false, true), "on with CUDA, off on HIP and Metal");
    check(rt::on(nullptr, true) == rt::kDefaultOn && rt::on("", true) == rt::kDefaultOn, "unset or empty: the backend's default");
    for (const bool dflt : {false, true})
        for (const bool file : {false, true}) {
            check(rt::on(nullptr, file, dflt) == (dflt && file) && rt::on("", file, dflt) == (dflt && file), "the default needs the file source alone");
            check(!rt::on("0", file, dflt) && rt::on("1", file, dflt), "0 and 1 win over any default");
        }
    using strata::program::ConcurrentReadSetup;
    using strata::program::serial_by_file_only;
    ConcurrentReadSetup file;
    file.staged_source = true;
    check(serial_by_file_only(file, {}), "the staged file source alone");
    check(!serial_by_file_only({}, {}), "nothing makes the slots wait");
    check(!serial_by_file_only(file, {nullptr, false}), "and no PLE scratch");
    for (bool ConcurrentReadSetup::* why : {&ConcurrentReadSetup::prefill_help, &ConcurrentReadSetup::split_mtp_batch, &ConcurrentReadSetup::fs_slots,
                                            &ConcurrentReadSetup::pcie_dma, &ConcurrentReadSetup::helper_caches, &ConcurrentReadSetup::other_source}) {
        ConcurrentReadSetup one, both = file;
        one.*why = both.*why = true;
        check(!serial_by_file_only(one, {}) && !serial_by_file_only(both, {}), "another reason, alone or beside the file source");
    }
    check(rt::applies(true, true, false, false), "a text read where the slots wait takes turns");
    check(!rt::applies(false, true, false, false), "switch off");
    check(!rt::applies(true, false, false, false), "reads that run beside the slots");
    check(!rt::applies(true, true, true, false), "a picture's read");
    check(!rt::applies(true, true, false, true), "a reserved engine");
    check(!rt::read_gives_way(true, false, 1e9), "a lone read never stops");
    check(!rt::read_gives_way(true, true, rt::kReadMs - 1) && rt::read_gives_way(true, true, rt::kReadMs), "a read has its turn first");
    check(!rt::read_gives_way(false, true, 1e9), "turns off: the read never stops for an answer");
    check(!rt::stuck(1, 5000) && !rt::stuck(rt::kIdleLooks, 1) && rt::stuck(rt::kIdleLooks, rt::kIdleMs), "one slow step is not idleness");
    check(rt::still_fresh(true, 100) && !rt::still_fresh(true, rt::kAnswerMs) && !rt::still_fresh(false, 100), "a turn the budget cut short is not a new answer's long one");
    check(rt::answer_ms(true, 3400, 0) == rt::kAnswerMs, "a new answer gets the whole budget");
    check(rt::answer_ms(false, 3400, 0) == 3400, "a running one as long as the read's leg");
    check(rt::answer_ms(false, 60000, 0) == rt::kAnswerMs, "never more than the budget");
    check(rt::answer_ms(true, 3400, 8000) == 2000, "what is left of the budget");
    check(rt::answer_ms(true, 3400, rt::kAnswerMs) == 0 && rt::answer_ms(true, 3400, 99999) == 0, "the budget ends");

    check(rt::small_chunk(false, true, 8192, 900) == 0 && rt::small_chunk(true, false, 8192, 900) == 0, "a lone read keeps its chunk");
    check(rt::small_chunk(true, true, 8192, 0) == 1024, "no rate yet: a careful first chunk");
    check(rt::small_chunk(true, true, 8192, 900) == 1792 && rt::small_chunk(true, true, 8192, 100) == rt::kChunkFloor, "about 2 s of reading, never under the floor");
    check(rt::small_chunk(true, true, 2048, 5000) == 0, "a fast card's chunk is short enough");
    check(rt::read_gives_way(true, true, 1500, true) && !rt::read_gives_way(true, true, 900, true) && !rt::read_gives_way(true, true, 1500), "a sized chunk is a turn of its own");
    double rate = 900;   // chunks of 0.6 s + 1.1 ms a token (a P40 whose experts are partly streamed)
    for (int i = 0; i < 12; ++i) {
        const double c = (double) rt::small_chunk(true, true, 8192, rate);
        rate = 1000.0 * c / (600 + 1.1 * c);
    }
    const double took = 600 + 1.1 * (double) rt::small_chunk(true, true, 8192, rate);
    check(took > 1400 && took <= rt::kPauseMs, "the size settles where a chunk takes about the pause");

    const Run lone_off = simulate(false, 22, 3400, 0, 0, false), lone_on = simulate(true, 22, 3400, 0, 0, false);
    check(lone_off.read_end == lone_on.read_end, "a lone read costs nothing");
    const Run s_off = simulate(false, 22, 3400, 200, 20000, false), s_on = simulate(true, 22, 3400, 200, 20000, false);
    check(s_off.first_answer == s_off.read_end, "without turns a short question waits for the read");
    check(s_on.first_answer - 20000 <= 3400, "with turns: a chunk at the most");
    check(s_on.read_end == s_off.read_end + 200, "the read is later by the answer alone");
    const Run l_off = simulate(false, 22, 3400, 60000, 0, true), l_on = simulate(true, 22, 3400, 60000, 0, true);
    check(l_off.longest_gap == l_off.read_end, "without turns a running answer stops for the whole read");
    check(l_on.longest_gap <= 3400, "with turns: for a chunk at the most");
    check(l_on.read_end <= 2 * l_off.read_end, "the read takes at most twice as long");
    std::printf("read_turns_test: %d checks, %d bad\n", checks, bad);
    return bad == 0 ? 0 : 1;
}
