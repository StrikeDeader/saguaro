#include "saguaro_qfn/program/read_stop.hpp"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>

// layer-pause-reuse-zero (mangonel CB2 G4, 12-18): a low prompt read into a batch slot, cut by a normal request at
// a chunk end ("paused at 28,672 of 48,061"), resumed with "0 of 48,061 tokens reused".  The engine wired the BSTOP
// to Prefill::should_stop - a "cancelled" run that does not say where it stopped - so its keep could only restore a
// checkpoint at or below the run's START: none for a fresh one-message read.  The fix ends the run through
// stop_at_chunk (the give-way's hook), which says where, and keeps every token read (read_stop.hpp).
//
// The chunk loop below is Prefill::run_impl's contract for the two hooks (prefill.hpp: should_stop "checked before
// every chunk: true stops the prompt early, run returns false with err cancelled"; stop_at_chunk "the first stage
// only, checked before every chunk but the first: true ends the run there; run returns true once every stage has
// read the tokens before that chunk, stopped_at() says how many").  The walk is adm_read's: a run to the message
// checkpoint, to the turn checkpoint, to the end (read_end = n - 1), each through read_stop::before_run/run_end.

namespace {

struct FakePrefill {   // run_impl's chunk loop, as far as the two stop hooks go
    int64_t C = 4096;
    std::function<bool()> should_stop, stop_at_chunk;
    std::function<void(int64_t)> on_chunk_done;   // the absolute position a chunk ended at (it ran through every stage)
    int64_t stopped = -1;
    bool run(int64_t n, int64_t pos0, std::string& err) {
        stopped = -1;
        for (int64_t c0 = 0; c0 < n; c0 += C) {
            if (should_stop && should_stop()) { err = "cancelled"; return false; }
            if (c0 > 0 && stop_at_chunk && stop_at_chunk()) { stopped = c0; break; }
            const int64_t T = std::min(C, n - c0);
            if (on_chunk_done) on_chunk_done(pos0 + c0 + T);
        }
        return true;   // (Prefill::run drains the later stages here: every chunk before `stopped` is complete)
    }
};

struct Leg {
    bool read_ok = false, paused = false;
    int64_t at = 0;        // where the read's runs left it
    int64_t read = 0;      // tokens this leg computed through every stage
    int64_t committed = 0; // the deepest chunk end every stage finished (the sessions' real position)
    int64_t kept = 0;      // what the slot keeps (the BRA 0 cancel kept=<n> figure)
    strata::program::read_stop::End end = strata::program::read_stop::End::failed;
};

// One leg of adm_read: the prompt from `resume`, a BSTOP landing once the read has passed `stop_after` (-1: none;
// INT64_MAX-ish: after the last chunk was launched).  `fixed`: the engine as fixed (stop_at_chunk); else as at
// 16db01c3af / v1.3.11 (should_stop, the keep restored the deepest checkpoint at or below the run's start).
Leg leg(int64_t n, int64_t resume, int64_t msg_at, int64_t turn_at, int64_t stop_after, bool fixed,
        bool stop_after_last = false) {
    namespace rs = strata::program::read_stop;
    FakePrefill sp;
    bool adm_stop = false, give_way = false;
    Leg L;
    L.at = resume;
    L.committed = resume;
    const int64_t read_end = n - 1;
    sp.on_chunk_done = [&](int64_t done) {
        L.read += done - L.committed;
        L.committed = done;
        if (stop_after >= 0 && done >= stop_after) adm_stop = true;   // the BSTOP comes in during the next chunk
    };
    if (fixed) {
        sp.should_stop = nullptr;
        sp.stop_at_chunk = [&] { return rs::at_chunk(adm_stop, give_way); };
    } else {
        sp.should_stop = [&] { return adm_stop; };
        sp.stop_at_chunk = [&] { return give_way; };
    }
    std::string err;
    int64_t msg_ck = -1, turn_ck = -1;   // the checkpoints the walk saved (positions)
    auto run = [&](int64_t z) -> bool {
        if (z <= L.at) return true;
        if (fixed && rs::before_run(adm_stop)) { L.paused = true; return true; }
        const int64_t a = L.at;
        if (!sp.run(z - a, a, err)) return false;
        L.at = rs::run_end(a, z, sp.stopped);
        L.paused = sp.stopped >= 0;
        return true;
    };
    auto read = [&]() -> bool {
        if (msg_at > L.at) {
            if (!run(msg_at)) return false;
            if (L.paused) return true;
            msg_ck = msg_at;
        }
        if (turn_at > L.at) {
            if (!run(turn_at)) return false;
            if (L.paused) return true;
            turn_ck = turn_at;
        }
        return run(read_end);
    };
    L.read_ok = read();
    if (stop_after_last) adm_stop = true;   // the stop that came in while the last chunk ran (the final adm_lines)
    L.end = rs::end_of(L.read_ok, L.paused, adm_stop);
    if (!L.read_ok && adm_stop) {
        // as before the fix: the deepest checkpoint at or below the run's start (L.at did not move on a cancel)
        int64_t land = 0;
        for (const int64_t c : {msg_ck, turn_ck})
            if (c > 0 && c <= L.at && c > land) land = c;
        L.kept = rs::kept(land, n, false, false);
    } else if (L.end == rs::End::stopped) {
        L.kept = rs::kept(L.at, n, false, false);
    }
    return L;
}

}  // namespace

int main() {
    namespace rs = strata::program::read_stop;
    int checks = 0, bad = 0;
    auto eq = [&](long long got, long long want, const char* what) {
        ++checks;
        if (got != want) {
            ++bad;
            std::printf("FAIL %s: got %lld, want %lld\n", what, got, want);
        }
    };
    auto on = [&](bool got, bool want, const char* what) { eq(got ? 1 : 0, want ? 1 : 0, what); };

    // ---- the pure rules ----------------------------------------------------------------------------------------
    on(rs::at_chunk(true, false), true, "a BSTOP ends the run at a chunk boundary");
    on(rs::at_chunk(false, true), true, "a give-way does too");
    on(rs::at_chunk(false, false), false, "neither: the run goes on");
    on(rs::before_run(true), true, "a stop already taken starts no next run");
    eq(rs::run_end(8192, 20000, 4096), 12288, "run_end: a run stopped after one chunk stands at a + stopped");
    eq(rs::run_end(8192, 20000, -1), 20000, "run_end: a run that read everything stands at z");
    on(rs::end_of(true, true, true) == rs::End::stopped, true, "paused for a stop: stopped");
    on(rs::end_of(true, false, true) == rs::End::stopped, true, "finished with a stop pending: stopped (not admitted)");
    on(rs::end_of(true, true, false) == rs::End::gave_way, true, "paused, no stop: a give-way");
    on(rs::end_of(true, false, false) == rs::End::finished, true, "no stop: finished");
    on(rs::end_of(false, true, true) == rs::End::failed, true, "a failed read stays failed");
    eq(rs::kept(28672, 48061, false, false), 28672, "kept: every token read");
    eq(rs::kept(48060, 48061, false, false), 48060, "kept: the whole read but the last token");
    eq(rs::kept(48061, 48061, false, false), 0, "kept: never the last token (the slot's first window reads it)");
    eq(rs::kept(0, 48061, false, false), 0, "kept: nothing read keeps nothing");
    eq(rs::kept(4096, 48061, true, false), 0, "kept: a picture read is never kept");
    eq(rs::kept(4096, 48061, false, true), 0, "kept: a tainted slot keeps nothing");

    // ---- the card shape: 48,061 tokens, 4,096-token chunks, one user message (no message checkpoint below 8,192
    //      prompt tokens of prefix; the turn cut a few tokens before the end), a stop once 28,672 are read ---------
    const int64_t n = 48061, msg_at = -1, turn_at = 48057;
    {
        const Leg old = leg(n, 0, msg_at, turn_at, 28672, false);
        eq(old.kept, 0, "BEFORE the fix (should_stop): the cut at 28,672 keeps 0 - the card's '0 of 48,061 reused'");
        on(old.read_ok, false, "before the fix: the stop failed the run ('cancelled')");
        eq(old.committed, 28672, "before the fix: the sessions did sit at 28,672 - the keep just could not say so");
    }
    {
        const Leg cut = leg(n, 0, msg_at, turn_at, 28672, true);
        on(cut.end == rs::End::stopped, true, "fixed: the cut read ends as stopped");
        eq(cut.at, 28672, "fixed: the read stands at the chunk end the stop landed on");
        eq(cut.committed, cut.at, "fixed: where it stands is where every stage committed");
        eq(cut.kept, 28672, "fixed: the slot keeps every token read (BRA 0 cancel kept=28672)");
        const Leg back = leg(n, cut.kept, msg_at, turn_at, -1, true);
        on(back.end == rs::End::finished, true, "the resume reads to its end");
        eq(back.read, n - 1 - cut.kept, "the resume reads only what the cut leg had not");
        eq(cut.read + back.read, n - 1, "the two legs read every prompt token but the last exactly once");
    }
    // every chunk end a stop can land on: the keep is always exactly what was read
    {
        int64_t worst = 0;
        for (int64_t s = 4096; s < n - 1; s += 4096) {
            const Leg cut = leg(n, 0, msg_at, turn_at, s, true);
            const Leg back = leg(n, cut.kept, msg_at, turn_at, -1, true);
            if (cut.kept != cut.committed || cut.kept != s || cut.read + back.read != n - 1) ++worst;
        }
        eq(worst, 0, "a stop at any chunk end keeps exactly the tokens read and the resume reads the rest once");
    }
    // a message checkpoint in the walk (a long system prompt): a stop inside the message run, and one past it
    {
        const Leg a = leg(n, 0, 12000, turn_at, 8192, true);
        eq(a.kept, 8192, "a stop inside the run to the message checkpoint keeps its 8,192");
        const Leg b = leg(n, 0, 12000, turn_at, 12000, true);
        eq(b.kept, 12000, "a stop right at the message checkpoint: no next run starts, 12,000 kept");
        const Leg c = leg(n, 0, 12000, turn_at, 24000, true);
        eq(c.at, 12000 + 4096 * 3, "past the message checkpoint: the run from 12,000 stops at its own chunk end");
        eq(c.kept, c.committed, "... and keeps exactly what it read");
        const Leg o = leg(n, 0, 12000, turn_at, 24000, false);
        eq(o.kept, 12000, "before the fix the same cut kept only the message checkpoint (12,000 of 24,288 read)");
    }
    // the stop that lands while the read's last chunk runs (run 1 of the card: the read finished, the slot was
    // admitted to decode, and the resumed request read from 0 in another slot)
    {
        const Leg late = leg(n, 0, msg_at, turn_at, -1, true, true);
        on(late.end == rs::End::stopped, true, "a stop after the last chunk: stopped, not admitted");
        eq(late.kept, n - 1, "... keeping the whole read (BRA 0 cancel kept=48060)");
    }
    // a resumed leg cut again keeps its own progress on top of what it reused
    {
        const Leg a = leg(n, 0, msg_at, turn_at, 12288, true);
        const Leg b = leg(n, a.kept, msg_at, turn_at, 36864, true);
        eq(b.kept, 36864, "a second cut keeps the first leg's tokens and its own");
        const Leg c = leg(n, b.kept, msg_at, turn_at, -1, true);
        eq(a.read + b.read + c.read, n - 1, "three legs read every token once");
    }

    std::printf("read_stop_test: %d checks, %d bad\n", checks, bad);
    return bad == 0 ? 0 : 1;
}
