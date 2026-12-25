#include "saguaro_qfn/program/kept_plan.hpp"
#include "saguaro_qfn/program/read_stop.hpp"
#include "saguaro_qfn/prefill/pipe_auto.hpp"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

// kept-read-plan-141: a prompt read stopped and kept in its batch slot (G10, keep_stopped_read) planned the REST
// again - read_run's run() called plan_chunk(z - a, a) on the remainder - so its chunk boundaries differed from an
// uninterrupted read of the same prompt (mangonel: 11,775 tokens went on in ~2048-token chunks where the
// uninterrupted read uses 1024).  The fix carries the segment's ConversationCheckpoint::PromptPlan with the kept
// state (the slot's partial_plan, as the BYIELD park and the request path's checkpoints carry theirs), adm_prepare
// picks it up for the slot's own kept state, and run() validates it (kept_plan.hpp's verdict) before reading on in
// its chunks.  A changed prompt length or a dropped slot forgets it; a plan that no longer fits is planned again.
//
// The legs below are read_run's run(): the plan verdict, plan_chunk / force_chunk, the chunk loop through
// read_stop's at_chunk / run_end, and the spend rule (a kept plan survives a pause inside its segment).  The
// plan rule is the real one: pipe_auto::chunk_for_ratio, the b/a rule Prefill::pipeline_chunk uses at r > 0
// (--prefill-pipe 92 on a two-stage split: mangonel's shape, 11,775-token prompt, 2048-token buffers).

namespace {

using strata::core::ConversationCheckpoint;
using strata::program::kept_plan::Use;

struct FakePrefill {   // run_impl's chunk loop and plan_chunk's rule, as far as the carried plan goes
    int64_t cap = 2048;
    int stages = 2;
    int64_t r = 92;                      // --prefill-pipe 92: whole tokens (the r > 0 path)
    int64_t forced = 0;                  // force_chunk: the chunk the run reads in
    std::function<bool()> stop_at_chunk;
    std::function<void(int64_t)> on_chunk_done;
    std::vector<int64_t> chunk_ends;     // the absolute positions chunks ended at, in run order
    int64_t stopped = -1;
    int64_t chunk() const { return cap; }
    int64_t plan_chunk(int64_t n) const { return strata::prefill::pipe_auto::chunk_for_ratio(n, cap, stages, r); }
    void force_chunk(int64_t c) { forced = c; }
    bool run(int64_t n, int64_t pos0, std::string& err) {
        stopped = -1;
        const int64_t C = forced > 0 ? forced : cap;
        for (int64_t c0 = 0; c0 < n; c0 += C) {
            if (c0 > 0 && stop_at_chunk && stop_at_chunk()) { stopped = c0; break; }
            const int64_t T = std::min(C, n - c0);
            if (on_chunk_done) on_chunk_done(pos0 + c0 + T);
            chunk_ends.push_back(pos0 + c0 + T);
        }
        return true;   // (Prefill::run drains the later stages here: every chunk before `stopped` is complete)
    }
};

struct Leg {   // one admission's read: read_run's state and run(z)
    FakePrefill sp;
    int64_t at = 0, read_end = 0;
    bool adm_stop = false, paused = false, read_ok = false;
    ConversationCheckpoint::PromptPlan keep_plan;   // what adm_prepare's pickup left in the job (empty: a fresh plan)
    ConversationCheckpoint::PromptPlan seg_plan;    // the plan this leg's runs make - keep_stopped_read keeps it
    std::vector<int64_t> chunk_ends;                // every chunk end this leg's runs made

    bool run(int64_t z) {   // read_run's run(z)
        if (z <= at) return true;
        if (strata::program::read_stop::before_run(adm_stop)) { paused = true; return true; }
        const int64_t a = at;
        const bool fits = keep_plan.chunk <= sp.chunk();
        const bool same_pipe = true;   // the pipe setting does not move in the test
        const Use use = strata::program::kept_plan::verdict(keep_plan, a, z, fits, same_pipe);
        int64_t c;
        if (use == Use::yes) c = keep_plan.chunk;
        else c = sp.plan_chunk(z - a);
        if (c > 0) {
            const bool chunked = c < std::min(z - a, sp.chunk());
            sp.force_chunk(c);
            seg_plan = ConversationCheckpoint::PromptPlan{c, a, z, 0, 0.0, z - a <= c, chunked};
        }
        std::string err;
        if (!sp.run(z - a, a, err)) return false;
        chunk_ends.insert(chunk_ends.end(), sp.chunk_ends.begin(), sp.chunk_ends.end());
        sp.chunk_ends.clear();
        at = strata::program::read_stop::run_end(a, z, sp.stopped);
        paused = sp.stopped >= 0;
        // the kept plan is spent once its segment is read; a run a stop ended inside the segment keeps it
        if (!(use == Use::yes && paused)) keep_plan = {};
        return true;
    }
};

// One admission: the prompt of `n` tokens from `resume`, a BSTOP landing once the read has passed `stop_after`
// (-1: none), with `plan` what adm_prepare's pickup left in the job (empty: nothing kept, a fresh plan).
Leg read(int64_t n, int64_t resume, int64_t stop_after, const ConversationCheckpoint::PromptPlan& plan) {
    Leg L;
    L.at = resume;
    L.read_end = n - 1;
    L.keep_plan = plan;
    L.sp.on_chunk_done = [&](int64_t done) {
        if (stop_after >= 0 && done >= stop_after) L.adm_stop = true;   // the BSTOP comes in during the next chunk
    };
    L.sp.stop_at_chunk = [&] { return strata::program::read_stop::at_chunk(L.adm_stop, false); };
    L.read_ok = L.run(L.read_end);
    return L;
}

bool tail_of(const std::vector<int64_t>& all, const std::vector<int64_t>& part) {
    if (part.empty() || part.size() > all.size()) return false;
    const size_t off = all.size() - part.size();
    for (size_t i = 0; i < part.size(); ++i)
        if (all[off + i] != part[i]) return false;
    return true;
}

}  // namespace

int main() {
    namespace kp = strata::program::kept_plan;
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
    {
        const int64_t read_end = 11774;
        const ConversationCheckpoint::PromptPlan P{1024, 0, read_end, 0, 0.0, false, true};
        on(kp::verdict(P, 4096, read_end, true, true) == Use::yes, true, "on the plan's grid, the segment's end, the buffers and the pipe unchanged: the plan is used");
        on(kp::verdict(P, 4096, read_end, false, true) == Use::again, true, "the chunk no longer fits the buffers: planned again");
        on(kp::verdict(P, 4096, read_end, true, false) == Use::again, true, "the pipe moved: planned again");
        on(kp::verdict(P, 4096, 8192, true, true) == Use::no, true, "a different segment end: not this plan's segment");
        on(kp::verdict(P, 4096 + 512, read_end, true, true) == Use::no, true, "off the plan's chunk grid: no");
        on(kp::verdict(P, -1, read_end, true, true) == Use::no, true, "below the plan's start: no");
        on(kp::verdict(P, read_end, read_end, true, true) == Use::no, true, "the segment is behind the read: no");
        on(kp::verdict(ConversationCheckpoint::PromptPlan{}, 0, read_end, true, true) == Use::no, true, "no plan: as today");
        const ConversationCheckpoint::PromptPlan P2{1024, 4096, read_end, 0, 0.0, false, true};
        on(kp::verdict(P2, 8192, read_end, true, true) == Use::yes, true, "a second keep's plan: the grid is relative to its own from");

        on(kp::keep_matches(P, true, 11775, 11775, 4096, 4096), true, "the slot's own kept state, the same prompt: the plan is picked up");
        on(kp::keep_matches(P, false, 11775, 11775, 4096, 4096), false, "a slot another chat took: no plan");
        on(kp::keep_matches(P, true, 11775, 15000, 4096, 4096), false, "a changed prompt length: no plan (planned for another n)");
        on(kp::keep_matches(P, true, 11775, 11775, 4096, 3072), false, "a shallower checkpoint's start: no plan");
        on(kp::keep_matches(P, true, 11775, 11775, 0, 0), false, "a dropped slot: no plan");
        on(kp::keep_matches(ConversationCheckpoint::PromptPlan{}, true, 11775, 11775, 4096, 4096), false, "no plan kept: nothing to pick up");
    }

    // ---- the card shape: 11,775 tokens, 2048-token buffers, a two-stage split at r=92 (mangonel's numbers) -------
    const int64_t n = 11775, read_end = n - 1;
    const Leg full = read(n, 0, -1, {});   // the uninterrupted read: the chunks the engine would use
    eq(full.at, read_end, "the uninterrupted read reaches its end");
    eq(full.chunk_ends.front(), 1024, "the uninterrupted read's first chunk end: the real rule's 1024 for this shape");

    // a stop at a chunk end: the run ends there, the slot keeps the read and the segment's plan
    {
        const Leg cut = read(n, 0, 4096, {});
        on(cut.paused, true, "the cut is paused");
        eq(cut.at, 4096, "the cut stands at the chunk end the stop landed on");
        const int64_t held = strata::program::read_stop::kept(cut.at, n, false, false);
        eq(held, 4096, "the slot keeps every token read (G10)");
        on(kp::keep_matches(cut.seg_plan, true, n, n, held, held), true, "the keep's plan is the slot's own kept state's");

        // the resume with the same prompt: the carried plan reads on in the same chunks
        const Leg back = read(n, held, -1, cut.seg_plan);
        eq(back.at, read_end, "the resume reads to its end");
        on(tail_of(full.chunk_ends, back.chunk_ends), true, "the resumed read's chunks are the uninterrupted read's chunks");

        // the resume without the carried plan (the engine as before this fix): the rest planned again
        const Leg old = read(n, held, -1, {});
        eq(old.at, read_end, "the old resume also reads to its end");
        on(tail_of(full.chunk_ends, old.chunk_ends), false, "the old resume's chunks land on other boundaries");
        eq(old.chunk_ends.front(), held + 768, "the old resume plans the rest again: 7,678 tokens at 768, not the 1024 of the full read");
    }

    // a stop that comes in between layers: the run still ends at the chunk's end, and the resume goes on the same
    {
        const Leg cut = read(n, 0, 4500, {});   // the BSTOP comes in inside the 5,120-token chunk
        eq(cut.at, 5120, "a stop inside a chunk ends the run at the chunk's end");
        const Leg back = read(n, cut.at, -1, cut.seg_plan);
        on(tail_of(full.chunk_ends, back.chunk_ends), true, "the resume from a mid-chunk stop goes on in the same chunks");
        const Leg old = read(n, cut.at, -1, {});
        on(tail_of(full.chunk_ends, old.chunk_ends), false, "without the carried plan the old resume lands on other boundaries");
    }

    // a resumed read cut again: the second keep's plan is the segment's real from, and the third leg stays on grid
    {
        const Leg c1 = read(n, 0, 4096, {});
        const Leg c2 = read(n, c1.at, 8192, c1.seg_plan);
        eq(c2.at, 8192, "the second cut stands at its chunk end");
        eq(c2.seg_plan.chunk, 1024, "the second keep's plan keeps the same chunk");
        eq(c2.seg_plan.from, 4096, "... from where the resumed read started");
        eq(c2.seg_plan.to, read_end, "... to the segment's end");
        const Leg c3 = read(n, c2.at, -1, c2.seg_plan);
        on(tail_of(full.chunk_ends, c3.chunk_ends), true, "the third leg reads in the uninterrupted read's chunks");
        eq(c1.at + (c2.at - c1.at) + (c3.at - c2.at), read_end, "three legs read every token of the read once");
    }

    // a give-way pause inside the segment: the admission's next run goes on with the plan it picked up
    {
        Leg L;
        L.read_end = read_end;
        L.keep_plan = ConversationCheckpoint::PromptPlan{1024, 0, read_end, 0, 0.0, false, true};
        bool give_way = false;
        int chunks = 0;
        L.sp.on_chunk_done = [&](int64_t) { if (++chunks == 4) give_way = true; };   // a higher read arrives after the fourth chunk
        L.sp.stop_at_chunk = [&] { return strata::program::read_stop::at_chunk(L.adm_stop, give_way); };
        on(L.run(read_end), true, "the first run reads four chunks");
        on(L.paused, true, "the give-way pauses the read at the chunk end");
        eq(L.at, 4096, "the read stands at the chunk end");
        give_way = false;
        on(L.run(read_end), true, "the admission's next run goes on");
        eq(L.at, read_end, "... to its end");
        on(tail_of(full.chunk_ends, L.chunk_ends), true, "a pause inside the segment keeps the plan for the next run");
    }

    // a changed prompt length: the plan was planned for another n - the slot forgets it, the read plans again
    {
        const ConversationCheckpoint::PromptPlan P{1024, 0, read_end, 0, 0.0, false, true};
        on(kp::keep_matches(P, true, n, 15000, 4096, 4096), false, "a 15,000-token prompt does not pick up the 11,775-token plan");
        const Leg back = read(15000, 4096, -1, {});   // the admission with no plan: a fresh one for its own prompt
        eq(back.at, 14999, "the longer prompt reads to its end");
        on(kp::verdict(P, 4096, 14999, true, true) == Use::no, true, "the old plan's segment end is not the new read's: no, even had it been kept");
    }

    // a slot another chat took: the kept ids are no longer this prompt's prefix - no plan, a fresh one
    {
        const ConversationCheckpoint::PromptPlan P{1024, 0, read_end, 0, 0.0, false, true};
        on(kp::keep_matches(P, false, n, n, 4096, 4096), false, "another chat's slot picks up no plan");
        const Leg back = read(n, 0, -1, {});   // the slot starts fresh for the new conversation
        eq(back.at, read_end, "the new conversation reads to its end");
    }

    std::printf("kept_read_plan_test: %d checks, %d bad\n", checks, bad);
    return bad == 0 ? 0 : 1;
}