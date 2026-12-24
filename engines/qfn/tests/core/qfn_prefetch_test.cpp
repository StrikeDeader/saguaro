// X2 unit test (no GPU, no CUDA): the SAGUARO_QFN_PREFETCH guess rule - recent picks first (newest first, bounded
// by recent_win, per layer, deterministic), the profile heat behind them (capped, deduped, out-of-range pairs
// ignored), the ahead window, the per-step hand cap and the skip filter - the ring's slot-reuse rule
// (ring_pick_slot: an untouched slot wins, else the coldest reusable one; depth-blocked slots wait) - and X2b's
// solo gate (more than one conversation decoding: the ask hands nothing) plus the lane-plan list (the CPU
// lane's own recents, no heat).  The copy and the hit path are ForesightSwap's (its rules are its own); what the
// test pins is what the guess decides.
#include "saguaro_qfn/core/qfn_prefetch.hpp"

#include <cstdio>
#include <vector>

using namespace strata::core;

static int g_failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

namespace {
struct Ask {   // records what ask() handed; `issue_ok` marks the ones whose copy "queued"
    std::vector<std::pair<int64_t, int32_t>> handed;
    bool issue_ok = true;
    bool operator()(int64_t l, int32_t e) { handed.push_back({l, e}); return issue_ok; }
};
struct SkipNone {
    bool operator()(int64_t, int32_t) const { return false; }
};
}  // namespace

int main() {
    // ---- the ring's reuse rule (ring_pick_slot) ---------------------------------------------------------------
    {
        const RingSlotView v[4] = {{false, true, 0}, {true, true, 5}, {true, true, 2}, {true, true, 9}};
        check(ring_pick_slot(v, 4) == 0, "a never-used slot wins over every cold reusable one");
        const RingSlotView w[3] = {{true, true, 5}, {true, true, 2}, {true, true, 9}};
        check(ring_pick_slot(w, 3) == 1, "all used: the coldest reusable slot (smallest last_ref) is picked");
        const RingSlotView x[3] = {{true, false, 1}, {true, false, 2}, {true, false, 3}};
        check(ring_pick_slot(x, 3) == -1, "every slot still loading or still readable: no slot (busy)");
        const RingSlotView y[3] = {{true, false, 0}, {true, true, 7}, {true, true, 8}};
        check(ring_pick_slot(y, 3) == 1, "reusability beats coldness: the depth-blocked coldest slot waits");
        const RingSlotView z[3] = {{true, true, 7}, {true, false, 1}, {false, true, 0}};
        check(ring_pick_slot(z, 3) == 2, "the untouched slot is found past the blocked ones");
        check(ring_pick_slot(nullptr, 0) == -1, "an empty ring hands nothing");
    }

    // ---- the guess rule (QfnPrefetch) -------------------------------------------------------------------------
    // 1. No routing yet and no profile: nothing to guess.
    {
        QfnPrefetch p(4, 8);
        p.log_windows = 0;
        Ask a;
        check(p.ask(0, 0, a, SkipNone{}) == 0 && a.handed.empty(), "cold start without a profile guesses nothing");
    }

    // 2. Heat only: the profile's order, capped per layer, out-of-range pairs ignored, only L+1 (ahead = 1).
    {
        QfnPrefetch p(4, 8);
        p.log_windows = 0;
        p.rank = 3;
        p.set_profile({{1, 4}, {2, 7}, {1, 2}, {1, 5}, {1, 6}, {1, 7}, {9, 1}, {1, 99}, {-1, 3}});
        Ask a;
        check(p.ask(0, 0, a, SkipNone{}) == 2, "heat: ask hands at most max_ask (default 2)");
        check(a.handed.size() == 2 && a.handed[0] == std::make_pair<int64_t, int32_t>(1, 4) &&
                  a.handed[1] == std::make_pair<int64_t, int32_t>(1, 2),
              "heat order decides the first hands, and the out-of-range profile pair was not kept");
        Ask b;
        p.max_ask = 16;
        check(p.ask(0, 0, b, SkipNone{}) == 3 && b.handed[2] == std::make_pair<int64_t, int32_t>(1, 5) &&
                  b.handed.size() == 3,
              "the layer's heat list is capped at rank (4, 2, 5 - not 6, not 7) and 1's pair of a bad layer too");
        Ask c;
        check(p.ask(1, 0, c, SkipNone{}) == 1 && c.handed[0] == std::make_pair<int64_t, int32_t>(2, 7),
              "ask at layer 1 guesses layer 2's heat (ahead = 1 means exactly one layer ahead)");
        Ask d;
        check(p.ask(3, 0, d, SkipNone{}) == 0, "the last layer has no layer ahead to guess");
    }

    // 3a. Recents newest-first, bounded by recent_win (edge inclusive), padding ids and other layers isolated.
    {
        QfnPrefetch p(4, 8);
        p.log_windows = 0;
        p.recent_win = 3;
        p.max_ask = 16;
        const int32_t w2[] = {6, 7, -1, 99};   // padding ids (-1, out of range) must not be recorded
        p.record(1, w2, 4, 2);
        const int32_t w4[] = {5, 5, 6};
        p.record(1, w4, 3, 4);
        const int32_t l0[] = {0};
        p.record(0, l0, 1, 4);   // another layer's pick must not leak into layer 1's guesses
        Ask a;
        p.ask(0, 4, a, SkipNone{});
        check(a.handed.size() == 3 && a.handed[0].second == 5 && a.handed[1].second == 6 && a.handed[2].second == 7,
              "recents newest-first (5, 6 over 7), padding ids and the other layer's pick absent");
        Ask c;
        p.ask(0, 5, c, SkipNone{});   // 7's stamp is window 2's: 5 + 1 - 3 = 3 <= recent_win stays
        check(c.handed.size() == 3 && c.handed[2].second == 7, "the recent_win edge is inclusive");
        Ask b;
        p.ask(0, 6, b, SkipNone{});   // 6 + 1 - 3 = 4 > recent_win: the window-2 pick falls out
        check(b.handed.size() == 2 && b.handed[0].second == 5, "a pick falls out after recent_win windows");
    }

    // 3b. Heat behind recents, deduped: an expert both recent and hot is handed once, and recents lead.
    {
        QfnPrefetch p(4, 8);
        p.log_windows = 0;
        p.max_ask = 16;
        p.set_profile({{1, 3}, {1, 4}});
        const int32_t w[] = {3};
        p.record(1, w, 1, 4);
        Ask a;
        p.ask(0, 4, a, SkipNone{});
        check(a.handed.size() == 2 && a.handed[0].second == 3 && a.handed[1].second == 4,
              "a hot recent leads the list and is not followed by a second copy of itself");
    }

    // 3c. A layer's recents are capped at rank, newest first (a chatty layer cannot starve the hands).
    {
        QfnPrefetch p(4, 8);
        p.log_windows = 0;
        p.rank = 2;
        p.max_ask = 16;
        const int32_t w[] = {1, 2, 3};
        p.record(1, w, 3, 4);
        Ask a;
        p.ask(0, 4, a, SkipNone{});
        check(a.handed.size() == 2 && a.handed[0].second == 1 && a.handed[1].second == 2,
              "recents are capped at rank (deterministic tie: by index)");
    }

    // 4. A pipelined window stamps ahead of this one's clock: its pick is still a recent.
    {
        QfnPrefetch p(4, 8);
        p.log_windows = 0;
        const int32_t w[] = {4};
        p.record(1, w, 1, 9);   // stamped by window 9
        Ask a;
        p.ask(0, 8, a, SkipNone{});
        check(a.handed.size() == 1 && a.handed[0].second == 4, "a future stamp is recent (two windows in flight)");
    }

    // 5. skip(): resident / already-held experts are not handed and not counted; the next candidate takes the place.
    {
        QfnPrefetch p(4, 8);
        p.log_windows = 0;
        p.set_profile({{1, 0}, {1, 1}, {1, 2}});
        Ask a;
        p.max_ask = 2;
        p.rank = 3;
        const int n = p.ask(0, 0, a, [](int64_t l, int32_t e) { return l == 1 && e == 0; });
        check(n == 2 && a.handed.size() == 2 && a.handed[0].second == 1 && a.handed[1].second == 2,
              "a skipped expert frees its hand for the next candidate");
        check(p.guess_count() == 2 && p.issued_count() == 2 && p.steps() >= 1, "counters count hands, not skips");
    }

    // 6. ahead > 1: the nearer layer spends the hands first; a further layer's pick is still guessed when they spare.
    {
        QfnPrefetch p(4, 8);
        p.log_windows = 0;
        p.ahead = 2;
        p.max_ask = 4;
        p.rank = 6;
        p.set_profile({{1, 1}, {2, 2}, {3, 3}});
        Ask a;
        p.ask(0, 0, a, SkipNone{});
        check(a.handed.size() == 2 && a.handed[0] == std::make_pair<int64_t, int32_t>(1, 1) &&
                  a.handed[1] == std::make_pair<int64_t, int32_t>(2, 2),
              "ahead = 2 asks L+1 before L+2");
        Ask b;
        p.ask(2, 0, b, SkipNone{});
        check(b.handed.size() == 1 && b.handed[0].first == 3, "and stops at the last layer");
    }

    // 7. issue() = false (a copy refused: ring busy, bytes not pinned): a guess, not an issued copy.
    {
        QfnPrefetch p(4, 8);
        p.log_windows = 0;
        p.set_profile({{1, 3}});
        Ask a;
        a.issue_ok = false;
        p.ask(0, 0, a, SkipNone{});
        check(p.guess_count() == 1 && p.issued_count() == 0, "a refused copy is still a guess, never an issue");
    }

    // 8. record() guards: a bad layer or ids do nothing, and an out-of-range id is never guessed.
    {
        QfnPrefetch p(4, 8);
        p.log_windows = 0;
        const int32_t w[] = {-1, 8, 7};   // 8 == n_expert: out of range
        p.record(-1, w, 3, 1);
        p.record(4, w, 3, 1);
        p.record(1, w, 3, 1);
        Ask a;
        p.ask(0, 1, a, SkipNone{});
        check(a.handed.size() == 1 && a.handed[0] == std::make_pair<int64_t, int32_t>(1, 7),
              "only the in-range pick of a valid layer is recorded");
    }

    // 9. X2b's solo gate: while more than one conversation decodes the ask hands nothing and counts a gated
    //    step; with one (or none counted) it guesses as before, and record() keeps working while gated.
    {
        QfnPrefetch p(4, 8);
        p.log_windows = 0;
        p.set_profile({{1, 3}});
        p.decoding.store(2);
        Ask a;
        check(p.ask(0, 0, a, SkipNone{}) == 0 && a.handed.empty(), "two chats decoding: the ask hands nothing");
        check(p.gated_count() == 1 && p.steps() == 0 && p.guess_count() == 0,
              "a gated step counts as gated, never as a layer step or a guess");
        const int32_t w[] = {6};
        p.record(1, w, 1, 0);   // record goes on while gated: the recents survive the two-chat spell
        p.decoding.store(1);
        Ask b;
        p.max_ask = 4;
        check(p.ask(0, 0, b, SkipNone{}) == 2 && b.handed[0].second == 6 && b.handed[1].second == 3,
              "one chat decoding: the gate is open again, and the gated spell's recent leads");
        p.decoding.store(0);
        Ask c;
        check(p.ask(0, 0, c, SkipNone{}) == 2, "nothing counted (the solo paths leave it 0): the gate stays open");
        p.decoding.store(3);
        Ask d;
        p.ask(0, 1, d, SkipNone{});
        check(p.gated_count() == 2, "four chats gate too");
    }

    // 10. X2b's lane plan: the list is the CPU lane's own recents and nothing else - the profile's heat is out
    //     (the dispatch records only the experts its lane computes); with the flag off the same state still
    //     fills up from heat, X2's rule intact.
    {
        QfnPrefetch p(4, 8);
        p.log_windows = 0;
        p.max_ask = 8;
        p.lane_plan = 1;
        p.set_profile({{1, 5}, {1, 6}});
        Ask a;
        check(p.ask(0, 0, a, SkipNone{}) == 0, "lane plan: heat alone guesses nothing");
        const int32_t w[] = {2, 3};
        p.record(1, w, 2, 1);   // what the CPU lane computes at layer 1 (the hook filters kind == -1)
        Ask b;
        p.ask(0, 1, b, SkipNone{});
        check(b.handed.size() == 2 && b.handed[0].second == 2 && b.handed[1].second == 3,
              "lane plan: the lane's recorded picks are handed, in the recents order, heat absent");
        p.lane_plan = 0;
        Ask d;
        p.ask(0, 1, d, SkipNone{});
        check(d.handed.size() == 4 && d.handed[2].second == 5 && d.handed[3].second == 6,
              "the flag off: the same state hands recents AND heat (X2's rule unchanged)");
    }

    if (g_failures == 0) {
        std::printf("qfn_prefetch_test: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "qfn_prefetch_test: %d failures\n", g_failures);
    return 1;
}
