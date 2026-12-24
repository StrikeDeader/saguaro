// The layer split's multi-chunk prompt help (SAGUARO_PREFILL_HELP_MULTI): the schedule, the share and the ordering
// guard - no GPU, no model.  The header is arithmetic only; this checks the arithmetic against the behaviour the DS4
// read helper (src/ds4, help-guard 8d73f40) pins.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "saguaro_qfn/prefill/prefill_help.hpp"

using namespace strata::prefill::help;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    // ---- the gate: off unless every term is right, the first reason named ------------------------------------
    MultiHelpSetup off;   // default: nothing asked
    CHECK(std::string(multi_help_off(off)) == "not asked (SAGUARO_PREFILL_HELP_MULTI=1)");
    off.asked = true;
    CHECK(std::string(multi_help_off(off)) == "SAGUARO_PREFILL_HELP is off (no idle-stage peer to reuse)");
    off.split_help = true; off.multi_gpu = true; off.stages = 2;
    off.single_chunk = true;   // a one-chunk prompt: the shipped feature already covers it
    CHECK(std::string(multi_help_off(off)) == "one chunk: SAGUARO_PREFILL_HELP already lends the idle card");
    off.single_chunk = false;   // now a multi-chunk read with no helper set yet
    CHECK(std::string(multi_help_off(off)) == "this stage has no helper (the next stage is on the same GPU)");
    off.helper = true;
    CHECK(std::string(multi_help_off(off)) == "not on the MMQ prompt path");
    off.mmq = true;
    CHECK(multi_help_off(off) == nullptr);   // a real multi-chunk MMQ split: it runs
    off.peer = true;
    CHECK(std::string(multi_help_off(off)) == "a --peer-device peer owns the second card");
    off.peer = false; off.fused_ring = true;
    CHECK(std::string(multi_help_off(off)) == "the fused-MoE ring layout (the one-chunk help declines it too)");
    off.fused_ring = false; off.queued = true;
    // a queued / batched read passes the GATE: its chunks come from the queue's worker but still flow stage to stage;
    // whether the neighbour's card is free to lend to is decided per chunk by neighbour_idle_to_lend, not here
    CHECK(multi_help_off(off) == nullptr);
    // and a ONE-chunk read through the queue too: the shipped one-chunk help needs a run WITHOUT a job, so on the
    // queue path nothing else would lend the idle card
    off.single_chunk = true;
    CHECK(multi_help_off(off) == nullptr);
    off.single_chunk = false; off.queued = false;
    CHECK(multi_help_off(off) == nullptr);
    // a one-chunk read run by run() itself stays the shipped feature's (the reason names it)
    MultiHelpSetup solo = off; solo.single_chunk = true;
    CHECK(std::string(multi_help_off(solo)) == "one chunk: SAGUARO_PREFILL_HELP already lends the idle card");
    // a later stage needs a real helper of its own: stages < 2 with multi_gpu stays off
    MultiHelpSetup one = off; one.stages = 1;
    CHECK(multi_help_off(one) != nullptr);

    // ---- the share: by (layer, expert), stable, monotone, and roughly the asked fraction ------------------------
    // bit-identical to itself: the same pair answers the same way over and over
    for (int64_t l = 0; l < 8; ++l)
        for (int64_t e = 0; e < 8; ++e) CHECK(expert_takes(l, e, 0.5) == expert_takes(l, e, 0.5));
    // nothing at 0, everything at 1
    CHECK(!expert_takes(7, 9, 0.0));
    CHECK(!expert_takes(7, 9, -1.0));
    CHECK(expert_takes(7, 9, 1.0));
    CHECK(expert_takes(7, 9, 2.0));   // clamped
    // a 48-layer, 512-expert sweep lands near the asked share (a couple of percent)
    for (double want : {0.1, 0.3, 0.5}) {
        int took = 0, total = 0;
        for (int64_t l = 0; l < 48; ++l)
            for (int64_t e = 0; e < 512; ++e) { if (expert_takes(l, e, want)) ++took; ++total; }
        const double got = (double) took / (double) total;
        CHECK(std::fabs(got - want) < 0.03);
        // and a bigger share never gives back a pair a smaller share took
        if (want > 0.1) {
            bool nested = true;
            for (int64_t l = 0; l < 48 && nested; ++l)
                for (int64_t e = 0; e < 512; ++e)
                    if (expert_takes(l, e, want - 0.1) && !expert_takes(l, e, want)) { nested = false; break; }
            CHECK(nested);
        }
    }
    // a pair is the helper's in EVERY chunk too: the share ignores the chunk, so the rows sum in one stable order
    CHECK(expert_takes(20, 333, 0.3) == expert_takes(20, 333, 0.3));

    // ---- the ordering guard (8d73f40): a helper never starts chunk k before its owner put it --------------------
    // chunk 0 never waits (nothing of the owner precedes it)
    CHECK(may_start_chunk(-1, 0));
    CHECK(may_start_chunk(0, 0));
    // chunk k waits until the owner's watermark reaches it
    CHECK(!may_start_chunk(-1, 1));
    CHECK(!may_start_chunk(0, 1));
    CHECK(may_start_chunk(1, 1));
    CHECK(may_start_chunk(5, 1));
    CHECK(!may_start_chunk(4, 5));
    CHECK(may_start_chunk(5, 5));
    // the hang the guard fixes: the owner is still on chunk k (watermark k-1) - the helper may not start chunk k
    CHECK(!may_start_chunk(0, 2));
    // at most one chunk ahead of what has gone through every stage (f548a05)
    CHECK(helper_within_one_ahead(-1, 0));
    CHECK(!helper_within_one_ahead(-1, 1));
    CHECK(helper_within_one_ahead(0, 1));
    CHECK(!helper_within_one_ahead(0, 2));
    CHECK(helper_within_one_ahead(5, 6));
    CHECK(!helper_within_one_ahead(5, 7));

    // ---- the lend window on the batched / queued read (the guard read from the owner's side) ----------------------
    // nothing handed off yet (the read's first chunk) -> the neighbour idles: lend
    CHECK(neighbour_idle_to_lend(true, -1, 0));
    CHECK(neighbour_idle_to_lend(true, 4, 0));
    // the hand-off of the chunk before this one is still running -> the neighbour is reading it: never lend
    CHECK(!neighbour_idle_to_lend(false, -1, 0));
    CHECK(!neighbour_idle_to_lend(false, 7, 3));
    // the hand-off returned and the neighbour put the chunk before this one -> its card idles and its buffers are free
    CHECK(neighbour_idle_to_lend(true, 2, 3));
    CHECK(neighbour_idle_to_lend(true, 9, 3));   // it ran past it (a smaller chunk on its side counts faster)
    // the hand-off "returned" without the neighbour having put k-1 (a failed/aborted chunk: it did nothing) -> the
    // buffers are free anyway, but the rule keeps the one-ahead invariant: refuse
    CHECK(!neighbour_idle_to_lend(true, 1, 3));
    CHECK(neighbour_idle_to_lend(true, 1, 2));   // k-1 == 1: the chunk it did put is exactly the one before

    // ---- which card is idle when: the static rule still says the fill chunk; the queue decides per chunk ----------
    CHECK(chunk_is_idle_window(0));
    CHECK(!chunk_is_idle_window(1));
    CHECK(!chunk_is_idle_window(9));
    CHECK(idle_owner_chunks(0) == 0);
    CHECK(idle_owner_chunks(1) == 1);
    CHECK(idle_owner_chunks(16) == 1);   // steady state: the neighbour reads its own chunk, not idle
    CHECK(help_chunks_for_stage(1) == 1);
    CHECK(help_chunks_for_stage(16) == 1);

    // ---- the off-card cost model --------------------------------------------------------------------------------
    // 4096 tokens in 1024-token chunks on a 2-stage split, no per-chunk overhead: 4 chunks + the front of the last
    CHECK(pipeline_cost(4096, 1024, 2, 0.0) == 4096.0 + 1024.0);
    // a per-chunk overhead of 256 token-times: 4 chunks x 256 + 4096 + 1*(256 + 1024)
    CHECK(pipeline_cost(4096, 1024, 2, 256.0) == 4.0 * 256.0 + 4096.0 + (256.0 + 1024.0));
    // the help costs exactly the plain read when it helps nothing, or when its share is 0 with no hand-over
    CHECK(pipeline_cost_helped(8192, 1024, 3, 128.0, 0, 0.4, 1.0, 40.0) == pipeline_cost(8192, 1024, 3, 128.0));
    CHECK(pipeline_cost_helped(8192, 1024, 3, 128.0, 8, 0.0, 1.0, 0.0) == pipeline_cost(8192, 1024, 3, 128.0));
    // a share of 0 still pays the hand-over on every helped chunk (the copies, whatever the share removed)
    CHECK(pipeline_cost_helped(8192, 1024, 3, 128.0, 8, 0.0, 1.0, 40.0) > pipeline_cost(8192, 1024, 3, 128.0));
    // a single helped chunk on a 16-chunk read (the strict pipeline's fill window) trims that chunk by share*link and
    // pays the hand-over on it; the read is a little faster, never faster than the model's ceiling
    {
        const int64_t n = 16 * 1024;
        const double plain = pipeline_cost(n, 1024, 2, 0.0);
        const double helped = pipeline_cost_helped(n, 1024, 2, 0.0, 1, 0.4, 1.0, 0.0);
        const double saved = plain - helped;
        CHECK(saved > 0.0);
        CHECK(saved < 1024.0 * 0.4 + 1.0);   // cannot save more than the helped chunk's share
        CHECK(pipeline_speedup(n, 1024, 2, 0.0, 1, 0.4, 1.0, 0.0) > 1.0);
        // the hand-over can eat the whole win: then the speed-up is reported as 1 (never a fake gain)
        CHECK(pipeline_speedup(n, 1024, 2, 0.0, 1, 0.4, 1.0, 1024.0) == 1.0);
    }
    // more idle chunks (a future steady-state share, link < 1 as the helper's own work bites) save more
    {
        const int64_t n = 16 * 1024;
        const double fill = pipeline_speedup(n, 1024, 2, 0.0, 1, 0.4, 1.0, 0.0);
        const double more = pipeline_speedup(n, 1024, 2, 0.0, 16, 0.4, 0.7, 0.0);
        CHECK(more > fill);
        // and a link of 0 (the helper keeps nothing) is no win at all
        CHECK(pipeline_speedup(n, 1024, 2, 0.0, 16, 0.4, 0.0, 0.0) == 1.0);
    }

    if (failed == 0) std::printf("prefill_help_test: ok\n");
    return failed ? 1 : 0;
}
