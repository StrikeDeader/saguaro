// Decode work stealing (SAGUARO_DECODE_WORK_STEAL): the gate, the (layer, expert) share and the off-card cost
// model - no GPU, no model.  The header is arithmetic only; this checks the arithmetic against the numbers the
// plan's estimate is made of (PLAN-x5): the fleet capture's bandwidths (docs/media/monitor-4xT4.svg) and the
// geometry of the expert blob (include/saguaro_qfn/core/geometry.hpp: 3 x 2560 x 640 params, UD-Q4_K_XL ~ 3 MiB).
#include <cmath>
#include <cstdio>
#include <string>

#include "saguaro_qfn/core/work_steal.hpp"

using namespace strata::core::steal;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    // ---- the gate: off unless every term is right, the first reason named --------------------------------------
    StealSetup off;   // default: nothing asked
    CHECK(std::string(work_steal_off(off)) == "not asked (SAGUARO_DECODE_WORK_STEAL=1)");
    off.asked = true;
    CHECK(std::string(work_steal_off(off)) ==
          "not a layer split of two stage cards or more (no waiting stage card to steal to)");
    off.split = true; off.stages = 2;
    CHECK(std::string(work_steal_off(off)) == "no resident RAM expert copy for the idle card to read blobs from (--resident-experts)");
    off.resident_ram = true;
    CHECK(std::string(work_steal_off(off)) == "the idle card runs no bit-identical hit-path kernels");
    off.same_kernels = true;
    CHECK(work_steal_off(off) == nullptr);   // a real split, RAM copy, matching kernels: it could run
    StealSetup p = off; p.peer = true;
    CHECK(std::string(work_steal_off(p)) == "a --peer-device tier owns the second card");
    p = off; p.remote_opt = true;
    CHECK(std::string(work_steal_off(p)) == "a spare card already lends this split (--expert-cache-device / --remote-expert-opt)");
    p = off; p.remote_cache = true;
    CHECK(work_steal_off(p) != nullptr);
    // the peer and the spare-card reasons come before the RAM copy's: they name who owns the card first
    p = StealSetup{}; p.asked = true; p.peer = true;
    CHECK(std::string(work_steal_off(p)).rfind("not a layer split", 0) == 0);   // still not a split at all
    p.split = true; p.stages = 2;
    CHECK(std::string(work_steal_off(p)) == "a --peer-device tier owns the second card");
    StealSetup one = off; one.stages = 1;
    CHECK(work_steal_off(one) != nullptr);

    // ---- the share: by (layer, expert), stable, monotone, and roughly the asked fraction ------------------------
    for (int64_t l = 0; l < 8; ++l)
        for (int64_t e = 0; e < 8; ++e) CHECK(expert_steals(l, e, 0.5) == expert_steals(l, e, 0.5));
    CHECK(!expert_steals(7, 9, 0.0));
    CHECK(!expert_steals(7, 9, -1.0));
    CHECK(expert_steals(7, 9, 1.0));
    CHECK(expert_steals(7, 9, 2.0));   // clamped
    for (double want : {0.1, 0.3, 0.5}) {
        int took = 0, total = 0;
        for (int64_t l = 0; l < 48; ++l)
            for (int64_t e = 0; e < 512; ++e) { if (expert_steals(l, e, want)) ++took; ++total; }
        const double got = (double) took / (double) total;
        CHECK(std::fabs(got - want) < 0.03);
        if (want > 0.1) {
            bool nested = true;
            for (int64_t l = 0; l < 48 && nested; ++l)
                for (int64_t e = 0; e < 512; ++e)
                    if (expert_steals(l, e, want - 0.1) && !expert_steals(l, e, want)) { nested = false; break; }
            CHECK(nested);
        }
    }

    // ---- the cost model on the fleet rig's numbers (PCIe 3.0: the copy kills it) --------------------------------
    const uint64_t blob = 3u << 20;        // UD-Q4_K_XL's expert blob (the capture's 48.7 GiB / 16,692 slots)
    const double gen3 = 11.0, card = 180.0, pool = 25.0;
    CHECK(std::fabs(copy_ms(blob, gen3) - 0.2663) < 0.001);          // ~0.27 ms before the row even starts
    CHECK(std::fabs(compute_ms(blob, card) - 0.0163) < 0.001);       // ~10x cheaper than the copy it waits on
    CHECK(std::fabs(keep_cpu_ms(blob, pool) - 0.1172) < 0.001);
    CHECK(copy_ms(blob, gen3) > 10.0 * compute_ms(blob, card));      // bytes move far slower than the card reads them
    CHECK(!cold_pays(blob, 2, 2560, gen3, card, pool));              // the plan's answer: killed by the copy, on Gen3
    CHECK(!cold_pays(blob, 2, 2560, gen3, card, 20.0));              // and not saved by a slower pool at the exact blob
    // a warm row is the shipped helper's cost: no copy at all, so it pays whenever the CPU keeps the row today
    CHECK(steal_warm_ms(blob, 2, 2560, gen3, card) < keep_cpu_ms(blob, pool));
    CHECK(return_ms(2, 2560, gen3) < 0.002);                          // the rows back are noise against the blob
    // the break-even link: ~29 GiB/s at these numbers - between PCIe 4.0 and 5.0, nowhere on our cards (Gen3/Gen5)
    {
        const double be = break_even_link_gibs(blob, pool, 2, 2560, card);
        CHECK(be > 26.0 && be < 32.0);
        // at or above it the cold steal starts paying, below it it does not (Gen4 26 GiB/s is right at the edge,
        // Gen5 45 GiB/s pays, a pool faster than the card's read leaves nothing to win at any link)
        CHECK(!cold_pays(blob, 2, 2560, be - 0.01, card, pool) || !cold_pays(blob, 2, 2560, be, card, pool));
        CHECK(cold_pays(blob, 2, 2560, be + 1.0, card, pool));
        CHECK(cold_pays(blob, 2, 2560, 45.0, card, pool));            // the P40-class "may win elsewhere" card class
        CHECK(break_even_link_gibs(blob, 200.0, 2, 2560, card) == 0.0);   // CPU reads faster than the card computes
        CHECK(break_even_link_gibs(blob, 0.0, 2, 2560, card) == 0.0);
    }
    // warm rows that fit the idle window: the first row pays the read, every further one only its return
    CHECK(warm_rows_within(0.0, blob, 2560, card, gen3) == 0);
    CHECK(warm_rows_within(steal_warm_ms(blob, 1, 2560, gen3, card), blob, 2560, card, gen3) >= 1);
    {
        const int64_t r1 = warm_rows_within(0.3, blob, 2560, card, gen3);
        const int64_t r2 = warm_rows_within(0.6, blob, 2560, card, gen3);
        CHECK(r1 >= 1);
        CHECK(r2 > r1);
    }

    // ---- the off-card estimate: the fleet rig does not clear the 3 % bar -----------------------------------------
    // docs/media/monitor-4xT4.svg: 8 chats decoding on the 4x T4 split - 7.9 ms/token, 18.98 blobs from RAM per
    // token, link under 4 % busy, VRAM hit 96.0 %.  Even priced at its most generous - EVERY miss is a CPU row
    // (cpu_row_share 1) and every removed pool-ms shortens the step (critical_share 1) - a cold steal on Gen3
    // removes nothing: keep < steal, so the gain is 0, far under the plan's bar.
    DecodeStep fleet;
    fleet.step_ms = 7.9;
    fleet.misses_per_token = 18.98;
    fleet.cpu_row_share = 1.0;
    CHECK(steal_gain_pct(fleet) == 0.0);
    CHECK(!worth_building(steal_gain_pct(fleet)));
    fleet.cpu_row_share = 0.3;
    CHECK(steal_gain_pct(fleet) == 0.0);
    // and a real split has no warm hit either (each stage caches its own range's ranked pairs)
    fleet.warm_hit = 0.0;
    CHECK(steal_gain_pct(fleet) == 0.0);
    // the model is not rigged to say no: with a cheap link (Gen5) the cold steal pays; with warm hits on the CPU
    // rows it pays even on Gen3 - the shipped --remote-expert-opt situation, 59 ms against 34 ms per window
    DecodeStep gen5 = fleet;
    gen5.cpu_row_share = 1.0;
    gen5.link_gibs = 45.0;
    CHECK(steal_gain_pct(gen5) > 0.0);
    DecodeStep warm = fleet;
    warm.cpu_row_share = 1.0;
    warm.warm_hit = 1.0;
    CHECK(steal_gain_pct(warm) > 3.0);
    CHECK(worth_building(steal_gain_pct(warm)));
    // guards: no step, no misses, no bandwidth -> no claimed gain
    CHECK(steal_gain_pct(DecodeStep{}) == 0.0);
    DecodeStep z = warm; z.step_ms = 0.0;   CHECK(steal_gain_pct(z) == 0.0);
    z = warm; z.misses_per_token = 0.0;     CHECK(steal_gain_pct(z) == 0.0);
    z = warm; z.link_gibs = 0.0;            CHECK(steal_gain_pct(z) == 0.0);
    CHECK(worth_building(kGainBarPct));
    CHECK(!worth_building(kGainBarPct - 0.01));

    if (failed == 0) std::printf("work_steal_test: ok\n");
    return failed ? 1 : 0;
}
