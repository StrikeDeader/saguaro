// slot_idle.hpp: when a --batch slot's idle stretch (SAGUARO_ELASTIC_IDLE) starts over.
// slot_budget_order.hpp: the give decision SAGUARO_ELASTIC_IDLE's load-time budget shrink waits on.
#include "saguaro_qfn/program/slot_idle.hpp"
#include "saguaro_qfn/program/slot_budget_order.hpp"

#include <cstdio>

using strata::program::SlotIdleSeen;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    SlotIdleSeen<int> s;
    CHECK(!s.see(0, false, 0, 0));          // decoding: no stretch
    CHECK(!s.see(5, true, 1, 100));         // done and kept: the stretch starts at 5
    CHECK(s.since == 5);
    CHECK(s.see(9, true, 1, 100));          // the same conversation: it goes on from 5
    CHECK(s.since == 5);
    CHECK(!s.see(12, true, 2, 100));        // another request served in between (new stamp): starts over
    CHECK(s.since == 12);
    CHECK(!s.see(13, true, 2, 140));        // it grew (decoded on): starts over
    CHECK(s.since == 13);
    CHECK(!s.see(20, false, 2, 140));       // not kept (dropped, reading, queued): no stretch
    CHECK(!s.see(21, true, 2, 140));        // kept again: a new stretch from 21
    CHECK(s.since == 21 && s.see(30, true, 2, 140));
    using strata::program::next_to_rest;
    using V = std::vector<strata::program::RestSlot>;
    CHECK(next_to_rest(V{}, false) == -1);
    CHECK(next_to_rest(V{{true, true, 5}, {true, true, 3}, {true, true, 9}}, false) == 1);    // the one used longest ago
    CHECK(next_to_rest(V{{true, true, 5}, {false, true, 3}, {true, false, 1}}, false) == 0);  // not a busy one, nor an empty one
    CHECK(next_to_rest(V{{true, true, 9}, {true, false, 3}}, false) == 0);                    // the newest too when someone needs it
    CHECK(next_to_rest(V{{true, true, 9}, {true, false, 3}}, true) == -1);                    // not just to tidy up
    CHECK(next_to_rest(V{{true, true, 9}, {true, true, 3}}, true) == 1);
    CHECK(next_to_rest(V{{true, true, 4}, {false, true, 9}}, true) == 0);                     // the newest one is at work
    using strata::program::fresh_chunks;
    CHECK(fresh_chunks(40, 4747, 1536, 2) == 40);      // a card with room: all of it
    CHECK(fresh_chunks(40, 1600, 1536, 2) == 32);      // what is above the part kept free, no more
    CHECK(fresh_chunks(40, 1536, 1536, 2) == 0 && fresh_chunks(40, 900, 1536, 2) == 0);   // a full card: none
    CHECK(fresh_chunks(0, 4747, 1536, 2) == 0 && fresh_chunks(-3, 4747, 1536, 2) == 0 && fresh_chunks(40, 4747, 0, 0) == 0);
    using strata::program::slot_settles;
    CHECK(slot_settles(2, false, false, -1, -1, -1));                                        // idle: cut to what it holds
    CHECK(!slot_settles(2, true, false, -1, -1, -1) && !slot_settles(2, false, true, -1, -1, -1));
    CHECK(!slot_settles(2, false, false, 2, -1, -1) && !slot_settles(2, false, false, -1, 2, -1));
    CHECK(!slot_settles(2, false, false, -1, -1, 2));   // an admission is restoring into it (rc4's crash, 12-11)
    CHECK(slot_settles(3, false, false, -1, -1, 2));    // the other idle ones still give
    // PLAN-p40-slot-budget-order step 4: the load-time ordering - SAGUARO_ELASTIC_IDLE's shrink of the slot budget
    // made at load waits on the give decision (slot_budget_order.hpp), the arch/VMM call mocked as the conditions
    // the load knows before the budget is carved.  The VMM hosts' order (give runs) keeps the shrink exactly as it
    // was; Paul's P40 order (a --vram-elastic segmented cache, the give refusing it) keeps the budget whole.
    using strata::program::slot_budget_order::GiveOrder;
    using strata::program::slot_budget_order::give_runs;
    auto vmm_host = [] {   // the order the VMM hosts run: give on, VMM cards, a residency table to serve
        GiveOrder o;
        o.give_env = true;
        o.vmm_every_card = true;
        o.profile_empty = false;
        return o;
    };
    {
        GiveOrder o;                                   // the defaults: SAGUARO_ELASTIC_SLOTS_GIVE off
        std::string why = "stale";
        CHECK(!give_runs(o, why));
        CHECK(why == "SAGUARO_ELASTIC_SLOTS_GIVE is off");
    }
    {
        GiveOrder o = vmm_host();
        std::string why = "stale";
        CHECK(give_runs(o, why));                      // the give runs: the load's shrink stands (the no-op)
        CHECK(why.empty());
    }
    {
        GiveOrder o = vmm_host();
        o.cache_segmented = true;                      // Paul's P40: --vram-elastic's segmented cache
        std::string why;
        CHECK(!give_runs(o, why));                     // -> the budget stays whole at load, the cache sized around it
        CHECK(why == "an expert cache is not in VMM");
    }
    {
        GiveOrder o = vmm_host();
        o.vmm_every_card = false;                      // a card without VMM: its cache is one cudaMalloc
        std::string why;
        CHECK(!give_runs(o, why));
        CHECK(why == "an expert cache is not in VMM");
    }
    {
        GiveOrder o = vmm_host();
        o.adapt_async = true;
        std::string why;
        CHECK(!give_runs(o, why) && why == "--adapt-async is on");
    }
    {
        GiveOrder o = vmm_host();
        o.prefill_head_alias = true;
        std::string why;
        CHECK(!give_runs(o, why) && why == "--prefill-head-alias is on");
    }
    for (bool GiveOrder::* f : {&GiveOrder::no_pool, &GiveOrder::no_capture, &GiveOrder::no_token_graph,
                                &GiveOrder::dump_layers, &GiveOrder::dump_halves, &GiveOrder::cache_empty}) {
        GiveOrder o = vmm_host();
        o.*f = true;                                   // each of these leaves the give decision without a table
        std::string why;
        CHECK(!give_runs(o, why));
        CHECK(why == "there is no residency table");
    }
    {
        GiveOrder o = vmm_host();
        o.profile_empty = true;                        // no --expert-profile: nothing ranked, no table
        std::string why;
        CHECK(!give_runs(o, why) && why == "there is no residency table");
    }
    {
        GiveOrder o = vmm_host();
        o.adapt_async = true;
        o.cache_segmented = true;                      // the first refusal names itself, in the give decision's order
        std::string why;
        CHECK(!give_runs(o, why) && why == "--adapt-async is on");
    }
    // p40-g4-diag: Paul's P40 order (one NVIDIA card, "vram_elastic" for the pictures, --batch 1, the ELASTIC_SLOTS
    // keys) - the segments yield so the cache opens in VMM and the give runs, as on the T4 and the 9070 XT
    using strata::program::slot_budget_order::segments_yield;
    {
        GiveOrder o = vmm_host();
        o.cache_segmented = true;
        CHECK(segments_yield(o, true));
        o.cache_segmented = false;                     // the give's decision with the yield applied
        std::string why = "stale";
        CHECK(give_runs(o, why) && why.empty());
    }
    {
        GiveOrder o = vmm_host();
        CHECK(!segments_yield(o, true));               // not segmented: nothing to yield (the VMM hosts: a no-op)
        o.cache_segmented = true;
        CHECK(!segments_yield(o, false));              // no elastic batch slots: the segments keep the VRAM command
    }
    for (bool GiveOrder::* f : {&GiveOrder::adapt_async, &GiveOrder::prefill_head_alias, &GiveOrder::no_pool,
                                &GiveOrder::profile_empty, &GiveOrder::cache_empty}) {
        GiveOrder o = vmm_host();
        o.cache_segmented = true;
        o.*f = true;                                   // the give refuses for another reason: the segments stay
        CHECK(!segments_yield(o, true));
    }
    {
        GiveOrder o = vmm_host();
        o.cache_segmented = true;
        o.give_env = false;                            // SAGUARO_ELASTIC_SLOTS_GIVE off: the segments stay
        CHECK(!segments_yield(o, true));
        o.give_env = true;
        o.vmm_every_card = false;                      // a card without VMM: the segments stay
        CHECK(!segments_yield(o, true));
    }
    if (fails == 0) std::printf("slot_idle_test: all passed\n");
    return fails == 0 ? 0 : 1;
}
