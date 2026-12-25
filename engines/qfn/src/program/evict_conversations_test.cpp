// evict_conversations.hpp/.cpp: p3-evict-conversations - the conversations' evictables (MEM-7 ranks
// (1)/(3)/(6), LIFE-10, LIFE-11, D-027): the recent_s rank split, the write-before-drop rule, the
// never-active-or-reading rule and the return-after-give counter.  CPU only (header + the one .cpp).
#include "evict_conversations.hpp"

#include <cstdio>
#include <vector>

using strata::program::AdmitGive;
using strata::program::ConvCand;
using strata::program::IdleStep;
using strata::program::IdleVram;
using strata::program::RamCopyRec;
using strata::program::ReturnAfterGive;
using strata::program::SavedRamCopies;
using strata::program::conv_key;
using strata::program::conv_releasable;
using strata::program::give_way_rank;
using strata::program::idle_step;
using strata::program::idle_vram_pick;

static int fails = 0, checks = 0;
#define CHECK(c) do { ++checks; if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    // the ranks are the compiled table's (read, never retyped - D-002; giveway_order_test pins the table)
    CHECK(give_way_rank("saved_ram_copies") == 1);
    CHECK(give_way_rank("idle_vram_old") == 3);
    CHECK(give_way_rank("idle_vram_recent") == 6);
    CHECK(give_way_rank("not_a_step") == -1);
    CHECK(SavedRamCopies::rank() == 1);
    CHECK(IdleVram::rank_old() == 3);
    CHECK(IdleVram::rank_recent() == 6);

    // ---- the rank split at recent_s (MEM-7 (3)/(6), D-027) ----
    const double recent = saguaro::config::kRecentS;   // the ONE compiled value (120 s until the P0 measurement)
    const double now = 1000.0;
    ConvCand idle{0, false, true, 0.0, now - recent - 1.0};   // turn ended recent_s + 1 ago
    CHECK(idle_step(idle, now) == IdleStep::Old);              // more than recent_s ago: rank 3
    CHECK(idle_step(idle, now, recent) == IdleStep::Old);
    ConvCand just_over{1, false, true, 0.0, now - recent};     // ended exactly recent_s + epsilon...
    just_over.turn_end = now - recent - 0.001;
    CHECK(idle_step(just_over, now) == IdleStep::Old);
    ConvCand at_bar{2, false, true, 0.0, now - recent};        // ended exactly recent_s ago: "more than" is strict
    CHECK(idle_step(at_bar, now) == IdleStep::Recent);         // ... still rank 6
    ConvCand fresh{3, false, true, 0.0, now - 1.0};            // an agent between tool calls
    CHECK(idle_step(fresh, now) == IdleStep::Recent);          // rank 6: keeps its VRAM longest
    CHECK(idle_step(fresh, now - 0.5) == IdleStep::Recent);
    // never an active or reading slot (LIFE-10 gives only IDLE conversations' VRAM)
    ConvCand busy{4, true, true, 0.0, now - 10000.0};
    CHECK(idle_step(busy, now) == IdleStep::None);
    CHECK(!conv_releasable(busy));
    ConvCand resting{5, false, false, 0.0, now - 10000.0};     // holds nothing on the card
    CHECK(idle_step(resting, now) == IdleStep::None);
    CHECK(!conv_releasable(resting));
    CHECK(conv_releasable(idle));
    // the split reads turn_end, not t0: a slot whose request STARTED long ago but whose turn ended
    // moments ago is Recent
    ConvCand long_run{6, false, true, now - 500.0, now - 2.0};
    CHECK(idle_step(long_run, now) == IdleStep::Recent);
    // a caller-supplied recent_s moves the bar (the compiled value is the default, not a hardcoded 120)
    CHECK(idle_step(fresh, now, 0.5) == IdleStep::Old);
    CHECK(idle_step(idle, now, 10000.0) == IdleStep::Recent);

    // ---- the pick: vram_park_pick's rules over ConvCand (behaviour kept) ----
    // several slots: 0 idle (used at t=5), 1 the admission (t=9), 2 idle (t=2), 3 busy
    const std::vector<ConvCand> four = {
        {0, false, true, 5.0, 0.0}, {1, false, true, 9.0, 0.0}, {2, false, true, 2.0, 0.0},
        {3, true, true, 0.5, 0.0},
    };
    CHECK(idle_vram_pick(four, -1, 1, AdmitGive::First) == 1);   // not the source: the admission's copy first
    CHECK(idle_vram_pick(four, -1, 1, AdmitGive::Last) == 2);    // may be the source: D-002 oldest idle first
    CHECK(idle_vram_pick(four, -1, 1, AdmitGive::Never) == 2);
    CHECK(idle_vram_pick(four, 2, 1, AdmitGive::Last) == 0);     // keep excluded
    CHECK(idle_vram_pick(four, -1, -1, AdmitGive::Never) == 2);  // no admission: the oldest idle slot
    // a resting admission slot never parks; the slot asking never parks
    const std::vector<ConvCand> one = {{0, false, true, 1.0, 0.0}};
    CHECK(idle_vram_pick(one, -1, 0, AdmitGive::First) == 0);
    CHECK(idle_vram_pick(one, -1, 0, AdmitGive::Last) == 0);
    CHECK(idle_vram_pick(one, 0, 0, AdmitGive::First) == -1);
    CHECK(idle_vram_pick(one, -1, 0, AdmitGive::Only) == 0);
    CHECK(idle_vram_pick({}, -1, -1, AdmitGive::Never) == -1);
    // the busy slot is never picked whatever the mode (never an active or reading slot)
    const std::vector<ConvCand> busy_only = {{0, true, true, 1.0, 0.0}};
    CHECK(idle_vram_pick(busy_only, -1, -1, AdmitGive::Never) == -1);
    CHECK(idle_vram_pick(busy_only, -1, 0, AdmitGive::First) == -1);
    // the pick's order is the recency order whatever the ranks: coldest first == rank 3 before rank 6
    const std::vector<ConvCand> mixed = {
        {0, false, true, 10.0, now - 1.0},    // Recent (t0 10)
        {1, false, true, 20.0, now - 1000.0}, // Old (t0 20)
        {2, false, true, 30.0, now - 500.0},  // Old (t0 30)
    };
    CHECK(idle_vram_pick(mixed, -1, -1, AdmitGive::Never) == 0);   // D-002: the oldest used (t0 10) first
    CHECK(idle_step(mixed[0], now) == IdleStep::Recent);
    CHECK(idle_step(mixed[1], now) == IdleStep::Old);
    CHECK(idle_step(mixed[2], now) == IdleStep::Old);

    // ---- the turn-end stamps (IdleVram records them) ----
    {
        IdleVram vram(2);
        CHECK(vram.turn_end(0) == 0.0);   // never recorded: the caller falls back to the slot's t0
        CHECK(vram.turn_end(-1) == 0.0);
        CHECK(vram.turn_end(7) == 0.0);   // out of range: nothing
        vram.note_turn_end(0, 12.5);
        vram.note_turn_end(1, 30.0);
        CHECK(vram.turn_end(0) == 12.5);
        CHECK(vram.turn_end(1) == 30.0);
        vram.note_turn_end(0, 40.0);      // the newest turn wins
        CHECK(vram.turn_end(0) == 40.0);
        vram.note_turn_end(-1, 1.0);      // ignored
        vram.note_turn_end(9, 1.0);
        CHECK(vram.turn_end(1) == 30.0);
    }

    // ---- SavedRamCopies: the write-before-drop rule (MEM-7 (1), LIFE-11, keep_unsaved) ----
    {
        const RamCopyRec clean_old{1, 1000, 10, 100.0, true, false};   // on disk, idle 100 s
        const RamCopyRec clean_new{2, 2000, 20, 10.0, true, false};
        const RamCopyRec unsaved{3, 3000, 30, 500.0, false, false};    // the oldest, but not on disk
        const RamCopyRec kept{4, 4000, 40, 900.0, true, true};         // pinned / guarded: never leaves
        const std::vector<RamCopyRec> es{clean_old, clean_new, unsaved, kept};
        // an unsaved copy is written first, then counts: it is not rank (1) until its file is complete
        CHECK(SavedRamCopies::write_first(unsaved));
        CHECK(!SavedRamCopies::clean(unsaved));
        CHECK(!SavedRamCopies::write_first(clean_old));
        CHECK(!SavedRamCopies::write_first(kept));
        CHECK(SavedRamCopies::clean(clean_old));
        CHECK(SavedRamCopies::clean(clean_new));
        CHECK(!SavedRamCopies::clean(kept));
        // rank (1) gives the clean copies' bytes only - the unsaved one and the kept one do not count
        CHECK(SavedRamCopies::releasable(es) == 3000);
        CHECK(SavedRamCopies::releasable({}) == 0);
        // the coldest clean copy leaves first: clean_old (idle 100), not the older-but-unsaved one
        CHECK(SavedRamCopies::pick(es) == 1);
        CHECK(SavedRamCopies::pick({clean_new, clean_old}) == 1);   // the stamp decides, not the order
        CHECK(SavedRamCopies::pick({unsaved}) == -1);               // nothing clean: write first
        CHECK(SavedRamCopies::pick({kept}) == -1);
        CHECK(SavedRamCopies::pick({}) == -1);
        // once the unsaved copy's file is complete it counts as (1) - and being the coldest, leaves first
        std::vector<RamCopyRec> written = es;
        written[2].on_disk = true;
        CHECK(SavedRamCopies::releasable(written) == 6000);
        CHECK(SavedRamCopies::pick(written) == 3);
        // a tie on the stamp: the earlier entry (the cache's order breaks it)
        CHECK(SavedRamCopies::pick({{7, 1, 1, 50.0, true, false}, {8, 2, 1, 50.0, true, false}}) == 7);
    }

    // ---- the conversation key (the give and its return tie by it) ----
    {
        const std::vector<int32_t> a{1, 2, 3}, b{1, 2, 4}, empty;
        CHECK(conv_key(a) == conv_key(a));
        CHECK(conv_key(a) != conv_key(b));
        CHECK(conv_key(empty) == 0);   // no tokens: nothing to key
        CHECK(conv_key(std::vector<int32_t>{-1}) != conv_key(std::vector<int32_t>{1}));
    }

    // ---- saguaro_return_after_give_total{family} (MEM-7, D-027) ----
    {
        ReturnAfterGive rag(saguaro::config::kRecentS, "qfn");
        CHECK(rag.count() == 0);
        CHECK(rag.window_s() == 2.0 * saguaro::config::kRecentS);   // the window: 2 x recent_s
        CHECK(rag.info_key() == "return_after_give_qfn");
        const uint64_t k = conv_key(std::vector<int32_t>{9, 9, 9});
        // a return with no pending give counts nothing
        CHECK(!rag.note_return(k, 100, 10.0));
        rag.note_give(k, 100.0);   // the VRAM gives way at t=100
        // back within the window with the bytes re-read: counted
        CHECK(rag.note_return(k, 4096, 100.0 + saguaro::config::kRecentS));           // at 1x recent_s
        CHECK(rag.count() == 1);
        CHECK(!rag.note_return(k, 4096, 200.0));   // the stamp is spent: a second return counts nothing
        // the window's edge: 2 x recent_s is still in, past it is not
        rag.note_give(k, 0.0);
        CHECK(rag.note_return(k, 1, 2.0 * saguaro::config::kRecentS));                // exactly at the window
        CHECK(rag.count() == 2);
        rag.note_give(k, 0.0);
        CHECK(!rag.note_return(k, 1, 2.0 * saguaro::config::kRecentS + 0.5));         // past it
        CHECK(rag.count() == 2);
        // a return WITHOUT the bytes re-read is not the return counted (the stamp stays)
        rag.note_give(k, 0.0);
        CHECK(!rag.note_return(k, 0, 10.0));
        CHECK(rag.count() == 2);
        CHECK(rag.note_return(k, 7, 20.0));   // ... and the real return still counts
        CHECK(rag.count() == 3);
        // a conversation that never gave way counts nothing when it comes back
        CHECK(!rag.note_return(conv_key(std::vector<int32_t>{1, 2}), 999, 30.0));
        CHECK(rag.count() == 3);
        // a new give replaces the pending stamp (the newest give is the one measured)
        rag.note_give(k, 1000.0);
        rag.note_give(k, 2000.0);
        CHECK(!rag.note_return(k, 1, 2000.0 + 2.0 * saguaro::config::kRecentS + 1.0));   // measured from 2000
        CHECK(rag.count() == 3);
        rag.note_give(k, 3000.0);
        CHECK(rag.note_return(k, 1, 3000.0 + 1.0));
        CHECK(rag.count() == 4);
        // key 0 (no tokens) is never given or counted
        rag.note_give(0, 1.0);
        CHECK(!rag.note_return(0, 5, 2.0));
        // several conversations, independently
        ReturnAfterGive rag2(saguaro::config::kRecentS, "qfn");
        const uint64_t k1 = conv_key(std::vector<int32_t>{1}), k2 = conv_key(std::vector<int32_t>{2});
        rag2.note_give(k1, 0.0);
        rag2.note_give(k2, 0.0);
        CHECK(rag2.note_return(k2, 10, 10.0));
        CHECK(rag2.count() == 1);
        CHECK(!rag2.note_return(k1, 0, 20.0));   // k1's stamp stays (no re-read)
        CHECK(rag2.note_return(k1, 10, 30.0));
        CHECK(rag2.count() == 2);
        // the window prunes the stale stamps (a give long past is not measured later)
        ReturnAfterGive rag3(10.0, "qfn");
        rag3.note_give(k1, 0.0);
        CHECK(!rag3.note_return(k1, 10, 25.0));   // past 2 x recent_s (25 - 0 > 20): counts nothing
        CHECK(rag3.count() == 0);
        rag3.note_give(k2, 10.0);
        CHECK(rag3.note_return(k2, 10, 25.0));    // within its window (25 - 10 <= 20)
        CHECK(rag3.count() == 1);
    }

    // a slot whose save failed is passed over; it goes without a save only when nothing else is left and one may be lost
    {
        using strata::program::FailedSaves;
        using strata::program::idle_vram_give;
        // 0 idle (t=5), 1 idle (t=9), 2 idle and coldest (t=2), 3 busy and colder still
        const std::vector<ConvCand> c = {{0, false, true, 5.0, 5.0}, {1, false, true, 9.0, 9.0}, {2, false, true, 2.0, 2.0},
                                         {3, true, true, 0.5, 0.5}};
        auto is = [](strata::program::GivePick p, int slot, bool unsaved) { return p.slot == slot && p.unsaved == unsaved; };
        CHECK(is(idle_vram_give(c, {0, 0, 0, 0}, -1, true), 2, false));   // no failure: the coldest, saved
        CHECK(is(idle_vram_give(c, {0, 0, 1, 0}, -1, true), 0, false));   // it cannot be saved: the next coldest
        CHECK(is(idle_vram_give(c, {1, 0, 1, 0}, -1, true), 1, false));
        CHECK(is(idle_vram_give(c, {1, 1, 1, 0}, -1, true), 2, true));    // only such ones left: the coldest, unsaved
        CHECK(is(idle_vram_give(c, {1, 1, 1, 0}, -1, false), -1, false)); // ... and none where memory is not short
        CHECK(is(idle_vram_give(c, {1, 0, 1, 0}, 1, true), 2, true));     // the slot asking never gives
        CHECK(is(idle_vram_give(c, {1, 1, 1, 1}, 2, true), 0, true));     // a busy one never goes, saved or not
        CHECK(is(idle_vram_give({c[3]}, {1}, -1, true), -1, false));
        CHECK(is(idle_vram_give({{0, false, false, 1.0, 1.0}}, {1}, -1, true), -1, false));   // it holds nothing

        FailedSaves f(2);
        CHECK(!f.any() && !f.waits(0, 5.0, 100, 1000.0));
        f.note(0, 5.0, 100, 1000.0);
        CHECK(f.any());
        CHECK(f.waits(0, 5.0, 100, 1002.0));    // the next look, 2 s on: not again
        CHECK(f.waits(0, 5.0, 400, 1029.0));    // (the folder grew: no reason to try)
        CHECK(!f.waits(0, 5.0, 100, 1030.0));   // after 30 s
        CHECK(!f.waits(0, 6.0, 100, 1002.0));   // the conversation went on
        CHECK(!f.waits(0, 5.0, 99, 1002.0));    // the folder got smaller
        CHECK(!f.waits(1, 5.0, 100, 1002.0));   // another slot
        f.clear(0);
        CHECK(!f.any() && !f.waits(0, 5.0, 100, 1002.0));
    }

    if (fails) return 1;
    std::printf("evict_conversations_test: %d checks OK\n", checks);
    return 0;
}