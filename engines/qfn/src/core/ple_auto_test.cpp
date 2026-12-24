// src/core/ple_auto_test.cpp - PLAN-ple-disk-stalls item 1: --ple-io auto's decision (include/saguaro_qfn/core/
// ple_auto.hpp), the pure half.  The engine's own half (generate.cpp: the facts read at start, the close and
// reopen, the one log line) needs the model and the card; this module drives the rule with synthetic facts only.
//
// CPU only, no model, no GPU, no temp file: the decision is a function of five numbers.  PLAN-ple-auto-oom
// adds the stock config's knobs: the expert RAM tier left on auto, whose size the decision counts - the same
// clamp FileExpertSource's what-fits path sizes the tier with (expert_source.hpp's clamp_resident_budget,
// inline so this module links the one definition the engine's decision calls).  PLAN-ple-auto-oom2 adds the
// stock config's real shape - no resident flag at all, the expert RAM being the ARENA's whole load - which
// expert_source.hpp's expert_tier_want sizes for every shape, the decision counting it.  PLAN-ple-locked-double-count
// adds the plan's side, the LOCKED table: the review's LOW-1 - a mlocked table's pages are already out of the
// pin-time reading, so the plan must not count them again (the double count printed an over-committed line on a
// machine with room); the locked shape's want is the row cache's, and the plan fits.  Run: ./ple_auto_test
#include "saguaro_qfn/core/ple_auto.hpp"
#include "saguaro_qfn/core/expert_source.hpp"   // PLAN-ple-auto-oom: the tier's own clamp, the decision counts it with

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}
constexpr uint64_t G = 1ull << 30;
constexpr uint64_t M = 1ull << 20;
namespace pa = strata::core::pleauto;
namespace hr = strata::core::hostram;   // PLAN-ple-auto-oom2: the host-RAM plan's side of the sum check

// The facts of a known machine: `available` GiB of free RAM, no tier, no committed K/V, unless said otherwise.
pa::Facts facts(uint64_t table_gib, uint64_t available_gib, uint64_t tier_gib = 0, uint64_t kv_gib = 0,
                uint32_t row_bytes = 90) {
    pa::Facts f;
    f.table_bytes = table_gib * G;
    f.row_bytes = row_bytes;
    f.available = available_gib * G;
    f.tier = tier_gib * G;
    f.kv = kv_gib * G;
    return f;
}
}  // namespace

int main() {
    // ---- unknown is never ram: an unreadable fact keeps direct with the cache the options carry -----------
    {
        pa::Facts f = facts(27, 94);
        f.table_bytes = 0;   // the table's size unreadable
        auto c = pa::decide(f);
        check(!c.ram && c.row_cache == pa::kDefaultRowCacheRows,
              "an unreadable table size keeps direct + the default cache");
        check(c.why.find("could not be read") != std::string::npos,
              "the unknown line says the facts could not be read");
        f = facts(27, 94);
        f.row_bytes = 0;
        c = pa::decide(f);
        check(!c.ram && c.row_cache == pa::kDefaultRowCacheRows,
              "an unreadable row size keeps direct + the default cache");
        f = facts(27, 94);
        f.available = 0;
        c = pa::decide(f);
        check(!c.ram && c.row_cache == pa::kDefaultRowCacheRows,
              "unreadable MemAvailable keeps direct + the default cache");
        pa::Facts empty;   // every figure 0: unknown, direct
        c = pa::decide(empty);
        check(!c.ram && c.row_cache == pa::kDefaultRowCacheRows,
              "an all-unknown sample keeps direct + the default cache");
    }

    // ---- the room: MemAvailable less the expert tier, the committed K/V and the plan's 4 GiB --------------
    {
        // 94 GiB available, a 71 GiB tier and 10 GiB of committed K/V: the room is 9, not 90
        auto f = facts(9, 94, 71, 10);
        check(pa::decide(f).ram, "a 9 GiB table fits the 9 GiB room (tier and K/V taken out): ram");
        f = facts(10, 94, 71, 10);
        auto c = pa::decide(f);
        check(!c.ram, "a 10 GiB table does not fit the 9 GiB room: direct");
        check(c.why.find("expert tier") != std::string::npos && c.why.find("committed K/V") != std::string::npos,
              "the direct line names the tier and the K/V it subtracted");
        // the boundary is the room itself: at it, ram; one byte over, direct
        f = facts(46, 50);   // room = 50 - 4 = 46
        check(pa::decide(f).ram, "the table AT the room fits: ram (the rule is <=)");
        f.table_bytes += 1;
        check(!pa::decide(f).ram, "one byte over the room: direct");
        // no room at all: available at or under the margin
        f = facts(1, 4);
        c = pa::decide(f);
        check(!c.ram && c.row_cache == pa::kRowCacheFloorRows,
              "MemAvailable at the margin leaves no room: direct at the floor");
        f = facts(1, 2);
        c = pa::decide(f);
        check(!c.ram && c.row_cache == pa::kRowCacheFloorRows,
              "MemAvailable under the margin: direct at the floor");
        // saturating: absurd figures read as "no room", never wrap into "all of it"
        f.table_bytes = 27 * G;
        f.row_bytes = 90;
        f.available = 94 * G;
        f.tier = UINT64_MAX / 2;
        f.kv = UINT64_MAX / 2;
        c = pa::decide(f);
        check(!c.ram && c.row_cache == pa::kRowCacheFloorRows,
              "an overflowing tier + K/V reads as no room: direct at the floor");
    }

    // ---- the direct arm's cache: the room's eighth, in [65536, 1<<26] rows --------------------------------
    {
        // 12 GiB available, nothing taken: the room is 8 GiB; (8 GiB / 8) / 90 B = 11,930,464 rows
        auto f = facts(27, 12);
        auto c = pa::decide(f);
        check(!c.ram && c.row_cache == 11930464,
              "the cache is the room's eighth in rows (8 GiB room, 90 B rows: 11,930,464)");
        check(c.why.find("11930464") != std::string::npos, "the direct line says the cache it sized");
        // the ceiling: a huge room's eighth is past 1<<26 rows ((50 GiB / 8) / 90 B = 74,565,404); the table
        // is past the room too (100 GiB), so the arm is direct and the ceiling is what binds
        f = facts(100, 54);
        c = pa::decide(f);
        check(!c.ram && c.row_cache == pa::kRowCacheCeilRows,
              "the cache stops at 1<<26 rows (the hit rate has saturated)");
        // the floor from below: a 32 MiB room's eighth is 46,603 rows - under the floor, the floor stands
        pa::Facts g;
        g.table_bytes = 27 * G;
        g.row_bytes = 90;
        g.available = 4 * G + 32 * M;
        c = pa::decide(g);
        check(!c.ram && c.row_cache == pa::kRowCacheFloorRows,
              "a tiny room's eighth is under the floor: the floor (65536) stands");
        // the cache grows with the room, exactly, while it is between the bounds (256 B rows: 64 vs 128 GiB of
        // room give 33,554,432 and 67,108,864 - the ceiling itself, so no clamping muddies the doubling)
        f = facts(1000, 68, 0, 0, 256);   // room 64
        c = pa::decide(f);
        const uint64_t r64 = c.row_cache;
        f = facts(1000, 132, 0, 0, 256);  // room 128
        c = pa::decide(f);
        check(r64 == 33554432 && c.row_cache == 67108864 && c.row_cache == 2 * r64,
              "the cache is the room's eighth, exactly, between the bounds");
        // the row size follows the table's format: the same room, 160 B rows (FP8), a smaller cache
        f = facts(48, 12, 0, 0, 160);
        c = pa::decide(f);
        check(!c.ram && c.row_cache == 6710886,
              "the cache is sized in the table's own row bytes (8 GiB room, 160 B rows: 6,710,886)");
    }

    // ---- the ram arm: the figures the two live models carry ------------------------------------------------
    {
        // Qwen4-35B-A3B, IQ4_NL: 160,003,584 rows x 72 B = 10.73 GiB - a 96 GB box with a 71 GiB tier and no
        // committed K/V yet has 94 - 71 - 4 = 19 GiB of room: it fits
        pa::Facts f;
        f.table_bytes = 160003584ull * 72;
        f.row_bytes = 72;
        f.available = 94 * G;
        f.tier = 71 * G;
        auto c = pa::decide(f);
        check(c.ram, "Qwen4's 10.73 GiB IQ4_NL table fits a 96 GB box's 19 GiB room: ram");
        check(c.why.find("ram") != std::string::npos, "the ram line says ram");
        // Qwen3.8-Flash-Next, IQ4_NL: 320,001,536 rows x 90 B = 26.82 GiB - the same box: it does not
        f.table_bytes = 320001536ull * 90;
        f.row_bytes = 90;
        c = pa::decide(f);
        check(!c.ram, "Flash-Next's 26.82 GiB IQ4_NL table does not fit the same 19 GiB room: direct");
        // ... and on a box with the RAM for it (252 GB, no tier): it does
        f.available = 250 * G;
        f.tier = 0;
        c = pa::decide(f);
        check(c.ram, "Flash-Next's table on a 252 GB box with no tier: ram");
        // mangonel's production shape: Qwen4's table, --ple-io ram locked in 4.4 s - the room says ram
        f.table_bytes = 160003584ull * 72;
        f.row_bytes = 72;
        f.available = 146 * G;   // the box with 146 GB available of 12-07
        f.tier = 0;
        f.kv = 0;
        c = pa::decide(f);
        check(c.ram, "mangonel's shape (146 GB available, Qwen4's 10.73 GiB table): ram - the mode production runs by hand");
    }

    // ---- PLAN-ple-auto-oom: the stock config's knobs - the expert RAM tier left on auto --------------------
    // When the config names no --resident-budget-gib, the tier is sized AFTER the decision (FileExpertSource's
    // what-fits path: the RAM available there less the resident headroom, the committed K/V - PLAN-
    // qfn-ram-tier-overcommit, the PLE room rule turned around - and the clamp's 256 MiB) and it takes
    // the RAM the PLE table already holds - the table's pages, unlocked when its lock failed, are reclaimable,
    // so MemAvailable still counts them.  The decision counts the tier's auto size instead of 0: the SAME clamp
    // the tier's path calls, which is what generate.cpp now hands over (the 1.3.5-rc1 gate's Paul box: the tier
    // counted 0, the 10.73 GiB table chose ram on 19.96 GiB available, the tier pinned over it and the kernel
    // OOM-killed the engine).  The fake hosts drive the rule with that figure, the way the engine does.
    {
        constexpr uint64_t HEADROOM = 4 * G;   // --resident-experts / --resident-budget-gib's resident headroom
        // The auto tier's size on `available`: the clamp FileExpertSource's what-fits path sizes it with -
        // the committed K/V (`kv`) comes out of the room too (PLAN-qfn-ram-tier-overcommit).
        const auto auto_tier = [](uint64_t available, uint64_t kv) {
            return strata::core::detail::clamp_resident_budget(
                strata::core::FileExpertSource::kResidentWhatFits, available, ~uint64_t{0}, kv, HEADROOM);
        };
        // Paul's P40 box, the evidence's shape rounded to whole GiB: 31 GiB of RAM, 20 GiB available at start
        // (19.96 read), 1 GiB of committed K/V (0.74 read), Qwen4's 10.73 GiB IQ4_NL table, the tier on auto.
        // The auto tier takes 20 - 1 - 4 - 0.25 = 14.75 (the K/V out too, PLAN-qfn-ram-tier-overcommit); the
        // room is 20 - 14.75 - 1 - 4 = 0.25, under the table: direct, the line carrying the tier's size.
        // (Counted as 0 - the bug - the room was 15 and the box chose ram.)
        pa::Facts f;
        f.table_bytes = 160003584ull * 72;
        f.row_bytes = 72;
        f.available = 20 * G;
        f.kv = 1 * G;
        f.tier = auto_tier(f.available, f.kv);
        check(f.tier == 14 * G + (3 * G / 4), "the auto tier's size is the clamp's: 20 - 1 - 4 - 0.25 = 14.75 GiB");
        auto c = pa::decide(f);
        check(!c.ram, "a 31 GiB host with the stock knobs (the tier on auto): the room is under the table - direct");
        check(c.why.find("14.75 GiB expert tier") != std::string::npos,
              "the decision is printed with the tier's size in it (14.75 GiB, the auto size)");
        check(c.row_cache == (G / 4) / pa::kCacheRoomDivisor / 72,
              "the direct arm's cache is the room's eighth (0.25 GiB of room: the K/V came out of the auto tier)");
        std::printf("ple_auto_test: 31 GiB host, stock knobs (tier auto): %s\n", c.why.c_str());
        // ... or ram with a tier small enough that the sum stays under available - margin: the same box with a
        // 2 GiB tier named (the production shape - Paul's at 8 GiB): 10.73 + 2 + 1 = 13.73 stays under 16,
        // the room is 13 and the table fits: ram.
        f.tier = 2 * G;
        c = pa::decide(f);
        check(c.ram, "a tier small enough (2 GiB named) keeps the sum under available - margin: ram");
        std::printf("ple_auto_test: 31 GiB host, 2 GiB tier named: %s\n", c.why.c_str());
        // A 251 GiB host still chooses ram - the fix must not turn auto into never-ram.  The big boxes run no
        // tier (every expert in VRAM; the setup writes none where the page cache holds them): Qwen4's table
        // beside 1 GiB of K/V and the margin, 245 of room.
        pa::Facts g;
        g.table_bytes = 160003584ull * 72;
        g.row_bytes = 72;
        g.available = 250 * G;
        g.tier = 0;
        g.kv = 1 * G;
        auto d = pa::decide(g);
        check(d.ram, "a 251 GiB host with no tier still chooses ram");
        std::printf("ple_auto_test: 251 GiB host, no tier: %s\n", d.why.c_str());
        // ... and with a tier named that fits beside it (the production shape on a big box): ram too.
        g.tier = 71 * G;
        d = pa::decide(g);
        check(d.ram, "a 251 GiB host with a 71 GiB tier named: the table still fits the room - ram");
        // The consequence, pinned: a config that leaves the tier on auto counts the tier's what-fits size -
        // the most it can take, the complement's own bytes being unknown at the decision - so the table goes
        // direct even on a big host.  Conservative by design (the table is a cache: it never pushes the
        // process over the machine's RAM); --ple-io ram or a named tier are the ways to ask for it in RAM.
        g.tier = auto_tier(g.available, g.kv);
        g.kv = 1 * G;
        d = pa::decide(g);
        check(!d.ram, "the tier on auto counts its what-fits size even on a 251 GiB host: direct (conservative)");
        std::printf("ple_auto_test: 251 GiB host, tier auto: %s\n", d.why.c_str());
    }

    // ---- PLAN-ple-auto-oom2: the STOCK config's shape - no resident flag, no --mmap-experts ------------------
    // The rc2 gate's Paul box (31 GiB, the stock beta config, --expert-cache auto and no --resident-* flag): the
    // engine's expert RAM is then the ARENA - every expert in one anonymous, driver-registered load (the layout's
    // total bytes plus one blob of slack, the figure ArenaExpertSource::open's #633 check uses) - and it is
    // claimed AFTER the decision, with no resident mode on to size it.  The decision counted 0 (ple-auto-oom's
    // step 1 counted the tier only with the resident mode on), the 10.73 GiB table chose ram on 15.29 GiB of
    // room, the arena then loaded over it and the kernel OOM-killed the engine (anon-rss 21.99 GB).  The one
    // function (expert_source.hpp's expert_tier_want) gives the figure for every shape - the decision, the
    // tier's own sizing and this module share it - and the decision counts it: the log line's "less the X GiB
    // expert tier" is the real number.
    {
        // The Qwen4-35B-A3B UD-Q4_K_XL shape, rounded: the arena's experts ~18 GiB plus a 0.25 GiB slack blob,
        // the 10.73 GiB IQ4_NL table (160,003,584 rows x 72 B), a 31.25 GiB host with 20 GiB available at start.
        constexpr uint64_t ARENA = 18 * G + (G / 4);
        // The stock shape's tier: no resident mode, no mmap -> the arena's whole load (the K/V figure is the
        // auto arm's, which this shape does not take - passed as the engine passes it).
        const auto stock_tier = [](uint64_t available, uint64_t expert_bytes, uint64_t max_blob) {
            return strata::core::detail::expert_tier_want(
                false, 0, false, expert_bytes, max_blob, available, ~uint64_t{0}, 0, 4 * G);
        };
        check(stock_tier(20 * G, 18 * G, G / 4) == ARENA,
              "the stock shape counts the arena: the experts plus one blob of slack");
        check(strata::core::detail::expert_tier_want(false, 0, true, 18 * G, G / 4, 20 * G, ~uint64_t{0}, 0, 4 * G) == 0,
              "--mmap-experts with no budget claims nothing up front (the file cache is the tier)");
        check(strata::core::detail::expert_tier_want(true, 0, true, 18 * G, G / 4, 20 * G, ~uint64_t{0}, 0, 4 * G) ==
                  15 * G + (3 * G / 4),
              "the resident mode on auto counts the what-fits clamp, as ple-auto-oom's step 1 did");
        // PLAN-qfn-ram-tier-overcommit: the auto tier's clamp counts the committed K/V - the tier yields its
        // room to the K/V (the PLE room rule, turned around), so the figure counted is the size it really takes
        check(strata::core::detail::expert_tier_want(true, 0, true, 18 * G, G / 4, 20 * G, ~uint64_t{0}, 1 * G, 4 * G) ==
                  14 * G + (3 * G / 4),
              "the resident mode on auto counts the what-fits clamp less the committed K/V (the plan's rule)");
        check(strata::core::detail::expert_tier_want(true, 8 * G, true, 18 * G, G / 4, 20 * G, ~uint64_t{0}, 1 * G, 4 * G) ==
                  8 * G,
              "the named budget is the tier, whatever the layout says");
        check(strata::core::detail::expert_tier_want(false, 0, false, 0, G / 4, 20 * G, ~uint64_t{0}, 0, 4 * G) == 0,
              "an unloaded layout (or a model with no experts) counts no arena claim, as before");
        // Paul's rc2 box, the decision's figures: 20 GiB available, the arena's 18.25 GiB counted, no K/V yet.
        // Room = 20 - 18.25 - 0 - 4 < 0, so 0: the 10.73 GiB table goes direct.  (Counted as 0 - the bug - the
        // room was 16 and the box chose ram, the arena then loaded over it and the kernel killed the engine.)
        pa::Facts f;
        f.table_bytes = 160003584ull * 72;
        f.row_bytes = 72;
        f.available = 20 * G;
        f.tier = stock_tier(f.available, 18 * G, G / 4);
        f.kv = 0;
        auto c = pa::decide(f);
        check(!c.ram, "a 31.25 GiB host with the stock knobs (the arena counted): no room under the margin - direct");
        check(c.why.find("18.25 GiB expert tier") != std::string::npos,
              "the decision is printed with the arena's size in it (18.25 GiB, the real number)");
        check(c.row_cache == pa::kRowCacheFloorRows, "the direct arm's cache is the rule's floor (no room)");
        std::printf("ple_auto_test: 31.25 GiB host, stock knobs (arena counted): %s\n", c.why.c_str());
        // The sum check the plan asks: the decision's room IS available less the tier, the K/V and the margin,
        // and ram needs the table under it - so ram means PLE-in-RAM + tier + K/V + margin under available, and
        // direct is what a host whose sum is over gets.  Pinned on the rc2 box's figures: the sum 32.98 GiB is
        // over the 20 available, and the choice is direct.
        check(f.table_bytes + f.tier + f.kv + (4 * G) > f.available,
              "the stock box's sum (table + arena + margin) is over the available RAM: ram would OOM");
        // ... or ram with a tier small enough that the sum stays under available - margin: the same box with the
        // cards holding most experts and a 4 GiB arena: room = 20 - 4 - 0 - 4 = 12, the 10.73 GiB table fits: ram.
        f.tier = 4 * G;
        check(f.table_bytes + f.tier + f.kv + (4 * G) <= f.available,
              "the small-tier box's sum (table + arena + margin) stays under the available RAM");
        c = pa::decide(f);
        check(c.ram, "a tier small enough (4 GiB arena) keeps the sum under available - margin: ram");
        std::printf("ple_auto_test: 31.25 GiB host, 4 GiB arena: %s\n", c.why.c_str());
        // A 251 GiB host still chooses ram - the fix must not turn auto into never-ram: the arena's 18.25 GiB
        // beside 1 GiB of K/V and the margin leaves 226 of room for the 10.73 GiB table.
        pa::Facts g;
        g.table_bytes = 160003584ull * 72;
        g.row_bytes = 72;
        g.available = 250 * G;
        g.tier = stock_tier(g.available, 18 * G, G / 4);
        g.kv = 1 * G;
        auto d = pa::decide(g);
        check(d.ram, "a 251 GiB host with the stock knobs (the arena counted) still chooses ram");
        std::printf("ple_auto_test: 251 GiB host, stock knobs (arena counted): %s\n", d.why.c_str());
        // The downgrade's gate (generate.cpp, PLAN-ple-auto-oom step 2's fix): a table that could not be locked
        // must leave the tier the decision counted and the margin beside it - the old gate (the margin ALONE)
        // missed the rc2 log's shape.  The table's pages are the shard's file-backed ones, so MemAvailable still
        // counts them and `left` reads near the start's figure: under the tier + margin the table gives way.
        // Pinned on the rc2 box's figures: 19.3 GiB left, the 18.25 arena + 4 margin = 22.25 needed - the
        // downgrade fires; the old gate (19.3 < 4) passed it and the engine was killed.
        {
            const uint64_t left = 193 * G / 10;   // 19.3 GiB, the rc2 box's reading after the table load
            const uint64_t need = ARENA + 4 * G;
            check(left < need, "the rc2 box: 19.3 GiB left under the arena + margin (22.25): the downgrade fires");
            check(left >= 4 * G, "the rc2 box: 19.3 GiB left is over the old gate's 4 GiB margin: the old gate missed it");
        }
        // The plan's side (PLAN-ple-auto-oom2 step 2): FileExpertSource's host-RAM plan counts the PLE table's
        // bytes when the table is IN RAM (ram mode carries no row cache - the table IS the PLE consumer's RAM),
        // so the sum of PLE-in-RAM + tier + the room stays under the machine's available RAM, cutting from the
        // bottom of the order: context first, the caches give way (the memory rule).
        {
            const uint64_t table = 160003584ull * 72;   // 10.73 GiB, in RAM (the ram mode's table)
            hr::Wants w;
            w.tier = 8 * G;          // the production shape's named tier
            w.ple = table;           // the table's bytes, not the 0.09 GiB row cache
            const hr::Plan p = hr::plan_host_ram(32 * G, 20 * G, w);
            check(p.over, "the plan sees the table beside the tier: over-committed on a 20 GiB-available host");
            check(p.tier.bytes + p.ple.bytes <= p.room,
                  "after the plan's cuts the sum of the consumers is under the room (the tier's share kept)");
            check(p.ple.bytes < table && p.ple.cut && !p.tier.cut,
                  "the PLE cache gives way first, the tier (context) keeps its ask");
            check(p.said.find("host RAM plan") != std::string::npos,
                  "the plan says its line (the engine prints it beside the tier's)");
        }
        // The plan's side, the LOCKED shape (PLAN-ple-locked-double-count, the review's LOW-1): auto chose ram and
        // mlock succeeded, so the table's pages are mlocked (unevictable) and the pin-time reading - what
        // pin_cache_complement re-reads (expert_source.cpp's available_memory_bytes -> MemAvailable) - ALREADY
        // excludes them.  The plan must NOT ask for the table's bytes again: generate.cpp counts them only when the
        // table is UNLOCKED Mmap (the pin above, the rc2 shape, whose file-backed pages the reading still counts),
        // so a locked table's want is the row cache's - the formula Direct keeps.  Pinned on the review's window:
        // the decision saw ~26.7 GiB (the 16 below plus the 10.73 table, in [tier+table+margin, tier+2*table+margin)
        // = [22.73, 33.46), the "~23-30 GiB-available box"), ram chosen, mlock OK; the pin-time reading is 16 GiB
        // (the table already paid for) beside the 8 GiB named tier.  The plan fits - the machine with room stays
        // "all as asked" - and the double count, pinned as the contrast, is the misleading line the fix removes.
        {
            const uint64_t table = 160003584ull * 72;        // 10.73 GiB, mlocked in RAM (the ram mode's table)
            const uint64_t rowcache = (1ull << 20) * 90;     // the default row cache's want: 1,048,576 rows x 90 B
            const uint64_t avail = 16 * G;                   // the pin-time reading, the locked table already out
            hr::Wants w;
            w.tier = 8 * G;          // the production shape's named tier
            w.ple = rowcache;        // the locked table keeps the row cache's want, NOT the table's bytes
            const hr::Plan fixed = hr::plan_host_ram(32 * G, avail, w);
            check(!fixed.over, "the locked table's box: the plan fits once the table is not counted again (LOW-1)");
            check(!fixed.ple.cut && !fixed.tier.cut,
                  "no consumer is cut: the machine with room stays whole (the locked shape)");
            check(fixed.ple.bytes == rowcache,
                  "the PLE want is the row cache's, not the table's (the locked table is already paid for)");
            check(fixed.said.find("all as asked") != std::string::npos,
                  "the line says all as asked (the healthy locked shape)");
            std::printf("ple_auto_test: locked table (plan side): %s\n", fixed.said.c_str());
            // The double count, the bug's line: the SAME reading with the locked table's bytes counted again is
            // over-committed, and the ple want absorbs the overage - the tier (context) cut cannot fire on an
            // unchanged machine (the decision's own guarantee keeps the tier beside the table under available).
            w.ple = table;
            const hr::Plan dbl = hr::plan_host_ram(32 * G, avail, w);
            check(dbl.over, "the double count: counting the locked table's bytes again over-commits the same reading");
            check(dbl.ple.cut && !dbl.tier.cut && dbl.ple.bytes < table,
                  "the ple want absorbs it (the misleading 'cut the PLE row cache'); the tier cut cannot fire");
        }
    }

    // ---- PLAN-ple-auto-hip-lowram: a 32 GB AMD (HIP) box, the stock config ------------------------------
    // The audited shape, pinned.  The HIP build is this same tree under the cuda->hip shim
    // (Saguaro's shared include/saguaro/hip_compat: cudaHostAlloc -> hipHostMalloc, cudaHostRegister ->
    // hipHostRegister), so the decision's accounting is the platform-agnostic one - identical to CUDA's:
    // the stock config's expert RAM is the ARENA (every expert in one load, mmap + a driver registration,
    // hipHostRegister on HIP), and expert_tier_want - the ONE function the decision counts
    // (expert_source.hpp) - sizes it the same on every platform.  The decision counts the arena and picks
    // direct, so the PLE table is never locked over it: the 1.3.5-rc2 shape, on a 32 GB AMD box.  The
    // audit's HIP-specific finding is NOT an accounting one: the resident complement's hipHostMalloc pages
    // count against TTM's page limit (half the RAM by default), past which the kernel swaps them out
    // (docs/SETTINGS.md's SAGUARO_MM3_POOL_REGISTER row; src/mm3/mm3_model.cu's note, measured on mortar) -
    // a residency/speed matter (the GLM engine's single-node AMD registered-tier fix, eec44daf5, is the
    // same shape), not a RAM-accounting gap: swapped pages free RAM, a refused hipHostMalloc falls back to
    // a pageable allocation the same expert_tier_want already counted, and no OOM follows that the decision
    // should have prevented.
    {
        // The rc2 box's figures on a 32 GB AMD machine: ~20 GiB available at start, the arena's experts
        // ~18 GiB plus a 0.25 GiB slack blob, Qwen4's 10.73 GiB IQ4_NL table, no K/V committed yet.
        constexpr uint64_t ARENA = 18 * G + (G / 4);
        const auto stock_tier = [](uint64_t available) {
            return strata::core::detail::expert_tier_want(
                false, 0, false, 18 * G, G / 4, available, ~uint64_t{0}, 0, 4 * G);
        };
        check(stock_tier(20 * G) == ARENA,
              "the 32 GB AMD box's stock shape counts the arena: the experts plus one blob of slack");
        pa::Facts f;
        f.table_bytes = 160003584ull * 72;
        f.row_bytes = 72;
        f.available = 20 * G;
        f.tier = stock_tier(f.available);
        f.kv = 0;
        auto c = pa::decide(f);
        check(!c.ram, "the 32 GB AMD box (stock config, the arena counted): no room under the margin - direct");
        check(c.why.find("18.25 GiB expert tier") != std::string::npos,
              "the decision is printed with the arena's size in it (18.25 GiB, the real number)");
        check(f.table_bytes + f.tier + f.kv + (4 * G) > f.available,
              "the sum (table + arena + margin) is over the available RAM: ram would OOM, direct is right");
        std::printf("ple_auto_test: 32 GB AMD box, stock config (arena counted): %s\n", c.why.c_str());
    }

    std::printf("ple_auto_test: %d checks passed\n", checks);
    return 0;
}