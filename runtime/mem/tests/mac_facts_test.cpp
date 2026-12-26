// runtime/mem/tests/mac_facts_test.cpp - the SSD-streaming arena's size rule (runtime/mem/platform/mac_facts.hpp,
// moved out of the Metal tree's engine/arena_budget.h by 1.4 P3 item 17 / MU-5), on the sizes of the Macs it was
// measured on.  No GPU, no Metal, no macOS: plain arithmetic, in the Linux ctest suite.  Exit 0 = every check passed.
#include "platform/mac_facts.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace saguaro::mem;

static int failures = 0;
static void check(bool ok, const char* what, double got) {
    std::printf("%s %-70s %.2f GB\n", ok ? "ok  " : "FAIL", what, got / kGB);
    failures += !ok;
}

int main() {
    // the M5 Max as it froze: 137.4 GB RAM, 115.4 GB working set, 7.0 GB allocated, 97.7 GB available
    ArenaMem m5{137.4 * kGB, 115.4 * kGB, 7.0 * kGB, 97.7 * kGB};
    check(std::fabs(arena_keep(m5) - 0.15 * 137.4 * kGB) < 1e6, "M5 Max: macOS keeps 15% of the RAM (20.6 GB)", arena_keep(m5));
    const double b5 = arena_budget(m5);
    check(b5 <= 97.7 * kGB - 20.6 * kGB - 0.5 * kGB + 1e6, "M5 Max: the arena leaves >= 20 GB + the n-gram reserve", b5);
    check(b5 > 70 * kGB, "M5 Max: still a large arena (UD-Q5's 98 GB of experts mostly cached)", b5);
    // the n-gram table mapped whole (--ple-io ram, 50.7 GB): it comes out of the arena
    ArenaMem m5r = m5;
    m5r.ple_mapped = 50.7 * kGB;
    check(arena_budget(m5r) <= b5 - 48.0 * kGB, "M5 Max, table in RAM: the arena gives up the table's 50.7 GB", arena_budget(m5r));
    // the M4 Mac mini, 32 GB: the 7 GB floor (15% would be 5.16 GB)
    ArenaMem m4{34.4 * kGB, 26.8 * kGB, 3.3 * kGB, 17.8 * kGB};
    check(std::fabs(arena_keep(m4) - 7.0 * kGB) < 1e6, "M4 32 GB: macOS keeps the 7 GB floor", arena_keep(m4));
    check(std::fabs(arena_budget(m4) - (17.8 - 7.0 - 0.5) * kGB) < 1e6, "M4 32 GB: available - 7 - 0.5", arena_budget(m4));
    ArenaMem m16{17.2 * kGB, 11 * kGB, 3 * kGB, 9 * kGB};
    check(std::fabs(arena_keep(m16) - 7.0 * kGB) < 1e6, "a 16 GB Mac: the 7 GB floor", arena_keep(m16));
    // the overrides
    ArenaMem o = m4;
    o.keep_gb = 12.0;
    check(std::fabs(arena_budget(o) - (17.8 - 12.0 - 0.5) * kGB) < 1e6, "SAGUARO_METAL_KEEP_FREE_GB=12", arena_budget(o));
    o.arena_gb = 10.0;
    check(std::fabs(arena_budget(o) - 10.0 * kGB) < 1e6, "SAGUARO_METAL_ARENA_GB=10 wins", arena_budget(o));
    {   // the GPU's room: the M2 Max 32 GB that ran two answers at once 12x slower in half its starts
        ArenaMem g;
        g.phys = 34.36 * kGB, g.working_set = 26.8 * kGB, g.available = 19.6 * kGB;
        g.allocated = 5.9 * kGB, g.proc_footprint = 9.3 * kGB, g.arena_gb = 14.4;
        check(std::fabs(arena_budget(g) - 14.4 * kGB) < 1e6, "the device's count unknown: as set", arena_budget(g));
        g.gpu_allocated = 9.1 * kGB;
        check(arena_budget(g) <= 12.9 * kGB && arena_budget(g) > 12.5 * kGB, "14.4 set, 9.1 allocated: 12.8 (14.4 and 13.65 ran slow, 12.9 did not)", arena_budget(g));
        g.arena_gb = 10.0;
        check(std::fabs(arena_budget(g) - 10.0 * kGB) < 1e6, "a set size with room is kept", arena_budget(g));
        g.arena_gb = 14.4, g.gpu_allocated = 26.0 * kGB;
        check(std::fabs(arena_budget(g) - 1.0 * kGB) < 1e6, "no room at all: 1 GB, never negative", arena_budget(g));
        ArenaMem big = m5;
        const double before = arena_budget(big);
        big.gpu_allocated = 7.5 * kGB;
        check(std::fabs(arena_budget(big) - before) < 1e6, "M5 Max 128 GB: the footprint cap binds first, nothing changes", arena_budget(big));
    }
    check(std::fabs(arena_shrink(o, 10.0 * kGB, 1.0 * kGB) - 10.0 * kGB) < 1e6, "an explicit arena is not shrunk", 10.0 * kGB);
    // never below 1 GB; the GPU working set bounds it too
    ArenaMem tiny{16 * kGB, 10 * kGB, 9.5 * kGB, 8 * kGB};
    check(std::fabs(arena_budget(tiny) - 1.0 * kGB) < 1e6, "a 16 GB Mac with nothing left: 1 GB (low hit rate)", arena_budget(tiny));
    // the caps.  Anonymous memory (arena, Metal buffers, host memory): 40% of the RAM left on a big Mac; a resident pack: 30%.
    check(std::fabs(footprint_cap(m5) - 0.60 * 137.4 * kGB) < 1e6, "M5 Max: the footprint cap is 60% of the RAM (82.4 GB; 40% left)", footprint_cap(m5));
    check(std::fabs(resident_cap(m5) - 0.70 * 137.4 * kGB) < 1e6, "M5 Max: a resident pack may hold 70% (30% left)", resident_cap(m5));
    check(std::fabs(footprint_cap(m4) - 26.8 * kGB) < 1e6, "M4 32 GB: the cap is its 26.8 GB working set (7 GB left, as measured)", footprint_cap(m4));
    check(std::fabs(resident_cap(m4) - 26.8 * kGB) < 1e6, "M4 32 GB: same for a resident pack", resident_cap(m4));
    ArenaMem fc = m5;   // the kernel's file-cache floor (37.2 GB here) + 12 GB: never less than that is left
    fc.filecache_min = 37.2 * kGB;
    check(std::fabs(footprint_cap(fc) - 0.60 * 137.4 * kGB) < 1e6, "M5 Max with its 37.2 GB file-cache floor: 49.2 GB < 55 GB, the share binds", footprint_cap(fc));
    fc.filecache_min = 50.0 * kGB;   // a macOS that keeps more: 62 GB left
    check(std::fabs(footprint_cap(fc) - (137.4 - 62.0) * kGB) < 1e6, "a larger file-cache floor (50 GB): the cap follows it (75.4 GB)", footprint_cap(fc));
    ArenaMem gpu = m5;
    gpu.available = 200 * kGB;
    check(std::fabs(arena_budget(gpu) - (0.60 * 137.4 - 7.0 - 0.5) * kGB) < 1e6, "plenty free: the footprint cap bounds it (cap - 7 GB held - 0.5 reserve)", arena_budget(gpu));
    ArenaMem q6 = m5;   // UD-Q6_K_XL after a reboot: 7.5 GB allocated, 125 GB "available" (cache); 84 GB ran, 90 GB swapped
    q6.allocated = 7.5 * kGB;
    q6.available = 125 * kGB;
    check(arena_budget(q6) <= 74.5 * kGB && arena_budget(q6) > 74.0 * kGB, "M5 Max, UD-Q6 with 125 GB available: 74.4 GB, not 104", arena_budget(q6));
    // the process holds more than the Metal buffers (host memory): the larger count is the base.  UD-Q6 on the M5 held 11.6-15.1 GB
    // against 7.5 GB of Metal buffers; the arena gives up the difference, so the total stays at the cap
    ArenaMem held = q6;
    held.proc_footprint = 15.1 * kGB;
    check(std::fabs(arena_budget(held) - (arena_budget(q6) - 7.6 * kGB)) < 1e6, "the process holds 15.1 GB against 7.5 GB of Metal buffers: the arena gives up the 7.6 GB", arena_budget(held));
    FootprintPlan fp = footprint_plan(held, arena_budget(held));
    check(!fp.over() && std::fabs(fp.total - fp.cap) < 1e6, "the planned total (arena + held + n-gram reserve) ends at the cap, not over it", fp.total);
    check(137.4 * kGB - fp.total >= 0.40 * 137.4 * kGB - 1e6, "RAM less the planned total is at least 40% of the RAM", 137.4 * kGB - fp.total);
    check(std::fabs(fp.total - 82.4 * kGB) < 0.1 * kGB && std::fabs(fp.arena - 66.8 * kGB) < 0.1 * kGB, "= the measured 66.8 GB arena / 82.4 GB total of the clear run", fp.total);
    // a footprint smaller than the Metal buffers never makes the arena grow
    ArenaMem less = q6;
    less.proc_footprint = 1.0 * kGB;
    check(std::fabs(arena_budget(less) - arena_budget(q6)) < 1e6, "a smaller process count than the Metal buffers changes nothing", arena_budget(less));
    // little free memory (a 24 GB program already running): the free-memory rule binds below the cap
    ArenaMem busy = held;
    busy.available = 60 * kGB;
    check(arena_budget(busy) < arena_budget(held) && std::fabs(arena_budget(busy) - (60.0 - 20.61 - 0.5) * kGB) < 0.1 * kGB, "a program already holds memory: the free-memory rule binds (38.9 GB)", arena_budget(busy));
    // the explicit arena is kept (never forced) but the plan says it is over the cap
    ArenaMem ex = q6;
    ex.arena_gb = 90.0;
    fp = footprint_plan(ex, arena_budget(ex));
    check(std::fabs(fp.arena - 90.0 * kGB) < 1e6 && fp.over(), "SAGUARO_METAL_ARENA_GB=90 on the M5: kept, and flagged over the cap", fp.total);
    ex.arena_gb = 60.0;
    check(!footprint_plan(ex, arena_budget(ex)).over(), "SAGUARO_METAL_ARENA_GB=60: under the cap", footprint_plan(ex, arena_budget(ex)).total);
    ArenaMem sh = q6;   // SAGUARO_METAL_LEAVE_SHARE (for measuring)
    sh.leave_share = 0.30;
    check(std::fabs(footprint_cap(sh) - 0.70 * 137.4 * kGB) < 1e6, "SAGUARO_METAL_LEAVE_SHARE=0.30: the old 30% (96.2 GB)", footprint_cap(sh));
    // the working set still binds where it is tighter than the RAM share
    ArenaMem m64{68.7 * kGB, 48.0 * kGB, 5.0 * kGB, 55.0 * kGB};
    check(std::fabs(footprint_cap(m64) - 41.2 * kGB) < 0.1 * kGB, "64 GB Mac: 60% of the RAM (41.2 GB), under the 48 GB working set", footprint_cap(m64));
    check(std::fabs(resident_cap(m64) - 48.0 * kGB) < 1e6, "64 GB Mac: a resident pack: the 48 GB working set (30% left would give 48.1)", resident_cap(m64));
    ArenaMem m96{103.1 * kGB, 77.3 * kGB, 6.0 * kGB, 90.0 * kGB};
    check(std::fabs(footprint_cap(m96) - 0.60 * 103.1 * kGB) < 1e6, "96 GB Mac: 60% of the RAM (61.9 GB)", footprint_cap(m96));
    check(std::fabs(resident_cap(m96) - 0.70 * 103.1 * kGB) < 1e6, "96 GB Mac: resident 70% (72.2 GB), under its 77.3 GB working set", resident_cap(m96));
    // a resident pack: its bytes + 12 GiB must fit the resident cap (stream.cpp: wanted)
    const double G12 = 12.0 * 1073741824.0;
    check(resident_fits(137.4 * kGB, 115.4 * kGB, 54.8 * kGB, G12), "M5 Max: IQ3_S (54.8 GB) stays resident", 54.8 * kGB);
    check(resident_fits(137.4 * kGB, 115.4 * kGB, 82.5 * kGB, G12), "M5 Max: UD-Q4_K_XL (82.5 GB) stays resident (measured: wired 91.7 GB, nothing compressed)", 82.5 * kGB);
    check(!resident_fits(137.4 * kGB, 115.4 * kGB, 103.9 * kGB, G12), "M5 Max: UD-Q5_K_XL (103.9 GB) streams", 103.9 * kGB);
    check(!resident_fits(34.4 * kGB, 26.8 * kGB, 37.6 * kGB, G12), "M4 32 GB: Q2_0 (37.6 GB) streams", 37.6 * kGB);
    // memory taken between planning and committing: it shrinks, never grows
    const double s1 = arena_shrink(m5, b5, 60.0 * kGB);
    check(s1 < b5 && std::fabs(s1 - (60.0 - 20.61 - 0.5) * kGB) < 0.1 * kGB, "less free when committing: it shrinks", s1);
    check(std::fabs(arena_shrink(m5, b5, 130.0 * kGB) - b5) < 1e6, "more free when committing: it stays as planned", b5);
    // the stepped fill (arena_grow / arena_fill_plan): 1.5 GB steps of 1.75 MB experts on the M4 (7 GB kept + 0.5)
    ArenaMem s4 = m4;
    s4.available = 17.8 * kGB;
    check(arena_grow(s4, 17.8 * kGB, 1.5 * kGB), "a step with room: it fills", 17.8 * kGB);
    check(!arena_grow(s4, 8.9 * kGB, 1.5 * kGB), "a step that would leave < 7.5 GB: it stops", 8.9 * kGB);
    check(arena_grow(s4, 9.0 * kGB, 1.5 * kGB), "a step that leaves exactly 7.5 GB: it fills", 9.0 * kGB);
    ArenaMem pin = s4;
    pin.arena_gb = 12.0;
    check(arena_grow(pin, 1.0 * kGB, 1.5 * kGB), "SAGUARO_METAL_ARENA_GB: always fills", 1.0 * kGB);
    std::vector<double> cost(6000, 1.75e6);   // 10.5 GB of experts planned
    // macOS gives exactly what is filled: the plan fills all of it while free stays >= 7.5 GB
    const size_t all = arena_fill_plan(s4, cost.data(), cost.size(), 1.5 * kGB, [](double f) { return 18.5 * kGB - f; });
    check(all == cost.size(), "free memory follows the fill: every planned expert is filled", all * 1.75e6);
    // another program takes 4 GB while the arena fills (after 3 GB): the fill stops at the floor, a step short
    const size_t part = arena_fill_plan(s4, cost.data(), cost.size(), 1.5 * kGB,
                                        [](double f) { return 18.5 * kGB - f - (f >= 3 * kGB ? 4 * kGB : 0); });
    const double left = 18.5 * kGB - part * 1.75e6 - 4 * kGB;
    check(part < cost.size() && left >= 7.5 * kGB && left - 1.5 * kGB < 7.5 * kGB + 1.75e6,
          "4 GB taken meanwhile: it stops with >= 7.5 GB free, less than a step above", part * 1.75e6);
    // no room even for the first step: nothing is filled (the min slots still exist, unfilled)
    check(arena_fill_plan(s4, cost.data(), cost.size(), 1.5 * kGB, [](double) { return 8.0 * kGB; }) == 0,
          "no room for one step: nothing filled", 0);
    // what counts as available: the M4 at the engine's start (16 KiB pages: 6.3 GB free + purgeable, 10.4 GB
    // inactive, 14 GB file-backed) - the clean file cache counts; another program's inactive memory does not
    check(std::fabs(arena_avail(6.3 * kGB, 0.07 * kGB, 10.4 * kGB, 0.1 * kGB, 14.1 * kGB) - 16.87 * kGB) < 1e6,
          "inactive file cache counts", arena_avail(6.3 * kGB, 0.07 * kGB, 10.4 * kGB, 0.1 * kGB, 14.1 * kGB));
    check(std::fabs(arena_avail(6.3 * kGB, 0.07 * kGB, 10.4 * kGB, 0.1 * kGB, 2.0 * kGB) - 8.37 * kGB) < 1e6,
          "inactive anonymous memory does not (only 2 GB file-backed)", arena_avail(6.3 * kGB, 0.07 * kGB, 10.4 * kGB, 0.1 * kGB, 2.0 * kGB));
    // shared-machine mode: macOS's memory pressure on the streamed arena (pressure_step); the M2 Max 32 GB's numbers
    const double P = 34.4 * kGB;
    auto st = [&](int lv, int was, double ms, double given, double pct, double pct_gave, double floor) {
        return pressure_step(lv, was, ms, 8 * kGB, given, P, pct, pct_gave, floor);
    };
    check(st(1, 0, 0, 0, 18, -1, 18).give == 1.5 * kGB, "a warn: 1.5 GB back", st(1, 0, 0, 0, 18, -1, 18).give);
    check(st(2, 1, 500, 0, 10, 18, 18).give == 4 * kGB, "a critical (even right after a warn): half the arena", st(2, 1, 500, 0, 10, 18, 18).give);
    check(st(1, 1, 1500, 0, 18, 18, 18).give == 0, "the same warn within 2 s: nothing more", 0);
    check(st(1, 1, 2500, 0, 18, 18, 18).give == 1.5 * kGB, "a warn that lasts, the give-back did not count: 1.5 GB more", 0);
    check(st(1, 1, 2500, 0, 23, 18, 18).give == 0, "a warn that lasts after the give-back raised it 18 -> 23%: nothing", 0);
    check(st(1, 1, 2500, 0, -1, -1, -1).give == 1.5 * kGB, "no share known: every 2 s as before", 0);
    check(st(0, 0, 9000, 2 * kGB, 40, 18, 18).grow == 0, "normal under 10 s: no grow-back yet", 0);
    check(st(0, 0, 60000, 0, 40, 18, 18).grow == 0, "nothing given: nothing to grow", 0);
    check(st(0, 0, 60000, 2 * kGB, 22, 18, 18).grow == 0, "22% with warn at 18%: 1.4 GB above it, less than a step: nothing", 0);
    check(std::fabs(st(0, 0, 11000, 8 * kGB, 40, 18, 18).grow - (0.22 * P - 1.5 * kGB)) < 1e6,
          "40% with warn at 18%: all but a step of the 22% (6.1 GB)", st(0, 0, 11000, 8 * kGB, 40, 18, 18).grow);
    check(st(0, 0, 60000, 2 * kGB, 40, 18, -1).grow == 0, "no warn seen: the pressure gave nothing back to grow", 0);
    // the M2 Max 32 GB in the 4-conversation soak: footprint 21.4 GB with the configured 14.4 GB arena, 2-5 GB available
    // (macOS's 7 GB keep never there: arena_grow refuses every grow-back); the cap is the 26.8 GB working set
    ArenaMem m2{34.4 * kGB, 26.8 * kGB, 5.9 * kGB, 3.0 * kGB};
    check(!arena_grow(m2, 3.0 * kGB, 1.5 * kGB), "M2 Max 32 GB, 3 GB available: the fill's rule grows nothing", 0);
    check(pressure_regrow_fits(m2, 12.0 * kGB, 6.0 * kGB, 6.1 * kGB), "M2 Max: the arena 3 GB of 14.4 (12 GB held): 6 GB back", 0);
    check(!pressure_regrow_fits(m2, 12.0 * kGB, 6.2 * kGB, 6.1 * kGB), "M2 Max: no more than pressure_step allows", 0);
    check(!pressure_regrow_fits(m2, 25.0 * kGB, 1.5 * kGB, 6.1 * kGB), "M2 Max: 25 GB held: the cap (26.8 - 0.5) stops it", 0);
    // room before a read (kv_read_give): what macOS lacks for the K/V's growth, never more than the growth
    {
        const double floor = arena_keep(m2) + arena_ple_reserve(m2), kv = 2.3 * kGB;
        check(kv_read_give(m2, floor - 3.0 * kGB, kv, 300.0) == kv, "macOS short by more than the K/V: the arena gives the K/V's size, not more", kv);
        check(kv_read_give(m2, floor, kv, 300.0) == kv, "nothing above macOS's keep: all of the K/V's size", kv);
        const double part = kv_read_give(m2, floor + 1.0 * kGB, kv, 300.0);
        check(part > 1.299 * kGB && part < 1.301 * kGB, "1 GB above the keep: only the rest", part);
        check(kv_read_give(m2, floor + 2.4 * kGB, kv, 300.0) == 0.0, "room for the whole K/V: the arena stays", 0.0);
        check(kv_read_give(m2, 0.0, 0.0, 60000.0) == 0.0, "a K/V that does not grow asks nothing", 0.0);
        check(kv_read_give(m2, floor + 12.0 * kGB, kv, 60000.0) == kv, "after a pause, 12 GB said to be available: it gives", kv);
        check(kv_read_give(m2, floor + 12.0 * kGB, kv, 999.0) == 0.0, "the same figure right after an answer: the arena stays", 0.0);
        ArenaMem big = m2;
        big.phys = 128.0 * kGB;
        big.working_set = 107.0 * kGB;
        check(kv_read_give(big, arena_keep(big) + arena_ple_reserve(big) + 12.0 * kGB, kv, 60000.0) == 0.0,
              "a 128 GB Mac with room, after a pause: the arena stays", 0.0);
    }
    // 1.3.11: an idle conversation's K/V gives way (kv_idle_give) - the 1.3.10 long-ctx step on the M2 Max 32 GB (cap
    // 26.8 GB): 28.7 GB held at 133365 tokens, 4.0 of it an idle slot still holding an earlier 204K conversation
    check(kv_idle_give(m2, 28.7 * kGB, 0.0, 0), "M2 Max: 28.7 GB held of the 26.8 GB cap: an idle K/V gives way", 28.7 * kGB);
    check(kv_idle_give(m2, 25.9 * kGB, 1.0 * kGB, 0), "25.9 GB held, a K/V growing 1 GB past the cap: it gives way", 26.9 * kGB);
    check(!kv_idle_give(m2, 25.9 * kGB, 0.8 * kGB, 0), "25.9 GB held, the K/V grows 0.8 GB to 26.7: under the cap, it stays", 26.7 * kGB);
    check(!kv_idle_give(m2, 20.0 * kGB, 0.0, 1), "a warn under the cap: the arena's to answer, the idle K/V stays", 20.0 * kGB);
    check(kv_idle_give(m2, 20.0 * kGB, 0.0, 2), "a critical under the cap: the idle K/V gives way", 20.0 * kGB);
    // kv_take_cap: a batch slot taking another conversation (32768 first cells, 65536 a step, 262144 at most)
    const int64_t F = 32768, S = 65536, M = 262144;
    check(kv_take_cap(262144, 259, F, S, M) == S, "262144 cells, a 259-token conversation: 65536 (kv_room's trim of slot 0)", 0);
    check(kv_take_cap(262144, 70000, F, S, M) == 131072, "262144 cells, 70000 needed: 131072 (a step above it)", 0);
    check(kv_take_cap(262144, 140000, F, S, M) == 262144, "262144 cells, 140000 needed: within two steps, kept", 0);
    check(kv_take_cap(131072, 100, F, S, M) == 131072, "131072 cells, 100 needed: within two steps of the first, kept", 0);
    check(kv_take_cap(F, 10, F, S, M) == F, "the first capacity: kept", 0);
    // ... while the expert arena is short: the conversation's own size, nothing in reserve
    check(kv_take_cap(131072, 446, F, S, M, true) == F, "arena short, 131072 cells, a 446-token conversation: the first capacity", 0);
    check(kv_take_cap(196608, 99700, F, S, M, true) == 131072, "arena short, 196608 cells, 99700 needed: 131072", 0);
    check(kv_take_cap(131072, 99700, F, S, M, true) == 131072, "arena short, 131072 cells, 99700 needed: kept", 0);
    check(kv_take_cap(65536, F - 100, F, S, M, true) == 65536, "arena short, too near the first capacity to answer in it: a step", 0);
    check(kv_take_cap(M, M - 10, F, S, M, true) == M, "arena short, the whole context: kept", 0);
    check(kv_take_cap(F, 200000, F, S, M, true) == F, "arena short: a take never grows", 0);
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
