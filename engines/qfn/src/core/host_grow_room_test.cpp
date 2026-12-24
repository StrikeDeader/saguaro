// paul-oom-140b6: include/saguaro_qfn/core/host_grow_room.hpp - the reserve a K/V host-copy grow may not pin into,
// the expert RAM tier's GPU-registered share, and the host's guaranteed context, on the 1.4.0-beta.6 Paul
// gate's own numbers (ref-paul-oom-140b6/server.log).  A fake tier reproduces the "gave 0.00 GiB back"
// condition: relieve_ram gives only the bytes outside the registered prefix (expert_source.cpp,
// relieve_ram_floor's give(complement_pin_limit_) with allow_unpin false).
#include "saguaro_qfn/core/host_grow_room.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::core::host_grow;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
constexpr uint64_t GI = 1ull << 30;
constexpr uint64_t MI = 1ull << 20;
uint64_t gib(double g) { return (uint64_t) (g * (double) GI); }

// The tier as the K/V grow's relief sees it: `resident` bytes, the hottest `registered` of them GPU-registered.
// give() is relieve_ram_floor(bytes, 0, nullptr, /*allow_unpin=*/false): only the unregistered tail goes.
struct FakeTier {
    uint64_t resident, registered, given = 0;
    uint64_t giveable() const { return resident - registered - given; }
    uint64_t give(uint64_t ask) {
        const uint64_t g = std::min(ask, giveable());
        given += g;
        return g;
    }
};

// The pre-fix registration share (generate.cpp, P124e): max(gib * 0.5, gib - max_context x 15.4 KiB - 2.0).
double old_register_gib(double budget_gib, double max_context) {
    const double kv_gib = max_context * 15.4 * 1024.0 / (double) GI;
    return std::max(budget_gib * 0.5, budget_gib - kv_gib - 2.0);
}
}  // namespace

int main() {
    // Paul (P40, 31.25 GiB RAM, --resident-budget-gib 8, --max-context 1048576).  The log's facts:
    //   "the expert RAM tier registers its hottest 4.0 of 8.0 GiB"; "resident 5.69 GiB, pinned 4.00 GiB";
    //   "22.69 GiB of pinned K/V for the sessions at that context"; "host RAM plan: ... 18.49 GiB available".
    const uint64_t mem_total = gib(31.25);
    const uint64_t reserve = reserve_bytes(mem_total);
    check(reserve == 4 * GI, "D-019: max(4 GiB, 10 %) of 31.25 GiB is the 4 GiB floor");
    check(reserve_bytes(gib(96)) == gib(9.6), "D-019: mortar's 96 GiB keeps 10 % (9.6 GiB)");

    {   // 1. the 0-give condition, reproduced with the pre-fix registration
        const double reg = old_register_gib(8.0, 1048576.0);
        check(reg == 4.0, "the old formula registers half the budget whatever the K/V needs (4.0 of 8.0)");
        FakeTier t{gib(5.69), gib(reg)};
        // the log: "gave 1.69 GiB back (2.35 asked)", then "gave 0.00 GiB back (0.70 asked)" ... "(6.48 asked)"
        const uint64_t first = t.give(gib(2.35));
        check(first == gib(5.69) - gib(4.0), "first ask: only the 1.69 GiB outside the registration goes");
        check(t.give(gib(0.70)) == 0 && t.give(gib(6.48)) == 0, "every later ask: 0.00 back - the tier is at its "
                                                                 "registered floor, not empty");
    }
    {   // 2. the fix: the registration fits beside the K/V growth to --max-context and the reserve
        const uint64_t avail = gib(18.49), reserved = gib(22.69), backed = gib(0.77);
        const uint64_t cap = tier_register_cap(8 * GI, avail, reserved - backed, reserve);
        check(cap == 0, "Paul: 18.49 GiB cannot hold 21.92 GiB of K/V growth + 4 GiB: register nothing");
        FakeTier t{gib(5.69), cap};
        check(t.give(gib(2.35)) == gib(2.35) && t.give(gib(6.48)) == gib(5.69) - gib(2.35),
              "with nothing registered every tier byte gives way to the growing copy");
        // a big box keeps its registration: 90 GiB available, 11 GiB of growth, 9.6 GiB reserve -> the whole budget
        check(tier_register_cap(8 * GI, gib(90), gib(11), gib(9.6)) == 8 * GI, "a roomy box registers the budget");
        // in between: what the growth and the reserve leave
        check(tier_register_cap(8 * GI, gib(20), gib(14), 4 * GI) == 2 * GI, "the registration is what is left");
        check(tier_register_cap(8 * GI, std::nullopt, 0, 4 * GI) == 0, "unknown RAM: register nothing");
    }
    {   // 3. the grow gate: the last grows before the kill would have been refused, the early ones pass
        const uint64_t step = gib(0.03);
        // "the host copy grows by 0.03 GiB with 3.55 GiB of RAM available" - 30 s later the OOM killer
        const Verdict late = judge(gib(3.55), step, reserve);
        check(!late.fits && late.short_by == step + reserve - gib(3.55), "3.55 GiB left: refused, short by 0.48 GiB");
        check(judge(gib(10.02), step, reserve).fits, "10.02 GiB left (the run's first grows): fits");
        check(judge(gib(4.03), step, reserve).fits && !judge(gib(4.02), step, reserve).fits,
              "the line is exactly the reserve plus the step");
        check(judge(std::nullopt, step, reserve).fits, "no RAM reading: not judged (as before)");
        check(ask(gib(3.55), step, reserve) == step + reserve - gib(3.55), "the ask is the shortfall under the reserve");
        check(ask(gib(10), step, reserve) == 0, "no ask while the reserve stands");
    }
    {   // 4. the guarantee at load: what the tier really frees for a grow, not its resident size
        const uint64_t ctx = 1048576, reserved = gib(22.69), backed = gib(0.80);
        const uint64_t avail = 12388458496ull;   // mem.pressure_host_enter{...available=12388458496} at the load's end
        const uint64_t old_cells = guaranteed_cells(avail, gib(1.69), backed, reserved, ctx, reserve);
        const uint64_t new_cells = guaranteed_cells(avail, gib(5.69), backed, reserved, ctx, reserve);
        check(old_cells < new_cells, "registering nothing lets the guarantee count the whole tier");
        // (11.54 + 1.69 + 0.80 - 4) GiB / (22.69 GiB / 1M) = 463K cells - below the 612,866 the card line printed
        check(old_cells > 450000 && old_cells < 470000, "pre-fix tier: the host held ~463K, not 612,866");
        check(guaranteed_cells(avail, gib(5.69), backed, reserved, ctx, reserve) <= ctx, "capped at the context");
        check(guaranteed_cells(gib(2), 0, 0, reserved, ctx, reserve) == 0, "under the reserve: nothing guaranteed");
        check(guaranteed_cells(std::nullopt, 0, 0, reserved, ctx, reserve) == ctx, "unknown RAM: not judged");
        check(guaranteed_cells(avail, 0, 0, 0, ctx, reserve) == ctx, "no streamed copy: not judged");
        std::printf("Paul host guarantee: %llu cells with the old registration, %llu with the fix (card line 612866)\n",
                    (unsigned long long) old_cells, (unsigned long long) new_cells);
    }
    {   // 5. round 2 (ref-run2/server.log, the gate on the round-1 branch): the guarantee that printed 652,338 and
        //    failed at 368,175, the park pool's give that freed nothing, and the take-back into the K/V's room
        const uint64_t ctx = 1048576, reserved = gib(22.69), one = gib(11.345);   // the solo session's reservation
        const uint64_t avail = gib(11.65), tier = gib(5.69), backed = gib(0.77);
        const uint64_t r1 = guaranteed_cells(avail, tier, backed, reserved, ctx, reserve);
        // "host RAM: the guaranteed context is 652338 ... 11.65 GiB available + 5.69 GiB ... + 0.77 GiB ... 22.7 KiB"
        check(r1 > 650000 && r1 < 655000, "round 1's formula: 652K, the line the gate printed");
        const uint64_t r2 = guaranteed_cells(avail, tier, backed, reserved, ctx, reserve, one);
        check(r2 < r1 && r2 > 400000 && r2 < 470000, "with one turn's host image a cell: ~435K");
        check(per_cell_bytes(reserved, one, ctx) == (reserved + ctx - 1) / ctx + (one + ctx - 1) / ctx,
              "per cell = every holder's copy + one image");
        check(guaranteed_cells(avail, tier, backed, reserved, ctx, reserve, 0) == r1, "no image: round 1's number");
        // the 23:59:22 holders, in the fixed arithmetic: the live copy at 360K cells + its image + the reserve
        // must fit what the guarantee stood on - at the printed guarantee it does, by construction
        const uint64_t need = r2 * per_cell_bytes(reserved, one, ctx);
        check(need <= avail + tier + backed - reserve, "the guarantee's bytes fit the room it was computed from");

        // measured_give: "the park pool gives 1.88 GiB" at 23:42:00.000, then 8.46 -> 8.41 GiB available
        check(measured_give(gib(8.46), gib(8.41), gib(1.88)) == 0, "a pool trim the host never saw counts 0");
        check(measured_give(gib(4.23), gib(8.23), gib(1.72)) == gib(1.72), "a real give counts, capped at the claim");
        check(measured_give(gib(3.0), gib(3.5), gib(1.0)) == gib(0.5), "a partial give counts what came");
        check(measured_give(std::nullopt, gib(3.5), gib(1.0)) == gib(1.0), "no reading: the claim");
        // the 0-give condition with a fake pool + tier: the ask is 1.57 GiB (8.46 GiB available, 10 GiB asked for)
        {
            FakeTier t{gib(5.69), 0};
            const uint64_t want = gib(1.57);
            // round 1: the pool's claimed 1.88 GiB covered the ask -> the tier was asked for nothing
            const uint64_t claimed = gib(1.88);
            const uint64_t r1_tier = claimed >= want ? 0 : t.give(want - claimed);
            check(r1_tier == 0, "round 1: a phantom pool give leaves the tier unasked (the 0.00 GiB lines)");
            const uint64_t real = measured_give(gib(8.46), gib(8.41), claimed);
            const uint64_t r2_tier = real >= want ? 0 : t.give(want - real);
            check(r2_tier == want, "round 2: the tier is asked for what the pool did not really free");
        }

        // take_back_cap: "takes back 14.42 GiB ... the RAM tier is 5.67 of its 5.69 GiB again (2.5 GiB free)"
        // at 23:53:38 with the copy at 241,664 cells (2.97 GiB pinned)
        const uint64_t need_at = r2 * per_cell_bytes(reserved, one, ctx);
        const uint64_t left = kv_need_left(need_at, gib(2.97));
        check(take_back_cap(gib(5.69), gib(0.0), gib(8.2), left, reserve) == 0,
              "8.2 GiB free, the copy 2.97 GiB: the K/V's room to the guarantee leaves the tier nothing to take back");
        check(take_back_cap(gib(5.69), 0, gib(20), gib(4), reserve) == gib(5.69), "plenty free: the whole step");
        check(take_back_cap(gib(5.69), gib(1), gib(10), gib(4), reserve) == gib(2),
              "10 free + 1 held - 4 K/V - 4 reserve = 3 GiB the tier may hold: 2 more");
        check(take_back_cap(gib(1), 0, std::nullopt, 0, reserve) == 0, "unknown RAM: nothing taken back");
        check(kv_need_left(gib(1), gib(2)) == 0, "past the guarantee: nothing left to keep");
        std::printf("Paul host guarantee round 2: %llu cells (round 1 printed %llu; the gate refused at 368175)\n",
                    (unsigned long long) r2, (unsigned long long) r1);
    }
    // paul-oom-followups item 2: the beta.8 gate's two floor crossings (ref-b8/paul-b8-longctx-server.log) were the
    // host-pressure CLEAR's Broker::regrow re-pinning the trimmed tier into all of MemAvailable, on the serve thread.
    // A fake tier (re-reads land at once) beside a fake MemAvailable that each landed byte lowers: the old regrow
    // against clear_take_back_bytes, then the calm rounds after it (the same cap, take_back_cap).
    {
        const uint64_t round = 4 * GI;   // SAGUARO_EXPERT_TIER_TAKE_GIB 4
        struct Episode {
            const char* at;
            uint64_t limit, target, live, avail, need_at, backed;
            bool paul;
        };
        // Paul b8: target 5.69 GiB, the load's guarantee 449,955 cells at 33.0 KiB (14.16 GiB at the guarantee),
        // the K/V copies 5.37 GiB pinned; a roomy 96 GiB box beside it (12 GiB target, 10 of 20 GiB K/V backed)
        const uint64_t paul_need_at = (uint64_t) 449955 * (uint64_t) (33.0 * 1024.0);
        const Episode eps[] = {
            {"Paul 04:31:57 (tier 0.00, 5.96 GiB free)", gib(31.25), gib(5.69), 0, gib(5.96), paul_need_at, gib(5.37), true},
            {"Paul 04:32:45 (tier 0.88, 5.31 GiB free)", gib(31.25), gib(5.69), gib(0.88), gib(5.31), paul_need_at, gib(5.37), true},
            {"96 GiB box (tier 2.00, 40 GiB free)", gib(96), gib(12), gib(2), gib(40), gib(20), gib(10), false}};
        for (const Episode& e : eps) {
            const uint64_t reserve = reserve_bytes(e.limit), need = kv_need_left(e.need_at, e.backed);
            // the old clear: Broker::regrow offers MemAvailable, the tier restores up to its target in one call
            const uint64_t old_got = std::min(e.avail, e.target - e.live);
            const uint64_t old_after = e.avail - old_got;
            if (e.paul)
                check(old_after < gib(2.5), "the old clear's regrow takes Paul under the monitor's 2.5 GiB floor (b8: "
                                            "pressure_host_enter cause=floor, then the OOM kill)");
            uint64_t live = e.live, avail = e.avail;
            uint64_t want = clear_take_back_bytes(round, live, e.target, avail, need, reserve);
            if (e.paul)
                check(want == 0, "Paul: the K/V's room to the guarantee + D-019's reserve leave the tier nothing - it "
                                 "stays trimmed (file reads, D-054's slow path) instead of re-pinning into the OOM");
            else
                check(want == round, "a roomy box: the clear asks for one 4 GiB round, not the whole target");
            for (int r = 0; r < 8 && want > 0; ++r) {
                live += want;
                avail -= want;
                check(avail >= reserve + need, "every landed round leaves D-019's reserve + the K/V's room standing");
                want = clear_take_back_bytes(round, live, e.target, avail, need, reserve);
            }
            check(want == 0, "the rounds stop at the target or at the room");
            if (!e.paul) check(live == e.target, "the roomy box grows back to its whole target in rounds");
            std::printf("  %s: the old clear re-pinned %.2f GiB -> %.2f GiB free; the capped take-back holds the tier "
                        "at %.2f GiB -> %.2f GiB free\n", e.at, old_got / (double) GI, old_after / (double) GI,
                        live / (double) GI, avail / (double) GI);
        }
        check(clear_take_back_bytes(round, gib(5), gib(5), gib(30), 0, 4 * GI) == 0, "at its target: nothing");
        check(clear_take_back_bytes(round, 0, gib(5), std::nullopt, 0, 4 * GI) == 0, "unknown RAM: nothing");
    }
    {   // 6. host-guarantee-l1-l2 L1: the card WARNING names the BINDING limit (the line prints min(card, host))
        check(host_ram_binds(612866, 434697), "the host below the card's bound: the host RAM binds");
        check(host_ram_binds(434697, 434697), "equal: the host names itself (either number is the guarantee)");
        check(!host_ram_binds(300000, 434697), "the card's slot budget below the host's: the card binds");
        // not judged (RAM unknown / no streamed copy): host_guaranteed == max_context, the card's own number speaks
        check(!host_ram_binds(300000, 1048576), "unjudged host at the configured context: the card binds");
        check(host_ram_binds(1048576, 652338), "the host under a full card bound: the host binds");
    }
    {   // 7. host-guarantee-l1-l2 L2: SAGUARO_KV_HOST_MIB's cap counts - the guarantee is min(RAM-derived, cap)
        const uint64_t ctx = 1048576, reserved = gib(22.69), one = gib(11.345);
        const uint64_t avail = gib(11.65), tier = gib(5.69), backed = gib(0.77);
        const uint64_t ram_cells = guaranteed_cells(avail, tier, backed, reserved, ctx, reserve, one);
        // cap_cells: the cap over the holders' per-cell copy bytes, rounded up as kv_ctx_guarantee.hpp rounds it
        const uint64_t per_copy = (reserved + ctx - 1) / ctx;
        check(cap_cells(6000 * MI, reserved, ctx) == 6000 * MI / per_copy, "the cap's cells: cap bytes / the per-cell copy");
        check(cap_cells(0, reserved, ctx) == 0 && cap_cells(1024 * MI, 0, ctx) == 0 && cap_cells(1024 * MI, reserved, 0) == 0,
              "no cap / nothing reserved / no context: no cap cells");
        check(guaranteed_cells(avail, tier, backed, reserved, ctx, reserve, one, 0) == ram_cells, "no cap: the RAM's figure");
        // a cap under the RAM's room binds: 6000 MiB over the copy's per-cell (~23.3 KiB) is ~258K, below the ~435K
        const uint64_t capped = guaranteed_cells(avail, tier, backed, reserved, ctx, reserve, one, cap_cells(6000 * MI, reserved, ctx));
        check(capped == cap_cells(6000 * MI, reserved, ctx) && capped < ram_cells, "the cap binds: the guarantee is the cap's cells");
        // a cap over the RAM's room changes nothing
        const uint64_t roomy = guaranteed_cells(avail, tier, backed, reserved, ctx, reserve, one, cap_cells(64 * GI, reserved, ctx));
        check(roomy == ram_cells, "a cap above the RAM's room: the RAM still binds");
        // unknown RAM: not judged, cap or no cap (as before L2)
        check(guaranteed_cells(std::nullopt, 0, 0, reserved, ctx, reserve, one, cap_cells(1024 * MI, reserved, ctx)) == ctx,
              "unknown RAM: the cap does not judge either");
        std::printf("host-guarantee L2: %llu cells from the RAM, %llu under a 6000 MiB cap\n",
                    (unsigned long long) ram_cells, (unsigned long long) capped);
    }
    {   // 8. fix-host-grow-need (ref/paul-0421.log): the refusal pair's pace, and the pump's hold marker
        // A held slot's grow is refused and retried every pump tick - on the gate's log the "grows by" /
        // "may not grow" pair printed ~900 times in a second.  The pair is said once when the wait begins
        // (the gate starts at 0), then at most every 10 s while the refusals go on; a grow that makes it
        // resets the gate, so the next wait says its pair at once.
        RefusalPair g;
        check(g.due(0), "the first refusal says its pair at once");
        g.say(1000);
        check(!g.due(1000 + kRefusalPairMs - 1), "the refusals go on: silent inside the 10 s");
        check(g.due(1000 + kRefusalPairMs), "and at most every 10 s after that");
        g.say(1000 + kRefusalPairMs);
        check(!g.due(1000 + 2 * kRefusalPairMs - 1), "still at most every 10 s");
        // a partial layer growth: layer 0's copy is backed already (its step pins nothing), layer 1's is refused, and the
        // slot retries every 500 ms - the zero-byte success must not open the gate again
        RefusalPair p;
        int said = 0;
        for (int64_t t = 1; t < 60000; t += 500) {
            p.grew(0);
            if (p.due(t)) { p.say(t); ++said; }
        }
        check(said == 6, "a layer that pinned nothing ends no wait: 6 pairs in 60 s, not one a retry");
        g.grew(16 * MI);
        check(g.due(5000), "a grow that made it: the next wait says its pair at once");
        // the pump's hold marker: the verifier's refusal words (verify.cpp's host_grow_rows / host_grow_solo)
        check(refused_grow("verify: slot 1's host copy is not backed for the window's rows (cell 131073; the ring "
                           "recorded the bound failure)"),
              "the batch refusal is the hold's marker");
        check(refused_grow("verify: a host copy is not backed for the window's rows (cell 9; the ring recorded "
                           "the bound failure)"),
              "the solo refusal carries it too");
        check(!refused_grow("verify: batch launch: out of memory"), "a VRAM short is not it (vram_short's)");
        check(!refused_grow("verify: the window runs past the context"), "nothing else matches");
        check(!refused_grow(""), "and an empty error does not");
    }
    (void) MI;
    std::printf("host_grow_room_test: %d checks passed\n", checks);
    return 0;
}
