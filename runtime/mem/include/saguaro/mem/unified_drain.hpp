// runtime/mem/unified_drain.hpp - the unified pool's drain (MU-2, PLAN-mu-2-mac-drain; 1.4 P3;
// ref/DESIGN-metal-unify.md 6's MU-2 row: "the arena as `experts` Evictable rank 7 on unified
// (release = give_way ..., offer = grow_back to target)"; ref/SPEC-saguaro.md MEM-9; D-008, D-046).
//
// MU-3 (mac_pressure.hpp) gave PressureMonitor the Mac sampler and the decision table: a warn /
// critical posts a give ask on Where::unified, the 10 s hold + the 1.3.4 hysteresis post the CLEAR.
// This file is the OTHER half the Mac needed - the DRAIN and the two GATES the Mac's 12-19 interim
// measurement added (INPUT, arena-regrowth A/B, saguaro/q1-mac-arena-fill 711ae3251):
//
//   * the arena is the table's rank-7 Evictable on the unified pool (UnifiedArenaEvictable): the
//     give runs through Broker::external_pressure(Where::unified, 0, want) at a quiet point and the
//     CLEAR through Broker::regrow() (K/V first, then experts - D-008), the one mechanism (MEM-9);
//   * GATE 1 - skip when available is high: macOS's pressure level lags its own count by seconds
//     (the give at 46% available freed 0.00 - the level was stale), and wears the arena down on
//     warns that no longer match the memory (16.1 -> 9.3 GB in one growth cycle). A give is
//     skipped while the sampler's share (kern.memorystatus_level, %) stands at or above
//     cfg.skip_pct (default kUnifiedGiveSkipPct: the warns the M2 Max measured land at 8-23%, so
//     30% says the level lags and the arena keeps its fill - the acceptance's "the arena holds
//     its fill on a 32 GB Mac"). An unknown share (-1) never skips: unknown is not the gate's
//     business (the monitor's own hysteresis stands).
//   * GATE 2 - hysteresis on a dry give: when the last give freed NOTHING (the arena is at its
//     least layout, give_way has no slots left to retire), asking again only flogs it - the drain
//     suppresses further gives until the pressure clears (the CLEAR resets it; the device path's
//     two-round rule, pressure.hpp's kUnansweredRoundsToStop, is the sibling: a give that is not
//     answered is not asked again until the state changes).
//
// The P3 exit's three findings on the M2 Max (gate-p3exit REPORT.md; the 1.4.0 fix, Ken: the regrow ships):
//   * THE BACKLOG: the drain runs at the serve loop's quiet points only, and a 100K prompt read has none for
//     three minutes - the monitor kept posting a warn's 1.5 GB every few seconds meanwhile, and at the read's
//     end all of them ran at once (7 gives in 30 ms: the arena 12.9 -> 3.07 GB).  The damage was not the
//     size of that give - the regrow then failed (below) and the arena stayed low.  run_batch() takes the queue
//     as ONE decision: asks before the last CLEAR are stale (REVIEW N3's rule), the gives after it are ONE give:
//     the largest ask of each need, summed over distinct needs.  Asks the monitor posted against the same pool
//     figure (PressureRequest::seen) repeat one need - nothing ran between them - and are never added up (a
//     100K read queued 21 such asks; their sum, 31.5 GB, took the arena to 3.07 GB, round 3).  A warn that
//     outlasts the give is the monitor's again (its insist ask after the lag), and the CLEAR regrows after
//     the hold whatever its room - what kept the arena short at load in the first cut (12-20).
//     1.4.1: on Metal the read's own loop runs the drain between its chunks too (a chunk is whole there: nothing
//     in flight on the GPU, and the read reads its experts from the mapped model file, never the arena), so an
//     ask waits for one chunk (~4 s), not for the read's end.  (The read's own scratch - pb_, Owner::scratch -
//     is held for the whole read; it is not the arena and not what a give touches.)
//   * THE ONE-SHOT REGROW: the CLEAR ran Broker::regrow once; with no room under the footprint cap at that
//     instant (two idle slots' K/V held 3.9 GB) nothing tried again - the monitor posts a CLEAR only after a
//     give.  The CLEAR now ARMS the regrow with its room (PressureRequest::room, the hysteresis's allowance)
//     and tick() retries it every cfg.retry_ms at the quiet point until the arena is back or a new give disarms
//     it - while macOS's level is normal; past the allowance only while the available share is at gate 1's bar.
//   * THE IDLE K/V: the room under the cap that the arena needs back is held by conversations nobody is
//     using.  MEM-7's table gives idle conversations (ranks 3/6) BEFORE the expert store (rank 7): when the
//     arena is short of its room, an idle conversation's K/V (no turn for cfg.kv_idle_s, saved first - it
//     resumes from the conversation cache or the session folder) gives back, one per retry, and the arena
//     regrows into it (unified_regrow_step, pure).  Elastic K/V (Ken 12-18): the context is never shrunk -
//     the conversation's cells come back when it resumes.
//
// Header-only and pure like the rest of runtime/mem (ARCH 0's library rule): the ops are injected -
// the engine (generate.cpp's foreign_unified_tick) wires them to the Metal arena's give_way /
// grow_back through the Broker, the CPU test (runtime/mem/tests/unified_drain_test.cpp) wires them
// to a fake arena on gpu::fake's unified pool - and the drain runs on the serve thread at the
// quiet point, never on the pressure thread (ARCH 2.1: the pressure thread posts, it never acts).
#pragma once

#include "saguaro/mem/evictable.hpp"
#include "saguaro/mem/pressure.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace saguaro::mem {

// ---- the arena as the table's rank-7 Evictable (DESIGN-metal-unify 6's MU-2 row) ------------------------

// The rank of the compiled table's expert step, READ from config::kGiveWayOrder and never retyped
// (D-002; evict_experts.cpp's give_rank_of is the engine's copy of this read). 0 when the id is not
// in the table - a rank the Broker never walks (ranks 1..7), so the evictable would never give.
inline GiveRank unified_arena_rank() {
    for (size_t i = 0; i < kGiveWaySteps; ++i) {
        if (std::strcmp(config::kGiveWayOrder[i].id, "expert_vram_cache") == 0)
            return static_cast<GiveRank>(config::kGiveWayOrder[i].rank);
    }
    return 0;
}

// The streamed expert arena on a unified machine (Metal) as an Evictable: owner experts, rank 7
// (expert_vram_cache - the arena IS the expert store there), releasable on Where::unified only.
// The ops are the engine's seams (window_arena_give / window_arena_grow / window_unified_used) or,
// in the CPU test, a fake arena over gpu::fake's one pool:
//   give(want): retire slots until `want` bytes were given (give_way, by_size - stream.h:75-77's
//               rule: an idle arena macOS compressed is mostly not resident); returns what was freed;
//   grow(room): revive the retired slots while `room` allows (grow_back's fits lambda - the engine
//               bounds it by the footprint cap, pressure_regrow_fits);
//   mapped():   the arena's bytes in use now (the critical give's basis, as the sampler's pool_used).
class UnifiedArenaEvictable : public Evictable {
public:
    struct Ops {
        std::function<size_t(size_t)> give;
        std::function<void(size_t)> grow;
        std::function<size_t()> mapped;
    };

    explicit UnifiedArenaEvictable(Ops ops) : ops_(std::move(ops)) {}

    Owner owner() const override { return Owner::experts; }
    GiveRank rank() const override { return unified_arena_rank(); }
    double cost_per_byte() const override { return 1.0; }   // breaks ties inside a rank only (MEM-7)

    size_t releasable(Where where, int) const override {
        if (where != Where::unified || !ops_.mapped) return 0;
        return ops_.mapped();
    }

    size_t release(Where where, int, size_t want, QuietPoint) override {
        if (where != Where::unified || want == 0 || !ops_.give) return 0;
        const size_t got = ops_.give(want);
        return got < want ? got : want;
    }

    void offer(Where where, int, size_t room) override {
        if (where != Where::unified || room == 0 || !ops_.grow) return;
        ops_.grow(room);
    }

private:
    Ops ops_;
};

// ---- the gated drain (the two gates above) -----------------------------------------------------------------

// The share at or above which a give ask is skipped (gate 1): the M2 Max's warns measured at 8-23%
// available, the stale 46% one freed nothing - 30% separates "macOS is short" from "the level lags".
inline constexpr double kUnifiedGiveSkipPct = 30.0;
// The regrow's retry pace at the quiet point (the drain's tick runs about once a second), and how long a
// conversation's turn must have ended before its K/V gives back so the arena can regrow (an agent's
// tool-call gap is seconds; the P3 run's dropped conversations sat for minutes).
inline constexpr uint64_t kUnifiedRegrowRetryMs = 5000;
inline constexpr double kUnifiedKvIdleS = 30.0;
// The regrow comes back in steps.  Measured on the M2 Max 32 GB (12-23, every other program closed, macOS normal, 70% of
// the RAM available): 3.00 GB regrown and refilled at once brought macOS's warn 2 s later, 3.1 GB of swap-outs and 109 s
// of warn with nothing running; the arena had given the 3 GB, and 1 GB more, back 30 s after it took them.
// Why: macOS holds the arena's pages for the GPU only while it works.  1 to 2 s after the last answer they are ordinary
// idle memory and count as available (16% -> 75%), and new pages then push OUR idle ones out (1.50 GB grown, 9.0 GB
// out; 5 of 5 idle regrows that night).  So no step is taken while no answer runs, whatever the share says.
// The first seconds of an answer do not count either: the GPU takes the whole arena back into use, the share falls from
// 75% to 20% within a second or two and macOS may warn, with a step or without one (1.3.13 warned there once in two runs, and it took no step).
//   settled         steps, and the share a warn is remembered by, only once answers have run for kUnifiedSettleMs;
//   a step          at most this much per look (the looks are retry_ms apart; only its slots refill);
//   the first sign  the available share fell this many points more than the step itself takes: no further step for a wait;
//   the warn's share  no step that would take the share within kUnifiedWarnMarginPct of where macOS last asked during an
//                   answer (forgotten after kUnifiedWarnForgetMs);
//   our own warn    macOS asks within kUnifiedOwnWarnMs of a step: the next step waits, twice as long each time.
//   our warn's size  the arena stays one step below the size at which a step of its own brought the warn, until the share
//                   at that size would be kUnifiedSizeFreePct better than then (a K/V shrank, a program closed), or for
//                   kUnifiedSizeForgetMs (M2 Max 32 GB, 12-24: 47 of 113 warns came within 10 s of a step, at the same sizes again).
//   the quick pace   while a step leaves at least kUnifiedQuickPct available, the next look comes after kUnifiedQuickMs
//                   (M2 Max 32 GB, 12-22 to 12-25, 553 steps: macOS warned within 10 s of 2 of 50 steps taken at 30 to 39 %,
//                   of 8 of 94 at 25 to 29 %, of 53 of 144 at 15 to 19 %).
// The waits end: with answers running, an arena short of its size is always tried again.
inline constexpr uint64_t kUnifiedRegrowStepBytes = 500000000ull;
inline constexpr uint64_t kUnifiedQuickMs = 1500;
inline constexpr double kUnifiedQuickPct = 25.0;
inline constexpr double kUnifiedRegrowSignPct = 8.0;
inline constexpr uint64_t kUnifiedSettleMs = 5000;
inline constexpr uint64_t kUnifiedLapseMs = 2000;   // a pause this long between answers: the GPU's hold has lapsed
inline constexpr double kUnifiedWarnMarginPct = 2.0;
inline constexpr uint64_t kUnifiedWarnForgetMs = 300000;
inline constexpr uint64_t kUnifiedOwnWarnMs = 10000;
inline constexpr double kUnifiedSizeFreePct = 8.0;
inline constexpr uint64_t kUnifiedSizeForgetMs = 1800000;
inline constexpr uint64_t kUnifiedRegrowWaitMs = 20000;
inline constexpr uint64_t kUnifiedRegrowWaitMaxMs = 160000;
// A warn that lasts: no regrow step is taken while macOS warns, and the arena at its least cannot end the warn itself.
// M2 Max 32 GB, 12-25, after chats of 100K, 100K and 180K tokens: five minutes of short answers under one warn at 21 % free,
// 22 tok/s where 43 were before, while an idle slot held 3.5 GB of K/V.  So once a warn has stood this long and other
// answers run, an idle conversation's K/V gives back as it does for a regrow (saved first); the next one only if the
// warn still stands kUnifiedWarnKvLookMs later.  Where the warn is another program's, giving does not end it, and every
// conversation that comes back costs a restore: the wait doubles with each give, up to kUnifiedWarnKvLookMaxMs, also over a
// warn that ends and returns, and starts over once macOS has not warned for kUnifiedWarnForgetMs.
// The same while macOS does not warn but the free share holds the regrow back (the warn's share above): on the same Mac the
// warn ended by itself after 65 s at 22 % free, and the arena stayed 4 GB short for minutes beside an idle chat's K/V.
inline constexpr uint64_t kUnifiedWarnKvMs = 60000;
inline constexpr uint64_t kUnifiedWarnKvLookMs = 20000;
inline constexpr uint64_t kUnifiedWarnKvLookMaxMs = 160000;

// The between-chunk gap's own switch (SAGUARO_METAL_CHUNK_GAP; int-141a F1, the manager's 12-23 decision,
// option 2): ON only when the variable is set and nonzero - the gap's cost is unmeasured (91.0 s vs 79.3 s,
// one run each) until the Mac times it, so the default is OFF.  Pure (the getenv is the engine's, at
// generate.cpp's gap wiring), so the CPU test pins the rule: unset = no gap, set = gap.
// SAGUARO_METAL_UNIFIED_DRAIN keeps 1.4's default (ON) and its behaviour: the gap rides on that drain,
// it does not replace it.
inline bool chunk_gap_on(const char* e) { return e != nullptr && std::atoi(e) != 0; }

// One regrow look (pure): the arena has `arena_given` bytes given back, the footprint cap leaves
// `cap_room` (the room a regrow may take now: cap - footprint - the n-gram reserve, pressure_regrow_fits'
// bound), the CLEAR's allowance has `allow` left, macOS's level is `level` (0 normal) and an idle
// conversation's K/V can give back (`idle_kv`).
//   nothing  while macOS is not normal (a warn / critical is the give side's), with nothing given, or the
//            allowance spent;
//   kv       the arena wants more than the cap leaves and an idle conversation holds K/V: it gives first
//            (MEM-7: idle conversations rank before the expert store), the regrow then takes the room;
//   grow     the regrow's limit: what the arena wants back, within the allowance and the cap's room.
struct UnifiedRegrowStep {
    bool kv_yield = false;
    uint64_t grow_limit = 0;
};
inline UnifiedRegrowStep unified_regrow_step(uint64_t arena_given, uint64_t cap_room, uint64_t allow, int level,
                                             bool idle_kv) {
    UnifiedRegrowStep s;
    if (level > 0 || arena_given == 0 || allow == 0) return s;
    const uint64_t need = arena_given < allow ? arena_given : allow;
    if (cap_room < need && idle_kv) s.kv_yield = true;
    s.grow_limit = need < cap_room ? need : cap_room;
    return s;
}

class UnifiedGiveDrain {
public:
    struct Config {
        double skip_pct = kUnifiedGiveSkipPct;      // gate 1's bar (the % of the RAM available)
        uint64_t retry_ms = kUnifiedRegrowRetryMs;  // the armed regrow's retry pace
        uint64_t quick_ms = kUnifiedQuickMs;        // the pace while a step leaves quick_pct available
        double quick_pct = kUnifiedQuickPct;
        uint64_t step_bytes = kUnifiedRegrowStepBytes;   // one look's regrow at most
        double sign_pct = kUnifiedRegrowSignPct;         // the share's fall over a step that stops the next one
        uint64_t settle_ms = kUnifiedSettleMs;           // answers must have run this long before a step
        uint64_t lapse_ms = kUnifiedLapseMs;             // a longer pause starts that over
        double warn_margin_pct = kUnifiedWarnMarginPct;  // how far above the last warn's share a step must stay
        uint64_t warn_forget_ms = kUnifiedWarnForgetMs;  // how long that share is remembered
        uint64_t warn_kv_ms = kUnifiedWarnKvMs;          // a warn this old asks an idle conversation's K/V ...
        uint64_t warn_kv_look_ms = kUnifiedWarnKvLookMs; // ... the next one this much later, doubled with each give ...
        uint64_t warn_kv_look_max_ms = kUnifiedWarnKvLookMaxMs;   // ... up to this
        uint64_t own_warn_ms = kUnifiedOwnWarnMs;        // a give asked this soon after a step answers the step
        double size_free_pct = kUnifiedSizeFreePct;      // this much more share frees the size our own warn set
        uint64_t size_forget_ms = kUnifiedSizeForgetMs;  // how long that size is remembered
        uint64_t wait_ms = kUnifiedRegrowWaitMs;         // the wait after a sign or the first warn of our own
        uint64_t wait_max_ms = kUnifiedRegrowWaitMaxMs;  // the longest wait (doubled per warn up to it)
    };

    // give(want): the ask through the Broker (external_pressure on Where::unified), bytes given;
    // regrow(limit): the CLEAR's regrow through the Broker (regrow: K/V first, then experts - D-008), the
    // arena's offer bounded by `limit`; pct(): the share of the RAM available now (%, -1 unknown) - gate 1's
    // figure, read at the quiet point (the ask's beat sampled it up to a second earlier; the level lags, so
    // the fresh figure is the honest one); log(): the house logger's sink (the test captures the lines).
    // The armed regrow's figures (null: the regrow is the CLEAR's one attempt, the pre-P3-exit shape):
    // arena_given(): the arena's bytes given back now; cap_room(): the room under the footprint cap now;
    // level(): macOS's level now (0 normal, 1 warn, 2 critical); idle_kv(): an idle conversation holds K/V
    // that may give back; kv_yield(): it gives back (saved first), the bytes the footprint lost
    // (0: none gave).
    struct Ops {
        std::function<size_t(size_t)> give;
        std::function<void(size_t)> regrow;
        std::function<double()> pct;
        std::function<void(std::string_view)> log;
        std::function<uint64_t()> arena_given;
        std::function<uint64_t()> cap_room;
        std::function<int()> level;
        std::function<bool()> idle_kv;
        std::function<uint64_t()> kv_yield;
        std::function<double()> now_ms;   // tick()'s clock, for the asks between two ticks (null: the last tick's time)
        std::function<bool()> running;    // an answer runs: the GPU worked since the last tick (null: not known, the regrow
                                          // goes by the CLEAR's allowance; set: by the steps' own guards)
        uint64_t phys = 0;                // the RAM's bytes: a step's own share of it (0: the sign is not judged)
        std::function<size_t(size_t)> held;   // RAM held only to save work later, asked before the arena (null: none)
    };

    UnifiedGiveDrain(Ops ops) : ops_(std::move(ops)) {}
    UnifiedGiveDrain(Ops ops, Config cfg) : ops_(std::move(ops)), cfg_(cfg) {}

    // The queue the serve loop drained, as ONE decision (the backlog fix above): the asks before the last
    // CLEAR are stale; gives after it run as one give (the largest ask per need, summed over distinct needs); a batch whose last word is a
    // CLEAR regrows (and arms). Returns the bytes the arena gave.
    size_t run_batch(const std::vector<PressureRequest>& reqs) {
        size_t from = 0;
        for (size_t i = 0; i < reqs.size(); ++i)
            if (mine(reqs[i]) && reqs[i].want == 0) from = i;
        PressureRequest give{};
        size_t gives = 0;
        const PressureRequest* clear = nullptr;
        std::vector<std::pair<uint64_t, size_t>> needs;   // (the pool figure seen, the largest ask against it)
        for (size_t i = from; i < reqs.size(); ++i) {
            if (!mine(reqs[i])) continue;
            if (reqs[i].want == 0) { clear = &reqs[i]; continue; }
            if (gives++ == 0) give = reqs[i];
            give.insist = give.insist || reqs[i].insist;
            bool same = false;
            for (auto& [seen, want] : needs)
                if (reqs[i].seen != 0 && seen == reqs[i].seen) {
                    want = want > reqs[i].want ? want : reqs[i].want;
                    same = true;
                }
            if (!same) needs.emplace_back(reqs[i].seen, reqs[i].want);
        }
        if (gives > 1) {
            give.want = 0;
            for (const auto& n : needs) give.want += n.second;
            coalesced_ += gives - 1;
            log("mem.unified_coalesce{asks=" + std::to_string(gives) + ",needs=" + std::to_string(needs.size()) +
                ",want=" + std::to_string(give.want) +
                ",note=the asks queued while no quiet point came run as one give: the largest ask of each need (asks "
                "posted against the same pool figure repeat one need), summed over distinct needs}");
        }
        if (gives > 0) {
            if (clear != nullptr) ++stale_clears_;   // (a clear followed by gives: the gives are the news)
            return run(give);
        }
        if (clear != nullptr) return run(*clear);
        return 0;
    }

    // Between two chunks of a prompt read (true) the arena gives and regrows as at any quiet point, but no idle
    // conversation is saved and given back for the regrow: that waits for the read's end.
    void set_mid_read(bool on) { mid_read_ = on; }

    // A slot's K/V shrank to the shorter conversation that took it: the size that brought a warn was with those cells in
    // memory, the arena may try it again (as after lasting_warn's give).  The regrow stays tick()'s, step by step.
    void kv_gave() { size_set_ = false; }

    // One posted ask. Returns the bytes the arena gave (0: a CLEAR, or a gate skipped it).
    size_t run(const PressureRequest& r) {
        if (!mine(r)) return 0;   // not the unified pool's ask
        if (r.want == 0) {
            ++clears_;
            pressed_ = false;
            const uint64_t given = given_;
            suppressed_ = false;   // gate 2 resets with the pressure: the arena may answer again
            log("mem.unified_clear{given=" + std::to_string(given) + ",asks=" + std::to_string(asks_) +
                ",skipped_high=" + std::to_string(skipped_high_) + ",skipped_dry=" + std::to_string(skipped_dry_) +
                ",room=" + std::to_string(r.room) +
                ",note=the pressure cleared: the regrow is K/V first, then experts, retried until the arena is back}");
            armed_ = true;
            allow_ = r.room > 0 ? r.room : UINT64_MAX;   // (a CLEAR without a room: the cap alone bounds it)
            retry_at_ms_ = -1.0;
            if (!armed_ops()) {   // the bare shape: one regrow attempt, bounded by the Broker's room only
                if (ops_.regrow) ops_.regrow(allow_);
                armed_ = false;
                return 0;
            }
            (void) attempt(now());
            return 0;
        }
        ++asks_;
        pressed_ = true;
        own_warn();
        if (settled(now()) && ops_.pct) {
            warn_pct_ = ops_.pct();
            warn_at_ms_ = now();
        }
        if (armed_) {   // a new give disarms the regrow: the pressure is back
            armed_ = false;
            log("mem.unified_regrow_off{given_left=" + std::to_string(ops_.arena_given ? ops_.arena_given() : 0) +
                ",note=macOS asked again before the arena was back; the next CLEAR arms the regrow}");
        }
        const double p = ops_.pct ? ops_.pct() : -1.0;
        const bool high = p >= cfg_.skip_pct && !r.insist && !resting();
        // what is held only to save work later goes first (also when the arena is at its least); the arena gives the rest
        const size_t held = ops_.held && !high ? ops_.held(r.want) : 0;
        if (held > 0) {
            held_ += held;
            log("mem.unified_held{want=" + std::to_string(r.want) + ",freed=" + std::to_string(held) + "}");
            if (held >= r.want) return 0;
        }
        if (suppressed_) {   // gate 2: the last give freed nothing - the arena is at its least
            ++skipped_dry_;
            return 0;
        }
        if (high) {   // gate 1: the level lags; available is high - the arena keeps its fill
            ++skipped_high_;
            if (!high_said_) {
                high_said_ = true;
                log("mem.unified_skip{available_pct=" + fmt(p) + ",bar=" + fmt(cfg_.skip_pct) +
                    ",note=macOS's level lags its own count; the arena is not worn down while the share stands high}");
            }
            return 0;
        }
        high_said_ = false;
        const size_t freed = ops_.give ? ops_.give(r.want - held) : 0;
        if (freed == 0) {   // gate 2: nothing came back - the arena has nothing left to give
            suppressed_ = true;
            log("mem.unified_dry{want=" + std::to_string(r.want) +
                ",note=the last give-back freed nothing; the arena is not asked again until the pressure clears}");
            return 0;
        }
        given_ += freed;
        log("mem.unified_give{want=" + std::to_string(r.want) + ",freed=" + std::to_string(freed) + "}");
        return freed;
    }

    // The armed regrow's retry, at the quiet point (the serve loop's tick, about once a second; `now_ms` is
    // the caller's monotonic clock). Returns the bytes the arena grew.
    uint64_t tick(double now_ms) {
        tick_ms_ = now_ms;
        if (ops_.running && ops_.running()) {
            if (run_since_ms_ < 0.0) run_since_ms_ = now_ms;
            ran_at_ms_ = now_ms;
        } else if (now_ms - ran_at_ms_ > static_cast<double>(cfg_.lapse_ms)) {
            run_since_ms_ = -1.0;
        }
        lasting_warn(now_ms);
        // The arena is short though macOS asked for nothing since the last CLEAR: a long read took the room.  No CLEAR will
        // come for that, so the regrow starts here (only where the steps' own guards bound it: `running`).  The level
        // alone is not enough: it lags its own count by seconds (gate 1), so a known share below the gate-1 bar holds
        // the start as it holds a give; an unknown share (-1) keeps the level-only rule, as gate 1 does.
        const double share = ops_.pct ? ops_.pct() : -1.0;
        const bool share_ok = share < 0.0 || share >= cfg_.skip_pct;
        if (!armed_ && !pressed_ && armed_ops() && ops_.running && ops_.level && ops_.level() == 0 && share_ok &&
            ops_.arena_given() > 0) {
            armed_ = true;
            allow_ = UINT64_MAX;
            retry_at_ms_ = -1.0;
            log("mem.unified_regrow_on{given_left=" + std::to_string(ops_.arena_given()) +
                ",note=the arena gave its memory to a read, not to macOS: the regrow starts without a CLEAR}");
        }
        if (!armed_ || !armed_ops()) return 0;
        if (retry_at_ms_ >= 0.0 && now_ms < retry_at_ms_) return 0;
        return attempt(now_ms);
    }

    // ---- the state the log and the test read -----------------------------------------------------------
    bool suppressed() const { return suppressed_; }
    bool armed() const { return armed_; }
    uint64_t allowance() const { return armed_ ? allow_ : 0; }
    uint64_t given() const { return given_; }
    uint64_t held_given() const { return held_; }
    uint64_t asks() const { return asks_; }
    uint64_t skipped_high() const { return skipped_high_; }
    uint64_t skipped_dry() const { return skipped_dry_; }
    uint64_t clears() const { return clears_; }
    uint64_t stale_clears() const { return stale_clears_; }
    uint64_t coalesced() const { return coalesced_; }
    uint64_t regrown() const { return regrown_; }
    uint64_t kv_yields() const { return kv_yields_; }
    uint64_t own_warns() const { return own_warns_; }
    double wait_ms() const { return wait_ms_; }

private:
    static bool mine(const PressureRequest& r) { return !r.host && r.where == Where::unified; }

    bool armed_ops() const { return ops_.arena_given && ops_.cap_room && ops_.regrow; }

    // No answer runs on a small Mac: macOS counts the resting arena as free, so a high share says nothing about its warn
    // (M2 Max 32 GB, 12-24: warned at 36 to 46 % in pauses, 0.4 to 1 GB swapped out while gate 1 waited).
    bool resting() const { return ops_.running && !ops_.running() && ops_.phys > 0 && ops_.phys < kSmallMac; }
    static constexpr uint64_t kSmallMac = 64000000000ull;

    // An answer runs, and answers have run long enough for the share to be honest.
    bool settled(double t) const {
        return ops_.running && ops_.running() && run_since_ms_ >= 0.0 && t - run_since_ms_ >= static_cast<double>(cfg_.settle_ms);
    }

    double now() const { return ops_.now_ms ? ops_.now_ms() : tick_ms_; }

    // A warn that lasts, or no room for the regrow's next step, the arena short of its size: the idle K/V of a conversation
    // used longest ago gives back, one at a time.  Only beside a running answer: the one chat of a single user is not put away between its own turns.
    void lasting_warn(double now_ms) {
        const int level = ops_.level ? ops_.level() : -1;
        const bool held_back = level == 0 && armed_ && short_said_;   // (no room for the next step: attempt() said so last)
        if (level != 1 && !held_back) {   // (at critical the engine's own give-way takes them, without the wait)
            if (warn_since_ms_ >= 0.0) warn_end_ms_ = now_ms;
            warn_since_ms_ = -1.0;
            return;
        }
        if (warn_since_ms_ < 0.0) {
            warn_since_ms_ = now_ms;
            if (now_ms - warn_end_ms_ > static_cast<double>(cfg_.warn_forget_ms)) warn_kv_wait_ms_ = 0.0;
            const double first = static_cast<double>(cfg_.warn_kv_ms);
            warn_kv_at_ms_ = now_ms + (warn_kv_wait_ms_ > first ? warn_kv_wait_ms_ : first);
        }
        if (now_ms < warn_kv_at_ms_ || mid_read_ || !settled(now_ms) || !ops_.kv_yield) return;
        if (!ops_.arena_given || ops_.arena_given() == 0 || !ops_.idle_kv || !ops_.idle_kv()) return;
        const double look = static_cast<double>(cfg_.warn_kv_look_ms), most = static_cast<double>(cfg_.warn_kv_look_max_ms);
        warn_kv_at_ms_ = now_ms + look;
        const uint64_t freed = ops_.kv_yield();
        if (freed == 0) return;   // (its save has not landed, or the engine is busy: the next look)
        ++kv_yields_;
        warn_kv_wait_ms_ = warn_kv_wait_ms_ <= 0.0 ? look : warn_kv_wait_ms_ * 2.0;
        if (warn_kv_wait_ms_ > most) warn_kv_wait_ms_ = most;
        warn_kv_at_ms_ = now_ms + warn_kv_wait_ms_;
        size_set_ = false;   // (the size that brought a warn was with this K/V in memory: the arena may try it again)
        log("mem.unified_warn_kv{level=" + std::to_string(level) + ",short_s=" + fmt((now_ms - warn_since_ms_) / 1000.0) +
            ",freed=" + std::to_string(freed) +
            ",arena_given=" + std::to_string(ops_.arena_given()) + ",wait_s=" + fmt(warn_kv_wait_ms_ / 1000.0) +
            ",note=memory stays short for the arena: an idle conversation's K/V gave back (saved first; it resumes from the "
            "cache or the session folder)}");
    }

    // macOS asks for memory: soon after a regrow step it is the step it answers - the next one waits, twice as long each
    // time.  Long after one, the pressure is somebody else's and the waits start over.
    void own_warn() {
        if (grew_at_ms_ < 0.0) return;
        if (now() - grew_at_ms_ > static_cast<double>(cfg_.own_warn_ms)) {
            wait_ms_ = 0.0;
        } else {
            ++own_warns_;
            if (grew_share_ >= 0.0) {
                size_set_ = true;
                size_given_ = grew_given_;
                size_share_ = grew_share_;
                size_at_ms_ = now();
                size_said_ = false;
            }
            wait_ms_ = wait_ms_ <= 0.0 ? static_cast<double>(cfg_.wait_ms) : wait_ms_ * 2.0;
            if (wait_ms_ > static_cast<double>(cfg_.wait_max_ms)) wait_ms_ = static_cast<double>(cfg_.wait_max_ms);
            hold_until_ms_ = now() + wait_ms_;
            log("mem.unified_regrow_own_warn{wait_s=" + fmt(wait_ms_ / 1000.0) +
                ",note=macOS asked right after the arena's own regrow step; the next step waits}");
        }
        grew_at_ms_ = -1.0;
    }

    double share_of(uint64_t bytes) const { return 100.0 * static_cast<double>(bytes) / static_cast<double>(ops_.phys); }

    // Would the next step bring the arena back to the size at which its own step made macOS warn, with no more room than then?
    bool at_warn_size(uint64_t given0, double pct, double now_ms) {
        if (now_ms - size_at_ms_ > static_cast<double>(cfg_.size_forget_ms)) {
            size_set_ = false;
            return false;
        }
        const uint64_t next = given0 < cfg_.step_bytes ? given0 : cfg_.step_bytes;
        if (pct < 0.0 || given0 - next >= size_given_ + cfg_.step_bytes / 2) return false;   // still a step below it
        const double there = given0 > size_given_ ? pct - share_of(given0 - size_given_) : pct + share_of(size_given_ - given0);
        if (there >= size_share_ + cfg_.size_free_pct) {
            size_set_ = false;
            log("mem.unified_regrow_size_free{available_pct=" + fmt(pct) + ",then_pct=" + fmt(size_share_) +
                ",note=more memory is free than when macOS warned at this size; the arena grows on}");
            return false;
        }
        if (!size_said_)
            log("mem.unified_regrow_size{available_pct=" + fmt(pct) + ",then_pct=" + fmt(size_share_) + ",given_left=" +
                std::to_string(given0) + ",note=one more step is the size at which macOS warned; the arena stays below it}");
        size_said_ = true;
        return true;
    }

    // One regrow look: the idle K/V first when the cap leaves the arena too little, then the arena's offer.
    uint64_t attempt(double now_ms) {
        retry_at_ms_ = now_ms + static_cast<double>(cfg_.retry_ms);
        if (hold_until_ms_ >= 0.0 && now_ms < hold_until_ms_) return 0;   // (a wait after a sign or a warn of our own)
        hold_until_ms_ = -1.0;
        const uint64_t given0 = ops_.arena_given();
        const int level = ops_.level ? ops_.level() : 0;
        const bool idle = !mid_read_ && ops_.idle_kv && ops_.idle_kv();
        // the CLEAR's room spent, the arena still short: macOS's available share at gate 1's bar or above (the
        // share at which a give is skipped as needless) lets the regrow go on - the cap and the arena's own
        // pressure_regrow_fits still bound it.  Below the bar it waits, armed (no new CLEAR comes without a give).
        const bool roomy = ops_.pct && ops_.pct() >= cfg_.skip_pct;
        // (with `running` the allowance is not used: the monitor takes it from the share after a 10 s calm, often an idle
        // engine's, which counts the arena itself as available)
        const bool stepped = static_cast<bool>(ops_.running);
        const uint64_t allow = roomy || stepped ? UINT64_MAX : allow_;
        UnifiedRegrowStep st = unified_regrow_step(given0, ops_.cap_room(), allow, level, idle);
        if (given0 == 0) {
            armed_ = false;
            log("mem.unified_regrow_done{regrown=" + std::to_string(regrown_) + ",note=the arena is back at its size}");
            return 0;
        }
        if (stepped && !settled(now_ms)) {   // idle, or an answer just began: no step, no K/V asked; the next tick looks again
            step_pct_ = -1.0;
            retry_at_ms_ = -1.0;
            return 0;
        }
        if (level > 0) return 0;   // (the give side's turn; the look comes again at the next retry)
        const double pct = ops_.pct ? ops_.pct() : -1.0;
        if (step_pct_ >= 0.0 && pct >= 0.0 && ops_.phys > 0) {   // what the last step did to macOS's share, less its own bytes
            const double fell = step_pct_ - pct - 100.0 * static_cast<double>(step_grew_) / static_cast<double>(ops_.phys);
            step_pct_ = -1.0;
            if (fell > cfg_.sign_pct) {
                hold_until_ms_ = now_ms + static_cast<double>(cfg_.wait_ms);
                log("mem.unified_regrow_sign{available_pct=" + fmt(pct) + ",fell=" + fmt(fell) + ",given_left=" +
                    std::to_string(given0) + ",note=the share fell by more than the last step took; the next step waits}");
                return 0;
            }
        }
        if (stepped && warn_pct_ >= 0.0 && now_ms - warn_at_ms_ > static_cast<double>(cfg_.warn_forget_ms)) warn_pct_ = -1.0;
        if (stepped && warn_pct_ >= 0.0 && pct >= 0.0 && ops_.phys > 0) {
            const uint64_t next = given0 < cfg_.step_bytes ? given0 : cfg_.step_bytes;
            const double after = pct - 100.0 * static_cast<double>(next) / static_cast<double>(ops_.phys);
            if (after < warn_pct_ + cfg_.warn_margin_pct) {
                if (!short_said_)
                    log("mem.unified_regrow_short{available_pct=" + fmt(pct) + ",warn_pct=" + fmt(warn_pct_) + ",given_left=" +
                        std::to_string(given0) + ",note=a step would take the share to where macOS last asked; the arena stays}");
                short_said_ = true;
                return 0;
            }
        }
        short_said_ = false;
        if (stepped && size_set_ && at_warn_size(given0, pct, now_ms)) return 0;
        if (st.kv_yield && ops_.kv_yield) {
            const uint64_t freed = ops_.kv_yield();
            ++kv_yields_;
            log("mem.unified_kv_yield{freed=" + std::to_string(freed) + ",arena_given=" + std::to_string(given0) +
                ",note=an idle conversation's K/V gave back (saved first; it resumes from the cache or the session "
                "folder) so the arena regrows}");
            st = unified_regrow_step(given0, ops_.cap_room(), allow, level, false);
        }
        if (st.grow_limit == 0) return 0;
        if (cfg_.step_bytes > 0 && st.grow_limit > cfg_.step_bytes) st.grow_limit = cfg_.step_bytes;
        ops_.regrow(static_cast<size_t>(st.grow_limit));
        const uint64_t given1 = ops_.arena_given();
        const uint64_t grew = given0 > given1 ? given0 - given1 : 0;
        regrown_ += grew;
        if (grew > 0) {
            grew_at_ms_ = now_ms;
            step_pct_ = pct;
            step_grew_ = grew;
            grew_given_ = given1;
            grew_share_ = pct >= 0.0 && ops_.phys > 0 ? pct - share_of(grew) : -1.0;
            if (stepped && wait_ms_ <= 0.0 && grew_share_ >= cfg_.quick_pct) retry_at_ms_ = now_ms + static_cast<double>(cfg_.quick_ms);
        }
        allow_ = allow_ == UINT64_MAX ? allow_ : (allow_ > grew ? allow_ - grew : 0);
        if (grew > 0)
            log("mem.unified_regrow{grew=" + std::to_string(grew) + ",given_left=" + std::to_string(given1) +
                ",allow_left=" + (allow_ == UINT64_MAX ? std::string("cap") : std::to_string(allow_)) + "}");
        if (given1 == 0) {
            armed_ = false;
            spent_said_ = false;
            log("mem.unified_regrow_done{regrown=" + std::to_string(regrown_) + ",given_left=0,note=the arena is back at "
                "its size}");
        } else if (allow_ == 0 && !roomy && !stepped && !spent_said_) {
            spent_said_ = true;
            log("mem.unified_regrow_wait{regrown=" + std::to_string(regrown_) + ",given_left=" + std::to_string(given1) +
                ",note=the CLEAR's room is spent: the regrow waits, armed, for macOS's available share to reach " +
                fmt(cfg_.skip_pct) + "%}");
        }
        return grew;
    }

    static std::string fmt(double v) {
        char b[32];
        std::snprintf(b, sizeof b, "%.0f", v);
        return b;
    }

    void log(std::string_view line) const {
        if (ops_.log) {
            ops_.log(line);
        } else {
            const std::string s(line);
            std::fprintf(stderr, "%s\n", s.c_str());
        }
    }

    Ops ops_;
    Config cfg_;
    bool suppressed_ = false;   // gate 2's state: the last give freed nothing
    bool high_said_ = false;    // gate 1's skip said once per stand (the log's one-line-per-event shape)
    bool armed_ = false;        // the CLEAR armed the regrow; a give disarms it
    bool pressed_ = false;      // macOS asked and its CLEAR has not come yet
    uint64_t allow_ = 0;        // the CLEAR's room left (UINT64_MAX: the cap alone)
    bool spent_said_ = false;   // the wait line said once per armed regrow
    double retry_at_ms_ = -1.0;
    double tick_ms_ = 0.0;         // the last tick's time (now() without Ops::now_ms)
    double grew_at_ms_ = -1.0;     // the last regrow step (< 0: none a warn could still answer)
    double wait_ms_ = 0.0;         // the current wait after a warn of our own, doubled per warn
    double hold_until_ms_ = -1.0;  // no regrow step before this
    double step_pct_ = -1.0;       // the available share just before the last step
    uint64_t step_grew_ = 0;       // that step's bytes
    uint64_t own_warns_ = 0;
    uint64_t grew_given_ = 0;      // the arena's bytes still given after the last step
    double grew_share_ = -1.0;     // the share that step should have left
    bool size_set_ = false;        // a step of our own brought a warn: its size (as bytes given), share and time
    uint64_t size_given_ = 0;
    double size_share_ = -1.0;
    double size_at_ms_ = 0.0;
    bool size_said_ = false;       // the size line said once per warn
    double warn_pct_ = -1.0;       // the share when macOS last asked while an answer ran (< 0: none remembered)
    double warn_at_ms_ = 0.0;
    double run_since_ms_ = -1.0;   // since when answers run without a pause of lapse_ms (< 0: none runs)
    double ran_at_ms_ = 0.0;       // the last tick with an answer running
    bool short_said_ = false;      // the short line said once per stand
    uint64_t given_ = 0;
    uint64_t held_ = 0;   // bytes Ops::held freed
    uint64_t asks_ = 0;
    uint64_t skipped_high_ = 0;
    uint64_t skipped_dry_ = 0;
    uint64_t clears_ = 0;
    uint64_t coalesced_ = 0;
    uint64_t stale_clears_ = 0;   // CLEARs whose gives followed in the same batch: no log line (the gives are the news), counted here
    uint64_t regrown_ = 0;
    uint64_t kv_yields_ = 0;
    double warn_since_ms_ = -1.0;   // since when macOS warns (< 0: it does not)
    double warn_end_ms_ = 0.0;      // when the last one ended
    double warn_kv_at_ms_ = 0.0;    // the next look for an idle conversation's K/V under that warn
    double warn_kv_wait_ms_ = 0.0;  // the wait after the last such give (0: none lately)
    bool mid_read_ = false;   // between two chunks of a prompt read (set_mid_read)
};

}  // namespace saguaro::mem