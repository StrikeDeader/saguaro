// engines/qfn/src/program/grow_path.hpp - p3-grow-path (PLAN-migration P3 items 1, 2, 3; wave C):
// the GLUE between the conversation claim book (runtime/conv, saguaro::conv::ClaimBook), the
// give-way broker (runtime/mem, saguaro::mem::Broker over the compiled table config::kGiveWayOrder)
// and the engine's slot-fit region - so admission and growth run through ONE mechanism (ref/ARCH-
// saguaro.md 5.3 + 5.4; SPEC MEM-5, MEM-6, MEM-7, SCHED-3, CTX-1, CTX-2; DECISIONS D-001, D-002).
//
// WHY A LIBRARY, NOT MORE LAMBDAS IN main().  PLAN P3 item 14: the memory pieces are libraries and
// main() only calls them.  The decision a grow/admit lands on - back the slot, WAIT for memory, WAIT
// for the vision encode, or end `length` at max_context - is the part that must be right (CTX-1: a
// running answer is never ended for memory; CTX-2: `length` is the ONLY end, for max_context alone).
// It lives here, pure and injectable, so the CPU test drives it with fake evictables (order, wait
// instead of end, claim growth) exactly as the evict_experts / evict_conversations adapters do;
// generate.cpp's slot_admit_fit / slot_grow_or_end become thin calls into it.
//
// There is NO memory refusal in this API (D-001 "never refuse within max_context"; CTX-1): a
// shortfall the table cannot serve WAITS (kWaitMemory / kWaitVision), it never ends the answer.  The
// only end is kAtMaxContext (CTX-2).  The pause that ends a wait for good (a lower-rank pause, the
// deadlock break, SCHED-9/9a) is p3-pause-engine's; until it lands the engine holds the slot and
// retries at the next settle (slot_grow_or_end's return 2, step 1).
#pragma once

#include "saguaro/conv/claims.hpp"     // saguaro::conv::ClaimBook, GrowOutcome, GrowResult, Cells, ConvId
#include "saguaro/mem/broker.hpp"      // saguaro::mem::Broker, GrowOutcome, GrowResult, Evictable, Where, QuietPoint
#include "saguaro/mem/evictable.hpp"   // saguaro::mem::Evictable, GiveRank, Owner
#include "saguaro/mem/mem_worker.hpp"  // saguaro::mem::PregrowGate, GrowthCheck (p3-mem-thread-pregrow)

#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

namespace strata::program {

// What a grow/admit call lands on.  Exactly four, and three of them are NOT refusals (CTX-1): the
// slot is backed, or it WAITS (memory the table has not freed yet, or the vision encode), or - the
// only end - the claim is at max_context and the answer ends `length` (CTX-2).
enum class GrowDecision {
    kBacked,        // the bytes are free or the table gave them: back the slot (the engine's slot_fit)
    kWaitMemory,    // the table is exhausted and no vision loan holds the rest: WAIT (BWAIT memory), retry at the next settle
    kWaitVision,    // an in-flight vision loan holds what is missing (MEM-5's one named exception): WAIT (BWAIT vision)
    kAtMaxContext,  // the claim is at max_context: the answer ends `length` (CTX-2 - the ONLY end)
};

// One place the broker is asked to free bytes: a card's device slot or the host.  Admission grows
// the broker for the claim's bytes "per card and host" (PLAN step 2), so the engine hands a list of
// these; the broker walks each through the table's ranks 1..7 (MEM-7).
struct GrowTarget {
    saguaro::mem::Where where = saguaro::mem::Where::device;
    int dev = saguaro::mem::kNoDevice;
    size_t bytes = 0;
};

// A function-adapter Evictable: the broker's ranked face over an injected releasable/release pair.
// The give-way table's conversation steps (MEM-7 (1) saved_ram_copies, (3) idle_vram_old, (6)
// idle_vram_recent) are the engine's reclamation lambdas' (ram_reclaim / vram_reclaim / the admit
// drop loop), deeply bound to the serve loop's state - so this adapter carries the broker's face of
// them and the engine wires the two hooks to its real bytes (the reclaim, and what is releasable now,
// measured around it).  owner/rank/cost are the table's (the rank read from config::kGiveWayOrder by
// the caller, never retyped - D-002).  A CPU test wires the hooks to fakes; the broker's walk, the
// order and the wait-instead-of-end decision are then pinned off-card.
class HookEvictable : public saguaro::mem::Evictable {
public:
    using ReleasableFn = std::function<size_t(saguaro::mem::Where, int)>;
    using ReleaseFn = std::function<size_t(saguaro::mem::Where, int, size_t, saguaro::mem::QuietPoint)>;

    HookEvictable(saguaro::mem::Owner owner, saguaro::mem::GiveRank rank, double cost_per_byte,
                  ReleasableFn releasable, ReleaseFn release)
        : owner_(owner), rank_(rank), cost_(cost_per_byte),
          releasable_(std::move(releasable)), release_(std::move(release)) {}

    saguaro::mem::Owner owner() const override { return owner_; }
    saguaro::mem::GiveRank rank() const override { return rank_; }
    size_t releasable(saguaro::mem::Where where, int dev) const override {
        return releasable_ ? releasable_(where, dev) : 0;
    }
    double cost_per_byte() const override { return cost_; }
    size_t release(saguaro::mem::Where where, int dev, size_t want, saguaro::mem::QuietPoint quiet) override {
        return release_ ? release_(where, dev, want, quiet) : 0;
    }

private:
    saguaro::mem::Owner owner_;
    saguaro::mem::GiveRank rank_;
    double cost_;
    ReleasableFn releasable_;
    ReleaseFn release_;
};

// The glue: one conversation claim book + the give-way broker + the per-call decision.  Owned by the
// engine's serve loop (one instance beside the slots); the broker it holds carries the registered
// Evictables (experts, conversations, PLE, page cache - the engine adds them).  Pure bookkeeping: no
// device, no engine state beyond what the caller hands in, so the CPU test drives it whole.
class GrowPath {
public:
    GrowPath(saguaro::conv::ClaimBook& claims, saguaro::mem::Broker& broker)
        : claims_(claims), broker_(broker) {}

    // ---- admission (SCHED-3, MEM-6; PLAN step 2) ------------------------------------------------------
    // Claim the conversation (min(max_context, prompt + min(max_new, answer_reserve)) cells, MEM-6),
    // then grow the broker for the claim's bytes - one GrowTarget per card's device slot and the host.
    // The broker walks free -> ranks 1..7 for each (MEM-7).  The decision: every target granted ->
    // kBacked (the engine backs the slot); any wait_vision -> kWaitVision; any needs_pause ->
    // kWaitMemory (the table is exhausted: the admission WAITS - BWAIT - and retries; the pause is
    // p3-pause-engine's).  Never a refusal (CTX-1): the claim books, the shortfall waits.
    GrowDecision admit(saguaro::conv::ConvId conv, saguaro::conv::Cells prompt, saguaro::conv::Cells max_new, saguaro::conv::Cells max_context,
                       const std::vector<GrowTarget>& targets) {
        claims_.admit(conv, prompt, max_new, max_context);
        return grow_targets(conv, targets);
    }

    // ---- one decoding step's growth (ARCH 5.4; PLAN step 3) -------------------------------------------
    // ClaimBook::grow at the step boundary.  Inside the claim -> kBacked (nothing waits, MEM-6: growth
    // inside a claim always succeeds).  At max_context -> kAtMaxContext (the answer ends `length`,
    // CTX-2 - the only end).  Beyond it -> the SAME broker call for the bytes the claim needs, on the
    // slot that is short (where, dev); the broker walks free -> ranks 1..7.  Never a refusal (CTX-1).
    GrowDecision grow(saguaro::conv::ConvId conv, saguaro::conv::Cells pos, saguaro::mem::Where where, int dev) {
        const saguaro::conv::GrowResult g = claims_.grow(conv, pos);
        if (g.outcome == saguaro::conv::GrowOutcome::kInside) return GrowDecision::kBacked;
        if (g.outcome == saguaro::conv::GrowOutcome::kAtMaxContext) return GrowDecision::kAtMaxContext;
        // kNeedsRoom: the claim wants `need_bytes` more backed; the broker frees them on (where, dev).
        const saguaro::mem::GrowResult r = broker_.grow(conv, where, dev, static_cast<size_t>(g.need_bytes));
        if (r.outcome == saguaro::mem::GrowOutcome::granted) {
            // M1: the broker backed the bytes - BOOK the growth (ClaimBook::book_grant) so the claim,
            // charged_cells and free_cells stay true and kAtMaxContext stays reachable.  Without it the
            // grown claim was never booked: a conversation that hit kNeedsRoom never grew and its
            // bookkeeping went stale forever (the broker's free-bytes guard masked it at runtime).
            claims_.book_grant(conv);
            return GrowDecision::kBacked;
        }
        return map_broker(r);
    }

    // The claim book and the broker, for the engine's logging (the claim per admission, PLAN step 4)
    // and its own views.
    saguaro::conv::ClaimBook& claims() { return claims_; }
    const saguaro::conv::ClaimBook& claims() const { return claims_; }
    saguaro::mem::Broker& broker() { return broker_; }
    const saguaro::mem::Broker& broker() const { return broker_; }

    // ---- the step's per-row growth (ARCH 2.2; p3-mem-thread-pregrow item 2) ------------------------------
    // The slot-fit region's growth check, per row, exactly as ARCH 2.2's step loop states it:
    //   ensure growth -> pos + window <= backed_hi ?  else wait on the pre-grow (counted)
    //   pre-grow      -> backed_hi - pos < 4096 cells ? post a back job to `mem` (off the step)
    //
    // This is the OTHER half of a step's growth: GrowPath::grow above decides whether the CLAIM may
    // grow (ClaimBook + the broker's give-way), this decides whether the BACKING reaches the row and
    // tells the `mem` thread to put more ahead of it.  The step's own cost is the two compares and,
    // under the watermark, one post (ARCH 2.4: "<= 0.2 us per row") - it never maps, never registers
    // and never takes the Ledger's lock: the backing is the worker's (runtime/mem/mem_worker.hpp).
    //
    // `backed_hi` is the caller's figure - how far the backing reaches for this row, in cells (the
    // engine reads it from the slot's backed cells / the arena's registered prefix).  The gate only
    // compares against it.  A null worker (the default until the engine attaches one) makes this a
    // pure compare: the step backs on itself as today, and the stall figure still counts.
    saguaro::mem::GrowthCheck growth(saguaro::conv::ConvId conv, saguaro::mem::Where where, int dev,
                                     saguaro::conv::Cells pos, saguaro::conv::Cells window,
                                     saguaro::conv::Cells backed_hi) {
        return pregrow_.check(conv, where, dev, pos, window, backed_hi);
    }

    // The gate itself: the engine attaches its MemWorker (set_worker), sets the watermark and reads
    // saguaro_grow_stall_total from it.
    saguaro::mem::PregrowGate& pregrow() { return pregrow_; }
    const saguaro::mem::PregrowGate& pregrow() const { return pregrow_; }

private:
    // Grow the broker for every target and combine: any wait_vision wins (MEM-5's exception is the
    // sharper wait), else any needs_pause is a memory wait, else every target is backed.
    GrowDecision grow_targets(saguaro::conv::ConvId conv, const std::vector<GrowTarget>& targets) {
        GrowDecision worst = GrowDecision::kBacked;
        for (const GrowTarget& t : targets) {
            const saguaro::mem::GrowResult r = broker_.grow(conv, t.where, t.dev, t.bytes);
            if (r.outcome == saguaro::mem::GrowOutcome::wait_vision) return GrowDecision::kWaitVision;
            if (r.outcome == saguaro::mem::GrowOutcome::needs_pause) worst = GrowDecision::kWaitMemory;
        }
        return worst;
    }

    static GrowDecision map_broker(const saguaro::mem::GrowResult& r) {
        if (r.outcome == saguaro::mem::GrowOutcome::granted) return GrowDecision::kBacked;
        if (r.outcome == saguaro::mem::GrowOutcome::wait_vision) return GrowDecision::kWaitVision;
        return GrowDecision::kWaitMemory;   // needs_pause: the table is exhausted, the slot waits
    }

    saguaro::conv::ClaimBook& claims_;
    saguaro::mem::Broker& broker_;
    saguaro::mem::PregrowGate pregrow_;   // the step's per-row backing check (null worker until attached)
};

}  // namespace strata::program