// src/ds4/ds4_broker.hpp - the DS4 engine's Broker driver (PLAN-p7-ds4-port-3 steps 2-3; the
// governance layer ref/BLOCKED.md names: DESIGN-p7-ds4 pieces 3-5 and 10).  The engine's give-way
// sources (the elastic pool's conversations and expert tails) become the compiled table's Evictables,
// one ClaimBook carries each conversation's claim, and the Broker - the one give-way mechanism
// (runtime/mem) - answers the engine's growth asks through the table's ranks instead of the pool's
// own el_room loop.  ds4_elastic.hpp stays the default (SAGUARO_DS4_BROKER, off unless set); this
// header is the driver the switch seats in the serve loop's scheduling thread.
//
// Threading (broker.hpp:13-14's contract, ARCH 2.1): ONE thread calls the driver - the serve loop's
// own.  The only cross-thread piece is the Broker's growth queue (post_growth from a reader's
// thread; pump_growth here at a quiet point).  The driver never reads the engine's books directly:
// every number it works with comes through GovHooks, which the seat wires to the serve loop's state
// (the pool's books, the seq_* clocks) and to the engine's own give hooks (el_release's shape).
//
// The decisions (D-001/CTX-1: there is NO memory refusal in the system):
//   - claims at admission (piece 4, SCHED-3): the claim is booked (MEM-6) and the broker grows the
//     immediate backing; the claim never exceeds max_context and never refuses - when the pool
//     cannot back it the engine queues (today's el_room wait shape).
//   - grow inside the claim (piece 3, ARCH 5.4): ClaimBook::grow at the step boundary; kNeedsRoom
//     goes to the Broker's table walk (MEM-7); a granted growth books by book_grant (M1).
//   - the victim order is the compiled table's (MEM-7, D-002): ranks read from
//     config::kGiveWayOrder by id, never retyped; the recent_s split is config::kRecentS.
//   - give-back at quiet points (piece 5): the idle conversations' surplus through Broker::settle
//     (the same walk), the pool's tail surplus back to the experts with the compiled band
//     (kSettleHysteresisBytes - DESIGN-p7-ds4.md:260's verdict on ELASTIC_HYST_MB), then regrow's
//     offer (D-008: K/V first, then experts).
#pragma once

#include "saguaro/conv/claims.hpp"
#include "saguaro/mem/broker.hpp"
#include "saguaro/mem/evictable.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace maya::ds4 {

// The driver's verdict on one conversation's growth ask (the QFN GrowDecision's shape; there is no
// refusal - D-001/CTX-1):
//   kBacked        - the bytes are free on the slot (the pool's free list); the engine backs.
//   kWait          - the table ran out and no loan holds the shortfall: the request waits for a
//                    running one to end (the engine's el_wait shape; SCHED-3 "never refused, it
//                    waits"), never a refusal.
//   kWaitVision    - an in-flight vision loan holds what is missing (MEM-5's one exception, D-031).
//   kAtMaxContext  - the claim reached max_context: the answer ends `length` (CTX-2, the ONLY end).
enum class GovDecision : uint8_t { kBacked, kWait, kWaitVision, kAtMaxContext };

// One card's growth target: the bytes the conversation needs backed on card `dev`.
struct GovTarget {
    int dev = saguaro::mem::kNoDevice;
    size_t bytes = 0;
};

// One conversation's view for the give-way (the engine's face over its serve-loop state).
struct ConvView {
    bool idle = true;      // no request running on it (MEM-5: only an idle one is a victim)
    double idle_ms = 0.0;  // ms since it went idle (0 while running)
    uint64_t used = 0;     // the use clock's value (the LRU ordering inside a rank)
};

// The engine's hooks: every number the driver works with comes from here (the engine owns the pool
// and its books; the driver owns the governance - claims, the table walk, the settle).  All hooks
// run on the driver's thread (the serve loop's - broker.hpp's contract).
struct GovHooks {
    // The Broker's free-bytes source: the pool's free granule bytes on card `dev` - the bytes that
    // back a growth without a give-way (ARCH 5.3's "free bytes first", the slot's own view).
    std::function<uint64_t(int dev)> pool_free;
    // A conversation's view (the engine's books: idle? ms idle? use clock?).
    std::function<ConvView(int conv)> conv;
    // The bytes conversation `conv` holds on card `dev` (a victim's releasable; 0: none there).
    std::function<size_t(int conv, int dev)> conv_held;
    // Release a conversation's backing whole (the engine's el_release shape: set aside, slot note,
    // seq_release - every card's granules back to the pool); returns the bytes given back.  A
    // conversation spans cards, so a release asked on one card's walk gives every card's share -
    // the atomic unit is the conversation, not the card.  Only an idle conversation is ever asked
    // (releasable() gates on idle; MEM-5).
    std::function<size_t(int conv)> release_conv;
    // What a card's expert tail can give right now (bytes above its floor - the engine's el_take's
    // reach), and the take itself (granules into the pool; returns the bytes taken).
    std::function<size_t(int dev)> expert_releasable;
    std::function<size_t(int dev, size_t want)> take_experts;
    // The pool's surplus bytes on card `dev` above max(budget, backed + band) - the tail give-back's
    // figure (the engine's el_give_back_surplus arithmetic, the band named by the caller:
    // kSettleHysteresisBytes, or 0 when the engine is idle).
    std::function<size_t(int dev, size_t band)> pool_surplus;
    // Give `bytes` of the pool's granules on card `dev` back to the expert tail; returns the bytes given.
    std::function<size_t(int dev, size_t bytes)> give_back_tail;
};

namespace broker_driver_detail {

// The compiled table's rank for a step id, or -1 (a wiring error: the id is not in the table).  The
// house read (engines/qfn evict_conversations.hpp's give_way_rank; unified_drain.hpp's
// unified_arena_rank) - the ranks are read from config::kGiveWayOrder, never retyped (D-002).
inline saguaro::mem::GiveRank give_way_rank(std::string_view id) {
    for (const saguaro::config::GiveWayStep& s : saguaro::config::kGiveWayOrder)
        if (id == s.id) return static_cast<saguaro::mem::GiveRank>(s.rank);
    return -1;
}

// One conversation as a victim (MEM-7's idle ranks): idle longer than config::kRecentS is
// idle_vram_old (3), a recent turn's is idle_vram_recent (6 - an agent between tool calls).  A
// RUNNING conversation offers nothing (releasable 0): an active conversation's K/V outranks every
// evictable (MEM-5) - it is never a victim while its request runs.  The cost is the ms since idle,
// negated: ascending cost inside a rank asks the longest-idle first (the LRU order; cost breaks
// ties inside a rank only, MEM-7).
class ConvEvictable : public saguaro::mem::Evictable {
public:
    // `admitting`: the driver's in-flight admission's conversation (or null).  The conversation
    // being admitted is never its own victim (F-A: the default path's k != s at el_idle_victim,
    // ds4_main.cpp) - at the admission seat the requester is idle (seq_rid is set after the seat)
    // and holds the reusable state that chose it, so the idle gate alone would let the walk
    // release it to satisfy its own growth.
    ConvEvictable(int conv, const GovHooks& hooks, const int* admitting)
        : conv_(conv), hooks_(hooks), admitting_(admitting) {}

    saguaro::mem::Owner owner() const override { return saguaro::mem::Owner::kv; }
    saguaro::mem::GiveRank rank() const override {
        const ConvView v = hooks_.conv(conv_);
        const double recent_ms = saguaro::config::kRecentS * 1000.0;
        return v.idle_ms > recent_ms ? rank_old_ : rank_recent_;
    }
    size_t releasable(saguaro::mem::Where, int dev) const override {
        if (admitting_ != nullptr && conv_ == *admitting_) return 0;   // (F-A: never its own victim)
        const ConvView v = hooks_.conv(conv_);
        if (!v.idle) return 0;   // (MEM-5: a running conversation's K/V is not a victim)
        return hooks_.conv_held(conv_, dev);
    }
    double cost_per_byte() const override {
        const ConvView v = hooks_.conv(conv_);
        return -v.idle_ms;   // (ascending: the longest-idle first inside the rank)
    }
    size_t release(saguaro::mem::Where, int, size_t, saguaro::mem::QuietPoint) override {
        // The engine releases the conversation whole - every card's granules back to the pool (the
        // atomic unit is the conversation; `want` and the card do not split it).
        return hooks_.release_conv(conv_);
    }

private:
    int conv_;
    const GovHooks& hooks_;
    const int* admitting_;
    const saguaro::mem::GiveRank rank_old_ = give_way_rank("idle_vram_old");
    const saguaro::mem::GiveRank rank_recent_ = give_way_rank("idle_vram_recent");
};

// The expert tail as a victim (MEM-7 rank 7, expert_vram_cache): the takeable bytes on a card
// (above its floor - the engine's el_take's reach), the release taking them into the pool.  The
// cost stays 0.0: the engine's own order inside the rank (coldest first) is the hook's, and the
// driver asks through the same hook the legacy take uses.
class ExpertEvictable : public saguaro::mem::Evictable {
public:
    explicit ExpertEvictable(const GovHooks& hooks) : hooks_(hooks) {}

    saguaro::mem::Owner owner() const override { return saguaro::mem::Owner::experts; }
    saguaro::mem::GiveRank rank() const override { return rank_; }
    size_t releasable(saguaro::mem::Where, int dev) const override { return hooks_.expert_releasable(dev); }
    double cost_per_byte() const override { return 0.0; }
    size_t release(saguaro::mem::Where, int dev, size_t want, saguaro::mem::QuietPoint) override {
        return hooks_.take_experts(dev, want);
    }

private:
    const GovHooks& hooks_;
    const saguaro::mem::GiveRank rank_ = give_way_rank("expert_vram_cache");
};

}  // namespace broker_driver_detail

// The driver: one per engine, owned by the serve loop's thread.  It holds the Broker, the ClaimBook
// and the table's Evictables (one per conversation slot + one for the expert tails), and turns the
// engine's asks into the governance path's decisions.  The engine's pool (ds4_elastic.hpp) stays
// under it - the driver governs, the pool backs.
class BrokerDriver {
public:
    // `n_devs`: the pool's cards (the dev indices 0..n_devs-1); `nseqs`: the conversation slots;
    // `pool_cells`/`bytes_per_cell`: the ClaimBook's sizing (the pool's capacity in positions and
    // a position's bytes - the claim's prediction's units; the Broker is the authority on bytes,
    // claims.hpp's book_grant note).  `family` picks the compiled answer_reserve (config::
    // kAnswerReserve; "ds4").  The hooks must all be seated (a missing hook is a wiring error).
    BrokerDriver(GovHooks hooks, int n_devs, int nseqs, std::int64_t pool_cells, std::int64_t bytes_per_cell,
                 std::string family = "ds4")
        : hooks_(std::move(hooks)),
          n_devs_(n_devs),
          broker_([this](saguaro::mem::Where, int dev) {
              return dev >= 0 && dev < n_devs_ ? hooks_.pool_free(dev) : 0;
          }),
          claims_(pool_cells, bytes_per_cell, std::move(family)),
          expert_evictable_(hooks_) {
        if (n_devs <= 0) throw std::invalid_argument("maya::ds4::BrokerDriver: n_devs must be > 0");
        if (nseqs < 0) throw std::invalid_argument("maya::ds4::BrokerDriver: nseqs must be >= 0");
        if (!hooks_.pool_free || !hooks_.conv || !hooks_.conv_held || !hooks_.release_conv ||
            !hooks_.expert_releasable || !hooks_.take_experts || !hooks_.pool_surplus || !hooks_.give_back_tail) {
            throw std::invalid_argument("maya::ds4::BrokerDriver: every hook must be seated");
        }
        conv_evictables_.reserve((size_t) nseqs);
        for (int s = 0; s < nseqs; ++s) {
            conv_evictables_.push_back(std::make_unique<broker_driver_detail::ConvEvictable>(s, hooks_, &admitting_));
            broker_.add(conv_evictables_.back().get());
        }
        broker_.add(&expert_evictable_);
    }

    BrokerDriver(const BrokerDriver&) = delete;
    BrokerDriver& operator=(const BrokerDriver&) = delete;

    // ---- the decisions ---------------------------------------------------------------------------------

    // Claims at admission (piece 4, SCHED-3/MEM-6): the claim is booked - min(max_context, prompt +
    // min(max_new, answer_reserve)), the compiled reserve - and the Broker grows the immediate
    // targets' bytes (the prompt's backing is grown ahead by the growth path, ARCH 5.4; the claim
    // is book, the pool backs).  The claim never refuses: a wait is a wait (D-001/CTX-1).  The
    // caller backs the granted bytes (the engine's seq_reserve shape) and queues the request on
    // kWait.  (admit never answers kAtMaxContext: the engine's context_too_long check - CTX-2's
    // only refusal, ERR-1 - runs before admission; claims.hpp's context_too_long is the seat's own
    // question, not the driver's.)
    GovDecision admit(int conv, std::int64_t prompt, std::int64_t max_new, std::int64_t max_context,
                      const std::vector<GovTarget>& targets) {
        if (prompt < 0 || max_new < 0 || max_context < 0) {
            throw std::invalid_argument("maya::ds4::BrokerDriver::admit takes prompt/max_new/max_context >= 0");
        }
        if (conv < 0 || conv >= (int) conv_evictables_.size()) {
            throw std::invalid_argument("maya::ds4::BrokerDriver::admit: conversation out of range");
        }
        claims_.admit((saguaro::conv::Cells) conv, prompt, max_new, max_context);
        // (F-A: the admitting conversation is never its own victim - the default path's k != s at
        //  el_idle_victim: `best` holds the reusable state that chose it and is idle here (the
        //  engine sets seq_rid after the seat), so the walk must skip it or its own admission
        //  would release its prefix-reuse backing back to the pool.)
        admitting_ = conv;
        // (NIT-3: the guard resets on scope exit, so a throwing hook cannot leave the conversation
        //  excluded from later walks; the reset rides the stack, not the return path)
        struct AdmissionGuard {
            int* admitting;
            ~AdmissionGuard() { *admitting = -1; }
        } admission_guard{&admitting_};
        const GovDecision d = grow_targets(conv, targets, /*book_grant_on_grow*/ false);
        return d;
    }

    // One decoding step's growth check (piece 3, ARCH 5.4): ClaimBook::grow at the conversation's
    // position - inside the claim, growth always succeeds (MEM-6); at max_context the answer ends
    // `length` (CTX-2, the ONLY end); kNeedsRoom goes to the Broker's table walk (MEM-7), and a
    // granted growth books by book_grant (M1 - the claim grows by answer_reserve capped at
    // max_context, exactly the step grow() would have booked had the pool shown room).  The waits
    // are waits (D-001/CTX-1): kWait/kWaitVision, never a refusal.
    GovDecision grow(int conv, std::int64_t pos, const std::vector<GovTarget>& targets) {
        if (conv < 0 || conv >= (int) conv_evictables_.size()) {
            throw std::invalid_argument("maya::ds4::BrokerDriver::grow: conversation out of range");
        }
        const saguaro::conv::GrowResult g = claims_.grow((saguaro::conv::Cells) conv, pos);
        if (g.outcome == saguaro::conv::GrowOutcome::kInside) return GovDecision::kBacked;
        if (g.outcome == saguaro::conv::GrowOutcome::kAtMaxContext) return GovDecision::kAtMaxContext;
        return grow_targets(conv, targets, /*book_grant_on_grow*/ true);
    }

    // ---- the quiet points (ARCH 2.3) --------------------------------------------------------------------

    // The step loop's quiet point: answer the growth asks posted to the Broker's queue (piece 10) -
    // the reader's thread posts, this thread answers.  Returns the number of asks answered.  The
    // step loop's flag check (growth_queued()) runs before the pump when the loop wants the flag's
    // shape (an idle boundary costs one flag check).
    std::size_t quiet_point() { return broker_.pump_growth(); }

    // The reader's growth ask through the queue (piece 10): posted from any thread, answered by
    // this thread's next quiet_point().  False for a null/zero-byte ask (the Broker refuses it).
    bool post_growth(std::shared_ptr<saguaro::mem::GrowRequest> req) { return broker_.post_growth(std::move(req)); }

    // The settle at a quiet point (piece 5): the give-back, in the design's order.  `idle` is the
    // engine's state (nothing running):
    //   1. the queued growth asks (quiet_point above - the pump runs first: the give-back must not
    //      free bytes a posted ask is about to spend);
    //   2. idle only: the idle conversations' surplus through Broker::settle - the same table walk
    //      as the growth (MEM-7: one mechanism), the victim order the table gives (rank 3 before
    //      rank 6: the oldest idle give back first), for_conv=none.  The surplus is the engine's
    //      figure: the idle conversations' held bytes minus the keep_recent most recently used
    //      (the engine's own books name which conversations stand; the driver asks the table to
    //      walk them off).  A conversation spanning cards gives every card's share (the atomic
    //      unit is the conversation).
    //   3. the pool's tail surplus back to the experts (the engine's hook, the compiled band
    //      kSettleHysteresisBytes - or 0 when idle: the engine has nothing running);
    //   4. regrow's offer (D-008: the room back - K/V first, then experts).
    void settle(bool idle) {
        quiet_point();
        if (idle) {
            for (int dev = 0; dev < n_devs_; ++dev) {
                const size_t surplus = conv_surplus_bytes(dev);
                if (surplus > 0) {
                    broker_.settle(saguaro::mem::Where::device, dev, surplus,
                                   saguaro::mem::QuietPoint::decode_step_end);
                }
            }
        }
        for (int dev = 0; dev < n_devs_; ++dev) {
            const size_t band = idle ? 0 : saguaro::mem::kSettleHysteresisBytes;
            const size_t surplus = hooks_.pool_surplus(dev, band);
            if (surplus > 0) hooks_.give_back_tail(dev, surplus);
        }
        broker_.regrow();
    }

    // ---- the books (the engine's logs and checks read them) ------------------------------------------------

    saguaro::mem::Broker& broker() { return broker_; }
    const saguaro::mem::Broker& broker() const { return broker_; }
    saguaro::conv::ClaimBook& claims() { return claims_; }
    const saguaro::conv::ClaimBook& claims() const { return claims_; }
    int n_devs() const { return n_devs_; }
    int keep_recent() const { return keep_recent_; }
    // Set the settle's keep_recent (the engine's ELASTIC_KEEP's figure: the most recently used idle
    // conversations keep their backing; the rest give back at the idle settle).  Default 2 - the
    // engine's own default (PLAN's "debug hold" knob stays the engine's; the driver's figure mirrors
    // it, never an env of its own).
    void set_keep_recent(int n) { keep_recent_ = n < 0 ? 0 : n; }

private:
    // The idle conversations' surplus bytes on card `dev`: the held bytes of the idle conversations
    // past the keep_recent most recently used (the use clock's order - the engine's LRU), summed
    // per card.  The engine's books name the set; the Broker's settle walk orders the release
    // (rank 3 before rank 6, the oldest idle first - MEM-7).
    size_t conv_surplus_bytes(int dev) const {
        std::vector<std::pair<uint64_t, int>> idle_convs;   // [use clock, slot]
        for (size_t s = 0; s < conv_evictables_.size(); ++s) {
            const ConvView v = hooks_.conv((int) s);
            if (!v.idle) continue;
            if (hooks_.conv_held((int) s, dev) == 0) continue;
            idle_convs.emplace_back(v.used, (int) s);
        }
        if (idle_convs.empty()) return 0;
        std::sort(idle_convs.begin(), idle_convs.end(),
                  [](const std::pair<uint64_t, int>& a, const std::pair<uint64_t, int>& b) {
                      // most recently used first; equal clocks break by slot id ascending - a total
                      // order, so the keep set is reproducible (NIT-3: std::sort is not stable, and
                      // tied clocks - several never-used conversations - would otherwise leave which
                      // conversations fall past keep_recent unspecified and run to run varying)
                      return a.first > b.first || (a.first == b.first && a.second < b.second);
                  });
        size_t surplus = 0;
        for (size_t i = (size_t) keep_recent_; i < idle_convs.size(); ++i) {
            surplus += hooks_.conv_held(idle_convs[i].second, dev);
        }
        return surplus;
    }

    // The Broker's table walk over the targets (the bytes a growth needs per card): each target's
    // bytes through broker.grow (free first, then the ranks - MEM-7).  The waits combine: an
    // in-flight vision loan holding what is missing on any card stands over the rest (wait_vision -
    // the growth waits for the encode, MEM-5's exception); anything else short is kWait (the
    // engine queues; SCHED-3 "never refused, it waits").  A fully granted walk books the claim
    // (book_grant, M1 - the claim grows by answer_reserve capped at max_context) when `book`: the
    // growth path's claims grow per grant; the admission path's claim is already booked at admit().
    // On a wait the claim does not move (the bytes were not granted - book_grant runs when they
    // are, at the retry that is granted).
    GovDecision grow_targets(int conv, const std::vector<GovTarget>& targets, bool book) {
        bool all_backed = true;
        bool saw_vision = false;
        for (const GovTarget& t : targets) {
            if (t.bytes == 0) continue;
            // The Broker's ConvId is the slot + 1 (the pool's kv_tag mapping, ds4_elastic.hpp: slot 0
            // is a real conversation and kNoConv is 0 - the log line would otherwise name the
            // slot-level give's "none").  The claim book's key is the slot itself.
            const saguaro::mem::GrowResult g = broker_.grow(
                (saguaro::mem::ConvId) conv + 1, saguaro::mem::Where::device, t.dev, t.bytes);
            if (g.outcome == saguaro::mem::GrowOutcome::granted) continue;
            all_backed = false;
            if (g.outcome == saguaro::mem::GrowOutcome::wait_vision) saw_vision = true;
        }
        if (saw_vision) return GovDecision::kWaitVision;
        if (all_backed) {
            // (no target carried bytes: the engine's own books show no shortfall - the claim's pool
            // check was the pessimistic one (claims.hpp's prediction note); book it to match.)
            if (book) claims_.book_grant((saguaro::conv::Cells) conv);
            return GovDecision::kBacked;
        }
        return GovDecision::kWait;
    }

    GovHooks hooks_;
    int n_devs_;
    int keep_recent_ = 2;   // (the engine's ELASTIC_KEEP default; set_keep_recent for the engine's figure)
    int admitting_ = -1;    // (F-A: admit()'s in-flight conversation - the table walk never releases it)
    saguaro::mem::Broker broker_;
    saguaro::conv::ClaimBook claims_;
    std::vector<std::unique_ptr<broker_driver_detail::ConvEvictable>> conv_evictables_;
    broker_driver_detail::ExpertEvictable expert_evictable_;
};

}  // namespace maya::ds4