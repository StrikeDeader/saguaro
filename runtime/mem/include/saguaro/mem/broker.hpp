// runtime/mem/broker.hpp - the Broker (p3-broker-lib, ref/ARCH-saguaro.md 5.3 + 5.8;
// SPEC MEM-5, MEM-7, MEM-9, MEM-12; D-002, D-008, D-031).
//
// The one give-way mechanism, as a library: grow() frees bytes first, then gives through the
// compiled table's ranks 1..7 in order (config::kGiveWayOrder, read - never retyped; cost breaks
// ties inside a rank only, MEM-7); external_pressure() walks the same table for foreign pressure
// (MEM-9: one mechanism); regrow() offers memory back, K/V first then experts (D-008); lend() and
// reclaim() carry the ledger loans (ARCH 5.8, MEM-12). grow() never returns "refused": a request
// is granted, waits on an active vision loan (MEM-5's one named exception, D-031) or pauses (the
// table's ranks 8/9 are the scheduler's - p3-displace-policy). One structured log line per give:
// mem.give{from_owner, bytes, for_conv, rank} on stderr, the house logger's shape.
//
// Threading (ARCH 2.1, 5.3): the Broker is owned by sched and readers ask through its queue - one
// thread calls it; there is no internal lock. The Ledger beside it is the multi-threaded piece.
#pragma once

#include "saguaro/mem/evictable.hpp"
#include "saguaro/mem/ledger.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace saguaro::mem {

using LoanId = uint64_t;
inline constexpr LoanId kNoLoan = 0;

// One ledger loan (ARCH 5.8, MEM-12): the lender's idle bytes become usable by the borrower.
// `reclaim` is the loan's reclaim phase - the quiet point (ARCH 2.3) at which it may be reclaimed;
// for the vision loan that is the encode's end (D-031). Reclaim happens at the lender's next quiet
// point and is never refused there, except the MEM-5 vision exception: a loan in flight is not
// reclaimable (note_quiet() ends the in-flight phase when the quiet point arrives).
struct Loan {
    Owner lender = Owner::other;
    Owner borrower = Owner::other;
    Where where = Where::device;
    int dev = kNoDevice;
    size_t bytes = 0;
    QuietPoint reclaim = QuietPoint::decode_step_end;
    std::string name;
};

// grow()'s three outcomes (MEM-5, MEM-7, SCHED-9). There is no "refused": a request never fails on
// memory - it is granted, waits on an active vision loan, or pauses (the scheduler's ranks 8/9).
enum class GrowOutcome : uint8_t { granted, wait_vision, needs_pause };

// grow()'s answer: the outcome, the bytes asked for, the bytes freed through the table, and what is
// still missing (0 when granted).
struct GrowResult {
    GrowOutcome outcome = GrowOutcome::granted;
    size_t want = 0;
    size_t granted = 0;
    size_t short_by = 0;
};

class Broker {
public:
    // The free-bytes source: what is free on (where, dev) right now - the Ledger's view in the
    // runtime (p3-grow-path wires it), a fake in the CPU test. grow() checks it first: free bytes
    // before any give (ARCH 5.3's "free -> table ranks 1..7 -> displacement -> break").
    using FreeBytesFn = std::function<uint64_t(Where, int)>;

    explicit Broker(FreeBytesFn free_bytes) : free_bytes_(std::move(free_bytes)) {}

    Broker(const Broker&) = delete;
    Broker& operator=(const Broker&) = delete;

    // ---- the table's holders -------------------------------------------------------------------------

    void add(Evictable* e) {
        if (e != nullptr) evictables_.push_back(e);
    }

    void remove(Evictable* e) { std::erase(evictables_, e); }

    size_t evictable_count() const { return evictables_.size(); }

    // ---- grow (MEM-5, MEM-7) --------------------------------------------------------------------------

    // Free bytes first; then the table's ranks 1..7 in order - cost breaks ties inside a rank only
    // (MEM-7), the table's order stands across ranks. The requesting conversation's own bytes need
    // no protection here: an active conversation's K/V outranks every evictable (MEM-5) because it
    // carries no table rank - only the table's steps are ever given through, and an evictable's
    // rank()/releasable() decide what it offers. When the table runs out: an active loan holding
    // what is missing means wait_vision (MEM-5's one exception - the growth waits for the encode,
    // seconds; heartbeats; the caller counts saguaro_wait_vision_total), anything else is
    // needs_pause (ranks 8/9, the scheduler's). Never "refused".
    GrowResult grow(ConvId conv, Where where, int dev, size_t bytes,
                    QuietPoint quiet = QuietPoint::decode_step_end) {
        GrowResult g;
        g.want = bytes;
        note_slot(where, dev);
        if (bytes == 0) return g;
        uint64_t free_now = free_bytes_ ? free_bytes_(where, dev) : 0;
        if (free_now >= static_cast<uint64_t>(bytes)) return g;
        size_t missing = static_cast<size_t>(bytes - free_now);
        size_t given = give_through_table(conv, where, dev, missing, quiet);
        g.granted = given;
        if (given >= missing) return g;
        size_t short_by = missing - given;
        g.short_by = short_by;
        if (in_flight_bytes(where, dev) >= short_by) {
            g.outcome = GrowOutcome::wait_vision;
            return g;
        }
        g.outcome = GrowOutcome::needs_pause;
        return g;
    }

    // ---- loans (ARCH 5.8, MEM-12) ----------------------------------------------------------------------

    // The lender's idle bytes become usable by the borrower; the loan is in flight from here.
    LoanId lend(Loan loan) {
        if (loan.bytes == 0 || !owner_valid(loan.lender) || !owner_valid(loan.borrower) ||
            loan.lender == loan.borrower) {
            return kNoLoan;
        }
        note_slot(loan.where, loan.dev);
        LoanId id = next_loan_++;
        loans_.emplace(id, LoanState{std::move(loan), true, false});
        ++queued_;
        return id;
    }

    // The lender's quiet point arrived (ARCH 2.3): loans on this slot whose reclaim phase is `point`
    // leave the in-flight phase - reclaimable from now on (MEM-12). Until then a loan in flight is
    // not reclaimable, and grow() never counts or gives its bytes (the MEM-5 vision exception is
    // this rule's named case: during an encode the loan stays in flight and a K/V growth waits).
    void note_quiet(QuietPoint point, Where where, int dev) {
        for (auto& [id, st] : loans_) {
            if (!st.in_flight || st.reclaimed) continue;
            if (st.loan.where != where || st.loan.dev != dev) continue;
            if (st.loan.reclaim == point) st.in_flight = false;
        }
    }

    // At the lender's quiet point (ARCH 5.8): the borrower's Evictable::release is called first -
    // the borrower gives back what it took before the bytes return to the lender. False for an
    // unknown, already-reclaimed or still in-flight loan (a loan in flight is not reclaimable).
    bool reclaim(LoanId id) {
        auto it = loans_.find(id);
        if (it == loans_.end() || it->second.reclaimed || it->second.in_flight) return false;
        LoanState& st = it->second;
        for (Evictable* e : evictables_) {
            if (e->owner() == st.loan.borrower) {
                e->release(st.loan.where, st.loan.dev, st.loan.bytes, st.loan.reclaim);
                break;
            }
        }
        st.reclaimed = true;
        if (queued_ > 0) --queued_;
        return true;
    }

    bool loan_in_flight(LoanId id) const {
        auto it = loans_.find(id);
        return it != loans_.end() && it->second.in_flight && !it->second.reclaimed;
    }

    // The step loop's one flag check (ARCH 2.2: "quiet-point work -> only if a queued
    // release/reclaim/remap exists (2.3); flag check otherwise"; ARCH 2.3: "an idle boundary costs
    // one flag check").  Queued work is a loan that has not been reclaimed yet; the counter is
    // maintained by lend() and reclaim(), so the check is one integer compare - no lock, no scan, no
    // allocation (PERF-9's steady-state path, measured by tests/perf/step_overhead.cpp).
    bool has_queued() const { return queued_ > 0; }

    // ---- foreign pressure and regrow (MEM-9, D-008) ----------------------------------------------------

    // Foreign pressure (shared mode, MEM-9) uses the same table - one mechanism. The pressure
    // thread (p3-foreign-pressure) calls this with everything it wants to give back; on mortar the
    // game wins. The broker gives through ranks 1..7 and never refuses. Returns the bytes given.
    size_t external_pressure(Where where, int dev, size_t want) {
        note_slot(where, dev);
        return give_through_table(kNoConv, where, dev, want, QuietPoint::decode_step_end);
    }

    // When memory returns, regrowth is automatic (MEM-9): K/V first, then experts (D-008). Each
    // slot the broker has seen is offered its current free bytes to the K/V evictables first, then
    // the expert ones; a slot with no room is not offered. Other owners are not offered - the
    // decision names K/V and experts only.
    void regrow() {
        for (const auto& [where, dev] : slots_) {
            uint64_t room = free_bytes_ ? free_bytes_(where, dev) : 0;
            if (room == 0) continue;
            size_t room_sz = static_cast<size_t>(room);
            for (Evictable* e : evictables_) {
                if (e->owner() == Owner::kv) e->offer(where, dev, room_sz);
            }
            for (Evictable* e : evictables_) {
                if (e->owner() == Owner::experts) e->offer(where, dev, room_sz);
            }
        }
    }

    // ---- the one log line per give (MEM-7, ARCH 5.3) ---------------------------------------------------

    // mem.give{from_owner, bytes, for_conv, rank} - one line per give, on stderr, the house
    // logger's shape. The test swaps the sink to capture the lines; for_conv is "none" when the
    // give is for a foreign process (external_pressure).
    void set_log_sink(std::function<void(std::string_view)> sink) { log_sink_ = std::move(sink); }

private:
    struct LoanState {
        Loan loan;
        bool in_flight = false;
        bool reclaimed = false;
    };

    // The slots the broker has seen (grow / external_pressure / lend), deduplicated - regrow()
    // offers its room per slot.
    void note_slot(Where where, int dev) {
        for (const auto& s : slots_) {
            if (s.first == where && s.second == dev) return;
        }
        slots_.emplace_back(where, dev);
    }

    // The table walk (MEM-7): ranks 1..7 in the table's order; inside a rank the cheapest cost
    // first (cost breaks ties inside a rank only). Returns the bytes given.
    size_t give_through_table(ConvId conv, Where where, int dev, size_t want, QuietPoint quiet) {
        size_t remaining = want;
        size_t given_total = 0;
        for (size_t i = 0; i < kGiveWaySteps && remaining > 0; ++i) {
            const config::GiveWayStep& step = config::kGiveWayOrder[i];
            if (step.rank < kBrokerFirstRank) continue;
            if (step.rank > kBrokerLastRank) break;   // ranks 8/9 pause rather than give (D-030)
            std::vector<Evictable*> rank_holders;
            for (Evictable* e : evictables_) {
                if (e->rank() == step.rank && e->releasable(where, dev) > 0) rank_holders.push_back(e);
            }
            std::stable_sort(rank_holders.begin(), rank_holders.end(),
                             [](const Evictable* a, const Evictable* b) {
                                 return a->cost_per_byte() < b->cost_per_byte();
                             });
            for (Evictable* e : rank_holders) {
                size_t got = e->release(where, dev, remaining, quiet);
                size_t take = got < remaining ? got : remaining;
                remaining -= take;
                given_total += take;
                if (take > 0) log_give(e->owner(), take, conv, step.rank);
                if (remaining == 0) break;
            }
        }
        return given_total;
    }

    // Bytes held by loans in flight on one slot - they are the bytes grow() must not count or give.
    size_t in_flight_bytes(Where where, int dev) const {
        size_t n = 0;
        for (const auto& [id, st] : loans_) {
            if (!st.in_flight || st.reclaimed) continue;
            if (st.loan.where == where && st.loan.dev == dev) n += st.loan.bytes;
        }
        return n;
    }

    void log_give(Owner owner, size_t bytes, ConvId conv, int rank) {
        std::string line = "mem.give{from_owner=";
        line += owner_name(owner);
        line += ",bytes=";
        line += std::to_string(bytes);
        line += ",for_conv=";
        line += conv == kNoConv ? "none" : std::to_string(conv);
        line += ",rank=";
        line += std::to_string(rank);
        line += "}";
        if (log_sink_) {
            log_sink_(line);
        } else {
            std::fprintf(stderr, "%s\n", line.c_str());
        }
    }

    FreeBytesFn free_bytes_;
    std::vector<Evictable*> evictables_;
    std::vector<std::pair<Where, int>> slots_;
    std::map<LoanId, LoanState> loans_;
    LoanId next_loan_ = 1;
    size_t queued_ = 0;  // loans not reclaimed yet - has_queued()'s one integer
    std::function<void(std::string_view)> log_sink_;
};

}  // namespace saguaro::mem