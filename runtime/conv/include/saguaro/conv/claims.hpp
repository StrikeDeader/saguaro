// runtime/conv/include/saguaro/conv/claims.hpp - the conversation claim book (SPEC MEM-6, CTX-1,
// CTX-2, SCHED-3; ARCH 5.4; D-001).  PLAN-p3-claims-lib item 1 (1.4 P3 items 1, 14).
//
// Header-only and pure (ARCH 0's library rule; P3-BREAKDOWN Q3's ledger-lib pattern): no allocator,
// no device, no GPU - P3's grow path (slot_admit_fit / slot_grow_or_end) calls it and the broker
// answers its needs_room.  The claim is bookkeeping (ARCH 5.4); the backing is grown ahead by mem.
//
// There is NO memory refusal in this API (D-001: "never refuse within max_context"; CTX-1): grow
// says inside, needs_room{bytes} - the broker's job (MEM-7's give-way table) - or at_max_context,
// where the answer ends `length` (CTX-2, the ONLY end).  The only size refusal in the whole system
// is context_too_long (CTX-2 -> ERR-1 context_length_exceeded, 400).
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

#include "saguaro/config/tuning_table_generated.hpp"

namespace saguaro::conv {

// A conversation's id (the engine's conversation key; MEM-6 charges by it).
using ConvId = std::uint64_t;
// K/V positions and cell counts.
using Cells = std::int64_t;

// answer_reserve, cells, for a family - config::kAnswerReserve, compiled per family (D-001:
// "answer_reserve 32K, compiled per family"; ARCH 17's eight families).  Never a setting: the only
// way in is the table.  An unknown family is a wiring error, not a memory outcome.
inline Cells answer_reserve_cells(std::string_view family) {
  for (const config::FamilyAnswerReserve& row : config::kAnswerReserve) {
    if (family == row.family) return row.cells;
  }
  throw std::invalid_argument("saguaro::conv: unknown family '" + std::string(family) +
                              "' - not in config::kAnswerReserve");
}

// grow()'s outcome.  Exactly three, and there is no refusal among them (MEM-6, D-001): the tests
// pin it (claims_test.cpp's outcome switch fails to compile on a fourth enumerator).
enum class GrowOutcome {
  kInside,        // the position is inside the claim: growth always succeeds (MEM-6)
  kNeedsRoom,     // the pool cannot back the next step: the broker's job (MEM-7's table)
  kAtMaxContext,  // the claim is at max_context: the answer ends `length` (CTX-2, the ONLY end)
};

struct GrowResult {
  GrowOutcome outcome;
  Cells claim_cells;   // the conversation's claim after the call
  Cells need_bytes;    // kNeedsRoom only: bytes the broker must free (MEM-7 ranks 1-7)
};

// The only size refusal (CTX-2): prompt + 1 > max_context -> ContextTooLong / ERR-1 (400).  The
// engine asks this before admit; nothing else in the system refuses a request for size.
inline bool context_too_long(Cells prompt, Cells max_context) {
  return prompt + 1 > max_context;
}

// The claim book: one conversation, charged once (MEM-6: "A conversation's K/V is charged once:
// to the conversation").  `pool_cells` is the pool's capacity in cells (the backing memory the
// claims book against); `bytes_per_cell` converts a claim to the bytes the broker works in;
// `family` picks the compiled answer_reserve from config::kAnswerReserve (never a setting).
class ClaimBook {
 public:
  ClaimBook(Cells pool_cells, Cells bytes_per_cell, std::string family)
      : pool_cells_(pool_cells),
        bytes_per_cell_(bytes_per_cell),
        reserve_(answer_reserve_cells(family)),
        family_(std::move(family)) {
    if (pool_cells < 0) throw std::invalid_argument("saguaro::conv: pool_cells must be >= 0");
    if (bytes_per_cell <= 0) throw std::invalid_argument("saguaro::conv: bytes_per_cell must be > 0");
  }

  // Admission (SCHED-3): the claim is min(max_context, prompt + min(max_new, answer_reserve))
  // cells (MEM-6; ARCH 5.4).  It never exceeds max_context and never refuses: when the pool cannot
  // back it the engine queues (SCHED-3: "never refused, it waits") - this book only books.  A
  // conversation is charged once: re-admitting the same key (a resume, a continuation) replaces
  // its claim and charges the difference, never a second copy (MEM-6).
  Cells admit(ConvId conv, Cells prompt, Cells max_new, Cells max_context) {
    if (prompt < 0 || max_new < 0 || max_context < 0) {
      throw std::invalid_argument("saguaro::conv: admit takes prompt/max_new/max_context >= 0");
    }
    const Cells claim = std::min(max_context, prompt + std::min(max_new, reserve_));
    const auto it = entries_.find(conv);
    if (it == entries_.end()) {
      entries_.emplace(conv, Entry{claim, max_context});
      charged_cells_ += claim;
    } else {
      charged_cells_ += claim - it->second.claim_cells;
      it->second = Entry{claim, max_context};
    }
    return claim;
  }

  // One decoding step's growth check, called with the conversation's current position (ARCH 5.4:
  // the step's growth check only compares - the backing is grown ahead by mem).
  //   pos <  claim          -> kInside: growth inside a claim always succeeds (MEM-6);
  //   pos >= claim, at max  -> kAtMaxContext: the answer ends `length` (CTX-2, the ONLY end);
  //   pos >= claim, room in max_context: grow by answer_reserve, capped at max_context (MEM-6) -
  //     kInside when the pool backs it, kNeedsRoom{bytes} when it does not (the broker's job).
  // The claim never grows past max_context and never past what the pool can back.
  GrowResult grow(ConvId conv, Cells pos) {
    const auto it = entries_.find(conv);
    if (it == entries_.end()) {
      throw std::logic_error("saguaro::conv::ClaimBook::grow: conversation not admitted");
    }
    Entry& e = it->second;
    if (pos < e.claim_cells) {
      return GrowResult{GrowOutcome::kInside, e.claim_cells, 0};
    }
    if (e.claim_cells >= e.max_context) {
      return GrowResult{GrowOutcome::kAtMaxContext, e.claim_cells, 0};
    }
    const Cells target = std::min(e.max_context, e.claim_cells + reserve_);
    const Cells need = target - e.claim_cells;
    if (charged_cells_ + need <= pool_cells_) {
      charged_cells_ += need;
      e.claim_cells = target;
      return GrowResult{GrowOutcome::kInside, e.claim_cells, 0};
    }
    return GrowResult{GrowOutcome::kNeedsRoom, e.claim_cells, need * bytes_per_cell_};
  }

  // Book a growth the give-way broker has just backed (the book-after-grant API, M1).  grow() answers
  // kNeedsRoom WITHOUT moving the claim (its pool check is a prediction; the Broker is the authority on
  // the bytes); when the Broker grants them, the claim grows by answer_reserve capped at max_context -
  // exactly the step grow() would have booked had the pool shown room - so claim_of()/charged_cells()/
  // free_cells() stay true and kAtMaxContext stays reachable.  Without this a conversation that hit
  // kNeedsRoom never grew: its claim, charged_cells and free_cells went stale forever and the glue's
  // kAtMaxContext became unreachable for it (the broker's free-bytes guard and the engine's own length
  // verdict masked it at runtime, but the bookkeeping - and every other conversation's admission maths
  // reading free_cells - was wrong).  The pool capacity was the Broker's call - it granted - so this
  // does not re-check pool_cells.  Idempotent at max_context (books nothing); throws on an unadmitted
  // conversation, like grow().
  Cells book_grant(ConvId conv) {
    const auto it = entries_.find(conv);
    if (it == entries_.end()) {
      throw std::logic_error("saguaro::conv::ClaimBook::book_grant: conversation not admitted");
    }
    Entry& e = it->second;
    if (e.claim_cells >= e.max_context) return e.claim_cells;
    const Cells target = std::min(e.max_context, e.claim_cells + reserve_);
    charged_cells_ += target - e.claim_cells;
    e.claim_cells = target;
    return e.claim_cells;
  }

  // Release on IDLE or PAUSED (SCHED-3: a conversation keeps its row from admission to IDLE or
  // PAUSED; the claim leaves with the row's owner): the claim's cells return to the pool in full.
  // Idempotent - releasing a conversation the book does not hold is a no-op.
  void release(ConvId conv) {
    const auto it = entries_.find(conv);
    if (it == entries_.end()) return;
    charged_cells_ -= it->second.claim_cells;
    entries_.erase(it);
  }

  // Bookkeeping views (the engine's logs and /metrics read them; OBS-1 keeps them off the page).
  Cells charged_cells() const { return charged_cells_; }
  Cells charged_bytes() const { return charged_cells_ * bytes_per_cell_; }
  Cells free_cells() const { return pool_cells_ - charged_cells_; }
  Cells pool_cells() const { return pool_cells_; }
  Cells reserve() const { return reserve_; }  // answer_reserve, cells (D-001)
  const std::string& family() const { return family_; }
  bool admitted(ConvId conv) const { return entries_.find(conv) != entries_.end(); }
  Cells claim_of(ConvId conv) const {
    const auto it = entries_.find(conv);
    if (it == entries_.end()) {
      throw std::logic_error("saguaro::conv::ClaimBook::claim_of: conversation not admitted");
    }
    return it->second.claim_cells;
  }

 private:
  struct Entry {
    Cells claim_cells;
    Cells max_context;
  };

  Cells pool_cells_;
  Cells bytes_per_cell_;
  Cells reserve_;  // config::kAnswerReserve for the family, compiled (D-001)
  std::string family_;
  std::unordered_map<ConvId, Entry> entries_;
  Cells charged_cells_ = 0;
};

}  // namespace saguaro::conv