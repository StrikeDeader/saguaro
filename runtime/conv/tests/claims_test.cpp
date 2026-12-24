// @rule CTX-1
// @rule CTX-2
// @rule MEM-6
// runtime/conv/tests/claims_test.cpp - the conversation claim book's pins (PLAN-p3-claims-lib item
// 2; 1.4 P3 items 1, 14).  Property tests over random prompt/max_new/max_context sequences and the
// targeted edges, against: SPEC MEM-6 (the claim formula, growth inside a claim always succeeds,
// charged once), CTX-1 (never refused for memory), CTX-2 (context_too_long is the only size
// refusal; at_max_context is the only end), SCHED-3 (admission waits, it is not refused), D-001
// ("never refuse within max_context"; answer_reserve 32K compiled per family) and the plan's own
// list: claim never exceeds max_context, growth inside a claim always succeeds, sum of claims ==
// charged bytes, release returns all, at_max_context only at max_context - and NO refusal outcome
// exists in the API (pinned by outcome_name()'s exhaustive switch: -Wswitch fails this build the
// day a fourth enumerator appears).
// CPU only, no GPU, no engine.  Build: see CMakeLists.txt's claims_test (claims.hpp is header-only).
#include "saguaro/conv/claims.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

using namespace saguaro::conv;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
  ++checks;
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", label);
    std::exit(1);
  }
}

// The no-refusal pin (MEM-6, D-001): grow()'s outcome is exactly these three.  The switch is
// exhaustive over GrowOutcome with no default, so -Wall's -Wswitch fails the compile the day a
// fourth enumerator (a refusal, say) is added - the pin bites at build time, and the runtime
// abort() catches it on compilers that do not warn.
const char* outcome_name(GrowOutcome o) {
  switch (o) {
    case GrowOutcome::kInside: return "inside";
    case GrowOutcome::kNeedsRoom: return "needs_room";
    case GrowOutcome::kAtMaxContext: return "at_max_context";
  }
  std::fprintf(stderr, "FAIL: a fourth GrowOutcome exists - the API grew a refusal (MEM-6/D-001)\n");
  std::abort();
}

static_assert(static_cast<int>(GrowOutcome::kInside) == 0);
static_assert(static_cast<int>(GrowOutcome::kNeedsRoom) == 1);
static_assert(static_cast<int>(GrowOutcome::kAtMaxContext) == 2);

constexpr Cells kReserve = 32768;  // D-001: answer_reserve 32K cells, compiled per family

struct Live {
  Cells claim;
  Cells max_context;
};

void test_claim_formula() {
  // MEM-6 / ARCH 5.4: min(max_context, prompt + min(max_new, answer_reserve))
  ClaimBook book(1LL << 40, 2, "qfn");
  check(book.reserve() == kReserve, "qfn's reserve is the table's 32768 cells (D-001)");
  check(book.admit(1, 100, 10, 1000) == 110, "claim = prompt + max_new when both fit");
  check(book.admit(2, 100, 1LL << 40, 100000) == 100 + kReserve, "max_new is capped at answer_reserve");
  check(book.admit(3, 100, 1LL << 40, 50) == 50, "the claim never exceeds max_context");
  check(book.admit(4, 0, 0, 0) == 0, "an empty conversation claims nothing");
  check(book.admit(5, 10, 10, 10) == 10, "max_context caps a claim that would pass it");
}

void test_answer_reserve_per_family() {
  // D-001: compiled per family; never a setting - the table is the only way in.
  for (const saguaro::config::FamilyAnswerReserve& row : saguaro::config::kAnswerReserve) {
    check(answer_reserve_cells(row.family) == row.cells, "answer_reserve_cells reads the table");
    ClaimBook book(1LL << 40, 1, row.family);
    check(book.reserve() == row.cells, "the book grows by its family's reserve");
    check(book.admit(1, 0, 1LL << 40, 1LL << 40) == row.cells, "the claim's answer part is the family's reserve");
  }
  bool threw = false;
  try {
    ClaimBook book(100, 4, "not-a-family");
    (void)book;
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, "an unknown family is a wiring error, not a memory outcome");
}

void test_context_too_long() {
  // CTX-2: prompt + 1 > max_context - the ONLY size refusal in the system (ERR-1, 400).
  check(!context_too_long(999, 1000), "prompt + 1 == max_context fits");
  check(context_too_long(1000, 1000), "prompt + 1 > max_context is ContextTooLong");
  check(context_too_long(1001, 1000), "over is over");
  check(!context_too_long(0, 1), "an empty prompt needs one cell");
  check(context_too_long(0, 0), "no room for the prompt at all");
}

void test_charged_once() {
  // MEM-6: "A conversation's K/V is charged once: to the conversation."  A re-admit (resume,
  // continuation) replaces the claim and charges the difference - never a second copy.
  ClaimBook book(1LL << 40, 2, "qfn");
  const Cells first = book.admit(7, 100, 10, 1000);
  check(book.charged_cells() == first, "the first admit charges the claim");
  const Cells second = book.admit(7, 50, 5, 1000);
  check(book.charged_cells() == second, "re-admitting replaces the claim, charges once");
  check(book.claim_of(7) == second, "the claim is the latest");
  const Cells bigger = book.admit(7, 5000, 5, 100000);
  check(book.charged_cells() == bigger, "a bigger re-admit charges the difference only");
  check(book.charged_cells() == first + second + bigger - first - second, "sum of claims == charged");
}

void test_release_returns_all() {
  ClaimBook book(100000, 8, "qfn");
  std::vector<Cells> claims;
  Cells sum = 0;
  for (ConvId c = 1; c <= 10; ++c) {
    const Cells claim = book.admit(c, c * 100, 10, 100000);
    claims.push_back(claim);
    sum += claim;
  }
  check(book.charged_cells() == sum, "ten admits charge the sum of claims");
  check(book.charged_bytes() == sum * 8, "charged bytes == charged cells * bytes_per_cell");
  check(book.free_cells() == 100000 - sum, "free == pool - charged");
  for (ConvId c = 1; c <= 10; ++c) book.release(c);
  check(book.charged_cells() == 0, "release returns every cell");
  check(book.free_cells() == 100000, "the pool is whole again");
  book.release(1);  // idempotent: IDLE/PAUSED release, then a stray one changes nothing
  book.release(999);
  check(book.charged_cells() == 0 && !book.admitted(1) && !book.admitted(999), "release is a no-op when not held");
}

void test_growth_inside_claim_always_succeeds() {
  // MEM-6: "Growth inside a claim always succeeds" - even when the pool is oversubscribed by
  // admission (SCHED-3: the engine queues until the claim fits; the book only books).
  ClaimBook book(10, 1, "qfn");  // a pool smaller than any claim
  const Cells claim = book.admit(1, 100, 10, 1000);
  check(claim > 10, "admission books a claim the pool cannot back - the engine queues, not refuses");
  for (Cells pos = 0; pos < claim; ++pos) {
    const GrowResult r = book.grow(1, pos);
    check(r.outcome == GrowOutcome::kInside, "growth inside a claim always succeeds");
    check(r.claim_cells == claim, "an inside step does not move the claim");
    check(r.need_bytes == 0, "an inside step needs nothing");
  }
}

void test_grow_by_reserve_capped_at_max_context() {
  // MEM-6: grows by answer_reserve as the answer runs on; ARCH 5.4/CTX-2: capped at max_context,
  // and at_max_context is the ONLY end.
  ClaimBook book(1LL << 40, 1, "qfn");
  const Cells max_context = 5 * kReserve + 1234;
  const Cells claim0 = book.admit(1, 10, 1LL << 40, max_context);
  check(claim0 == 10 + kReserve, "the first claim is prompt + reserve");
  Cells pos = claim0;
  Cells expect = claim0;
  while (true) {
    const GrowResult r = book.grow(1, pos);
    if (r.outcome == GrowOutcome::kAtMaxContext) {
      check(expect == max_context, "at_max_context only at max_context");
      break;
    }
    check(r.outcome == GrowOutcome::kInside, "a backed grow succeeds");
    expect = std::min(max_context, expect + kReserve);
    check(r.claim_cells == expect, "the claim grew by answer_reserve, capped at max_context");
    check(r.claim_cells <= max_context, "the claim never passes max_context");
    pos = r.claim_cells;
  }
  check(book.charged_cells() == max_context, "the grown claim is what is charged");
}

void test_needs_room_is_the_brokers_job() {
  // CTX-1/D-001: a grow the pool cannot back is needs_room{bytes} - the broker's job (MEM-7's
  // table) - never a refusal.  When the bytes come back, the same grow succeeds.
  ClaimBook book(3 * kReserve, 16, "qfn");
  const Cells c1 = book.admit(1, 0, kReserve, 1LL << 40);
  const Cells c2 = book.admit(2, 0, kReserve, 1LL << 40);
  check(book.charged_cells() == c1 + c2, "both claims charged");
  const GrowResult r1 = book.grow(1, c1);
  check(r1.outcome == GrowOutcome::kInside && r1.claim_cells == c1 + kReserve,
        "the first grow fits the pool and succeeds");
  const GrowResult r2 = book.grow(2, c2);
  check(r2.outcome == GrowOutcome::kNeedsRoom, "the pool cannot back the second grow: needs_room");
  check(r2.need_bytes == kReserve * 16, "needs_room carries the bytes (cells * bytes_per_cell)");
  check(r2.claim_cells == c2, "a needs_room step does not move the claim");
  book.release(1);  // the broker gives the first conversation's claim away (MEM-7)
  const GrowResult r3 = book.grow(2, c2);
  check(r3.outcome == GrowOutcome::kInside && r3.claim_cells == c2 + kReserve,
        "once the room is there, the same grow succeeds - no refusal ever happened");
}

void test_grow_and_claim_of_unadmitted_throw() {
  // A wiring error, not a memory outcome: the book answers only for admitted conversations.
  ClaimBook book(1000, 1, "qfn");
  bool threw = false;
  try {
    (void)book.grow(42, 0);
  } catch (const std::logic_error&) {
    threw = true;
  }
  check(threw, "grow on an unadmitted conversation throws");
  threw = false;
  try {
    (void)book.claim_of(42);
  } catch (const std::logic_error&) {
    threw = true;
  }
  check(threw, "claim_of on an unadmitted conversation throws");
}

void test_constructor_validation() {
  bool threw = false;
  try {
    ClaimBook book(-1, 1, "qfn");
    (void)book;
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, "a negative pool is refused at construction (a wiring error)");
  threw = false;
  try {
    ClaimBook book(100, 0, "qfn");
    (void)book;
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, "bytes_per_cell must be > 0");
  threw = false;
  try {
    ClaimBook book(100, 1, "qfn");
    (void)book.admit(1, -1, 0, 10);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, "admit takes prompt/max_new/max_context >= 0");
}

void test_properties_over_random_sequences() {
  // The plan's property list over random prompt/max_new/max_context sequences: claim never exceeds
  // max_context; growth inside a claim always succeeds; sum of claims == charged bytes; release
  // returns all; at_max_context only at max_context.  And no outcome outside the three ever
  // appears (outcome_name's exhaustive switch pins it at build time).
  std::mt19937_64 rng(20261216);  // fixed seed: the property run is reproducible
  std::uniform_int_distribution<Cells> prompt_d(0, 100000);
  std::uniform_int_distribution<Cells> new_d(0, 100000);
  std::uniform_int_distribution<Cells> ctx_d(1, 200000);
  std::uniform_int_distribution<Cells> pool_d(0, 400000);
  std::uniform_int_distribution<int> pick_d(0, 99);

  for (int trial = 0; trial < 500; ++trial) {
    const Cells pool = pool_d(rng);
    const Cells bpc = 1 + (pool_d(rng) % 64);
    ClaimBook book(pool, bpc, "qfn");
    std::unordered_map<ConvId, Live> live;
    Cells next_conv = 1;

    for (int step = 0; step < 200; ++step) {
      const int action = pick_d(rng);
      if (action < 45 || live.empty()) {
        const Cells prompt = prompt_d(rng);
        const Cells max_new = new_d(rng);
        const Cells max_context = ctx_d(rng);
        const ConvId conv = (action < 25 || live.empty()) ? next_conv++ : 1 + (rng() % next_conv);
        const Cells claim = book.admit(conv, prompt, max_new, max_context);
        check(claim <= max_context, "the claim never exceeds max_context");
        check(claim >= 0, "admission never refuses - it books (SCHED-3: it waits, it does not refuse)");
        live[conv] = Live{claim, max_context};
      } else if (action < 85) {
        const ConvId conv = 1 + (rng() % next_conv);
        const auto it = live.find(conv);
        if (it == live.end()) continue;
        const Cells pos = rng() % (it->second.max_context + 3);
        const Cells before = book.claim_of(conv);
        const GrowResult r = book.grow(conv, pos);
        (void)outcome_name(r.outcome);  // the no-refusal pin: every outcome is one of the three
        if (pos < before) {
          check(r.outcome == GrowOutcome::kInside, "growth inside a claim always succeeds");
          check(r.claim_cells == before, "an inside step does not move the claim");
        } else if (r.outcome == GrowOutcome::kAtMaxContext) {
          check(before == it->second.max_context, "at_max_context only at max_context");
          check(r.claim_cells == before, "the end does not move the claim");
        } else if (r.outcome == GrowOutcome::kNeedsRoom) {
          check(r.need_bytes > 0 && r.need_bytes % bpc == 0, "needs_room carries whole bytes");
          check(book.charged_cells() + r.need_bytes / bpc > pool,
                "needs_room means the pool truly cannot back the step");
          check(r.claim_cells == before, "a needs_room step does not move the claim");
        } else {  // kInside with pos >= before: the pool backed the growth
          check(r.claim_cells > before, "a backed grow grew the claim");
          check(r.claim_cells <= std::min(it->second.max_context, before + kReserve),
                "growth is by answer_reserve, capped at max_context");
          check(book.charged_cells() <= pool, "a grow the pool cannot back never succeeds");
          it->second.claim = r.claim_cells;
        }
      } else {
        const ConvId conv = 1 + (rng() % next_conv);
        live.erase(conv);
        book.release(conv);
      }

      // invariants after every operation
      Cells sum = 0;
      for (const auto& [conv, e] : live) {
        sum += e.claim;
        check(e.claim <= e.max_context, "the claim never exceeds max_context (after every op)");
        check(book.admitted(conv), "a live conversation is admitted");
      }
      check(book.charged_cells() == sum, "sum of claims == charged cells (after every op)");
      check(book.charged_bytes() == sum * bpc, "charged bytes == charged cells * bytes_per_cell");
      check(book.free_cells() == pool - sum, "free == pool - charged");
    }

    // release returns all: every claim leaves, the pool is whole
    for (const auto& [conv, e] : live) {
      (void)e;
      book.release(conv);
    }
    check(book.charged_cells() == 0, "release returns all (end of trial)");
    check(book.free_cells() == pool, "the pool is whole after releasing all");
  }
}

}  // namespace

int main() {
  test_claim_formula();
  test_answer_reserve_per_family();
  test_context_too_long();
  test_charged_once();
  test_release_returns_all();
  test_growth_inside_claim_always_succeeds();
  test_grow_by_reserve_capped_at_max_context();
  test_needs_room_is_the_brokers_job();
  test_grow_and_claim_of_unadmitted_throw();
  test_constructor_validation();
  test_properties_over_random_sequences();
  std::printf("claims_test: %d checks OK\n", checks);
  return 0;
}