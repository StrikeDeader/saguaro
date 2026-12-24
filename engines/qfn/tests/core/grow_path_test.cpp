// @rule CTX-1
// @rule CTX-2
// @rule MEM-5
// @rule MEM-6
// @rule MEM-7
// engines/qfn/tests/core/grow_path_test.cpp - the p3-grow-path glue CPU test (PLAN-p3-grow-path
// step 5; SPEC MEM-5, MEM-6, MEM-7, SCHED-3, CTX-1, CTX-2; DECISIONS D-001, D-002; ref/ARCH-saguaro.md
// 5.3 + 5.4): the glue between the claim book (saguaro::conv::ClaimBook), the give-way broker
// (saguaro::mem::Broker) and the slot-fit decision, driven on FAKE evictables - no GPU, no CUDA, no
// engine (the broker_test / evict_experts_test pattern).  The three properties the plan names:
//   * order    - the broker walks the compiled table's ranks 1..7 in the table's order, whatever the
//                registration order and the costs (MEM-7, D-002);
//   * wait instead of end - a shortfall the table cannot serve WAITS (kWaitMemory), and an in-flight
//                vision loan's shortfall WAITS for the encode (kWaitVision, MEM-5's one exception);
//                the ONLY end is kAtMaxContext (CTX-2).  A running answer is never ended for memory
//                (CTX-1, Q13 - the live bug step 1 fixes);
//   * claim growth - inside the claim nothing waits and the broker is not asked (MEM-6); beyond it the
//                same broker call runs; at max_context the answer ends `length` (the only end).
// Plus the conversation adapter's face (HookEvictable): the broker reaches the engine's conversation
// bytes through the injected releasable/release hooks, at the table's rank.
// Plus the p3-mem-thread-pregrow glue (review N1): GrowPath::growth()/pregrow() - the step's per-row
// growth check delegates to PregrowGate with the caller's figures (verdict and stall figure move with
// them), and the gate is the engine's one wiring point (same object through every accessor).
#include "grow_path.hpp"   // engines/qfn/src/program/grow_path.hpp - the glue under test

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace strata::program;
using saguaro::mem::Broker;
using saguaro::mem::Evictable;
using saguaro::mem::GiveRank;
using saguaro::mem::GrowOutcome;
using saguaro::mem::Loan;
using saguaro::mem::Owner;
using saguaro::mem::QuietPoint;
using saguaro::mem::Where;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

// The shared give-order log: every fake evictable appends its rank when the broker releases it, so the
// table's walk order is visible (one TU, one thread - the broker's own threading rule, ARCH 2.1).
std::vector<int>& give_order() {
    static std::vector<int> order;
    return order;
}
void give_order_reset() { give_order().clear(); }

// The fake evictable (the broker_test pattern): a number of releasable bytes, a rank, a cost, and the
// shared give-order log appended on release.
class FakeEvictable : public Evictable {
public:
    FakeEvictable(Owner owner, GiveRank rank, double cost) : owner_(owner), rank_(rank), cost_(cost) {}

    Owner owner() const override { return owner_; }
    GiveRank rank() const override { return rank_; }
    size_t releasable(Where, int) const override { return releasable_; }
    double cost_per_byte() const override { return cost_; }

    size_t release(Where, int, size_t want, QuietPoint) override {
        const size_t got = want < releasable_ ? want : releasable_;
        releasable_ -= got;
        if (got > 0) give_order().push_back(rank_);
        released_bytes_ += got;
        ++releases_;
        return got;
    }

    void set_releasable(size_t n) { releasable_ = n; }
    size_t releases() const { return releases_; }
    // The bytes this holder actually gave (N2: the give-order log records ranks only, so this is how a
    // test tells WHICH holder of a rank gave - and how much - when cost breaks the tie inside it).
    size_t released_bytes() const { return released_bytes_; }

private:
    Owner owner_;
    GiveRank rank_;
    double cost_;
    size_t releasable_ = 0;
    size_t releases_ = 0;
    size_t released_bytes_ = 0;
};

// A ClaimBook on the qfn family (answer_reserve 32768 cells, config::kAnswerReserve).  `pool` and
// `per_cell` size the pool and convert a claim to the bytes the broker works in.
saguaro::conv::ClaimBook make_claims(saguaro::conv::Cells pool, saguaro::conv::Cells per_cell) {
    return saguaro::conv::ClaimBook(pool, per_cell, "qfn");
}

// A Broker whose free-bytes source answers `free` for every slot (the engine wires it to the Ledger's
// view; the test pins it).
Broker make_broker(uint64_t free_bytes) {
    return Broker([free_bytes](Where, int) { return free_bytes; });
}

}  // namespace

// ---- order: the broker walks ranks 1..7 in the table's order, whatever the registration order -------
static void test_order() {
    give_order_reset();
    auto claims = make_claims(/*pool=*/1000000, /*per_cell=*/1);
    auto broker = make_broker(/*free=*/0);   // no free bytes: every byte comes through the table

    // Registered OUT of order (7, 1, 3, 5) with costs that would reorder them if cost decided across
    // ranks (the dear rank-1 first in registration, the cheap rank-5 last).  The table's order stands:
    // 1 (saved_ram_copies) -> 3 (idle_vram_old) -> 5 (expert_ram_tier) -> 7 (expert_vram_cache).
    FakeEvictable e7(Owner::experts, 7, 0.5);
    FakeEvictable e1(Owner::kv, 1, 9.0);
    FakeEvictable e3(Owner::kv, 3, 5.0);
    FakeEvictable e5(Owner::experts, 5, 1.0);
    e7.set_releasable(100);
    e1.set_releasable(100);
    e3.set_releasable(100);
    e5.set_releasable(100);
    broker.add(&e7);
    broker.add(&e1);
    broker.add(&e3);
    broker.add(&e5);

    GrowPath glue(claims, broker);
    // 400 bytes asked; the four fakes hold 400 between them, so the walk runs all the way through.
    const GrowDecision d = glue.admit(/*conv=*/1, /*prompt=*/10, /*max_new=*/5, /*max_context=*/1000,
                                      {{Where::device, 0, 400}});
    check(d == GrowDecision::kBacked, "order: the table serves the ask (granted)");
    const std::vector<int>& ord = give_order();
    check(ord.size() == 4, "order: every registered rank gave");
    check(ord.size() == 4 && ord[0] == 1 && ord[1] == 3 && ord[2] == 5 && ord[3] == 7,
          "order: the walk is the table's 1->3->5->7, not the registration order (7,1,3,5) nor cost");
}

// ---- order inside a rank: cost breaks the tie, registration does not --------------------------------
static void test_cost_tiebreak_inside_rank() {
    give_order_reset();
    auto claims = make_claims(1000000, 1);
    auto broker = make_broker(0);

    // Two rank-3 holders: the dear one registered FIRST, the cheap one second.  Inside the rank the
    // cheapest cost goes first (MEM-7: cost breaks ties inside a rank only).
    FakeEvictable dear(Owner::kv, 3, 9.0);
    FakeEvictable cheap(Owner::kv, 3, 1.0);
    dear.set_releasable(100);
    cheap.set_releasable(100);
    broker.add(&dear);   // registered first
    broker.add(&cheap);

    GrowPath glue(claims, broker);
    (void) glue.admit(1, 10, 5, 1000, {{Where::device, 0, 150}});
    const std::vector<int>& ord = give_order();
    // Both are rank 3, so the give-order log (ranks only) cannot tell them apart - but the broker takes
    // from the cheapest cost first inside the rank (MEM-7), and that IS pinned here, by the bytes each
    // gave: 150 are asked and each holder has 100, so cheap-first means the cheap one gives all 100 and
    // the dear one 50 of its 100 (dear-first would reverse the two - both orderings passed before).  The
    // rank-internal tie-break is also pinned one level down at the broker (runtime/mem/tests/broker_test,
    // whose give log carries the byte counts); this pins it at the glue too, so the glue test's own
    // attribution - "cost breaks ties inside a rank only" - is true of its checks (N2).
    check(ord.size() == 2, "cost tie: both rank-3 holders gave");
    check(cheap.releases() == 1 && dear.releases() == 1, "cost tie: each gave once");
    check(cheap.released_bytes() == 100 && dear.released_bytes() == 50,
          "cost tie: the cheap holder gave first (all 100 of it, then 50 of the dear's) - pinned by bytes");
}

// ---- wait instead of end: the table exhausted -> kWaitMemory, never an end --------------------------
static void test_wait_instead_of_end() {
    give_order_reset();
    auto claims = make_claims(1000000, 1);
    auto broker = make_broker(0);

    // The table holds only 100 bytes (rank 7); 500 are asked.  The walk gives the 100 and runs out:
    // no in-flight loan, so the broker says needs_pause (ranks 8/9 are the scheduler's) - and the glue
    // says WAIT (kWaitMemory), never an end.  CTX-1 / Q13: a running answer is never ended for memory.
    FakeEvictable e7(Owner::experts, 7, 0.5);
    e7.set_releasable(100);
    broker.add(&e7);

    GrowPath glue(claims, broker);
    const GrowDecision d = glue.admit(1, 10, 5, 1000, {{Where::device, 0, 500}});
    check(d == GrowDecision::kWaitMemory, "wait-not-end: table exhausted -> kWaitMemory (the slot waits)");
    check(d != GrowDecision::kAtMaxContext, "wait-not-end: a memory shortfall is NOT the max_context end");
    check(e7.releases() == 1, "wait-not-end: the table gave what it could before the wait");
}

// ---- wait instead of end: an in-flight vision loan -> kWaitVision (MEM-5's one exception) -----------
static void test_wait_vision() {
    give_order_reset();
    auto claims = make_claims(1000000, 1);
    auto broker = make_broker(0);

    // The table is empty (nothing registered) and an in-flight vision loan holds the whole ask: the
    // growth waits for the encode (MEM-5's one named exception, D-031), not the memory pause.
    Loan loan;
    loan.lender = Owner::vision;
    loan.borrower = Owner::kv;
    loan.where = Where::device;
    loan.dev = 0;
    loan.bytes = 500;
    loan.reclaim = QuietPoint::encode_end;
    const auto id = broker.lend(std::move(loan));
    check(id != saguaro::mem::kNoLoan, "wait-vision: the loan is in flight");
    check(broker.loan_in_flight(id), "wait-vision: the loan has not reached its quiet point");

    GrowPath glue(claims, broker);
    const GrowDecision d = glue.admit(1, 10, 5, 1000, {{Where::device, 0, 500}});
    check(d == GrowDecision::kWaitVision, "wait-vision: the encode's loan -> kWaitVision (BWAIT vision)");
    check(d != GrowDecision::kWaitMemory, "wait-vision: the vision wait is sharper than the memory pause");
}

// ---- claim growth: inside the claim nothing waits and the broker is not asked -----------------------
static void test_claim_growth_inside() {
    give_order_reset();
    auto claims = make_claims(1000000, 1);
    auto broker = make_broker(0);
    FakeEvictable e7(Owner::experts, 7, 0.5);
    e7.set_releasable(1000);
    broker.add(&e7);

    GrowPath glue(claims, broker);
    // claim = min(1000, 100 + min(10, 32768)) = 110 cells (MEM-6).
    const saguaro::conv::Cells claim = claims.admit(1, 100, 10, 1000);
    check(claim == 110, "claim growth: the claim is prompt + min(max_new, answer_reserve)");
    // pos 50 is inside the claim: kBacked, and the broker is NOT asked (MEM-6: growth inside a claim
    // always succeeds; the backing is grown ahead by mem, ARCH 5.4).
    const GrowDecision d = glue.grow(1, /*pos=*/50, Where::device, 0);
    check(d == GrowDecision::kBacked, "claim growth: inside the claim -> kBacked (nothing waits)");
    check(e7.releases() == 0, "claim growth: inside the claim the broker is not asked");
    check(give_order().empty(), "claim growth: no give inside the claim");
}

// ---- claim growth: beyond the claim the same broker call runs ---------------------------------------
static void test_claim_growth_beyond() {
    give_order_reset();
    // A small pool: the claim cannot grow by answer_reserve (32768 cells) into it, so the step beyond
    // the claim is kNeedsRoom and the broker is asked for the bytes.
    auto claims = make_claims(/*pool=*/150, /*per_cell=*/1);
    auto broker = make_broker(0);
    FakeEvictable e1(Owner::kv, 1, 9.0);
    e1.set_releasable(100000);   // the table can serve it
    broker.add(&e1);

    GrowPath glue(claims, broker);
    claims.admit(1, 100, 10, 1000);   // claim = 110; charged = 110 of the 150-cell pool
    // pos 110 is at the claim's edge: the claim wants 32768 more (capped at max_context 1000 -> need
    // 890 cells = 890 bytes), which the 150-cell pool cannot book -> kNeedsRoom -> the broker walks.
    const GrowDecision d = glue.grow(1, /*pos=*/110, Where::device, 0);
    check(d == GrowDecision::kBacked, "claim growth: beyond the claim the broker serves it -> kBacked");
    check(e1.releases() >= 1, "claim growth: beyond the claim the broker IS asked (the table gave)");
    check(!give_order().empty(), "claim growth: the give ran through the table");
}

// ---- M1: after the broker grants a kNeedsRoom growth the claim is BOOKED (claim_of / charged_cells
//      stay true and kAtMaxContext becomes reachable) - the book-after-grant the finisher needs -------
static void test_claim_growth_books_after_grant() {
    give_order_reset();
    // A small pool: the claim cannot grow by answer_reserve into it, so the step beyond the claim is
    // kNeedsRoom and the broker is asked.  When the broker grants, the claim MUST be booked (M1): before
    // the fix the grown claim was never booked, so claim_of()/charged_cells() went stale forever and
    // kAtMaxContext stayed unreachable for a conversation that hit kNeedsRoom.  (The pool is a test
    // figure; the Broker's grant is what backs the bytes, so book_grant does not re-check it.)
    auto claims = make_claims(/*pool=*/200, /*per_cell=*/1);
    auto broker = make_broker(0);
    FakeEvictable e1(Owner::kv, 1, 9.0);
    e1.set_releasable(100000);   // the table can serve the ask
    broker.add(&e1);

    GrowPath glue(claims, broker);
    claims.admit(1, 100, 10, 1000);   // claim = 110; charged = 110 of the 200-cell pool
    check(claims.claim_of(1) == 110, "book after grant: the claim starts at 110");
    // pos 110 is at the claim's edge: the claim wants 890 more (capped at max_context 1000), which the
    // 200-cell pool cannot book -> kNeedsRoom -> the broker walks and grants.
    const GrowDecision d = glue.grow(1, /*pos=*/110, Where::device, 0);
    check(d == GrowDecision::kBacked, "book after grant: the broker serves it -> kBacked");
    // M1: the grown claim is now booked - claim_of and charged_cells reflect the growth (they stayed
    // stale forever before the fix), so other conversations' admission maths read a true free pool.
    check(claims.claim_of(1) == 1000, "book after grant: the claim grew to max_context (stale before the fix)");
    check(claims.charged_cells() == 1000, "book after grant: charged_cells reflects the booked growth");
    // M1: kAtMaxContext is now reachable - the claim is at max_context, so the next step ends `length`.
    const GrowDecision d2 = glue.grow(1, /*pos=*/1000, Where::device, 0);
    check(d2 == GrowDecision::kAtMaxContext, "book after grant: kAtMaxContext reachable once the claim is booked");
}

// ---- claim growth: at max_context the answer ends `length` - the ONLY end (CTX-2) -------------------
static void test_claim_growth_at_max() {
    give_order_reset();
    auto claims = make_claims(1000000, 1);
    auto broker = make_broker(0);
    FakeEvictable e7(Owner::experts, 7, 0.5);
    e7.set_releasable(1000);
    broker.add(&e7);

    GrowPath glue(claims, broker);
    // claim = min(1000, 1000 + min(10, 32768)) = 1000 = max_context: the claim is AT max.
    const saguaro::conv::Cells claim = claims.admit(2, 1000, 10, 1000);
    check(claim == 1000, "claim growth at max: the claim is capped at max_context");
    const GrowDecision d = glue.grow(2, /*pos=*/1000, Where::device, 0);
    check(d == GrowDecision::kAtMaxContext, "claim growth at max: kAtMaxContext - the answer ends `length` (CTX-2)");
    check(e7.releases() == 0, "claim growth at max: the broker is not asked (the claim is at max, not short)");
}

// ---- the conversation adapter's face: the broker reaches the engine's bytes through the hooks -------
static void test_hook_evictable() {
    give_order_reset();
    auto claims = make_claims(1000000, 1);
    auto broker = make_broker(0);

    // The conversation idle-VRAM evictable (MEM-7 rank 3): the engine wires releasable/release to its
    // reclaim machinery; here the hooks are fakes that count the bytes.  The broker must see the rank,
    // the releasable bytes and call release for what it walks.
    size_t releasable_bytes = 250;
    size_t released_bytes = 0;
    int release_calls = 0;
    HookEvictable conv(Owner::kv, /*rank=*/3, /*cost=*/2.0,
                       [&releasable_bytes](Where, int) { return releasable_bytes; },
                       [&released_bytes, &release_calls, &releasable_bytes](Where, int, size_t want, QuietPoint) {
                           ++release_calls;
                           const size_t got = want < releasable_bytes ? want : releasable_bytes;
                           released_bytes += got;
                           releasable_bytes -= got;
                           give_order().push_back(3);
                           return got;
                       });
    broker.add(&conv);
    check(conv.rank() == 3, "hook evictable: the rank is the table's (3, idle_vram_old)");
    check(conv.owner() == Owner::kv, "hook evictable: the owner tags the conversation's K/V");
    check(conv.releasable(Where::device, 0) == 250, "hook evictable: releasable reads the hook");

    GrowPath glue(claims, broker);
    const GrowDecision d = glue.admit(1, 10, 5, 1000, {{Where::device, 0, 250}});
    check(d == GrowDecision::kBacked, "hook evictable: the broker serves the ask through the hook");
    check(release_calls == 1 && released_bytes == 250, "hook evictable: release ran once for the bytes");
}

// ---- p3-mem-thread-pregrow item 2's glue: the step's per-row growth check runs through the gate (N1) --
// GrowPath::growth()/pregrow() had no pin of their own (review N1): the delegation is one line and
// PregrowGate is tested directly (runtime/mem/tests/mem_worker_test), but the GLUE's own surface -
// growth() forwarding the caller's figures to the gate, and the gate being the engine's one wiring
// point - was pinned by nothing.  Pinned here, thread-free: with no worker attached (the default
// until the engine attaches its MemWorker) growth() is the pure compare, and every verdict and
// counter it reports comes from PregrowGate::check with exactly the figures growth() was handed.
static void test_step_growth_gate() {
    give_order_reset();
    auto claims = make_claims(1000000, 1);
    auto broker = make_broker(0);

    GrowPath glue(claims, broker);
    // The gate starts worker-less (the engine attaches its MemWorker with set_worker once it has one):
    // growth() is then a pure compare - the verdicts and the stall figure still run (ARCH 2.2).
    check(glue.pregrow().worker() == nullptr, "pregrow glue: no worker until the engine attaches one");
    check(glue.pregrow().watermark_cells() == saguaro::mem::kPreGrowCells &&
                  glue.pregrow().back_cells() == saguaro::mem::kPreGrowCells,
          "pregrow glue: the watermark and the back ask start at the plan's 4096 cells");

    // growth() IS the gate's check with the caller's figures: a row the backing reaches is backed -
    // and nothing is posted or counted (steady state, ARCH 2.4: the step's own cost is the compare).
    saguaro::mem::GrowthCheck r =
        glue.growth(/*conv=*/1, Where::device, /*dev=*/0, /*pos=*/0, /*window=*/100, /*backed_hi=*/100000);
    check(r == saguaro::mem::GrowthCheck::kBacked, "pregrow glue: a row the backing reaches is backed");
    check(glue.pregrow().posts() == 0 && glue.pregrow().grow_stall_total() == 0,
          "pregrow glue: steady state posts nothing and stalls nothing");

    // The same call for a row PAST the backing: kStall, counted ONCE in the gate - the figure the
    // engine exports as saguaro_grow_stall_total (PERF-9).  This is the delegation pin: the verdict
    // moves with pos/window/backed_hi, so growth() forwards them to PregrowGate::check.
    r = glue.growth(1, Where::device, 0, /*pos=*/99950, /*window=*/100, /*backed_hi=*/100000);
    check(r == saguaro::mem::GrowthCheck::kStall, "pregrow glue: a row past the backing WAITS (kStall)");
    check(glue.pregrow().grow_stall_total() == 1, "pregrow glue: the stall counts once (PERF-9's figure)");
    r = glue.growth(1, Where::device, 0, /*pos=*/0, /*window=*/100, /*backed_hi=*/100000);
    check(r == saguaro::mem::GrowthCheck::kBacked && glue.pregrow().grow_stall_total() == 1,
          "pregrow glue: the counter did not move again for a backed row");

    // The gate is the engine's wiring point: pregrow() hands out the SAME gate on every call - const
    // and non-const alike - so the engine can attach its worker and read the stall total through it.
    check(&glue.pregrow() == &glue.pregrow(), "pregrow glue: pregrow() is the one gate, every call");
    const GrowPath& cglue = glue;
    check(&cglue.pregrow() == &glue.pregrow(), "pregrow glue: the const accessor names the same gate");
    glue.pregrow().set_worker(nullptr);   // stays worker-less: the compare-only shape
    check(glue.pregrow().worker() == nullptr, "pregrow glue: set_worker(nullptr) keeps the compare-only shape");
    glue.pregrow().set_back_cells(8192);
    check(glue.pregrow().back_cells() == 8192, "pregrow glue: the back ask is settable through the accessor");

    // The claim-side growth and the backing-side growth are independent: growth() touched neither the
    // claim book nor the broker (the give-order log is empty, the claim is unadmitted).
    check(give_order().empty(), "pregrow glue: the growth check never asks the broker");
}

// ---- the decision enum has exactly the four the plan names, and only kAtMaxContext is an end --------
static void test_decision_set() {
    // A memory shortfall (kWaitMemory) and a vision wait (kWaitVision) are waits, not ends; the slot is
    // backed (kBacked) or ends `length` at max_context (kAtMaxContext).  Pinned by the tests above and
    // here by the values' distinctness (a compile-time check would be a fourth enumerator's absence).
    check(GrowDecision::kBacked != GrowDecision::kWaitMemory, "decision: backed is not a wait");
    check(GrowDecision::kWaitMemory != GrowDecision::kWaitVision, "decision: the two waits are distinct");
    check(GrowDecision::kWaitMemory != GrowDecision::kAtMaxContext, "decision: a wait is not the max end");
    check(GrowDecision::kWaitVision != GrowDecision::kAtMaxContext, "decision: the vision wait is not the max end");
}

int main() {
    test_order();
    test_cost_tiebreak_inside_rank();
    test_wait_instead_of_end();
    test_wait_vision();
    test_claim_growth_inside();
    test_claim_growth_beyond();
    test_claim_growth_books_after_grant();
    test_claim_growth_at_max();
    test_hook_evictable();
    test_step_growth_gate();
    test_decision_set();
    std::printf("grow_path_test: %d checks passed\n", checks);
    return 0;
}