// @rule MEM-5
// @rule MEM-7
// @rule MEM-9
// @rule MEM-12
// runtime/mem/tests/broker_test.cpp - the p3-broker-lib CPU unit test (MEM-5, MEM-7, MEM-9,
// MEM-12; ref/ARCH-saguaro.md 5.3 + 5.8; D-002, D-008, D-031): the Broker over fake evictables -
// no GPU, no CUDA, no engine (the ledger_test pattern). The give-way order itself is pinned by
// giveway_order_test; this test pins what the broker does with it: free bytes first, then the
// table's ranks 1..7 in order with cost breaking ties inside a rank only, no refusal outcome, the
// MEM-5 vision exception, loans in flight not reclaimable, foreign pressure through the same table
// and regrow K/V first then experts. PLAN-p7-ds4-port-3 step 1 adds the two piece-5/piece-10
// members: settle() (the surplus give-back through the same walk) and the growth queue (post /
// pump / drop / flag check, answered in posting order, across threads).
#include "saguaro/mem/broker.hpp"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace saguaro::mem;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

// The fake evictable: a number of releasable bytes, a rank, a cost, and the last call's arguments.
// offer() appends its owner to the shared order log, so regrow's K/V-then-experts order is visible.
class FakeEvictable : public Evictable {
public:
    FakeEvictable(Owner owner, GiveRank rank, double cost) : owner_(owner), rank_(rank), cost_(cost) {}

    Owner owner() const override { return owner_; }
    GiveRank rank() const override { return rank_; }
    size_t releasable(Where, int) const override { return releasable_; }
    double cost_per_byte() const override { return cost_; }

    size_t release(Where where, int dev, size_t want, QuietPoint quiet) override {
        size_t got = want < releasable_ ? want : releasable_;
        releasable_ -= got;
        ++releases_;
        last_want_ = want;
        last_quiet_ = quiet;
        last_where_ = where;
        last_dev_ = dev;
        return got;
    }

    void offer(Where, int, size_t room) override {
        ++offers_;
        last_room_ = room;
        offer_order().push_back(owner_);
    }

    // Test hooks.
    void set_releasable(size_t n) { releasable_ = n; }
    size_t releasable_now() const { return releasable_; }
    size_t releases() const { return releases_; }
    size_t offers() const { return offers_; }
    size_t last_want() const { return last_want_; }
    QuietPoint last_quiet() const { return last_quiet_; }
    size_t last_room() const { return last_room_; }

    // The shared offer-order log (one TU, one thread - the broker's own threading rule, ARCH 2.1).
    static std::vector<Owner>& offer_order() {
        static std::vector<Owner> order;
        return order;
    }
    static void offer_order_reset() { offer_order().clear(); }

private:
    Owner owner_;
    GiveRank rank_;
    double cost_;
    size_t releasable_ = 0;
    size_t releases_ = 0;
    size_t offers_ = 0;
    size_t last_want_ = 0;
    QuietPoint last_quiet_ = QuietPoint::decode_step_end;
    Where last_where_ = Where::device;
    int last_dev_ = kNoDevice;
    size_t last_room_ = 0;
};

// The log lines the broker's give sink captured.
std::vector<std::string> g_lines;

void collect_log(Broker& broker) {
    g_lines.clear();
    broker.set_log_sink([](std::string_view line) { g_lines.emplace_back(line); });
}

}  // namespace

int main() {
    {   // free bytes first (ARCH 5.3): nothing is given while the device has room
        uint64_t free_now = 1000;
        Broker broker([&](Where, int) { return free_now; });
        FakeEvictable kv(Owner::kv, 3, 1.0);
        kv.set_releasable(5000);
        broker.add(&kv);
        collect_log(broker);
        GrowResult g = broker.grow(7, Where::device, 0, 400);
        check(g.outcome == GrowOutcome::granted && g.granted == 0 && g.short_by == 0,
              "free bytes cover the grow: granted, nothing given");
        check(kv.releases() == 0 && g_lines.empty(), "no evictable was touched, no line logged");
        // free covers part: the table covers the rest
        GrowResult g2 = broker.grow(7, Where::device, 0, 1500);
        check(g2.outcome == GrowOutcome::granted && g2.granted == 500, "free 1000 + the table's 500");
        check(kv.releasable_now() == 4500, "the evictable gave exactly the missing 500");
        check(g_lines.size() == 1 && g_lines[0] == "mem.give{from_owner=kv,bytes=500,for_conv=7,rank=3}",
              "the one log line per give (MEM-7, ARCH 5.3)");
    }

    {   // the table's order stands across ranks (MEM-7): rank 1 before rank 3 before rank 7,
        // whatever the costs
        uint64_t free_now = 0;
        Broker broker([&](Where, int) { return free_now; });
        FakeEvictable r7(Owner::experts, 7, 0.1);    // the cheapest, but rank 7
        FakeEvictable r3(Owner::kv, 3, 9.0);         // expensive, rank 3
        FakeEvictable r1(Owner::other, 1, 5.0);      // rank 1
        r7.set_releasable(1000);
        r3.set_releasable(1000);
        r1.set_releasable(1000);
        broker.add(&r7);
        broker.add(&r3);
        broker.add(&r1);
        collect_log(broker);
        GrowResult g = broker.grow(7, Where::device, 0, 2500);
        check(g.outcome == GrowOutcome::granted && g.granted == 2500, "the walk covered 2500");
        check(g_lines.size() == 3, "one line per give");
        check(g_lines[0] == "mem.give{from_owner=other,bytes=1000,for_conv=7,rank=1}", "rank 1 gave first");
        check(g_lines[1] == "mem.give{from_owner=kv,bytes=1000,for_conv=7,rank=3}", "rank 3 second");
        check(g_lines[2] == "mem.give{from_owner=experts,bytes=500,for_conv=7,rank=7}", "rank 7 last, partly");
        check(r7.releasable_now() == 500 && r3.releasable_now() == 0 && r1.releasable_now() == 0,
              "each evictable gave only its share");
    }

    {   // cost breaks ties inside a rank only (MEM-7): the cheap rank-3 evictable goes before the
        // dear one, but the dear rank-1 evictable still goes before both
        uint64_t free_now = 0;
        Broker broker([&](Where, int) { return free_now; });
        FakeEvictable dear(Owner::kv, 3, 9.0);
        FakeEvictable cheap(Owner::kv, 3, 1.0);
        FakeEvictable rank1(Owner::other, 1, 100.0);
        dear.set_releasable(1000);
        cheap.set_releasable(600);
        rank1.set_releasable(400);
        broker.add(&dear);    // registered first - registration order must not decide
        broker.add(&cheap);
        broker.add(&rank1);
        collect_log(broker);
        GrowResult g = broker.grow(7, Where::device, 0, 1200);
        check(g.outcome == GrowOutcome::granted && g.granted == 1200, "covered");
        check(g_lines.size() == 3, "three gives");
        check(g_lines[0] == "mem.give{from_owner=other,bytes=400,for_conv=7,rank=1}",
              "the rank stands across ranks: rank 1 first despite cost 100");
        check(g_lines[1] == "mem.give{from_owner=kv,bytes=600,for_conv=7,rank=3}",
              "inside the rank the cheaper cost goes first");
        check(g_lines[2] == "mem.give{from_owner=kv,bytes=200,for_conv=7,rank=3}",
              "then the dear one, partly");
    }

    {   // no refusal outcome (MEM-5, the plan's "It never returns 'refused'"): with the table
        // exhausted and no loan, growth needs a pause - one of the three outcomes, never a failure
        uint64_t free_now = 0;
        Broker broker([&](Where, int) { return free_now; });
        FakeEvictable r7(Owner::experts, 7, 1.0);
        r7.set_releasable(100);
        FakeEvictable empty(Owner::scratch, 1, 1.0);   // nothing releasable
        broker.add(&r7);
        broker.add(&empty);
        collect_log(broker);
        GrowResult g = broker.grow(7, Where::device, 0, 4096);
        check(g.outcome == GrowOutcome::needs_pause, "the table exhausted: needs_pause, not refused");
        check(g.granted == 100 && g.short_by == 3996, "what the table gave is granted, the rest is short");
        check(GrowOutcome::granted == static_cast<GrowOutcome>(0) &&
                  GrowOutcome::wait_vision == static_cast<GrowOutcome>(1) &&
                  GrowOutcome::needs_pause == static_cast<GrowOutcome>(2),
              "the outcomes are exactly granted / wait_vision / needs_pause - no refused");
        check(empty.releases() == 0, "an evictable with nothing releasable is not asked");
        check(r7.releases() == 1, "the one with bytes was asked once");
    }

    {   // MEM-5's one exception (D-031): an in-flight vision loan holds what is missing
        uint64_t free_now = 0;
        Broker broker([&](Where, int) { return free_now; });
        Loan vision;
        vision.lender = Owner::vision;
        vision.borrower = Owner::other;
        vision.where = Where::device;
        vision.dev = 0;
        vision.bytes = 4096;
        vision.reclaim = QuietPoint::encode_end;
        vision.name = "vision";
        LoanId id = broker.lend(vision);
        check(id != kNoLoan, "the loan is lent");
        collect_log(broker);
        GrowResult g = broker.grow(7, Where::device, 0, 4096);
        check(g.outcome == GrowOutcome::wait_vision && g.short_by == 4096 && g.granted == 0,
              "the loan holds what is missing: the growth waits (MEM-5's exception)");
        // partial: the table gives what it can, the loan holds the rest
        FakeEvictable r7(Owner::experts, 7, 1.0);
        r7.set_releasable(1024);
        broker.add(&r7);
        g_lines.clear();
        GrowResult g2 = broker.grow(7, Where::device, 0, 4096);
        check(g2.outcome == GrowOutcome::wait_vision && g2.granted == 1024 && g2.short_by == 3072,
              "rank 7 gives first; the loan holds the missing 3072");
        check(g_lines.size() == 1, "the partial give still logged one line");
        // a loan that does not cover the shortfall is not the exception
        Broker broker2([&](Where, int) { return free_now; });
        Loan tiny;
        tiny.lender = Owner::vision;
        tiny.borrower = Owner::other;
        tiny.dev = 0;
        tiny.bytes = 16;
        tiny.reclaim = QuietPoint::encode_end;
        broker2.lend(tiny);
        GrowResult g3 = broker2.grow(7, Where::device, 0, 4096);
        check(g3.outcome == GrowOutcome::needs_pause, "a 16-byte loan does not hold a 4096-byte shortfall");
    }

    {   // a loan in flight is not reclaimable (the plan; MEM-12's reclaim phase); reclaim at the
        // lender's quiet point works, and calls the borrower's Evictable::release first (ARCH 5.8)
        uint64_t free_now = 0;
        Broker broker([&](Where, int) { return free_now; });
        FakeEvictable borrower(Owner::experts, 7, 1.0);
        borrower.set_releasable(2000);
        broker.add(&borrower);
        Loan loan;
        loan.lender = Owner::scratch;
        loan.borrower = Owner::experts;
        loan.dev = 0;
        loan.bytes = 1000;
        loan.reclaim = QuietPoint::decode_step_end;
        loan.name = "prompt loan";
        LoanId id = broker.lend(loan);
        check(id != kNoLoan && broker.loan_in_flight(id), "the loan is in flight from lend");
        check(broker.loan_count() == 1, "the lent loan is held (p3-broker-lib N3)");
        check(!broker.reclaim(id), "a loan in flight is not reclaimable");
        check(broker.loan_in_flight(id), "the refused reclaim changed nothing");
        broker.note_quiet(QuietPoint::encode_end, Where::device, 0);
        check(!broker.reclaim(id), "the wrong quiet point does not reclaim it");
        broker.note_quiet(QuietPoint::decode_step_end, Where::device, 0);
        check(broker.reclaim(id), "at the lender's quiet point the loan is reclaimed");
        check(broker.loan_count() == 0, "the reclaimed loan left the map - no entry per picture for life (p3-broker-lib N3)");
        check(!broker.loan_in_flight(id), "it is no longer in flight");
        check(!broker.reclaim(id), "a reclaimed loan is not reclaimed twice");
        check(!broker.reclaim(999999), "an unknown loan is refused");
        check(borrower.releases() == 1 && borrower.last_want() == 1000 &&
                  borrower.last_quiet() == QuietPoint::decode_step_end,
              "the borrower's Evictable::release ran first, with the loan's bytes and quiet point");
        check(borrower.releasable_now() == 1000, "the borrower gave back what it took");
        // invalid loans
        Loan bad;
        check(broker.lend(bad) == kNoLoan, "a zero-byte loan is refused");
        Loan bad2;
        bad2.bytes = 16;
        bad2.lender = static_cast<Owner>(999);
        check(broker.lend(bad2) == kNoLoan, "an invalid lender is refused");
        Loan bad3;
        bad3.bytes = 16;
        bad3.lender = Owner::scratch;
        bad3.borrower = Owner::scratch;
        check(broker.lend(bad3) == kNoLoan, "a loan to itself is refused");
    }

    {   // foreign pressure (MEM-9) walks the same table - one mechanism - and never refuses
        uint64_t free_now = 0;
        Broker broker([&](Where, int) { return free_now; });
        FakeEvictable r3(Owner::kv, 3, 1.0);
        FakeEvictable r7(Owner::experts, 7, 1.0);
        r3.set_releasable(1000);
        r7.set_releasable(1000);
        broker.add(&r3);
        broker.add(&r7);
        collect_log(broker);
        size_t given = broker.external_pressure(Where::device, 0, 1500);
        check(given == 1500, "the pressure gave what it asked for");
        check(g_lines.size() == 2, "one line per give");
        check(g_lines[0] == "mem.give{from_owner=kv,bytes=1000,for_conv=none,rank=3}",
              "rank 3 first, for_conv none (the give is for a foreign process)");
        check(g_lines[1] == "mem.give{from_owner=experts,bytes=500,for_conv=none,rank=7}", "rank 7 second");
        check(broker.external_pressure(Where::device, 0, 0) == 0, "zero want gives nothing");
        check(g_lines.size() == 2, "the zero give logged nothing");
    }

    {   // regrow (D-008): memory back - K/V first, then experts; nobody else is offered
        uint64_t free_now = 0;
        Broker broker([&](Where, int) { return free_now; });
        FakeEvictable kv(Owner::kv, 3, 1.0);
        FakeEvictable experts(Owner::experts, 7, 1.0);
        FakeEvictable scratch(Owner::scratch, 5, 1.0);
        broker.add(&kv);
        broker.add(&experts);
        broker.add(&scratch);
        broker.grow(kNoConv, Where::device, 0, 0);   // the slot is seen
        FakeEvictable::offer_order_reset();
        free_now = 0;
        broker.regrow();
        check(kv.offers() == 0 && experts.offers() == 0 && scratch.offers() == 0,
              "a slot with no room is not offered");
        free_now = 2000;
        broker.regrow();
        check(kv.offers() == 1 && experts.offers() == 1, "K/V and experts are offered the room");
        check(scratch.offers() == 0, "other owners are not offered (D-008 names K/V and experts)");
        check(kv.last_room() == 2000 && experts.last_room() == 2000, "the room is the slot's free bytes");
        const std::vector<Owner>& order = FakeEvictable::offer_order();
        check(order.size() == 2 && order[0] == Owner::kv && order[1] == Owner::experts,
              "K/V first, then experts (D-008)");
    }

    {   // add_slot: a slot is offered from the start, before anything grew or gave through the broker
        // (the Mac: a read takes the arena's memory past the broker, so regrow() must know the unified slot
        // without a prior grow / external_pressure / lend / settle).  Called twice it still offers once.
        uint64_t free_now = 2000;
        Broker broker([&](Where, int) { return free_now; });
        FakeEvictable kv(Owner::kv, 3, 1.0);
        FakeEvictable experts(Owner::experts, 7, 1.0);
        broker.add(&kv);
        broker.add(&experts);
        broker.add_slot(Where::unified, 0);
        broker.add_slot(Where::unified, 0);
        FakeEvictable::offer_order_reset();
        broker.regrow();
        check(kv.offers() == 1 && experts.offers() == 1,
              "add_slot twice: the slot is offered once (K/V and experts, no duplicate)");
        check(kv.last_room() == 2000 && experts.last_room() == 2000, "the offer carries the slot's free bytes");
        const size_t kv_before = kv.offers(), experts_before = experts.offers();
        broker.add_slot(Where::unified, 1);
        FakeEvictable::offer_order_reset();
        broker.regrow();
        check(kv.offers() == kv_before + 2 && experts.offers() == experts_before + 2,
              "a different device is a different slot (two slots offered, once each)");
    }

    {   // the give path carries the P3 owners (Q17): MEM-7 rank 4 is the PLE rows
        uint64_t free_now = 0;
        Broker broker([&](Where, int) { return free_now; });
        FakeEvictable ple(Owner::ple, 4, 1.0);
        ple.set_releasable(777);
        broker.add(&ple);
        collect_log(broker);
        GrowResult g = broker.grow(7, Where::device, 0, 777);
        check(g.outcome == GrowOutcome::granted, "the PLE rows gave way (MEM-7 rank 4)");
        check(g_lines.size() == 1 && g_lines[0] == "mem.give{from_owner=ple,bytes=777,for_conv=7,rank=4}",
              "the line names the ple owner and rank 4");
    }

    {   // remove() takes an evictable out of the walk
        uint64_t free_now = 0;
        Broker broker([&](Where, int) { return free_now; });
        FakeEvictable kv(Owner::kv, 3, 1.0);
        kv.set_releasable(1000);
        broker.add(&kv);
        check(broker.evictable_count() == 1, "added");
        broker.remove(&kv);
        check(broker.evictable_count() == 0, "removed");
        GrowResult g = broker.grow(7, Where::device, 0, 100);
        check(g.outcome == GrowOutcome::needs_pause && kv.releases() == 0, "the removed evictable is never asked");
    }

    {   // settle (piece 5): the surplus give-back at a quiet point - the same table walk as grow()
        // (MEM-7: the table's order across ranks, cost inside a rank only), one log line per give
        // with for_conv=none (the give-back is the slot's own, not a conversation's), and zero
        // surplus runs nothing
        uint64_t free_now = 0;
        Broker broker([&](Where, int) { return free_now; });
        FakeEvictable r3(Owner::kv, 3, 1.0);
        FakeEvictable r6(Owner::kv, 6, 1.0);
        FakeEvictable r7(Owner::experts, 7, 1.0);
        r3.set_releasable(1000);
        r6.set_releasable(1000);
        r7.set_releasable(1000);
        broker.add(&r3);
        broker.add(&r6);
        broker.add(&r7);
        collect_log(broker);
        size_t given = broker.settle(Where::device, 0, 1200);
        check(given == 1200, "the table walk covered the surplus");
        check(g_lines.size() == 2, "one line per give");
        check(g_lines[0] == "mem.give{from_owner=kv,bytes=1000,for_conv=none,rank=3}",
              "the table's order stands: rank 3 first, for_conv none");
        check(g_lines[1] == "mem.give{from_owner=kv,bytes=200,for_conv=none,rank=6}", "rank 6 second, partly");
        check(r7.releases() == 0, "rank 7 was not asked (the surplus was covered)");
        check(broker.settle(Where::device, 0, 0) == 0, "zero surplus gives nothing");
        check(g_lines.size() == 2 && r3.releases() == 1, "the zero settle ran nothing");
        // the slot is noted: regrow() offers its room afterwards (D-008's partner)
        free_now = 2000;
        FakeEvictable::offer_order_reset();
        broker.regrow();
        check(r3.offers() == 1 && r6.offers() == 1, "settle noted the slot: regrow offers its room");
    }

    {   // the settle band (piece 5; DESIGN-p7-ds4.md:260's verdict on ELASTIC_HYST_MB): one compiled
        // value - 128 MB, D-027's one-value shape, never an env
        check(kSettleHysteresisBytes == (128ull << 20), "the band is 128 MB, compiled");
        check(kSettleHysteresisBytes == 134217728, "the band's bytes");
    }

    {   // the growth queue (piece 10; ARCH 2.1): a posted ask is answered by the owner thread's
        // pump at its quiet point - granted from free bytes, with no evictable touched
        uint64_t free_now = 1000;
        Broker broker([&](Where, int) { return free_now; });
        FakeEvictable kv(Owner::kv, 3, 1.0);
        kv.set_releasable(1000);
        broker.add(&kv);
        check(broker.pump_growth() == 0, "an empty queue answers nothing");
        check(!broker.growth_queued(), "nothing is queued");
        auto req = std::make_shared<GrowRequest>();
        req->conv = 7;
        req->bytes = 400;
        check(broker.post_growth(req), "the ask is posted");
        check(broker.growth_queued(), "the flag check sees it (ARCH 2.3)");
        collect_log(broker);
        check(broker.pump_growth() == 1, "the quiet point answers it");
        check(!broker.growth_queued(), "the queue is empty again");
        check(req->answer.load() == static_cast<uint8_t>(GrowAnswer::granted), "the answer reads granted");
        check(req->granted.load() == 0 && req->short_by.load() == 0, "free bytes covered it: nothing given");
        check(kv.releases() == 0 && g_lines.empty(), "no evictable was touched, nothing logged");
        // a zero-byte ask is refused at the door (lend()'s zero refusal's shape)
        auto zero = std::make_shared<GrowRequest>();
        zero->bytes = 0;
        check(!broker.post_growth(zero), "a zero-byte ask is refused");
        check(!broker.post_growth(nullptr), "a null ask is refused");
        check(!broker.growth_queued(), "the refused asks queued nothing");
    }

    {   // the queue answers the waits too (MEM-5, SCHED-9): wait_vision and needs_pause land in the
        // ask's slot, never a refusal
        uint64_t free_now = 0;
        Broker broker([&](Where, int) { return free_now; });
        Loan vision;
        vision.lender = Owner::vision;
        vision.borrower = Owner::other;
        vision.dev = 0;
        vision.bytes = 4096;
        vision.reclaim = QuietPoint::encode_end;
        broker.lend(vision);
        auto req = std::make_shared<GrowRequest>();
        req->conv = 7;
        req->dev = 0;
        req->bytes = 4096;
        broker.post_growth(req);
        check(broker.pump_growth() == 1, "answered");
        check(req->answer.load() == static_cast<uint8_t>(GrowAnswer::wait_vision),
              "the in-flight loan holds what is missing: wait_vision (MEM-5's exception)");
        check(req->short_by.load() == 4096, "the shortfall is in the slot");
        Broker broker2([&](Where, int) { return free_now; });
        auto req2 = std::make_shared<GrowRequest>();
        req2->conv = 7;
        req2->dev = 0;
        req2->bytes = 4096;
        broker2.post_growth(req2);
        check(broker2.pump_growth() == 1 &&
                  req2->answer.load() == static_cast<uint8_t>(GrowAnswer::needs_pause),
              "the empty table: needs_pause");
    }

    {   // FIFO (piece 10's queue shape): asks are answered in posting order, one grow each
        uint64_t free_now = 0;
        Broker broker([&](Where, int) { return free_now; });
        FakeEvictable kv(Owner::kv, 3, 1.0);
        kv.set_releasable(300);
        broker.add(&kv);
        collect_log(broker);
        for (ConvId conv = 1; conv <= 3; ++conv) {
            auto req = std::make_shared<GrowRequest>();
            req->conv = conv;
            req->bytes = 100;
            check(broker.post_growth(req), "posted");
        }
        check(broker.pump_growth() == 3, "all three answered");
        check(kv.releases() == 3, "one grow per ask");
        check(g_lines.size() == 3 &&
                  g_lines[0] == "mem.give{from_owner=kv,bytes=100,for_conv=1,rank=3}" &&
                  g_lines[1] == "mem.give{from_owner=kv,bytes=100,for_conv=2,rank=3}" &&
                  g_lines[2] == "mem.give{from_owner=kv,bytes=100,for_conv=3,rank=3}",
              "the asks ran in posting order");
    }

    {   // drop (piece 10): an asker withdraws its ask before the answer - the ask is never run
        uint64_t free_now = 0;
        Broker broker([&](Where, int) { return free_now; });
        FakeEvictable kv(Owner::kv, 3, 1.0);
        kv.set_releasable(100);
        broker.add(&kv);
        auto first = std::make_shared<GrowRequest>();
        first->conv = 1;
        first->bytes = 50;
        auto second = std::make_shared<GrowRequest>();
        second->conv = 2;
        second->bytes = 50;
        broker.post_growth(first);
        broker.post_growth(second);
        check(broker.drop_growth(first), "the posted ask is withdrawn");
        check(first->answer.load() == static_cast<uint8_t>(GrowAnswer::dropped), "the slot reads dropped");
        check(!broker.drop_growth(first), "it is not withdrawn twice");
        check(!broker.drop_growth(nullptr), "a null ask is not withdrawn");
        check(broker.pump_growth() == 1, "only the standing ask is answered");
        check(second->answer.load() == static_cast<uint8_t>(GrowAnswer::granted), "the standing ask was answered");
        check(kv.releases() == 1 && kv.last_want() == 50, "the dropped ask never ran its grow");
        check(!broker.drop_growth(second), "after the answer the ask is off the queue: not withdrawable");
    }

    {   // the queue across threads (piece 10; ARCH 2.1): a reader's thread posts, the owner thread
        // answers - the smoke test of the queue's one mutex (the figures are read on the owner
        // thread, after the join, as the asker would read them)
        uint64_t free_now = 100000;
        Broker broker([&](Where, int) { return free_now; });
        std::vector<std::shared_ptr<GrowRequest>> reqs;
        std::thread poster([&] {
            for (int i = 0; i < 50; ++i) {
                auto req = std::make_shared<GrowRequest>();
                req->conv = 100 + i;
                req->bytes = 100;
                if (!broker.post_growth(req)) std::abort();
                reqs.push_back(req);
            }
        });
        poster.join();
        check(broker.growth_queued(), "the flag check sees the posted asks");
        check(broker.pump_growth() == 50, "the owner thread answered them all");
        check(!broker.growth_queued(), "the queue is empty");
        bool all_granted = true;
        for (const auto& req : reqs) {
            if (req->answer.load(std::memory_order_acquire) != static_cast<uint8_t>(GrowAnswer::granted)) {
                all_granted = false;
            }
        }
        check(all_granted, "every posted ask reads granted on the owner thread");
    }

    std::printf("broker_test: %d checks OK\n", checks);
    return 0;
}