// @rule MEM-5
// @rule MEM-7
// @rule MEM-9
// @rule MEM-12
// @rule MEM-13
// src/program/vlen_loan_test.cpp - the vision loan as a Broker loan (p3-vision-loan-engine steps 1-2,
// CPU only): the lend / reclaim glue (include/saguaro_qfn/program/vlen_loan.hpp) over a real Broker with fake
// evictables and fake free bytes (the runtime/mem/tests/broker_test.cpp pattern) - no GPU, no CUDA, no
// engine.  What the glue pins:
//   1. the loan's words (ARCH 5.8, MEM-12, D-031): the expert VRAM cache (MEM-7 rank 7) lends the vision
//      tower's process the bytes on the card, the reclaim phase is the encode's end;
//   2. VLEND -> the loan is out (in flight) and a K/V growth that needs its bytes WAITS for the encode
//      (MEM-5's one exception, D-031), counted (saguaro_wait_vision_total);
//   3. the encode's end (VRECLAIM) -> the loan reclaims, the bytes are back with the expert cache: no
//      loan between encodes (D-031), the growth is granted after;
//   4. a second VLEND without its VRECLAIM closes the first loan (the server runs one encoder at a time);
//   5. the VOVER path (MEM-13, D-026): parse_vover's one line shape (a malformed line dropped, never
//      answered), the excess absorbed like foreign pressure through the table in order (MEM-9: one
//      mechanism), the encode never stopped for it, and the one vision.loan_overrun line (vover_line);
//   6. no loan out: the glue passes the Broker's other outcomes through (granted / needs_pause, never a
//      wait).
#include "saguaro_qfn/program/vlen_loan.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace vl = strata::program::vlen_loan;

using namespace saguaro::mem;   // Broker, Loan, LoanId, kNoLoan, kNoConv, GrowResult, GrowOutcome,
                                // Owner, Where, QuietPoint, Evictable, GiveRank

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-92s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// The fake evictable (the broker_test pattern): a number of releasable bytes, a rank, a cost.
class FakeEvictable : public Evictable {
public:
    FakeEvictable(Owner owner, GiveRank rank, double cost) : owner_(owner), rank_(rank), cost_(cost) {}

    Owner owner() const override { return owner_; }
    GiveRank rank() const override { return rank_; }
    size_t releasable(Where, int) const override { return releasable_; }
    double cost_per_byte() const override { return cost_; }

    size_t release(Where, int, size_t want, QuietPoint) override {
        size_t got = want < releasable_ ? want : releasable_;
        releasable_ -= got;
        ++releases_;
        return got;
    }

    void set_releasable(size_t n) { releasable_ = n; }
    size_t releasable_now() const { return releasable_; }
    size_t releases() const { return releases_; }

private:
    Owner owner_;
    GiveRank rank_;
    double cost_;
    size_t releasable_ = 0;
    size_t releases_ = 0;
};

// The log lines the Broker's give sink captured: the mem.give lines the VOVER's gives are named by.
std::vector<std::string> g_lines;
void collect_log(Broker& broker) {
    g_lines.clear();
    broker.set_log_sink([](std::string_view line) { g_lines.emplace_back(line); });
}

constexpr size_t MiB = size_t{1} << 20;

}  // namespace

int main() {
    {   // 1. the loan's words (ARCH 5.8, MEM-12, D-031)
        const Loan l = vl::loan_words(0, 4096);
        check(l.lender == Owner::experts, "the lender is the expert VRAM cache (Owner::experts, MEM-7 rank 7)");
        check(l.borrower == Owner::vision, "the borrower is the vision tower's process (Owner::vision)");
        check(l.where == Where::device && l.dev == 0, "on the card (Where::device, CUDA0)");
        check(l.bytes == 4096, "the bytes the VLEND asked for");
        check(l.reclaim == QuietPoint::encode_end, "the reclaim phase is the encode's end");
        check(l.name == "vision", "the loan's name");
    }

    {   // 2. VLEND -> the loan is out; a growth that needs its bytes waits for the encode (MEM-5's exception)
        uint64_t free_now = 0;
        Broker broker([&](Where, int) { return free_now; });
        FakeEvictable experts(Owner::experts, 7, 1.0);
        experts.set_releasable(4096);
        broker.add(&experts);
        vl::VisionLoan vloan(broker);
        check(!vloan.out(), "no loan before the VLEND");
        const LoanId id = vloan.begin(0, 4096);
        check(id != kNoLoan, "VLEND: the loan is lent");
        check(vloan.out(), "VLEND: the loan is out (in flight - not reclaimable, MEM-12)");
        check(vloan.loan_bytes() == 4096, "the loan carries the VLEND's bytes");
        // (the VLEND's give path gave the bytes to the encoder: the cache's releasable is the post-give
        //  state - the engine's give / take-back are the wire word's own steps, unchanged by this plan)
        experts.set_releasable(0);
        collect_log(broker);
        const GrowResult g = vloan.grow(kNoConv, Where::device, 0, 4096);
        check(g.outcome == GrowOutcome::wait_vision && g.granted == 0 && g.short_by == 4096,
              "the growth waits: the loan holds what is missing (MEM-5's one exception, D-031)");
        check(g_lines.empty(), "waiting gives nothing through the table");
        vloan.note_wait_vision();
        check(vloan.wait_vision_total() == 1, "the wait is counted once (saguaro_wait_vision_total)");
        vloan.note_wait_vision();
        check(vloan.wait_vision_total() == 2, "the counter adds up across waits");
        check(broker.loan_in_flight(id), "the loan is in flight while the encode runs");

        // 3. the encode's end (VRECLAIM): the loan reclaims; no loan between encodes (D-031)
        check(vloan.end(), "VRECLAIM: the loan reclaims at the encode's quiet point (ARCH 2.3)");
        check(!vloan.out(), "no loan between encodes (D-031)");
        check(!broker.loan_in_flight(id), "the loan is no longer in flight");
        check(!vloan.end(), "a second VRECLAIM reclaims nothing (the pair is closed)");
        experts.set_releasable(4096);   // (the cache's take-back grew it back - the engine's own step)
        collect_log(broker);
        const GrowResult g2 = vloan.grow(kNoConv, Where::device, 0, 4096);
        check(g2.outcome == GrowOutcome::granted && g2.granted == 4096,
              "after the encode the growth is granted: the bytes are the cache's to give again");
        check(g_lines.size() == 1 &&
                  g_lines[0] == "mem.give{from_owner=experts,bytes=4096,for_conv=none,rank=7}",
              "the give is the expert cache's, rank 7, one log line (MEM-7)");

        // 4. a second VLEND without its VRECLAIM closes the first loan (one encoder at a time)
        vloan.begin(0, 1000);
        vloan.begin(0, 2000);
        check(vloan.out(), "the new loan is out");
        check(vloan.loan_bytes() == 2000, "the loan carries the new VLEND's bytes");
        // (only the new loan is in flight - the first was closed: a growth of 3000 (both loans' bytes)
        //  is not waited for, one of 2000 (the new loan's bytes) is)
        const GrowResult g3 = vloan.grow(kNoConv, Where::device, 0, 3000);
        check(g3.outcome == GrowOutcome::needs_pause, "the closed loan's bytes are not held: 3000 is not waited for");
        const GrowResult g4 = vloan.grow(kNoConv, Where::device, 0, 2000);
        check(g4.outcome == GrowOutcome::wait_vision, "the new loan holds its 2000 bytes");
        vloan.end();
        check(!vloan.out(), "it reclaims too");

        // a zero-byte VLEND lends nothing (the Broker refuses the words; the glue says no loan)
        check(vloan.begin(0, 0) == kNoLoan && !vloan.out(), "a zero-byte VLEND lends nothing");
    }

    {   // 5a. parse_vover: the one interim line's shape ("VOVER <mib>", a nonnegative whole MiB).  A
        // malformed line is dropped with a note, never answered (fire-and-forget: the server never
        // reads an answer - an ERR would pollute the protocol stream)
        int64_t excess = -1;
        check(vl::parse_vover("VOVER 512", excess) && excess == 512LL << 20, "VOVER 512 -> 512 MiB");
        check(vl::parse_vover("VOVER 0", excess) && excess == 0, "VOVER 0 -> 0 bytes");
        check(vl::parse_vover("VOVER\t256", excess) && excess == 256LL << 20, "a tab separates the number");
        check(vl::parse_vover("VOVER   7", excess) && excess == 7LL << 20, "spaces separate it too");
        check(!vl::parse_vover("VOVER", excess), "VOVER alone: nothing to absorb");
        check(!vl::parse_vover("VOVER ", excess), "VOVER with no number");
        check(!vl::parse_vover("VOVER -1", excess), "a negative MiB is dropped");
        check(!vl::parse_vover("VOVER abc", excess), "a non-number is dropped");
        check(!vl::parse_vover("VOVER 5 6", excess), "trailing garbage is dropped");
        check(!vl::parse_vover("VOVERX 5", excess), "not the VOVER word");
        check(!vl::parse_vover("VRECLAIM", excess), "another command is not a VOVER");
        check(!vl::parse_vover("", excess), "an empty line is not a VOVER");
        check(!vl::parse_vover("VOVER 99999999999999999999", excess), "a number past int64 is dropped");
    }

    {   // 5b. the VOVER absorbed like foreign pressure (MEM-9: one mechanism): the table takes the excess
        // in order (MEM-13, D-026); the encode is never stopped for it.  The one vision.loan_overrun line
        // is the engine's half of the record; the Broker's mem.give lines name the gives beside it
        uint64_t free_now = 0;
        Broker broker([&](Where, int) { return free_now; });
        FakeEvictable kv(Owner::kv, 3, 1.0);
        FakeEvictable experts(Owner::experts, 7, 1.0);
        kv.set_releasable(1000 * MiB);
        experts.set_releasable(4096 * MiB);   // (the cache's total above the floor)
        broker.add(&kv);
        broker.add(&experts);
        vl::VisionLoan vloan(broker);
        vloan.begin(0, 2048 * MiB);
        experts.set_releasable(2048 * MiB);   // (the VLEND's give took the loan's bytes: the rest is left)
        collect_log(broker);
        const size_t absorbed = vloan.vover(Where::device, 0, 1500 * MiB);
        check(absorbed == 1500 * MiB, "the table took the whole excess");
        check(g_lines.size() == 2, "one line per give");
        check(g_lines[0] == "mem.give{from_owner=kv,bytes=1048576000,for_conv=none,rank=3}",
              "rank 3 first, for_conv none (the give is for a foreign process)");
        check(g_lines[1] == "mem.give{from_owner=experts,bytes=524288000,for_conv=none,rank=7}",
              "rank 7 second, partly");
        check(vloan.out(), "the encode carries on: the loan is still out (D-026)");
        check(vloan.loan_bytes() == 2048 * MiB, "the loan's bytes are the loan's");
        check(vl::vover_line(1500LL << 20, absorbed, vloan.loan_bytes()) ==
                  "vision.loan_overrun{excess_mib=1500, absorbed_mib=1500, loan_mib=2048}",
              "the one vision.loan_overrun line (the engine's half of MEM-13's record)");
        check(vl::vover_line(0, 0, 0) == "vision.loan_overrun{excess_mib=0, absorbed_mib=0, loan_mib=0}",
              "the line's shape with nothing absorbed");
        vloan.end();
        check(!vloan.out(), "the loan reclaims after the overrun was absorbed");
    }

    {   // 6. no loan out: the glue passes the Broker's other outcomes through - granted, needs_pause;
        // never a wait (MEM-5's exception is the in-flight loan's named case only)
        uint64_t free_now = 0;
        Broker broker([&](Where, int) { return free_now; });
        FakeEvictable experts(Owner::experts, 7, 1.0);
        broker.add(&experts);
        vl::VisionLoan vloan(broker);
        check(!vloan.end(), "no loan out: end() says nothing reclaimed");
        const GrowResult g = vloan.grow(kNoConv, Where::device, 0, 4096);
        check(g.outcome == GrowOutcome::needs_pause, "no loan: the growth is not waited for (needs_pause)");
        check(!vloan.out(), "and no loan is out");
        free_now = 8192;
        const GrowResult g2 = vloan.grow(kNoConv, Where::device, 0, 4096);
        check(g2.outcome == GrowOutcome::granted && g2.granted == 0, "free bytes: granted, nothing given");
        check(vloan.wait_vision_total() == 0, "no wait was counted");
    }

    std::printf("%s\n", g_fail == 0 ? "vlen_loan_test: ok" : "vlen_loan_test: FAILED");
    return g_fail == 0 ? 0 : 1;
}