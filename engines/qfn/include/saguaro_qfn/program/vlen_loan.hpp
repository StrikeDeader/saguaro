// include/saguaro_qfn/program/vlen_loan.hpp - the vision loan as a Broker loan (p3-vision-loan-engine,
// PLAN-migration P3 item 10, the engine half; ref/ARCH-saguaro.md 5.8; SPEC MEM-5, MEM-12, MEM-13;
// DECISIONS D-026, D-031; P3-BREAKDOWN Q12).
//
// The VLEND / VRECLAIM wire words keep their meaning; inside them the engine now carries the loan
// through the Broker (p3-broker-lib): at a VLEND the expert VRAM cache (MEM-7 rank 7) lends the
// picture encoder's process the bytes on the card, and at the encode's end (the VRECLAIM) the loan
// reclaims and the bytes are back with the lender.  Between encodes there is no loan and the bytes
// belong to the expert cache (D-031).  While the loan is out it is not reclaimable: a K/V growth
// that needs those bytes gets wait_vision and waits for the encode - MEM-5's one named exception -
// counted saguaro_wait_vision_total (an INFO counter; no Monitor change).
//
// The pure half of the wiring (the vlen_pause / vlen_preempt pattern): no GPU, no clock, no
// environment read.  The serve thread drives it - the stdin reader only sets atomics - the Broker's
// own threading rule (ARCH 2.1, 5.3: one thread calls it; there is no internal lock).
#pragma once

#include "saguaro/mem/broker.hpp"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

namespace strata::program::vlen_loan {

using saguaro::mem::Broker;
using saguaro::mem::ConvId;
using saguaro::mem::GrowResult;
using saguaro::mem::Loan;
using saguaro::mem::LoanId;
using saguaro::mem::kNoLoan;

// The loan's words (ARCH 5.8, MEM-12, D-031): the lender is the expert VRAM cache (Owner::experts,
// MEM-7 rank 7 - the bytes it gives at a VLEND are the bytes of its cache), the borrower the vision
// tower's process (Owner::vision), on the card; the reclaim phase is the encode's end (the
// VRECLAIM's wire word), never before (MEM-5's exception is this rule's named case).
inline Loan loan_words(int dev, size_t bytes) {
    Loan l;
    l.lender = saguaro::mem::Owner::experts;
    l.borrower = saguaro::mem::Owner::vision;
    l.where = saguaro::mem::Where::device;
    l.dev = dev;
    l.bytes = bytes;
    l.reclaim = saguaro::mem::QuietPoint::encode_end;
    l.name = "vision";
    return l;
}

// "VOVER <mib>" (P3-BREAKDOWN Q12, MEM-13): the server's one interim line for an encode that used
// more than its loan - the excess in whole MiB, absorbed by the engine through the give-way table in
// order.  Fire-and-forget: it has no answer line and the server never reads one, so a malformed
// line is dropped, never answered (an ERR would pollute the protocol stream the server reads).
// true + the excess bytes when the line is one; false otherwise.
inline bool parse_vover(std::string_view line, int64_t& excess_b) {
    if (line.rfind("VOVER", 0) != 0) return false;
    if (line.size() > 5 && line[5] != ' ' && line[5] != '\t') return false;   // (not "VOVER" followed by a space)
    const char* s = line.data() + 5;
    while (*s == ' ' || *s == '\t') ++s;
    if (*s == '\0') return false;   // ("VOVER" alone: nothing to absorb)
    char* e = nullptr;
    errno = 0;
    const long long mib = std::strtoll(s, &e, 10);
    if (e == s || *e != '\0' || mib < 0 || errno == ERANGE) return false;   // (a bad number, or one past int64: dropped)
    excess_b = mib << 20;
    return true;
}

// The one vision.loan_overrun line (MEM-13, ARCH 5.8): the engine's absorption record - what the
// line asked for, what the table took, and what the loan was.  The server logs its own full line
// (proc, loan, used, picture_wh - it owns the encoder's telemetry); this is the engine's half, the
// house logger's shape (the Broker's mem.give lines are the gives it names beside it).
inline std::string vover_line(int64_t excess_b, size_t absorbed_b, size_t loan_b) {
    std::string s = "vision.loan_overrun{excess_mib=";
    s += std::to_string(excess_b >> 20);
    s += ", absorbed_mib=";
    s += std::to_string(absorbed_b >> 20);
    s += ", loan_mib=";
    s += std::to_string(loan_b >> 20);
    s += "}";
    return s;
}

// The lend / reclaim glue over the Broker (plan step 1): one vision loan at a time (the server pairs
// VLEND / VRECLAIM), the wait counter MEM-5's exception counts, and the VOVER absorption (MEM-13).
class VisionLoan {
public:
    explicit VisionLoan(Broker& broker) : broker_(broker) {}

    // A VLEND: the loan goes out - in flight from here it is not reclaimable (MEM-5's one named
    // exception, D-031).  A second VLEND without its VRECLAIM closes the first loan (that encode is
    // over - the server runs one encoder at a time) before the new one goes out.  kNoLoan: no loan
    // (0 bytes, or the Broker refused the words).
    LoanId begin(int dev, size_t bytes) {
        if (out()) end();
        id_ = broker_.lend(loan_words(dev, bytes));
        dev_ = dev;
        bytes_ = bytes;
        return id_;
    }

    // The encode's end (the VRECLAIM): the loan's quiet point (ARCH 2.3) - from here it is
    // reclaimable (MEM-12), and reclaiming it is never refused (the MEM-5 exception is the in-flight
    // phase, which note_quiet ends).  The bytes are back with the lender: the expert cache's
    // take-back gives them room again.  false: no loan was out.
    bool end() {
        if (id_ == kNoLoan) return false;
        broker_.note_quiet(saguaro::mem::QuietPoint::encode_end, saguaro::mem::Where::device, dev_);
        const bool ok = broker_.reclaim(id_);
        id_ = kNoLoan;
        return ok;
    }

    // A loan is out (in flight): not reclaimable, and its bytes are not the lender's to give - grow()
    // never counts or gives them (the MEM-5 exception is this rule's named case).
    bool out() const { return id_ != kNoLoan && broker_.loan_in_flight(id_); }

    // The bytes the last VLEND asked the loan to carry (0: no VLEND yet) - the VOVER line's loan_mib.
    // The loan's state is not the question: the server sends VOVER after the encode, so it can arrive
    // after the VRECLAIM reclaimed the loan (the bytes the encode overran are the last lend's).
    size_t loan_bytes() const { return bytes_; }

    // The K/V growth asking for bytes: the Broker's answer (MEM-5, MEM-7) - granted, wait_vision
    // (the loan holds what is missing: the growth waits for the encode to finish, seconds,
    // heartbeats, D-031) or needs_pause (the scheduler's ranks 8/9).  Never "refused".
    GrowResult grow(ConvId conv, saguaro::mem::Where where, int dev, size_t bytes) {
        return broker_.grow(conv, where, dev, bytes);
    }

    // The VOVER absorbed like foreign pressure (MEM-9: one mechanism): the Broker's table takes the
    // excess in order (MEM-13, D-026).  Returns the bytes given; the caller says the one
    // vision.loan_overrun line (vover_line).  The encode is never stopped for it (D-026).
    size_t vover(saguaro::mem::Where where, int dev, size_t excess) {
        return broker_.external_pressure(where, dev, excess);
    }

    // MEM-5's counter: a K/V growth that waited for the encode (saguaro_wait_vision_total - the INFO
    // counter the engine prints; no Monitor change).
    void note_wait_vision() { ++wait_vision_total_; }
    uint64_t wait_vision_total() const { return wait_vision_total_; }

private:
    Broker& broker_;
    LoanId id_ = kNoLoan;
    int dev_ = saguaro::mem::kNoDevice;
    size_t bytes_ = 0;
    uint64_t wait_vision_total_ = 0;
};

}  // namespace strata::program::vlen_loan