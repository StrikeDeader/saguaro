// runtime/sample/include/saguaro/sample/accept.hpp - the speculative-acceptance step (PLAN-migration P8
// item 1; ref/ARCH-saguaro.md 8; ref/DECISIONS.md D-010).  BOTH methods here are EXACT: the distribution of
// every emitted token is the target's chain, whatever the drafter proposed - there is no distribution-bending
// acceptance anywhere in this file, and none may be added without an explicit opt-in (D-010's lossy seam is
// Turbo's, ARCH 8.1 / D-034, not this).
//
// The math is QFN's, transcribed: strata::core::spec_prob.hpp's host helpers (spec_pick, spec_sample,
// spec_verify_row) and the device window kernel's lane-0 decision (sampler.cu's `spec_verify_merge_kernel`).
// `runtime/sample/tests/sample_accept_test.cpp` runs both transcriptions against each other over a fixture
// battery - the engine's twin stays the pin until P7 moves the engine onto this file.
//
//   exact match: accept a draft iff it equals the token the target's own chain samples at that position.
//   rejection:   accept with min(1, p/q), else resample from norm(max(0, p - q)); a single-token draft (the
//                drafter's argmax, prompt lookup, suffix) has q = 1 on the drafted token - "NO q MEANS POINT
//                MASS, NEVER q = 0": treating a missing list as q = 0 would reject every such draft
//                (the llama.cpp #29924 class of bug).
//
// p is the TARGET'S post-chain distribution - penalties, top_k, top_p, min_p and temperature, renormalised
// (chain.hpp's `row_probs`), never the raw softmax.  q is the drafter's own chain over the draft head's
// logits, a sparse list of at most 64 (id, probability) pairs; a row's q buffer is `kQStride` int32 slots:
// 64 token ids (-1 ends the list), then the 64 probabilities as float bits (spec_prob.hpp's kSpecQStride).
//
// THE VERIFY ROWS ARE INDEPENDENT: row t of a window at pos0 judges draft t (token t + 1 of the window) with
// its own uniforms, from three disjoint Philox counter spaces keyed by the row's position (rng.hpp's
// kCtrPick / kCtrAccept / kCtrResid, the drafter's own draw kCtrDraft).  A row writes the draft when it
// accepts and the residual sample (never the draft) when it rejects, so the caller's loop over the accepted
// prefix takes exactly the accepted drafts and the first non-accepted row's token is the bonus token.  Rows
// after the first reject are computed and ignored, as the device's are.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "saguaro/sample/chain.hpp"
#include "saguaro/sample/mask.hpp"
#include "saguaro/sample/rng.hpp"
#include "saguaro/sample/types.hpp"

namespace saguaro::sample {

/// One q row = 128 int32 slots: 64 token ids (-1 ends the list), then the 64 probabilities as float bits
/// (strata::core::spec_prob.hpp's kSpecQEntries / kSpecQStride - the same layout, one home).
inline constexpr int kQEntries = 64;
inline constexpr int kQStride = 2 * kQEntries;

/// The post-chain distribution of a row: `n` ids and their probabilities (double, the sampler's own `ex`).
struct SpecP {
    const int32_t* id;
    const double* p;
    int n;
};

/// The drafter's list for the row (n < 0: no list, a point mass at the draft).
struct SpecQ {
    const int32_t* id;
    const float* q;
    int n;
};

struct SpecResult {
    int32_t token;
    int accepted;   // 1: the draft was kept
};

/// The inverse-CDF pick over weights w[i] / sum: the first id whose cumulative weight overtakes `u`, else the
/// last id with a positive weight, else the list's last id (spec_prob.hpp's spec_pick).
inline int32_t spec_pick(const SpecP& P, const double* w, double sum, float u) {
    double cum = 0.0;
    int last = -1;
    for (int i = 0; i < P.n; ++i) {
        if (!(w[i] > 0.0)) continue;
        last = i;
        cum += w[i] / sum;
        if ((double) u < cum) return P.id[i];
    }
    return last >= 0 ? P.id[last] : P.id[P.n > 0 ? P.n - 1 : 0];
}

/// A plain sample from p (no draft on this row: the last row of a window) - the inverse-CDF pick over the
/// normalised probabilities.  Matches the sampler's tail (spec_prob.hpp's spec_sample).
inline int32_t spec_sample(const SpecP& P, float u_pick) {
    double cum = 0.0;
    int32_t pick = P.id[P.n > 0 ? P.n - 1 : 0];
    for (int i = 0; i < P.n; ++i) {
        cum += P.p[i];
        if ((double) u_pick < cum) { pick = P.id[i]; break; }
    }
    return pick;
}

/// One verify row with a draft `d`: accept with min(1, p(d)/q(d)), else the residual sample from
/// norm(max(0, p - q)) (spec_prob.hpp's spec_verify_row, and the device kernel's dec 1/2 branches).
inline SpecResult spec_verify_row(const SpecP& P, int32_t d, const SpecQ& Q, float u_accept, float u_resid) {
    double pd = 0.0;
    for (int i = 0; i < P.n; ++i)
        if (P.id[i] == d) { pd = P.p[i]; break; }
    double qd = -1.0;   // < 0: point mass
    if (Q.n >= 0)
        for (int i = 0; i < Q.n; ++i)
            if (Q.id[i] == d) { qd = (double) Q.q[i]; break; }
    const bool point = !(qd > 0.0);   // no list, or d is not in it (it always is for a drafted token)
    const bool accept = pd > 0.0 && (point ? (double) u_accept < pd : (double) u_accept * qd < pd);
    if (accept) return {d, 1};
    // the residual over p's support: max(0, p - q) (q = delta at d for a point mass: p without d)
    double w[kSelMax];
    double sum = 0.0;
    const int n = P.n < kSelMax ? P.n : kSelMax;
    for (int i = 0; i < n; ++i) {
        double wi;
        if (point) {
            wi = P.id[i] == d ? 0.0 : P.p[i];
        } else {
            double qi = 0.0;
            for (int j = 0; j < Q.n; ++j)
                if (Q.id[j] == P.id[i]) { qi = (double) Q.q[j]; break; }
            wi = P.p[i] - qi;
            if (wi < 0.0) wi = 0.0;
        }
        w[i] = wi;
        sum += wi;
    }
    if (!(sum > 0.0)) return {d, 1};   // p and q agree everywhere (rounding): the draft is as likely as it can be
    return {spec_pick(SpecP{P.id, P.p, n}, w, sum, u_resid), 0};
}

// The acceptance method (ref/ARCH-saguaro.md 8): "The method is a tuning-table row keyed by temperature band
// and arch.  There is no user switch."  Both values are EXACT methods - the choice is speed and drafter
// quality, never correctness - so the default row here is D-010's reading of it: a greedy request verifies by
// exact match (the drafter's argmax drafts are point masses and the target's own draw decides), a sampled
// request by rejection (the standard speculative-sampling rule; a row without a q list is a point mass, which
// rejection handles exactly).  The engine's tuning table may key the band by arch as well; what it may NOT do
// is pick anything outside this enum - a lossy method is an explicit opt-in elsewhere (D-010's seam, D-034's
// Turbo), never a sampling-chain surprise.
enum class AcceptMethod { kExactMatch, kRejection };

inline AcceptMethod accept_method(const Params& p) {
    return greedy_request(p) ? AcceptMethod::kExactMatch : AcceptMethod::kRejection;
}

// One row's verdict from its buffers: `qbuf` is the row's kQStride-slot q list (null when the row has none -
// a point mass), `has_q` the row's slot in the window's q buffer (row t < n_q, spec_prob's rule).  `pos` is
// the row's absolute position (Params::counter + t).  Transcription of `spec_verify_merge_kernel`'s lane-0
// decision for a rejection row and of the exact-match rule for the other.
inline SpecResult verify_row(const SpecP& P, int32_t d, const int32_t* qbuf, bool has_q, const CounterRng& rng,
                             uint64_t pos, AcceptMethod method) {
    if (d < 0) {   // no draft on this row: the plain sample, the exact-match sampler's own draw
        const float u = rng.pick(pos);
        return {spec_sample(P, u), 0};
    }
    if (method == AcceptMethod::kExactMatch) {
        const float u = rng.pick(pos);
        const int32_t tok = spec_sample(P, u);
        return {tok, tok == d ? 1 : 0};
    }
    double pd = 0.0;
    for (int i = 0; i < P.n; ++i)
        if (P.id[i] == d) { pd = P.p[i]; break; }
    double qd = -1.0;
    if (has_q && qbuf != nullptr) {
        // The float half is written as int32 bits by the drafter's kernel and read back through a memcpy -
        // the same bits, without the strict-aliasing question the device's cast raises on the host.
        float qp[kQEntries];
        for (int i = 0; i < kQEntries; ++i) std::memcpy(&qp[i], qbuf + kQEntries + i, sizeof(float));
        for (int j = 0; j < kQEntries && qbuf[j] >= 0; ++j)
            if (qbuf[j] == d) { qd = (double) qp[j]; break; }
    }
    const bool point = !(qd > 0.0);
    const float u_accept = rng.accept(pos);
    const bool accept = pd > 0.0 && (point ? (double) u_accept < pd : (double) u_accept * qd < pd);
    if (accept) return {d, 1};
    double w[kSelMax];
    double sum = 0.0;
    const int n = P.n < kSelMax ? P.n : kSelMax;
    for (int i = 0; i < n; ++i) {
        double wi;
        if (point) {
            wi = P.id[i] == d ? 0.0 : P.p[i];
        } else {
            double qi = 0.0;
            for (int j = 0; j < kQEntries && qbuf[j] >= 0; ++j) {
                float qp;
                std::memcpy(&qp, qbuf + kQEntries + j, sizeof(float));
                if (qbuf[j] == P.id[i]) { qi = (double) qp; break; }
            }
            wi = P.p[i] - qi;
            if (wi < 0.0) wi = 0.0;
        }
        w[i] = wi;
        sum += wi;
    }
    if (!(sum > 0.0)) return {d, 1};   // p and q agree everywhere (rounding): the draft is as likely as it can be
    const float u_resid = rng.resid(pos);
    return {spec_pick(SpecP{P.id, P.p, n}, w, sum, u_resid), 0};
}

// One row's verdict out (the caller's window slot): the token and whether the draft was kept.
struct VerifyRowOut {
    int32_t token;
    int accepted;
};

// A verify window on the host: `logits` is (n_rows, n_vocab) - cell 0 of each row, the target's own logits at
// the position that judges draft t - and row t judges `drafts[t]` for t < n_rows - 1; the LAST row is the
// bonus token's plain sample, as the device's is (`d = t < T - 1 ? dtok[t] : -1`).  `qbuf` holds the first
// `n_q` rows' kQStride-slot lists (null: every row a point mass); `history` is (n_rows, history_len), built
// by `penalty_rows` so drafting cannot change which tokens are penalised.  Returns the accepted prefix
// length: the drafts before the first reject (the bonus row never counts), the number the caller's
// `while (a < T-1 && ...)` loop would have taken.
inline int verify_rows(const float* logits, int n_rows, int n_vocab, const int* history, int history_len,
                       const Params& p, const int32_t* drafts, const int32_t* qbuf, int n_q,
                       const MaskHook* mask, VerifyRowOut* out) {
    if (n_rows <= 0 || n_vocab <= 0) return 0;
    const AcceptMethod method = accept_method(p);
    const bool greedy = greedy_request(p);
    const CounterRng rng{p.seed, p.counter};
    for (int t = 0; t < n_rows; ++t) {
        const float* l = logits + (size_t) t * (size_t) n_vocab;
        const int32_t d = t < n_rows - 1 ? drafts[t] : -1;
        if (greedy) {
            // A greedy request's window is the engine's greedy path: the target's own chain emits the argmax
            // (no Philox draw, and a q list is irrelevant - its point mass accepts iff d == p's delta), so
            // exact match compares the draft against the argmax and the bonus row IS an argmax row.
            const int32_t tok = (int32_t) greedy_row(l, n_vocab, p,
                                                     history != nullptr ? history + (size_t) t * (size_t) history_len
                                                                        : nullptr,
                                                     history_len, mask);
            out[t] = VerifyRowOut{tok, d >= 0 && tok == d ? 1 : 0};
            continue;
        }
        SelList sel;
        select_row(l, n_vocab, p,
                   history != nullptr ? history + (size_t) t * (size_t) history_len : nullptr, history_len,
                   mask, sel);
        double ex[kSelMax];
        const int n_keep = row_probs(sel, p, ex);
        const SpecP P{sel.ids, ex, n_keep};
        // (p8-one-sampler N1: form the row's q pointer only where there is one - arithmetic on a null qbuf,
        //  or past the last list (t >= n_q), is UB; verify_row reads a null row pointer as a missing list,
        //  the point mass it already is)
        const int32_t* row_q = (qbuf != nullptr && t < n_q) ? qbuf + (size_t) t * kQStride : nullptr;
        const SpecResult r = verify_row(P, d, row_q, t < n_q, rng, (uint64_t) t, method);
        out[t] = VerifyRowOut{r.token, r.accepted};
    }
    int a = 0;
    while (a < n_rows - 1 && out[a].accepted) ++a;
    return a;
}

}  // namespace saguaro::sample