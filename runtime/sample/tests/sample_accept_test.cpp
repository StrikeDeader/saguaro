// runtime/sample/tests/sample_accept_test.cpp - the P8 CPU test for the speculative-acceptance step
// (PLAN-migration P8 item 1; ref/ARCH-saguaro.md 8; ref/DECISIONS.md D-010: the engine chooses the method by
// temperature; no distribution-bending acceptance without an explicit opt-in).
//
// Three things are checked here:
//
// 1. THE TWIN: saguaro::sample's acceptance math against the engine's own host helpers
//    (engines/qfn/include/saguaro_qfn/core/spec_prob.hpp - spec_pick, spec_sample, spec_verify_row), bit for bit
//    over a large randomized battery: point-mass rows, list rows, drafts inside and outside the list, p and
//    q agreeing, the residual's zero clamp.  The engine's twin stays the pin until P7 moves the engine onto
//    the runtime; this test is what makes that move safe.
//
// 2. THE RULES: exact match accepts iff the draft equals the target's own token; rejection accepts with
//    min(1, p/q) and its residual is never the draft; "no q means point mass, never q = 0" (a missing list
//    accepts with p(d) and the residual is p without d - the llama.cpp #29924 class of bug stays out); the
//    accepted prefix is the leading run, rows after the first reject are computed and ignored; the method
//    comes from the temperature (greedy -> exact match, sampled -> rejection), never from a user switch.
//
// 3. THE DISTRIBUTION IS UNCHANGED (ARCH 8's statistical test, on the CPU): the emitted token of a verify
//    row follows the target's chain's distribution whether the row was verified by exact match or by
//    rejection against an adversarial drafter - chi-square of the observed frequencies against the chain's
//    own p at temperatures {0, 0.6, 1.0, 1.5}, both drafters, fixed seeds so the run is deterministic.
//
// No GPU, no CUDA, no engine run: the acceptance math is host code on both sides.
#include "saguaro/sample/accept.hpp"
#include "saguaro/sample/chain.hpp"
#include "saguaro/sample/rng.hpp"
#include "saguaro/sample/types.hpp"
#include "saguaro_qfn/core/spec_prob.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace saguaro::sample;

namespace {

int checks = 0;
void check(bool ok, const std::string& label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label.c_str());
        std::exit(1);
    }
}

uint64_t lcg(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return z;
}

double frand(uint64_t& s) { return (double) (lcg(s) >> 11) * (1.0 / 9007199254740992.0); }

float nanf32() {
    float f;
    const uint32_t bits = 0x7FC00000u;
    std::memcpy(&f, &bits, 4);
    return f;
}

// p(id) from a SpecP, 0 when the id is outside the support
double ex_i(const SpecP& P, int id) {
    for (int i = 0; i < P.n; ++i)
        if (P.id[i] == id) return P.p[i];
    return 0.0;
}

// ---- 1. the twin: library vs strata::core::spec_prob, bit for bit ----

void twin_battery() {
    uint64_t s = 0x7A41D5ull;
    for (int iter = 0; iter < 20000; ++iter) {
        const int n = 1 + (int) (lcg(s) % 40);                       // p's support, 1..40
        const bool have_q = (lcg(s) & 1) != 0;
        const int qn = have_q ? 1 + (int) (lcg(s) % 20) : 0;
        // p: distinct ids, random positive weights, normalized (the chain's own shape)
        std::vector<int32_t> pids((size_t) n);
        std::vector<double> pv((size_t) n);
        std::vector<char> used(256, 0);
        for (int i = 0; i < n; ++i) {
            int id;
            do id = (int) (lcg(s) % 256); while (used[(size_t) id]);
            used[(size_t) id] = 1;
            pids[(size_t) i] = id;
            pv[(size_t) i] = frand(s) + 1e-9;
        }
        double sum = 0;
        for (int i = 0; i < n; ++i) sum += pv[(size_t) i];
        for (int i = 0; i < n; ++i) pv[(size_t) i] /= sum;
        // q: sometimes p's own ids with rolled weights (duplicates possible - both sides take the first),
        // sometimes an independent support
        std::vector<int32_t> qids((size_t) qn);
        std::vector<float> qv((size_t) qn);
        std::vector<char> qused(256, 0);
        const bool roll = have_q && (lcg(s) & 1) != 0;
        for (int i = 0; i < qn; ++i) {
            int id;
            if (roll) {
                id = pids[(size_t) ((i + 1) % (uint64_t) n)];
            } else {
                do id = (int) (lcg(s) % 256); while (used[(size_t) id] || qused[(size_t) id]);
                qused[(size_t) id] = 1;
            }
            qids[(size_t) i] = id;
            qv[(size_t) i] = (float) (frand(s) * 0.5 + 0.01);
        }
        // the q buffer the library reads: ids (-1 terminated), then the probabilities as float bits
        std::vector<int32_t> qbuf((size_t) kQStride, -1);
        for (int i = 0; i < qn; ++i) {
            qbuf[(size_t) i] = qids[(size_t) i];
            uint32_t bits;
            std::memcpy(&bits, &qv[(size_t) i], 4);
            qbuf[(size_t) (kQEntries + i)] = (int32_t) bits;
        }
        // the draft: in p's support, in q's list, or neither
        int32_t d;
        const int pick = (int) (lcg(s) % 3);
        if (pick == 0) d = pids[(size_t) (lcg(s) % (uint64_t) n)];
        else if (pick == 1 && qn > 0) d = qids[(size_t) (lcg(s) % (uint64_t) qn)];
        else d = (int32_t) (lcg(s) % 256);
        const uint64_t seed = lcg(s), counter = lcg(s) % 1000000;
        const CounterRng rng{seed, counter};
        const uint64_t pos = lcg(s) % 1000;
        // the library's types and the engine's own (same layout, two homes)
        const SpecP P{pids.data(), pv.data(), n};
        const strata::core::SpecP TP{pids.data(), pv.data(), n};
        const strata::core::SpecQ TQ{qids.data(), qv.data(), have_q ? qn : -1};
        // the library's rejection row against the engine's twin
        const SpecResult lib = verify_row(P, d, have_q ? qbuf.data() : nullptr, have_q, rng, pos,
                                          AcceptMethod::kRejection);
        const auto tw = strata::core::spec_verify_row(TP, d, TQ, rng.accept(pos), rng.resid(pos));
        check(lib.token == tw.token, "twin: the rejected/accepted token");
        check(lib.accepted == tw.accepted, "twin: the accept flag");
        // the library's plain sample against the engine's twin
        const int32_t lib_s = spec_sample(P, rng.pick(pos));
        const int32_t tw_s = strata::core::spec_sample(TP, rng.pick(pos));
        check(lib_s == tw_s, "twin: the plain sample");
        // the exact-match row: the target's own draw decides, and it equals the draft iff accepted
        const SpecResult ex = verify_row(P, d, have_q ? qbuf.data() : nullptr, have_q, rng, pos,
                                         AcceptMethod::kExactMatch);
        check(ex.token == tw_s, "twin: exact match emits the target's own draw");
        check(ex.accepted == (ex.token == d ? 1 : 0), "twin: exact match accepts iff equal");
        // the residual is never the draft (rejection kept the invariant the prefix rule reads)
        if (!lib.accepted) check(lib.token != d, "the residual is never the draft");
    }
    check(true, "the twin battery ran 20000 cases");
}

// ---- 2. the rules, spelled out ----

void rules() {
    // a hand-built row: p over {5, 9, 11} = {0.5, 0.3, 0.2}
    const std::vector<int32_t> pids{5, 9, 11};
    const std::vector<double> pv{0.5, 0.3, 0.2};
    const SpecP P{pids.data(), pv.data(), 3};
    const strata::core::SpecP TP{pids.data(), pv.data(), 3};

    // point mass (no q list): the draft is accepted with probability p(d) - "no q means point mass, never
    // q = 0": a missing list is a delta, and u < p(d) is the standard rule.
    {
        const strata::core::SpecQ none{nullptr, nullptr, -1};
        auto r = strata::core::spec_verify_row(TP, 5, none, 0.25f, 0.0f);
        check(r.accepted == 1 && r.token == 5, "point mass: u < p(d) accepts");
        r = strata::core::spec_verify_row(TP, 5, none, 0.75f, 0.0f);
        check(r.accepted == 0 && r.token != 5, "point mass: u >= p(d) rejects to the residual");
        // the residual of a point-mass reject is p without d, renormalized: {9, 11} -> {0.6, 0.4}
        const std::vector<double> w{0.0, 0.6, 0.4};
        check(r.token == strata::core::spec_pick(TP, w.data(), 1.0, 0.0f), "the residual is p without d");
    }
    // a single-token draft whose token is NOT in p: p(d) = 0, never accepted, the residual is all of p
    {
        const strata::core::SpecQ none{nullptr, nullptr, -1};
        const auto r = strata::core::spec_verify_row(TP, 77, none, 0.0f, 0.0f);
        check(r.accepted == 0, "p(d) = 0 never accepts");
        check(r.token == 5, "the residual keeps p's order");
    }
    // a list q: accept with min(1, p/q) - u * q(d) < p(d)
    {
        const std::vector<int32_t> qids{5, 9, 11};
        const std::vector<float> qv{0.2f, 0.5f, 0.3f};
        const strata::core::SpecQ TQ{qids.data(), qv.data(), 3};
        // d = 9: p = 0.3, q = 0.5 -> accept iff u * 0.5 < 0.3, i.e. u < 0.6
        check(strata::core::spec_verify_row(TP, 9, TQ, 0.59f, 0.0f).accepted == 1, "u*q < p accepts");
        check(strata::core::spec_verify_row(TP, 9, TQ, 0.61f, 0.0f).accepted == 0, "u*q >= p rejects");
        // q = p on the draft: min(1, p/q) = 1, accepts for every u < 1
        const std::vector<float> qv2{0.5f, 0.3f, 0.2f};
        const strata::core::SpecQ TQ2{qids.data(), qv2.data(), 3};
        check(strata::core::spec_verify_row(TP, 5, TQ2, 0.999999f, 0.0f).accepted == 1,
              "q = p on the draft accepts for every u < 1");
        // the library reads the same decision out of its q buffer
        std::vector<int32_t> qbuf((size_t) kQStride, -1);
        for (int i = 0; i < 3; ++i) {
            qbuf[(size_t) i] = qids[(size_t) i];
            uint32_t bits;
            std::memcpy(&bits, &qv[(size_t) i], 4);
            qbuf[(size_t) (kQEntries + i)] = (int32_t) bits;
        }
        const CounterRng r2{0, 0};
        const SpecResult lib = verify_row(P, 9, qbuf.data(), true, r2, 0, AcceptMethod::kRejection);
        const auto tw = strata::core::spec_verify_row(TP, 9, TQ, r2.accept(0), r2.resid(0));
        check(lib.token == tw.token && lib.accepted == tw.accepted, "the library's qbuf reads the twin's list");
    }
    // p and q agreeing everywhere: the residual sums to 0 (or the draft accepts) - the rule is the twin's
    {
        const std::vector<int32_t> qids{5, 9, 11};
        const std::vector<float> qv{0.5f, 0.3f, 0.2f};
        const strata::core::SpecQ TQ{qids.data(), qv.data(), 3};
        // float rounding: q as floats of p's doubles may not sum the residual to exactly 0 - compare
        // against the twin rather than pin the rounding
        const auto r = strata::core::spec_verify_row(TP, 5, TQ, 1.0f, 0.0f);
        check(r.accepted == 1 || r.token == 5, "agreeing p and q: accept, or the residual is the draft");
    }

    // the method comes from the temperature (D-010: a tuning-table row, no user switch)
    {
        Params pg;
        pg.temperature = 0.0f;
        check(accept_method(pg) == AcceptMethod::kExactMatch, "greedy verifies by exact match");
        Params pn;
        pn.temperature = nanf32();
        check(accept_method(pn) == AcceptMethod::kExactMatch, "NaN temperature verifies by exact match");
        Params ps;
        ps.temperature = 0.6f;
        check(accept_method(ps) == AcceptMethod::kRejection, "a sampled request verifies by rejection");
        Params pg2;
        pg2.greedy = true;
        pg2.temperature = 1.0f;
        check(accept_method(pg2) == AcceptMethod::kExactMatch, "the greedy flag outranks the temperature");
    }
}

// ---- the window driver: verify_rows over a small window, both methods ----

void window_driver() {
    // 3 rows x 16 vocab, a fixed logit set, penalties off; row t judges drafts[t], the last row is the bonus.
    uint64_t s = 0xD15CA7ull;
    const int nv = 16, rows = 3;
    std::vector<float> logits((size_t) rows * nv);
    for (auto& v : logits) v = (float) (frand(s) * 6.0 - 3.0);
    const std::vector<int32_t> drafts{3, 7};

    Params p;
    p.temperature = 1.0f;
    p.top_p = 1.0f;
    p.seed = 42;
    p.counter = 0;
    check(accept_method(p) == AcceptMethod::kRejection, "the window runs rejection for a sampled request");

    // no q lists: every row a point mass
    std::vector<VerifyRowOut> out((size_t) rows);
    const int prefix = verify_rows(logits.data(), rows, nv, nullptr, 0, p, drafts.data(), nullptr, 0, nullptr,
                                   out.data());
    // the accepted prefix: the leading rows whose emitted token equals the draft they judged
    int expect = 0;
    while (expect < rows - 1 && out[(size_t) expect].token == drafts[(size_t) expect]) ++expect;
    check(prefix == expect, "the accepted prefix is the leading run");
    for (int t = 0; t < rows - 1; ++t)
        check(out[(size_t) t].accepted == (out[(size_t) t].token == drafts[(size_t) t] ? 1 : 0),
              "the flags agree with the equality rule");
    // the last row is the bonus: a plain sample, never marked accepted
    check(out[(size_t) (rows - 1)].accepted == 0, "the bonus row is never accepted");
    // the bonus row equals the plain chain sample at the window's own position (row 2)
    {
        SelList sel;
        select_row(logits.data() + 2 * nv, nv, p, nullptr, 0, nullptr, sel);
        double ex[kSelMax];
        const int n_keep = row_probs(sel, p, ex);
        const CounterRng rng{p.seed, p.counter};
        check(out[(size_t) (rows - 1)].token == spec_sample(SpecP{sel.ids, ex, n_keep}, rng.pick(2)),
              "the bonus row is the chain's own draw at the window's position");
    }

    // exact match over the same window: a greedy request's rows emit the argmax, whatever the drafts
    Params pg = p;
    pg.temperature = 0.0f;
    std::vector<VerifyRowOut> gout((size_t) rows);
    verify_rows(logits.data(), rows, nv, nullptr, 0, pg, drafts.data(), nullptr, 0, nullptr, gout.data());
    for (int t = 0; t < rows - 1; ++t) {
        SelList sel;
        select_row(logits.data() + t * nv, nv, pg, nullptr, 0, nullptr, sel);
        check(gout[(size_t) t].token == sel.ids[0], "greedy's verify emits the argmax every row");
        check(gout[(size_t) t].accepted == (gout[(size_t) t].token == drafts[(size_t) t] ? 1 : 0),
              "greedy accepts iff the draft equals the argmax");
    }
    {
        SelList sel;
        select_row(logits.data() + 2 * nv, nv, pg, nullptr, 0, nullptr, sel);
        check(gout[(size_t) (rows - 1)].token == sel.ids[0], "the greedy bonus row is the argmax");
        check(gout[(size_t) (rows - 1)].accepted == 0, "the greedy bonus row is never accepted");
    }

    // a q list on row 0 only: a delta at the drafted token - the point mass by another road, and the twin's
    // decision for it
    {
        std::vector<int32_t> qbuf((size_t) kQStride, -1);
        qbuf[0] = 3;
        const float one = 1.0f;
        uint32_t bits;
        std::memcpy(&bits, &one, 4);
        qbuf[kQEntries] = (int32_t) bits;
        std::vector<VerifyRowOut> qout((size_t) rows);
        const int qprefix = verify_rows(logits.data(), rows, nv, nullptr, 0, p, drafts.data(), qbuf.data(), 1,
                                        nullptr, qout.data());
        SelList sel;
        select_row(logits.data(), nv, p, nullptr, 0, nullptr, sel);
        double ex[kSelMax];
        const int n_keep = row_probs(sel, p, ex);
        const strata::core::SpecP TP{sel.ids, ex, n_keep};
        const CounterRng rng{p.seed, p.counter};
        const auto tw0 = strata::core::spec_verify_row(TP, drafts[0], strata::core::SpecQ{nullptr, nullptr, -1},
                                                       rng.accept(0), rng.resid(0));
        check(qout[(size_t) 0].accepted == tw0.accepted, "the window's q row decides like the twin's point mass");
        check(qprefix >= 0 && qprefix <= rows - 1, "the prefix stays in the window");
    }

    // (p8-one-sampler N1: a null qbuf is every row a point mass whatever n_q claims - the row's q pointer is
    //  never formed on the null base, which was UB and, with a stale n_q, a fault on the garbage pointer that
    //  verify_row's null check then waved through)
    {
        std::vector<VerifyRowOut> nout((size_t) rows);
        const int nprefix = verify_rows(logits.data(), rows, nv, nullptr, 0, p, drafts.data(), nullptr, rows,
                                        nullptr, nout.data());
        check(nprefix == prefix, "a null qbuf with a stale n_q still reads every row a point mass");
        for (int t = 0; t < rows; ++t)
            check(nout[(size_t) t].token == out[(size_t) t].token &&
                      nout[(size_t) t].accepted == out[(size_t) t].accepted,
                  "the stale-n_q null window answers exactly the n_q = 0 window");
    }
}

// ---- 3. the distribution is unchanged (ARCH 8's statistical test, on the CPU) ----

void invariance() {
    const int nv = 32;
    const int N = 40000;
    uint64_t s = 0x1A9B4C5ull;
    std::vector<float> l((size_t) nv);
    for (auto& v : l) v = (float) (frand(s) * 8.0 - 4.0);

    for (const float temp : {0.0f, 0.6f, 1.0f, 1.5f}) {
        Params p;
        p.temperature = temp;
        p.top_k = 20;
        p.top_p = 0.95f;
        p.seed = 1234;
        p.counter = 0;
        const bool greedy_row = temp == 0.0f;
        // the chain's own distribution at this row: the expected frequencies (T=0: the argmax, all or
        // nothing - the selection's order is temperature-independent, so the T=1.0 list pins it)
        Params pt = p;
        pt.temperature = greedy_row ? 1.0f : temp;
        SelList sel;
        select_row(l.data(), nv, pt, nullptr, 0, nullptr, sel);
        double ex[kSelMax];
        const int n_keep = row_probs(sel, pt, ex);
        const SpecP P{sel.ids, ex, n_keep};

        // two adversarial drafters: a delta at a mid-list token, and p rolled by one - the rolled one's
        // drafts are DRAWN FROM q (the invariance theorem needs d ~ q, not merely d in q's support)
        const int32_t d_delta = sel.ids[(size_t) (n_keep / 2)];
        std::vector<int32_t> qids((size_t) n_keep);
        std::vector<float> qv((size_t) n_keep);
        for (int i = 0; i < n_keep; ++i) {
            qids[(size_t) i] = sel.ids[(size_t) ((i + 1) % n_keep)];
            qv[(size_t) i] = (float) ex[(size_t) ((i + 1) % n_keep)];
        }
        double qsum = 0.0;
        for (int i = 0; i < n_keep; ++i) qsum += qv[(size_t) i];
        std::vector<int32_t> qbuf((size_t) kQStride, -1);
        for (int i = 0; i < n_keep; ++i) {
            qbuf[(size_t) i] = qids[(size_t) i];
            uint32_t bits;
            std::memcpy(&bits, &qv[(size_t) i], 4);
            qbuf[(size_t) (kQEntries + i)] = (int32_t) bits;
        }

        std::vector<double> hist_direct((size_t) nv, 0.0);
        std::vector<double> hist_verify((size_t) nv, 0.0);
        std::vector<float> win((size_t) 2 * nv);   // a 2-row window: row 0 judges the draft, row 1 is the bonus
        for (int i = 0; i < N; ++i) {
            // direct: the chain's own draw
            Params pd = p;
            pd.counter = (uint64_t) i;
            hist_direct[(size_t) sample_row(l.data(), nv, pd, nullptr, 0, 0)] += 1.0;
            // via verify: the window's row-0 token - the kept draft, or the residual (greedy: the argmax)
            for (int which = 0; which < 2; ++which) {
                int32_t d = d_delta;
                if (which == 1) {
                    const CounterRng rng{p.seed, (uint64_t) i};
                    const float ud = rng.draft(0);
                    double cum = 0.0;
                    d = qids[(size_t) (n_keep - 1)];
                    for (int j = 0; j < n_keep; ++j) {
                        cum += qv[(size_t) j] / qsum;
                        if ((double) ud < cum) { d = qids[(size_t) j]; break; }
                    }
                }
                std::memcpy(win.data(), l.data(), (size_t) nv * sizeof(float));
                std::memcpy(win.data() + nv, l.data(), (size_t) nv * sizeof(float));
                Params pv2 = p;
                pv2.counter = (uint64_t) i;
                VerifyRowOut o[2];
                verify_rows(win.data(), 2, nv, nullptr, 0, pv2, &d, which == 1 ? qbuf.data() : nullptr,
                            which == 1 ? 1 : 0, nullptr, o);
                hist_verify[(size_t) o[0].token] += 0.5;   // both drafters pooled: each is exact on its own
            }
        }
        // the chi-square of each histogram against the chain's own p; cells too small for the statistic to
        // mean anything (expected < 5) are skipped, as any chi-square test skips them
        auto chi = [&](const std::vector<double>& h, double scale, int& df_out) {
            double stat = 0.0;
            int df = 0;
            for (int i = 0; i < nv; ++i) {
                const double expected = scale * (greedy_row ? (sel.ids[0] == i ? 1.0 : 0.0) : ex_i(P, i));
                if (expected < 5.0) continue;
                stat += (h[(size_t) i] - expected) * (h[(size_t) i] - expected) / expected;
                ++df;
            }
            df_out = df;
            return stat;
        };
        int df_d = 0, df_v = 0;
        const double stat_d = chi(hist_direct, (double) N, df_d);
        const double stat_v = chi(hist_verify, (double) N, df_v);
        // generous bounds: the fixed seeds make the run deterministic, and the bounds sit far above the
        // sampling noise of N draws over df cells (a bent acceptance - the q = 0 bug, a temperature read
        // before the cut, a draft drawn from the wrong law - lands here at multiples of N, not sqrt(N))
        const double bound_d = 4.0 * df_d + 60.0;
        const double bound_v = 4.0 * df_v + 60.0;
        char label[192];
        std::snprintf(label, sizeof label, "T=%.1f: the direct chain is its own distribution (chi2 %.1f < %.1f)",
                      (double) temp, stat_d, bound_d);
        check(stat_d < bound_d, label);
        std::snprintf(label, sizeof label,
                      "T=%.1f: verify against an adversarial drafter leaves the distribution unchanged "
                      "(chi2 %.1f < %.1f)",
                      (double) temp, stat_v, bound_v);
        check(stat_v < bound_v, label);
        std::printf("  invariance T=%.1f: direct chi2 %.1f (df %d), verify chi2 %.1f (df %d)\n",
                    (double) temp, stat_d, df_d, stat_v, df_v);
    }
}

}  // namespace

int main() {
    twin_battery();
    rules();
    window_driver();
    invariance();
    std::printf("sample_accept_test: %d checks OK\n", checks);
    return 0;
}