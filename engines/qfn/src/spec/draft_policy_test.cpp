// src/spec/draft_policy_test.cpp - DraftPolicy: when does a lookup window beat the MTP's?
//
// Simulated rounds with the costs measured on the RTX 5070 (window-cost: ~10 ms more per token) check that
//   1. with no lookup proposal the MTP window is kept;
//   2. lookup drafts that are mostly rejected stop being taken (their bucket's rate falls);
//   3. lookup drafts that are always accepted are taken, and the window grows with them;
//   4. match-length buckets learn separately (short matches failing does not stop long ones);
//   5. the policy never proposes a window beyond its cap;
//   6. the two ports from basalt's draft policy: the calibrated acceptance prior (a6052564) and the DraftRule
//      controller's survival blend (a NInfer port, Apache-2.0) - and that the default path is untouched.
// burst-a adds the streak trigger's checks and the on/off greedy-identity simulation (SAGUARO_BURST_EDIT).
// burst-b1 adds the wide cap's checks (SAGUARO_BURST_WIDE): the tables reach kVerifyWideMaxT, the unmeasured
// wide window probes and is priced by its measurements, the streak's "full" is the wide cap.  burst-b2 raises
// the cap to 64 and adds the AIMD bet's checks (SAGUARO_BURST_BET).
#include "saguaro_qfn/spec/draft_policy.hpp"
#include "saguaro_qfn/spec/suffix_drafter.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using strata::spec::DraftPolicy;
using strata::spec::SuffixDrafter;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
double cost(int t) { return 19.0 + 10.5 * (t - 1); }   // ms per round, measured shape

// burst-a: the engine's no-MTP solo loop under simulate()'s round semantics - propose, the policy picks the
// window, verify accepts the longest matching draft prefix, commit a + 1.  Both arms commit exactly the
// target (verify is exact), so the committed streams must be identical with the switch on vs off; only the
// round counts may move.  burst-b2: `bet` arms the AIMD bet at the wide cap - the committed stream must not
// move there either (the bet only chooses which window is verified), and max_width says how far the bet carried
// the window.
struct BurstSim { std::vector<int32_t> toks; long rounds = 0; long armed = 0; long max_width = 0; };

BurstSim simulate_burst(const std::vector<int32_t>& history, const std::vector<int32_t>& target, bool burst,
                        bool bet = false) {
    const int cap = bet ? strata::kernels::kVerifyWideMaxT : 8;
    SuffixDrafter d(3, bet ? 64 : 32, history.size() + target.size() + 16);
    DraftPolicy p(cap);
    if (burst) { d.set_burst_edit(true); p.set_burst_edit(true); }
    if (bet) p.set_bet(true);
    d.append(history.data(), history.size());
    BurstSim s;
    std::vector<int32_t> draft((size_t) cap);
    size_t i = 0;
    while (i < target.size()) {
        d.set_burst_active(p.burst_active());
        if (d.burst_active()) ++s.armed;   // the re-lock was consulted this round
        int T = 1;   // no --mtp: one token a round unless a lookup draft fires
        const int k = d.propose(bet ? 63 : 7, draft.data());
        const int match = d.last_match();
        if (k > 0) {
            const DraftPolicy::Pick pk = p.choose(1, k, match);
            if (pk.lookup) T = pk.t;
        }
        int a = 0;
        while (a < T - 1 && i + a < target.size() && draft[(size_t) a] == target[i + (size_t) a]) ++a;
        const size_t commit = std::min(target.size() - i, (size_t) a + 1);
        d.append(&target[i], commit);
        i += commit;
        s.toks.insert(s.toks.end(), &target[i - commit], &target[i]);
        s.max_width = std::max(s.max_width, (long) T);
        ++s.rounds;
        p.observe(T > 1, T, a, match, cost(T));
    }
    return s;
}
}  // namespace

int main() {
    std::printf("draft_policy_test\n");
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));   // MTP windows of 4: 3 tokens each
        const DraftPolicy::Pick k = p.choose(4, 0, 0);
        check(!k.lookup && k.t == 4, "no proposal: the MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));
        for (int t = 2; t <= 6; ++t) p.observe(false, t, 0, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 0, 4, cost(6));      // short matches, all rejected
        check(p.lookup_rate(4) < 0.15, "rejected short-match drafts: their rate falls below 0.15");
        check(!p.choose(4, 5, 4).lookup, "rejected short-match drafts: no longer taken");
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 5, 30, cost(6));     // long matches, all accepted
        check(p.lookup_rate(30) > 0.9, "accepted long-match drafts: their rate rises above 0.9");
        const DraftPolicy::Pick k = p.choose(4, 5, 30);
        check(k.lookup && k.t == 6, "accepted long matches: the full lookup window is taken");
        check(!p.choose(4, 5, 4).lookup, "buckets are separate: short matches still not taken");
        check(p.choose(4, 20, 30).t <= 6, "never beyond the window cap");
    }
    {
        DraftPolicy p(8);
        for (int i = 0; i < 50; ++i) p.observe(false, 3, 2, 0, cost(3));      // a very good MTP: 3 of 3 tokens
        for (int t = 2; t <= 8; ++t) p.observe(false, t, t - 1, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 4, 2, 8, cost(4));       // lookup at q ~ 0.67
        check(!p.choose(3, 7, 8).lookup, "a mediocre lookup does not replace a strong MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 3, 0, cost(4));      // a near-perfect MTP, only size 4 seen
        const DraftPolicy::Pick k = p.choose(4, 5, 40);
        check(k.lookup && k.t == 6, "an unmeasured size is probed for a confident lookup");
        for (int i = 0; i < 3; ++i) p.observe(true, 6, 5, 40, 3.0 * cost(6));   // it turns out very expensive
        check(!p.choose(4, 5, 40).lookup, "after the probes, the measured cost decides");
    }
    {   // a rewrite of earlier text on one RX 9070 XT: the first 5-row window runs cold, the later ones do not
        DraftPolicy p(8);
        for (int i = 0; i < 200; ++i) p.observe(false, 3, 1, 0, 18.5);
        int wide = 0;
        for (int i = 0; i < 60; ++i) {
            const auto k = p.choose(3, 4, 20 + i);
            check(k.lookup, "a sure copy is taken");
            wide += k.t == 5 ? 1 : 0;
            p.observe(true, k.t, k.t - 1, 20 + i, k.t == 5 ? (wide == 1 ? 37.3 : 26.0) : 22.5);
        }
        check(wide >= 55, "one cold window does not price the full copy out");
    }
    {
        // #1252: a wide size priced high in one slow stretch is measured again after a while
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 3, 0, cost(4));      // a strong MTP
        for (int t = 2; t <= 6; ++t) for (int i = 0; i < 4; ++i) p.observe(false, t, t - 1, 0, cost(t));
        for (int i = 0; i < 6; ++i) p.observe(true, 6, 5, 40, 4.0 * cost(6));  // the wide size, in a slow stretch
        for (int i = 0; i < 30; ++i) p.observe(true, 4, 3, 40, cost(4));       // and the short window's rate is fine
        bool saw6 = false;
        for (int i = 0; i < 400 && !saw6; ++i) {
            const DraftPolicy::Pick k = p.choose(4, 5, 40);
            if (k.lookup && k.t == 6) { saw6 = true; p.observe(true, 6, 5, 40, cost(6)); }
            else p.observe(k.lookup, k.t, k.t - 1, 40, cost(k.t));
        }
        check(saw6, "a stale wide size is tried again within a few hundred rounds");
    }
    {
        // --lookup-chain: rows cheap (UMA-like) and the chain always accepted -> chained; rows dear or the chain
        // always rejected -> not
        auto cheap = [](int t) { return 40.0 + 2.0 * (t - 1); };
        DraftPolicy p(8);
        for (int t = 2; t <= 8; ++t)
            for (int i = 0; i < 5; ++i) p.observe(false, t, 1, 0, cheap(t));
        for (int i = 0; i < 30; ++i) p.observe(false, 4, 2, 0, cheap(4));
        for (int i = 0; i < 30; ++i) p.observe_chain(4, 3, 6, 12, cheap(7));    // every chained token accepted
        check(p.chain(4, 0.9, 3, 12) == 3, "chain: cheap rows, always accepted -> all 3 chained");
        DraftPolicy q(8);
        for (int t = 2; t <= 8; ++t)
            for (int i = 0; i < 5; ++i) q.observe(false, t, 1, 0, cost(t));
        for (int i = 0; i < 30; ++i) q.observe_chain(4, 3, 3, 4, cost(7));       // reached, never accepted
        check(q.chain(4, 0.9, 3, 4) == 0, "chain: dear rows, never accepted -> none");
        check(q.chain(4, 0.9, 0, 4) == 0 && q.chain(8, 1.0, 3, 40) == 0, "chain: nothing proposed / no room -> none");
    }
    {
        // The stale-size check must also run when a shorter chain already pays. Synthetic costs isolate the
        // selection policy: even a size that stays expensive is retried, but only once per stale interval.
        DraftPolicy p(6);
        for (int i = 0; i < 3; ++i) p.observe(false, 4, 3, 0, 40.0);
        for (int i = 0; i < 3; ++i) p.observe_chain(4, 1, 4, 40, 42.0);
        for (int i = 0; i < 3; ++i) p.observe_chain(4, 2, 5, 40, 1000.0);
        check(p.chain(4, 1.0, 2, 40) == 1, "chain: the profitable shorter chain initially wins");
        int probes = 0, last_probe = -1;
        bool spaced = true, confident = true;
        for (int i = 0; i < 1000; ++i) {
            const int k = p.chain(4, 1.0, 2, 40);
            if (k == 2) {
                ++probes;
                spaced &= last_probe < 0 ? i >= 300 : i - last_probe > 300;
                last_probe = i;
                confident &= p.chain(4, 0.5, 2, 40) < 2;
            }
            p.observe_chain(4, k, 3 + k, 40, k == 2 ? 1000.0 : 42.0);
        }
        check(probes > 0 && probes <= 3 && spaced,
              "chain: stale full size is re-probed despite a profitable shorter chain");
        check(probes > 0 && confident, "chain: stale re-probes retain the MTP confidence gate");
    }
    {
        // burst-a: the streak trigger - back-to-back full lookup windows (t at the cap) with no MTP in between
        DraftPolicy p(8);
        check(!p.burst_active() && p.burst_streak() == 0, "burst: off by default");
        p.observe(true, 8, 7, 20, cost(8));
        p.observe(true, 8, 7, 20, cost(8));
        check(p.burst_streak() == 0 && !p.burst_active(), "burst: no streak counted without the switch");
        p.set_burst_edit(true);
        p.observe(true, 8, 7, 20, cost(8));
        check(p.burst_streak() == 1 && !p.burst_active(), "burst: one full lookup window is not a streak");
        p.observe(true, 8, 7, 20, cost(8));
        check(p.burst_streak() == 2 && p.burst_active(), "burst: back-to-back full windows arm the re-lock");
        p.observe(false, 4, 2, 0, cost(4));
        check(p.burst_streak() == 0 && !p.burst_active(), "burst: an MTP window ends the streak");
        p.observe(true, 8, 7, 20, cost(8));
        p.observe(true, 8, 7, 20, cost(8));
        p.observe_chain(4, 2, 5, 20, cost(6));
        check(p.burst_streak() == 0, "burst: a chained window (MTP drafts in between) ends the streak");
        p.observe(true, 8, 7, 20, cost(8));
        p.observe(true, 8, 7, 20, cost(8));
        p.observe(true, 5, 4, 20, cost(5));
        check(p.burst_streak() == 0, "burst: a partial lookup window ends the streak");
        DraftPolicy q(6);   // "full" is the policy's own cap: a 6-row run streaks at 6
        q.set_burst_edit(true);
        q.observe(true, 6, 5, 20, cost(6));
        q.observe(true, 6, 5, 20, cost(6));
        check(q.burst_active(), "burst: full = the policy's own cap");
        q.observe(true, 5, 4, 20, cost(5));
        check(!q.burst_active(), "burst: below the cap the streak ends");
    }
    {
        // burst-a: greedy identity on vs off over an edit-shaped corpus, a verbatim copy and novel text -
        // the committed stream is the target in both arms (verify is exact); the switch may move rounds only
        std::vector<int32_t> history, target;
        for (int blk = 0; blk < 3; ++blk)
            for (int i = 0; i < 60; ++i) history.push_back(1000 * (blk + 1) + i);
        for (int i = 0; i < 30; ++i) target.push_back(2000 + i);
        target.push_back(777777);   // the edit's hunk: novel
        for (int i = 30; i < 60; ++i) target.push_back(2000 + i);
        for (int i = 0; i < 60; ++i) target.push_back(3000 + i);
        const BurstSim on = simulate_burst(history, target, true);
        const BurstSim off = simulate_burst(history, target, false);
        check(on.toks == target && off.toks == target && on.toks == off.toks,
              "burst: the edit-shaped corpus commits the same tokens on vs off");
        std::printf("    edit corpus: %ld rounds off, %ld rounds on\n", off.rounds, on.rounds);

        history.assign(400, 0);   // the copy regime: the target is the history's middle third again
        for (size_t i = 0; i < history.size(); ++i) history[i] = (int32_t) (i * 37 + 11);
        target.assign(history.begin() + 100, history.begin() + 250);
        const BurstSim con = simulate_burst(history, target, true);
        const BurstSim coff = simulate_burst(history, target, false);
        check(con.toks == target && coff.toks == target && con.toks == coff.toks,
              "burst: the copy corpus commits the same tokens on vs off");
        check(con.armed > 0, "burst: the copy corpus arms the re-lock (the identity test is not vacuous)");
        std::printf("    copy corpus: %ld rounds off, %ld rounds on (%ld armed)\n", coff.rounds, con.rounds,
                    con.armed);

        uint64_t rng = 0xD1B54A32D192ED03ull;
        auto next = [&rng] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
        history.clear();
        target.clear();
        for (int i = 0; i < 500; ++i) history.push_back((int32_t) (next() % 40));
        for (int i = 0; i < 300; ++i) target.push_back((int32_t) (next() % 40));
        const BurstSim non = simulate_burst(history, target, true);
        const BurstSim n_off = simulate_burst(history, target, false);
        check(non.toks == target && n_off.toks == target && non.toks == n_off.toks,
              "burst: novel text commits the same tokens on vs off");
        std::printf("    novel corpus: %ld rounds off, %ld rounds on\n", n_off.rounds, non.rounds);
    }
    {
        // burst-b1 (SAGUARO_BURST_WIDE): the policy at the wide window's cap - the tables reach kVerifyWideMaxT,
        // the unmeasured wide size is probed for a confident lookup and priced by its measurements, the streak
        // trigger's "full" is the wide cap, and no pick ever passes it.  burst-b2: the cap is 64.
        static_assert(DraftPolicy::kMaxT == strata::kernels::kVerifyWideMaxT, "the policy's tables reach the wide cap");
        static_assert(strata::kernels::kVerifyGraphSlots == strata::kernels::kVerifyWideMaxT + 1,
                      "one window-graph slot per width up to the wide cap");
        static_assert(strata::kernels::kResidentPlanEntries == 512, "the resident device plan's entries (Qwen4: 64 x 8)");
        static_assert(strata::kernels::kVerifyWideMaxT == 64, "burst-b2: the wide window reaches 64 rows");
        DraftPolicy p(strata::kernels::kVerifyWideMaxT);
        check(p.choose(4, 100, 40).t <= strata::kernels::kVerifyWideMaxT, "wide: never beyond the wide cap");
        DraftPolicy r(strata::kernels::kVerifyWideMaxT);
        for (int i = 0; i < 50; ++i) r.observe(false, 4, 3, 0, cost(4));        // a near-perfect MTP, only size 4 seen
        const int WT = strata::kernels::kVerifyWideMaxT;
        const DraftPolicy::Pick pk = r.choose(4, WT - 1, 40);                   // a confident long-match lookup
        check(pk.lookup && pk.t == WT, "wide: the unmeasured wide window is probed for a confident lookup");
        for (int i = 0; i < 3; ++i) r.observe(true, WT, WT - 1, 40, 8.0 * cost(WT));  // it turns out very expensive
        check(!r.choose(4, WT - 1, 40).lookup, "wide: after the probes, the measured cost decides");
        DraftPolicy q(WT);   // the streak trigger's "full" is the wide cap
        q.set_burst_edit(true);
        q.observe(true, WT, WT - 1, 40, cost(WT));
        q.observe(true, WT, WT - 1, 40, cost(WT));
        check(q.burst_active(), "wide: the streak's full window is the wide cap");
        q.observe(true, WT - 1, WT - 2, 40, cost(WT - 1));
        check(!q.burst_active(), "wide: one row below the cap ends the streak");
    }
    {
        // burst-b2 (SAGUARO_BURST_BET): the AIMD bet over the lookup window's width - armed with
        // SAGUARO_BURST_EDIT, the width starts at the ordinary cap, only a full-width lookup round moves it,
        // a profitable one adds a step toward the cap, a miss halves it and holds, and an ended streak resets it.
        DraftPolicy p(strata::kernels::kVerifyWideMaxT);
        check(!p.bet() && p.bet_width() == strata::kernels::kVerifyWideMaxT,
              "bet: off by default, the ceiling is the policy's cap");
        p.set_burst_edit(true);
        p.set_bet(true);
        check(p.bet() && p.bet_width() == strata::kernels::kVerifyMaxT,
              "bet: armed, the width starts at the ordinary cap");
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 3, 0, cost(4));   // MTP rounds: no streak, no movement
        check(p.bet_width() == strata::kernels::kVerifyMaxT, "bet: no streak, the width stays at the floor");
        const DraftPolicy::Pick kp = p.choose(4, 63, 40);   // a confident long-match lookup
        check(kp.lookup && kp.t <= strata::kernels::kVerifyMaxT, "bet: without a streak, no window past the floor");
        // the streak's "full" is the bet's width, and a profitable full-width round raises it
        DraftPolicy q(strata::kernels::kVerifyWideMaxT);
        q.set_burst_edit(true);
        q.set_bet(true);
        q.observe(true, 8, 7, 40, cost(8));
        check(q.burst_streak() == 1 && q.bet_width() == 8, "bet: one full window is not a streak, width holds");
        q.observe(true, 8, 7, 40, cost(8));
        check(q.burst_streak() == 2 && q.bet_width() == 16, "bet: a profitable full-width round raises by a step");
        for (int t = 16; t < strata::kernels::kVerifyWideMaxT; t += 8) {
            q.observe(true, t, t - 1, 40, cost(t));
            check(q.bet_width() == t + 8, "bet: the width climbs to the cap");
        }
        q.observe(true, strata::kernels::kVerifyWideMaxT, strata::kernels::kVerifyWideMaxT - 1, 40,
                 cost(strata::kernels::kVerifyWideMaxT));
        check(q.bet_width() == strata::kernels::kVerifyWideMaxT, "bet: the width stops at the cap");
        // a miss halves the width and holds it for a few rounds
        DraftPolicy r(strata::kernels::kVerifyWideMaxT);
        r.set_burst_edit(true);
        r.set_bet(true);
        r.observe(true, 8, 7, 40, cost(8));
        r.observe(true, 8, 7, 40, cost(8));   // width 16
        r.observe(true, 16, 2, 40, cost(16));   // misses at 16: only 3 tokens
        check(r.bet_width() == 8, "bet: a missed round halves the width");
        for (int i = 0; i < 4; ++i) r.observe(true, 8, 7, 40, cost(8));
        check(r.bet_width() == 8, "bet: a decrease holds the width");
        r.observe(true, 8, 7, 40, cost(8));
        check(r.bet_width() == 16, "bet: after the hold, a profitable round raises again");
        // an ended streak resets the width to the floor
        DraftPolicy s(strata::kernels::kVerifyWideMaxT);
        s.set_burst_edit(true);
        s.set_bet(true);
        s.observe(true, 8, 7, 40, cost(8));
        s.observe(true, 8, 7, 40, cost(8));   // width 16
        s.observe(true, 16, 15, 40, cost(16));   // width 24
        check(s.bet_width() == 24, "bet: the width climbs through the burst");
        s.observe(false, 4, 2, 0, cost(4));   // an MTP round ends the streak
        check(s.bet_width() == strata::kernels::kVerifyMaxT, "bet: an ended streak resets the width");
        // a chained window ends the streak with it
        DraftPolicy c(strata::kernels::kVerifyWideMaxT);
        c.set_burst_edit(true);
        c.set_bet(true);
        c.observe(true, 8, 7, 40, cost(8));
        c.observe(true, 8, 7, 40, cost(8));   // width 16
        c.observe_chain(4, 4, 7, 40, cost(8));
        check(c.burst_streak() == 0 && c.bet_width() == strata::kernels::kVerifyMaxT,
              "bet: a chained window resets the width");
        // the chain's ceiling is the bet's width
        DraftPolicy ch(strata::kernels::kVerifyWideMaxT);
        DraftPolicy ch2(strata::kernels::kVerifyWideMaxT);
        for (DraftPolicy* d : {&ch, &ch2}) {
            for (int i = 0; i < 50; ++i) d->observe(false, 4, 3, 0, cost(4));
            for (int t = 5; t <= 40; ++t) d->observe(false, t, t - 2, 0, 20.0);   // wide MTP windows, cheap
        }
        ch.set_bet(true);
        const int k_bet = ch.chain(4, 1.0, 60, 40);
        check(k_bet <= strata::kernels::kVerifyMaxT - 4, "bet: the chain stays within the bet's ceiling");
        const int k_free = ch2.chain(4, 1.0, 60, 40);
        check(k_free > strata::kernels::kVerifyMaxT - 4, "bet: without the bet, the chain uses the full cap");
    }
    {
        // burst-b2: the bet's greedy identity - the copy corpus commits the same tokens with the bet armed,
        // and the bet carries the window past the ordinary cap (the identity test is not vacuous)
        std::vector<int32_t> history(800), target;
        for (size_t i = 0; i < history.size(); ++i) history[i] = (int32_t) (i * 37 + 11);
        target.assign(history.begin() + 100, history.begin() + 500);
        const BurstSim bet = simulate_burst(history, target, true, true);
        const BurstSim ref = simulate_burst(history, target, true, false);
        check(bet.toks == target && ref.toks == target && bet.toks == ref.toks,
              "bet: the copy corpus commits the same tokens with the bet armed");
        check(bet.max_width > strata::kernels::kVerifyMaxT, "bet: the bet carries the window past the floor");
        std::printf("    bet corpus: %ld rounds, widest window %ld\n", bet.rounds, bet.max_width);
    }
    {
        // basalt a6052564's calibrated bins as the prior (SAGUARO_SPEC_CAL): a draft is worth the acceptance 76,100
        // verified windows measured for its probability, not its own; the default prior is unchanged
        DraftPolicy p(8);
        check(p.draft_rate(0.6) == 0.6 && p.draft_rate(0.2) == 0.2, "default prior: the draft's own probability");
        p.set_cal_prior(true);
        check(p.draft_rate(0.1) == 0.12 && p.draft_rate(0.4) == 0.32 && p.draft_rate(0.6) == 0.50 &&
                  p.draft_rate(0.75) == 0.64 && p.draft_rate(0.85) == 0.75 && p.draft_rate(0.92) == 0.85 &&
                  p.draft_rate(0.97) == 0.93 && p.draft_rate(0.995) == 0.99,
              "calibrated prior: basalt's measured bins, exactly");
        const float pr[2] = {0.6f, 0.6f};
        p.observe_probs(pr, 2, 2);   // both held: the measured acceptance pulls the rate up off the prior
        check(p.draft_rate(0.6) > 0.50, "calibrated prior: a measured window overrides it");
    }
    {
        // basalt's DraftRule controller (NInfer's speculative controller, Apache-2.0): the chain's chance blends the
        // measured survival at that depth with the draft's own probability in log-odds (0.35 / 0.65)
        const auto close = [](double a, double b) { return std::fabs(a - b) < 2e-3; };
        DraftPolicy p(8);
        p.set_draft_rule(true);
        // no window seen: the Beta(2.4, 1) prior's survival, 2.4/3.4 at every depth, blended with the draft's own p
        check(close(p.chain_chance(0, 0.2f), 0.35556) && close(p.chain_chance(0, 0.6f), 0.63876) &&
                  close(p.chain_chance(0, 0.9f), 0.85000),
              "draft rule: no window seen, the prior survival blended with the draft's probability");
        const float pr[2] = {0.6f, 0.6f};
        for (int i = 0; i < 30; ++i) p.observe_probs(pr, 2, 2);   // both drafts hold, every round
        check(close(p.chain_chance(0, 0.6f), 0.76568) && close(p.chain_chance(2, 0.6f), 0.63876),
              "draft rule: held drafts raise the shallow depths' survival; an unseen depth keeps the prior");
        check(!close(p.chain_chance(0, 0.6f), p.draft_rate(0.6)),
              "draft rule: the blend keeps the draft's own probability, draft_rate's measured rate does not");
        p.set_cal_prior(true);
        check(close(p.chain_chance(0, 0.6f), 0.76568), "draft rule: takes precedence over the calibrated prior");
        // the blend prices a middling chain more conservatively than the measured rate alone
        DraftPolicy q(8), r(8);
        r.set_draft_rule(true);
        const float pm[4] = {0.55f, 0.55f, 0.55f, 0.55f};
        for (int i = 0; i < 60; ++i) {
            q.observe_probs(pm, 4, 4);
            r.observe_probs(pm, 4, 4);
            for (int t = 2; t <= 8; ++t) {
                q.observe(false, t, t - 1, 0, cost(t));
                r.observe(false, t, t - 1, 0, cost(t));
            }
        }
        DraftPolicy::ChainState sq, sr;
        int kq = 0, kr = 0;
        while (kq < 4 && q.keep_draft(sq, kq, pm[kq], 8)) ++kq;
        while (kr < 4 && r.keep_draft(sr, kr, pm[kr], 8)) ++kr;
        check(sr.best_rows < sq.best_rows, "draft rule: the same rounds, the blend keeps a narrower window");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
