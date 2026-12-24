// include/saguaro_qfn/spec/draft_policy.hpp - per verify round: the MTP's window, or a lookup (suffix) window?
//
// The suffix drafter (prompt lookup) proposes the tokens that followed an earlier repeat of the context. Taken
// whenever it proposes more than the MTP, it lost 2-8% on ordinary text: a long lookup window costs much more to
// verify than the MTP's usual 3-4 tokens, and it is only worth that when enough of it is accepted. llama.cpp's
// lookup decoding answers the same problem with confidence thresholds on its n-gram statistics; here the policy
// learns both sides online and compares expected committed tokens per millisecond:
//
//   MTP     E = the mean tokens a window of that size has committed (EMA), at the measured cost of that size
//   lookup  E(k) = 1 + q + q^2 + ... + q^k for k <= the proposal, q = the acceptance rate of lookup drafts whose
//           match was about as long (4 buckets of match length, decayed counts), at the measured cost of k + 1
//
// and takes the lookup window only when its best E/cost beats the MTP's by `margin`. Costs are the measured round
// times per window size (EMA; sizes not seen yet are scaled from seen ones by a prior shape), so the policy adapts
// to the machine and the context length. It only chooses which drafts to verify: the output is unchanged.
#pragma once

#include <array>
#include <string>

#include "saguaro_qfn/kernels/verify_kernels.hpp"

namespace strata::spec {

class DraftPolicy {
public:
    // burst-b1: the tables reach the wide verify window's cap (kVerifyWideMaxT, SAGUARO_BURST_WIDE); the
    // engine's construction passes at most kVerifyMaxT while the switch is off, so the default is unchanged.
    static constexpr int kMaxT = strata::kernels::kVerifyWideMaxT;
    static constexpr int kBuckets = 4;
    static constexpr int kCtxBuckets = 3;   // SAGUARO_SPEC_COST: row costs per context length (< 6K, < 24K, longer)

    explicit DraftPolicy(int max_t, double margin = 0.03);

    struct Pick {
        bool lookup = false;
        int t = 1;                      // window size (1 + drafts)
    };
    /// `t_mtp`: the MTP's window; `lookup_k`: the lookup proposal's length (0 = none); `match`: its match length.
    Pick choose(int t_mtp, int lookup_k, int match) const;
    /// After the round: the window it used, the drafts accepted, and the round's time (verify + commit + draft).
    void observe(bool lookup, int t, int accepted, int match, double round_ms);

    /// --lookup-chain: how many of `k_avail` lookup tokens to append after an MTP window of `t_mtp` tokens whose
    /// drafts all hold with probability `p_mtp` (estimated from the draft layer's own probabilities): the k with the
    /// best expected tokens per ms, E(t_mtp) + p_mtp (c + c^2 + .. + c^k) at the cost of t_mtp + k, if it beats the MTP
    /// window alone by `margin`; c = the acceptance of chained drafts by match length (their own counts). 0 = none.
    int chain(int t_mtp, double p_mtp, int k_avail, int match) const;
    /// After a chained round: the MTP window's size, the chained tokens, the window's accepted drafts, its time.
    void observe_chain(int t_mtp, int k, int accepted, int match, double round_ms);
    double chain_rate(int match) const;
    double lookup_rate(int match) const;   // current q for a match length
    double cost_ms(int t) const;           // measured or scaled round time of a window of t tokens
    /// A per-card row-cost table (round ms of the windows of 1..n rows, the draft included) counted as `weight` earlier rounds each:
    /// the start of a process that already knows the card (SAGUARO_SPEC_COST_TABLE; tuning time), replaced by what it then measures.
    void seed_costs(const double* ms, int n, double weight, int bucket = 0);
    /// SAGUARO_SPEC_COST: the context position of the next round; selects the row-cost table of its length (a row of attention costs
    /// more at 16K than at 1K).  A bucket with no measurement yet starts from the nearest one that has.  A no-op without set_robust(true).
    void set_context(long long pos);
    /// The measured round cost of every window size seen: "T1:39.8(n=120) T2:..." for the log / the next process's table.
    std::string cost_table_text() const;
    /// SAGUARO_SPEC_COST: a round time far above what is known for that width (the first use of a width captures its graph; a stalled
    /// round) counts as a tenth of a sample, so one capture cannot price a width out of use.  Off: the cost EMA as it always was.
    void set_robust(bool on) { robust_ = on; }
    /// SAGUARO_SPEC_CAL: draft_rate()'s prior becomes the acceptance basalt's verified windows measured for a draft's
    ///   probability bin (draft_cum.hpp's calibrated table, a6052564) instead of the draft's own probability.  Their
    ///   model and hardware - a starting prior, not our measurement.  Off: the prior as it always was.
    void set_cal_prior(bool on) { cal_prior_ = on; }
    /// SAGUARO_SPEC_DRAFT_RULE: the chain's chance becomes basalt's DraftRule controller's (a NInfer port, Apache-2.0):
    ///   the measured survival at that depth blended with the draft's own probability in log-odds (0.35 / 0.65).
    ///   Off: draft_rate()'s blend.  Takes precedence over set_cal_prior in the chain.
    void set_draft_rule(bool on) { draft_rule_ = on; }
    /// The chance keep_draft() gives draft idx at probability p under the current switches (the trace and the tests).
    double chain_chance(int idx, float p) const;

    /// COST-AWARE MTP WINDOW (SAGUARO_SPEC_COST=1): the MTP chain is drafted one step at a time; after draft j (probability p_j)
    ///   E_j = 1 + q_0 + .. + q_j,  q_i = prod_{k<=i} a(p_k)   a() = the acceptance measured for MTP drafts of that probability
    /// is the expected tokens of the window of j + 2 rows, worth E_j / cost(j + 2) tokens per ms (cost() = the measured round time of
    /// that window size, which includes the draft).  The window is the best of the widths seen; the chain goes on only while one or two
    /// more drafts could still beat it (the cost is not convex: on a card with experts in RAM a window of 3 costs about a window of 2).
    /// It only chooses which rows are verified; the output is unchanged.
    struct ChainState {
        double q = 1.0, e = 1.0;
        double best_v = 0.0;
        int best_rows = 1;                ///< the window to verify: 1 + the drafts kept
        int kept = 0;                     ///< best_rows - 1
    };
    /// Draft `idx` (0-based, probability p) was just computed: update `st` and say whether to compute draft idx + 1.
    /// idx == 0 starts a new chain.  `cap` = the widest window (rows).
    bool keep_draft(ChainState& st, int idx, float p, int cap) const;
    /// After a round of the MTP window T whose drafts were p[0..T-1): `accepted` of them held.  Teaches draft_rate(),
    /// and with set_draft_rule on the DraftRule controller's attempts and accepts by depth.
    void observe_probs(const float* p, int n_window_drafts, int accepted);
    double draft_rate(double p) const;     // acceptance of an MTP draft that came with probability p

    /// BURST-A (SAGUARO_BURST_EDIT): the streak trigger.  Back-to-back FULL lookup windows (t at the policy's
    /// cap - kVerifyMaxT in the engine's construction, kVerifyWideMaxT with SAGUARO_BURST_WIDE on, and the bet's
    /// width under SAGUARO_BURST_BET) with no MTP
    /// draft in between mark a copy
    /// burst: `kBurstStreak` of them in a row make `burst_active()` true, and the engine raises the suffix
    /// drafter's burst-edit re-lock (saguaro_qfn/spec/suffix_drafter.hpp) while it is.  An MTP window, a partial
    /// lookup window or a chained window (its MTP drafts) ends the streak.  The switch changes no pick -
    /// this only reports the streak; verification keeps the greedy output on vs off either way.
    static constexpr int kBurstStreak = 2;
    void set_burst_edit(bool on) { burst_edit_ = on; }
    bool burst_edit() const { return burst_edit_; }
    int burst_streak() const { return burst_streak_; }
    bool burst_active() const { return burst_edit_ && burst_streak_ >= kBurstStreak; }

    /// BURST-B2 (SAGUARO_BURST_BET, default 0): the AIMD bet over the lookup window's width during a copy
    /// burst (docs/design/burst-b.md 3.6, the DankAttn arm's bet shape; the engine arms it with
    /// SAGUARO_BURST_EDIT's streak - no streak, no bet).  A 64-row window is only worth it while the drafts
    /// hold, so the width the policy may pick starts at the ordinary cap (kVerifyMaxT) and only a burst
    /// raises it: a profitable full-width round adds a step toward the cap (additive increase), a full-width
    /// round that misses its expectation or runs over its priced cost halves the width and holds it for a
    /// few rounds (multiplicative decrease), and a round that ends the streak resets it.  The bet caps what
    /// choose()/chain() may pick - the policy's own expectation still makes the final call within the
    /// ceiling - and the streak's "full" window is the bet's width.  Off, or no burst, the policy runs
    /// exactly as burst-b1's.  The bet changes no output: verification is exact for any window size
    /// (docs/design/burst-b.md 5), so it moves speed only.
    void set_bet(bool on);
    bool bet() const { return bet_on_; }
    /// The width choose()/chain() work under now: the bet's width while it is on, the policy's cap otherwise.
    int bet_width() const { return bet_on_ ? t_bet_ : max_t_; }

private:
    static int bucket(int match);
    double mtp_tokens(int t) const;
    bool stale(int t) const;               // a size not measured for a long stretch of rounds
    void bet_update(bool lookup, int t, int accepted, int match, double round_ms, double priced);
    void bet_reset();
    float rule_surv(int j) const;          // the DraftRule controller's measured survival at depth j

    int max_t_;
    double margin_;
    std::array<std::array<double, kMaxT + 1>, kCtxBuckets> cost_{}, cost_n_{};   // round ms by context bucket and window size
    int bk_ = 0;                                           // the current context bucket
    std::array<double, kMaxT + 1> mtp_tok_{}, mtp_n_{};    // tokens committed by MTP windows of that size
    std::array<double, kBuckets> ok_{}, bad_{};            // lookup drafts accepted / windows cut short, decayed
    std::array<double, kBuckets> cok_{}, cbad_{};          // chained lookup drafts, the same (reached rounds only)
    double rounds_ = 0;                                    // rounds observed so far
    bool robust_ = false;
    double clamp_sample(int t, double ms) const;
    double learned_cost(int t, double ms) const;   // a size's cost after one more round of `ms`
    static constexpr int kPBuckets = 8;
    std::array<double, kPBuckets> pa_ok_{}, pa_n_{};       // MTP drafts reached / accepted by probability bucket (decayed)
    std::array<std::array<double, kMaxT + 1>, kCtxBuckets> last_{};   // the round at which each size was last measured
    bool burst_edit_ = false;           // SAGUARO_BURST_EDIT: the streak trigger counts and reports
    int burst_streak_ = 0;              // back-to-back full lookup windows, no MTP in between
    bool bet_on_ = false;               // SAGUARO_BURST_BET: the AIMD bet over the lookup window's width
    int t_bet_ = 0;                     // the bet's current width (set_bet; 0 until armed)
    int bet_hold_ = 0;                  // a decrease holds the width this many rounds (no increase)
    bool cal_prior_ = false;                               // SAGUARO_SPEC_CAL: the prior is the measured bin table
    bool draft_rule_ = false;                              // SAGUARO_SPEC_DRAFT_RULE: the chain's chance is the survival blend
    std::array<float, kMaxT> ra_att_{}, ra_acc_{};         // the DraftRule controller's attempts / accepts by depth (decayed)
};

}  // namespace strata::spec
