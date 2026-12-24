// src/spec/draft_policy.cpp - see include/saguaro_qfn/spec/draft_policy.hpp.
#include "saguaro_qfn/spec/draft_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace strata::spec {
namespace {

// The shape of a round's cost by window size, relative to one token, used only for sizes not measured yet (the
// measured round times replace it). Between the RTX 5070's measured curves: +10 ms per token with every missed expert
// on the CPU (bench/results/2026-09-27-spec/window-cost), flatter with the default CPU/DMA split.  burst-b1: the
// entries past 8 continue the same per-token slope for the wide window's sizes (SAGUARO_BURST_WIDE) - a prior
// only, replaced by the first measured round of each width.  burst-b2: the slope continues to the 64-row cap
// (docs/design/burst-b2.md) - a 64-row window is priced near 26x a one-token round until its first measurement.
constexpr double kShape[DraftPolicy::kMaxT + 1] = {
    0.0,  1.0,  1.35, 1.7,  2.05, 2.45, 2.85, 3.25, 3.6,  4.0,
    4.4,  4.8,  5.2,  5.6,  6.0,  6.4,  6.8,  7.2,  7.6,  8.0,
    8.4,  8.8,  9.2,  9.6,  10.0, 10.4, 10.8, 11.2, 11.6, 12.0,
    12.4, 12.8, 13.2, 13.6, 14.0, 14.4, 14.8, 15.2, 15.6, 16.0,
    16.4, 16.8, 17.2, 17.6, 18.0, 18.4, 18.8, 19.2, 19.6, 20.0,
    20.4, 20.8, 21.2, 21.6, 22.0, 22.4, 22.8, 23.2, 23.6, 24.0,
    24.4, 24.8, 25.2, 25.6, 26.0};
constexpr double kCostAlpha = 0.1;    // EMA weight of a new round time
constexpr double kTokAlpha = 0.05;    // EMA weight of a new MTP window outcome
constexpr double kCalDecay = 0.995;   // the MTP probability -> acceptance table fades slowly
constexpr double kDecay = 0.97;       // lookup counts: older windows fade
// Before a bucket has data: the longer the match, the likelier its continuation (llama.cpp's lookup decoding gates
// on the same thing); worth 4 observations, so a few real windows override it
constexpr double kPriorQ[DraftPolicy::kBuckets] = {0.75, 0.88, 0.93, 0.96};
constexpr double kPriorN = 4.0;
constexpr int kProbes = 3;       // a lookup window size is tried this often before its guessed cost can veto it
// A size not measured for this many rounds is tried again when a confident lookup could use it: its cost was set in
// one stretch (a prompt's cache refill, say) and, priced high, it would never be measured again (#1252)
constexpr double kStaleRounds = 300.0;
// burst-b2 (SAGUARO_BURST_BET): the AIMD bet's shape (docs/design/burst-b.md 3.6).  Increases are slow (a hit is
// cheap against the burst's payoff, over-reaching costs a whole wide round), decreases are fast (a missed wide round
// burns kShape[T]x a base round and must not be repeated), and a round may run this far over its priced cost and
// still count as profitable.
constexpr int kBetStep = 8;                       // the additive increase
constexpr double kBetSlack = 0.25;                // round_ms <= priced * (1 + slack)
constexpr int kBetHold = 4;                       // a decrease holds the width this many rounds
constexpr int kBetFloor = strata::kernels::kVerifyMaxT;   // where the bet starts and a decrease bottoms out

// SAGUARO_SPEC_CAL: basalt a6052564's calibrated acceptance bins (draft_cum.hpp's draft_cum_acc, the DFlash2 row):
// the acceptance 76,100 verified windows measured for a draft's probability, stable across the log's halves; the bin
// below 0.30 was never observed and keeps the old value.  Their model and their hardware - a starting prior, not our
// measurement (REPORT-up-basalt-1207 item 10).
double cal_acc(double p) {
    return p < 0.30 ? 0.12 : p < 0.50 ? 0.32 : p < 0.70 ? 0.50 : p < 0.80 ? 0.64
         : p < 0.90 ? 0.75 : p < 0.95 ? 0.85 : p < 0.99 ? 0.93 : 0.99;
}
// SAGUARO_SPEC_DRAFT_RULE: basalt's DraftRule controller (a NInfer port, Apache-2.0): a draft's chance of acceptance
// given its prefix blends the measured survival at that depth with the draft's own probability in log-odds (0.35/0.65)
// (std::log / std::exp where the C names in std would sit: a float argument takes the float overload, the same
// values, and the overloads are the C++ standard's own in <cmath> - the C names are not on every toolchain's:
// Paul's Debian GCC says "'logf' is not a member of 'std'")
float rule_chance(float hist, float p) {
    const float pc = p < 0.01f ? 0.01f : p > 0.99f ? 0.99f : p;
    const float x = 0.35f * std::log(hist / (1.0f - hist)) + 0.65f * std::log(pc / (1.0f - pc));
    return 1.0f / (1.0f + std::exp(-x));
}
constexpr float kRulePriorAlpha = 2.4f, kRulePriorMass = 3.4f;   // NInfer's SequenceSpeculativeState's Beta(2.4, 1) prior

}  // namespace

DraftPolicy::DraftPolicy(int max_t, double margin)
    : max_t_(std::clamp(max_t, 1, kMaxT)), margin_(margin) {}

void DraftPolicy::set_bet(bool on) {
    bet_on_ = on;
    bet_reset();
}

void DraftPolicy::bet_reset() {
    t_bet_ = std::min(kBetFloor, max_t_);
    bet_hold_ = 0;
}

// The bet's move after one round (observe's streak is already updated).  Only a full-width lookup round -
// t at the bet's width - moves it: a profitable one (the committed tokens at or above the round's expectation
// from the match bucket's rate, and the round within its priced cost plus the slack) adds a step toward the
// cap; a miss halves the width and holds it.  No burst (the streak ended, or SAGUARO_BURST_EDIT is off): the
// width resets to the floor - ordinary text keeps the small window.
void DraftPolicy::bet_update(bool lookup, int t, int accepted, int match, double round_ms, double priced) {
    if (!burst_active()) {
        bet_reset();
        return;
    }
    if (!lookup || t != t_bet_) return;
    if (bet_hold_ > 0) {
        --bet_hold_;
        return;
    }
    double q = lookup_rate(match), e = 1.0, qi = 1.0;
    for (int i = 1; i < t; ++i) {
        qi *= q;
        e += qi;
    }
    const bool tok_ok = (double) (accepted + 1) >= e - 1e-9;
    const bool ms_ok = round_ms <= 0.0 || round_ms <= priced * (1.0 + kBetSlack);
    if (tok_ok && ms_ok) {
        if (t_bet_ < max_t_) t_bet_ = std::min(max_t_, t_bet_ + kBetStep);
    } else {
        t_bet_ = std::max(std::min(kBetFloor, max_t_), t_bet_ / 2);
        bet_hold_ = kBetHold;
    }
}

int DraftPolicy::bucket(int match) {
    return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3;
}

double DraftPolicy::lookup_rate(int match) const {
    const int b = bucket(match);
    return (ok_[b] + kPriorN * kPriorQ[b]) / (ok_[b] + bad_[b] + kPriorN);
}

double DraftPolicy::cost_ms(int t) const {
    t = std::clamp(t, 1, kMaxT);
    if (cost_n_[bk_][t] > 0) return cost_[bk_][t];
    // scale from the measured sizes, weighting each by how often it was seen
    double num = 0.0, den = 0.0;
    for (int u = 1; u <= kMaxT; ++u)
        if (cost_n_[bk_][u] > 0) {
            const double w = std::min(cost_n_[bk_][u], 20.0);
            num += w * cost_[bk_][u] * kShape[t] / kShape[u];
            den += w;
        }
    return den > 0 ? num / den : kShape[t];
}

double DraftPolicy::clamp_sample(int t, double ms) const {
    if (!robust_) return ms;
    const double known = cost_ms(t);           // the measured value, or the scaled guess from the other widths
    if (cost_n_[bk_][t] == 0) {
        // the first use of a width captures its graph: that round says nothing about its cost, the guess from the other widths stands in
        for (int u = 1; u <= kMaxT; ++u)
            if (cost_n_[bk_][u] > 0) return known;
        return ms;
    }
    return std::min(ms, 2.0 * known);
}

// A size known from few rounds, or from long ago, costs the least of what was measured: a slow round (experts still on
// their way to the GPU) only overstates it, and an overpriced size is not picked again, while an underpriced one is
// picked and the mean then corrects it.
double DraftPolicy::learned_cost(int t, double ms) const {
    const double n = cost_n_[bk_][t], known = cost_[bk_][t];
    if (n == 0) return ms;
    if (n < kProbes || stale(t)) return std::min(known, ms);
    return (1.0 - kCostAlpha) * known + kCostAlpha * ms;
}

void DraftPolicy::seed_costs(const double* ms, int n, double weight, int bucket) {
    bucket = std::clamp(bucket, 0, kCtxBuckets - 1);
    for (int t = 1; t <= std::min(n, kMaxT); ++t)
        if (ms[t - 1] > 0.0 && cost_n_[bucket][t] == 0) {
            cost_[bucket][t] = ms[t - 1];
            cost_n_[bucket][t] = weight;
        }
}

void DraftPolicy::set_context(long long pos) {
    if (!robust_) return;
    const int nb = pos < 6000 ? 0 : pos < 24000 ? 1 : 2;
    if (nb == bk_) return;
    bool has = false;
    for (int t = 1; t <= kMaxT; ++t) has = has || cost_n_[nb][t] > 0;
    if (!has) {   // nothing measured at this length yet: the nearest bucket that has data is the prior (one sample's worth)
        for (int d = 1; d < kCtxBuckets && !has; ++d)
            for (const int src : {nb - d, nb + d}) {
                if (src < 0 || src >= kCtxBuckets || has) continue;
                for (int t = 1; t <= kMaxT; ++t)
                    if (cost_n_[src][t] > 0) {
                        cost_[nb][t] = cost_[src][t];
                        cost_n_[nb][t] = 1.0;
                        last_[nb][t] = rounds_;
                        has = true;
                    }
            }
    }
    bk_ = nb;
}

std::string DraftPolicy::cost_table_text() const {
    std::string out;
    char b[64];
    for (int k = 0; k < kCtxBuckets; ++k) {
        bool any = false;
        for (int t = 1; t <= kMaxT; ++t) any = any || cost_n_[k][t] > 0;
        if (!any) continue;
        out += (out.empty() ? "" : " | ");
        out += k == 0 ? "ctx<6K:" : k == 1 ? "ctx<24K:" : "ctx>=24K:";
        for (int t = 1; t <= kMaxT; ++t)
            if (cost_n_[k][t] > 0) {
                std::snprintf(b, sizeof b, " T%d:%.2f(n=%.0f)", t, cost_[k][t], cost_n_[k][t]);
                out += b;
            }
    }
    return out;
}

bool DraftPolicy::stale(int t) const { return cost_n_[bk_][t] > 0 && rounds_ - last_[bk_][t] > kStaleRounds; }

double DraftPolicy::mtp_tokens(int t) const {
    if (mtp_n_[t] > 0) return mtp_tok_[t];
    return 1.0 + 0.7 * (t - 1);       // before any MTP window of this size: a typical acceptance
}

DraftPolicy::Pick DraftPolicy::choose(int t_mtp, int lookup_k, int match) const {
    Pick p;
    p.t = std::clamp(t_mtp, 1, max_t_);
    if (lookup_k <= 0) return p;
    // burst-b2: under the bet, the lookup width works within the bet's ceiling (the MTP's window is its own -
    // the engine keeps it at kVerifyMaxT, at or below the bet's floor)
    const int cap = bet_on_ ? std::min(max_t_, t_bet_) : max_t_;
    const double base = mtp_tokens(p.t) / cost_ms(p.t);
    const double q = lookup_rate(match);
    double e = 1.0, qi = 1.0, best = 0.0;
    int best_t = 0;
    for (int k = 1; k <= std::min(lookup_k, cap - 1); ++k) {
        qi *= q;
        e += qi;
        const double r = e / cost_ms(k + 1);
        if (r > best) { best = r; best_t = k + 1; }
    }
    const int t_full = std::min(lookup_k, cap - 1) + 1;
    if (best_t > 0 && best > base * (1.0 + margin_)) {
        p.lookup = true;
        p.t = best_t;
        // a wider size measured only once or twice, or long ago, is measured again: one slow window (the experts of a
        // text that has just begun are still on their way to the GPU) cannot price it out
        if (best_t < t_full && q >= 0.85 && (cost_n_[bk_][t_full] < kProbes || stale(t_full))) p.t = t_full;
        return p;
    }
    // a guessed cost can keep the policy from ever measuring a size: the first few times a confident lookup would
    // need a size not measured yet, it is tried (verification keeps the output; only the one round's speed is at stake)
    if (t_full > p.t && (cost_n_[bk_][t_full] < kProbes || stale(t_full)) && q >= 0.85) {
        p.lookup = true;
        p.t = t_full;
    }
    return p;
}

void DraftPolicy::observe(bool lookup, int t, int accepted, int match, double round_ms) {
    t = std::clamp(t, 1, kMaxT);
    const double priced = cost_ms(t);   // burst-b2: the round's priced cost, before this round updates it (the bet's slack)
    if (round_ms > 0) {
        round_ms = clamp_sample(t, round_ms);
        cost_[bk_][t] = learned_cost(t, round_ms);
        cost_n_[bk_][t] += 1.0;
        last_[bk_][t] = rounds_;
    }
    rounds_ += 1.0;
    // burst-a: the streak trigger - a full lookup window (the policy's cap: 8 rows in the engine's
    // construction, the wide cap with SAGUARO_BURST_WIDE on) with no MTP draft in between keeps the streak,
    // anything else ends it.
    // burst-b2: under the bet, "full" is the bet's width - the bet only rises on rounds that fill it.
    const int full_t = bet_on_ ? t_bet_ : max_t_;
    if (burst_edit_) burst_streak_ = (lookup && t >= full_t) ? burst_streak_ + 1 : 0;
    if (bet_on_) bet_update(lookup, t, accepted, match, round_ms, priced);
    if (lookup) {
        const int b = bucket(match);
        ok_[b] = kDecay * ok_[b] + accepted;
        bad_[b] = kDecay * bad_[b] + (accepted < t - 1 ? 1.0 : 0.0);
    } else {
        const double got = accepted + 1.0;
        mtp_tok_[t] = mtp_n_[t] > 0 ? (1.0 - kTokAlpha) * mtp_tok_[t] + kTokAlpha * got : got;
        mtp_n_[t] += 1.0;
    }
}

namespace {
int p_bucket(double p) {
    const int b = (int) (p * 8.0);
    return b < 0 ? 0 : b > 7 ? 7 : b;
}
}  // namespace

// Until a bucket has data a draft is as likely to hold as the MTP says (worth kPriorN observations); measured
// acceptance of the MTP chain is not the same as its own softmax (code and thinking text are over-confident).
// SAGUARO_SPEC_CAL: the prior is basalt's measured acceptance for the probability instead (cal_acc).
double DraftPolicy::draft_rate(double p) const {
    const int b = p_bucket(p);
    const double centre = cal_prior_ ? cal_acc(p) : std::clamp(p, 0.0, 1.0);
    return (pa_ok_[b] + kPriorN * centre) / (pa_n_[b] + kPriorN);
}

void DraftPolicy::observe_probs(const float* p, int n, int accepted) {
    // draft j was reached when the drafts before it held; it held when j < accepted
    for (int j = 0; j < n && j <= accepted; ++j) {
        const int b = p_bucket(p[j]);
        pa_ok_[b] = kCalDecay * pa_ok_[b] + (j < accepted ? 1.0 : 0.0);
        pa_n_[b] = kCalDecay * pa_n_[b] + 1.0;
    }
    if (draft_rule_) {   // the DraftRule controller's state: decayed attempts and accepts by depth (NInfer's observe)
        const float d = n > 0 ? 0.92f : 0.95f;
        for (int j = 0; j < kMaxT; ++j) {
            ra_att_[j] *= d;
            ra_acc_[j] *= d;
        }
        const int tested = n < accepted + 1 ? n : accepted + 1;
        for (int j = 0; j < tested && j < kMaxT; ++j) {
            ra_att_[j] += 1.0f;
            ra_acc_[j] += j < accepted ? 1.0f : 0.0f;
        }
    }
}

double DraftPolicy::chain_chance(int idx, float p) const {
    if (draft_rule_) return rule_chance(rule_surv(idx), p);
    return draft_rate(p);
}

// NInfer's SequenceSpeculativeState: the decayed attempts and accepts by depth under a Beta(2.4, 1) prior; deeper
// depths take a weaker prior when the first is weak (basalt's DraftRuleAdapt::fill, without its top1 correction)
float DraftPolicy::rule_surv(int j) const {
    j = std::clamp(j, 0, kMaxT - 1);
    const float emp0 = (kRulePriorAlpha + ra_acc_[0]) / (kRulePriorMass + ra_att_[0]);
    const float deeper = emp0 < kRulePriorAlpha / kRulePriorMass ? kRulePriorMass * emp0 : kRulePriorAlpha;
    const float e = j == 0 ? emp0 : (deeper + ra_acc_[j]) / (kRulePriorMass + ra_att_[j]);
    return e < 0.02f ? 0.02f : e > 0.98f ? 0.98f : e;
}

bool DraftPolicy::keep_draft(ChainState& st, int idx, float p, int cap) const {
    cap = std::clamp(cap, 1, max_t_);
    if (idx == 0) {
        st = ChainState{};
        st.best_v = 1.0 / cost_ms(1);
    }
    const double a = chain_chance(idx, p);   // draft_rate's blend, or the DraftRule controller's survival blend
    st.q *= a;
    st.e += st.q;
    const int rows = idx + 2;
    if (rows <= cap) {
        const double v = st.e / cost_ms(rows);
        if (v > st.best_v * (1.0 + margin_ / 3.0)) {
            st.best_v = v;
            st.best_rows = rows;
        }
        // a width not measured yet is tried a few times when the chain is likely to hold that far
        if (cost_n_[bk_][rows] < kProbes && st.q >= 0.15) st.best_rows = rows;
    }
    st.kept = st.best_rows - 1;
    if (rows + 1 > cap) return false;                       // no row left for another draft
    // one or two more drafts, each as likely to hold as this one did, could they beat the best width so far?
    const double v1 = (st.e + st.q * a) / cost_ms(rows + 1);
    const double v2 = rows + 2 <= cap ? (st.e + st.q * a + st.q * a * a) / cost_ms(rows + 2) : 0.0;
    return std::max(v1, v2) > st.best_v * (1.0 + margin_ / 3.0) || (cost_n_[bk_][rows + 1] < kProbes && st.q * a >= 0.15);
}

double DraftPolicy::chain_rate(int match) const {
    // prior: a chained draft is a lookup continuing the MTP's drafts - weaker evidence than a plain match of that length
    constexpr double kChainPrior[kBuckets] = {0.45, 0.65, 0.8, 0.9};
    const int b = bucket(match);
    return (cok_[b] + kPriorN * kChainPrior[b]) / (cok_[b] + cbad_[b] + kPriorN);
}

int DraftPolicy::chain(int t_mtp, double p_mtp, int k_avail, int match) const {
    t_mtp = std::clamp(t_mtp, 1, max_t_);
    // burst-b2: under the bet, the chained window's total width works within the bet's ceiling
    const int cap = bet_on_ ? std::min(max_t_, t_bet_) : max_t_;
    const int kmax = std::min(k_avail, cap - t_mtp);
    if (kmax <= 0) return 0;
    const double e0 = mtp_tokens(t_mtp), base = e0 / cost_ms(t_mtp), c = chain_rate(match);
    p_mtp = std::clamp(p_mtp, 0.0, 1.0);
    double gain = 0.0, ci = 1.0, best = 0.0;
    int best_k = 0;
    for (int k = 1; k <= kmax; ++k) {
        ci *= c;
        gain += ci;
        const double r = (e0 + p_mtp * gain) / cost_ms(t_mtp + k);
        if (r > best) { best = r; best_k = k; }
    }
    const int t_full = t_mtp + kmax;
    if (best_k > 0 && best > base * (1.0 + margin_)) {
        // As choose(): a profitable shorter chain must not keep a stale full size from being measured again.
        if (best_k < kmax && p_mtp * c >= 0.6 && stale(t_full)) return kmax;
        return best_k;
    }
    // as choose(): a size whose cost is only guessed is tried a few times when the continuation looks likely
    if ((cost_n_[bk_][t_full] < kProbes || stale(t_full)) && p_mtp * c >= 0.6) return kmax;
    return 0;
}

void DraftPolicy::observe_chain(int t_mtp, int k, int accepted, int match, double round_ms) {
    const int t = std::clamp(t_mtp + k, 1, kMaxT);
    if (burst_edit_) burst_streak_ = 0;   // burst-a: a chained window carries the MTP's drafts - the streak ends
    if (bet_on_) bet_reset();             // burst-b2: the streak ended with it - the bet resets to its floor
    if (round_ms > 0) {
        round_ms = clamp_sample(t, round_ms);
        cost_[bk_][t] = learned_cost(t, round_ms);
        cost_n_[bk_][t] += 1.0;
        last_[bk_][t] = rounds_;
    }
    rounds_ += 1.0;
    // the MTP part is an ordinary MTP window as far as its own drafts go
    const int mtp_acc = std::min(accepted, t_mtp - 1);
    const double got = mtp_acc + 1.0;
    mtp_tok_[t_mtp] = mtp_n_[t_mtp] > 0 ? (1.0 - kTokAlpha) * mtp_tok_[t_mtp] + kTokAlpha * got : got;
    mtp_n_[t_mtp] += 1.0;
    if (accepted < t_mtp - 1) return;   // the chain was never reached: it says nothing about the lookup
    const int b = bucket(match), ok = accepted - (t_mtp - 1);
    cok_[b] = kDecay * cok_[b] + ok;
    cbad_[b] = kDecay * cbad_[b] + (ok < k ? 1.0 : 0.0);
}

}  // namespace strata::spec
