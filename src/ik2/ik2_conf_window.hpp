// src/ik2/ik2_conf_window.hpp - the drafting window by the drafter's own probability of each draft
// (SAGUARO_IK2_DRAFT_POLICY=prob): the pure decision - the drafts' probabilities and the record of the drafts the
// model judged give the window's width.  src/ik2/ik2_main.cu's SpecCtl keeps the record and the costs and asks
// conf_choose at each step; tests/ik2_conf_window_test.cpp checks the decision on the CPU, no GPU.
//
// A draft is kept about as often as the drafter was sure of it, so a step's drafts say how many are worth a window
// slot: the chance each is kept comes from the record of the drafts reached - by confidence bin and position,
// greedy and sampled requests apart, the decayed counts over the drafter's own probability as the prior (weight 4:
// four times the weight the probability itself carries) - and the window ends where the next draft's expected token
// no longer pays its slot's time at the rate the answer runs at.
#pragma once

#include <algorithm>
#include <cmath>

namespace ik2 {

/// the widest window the rule chooses (kBlockMax in the engine)
constexpr int kConfMaxW = 8;
/// the confidence bins (the edges below; a probability of 1 goes in the last)
constexpr int kConfBins = 10;

/// the bin of a draft's confidence
inline int conf_bin(float cf) {
    static const float e[kConfBins - 1] = {0.2f, 0.35f, 0.5f, 0.65f, 0.8f, 0.9f, 0.95f, 0.98f, 0.995f};
    int b = 0;
    while (b < kConfBins - 1 && cf >= e[b]) ++b;
    return b;
}

/// The record of the drafts the model judged, by confidence bin and position, greedy (0) and sampled (1) apart.
struct ConfRecord {
    double qa[2][kConfMaxW][kConfBins] = {}, qn[2][kConfMaxW][kConfBins] = {};
    double QA[2][kConfBins] = {}, QN[2][kConfBins] = {};
    /// A draft's chance of being kept: the bin's and the position's counts over the prior the drafter's own
    /// probability gives (weight 4 - the probability itself, four times over).  Before any record: the
    /// probability.  (The confidences given are the drafter's own, in [0, 1].)
    double q(int s, int j, float cf) const {
        const int b = conf_bin(cf);
        const double all = (QA[s][b] + 4.0 * cf) / (QN[s][b] + 4.0);
        return std::min(0.99, (qa[s][j][b] + 4.0 * all) / (qn[s][j][b] + 4.0));
    }
    /// A window's drafts reached (every one before them kept): judged, kept or not, by bin and position.
    void judged(int B, int acc, const float* cf, int s) {
        for (int j = 0; j + 1 < B && j <= acc; ++j) {
            const int b = conf_bin(cf[j]);
            const double k = j < acc ? 1.0 : 0.0;
            qn[s][j][b] = 0.995 * qn[s][j][b] + 1.0, qa[s][j][b] = 0.995 * qa[s][j][b] + k;
            QN[s][b] = 0.998 * QN[s][b] + 1.0, QA[s][b] = 0.998 * QA[s][b] + k;
        }
    }
    /// The record outweighs the drafter's word: every bin that holds a tenth of the judged drafts or more has
    /// `learn` of them (16: four times the weight q() gives the drafter's own probability).  Counts of the record
    /// alone - no time, no hardware constant.
    bool learned(int s, double learn) const {
        double n = 0, low = 0;
        for (int b = 0; b < kConfBins; ++b) {
            n += QN[s][b];
            if (QN[s][b] < learn) low = std::max(low, QN[s][b]);
        }
        return n >= learn && n >= kConfBins * low;
    }
};

/// The width for K drafts with their confidences (1: a plain token): the window ends where the next draft's
/// expected token no longer pays its slot's time at the rate the answer runs at - a step is worth what it adds at
/// the rate the answer runs at (L tokens a second), not its own ratio alone.  c[b]: the window of b's seconds,
/// c_plain: a plain token's.  (The drafter's own step is not charged: it is spent before the width is chosen, and
/// the plain option's worth carries it as well.)
inline int conf_choose(int K, const float* cf, const ConfRecord& rec, int s, const double* c, double c_plain,
                       double L) {
    int best = 1;
    double vb = 1.0 - L * c_plain, e = 1.0, reach = 1.0;
    for (int b = 2; b <= K + 1 && b <= kConfMaxW; ++b) {
        reach *= rec.q(s, b - 2, cf[b - 2]), e += reach;
        const double v = e - L * c[b];
        if (v > vb) vb = v, best = b;
    }
    return best;
}

}  // namespace ik2