// src/ik2/ik2_lane_tune.hpp - saguaro-ik2's CPU lane's size trial (SAGUARO_IK2_LANE_TUNE), as the decisions it
// makes: no GPU here, no clock, no file - tests/ik2_lane_tune_test.cpp drives them on synthetic block timings.
//
// Ported by hand from upstream's ik2_main.cu: the trial 180ebe40c began, rewritten round by round on the answers'
// own tokens by e3161035d, a9132b27d and d16c7f7a1.  The engine (src/ik2/ik2_main.cu's lane_tune_*) keeps the
// tokens' timing, the other programs' CPU reads, the lane's set_active and the calibration file's lines, and asks
// these the trial's every decision - a block's value, the first round's climb cut, the sizes that leave a round,
// when the trial is over, which size is kept - so the engine and the unit test read the same rules.
//
// The same answers at every size: a lane's size changes who computes a row, never the row.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace ik2::tune {

constexpr int kLtTok = 6, kLtAfterBreak = 2, kLtWarm = 32, kLtMinR = 4, kLtMaxR = 40, kLtCheckR = 16;
constexpr double kLtCut = 1.4, kLtFar = 1.08, kLtCap = 0.015, kLtTol = 0.0075, kLtRes = 0.004, kLtTop = 0.02;
constexpr double kLtBusy = 1.25, kLtQuiet = 0.75, kLtRound = 1.0;
constexpr long long kLtCheck = 2000, kLtCheckWeak = 300;
constexpr int kLtWaitMax = 1500;

struct LaneTune {
    bool on = false;
    int pick = 0, maxn = 0, active = 0, logi = 0, phys = 0, load_pick = 0;   // (sizes: lane threads)
    std::vector<int> ladder;                // the sizes a trial may try on this PC, ascending
    std::vector<int> cand;                  // a trial's sizes still in it, ascending (empty: no trial)
    std::vector<std::vector<double>> val;   // each one's block value by round, seconds a token
    std::vector<std::pair<int, double>> out;   // the sizes that left: size, seconds a token
    std::vector<double> rv, smp;            // this round's values; this block's token times
    int pos = -1, settle = 0, tokens = 0, max_rounds = 0, dirty = 0, waited = 0;
    bool beside = false;                    // (a PC that is never quiet: the trial run beside the other programs)
    bool check = false, waiting = false, said = false, twice = false;
    double r_all = 0, r_self = 0, r_at = 0;   // the round's start: the CPU times
    double t_last = 0;                      // the last decoded token's start (0: none to measure from)
    unsigned long long e_last = 0;
    long long n_dec = 0, next_check = 0, check0 = kLtCheck, gap = kLtCheck;   // (decoded tokens; the looks again)
    std::string path, key;
    double s_all = 0, s_self = 0, s_at = 0, share = 1.0;   // the other programs' CPUs: the last look
    double ring_w[16] = {}, ring_o[16] = {};
    int ring_n = 0, ring_i = 0;
    bool known = false, reduced = false;
    FILE* log = nullptr;                    // SAGUARO_IK2_LANE_TUNE_LOG=file: every token's size, ms, lane experts, state
};

/// a block's value: its kLtTok tokens' mean, a token counted at 3x the block's median at most (smp: exactly kLtTok
/// token times, seconds)
inline double block(const std::vector<double>& smp) {
    std::vector<double> srt = smp;
    std::sort(srt.begin(), srt.end());
    const double cap = 3.0 * 0.5 * (srt[(size_t) kLtTok / 2 - 1] + srt[(size_t) kLtTok / 2]);
    double v = 0;
    for (double x : smp) v += std::min(x, cap);
    return v / kLtTok;
}

/// the other programs' CPUs over the last `sec` seconds (-1: not known, or not looked at for that long yet)
inline double others(const LaneTune& T, double sec) {
    double w = 0, ow = 0;
    for (int k = 0; k < T.ring_n && w < sec; ++k) {
        const int i = (T.ring_i - 1 - k + 32) % 16;
        w += T.ring_w[i], ow += T.ring_o[i] * T.ring_w[i];
    }
    return w >= 0.75 * sec && w > 0 ? ow / w : -1.0;
}

/// a trial's sizes: the ladder's whole for the first (check false), the size kept and the ladder's on either side of
/// it for a look again
inline void begin(LaneTune& T, bool check) {
    T.cand.clear();
    if (check) {   // (the size kept and the ladder's sizes on either side of it)
        const auto it = std::lower_bound(T.ladder.begin(), T.ladder.end(), T.pick);
        if (it != T.ladder.begin()) T.cand.push_back(*(it - 1));
        T.cand.push_back(T.pick);
        const auto up = it != T.ladder.end() && *it == T.pick ? it + 1 : it;
        if (up != T.ladder.end()) T.cand.push_back(*up);
    } else {
        T.cand = T.ladder;
    }
    if (T.cand.size() < 2) T.cand.clear();
    T.val.assign(T.cand.size(), {}), T.out.clear(), T.rv.clear(), T.smp.clear();
    T.pos = -1, T.tokens = 0, T.dirty = 0, T.waited = 0, T.check = check, T.waiting = T.said = T.beside = false;
    T.max_rounds = check ? kLtCheckR : kLtMaxR;
}

// a size's mean over the rounds, and its difference to size b round by round: the mean and its standard error
inline double mean(const std::vector<double>& v) {
    double s = 0;
    for (double x : v) s += x;
    return v.empty() ? 0.0 : s / (double) v.size();
}
inline void diff(const LaneTune& T, int j, int b, double& md, double& se) {
    const auto &a = T.val[(size_t) j], &c = T.val[(size_t) b];
    const size_t R = std::min(a.size(), c.size());
    md = se = 0;
    if (R == 0 || j == b) return;
    for (size_t r = 0; r < R; ++r) md += a[r] - c[r];
    md /= (double) R;
    double ss = 0;
    for (size_t r = 0; r < R; ++r) ss += (a[r] - c[r] - md) * (a[r] - c[r] - md);
    se = R > 1 ? std::sqrt(ss / (double) (R - 1) / (double) R) : 1e30;
}
inline void drop(LaneTune& T, int j, double v) {   // (v: its seconds a token; < 0: never tried)
    T.out.push_back({T.cand[(size_t) j], v});
    T.cand.erase(T.cand.begin() + j), T.val.erase(T.val.begin() + j);
    if (T.rv.size() > (size_t) j) T.rv.erase(T.rv.begin() + j);
}

/// the first round's climb (call with R == 0, !check and j > 0 - the size at j just measured its block): no further
/// than a size kLtCut times slower than a smaller one.  Go: on; Retry: one slow block proves nothing, this size once
/// more; Cut: j and the sizes above it leave (j with its block, the ones above never tried); Redo: other programs
/// worked in this round (round_dirty), no proof - the round again (T.dirty and T.pos updated)
enum class Climb { Go, Retry, Cut, Redo };
inline Climb climb(LaneTune& T, int j, bool round_dirty) {
    const int n = (int) T.cand.size();
    const double low = *std::min_element(T.rv.begin(), T.rv.begin() + j);
    if (T.rv[(size_t) j] <= kLtCut * low) return T.twice = false, Climb::Go;
    if (!T.twice) return T.twice = true, Climb::Retry;   // (one slow block proves nothing: this size once more)
    if (round_dirty) return ++T.dirty, T.pos = -1, Climb::Redo;   // (no proof - the round again)
    for (int q = n - 1; q >= j; --q) drop(T, q, q > j ? -1.0 : T.rv[(size_t) q]);
    return T.twice = false, Climb::Cut;
}

/// a round kept: this round's values (T.rv) joined to the sizes' rounds, the sizes that leave, and whether the
/// trial is over (true: lane_tune_done's place)
inline bool round(LaneTune& T) {
    for (size_t j = 0; j < T.cand.size(); ++j) T.val[j].push_back(T.rv[j]);
    const int R = (int) T.val[0].size();
    for (bool again = true; again && T.cand.size() > 1;) {
        again = false;
        const int n = (int) T.cand.size();
        std::vector<double> m(n);
        int best = 0;
        for (int j = 0; j < n; ++j)
            if ((m[j] = mean(T.val[(size_t) j])) < m[best]) best = j;
        for (int j = n - 1; j >= 0 && !again; --j) {
            // (a look again: the size kept leaves on evidence only)
            if (j == best || (T.check && R < kLtMinR && T.cand[(size_t) j] == T.pick)) continue;
            double md, se;
            diff(T, j, best, md, se);
            // (the first rounds: by each size's best block, so one slow block drops none; never after one round)
            const auto low = [&](int q) { return *std::min_element(T.val[(size_t) q].begin(), T.val[(size_t) q].end()); };
            // (looked at every round: the fewer the rounds, the more standard errors asked for)
            if (R < kLtMinR ? R > 1 && low(j) > kLtFar * low(best) : md - (2.5 + 6.0 / R) * se > kLtCap * m[best])
                drop(T, j, m[j]), again = true;
        }
    }
    bool over = T.cand.size() == 1 || R >= T.max_rounds;
    if (!over && R >= kLtMinR) {
        const int n = (int) T.cand.size();
        int best = 0;
        for (int j = 1; j < n; ++j)
            if (mean(T.val[(size_t) j]) < mean(T.val[(size_t) best])) best = j;
        const double mb = mean(T.val[(size_t) best]);
        over = true;
        for (int j = 0; j < n && over; ++j) {
            double md, se;
            diff(T, j, best, md, se);
            over = j == best || se <= kLtRes * mb || md + 2.0 * se <= kLtTol * mb;
        }
    }
    return over;
}

/// a trial's end: which size is kept (an index into T.cand), the best's, and the noise the keep rests on (the
/// largest size's standard error over the best's mean)
struct Take {
    int take = 0, best = 0;
    double noise = 0;
    std::vector<double> m, md, se;   // each size left's mean, and its difference to the best's: the mean and its standard error
};
inline Take take(const LaneTune& T) {
    const int n = (int) T.cand.size();
    Take r;
    r.m.assign(n, 0.0), r.md.assign(n, 0.0), r.se.assign(n, 0.0);
    int best = 0, inc = -1;
    for (int j = 0; j < n; ++j) {
        r.m[j] = mean(T.val[(size_t) j]);
        if (r.m[j] < r.m[best]) best = j;
        if (T.cand[(size_t) j] == T.pick) inc = j;
    }
    auto smallest = [&] {   // (the smallest size within its own noise of the best)
        int j = 0;
        while (j < n && j != best && r.md[j] > std::min(kLtCap, std::max(kLtTol, 2.0 * r.se[j] / r.m[best])) * r.m[best]) ++j;
        if (j >= n) j = best;
        if (n > 1 && T.cand[(size_t) j] >= T.logi - 1) {   // every logical CPU but one (so the best): only when it is
            int second = -1;                               // the best beyond doubt - else the best of the others
            for (int q = 0; q < n; ++q)
                if (q != j && (second < 0 || r.m[q] < r.m[second])) second = q;
            if (r.md[second] <= kLtTop * r.m[best] + 2.0 * std::min(r.se[second], r.m[best])) j = second;
        }
        return j;
    };
    for (int j = 0; j < n; ++j) diff(T, j, best, r.md[j], r.se[j]);
    int tk;
    if (!T.check || inc < 0) tk = smallest();
    else tk = inc != best && r.md[inc] > std::max(2.0 * r.se[inc], kLtCap * r.m[best]) ? smallest() : inc;
    double noise = 0;
    for (int j = 0; j < n; ++j) noise = std::max(noise, r.se[j] < 1e29 ? r.se[j] / r.m[best] : 0.0);
    r.take = tk, r.best = best, r.noise = noise;
    return r;
}

}  // namespace ik2::tune