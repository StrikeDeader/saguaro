// tests/ik2_lane_tune_test.cpp - saguaro-ik2's CPU lane's size trial's decisions on synthetic block timings
// (src/ik2/ik2_lane_tune.hpp; no GPU, no clock, no file).  A block's value (the tokens' mean, a slow token counted
// at 3x the median at most), the first round's climb cut (a size kLtCut times slower than a smaller one leaves in
// two blocks running, in a quiet round), the sizes that leave the early and the later rounds, when the trial is
// over, the size kept (the smallest within its own noise of the best; every logical CPU but one only when it is the
// best beyond doubt), a look again's sizes, and the other programs' CPUs' ring.
#include "../src/ik2/ik2_lane_tune.hpp"

#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace {

using namespace ik2::tune;

// a trial of the ladder's whole sizes, the load's timing having picked `pick`
LaneTune trial(std::vector<int> ladder, int pick, int logi) {
    LaneTune T;
    T.ladder = ladder;
    T.pick = pick;
    T.logi = logi;
    begin(T, false);
    return T;
}

// one round: each size still in it gets its block value (seconds a token); true: the trial is over
bool do_round(LaneTune& T, const std::vector<double>& vals) {
    T.rv.assign(T.cand.size(), 0.0);
    for (size_t j = 0; j < T.cand.size() && j < vals.size(); ++j) T.rv[j] = vals[j];
    return round(T);
}

// the trial run to its end the way the engine runs it (round by round, the sizes in turns up and down, the first
// round's climb cut), on synthetic timings: each size's block value its `base` seconds a token with a deterministic
// wiggle by round, so the standard errors do not collapse to 0.  Quiet rounds (no other program ever works in one).
// Returns the size kept.
int run_trial(LaneTune& T, const std::vector<std::pair<int, double>>& timing) {
    auto base_of = [&](int size) {
        for (const auto& t : timing)
            if (t.first == size) return t.second;
        return 1e9;
    };
    while (true) {
        const int R = (int) T.val[0].size();
        int n = (int) T.cand.size();
        T.rv.assign(n, 0.0);
        for (int pos = 0; pos < n;) {
            const int j = R % 2 ? n - 1 - pos : pos;
            T.rv[(size_t) j] = base_of(T.cand[(size_t) j]) * (1.0 + 0.001 * ((T.cand[(size_t) j] + R) % 3));
            if (R == 0 && !T.check && j > 0) {   // (the first round climbs)
                Climb a = climb(T, j, false);
                if (a == Climb::Retry) a = climb(T, j, false);   // (the block again: the same synthetic timing)
                if (a == Climb::Redo) break;   // (a quiet round never reddos)
                if (a == Climb::Cut) {
                    n = (int) T.cand.size();
                    break;
                }
            }
            ++pos;
        }
        if (round(T)) break;
    }
    return T.cand[(size_t) take(T).take];
}

}  // namespace

int main() {
    // a block's value: its tokens' mean, a token counted at 3x the block's median at most
    {
        const std::vector<double> even{0.010, 0.010, 0.010, 0.010, 0.010, 0.010};
        CHECK(std::fabs(block(even) - 0.010) < 1e-12);
        const std::vector<double> one{0.010, 0.010, 0.010, 0.010, 0.010, 0.100};
        // (sorted: the median 0.010, the cap 0.030: the slow token counts 0.030, not 0.100)
        CHECK(std::fabs(block(one) - (0.05 + 0.03) / 6.0) < 1e-12);
        const std::vector<double> two{0.010, 0.010, 0.010, 0.010, 0.050, 0.050};
        CHECK(std::fabs(block(two) - (0.04 + 0.03 + 0.03) / 6.0) < 1e-12);
    }

    // a size's mean over the rounds, and its difference to another's round by round
    {
        CHECK(mean({}) == 0.0);
        const std::vector<double> v{1.0, 2.0, 3.0};
        CHECK(std::fabs(mean(v) - 2.0) < 1e-12);
        LaneTune T;
        T.val = {{1.0, 2.0}, {2.0, 2.0}};
        double md = 0, se = 0;
        diff(T, 0, 1, md, se);   // (the differences -1, 0: the mean -0.5, its standard error 0.5)
        CHECK(std::fabs(md + 0.5) < 1e-12 && std::fabs(se - 0.5) < 1e-12);
        diff(T, 1, 1, md, se);
        CHECK(md == 0.0 && se == 0.0);
    }

    // the first round's climb: no further than a size kLtCut times slower than a smaller one, in two blocks running
    {
        LaneTune T = trial({8, 10, 12, 16}, 8, 20);
        T.rv = {1.0, 1.0, 2.0, 0.0};   // (12 at twice the smaller ones' best; 16 not measured yet)
        CHECK(climb(T, 2, false) == Climb::Retry);   // (one slow block proves nothing: this size once more)
        CHECK(T.cand.size() == 4 && T.twice);
        CHECK(climb(T, 2, false) == Climb::Cut);     // (slow again in a quiet round: it and the ones above leave)
        CHECK(!T.twice);
        CHECK(T.cand.size() == 2 && T.cand[0] == 8 && T.cand[1] == 10);
        bool got12 = false, got16 = false;
        for (const auto& o : T.out) {
            if (o.first == 12) { got12 = true; CHECK(std::fabs(o.second - 2.0) < 1e-12); }   // (its block kept)
            if (o.first == 16) { got16 = true; CHECK(o.second < 0); }                        // (never tried)
        }
        CHECK(got12 && got16);
    }
    {   // (within the cut: on, and the retry's memory cleared)
        LaneTune T = trial({8, 10, 12}, 8, 20);
        T.rv = {1.0, 1.3, 1.4};
        T.twice = true;
        CHECK(climb(T, 1, false) == Climb::Go);   // (1.3 is not over 1.4 * 1.0)
        CHECK(!T.twice && T.cand.size() == 3);
    }
    {   // (a round other programs worked in: no proof - the round again)
        LaneTune T = trial({8, 10, 12}, 8, 20);
        T.rv = {1.0, 1.0, 3.0};
        CHECK(climb(T, 2, false) == Climb::Retry);
        CHECK(climb(T, 2, true) == Climb::Redo);
        CHECK(T.dirty == 1 && T.pos == -1 && T.cand.size() == 3);
    }

    // the sizes that leave: by each size's best block in the first rounds (one slow block drops none, and never
    // after one round), by the mean and its standard errors from the fourth on
    {
        LaneTune T = trial({8, 16}, 8, 20);
        CHECK(!do_round(T, {1.0, 1.5}));   // (after one round nothing drops)
        CHECK(T.cand.size() == 2);
        CHECK(do_round(T, {1.0, 1.5}));    // (16's best block 1.5 over 1.08 * 1.0: it leaves, the trial with it)
        CHECK(T.cand.size() == 1 && T.cand[0] == 8);
    }
    {
        LaneTune T = trial({8, 16}, 8, 20);
        CHECK(!do_round(T, {1.0, 1.5}));
        CHECK(!do_round(T, {1.0, 1.01}));   // (16's best block now 1.01: the one slow block dropped nothing)
        CHECK(!do_round(T, {1.0, 1.01}));
        CHECK(!do_round(T, {1.0, 1.01}));   // (the fourth: the outlier's spread keeps the sizes apart - the trial
        CHECK(T.cand.size() == 2);          //  goes on; the one slow block left no proof of anything)
    }
    {   // (the sizes told to the resolution by the fourth round: over, and both stay - they cannot be told apart)
        LaneTune T = trial({8, 16}, 8, 20);
        for (int r = 0; r < 3; ++r) CHECK(!do_round(T, {1.0, 1.01}));
        CHECK(do_round(T, {1.0, 1.01}));    // (se 0 <= kLtRes: measured to the resolution)
        CHECK(T.cand.size() == 2);
    }
    {
        LaneTune T = trial({8, 16}, 8, 20);
        for (int r = 0; r < 3; ++r) CHECK(!do_round(T, {1.0, 1.05}));   // (1.05 within 1.08 of 1.0: no early drop)
        CHECK(do_round(T, {1.0, 1.05}));    // (the fourth: 0.05 over the best by more than kLtCap, se 0: it leaves)
        CHECK(T.cand.size() == 1 && T.cand[0] == 8);
    }
    {   // (a look again: the size kept leaves on evidence only - not in the first rounds)
        LaneTune T;
        T.ladder = {8, 12, 16}, T.pick = 12, T.logi = 20;
        begin(T, true);
        CHECK(T.cand.size() == 3);
        CHECK(T.max_rounds == kLtCheckR);
        CHECK(!do_round(T, {1.0, 2.0, 2.0}));
        CHECK(!do_round(T, {1.0, 2.0, 2.0}));   // (12 slow twice over: the kept size stays, 16 - not kept - leaves)
        CHECK(T.cand.size() == 2 && T.cand[0] == 8 && T.cand[1] == 12);
    }
    {   // (the rounds' most: over at max_rounds whatever the sizes say)
        LaneTune T = trial({8, 16}, 8, 20);
        T.max_rounds = 2;
        CHECK(!do_round(T, {1.0, 1.01}));
        CHECK(do_round(T, {1.0, 1.01}));
        CHECK(T.cand.size() == 2);
    }

    // the size kept: the smallest within its own noise of the best; every logical CPU but one only when it is the
    // best beyond doubt
    {
        LaneTune T = trial({8, 10, 12, 16}, 10, 20);
        for (int r = 0; r < 2; ++r) CHECK(!do_round(T, {1.0, 1.0, 1.0, 1.0}));
        // (all alike: the smallest of them)
        CHECK(T.cand[(size_t) take(T).take] == 8);
    }
    {   // (the best is every logical CPU but one but within kLtTop of another: the other is kept)
        LaneTune T = trial({8, 16}, 8, 17);
        for (int r = 0; r < 2; ++r) CHECK(!do_round(T, {1.01, 1.00}));
        // (16 the best by 0.01 - within the top's 2%: 8, the size that falls first when anything else runs)
        CHECK(T.cand[(size_t) take(T).take] == 8);
    }
    {   // (... but beyond it: every logical CPU but one is kept)
        LaneTune T = trial({8, 16}, 8, 17);
        for (int r = 0; r < 2; ++r) CHECK(!do_round(T, {1.05, 1.00}));
        CHECK(T.cand[(size_t) take(T).take] == 16);
    }
    {   // (a look again keeps the size in use unless another beats it by more than the noise and kLtCap)
        LaneTune T;
        T.ladder = {8, 16}, T.pick = 8, T.logi = 100;
        begin(T, true);
        for (int r = 0; r < 2; ++r) CHECK(!do_round(T, {1.05, 1.00}));
        // (16 clearly better: the kept 8 leaves)
        CHECK(T.cand[(size_t) take(T).take] == 16);
        LaneTune U;
        U.ladder = {8, 16}, U.pick = 8, U.logi = 100;
        begin(U, true);
        for (int r = 0; r < 2; ++r) CHECK(!do_round(U, {1.005, 1.00}));
        // (16 better by 0.005 - within the noise's reach: 8 stays)
        CHECK(U.cand[(size_t) take(U).take] == 8);
    }

    // a whole trial on synthetic timings
    {   // (a many-core PC's widest size far slower: the first round stops climbing there, and the two sizes that
         //  cannot be told apart leave the most CPUs to other programs - the smaller is kept)
        LaneTune T = trial({8, 10, 12, 16}, 10, 20);
        const int kept = run_trial(T, {{8, 1.005}, {10, 1.00}, {12, 1.05}, {16, 2.0}});
        CHECK(kept == 8);
        bool got16 = false, got12 = false;
        for (const auto& o : T.out) {
            if (o.first == 16) { got16 = true; CHECK(o.second > 1.0); }   // (its block, as the climb left it)
            if (o.first == 12) { got12 = true; CHECK(o.second > 1.0); }   // (its block, as the round left it)
        }
        CHECK(got16 && got12);
    }
    {   // (... and where every logical CPU but one is measured the best beyond doubt, that size is kept)
        LaneTune T = trial({8, 10, 12, 16}, 12, 17);
        const int kept = run_trial(T, {{8, 1.20}, {10, 1.15}, {12, 1.10}, {16, 1.00}});
        CHECK(kept == 16);
    }

    // the other programs' CPUs over a window of the last looks
    {
        LaneTune T;
        CHECK(others(T, 2.0) < 0);                       // (nothing looked at: not known)
        T.ring_w[0] = 1.0, T.ring_o[0] = 1.5, T.ring_n = 1, T.ring_i = 1;
        CHECK(others(T, 2.0) < 0);                       // (1 s of the 2 s asked: says nothing of now)
        CHECK(std::fabs(others(T, 0.5) - 1.5) < 1e-12);  // (the 1 s covers 0.75 * 0.5)
        T.ring_w[1] = 1.0, T.ring_o[1] = 2.5, T.ring_n = 2, T.ring_i = 2;
        CHECK(std::fabs(others(T, 1.5) - 2.0) < 1e-12);  // ((1.5 + 2.5) / 2 over the 2 s)
        CHECK(others(T, 3.0) < 0);                       // (2 s of the 3 s: not enough yet)
    }

    // a look again's sizes: the size kept and the ladder's on either side of it
    {
        LaneTune T;
        T.ladder = {8, 10, 12, 16}, T.pick = 10, T.logi = 20;
        begin(T, true);
        CHECK(T.cand.size() == 3 && T.cand[0] == 8 && T.cand[1] == 10 && T.cand[2] == 12);
        T.pick = 8;   // (the ladder's first: nothing below it)
        begin(T, true);
        CHECK(T.cand.size() == 2 && T.cand[0] == 8 && T.cand[1] == 10);
        T.ladder = {8}, T.pick = 8;
        begin(T, false);
        CHECK(T.cand.empty());   // (a ladder of one size: no trial)
    }

    std::printf("ik2_lane_tune_test: ok\n");
    return 0;
}