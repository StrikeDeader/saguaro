// tests/ik2_conf_window_test.cpp - the drafting window by the drafter's own probability of each draft
// (src/ik2/ik2_conf_window.hpp, SAGUARO_IK2_DRAFT_POLICY=prob), no GPU: the confidence bins, the record of the
// drafts the model judged (the drafter's probability as the prior, greedy and sampled apart, the decay), when the
// record has learned enough to take over from the rule by position, and the width the probabilities, the record
// and the costs give.
#include "../src/ik2/ik2_conf_window.hpp"

#include <cmath>
#include <cstdio>

namespace {

int fails = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        ++fails;
        std::printf("FAIL %s\n", what);
    }
}

void expect_near(double a, double b, double tol, const char* what) {
    if (!(std::fabs(a - b) <= tol)) {
        ++fails;
        std::printf("FAIL %s (%.6f against %.6f)\n", what, a, b);
    }
}

}  // namespace

int main() {
    // (the engine's own costs: SpecCtl's prior at a 262,144 context's RTX 3090, src/ik2/ik2_main.cu)
    const double c[] = {0, 7.8e-3, 13.2e-3, 14.9e-3, 17.0e-3, 19.1e-3, 21.0e-3, 23.2e-3, 25.3e-3};
    const double c_plain = 7.8e-3;

    {   // the bins: an edge goes to the bin above it
        expect(ik2::conf_bin(0.0f) == 0, "0 in the first bin");
        expect(ik2::conf_bin(0.19f) == 0, "0.19 in the first bin");
        expect(ik2::conf_bin(0.2f) == 1, "0.2 in the second");
        expect(ik2::conf_bin(0.35f) == 2, "0.35 in the third");
        expect(ik2::conf_bin(0.5f) == 3, "0.5 in the fourth");
        expect(ik2::conf_bin(0.65f) == 4, "0.65 in the fifth");
        expect(ik2::conf_bin(0.8f) == 5, "0.8 in the sixth");
        expect(ik2::conf_bin(0.9f) == 6, "0.9 in the seventh");
        expect(ik2::conf_bin(0.95f) == 7, "0.95 in the eighth");
        expect(ik2::conf_bin(0.98f) == 8, "0.98 in the ninth");
        expect(ik2::conf_bin(0.995f) == 9, "0.995 in the tenth");
        expect(ik2::conf_bin(1.0f) == 9, "1 in the tenth");
    }

    {   // before any record the chance a draft is kept is the drafter's own probability, capped
        const ik2::ConfRecord rec;
        expect_near(rec.q(0, 0, 0.5f), 0.5, 1e-6, "no record: the probability itself");
        expect_near(rec.q(1, 5, 0.3f), 0.3, 1e-6, "no record, a sampled request: the probability itself");
        expect(rec.q(0, 0, 0.999f) == 0.99, "no record: the chance capped at 0.99");
    }

    {   // a window's drafts judged: the ones reached, kept or not, by bin and position
        ik2::ConfRecord rec;
        const float cf[8] = {0.9f, 0.5f, 0.1f, 0.1f, 0.7f, 0.7f, 0.7f, 0.7f};
        rec.judged(8, 3, cf, 0);   // 3 of 7 kept: drafts 0..2 reached and kept, draft 3 reached and missed
        expect(rec.qa[0][0][6] == 1 && rec.qn[0][0][6] == 1, "draft 0 (the bin of 0.9) kept");
        expect(rec.qa[0][1][3] == 1 && rec.qn[0][1][3] == 1, "draft 1 (the bin of 0.5) kept");
        expect(rec.qa[0][2][0] == 1 && rec.qn[0][2][0] == 1, "draft 2 (the bin of 0.1) kept");
        expect(rec.qa[0][3][0] == 0 && rec.qn[0][3][0] == 1, "draft 3 reached and missed");
        expect(rec.qn[0][4][0] == 0 && rec.qn[0][5][0] == 0, "the drafts past the miss not judged");
        expect(rec.QA[0][6] == 1 && rec.QA[0][3] == 1, "the bins' kept counts");
        // (drafts 2 and 3 share the bin of 0.1: the second's addition over the first's, decayed)
        expect_near(rec.QA[0][0], 0.998, 1e-12, "the bin of 0.1: one kept of two, the count decayed");
        expect_near(rec.QN[0][0], 1.998, 1e-12, "the bin of 0.1: two judged, the count decayed");
        rec.judged(8, 3, cf, 0);   // (a second window: the counts decay, not reset)
        expect_near(rec.qn[0][0][6], 1.995, 1e-12, "a position's count decays by 0.995");
        expect_near(rec.QN[0][6], 1.998, 1e-12, "a bin's total decays by 0.998");
    }

    {   // greedy and sampled requests learn apart
        ik2::ConfRecord rec;
        const float cf[8] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
        rec.judged(8, 7, cf, 1);   // a sampled window, every draft kept
        expect_near(rec.q(0, 0, 0.9f), (double) 0.9f, 1e-12, "the greedy record untouched by the sampled one");
        expect(rec.q(1, 0, 0.9f) > 0.9, "the sampled record lifts its own chance");
        // (the bin's seven additions decayed within the call: sum 0.998^k, k = 0 .. 6)
        double s = 0, p = 1;
        for (int k = 0; k < 7; ++k) s += p, p *= 0.998;
        const double all = (s + 4.0 * 0.9f) / (s + 4.0);
        expect_near(rec.q(1, 0, 0.9f), (1.0 + 4.0 * all) / 5.0, 1e-12, "the sampled chance's value");
    }

    {   // a record that keeps low-confidence drafts lifts them: the judged outweigh the drafter's word
        ik2::ConfRecord rec;
        const float cf[8] = {0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
        for (int i = 0; i < 20; ++i) rec.judged(8, 7, cf, 0);
        expect(rec.q(0, 0, 0.1f) > 0.9, "20 windows of kept 0.1 drafts: the chance far above 0.1");
        expect(rec.q(0, 0, 0.1f) == 0.99, "... and capped at 0.99");
        const float low[7] = {0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
        expect(ik2::conf_choose(7, low, rec, 0, c, c_plain, 100.0) == 8,
               "the learned record chooses the widest window the costs allow");
    }

    {   // the take-over: when the record has learned enough (SAGUARO_IK2_DRAFT_LEARN, 16)
        ik2::ConfRecord rec;
        expect(!rec.learned(0, 16.0), "no record: not learned");
        const float lo[8] = {0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
        for (int i = 0; i < 20; ++i) rec.judged(8, 7, lo, 0);
        expect(rec.learned(0, 16.0), "every judged draft in one bin: learned");
        expect(!rec.learned(0, 200.0), "200 asked of some 138 judged: not learned");
        ik2::ConfRecord rec2;
        const float mid[5] = {0.3f, 0.3f, 0.3f, 0.3f, 0.3f};
        for (int i = 0; i < 4; ++i) rec2.judged(8, 7, lo, 0);   // some 28 in the bin of 0.1
        for (int i = 0; i < 2; ++i) rec2.judged(5, 4, mid, 0);   // 8 in the bin of 0.3
        expect(!rec2.learned(0, 16.0), "a bin of 8 under 16 with the total under 80: not learned");
        for (int i = 0; i < 10; ++i) rec2.judged(8, 7, lo, 0);   // some 98 in the first bin, 8 in the second
        expect(rec2.learned(0, 16.0), "the small bin under a tenth of the judged: learned");
    }

    {   // the width: the expected tokens over the answer's rate against each window's time
        const float hi[7] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
        const ik2::ConfRecord rec;
        expect(ik2::conf_choose(7, hi, rec, 0, c, c_plain, 100.0) == 8,
               "sure drafts at 100 tokens a second: the widest window");
        const float lowcf[7] = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
        expect(ik2::conf_choose(7, lowcf, rec, 0, c, c_plain, 100.0) == 1,
               "drafts the model would not keep: a plain token");
        const float mix[7] = {0.95f, 0.95f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
        expect(ik2::conf_choose(7, mix, rec, 0, c, c_plain, 100.0) == 3,
               "the window ends where the drafts stop paying");
        expect(ik2::conf_choose(1, mix, rec, 0, c, c_plain, 100.0) == 2, "one draft: the width at most 2");
        expect(ik2::conf_choose(7, mix, rec, 0, c, c_plain, 1000.0) == 1,
               "an answer 10 times the rate: no window pays its time");
        double cbig[9] = {};
        for (int b = 2; b <= 8; ++b) cbig[b] = 0.12;
        expect(ik2::conf_choose(7, hi, rec, 0, cbig, c_plain, 100.0) == 1,
               "windows of 120 ms against a 7.8 ms plain token: a plain token");
    }

    std::printf("ik2_conf_window_test: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}