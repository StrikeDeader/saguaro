// tap_split_test: which stage of a layer split captures which DFlash2 / DMTP tap row
// (include/saguaro_qfn/prefill/tap_split.hpp).  Pure, no GPU - the plan's CPU-side unit test of the per-stage slot mapping.
#include "saguaro_qfn/prefill/tap_split.hpp"

#include <cstdio>
#include <vector>

namespace ps = strata::prefill;

static int g_fail = 0;
static void expect(bool ok, const char* what) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

// the stages own [0,11) [11,22) [22,33) [33,40): the 4-T4 Qwen4-35B-A3B split the plan names ("11,22,33")
static const std::vector<int> kCuts = {0, 11, 22, 33, 40};

static std::vector<ps::TapRow> owned(int stage, const std::vector<int>& taps, bool mix, int64_t n_layers = 40) {
    return ps::tap_rows_for_stage(taps, n_layers, kCuts[stage], kCuts[stage + 1], mix);
}

static bool has(const std::vector<ps::TapRow>& v, int slot, int layer) {
    for (const ps::TapRow& r : v)
        if (r.slot == slot && r.layer == layer) return true;
    return false;
}

int main() {
    // DMTP's taps (DmtpDrafter::tap_layers): layers 1, 11, 21, 31 and the final mixer (the last layer)
    const std::vector<int> dm = {1, 11, 21, 31, 39};
    // one card: every tap, DFlash2's tap of l produced by l, DMTP's by l + 1 (the final mixer by the last layer)
    {
        const auto df2 = ps::tap_rows_for_stage(dm, 40, 0, 40, false);
        expect(df2.size() == 5, "one card owns every DFlash2 tap");
        for (size_t i = 0; i < dm.size(); ++i) expect(df2[i].slot == (int) i && df2[i].layer == dm[i], "DFlash2: tap l produced by l");
        const auto mx = ps::tap_rows_for_stage(dm, 40, 0, 40, true);
        expect(mx.size() == 5, "one card owns every DMTP tap");
        expect(has(mx, 0, 2) && has(mx, 1, 12) && has(mx, 2, 22) && has(mx, 3, 32), "DMTP: tap L produced by layer L + 1");
        expect(has(mx, 4, 39), "DMTP: the final mixer's tap is produced by the last layer");
    }
    // the 4-way split: each tap on exactly one stage, the final mixer on the last
    {
        int count[5] = {0, 0, 0, 0, 0};
        for (int st = 0; st < 4; ++st)
            for (const ps::TapRow& r : owned(st, dm, true)) {
                expect(r.slot >= 0 && r.slot < 5, "a tap's slot is in range");
                ++count[r.slot];
                if (r.slot == 4) expect(st == 3, "the final mixer's tap is owned by the last stage");
            }
        for (int s = 0; s < 5; ++s) expect(count[s] == 1, "every DMTP tap is owned by exactly one stage");
        const auto s0 = owned(0, dm, true);
        expect(s0.size() == 1 && s0[0].slot == 0 && s0[0].layer == 2, "stage 0 [0,11) owns tap 1 (layer 2's mix)");
        const auto s1 = owned(1, dm, true);
        expect(s1.size() == 1 && s1[0].slot == 1 && s1[0].layer == 12, "stage 1 [11,22) owns tap 11 (layer 12's mix)");
        const auto s2 = owned(2, dm, true);
        expect(s2.size() == 2 && has(s2, 2, 22) && has(s2, 3, 32), "stage 2 [22,33) owns taps 21 and 31");
        const auto s3 = owned(3, dm, true);
        expect(s3.size() == 1 && s3[0].slot == 4 && s3[0].layer == 39, "stage 3 [33,40) owns the final mixer");
        // DFlash2's taps on the same split: tap l on the stage owning l
        int dcount[5] = {0, 0, 0, 0, 0};
        for (int st = 0; st < 4; ++st)
            for (const ps::TapRow& r : owned(st, dm, false)) ++dcount[r.slot];
        for (int s = 0; s < 5; ++s) expect(dcount[s] == 1, "every DFlash2 tap is owned by exactly one stage");
        expect(owned(1, dm, false)[0].layer == 11, "DFlash2: stage 1 owns tap 11 (its own layer 11)");
    }
    // a two-way split, and taps near the edges: a tap of layer n_layers - 2 is produced by the last layer even when
    // mixed (L + 1 == n_layers - 1), and an out-of-range layer number is owned by nobody
    {
        const auto two = ps::tap_rows_for_stage({0, 38, 39}, 40, 0, 20, true);
        expect(two.size() == 1 && two[0].slot == 0 && two[0].layer == 1, "two-way: only tap 0 falls in [0,20)");
        const auto last = ps::tap_rows_for_stage({38, 39}, 40, 20, 40, true);
        expect(last.size() == 2 && has(last, 0, 39) && has(last, 1, 39), "taps 38 and 39 are both produced by layer 39");
        const auto bad = ps::tap_rows_for_stage({-1, 40, 41}, 40, 0, 40, true);
        expect(bad.empty(), "out-of-range layers are owned by nobody");
        expect(ps::tap_rows_for_stage({}, 40, 0, 40, true).empty(), "no taps, no rows");
    }
    // the local slot: the row's index in the stage's owned list, -1 when the stage does not own the tap
    {
        const auto s2 = owned(2, dm, true);
        expect(ps::tap_local_slot(s2, 2) == 0 && ps::tap_local_slot(s2, 3) == 1, "local slots follow the owned order");
        expect(ps::tap_local_slot(s2, 4) == -1, "an unowned tap has no local slot");
        expect(ps::tap_local_slot(s2, -1) == -1, "slot -1 has no local slot");
    }
    if (g_fail == 0) {
        std::printf("tap_split_test OK\n");
        return 0;
    }
    std::fprintf(stderr, "tap_split_test: %d failure(s)\n", g_fail);
    return 1;
}