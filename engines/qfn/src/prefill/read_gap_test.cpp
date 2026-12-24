// read_gap_test: SAGUARO_READ_GAP_LOG's summary math (include/saguaro_qfn/prefill/read_gap.hpp) on synthetic
// between-chunk timings - the p90 rule, the totals / means / shares, the parts-sums-to-gap accounting, the
// locked collector and the one line per read.  Pure, no GPU.
#include "saguaro_qfn/prefill/read_gap.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace rg = strata::prefill::read_gap;

static int g_fail = 0;
static void expect(bool ok, const char* what) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}
static void expect_near(double got, double want, double eps, const char* what) {
    if (!(std::fabs(got - want) <= eps)) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s: got %.6f, want %.6f\n", what, got, want);
    }
}

int main() {
    // p90: the reader's nearest-rank rule (ple_reader.cpp's ReaderStats::percentile at 0.9):
    // k = min(n-1, (size_t)(0.9 * (n - 1) + 0.5))
    {
        expect_near(rg::p90({}), 0.0, 1e-12, "p90 of nothing");
        expect_near(rg::p90({4.0}), 4.0, 1e-12, "p90 of one");
        std::vector<double> ten(10);
        for (int i = 0; i < 10; ++i) ten[i] = i + 1.0;   // 1..10: k = (size_t)(0.9 * 9 + 0.5) = 8 -> the 9th
        expect_near(rg::p90(ten), 9.0, 1e-12, "p90 of 1..10");
        std::vector<double> unsorted = {5.0, 1.0, 3.0, 2.0, 4.0};   // 1..5: k = (size_t)(0.9 * 4 + 0.5) = 4 -> 5
        expect_near(rg::p90(unsorted), 5.0, 1e-12, "p90 does not need sorted input");
        std::vector<double> hundred(100);
        for (int i = 0; i < 100; ++i) hundred[i] = i + 1.0;   // k = (size_t)(0.9 * 99 + 0.5) = 89 -> 90
        expect_near(rg::p90(hundred), 90.0, 1e-12, "p90 of 1..100");
    }

    // summarize: the totals, the per-column means and p90s, and the gap's share of the wall
    {
        std::vector<rg::Sample> s = {
            {10.0, 2.0, 3.0, 5.0},   // gap 10 = row 2 + ple 3 + other 5
            {20.0, 4.0, 6.0, 10.0},
            {30.0, 6.0, 9.0, 15.0},
        };
        std::vector<double> gather = {40.0, 50.0, 60.0, 70.0};   // four chunks: three boundaries + the first
        std::vector<double> ple_l1 = {1.0, 2.0, 3.0, 4.0};
        const rg::Summary r = rg::summarize(s, gather, ple_l1, 1000.0);
        expect(r.boundaries == 3, "summarize: boundaries");
        expect_near(r.gap, 60.0, 1e-9, "summarize: gap total");
        expect_near(r.row_build, 12.0, 1e-9, "summarize: row total");
        expect_near(r.ple_wait, 18.0, 1e-9, "summarize: ple total");
        expect_near(r.other, 30.0, 1e-9, "summarize: other total");
        expect_near(r.gap_mean, 20.0, 1e-9, "summarize: gap mean");
        expect_near(r.row_mean, 4.0, 1e-9, "summarize: row mean");
        expect_near(r.ple_mean, 6.0, 1e-9, "summarize: ple mean");
        expect_near(r.other_mean, 10.0, 1e-9, "summarize: other mean");
        expect_near(r.gap_p90, 30.0, 1e-9, "summarize: gap p90 (k = 2 of 3)");
        expect_near(r.row_p90, 6.0, 1e-9, "summarize: row p90");
        expect_near(r.ple_p90, 9.0, 1e-9, "summarize: ple p90");
        expect_near(r.other_p90, 15.0, 1e-9, "summarize: other p90");
        expect_near(r.gather, 220.0, 1e-9, "summarize: gather total");
        expect_near(r.gather_mean, 55.0, 1e-9, "summarize: gather mean");
        expect_near(r.gather_p90, 70.0, 1e-9, "summarize: gather p90 (k = 3 of 4)");
        expect_near(r.ple_l1, 10.0, 1e-9, "summarize: ple@L1 total");
        expect_near(r.ple_l1_mean, 2.5, 1e-9, "summarize: ple@L1 mean");
        expect_near(r.ple_l1_p90, 4.0, 1e-9, "summarize: ple@L1 p90");
        expect_near(r.gap_pct, 6.0, 1e-9, "summarize: the gap's share of the wall");
        expect_near(r.read_ms, 1000.0, 1e-12, "summarize: the wall");
    }

    // the edges: no boundaries (a single-chunk read), and a zero wall (no division by it)
    {
        const rg::Summary r = rg::summarize({}, {}, {}, 0.0);
        expect(r.boundaries == 0, "empty: boundaries");
        expect_near(r.gap, 0.0, 1e-12, "empty: gap");
        expect_near(r.gap_mean, 0.0, 1e-12, "empty: mean");
        expect_near(r.gap_p90, 0.0, 1e-12, "empty: p90");
        expect_near(r.gap_pct, 0.0, 1e-12, "empty: no division by a zero wall");
        const rg::Summary r2 = rg::summarize({{5.0, 1.0, 2.0, 2.0}}, {}, {}, 0.0);
        expect(r2.boundaries == 1, "one boundary");
        expect_near(r2.gap_pct, 0.0, 1e-12, "a zero wall leaves the share at 0");
        expect_near(r2.gap_mean, 5.0, 1e-9, "a zero wall still means");
        expect_near(r2.gap_p90, 5.0, 1e-9, "a zero wall still p90s");
    }

    // the accounting over 97 synthetic boundaries: the parts always sum to the gap, the totals and the mean
    // follow, and no re-split happens in the summary
    {
        std::mt19937 rng(7);
        std::uniform_real_distribution<double> u(0, 50);
        std::vector<rg::Sample> s;
        double sg = 0, sr = 0, sp = 0, so = 0;
        for (int i = 0; i < 97; ++i) {
            const double row = u(rng), ple = u(rng), gap = row + ple + u(rng);
            s.push_back(rg::Sample{gap, row, ple, gap - row - ple});
            sg += gap;
            sr += row;
            sp += ple;
            so += gap - row - ple;
            expect(std::fabs(s.back().row_build + s.back().ple_wait + s.back().other - s.back().gap) < 1e-12,
                   "random: the parts sum to the gap");
        }
        const rg::Summary r = rg::summarize(s, {}, {}, 1.0);
        expect(r.boundaries == 97, "random: boundaries");
        expect_near(r.gap, sg, 1e-6, "random: gap total");
        expect_near(r.row_build, sr, 1e-6, "random: row total");
        expect_near(r.ple_wait, sp, 1e-6, "random: ple total");
        expect_near(r.other, so, 1e-6, "random: other total");
        expect_near(r.gap_mean, sg / 97.0, 1e-9, "random: gap mean");
        expect(r.gap_p90 >= r.gap_mean, "random: p90 at or above the mean");
    }

    // the collector: the locked accumulator run_impl fills (the gather thread pushes through its shared_ptr)
    {
        rg::Collect c;
        c.add_sample({10.0, 2.0, 3.0, 5.0});
        c.add_sample({20.0, 4.0, 6.0, 10.0});
        c.add_gather(40.0);
        c.add_gather(60.0);
        c.add_ple_l1(1.0);
        c.add_ple_l1(3.0);
        const rg::Summary r = c.summary(500.0);
        expect(r.boundaries == 2, "collect: boundaries");
        expect_near(r.gap, 30.0, 1e-9, "collect: gap");
        expect_near(r.gap_pct, 6.0, 1e-9, "collect: the share");
        expect_near(r.gather_mean, 50.0, 1e-9, "collect: gather mean");
        expect_near(r.gather_p90, 60.0, 1e-9, "collect: gather p90");
        expect_near(r.ple_l1_mean, 2.0, 1e-9, "collect: ple@L1 mean");
        expect_near(r.ple_l1_p90, 3.0, 1e-9, "collect: ple@L1 p90");
    }

    // the one line per read: the stage's range, the read's shape, the split, the two context columns
    {
        std::vector<rg::Sample> s = {{10.0, 2.0, 3.0, 5.0}, {20.0, 4.0, 6.0, 10.0}};
        const rg::Summary r = rg::summarize(s, {40.0, 50.0, 60.0}, {1.0, 2.0, 3.0}, 1000.0);
        const std::string line = rg::format(r, 16384, 2, 0, 48);
        expect(line.rfind("saguaro read-gap:", 0) == 0, "format: the prefix");
        expect(line.find("stage [0,48)") != std::string::npos, "format: the stage's range");
        expect(line.find("16384 tokens") != std::string::npos, "format: the tokens");
        expect(line.find("2 chunks") != std::string::npos, "format: the chunks");
        expect(line.find("2 gaps") != std::string::npos, "format: the gaps");
        expect(line.find("gap mean 15.0 p90 20.0 ms") != std::string::npos, "format: the gap's mean / p90");
        expect(line.find("3.00% of the 1000 ms read") != std::string::npos, "format: the gap's share");
        expect(line.find("row mean 3.0 p90 4.0 ms") != std::string::npos, "format: the row part");
        expect(line.find("ple mean 4.5 p90 6.0 ms") != std::string::npos, "format: the ple part");
        expect(line.find("other mean 7.5 p90 10.0 ms") != std::string::npos, "format: the other part");
        expect(line.find("gather (thread) mean 50.0 p90 60.0 ms") != std::string::npos, "format: gather");
        expect(line.find("ple@L1 mean 2.0 p90 3.0 ms") != std::string::npos, "format: ple@L1");
        // the singular shapes (a one-boundary read)
        const rg::Summary r1 = rg::summarize({{7.0, 1.0, 2.0, 4.0}}, {9.0}, {1.0}, 100.0);
        const std::string l1 = rg::format(r1, 8192, 1, 8, 48);
        expect(l1.find("8192 tokens, 1 chunk, 1 gap") != std::string::npos, "format: the singular shapes");
        expect(l1.find("stage [8,48)") != std::string::npos, "format: a later stage's range");
        std::printf("read_gap_test: %s\n", line.c_str());
    }

    if (g_fail == 0) {
        std::printf("read_gap_test: all checks passed\n");
        return 0;
    }
    std::printf("read_gap_test: %d check%s failed\n", g_fail, g_fail == 1 ? "" : "s");
    return 1;
}