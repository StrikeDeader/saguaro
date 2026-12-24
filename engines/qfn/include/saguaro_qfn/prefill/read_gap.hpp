// include/saguaro_qfn/prefill/read_gap.hpp - SAGUARO_READ_GAP_LOG: the host gap between prefill chunks, measured
// (bl32, the k5 survey's idea 11: QEngine builds the next batch's n-gram/PLE rows on a helper thread while the
// current batch runs - ngram_ahead.h:11,138, flash_main.cpp:1187 - and QFN's PLE file reads are already async,
// ple_reader.cpp:95-98, but the row BUILD between chunks was unmeasured).
//
// Per chunk boundary of a prompt read, Prefill::run_impl times the host wall from chunk k's last kernel enqueue
// (the layer loop's end - every compute kernel of the chunk is on a stream by then) to chunk k+1's first enqueue
// (its hand-off upload or its embedding block, a few lines past the chunk's `tsetup` mark), and splits the window
// the way the host thread spends it:
//   row_build - the PLE row handling inside the window (the chunk tail's ple_land: the rows' upload, the previous
//               upload's event wait, the next chunk's gather launch),
//   ple_wait  - the host blocked on the PLE gather's future inside the window (the chunk tail's ple_land, and the
//               wait-out of a chunk before a resumed one's ahead-read rows),
//   other     - everything else (the chunk's finish / hand-off sync - a GPU wait - the callbacks, the issuer's
//               join, the chunk top's bookkeeping).
// Two context columns travel beside the split, both off the host thread's window: `gather` - the gather thread's
// own wall per chunk (the n-gram row build + the SSD read, ple_gather on its std::async thread), and `ple@L1` -
// the layer 1 PLE wait per chunk (the stage that runs layer 1 waits for its rows mid-chunk, not between chunks:
// only a stage whose first layer is 0 or 1 reads PLE at all - prefill.cpp's ple_on).
// The math below is pure (no GPU, no clock), so it is unit tested on synthetic timings (read_gap_test).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

namespace strata::prefill::read_gap {

/// One chunk boundary's host gap, in ms.  row_build + ple_wait + other = gap: the probe measures the two parts
/// inside the window and derives `other`; the summary never re-splits.
struct Sample {
    double gap = 0;
    double row_build = 0;
    double ple_wait = 0;
    double other = 0;
};

/// One read's summary: the split's totals and per-column mean / p90 (p90 = the reader's own nearest-rank rule,
/// ple_reader.cpp's ReaderStats::percentile at 0.9), and the total gap as a % of the read's wall time.
struct Summary {
    int boundaries = 0;
    double read_ms = 0;
    double gap = 0, row_build = 0, ple_wait = 0, other = 0;   ///< totals, ms
    double gather = 0, ple_l1 = 0;                            ///< the two context columns' totals, ms
    double gap_mean = 0, gap_p90 = 0;
    double row_mean = 0, row_p90 = 0;
    double ple_mean = 0, ple_p90 = 0;
    double other_mean = 0, other_p90 = 0;
    double gather_mean = 0, gather_p90 = 0;
    double ple_l1_mean = 0, ple_l1_p90 = 0;
    double gap_pct = 0;   ///< the total gap as a % of the read's wall time (0 when the wall is unknown)
};

/// The 90th percentile, nearest-rank with the reader's rounding: k = min(n-1, (size_t)(0.9 * (n - 1) + 0.5)).
inline double p90(std::vector<double> v) {
    if (v.empty()) return 0.0;
    const size_t k = std::min(v.size() - 1, (size_t) (0.9 * (double) (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t) k, v.end());
    return v[k];
}

inline double mean(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    double s = 0;
    for (double x : v) s += x;
    return s / (double) v.size();
}

/// The summary of one read: the boundaries' split, the two context columns, and the gap's share of the wall.
inline Summary summarize(const std::vector<Sample>& samples, const std::vector<double>& gather_ms,
                         const std::vector<double>& ple_l1_ms, double read_ms) {
    Summary r;
    r.read_ms = read_ms;
    r.boundaries = (int) samples.size();
    std::vector<double> vg, vr, vp, vo;
    vg.reserve(samples.size());
    vr.reserve(samples.size());
    vp.reserve(samples.size());
    vo.reserve(samples.size());
    for (const Sample& s : samples) {
        r.gap += s.gap;
        r.row_build += s.row_build;
        r.ple_wait += s.ple_wait;
        r.other += s.other;
        vg.push_back(s.gap);
        vr.push_back(s.row_build);
        vp.push_back(s.ple_wait);
        vo.push_back(s.other);
    }
    r.gap_mean = mean(vg);
    r.gap_p90 = p90(vg);
    r.row_mean = mean(vr);
    r.row_p90 = p90(vr);
    r.ple_mean = mean(vp);
    r.ple_p90 = p90(vp);
    r.other_mean = mean(vo);
    r.other_p90 = p90(vo);
    std::vector<double> vga(gather_ms), vpl(ple_l1_ms);
    r.gather = 0;
    for (double x : gather_ms) r.gather += x;
    r.gather_mean = mean(gather_ms);
    r.gather_p90 = p90(vga);
    r.ple_l1 = 0;
    for (double x : ple_l1_ms) r.ple_l1 += x;
    r.ple_l1_mean = mean(ple_l1_ms);
    r.ple_l1_p90 = p90(vpl);
    r.gap_pct = read_ms > 0.0 ? 100.0 * r.gap / read_ms : 0.0;
    return r;
}

/// What run_impl accumulates during one read.  The gather thread pushes its own wall (the read holds this object
/// through a shared_ptr the lambda captures, so it outlives neither), so every entry point locks; the read's end
/// takes one lock for the whole snapshot.
struct Collect {
    std::mutex mu;
    std::vector<Sample> samples;     ///< one per chunk boundary
    std::vector<double> gather_ms;   ///< one per chunk: the gather thread's wall (row build + SSD read)
    std::vector<double> ple_l1_ms;   ///< one per chunk: the layer 1 PLE wait

    void add_sample(Sample s) {
        std::lock_guard<std::mutex> g(mu);
        samples.push_back(s);
    }
    void add_gather(double ms) {
        std::lock_guard<std::mutex> g(mu);
        gather_ms.push_back(ms);
    }
    void add_ple_l1(double ms) {
        std::lock_guard<std::mutex> g(mu);
        ple_l1_ms.push_back(ms);
    }

    Summary summary(double read_ms) {
        std::vector<Sample> s;
        std::vector<double> g, p;
        {
            std::lock_guard<std::mutex> lk(mu);
            s = samples;
            g = gather_ms;
            p = ple_l1_ms;
        }
        return summarize(s, g, p, read_ms);
    }
};

/// The one line per read (SAGUARO_READ_GAP_LOG): the stage's range, the read's shape, the gap's mean / p90 and
/// its share of the wall, the split's three parts, and the two context columns.
inline std::string format(const Summary& s, int64_t tokens, int64_t chunks, int64_t lb, int64_t le) {
    char b[768];
    std::snprintf(b, sizeof b,
                  "saguaro read-gap: stage [%lld,%lld), %lld token%s, %lld chunk%s, %d gap%s: gap mean %.1f p90 "
                  "%.1f ms (%.2f%% of the %.0f ms read); row mean %.1f p90 %.1f ms; ple mean %.1f p90 %.1f ms; "
                  "other mean %.1f p90 %.1f ms; gather (thread) mean %.1f p90 %.1f ms; ple@L1 mean %.1f p90 %.1f ms",
                  (long long) lb, (long long) le, (long long) tokens, tokens == 1 ? "" : "s",
                  (long long) chunks, chunks == 1 ? "" : "s", s.boundaries, s.boundaries == 1 ? "" : "s",
                  s.gap_mean, s.gap_p90, s.gap_pct, s.read_ms, s.row_mean, s.row_p90, s.ple_mean, s.ple_p90,
                  s.other_mean, s.other_p90, s.gather_mean, s.gather_p90, s.ple_l1_mean, s.ple_l1_p90);
    return std::string(b);
}

}  // namespace strata::prefill::read_gap