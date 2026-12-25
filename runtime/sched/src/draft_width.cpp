#include "saguaro/sched/draft_width.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace saguaro::sched {
namespace {

// QFN's constants (draft_policy.cpp)
constexpr double kPriorN = 4.0;          // a prior weighs this many observations
constexpr double kCostAlpha = 0.1;       // EMA weight of a new step time
constexpr double kOwnKeep = 0.97;        // a chat's own table: about its last 30 tested drafts a bucket
constexpr double kAllKeep = 0.995;
constexpr double kProbes = 3;            // a width is measured this often before its cost can veto it
constexpr double kStaleRounds = 300;     // and once more after this many steps
constexpr double kProbeChance = 0.15;    // ... when the last draft holds at least this often
constexpr double kProbeNear = 0.85;      // ... and its guessed rate comes this near the best
constexpr int kFullStreak = 4;           // this many steps with every draft held try the next width once
constexpr int kTrial = 4;                // a new chat's proposals before the drafter may rest
constexpr int kMemory = 24;              // the proposals a chat's gain is averaged over
constexpr int kRestMemory = 6;           // ... and while the drafter rests: one ask that wins much brings it back
constexpr double kAskCost = 0.05;        // a resting drafter is asked as often as this share of the steps' time allows
constexpr int kAskLeast = 4, kAskMost = 16;   // ... in steps
constexpr int kShortWidth = 8;           // a short proposal fills this width (one of kWidths): the drafter's last layer and head run its rows only
constexpr double kLongAlpha = 0.125;     // EMA weight of a proposal in the share that held all of a short one
constexpr double kLongLeast = 0.05;      // ... and the share from which the proposals are full: each one cut costs a step
constexpr double kGain = 1.01;           // a wider window must win by this much

// The widths a step runs at, and the widest: each (rows x width) shape costs the model a graph, so not every width is one.
constexpr int kWidths[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32};

int p_bucket(double p) { return std::clamp((int) (p * 8.0), 0, 7); }
int depth_bucket(long long pos) { return pos < 6000 ? 0 : pos < 24000 ? 1 : 2; }
// a step's time against its cells, before that shape has been measured
double shape(int cells) { return 1.0 + 0.08 * (cells - 1); }

}  // namespace

void DraftRates::observe(std::span<const float> p, int accepted, double keep) {
    // draft j was tested when the drafts before it held
    for (int j = 0; j < (int) p.size() && j <= accepted; ++j) {
        const size_t b = (size_t) p_bucket(p[(size_t) j]);
        ok[b] = keep * ok[b] + (j < accepted ? 1.0 : 0.0);
        n[b] = keep * n[b] + 1.0;
    }
    full = !p.empty() && accepted >= (int) p.size() ? full + 1 : 0;
}

DraftWidth::DraftWidth(int max_rows, int max_width)
    : max_rows_(std::max(1, max_rows)), max_width_(std::max(1, max_width)),
      cost_((size_t) (kDepths * max_rows_ * max_width_)), bare_((size_t) (kDepths * max_rows_)) {}

bool DraftWidth::propose(std::span<DraftRates* const> chats, int step_rows, long long depth) const {
    if (chats.empty()) return false;
    const int every = (int) std::clamp(std::ceil(draft_ms_ / (kAskCost * bare_ms(step_rows, depth))), (double) kAskLeast, (double) kAskMost);
    double won = 0;
    bool trial = false;
    int skipped = 0;
    for (const DraftRates* r : chats) {
        won += r->won;
        trial |= r->asked < kTrial;
        skipped = std::max(skipped, r->skipped + 1);
    }
    const bool rest = !trial && won <= 0, ask = !rest || skipped >= every;
    for (DraftRates* r : chats) {
        r->resting = rest;
        r->skipped = ask ? 0 : r->skipped + 1;
    }
    return ask;
}

int DraftWidth::ask(std::span<DraftRates* const> chats) const {
    const bool all = std::any_of(chats.begin(), chats.end(), [](const DraftRates* r) { return r->resting || r->longer >= kLongLeast; });
    return (all ? max_width_ : std::min(kShortWidth, max_width_)) - 1;
}

void DraftWidth::observe_proposal(DraftRates& own, int extra, int asked, int step_rows, int width, long long depth) const {
    const double bare = bare_ms(step_rows, depth);
    const double won = extra * bare / std::max(1, step_rows) - (cost_ms(step_rows, width, depth) - bare) / std::max(1, asked);
    own.asked += 1;
    own.longer += kLongAlpha * ((extra >= kShortWidth - 1 ? 1.0 : 0.0) - own.longer);
    own.won += (won - own.won) / std::min(own.asked, own.resting ? kRestMemory : kMemory);
}

double DraftWidth::rate(const DraftRates& own, double p) const {
    const size_t b = (size_t) p_bucket(p);
    const double all = (all_.ok[b] + kPriorN * std::clamp(p, 0.0, 1.0)) / (all_.n[b] + kPriorN);
    return (own.ok[b] + kPriorN * all) / (own.n[b] + kPriorN);
}

double DraftWidth::cost_ms(int step_rows, int width, long long depth) const {
    const int r = std::clamp(step_rows, 1, max_rows_), w = std::clamp(width, 1, max_width_), d0 = depth_bucket(depth);
    if (at(d0, r, w).n > 1) return at(d0, r, w).ms;
    // scaled from the measured shapes, the same row count's first; the nearest depth that has any
    for (int off = 0; off < kDepths; ++off)
        for (const int d : {d0 - off, d0 + off}) {
            if (d < 0 || d >= kDepths) continue;
            if (at(d, r, w).n > 1) return at(d, r, w).ms;
            for (const bool same : {true, false}) {
                double num = 0, den = 0;
                for (int u = same ? r : 1; u <= (same ? r : max_rows_); ++u)
                    for (int v = 1; v <= max_width_; ++v) {
                        const Cost& c = at(d, u, v);
                        if (c.n <= 1) continue;
                        const double weight = std::min(c.n, 20.0);
                        num += weight * c.ms * shape(r * w) / shape(u * v);
                        den += weight;
                    }
                if (den > 0) return num / den;
            }
        }
    return shape(r * w);
}

double DraftWidth::bare_ms(int step_rows, long long depth) const {
    const int r = std::clamp(step_rows, 1, max_rows_), d0 = depth_bucket(depth);
    for (int off = 0; off < kDepths; ++off)
        for (const int d : {d0 - off, d0 + off})
            if (d >= 0 && d < kDepths && bare_[(size_t) (d * max_rows_ + r - 1)].n > 1) return bare_[(size_t) (d * max_rows_ + r - 1)].ms;
    return cost_ms(step_rows, 1, depth);
}

int DraftWidth::next_width(int w) const {
    for (const int k : kWidths)
        if (k > w && k < max_width_) return k;
    return std::max(w, max_width_);
}

int DraftWidth::choose(std::span<const RowDrafts> drafts, int step_rows, long long depth) const {
    int most = 0;
    for (const RowDrafts& x : drafts) most = std::max(most, (int) x.p.size());
    const int cap = std::min(1 + most, max_width_), d = depth_bucket(depth), r = std::clamp(step_rows, 1, max_rows_);
    std::vector<double> chain(drafts.size(), 1.0);
    double e = step_rows;   // every row's own token
    double best = e / cost_ms(step_rows, 1, depth), probe = 0;   // the draft pass is spent either way: propose() weighs it
    int best_w = 1, probe_w = 0, at_w = 1;
    for (int w = next_width(1); w > at_w && w <= cap; w = next_width(w)) {
        double top = 0;
        for (size_t k = 0; k < drafts.size(); ++k) {
            const RowDrafts& x = drafts[k];
            for (int j = at_w - 1; j < w - 1; ++j) {
                chain[k] *= j < (int) x.p.size() ? rate(*x.rates, x.p[(size_t) j]) : 0.0;
                e += chain[k];
            }
            top = std::max(top, chain[k]);
        }
        at_w = w;
        const double v = e / cost_ms(step_rows, w, depth);
        if (v > best * kGain) {
            best = v;
            best_w = w;
        }
        const Cost& c = at(d, r, w);
        if (top >= kProbeChance && v > probe && (c.n < kProbes || rounds_ - c.last > kStaleRounds)) {
            probe = v;
            probe_w = w;
        }
    }
    if (probe_w > 0 && probe > best * kProbeNear) return probe_w;
    for (const RowDrafts& x : drafts) {
        const bool more = x.rates->full > 0 && x.rates->full % kFullStreak == 0;
        if (more && next_width(best_w) <= cap) return next_width(best_w);
    }
    return best_w;
}

void DraftWidth::observe_cost(int step_rows, int width, long long depth, double ms, double draft_ms) {
    rounds_ += 1;
    if (draft_ms > 0) draft_ms_ = draft_ms_ > 0 ? (1.0 - kCostAlpha) * draft_ms_ + kCostAlpha * std::min(draft_ms, 2.0 * draft_ms_) : draft_ms;
    if (step_rows < 1 || step_rows > max_rows_ || width < 1 || width > max_width_ || !(ms > 0)) return;
    learn(at(depth_bucket(depth), step_rows, width), ms, cost_ms(step_rows, width, depth), rounds_);
    if (width == 1 && draft_ms > 0 && draft_ms < ms) learn_bare(step_rows, depth, ms - draft_ms);
}

void DraftWidth::observe_undrafted(int step_rows, long long depth, double ms) {
    rounds_ += 1;
    if (step_rows >= 1 && step_rows <= max_rows_ && ms > 0) learn_bare(step_rows, depth, ms);
}

void DraftWidth::learn_bare(int step_rows, long long depth, double ms) {
    Cost& c = bare_[(size_t) (depth_bucket(depth) * max_rows_ + step_rows - 1)];
    learn(c, ms, c.n > 1 ? c.ms : cost_ms(step_rows, 1, depth), rounds_);
}

void DraftWidth::learn(Cost& c, double ms, double known, double round) {
    const bool stale = round - c.last > kStaleRounds;
    if (c.n == 1) c.ms = ms;
    else if (c.n > 1) {
        ms = std::min(ms, 2.0 * known);   // an outlier (a capture, a read beside the step) counts little
        c.ms = c.n < kProbes || stale ? std::min(c.ms, ms) : (1.0 - kCostAlpha) * c.ms + kCostAlpha * ms;
    }
    c.n += 1;
    c.last = round;
}

std::string DraftWidth::table(int step_rows) const {
    std::string out;
    char b[64];
    for (int d = 0; d < kDepths && step_rows <= max_rows_; ++d)
        for (int w = 1; w <= max_width_; ++w) {
            const Cost& c = at(d, step_rows, w);
            if (c.n <= 1) continue;
            std::snprintf(b, sizeof b, "%s%sw%d %.1f (n %.0f)", out.empty() ? "" : ", ", d == 0 ? "" : d == 1 ? "6K+ " : "24K+ ", w, c.ms, c.n);
            out += b;
        }
    return out;
}

std::vector<std::pair<int, int>> DraftWidth::shapes(int rows, int width) {
    std::vector<std::pair<int, int>> out;
    for (int r = 1; r <= rows; ++r) {
        for (const int w : kWidths)
            if (w < width) out.push_back({r, w});
        out.push_back({r, width});
    }
    return out;
}

void DraftWidth::observe_row(DraftRates& own, std::span<const float> p, int accepted) {
    own.observe(p, accepted, kOwnKeep);
    all_.observe(p, accepted, kAllKeep);
}

}  // namespace saguaro::sched
