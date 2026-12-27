// runtime/sample/tests/sample_chain_test.cpp - the P8 CPU test for the one sampler's chain
// (PLAN-migration P8 item 1, A9 2.6; ref/ARCH-saguaro.md 8's "host reference for tests").
//
// The heart of it is recorded_logits.inc: 205 entries x 3 rows of picks the REFERENCE ENGINE'S MATH answered
// before runtime/sample existed (record_logits_gen.cpp recorded them from the mirrors of
// engines/qfn/src/kernels/sampler_parity.cpp and a transcription of sampler_greedy_kernel, requiring the
// library to agree bit for bit first).  Every recorded pick is replayed here against saguaro::sample:
// greedy, seeded Philox, Gumbel, the penalties' multiply/divide branches, top_k's 64-wide contract, top_p's
// cut, min_p's prefix, min_keep, the bias ban, the -inf / NaN / +inf / +-0 / subnormal / tie edges, the
// out-of-vocabulary history ids and the counter's high spaces.  QFN's greedy and seeded output staying
// bit-identical is this file passing.
//
// Around the recording: the checks a recording cannot make - the chain ORDER is observable and the library
// runs the specified one (a temperature-first chain is built here and REQUIRED to differ), the mask hook
// (grammar / JSON-schema) cuts candidates in both paths and an all-masked row answers 0 as the kernel's
// sentinel does, the penalty arithmetic's shape, penalty_rows' verify-window histories, row_probs' agreement
// with cut_keep, the greedy floor's edges, and the Sampler class's host dispatch.
//
// No GPU, no CUDA, no engine: the host reference against recorded logits, as the plan asks.
#include "recorded_logits.inc"
#include "saguaro/sample/chain.hpp"
#include "saguaro/sample/mask.hpp"
#include "saguaro/sample/rng.hpp"
#include "saguaro/sample/sampler.hpp"
#include "saguaro/sample/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace saguaro::sample;

namespace {

int checks = 0;
void check(bool ok, const std::string& label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label.c_str());
        std::exit(1);
    }
}

Params from_rec(const recorded::RecParams& r, const float* bias) {
    Params p;
    p.top_k = r.top_k;
    p.top_p = r.top_p;
    p.min_p = r.min_p;
    p.temperature = r.temperature;
    p.min_keep = r.min_keep;
    p.penalty_last_n = r.penalty_last_n;
    p.penalty_repeat = r.penalty_repeat;
    p.penalty_freq = r.penalty_freq;
    p.penalty_present = r.penalty_present;
    p.seed = r.seed;
    p.counter = r.counter;
    p.greedy = r.greedy != 0;
    p.gumbel = r.gumbel != 0;
    p.logit_bias = bias;
    return p;
}

// ---- the recorded battery ----

void replay_recorded() {
    for (int i = 0; i < recorded::n_entries(); ++i) {
        const recorded::RecEntry* e = recorded::entry(i);
        std::vector<float> bias;
        const float* bias_ptr = nullptr;
        if (e->has_bias) {
            bias.assign((size_t) e->nv, 0.0f);
            for (int b = 0; b < recorded::n_bias(); ++b)
                bias[(size_t) recorded::bias_pos()[b]] = recorded::bias_value(recorded::bias_kind()[b]);
            bias_ptr = bias.data();
        }
        const Params p = from_rec(e->p, bias_ptr);
        for (int t = 0; t < e->rows; ++t) {
            const std::vector<float> l =
                fixture::logits(e->seed + (uint64_t) t * 0x9E3779B97F4A7C15ull, e->nv,
                                std::vector<fixture::Inject>(e->inj, e->inj + e->n_inj));
            const int* hist_row = e->hist_len > 0 ? e->hist + (size_t) t * (size_t) e->hist_len : nullptr;
            const int got = sample_row(l.data(), e->nv, p, hist_row, e->hist_len, (uint64_t) t);
            char label[256];
            std::snprintf(label, sizeof label, "recorded[%d] %s row %d: want %d got %d", i, e->name, t,
                          e->want[t], got);
            check(got == e->want[t], label);
        }
    }
}

void replay_rng() {
    for (int i = 0; i < recorded::n_philox(); ++i) {
        const recorded::RecPhilox* r = recorded::philox(i);
        const float u = philox_uniform(r->seed, r->counter);
        check(fixture::ub(u) == r->bits, "recorded philox_uniform");
        check(u >= 0.0f && u < 1.0f, "philox in [0,1)");
    }
    for (int i = 0; i < recorded::n_gumbel(); ++i) {
        const recorded::RecGumbel* r = recorded::gumbel(i);
        const double g = gumbel_exp(r->seed, r->counter, r->token);
        uint64_t bits;
        std::memcpy(&bits, &g, 8);
#if defined(__APPLE__)   // (its log's last digit is not glibc's)
        double rec;
        std::memcpy(&rec, &r->bits, 8);
        check(std::fabs(g - rec) <= 4e-16 * std::fabs(rec), "recorded gumbel_exp");
#else
        check(bits == r->bits, "recorded gumbel_exp");
#endif
        check(g > 0.0, "gumbel noise positive");
    }
}

// ---- the order is observable, and the library runs the specified one ----
//
// The parity test's own argument: temperature is monotonic so it cannot change which tokens top_k keeps, but
// at T < 1 the distribution sharpens and top_p's cut comes sooner.  A temperature-FIRST chain (the
// intuitive-but-wrong order, `reference_pick`'s temp_first in sampler_parity.cpp) must DIFFER from the
// library on a fixture built to show it, and the library must equal the specified-order cut.
int temp_first_cut(const std::vector<float>& l, const Params& p) {
    const int nv = (int) l.size();
    const float inv_t = p.temperature > kSampleTempFloor ? 1.0f / p.temperature : 0.0f;
    auto val = [&](int v) { return l[(size_t) v] * inv_t; };
    std::vector<int> ids;
    const int k = p.top_k > 0 ? p.top_k : nv;
    std::vector<char> taken((size_t) nv, 0);
    for (int i = 0; i < k && (int) ids.size() < k; ++i) {
        int best = -1;
        float bv = 0;
        for (int v = 0; v < nv; ++v) {
            if (taken[(size_t) v]) continue;
            if (best < 0 || val(v) > bv) { best = v; bv = val(v); }
        }
        taken[(size_t) best] = 1;
        ids.push_back(best);
    }
    if (p.top_p < 1.0f) {
        float mx = val(ids[0]);
        for (int v : ids) mx = std::fmax(mx, val(v));
        double sum = 0;
        for (int v : ids) sum += std::exp((double) val(v) - (double) mx);
        double cum = 0;
        int cut = (int) ids.size();
        for (size_t i = 0; i < ids.size(); ++i) {
            cum += std::exp((double) val(ids[i]) - (double) mx) / sum;
            if (cum >= (double) p.top_p) { cut = (int) i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < (int) ids.size() ? p.min_keep : (int) ids.size();
        return cut;
    }
    return (int) ids.size();
}

void order_observable() {
    // A flat-ish row: at T = 0.6 the sharpening moves top_p's cut, and the two orders disagree.
    uint64_t s = 0x5EED12345ull;
    std::vector<float> l(64);
    for (auto& v : l) v = fixture::plain(s) * 0.35f;
    Params p;
    p.top_k = 20;
    p.top_p = 0.95f;
    p.temperature = 0.6f;
    p.seed = 5;
    SelList sel;
    select_row(l.data(), 64, p, nullptr, 0, nullptr, sel);
    const int specified = cut_keep(sel, p);
    const int wrong = temp_first_cut(l, p);
    check(specified != wrong, "the chain order is observable on this fixture");
    // the library's pick is a real id, and the greedy pick of the same row is a real id too
    const int lib = sample_row(l.data(), 64, p, nullptr, 0, 0);
    check(lib >= 0 && lib < 64, "the sampled pick is in range");
    Params pg = p;
    pg.greedy = true;
    const int gre = sample_row(l.data(), 64, pg, nullptr, 0, 0);
    check(gre >= 0 && gre < 64, "the greedy pick is in range");
    // and a seeded sampled pick at T=1.0 differs from the same row at T=0.6 only through the cut+draw, not
    // through the selection: the top of the list is temperature-independent (monotonicity).
    Params p1 = p;
    p1.temperature = 1.0f;
    SelList sel1;
    select_row(l.data(), 64, p1, nullptr, 0, nullptr, sel1);
    check(sel.n == sel1.n, "selection length is temperature-independent");
    bool same_prefix = true;
    for (int i = 0; i < std::min(sel.n, sel1.n); ++i)
        if (sel.ids[i] != sel1.ids[i]) same_prefix = false;
    check(same_prefix, "monotonicity: the same temperature keeps the same top_k list");
}

// ---- the mask hook (grammar / JSON-schema) ----

struct ForbidHook : MaskHook {
    explicit ForbidHook(std::vector<int> ids) : ids_(std::move(ids)) {}
    bool allowed(int token_id) const override {
        for (int x : ids_)
            if (x == token_id) return false;
        return true;
    }
    std::vector<int> ids_;
};

struct AllHook : MaskHook {
    bool allowed(int) const override { return false; }
};

void mask_hook() {
    uint64_t s = 0xBEEF;
    std::vector<float> l(64);
    for (auto& v : l) v = fixture::plain(s);
    // the greedy argmax, then the same with the argmax banned: the pick must move to the next-best allowed
    Params pg;
    pg.greedy = true;
    pg.temperature = 0.0f;
    const int free_pick = greedy_row(l.data(), 64, pg, nullptr, 0, nullptr);
    ForbidHook forbid(std::vector<int>{free_pick});
    const int masked_pick = greedy_row(l.data(), 64, pg, nullptr, 0, &forbid);
    check(masked_pick != free_pick, "the mask moves the greedy pick off a banned argmax");
    check(masked_pick >= 0 && masked_pick < 64 && masked_pick != free_pick, "the masked pick is in range");
    // a banned id is never picked on the sampled path either, over many draws
    Params ps;
    ps.temperature = 1.0f;
    ps.top_k = 20;
    ps.top_p = 1.0f;
    ps.seed = 11;
    int banned_picks = 0;
    for (uint64_t c = 0; c < 500; ++c) {
        ps.counter = c;
        const int id = sample_row(l.data(), 64, ps, nullptr, 0, c, &forbid);
        if (id == free_pick) ++banned_picks;
    }
    check(banned_picks == 0, "the mask keeps a banned token out of 500 seeded draws");
    // an all-masked row answers the kernel's sentinel: id 0, deterministically, on both paths
    AllHook all;
    check(greedy_row(l.data(), 64, pg, nullptr, 0, &all) == 0, "an all-masked greedy row answers 0");
    check(sample_row(l.data(), 64, ps, nullptr, 0, 0, &all) == 0, "an all-masked sampled row answers 0");
    // no mask: every id allowed (the hook pointer's null is the engine's today)
    check(mask_allows(nullptr, 12345), "a null mask allows everything");
}

// ---- the penalty arithmetic's shape ----

void penalty_shape() {
    Params p;
    p.penalty_repeat = 2.0f;
    p.penalty_freq = 0.5f;
    p.penalty_present = 0.25f;
    // a positive logit is DIVIDED by repeat (the paper's natural reading would multiply - and invert on half
    // the vocabulary); a non-positive one is MULTIPLIED; presence is the boolean, freq scales with the count.
    check(apply_penalties(4.0f, 2, p) == 4.0f / 2.0f - 2 * 0.5f - 0.25f, "positive: divide, then subtract");
    check(apply_penalties(-4.0f, 2, p) == -4.0f * 2.0f - 2 * 0.5f - 0.25f, "non-positive: multiply");
    check(apply_penalties(4.0f, 0, p) == 4.0f, "zero count: unchanged");
    // the presence penalty is `float(count > 0)`, a boolean, not the count
    Params pres;
    pres.penalty_repeat = 1.0f;
    pres.penalty_freq = 0.0f;
    pres.penalty_present = 0.25f;
    check(apply_penalties(4.0f, 1, pres) == 4.0f - 0.25f, "count 1: presence subtracts once");
    check(apply_penalties(4.0f, 5, pres) == 4.0f - 0.25f, "count 5: presence still subtracts once");
    check(apply_penalties(4.0f, 0, pres) == 4.0f, "count 0: presence does not subtract");
    // the window is the TAIL: penalty_last_n counts only the last entries
    const int hist[] = {7, 7, 7, 9, 7, 7};
    int hlen = 0;
    const int* w = penalty_window(hist, 6, 2, &hlen);
    check(hlen == 2 && w == hist + 4, "the window is the tail, clamped");
    check(history_count(w, hlen, 7) == 2, "the count is over the window only");
    hlen = 0;
    penalty_window(hist, 6, 0, &hlen);
    check(hlen == 0, "penalty_last_n 0 sees no window (the launch refuses it without a history)");
    hlen = 0;
    penalty_window(nullptr, 0, 12, &hlen);
    check(hlen == 0, "a null history never fires");
    hlen = 0;
    penalty_window(hist, 6, -3, &hlen);
    check(hlen == 0, "a negative penalty_last_n clamps to 0");
}

// ---- penalty_rows: the verify window's per-row histories ----

void penalty_rows_check() {
    const int32_t tail[] = {10, 11, 12};
    const int32_t window[] = {20, 21, 22, 23};
    int32_t out[4 * 3];
    penalty_rows(tail, 3, window, 4, 3, out);
    // row 0: the last 3 of (tail, window[0]) = 10, 11, 20 ... most recent LAST: tail[0..2] + window[0] is
    // 10,11,12,20 -> last 3 = 11, 12, 20
    check(out[0] == 11 && out[1] == 12 && out[2] == 20, "row 0 = the tail plus the fed-back token");
    // row 3: 11, 12, 20, 21, 22, 23 -> last 3 = 21, 22, 23
    check(out[9] == 21 && out[10] == 22 && out[11] == 23, "row 3 = the window's own drafts");
    int32_t out2[2 * 5];
    std::fill(out2, out2 + 10, 42);
    penalty_rows(tail, 1, window, 2, 5, out2);
    // row 0: avail = 2, take 2 -> front -1, then 11? no: tail[0]=10, window[0]=20 -> -1, -1, -1, 10, 20
    check(out2[0] == -1 && out2[1] == -1 && out2[2] == -1 && out2[3] == 10 && out2[4] == 20,
          "unused front slots are -1");
    check(out2[5] == -1 && out2[6] == -1 && out2[7] == 10 && out2[8] == 20 && out2[9] == 21,
          "row 1 grows by one token");
}

// ---- row_probs agrees with cut_keep, and sums to 1 ----

void probs_agree() {
    uint64_t s = 0xDA7ABA5ull;
    std::vector<float> l(128);
    for (auto& v : l) v = fixture::plain(s);
    for (float temp : {0.6f, 1.0f, 1.5f}) {
        for (float top_p : {0.5f, 0.9f, 1.0f}) {
            for (float min_p : {0.0f, 0.05f}) {
                Params p;
                p.temperature = temp;
                p.top_p = top_p;
                p.min_p = min_p;
                SelList sel;
                select_row(l.data(), 128, p, nullptr, 0, nullptr, sel);
                const int n_keep = cut_keep(sel, p);
                double ex[kSelMax];
                const int n2 = row_probs(sel, p, ex);
                check(n_keep == n2, "row_probs and cut_keep cut the same list");
                double sum = 0;
                for (int i = 0; i < n_keep; ++i) sum += ex[i];
                check(std::fabs(sum - 1.0) < 1e-12, "row_probs sums to 1");
                bool positive = true;
                for (int i = 0; i < n_keep; ++i)
                    if (!(ex[i] >= 0.0)) positive = false;
                check(positive, "row_probs is non-negative");
            }
        }
    }
}

// ---- the greedy floor's edges (#9485) ----

void floor_edges() {
    Params p;
    check(greedy_request(p) == false || p.temperature <= kSampleTempFloor, "defaults are not greedy by floor");
    p.temperature = 0.0f;
    check(greedy_request(p), "temperature 0 is greedy");
    p.temperature = -1.0f;
    check(greedy_request(p), "negative temperature is greedy");
    p.temperature = fixture::fb(0x7FC00000u);
    check(greedy_request(p), "NaN temperature is greedy (it fails every comparison)");
    p.temperature = 1e-40f;
    check(greedy_request(p), "a subnormal temperature is greedy (1/t overflows float)");
    p.temperature = kSampleTempFloor;
    check(greedy_request(p), "the floor itself is greedy");
    p.temperature = fixture::fb(fixture::ub(kSampleTempFloor) + 1);
    check(!greedy_request(p), "one ulp above the floor samples");
    p.temperature = 1.0f;
    p.greedy = true;
    check(greedy_request(p), "the greedy flag is greedy at any temperature");
}

// ---- the Sampler class's host dispatch ----

void sampler_host() {
    uint64_t s = 0xC0DEFACE;
    const int nv = 97, rows = 3;
    std::vector<float> logits((size_t) rows * nv);
    for (auto& v : logits) v = fixture::plain(s);
    std::vector<int> hist((size_t) rows * 4);
    for (int t = 0; t < rows; ++t)
        for (int j = 0; j < 4; ++j) hist[(size_t) t * 4 + j] = (int) ((s >> (7 * t + j)) % (uint64_t) nv);
    Params p;
    p.temperature = 0.9f;
    p.top_p = 0.9f;
    p.penalty_last_n = 4;
    p.seed = 77;
    p.counter = 100;

    LogitsWindow w;
    w.rows = logits.data();
    w.n_rows = rows;
    w.width = 1;
    w.vocab = nv;
    w.where = Where::kHost;

    Sampler sampler;
    std::vector<int32_t> out((size_t) rows, -1);
    sampler.sample(w, std::span<const Params>(&p, 1), hist.data(), 4, out);
    // the same rows one at a time through the chain: the dispatch must not shift a counter or a stride
    std::vector<int> want((size_t) rows);
    for (int t = 0; t < rows; ++t)
        want[t] = sample_row(logits.data() + (size_t) t * nv, nv, p, hist.data() + (size_t) t * 4, 4,
                             (uint64_t) t);
    for (int t = 0; t < rows; ++t) check(out[t] == want[t], "Sampler::sample matches the chain per row");

    // the window's cell_at: cell 0 of each row is what sample() reads
    check(w.cell_at(2, 0) == logits.data() + 2 * nv, "cell_at strides by width x vocab");
    LogitsWindow w2;
    w2.rows = logits.data();
    w2.n_rows = rows;
    w2.width = 3;   // a verify window's shape: cell 0 rows are NOT contiguous when width > 1
    w2.vocab = nv;
    w2.where = Where::kHost;
    check(w2.cell_at(1, 0) == logits.data() + 3 * nv, "a wide window's cell 0 strides by the full width");

    // sample_rows over the same buffer agrees with the dispatch
    std::vector<int> via_rows((size_t) rows);
    sample_rows(logits.data(), rows, nv, hist.data(), 4, p, via_rows.data());
    for (int t = 0; t < rows; ++t) check(out[t] == via_rows[t], "sample() and sample_rows() agree");

    // a per-row params span: row 2 under a different seed picks what that row's own chain picks
    std::vector<Params> per_row(3, p);
    per_row[2].seed = p.seed + 1;
    std::vector<int32_t> out2((size_t) rows, -1);
    sampler.sample(w, std::span<const Params>(per_row.data(), per_row.size()), hist.data(), 4, out2);
    for (int t = 0; t < 2; ++t) check(out2[t] == out[t], "a per-row span keeps the other rows' picks");
    check(out2[2] == sample_row(logits.data() + 2 * nv, nv, per_row[2], hist.data() + 2 * 4, 4, 2),
          "the resampled row follows its own params");

    // (p8-one-sampler O4: caller misuse throws instead of ending the process, so a serving caller can answer
    //  a bad request; the message is the die() line it replaces)
    {
        bool threw = false;
        try {
            std::vector<int32_t> outx((size_t) rows, -1);
            sampler.sample(w, std::span<const Params>(), hist.data(), 4, outx);
        } catch (const std::invalid_argument& e) {
            threw = std::string(e.what()) == "saguaro::sample::Sampler: sample: no params";
        }
        check(threw, "sample with no params throws instead of exiting the process");
        const std::vector<int32_t> d2{3, 7};
        threw = false;
        try {
            sampler.verify(w, nullptr, 0, std::span<const int32_t>(d2.data(), d2.size()), p, nullptr, 0, nullptr);
        } catch (const std::invalid_argument& e) {
            threw = std::string(e.what()) ==
                    "saguaro::sample::Sampler: verify: out_tokens is required (the device path writes it)";
        }
        check(threw, "verify with no out_tokens throws instead of exiting the process");
    }
}

}  // namespace

int main() {
    replay_recorded();
    replay_rng();
    order_observable();
    mask_hook();
    penalty_shape();
    penalty_rows_check();
    probs_agree();
    floor_edges();
    sampler_host();
    std::printf("sample_chain_test: %d checks OK\n", checks);
    return 0;
}