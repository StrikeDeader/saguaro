// tests/core/host_sampler_test.cpp - the fast host sampler (include/saguaro_qfn/kernels/host_sampler.hpp's RowSampler) against
// the kernels' mirror (mirror_select / mirror_pick, which src/kernels/sampler_parity.cpp pins to the CUDA kernels).
// CPU only.  Random rows with penalties (repeats, -1 padding, ids outside the vocabulary), logit_bias (with -inf bans),
// NaN, +-inf, exact ties, top_k 0..80, top_p, min_p, temperatures, greedy and Gumbel: the top_k list must be the
// mirror's entry for entry (bitwise), and the pick the mirror's.  Also the batch slot's penalty window
// (verify.cpp's sample_rows / metal_sample_rows): each row's window against the plain definition, the mirror and the
// solo decode at the same position.  --bench: one row at the engine's vocabulary.
#include "saguaro_qfn/kernels/host_sampler.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace hs = strata::kernels::host_sampler;
using strata::kernels::SamplerParams;

namespace {

int fails = 0;
void expect(bool ok, const std::string& what) {
    if (!ok && ++fails <= 20) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof a) == 0; }

// the mirror's pick for one row: the counted window is the history's tail, as the kernels read it
int mirror_row(const float* l, int nv, const std::vector<int32_t>& hist, const float* bias, SamplerParams p, int row) {
    p.gumbel = p.gumbel || hs::gumbel_env();
    std::vector<int> win;
    if (!hist.empty() && p.penalty_last_n > 0) {
        const int h = std::min<int>(p.penalty_last_n, (int) hist.size());
        win.assign(hist.end() - h, hist.end());
    }
    if (strata::kernels::sampler_greedy_request(p)) return hs::mirror_select(l, nv, win, p, 1, bias).ids[0];
    const int k = hs::sampled_k(p.top_k, nv);
    return hs::mirror_pick(hs::mirror_select(l, nv, win, p, k, bias), k, p, row);
}

void bench() {
    const int nv = 248320;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<float> l((size_t) nv);
    for (float& x : l) x = nd(rng);
    std::vector<int32_t> hist(256);
    for (int32_t& h : hist) h = (int32_t) (rng() % (uint32_t) nv);
    hs::RowSampler rs;
    SamplerParams p;
    p.temperature = 1.0f; p.top_p = 0.95f; p.top_k = 20; p.seed = 1;
    struct Case { const char* name; bool greedy; int pen; };
    for (const Case c : {Case{"greedy, no penalties", true, 0}, Case{"sampled k=20 p=0.95", false, 0},
                         Case{"sampled + penalty_last_n 256", false, 256}}) {
        SamplerParams q = p;
        q.greedy = c.greedy;
        q.penalty_last_n = c.pen;
        q.penalty_repeat = 1.15f;
        const int n = 200;
        volatile int sink = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) sink = sink + rs.pick(l.data(), nv, c.pen ? hist.data() : nullptr, (int) hist.size(), nullptr, q, i);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
        std::printf("host_sampler bench: nv %d, %-30s %8.1f us / row\n", nv, c.name, us);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        bench();
        return 0;
    }
    std::mt19937_64 rng(0x5a6a17u);
    auto U = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
    auto I = [&](int a, int b) { return (int) std::uniform_int_distribution<int>(a, b)(rng); };
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    hs::RowSampler rs;
    int rows = 0, picks_sampled = 0, picks_greedy = 0, lists = 0, differ_from_argmax = 0, batch_windows = 0;
    for (int it = 0; it < 3000; ++it) {
        const int nv = I(0, 9) == 0 ? I(1, 70) : I(100, 3000);   // short rows: fewer finite logits than top_k
        std::vector<float> l((size_t) nv);
        const int shape = I(0, 4);
        for (int v = 0; v < nv; ++v) {
            switch (shape) {
                case 0: l[(size_t) v] = (float) U(-8, 8); break;
                case 1: l[(size_t) v] = (float) I(-6, 6) * 0.5f; break;                 // exact ties everywhere
                case 2: l[(size_t) v] = (float) U(-1, 1) + (I(0, 50) == 0 ? 12.0f : 0.0f); break;   // a few peaks
                case 3: l[(size_t) v] = (float) U(-30, 0); break;                       // all non-positive
                default: l[(size_t) v] = (float) std::exp(U(-3, 2)); break;             // all positive
            }
            const int r = I(0, 199);
            if (r == 0) l[(size_t) v] = nan;
            else if (r == 1) l[(size_t) v] = -inf;
            else if (r == 2 && I(0, 9) == 0) l[(size_t) v] = inf;
        }
        if (I(0, 19) == 0) std::fill(l.begin(), l.end(), -inf);   // nothing to take: id 0
        if (I(0, 19) == 0) for (float& x : l) x = I(0, 3) == 0 ? (float) U(-2, 2) : nan;
        std::vector<float> bias;
        if (I(0, 2) == 0) {
            bias.assign((size_t) nv, 0.0f);
            for (int j = 0; j < 1 + nv / 20; ++j) {
                const int v = I(0, nv - 1);
                const int r = I(0, 3);
                bias[(size_t) v] = r == 0 ? -inf : (float) U(-10, 10);
            }
        }
        // the row's history: ids of the row (repeats likely), -1 padding in front, now and then an id outside nv
        std::vector<int32_t> hist;
        if (I(0, 3) != 0) {
            const int hl = I(1, 300);
            const int pad = I(0, hl / 2);
            const int pool = I(1, 40);
            std::vector<int32_t> ids;
            for (int j = 0; j < pool; ++j) ids.push_back((int32_t) I(0, nv - 1));
            for (int j = 0; j < hl; ++j) {
                if (j < pad) { hist.push_back(-1); continue; }
                hist.push_back(I(0, 29) == 0 ? (int32_t) (nv + I(0, 5)) : ids[(size_t) I(0, pool - 1)]);
            }
        }
        SamplerParams p;
        p.top_k = I(0, 9) == 0 ? I(65, 80) : I(0, 64);
        p.top_p = I(0, 3) == 0 ? 1.0f : (float) U(0.05, 0.999);
        p.min_p = I(0, 2) == 0 ? 0.0f : (float) U(0.001, 0.5);
        p.min_keep = I(0, 4) == 0 ? I(1, 5) : 1;
        const int tk = I(0, 9);
        p.temperature = tk == 0 ? 0.0f : tk == 1 ? nan : tk == 2 ? 1e-40f : (float) U(0.2, 2.0);
        p.greedy = I(0, 9) == 0;
        p.penalty_last_n = hist.empty() ? 0 : (I(0, 4) == 0 ? 0 : I(1, 400));
        p.penalty_repeat = (float) U(0.8, 1.6);
        p.penalty_freq = I(0, 1) ? 0.0f : (float) U(0, 1);
        p.penalty_present = I(0, 1) ? 0.0f : (float) U(0, 1);
        p.seed = rng();
        p.counter = (uint64_t) I(0, 1 << 20);
        p.gumbel = I(0, 4) == 0;
        const float* b = bias.empty() ? nullptr : bias.data();
        ++rows;
        // the list, bitwise, at the request's k and at 64
        std::vector<int> win;
        int wn = 0;
        const int32_t* wptr = nullptr;
        if (!hist.empty() && p.penalty_last_n > 0) {
            wn = std::min<int>(p.penalty_last_n, (int) hist.size());
            wptr = hist.data() + (hist.size() - (size_t) wn);
            win.assign(wptr, wptr + wn);
        }
        for (const int k : {hs::sampled_k(p.top_k, nv), std::min(64, nv), 1}) {
            const hs::SelList want = hs::mirror_select(l.data(), nv, win, p, k, b);
            hs::SelList got;
            rs.select(l.data(), nv, wptr, wn, b, p, k, got);
            bool ok = got.ids.size() == want.ids.size();
            for (size_t i = 0; ok && i < want.ids.size(); ++i)
                ok = got.ids[i] == want.ids[i] && same_bits(got.logit[i], want.logit[i]);
            expect(ok, "row " + std::to_string(it) + ": the top_k list (k " + std::to_string(k) + ", nv " +
                           std::to_string(nv) + ") differs from the mirror's");
            ++lists;
        }
        for (int row = 0; row < 3; ++row) {
            const int want = mirror_row(l.data(), nv, hist, b, p, row);
            const int got = rs.pick(l.data(), nv, hist.empty() ? nullptr : hist.data(), (int) hist.size(), b, p, row);
            expect(got == want, "row " + std::to_string(it) + "/" + std::to_string(row) + ": pick " + std::to_string(got) +
                                    ", the mirror's " + std::to_string(want));
            if (strata::kernels::sampler_greedy_request(p)) ++picks_greedy; else ++picks_sampled;
            // the fixture can see the sampler: a sampled pick that is not the plain argmax of the raw row
            if (!strata::kernels::sampler_greedy_request(p) && got != hs::mirror_select(l.data(), nv, {}, SamplerParams{}, 1).ids[0])
                ++differ_from_argmax;
        }
    }
    // a seed replays; two seeds differ somewhere
    {
        std::mt19937 r2(3);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const int nv = 5000;
        std::vector<float> l((size_t) nv);
        for (float& x : l) x = nd(r2);
        SamplerParams p;
        p.temperature = 1.0f; p.top_p = 0.95f; p.top_k = 20;
        std::vector<int> a, a2, c;
        for (int pos = 0; pos < 64; ++pos) {
            p.seed = 11; p.counter = (uint64_t) pos;
            a.push_back(rs.pick(l.data(), nv, nullptr, 0, nullptr, p, 0));
            a2.push_back(rs.pick(l.data(), nv, nullptr, 0, nullptr, p, 0));
            p.seed = 12;
            c.push_back(rs.pick(l.data(), nv, nullptr, 0, nullptr, p, 0));
        }
        expect(a == a2, "a seed does not replay");
        expect(a != c, "two seeds draw the same 64 tokens");
        // the counter is (counter + row): row r at counter c is row 0 at counter c + r
        p.seed = 11; p.counter = 5;
        const int r3 = rs.pick(l.data(), nv, nullptr, 0, nullptr, p, 3);
        p.counter = 8;
        expect(r3 == rs.pick(l.data(), nv, nullptr, 0, nullptr, p, 0), "row 3 at counter 5 is not row 0 at counter 8");
    }
    // the penalty takes effect: a row whose argmax is in the history loses it under a strong repeat penalty
    {
        const int nv = 1000;
        std::vector<float> l((size_t) nv, 0.0f);
        l[42] = 5.0f;
        l[7] = 4.0f;
        std::vector<int32_t> hist = {-1, -1, 42, 42};
        SamplerParams p;
        p.greedy = true; p.temperature = 0.0f;
        p.penalty_last_n = 4; p.penalty_repeat = 1.5f;
        expect(rs.pick(l.data(), nv, hist.data(), 4, nullptr, p, 0) == 7, "greedy + repeat penalty keeps the repeated id");
        p.penalty_last_n = 0;
        expect(rs.pick(l.data(), nv, hist.data(), 4, nullptr, p, 0) == 42,
               "penalty_last_n 0 does not penalise - the repeated id wins again");
        std::vector<float> bias((size_t) nv, 0.0f);
        bias[42] = -inf;
        expect(rs.pick(l.data(), nv, nullptr, 0, bias.data(), p, 0) == 7, "logit_bias -inf does not ban");
        bias[42] = 0.0f; bias[3] = 10.0f;
        expect(rs.pick(l.data(), nv, nullptr, 0, bias.data(), p, 0) == 3, "logit_bias +10 does not lift");
    }
    // ---- the batch slot's penalty window: verify.cpp's sample_rows (CUDA/HIP) and metal_sample_rows (Metal) give
    // each batch slot's row t the last h tokens of the slot's tokens (set_slot_history) followed by the window's
    // rows up to t (penalty_rows' rule), h = min(penalty_last_n, 4096) - the window a solo decode counts at that
    // position.  Against the plain definition and the mirror: the window's contents, the pick built on it and the
    // solo pick at the same position must agree, greedy and sampled alike; the cap bites past 4096; and the loop
    // guard's shape - greedy, a short repetition penalty - moves the pick only with the window.
    {
        std::mt19937 r2(0x1312);
        auto I2 = [&](int a, int b) { return (int) std::uniform_int_distribution<int>(a, b)(r2); };
        const int nv = 300;
        std::vector<float> l((size_t) nv);
        for (float& x : l) x = (float) (I2(0, 2000) - 1000) / 100.0f;
        l[42] = 50.0f;   // the argmax the window's repeats push down
        for (int it = 0; it < 200; ++it) {
            const bool capped = it < 3;   // the first three go past the 4096 cap
            std::vector<int32_t> hist;
            const int hl = capped ? 5000 : I2(1, 400);
            for (int j = 0; j < hl; ++j) hist.push_back(I2(0, 11) == 0 ? 42 : (int32_t) I2(0, nv - 1));
            const int nw = I2(1, 8);   // the window's rows: the fed token, then the slot's drafts
            std::vector<int32_t> rows((size_t) nw);
            for (int32_t& x : rows) x = I2(0, 11) == 0 ? 42 : (int32_t) I2(0, nv - 1);
            SamplerParams p;
            p.temperature = I2(0, 3) == 0 ? 0.0f : (float) (20 + I2(0, 180)) / 100.0f;
            p.greedy = p.temperature == 0.0f;
            p.top_k = 20;
            p.top_p = 0.95f;
            p.penalty_last_n = capped ? 5000 : (I2(0, 9) == 0 ? 0 : I2(1, 500));
            p.penalty_repeat = 1.15f;
            p.penalty_freq = (float) I2(0, 3) / 10.0f;
            p.penalty_present = (float) I2(0, 3) / 10.0f;
            p.seed = 7;
            p.counter = (uint64_t) I2(0, 100000);
            const int h = std::min(p.penalty_last_n, 4096);   // sample_rows' / metal_sample_rows' cap
            for (int t = 0; t < nw; ++t) {
                // the window the engine builds for row t: penalty_rows over the slot's tokens + the rows up to t
                std::vector<int32_t> all((size_t) h * (size_t) (t + 1));
                strata::kernels::penalty_rows(hist.data(), (int64_t) hist.size(), rows.data(), t + 1, h, all.data());
                const std::vector<int32_t> row_t(all.end() - h, all.end());
                // the plain definition: the last h of (the slot's tokens + the rows up to t), -1 in the front
                std::vector<int32_t> want;
                std::vector<int32_t> flat(hist);
                flat.insert(flat.end(), rows.begin(), rows.begin() + t + 1);
                const int take = (int) std::min<int64_t>((int64_t) h, (int64_t) flat.size());
                want.insert(want.end(), flat.end() - take, flat.end());
                want.insert(want.begin(), (size_t) h - (size_t) take, -1);
                expect(row_t == want, "the batch slot's window differs from the plain definition");
                if (h == 0) continue;   // no window: the old batch path's pick, no penalties
                SamplerParams q = p;
                q.penalty_last_n = h;
                q.gumbel = q.gumbel || hs::gumbel_env();
                const int got = rs.pick(l.data(), nv, row_t.data(), h, nullptr, q, 0);
                std::vector<int> win(row_t.begin(), row_t.end());
                int want_pick;
                if (strata::kernels::sampler_greedy_request(q)) {
                    want_pick = hs::mirror_select(l.data(), nv, win, q, 1, nullptr).ids[0];
                } else {
                    const int k = hs::sampled_k(q.top_k, nv);
                    want_pick = hs::mirror_pick(hs::mirror_select(l.data(), nv, win, q, k, nullptr), k, q, 0);
                }
                expect(got == want_pick, "the batch slot's pick differs from the mirror's");
                // the solo decode at the same position: the same tokens as one history, the same draw
                expect(got == rs.pick(l.data(), nv, flat.data(), (int) flat.size(), nullptr, q, 0),
                       "the batch slot's pick differs from the solo decode's at the same position");
                ++batch_windows;
            }
        }
        // the loop guard's shape: greedy, a short repetition penalty over the last 128 - the pick moves off the
        // argmax the slot's tokens repeat only when the window reaches the sampler (the old batch path zeroed it)
        {
            const int nv2 = 1000;
            std::vector<float> l2((size_t) nv2, 0.0f);
            l2[42] = 5.0f;
            l2[7] = 4.0f;
            std::vector<int32_t> hist(128, 42);   // the slot's tokens: the argmax, repeated
            SamplerParams p;
            p.greedy = true;
            p.temperature = 0.0f;
            p.penalty_last_n = 128;
            p.penalty_repeat = 1.5f;
            expect(rs.pick(l2.data(), nv2, hist.data(), 128, nullptr, p, 0) == 7,
                   "the loop guard's escalation keeps the repeated id on a batch slot");
            p.penalty_last_n = 0;
            expect(rs.pick(l2.data(), nv2, hist.data(), 128, nullptr, p, 0) == 42,
                   "without the window the escalation is a no-op (the old batch path)");
        }
    }
    expect(batch_windows > 0, "the batch slot window fixture built no windows");
    std::printf("host_sampler_test: %d rows, %d lists, %d sampled picks (%d not the raw argmax), %d greedy picks: %s\n",
                rows, lists, picks_sampled, differ_from_argmax, picks_greedy, fails ? "FAILED" : "all match the mirror");
    std::printf("host_sampler_test: %d batch slot row windows, each agreeing with the plain definition, the mirror and the solo decode\n",
                batch_windows);
    if (differ_from_argmax == 0) { std::fprintf(stderr, "FAIL: no sampled pick differed from the argmax\n"); return 1; }
    return fails ? 1 : 0;
}
