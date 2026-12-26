// runtime/sample/tests/sample_logprobs_test.cpp - the model host's logprobs (runtime/sample's logprobs.hpp):
// the host reference against a plain log-softmax in double, the penalties as the sampler applies them (over the
// cell's window, as penalty_rows built it), the logit bias, the order of the top list (ties: the lower id), the
// rows a draw can never pick left out, the k's clamp (0, 1, 20, more), the greedy token as the row's first, and
// the blp's fields read back as the server reads them.  No GPU, no model: rows are made up here (the DS4 engine's
// tests/ds4_logprobs_test.cpp is the reference's own test; this is the port's).
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "saguaro/sample/logprobs.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace saguaro::sample;

namespace {

bool lp_near(double a, double b, double tol) { return std::fabs(a - b) <= tol * (1.0 + std::fabs(b)); }

Params pen(float rep, float freq, float pres, int last_n = 0) {
    Params p;
    p.penalty_repeat = rep;
    p.penalty_freq = freq;
    p.penalty_present = pres;
    p.penalty_last_n = last_n;
    return p;
}

// The penalty arithmetic written out here, not read from chain.hpp - the test's own transcription of
// llama_sampler_penalties_apply (chain.hpp's apply_penalties, ds4's test's lp_penalized): a positive logit
// divided by the repeat penalty, a non-positive one multiplied, frequency per count, presence once.
float lp_pen(float x, int count, const Params& p) {
    if (count <= 0) return x;
    if (x <= 0.0f) x *= p.penalty_repeat;
    else x /= p.penalty_repeat;
    return x - ((float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present);
}

// log-softmax of the penalised row in double, the plain way
std::vector<double> log_softmax(const std::vector<float>& row, const std::vector<int32_t>& hist, const Params& p) {
    std::vector<double> x(row.size());
    for (size_t v = 0; v < row.size(); ++v) {
        int c = 0;
        for (int32_t h : hist) c += h == (int32_t) v;
        const float a = p.logit_bias ? row[v] + p.logit_bias[v] : row[v];
        x[v] = (double) lp_pen(a, c, p);
    }
    double mx = -INFINITY;
    for (double a : x)
        if (a > mx) mx = a;
    double s = 0.0;
    for (double a : x)
        if (a > -INFINITY) s += std::exp(a - mx);
    for (double& a : x) a = a - (mx + std::log(s));
    return x;
}

std::vector<float> random_row(int V, uint32_t seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0.0f, 4.0f);
    std::vector<float> r((size_t) V);
    for (float& x : r) x = d(g);
    return r;
}

// The blp's fields read back as serve/server.py's parse_lp reads them: whitespace-split, each alternative on
// its ':' - (id, logprob); -inf and nan as Python's float() reads printf's spellings.
struct Parsed {
    int id = -1;
    double lp = 0.0;
    std::vector<std::pair<int, double>> top;
    bool ok = false;
};
Parsed parse_fields(const std::string& s) {
    Parsed p;
    std::istringstream in(s);
    std::string w;
    if (!(in >> p.id >> w)) return p;
    p.lp = std::strtod(w.c_str(), nullptr);
    while (in >> w) {
        const size_t c = w.find(':');
        if (c == std::string::npos) return p;
        p.top.emplace_back(std::atoi(w.substr(0, c).c_str()), std::strtod(w.c_str() + c + 1, nullptr));
    }
    p.ok = true;
    return p;
}

}  // namespace

int main() {
    {   // a random row: the reference against the plain log-softmax, its top k in order, exp of the top k summing
        // to at most 1, the chosen token's own logprob; no penalties
        const int V = 5000;
        const std::vector<float> row = random_row(V, 1);
        const std::vector<double> ls = log_softmax(row, {}, Params{});
        LogprobRow r;
        logprob_row(row.data(), V, Params{}, nullptr, 0, 123, 20, r);
        assert(r.id == 123 && r.n == 20);
        assert(lp_near(r.lp, ls[123], 1e-5));
        double tot = 0.0;
        for (int j = 0; j < r.n; ++j) {
            assert(lp_near(r.top_lp[j], ls[(size_t) r.top[j]], 1e-5));
            if (j > 0) assert(lp_before(row[(size_t) r.top[j - 1]], r.top[j - 1], row[(size_t) r.top[j]], r.top[j]));
            tot += std::exp((double) r.top_lp[j]);
        }
        assert(tot <= 1.0 + 1e-6);
        // nothing outside the list is above its last
        for (int v = 0; v < V; ++v) {
            bool in = false;
            for (int j = 0; j < r.n; ++j) in = in || r.top[j] == v;
            if (!in) assert(!lp_before(row[(size_t) v], v, row[(size_t) r.top[r.n - 1]], r.top[r.n - 1]));
        }
        // the whole distribution: exp over every token sums to 1
        double all = 0.0;
        for (double a : ls) all += std::exp(a);
        assert(lp_near(all, 1.0, 1e-9));
        // the greedy token is the row's first, and the sampler's own greedy pick agrees with it
        int am = 0;
        for (int v = 1; v < V; ++v)
            if (row[(size_t) v] > row[(size_t) am]) am = v;
        LogprobRow g;
        logprob_row(row.data(), V, Params{}, nullptr, 0, am, 3, g);
        assert(g.n == 3 && g.top[0] == am && g.top_lp[0] == g.lp && g.lp < 0.0f);
        assert(greedy_row(row.data(), V, Params{}, nullptr, 0, nullptr) == am);
    }
    {   // small rows with hand-known values: a flat row gives every token log(1 / V); one hot token gives it
        // 1 - log(1 + V - 1); the -inf token is never listed and its own logprob is -inf
        const std::vector<float> flat = {0.0f, 0.0f, 0.0f, 0.0f};
        LogprobRow r;
        logprob_row(flat.data(), 4, Params{}, nullptr, 0, 2, 4, r);
        assert(r.n == 4 && r.top[0] == 0 && r.top[3] == 3);   // (ties: the lower id first)
        for (int j = 0; j < 4; ++j) {
            assert(lp_near(r.lp, std::log(0.25), 1e-6));
            assert(lp_near(r.top_lp[j], std::log(0.25), 1e-6));
        }
        const std::vector<float> hot = {3.0f, 0.0f, 0.0f, -INFINITY};
        logprob_row(hot.data(), 4, Params{}, nullptr, 0, 0, 4, r);
        const double lse = std::log(std::exp(3.0) + 2.0);   // (exp(3 - 3) + 2 * exp(0 - 3), in log space)
        assert(r.n == 3 && r.top[0] == 0);
        assert(lp_near(r.lp, 3.0 - lse, 1e-6));
        assert(lp_near(r.top_lp[1], -lse, 1e-6));
        logprob_row(hot.data(), 4, Params{}, nullptr, 0, 3, 4, r);
        assert(std::isinf(r.lp) && r.lp < 0.0f && r.n == 3);   // (the -inf token: never listed, logprob -inf)
    }
    {   // the penalties: as the sampler applies them (a positive logit divided, a negative one multiplied, frequency
        // per count, presence once), over the window's ids; an id outside the vocabulary or -1 counts for nothing;
        // without the window the same row puts the hot token first
        const std::vector<float> row = {1.0f, 3.0f, 2.9f, -1.0f, 0.5f};
        const std::vector<int32_t> hist = {-1, -1, 1, 1, 3, 99};
        const Params p = pen(1.3f, 0.2f, 0.1f, (int) hist.size());
        LogprobRow r;
        logprob_row(row.data(), 5, p, hist.data(), (int) hist.size(), 1, 5, r);
        const std::vector<double> ls = log_softmax(row, {1, 1, 3}, p);
        assert(lp_near(r.lp, ls[1], 1e-6));
        assert(r.n == 5 && r.top[0] == 2);   // (3.0 / 1.3 - 0.4 - 0.1 = 1.81 falls below 2.9)
        for (int j = 0; j < r.n; ++j) assert(lp_near(r.top_lp[j], ls[(size_t) r.top[j]], 1e-6));
        // the sampler's own greedy pick over the same window agrees with the row's first
        assert(greedy_row(row.data(), 5, p, hist.data(), (int) hist.size(), nullptr) == r.top[0]);
        logprob_row(row.data(), 5, p, nullptr, 0, 1, 5, r);
        assert(r.top[0] == 1);
    }
    {   // the cell's window, as penalty_rows built it: the same row, two cells' windows, two answers - the
        // logprob follows the window the pick over that cell used (and the sampler's greedy pick agrees)
        const int32_t tail[] = {1, 1, 2};
        const int32_t window[] = {1, 2};
        int32_t rows[2 * 3];
        penalty_rows(tail, 3, window, 2, 3, rows);
        assert(rows[0] == 1 && rows[1] == 2 && rows[2] == 1);   // (tail + window[0..0], the last 3)
        assert(rows[3] == 2 && rows[4] == 1 && rows[5] == 2);   // (tail + window[0..1], the last 3)
        const std::vector<float> row = {0.0f, 0.9f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.3f};
        const Params p = pen(1.0f, 0.5f, 0.0f, 3);
        LogprobRow a, b;
        logprob_row(row.data(), 8, p, rows, 3, 7, 3, a);       // (cell 0's window: token 1 twice -> -0.1)
        logprob_row(row.data(), 8, p, rows + 3, 3, 1, 3, b);   // (cell 1's window: token 1 once -> 0.4)
        assert(a.top[0] == 7 && b.top[0] == 1);
        assert(greedy_row(row.data(), 8, p, rows, 3, nullptr) == a.top[0]);
        assert(greedy_row(row.data(), 8, p, rows + 3, 3, nullptr) == b.top[0]);
    }
    {   // the logit bias (the host's sampler takes none today; candidate_score carries it, and the row follows it)
        const std::vector<float> row = {1.0f, 2.0f, 0.0f};
        std::vector<float> bias(3, 0.0f);
        bias[2] = 5.0f;
        Params p;
        p.logit_bias = bias.data();
        LogprobRow r;
        logprob_row(row.data(), 3, p, nullptr, 0, 0, 3, r);
        assert(r.top[0] == 2 && r.n == 3);
        const std::vector<double> ls = log_softmax(row, {}, p);
        for (int j = 0; j < r.n; ++j) assert(lp_near(r.top_lp[j], ls[(size_t) r.top[j]], 1e-6));
        assert(lp_near(r.lp, ls[0], 1e-6));
    }
    {   // the k's clamp: 0 gives the token's own logprob alone, 1 the top alone, 20 the most, more than 20 still 20,
        // a negative 0; k over the finite values gives only those
        const std::vector<float> few(8, -INFINITY);
        std::vector<float> row = few;
        row[5] = 1.0f, row[2] = 1.0f;
        LogprobRow r;
        logprob_row(row.data(), 8, Params{}, nullptr, 0, 5, 0, r);
        assert(r.n == 0 && lp_near(r.lp, std::log(0.5), 1e-6));
        logprob_row(row.data(), 8, Params{}, nullptr, 0, 5, 1, r);
        assert(r.n == 1 && r.top[0] == 2 && lp_near(r.top_lp[0], std::log(0.5), 1e-6));
        logprob_row(row.data(), 8, Params{}, nullptr, 0, 5, 20, r);
        assert(r.n == 2 && r.top[0] == 2 && r.top[1] == 5);
        logprob_row(row.data(), 8, Params{}, nullptr, 0, 5, 25, r);
        assert(r.n == 2);   // (25 clamps to 20, and the row has 2 finite logits)
        logprob_row(row.data(), 8, Params{}, nullptr, 0, 5, -3, r);
        assert(r.n == 0);
        // an id outside the row: NaN (the server reads it as no number), the list still the row's
        logprob_row(row.data(), 8, Params{}, nullptr, 0, 8, 2, r);
        assert(std::isnan(r.lp) && r.n == 2);
        // ties at the top: the lower id first, in every place of the list
        std::vector<float> tie(64, 0.0f);
        tie[40] = tie[7] = tie[23] = 5.0f;
        tie[3] = -INFINITY, tie[9] = NAN;
        logprob_row(tie.data(), 64, Params{}, nullptr, 0, 3, 6, r);
        assert(r.n == 6 && r.top[0] == 7 && r.top[1] == 23 && r.top[2] == 40);
        assert(r.top[3] == 0 && r.top[4] == 1 && r.top[5] == 2);   // (the zeros: 0, 1, 2 - never 3 or 9)
        assert(std::isinf(r.lp) && r.lp < 0.0f);
        assert(r.top_lp[0] == r.top_lp[1] && r.top_lp[1] == r.top_lp[2]);
        // a row of nothing but -inf and NaN: no list, and the token's -inf over the -inf log-sum-exp is NaN -
        // as the reference's is (the server reads NaN as no number, LOGPROB_FLOOR)
        std::vector<float> none(8, -INFINITY);
        none[4] = NAN;
        logprob_row(none.data(), 8, Params{}, nullptr, 0, 1, 20, r);
        assert(r.n == 0 && std::isnan(r.lp));
    }
    {   // the blp's fields: as the QFN engines' LP line's (serve/server.py's parse_lp), -inf and nan as printf
        // spells them, %.7g; read back as the server reads them
        LogprobRow r;
        r.id = 42, r.lp = -0.25f, r.n = 2;
        r.top[0] = 42, r.top_lp[0] = -0.25f;
        r.top[1] = 7, r.top_lp[1] = -1.6094379f;
        const std::string s = lp_fields(r);
        assert(s == "42 -0.25 42:-0.25 7:-1.609438");
        const Parsed p = parse_fields(s);
        assert(p.ok && p.id == 42 && p.lp == -0.25 && p.top.size() == 2 && p.top[1].first == 7);
        assert(lp_near(p.top[1].second, -1.6094379, 1e-6));
        r.n = 0, r.lp = -INFINITY;
        assert(lp_fields(r) == "42 -inf");
        const Parsed q = parse_fields(lp_fields(r));
        assert(q.ok && q.id == 42 && std::isinf(q.lp) && q.lp < 0.0 && q.top.empty());
        r.lp = NAN;
        const Parsed n = parse_fields(lp_fields(r));
        assert(n.ok && std::isnan(n.lp));
        r.lp = -1.0e-7f;
        assert(lp_near(parse_fields(lp_fields(r)).lp, -1.0e-7, 1e-6));
        static_assert(kTopLogprobs == 20, "OpenAI's top_logprobs at most");
    }
    std::printf("sample_logprobs_test: ok\n");
    return 0;
}