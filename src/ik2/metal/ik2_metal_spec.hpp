// src/ik2/metal/ik2_metal_spec.hpp - drafting on the Metal engine: the prompt lookup (src/spec/suffix_drafter) and the
// DSpark drafter propose, the target checks the anchor and the drafts in one exact verify window (Engine::forward(..,
// rec)), the rejected part is rolled back.  Greedy keeps the drafts the window's argmax agrees with; a sampled request
// draws each window position's token by the Gumbel-max trick with noise of (request, position, token) - the model's
// distribution exactly - and keeps a draft where it is that token (the CUDA engine's way, ik2_main.cu spec_step).
// A controller (SpecCtl's way, simplified) picks each step's source and width by measured times and acceptance.
#pragma once

#include "ik2_metal_draft.hpp"
#include "ik2_metal_engine.hpp"
#include "saguaro/spec/suffix_drafter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace ik2 {
namespace metal {

inline double spec_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// a sampled step's distribution: the top_k (at most 1024) largest softcapped logits over the temperature, cut at top_p
// (the plain sampler's own set and order; sample_dist in ik2_main.cu)
inline std::vector<std::pair<int, double>> sample_dist(const float* lg, int n, float temp, float top_p, int top_k) {
    const int m = std::min(n, top_k > 0 ? std::min(top_k, 1024) : 1024);
    std::vector<int> idx((size_t) n);
    for (int i = 0; i < n; ++i) idx[(size_t) i] = i;
    std::partial_sort(idx.begin(), idx.begin() + m, idx.end(),
                      [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    std::vector<double> p((size_t) m);
    double sum = 0;
    for (int i = 0; i < m; ++i) sum += (p[(size_t) i] = std::exp((double) (lg[idx[(size_t) i]] - lg[idx[0]]) / temp));
    int keep = m;
    if (top_p > 0 && top_p < 1) {
        double c = 0;
        for (int i = 0; i < m; ++i)
            if ((c += p[(size_t) i] / sum) >= top_p) { keep = i + 1; break; }
    }
    double tot = 0;
    for (int i = 0; i < keep; ++i) tot += p[(size_t) i];
    std::vector<std::pair<int, double>> d((size_t) keep);
    for (int i = 0; i < keep; ++i) d[(size_t) i] = {idx[(size_t) i], p[(size_t) i] / tot};
    return d;
}
// the position's token: the most log-probability plus its noise (ties: the lower token)
inline int gumbel_pick(const std::vector<std::pair<int, double>>& d, uint64_t salt, int pos) {
    float best = -INFINITY;
    int tok = d.empty() ? 0 : d[0].first;
    for (const auto& e : d) {
        if (e.second <= 0) continue;
        const float v = std::log((float) e.second) + mref::gumbel_noise(salt, pos, e.first);
        if (v > best || (v == best && e.first < tok)) best = v, tok = e.first;
    }
    return tok;
}

// Each step: 0 a plain token, 1 the drafter's B - 1 drafts, 2 the lookup's - the most tokens a second expected from
// each source's measured window times (by width) and its acceptance by draft position.  A source not picked for
// `probe` tokens is looked at again (the other's windows count: neither starves the other); a look that leaves it not worth picking doubles that source's wait (up to 64).  Each request
// starts from the priors' acceptance (its own kind of text), the measured times kept.
struct SpecCtl {
    static constexpr int kW = kWin;
    bool use_model = true, use_lookup = true;
    int fixed = 0;      // SAGUARO_IK2_DRAFT_WIDTH: always this wide where a source proposes (benchmarks)
    int wmax = kW;
    double c_plain = 0.030, cm[kW + 1] = {}, cl[kW + 1] = {};
    int nm[kW + 1] = {}, nl[kW + 1] = {};
    double pn[kW] = {3, 3, 3, 3, 3, 3, 3, 3}, pa[kW] = {1.8, 1.9, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0};
    double ln[kW] = {3, 3, 3, 3, 3, 3, 3, 3}, la[kW] = {1.5, 1.8, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0};
    int since[3] = {}, probe0 = 8, probe[3] = {8, 8, 8}, probing = 0;   // (since: tokens since each source's last window)
    uint64_t plain = 0, m_steps = 0, m_drafted = 0, m_kept = 0, l_steps = 0, l_drafted = 0, l_kept = 0;
    double draft_s = 0, verify_s = 0;
    SpecCtl() {
        // (priors, M2 Max at Inkling-2-Mini: a window of b ~ 30 + 12.4 (b - 1) ms, the drafter ~5 ms a block)
        for (int b = 1; b <= kW; ++b) cl[b] = 0.030 + 0.0124 * (b - 1), cm[b] = cl[b] + 0.005;
        if (const char* e = std::getenv("SAGUARO_IK2_DRAFT_WIDTH")) fixed = std::clamp(std::atoi(e), 0, kW);
        if (const char* e = std::getenv("SAGUARO_IK2_DRAFT_PROBE")) probe[1] = probe[2] = probe0 = std::max(1, std::atoi(e));
    }
    static double expect(const double* a, const double* n, int b) {
        double e = 1, reach = 1;
        for (int j = 0; j + 1 < b; ++j) reach *= std::min(0.98, a[j] / n[j]), e += reach;
        return e;
    }
    void new_request() {
        static const double pa0[kW] = {1.8, 1.9, 2, 2, 2, 2, 2, 2}, la0[kW] = {1.5, 1.8, 2, 2, 2, 2, 2, 2};
        for (int j = 0; j < kW; ++j) pn[j] = ln[j] = 3, pa[j] = pa0[j], la[j] = la0[j];
        probe[1] = probe[2] = probe0, since[1] = since[2] = 0;
    }
    double expect_m(int b) const { return expect(pa, pn, b); }
    double expect_l(int b) const { return expect(la, ln, b); }
    // room: the widest window allowed (1: plain); k: the lookup's drafts on offer
    int pick(int room, int k, bool have_model, int& B) {
        B = 1;
        const int bmax = std::min(wmax, room);
        if (bmax < 2) return 0;
        if (fixed >= 2) {
            if (use_lookup && k > 0) return B = std::min({fixed, bmax, k + 1}), 2;
            if (use_model && have_model) return B = std::min(fixed, bmax), 1;
            return 0;
        }
        probing = 0;
        int src = 0;
        double best = 1.0 / c_plain;
        if (use_lookup && k > 0)
            for (int b = 2; b <= std::min(bmax, k + 1); ++b)
                if (expect_l(b) / cl[b] > best) best = expect_l(b) / cl[b], B = b, src = 2;
        if (use_model && have_model)
            for (int b = 2; b <= bmax; ++b)
                if (expect_m(b) / cm[b] > best) best = expect_m(b) / cm[b], B = b, src = 1;
        // (a look again in place of a plain token: a source's cheapest window, each by its own wait)
        if (src == 0 && use_model && have_model && since[1] >= probe[1]) return B = 2, probing = 1;
        if (src == 0 && use_lookup && k > 0 && since[2] >= probe[2]) return B = 2, probing = 2;
        return src;
    }
    void took_plain(double t) { c_plain = 0.9 * c_plain + 0.1 * t, ++plain, ++since[1], ++since[2]; }
    void took(int src, int B, int acc, double t) {
        double* c = src == 1 ? cm : cl;
        int* n = src == 1 ? nm : nl;
        c[B] = n[B]++ == 0 ? 0.5 * (c[B] + t) : 0.8 * c[B] + 0.2 * t;
        double* sa = src == 1 ? pa : la;
        double* sn = src == 1 ? pn : ln;
        for (int j = 0; j + 1 < B && j <= acc; ++j) sn[j] = 0.9 * sn[j] + 1, sa[j] = 0.9 * sa[j] + (j < acc ? 1 : 0);
        if (src == 1) ++m_steps, m_drafted += B - 1, m_kept += acc;
        else ++l_steps, l_drafted += B - 1, l_kept += acc;
        if (probing == src) {   // (still below a plain token's rate after the look: wait longer before the next)
            double r = 0;
            for (int b = 2; b <= wmax; ++b) r = std::max(r, (src == 1 ? expect_m(b) : expect_l(b)) / c[b]);
            probe[src] = r * c_plain > 1.0 ? probe0 : std::min(64, probe[src] * 2);
        }
        since[src] = 0, since[3 - src] += acc + 1;
    }
    uint64_t offered() const { return m_drafted + l_drafted; }
    uint64_t kept() const { return m_kept + l_kept; }
};

// The decode state of one request: the anchor (chosen, not run yet) at position eng.pos().
struct Speculator {
    Engine* eng = nullptr;
    Drafter* dr = nullptr;            // or null: the lookup alone
    bool lookup = true;
    maya::spec::SuffixDrafter lk;
    SpecCtl ctl;
    Buf anchor_h;
    // the tap rows of decode steps not yet in the drafter's context: [4][kPend][C], positions pend_pos .. + pend_n - 1
    // (written in one batch when the drafter next proposes or the rows fill: a plain stretch costs no context writes)
    static constexpr int kPend = 64;
    Buf pend;
    int pend_pos = 0, pend_n = 0;

    void init(Engine& e, Drafter* d, bool use_lookup) {
        eng = &e, dr = d, lookup = use_lookup;
        ctl.use_lookup = use_lookup;
        ctl.use_model = d != nullptr;
        if (const char* s = std::getenv("SAGUARO_IK2_DRAFT_SOURCES")) {   // (benchmarks: one source alone)
            const std::string v = s;
            if (v == "lookup") ctl.use_model = false;
            if (v == "drafter") ctl.use_lookup = false, lookup = false;
            if (v == "none") ctl.use_model = ctl.use_lookup = false, lookup = false;
        }
        anchor_h = e.ops().alloc((size_t) e.config().C * 4);
        if (d) pend = e.ops().alloc((size_t) 4 * kPend * e.config().C * 4);
    }
    // the drafter's context for the rows forward() just ran (taps rows 0 .. n - 1 at positions pos0 ..): a decode
    // step's kept until the drafter proposes, a prompt's written now
    void context(int n, int pos0) {
        if (!dr) return;
        if (pend_n && pos0 < pend_pos + pend_n) pend_n = std::max(0, pos0 - pend_pos);   // (rolled back past them)
        if (pend_n && pos0 != pend_pos + pend_n) flush();
        const size_t C = (size_t) eng->config().C, ts = (size_t) eng->chunk() * C;
        if (n > kWin || pend_n + n > kPend) {
            flush();
            if (n > kWin) {
                dr->write_context(eng->taps(), ts, 0, n, pos0);
                dr->set_f_rnn(eng->taps(), ts, n - 1);
                return;
            }
        }
        if (pend_n == 0) pend_pos = pos0;
        for (int k = 0; k < 4; ++k)
            eng->ops().copy_f32(eng->taps(), (size_t) k * ts * 4, pend, ((size_t) k * kPend + pend_n) * C * 4, (size_t) n * C);
        pend_n += n;
    }
    void flush() {
        if (!dr || pend_n == 0) return;
        const size_t ps = (size_t) kPend * eng->config().C;
        dr->write_context(pend, ps, 0, pend_n, pend_pos);
        dr->set_f_rnn(pend, ps, pend_n - 1);
        pend_n = 0;
    }
    // One step from the anchor tok: next = the tokens chosen after it (the kept drafts, then the model's own: the last
    // is the next anchor, not run).  room: the most tokens next may hold.  temp > 0: the sampled way (salt: the
    // request's noise); else greedy.  B == 1 (nothing worth drafting): next is empty and the caller runs a plain token.
    // Returns the source (0 none, 1 drafter, 2 lookup).
    int step(int tok, int room, float temp, float top_p, int top_k, uint64_t salt, const std::vector<int>& stops,
             std::vector<int>& next, int wmax = kWin) {
        next.clear();
        int32_t ld[kWin];
        const int k = lookup && room >= 2 ? lk.propose(std::min(room, kWin) - 1, ld) : 0;
        ctl.wmax = std::min(wmax, kWin);
        int B = 1;
        const int src = ctl.pick(room, k, dr != nullptr, B);
        if (src == 0 || B < 2) return 0;
        if (src == 1 && pend_n) flush(), eng->sync();   // (the context's catching up: not the window's cost)
        const double t0 = spec_now();
        const int P = eng->pos();
        int d[kWin];
        if (src == 2) {
            for (int j = 0; j + 1 < B; ++j) d[j] = ld[j];
        } else {
            eng->embed_row(tok, anchor_h);
            Ops::Noise nz;
            if (temp > 0) nz.inv_t = 1.0f / temp, nz.cap = eng->config().logit_cap, nz.salt = salt;
            dr->propose(tok, anchor_h, P, B - 1, d, temp > 0 ? &nz : nullptr);
        }
        const double t1 = spec_now();
        int tk[kWin];
        tk[0] = tok;
        for (int j = 1; j < B; ++j) tk[j] = d[j - 1];
        eng->forward(tk, B, true);
        if (temp <= 0) {
            int g[kWin];
            eng->window_argmax(g);
            int n = 0;
            while (n < B - 1 && d[n] == g[n]) ++n;
            for (int j = 0; j < n; ++j) next.push_back(d[j]);
            next.push_back(g[n]);
        } else {
            const float* lg = eng->window_logits().as<float>();
            eng->sync();
            for (int j = 0; j < B; ++j) {
                const auto dist = sample_dist(lg + (size_t) j * eng->n_rows(), eng->n_rows(), temp, top_p, top_k);
                const int t = gumbel_pick(dist, salt, P + j + 1);
                next.push_back(t);
                if (j == B - 1 || t != d[j]) break;
            }
        }
        for (size_t j = 0; j + 1 < next.size(); ++j)   // (a stop among the kept: it is the last)
            if (std::find(stops.begin(), stops.end(), next[j]) != stops.end()) { next.resize(j + 1); break; }
        const int m = (int) next.size();   // (the anchor and next[0 .. m - 2] are kept: m positions)
        eng->rollback(m);
        context(m, P);
        const double t2 = spec_now();
        ctl.draft_s += t1 - t0, ctl.verify_s += t2 - t1;
        ctl.took(src, B, m - 1, t2 - t0);
        for (int j = 0; j + 1 < m; ++j) lk.append(next[(size_t) j]);
        return src;
    }
};

}  // namespace metal
}  // namespace ik2
