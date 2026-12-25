// Steps under way at once on cards (glm_model.cpp's stage route) against the direct walk, one step at a time: two lanes
// of two conversations each, widths changing from step to step, a prompt read and drafts beside them.  Layouts of pairs
// only.  Each with its stages prepared (SAGUARO_GLM_GRAPHS=1) and with their launches made at every step (=3).
#include "glimmer/ref/fixture.hpp"

#include "glimmer/glm_mem.hpp"
#include "glimmer/glm_model.hpp"
#include "glimmer/glm_place.hpp"

#include "saguaro/kernels/glimmer_linear.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

using namespace glimmer::ref;
namespace sm = saguaro::model;
namespace sg = saguaro::model::glimmer;
namespace ss = saguaro::sample;
namespace ex = saguaro::exec;
namespace gm = glimmer::model;

namespace {

constexpr int64_t V = 256, CELLS = 96;
int g_fail = 0;
void need(const sm::Status& st, const char* what) {
    if (!st.ok) std::printf("FAIL %s: %s\n", what, st.message.c_str()), std::exit(1);
}

struct Conv {
    std::vector<sm::PartView> parts;
    std::vector<int32_t> toks;
    int64_t pos = 0;
    uint64_t id;
    Conv(uint64_t id_, const sm::ModelSpec& s, const sg::GlmPlacement& pl) : id(id_) {
        for (size_t i = 0; i < s.state.size(); ++i) {
            const sm::StatePart& sp = s.state[i];
            const int d = (int) i < 2 * pl.n() ? pl.members[i / 2].dev : pl.members[(size_t) pl.drafter_member].dev;
            const uint64_t b = sp.bytes_per_cell > 0 ? (uint64_t) CELLS * sp.bytes_per_cell : sp.fixed_bytes;
            gm::set_device(d);
            void* p = gm::dev_alloc(b);
            gm::dev_zero(p, b);
            sm::PartView pv;
            pv.vram = sm::PartRegion{p, b, sp.bytes_per_cell > 0 ? CELLS : 0, d};
            parts.push_back(pv);
        }
        for (int64_t t = 0; t < CELLS; ++t) toks.push_back((int32_t) ((id * 37 + (uint64_t) t * (5 + 2 * id)) % V));
    }
    sm::SeqView view(int64_t at) const {
        sm::SeqView v;
        v.conv = id;
        v.pos = at;
        v.kv.parts = std::span<const sm::PartView>(parts);
        return v;
    }
};

struct Step {   // stands until its finish()
    std::vector<sm::SeqView> rows;
    std::vector<int32_t> toks;
    sm::HandleSet handles;
    sm::StepOut out;
    float* win = (float*) gm::pinned_alloc(2 * 16 * V * sizeof(float));
    size_t n = 0;
};

struct Result {
    std::vector<float> logits;
    std::vector<int32_t> drafts;
};

Result run(const sg::GlmPlacement& pl, const char* route, int* lanes) {
    if (route) setenv("SAGUARO_GLM_GRAPHS", route, 1);
    else setenv("SAGUARO_GLM_GRAPHS", "0", 1);
    sm::ModelConfig cfg;
    cfg.pack = fixture("tiny-glimmer-wide.gguf");
    cfg.drafter = true;
    sg::GlimmerModel m(cfg, sg::KvOverride{}, &pl);
    need(m.bind({}), "bind");
    need(m.reserve({2, 6}), "reserve");
    *lanes = m.lanes();
    const bool over = *lanes > 1;
    std::vector<std::unique_ptr<Conv>> c;
    for (uint64_t i = 0; i < 5; ++i) c.push_back(std::make_unique<Conv>(i + 1, m.spec(), pl));
    Result r;
    float* cell = (float*) gm::pinned_alloc(V * sizeof(float));
    auto read = [&](Conv& v, int64_t n) {
        ss::LogitsWindow w{cell, 1, 1, (int) V, ss::Where::kDevice};
        sm::ReadCtx rc;
        rc.logits = &w;
        need(m.prefill(v.view(v.pos), std::span<const int32_t>(v.toks).subspan((size_t) v.pos, (size_t) n), rc), "read");
        v.pos += n;
        r.logits.insert(r.logits.end(), cell, cell + V);
    };
    for (int i = 0; i < 4; ++i) read(*c[(size_t) i], 9 + 5 * i);
    Step s[2];
    const int width[] = {3, 1, 6, 3, 2, 6, 1, 3, 3, 6};
    auto begin = [&](int l, int turn) {
        Step& k = s[l];
        const int w = width[turn];
        k.rows.clear(), k.toks.clear();
        std::vector<sm::spec::DraftReq> rq;
        for (int j = 0; j < 2; ++j) {
            Conv& v = *c[(size_t) (2 * l + j)];
            rq.push_back({v.view(v.pos), v.toks[(size_t) v.pos], 5});
            k.rows.push_back(v.view(v.pos));
            for (int t = 0; t < w; ++t) k.toks.push_back(v.toks[(size_t) (v.pos + t)]);
        }
        std::vector<int32_t> t(10);
        std::vector<float> q(10);
        std::vector<int> n(2);
        sm::spec::DraftOut o{t, q, n, 5, nullptr};
        need(m.drafter()->propose(rq, o), "propose");
        r.drafts.insert(r.drafts.end(), t.begin(), t.end());
        k.out.logits = ss::LogitsWindow{k.win, 2, w, (int) V, ss::Where::kDevice};
        k.n = (size_t) (2 * w * V);
        need(m.begin(over ? l : 0, {k.rows, k.toks, sm::StepShape{2, w}, {}, k.handles}, k.out), "begin");
        if (!over) need(m.finish(0), "finish");   // one lane: each step to its end, the same calls in the same order
    };
    auto finish = [&](int l, int turn) {
        if (over) need(m.finish(l), "finish");
        r.logits.insert(r.logits.end(), s[l].win, s[l].win + s[l].n);
        for (int j = 0; j < 2; ++j) c[(size_t) (2 * l + j)]->pos += (width[turn] + 1) / 2;   // a part of the drafts holds
    };
    begin(0, 0), begin(1, 1);
    for (int turn = 0; turn + 1 < 10; ++turn) {
        if (turn == 4) read(*c[4], 25);   // two steps are under way
        finish(turn % 2, turn);
        if (turn + 2 < 10) begin(turn % 2, turn + 2);
    }
    finish(1, 9);
    for (auto& v : c)
        for (auto& p : v->parts) gm::set_device(p.vram.dev), gm::dev_free(p.vram.base);
    for (Step& k : s) gm::pinned_free(k.win);
    gm::pinned_free(cell);
    return r;
}

// Quantised matrices multiplied on two streams of one card at once: each stream's products as when it runs alone.
bool two_streams() {
    namespace mk = maya::kernels;
    constexpr int64_t N = 4096, N_OUT = 4096, ROWS = 8, REPS = 12;
    constexpr int kQ4K = 12;
    gm::set_device(0);
    std::vector<uint8_t> w((size_t) (N / 256 * N_OUT) * 144);
    uint32_t x = 1;
    for (uint8_t& b : w) b = (uint8_t) ((x = x * 1664525u + 1013904223u) >> 24);
    for (size_t b = 0; b < w.size(); b += 144) std::memcpy(&w[b], "\x00\x20\x00\x20", 4);   // d, dmin: small and finite
    void* const wd = gm::dev_alloc(w.size());
    gm::h2d(wd, w.data(), w.size());
    struct Side {
        void* stream = gm::stream_create();
        void* xq = nullptr;
        float* y = nullptr;
        std::vector<float> want, got;
    } side[2];
    const size_t cells = (size_t) (ROWS * N_OUT * REPS);
    for (int i = 0; i < 2; ++i) {
        std::vector<float> f((size_t) (N * ROWS));
        for (float& v : f) v = (float) ((x = x * 1664525u + 1013904223u) >> 16) / 32768.0f - 1.0f;
        void* const fd = gm::dev_alloc(f.size() * 4);
        gm::h2d(fd, f.data(), f.size() * 4);
        side[i].xq = gm::dev_alloc((size_t) (N * ROWS) * 2);
        mk::quantize_q8_1((const float*) fd, side[i].xq, N, ROWS, side[i].stream);
        side[i].y = (float*) gm::dev_alloc(cells * 4);
        gm::sync();
        gm::dev_free(fd);
    }
    auto enqueue = [&](Side& s, int64_t k) {
        mk::gemv_q(kQ4K, wd, s.xq, s.y + k * ROWS * N_OUT, N, N_OUT, ROWS, s.stream);
    };
    auto fetch = [&](Side& s, std::vector<float>& to) {
        gm::sync();
        to.resize(cells);
        gm::d2h(to.data(), s.y, cells * 4);
    };
    for (Side& s : side) {
        for (int64_t k = 0; k < REPS; ++k) enqueue(s, k);
        fetch(s, s.want);
    }
    for (int64_t k = 0; k < REPS; ++k) enqueue(side[0], k), enqueue(side[1], k);
    size_t off = 0, live = 0;
    for (Side& s : side) {
        fetch(s, s.got);
        for (size_t c = 0; c < cells; ++c) off += std::memcmp(&s.got[c], &s.want[c], 4) != 0, live += s.want[c] != 0;
    }
    for (Side& s : side) gm::dev_free(s.xq), gm::dev_free(s.y), gm::stream_destroy(s.stream);
    gm::dev_free(wd);
    const bool ok = off == 0 && live > cells;
    std::printf("%s two streams of one card, Q4_K: %zu of %zu products differ from each alone\n", ok ? "ok  " : "FAIL", off, 2 * cells);
    return ok;
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return 77;
    setenv("SAGUARO_GLM_MMVQ", "1", 1);   // the routes that keep a scratch
    g_fail += !two_streams();
    struct Layout {
        const char* name;
        std::vector<std::vector<int>> stages;
        std::vector<int> ends;
        int cards;
    };
    for (const Layout& l : {Layout{"one card", {{0}}, {6}, 1}, Layout{"a pair", {{0, 1}}, {6}, 2}, Layout{"two stages", {{0}, {1}}, {3, 6}, 2},
                            Layout{"two pairs", {{0, 1}, {2, 3}}, {3, 6}, 4}}) {
        if (cards < l.cards) continue;
        ex::Plan p;
        p.rule = "test";
        int prev = 0;
        for (size_t i = 0; i < l.stages.size(); ++i) {
            ex::StagePlan s;
            s.devs = l.stages[i];
            s.tp = (int) s.devs.size();
            s.layer_begin = prev;
            s.layer_end = prev = l.ends[i];
            s.within = s.tp > 1 ? ex::CommKind::HostBounce : ex::CommKind::None;
            if (i + 1 < l.stages.size()) s.handoff = ex::CommKind::HostBounce;
            p.stages.push_back(s);
        }
        const glimmer::loader::Pack pack = glimmer::loader::load_pack(fixture("tiny-glimmer-wide.gguf"), "", "");
        sg::GlmPlaceOpts o;
        o.ffn_align = 32;
        o.drafter = true;
        o.row = l.name;
        sg::GlmPlacement pl;
        const std::string err = sg::place(pack.geo, p, o, &pl);
        if (!err.empty()) return std::printf("FAIL place %s: %s\n", l.name, err.c_str()), 1;
        int lanes = 0;
        const Result want = run(pl, nullptr, &lanes);
        for (const char* route : {"1", "3"}) {
            const Result got = run(pl, route, &lanes);
            double worst = got.logits.size() == want.logits.size() && !want.logits.empty() ? 0 : INFINITY, live = 0;
            for (size_t c = 0; std::isfinite(worst) && c < want.logits.size(); c += V) {
                double top = 0, d = 0;
                for (size_t v = 0; v < (size_t) V; ++v) {
                    top = std::max(top, (double) std::fabs(want.logits[c + v]));
                    d = std::max(d, (double) std::fabs(want.logits[c + v] - got.logits[c + v]));
                }
                live = std::max(live, top);
                worst = std::max(worst, d == d ? d / top : INFINITY);
            }
            const bool ok = worst < 1e-5 && live > 0 && got.drafts == want.drafts && lanes == (int) l.stages.size();
            g_fail += !ok;
            std::printf("%s %-10s %s, %d lanes: %zu cells, worst %.2g of the largest logit %.3g, drafts %s\n", ok ? "ok  " : "FAIL",
                        l.name, route[0] == '1' ? "prepared" : "launched", lanes, want.logits.size() / V, worst, live,
                        got.drafts == want.drafts ? "equal" : "differ");
        }
    }
    return g_fail != 0;
}
