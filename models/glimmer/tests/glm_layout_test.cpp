// models/glimmer/tests/glm_layout_test.cpp - GL1.2: the Model under every placement on gpu::fake with 1, 2
// and 4 fake cards, each layout against the one-card run on the same pack:
//
//   tiny (4 layers, 2 Q / 1 K/V heads, 256 FFN rows):  layer split 2 and 4 cards (bitwise), TP2 (the K/V
//       head replicated), TP2 x 2 stages, the CPU slice at 64 / 128 rows (within the model's 1e-5 bar)
//   wide (6 layers, 8 Q / 2 K/V heads, 512 FFN rows; tools/glimmer tiny.write_glimmer_wide):  TP4 (Q heads
//       2 a card, a K/V head on two cards), TP2 (a K/V head a card), TP2 x 2, the layer split (bitwise)
//
// Each run: a two-chunk read of the 40 golden tokens (its last row), a 30-token read + ten decode steps,
// a two-row width-2 step and the drafter's proposals after a read.  Also the declaration's parts per
// member, the ScratchView workspace (bitwise vs the owned one) and the planner-sized bind (nothing grows
// on a step inside the plan's rows).
//
// PLAN-gl-speed-tp's two rows: TP2 x 2's logits vs TP4's within the family's bar (the wide pack's two
// 4-card layouts compared directly - the row splits cut the dots differently, so the sums differ by a
// few ulps), and the layout key - place_config over mangonel's 2+2 facts: TP2 x 2 the default, TP4
// selectable by row, the refusals by name.
#include "glimmer/ref/fixture.hpp"

#include "glimmer/glm_mem.hpp"
#include "glimmer/glm_model.hpp"
#include "glimmer/glm_place.hpp"
#include "glimmer/glm_spec.hpp"

#include "saguaro/mem/planner.hpp"

#if GLIMMER_MODEL_TEST_FAKE
#include "gpu_fake.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

using namespace glimmer::ref;
namespace sm = saguaro::model;
namespace sg = saguaro::model::glimmer;
namespace ss = saguaro::sample;
namespace ex = saguaro::exec;
namespace gm = glimmer::model;
namespace gl = glimmer::loader;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                 \
    do {                                                              \
        ++g_checks;                                                   \
        if (!(c)) {                                                   \
            ++g_fail;                                                 \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                               \
        }                                                             \
    } while (0)

static const int64_t V = 256, T = 40, CELLS = 64;
static const double BAR = 1e-5;

static void* dalloc(size_t bytes, int dev) {
#if GLIMMER_MODEL_TEST_FAKE
    void* p = nullptr;
    if (maya::gpu::fake::malloc_device(&p, std::max<size_t>(bytes, 1), dev) != maya::gpu::fake::kSuccess) return nullptr;
    return p;
#else
    gm::set_device(dev);
    return gm::dev_alloc(bytes);
#endif
}
static void dfree(void* p) {
#if GLIMMER_MODEL_TEST_FAKE
    maya::gpu::fake::free_device(p);
#else
    gm::dev_free(p);
#endif
}

// One conversation's parts under a placement: each member's on its card (drafter_kv on the drafter's).
struct Conv {
    uint64_t id = 0;
    std::vector<sm::PartView> parts;
    std::vector<void*> dev;
    Conv(uint64_t id_, const sm::ModelSpec& s, const sg::GlmPlacement& pl) : id(id_) {
        for (size_t i = 0; i < s.state.size(); ++i) {
            const sm::StatePart& sp = s.state[i];
            const int d = (int) i < 2 * pl.n() ? pl.members[i / 2].dev : pl.members[(size_t) pl.drafter_member].dev;
            sm::PartView pv;
            const uint64_t b = sp.bytes_per_cell > 0 ? (uint64_t) CELLS * sp.bytes_per_cell : sp.fixed_bytes;
            void* p = dalloc(b, d);
            dev.push_back(p);
            pv.vram = sm::PartRegion{p, b, sp.bytes_per_cell > 0 ? CELLS : 0, d};
            parts.push_back(pv);
        }
    }
    ~Conv() {
        for (void* p : dev) dfree(p);
    }
    Conv(const Conv&) = delete;
    Conv& operator=(const Conv&) = delete;
    sm::SeqView view(int64_t pos) const {
        sm::SeqView v;
        v.conv = id;
        v.pos = pos;
        v.kv.parts = std::span<const sm::PartView>(parts);
        return v;
    }
};

static sm::Status read(sg::GlimmerModel& m, const Conv& c, int64_t pos, std::span<const int32_t> chunk,
                       std::vector<float>* logits) {
    sm::ReadCtx rc;
    ss::LogitsWindow w;
    std::vector<float> host((size_t) V, 0.0f);
    if (logits) {
        w = ss::LogitsWindow{host.data(), 1, 1, (int) V, ss::Where::kHost};
        rc.logits = &w;
    }
    const sm::Status st = m.prefill(c.view(pos), chunk, rc);
    if (logits) *logits = host;
    return st;
}

static sm::Status step(sg::GlimmerModel& m, const std::vector<const Conv*>& convs, const std::vector<int64_t>& pos,
                       int width, const std::vector<int32_t>& toks, std::vector<float>& win,
                       sm::ScratchView scratch = {}) {
    std::vector<sm::SeqView> rows;
    for (size_t i = 0; i < convs.size(); ++i) rows.push_back(convs[i]->view(pos[i]));
    win.assign(convs.size() * (size_t) width * (size_t) V, 0.0f);
    sm::HandleSet handles;
    sm::StepOut out;
    out.logits = ss::LogitsWindow{win.data(), (int) convs.size(), width, (int) V, ss::Where::kHost};
    sm::Step st{std::span<const sm::SeqView>(rows), std::span<const int32_t>(toks),
                sm::StepShape{(int) convs.size(), width}, scratch, handles};
    return m.decode(st, out);
}

// Everything one layout's run produces, in order.
struct Run {
    bool ok = false;
    std::vector<float> logits;
    std::vector<int32_t> drafts;
};

static Run run(sg::GlimmerModel& m, const sg::GlmPlacement& pl, const std::vector<int32_t>& toks,
               bool use_scratch = false) {
    Run r;
    const sm::ModelSpec& s = m.spec();
    const std::span<const int32_t> all(toks);
    std::vector<float> lg, win;
    std::vector<uint8_t> scratch_mem;
    auto scratch = [&](int rows, int width) {
        if (!use_scratch) return sm::ScratchView{};
        const uint64_t b = s.scratch ? s.scratch(sm::StepShape{rows, width}) : 0;
        scratch_mem.assign((size_t) b, 0);
        return sm::ScratchView{scratch_mem.data(), b, pl.members[0].dev};
    };
    {
        Conv c(1, s, pl);
        sm::Status st = read(m, c, 0, all.subspan(0, 20), nullptr);
        if (st.ok) st = read(m, c, 20, all.subspan(20), &lg);
        CHECK(st.ok, "the two-chunk read: %s", st.message.c_str());
        if (!st.ok) return r;
        r.logits.insert(r.logits.end(), lg.begin(), lg.end());
        if (m.drafter()) {
            std::vector<int32_t> t(15);
            std::vector<float> q(15);
            std::vector<int> n(1);
            sm::spec::DraftReq rq{c.view(T), toks[39], 15};
            sm::spec::DraftOut o{t, q, n, 15, nullptr};
            st = m.drafter()->propose(std::span<const sm::spec::DraftReq>(&rq, 1), o);
            CHECK(st.ok && n[0] == 15, "propose: %s", st.message.c_str());
            r.drafts = t;
        }
    }
    {
        Conv c(2, s, pl);
        sm::Status st = read(m, c, 0, all.subspan(0, 30), nullptr);
        for (int64_t t = 30; st.ok && t < T; ++t) {
            st = step(m, {&c}, {t}, 1, {toks[(size_t) t]}, win, scratch(1, 1));
            r.logits.insert(r.logits.end(), win.begin(), win.end());
        }
        CHECK(st.ok, "the decode steps: %s", st.message.c_str());
        if (!st.ok) return r;
    }
    {
        Conv a(3, s, pl), b(4, s, pl);
        sm::Status st = read(m, a, 0, all.subspan(0, 12), nullptr);
        if (st.ok) st = read(m, b, 0, all.subspan(5, 20), nullptr);
        if (st.ok) st = step(m, {&a, &b}, {12, 20}, 2, {toks[12], toks[13], toks[25], toks[26]}, win, scratch(2, 2));
        CHECK(st.ok, "the two-row step: %s", st.message.c_str());
        if (!st.ok) return r;
        r.logits.insert(r.logits.end(), win.begin(), win.end());
    }
    r.ok = true;
    return r;
}

static double worst_rel(const std::vector<float>& got, const std::vector<float>& want) {
    if (got.size() != want.size() || want.empty()) return INFINITY;
    double w = 0;
    for (size_t r = 0; r * (size_t) V < want.size(); ++r)
        w = std::max(w, diff(got.data() + r * V, want.data() + r * V, (size_t) V).rel());
    return w;
}

// An exec::Plan from stages of cards and the layer cut points.
static ex::Plan plan_of(const std::vector<std::vector<int>>& stages, const std::vector<int>& ends,
                        ex::CommKind within = ex::CommKind::Peer) {
    ex::Plan p;
    p.rule = "test";
    int prev = 0;
    for (size_t i = 0; i < stages.size(); ++i) {
        ex::StagePlan s;
        s.devs = stages[i];
        s.tp = (int) stages[i].size();
        s.layer_begin = prev;
        s.layer_end = ends[i];
        s.within = s.tp > 1 ? within : ex::CommKind::None;
        if (i + 1 < stages.size()) s.handoff = ex::CommKind::HostBounce;
        prev = ends[i];
        p.stages.push_back(s);
    }
    return p;
}

static std::unique_ptr<sg::GlimmerModel> bind(const std::string& pack, const sg::GlmPlacement* pl,
                                              const saguaro::mem::PlanResult* plan = nullptr) {
    sm::ModelConfig cfg;
    cfg.pack = fixture(pack);
    cfg.drafter = true;
    auto m = std::make_unique<sg::GlimmerModel>(cfg, sg::KvOverride{}, pl);
    sm::Model::BindInput in;
    in.plan = plan;
    const sm::Status st = m->bind(in);
    CHECK(st.ok, "bind %s: %s", pack.c_str(), st.message.c_str());
    if (!st.ok) return nullptr;
    return m;
}

struct Layout {
    const char* name;
    std::vector<std::vector<int>> stages;
    std::vector<int> ends;
    int64_t cpu_rows = 0;
    bool bitwise = false;
    ex::CommKind within = ex::CommKind::Peer;
};

int main() {
    if (fixture_dir().empty()) {
        std::fprintf(stderr, "built without GLIMMER_FIXTURE_DIR (link glimmer_ref)\n");
        return 1;
    }
#if GLIMMER_MODEL_TEST_FAKE
    maya::gpu::fake::Config fc;
    fc.vram_bytes = 4ull << 30;
    fc.device_count = 4;
    fc.numa_nodes = 2;
    maya::gpu::fake::configure(fc);
#endif
    try {
        const Golden g(fixture("tiny-glimmer.full.gld"));
        const std::vector<int32_t> toks = g.tokens();
        const Array& L = g.at("llama.logits");

        struct Pack {
            const char* file;
            std::vector<Layout> ls;
        };
        const std::vector<Pack> packs = {
            {"tiny-glimmer.gguf",
             {{"layer split x2", {{0}, {1}}, {2, 4}, 0, true},
              {"layer split x4", {{0}, {1}, {2}, {3}}, {1, 2, 3, 4}, 0, true},
              {"tp2", {{0, 1}}, {4}, 0, false},
              {"tp2 (host bounce)", {{1, 2}}, {4}, 0, false, ex::CommKind::HostBounce},
              {"tp2 x 2", {{0, 1}, {2, 3}}, {2, 4}, 0, false},
              {"cpu slice 64", {{0}}, {4}, 64, false},
              {"cpu slice 128 + split", {{0}, {3}}, {3, 4}, 128, false}}},
            {"tiny-glimmer-wide.gguf",
             {{"layer split x4", {{0}, {1}, {2}, {3}}, {2, 3, 5, 6}, 0, true},
              {"tp2", {{2, 3}}, {6}, 0, false},
              {"tp4", {{0, 1, 2, 3}}, {6}, 0, false, ex::CommKind::HostBounce},
              {"tp2 x 2", {{0, 1}, {2, 3}}, {3, 6}, 0, false}}},
        };
        // every layout's logits, by "<pack>/<layout>" - the TP2 x 2 vs TP4 comparison below (PLAN-gl-speed-tp)
        std::map<std::string, std::vector<float>> runs;
        for (const Pack& pk : packs) {
            auto ref = bind(pk.file, nullptr);
            if (!ref) continue;
            const sg::GlmPlacement p1 = ref->placement();
            CHECK(p1.n() == 1 && p1.layout == sg::GlmLayout::single, "%s: no placement given = one card", pk.file);
            const Run base = run(*ref, p1, toks);
            CHECK(base.ok, "%s: the one-card run", pk.file);
            if (std::string(pk.file) == "tiny-glimmer.gguf") {
                const double r = diff(base.logits.data(), L.f.data() + (size_t) (T - 1) * V, (size_t) V).rel();
                CHECK(r <= BAR, "tiny one-card read vs the golden row 39: %.3g", r);
            }
            const uint64_t kv1 = ref->spec().state[sg::kPartGlobal].bytes_per_cell;
            const gl::Pack& gp = gl::load_pack(fixture(pk.file), "", "");
            for (const Layout& l : pk.ls) {
                sg::GlmPlaceOpts o;
                o.ffn_align = 32;
                o.cpu_rows = l.cpu_rows;
                o.drafter = true;
                o.row = l.name;
                sg::GlmPlacement pl;
                const std::string e = sg::place(gp.geo, plan_of(l.stages, l.ends, l.within), o, &pl);
                CHECK(e.empty(), "%s %s: place: %s", pk.file, l.name, e.c_str());
                if (!e.empty()) continue;
                auto m = bind(pk.file, &pl);
                if (!m) continue;
                const sm::ModelSpec& s = m->spec();
                CHECK((int) s.state.size() == 2 * pl.n() + 1, "%s %s: %zu parts for %d cards", pk.file, l.name,
                      s.state.size(), pl.n());
                uint64_t kv = 0;
                for (int i = 0; i < pl.n(); ++i) kv += s.state[(size_t) sg::part_global(i)].bytes_per_cell;
                // a layer split holds each cell once; TP holds each K/V head once a card (replicated past n_kv)
                const int64_t rep = pl.stages.front().tp > gp.geo.n_kv ? pl.stages.front().tp / gp.geo.n_kv : 1;
                if (pl.layout == sg::GlmLayout::layer_split || pl.cpu_slice())
                    CHECK(kv == kv1, "%s %s: the cells' bytes over the cards = the one card's", pk.file, l.name);
                else
                    CHECK(kv == kv1 * (uint64_t) rep, "%s %s: the K/V bytes over the cards = %lld x the one card's",
                          pk.file, l.name, (long long) rep);
                const Run got = run(*m, pl, toks);
                if (!got.ok) continue;
                runs[std::string(pk.file) + "/" + l.name] = got.logits;
                const double w = worst_rel(got.logits, base.logits);
                const bool same = got.logits == base.logits;
                std::printf("%-24s %-22s cards %d  logits %s (worst rel %.3g)  drafts %s\n", pk.file, l.name, pl.n(),
                            same ? "bitwise" : "within", w, got.drafts == base.drafts ? "equal" : "differ");
                if (l.bitwise) {
                    CHECK(same, "%s %s: bitwise vs one card (worst rel %.3g)", pk.file, l.name, w);
                    CHECK(got.drafts == base.drafts, "%s %s: the drafter's proposals equal one card's", pk.file, l.name);
                } else {
                    CHECK(w <= BAR, "%s %s: within the %.0e bar vs one card: %.3g", pk.file, l.name, BAR, w);
                }
                const std::vector<uint64_t> mb = m->member_bytes();
                CHECK((int) mb.size() == pl.n(), "%s %s: a byte line per card", pk.file, l.name);
            }
        }

        // ---- PLAN-gl-speed-tp: TP2 x 2 vs TP4 - the two 4-card layouts on the wide pack agree within
        // the family's documented bar (the E1 1e-5 every layout grades at): the row splits (o, down) cut
        // the dots differently (TP4 four ways, TP2 x 2 two ways a stage), so their member-order sums
        // land a few ulps apart - never bitwise, always inside the bar the one-card comparison holds.
        {
            const auto t22 = runs.find("tiny-glimmer-wide.gguf/tp2 x 2");
            const auto t4 = runs.find("tiny-glimmer-wide.gguf/tp4");
            CHECK(t22 != runs.end() && t4 != runs.end(), "the wide pack ran TP2 x 2 and TP4");
            if (t22 != runs.end() && t4 != runs.end()) {
                const double w = worst_rel(t22->second, t4->second);
                std::printf("wide: tp2 x 2 vs tp4 worst rel %.3g (bar %.0e)\n", w, BAR);
                CHECK(w <= BAR, "TP2 x 2's logits are within the %.0e bar of TP4's: %.3g", BAR, w);
            }
        }

        // ---- the layout key (PLAN-gl-speed-tp: "keep TP4 selectable") - place_config, the host's route
        // (the config's cards + facts + layout row -> the placement), on the wide pack's geometry over
        // mangonel's 2+2 facts: the empty layout is exec::choose's answer (TP2 x 2 on the socket pairs),
        // "mangonel-tp2x2" and "mangonel-tp4" place their rows, an unknown row and TP4 on too few cards
        // refuse by name.
        {
            const gl::Pack wp = gl::load_pack(fixture("tiny-glimmer-wide.gguf"), "", "");
            auto cfg4 = [&] {
                sm::ModelConfig cfg;
                cfg.devices = {0, 1, 2, 3};
                for (int d = 0; d < 4; ++d) {
                    ex::DeviceFact f;
                    f.id = d;
                    f.name = "Tesla T4";
                    f.vram_bytes = 15ull << 30;
                    f.numa_node = d / 2;
                    f.cc_major = 7;
                    f.cc_minor = 5;
                    cfg.topology.devices.push_back(f);
                }
                cfg.topology.links.p2p_gbs = {{0, 10.0, 0, 0}, {10.0, 0, 0, 0}, {0, 0, 0, 10.0}, {0, 0, 10.0, 0}};
                cfg.topology.links.host_gbs = 5.0;
                return cfg;
            };
            auto place_row = [&](const std::string& lay, sg::GlmPlacement* out) {
                sm::ModelConfig cfg = cfg4();
                cfg.layout = lay;
                return sg::place_config(cfg, wp, false, out);
            };
            sg::GlmPlacement p;
            CHECK(place_row("", &p).empty() && p.layout == sg::GlmLayout::tp_stages && p.n() == 4,
                  "the empty layout on mangonel's 2+2 facts is exec::choose's TP2 x 2");
            CHECK(place_row("mangonel-tp2x2", &p).empty() && p.layout == sg::GlmLayout::tp_stages &&
                      p.stages[0].tp == 2 && p.stages[0].within == ex::CommKind::Peer &&
                      p.stages[0].handoff == ex::CommKind::HostBounce,
                  "mangonel-tp2x2: TP2 inside each pair (Peer), the hand-off across the sockets (bounce)");
            {   // the line the speed matrix checks an arm by (steps.py parse_layout_line)
                const std::string line = sg::layout_line(p);
                CHECK(line.rfind("layout: name=tp-stages (mangonel-tp2x2) stages=0:[0,1]b0-", 0) == 0 &&
                          line.find("tp2;1:[2,3]b") != std::string::npos && line.find(" head=") != std::string::npos,
                      "the layout line: %s", line.c_str());
            }
            CHECK(place_row("mangonel-tp4", &p).empty() && p.layout == sg::GlmLayout::tp && p.stages.size() == 1 &&
                      p.stages[0].tp == 4 && p.stages[0].within == ex::CommKind::HostBounce,
                  "mangonel-tp4 stays selectable: one stage of four, its all-reduce crossing the sockets");
            CHECK(!place_row("no-such-row", &p).empty(), "an unknown layout row refuses by name");
            sm::ModelConfig two = cfg4();
            two.devices = {0, 1};
            two.topology.devices.resize(2);
            two.layout = "mangonel-tp4";
            const std::string e2 = sg::place_config(two, wp, false, &p);
            CHECK(!e2.empty() && e2.find("mangonel-tp4") != std::string::npos,
                  "TP4 on two cards refuses, naming the row: %s", e2.c_str());
        }

        // ---- the ScratchView workspace (one card) and the planner-sized bind
        {
            auto a = bind("tiny-glimmer.gguf", nullptr);
            saguaro::mem::PlanResult plan;
            plan.valid = true;
            // the plan with FFN matrices in host memory: their bytes leave the card's weights, two places are booked
            {
                sm::ModelConfig hc;
                hc.pack = fixture("tiny-glimmer.gguf");
                hc.devices = {0};
                hc.parallel = 1;
                gl::Pack hp = gl::load_pack(hc.pack, "", "");
                sg::GlmPlacement hpl;
                CHECK(sg::place_config(hc, hp, hp.has_drafter, &hpl).empty(), "one card places");
                const uint64_t unit = sg::host_unit(hp, hpl);
                const auto none = sg::bind_bytes(hc, std::move(hp), hpl);
                hpl.host_ffn = 3;
                const auto held = sg::bind_bytes(hc, gl::load_pack(hc.pack, "", ""), hpl);
                CHECK(held[0].weights + 3 * unit == none[0].weights && held[0].host == none[0].host + 3 * unit &&
                          held[0].work >= none[0].work + 2 * unit,
                      "3 matrices of %llu B leave the card's %llu for the host", (unsigned long long) unit,
                      (unsigned long long) none[0].weights);
            }
            plan.parallel = 4;
            auto b = bind("tiny-glimmer.gguf", nullptr, &plan);
            if (a && b) {
                const Run ra = run(*a, a->placement(), toks), rb = run(*b, b->placement(), toks, true);
                CHECK(ra.ok && rb.ok && ra.logits == rb.logits, "the ScratchView workspace is bitwise the owned one");
                const sm::ModelSpec& s = b->spec();
                CHECK(s.scratch && s.scratch(sm::StepShape{4, 16}) > s.scratch(sm::StepShape{1, 1}),
                      "the declaration's scratch grows with the step");
                // the planner-sized bind: a 4 x 16 step inside the plan's rows allocates nothing
                const std::vector<uint64_t> before = b->member_bytes();
                Conv c[4] = {Conv(10, s, b->placement()), Conv(11, s, b->placement()), Conv(12, s, b->placement()),
                             Conv(13, s, b->placement())};
                std::vector<const Conv*> cs;
                std::vector<int64_t> pos;
                std::vector<int32_t> tk;
                for (int i = 0; i < 4; ++i) {
                    cs.push_back(&c[i]);
                    pos.push_back(0);
                    for (int k = 0; k < 16; ++k) tk.push_back(toks[(size_t) k]);
                }
                std::vector<float> win;
                const sm::Status st = step(*b, cs, pos, 16, tk, win);
                CHECK(st.ok, "the 4 x 16 step: %s", st.message.c_str());
                CHECK(b->member_bytes() == before, "the planner-sized bind: nothing grew on a step inside the plan");
                std::vector<float> one;
                const Conv solo(14, s, b->placement());
                step(*b, {&solo}, {0}, 16, std::vector<int32_t>(toks.begin(), toks.begin() + 16), one);
                CHECK(std::equal(one.begin(), one.end(), win.begin()), "a row of the 4-row step equals it alone");
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        ++g_fail;
    }
    std::printf("glimmer_layout_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
