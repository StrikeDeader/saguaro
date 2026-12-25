// models/glimmer/tests/glm_place_test.cpp - GL1.2's placement arithmetic (glm_place.hpp), no device, no pack:
// the real 30B geometry (PLAN-glimmer section 3) on fake topologies (exec's mangonel 2+2, mortar, Paul),
// the layout rows per host, the cuts (block-aligned FFN, heads whole, K/V replicated at TP4), the CPU
// slice's share from the planner, the per-card fit at 256K / 1M and the vision loan's route (Q9 / R1).
#include "glimmer/glm_place.hpp"
#include "glimmer/glm_spec.hpp"

#include <cstdio>
#include <string>

namespace sg = saguaro::model::glimmer;
namespace ex = saguaro::exec;
namespace gl = glimmer::loader;
using saguaro::exec::CommKind;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                  \
    do {                                               \
        ++g_checks;                                    \
        if (!(c)) {                                    \
            ++g_fail;                                  \
            std::fprintf(stderr, "FAIL %d: ", __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);         \
            std::fprintf(stderr, "\n");                \
        }                                              \
    } while (0)

static constexpr uint64_t GiB = 1ull << 30;

static gl::Geometry real30b() {
    gl::Geometry g;
    g.name = "Muse Glimmer 1.5 30B";
    g.vocab = 202048;
    g.context = 1048576;
    g.embd = 6656;
    g.n_layer = 52;
    g.ffn = 19968;
    g.n_head = 32;
    g.n_kv = 2;
    g.head_dim = 128;
    g.rope_dim = 128;
    g.window = 2048;
    for (int i = 0; i < 52; ++i) g.is_swa.push_back(i % 4 != 3);
    return g;
}

static ex::DeviceFact card(int id, const char* name, uint64_t vram, int node) {
    ex::DeviceFact d;
    d.id = id;
    d.name = name;
    d.vram_bytes = vram;
    d.numa_node = node;
    d.cc_major = 7;
    d.cc_minor = 5;
    return d;
}

// exec's choose_test boxes (tests/fixtures/mem_planner): mangonel 4 x T4 2+2 with P2P only in a pair.
static ex::TopologyFacts mangonel() {
    ex::TopologyFacts t;
    t.devices = {card(0, "Tesla T4", 15 * GiB, 0), card(1, "Tesla T4", 15 * GiB, 0), card(2, "Tesla T4", 15 * GiB, 1),
                 card(3, "Tesla T4", 15 * GiB, 1)};
    t.links.p2p_gbs = {{0, 10.0, 0, 0}, {10.0, 0, 0, 0}, {0, 0, 0, 10.0}, {0, 0, 10.0, 0}};
    t.links.host_gbs = 5.0;
    return t;
}
static ex::TopologyFacts one_card(const char* name, uint64_t vram) {
    ex::TopologyFacts t;
    t.devices = {card(0, name, vram, -1)};
    return t;
}

// The fit's inputs for a placement: the T4 / 9070 XT / P40 capacities the plan's table uses (after the
// named overheads), the INT4 g32 global K/V and the FP16 ring, Q4_K weights, the drafter 1.88 GB / its ring.
static sg::GlmFitIn fit_in(const gl::Geometry& g, const sg::GlmPlacement& p, uint64_t cap, uint64_t host,
                           uint64_t loan) {
    const sg::GlmTypes t = sg::GlmTypes::uniform("Q4_K");
    const sg::GlmKvBytes kv = sg::kv_bytes(g, glimmer::kernels::glm_int4_record_bytes(g.head_dim), 2 * g.head_dim);
    sg::GlmFitIn in;
    for (int i = 0; i < p.n(); ++i) {
        in.need.push_back(sg::device_need(p, i, g, t, kv, 1880ull * 1000 * 1000, 64ull << 20, 256));
        in.capacity.push_back(cap);
    }
    in.scratch = 512ull << 20;
    in.host_capacity = host;
    in.vision_loan = loan;
    in.vision_member = p.vision_member;
    return in;
}

int main() {
    const gl::Geometry g = real30b();
    const int64_t align = sg::ffn_align(256);   // Q4_K's super-block
    CHECK(align == 256, "the FFN cut aligns to Q4_K's 256 (and so to q8_1's 32): %lld", (long long) align);

    // ---- the cuts
    {
        const auto c = sg::aligned_cuts(g.ffn, 4, align);
        CHECK(c.size() == 5 && c[1] == 20 * 256 && c[2] == 40 * 256 && c[3] == 59 * 256 && c[4] == g.ffn,
              "TP4's FFN cut is 20/20/19/19 super-blocks (the equal 4992 would cross one)");
        CHECK(sg::aligned_cuts(g.ffn, 2, align).size() == 3, "TP2 cuts the FFN at a block edge");
        CHECK(sg::aligned_cuts(100, 2, 32).empty(), "a size that is not whole blocks has no cut");
    }

    // ---- the layout rows per host (G3's candidates)
    {
        const auto m = sg::layout_rows_for("mangonel");
        CHECK(m.size() == 4, "mangonel offers 4 rows (tp2x2, tp4, tp2-pair, split4): %zu", m.size());
        CHECK(std::string(sg::default_layout_row("mangonel")->id) == "mangonel-tp2x2", "mangonel defaults to TP2 x 2");
        CHECK(std::string(sg::default_layout_row("mortar")->id) == "mortar-a", "mortar defaults to (a)");
        CHECK(std::string(sg::default_layout_row("paul")->id) == "paul-p40", "Paul defaults to the P40 row");
        CHECK(std::string(sg::default_layout_row("nowhere")->id) == "single", "an unknown host runs one card");
        CHECK(sg::find_layout_row("mortar-a")->cpu_share == 0.10 && !sg::find_layout_row("mortar-a")->drafter,
              "mortar (a): 10 %% CPU, no drafter");
    }

    // ---- mangonel's rows -> plans -> placements
    const ex::TopologyFacts mg = mangonel();
    sg::GlmPlaceOpts po;
    po.ffn_align = align;
    po.drafter = true;
    {
        const ex::Plan pl = sg::row_plan(*sg::find_layout_row("mangonel-tp2x2"), mg, g);
        CHECK(pl.stages.size() == 2 && pl.stages[0].tp == 2 && pl.stages[0].devs == std::vector<int>({0, 1}) &&
                  pl.stages[1].devs == std::vector<int>({2, 3}),
              "TP2 x 2: a stage per socket pair");
        CHECK(pl.stages[0].within == CommKind::Peer && pl.stages[0].handoff == CommKind::HostBounce,
              "TP2 x 2: P2P within a pair, the host bounce across the sockets (Q7)");
        sg::GlmPlacement p;
        const std::string e = sg::place(g, pl, po, &p);
        CHECK(e.empty(), "TP2 x 2 places: %s", e.c_str());
        CHECK(p.layout == sg::GlmLayout::tp_stages && p.n() == 4, "TP2 x 2 is four members");
        CHECK(p.stages[0].layer_end == 26, "the stages split the 52 layers 26 / 26: %lld", (long long) p.stages[0].layer_end);
        CHECK(p.members[0].heads == 16 && p.members[0].kv_n == 1 && p.members[1].kv0 == 1,
              "TP2: 16 Q heads and one K/V head a card");
        CHECK(p.members[0].v_n == 0 && p.members[2].v_n + p.members[3].v_n == g.vocab, "the head is cut over the last stage");
        CHECK(p.drafter_member == 2 && p.vision_member == 0,
              "the drafter on the last stage's first card, the vision loan on the other stage (plan section 6)");
    }
    {
        const ex::Plan pl = sg::row_plan(*sg::find_layout_row("mangonel-tp4"), mg, g);
        CHECK(pl.stages.size() == 1 && pl.stages[0].tp == 4 && pl.stages[0].within == CommKind::HostBounce,
              "TP4: one stage, its all-reduce crosses the sockets (the bounce, GR11)");
        sg::GlmPlacement p;
        CHECK(sg::place(g, pl, po, &p).empty(), "TP4 places");
        CHECK(p.members[1].kv_n == 1 && p.members[1].kv0 == 0 && p.members[2].kv0 == 1,
              "TP4: a K/V head on two cards (replicated whole), Q heads 8 a card");
        CHECK(p.members[2].f_n == 19 * 256, "TP4's third card holds 19 super-blocks of FFN rows");
    }
    {
        const ex::Plan pl = sg::row_plan(*sg::find_layout_row("mangonel-tp2-pair"), mg, g);
        sg::GlmPlacement p;
        CHECK(pl.stages.size() == 1 && sg::place(g, pl, po, &p).empty() && p.n() == 2 && p.members[1].dev == 1,
              "TP2 on one pair: cards 0, 1");
        const ex::Plan ps = sg::row_plan(*sg::find_layout_row("mangonel-split4"), mg, g);
        sg::GlmPlacement q;
        CHECK(ps.stages.size() == 4 && sg::place(g, ps, po, &q).empty() && q.layout == sg::GlmLayout::layer_split,
              "the 4-card layer split places");
    }
    {
        // exec::choose's own answer for the dense shape on mangonel: TP within the sockets, stages across
        const ex::Plan pl = sg::choose_plan(mg, g);
        sg::GlmPlacement p;
        const std::string e = sg::place(g, pl, po, &p);
        CHECK(e.empty() && p.layout == sg::GlmLayout::tp_stages, "exec::choose (%s) gives TP2 x 2 on mangonel: %s",
              pl.rule, e.c_str());
    }
    {
        // refusals name the reason
        ex::Plan pl;
        ex::StagePlan s;
        s.devs = {0, 1, 2};
        s.tp = 3;
        s.layer_end = 52;
        pl.stages.push_back(s);
        sg::GlmPlacement p;
        CHECK(!sg::place(g, pl, po, &p).empty(), "tp 3 does not cut 32 heads: refused");
        pl.stages[0].devs = {0};
        pl.stages[0].tp = 1;
        pl.stages[0].layer_end = 50;
        CHECK(!sg::place(g, pl, po, &p).empty(), "stages that stop short of the last layer: refused");
        pl.stages[0].layer_end = 52;
        sg::GlmPlaceOpts bad = po;
        bad.cpu_rows = 100;
        CHECK(!sg::place(g, pl, bad, &p).empty(), "a CPU share that is not whole blocks: refused");
    }

    // ---- the fit: mangonel at 1M and 256K (plan section 6's table, ESTIMATE rows)
    const uint64_t t4 = 14600ull << 20;   // a T4 after the CUDA context + named overheads
    {
        sg::GlmPlacement p;
        sg::place(g, sg::row_plan(*sg::find_layout_row("mangonel-tp2x2"), mg, g), po, &p);
        const sg::GlmFitIn in = fit_in(g, p, t4, 200 * GiB, sg::kVisionLoanEstimate);
        const int64_t g1m = sg::max_conversations(in, 1048576, true), g256 = sg::max_conversations(in, 262144, true);
        std::printf("mangonel TP2x2: %lld at 1M, %lld at 256K (all VRAM); weights a card %.2f GiB\n", (long long) g1m,
                    (long long) g256, in.need[0].weights / (double) GiB);
        CHECK(g1m >= 6 && g1m <= 10, "TP2 x 2 holds ~8 conversations at 1M (plan: 8): %lld", (long long) g1m);
        CHECK(g256 >= 16 && g256 <= 40, "TP2 x 2 holds ~20-31 at 256K (plan 31 with the drafter cut over the stage; here whole on one card): %lld", (long long) g256);
        const sg::GlmFit f = sg::fit(in, g1m, 1048576);
        CHECK(f.valid && f.window == 1048576 && f.host_kv == 0, "at the guaranteed count every cell is in VRAM");
        CHECK(f.vision_dev == 0, "the loan's card is the stage without the drafter");
        // more conversations than VRAM holds at 1M: the window shrinks, the host tier takes the rest
        const sg::GlmFit f2 = sg::fit(in, 2 * g1m, 1048576);
        const int64_t gh = sg::max_conversations(in, 1048576);
        std::printf("mangonel TP2x2 with the host tier: %lld at 1M\n", (long long) gh);
        CHECK(gh > g1m, "the host tier holds more conversations at 1M than VRAM alone");
        CHECK(f2.valid && f2.window < 1048576 && f2.window >= 32768 && f2.host_kv > 0,
              "twice the count at 1M: VRAM window %lld + host tier %.1f GiB", (long long) f2.window,
              f2.host_kv / (double) GiB);
    }
    {
        sg::GlmPlacement p;
        sg::place(g, sg::row_plan(*sg::find_layout_row("mangonel-tp4"), mg, g), po, &p);
        const sg::GlmFitIn in = fit_in(g, p, t4, 200 * GiB, sg::kVisionLoanEstimate);
        const int64_t g1m = sg::max_conversations(in, 1048576, true);
        std::printf("mangonel TP4: %lld at 1M, %lld at 256K\n", (long long) g1m,
                    (long long) sg::max_conversations(in, 262144, true));
        CHECK(g1m >= 3 && g1m <= 6, "TP4 holds ~4 at 1M (plan: 4, the replicated K/V head): %lld", (long long) g1m);
    }

    // ---- mortar (a): the CPU share from the planner, <= 256K, no drafter; the loan does not fit -> CPU encode
    {
        const ex::TopologyFacts mo = one_card("AMD Radeon RX 9070 XT", 16 * GiB);
        const sg::GlmLayoutRow& row = *sg::find_layout_row("mortar-a");
        const ex::Plan pl = sg::row_plan(row, mo, g);
        sg::GlmPlaceOpts o = po;
        o.drafter = row.drafter;
        sg::GlmPlacement p0;
        CHECK(sg::place(g, pl, o, &p0).empty(), "mortar places one card");
        const uint64_t cap = 14640ull << 20;   // ~14.3 GiB
        const sg::GlmTypes t = sg::GlmTypes::uniform("Q4_K");
        const sg::GlmKvBytes kv = sg::kv_bytes(g, glimmer::kernels::glm_int4_record_bytes(g.head_dim), 2 * g.head_dim);
        const sg::GlmDeviceNeed d0 = sg::device_need(p0, 0, g, t, kv, 0, 0, 0);
        // the need: the weights + the scratch + one conversation at 256K (the guarantee)
        const uint64_t need = d0.weights + (512ull << 20) + d0.fixed + 262144ull * d0.per_cell;
        const int64_t rows = sg::plan_cpu_rows(g, t, align, need, cap, row.cpu_share);
        CHECK(rows > 0 && rows % 256 == 0 && rows % 32 == 0, "the planner's share is whole blocks: %lld", (long long) rows);
        CHECK(rows >= (int64_t) (0.10 * g.ffn), "never below the row's 10 %% floor: %lld", (long long) rows);
        o.cpu_rows = rows;
        sg::GlmPlacement p;
        CHECK(sg::place(g, pl, o, &p).empty() && p.cpu_slice() && p.cpu_j1 == g.ffn && p.members[0].f_n == p.cpu_j0,
              "the card keeps [0, j0), the CPU [j0, ffn)");
        const sg::GlmFitIn in = fit_in(g, p, cap, 80 * GiB, sg::kVisionLoanEstimate);
        const int64_t g256 = sg::max_conversations(in, 262144, true);
        std::printf("mortar (a): CPU rows %lld (%.1f %%), %lld at 256K, %lld at 128K\n", (long long) rows,
                    100.0 * rows / g.ffn, (long long) g256, (long long) sg::max_conversations(in, 131072, true));
        CHECK(g256 >= 1, "mortar (a) holds one conversation at 256K: %lld", (long long) g256);
        const sg::GlmFit f = sg::fit(in, 1, 262144);
        CHECK(!f.vision_counted, "the 1.8 GiB loan does not fit beside the context: not counted (CPU encode)");
        // R1's route: no free VRAM, the asking conversation's K/V is smaller than the loan -> CPU
        sg::VisionAsk a;
        a.loan = sg::kVisionLoanEstimate;
        a.free_vram = 200ull << 20;
        a.asking_kv = 1 * GiB;
        a.host_free = 40 * GiB;
        CHECK(sg::vision_route(a).route == sg::VisionRoute::cpu, "mortar: the encode runs on the CPU");
    }

    // ---- the vision route's order (R1)
    {
        sg::VisionAsk a;
        a.loan = 2 * GiB;
        a.free_vram = 3 * GiB;
        CHECK(sg::vision_route(a).route == sg::VisionRoute::gpu, "free VRAM covers the loan: the GPU now");
        a.free_vram = 512ull << 20;
        a.idle_kv = {1 * GiB, 2 * GiB, 256ull << 20};
        a.host_free = 10 * GiB;
        const sg::VisionPlan p = sg::vision_route(a);
        CHECK(p.route == sg::VisionRoute::park_then_gpu && p.park.size() == 1 && p.park[0] == 1 && !p.park_asking,
              "the largest idle conversation parks first");
        a.idle_kv = {256ull << 20};
        a.asking_kv = 2 * GiB;
        const sg::VisionPlan q = sg::vision_route(a);
        CHECK(q.route == sg::VisionRoute::park_then_gpu && q.park_asking, "then the asking conversation's own K/V");
        a.host_free = 128ull << 20;
        CHECK(sg::vision_route(a).route == sg::VisionRoute::cpu, "the host cannot hold the parked K/V: the CPU");
    }

    // ---- the stages' layers by time: the stage with the head and the drafter gives layers away
    {
        ex::TopologyFacts four = mangonel();
        sg::GlmPlaceOpts o = po;
        o.drafter = true;
        const ex::Plan even = sg::row_plan(*sg::find_layout_row("mangonel-tp2x2"), four, g);
        const sg::GlmTypes t = sg::GlmTypes::uniform("Q4_K");
        const std::vector<uint64_t> vram(4, 16 * GiB);
        const uint64_t drafter = 18 * GiB / 10;
        const auto first = [&](double share, uint64_t bytes, const std::vector<uint64_t>& v) {
            return sg::split_by_time(g, even, o, t, bytes, v, share).stages[0].layer_end;
        };
        const int n = (int) g.n_layer, half = even.stages[0].layer_end;
        std::printf("tp2x2 by time: %d of %d layers first; writing %d, 0.75 %d, 0.5 %d, 0.25 %d, reading %d\n", half, n,
                    first(1, drafter, vram), first(0.75, drafter, vram), first(0.5, drafter, vram), first(0.25, drafter, vram),
                    first(0, drafter, vram));
        CHECK(first(1, drafter, vram) > half && first(1, drafter, vram) < n, "writing: layers leave the drafter's stage");
        CHECK(first(0, drafter, vram) == half, "reading alone keeps the even split");
        CHECK(first(1, 0, vram) <= first(1, drafter, vram), "without the drafter's work fewer leave");
        CHECK(first(1, drafter, {}) == half && first(1, drafter, {0, 0, 0, 0}) == half, "no memory figures: the plan stays");
        const ex::Plan c = sg::split_by_time(g, even, o, t, drafter, vram, 1);
        CHECK(c.stages[0].layer_end == c.stages[1].layer_begin && c.stages[1].layer_end == n, "the layers stay whole");
    }

    // ---- Paul: the P40 alone with the drafter, 1M allowed for one conversation
    {
        const ex::TopologyFacts pa = one_card("Tesla P40", 24 * GiB);
        sg::GlmPlacement p;
        CHECK(sg::place(g, sg::row_plan(*sg::find_layout_row("paul-p40"), pa, g), po, &p).empty() && p.drafter_member == 0,
              "Paul: one card with the drafter");
        const sg::GlmFitIn in = fit_in(g, p, (uint64_t) (20.8 * GiB), 16 * GiB, sg::kVisionLoanEstimate);
        const int64_t g1m = sg::max_conversations(in, 1048576, true), g256 = sg::max_conversations(in, 262144, true);
        std::printf("Paul P40: %lld at 1M, %lld at 256K\n", (long long) g1m, (long long) g256);
        CHECK(g1m >= 1 && g256 >= 3 && g256 <= 5, "Paul: 1 at 1M, ~4 at 256K (plan): %lld / %lld", (long long) g1m,
              (long long) g256);
    }

    std::printf("glm_place_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
