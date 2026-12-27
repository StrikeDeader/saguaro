// models/nemochonk/tests/model_place_fake_test.cpp - N1.2: the Model under a placement on gpu::fake (1 and 4 fake
// cards; the host kernels run on the fake's device memory, which is host memory underneath - so the layer walk,
// the stage hand-offs, the per-card uploads and the parts' cards are the real code, the arithmetic the CPU
// backend's).  Every placement's logits equal the single-card run's bit for bit (the layer split moves bytes, it
// computes nothing differently): a read with every position's logits, token-by-token decode, a 2-wide verify
// step with a rejected draft, two conversations in one step, the MTP draft chain.  The TP placement (PLAN-nc-
// speed-ep's walk) computes differently (the group's reduce reorders the sums), so it is pinned greedy-
// identical - every row's argmax and the drafted tokens are the reference's.  Plus: each card holds its
// stage's weights and its blocks' parts (the fake's per-card free figure), the hand-offs carried the streams, a
// conversation whose parts sit on the wrong card is refused by name, a step's ScratchView carved in place, a
// step past the planned scratch refused (no growth on the step's path).
#include "nemochonk/model/nc_model.hpp"
#include "nemochonk/ref/fixture.hpp"

#include "gpu_fake.hpp"
#include "saguaro/mem/evictable.hpp"
#include "saguaro/mem/host_book.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace nemochonk::model;
namespace sm = saguaro::model;
namespace ex = saguaro::exec;
namespace fake = maya::gpu::fake;
namespace loader = nemochonk::loader;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                   \
    do {                                                                \
        ++g_checks;                                                     \
        if (!(c)) {                                                     \
            ++g_fail;                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);   \
            std::fprintf(stderr, __VA_ARGS__);                          \
            std::fprintf(stderr, "\n");                                 \
        }                                                               \
    } while (0)

static uint64_t used(int dev) {
    size_t f = 0, t = 0;
    fake::mem_get_info(&f, &t, dev);
    return (uint64_t) (t - f);
}

static ex::TopologyFacts mangonel() {
    ex::TopologyFacts t;
    for (int i = 0; i < 4; ++i) {
        ex::DeviceFact d;
        d.id = i;
        d.name = "Tesla T4";
        d.vram_bytes = 15ull << 30;
        d.numa_node = i / 2;
        d.cc_major = 7;
        d.cc_minor = 5;
        t.devices.push_back(d);
    }
    t.links.p2p_gbs = {{0, 10.0, 0, 0}, {10.0, 0, 0, 0}, {0, 0, 0, 10.0}, {0, 0, 10.0, 0}};
    return t;
}

struct Out {
    std::vector<float> read, dec, verify, two, draft;
    std::vector<int32_t> drafted;
};

static sm::Status step(NcModel& m, const std::vector<sm::SeqView>& rows, const std::vector<int32_t>& toks, int width,
                       std::vector<float>& lg, const sm::ScratchView& sv = {}) {
    const int V = (int) m.geo().V;
    lg.assign(rows.size() * (size_t) width * V, 0.0f);
    sm::HandleSet hs;
    sm::Step s{std::span<const sm::SeqView>(rows), std::span<const int32_t>(toks), sm::StepShape{(int) rows.size(), width},
               sv, hs};
    sm::StepOut out;
    out.logits.rows = lg.data();
    out.logits.n_rows = (int) rows.size();
    out.logits.width = width;
    out.logits.vocab = V;
    return m.decode(s, out);
}

static sm::SeqView at(const PartArena& a, uint64_t id, int64_t pos) {
    sm::SeqView v;
    v.conv = id;
    v.pos = pos;
    v.kv = a.kv();
    return v;
}

// the conversation script every placement runs
static Out script(NcModel& m, const std::vector<int32_t>& tok, const char* tag, const sm::ScratchView& sv = {}) {
    Out o;
    const int T = (int) tok.size(), P = T / 2, V = (int) m.geo().V;
    PartArena a, b;
    a.alloc(m.layout(), 64, m.part_devs());
    b.alloc(m.layout(), 64, m.part_devs());
    sm::Status st = m.prefill_logits(at(a, 1, 0), std::span<const int32_t>(tok.data(), (size_t) P), o.read);
    CHECK(st.ok, "%s: read: %s", tag, st.message.c_str());
    std::vector<float> lg;
    for (int t = P; t < T - 4 && st.ok; ++t) {
        st = step(m, {at(a, 1, t)}, {tok[(size_t) t]}, 1, lg, sv);
        CHECK(st.ok, "%s: decode %d: %s", tag, t, st.message.c_str());
        o.dec.insert(o.dec.end(), lg.begin(), lg.end());
    }
    // a 2-wide verify step whose second token is rejected, then the next step from inside the window
    const int64_t p = T - 4;
    st = step(m, {at(a, 1, p)}, {tok[(size_t) p], 7}, 2, lg, sv);
    CHECK(st.ok, "%s: verify: %s", tag, st.message.c_str());
    o.verify = lg;
    st = step(m, {at(a, 1, p + 1)}, {tok[(size_t) p + 1]}, 1, lg, sv);
    CHECK(st.ok, "%s: after the rollback: %s", tag, st.message.c_str());
    o.verify.insert(o.verify.end(), lg.begin(), lg.end());
    // two conversations in one step at different depths
    std::vector<float> rb;
    st = m.prefill_logits(at(b, 2, 0), std::span<const int32_t>(tok.data(), 5), rb);
    CHECK(st.ok, "%s: second read", tag);
    st = step(m, {at(a, 1, p + 2), at(b, 2, 5)}, {tok[(size_t) p + 2], tok[5]}, 1, lg, sv);
    CHECK(st.ok, "%s: two rows: %s", tag, st.message.c_str());
    o.two = lg;
    // the MTP draft chain
    if (m.drafter()) {
        std::vector<float> q;
        st = m.draft(at(a, 1, p + 3), tok[(size_t) p + 3], 2, o.drafted, &q, &o.draft);
        CHECK(st.ok && o.draft.size() == 2 * (size_t) V, "%s: draft: %s", tag, st.message.c_str());
    }
    return o;
}

// N1.4: one conversation in a host-tiered arena (window cells of kv in VRAM, the rest in the host region): a read
// in chunks of 4 (a call's widest write + the MTP head's one-position lag within half the window: the
// arena's contract), decode, a verify with a rejection, the MTP draft; park after the read when park_window > 0 and
// restore into a fresh arena of that window.  window 0: the all-VRAM arena with the same calls (the reference).
struct TierOut {
    std::vector<float> lg;
    int64_t split = 0;
    size_t touched = 0;
    int64_t key_cells = 0;
};
static TierOut tier_script(NcModel& m, const std::vector<int32_t>& tok, int64_t window, int64_t park_window,
                           const char* tag) {
    TierOut o;
    const int T = (int) tok.size(), P = T / 2, C = 4;
    const StateLayout& L = m.layout();
    auto arena = std::make_unique<PartArena>();
    auto make = [&](PartArena& a, int64_t w) {
        if (w > 0) a.alloc_tiered(L, w, 1 << 20, 16, m.part_devs());
        else a.alloc(L, 64, m.part_devs());
    };
    make(*arena, window);
    std::vector<float> lg;
    for (int p = 0; p < P; p += C) {
        const int n = std::min(C, P - p);
        arena->ensure(L, p + n);
        const sm::Status st = m.prefill_logits(at(*arena, 1, p), std::span<const int32_t>(tok.data() + p, (size_t) n), lg);
        CHECK(st.ok, "%s: read at %d: %s", tag, p, st.message.c_str());
        o.lg.insert(o.lg.end(), lg.begin(), lg.end());
    }
    if (park_window > 0) {   // park the conversation, restore it into another window
        const auto bytes = arena->park(L, P);
        arena = std::make_unique<PartArena>();
        make(*arena, park_window);
        arena->restore(L, bytes, P);
    }
    for (int t = P; t < T - 4; ++t) {
        arena->ensure(L, t + 1);
        const sm::Status st = step(m, {at(*arena, 1, t)}, {tok[(size_t) t]}, 1, lg);
        CHECK(st.ok, "%s: decode %d: %s", tag, t, st.message.c_str());
        o.lg.insert(o.lg.end(), lg.begin(), lg.end());
    }
    const int64_t p = T - 4;
    arena->ensure(L, p + 2);
    CHECK(step(m, {at(*arena, 1, p)}, {tok[(size_t) p], 7}, 2, lg).ok, "%s: verify", tag);
    o.lg.insert(o.lg.end(), lg.begin(), lg.end());
    CHECK(step(m, {at(*arena, 1, p + 1)}, {tok[(size_t) p + 1]}, 1, lg).ok, "%s: after the rollback", tag);
    o.lg.insert(o.lg.end(), lg.begin(), lg.end());
    if (m.drafter()) {
        arena->ensure(L, p + 4);
        std::vector<int32_t> d;
        std::vector<float> q, dl;
        CHECK(m.draft(at(*arena, 1, p + 2), tok[(size_t) p + 2], 2, d, &q, &dl).ok, "%s: draft", tag);
        o.lg.insert(o.lg.end(), dl.begin(), dl.end());
    }
    for (size_t i = 0; i < L.parts.size(); ++i) {
        o.split = std::max(o.split, arena->split(i));
        if (L.parts[i].kind == PartKind::index_keys) o.key_cells = arena->kv().parts[i].vram.cells;
    }
    o.touched = arena->host_bytes_touched();
    return o;
}

static bool same(const Out& a, const Out& b) {
    return a.read == b.read && a.dec == b.dec && a.verify == b.verify && a.two == b.two && a.draft == b.draft &&
           a.drafted == b.drafted;
}

// the plan's headline: "Greedy-identical (or within the family's logit bar)".  The TP reduce's member-order
// sum moves the bits' order at rounding level (the walk's blocks 0-1 pin that: the residuals land ~5e-7 off),
// and the tiny fixture's MoE / DSA picks are discrete - a near-tie pick flips on that noise and the walk
// amplifies it - so the logits are pinned greedy-identical (every row's argmax is the reference's, the drafted
// tokens equal) and the worst logit drift is reported, not bar-checked
static bool greedy_same(const std::vector<float>& a, const std::vector<float>& b, int V, double* worst_abs) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i + (size_t) V <= a.size(); i += (size_t) V) {
        int ia = 0, ib = 0;
        for (int j = 1; j < V; ++j) {
            if (a[i + (size_t) j] > a[i + (size_t) ia]) ia = j;
            if (b[i + (size_t) j] > b[i + (size_t) ib]) ib = j;
        }
        if (ia != ib) return false;
    }
    for (size_t i = 0; i < a.size(); ++i)
        *worst_abs = std::max(*worst_abs, std::fabs((double) a[i] - (double) b[i]));
    return true;
}
static bool greedy(const Out& a, const Out& b, int V, double* worst_abs) {
    return greedy_same(a.read, b.read, V, worst_abs) && greedy_same(a.dec, b.dec, V, worst_abs) &&
           greedy_same(a.verify, b.verify, V, worst_abs) && greedy_same(a.two, b.two, V, worst_abs) &&
           greedy_same(a.draft, b.draft, V, worst_abs) && a.drafted == b.drafted;
}

int main() {
    try {
        fake::Config fc;
        fc.device_count = 4;
        fc.vram_bytes = 1ull << 30;
        fc.numa_nodes = 2;
        fake::configure(fc);
        const nemochonk::ref::Golden g(nemochonk::ref::fixture("tiny-mx.ncg"));
        const std::vector<int32_t> tok = g.tokens();
        sm::ModelConfig cfg;
        cfg.pack = nemochonk::ref::fixture("tiny-mx.blk.gguf");
        const loader::Loaded L = loader::load(cfg.pack, "", "", "");
        const NcCosts costs = price(L);

        // ---- the reference: one card (card 0)
        Out ref;
        {
            NcModel m(cfg);
            CHECK(m.bind({}).ok, "single: bind");
            CHECK(m.placement().n() == 1 && m.placement().stages[0].dev == 0, "the default placement is card 0");
            CHECK(used(0) > 0 && used(1) == 0 && used(2) == 0 && used(3) == 0, "single: only card 0 holds bytes");
            ref = script(m, tok, "single");
            CHECK(!ref.read.empty() && !ref.dec.empty() && !ref.draft.empty(), "the reference ran");
            // a step's ScratchView carved in place: the same bits
            void* sp = nullptr;
            const uint64_t need = m.stage_scratch_bytes(0);
            CHECK(fake::malloc_device(&sp, need, 0) == 0, "the step's scratch");
            sm::ScratchView sv;
            sv.ptr = sp;
            sv.bytes = need;
            sv.dev = 0;
            const Out o = script(m, tok, "single+view", sv);
            CHECK(same(o, ref), "a step's ScratchView: the same logits");
            fake::free_device(sp);
        }
        for (int d = 0; d < 4; ++d) CHECK(used(d) == 0, "card %d empty after the model left", d);

        // ---- one card, not card 0
        {
            NcPlacement p;
            CHECK(place(costs, row_plan(NcLayout::single, {2}), mangonel(), NcPlaceOpts{}, &p).empty(), "card 2 placement");
            NcModel m(cfg, NcOptions{}, &p);
            CHECK(m.bind({}).ok, "card 2: bind");
            CHECK(used(2) > 0 && used(0) == 0, "card 2 holds the weights");
            const Out o = script(m, tok, "card2");
            CHECK(same(o, ref), "card 2: the single-card logits");
        }

        // ---- mangonel's plan: four stages, P2P / host bounce / P2P
        {
            loader::Geometry geo = L.geo;
            const ex::Plan plan = choose_plan(costs, geo, mangonel());
            NcPlacement p;
            const std::string why = place(costs, plan, mangonel(), NcPlaceOpts{{}, {20, 20}, {}, {}, {}}, &p);
            CHECK(why.empty() && p.n() == 4, "4 stages: %s", why.c_str());
            std::printf("%s\n", to_string(p).c_str());
            NcModel m(cfg, NcOptions{}, &p);
            const sm::Status st = m.bind({});
            CHECK(st.ok, "4 cards: bind: %s", st.message.c_str());
            const std::vector<uint64_t> sw = m.stage_weight_bytes();
            uint64_t sum = 0;
            for (int s = 0; s < 4; ++s) {
                CHECK(sw[(size_t) s] > 0, "stage %d holds weights", s);
                CHECK(used(s) >= sw[(size_t) s] + m.stage_scratch_bytes(s), "card %d holds its stage's weights + scratch", s);
                sum += sw[(size_t) s];
            }
            CHECK(sum == m.weight_device_bytes(), "the stages' weights add up");
            // the parts: each on its block's card
            PartArena a;
            a.alloc(m.layout(), 64, m.part_devs());
            const sm::KvView kv = a.kv();
            for (size_t i = 0; i < m.layout().parts.size(); ++i) {
                const PartDesc& d = m.layout().parts[i];
                if (d.tier == sm::Tier::host) continue;
                const int want = d.block >= 0 ? p.dev_of_block(d.block) : p.head_dev();
                CHECK(kv.parts[i].vram.dev == want, "part %s on card %d, wants %d", d.name.c_str(), kv.parts[i].vram.dev, want);
            }
            const Out o = script(m, tok, "4 cards");
            CHECK(same(o, ref), "4 cards: the single-card logits bit for bit");
            CHECK(m.handoff_bytes() > 0, "the hand-offs carried the streams");
            // a conversation whose parts sit on card 0 only is refused by name
            PartArena wrong;
            wrong.alloc(m.layout(), 64);
            std::vector<float> lg;
            const sm::Status sw0 = m.prefill_logits(at(wrong, 9, 0), std::span<const int32_t>(tok.data(), 3), lg);
            CHECK(!sw0.ok && sw0.message.find("is on card") != std::string::npos, "wrong cards refused: %s",
                  sw0.message.c_str());
        }

        // ---- two cards with an explicit cut over the host bounce (no P2P in the facts)
        {
            ex::TopologyFacts t = mangonel();
            t.links.p2p_gbs.clear();
            NcPlacement p;
            NcPlaceOpts o;
            o.cuts = {3};
            CHECK(place(costs, row_plan(NcLayout::layer_split, {1, 3}), t, o, &p).empty() && p.n() == 2 &&
                      p.stages[0].handoff == ex::CommKind::HostBounce,
                  "2 cards over the bounce");
            NcModel m(cfg, NcOptions{}, &p);
            CHECK(m.bind({}).ok, "2 cards: bind");
            const Out r = script(m, tok, "2 cards bounce");
            CHECK(same(r, ref), "2 cards over the host bounce: the single-card logits");
            CHECK(used(0) == 0 && used(2) == 0, "cards 0 and 2 unused");
        }

        // ---- the exec plan handed to bind (no family placement): its cards in stage order
        {
            ex::Plan plan = row_plan(NcLayout::layer_split, {0, 1, 2});
            NcModel m(cfg);
            sm::Model::BindInput in;
            in.exec = &plan;
            CHECK(m.bind(in).ok && m.placement().n() == 3, "bind from exec's plan: %d stages", m.placement().n());
            const Out r = script(m, tok, "exec plan");
            CHECK(same(r, ref), "exec's plan: the single-card logits");
        }

        // ---- N1.3: the residency - every tier mix gives the single-card all-VRAM logits bit for bit
        {
            auto res_run = [&](ResidencyOpts ro, const NcPlacement* pl, bool overlap, const char* tag,
                               NcModel** keep = nullptr) {
                NcOptions o;
                o.residency = true;
                o.res = ro;
                o.overlap = overlap;
                auto* m = new NcModel(cfg, o, pl);
                const sm::Status st = m->bind({});
                CHECK(st.ok, "%s: bind: %s", tag, st.message.c_str());
                const Out r = script(*m, tok, tag);
                CHECK(same(r, ref), "%s: the all-VRAM logits bit for bit", tag);
                std::printf("%s: %s; hits %llu, lane RAM %llu, lane file %llu\n", tag, m->experts()->summary().c_str(),
                            (unsigned long long) m->experts()->stats().vram_hits,
                            (unsigned long long) m->experts()->stats().lane_ram,
                            (unsigned long long) m->experts()->stats().lane_file);
                if (keep) *keep = m;
                else delete m;
            };
            ResidencyOpts all;
            res_run(all, nullptr, true, "residency all in VRAM");
            ResidencyOpts few;
            few.vram_experts = 8;
            NcModel* m = nullptr;
            res_run(few, nullptr, true, "8 VRAM experts + RAM tier", &m);
            CHECK(m->experts()->stats().lane_ram > 0 && m->experts()->stats().lane_file == 0, "the RAM tier ran the misses");
            CHECK(m->experts()->resident(0) == 8 && m->experts()->in_ram() == 3 * 16 - 8, "8 resident, 40 in RAM");
            ResidencyOpts none;
            none.vram_experts = 0;
            NcModel* mn = nullptr;
            res_run(none, nullptr, true, "all in RAM (no VRAM experts)", &mn);
            size_t total = 0;
            for (size_t li = 0; li < mn->experts()->n_layers(); ++li) total += mn->experts()->layer((int) li).n;
            CHECK(mn->experts()->stats().lane_ram > 0 && mn->experts()->stats().lane_file == 0,
                  "all in RAM: the RAM tier ran every miss");
            CHECK(mn->experts()->resident(0) == 0 && mn->experts()->in_ram() == (int64_t) total,
                  "all in RAM: 0 resident, %zu in RAM", total);
            delete mn;
            // refill: the hottest misses in, the coldest out; the next run the same bits
            const int sw = m->refill_experts();
            CHECK(sw > 0 && m->experts()->resident(0) == 8, "refill swapped %d", sw);
            CHECK(m->experts()->stats().evictions > 0, "refill evicted the coldest");
            CHECK(same(script(*m, tok, "after refill"), ref), "after the refill: the same logits");
            // the profile: saved, and a new bind's first fill takes the hottest
            const std::string prof = std::string(NEMOCHONK_FIXTURE_DIR) + "/../nc-expert-profile.txt";
            CHECK(m->experts()->save_profile(prof), "profile saved");
            // give-way: rank 5 the RAM tier, rank 7 the VRAM cache (whole chunks), through the Evictables
            const auto ev = m->experts()->evictables();
            CHECK(ev.size() == 2 && ev[0]->rank() == 5 && ev[1]->rank() == 7 &&
                      ev[0]->owner() == saguaro::mem::Owner::experts,
                  "the give-way ranks");
            const uint64_t before = used(0);
            const size_t vb = ev[1]->releasable(saguaro::mem::Where::device, 0);
            const size_t gv = ev[1]->release(saguaro::mem::Where::device, 0, 1, saguaro::mem::QuietPoint::decode_step_end);
            CHECK(gv == vb && gv > 0 && used(0) + gv == before && m->experts()->resident(0) == 0,
                  "VRAM cache given back: %zu B, card 0 %llu -> %llu", gv, (unsigned long long) before,
                  (unsigned long long) used(0));
            const size_t gr =
                ev[0]->release(saguaro::mem::Where::host_pageable, -1, 1ull << 40, saguaro::mem::QuietPoint::decode_step_end);
            CHECK(gr > 0 && m->experts()->in_ram() == 0, "RAM tier given back: %zu B", gr);
            CHECK(same(script(*m, tok, "after give-way"), ref), "everything on the file tier + lane: the same logits");
            CHECK(m->experts()->stats().lane_file > 0, "the file tier ran");
            delete m;
            ResidencyOpts pf = few;
            pf.profile = prof;
            res_run(pf, nullptr, true, "warm profile", &m);
            {
                NcModel* m0 = m;
                // the profile's hottest expert of the first MoE layer is in VRAM
                std::FILE* fp = std::fopen(prof.c_str(), "r");
                char line[128];
                int b = -1, e = -1, hb = -1, he = -1;
                double c = 0, hc = -1;
                if (fp && std::fgets(line, sizeof line, fp))
                    while (std::fscanf(fp, "%d %d %lf", &b, &e, &c) == 3)
                        if (c > hc) hc = c, hb = b, he = e;
                if (fp) std::fclose(fp);
                int li = -1;
                for (size_t i = 0; i < m0->experts()->n_layers(); ++i)
                    if (m0->experts()->layer((int) i).block == hb) li = (int) i;
                CHECK(li >= 0 && m0->experts()->in_vram(li, he), "the hottest (block %d expert %d) warm in VRAM", hb, he);
                delete m0;
            }
            ResidencyOpts file = few;
            file.ram_experts = 0;
            res_run(file, nullptr, false, "8 VRAM + file tier, no overlap", &m);
            CHECK(m->experts()->stats().lane_file > 0 && m->experts()->in_ram() == 0, "the file tier ran the misses");
            {   // the file tier from many threads at once: every expert the bytes one thread reads
                NcExperts& x = *m->experts();
                const int nl = (int) x.n_layers();
                std::vector<std::vector<std::vector<uint8_t>>> one((size_t) nl);
                const uint8_t *u = nullptr, *d = nullptr;
                for (int l = 0; l < nl; ++l) {
                    one[(size_t) l].resize(x.layer(l).n);
                    for (size_t e = 0; e < x.layer(l).n; ++e) x.host_rows(l, (int) e, one[(size_t) l][e], &u, &d);
                }
                const auto files = x.stats().lane_file;
                std::atomic<int> bad{0};
                std::vector<std::thread> th;
                for (int t = 0; t < 8; ++t)
                    th.emplace_back([&, t] {
                        std::vector<uint8_t> st;
                        const uint8_t *up = nullptr, *dn = nullptr;
                        for (int k = 0; k < 40; ++k)
                            for (int l = 0; l < nl; ++l) {
                                const auto& L = x.layer(l);
                                const size_t e = (size_t) (k * 7 + t * 3) % L.n;
                                x.host_rows(l, (int) e, st, &up, &dn);
                                const std::vector<uint8_t>& w = one[(size_t) l][e];
                                bad += std::memcmp(up, w.data(), L.up_e) != 0 ||
                                       std::memcmp(dn, w.data() + L.up_e, L.down_e) != 0;
                            }
                    });
                for (std::thread& t : th) t.join();
                CHECK(bad == 0 && x.stats().lane_file == files + 8 * 40 * nl, "the file tier from 8 threads: %d wrong", (int) bad);
            }
            delete m;
            // the layer split + the residency: each card its blocks' cache
            NcPlacement p4;
            CHECK(place(costs, row_plan(NcLayout::layer_split, {0, 1, 2, 3}), mangonel(), NcPlaceOpts{}, &p4).empty(),
                  "4-card placement");
            ResidencyOpts r4;
            r4.vram_experts = 4;
            res_run(r4, &p4, true, "4 cards x 4 VRAM experts", &m);
            int cards = 0;
            for (int d = 0; d < 4; ++d) cards += m->experts()->resident(d) > 0;
            CHECK(cards >= 2, "the caches on their blocks' cards (%d cards)", cards);
            delete m;
        }

        // ---- the shared RAM store against the host's book (SAGUARO_NC_EXPERT_TIER=1; else this family's own copies):
        // its bytes are in the ledger, it takes no more than is free, and what it gave comes back after the calm
        if (expert_tier_on()) {
            namespace sx = saguaro::experts;
            namespace smem = saguaro::mem;
            struct Notes final : smem::Backend {
                smem::BackendError alloc_device(int, size_t, void**) override { return smem::BackendError::unsupported; }
                smem::BackendError free_device(void*) override { return smem::BackendError::unsupported; }
                smem::BackendError alloc_host(size_t, bool, void**) override { return smem::BackendError::unsupported; }
                smem::BackendError free_host(void*) override { return smem::BackendError::unsupported; }
                smem::BackendError register_host(void*, size_t) override { return smem::BackendError::unsupported; }
                smem::BackendError unregister_host(void*) override { return smem::BackendError::unsupported; }
                smem::BackendError mem_get_info(int, size_t*, size_t*) override { return smem::BackendError::unsupported; }
                const char* name() const override { return "notes"; }
            } notes;
            smem::Ledger books(notes);
            std::atomic<uint64_t> free_ram{1ull << 40};
            smem::HostBook book{&books, [&] { return free_ram.load(); }, {}};
            sm::Model::BindInput bi;
            bi.ram = &book;
            NcOptions o;
            o.residency = true;
            o.res.vram_experts = 8;
            o.res.ram_pace.calm = std::chrono::milliseconds(60);
            uint64_t whole = 0, cache = 0;
            {
                NcModel m(cfg, o);
                CHECK(m.bind(bi).ok, "host book: bind");
                NcExperts& X = *m.experts();
                whole = X.ram_bytes();
                cache = X.tier()->files().bytes();
                auto noted = [&] { return smem::host_bytes(books, smem::Owner::experts); };
                CHECK(whole > 0 && noted() == whole, "the store's bytes are in the ledger (%llu of %llu)",
                      (unsigned long long) noted(), (unsigned long long) whole);
                CHECK(smem::host_bytes(books, smem::Owner::pinned_staging) == X.tier()->files().bytes(), "and the read cache's");
                const uint64_t gave = m.give_ram(whole / 2);
                CHECK(gave >= whole / 2 && noted() == whole - gave && X.ram_bytes() == whole - gave, "a give-way leaves the ledger");
                m.quiet();
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                CHECK(X.ram_bytes() == whole - gave, "nothing comes back before the calm");
                for (int i = 0; i < 500 && X.ram_bytes() < whole; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
                CHECK(X.ram_bytes() == whole && noted() == whole, "a quiet point brings back what was given");
                CHECK(same(script(m, tok, "after the RAM came back"), ref), "the same logits");
            }
            CHECK(smem::host_bytes(books, smem::Owner::experts) == 0, "the ledger is empty again");
            {   // room for the read cache and half the store, less than the margin: nothing of it is loaded, all runs from the drive
                free_ram = cache + whole / 2;
                NcModel m(cfg, o);
                CHECK(m.bind(bi).ok && m.experts()->tier(), "little RAM: bind");
                CHECK(m.experts()->ram_bytes() == 0, "little RAM: %zu of %llu bytes loaded", m.experts()->ram_bytes(),
                      (unsigned long long) whole);
                CHECK(same(script(m, tok, "little RAM for the store"), ref), "little RAM: the same logits");
            }
            {   // none: no store and no read cache, the pack's own rows
                free_ram = 0;
                NcModel m(cfg, o);
                CHECK(m.bind(bi).ok && !m.experts()->tier(), "no RAM: bind");
                CHECK(same(script(m, tok, "no RAM for the store"), ref), "no RAM: the same logits");
            }
            free_ram = 1ull << 40;
            if (expert_file_slots() <= 8) {   // (NEMOCHONK_LANE_THREADS=2: few enough slots to hold them all)
                o.res.ram_experts = 0;
                NcModel m(cfg, o);
                CHECK(m.bind(bi).ok, "every slot of the lane's in use: bind");
                NcExperts& X = *m.experts();
                std::vector<sx::Batch> held((size_t) (2 * (lane_threads() + 1)));
                std::string err;
                for (size_t i = 0; i < held.size(); ++i) {
                    const int32_t id = (int32_t) (X.layer(1).n - 1 - i);
                    CHECK(X.tier()->acquire(1, &id, 1, held[i], err), "hold: %s", err.c_str());
                }
                const int32_t hot[3] = {11, 12, 13};
                for (int i = 0; i < 9; ++i) X.note_use(2, hot, 3);
                const auto s0 = X.tier()->stats();
                const int swaps = X.refill();
                const auto s1 = X.tier()->stats();
                CHECK(swaps == 3 && s1.reads + s1.cache_hits == s0.reads + s0.cache_hits + 3,
                      "a card's refill has a slot of its own (%d swaps, %llu reads)", swaps, (unsigned long long) (s1.reads - s0.reads));
            }
        }

        // ---- nc-read-ram-142 step 4: partial streaming past a small stream cap - a 160-token read
        // (one pass, T >= kStreamMinRows) with 8 VRAM experts and a cap of 4: every MoE layer has
        // more distinct misses than the cap, so the switch-off arm streams nothing and the lane
        // runs all of them, while the switch-on arm streams the cap and lanes the rest - the same
        // logits bit for bit either way
        {
            std::vector<int32_t> longtok;
            for (int r = 0; r < 4; ++r) longtok.insert(longtok.end(), tok.begin(), tok.end());
            auto read_long = [&](NcModel& m, std::vector<float>& lg) {
                PartArena a;
                a.alloc(m.layout(), 256, m.part_devs());
                return m.prefill_logits(at(a, 1, 0), std::span<const int32_t>(longtok), lg);
            };
            std::vector<float> blg;
            {
                NcModel base(cfg);
                CHECK(base.bind({}).ok, "partial-stream base: bind");
                const sm::Status rst = read_long(base, blg);
                CHECK(rst.ok && !blg.empty(), "partial-stream base: the long read: %s", rst.message.c_str());
            }
            ResidencyOpts ro;
            ro.vram_experts = 8;
            ro.stream_cap = 4;
            NcOptions o;
            o.residency = true;
            o.res = ro;
            NcModel m(cfg, o);
            CHECK(m.bind({}).ok, "partial-stream: bind");
            std::vector<float> lg;
            const sm::Status rst = read_long(m, lg);
            CHECK(rst.ok, "partial-stream: the long read: %s", rst.message.c_str());
            CHECK(lg == blg, "partial-stream: the all-VRAM long-read logits bit for bit");
            const bool on = [] {
                const char* e = std::getenv("NEMOCHONK_STREAM_PARTIAL");
                return e && std::atoi(e) != 0;
            }();
            if (on) {
                CHECK(m.experts()->stats().stream_copies > 0 && m.experts()->stats().stream_partial > 0,
                      "partial-stream on: copies %llu, partial layers %llu",
                      (unsigned long long) m.experts()->stats().stream_copies,
                      (unsigned long long) m.experts()->stats().stream_partial);
                CHECK(m.experts()->stats().lane_ram > 0, "partial-stream on: the lane ran the rest");
            } else {
                CHECK(m.experts()->stats().stream_copies == 0 && m.experts()->stats().stream_partial == 0,
                      "partial-stream off: no streamed copies past the cap");
            }
        }

        // ---- N1.4: the DSA K/V host tier - decode reads the picks' rows from the host region, bit for bit the
        // all-VRAM part's; windows 8 / 12 / 24 cells; growth to a 1M-cell reserve that costs only the rows written;
        // park / restore into another window
        {
            NcModel m(cfg);
            CHECK(m.bind({}).ok, "host tier: bind");
            const TierOut base = tier_script(m, tok, 0, 0, "all-VRAM chunked");
            const size_t kvr = m.layout().kv_row();
            for (int64_t w : {12, 16, 24}) {
                char tag[64];
                std::snprintf(tag, sizeof tag, "host tier, window %lld", (long long) w);
                const TierOut r = tier_script(m, tok, w, 0, tag);
                CHECK(r.lg == base.lg, "%s: the all-VRAM logits bit for bit", tag);
                CHECK(r.split > 0, "%s: rows went to the host (split %lld)", tag, (long long) r.split);
                CHECK(r.touched > 0 && r.touched <= 4 * ((size_t) r.split * kvr + (2u << 20)),
                      "%s: the 1M-cell reserve holds %zu resident bytes (the rows written, a huge page a part at most)", tag, r.touched);
                CHECK(r.key_cells % 16 == 0 && r.key_cells >= (int64_t) tok.size() - 2 && r.key_cells < (1 << 20),
                      "%s: the keys grew to %lld cells", tag, (long long) r.key_cells);
                std::printf("%s: split %lld, host resident %zu B of a %zu B reserve, keys %lld cells\n", tag,
                            (long long) r.split, r.touched, (size_t) (1 << 20) * kvr, (long long) r.key_cells);
            }
            const TierOut pk = tier_script(m, tok, 12, 24, "park w12 -> restore w24");
            CHECK(pk.lg == base.lg, "park / restore into another window: the same logits");
            const TierOut pk2 = tier_script(m, tok, 0, 12, "park all-VRAM -> restore w12");
            CHECK(pk2.lg == base.lg, "park all-VRAM, restore tiered: the same logits");
            // the layer split + the host tier + the residency together
            {
                NcPlacement p4;
                CHECK(place(costs, row_plan(NcLayout::layer_split, {0, 1, 2, 3}), mangonel(), NcPlaceOpts{}, &p4).empty(),
                      "4-card placement");
                NcOptions o;
                o.residency = true;
                o.res.vram_experts = 4;
                NcModel m4(cfg, o, &p4);
                CHECK(m4.bind({}).ok, "4 cards + tiers: bind");
                const TierOut r4 = tier_script(m4, tok, 12, 16, "4 cards, host tier w12, park -> w16, residency");
                CHECK(r4.lg == base.lg, "4 cards + host tier + residency + park: the single-card all-VRAM logits");
            }
            // a key part in the host tier is refused (Ken Q7: the index keys stay in VRAM)
            PartArena a;
            a.alloc_tiered(m.layout(), 8, 64, 16, m.part_devs());
            std::vector<sm::PartView> pv(a.kv().parts.begin(), a.kv().parts.end());
            for (size_t i = 0; i < pv.size(); ++i)
                if (m.layout().parts[i].kind == PartKind::index_keys) {
                    pv[i].split = 1;
                    pv[i].host = pv[0].host;
                    break;
                }
            sm::SeqView sv;
            sv.conv = 5;
            sv.kv = sm::KvView{std::span<const sm::PartView>(pv)};
            std::vector<float> lg;
            const sm::Status sk = m.prefill_logits(sv, std::span<const int32_t>(tok.data(), 2), lg);
            CHECK(!sk.ok && sk.message.find("host tier") != std::string::npos, "keys in the host tier refused: %s",
                  sk.message.c_str());
        }

        // ---- H1: expert parallel on a P2P pair (cards 0, 1), every expert resident; a give-way on card 1 turns EP
        // off for the pair (the far card's misses would never run), the greedy stays the single card's; take_back
        // regrows the pool and turns EP back on, every expert resident again
        {
            NcPlacement p;
            CHECK(place(costs, row_plan(NcLayout::layer_split, {0, 1}), mangonel(), NcPlaceOpts{}, &p).empty() &&
                      p.n() == 2 && p.stages[0].handoff == ex::CommKind::Peer,
                  "2 cards over P2P");
            NcOptions o;
            o.residency = true;
            NcModel m(cfg, o, &p);
            CHECK(m.bind({}).ok, "EP: bind");
            NcExperts& X = *m.experts();
            auto n_ep = [&] {
                int n = 0;
                for (size_t li = 0; li < X.n_layers(); ++li) n += X.ep((int) li);
                return n;
            };
            auto all_in = [&] {
                bool all = true;
                for (size_t li = 0; li < X.n_layers(); ++li) all &= X.layer_resident((int) li);
                return all;
            };
            CHECK(n_ep() > 0 && all_in(), "EP on at bind, every expert resident (%d EP layers)", n_ep());
            CHECK(X.cacheable(0) == X.resident(0) && X.cacheable(1) == X.resident(1),
                  "cacheable counts the pool's experts, the partner's share too: %lld/%lld, %lld/%lld",
                  (long long) X.cacheable(0), (long long) X.resident(0), (long long) X.cacheable(1),
                  (long long) X.resident(1));
            CHECK(same(script(m, tok, "EP"), ref), "EP: the single-card logits");
            const uint64_t up0 = X.stats().uploads;
            auto homes = [&] {
                std::vector<int> v;
                for (size_t li = 0; li < X.n_layers(); ++li)
                    for (size_t e = 0; e < X.layer((int) li).n; ++e) v.push_back(X.dev_of((int) li, (int) e));
                return v;
            };
            const std::vector<int> home = homes();
            const uint64_t gave = m.give_way(1, X.slot_bytes(1));
            CHECK(gave > 0, "card 1 gave a chunk");
            CHECK(X.stats().uploads == up0, "the give-way copies no expert (%llu uploads inside it)",
                  (unsigned long long) (X.stats().uploads - up0));
            CHECK(n_ep() == 0, "a give-way on a card of the pair turns EP off (%d EP layers left)", n_ep());
            for (size_t li = 0; li < X.n_layers(); ++li)
                for (size_t e = 0; e < X.layer((int) li).n; ++e)
                    CHECK(X.dev_of((int) li, (int) e) == X.layer((int) li).dev, "layer %zu expert %zu back to its owner", li, e);
            CHECK(same(script(m, tok, "EP given way"), ref), "after the give-way: the single-card logits");
            CHECK(m.refill_experts() > 0 && X.stats().uploads > up0, "quiet()'s refill fills the owners' slots");
            CHECK(same(script(m, tok, "EP given way, refilled"), ref), "after the refill: the single-card logits");
            const uint64_t took = m.take_back(1, gave + (64ull << 20));
            for (int i = 0; i < 64 && m.refill_experts() > 0; ++i) {}
            CHECK(took > 0 && n_ep() > 0 && all_in(), "take_back: EP on again, every expert resident (%d EP layers)", n_ep());
            CHECK(homes() == home, "take_back: the load's split, not one by the use counted meanwhile");
            CHECK(same(script(m, tok, "EP taken back"), ref), "after take_back: the single-card logits");
        }

        // ---- H1 with SAGUARO_NC_EP_PER_LAYER=1: the same give/take-back through NcModel, switch ON.  The
        // tiny fixture's one 32-slot chunk holds every card-1 expert, so the chunk touches all 3 layers
        // here (per-layer vs whole-pair discrimination is the synthetic NcExperts block below); what this
        // pins is the switch-ON path itself - give_vram's touched-layers loop and ep_on_per_layer's set
        // check run through NcModel, and the logits are bit for bit the single-card reference after both
        // moves.  Recorded step: capture is gated off on gpu::fake (can_capture false), so no step is ever
        // recorded to replay stale; the scripts above run eagerly through the moved placement, and
        // give_way / take_back still drop the whole graph cache (the invalidations count) - safely, never
        // a stale replay
        {
#if defined(_WIN32)
            _putenv_s("SAGUARO_NC_EP_PER_LAYER", "1");
#else
            setenv("SAGUARO_NC_EP_PER_LAYER", "1", 1);
#endif
            NcPlacement p;
            CHECK(place(costs, row_plan(NcLayout::layer_split, {0, 1}), mangonel(), NcPlaceOpts{}, &p).empty() &&
                      p.n() == 2 && p.stages[0].handoff == ex::CommKind::Peer,
                  "EP per-layer: 2 cards over P2P");
            NcOptions o;
            o.residency = true;
            NcModel m(cfg, o, &p);
            CHECK(m.bind({}).ok, "EP per-layer: bind");
            NcExperts& X = *m.experts();
            CHECK(X.ep_per_layer(), "EP per-layer: the switch was read at build");
            auto n_ep = [&] {
                int n = 0;
                for (size_t li = 0; li < X.n_layers(); ++li) n += X.ep((int) li);
                return n;
            };
            auto all_in = [&] {
                bool all = true;
                for (size_t li = 0; li < X.n_layers(); ++li) all &= X.layer_resident((int) li);
                return all;
            };
            auto homes = [&] {
                std::vector<int> v;
                for (size_t li = 0; li < X.n_layers(); ++li)
                    for (size_t e = 0; e < X.layer((int) li).n; ++e) v.push_back(X.dev_of((int) li, (int) e));
                return v;
            };
            CHECK(!m.can_capture(1, 1), "EP per-layer: capture gated off, no recorded step to go stale");
            CHECK(n_ep() > 0 && all_in(), "EP per-layer: EP on at bind, every expert resident (%d EP layers)", n_ep());
            CHECK(same(script(m, tok, "EP per-layer"), ref), "EP per-layer: the single-card logits");
            const std::vector<int> home = homes();
            const uint64_t up0 = X.stats().uploads;
            const uint64_t inv0 = m.graph_invalidations();
            const uint64_t gave = m.give_way(1, X.slot_bytes(1));
            CHECK(gave > 0, "EP per-layer: card 1 gave a chunk");
            CHECK(X.stats().uploads == up0, "EP per-layer: the give-way copies no expert (%llu uploads inside it)",
                  (unsigned long long) (X.stats().uploads - up0));
            CHECK(n_ep() == 0, "EP per-layer: the one chunk touches every layer, EP off (%d EP layers left)", n_ep());
            for (size_t li = 0; li < X.n_layers(); ++li)
                for (size_t e = 0; e < X.layer((int) li).n; ++e)
                    CHECK(X.dev_of((int) li, (int) e) == X.layer((int) li).dev, "EP per-layer: layer %zu expert %zu back to its owner", li, e);
            CHECK(m.graph_invalidations() > inv0, "EP per-layer: give_way dropped the whole graph cache");
            CHECK(same(script(m, tok, "EP per-layer given way"), ref), "EP per-layer, after the give-way: the single-card logits");
            CHECK(m.refill_experts() > 0 && X.stats().uploads > up0, "EP per-layer: quiet()'s refill fills the owners' slots");
            CHECK(same(script(m, tok, "EP per-layer given way, refilled"), ref), "EP per-layer, after the refill: the single-card logits");
            const uint64_t inv1 = m.graph_invalidations();
            const uint64_t took = m.take_back(1, gave + (64ull << 20));
            for (int i = 0; i < 64 && m.refill_experts() > 0; ++i) {}
            CHECK(m.graph_invalidations() > inv1, "EP per-layer: take_back dropped the whole graph cache");
            CHECK(took > 0 && n_ep() > 0 && all_in(), "EP per-layer: take_back: EP on again, every expert resident (%d EP layers)", n_ep());
            CHECK(homes() == home, "EP per-layer: take_back: the load's split, not one by the use counted meanwhile");
            CHECK(same(script(m, tok, "EP per-layer taken back"), ref), "EP per-layer, after take_back: the single-card logits");
#if defined(_WIN32)
            _putenv_s("SAGUARO_NC_EP_PER_LAYER", "");
#else
            unsetenv("SAGUARO_NC_EP_PER_LAYER");
#endif
        }

        // ---- per-layer EP (ELASTIC-HOST-PLAN §4, step 5), at NcExperts over gpu::fake: the tiny
        // fixture has only 3 MoE layers, so one 32-slot chunk touches all of them there; 32 synthetic
        // layers (4 experts each, half on the far card) give a chunk that touches some layers only.
        // SAGUARO_NC_EP_PER_LAYER=1: the given chunk turns EP off only for the layers it evicted - the
        // rest keep their partner and their homes; the chunk comes back and every layer is paired
        // again, on the load's by-number split.  Logits bit for bit through NcModel with the switch ON
        // is pinned by the H1 block above it (give/take-back, switch on); this block pins which
        // layers go off and come back.  No recorded step is exercised here: capture is gated off on
        // gpu::fake, so NcModel::give_way / take_back drop the whole graph cache - safely, never a
        // stale replay (that block pins the drop's count); keeping an untouched layer's graph is
        // step 6's scoped invalidation (graph_fake_test pins the drop)
        {
#if defined(_WIN32)
            _putenv_s("SAGUARO_NC_EP_PER_LAYER", "1");
#else
            setenv("SAGUARO_NC_EP_PER_LAYER", "1", 1);
#endif
            constexpr int kLayers = 32, kN = 4, kE = 64;   // 64 B up + 64 B down per expert
            std::vector<std::vector<uint8_t>> ups((size_t) kLayers, std::vector<uint8_t>((size_t) kN * kE)),
                                               dns((size_t) kLayers, std::vector<uint8_t>((size_t) kN * kE));
            for (int li = 0; li < kLayers; ++li)
                for (int e = 0; e < kN; ++e) {
                    ups[(size_t) li][(size_t) e * kE + 1] = (uint8_t) (li + 1);
                    dns[(size_t) li][(size_t) e * kE + 1] = (uint8_t) (li + 1);
                }
            NcExperts X;
            for (int li = 0; li < kLayers; ++li) {
                NcExperts::Layer L;
                L.block = li, L.dev = li % 2, L.n = (size_t) kN, L.up_e = (size_t) kE, L.down_e = (size_t) kE;
                L.map_up = ups[(size_t) li].data(), L.map_down = dns[(size_t) li].data();
                L.far_dev = 1 - L.dev;
                X.add_layer(L);
            }
            ResidencyOpts ro;
            ro.vram_experts = -1, ro.ram_experts = 0;
            X.build(ro, "");
            auto n_ep = [&] {
                int n = 0;
                for (size_t li = 0; li < X.n_layers(); ++li) n += X.ep((int) li);
                return n;
            };
            auto all_in = [&] {
                bool all = true;
                for (size_t li = 0; li < X.n_layers(); ++li) all &= X.layer_resident((int) li);
                return all;
            };
            auto homes = [&] {
                std::vector<int> v;
                for (size_t li = 0; li < X.n_layers(); ++li)
                    for (size_t e = 0; e < X.layer((int) li).n; ++e) v.push_back(X.dev_of((int) li, (int) e));
                return v;
            };
            CHECK(X.n_layers() == (size_t) kLayers && n_ep() == kLayers && all_in() && X.all_resident(),
                  "EP per layer: %d EP layers, every expert resident at build", kLayers);
            CHECK(X.live_slots(1) >= 2 * kExpertChunk, "EP per layer: card 1 has two chunks to give from (%lld slots)",
                  (long long) X.live_slots(1));
            const std::vector<int> home = homes();
            const size_t gave = X.give_vram(1, X.slot_bytes(1));   // exactly one 32-slot chunk
            CHECK(gave == X.slot_bytes(1) * (size_t) kExpertChunk, "EP per layer: one chunk given (%zu bytes)", gave);
            CHECK(n_ep() > 0 && n_ep() < kLayers,
                  "EP per layer: one chunk turns off only the layers it touched (%d of %d EP layers left)", n_ep(), kLayers);
            size_t hi = 0;
            for (size_t li = 0; li < X.n_layers(); ++li) {
                if (X.ep((int) li))   // kept EP: every expert keeps its card, far experts included
                    for (size_t e = 0; e < X.layer((int) li).n; ++e)
                        CHECK(X.dev_of((int) li, (int) e) == home[hi + e],
                              "EP per layer: untouched layer %zu expert %zu keeps its partner", li, e);
                else   // off: every expert back to its owner (the far ones evicted, the rest resident there)
                    for (size_t e = 0; e < X.layer((int) li).n; ++e)
                        CHECK(X.dev_of((int) li, (int) e) == X.layer((int) li).dev,
                              "EP per layer: layer %zu expert %zu back to its owner", li, e);
                hi += X.layer((int) li).n;
            }
            // the given chunk back: ep_on_per_layer brings the off layers back as soon as their
            // by-number split fits the slots allocated now (no layer comes back short of resident)
            const size_t took = X.take_vram(1, gave);
            CHECK(took == gave, "EP per layer: the chunk came back (%zu bytes)", took);
            CHECK(X.refill() >= 0, "EP per layer: refill runs after the take-back");
            CHECK(n_ep() == kLayers && all_in(),
                  "EP per layer: every layer re-paired, every expert resident (%d of %d)", n_ep(), kLayers);
            CHECK(homes() == home, "EP per layer: the load's split, by number (speed2), not by use");
#if defined(_WIN32)
            _putenv_s("SAGUARO_NC_EP_PER_LAYER", "");
#else
            unsetenv("SAGUARO_NC_EP_PER_LAYER");
#endif
        }

        // ---- DS4_EP's share (PLAN-nc-speed-ep part 3): NEMOCHONK_EP_SHARE caps the partner's pool - at
        // 0.25 the far card holds a quarter of each EP layer's experts, by number (nc_ep.hpp's
        // ep_select_pool), and the combine is still the single card's
        // logits (the far's rows land where the owner's table has none, exactly once)
        {
#if defined(_WIN32)
            _putenv_s("NEMOCHONK_EP_SHARE", "0.25");
#else
            setenv("NEMOCHONK_EP_SHARE", "0.25", 1);
#endif
            NcPlacement p;
            CHECK(place(costs, row_plan(NcLayout::layer_split, {0, 1}), mangonel(), NcPlaceOpts{}, &p).empty() &&
                      p.n() == 2,
                  "EP share: placement");
            NcOptions o;
            o.residency = true;
            NcModel m(cfg, o, &p);
            CHECK(m.bind({}).ok, "EP share: bind");
            NcExperts& X = *m.experts();
            CHECK(X.ep_share() > 0.249 && X.ep_share() < 0.251, "the share read: %f", X.ep_share());
            int checked = 0;
            for (size_t li = 0; li < X.n_layers(); ++li) {
                if (!X.ep((int) li)) continue;
                const NcExperts::Layer& L = X.layer((int) li);
                int far_count = 0;
                for (size_t e = 0; e < L.n; ++e) far_count += X.dev_of((int) li, (int) e) == L.far_dev;
                CHECK(far_count == (int) (L.n / 4), "layer %zu: the far card holds %d of %zu (the share's quarter)", li,
                      far_count, L.n);
                ++checked;
            }
            CHECK(checked > 0, "the share's pool checked on %d layers", checked);
            CHECK(same(script(m, tok, "EP share 0.25"), ref), "EP share: the single-card logits");
#if defined(_WIN32)
            _putenv_s("NEMOCHONK_EP_SHARE", "");
#else
            unsetenv("NEMOCHONK_EP_SHARE");
#endif
        }

        // ---- PLAN-nc-speed-ep's runtime walk: tp-stages binds, runs, and answers greedy-identical to the
        // single card's (the plan's headline's first arm).  The group's reduce moves the bits at rounding
        // level and the tiny fixture's MoE / DSA picks are discrete - a near-tie pick flips on that noise and
        // the walk amplifies it - so the logits are pinned by their argmaxes and the drafted tokens, and the
        // worst logit drift is reported
        {
            NcPlacement p;
            CHECK(place(costs, row_plan(NcLayout::tp_stages, {0, 1, 2, 3}), mangonel(), NcPlaceOpts{}, &p).empty() &&
                      p.n() == 2 && p.stages[0].n_members() == 2,
                  "tp-stages: the placement books two TP2 pair stages");
            NcOptions o;
            NcModel m(cfg, o, &p);
            CHECK(m.bind({}).ok, "tp-stages: bind");
            // books vs bound: every member's card holds its cut's weights + the member's scratch, and the
            // members' weights add up to the model's (the booking's member share, nc_place.hpp's ceil, is the
            // upper bound the cut lands under)
            const std::vector<uint64_t> sw = m.stage_weight_bytes();
            uint64_t sum = 0;
            int rt = 0;
            for (const NcStage& st : m.placement().stages)
                for (int r = 0; r < st.n_members(); ++r, ++rt) {
                    CHECK(sw[(size_t) rt] > 0, "tp-stages: member %d.%d holds weights", rt, r);
                    CHECK(used(st.member_dev(r)) >= sw[(size_t) rt] + m.stage_scratch_bytes(rt),
                          "tp-stages: card %d holds member %d.%d's weights + scratch", st.member_dev(r), rt, r);
                    sum += sw[(size_t) rt];
                }
            CHECK(sum == m.weight_device_bytes(), "tp-stages: the members' weights add up");
            const Out o2 = script(m, tok, "tp-stages");
            CHECK(m.handoff_bytes() > 0, "tp-stages: the hand-offs carried the streams");
            double worst = 0;
            const bool g = greedy(o2, ref, (int) m.geo().V, &worst);
            std::fprintf(stderr, "  tp-stages: greedy-identical %s, worst logit drift %.3g\n", g ? "yes" : "NO",
                         worst);
            CHECK(g, "tp-stages: greedy-identical to the single card's (drafted tokens included)");
            // EP within a group (PLAN-nc-speed-ep's headline's MoE half): under the residency the group's
            // members hold their halves of each MoE layer's routed experts by nc_ep.hpp's pool pick - the
            // group's rank 1 the far card, rank 0 the owner - and both compute their picks at once with
            // one in-pair combine (ops::ep_merge's order-independent merge), so the MoE blocks light both
            // cards of the pair.  The combine adds no drift of its own (the far card computes the same
            // expert rows the owner would have), so the run answers greedy-identical like the arm above
            {
                NcOptions eo;
                eo.residency = true;
                NcModel me(cfg, eo, &p);
                CHECK(me.bind({}).ok, "tp-stages EP: bind");
                NcExperts& X = *me.experts();
                int n_ep = 0;
                for (size_t li = 0; li < X.n_layers(); ++li) {
                    const NcExperts::Layer& EL = X.layer((int) li);
                    const int sb = me.placement().stage_of_block(EL.block);
                    CHECK(sb >= 0 && me.placement().stages[(size_t) sb].n_members() == 2,
                          "tp-stages EP: layer %zu (block %d) on a pair stage", li, EL.block);
                    CHECK(X.ep((int) li), "tp-stages EP: layer %zu (block %d) runs EP within its group", li,
                          EL.block);
                    CHECK(EL.dev == me.placement().stages[(size_t) sb].member_dev(0) &&
                              EL.far_dev == me.placement().stages[(size_t) sb].member_dev(1),
                          "tp-stages EP: layer %zu owned by rank 0's card %d, the far is rank 1's %d", li,
                          EL.dev, EL.far_dev);
                    int nfar = 0;
                    for (size_t e = 0; e < EL.n; ++e) nfar += X.dev_of((int) li, (int) e) == EL.far_dev;
                    // the pool pick's share (NEMOCHONK_EP_SHARE's default 0.5, nc_ep.hpp): no profile,
                    // the heats equal, the greedy takes the first half of the layer's experts
                    CHECK(nfar == (int) (EL.n / 2) && nfar > 0,
                          "tp-stages EP: layer %zu splits its %zu experts (%d on the far card)", li, EL.n,
                          nfar);
                    ++n_ep;
                }
                CHECK(n_ep > 0, "tp-stages EP: the group's MoE layers run EP");
                for (int d = 0; d < 4; ++d)
                    CHECK(X.resident(d) > 0, "tp-stages EP: card %d holds routed experts (the MoE blocks light it)",
                          d);
                const Out o3 = script(me, tok, "tp-stages EP");
                double worst2 = 0;
                const bool g2 = greedy(o3, ref, (int) me.geo().V, &worst2);
                std::fprintf(stderr, "  tp-stages EP: greedy-identical %s, worst logit drift %.3g\n",
                             g2 ? "yes" : "NO", worst2);
                CHECK(g2, "tp-stages EP: greedy-identical to the single card's (drafted tokens included)");
            }
        }

        // ---- a step past the planned scratch is refused, never grown
        {
            NcOptions o;
            o.max_rows = 1;
            NcModel m(cfg, o);
            CHECK(m.bind({}).ok, "max_rows 1: bind");
            PartArena a, b;
            a.alloc(m.layout(), 64, m.part_devs());
            b.alloc(m.layout(), 64, m.part_devs());
            std::vector<float> lg;
            const sm::Status s1 = step(m, {at(a, 1, 0), at(b, 2, 0)}, {tok[0], tok[1]}, 1, lg);
            CHECK(!s1.ok && s1.message.find("scratch") != std::string::npos, "two rows past a 1-row plan: %s",
                  s1.message.c_str());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception %s\n", e.what());
        ++g_fail;
    }
    std::printf("nemochonk_model_place_fake_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
