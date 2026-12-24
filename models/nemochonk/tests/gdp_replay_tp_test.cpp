// models/nemochonk/tests/gdp_replay_tp_test.cpp - PLAN-rc2-merge-review item 1's pin: the verify rollback's
// replay arm against the snapshot arm's under a TP group (the rewind in begin()'s merge resolution reads the
// member's staged inputs with the member's shapes - gs.h /= L.tp - the fault the rewind had before the merge
// fix used the whole layer's heads there).  gdp_replay_test pins the identity on one card; the tp-stages
// sub-run of model_place_fake_test runs the same flow but pins only greedy-identity.  Here the two arms run
// the SAME tp-stages placement on gpu::fake's cards, so every call's logits and every state part's bytes
// (the windows' own and nc_meta's mode field excepted, as in gdp_replay_test) must be equal bit for bit -
// a rewind that staged or read with the whole layer's heads would desync the arms at the first rollback.
#include "nemochonk/model/nc_model.hpp"
#include "nemochonk/ref/fixture.hpp"

#include "gpu_fake.hpp"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace nemochonk::model;
namespace sm = saguaro::model;
namespace fake = maya::gpu::fake;
namespace ex = saguaro::exec;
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

static bool bits_equal(const void* a, const void* b, size_t bytes) {
    return bytes == 0 || std::memcmp(a, b, bytes) == 0;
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

// every part's bytes equal, the windows' own (they hold the mode's record) and nc_meta's mode field
// (Meta::rollback) excepted - gdp_replay_test's parts_equal
static bool parts_equal(const StateLayout& L, const std::vector<std::vector<uint8_t>>& a,
                        const std::vector<std::vector<uint8_t>>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        const PartDesc& d = L.parts[i];
        if (d.kind == PartKind::gdp_window) continue;
        if (a[i].size() != b[i].size()) return false;
        if (d.kind == PartKind::meta) {
            std::vector<uint8_t> x = a[i], y = b[i];
            const size_t off = offsetof(Meta, rollback);
            std::memset(x.data() + off, 0, sizeof(int32_t));
            std::memset(y.data() + off, 0, sizeof(int32_t));
            if (x != y) return false;
            continue;
        }
        if (a[i] != b[i]) return false;
    }
    return true;
}

struct Rec {
    std::string what;
    std::vector<float> lg;
    std::vector<std::vector<uint8_t>> parts;
};

// one arm's scripted conversation: prefill, a 3-wide verify, a rollback into the window's middle, a 2-wide
// verify, a full reject at the new window's boundary, token-by-token to the end.  Every call recorded.
struct Arm {
    NcModel& m;
    PartArena arena;
    std::vector<Rec> recs;
    int rollbacks = 0;

    explicit Arm(NcModel& model) : m(model) { arena.alloc(m.layout(), 64, m.part_devs()); }

    sm::SeqView at(int64_t pos) const {
        sm::SeqView v;
        v.conv = 1;
        v.pos = pos;
        v.kv = arena.kv();
        return v;
    }

    void record(const std::string& what, const std::vector<float>& lg) {
        Rec r;
        r.what = what;
        r.lg = lg;
        r.parts = arena.save();
        recs.push_back(std::move(r));
    }

    sm::Status verify(int64_t pos, const std::vector<int32_t>& toks, std::vector<float>& lg,
                      const std::string& tag) {
        const int V = (int) m.geo().V;
        lg.assign((size_t) toks.size() * V, 0.0f);
        sm::HandleSet hs;
        std::vector<sm::SeqView> rows{at(pos)};
        sm::Step s{std::span<const sm::SeqView>(rows), std::span<const int32_t>(toks),
                   sm::StepShape{1, (int) toks.size()}, sm::ScratchView{}, hs};
        sm::StepOut out;
        out.logits.rows = lg.data();
        out.logits.n_rows = 1;
        out.logits.width = (int) toks.size();
        out.logits.vocab = V;
        sm::Status st = m.decode(s, out);
        if (st.ok) record(tag, lg);
        return st;
    }

    void run(const std::vector<int32_t>& tok) {
        const int T = (int) tok.size(), P = T / 2;
        std::vector<float> lg;
        sm::Status st = m.prefill_logits(at(0), std::span<const int32_t>(tok.data(), (size_t) P), lg);
        CHECK(st.ok, "prefill: %s", st.message.c_str());
        if (!st.ok) return;
        record("prefill", lg);
        // a 3-wide verify at P, then a rollback into the window's middle (boundary 1)
        std::vector<int32_t> w3(tok.begin() + P, tok.begin() + P + 3);
        st = verify(P, w3, lg, "verify 3");
        CHECK(st.ok, "verify 3: %s", st.message.c_str());
        if (!st.ok) return;
        st = verify(P + 1, {tok[(size_t) (P + 1)]}, lg, "rollback mid");
        CHECK(st.ok, "rollback mid: %s", st.message.c_str());
        if (!st.ok) return;
        ++rollbacks;
        // a 2-wide verify at P + 2, then a full reject at the new window's boundary (0)
        std::vector<int32_t> w2(tok.begin() + P + 2, tok.begin() + P + 4);
        st = verify(P + 2, w2, lg, "verify 2");
        CHECK(st.ok, "verify 2: %s", st.message.c_str());
        if (!st.ok) return;
        st = verify(P + 2, {tok[(size_t) (P + 2)]}, lg, "rollback 0");
        CHECK(st.ok, "rollback 0: %s", st.message.c_str());
        if (!st.ok) return;
        ++rollbacks;
        // token-by-token to the end
        for (int t = P + 3; t < T; ++t) {
            st = verify(t, {tok[(size_t) t]}, lg, "decode");
            CHECK(st.ok, "decode %d: %s", t, st.message.c_str());
            if (!st.ok) return;
        }
    }
};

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

        NcPlacement p;
        CHECK(place(costs, row_plan(NcLayout::tp_stages, {0, 1, 2, 3}), mangonel(), NcPlaceOpts{}, &p).empty() &&
                  p.n() == 2 && p.stages[0].n_members() == 2,
              "tp-stages: the placement books two TP2 pair stages");

        NcOptions opt_replay;
        opt_replay.gdp_replay = true;   // the replay arm on (rc2: off by default - the rc1 snapshot path)
        opt_replay.kv_f32_ref = true;
        NcOptions opt_snapshot;
        opt_snapshot.kv_f32_ref = true;
        opt_snapshot.gdp_replay = false;
        NcModel mr(cfg, opt_replay, &p), ms(cfg, opt_snapshot, &p);
        sm::Status st = mr.bind({});
        CHECK(st.ok, "bind replay: %s", st.message.c_str());
        st = ms.bind({});
        CHECK(st.ok, "bind snapshot: %s", st.message.c_str());
        if (!st.ok || g_fail) return g_fail ? 1 : 0;
        CHECK(mr.gdp_replay_active(), "the replay arm did not engage (NEMOCHONK_GDP_ROLLBACK=snapshot in the env?)");
        CHECK(!ms.gdp_replay_active(), "the snapshot model runs the replay arm");
        CHECK(mr.layout().tp == 2, "the placement did not book TP2 (%d)", mr.layout().tp);

        Arm ar(mr), as(ms);
        ar.run(tok);
        as.run(tok);
        CHECK(ar.rollbacks == 2 && as.rollbacks == 2, "the arms rolled back %d / %d times", ar.rollbacks,
              as.rollbacks);
        CHECK(ar.recs.size() == as.recs.size(), "the arms made %zu / %zu calls", ar.recs.size(), as.recs.size());
        size_t bad = 0;
        for (size_t i = 0; i < std::min(ar.recs.size(), as.recs.size()); ++i) {
            const Rec& x = ar.recs[i];
            const Rec& y = as.recs[i];
            const bool same = x.what == y.what &&
                              bits_equal(x.lg.data(), y.lg.data(), x.lg.size() * sizeof(float)) &&
                              parts_equal(mr.layout(), x.parts, y.parts);
            ++g_checks;
            if (!same) {
                ++g_fail;
                ++bad;
                if (bad <= 3)
                    std::fprintf(stderr, "FAIL: call %zu (%s) differs between the arms\n", i, x.what.c_str());
            }
        }
        std::printf("tp-replay identity: %zu calls, %d rollbacks, %zu differing\n", ar.recs.size(), ar.rollbacks,
                    bad);
        std::printf("nemochonk_gdp_replay_tp_test: %d checks, %d failed\n", g_checks, g_fail);
        return g_fail ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception: %s\n", e.what());
        return 1;
    }
}
