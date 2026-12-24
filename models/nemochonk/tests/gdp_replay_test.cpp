// models/nemochonk/tests/gdp_replay_test.cpp - N2: the GDP verify rollback's replay arm against the snapshot
// arm's - the plan's unit test, the accepted state bit-identical on random inputs.
//
//   - the kernel's premise (random inputs, one LCG, no fixtures): a row replayed alone - rows = 1, over the
//     [q | k | v | decay | beta] the window's slots stage, in the window's position order - lands on the
//     batched pass's own state and readout bit for bit, over the family's geometry, a small one and r = 2
//     (gdp_test's grouped-vs-per-row identity, through the staged layout begin()'s replay reads)
//   - the Model's: two models over one tiny golden - the replay arm and the snapshot arm (NcOptions::gdp_replay)
//     - fed one scripted conversation flow: prefill, a two-conversation step at one depth with both rows
//     rolling back in the one call, a boundary sweep (every width 2-4 rolled back to every boundary, 0 = every
//     draft rejected), an LCG-scheduled verify/rollback phase and token-by-token decodes to the end.  Every
//     call's logits and every state part's bytes - the windows' own (they hold the mode's record) and nc_meta's
//     mode field excepted, by design - equal bit for bit between the arms
//   - the save / restore round trip under the replay arm: a window in flight at the save, the rollback into the
//     restored window, the rest decoded equal bit for bit to the uninterrupted conversation
//   - the mode refusal: a window read under the other mode is refused by name (a snapshot's state would misread
//     as staged inputs, and staged inputs as a snapshot), and the writing model still reads its own window
#include "nemochonk/kernels/gdp.hpp"
#include "nemochonk/model/nc_model.hpp"
#include "nemochonk/model/nc_state.hpp"
#include "nemochonk/ref/fixture.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace nemochonk::model;
using namespace nemochonk::ref;
namespace sm = saguaro::model;
namespace kernels = nemochonk::kernels;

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

// the family's LCG (mm_gemv_parity_device_test's shape)
static uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}
static float rf(uint32_t& s) { return ((float) (lcg(s) & 0xFFFFFFu) / 8388608.0f) - 1.0f; }

static bool bits_equal(const void* a, const void* b, size_t bytes) {
    return bytes == 0 || std::memcmp(a, b, bytes) == 0;
}

// --------------------------------------------------------------------------------- the kernel's premise
static void kernel_parity() {
    struct Shape {
        const char* tag;
        int64_t d, h, v, r;
    };
    const Shape shapes[] = {{"family", 128, 24, 64, 3}, {"small", 8, 2, 4, 3}, {"r2", 16, 3, 5, 2}};
    const int R = 3, w = 4;
    for (const Shape& sh : shapes) {
        const kernels::GdpShapes s{sh.d, sh.h, sh.v, sh.r, 4};
        const int64_t hd = s.h * s.d, rhd = s.r * hd, rhv = s.r * s.h * s.v, hv = s.h * s.v;
        const int64_t ge = kernels::gdp_state_elems(s);
        uint32_t st = 0x1234567u + (uint32_t) sh.d * 31u + (uint32_t) sh.r;
        // the batched pass: w positions, R rows at once, position-major (the window pass's own shape)
        std::vector<float> state0((size_t) R * ge), state((size_t) R * ge);
        std::vector<float> q((size_t) R * w * hd), k((size_t) R * w * rhd), v((size_t) R * w * rhv);
        std::vector<float> gg((size_t) R * w * s.h), beta((size_t) R * w * s.r * s.h);
        std::vector<float> o((size_t) R * w * hv), o2((size_t) w * hv);
        for (float& x : state0) x = rf(st);
        for (float& x : q) x = rf(st);
        for (float& x : k) x = rf(st);
        for (float& x : v) x = rf(st);
        for (float& x : gg) x = rf(st);
        for (float& x : beta) x = rf(st);
        // the staged layout the window's state slots hold: one position's [q | k | v | decay | beta] per row
        const int64_t stage = hd + rhd + rhv + s.h + s.r * s.h;
        std::vector<float> staged((size_t) R * w * stage);
        for (int ri = 0; ri < R; ++ri)
            for (int j = 0; j < w; ++j) {
                float* d = staged.data() + ((size_t) ri * w + j) * stage;
                const float* src = q.data() + (size_t) (j * R + ri) * hd;
                std::memcpy(d, src, (size_t) hd * 4);
                src = k.data() + (size_t) (j * R + ri) * rhd;
                std::memcpy(d + hd, src, (size_t) rhd * 4);
                src = v.data() + (size_t) (j * R + ri) * rhv;
                std::memcpy(d + hd + rhd, src, (size_t) rhv * 4);
                src = gg.data() + (size_t) (j * R + ri) * s.h;
                std::memcpy(d + hd + rhd + rhv, src, (size_t) s.h * 4);
                src = beta.data() + (size_t) (j * R + ri) * s.r * s.h;
                std::memcpy(d + hd + rhd + rhv + s.h, src, (size_t) s.r * s.h * 4);
            }
        state = state0;
        for (int j = 0; j < w; ++j)
            kernels::gdp_step(state.data(), q.data() + (size_t) j * R * hd, k.data() + (size_t) j * R * rhd,
                              v.data() + (size_t) j * R * rhv, gg.data() + (size_t) j * R * s.h,
                              beta.data() + (size_t) j * R * s.r * s.h, o.data() + (size_t) j * R * hv, s, R,
                              nullptr, 0, nullptr);
        // the replay: each row alone from the base state, over its staged inputs (begin()'s own call shape)
        for (int ri = 0; ri < R; ++ri) {
            std::vector<float> rs(state0.begin() + (size_t) ri * ge, state0.begin() + (size_t) (ri + 1) * ge);
            for (int j = 0; j < w; ++j) {
                const float* p = staged.data() + ((size_t) ri * w + j) * stage;
                kernels::gdp_step(rs.data(), p, p + hd, p + hd + rhd, p + hd + rhd + rhv, p + hd + rhd + rhv + s.h,
                                  o2.data() + (size_t) j * hv, s, 1, nullptr, 0, nullptr);
            }
            CHECK(bits_equal(state.data() + (size_t) ri * ge, rs.data(), (size_t) ge * 4),
                  "%s: row %d's replayed state != the batched pass's", sh.tag, ri);
            for (int j = 0; j < w; ++j)
                CHECK(bits_equal(o.data() + (size_t) (j * R + ri) * hv, o2.data() + (size_t) j * hv, (size_t) hv * 4),
                      "%s: row %d position %d's replayed readout != the batched pass's", sh.tag, ri, j);
        }
    }
}

// --------------------------------------------------------------------------------- the model's harness
struct Conv {
    PartArena arena;
    uint64_t id = 0;
    sm::SeqView at(int64_t pos) const {
        sm::SeqView v;
        v.conv = id;
        v.pos = pos;
        v.kv = arena.kv();
        return v;
    }
};

struct Harness {
    NcModel* m;
    int V;
    // one decode step over rows; logits (rows x width x V) out
    sm::Status step(const std::vector<sm::SeqView>& rows, const std::vector<int32_t>& toks, int width,
                    std::vector<float>& logits) {
        logits.assign(rows.size() * (size_t) width * V, 0.0f);
        sm::HandleSet hs;
        sm::Step s{std::span<const sm::SeqView>(rows), std::span<const int32_t>(toks),
                   sm::StepShape{(int) rows.size(), width}, sm::ScratchView{}, hs};
        sm::StepOut out;
        out.logits.rows = logits.data();
        out.logits.n_rows = (int) rows.size();
        out.logits.width = width;
        out.logits.vocab = V;
        return m->decode(s, out);
    }
};

// every part's bytes equal, the windows' own (they hold the mode's record) and nc_meta's mode field
// (Meta::rollback) excepted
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

struct FlowRec {
    std::string what;
    std::vector<float> logits;
    std::vector<std::vector<uint8_t>> parts_a, parts_b;
};

// one scripted conversation flow over two conversations (A on the golden's tokens, B on LCG tokens after the
// shared prefill), recorded call by call.  The flow: prefill both; a two-conversation step at one depth with
// both rows rolling back in the one call; a boundary sweep - every width 2-4 verified and rolled back to every
// boundary, 0 = every draft rejected; an LCG-scheduled verify/rollback phase; token-by-token decodes to the end
struct Flow {
    NcModel& m;
    Harness H;
    const std::vector<int32_t>& tok;
    std::vector<int32_t> btok;   // B's stream after the shared prefill
    Conv a, b;
    std::vector<FlowRec> recs;
    int rollbacks = 0, full_rejects = 0;
    uint32_t seed;

    Flow(NcModel& model, const std::vector<int32_t>& tokens, uint32_t s)
        : m(model), H{&model, (int) model.geo().V}, tok(tokens), seed(s) {
        a.id = 1;
        b.id = 2;
        a.arena.alloc(m.layout(), 64);
        b.arena.alloc(m.layout(), 64);
        btok.assign(tok.size(), 0);
        for (size_t i = 0; i < tok.size(); ++i) btok[i] = (int32_t) (lcg(seed) % (uint32_t) H.V);
    }

    void record(const std::string& what, const std::vector<float>& logits) {
        FlowRec r;
        r.what = what;
        r.logits = logits;
        r.parts_a = a.arena.save();
        r.parts_b = b.arena.save();
        recs.push_back(std::move(r));
    }

    sm::Status prefill(Conv& c, int64_t pos, int n) {
        sm::ReadCtx ctx;
        std::vector<float> lg;
        saguaro::sample::LogitsWindow lw;   // the call's scope: ctx.logits points into it for the whole call
        if (n > 0) {
            lg.assign((size_t) H.V, 0.0f);
            lw.rows = lg.data();
            lw.n_rows = 1;
            lw.vocab = H.V;
            ctx.logits = &lw;
        }
        sm::Status st = m.prefill(c.at(pos), std::span<const int32_t>(tok.data() + pos, (size_t) n), ctx);
        if (st.ok) record("prefill " + std::to_string(pos) + "+" + std::to_string(n), lg);
        return st;
    }

    // one conversation's verify + rollback + continue cycle; pos in / out
    void cycle(Conv& c, int64_t& pos, const std::vector<int32_t>& stream, int w, int64_t j,
               const std::string& tag) {
        const int64_t T = (int64_t) stream.size();
        if (pos + w > T) w = (int) std::max<int64_t>(0, T - pos);
        if (w < 2) return;
        j = std::min<int64_t>(j, w - 1);   // a width clamped at the end takes the last boundary
        std::vector<float> lg;
        std::vector<sm::SeqView> rows{c.at(pos)};
        std::vector<int32_t> toks(stream.begin() + pos, stream.begin() + pos + w);
        sm::Status st = H.step(rows, toks, w, lg);
        CHECK(st.ok, "%s: verify %s@%lld w %d: %s", tag.c_str(), c.id == 1 ? "a" : "b", (long long) pos, w,
              st.message.c_str());
        if (!st.ok) return;
        record(tag + " verify", lg);
        // roll back to the boundary j and continue at width 1
        const int64_t back = pos + j;
        rows[0] = c.at(back);
        toks.assign(stream.begin() + back, stream.begin() + back + 1);
        std::vector<float> lg2;
        st = H.step(rows, toks, 1, lg2);
        CHECK(st.ok, "%s: rollback %s@%lld: %s", tag.c_str(), c.id == 1 ? "a" : "b", (long long) back,
              st.message.c_str());
        if (!st.ok) return;
        record(tag + " rollback", lg2);
        ++rollbacks;
        if (j == 0) ++full_rejects;
        pos = back + 1;
    }

    void run() {
        const int64_t T = (int64_t) tok.size();
        const int64_t P = 20;
        CHECK(prefill(a, 0, P).ok, "prefill a");
        CHECK(prefill(b, 0, P).ok, "prefill b");
        int64_t pa = P, pb = P;
        // the two-conversation step at one depth, then both rows rolling back in the one call
        {
            std::vector<float> lg;
            std::vector<sm::SeqView> rows{a.at(pa), b.at(pb)};
            std::vector<int32_t> toks{tok[(size_t) pa], tok[(size_t) pa + 1], tok[(size_t) pb],
                                      tok[(size_t) pb + 1]};
            sm::Status st = H.step(rows, toks, 2, lg);
            CHECK(st.ok, "2conv verify: %s", st.message.c_str());
            if (st.ok) record("2conv verify", lg);
            pa += 2;
            pb += 2;
            rows[0] = a.at(pa - 1);
            rows[1] = b.at(pb - 1);
            toks.assign({tok[(size_t) (pa - 1)], tok[(size_t) (pb - 1)]});
            std::vector<float> lg2;
            st = H.step(rows, toks, 1, lg2);
            CHECK(st.ok, "2conv both roll back: %s", st.message.c_str());
            if (st.ok) {
                record("2conv both roll back", lg2);
                rollbacks += 2;
            }
            pa = pa - 1 + 1;
            pb = pb - 1 + 1;
        }
        // the boundary sweep: every width 2-4, rolled back to every boundary (0 = every draft rejected)
        for (int w = 2; w <= 4; ++w)
            for (int64_t j = 0; j < w; ++j) {
                cycle(a, pa, tok, w, j, "sweep a");
                cycle(b, pb, btok, w, j, "sweep b");
            }
        // the LCG-scheduled phase
        for (int guard = 0; pa < T - 1 && guard < 64; ++guard) {
            int w = 2 + (int) (lcg(seed) % 3u);
            int64_t j = (int64_t) (lcg(seed) % (uint32_t) w);
            cycle(a, pa, tok, w, j, "lcg a");
            w = 2 + (int) (lcg(seed) % 3u);
            j = (int64_t) (lcg(seed) % (uint32_t) w);
            cycle(b, pb, btok, w, j, "lcg b");
        }
        // token-by-token to the end
        while (pa < T) {
            std::vector<float> lg;
            sm::Status st = H.step({a.at(pa)}, {tok[(size_t) pa]}, 1, lg);
            CHECK(st.ok, "a decode %lld: %s", (long long) pa, st.message.c_str());
            if (!st.ok) break;
            record("a decode", lg);
            ++pa;
        }
        while (pb < T) {
            std::vector<float> lg;
            sm::Status st = H.step({b.at(pb)}, {btok[(size_t) pb]}, 1, lg);
            CHECK(st.ok, "b decode %lld: %s", (long long) pb, st.message.c_str());
            if (!st.ok) break;
            record("b decode", lg);
            ++pb;
        }
        CHECK(rollbacks > 0, "the flow rolled back at all (%d)", rollbacks);
        CHECK(full_rejects > 0, "the flow never rejected every draft");
        CHECK(pa == T && pb == T, "the conversations ended at %lld / %lld of %lld", (long long) pa, (long long) pb,
              (long long) T);
    }
};

static void model_identity() {
    const Golden g(fixture("tiny-f32.ncg"));
    const std::vector<int32_t> tok = g.tokens();
    sm::ModelConfig cfg;
    cfg.pack = fixture("tiny-f32.blk.gguf");
    NcOptions opt_replay;
    opt_replay.gdp_replay = true;   // the replay arm on (rc2: off by default - the rc1 snapshot path)
    opt_replay.kv_f32_ref = true;
    NcOptions opt_snapshot;
    opt_snapshot.kv_f32_ref = true;
    opt_snapshot.gdp_replay = false;
    NcModel mr(cfg, opt_replay), ms(cfg, opt_snapshot);
    sm::Status st = mr.bind({});
    CHECK(st.ok, "bind replay: %s", st.message.c_str());
    st = ms.bind({});
    CHECK(st.ok, "bind snapshot: %s", st.message.c_str());
    if (!st.ok) return;
    CHECK(mr.gdp_replay_active(),
          "the replay arm did not engage (NEMOCHONK_GDP_ROLLBACK=snapshot in the env?)");
    CHECK(!ms.gdp_replay_active(), "the snapshot model runs the replay arm");
    CHECK(mr.layout().gdp_elems == ms.layout().gdp_elems && mr.layout().parts.size() == ms.layout().parts.size(),
          "the two arms' layouts differ");
    // the two arms run one flow (cycled boundaries, then LCG-scheduled) and every recorded call compares
    for (uint32_t seed : {0xC0FFEEu, 0x5EEDu}) {
        Flow fr(mr, tok, seed), fs(ms, tok, seed);
        fr.run();
        fs.run();
        CHECK(fr.recs.size() == fs.recs.size(), "seed %u: the arms made %zu / %zu calls", seed, fr.recs.size(),
              fs.recs.size());
        size_t bad = 0;
        for (size_t i = 0; i < std::min(fr.recs.size(), fs.recs.size()); ++i) {
            const FlowRec& x = fr.recs[i];
            const FlowRec& y = fs.recs[i];
            const bool same = x.what == y.what && bits_equal(x.logits.data(), y.logits.data(),
                                                             x.logits.size() * sizeof(float)) &&
                              parts_equal(mr.layout(), x.parts_a, y.parts_a) &&
                              parts_equal(mr.layout(), x.parts_b, y.parts_b);
            ++g_checks;
            if (!same) {
                ++g_fail;
                ++bad;
                if (bad <= 3)
                    std::fprintf(stderr, "FAIL seed %u: call %zu (%s) differs between the arms\n", seed, i,
                                 x.what.c_str());
            }
        }
        std::printf("identity seed %u: %zu calls, %d rollbacks (%d full rejects), %zu differing\n", seed,
                    fr.recs.size(), fr.rollbacks, fr.full_rejects, bad);
    }
}

// the save / restore round trip under the replay arm: a window in flight at the save, the rollback into the
// restored window, the rest equal to the uninterrupted conversation
static void save_restore() {
    const Golden g(fixture("tiny-f32.ncg"));
    const std::vector<int32_t> tok = g.tokens();
    const int64_t T = (int64_t) tok.size();
    sm::ModelConfig cfg;
    cfg.pack = fixture("tiny-f32.blk.gguf");
    NcOptions opt;
    opt.gdp_replay = true;   // under the replay arm (rc2: off by default - the rc1 snapshot path)
    opt.kv_f32_ref = true;
    NcModel m(cfg, opt);
    sm::Status st = m.bind({});
    CHECK(st.ok, "bind save_restore: %s", st.message.c_str());
    if (!st.ok) return;
    CHECK(m.gdp_replay_active(), "the replay arm did not engage (NEMOCHONK_GDP_ROLLBACK=snapshot in the env?)");
    const int V = (int) m.geo().V;
    Harness H{&m, V};
    const int64_t P = 17;
    Conv c, d, c2;
    c.id = 3;
    d.id = 4;
    c2.id = 3;
    c.arena.alloc(m.layout(), 64);
    d.arena.alloc(m.layout(), 64);
    c2.arena.alloc(m.layout(), 64);
    sm::ReadCtx none;
    st = m.prefill(c.at(0), std::span<const int32_t>(tok.data(), (size_t) P), none);
    CHECK(st.ok, "c prefill: %s", st.message.c_str());
    st = m.prefill(d.at(0), std::span<const int32_t>(tok.data(), (size_t) P), none);
    CHECK(st.ok, "d prefill: %s", st.message.c_str());
    // the 4-wide verify at P on both; C's window goes out at the save, D's stays
    std::vector<float> lg;
    st = H.step({c.at(P)}, std::vector<int32_t>(tok.begin() + P, tok.begin() + P + 4), 4, lg);
    CHECK(st.ok, "c verify: %s", st.message.c_str());
    st = H.step({d.at(P)}, std::vector<int32_t>(tok.begin() + P, tok.begin() + P + 4), 4, lg);
    CHECK(st.ok, "d verify: %s", st.message.c_str());
    const auto bytes = c.arena.save();
    c2.arena.load(bytes);
    // the rollback into the restored window (boundary 1), then width 1 to the end on C2; D runs uninterrupted
    const int64_t pos = P + 1;
    st = H.step({c2.at(pos)}, {tok[(size_t) pos]}, 1, lg);
    CHECK(st.ok, "c2 rollback into the restored window: %s", st.message.c_str());
    std::vector<float> lg_d;
    st = H.step({d.at(pos)}, {tok[(size_t) pos]}, 1, lg_d);
    CHECK(st.ok, "d rollback: %s", st.message.c_str());
    ++g_checks;
    if (!st.ok || !bits_equal(lg.data(), lg_d.data(), (size_t) V * 4)) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: the restored rollback's logits differ from the uninterrupted's\n");
    }
    bool all_equal = st.ok;
    for (int64_t t = pos + 1; all_equal && t < T; ++t) {
        std::vector<float> la, lb;
        st = H.step({c2.at(t)}, {tok[(size_t) t]}, 1, la);
        CHECK(st.ok, "c2 %lld: %s", (long long) t, st.message.c_str());
        st = H.step({d.at(t)}, {tok[(size_t) t]}, 1, lb);
        CHECK(st.ok, "d %lld: %s", (long long) t, st.message.c_str());
        if (!st.ok) {
            all_equal = false;
            break;
        }
        if (!bits_equal(la.data(), lb.data(), (size_t) V * 4)) {
            all_equal = false;
            std::fprintf(stderr, "FAIL: the restored conversation differs at %lld\n", (long long) t);
            ++g_fail;
            break;
        }
    }
    ++g_checks;
    if (!all_equal) ++g_fail;
    CHECK(parts_equal(m.layout(), c2.arena.save(), d.arena.save()), "the restored conversation's parts differ");
}

// the mode refusal: a window read under the other mode is refused by name; the writing model still reads it
static void mode_refusal() {
    const Golden g(fixture("tiny-f32.ncg"));
    const std::vector<int32_t> tok = g.tokens();
    sm::ModelConfig cfg;
    cfg.pack = fixture("tiny-f32.blk.gguf");
    NcOptions opt_replay;
    opt_replay.gdp_replay = true;   // the replay arm on (rc2: off by default - the rc1 snapshot path)
    opt_replay.kv_f32_ref = true;
    NcOptions opt_snapshot;
    opt_snapshot.kv_f32_ref = true;
    opt_snapshot.gdp_replay = false;
    NcModel mr(cfg, opt_replay), ms(cfg, opt_snapshot);
    CHECK(mr.bind({}).ok && ms.bind({}).ok, "bind mode_refusal");
    if (!mr.gdp_replay_active() || ms.gdp_replay_active()) {
        std::fprintf(stderr, "SKIP: the env pins one mode; the refusal needs both arms\n");
        return;
    }
    const int V = (int) mr.geo().V;
    Harness Hr{&mr, V}, Hs{&ms, V};
    const int64_t P = 17;
    sm::ReadCtx none;
    // a snapshot-mode window read by the replay model
    Conv e;
    e.id = 5;
    e.arena.alloc(ms.layout(), 64);
    CHECK(ms.prefill(e.at(0), std::span<const int32_t>(tok.data(), (size_t) P), none).ok, "e prefill");
    std::vector<float> lg;
    CHECK(Hs.step({e.at(P)}, std::vector<int32_t>(tok.begin() + P, tok.begin() + P + 2), 2, lg).ok, "e verify");
    const auto snap_bytes = e.arena.save();
    Conv x;
    x.id = 5;
    x.arena.alloc(mr.layout(), 64);
    x.arena.load(snap_bytes);
    sm::Status st = Hr.step({x.at(P + 1)}, {tok[(size_t) P + 1]}, 1, lg);
    CHECK(!st.ok, "the snapshot window read under replay was accepted");
    CHECK(st.message.find("rollback mode") != std::string::npos, "the refusal names the mode: %s",
          st.message.c_str());
    // a replay-mode window read by the snapshot model
    Conv f;
    f.id = 6;
    f.arena.alloc(mr.layout(), 64);
    CHECK(mr.prefill(f.at(0), std::span<const int32_t>(tok.data(), (size_t) P), none).ok, "f prefill");
    CHECK(Hr.step({f.at(P)}, std::vector<int32_t>(tok.begin() + P, tok.begin() + P + 2), 2, lg).ok, "f verify");
    const auto replay_bytes = f.arena.save();
    Conv y;
    y.id = 6;
    y.arena.alloc(ms.layout(), 64);
    y.arena.load(replay_bytes);
    st = Hs.step({y.at(P + 1)}, {tok[(size_t) P + 1]}, 1, lg);
    CHECK(!st.ok, "the replay window read under snapshot was accepted");
    CHECK(st.message.find("rollback mode") != std::string::npos, "the refusal names the mode: %s",
          st.message.c_str());
    // the controls: each model still reads its own window
    st = Hr.step({f.at(P + 1)}, {tok[(size_t) P + 1]}, 1, lg);
    CHECK(st.ok, "the replay model's own window: %s", st.message.c_str());
    st = Hs.step({e.at(P + 1)}, {tok[(size_t) P + 1]}, 1, lg);
    CHECK(st.ok, "the snapshot model's own window: %s", st.message.c_str());
}

int main() {
    kernel_parity();
    model_identity();
    save_restore();
    mode_refusal();
    std::printf("nemochonk_gdp_replay_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}