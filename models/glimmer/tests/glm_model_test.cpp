// GL1.1's Model test: the family's Model (glm_model.cpp) through the ARCH 3 interface against the tiny
// goldens, the CPU reference's parity bar (manifest.json's f32 bar, 1e-5; rel = max|got - want| /
// max|want|).  The state parts are allocated here - the test is the runtime - on gpu::fake's device memory
// (a CPU build: the fake's device memory is host memory, which the CPU kernels read), so the save / restore
// round trip is the runtime's own copy discipline (fake memcpy device -> host -> device).  A CUDA / HIP
// build runs the same test over the Model's glm_mem calls (device parts, device windows) - the card run.
//
//   A. prefill: the 40-token read's last logits vs golden row 39; a 7 + 33 chunked read the same
//   B. decode: prefill(1) then 39 single-cell steps, every step's logits vs its golden row
//   C. 1 + d: a width-2 step (one draft) and a width-16 step, every cell vs its golden row
//   D. rows: two conversations in one step bitwise equal to each alone (SCHED-1)
//   E. save / restore: the parts' bytes out to host, the device copies poisoned, restored into OTHER
//      buffers, decode continues bitwise equal to the uninterrupted run
//   F. the host tier: kv_global's [0, split) in a host region, the rest in vram - the logits within 1e-6
//      of the all-vram run (the split-K spans differ only in where a position lives)
//   G. the drafter: after the read, propose() at position 40 with the anchor token 39 - the golden's
//      proposals token for token (tiny-dflash.llama.gld), the drafter fed by the Model's own taps; a
//      chunked read feeds the same ring
//   H. the refusals
//   I. the declaration and the registration (drafter on / off)
//   J. the tower by name (gl-pictures-141 step 1): bind() loads the family's vision tower from cfg.mmproj +
//      cfg.vision_exe; a program or mmproj that is not there refuses the bind by name (nothing is started)
//   K. the read's splice (gl-pictures-141 step 2): the picture rows replace the pad tokens' embeddings at
//      their positions - the decode after differs, the wrong width refuses, the uncovered picture is left
//      alone, a picture straddling two subchunks splices into both
#include "glimmer/ref/fixture.hpp"

#include "glimmer/glm_mem.hpp"
#include "glimmer/glm_model.hpp"
#include "glimmer/glm_spec.hpp"
#include "glimmer/loader/gguf_loader.hpp"

#if GLIMMER_MODEL_TEST_FAKE
#include "gpu_fake.hpp"
#endif

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

using namespace glimmer::ref;
namespace sm = saguaro::model;
namespace sg = saguaro::model::glimmer;
namespace ss = saguaro::sample;
namespace gl = glimmer::loader;   // (gl-pictures-141 step 2: the pack's geometry, for the splice's rows' width)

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

static const int64_t V = 256, T = 40;
static const double BAR = 1e-5;
static const int64_t CELLS = 64;   // the conversations' kv_global room in these tests

// ---- the runtime's side: device memory for the parts (gpu::fake on a CPU build; on a CUDA / HIP build
// the Model's own glm_mem calls, so the same test runs on a card - the manager's batch)
namespace gm = glimmer::model;

static void* dalloc(size_t bytes) {
#if GLIMMER_MODEL_TEST_FAKE
    void* p = nullptr;
    if (maya::gpu::fake::malloc_device(&p, bytes) != maya::gpu::fake::kSuccess) return nullptr;
    return p;
#else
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
static void dcopy_out(void* host, const void* dev, size_t bytes) {
#if GLIMMER_MODEL_TEST_FAKE
    maya::gpu::fake::memcpy_sync(host, dev, bytes, 2);
#else
    gm::d2h(host, dev, bytes);
#endif
}
static void dcopy_in(void* dev, const void* host, size_t bytes) {
#if GLIMMER_MODEL_TEST_FAKE
    maya::gpu::fake::memcpy_sync(dev, host, bytes, 1);
#else
    gm::h2d(dev, host, bytes);
#endif
}
static void dpoison(void* dev, size_t bytes) {
#if GLIMMER_MODEL_TEST_FAKE
    maya::gpu::fake::memset_device(dev, 0x7f, bytes);
#else
    std::vector<uint8_t> junk(bytes, 0x7f);
    gm::h2d(dev, junk.data(), bytes);
#endif
}

// One conversation's parts, allocated from the declaration: kv_global's host region holds [0, split)
// (host memory) and its vram region `cells - split` positions; kv_local and drafter_kv are one region.
struct Conv {
    uint64_t id = 0;
    std::vector<sm::PartView> parts;
    std::vector<void*> dev;
    std::vector<void*> pinned;
    Conv(uint64_t id_, const sm::ModelSpec& s, int64_t cells, int64_t split = 0, bool with_drafter = true) : id(id_) {
        for (size_t i = 0; i < s.state.size(); ++i) {
            const sm::StatePart& sp = s.state[i];
            if (i == (size_t) sg::kPartDrafter && !with_drafter) break;
            sm::PartView pv;
            if (sp.bytes_per_cell > 0) {
                pv.split = split;
                if (split > 0) {
                    // the host tier: host memory the kernels read (pinned + mapped on a card)
                    const size_t hb = (size_t) split * sp.bytes_per_cell;
                    void* h = gm::pinned_alloc(hb);
                    pinned.push_back(h);
                    pv.host = sm::PartRegion{h, hb, split, -1};
                }
                const uint64_t vb = (uint64_t) (cells - split) * sp.bytes_per_cell;
                void* d = dalloc(vb);
                dev.push_back(d);
                pv.vram = sm::PartRegion{d, vb, cells - split, 0};
            } else {
                void* d = dalloc(sp.fixed_bytes);
                dev.push_back(d);
                pv.vram = sm::PartRegion{d, sp.fixed_bytes, 0, 0};
            }
            parts.push_back(pv);
        }
    }
    ~Conv() {
        for (void* d : dev) dfree(d);
        for (void* h : pinned) gm::pinned_free(h);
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
    // The runtime's save: every region's bytes, in part order (vram then host).
    std::vector<std::vector<uint8_t>> save() const {
        std::vector<std::vector<uint8_t>> out;
        for (const sm::PartView& pv : parts) {
            out.emplace_back(pv.vram.bytes);
            dcopy_out(out.back().data(), pv.vram.base, pv.vram.bytes);
            out.emplace_back(pv.host.bytes);
            if (pv.host.bytes) std::memcpy(out.back().data(), pv.host.base, pv.host.bytes);
        }
        return out;
    }
    void poison() {
        for (const sm::PartView& pv : parts) {
            dpoison(pv.vram.base, pv.vram.bytes);
            if (pv.host.base) std::memset(pv.host.base, 0x7f, pv.host.bytes);
        }
    }
    void restore(const std::vector<std::vector<uint8_t>>& in) {
        for (size_t i = 0; i < parts.size(); ++i) {
            dcopy_in(parts[i].vram.base, in[2 * i].data(), parts[i].vram.bytes);
            if (parts[i].host.base) std::memcpy(parts[i].host.base, in[2 * i + 1].data(), parts[i].host.bytes);
        }
    }
};

static std::unique_ptr<sg::GlimmerModel> bound_model(int64_t max_context = 0, bool drafter = true) {
    sm::ModelConfig cfg;
    cfg.pack = fixture("tiny-glimmer.gguf");
    cfg.max_context = max_context;
    cfg.drafter = drafter;
    auto m = std::make_unique<sg::GlimmerModel>(cfg);
    const sm::Status st = m->bind(sm::Model::BindInput{});
    if (!st.ok) {
        std::fprintf(stderr, "FAIL: bind: %s\n", st.message.c_str());
        ++g_fail;
        return nullptr;
    }
    return m;
}

static sm::Status read(sg::GlimmerModel& m, const Conv& c, int64_t pos, std::span<const int32_t> chunk,
                       std::vector<float>* logits, std::span<const sm::PictureRows> pics = {}) {
    sm::ReadCtx rc;
    rc.pictures = pics;   // (gl-pictures-141 step 2: the read's picture rows, as the host's picture step sets them)
    ss::LogitsWindow w;
    void* dw = nullptr;
    if (logits) {
        logits->assign((size_t) V, 0.0f);
        dw = gm::dev_alloc((size_t) V * 4);
        w = ss::LogitsWindow{(const float*) dw, 1, 1, (int) V,
                             gm::device_backend() ? ss::Where::kDevice : ss::Where::kHost};
        rc.logits = &w;
    }
    const sm::Status st = m.prefill(c.view(pos), chunk, rc);
    if (dw) {
        gm::d2h(logits->data(), dw, (size_t) V * 4);
        gm::dev_free(dw);
    }
    return st;
}

// One step over `convs` at their positions, `width` cells each (tokens row-major), into `win`.
static sm::Status step(sg::GlimmerModel& m, const std::vector<const Conv*>& convs, const std::vector<int64_t>& pos,
                       int width, const std::vector<int32_t>& toks, std::vector<float>& win) {
    std::vector<sm::SeqView> rows;
    for (size_t i = 0; i < convs.size(); ++i) rows.push_back(convs[i]->view(pos[i]));
    win.assign(convs.size() * (size_t) width * (size_t) V, 0.0f);
    void* dw = gm::dev_alloc(win.size() * 4);
    sm::HandleSet handles;
    sm::StepOut out;
    out.logits = ss::LogitsWindow{(const float*) dw, (int) convs.size(), width, (int) V,
                                  gm::device_backend() ? ss::Where::kDevice : ss::Where::kHost};
    sm::Step st{std::span<const sm::SeqView>(rows), std::span<const int32_t>(toks),
                sm::StepShape{(int) convs.size(), width}, sm::ScratchView{}, handles};
    const sm::Status r = m.decode(st, out);
    gm::d2h(win.data(), dw, win.size() * 4);
    gm::dev_free(dw);
    return r;
}

static double rel_row(const float* got, const float* want) { return diff(got, want, (size_t) V).rel(); }

// The real-slice parity run (the manager's; the sandbox cannot read the real files):
//   glimmer_model_test --real <slice.gguf> <golden.gld> [--kv int4|int8|f16|f32]
// One read of the golden's tokens, its last logits row vs llama.logits' last row; then the same row
// through prefill(T - 1) + one decode step, and through prefill(T - 2) + a width-2 step (the 1-draft
// shape). Bar: the manager's 12-20 real-slice ruling, 4.5e-2 (ref.py's own floor ~2.9e-2 / 3.5e-2).
static int real_run(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s --real <slice.gguf> <golden.gld> [--kv int4|int8|f16|f32]\n", argv[0]);
        return 2;
    }
    sg::KvOverride kv;
    for (int i = 4; i + 1 < argc; ++i)
        if (std::string(argv[i]) == "--kv") {
            const std::string f = argv[i + 1];
            kv.global = f == "int4" ? glimmer::kernels::kGlmKvInt4G32
                        : f == "int8" ? (int) maya::kernels::kGlmKvInt8G32
                        : f == "f16"  ? (int) maya::kernels::kGlmKvF16
                                      : (int) maya::kernels::kGlmKvF32;
        }
    const double bar = 4.5e-2;
    sm::ModelConfig cfg;
    cfg.pack = argv[2];
    sg::GlimmerModel m(cfg, kv);
    sm::Status st = m.bind(sm::Model::BindInput{});
    if (!st.ok) {
        std::fprintf(stderr, "bind: %s\n", st.message.c_str());
        return 1;
    }
    const Golden g(argv[3]);
    const std::vector<int32_t> toks = g.tokens();
    const Array& L = g.at("llama.logits");
    const int64_t n = (int64_t) toks.size(), vocab = m.spec().info.vocab;
    const float* want_last = L.f.data() + L.f.size() - (size_t) vocab;
    const float* want_prev = want_last - vocab;
    const std::span<const int32_t> all(toks);
    auto run = [&](const char* what, auto&& body) {
        Conv c(1, m.spec(), n + 1);
        std::vector<float> got;
        sm::Status s2 = body(c, got);
        if (!s2.ok) {
            std::fprintf(stderr, "%s: %s\n", what, s2.message.c_str());
            return false;
        }
        const double r = diff(got.data() + got.size() - (size_t) vocab, want_last, (size_t) vocab).rel();
        std::printf("%s: last-row rel %.4g (bar %.1e) %s\n", what, r, bar, r <= bar ? "PASS" : "FAIL");
        return r <= bar;
    };
    bool ok = true;
    ok &= run("prefill", [&](Conv& c, std::vector<float>& got) {
        sm::ReadCtx rc;
        void* dw = gm::dev_alloc((size_t) vocab * 4);
        ss::LogitsWindow w{(const float*) dw, 1, 1, (int) vocab,
                           gm::device_backend() ? ss::Where::kDevice : ss::Where::kHost};
        rc.logits = &w;
        sm::Status r = m.prefill(c.view(0), all, rc);
        got.resize((size_t) vocab);
        gm::d2h(got.data(), dw, (size_t) vocab * 4);
        gm::dev_free(dw);
        return r;
    });
    auto stepped = [&](int width) {
        return [&, width](Conv& c, std::vector<float>& got) {
            sm::ReadCtx rc;
            sm::Status r = m.prefill(c.view(0), all.subspan(0, (size_t) (n - width)), rc);
            if (!r.ok) return r;
            const size_t cells = (size_t) width * (size_t) vocab;
            void* dw = gm::dev_alloc(cells * 4);
            std::vector<sm::SeqView> rows{c.view(n - width)};
            std::vector<int32_t> tk(toks.end() - width, toks.end());
            sm::HandleSet h;
            sm::StepOut out;
            out.logits = ss::LogitsWindow{(const float*) dw, 1, width, (int) vocab,
                                          gm::device_backend() ? ss::Where::kDevice : ss::Where::kHost};
            sm::Step stp{std::span<const sm::SeqView>(rows), std::span<const int32_t>(tk), sm::StepShape{1, width},
                         sm::ScratchView{}, h};
            r = m.decode(stp, out);
            got.resize(cells);
            gm::d2h(got.data(), dw, cells * 4);
            gm::dev_free(dw);
            if (width == 2 && r.ok) {
                const double r0 = diff(got.data(), want_prev, (size_t) vocab).rel();
                std::printf("1-draft step cell 0 (row T-2): rel %.4g %s\n", r0, r0 <= bar ? "PASS" : "FAIL");
                if (r0 > bar) r = sm::Status::fail("cell 0 above the bar");
            }
            return r;
        };
    };
    ok &= run("prefill(T-1) + decode", stepped(1));
    ok &= run("prefill(T-2) + 1-draft step", stepped(2));
    std::printf("glimmer_model_test --real: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--real") return real_run(argc, argv);
    if (fixture_dir().empty()) {
        std::fprintf(stderr, "built without GLIMMER_FIXTURE_DIR (link glimmer_ref)\n");
        return 1;
    }
#if GLIMMER_MODEL_TEST_FAKE
    maya::gpu::fake::Config fc;
    fc.vram_bytes = 8ull << 30;
    maya::gpu::fake::configure(fc);
#endif
    try {
        const Golden g(fixture("tiny-glimmer.full.gld"));
        const std::vector<int32_t> toks = g.tokens();
        CHECK((int64_t) toks.size() == T, "the golden carries %zu tokens", toks.size());
        const Array& L = g.at("llama.logits");
        CHECK(L.dims.size() == 2 && L.dim(0) == T && L.dim(1) == V, "llama.logits is (T, V)");
        auto want = [&](int64_t t) { return L.f.data() + (size_t) t * (size_t) V; };
        const std::span<const int32_t> all(toks);

        auto m = bound_model();
        if (!m) {
            std::printf("glimmer_model_test: %d checks, %d failed\n", g_checks, g_fail);
            return 1;
        }
        const sm::ModelSpec& s = m->spec();
        CHECK(s.state.size() == 3 && s.state[0].name == "kv_global" && s.state[1].name == "kv_local" &&
                  s.state[2].name == "drafter_kv",
              "the bound declaration's parts: kv_global, kv_local, drafter_kv");
        CHECK(m->drafter() != nullptr && m->drafter()->kind() == sm::DraftKind::dflash, "drafter() is DFlash-2");

        // ---- A. prefill
        std::vector<float> lg;
        {
            Conv c(1, s, CELLS);
            sm::Status st = read(*m, c, 0, all, &lg);
            CHECK(st.ok, "prefill(40): %s", st.message.c_str());
            const double r = rel_row(lg.data(), want(T - 1));
            CHECK(r <= BAR, "prefill(40)'s logits vs golden row 39: rel %.3g", r);
            std::printf("A. prefill(40) rel %.3g\n", r);
            Conv c2(2, s, CELLS);
            st = read(*m, c2, 0, all.subspan(0, 7), nullptr);
            CHECK(st.ok, "prefill(7): %s", st.message.c_str());
            std::vector<float> lg2;
            st = read(*m, c2, 7, all.subspan(7), &lg2);
            CHECK(st.ok, "prefill(33) at 7: %s", st.message.c_str());
            // not bitwise: the longest row of a walk sets the attention's split count, so another cut groups the same
            // softmax sums differently (6e-7 of the logits' RMS here)
            double cut = 0, ss = 0;
            for (size_t i = 0; i < lg.size(); ++i) {
                cut = std::max(cut, (double) std::fabs(lg2[i] - lg[i]));
                ss += (double) lg[i] * lg[i];
            }
            cut /= std::sqrt(ss / (double) lg.size());
            CHECK(cut <= 1e-5, "a 7 + 33 chunked read vs the one-chunk read: %.3g of the RMS", cut);
            // the host's stop flag: the read ends after a walk, what it read stands, and the rest read later gives the
            // logits of the uninterrupted read
            std::atomic<bool> stop{true};
            m->set_stop_flag(&stop);
            Conv c3(53, s, CELLS);
            std::vector<float> lg3;
            st = read(*m, c3, 0, all, &lg3);
            CHECK(st.ok && st.stopped && st.done == 16, "a stopped read: ok %d stopped %d done %lld", (int) st.ok,
                  (int) st.stopped, (long long) st.done);
            st = read(*m, c3, st.done, all.subspan((size_t) st.done, 10), nullptr);
            CHECK(st.ok && !st.stopped, "a read of one walk is not cut");
            stop = false;
            Conv c4(54, s, CELLS);
            st = read(*m, c4, 0, all.subspan(0, 16), nullptr);
            st = read(*m, c4, 16, all.subspan(16), &lg3);
            CHECK(st.ok && !st.stopped && lg3 == lg, "the rest after a stop at 16 gives the whole read's logits");
            Conv c5(55, s, CELLS);
            stop = true;
            st = read(*m, c5, 0, all, nullptr);
            stop = false;
            const int64_t at = st.done;
            st = read(*m, c5, at, all.subspan((size_t) at), &lg3);
            CHECK(st.ok && lg3 == lg, "the chat goes on from where the stop left it");
            m->set_stop_flag(nullptr);
        }

        // ---- B. decode, every position
        double worst_b = 0;
        std::vector<std::vector<float>> ref_rows;   // the single-row reference logits for D / E
        {
            Conv c(3, s, CELLS);
            std::vector<float> l1;
            sm::Status st = read(*m, c, 0, all.subspan(0, 1), &l1);
            CHECK(st.ok, "prefill(1): %s", st.message.c_str());
            worst_b = rel_row(l1.data(), want(0));
            std::vector<float> win;
            for (int64_t t = 1; t < T; ++t) {
                st = step(*m, {&c}, {t}, 1, {toks[(size_t) t]}, win);
                CHECK(st.ok, "decode at %lld: %s", (long long) t, st.message.c_str());
                worst_b = std::max(worst_b, rel_row(win.data(), want(t)));
                ref_rows.push_back(win);
            }
            CHECK(worst_b <= BAR, "decode: worst rel %.3g over 40 positions", worst_b);
            std::printf("B. decode (40 positions) worst rel %.3g\n", worst_b);
        }

        // ---- C. 1 + d verify steps
        {
            Conv c(4, s, CELLS);
            sm::Status st = read(*m, c, 0, all.subspan(0, 38), nullptr);
            CHECK(st.ok, "prefill(38): %s", st.message.c_str());
            std::vector<float> win;
            st = step(*m, {&c}, {38}, 2, {toks[38], toks[39]}, win);
            CHECK(st.ok, "the 1-draft step: %s", st.message.c_str());
            const double r0 = rel_row(win.data(), want(38)), r1 = rel_row(win.data() + V, want(39));
            CHECK(r0 <= BAR && r1 <= BAR, "the 1-draft step's cells vs golden rows 38 / 39: %.3g / %.3g", r0, r1);
            std::printf("C. 1-draft step rel %.3g / %.3g\n", r0, r1);

            Conv c16(5, s, CELLS);
            st = read(*m, c16, 0, all.subspan(0, 24), nullptr);
            CHECK(st.ok, "prefill(24): %s", st.message.c_str());
            std::vector<int32_t> cells(toks.begin() + 24, toks.begin() + 40);
            st = step(*m, {&c16}, {24}, 16, cells, win);
            CHECK(st.ok, "the 16-cell step: %s", st.message.c_str());
            double w16 = 0;
            for (int64_t k = 0; k < 16; ++k) w16 = std::max(w16, rel_row(win.data() + k * V, want(24 + k)));
            CHECK(w16 <= BAR, "the 16-cell step's cells vs golden rows 24..39: worst %.3g", w16);
            std::printf("C. 16-cell step worst rel %.3g\n", w16);
            // a rejected tail is overwritten: re-run cell 0 alone at 24 after the 16-cell step
            st = step(*m, {&c16}, {24}, 1, {toks[24]}, win);
            CHECK(st.ok && rel_row(win.data(), want(24)) <= BAR, "a step over a written tail reads only below its position");
        }

        // ---- D. rows
        {
            Conv a(6, s, CELLS), b(7, s, CELLS), a1(8, s, CELLS), b1(9, s, CELLS);
            sm::Status st = read(*m, a, 0, all.subspan(0, 20), nullptr);
            st = read(*m, b, 0, all.subspan(0, 30), nullptr);
            st = read(*m, a1, 0, all.subspan(0, 20), nullptr);
            st = read(*m, b1, 0, all.subspan(0, 30), nullptr);
            std::vector<float> both, wa, wb;
            st = step(*m, {&a, &b}, {20, 30}, 2, {toks[20], toks[21], toks[30], toks[31]}, both);
            CHECK(st.ok, "the two-row step: %s", st.message.c_str());
            st = step(*m, {&a1}, {20}, 2, {toks[20], toks[21]}, wa);
            st = step(*m, {&b1}, {30}, 2, {toks[30], toks[31]}, wb);
            CHECK(std::memcmp(both.data(), wa.data(), wa.size() * 4) == 0 &&
                      std::memcmp(both.data() + wa.size(), wb.data(), wb.size() * 4) == 0,
                  "two rows in one step equal each row alone, bitwise");
        }

        // ---- E. save / restore
        {
            Conv c(10, s, CELLS), other(11, s, CELLS);
            sm::Status st = read(*m, c, 0, all.subspan(0, 1), nullptr);
            std::vector<float> win;
            for (int64_t t = 1; t < 20; ++t) st = step(*m, {&c}, {t}, 1, {toks[(size_t) t]}, win);
            const auto saved = c.save();
            c.poison();
            other.restore(saved);
            bool eq = true;
            for (int64_t t = 20; t < T; ++t) {
                st = step(*m, {&other}, {t}, 1, {toks[(size_t) t]}, win);
                CHECK(st.ok, "decode after restore at %lld: %s", (long long) t, st.message.c_str());
                eq = eq && std::memcmp(win.data(), ref_rows[(size_t) (t - 1)].data(), (size_t) V * 4) == 0;
            }
            CHECK(eq, "restored into other buffers, decode 20..39 equals the uninterrupted run bitwise");
            size_t bytes = 0;
            for (const auto& b : saved) bytes += b.size();
            std::printf("E. save/restore round trip: %zu B in %zu regions, bitwise %s\n", bytes, saved.size(),
                        eq ? "equal" : "DIFFERENT");
            // the drafter's part rides with the conversation: the proposals after a restore are the same
            std::vector<int32_t> ta(15), tb(15);
            std::vector<float> qa(15), qb(15);
            std::vector<int> na(1), nb(1);
            Conv c3(12, s, CELLS);
            st = read(*m, c3, 0, all, nullptr);
            sm::spec::DraftReq rq{c3.view(T), toks[39], 15};
            sm::spec::DraftOut oa{ta, qa, na, 15, nullptr};
            st = m->drafter()->propose(std::span<const sm::spec::DraftReq>(&rq, 1), oa);
            const auto s3 = c3.save();
            c3.poison();
            Conv c4(13, s, CELLS);
            c4.restore(s3);
            sm::spec::DraftReq rq4{c4.view(T), toks[39], 15};
            sm::spec::DraftOut ob{tb, qb, nb, 15, nullptr};
            st = m->drafter()->propose(std::span<const sm::spec::DraftReq>(&rq4, 1), ob);
            CHECK(st.ok && ta == tb && qa == qb && na[0] == 15, "the drafter's proposals survive a save / restore");
        }

        // ---- F. the host tier
        {
            Conv hv(14, s, CELLS, 24), vv(15, s, CELLS);
            std::vector<float> lh, lv;
            sm::Status st = read(*m, hv, 0, all.subspan(0, 30), nullptr);
#ifdef GLIMMER_TEST_METAL
            CHECK(!st.ok, "unified memory has no host tier: a split conversation is refused");
#else
            CHECK(st.ok, "prefill over the host tier: %s", st.message.c_str());
            st = read(*m, vv, 0, all.subspan(0, 30), nullptr);
            std::vector<float> wh, wv;
            st = step(*m, {&hv}, {30}, 4, {toks[30], toks[31], toks[32], toks[33]}, wh);
            CHECK(st.ok, "a step over the host tier: %s", st.message.c_str());
            st = step(*m, {&vv}, {30}, 4, {toks[30], toks[31], toks[32], toks[33]}, wv);
            const double r = diff(wh.data(), wv.data(), wh.size()).rel();
            CHECK(r <= 1e-6, "host [0, 24) + vram vs all-vram: rel %.3g", r);
            std::printf("F. host tier split 24: rel %.3g vs all-vram\n", r);
#endif
        }
        // ---- F2. FFN matrices in host memory, some of them on the card until asked for: the same step before and
        // after a give-way and a take-back
        if (gm::device_backend()) {
            sm::ModelConfig cfg;
            cfg.pack = fixture("tiny-glimmer.gguf");
            cfg.drafter = true;
            cfg.host_units = 5;
            cfg.host_units_loaded = 2;
            sg::GlimmerModel h(cfg);
            sm::Status st = h.bind({});
            CHECK(st.ok, "bind with matrices in host memory: %s", st.message.c_str());
            const auto run = [&](sg::GlimmerModel& of) {
                Conv c(16, s, CELLS);
                std::vector<float> l, w;
                sm::Status r = read(of, c, 0, all.subspan(0, 30), nullptr);
                CHECK(r.ok, "prefill: %s", r.message.c_str());
                r = step(of, {&c}, {30}, 4, {toks[30], toks[31], toks[32], toks[33]}, w);
                CHECK(r.ok, "step: %s", r.message.c_str());
                return w;
            };
            const std::vector<float> want = run(*m);
            CHECK(run(h) == want, "2 of 5 on the card: the step's logits are the plain model's");
            const uint64_t one = 2u << 20;   // (a tiny matrix takes one page)
            CHECK(h.give_way(0, 1) == one && run(h) == want, "one gave way: the same");
            CHECK(h.give_way(0, 8 * one) == one && h.give_way(0, one) == 0 && run(h) == want, "all in host memory: the same");
            CHECK(h.take_back(0, 5 * one - 1) == 4 * one && run(h) == want, "four came back: the same");
            CHECK(h.take_back(0, 9 * one) == one && run(h) == want, "every one on the card: the same");
        }

        // ---- G. the drafter against the dflash golden
        {
            const Golden gd(fixture("tiny-dflash.llama.gld"));
            const auto& want_props = gd.at("dflash.proposals").i;
            CHECK(gd.at("dflash.pos0").i[0] == T && gd.at("dflash.anchor").i[0] == toks[39],
                  "the golden's round: the block at 40, the anchor token 39");
            CHECK(gd.at("dflash.mask").i[0] == V - 1, "the golden's mask token is the model's (vocab - 1)");
            for (int chunked = 0; chunked < 2; ++chunked) {
                Conv c(20 + (uint64_t) chunked, s, CELLS);
                sm::Status st = chunked ? read(*m, c, 0, all.subspan(0, 13), nullptr) : read(*m, c, 0, all, nullptr);
                if (chunked) st = read(*m, c, 13, all.subspan(13), nullptr);
                CHECK(st.ok, "the read: %s", st.message.c_str());
                std::vector<int32_t> tk(16, -1);
                std::vector<float> q(16, -1.0f);
                std::vector<int> n(1, 0);
                sm::spec::DraftReq rq{c.view(T), toks[39], 15};
                sm::spec::DraftOut out{tk, q, n, 16, nullptr};
                st = m->drafter()->propose(std::span<const sm::spec::DraftReq>(&rq, 1), out);
                CHECK(st.ok, "propose: %s", st.message.c_str());
                bool eq = n[0] == (int) want_props.size();
                for (size_t k = 0; eq && k < want_props.size(); ++k) eq = tk[k] == want_props[k];
                bool qok = true;
                for (int k = 0; k < n[0]; ++k) qok = qok && q[(size_t) k] > 0.0f && q[(size_t) k] <= 1.0f;
                CHECK(eq, "%s read: the proposals equal the golden's (%d drafts)", chunked ? "a chunked" : "the",
                      n[0]);
                CHECK(qok, "every draft's q is in (0, 1]");
                if (!chunked) std::printf("G. drafter: %d proposals %s the golden's\n", n[0], eq ? "equal" : "DIFFER from");
            }
            // max_drafts caps the proposals
            Conv c(22, s, CELLS);
            sm::Status st = read(*m, c, 0, all, nullptr);
            std::vector<int32_t> tk(4);
            std::vector<int> n(1);
            sm::spec::DraftReq rq{c.view(T), toks[39], 3};
            sm::spec::DraftOut out{tk, {}, n, 4, nullptr};
            st = m->drafter()->propose(std::span<const sm::spec::DraftReq>(&rq, 1), out);
            CHECK(st.ok && n[0] == 3 && tk[0] == want_props[0] && tk[2] == want_props[2], "max_drafts 3 caps the round");
        }

        // ---- H. refusals
        {
            sm::ModelConfig cfg;
            cfg.pack = fixture("tiny-glimmer.gguf");
            sg::GlimmerModel unbound(cfg);
            Conv c(30, s, CELLS);
            std::vector<float> win;
            CHECK(!read(unbound, c, 0, all.subspan(0, 1), nullptr).ok, "an unbound model refuses a read");
            CHECK(!step(unbound, {&c}, {0}, 1, {toks[0]}, win).ok, "an unbound model refuses a step");
            CHECK(!m->bind(sm::Model::BindInput{}).ok, "a second bind is refused");
            CHECK(!read(*m, c, 0, {}, nullptr).ok, "an empty chunk is refused");
            CHECK(!step(*m, {&c}, {0}, 17, std::vector<int32_t>(17, 1), win).ok, "a width past 16 is refused");
            CHECK(!step(*m, {&c}, {0}, 2, {1}, win).ok, "tokens not rows x width are refused");
            CHECK(!step(*m, {&c}, {CELLS}, 1, {1}, win).ok, "a position past kv_global's cells is refused");
            CHECK(!read(*m, c, 0, std::vector<int32_t>{(int32_t) V}, nullptr).ok, "a token past the vocab is refused");
            Conv bare(31, s, CELLS, 0, false);
            std::vector<sm::PartView> one(bare.parts.begin(), bare.parts.begin() + 1);
            sm::SeqView v = bare.view(0);
            v.kv.parts = std::span<const sm::PartView>(one);
            sm::ReadCtx rc;
            CHECK(!m->prefill(v, all.subspan(0, 1), rc).ok, "a row without kv_local is refused");
            // a row without a drafter part reads fine; the drafter then refuses it
            CHECK(read(*m, bare, 0, all.subspan(0, 4), nullptr).ok, "a row without drafter_kv reads");
            std::vector<int32_t> tk(16);
            std::vector<int> n(1);
            sm::spec::DraftReq rq{bare.view(4), toks[3], 15};
            sm::spec::DraftOut out{tk, {}, n, 16, nullptr};
            CHECK(!m->drafter()->propose(std::span<const sm::spec::DraftReq>(&rq, 1), out).ok,
                  "propose without a drafter_kv part is refused");
            auto short_ctx = bound_model(8);
            if (short_ctx) {
                Conv cs(32, short_ctx->spec(), CELLS);
                CHECK(!read(*short_ctx, cs, 0, all.subspan(0, 9), nullptr).ok, "a read past max_context is refused");
            }
            std::vector<float> small_row((size_t) V);
            ss::LogitsWindow w{small_row.data(), 1, 1, (int) V - 1, ss::Where::kHost};
            sm::ReadCtx bad;
            bad.logits = &w;
            CHECK(!m->prefill(c.view(0), all.subspan(0, 1), bad).ok, "a window of the wrong vocab is refused");
        }

        // ---- I. the declaration and the registration
        {
            sg::register_glimmer();
            const sm::Family* f = sm::find_family("glimmer");
            CHECK(f && f->describe && f->factory, "the family is registered");
            if (f) {
                sm::ModelConfig cfg;
                cfg.pack = fixture("tiny-glimmer.gguf");
                const sm::ModelSpec d = f->describe(cfg);
                CHECK(d.state.size() == s.state.size() && d.state[0].bytes_per_cell == s.state[0].bytes_per_cell &&
                          d.state[1].fixed_bytes == s.state[1].fixed_bytes &&
                          d.state[2].fixed_bytes == s.state[2].fixed_bytes,
                      "describe() through the registry equals the bound model's declaration");
                cfg.drafter = false;
                const sm::ModelSpec nd = f->describe(cfg);
                CHECK(nd.state.size() == 2 && nd.caps.drafts.empty(), "drafter off: no drafter part, no drafts");
                auto md = f->factory(cfg);
                CHECK(md && md->bind(sm::Model::BindInput{}).ok && md->drafter() == nullptr,
                      "the factory's model binds; drafter off: drafter() is null");
                cfg.pack = fixture("no-such-pack.gguf");
                const sm::ModelSpec e = f->describe(cfg);
                CHECK(e.info.family == "glimmer" && e.state.empty(), "describe() on a missing pack is the empty spec");
                auto bad = f->factory(cfg);
                CHECK(bad && !bad->bind(sm::Model::BindInput{}).ok, "bind names a missing pack");
            }
        }

        // ---- J. the tower by name (gl-pictures-141 step 1): bind() loads the family's vision tower from
        // cfg.mmproj + cfg.vision_exe; a program or mmproj that is not there refuses the bind by name.
        // Nothing is started here (Q9: nothing resident at load - the tower's constructor only checks the
        // files; the program starts at the first encode, glm_tower.hpp).
        const std::string prog = "glm_model_test-vision-prog.bin";
        const std::string mm = "glm_model_test-mmproj.bin";
        std::remove(prog.c_str());
        std::remove(mm.c_str());
        for (const std::string* p : {&prog, &mm}) {
            std::FILE* f = std::fopen(p->c_str(), "wb");
            CHECK(f != nullptr, "cannot open %s", p->c_str());
            if (f) {
                std::fwrite("x", 1, 1, f);
                std::fclose(f);
            }
        }
        std::unique_ptr<sg::GlimmerModel> mt;
        {
            sm::ModelConfig cfg;
            cfg.pack = fixture("tiny-glimmer.gguf");
            cfg.mmproj = mm;
            cfg.vision_exe = prog;
            mt = std::make_unique<sg::GlimmerModel>(cfg);
            const sm::Status st = mt->bind(sm::Model::BindInput{});
            CHECK(st.ok, "bind with the program and the mmproj: %s", st.message.c_str());
            CHECK(mt->tower() != nullptr, "the model carries the tower");
            if (mt->tower()) {
                CHECK(mt->tower()->peak_bytes() == sg::kVisionLoanEstimate && mt->tower()->peak_bytes() > 0,
                      "the loan is the family's own figure (%llu)", (unsigned long long) mt->tower()->peak_bytes());
                CHECK(mt->tower()->tokens_per_picture() == 4096, "the tokens-per-picture rule is the cap (%d)",
                      mt->tower()->tokens_per_picture());
            }
            cfg.vision_exe = "";
            sg::GlimmerModel np(cfg);
            const sm::Status snp = np.bind(sm::Model::BindInput{});
            CHECK(!snp.ok && snp.message.find("vision program") != std::string::npos,
                  "an mmproj without the program refuses the bind by name: %s", snp.message.c_str());
            cfg.vision_exe = "glm_model_test-no-such-prog";
            sg::GlimmerModel nprog(cfg);
            const sm::Status sn = nprog.bind(sm::Model::BindInput{});
            CHECK(!sn.ok && sn.message.find("glm_model_test-no-such-prog") != std::string::npos,
                  "a vision program that is not there refuses the bind by name: %s", sn.message.c_str());
            cfg.vision_exe = prog;
            cfg.mmproj = "glm_model_test-no-such-mmproj";
            sg::GlimmerModel nmm(cfg);
            const sm::Status smm = nmm.bind(sm::Model::BindInput{});
            CHECK(!smm.ok && smm.message.find("mmproj") != std::string::npos,
                  "a mmproj that is not there refuses the bind by name: %s", smm.message.c_str());
        }

        // ---- K. the read's splice (gl-pictures-141 step 2): the picture rows replace the pad tokens'
        // embeddings at the picture's positions (the host's picture step's rows land here through
        // ReadCtx::pictures)
        if (mt) {
            const int64_t dim = gl::load_pack(fixture("tiny-glimmer.gguf"), "", "").geo.embd;
            CHECK(dim > 0, "the tiny pack's embedding width (%ld)", (long) dim);
            const int T = 8;   // the prompt: 8 tokens, the picture covers positions 2..5
            const std::vector<int32_t> tok = {1, 2, 3, 4, 5, 6, 7, 8};
            std::vector<float> rows((size_t) 4 * (size_t) dim, 0.5f);
            const sm::PictureRows pr{2, 4, (int) dim, rows.data()};
            std::vector<float> lg1, lg2, lg3;
            {
                Conv a(40, s, CELLS), b(41, s, CELLS);
                std::vector<float> l1, l2;
                const std::vector<sm::PictureRows> pics{pr};
                const sm::Status sa = read(*mt, a, 0, tok, &l1, pics);
                CHECK(sa.ok, "the read with the picture: %s", sa.message.c_str());
                const sm::Status sb = read(*mt, b, 0, tok, &l2);
                CHECK(sb.ok, "the read without: %s", sb.message.c_str());
                CHECK(step(*mt, {&a}, {T}, 1, {tok[0]}, lg1).ok, "the decode after the picture");
                CHECK(step(*mt, {&b}, {T}, 1, {tok[0]}, lg2).ok, "the decode without");
                CHECK(lg1 != lg2, "the picture's rows reached the read (the decode differs)");
            }
            {   // rows of the wrong width refuse the read by name
                Conv c(42, s, CELLS);
                const sm::PictureRows bad{2, 4, (int) dim / 2, rows.data()};
                const std::vector<sm::PictureRows> pics_bad{bad};
                std::vector<float> l;
                const sm::Status st = read(*mt, c, 0, tok, &l, pics_bad);
                CHECK(!st.ok && st.message.find("wide") != std::string::npos,
                      "the wrong width refuses the read: %s", st.message.c_str());
            }
            {   // a picture the prompt does not cover is left alone: the read is the no-picture read
                Conv d(43, s, CELLS);
                const sm::PictureRows past{100, 4, (int) dim, rows.data()};
                const std::vector<sm::PictureRows> pics_far{past};
                std::vector<float> l3;
                const sm::Status st = read(*mt, d, 0, tok, &l3, pics_far);
                CHECK(st.ok, "the read past the picture: %s", st.message.c_str());
                CHECK(step(*mt, {&d}, {T}, 1, {tok[0]}, lg3).ok, "the decode");
                CHECK(lg3 == lg2, "a picture the chunk does not cover leaves the read alone");
            }
            {   // a picture straddling two prefill subchunks (kReadSub 16) splices into both
                const std::vector<int32_t> tok20(20, 3);
                Conv e(44, s, CELLS), f(45, s, CELLS);
                const sm::PictureRows pr2{14, 4, (int) dim, rows.data()};
                const std::vector<sm::PictureRows> pics2{pr2};
                std::vector<float> l4, l5;
                const sm::Status se = read(*mt, e, 0, tok20, &l4, pics2);
                CHECK(se.ok, "the read straddling the subchunks: %s", se.message.c_str());
                const sm::Status sf = read(*mt, f, 0, tok20, &l5);
                CHECK(sf.ok, "the read without: %s", sf.message.c_str());
                CHECK(l4 != l5, "a picture straddling two subchunks splices into both");
            }
        }
        std::remove(prog.c_str());
        std::remove(mm.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception: %s\n", e.what());
        ++g_fail;
    }
    CHECK(sg::GlimmerModel::fallen_steps() == 0, "%lld steps fell back to the direct walk", (long long) sg::GlimmerModel::fallen_steps());
    std::printf("glimmer_model_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
