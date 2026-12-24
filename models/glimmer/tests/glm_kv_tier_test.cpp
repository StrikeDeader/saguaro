// models/glimmer/tests/glm_kv_tier_test.cpp - GL1.3: the global K/V host tier (glm_kv_tier.hpp) on gpu::fake.
//
//   A. elastic: a conversation starts at 32K cells of VRAM whatever its max context (128K or 1M, the real
//      30B's TP2 x 2 parts), the fake card's free VRAM moves by exactly the tier's bytes
//   B. growth past several window sizes (synthetic parts, a pattern per (block, position)): the window
//      doubles to its most, then slides - every written position reads back from where the layout puts
//      it (host slot = pos below split, VRAM slot = pos - split above), through many spills
//   C. the model across the window edge: the tiny pack's reads + decode steps with VRAM windows of 16 and
//      24 cells (the host tier holding the rest) vs all-VRAM - the logits
//   D. park / restore: the VRAM freed while parked, every region's bytes equal after the restore, and the
//      decode after it bitwise the never-parked twin's
#include "glimmer/ref/fixture.hpp"

#include "glimmer/glm_kv_tier.hpp"
#include "glimmer/glm_model.hpp"
#include "glimmer/glm_spec.hpp"

#include "gpu_fake.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

using namespace glimmer::ref;
namespace sm = saguaro::model;
namespace sg = saguaro::model::glimmer;
namespace ss = saguaro::sample;
namespace ex = saguaro::exec;
namespace gl = glimmer::loader;
namespace fk = maya::gpu::fake;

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

static sg::GlmTierMem fake_mem() {
    sg::GlmTierMem m;
    m.dev_alloc = [](size_t b, int dev) -> void* {
        void* p = nullptr;
        return fk::malloc_device(&p, b, dev) == fk::kSuccess ? p : nullptr;
    };
    m.dev_free = [](void* p, int) { fk::free_device(p); };
    m.host_alloc = [](size_t b) { return std::malloc(std::max<size_t>(b, 1)); };
    m.host_free = [](void* p) { std::free(p); };
    m.copy = [](void* d, const void* s, size_t b, int) { std::memmove(d, s, b); };   // one address space
    return m;
}

static size_t free_vram(int dev) {
    size_t f = 0, t = 0;
    fk::mem_get_info(&f, &t, dev);
    return f;
}

static sm::Status read(sg::GlimmerModel& m, const sm::SeqView& v, std::span<const int32_t> chunk, std::vector<float>* lg) {
    sm::ReadCtx rc;
    ss::LogitsWindow w;
    std::vector<float> host((size_t) V);
    if (lg) {
        w = ss::LogitsWindow{host.data(), 1, 1, (int) V, ss::Where::kHost};
        rc.logits = &w;
    }
    const sm::Status st = m.prefill(v, chunk, rc);
    if (lg) *lg = host;
    return st;
}
static sm::Status step1(sg::GlimmerModel& m, const sm::SeqView& v, int32_t tok, std::vector<float>& win) {
    win.assign((size_t) V, 0.0f);
    sm::HandleSet h;
    sm::StepOut out;
    out.logits = ss::LogitsWindow{win.data(), 1, 1, (int) V, ss::Where::kHost};
    sm::Step st{std::span<const sm::SeqView>(&v, 1), std::span<const int32_t>(&tok, 1), sm::StepShape{1, 1},
                sm::ScratchView{}, h};
    return m.decode(st, out);
}

// One conversation's run through a tier: reads of `chunk` tokens up to `n_read`, then single-token steps
// to T, a reserve before each call; the last read row then every step's row.
static std::vector<float> run_tier(sg::GlimmerModel& m, sg::GlmKvTier& tier, const std::vector<int32_t>& toks,
                                   int64_t n_read, int64_t chunk, int64_t* spills = nullptr) {
    std::vector<float> rows, lg, win;
    for (int64_t p = 0; p < n_read; p += chunk) {
        const int64_t n = std::min(chunk, n_read - p);
        const std::string e = tier.reserve(p + n);
        CHECK(e.empty(), "reserve(%lld): %s", (long long) (p + n), e.c_str());
        const sm::Status st = read(m, tier.view(1, p), std::span<const int32_t>(toks).subspan((size_t) p, (size_t) n),
                                   p + n == n_read ? &lg : nullptr);
        CHECK(st.ok, "read at %lld: %s", (long long) p, st.message.c_str());
    }
    rows = lg;
    for (int64_t t = n_read; t < T; ++t) {
        CHECK(tier.reserve(t + 1).empty(), "reserve before step %lld", (long long) t);
        const sm::Status st = step1(m, tier.view(1, t), toks[(size_t) t], win);
        CHECK(st.ok, "step %lld: %s", (long long) t, st.message.c_str());
        rows.insert(rows.end(), win.begin(), win.end());
    }
    if (spills) *spills = tier.spills();
    return rows;
}

static double worst_rel(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return INFINITY;
    double w = 0;
    for (size_t r = 0; r * V < a.size(); ++r) w = std::max(w, diff(a.data() + r * V, b.data() + r * V, (size_t) V).rel());
    return w;
}

// Every region's bytes (VRAM then host), in part order.
static std::vector<std::vector<uint8_t>> snapshot(const sg::GlmKvTier& t) {
    std::vector<std::vector<uint8_t>> s;
    for (const sm::PartView& v : t.parts()) {
        s.emplace_back((const uint8_t*) v.vram.base, (const uint8_t*) v.vram.base + v.vram.bytes);
        s.emplace_back((const uint8_t*) v.host.base, (const uint8_t*) v.host.base + v.host.bytes);
    }
    return s;
}

int main() {
    fk::Config fc;
    fc.vram_bytes = 16ull << 30;
    fc.device_count = 4;
    fc.numa_nodes = 2;
    fk::configure(fc);
    try {
        // ---- A. elastic at the real geometry: 32K at any max context
        {
            gl::Geometry g;
            g.vocab = 202048;
            g.embd = 6656;
            g.n_layer = 52;
            g.ffn = 19968;
            g.n_head = 32;
            g.n_kv = 2;
            g.head_dim = 128;
            g.window = 2048;
            for (int i = 0; i < 52; ++i) g.is_swa.push_back(i % 4 != 3);
            ex::Plan plan;
            for (int s = 0; s < 2; ++s) {
                ex::StagePlan sp;
                sp.devs = {2 * s, 2 * s + 1};
                sp.tp = 2;
                sp.layer_begin = 26 * s;
                sp.layer_end = 26 * (s + 1);
                plan.stages.push_back(sp);
            }
            sg::GlmPlacement pl;
            sg::GlmPlaceOpts o;
            o.ffn_align = 256;
            CHECK(sg::place(g, plan, o, &pl).empty(), "TP2 x 2 places");
            // the declaration's parts for the placement (INT4 g32 global, FP16 ring)
            sm::ModelSpec s;
            for (int i = 0; i < pl.n(); ++i) {
                sm::StatePart kv, kl;
                kv.bytes_per_cell = (uint64_t) (sg::member_global_bpc(g, pl.members[(size_t) i], glimmer::kernels::kGlmKvInt4G32));
                kl.fixed_bytes = (uint64_t) sg::member_local_fixed(g, pl.members[(size_t) i], 1);
                s.state.push_back(kv);
                s.state.push_back(kl);
            }
            const std::vector<sg::GlmTierPart> parts = sg::tier_parts(s, g, pl);
            CHECK(parts.size() == 8 && parts[0].blocks == 2 * 6 && parts[4].blocks == 2 * 7,
                  "the stages' global layers: 6 (3..23) and 7 (27..51): %lld / %lld", (long long) parts[0].blocks,
                  (long long) parts[4].blocks);
            for (int64_t maxc : {131072LL, 1048576LL}) {
                const size_t f0 = free_vram(0);
                sg::GlmTierConfig c;
                c.max_context = maxc;
                sg::GlmKvTier t(parts, c, fake_mem());
                const uint64_t want = 32768ull * parts[0].bytes_per_cell + parts[1].fixed_bytes;
                CHECK(t.vram_cells() == 32768 && t.vram_bytes(0) == want, "max %lld: card 0 holds 32K cells + its rings",
                      (long long) maxc);
                CHECK(f0 - free_vram(0) == want, "the fake card's free VRAM moved by exactly the tier's %llu B",
                      (unsigned long long) want);
                std::printf("A. max context %7lld: %.1f MiB a card at the start (1M all-VRAM would be %.0f MiB)\n",
                            (long long) maxc, want / 1048576.0, maxc * (double) parts[0].bytes_per_cell / 1048576.0);
            }
            CHECK(free_vram(0) == 16ull << 30, "the tier frees its VRAM");
        }

        // ---- B. growth past several window sizes, every position's bytes where the layout says
        {
            const int64_t blocks = 4, rb = 8, maxc = 4096;
            sm::ModelSpec s;
            sm::StatePart kv;
            kv.bytes_per_cell = (uint64_t) (blocks * rb);
            s.state.push_back(kv);
            std::vector<sg::GlmTierPart> parts(1);
            parts[0].dev = 1;
            parts[0].bytes_per_cell = kv.bytes_per_cell;
            parts[0].blocks = blocks;
            auto at = [&](const sg::GlmKvTier& t, int64_t b, int64_t pos) -> uint8_t* {
                const sm::PartView& v = t.parts()[0];
                if (pos < v.split) return (uint8_t*) v.host.base + (size_t) (b * v.host.cells + pos) * rb;
                return (uint8_t*) v.vram.base + (size_t) (b * v.vram.cells + pos - v.split) * rb;
            };
            auto mark = [](int64_t b, int64_t pos, int64_t k) { return (uint8_t) ((b * 131 + pos * 7 + k * 3) & 0xff); };
            for (int64_t window : {64LL, 256LL, 1000LL, 4096LL}) {
                sg::GlmTierConfig c;
                c.max_context = maxc;
                c.start_cells = 16;
                c.window_cells = window;
                sg::GlmKvTier t(parts, c, fake_mem());
                int64_t written = 0, bad = 0, max_vc = 0;
                while (written < maxc) {
                    const int64_t n = std::min<int64_t>(37, maxc - written);
                    if (!t.reserve(written + n).empty()) {
                        ++bad;
                        break;
                    }
                    for (int64_t p = written; p < written + n; ++p)
                        for (int64_t b = 0; b < blocks; ++b)
                            for (int64_t k = 0; k < rb; ++k) at(t, b, p)[k] = mark(b, p, k);
                    written += n;
                    max_vc = std::max(max_vc, t.vram_cells());
                    for (int64_t p = 0; p < written; ++p)
                        for (int64_t b = 0; b < blocks; ++b)
                            for (int64_t k = 0; k < rb; ++k) bad += at(t, b, p)[k] != mark(b, p, k);
                }
                CHECK(bad == 0, "window %lld: every position reads back through the growth (%lld bad)", (long long) window,
                      (long long) bad);
                CHECK(max_vc <= window && t.vram_cells() == std::min<int64_t>(window, maxc), "window %lld: VRAM %lld cells at most",
                      (long long) window, (long long) max_vc);
                CHECK(t.split() + t.vram_cells() >= maxc, "the whole context addressable at the end");
                CHECK(t.vram_bytes(1) == (uint64_t) t.vram_cells() * kv.bytes_per_cell, "the VRAM is the window only");
                std::printf("B. window %4lld: %lld spills, split %lld, host %llu B, VRAM %llu B\n", (long long) window,
                            (long long) t.spills(), (long long) t.split(), (unsigned long long) t.host_bytes(),
                            (unsigned long long) t.vram_bytes(1));
                if (window < maxc) CHECK(t.spills() > 0, "a window below the context spills");
                CHECK(!t.reserve(maxc + 1).empty(), "past the max context: refused");
            }
        }

        // ---- E. (review S3) a card that refuses a growth: the window stays where it is on EVERY part and slides
        //      from then on - no throw, no part half grown, every position still where the layout puts it; a
        //      host that refuses the tier's next cells is a refusal reserve() names, not an exception
        {
            const int64_t blocks = 2, rb = 8, maxc = 2048, cap_cells = 64;
            std::vector<sg::GlmTierPart> parts(2);
            for (int i = 0; i < 2; ++i) {
                parts[(size_t) i].dev = 1 + i;
                parts[(size_t) i].bytes_per_cell = (uint64_t) (blocks * rb);
                parts[(size_t) i].blocks = blocks;
            }
            sg::GlmTierMem mem = fake_mem();
            const size_t limit = (size_t) cap_cells * (size_t) (blocks * rb);
            mem.dev_alloc = [limit](size_t b, int dev) -> void* {   // card 2 holds no region past 64 cells
                if (dev == 2 && b > limit) return nullptr;
                void* p = nullptr;
                return fk::malloc_device(&p, b, dev) == fk::kSuccess ? p : nullptr;
            };
            sg::GlmTierConfig c;
            c.max_context = maxc;
            c.start_cells = 16;
            c.window_cells = 512;
            sg::GlmKvTier t(parts, c, mem);
            auto at = [&](size_t part, int64_t b, int64_t pos) -> uint8_t* {
                const sm::PartView& v = t.parts()[part];
                if (pos < v.split) return (uint8_t*) v.host.base + (size_t) (b * v.host.cells + pos) * rb;
                return (uint8_t*) v.vram.base + (size_t) (b * v.vram.cells + pos - v.split) * rb;
            };
            int64_t written = 0, bad = 0, uneven = 0;
            std::string why;
            while (written < maxc && why.empty()) {
                const int64_t n = std::min<int64_t>(29, maxc - written);
                why = t.reserve(written + n);
                if (!why.empty()) break;
                uneven += t.parts()[0].vram.cells != t.parts()[1].vram.cells || t.parts()[0].split != t.parts()[1].split;
                for (size_t part = 0; part < 2; ++part)
                    for (int64_t p = written; p < written + n; ++p)
                        for (int64_t b = 0; b < blocks; ++b) at(part, b, p)[0] = (uint8_t) (p * 5 + b + 17 * part);
                written += n;
            }
            for (size_t part = 0; part < 2; ++part)
                for (int64_t p = 0; p < written; ++p)
                    for (int64_t b = 0; b < blocks; ++b) bad += at(part, b, p)[0] != (uint8_t) (p * 5 + b + 17 * part);
            CHECK(why.empty() && written == maxc, "a refused growth slides instead (%s)", why.c_str());
            CHECK(uneven == 0, "every part's window the same size after each reserve (%lld uneven)", (long long) uneven);
            CHECK(t.vram_cells() == cap_cells && t.window_limit() == cap_cells,
                  "the window stays at the %lld cells the card holds: %lld", (long long) cap_cells, (long long) t.vram_cells());
            CHECK(bad == 0 && t.spills() > 0, "every position reads back through the slides (%lld bad, %lld spills)",
                  (long long) bad, (long long) t.spills());

            sg::GlmTierMem nohost = fake_mem();
            nohost.host_alloc = [](size_t) -> void* { return nullptr; };
            sg::GlmTierConfig c2 = c;
            c2.window_cells = 32;
            sg::GlmKvTier t2(parts, c2, nohost);
            CHECK(t2.reserve(32).empty(), "the window alone holds the first 32 positions");
            const int64_t split0 = t2.split();
            const std::string w2 = t2.reserve(64);
            CHECK(!w2.empty() && t2.split() == split0 && t2.parts()[0].split == t2.parts()[1].split,
                  "a host that refuses the tier: reserve names it, nothing moved (%s)", w2.c_str());
            std::printf("E. a card refusing the growth: window %lld cells, %lld spills; a host refusing: %s\n",
                        (long long) t.vram_cells(), (long long) t.spills(), w2.c_str());
        }

        // ---- F. (review F2) a window whose first cells a card refuses: every reserve names the refusal, none
        //      spins; once the card has room the next reserve grows it
        {
            std::vector<sg::GlmTierPart> parts(2);
            for (int i = 0; i < 2; ++i) {
                parts[(size_t) i].dev = 1 + i;
                parts[(size_t) i].bytes_per_cell = 16;
                parts[(size_t) i].blocks = 2;
            }
            bool refuse = true;
            sg::GlmTierMem mem = fake_mem();
            mem.dev_alloc = [&refuse](size_t b, int dev) -> void* {   // card 2: no cells at all while refusing
                if (refuse && dev == 2 && b > 1) return nullptr;
                void* p = nullptr;
                return fk::malloc_device(&p, b, dev) == fk::kSuccess ? p : nullptr;
            };
            sg::GlmTierConfig c;
            c.max_context = 256;
            c.start_cells = 0;
            c.window_cells = 64;
            sg::GlmKvTier t(parts, c, mem);
            const std::string w1 = t.reserve(8);
            const std::string w2 = t.reserve(8);
            CHECK(!w1.empty() && !w2.empty() && t.vram_cells() == 0,
                  "first cells refused: every reserve names it (%s / %s)", w1.c_str(), w2.c_str());
            refuse = false;
            CHECK(t.reserve(8).empty() && t.addressable() >= 8, "the card has room again: the window grows (%lld)",
                  (long long) t.addressable());
            std::printf("F. first cells refused: \"%s\", then grown to %lld cells\n", w2.c_str(), (long long) t.vram_cells());
        }

        // ---- G. (review F3) a refusal that passes: the window grows again after kRegrowSpills slides, and a
        //      park / restore forgets the refusal - a transient refusal does not shrink a conversation for life
        {
            const int64_t blocks = 2, rb = 8, cap_cells = 64;
            std::vector<sg::GlmTierPart> parts(2);
            for (int i = 0; i < 2; ++i) {
                parts[(size_t) i].dev = 1 + i;
                parts[(size_t) i].bytes_per_cell = (uint64_t) (blocks * rb);
                parts[(size_t) i].blocks = blocks;
            }
            bool refuse = true;
            const size_t limit = (size_t) cap_cells * (size_t) (blocks * rb);
            sg::GlmTierMem mem = fake_mem();
            mem.dev_alloc = [&refuse, limit](size_t b, int dev) -> void* {
                if (refuse && dev == 2 && b > limit) return nullptr;
                void* p = nullptr;
                return fk::malloc_device(&p, b, dev) == fk::kSuccess ? p : nullptr;
            };
            sg::GlmTierConfig c;
            c.max_context = 4096;
            c.start_cells = 16;
            c.window_cells = 512;
            c.chunk_cells = 32;
            sg::GlmKvTier t(parts, c, mem);
            auto at = [&](size_t part, int64_t b, int64_t pos) -> uint8_t* {
                const sm::PartView& v = t.parts()[part];
                if (pos < v.split) return (uint8_t*) v.host.base + (size_t) (b * v.host.cells + pos) * rb;
                return (uint8_t*) v.vram.base + (size_t) (b * v.vram.cells + pos - v.split) * rb;
            };
            int64_t written = 0;
            std::string why;
            auto write_to = [&](int64_t upto) {
                while (written < upto && why.empty()) {
                    const int64_t n = std::min<int64_t>(29, upto - written);
                    why = t.reserve(written + n);
                    if (!why.empty()) break;
                    for (size_t part = 0; part < 2; ++part)
                        for (int64_t p = written; p < written + n; ++p)
                            for (int64_t b = 0; b < blocks; ++b) at(part, b, p)[0] = (uint8_t) (p * 7 + b + 13 * part);
                    written += n;
                }
            };
            write_to(200);
            const int64_t capped = t.window_limit();
            refuse = false;
            write_to(2048);
            int64_t bad = 0;
            for (size_t part = 0; part < 2; ++part)
                for (int64_t p = 0; p < written; ++p)
                    for (int64_t b = 0; b < blocks; ++b) bad += at(part, b, p)[0] != (uint8_t) (p * 7 + b + 13 * part);
            CHECK(capped == cap_cells, "the refusal caps the window at %lld: %lld", (long long) cap_cells, (long long) capped);
            CHECK(why.empty() && t.window_limit() == 512 && t.vram_cells() == 512,
                  "the card has room again: the window grows to its most after the slides (%lld cells, %s)",
                  (long long) t.vram_cells(), why.c_str());
            CHECK(bad == 0, "every position reads back through the regrowth (%lld bad)", (long long) bad);

            refuse = true;
            sg::GlmKvTier t2(parts, c, mem);
            CHECK(t2.reserve(100).empty() && t2.window_limit() == cap_cells, "a second conversation capped at %lld",
                  (long long) cap_cells);
            refuse = false;
            t2.park();
            t2.restore();
            const int64_t vc0 = t2.vram_cells();
            CHECK(t2.window_limit() == 512 && t2.reserve(t2.addressable() + 1).empty() && t2.vram_cells() > vc0,
                  "park / restore forgets the refusal: the window grows at once (%lld -> %lld)", (long long) vc0,
                  (long long) t2.vram_cells());
            std::printf("G. a refusal that passes: capped %lld, regrown to %lld; after a park / restore %lld\n",
                        (long long) capped, (long long) t.vram_cells(), (long long) t2.vram_cells());
        }

        // ---- H. (review F4) a restore a card refuses: nothing allocated is kept, the conversation stays parked
        //      with its bytes, and a later restore brings them back
        {
            std::vector<sg::GlmTierPart> parts(2);
            for (int i = 0; i < 2; ++i) {
                parts[(size_t) i].dev = 1 + i;
                parts[(size_t) i].bytes_per_cell = 16;
                parts[(size_t) i].blocks = 2;
            }
            bool refuse = false;
            sg::GlmTierMem mem = fake_mem();
            mem.dev_alloc = [&refuse](size_t b, int dev) -> void* {
                if (refuse && dev == 2) return nullptr;
                void* p = nullptr;
                return fk::malloc_device(&p, b, dev) == fk::kSuccess ? p : nullptr;
            };
            sg::GlmTierConfig c;
            c.max_context = 256;
            c.start_cells = 32;
            sg::GlmKvTier t(parts, c, mem);
            CHECK(t.reserve(40).empty(), "the window holds 40 positions");
            for (const sm::PartView& v : t.parts())
                for (uint64_t k = 0; k < v.vram.bytes; ++k) ((uint8_t*) v.vram.base)[k] = (uint8_t) (k * 3 + 1);
            const auto before = snapshot(t);
            t.park();
            const size_t f1 = free_vram(1);
            refuse = true;
            bool threw = false;
            try {
                t.restore();
            } catch (const std::exception&) {
                threw = true;
            }
            CHECK(threw && t.parked() && free_vram(1) == f1,
                  "a refused restore throws, stays parked, keeps no VRAM (card 1 free %zu -> %zu)", f1, free_vram(1));
            refuse = false;
            t.restore();
            CHECK(!t.parked() && snapshot(t) == before, "the next restore brings every byte back");
            std::printf("H. a refused restore: %s, then restored bitwise\n", threw ? "thrown, still parked" : "NOT THROWN");
        }

        // ---- C / D. the model across the window edge, park / restore
        {
            const Golden g(fixture("tiny-glimmer.full.gld"));
            const std::vector<int32_t> toks = g.tokens();
            sm::ModelConfig cfg;
            cfg.pack = fixture("tiny-glimmer.gguf");
            cfg.drafter = true;
            sg::GlimmerModel m(cfg);
            const sm::Status bs = m.bind(sm::Model::BindInput{});
            CHECK(bs.ok, "bind: %s", bs.message.c_str());
            const gl::Pack pack = gl::load_pack(cfg.pack, "", "");
            const std::vector<sg::GlmTierPart> parts = sg::tier_parts(m.spec(), pack.geo, m.placement());
            CHECK(parts.size() == 3 && parts[0].blocks == 2 && parts[1].bytes_per_cell == 0,
                  "the tiny pack's tier parts: kv_global (1 global layer: 2 blocks), kv_local, drafter_kv");
            auto tier = [&](int64_t window) {
                sg::GlmTierConfig c;
                c.max_context = 64;
                c.start_cells = 8;
                c.window_cells = window;
                c.chunk_cells = 8;
                return std::make_unique<sg::GlmKvTier>(parts, c, fake_mem());
            };
            auto all = tier(64);
            const std::vector<float> ref = run_tier(m, *all, toks, 30, 8);
            CHECK(all->split() == 0, "all-VRAM: no host tier");
            const double r0 = diff(ref.data(), g.at("llama.logits").f.data() + 29 * V, (size_t) V).rel();
            CHECK(r0 <= BAR, "the all-VRAM tier's read vs the golden row 29: %.3g", r0);
            for (int64_t w : {16LL, 24LL}) {
                auto t = tier(w);
                int64_t sp = 0;
                const std::vector<float> got = run_tier(m, *t, toks, 30, 8, &sp);
                const double r = worst_rel(got, ref);
                std::printf("C. window %lld (+ host tier): %lld spills, split %lld at the end, logits %s (worst rel %.3g)\n",
                            (long long) w, (long long) sp, (long long) t->split(), got == ref ? "bitwise" : "within", r);
                CHECK(sp > 0 && t->split() > 0, "window %lld: the host tier holds the oldest positions", (long long) w);
                CHECK(r <= BAR, "window %lld: decode across the window edge vs all-VRAM within %.0e: %.3g", (long long) w,
                      BAR, r);
            }

            // the host tier under a placement: TP2 x 2 on four fake cards, every member's kv_global sliding
            {
                ex::Plan plan;
                for (int st = 0; st < 2; ++st) {
                    ex::StagePlan sp;
                    sp.devs = {2 * st, 2 * st + 1};
                    sp.tp = 2;
                    sp.layer_begin = 2 * st;
                    sp.layer_end = 2 * st + 2;
                    sp.within = ex::CommKind::Peer;
                    plan.stages.push_back(sp);
                }
                sg::GlmPlacement pl;
                sg::GlmPlaceOpts o;
                o.drafter = true;
                CHECK(sg::place(pack.geo, plan, o, &pl).empty(), "tiny TP2 x 2 places");
                sg::GlimmerModel mp(cfg, sg::KvOverride{}, &pl);
                CHECK(mp.bind(sm::Model::BindInput{}).ok, "the TP2 x 2 bind");
                const std::vector<sg::GlmTierPart> pp = sg::tier_parts(mp.spec(), pack.geo, mp.placement());
                CHECK(pp.size() == 9 && pp[0].bytes_per_cell == 0 && pp[4].blocks == 2 && pp[4].dev == 2,
                      "TP2 x 2: the first stage has no global layer, the second's cards hold its 2 blocks");
                sg::GlmTierConfig c;
                c.max_context = 64;
                c.start_cells = 8;
                c.window_cells = 16;
                c.chunk_cells = 8;
                sg::GlmKvTier t(pp, c, fake_mem());
                const std::vector<float> got = run_tier(mp, t, toks, 30, 8);
                const double r = worst_rel(got, ref);
                std::printf("C. TP2 x 2, window 16 (+ host tier): split %lld, worst rel %.3g vs one card all-VRAM\n",
                            (long long) t.split(), r);
                CHECK(t.split() > 0 && r <= BAR, "TP2 x 2 across the window edge within the bar: %.3g", r);
            }

            // D. park / restore: two twins, one parked between the read and the steps
            auto a = tier(16), b = tier(16);
            std::vector<float> lg;
            for (auto* t : {a.get(), b.get()})
                for (int64_t p = 0; p < 30; p += 8) {
                    const int64_t n = std::min<int64_t>(8, 30 - p);
                    t->reserve(p + n);
                    read(m, t->view(1, p), std::span<const int32_t>(toks).subspan((size_t) p, (size_t) n), nullptr);
                }
            const auto before = snapshot(*a);
            const uint64_t held = a->vram_bytes(0);
            const size_t f0 = free_vram(0);
            a->park();
            CHECK(a->parked() && a->vram_bytes(0) == 0 && free_vram(0) == f0 + held,
                  "parked: the conversation's %llu B of VRAM are free", (unsigned long long) held);
            CHECK(!a->reserve(31).empty(), "a parked conversation refuses a reserve");
            a->restore();
            CHECK(!a->parked() && snapshot(*a) == before, "restore: every region's bytes equal (bitwise round trip)");
            std::vector<float> wa, wb;
            bool same = true;
            for (int64_t t = 30; t < T; ++t) {
                a->reserve(t + 1);
                b->reserve(t + 1);
                step1(m, a->view(1, t), toks[(size_t) t], wa);
                step1(m, b->view(1, t), toks[(size_t) t], wb);
                same = same && wa == wb;
            }
            CHECK(same, "the decode after a park / restore is bitwise the never-parked twin's");
            std::printf("D. park / restore: %llu B parked and back, decode bitwise %s\n", (unsigned long long) held,
                        same ? "equal" : "DIFFERENT");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        ++g_fail;
    }
    std::printf("glimmer_kv_tier_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
