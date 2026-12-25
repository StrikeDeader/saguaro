// The wide prompt read against the walk, and the shared drafter pass against one chat at a time, on real cards with
// the real pack: glm_read_device_test --pack <gguf> [--devices 0,1].  77: no pack or card.  About a minute on two T4.
#include "glimmer/glm_model.hpp"
#include "glimmer/glm_spec.hpp"

#include "saguaro/conv/store.hpp"
#include "saguaro/kernels/f16_bits.hpp"
#include "saguaro/mem/part_memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace sm = saguaro::model;
namespace sg = saguaro::model::glimmer;
namespace gk = ::glimmer::kernels;
namespace mem = saguaro::mem;
namespace conv = saguaro::conv;

namespace {

int g_fail = 0;
#define CHECK(c, ...)                                         \
    do {                                                      \
        if (!(c)) {                                           \
            ++g_fail;                                         \
            std::printf("FAIL %d: ", __LINE__);               \
            std::printf(__VA_ARGS__);                         \
            std::printf("\n");                                \
        }                                                     \
    } while (0)

constexpr int kChats = 9;       // (one more than a drafter pass takes)
constexpr double kKvBar = 0.25, kMeanBar = 0.05;   // relative error of a position's vectors: any one, and on average

std::vector<int32_t> prompt_of(uint32_t seed, int64_t n) {
    std::mt19937 g(seed);
    std::vector<int32_t> t;
    while ((int64_t) t.size() < n) {   // phrases that come back, so that the global layers have something to find
        const int32_t a = (int32_t) (1000 + g() % 60000);
        for (int i = 0; i < 12 && (int64_t) t.size() < n; ++i) t.push_back(a + i * 7);
        if (t.size() > 60 && g() % 3 == 0)
            for (int i = 0; i < 24 && (int64_t) t.size() < n; ++i) t.push_back(t[t.size() - 50]);
    }
    return t;
}

// One conversation's state after a read, on the host, and the read's last logits.
struct Snap {
    std::vector<std::vector<uint8_t>> parts;
    std::vector<int64_t> cells;
    std::vector<float> logits;
};

struct Case {
    const char* name;
    std::vector<int64_t> calls;   // the read's calls, one after another
};

struct Rig {
    std::unique_ptr<mem::PartMemory> mem = mem::make_device_part_memory();
    sm::ModelConfig cfg;
    sm::ModelSpec spec;
    std::unique_ptr<sg::GlimmerModel> model;
    std::unique_ptr<conv::Store> store;
    float* window = nullptr;
    int head_dev = 0;

    Rig(const std::string& pack, const std::vector<int>& devs, bool wide) {
        cfg.pack = pack;
        cfg.devices = devs;
        cfg.parallel = kChats;
        cfg.max_context = 8192;
        cfg.wide_read = wide;
        spec = sg::describe_config(cfg);
        model = std::make_unique<sg::GlimmerModel>(cfg);
        const sm::Status st = model->bind({});
        CHECK(st.ok, "bind: %s", st.message.c_str());
        if (!st.ok) return;
        CHECK((model->read_chunk() > 0) == wide, "the read is %s", model->read_chunk() > 0 ? "wide" : "the walk");
        conv::StoreConfig sc;
        sc.initial_cells = 4096;
        sc.max_cells = cfg.max_context;
        sc.resident = kChats;
        sc.identity = conv::spec_identity(spec, "read-test");
        for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : p.dev);
        store = std::make_unique<conv::Store>(spec, *mem, sc);
        head_dev = spec.placement->logits_dev;
        window = (float*) mem->alloc(head_dev, (size_t) spec.info.vocab * sizeof(float));
        CHECK(window, "the logits window");
    }
    ~Rig() {
        store.reset();
        if (window) mem->release(window, head_dev);
    }

    conv::Record* read(const std::vector<int32_t>& t, const std::vector<int64_t>& calls, std::vector<float>* logits) {
        std::string err;
        conv::Record* r = store->create(0, err);
        CHECK(r && store->ensure_cells(*r, (int64_t) t.size() + 32, err), "a conversation: %s", err.c_str());
        if (!r) return nullptr;
        int64_t pos = 0;
        for (const int64_t n : calls) {
            sm::SeqView v;
            v.conv = r->id, v.pos = pos, v.kv = store->kv(*r);
            saguaro::sample::LogitsWindow lw;
            lw.rows = window, lw.n_rows = 1, lw.width = 1, lw.vocab = (int) spec.info.vocab;
            lw.where = saguaro::sample::Where::kDevice;
            sm::ReadCtx rc;
            rc.logits = &lw;
            const sm::Status st = model->prefill(v, std::span<const int32_t>(t).subspan((size_t) pos, (size_t) n), rc);
            CHECK(st.ok, "prefill at %lld: %s", (long long) pos, st.message.c_str());
            pos += n;
        }
        r->fed.assign(t.begin(), t.begin() + pos);
        if (logits) {
            logits->resize((size_t) spec.info.vocab);
            CHECK(mem->copy(logits->data(), -1, window, head_dev, logits->size() * sizeof(float)), "the logits' copy");
        }
        return r;
    }

    Snap snap(const Case& c) {
        int64_t n = 0;
        for (const int64_t k : c.calls) n += k;
        Snap s;
        conv::Record* r = read(prompt_of((uint32_t) n, n), c.calls, &s.logits);
        if (!r) return s;
        for (const sm::PartView& p : store->kv(*r).parts) {
            s.parts.emplace_back(p.vram.bytes);
            s.cells.push_back(p.vram.cells);
            if (p.vram.bytes) CHECK(mem->copy(s.parts.back().data(), -1, p.vram.base, p.vram.dev, p.vram.bytes), "a part's copy");
        }
        store->drop(*r);
        return s;
    }
};

void load(const uint8_t* rec, int fmt, int64_t hd, float* out) {
    for (int64_t d = 0; d < hd; ++d)
        out[d] = fmt == gk::kGlmKvInt4G32 ? gk::glm_int4_g32_load(rec, hd, d)
                                          : maya::kernels::glm_kv_load(rec, (maya::kernels::GlmKvFmt) fmt, hd, d);
}

// The difference of `count` runs (layer x side) at the slots `at`: the worst position's and the mean's relative error.
struct Diff {
    double worst = 0, sum = 0;
    int64_t n = 0, run = 0, slot = 0;
    void add(double e, int64_t b, int64_t s) {
        if (!(e <= worst)) worst = e, run = b, slot = s;
        sum += e;
        ++n;
    }
    double mean() const { return n ? sum / (double) n : 0; }
};

double rel(const uint8_t* a, const uint8_t* b, int fmt, int64_t hd, int64_t vecs, int64_t stride) {
    std::vector<float> x((size_t) hd), y((size_t) hd);
    double num = 0, den = 0;
    for (int64_t v = 0; v < vecs; ++v) {
        load(a + v * stride, fmt, hd, x.data());
        load(b + v * stride, fmt, hd, y.data());
        for (int64_t d = 0; d < hd; ++d) num += std::pow((double) x[(size_t) d] - y[(size_t) d], 2), den += (double) y[(size_t) d] * y[(size_t) d];
    }
    return den > 0 ? std::sqrt(num / den) : num > 0 ? 1e9 : 0;
}

void compare(const Rig& r, const Case& c, const Snap& a, const Snap& b, const ::glimmer::loader::Pack& pack) {
    int64_t n = 0;
    for (const int64_t k : c.calls) n += k;
    const int64_t hd = pack.geo.head_dim, window = pack.geo.window;
    const sg::KvFormats fmt = sg::kv_formats(pack, {});
    const auto& pl = r.model->placement();
    Diff global, local, draft;
    for (int mi = 0; mi < pl.n(); ++mi) {
        const int64_t kv = pl.members[(size_t) mi].kv_n;
        const size_t g = (size_t) sg::part_global(mi), l = (size_t) sg::part_local(mi);
        const auto walk = [&](size_t part, int f, int64_t slots, int64_t from, Diff& d) {
            const int64_t rec = sg::kv_record_bytes(f, hd), run = slots * kv * rec;
            for (int64_t q = 0; run > 0 && (q + 1) * run <= (int64_t) a.parts[part].size(); ++q)
                for (int64_t p = from; p < n; ++p) {
                    const int64_t at = q * run + p % slots * kv * rec;
                    d.add(rel(a.parts[part].data() + at, b.parts[part].data() + at, f, hd, kv, rec), q, p);
                }
        };
        walk(g, fmt.global, a.cells[g], 0, global);
        walk(l, fmt.ring, gk::glm_ring_capacity(window), std::max<int64_t>(0, n - window), local);
    }
    const auto& dg = pack.dgeo;
    const int64_t slots = dg.window + dg.block_size, vec = dg.head_dim * 4;
    const size_t dp = (size_t) sg::part_drafter(pl);
    for (int64_t q = 0; q < dg.n_layer * 2; ++q)
        for (int64_t p = std::max<int64_t>(0, n - dg.window); p < n; ++p) {
            const int64_t at = (q * dg.n_kv * slots + p % slots) * vec;
            draft.add(rel(a.parts[dp].data() + at, b.parts[dp].data() + at, maya::kernels::kGlmKvF32, dg.head_dim, dg.n_kv, slots * vec), q, p);
        }
    // the distribution after the prompt
    double kl = 0, za = 0, zb = 0;
    const float ma = *std::max_element(a.logits.begin(), a.logits.end()), mb = *std::max_element(b.logits.begin(), b.logits.end());
    for (size_t i = 0; i < a.logits.size(); ++i) za += std::exp((double) a.logits[i] - ma), zb += std::exp((double) b.logits[i] - mb);
    for (size_t i = 0; i < a.logits.size(); ++i) {
        const double la = a.logits[i] - ma - std::log(za), lb = b.logits[i] - mb - std::log(zb);
        kl += std::exp(lb) * (lb - la);
    }
    std::printf("%-22s KL %.5f; error worst / mean: global %.3f / %.4f, ring %.3f / %.4f, drafter %.3f / %.4f\n", c.name, kl,
                global.worst, global.mean(), local.worst, local.mean(), draft.worst, draft.mean());
    std::fflush(stdout);
    CHECK(std::isfinite(kl) && kl < 0.05, "%s: the last logits differ, KL %g", c.name, kl);
    for (const auto& [name, d] : std::map<std::string, Diff>{{"global K/V", global}, {"ring", local}, {"drafter ring", draft}}) {
        CHECK(d.n > 0, "%s: no %s compared", c.name, name.c_str());
        CHECK(d.worst < kKvBar && d.mean() < kMeanBar, "%s: %s differs by %g (mean %g), worst in run %lld at position %lld", c.name,
              name.c_str(), d.worst, d.mean(), (long long) d.run, (long long) d.slot);
    }
}

void draft_chats(Rig& r) {
    auto* d = r.model->drafter();
    CHECK(d, "the pack's drafter");
    if (!d) return;
    const int D = d->max_drafts();
    std::vector<conv::Record*> recs;
    std::vector<int32_t> anchors;
    for (int i = 0; i < kChats; ++i) {
        const int64_t n = 200 + 137 * i;   // (every chat at its own depth)
        const auto t = prompt_of(100 + (uint32_t) i, n + 1);
        recs.push_back(r.read(std::vector<int32_t>(t.begin(), t.end() - 1), {n}, nullptr));
        anchors.push_back(t.back());
        if (!recs.back()) return;
    }
    const auto propose = [&](int from, int m, std::vector<int32_t>& tok, std::vector<float>& q) {
        std::vector<sm::spec::DraftReq> reqs((size_t) m);
        for (int i = 0; i < m; ++i) {
            conv::Record& rec = *recs[(size_t) (from + i)];
            auto& a = reqs[(size_t) i];
            a.row.conv = rec.id, a.row.pos = (int64_t) rec.fed.size(), a.row.kv = r.store->kv(rec);
            a.anchor = anchors[(size_t) (from + i)], a.max_drafts = D;
        }
        std::vector<int> n((size_t) m);
        tok.assign((size_t) (m * D), -1), q.assign((size_t) (m * D), 0);
        sm::spec::DraftOut out{tok, q, n, D, nullptr};
        const sm::Status st = d->propose(reqs, out);
        CHECK(st.ok, "propose for %d: %s", m, st.message.c_str());
        for (const int k : n) CHECK(k == D, "%d drafts of %d", k, D);
    };
    std::vector<int32_t> one, t;
    std::vector<float> one_q, q;
    for (int i = 0; i < kChats; ++i) {
        propose(i, 1, t, q);
        one.insert(one.end(), t.begin(), t.end()), one_q.insert(one_q.end(), q.begin(), q.end());
    }
    for (const int m : {2, 4, kChats}) {
        propose(0, m, t, q);
        int differ = 0;
        double worst = 0;
        for (int i = 0; i < m; ++i)
            for (int k = 0; k < D; ++k) {
                const size_t at = (size_t) (i * D + k);
                if (t[at] != one[at]) {   // (a later draft follows from the one before: the chat counts once)
                    ++differ;
                    break;
                }
                worst = std::max(worst, (double) std::fabs(q[at] - one_q[at]));
            }
        std::printf("drafts for %d chats at once: %d chats differ from alone, probability off by at most %.4f\n", m, differ, worst);
        CHECK(differ == 0 && worst < 0.02, "%d chats at once draft something else than alone", m);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string pack;
    std::vector<int> devs{0, 1};
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--pack")) pack = argv[i + 1];
        else if (!std::strcmp(argv[i], "--devices")) {
            devs.clear();
            for (const char* p = argv[i + 1]; *p; p += *p == ',') devs.push_back((int) std::strtol(p, (char**) &p, 10));
        }
    }
    if (pack.empty()) {
        std::printf("no --pack: skipped\n");
        return 77;
    }
    try {
        // one pass or a part of one, a whole read chunk's edges, past the ring's and the drafter's windows, and a
        // conversation that goes on from inside a pass
        const std::vector<Case> cases = {{"255", {255}}, {"256", {256}}, {"257", {257}}, {"2047", {2047}}, {"2049", {2049}},
                                         {"2100", {2100}}, {"300 + 700", {300, 700}}, {"5 + 1100 + 1", {5, 1100, 1}}};
        const ::glimmer::loader::Pack info = ::glimmer::loader::load_pack(pack, "", "");
        std::vector<Snap> wide;
        {
            Rig r(pack, devs, true);
            if (g_fail) return 1;
            for (const Case& c : cases) wide.push_back(r.snap(c));
            draft_chats(r);
        }
        Rig r(pack, devs, false);
        if (g_fail) return 1;
        for (size_t i = 0; i < cases.size(); ++i) compare(r, cases[i], wide[i], r.snap(cases[i]), info);
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        ++g_fail;
    }
    std::printf("glm_read_device_test: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
