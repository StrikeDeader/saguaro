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
#include <tuple>
#include <memory>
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

// Half a page of prose and code in the pack's tokens: on random ones a rounding difference grows into another text.
const int32_t kText[] = {
    954, 174266, 13587, 125223, 29756, 26, 95107, 67904, 2064, 3632, 3020, 96034, 24, 341, 1809, 1472, 5051,
    1814, 32977, 436, 290, 62857, 24, 287, 4772, 262, 3043, 341, 96105, 1509, 290, 15040, 26, 5615, 3096, 290,
    11078, 1808, 4651, 18860, 618, 79192, 39, 290, 1453, 2064, 42012, 290, 343, 132410, 341, 3129, 702, 16795,
    26, 352, 23203, 436, 262, 67921, 27287, 328, 5528, 2093, 290, 1232, 24, 180009, 2093, 24, 341, 59879, 1020,
    290, 45364, 12315, 290, 6408, 1574, 1361, 3453, 290, 3362, 24, 5372, 262, 31261, 341, 26602, 220, 31, 26,
    1226, 537, 56586, 24, 1740, 2491, 290, 22691, 3690, 6837, 26, 10986, 6650, 3453, 1809, 182683, 1780, 10612,
    26, 1862, 262, 1600, 26327, 24, 2395, 1492, 2038, 1660, 38, 2167, 50180, 1327, 290, 2017, 341, 290, 1978,
    26, 589, 1023, 3649, 7390, 290, 13467, 1133, 310, 262, 1750, 24, 537, 4748, 1435, 290, 1750, 373, 8728,
    1574, 1251, 13467, 47683, 1960, 277, 2698, 319, 4748, 198, 277, 393, 326, 310, 2862, 600, 322, 563, 2698,
    373, 4748, 537, 326, 1299, 2698, 600, 370, 2698, 319, 326, 198, 277, 677, 2698, 368, 35754, 79570, 1435,
    536, 191782, 24, 1063, 373, 5959, 15891, 92832, 341, 5959, 56932, 52330, 310, 22903, 26, 3937, 3544, 10628,
    35381, 536, 373, 552, 1492, 24587, 363, 24, 1017, 262, 36454, 190166, 610, 290, 2799, 24, 20337, 1278, 24,
    341, 1740, 191782, 610, 290, 5555, 2562, 24, 21744, 11830, 3427, 3649, 1901, 15913, 44808, 6031, 14033, 26};

// The text read from another place each time, over and over.
std::vector<int32_t> prompt_of(uint32_t seed, int64_t n) {
    constexpr size_t N = sizeof kText / sizeof *kText;
    std::vector<int32_t> t((size_t) n);
    for (size_t i = 0; i < t.size(); ++i) t[i] = kText[(seed * 37 + i) % N];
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
    std::vector<uint64_t> at_start;   // the cards' memory in use before the load

    Rig(const std::string& pack, const std::vector<int>& devs, bool wide) {
        cfg.pack = pack;
        cfg.devices = devs;
        cfg.parallel = kChats;
        cfg.max_context = 8192;
        cfg.wide_read = wide;
        cfg.step_shapes = [](int, int width) {
            std::vector<sm::StepShape> shapes;
            for (const int R : {1, 2, 4, kChats})
                for (const int w : {1, 2, 3, 4, 6, 8, width}) shapes.push_back({R, w});
            return shapes;
        };
        spec = sg::describe_config(cfg);
        at_start = in_use();
        model = std::make_unique<sg::GlimmerModel>(cfg);
        mem::PlanResult plan;   // (the rows it sizes the steps for)
        plan.parallel = kChats;
        const sm::Status st = model->bind({&plan, nullptr});
        CHECK(st.ok, "bind: %s", st.message.c_str());
        if (!st.ok) return;
        memory("loaded", 0);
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

    std::vector<uint64_t> in_use() {
        std::vector<uint64_t> u;
        for (const int d : cfg.devices) {
            size_t fr = 0, tot = 0;
            mem->mem_info(d, &fr, &tot);
            u.push_back(tot - fr);
        }
        return u;
    }
    // The load's bytes on each card against the plan's; `window`: the head card's logits window beside them.
    void memory(const char* when, uint64_t window) {
        const std::vector<uint64_t> now = in_use();
        for (const sm::DevicePlace& p : spec.placement->devices) {
            const size_t i = (size_t) (std::find(cfg.devices.begin(), cfg.devices.end(), p.dev) - cfg.devices.begin());
            uint64_t used = now[i] - at_start[i], state = p.dev == head_dev ? window : 0;
            if (store)
                for (conv::Record* r : store->records()) {
                    const auto v = store->kv(*r).parts;
                    for (const sm::PartView& q : v)
                        if (q.vram.dev == p.dev) state += (q.vram.bytes + (2u << 20) - 1) >> 21 << 21;
                }
            used -= std::min(used, state);
            const uint64_t booked = p.weight_bytes + p.work_bytes + p.slack_bytes + p.scratch_bytes;
            std::printf("card %d %s: %.0f MiB, booked %.0f (weights %.0f, buffers %.0f of which the read's %.0f, slack %.0f, kernels %.0f)\n",
                        p.dev, when, used / 1048576.0, booked / 1048576.0, p.weight_bytes / 1048576.0, p.work_bytes / 1048576.0,
                        p.read_bytes / 1048576.0, p.slack_bytes / 1048576.0, p.scratch_bytes / 1048576.0);
            CHECK(used <= booked, "card %d %s: past the plan", p.dev, when);
        }
        std::fflush(stdout);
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
    int64_t n = 0, far_n = 0, edge_n = 0, run = 0, slot = 0;   // far_n: a position's vector off by half and more
    double edge = 0;                                          // ... and the error beside a pass's edges
    void add(double e, int64_t b, int64_t s) {
        if (!(e <= worst)) worst = e, run = b, slot = s;
        sum += e, far_n += e >= 0.5;
        ++n;
        if (s % 256 == 0 || s % 256 == 255) edge += e, ++edge_n;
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

struct Diffs {
    Diff global, ring, draft;
    double kl = 0;
};

Diffs compare(const Rig& r, const Case& c, const Snap& a, const Snap& b, const ::glimmer::loader::Pack& pack, const char* what) {
    int64_t n = 0;
    for (const int64_t k : c.calls) n += k;
    const int64_t hd = pack.geo.head_dim, window = pack.geo.window;
    const sg::KvFormats fmt = sg::kv_formats(pack, {});
    const auto& pl = r.model->placement();
    Diffs o;
    Diff &global = o.global, &local = o.ring, &draft = o.draft;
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
    double &kl = o.kl, za = 0, zb = 0;
    const float ma = *std::max_element(a.logits.begin(), a.logits.end()), mb = *std::max_element(b.logits.begin(), b.logits.end());
    for (size_t i = 0; i < a.logits.size(); ++i) za += std::exp((double) a.logits[i] - ma), zb += std::exp((double) b.logits[i] - mb);
    for (size_t i = 0; i < a.logits.size(); ++i) {
        const double la = a.logits[i] - ma - std::log(za), lb = b.logits[i] - mb - std::log(zb);
        kl += std::exp(lb) * (lb - la);
    }
    std::printf("%-10s %-22s KL %.5f; mean error / far off / at pass edges: ", c.name, what, kl);
    for (const auto& [name, d] : {std::pair{"global", &global}, {"ring", &local}, {"drafter", &draft}})
        std::printf("%s %.4f / %.4f %% / %.4f  ", name, d->mean(), 100.0 * (double) d->far_n / (double) std::max<int64_t>(1, d->n),
                    d->edge / (double) std::max<int64_t>(1, d->edge_n));
    std::printf("\n");
    std::fflush(stdout);
    return o;
}

// The wide read may differ from the walk by what the walk differs from itself with one row a pass (`noise`): the same rounding.
void judge(const Case& c, const Diffs& d, const Diffs& noise) {
    CHECK(std::isfinite(d.kl) && d.kl < 0.02, "%s: the last logits differ, KL %g", c.name, d.kl);
    for (const auto& [name, x, y] : {std::tuple{"global K/V", &d.global, &noise.global}, {"ring", &d.ring, &noise.ring}, {"drafter ring", &d.draft, &noise.draft}}) {
        CHECK(x->n > 0, "%s: no %s compared", c.name, name);
        CHECK(x->mean() < 2 * y->mean() + 1e-3 && (double) x->far_n <= 3.0 * (double) y->far_n + 1e-3 * (double) x->n,
              "%s: %s differs by %g on average (the walk from itself %g), %lld of %lld far off (%lld), the worst in run %lld at position %lld",
              c.name, name, x->mean(), y->mean(), (long long) x->far_n, (long long) x->n, (long long) y->far_n, (long long) x->run, (long long) x->slot);
        CHECK(x->edge_n == 0 || x->edge / (double) x->edge_n < 2 * std::max(x->mean(), y->edge / (double) std::max<int64_t>(1, y->edge_n)) + 1e-3,
              "%s: %s is worse at the passes' edges", c.name, name);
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
        // every chat at its own depth: most within the text's first turn (a repeat is drafted with certainty), some past the windows
        const int64_t n = i % 3 == 2 ? 700 * i : 60 + 22 * i;
        const auto t = prompt_of(100 + (uint32_t) i, n + 1);
        recs.push_back(r.read(std::vector<int32_t>(t.begin(), t.end() - 1), {n}, nullptr));
        anchors.push_back(t.back());
        if (!recs.back()) return;
    }
    // the load's last part as the host does it, then steps of several shapes: what they allocate is booked
    {
        const int V = (int) r.spec.info.vocab, W = D + 1;
        std::vector<sm::StepShape> shapes;
        for (const int R : {1, 2, 4, kChats})
            for (const int w : {1, 2, 3, 4, 6, 8, W}) shapes.push_back({R, w});
        CHECK(r.model->reserve(shapes.back()).ok, "reserve");
        r.memory("reserved", 0);
        r.model->warm(shapes);
        r.memory("warmed", 0);
        const size_t bytes = (size_t) kChats * (size_t) W * (size_t) V * sizeof(float);
        float* win = (float*) r.mem->alloc(r.head_dev, bytes);
        CHECK(win, "the steps' logits window");
        for (const auto& [R, w] : {std::pair{1, 1}, {1, 1}, {1, 2}, {1, 3}, {1, 4}, {1, 6}, {1, 8}, {1, 8}, {2, 1}, {2, 2}, {2, 4}, {2, 8}, {4, 1},
                                   {4, 2}, {4, 4}, {4, 8}, {4, 8}, {kChats, W}, {kChats, W}}) {
            std::vector<sm::SeqView> rows((size_t) R);
            std::vector<int32_t> toks((size_t) (R * w), 1234);
            for (int i = 0; i < R; ++i) {
                conv::Record& rec = *recs[(size_t) i];
                rows[(size_t) i].conv = rec.id, rows[(size_t) i].pos = (int64_t) rec.fed.size(), rows[(size_t) i].kv = r.store->kv(rec);
            }
            sm::HandleSet h;
            const sm::Step step{rows, toks, sm::StepShape{R, w}, sm::ScratchView{}, h};
            sm::StepOut out;
            out.logits.rows = win, out.logits.n_rows = R, out.logits.width = w, out.logits.vocab = V;
            out.logits.where = saguaro::sample::Where::kDevice;
            const sm::Status st = r.model->decode(step, out);
            CHECK(st.ok, "a step of %d x %d: %s", R, w, st.message.c_str());
        }
        r.memory("after steps", (bytes + (2u << 20) - 1) >> 21 << 21);
        if (win) r.mem->release(win, r.head_dev);
    }
    const auto propose = [&](int from, int m, std::vector<int32_t>& tok, std::vector<float>& q, int want) {
        std::vector<sm::spec::DraftReq> reqs((size_t) m);
        for (int i = 0; i < m; ++i) {
            conv::Record& rec = *recs[(size_t) (from + i)];
            auto& a = reqs[(size_t) i];
            a.row.conv = rec.id, a.row.pos = (int64_t) rec.fed.size(), a.row.kv = r.store->kv(rec);
            a.anchor = anchors[(size_t) (from + i)], a.max_drafts = want;
        }
        std::vector<int> n((size_t) m);
        tok.assign((size_t) (m * D), -1), q.assign((size_t) (m * D), 0);
        sm::spec::DraftOut out{tok, q, n, D, nullptr};
        const sm::Status st = d->propose(reqs, out);
        CHECK(st.ok, "propose for %d: %s", m, st.message.c_str());
        for (const int k : n) CHECK(k == want, "%d drafts of %d", k, want);
    };
    std::vector<int32_t> one, t;
    std::vector<float> one_q, q;
    for (int i = 0; i < kChats; ++i) {
        propose(i, 1, t, q, D);
        one.insert(one.end(), t.begin(), t.end()), one_q.insert(one_q.end(), q.begin(), q.end());
        propose(i, 1, t, q, D);
        CHECK(!std::memcmp(t.data(), one.data() + i * D, (size_t) D * 4) && !std::memcmp(q.data(), one_q.data() + i * D, (size_t) D * 4),
              "chat %d alone: a second proposal differs from the first", i);
    }
    // How chat i's drafts at t[at ..] differ from those made alone: the chat's count of one, and the probabilities until there.
    struct Off {
        int tests = 0, chats = 0;
        double worst = 0, sum = 0;
        int64_t n = 0;
        double mean() const { return sum / (double) std::max<int64_t>(1, n); }
    };
    const auto against_alone = [&](int i, size_t at, int n, const char* how, int with, Off& o) {
        ++o.tests;
        for (int k = 0; k < n; ++k) {
            const size_t one_at = (size_t) (i * D + k);
            if (t[at + (size_t) k] != one[one_at]) {   // (a later draft follows from the one before)
                std::printf("  chat %d %s %d: draft %d falls another way, probability %.4f against %.4f\n", i, how, with, k + 1,
                            q[at + (size_t) k], one_q[one_at]);
                ++o.chats;
                return;
            }
            const double off = std::fabs(q[at + (size_t) k] - one_q[one_at]);
            o.worst = std::max(o.worst, off), o.sum += off, ++o.n;
        }
    };
    Off fewer, shared;
    for (int i = 0; i < kChats; ++i)
        for (const int n : {4, 7, 9, 12}) {
            propose(i, 1, t, q, n);
            against_alone(i, 0, n, "alone, drafts", n, fewer);
        }
    for (const int m : {2, 4, kChats}) {
        propose(0, m, t, q, D);
        for (int i = 0; i < m; ++i) against_alone(i, (size_t) (i * D), D, "in a pass of", m, shared);
    }
    std::printf("drafts against alone: %d of %d differ in shared passes, probability off by %.4f on average and at most %.4f; %d of %d, at most %.4f alone for fewer drafts\n",
                shared.chats, shared.tests, shared.mean(), shared.worst, fewer.chats, fewer.tests, fewer.worst);
    // (past 32 rows the multiply takes its minimums in FP16, and the attention's pieces are sized for the longest chat:
    // rounding, so an uncertain draft may fall the other way)
    CHECK(shared.chats <= 3 && shared.mean() < 0.02, "a shared pass drafts something else than one alone (%.4f on average)", shared.mean());
    CHECK(fewer.chats == 0 && fewer.mean() < 0.02, "fewer drafts are not the first of more (%.4f on average)", fewer.mean());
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
        // one pass and a token less or more, past the ring's and the drafter's windows, and a
        // conversation that goes on from inside a pass
        const std::vector<Case> cases = {{"255", {255}}, {"256", {256}}, {"257", {257}}, {"2100", {2100}},
                                         {"100 + 500", {100, 500}}, {"5 + 520", {5, 520}}};
        const ::glimmer::loader::Pack info = ::glimmer::loader::load_pack(pack, "", "");
        std::vector<Snap> wide;
        {
            Rig r(pack, devs, true);
            if (!r.store) return 1;
            for (const Case& c : cases) wide.push_back(r.snap(c));
            draft_chats(r);
        }
        Rig r(pack, devs, false);
        if (!r.store) return 1;
        // the walk against itself, its first 300 tokens one a pass (one row takes another weight kernel); rounding adds up
        // along a text, so a long one has its own bar
        const auto by_ones = [&](const char* name, int64_t n) {
            Case c{name, {n}}, ones{name, std::vector<int64_t>(300, 1)};
            ones.calls.push_back(n - 300);
            return compare(r, c, r.snap(ones), r.snap(c), info, "the walk by ones");
        };
        const Diffs noise = by_ones("600", 600), noise_long = by_ones("2100", 2100);
        for (size_t i = 0; i < cases.size(); ++i)
            judge(cases[i], compare(r, cases[i], wide[i], r.snap(cases[i]), info, "wide against the walk"),
                  cases[i].calls[0] > 1000 ? noise_long : noise);
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        ++g_fail;
    }
    std::printf("glm_read_device_test: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
