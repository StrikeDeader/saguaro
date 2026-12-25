// A prompt read beside steps and drafts under way against the same calls in turn, byte for byte, on real cards with the
// real pack: glm_read_beside_test --pack <gguf> [--devices 0,1].  77: no pack.  About a minute and a half on two T4.
#include "glimmer/glm_model.hpp"
#include "glimmer/glm_spec.hpp"

#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace sm = saguaro::model;
namespace sg = saguaro::model::glimmer;
namespace ss = saguaro::sample;
namespace mem = saguaro::mem;
namespace conv = saguaro::conv;

namespace {

constexpr int kDrafts = 5, kWide = 6;
int64_t kLong = 12000, kShort = 700, kRoom = 16384, kGrow = 8192;   // --long N: a small model's sizes
int64_t g_vocab = 61000;
int g_fail = 0;

void need(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
void need(const sm::Status& st, const char* what) { need(st.ok, std::string(what) + ": " + st.message); }

int32_t token(uint32_t chat, int64_t p) { return (int32_t) (g_vocab / 61 + (chat * 7919 + (uint32_t) (p % 1500) * 37) % (g_vocab - g_vocab / 61)); }

using Bytes = std::vector<uint8_t>;
struct Out {
    std::vector<Bytes> steps, state;   // each step's logits and drafts; the read's state parts and last logits
    double read_s = 0;
    int during = 0;   // steps begun and over while the read was under way
};

struct Rig {
    std::unique_ptr<mem::PartMemory> mem = mem::make_device_part_memory();
    sm::ModelConfig cfg;
    sm::ModelSpec spec;
    std::unique_ptr<sg::GlimmerModel> model;
    std::unique_ptr<conv::Store> store;
    int head = 0;
    int64_t V = 0;
    float* window[3] = {};   // two lanes' steps, the read
    struct Step {
        std::vector<sm::SeqView> rows;
        std::vector<int32_t> toks, drafts;
        sm::HandleSet handles;
        sm::StepOut out;
        int width = 0;
    } step[2];

    Rig(const std::string& pack, const std::vector<int>& devs) {
        cfg.pack = pack, cfg.devices = devs, cfg.parallel = 4, cfg.max_context = kRoom, cfg.drafter = true;
        spec = sg::describe_config(cfg);
        model = std::make_unique<sg::GlimmerModel>(cfg);
        need(model->bind({}), "bind");
        need(model->reserve({1, kWide}), "reserve");
        conv::StoreConfig sc;
        sc.initial_cells = std::min<int64_t>(4096, kRoom), sc.max_cells = kRoom, sc.resident = 4;
        sc.identity = conv::spec_identity(spec, "beside-test");
        for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : p.dev);
        store = std::make_unique<conv::Store>(spec, *mem, sc);
        head = spec.placement->logits_dev, V = spec.info.vocab, g_vocab = std::min<int64_t>(g_vocab, V);
        for (float*& w : window) need((w = (float*) mem->alloc(head, (size_t) (V * kWide) * sizeof(float))) != nullptr, "a window");
    }
    ~Rig() {
        store.reset();
        for (float* w : window)
            if (w) mem->release(w, head);
    }

    conv::Record* chat(int64_t cells) {
        std::string err;
        conv::Record* r = store->create(0, err);
        need(r && store->ensure_cells(*r, cells, err), "a conversation: " + err);
        for (const sm::PartView& p : store->kv(*r).parts)   // (cells no call writes compare too)
            if (p.vram.bytes) need(mem->copy(p.vram.base, p.vram.dev, Bytes(p.vram.bytes).data(), -1, p.vram.bytes), "zeroes");
        return r;
    }
    sm::SeqView view(conv::Record& r, int64_t at) {
        sm::SeqView v;
        v.conv = r.id, v.pos = at, v.kv = store->kv(r);
        return v;
    }
    Bytes fetch(const void* p, int dev, size_t n) {
        Bytes b(n);
        need(mem->copy(b.data(), -1, p, dev, n), "a copy");
        return b;
    }

    // share: the read beside `steps` or more steps; < 0: the read alone, then `steps` steps.
    Out play(double share, int steps) {
        Out r;
        conv::Record* c[3] = {chat(kShort + kGrow), chat(kShort + kGrow), chat(kLong)};
        int64_t pos[2] = {kShort, kShort + 90};
        for (uint32_t i = 0; i < 2; ++i) {
            std::vector<int32_t> t;
            for (int64_t p = 0; p < pos[i]; ++p) t.push_back(token(i, p));
            sm::ReadCtx rc;
            need(model->prefill(view(*c[i], 0), t, rc), "a short read");
        }
        std::vector<int32_t> text;
        for (int64_t p = 0; p < kLong; ++p) text.push_back(token(2, p));
        ss::LogitsWindow last{window[2], 1, 1, (int) V, ss::Where::kDevice};
        sm::ReadCtx rc;
        rc.logits = &last, rc.decode_share = share;
        const sm::SeqView long_view = view(*c[2], 0);
        const auto t0 = std::chrono::steady_clock::now();
        const auto read_done = [&] {
            r.read_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            for (const sm::PartView& p : store->kv(*c[2]).parts) r.state.push_back(fetch(p.vram.base, p.vram.dev, p.vram.bytes));
            r.state.push_back(fetch(window[2], head, (size_t) V * sizeof(float)));
        };
        if (share < 0) {
            need(model->prefill(long_view, text, rc), "the read");
            read_done();
        }
        const int lanes = std::min(model->lanes(), 2);
        const auto begin = [&](int l, int turn) {
            constexpr int width[] = {3, 1, 6, 4, 2, 6, 1, 3};
            Step& k = step[l];
            const int who = turn % 2;
            k.width = width[turn % 8];
            k.rows.assign(1, view(*c[who], pos[who]));
            k.toks.clear();
            for (int t = 0; t < k.width; ++t) k.toks.push_back(token((uint32_t) who, pos[who] + t));
            k.drafts.assign(kDrafts, -1);
            std::vector<sm::spec::DraftReq> rq{{k.rows[0], k.toks[0], kDrafts}};
            std::vector<float> q(kDrafts);
            std::vector<int> n(1);
            sm::spec::DraftOut o{k.drafts, q, n, kDrafts, nullptr};
            need(model->drafter()->propose(rq, o), "propose");
            k.out.logits = ss::LogitsWindow{window[l], 1, k.width, (int) V, ss::Where::kDevice};
            need(model->begin(l, {k.rows, k.toks, sm::StepShape{1, k.width}, {}, k.handles}, k.out), "begin");
            pos[who] += (k.width + 1) / 2;
        };
        const auto finish = [&](int l) {
            Step& k = step[l];
            need(model->finish(l), "finish");
            r.steps.push_back(fetch(window[l], head, (size_t) (V * k.width) * sizeof(float)));
            const auto* d = (const uint8_t*) k.drafts.data();
            r.steps.back().insert(r.steps.back().end(), d, d + k.drafts.size() * sizeof(int32_t));
        };
        int turn = 0;
        for (; turn < lanes; ++turn) begin(turn, turn);
        bool under_way = share >= 0;
        const int before = turn;
        if (under_way) need(model->read_begin(long_view, text, rc), "read_begin");
        while (under_way || (int) r.steps.size() < steps - lanes) {
            const int l = (int) r.steps.size() % lanes;
            finish(l);
            if (under_way && model->read_landed()) {
                need(model->read_finish(), "read_finish");
                read_done(), under_way = false;
            }
            r.during += under_way && (int) r.steps.size() > before;
            begin(l, turn++);
        }
        for (int l = 0; l < lanes; ++l) finish((int) r.steps.size() % lanes);
        for (conv::Record* x : c) store->drop(*x);
        return r;
    }
};

size_t differ(const std::vector<Bytes>& a, const std::vector<Bytes>& b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) d += i >= a.size() || i >= b.size() || a[i] != b[i];
    return d;
}

}  // namespace

int main(int argc, char** argv) {
    std::string pack;
    std::vector<int> devs{0, 1};
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--pack")) pack = argv[i + 1];
        else if (!std::strcmp(argv[i], "--long")) {
            kLong = std::atoll(argv[i + 1]), kShort = kLong / 16, kRoom = kLong + 512, kGrow = kLong / 2;
        } else if (!std::strcmp(argv[i], "--devices")) {
            devs.clear();
            for (const char* p = argv[i + 1]; *p; p += *p == ',') devs.push_back((int) std::strtol(p, (char**) &p, 10));
        }
    }
    if (pack.empty()) return std::printf("no --pack: skipped\n"), 77;
    setenv("SAGUARO_GLM_GRAPHS", "1", 1), setenv("SAGUARO_GLM_MMVQ", "1", 1);
    try {
        Rig r(pack, devs);
        need(r.model->reads_beside(), "this load reads and steps in turn");
        std::vector<Out> beside;
        const std::vector<double> shares{0, 0.5, 1, 1};
        for (const double s : shares) {
            beside.push_back(r.play(s, 24));
            std::printf("beside, share %.1f: read %.2f s, %d of %zu steps wholly during it\n", s, beside.back().read_s,
                        beside.back().during, beside.back().steps.size());
            std::fflush(stdout);
        }
        size_t most = 0;
        for (const Out& b : beside) most = std::max(most, b.steps.size());
        const Out want = r.play(-1, (int) most), again = r.play(-1, 24);
        std::printf("alone: read %.2f s, again %.2f s; %d lanes\n", want.read_s, again.read_s, r.model->lanes());
        const auto say = [&](const char* what, double s, const Out& o) {
            const size_t st = differ(o.steps, want.steps, o.steps.size()), rd = differ(o.state, want.state, want.state.size());
            const bool ok = !st && !rd && !o.steps.empty() && (s < 0 || o.during > 0);
            g_fail += !ok;
            std::printf("%s %s %.1f: %zu of %zu steps and %zu of %zu parts of the read differ from the same in turn\n",
                        ok ? "ok  " : "FAIL", what, s, st, o.steps.size(), rd, want.state.size());
        };
        say("in turn again", -1, again);
        for (size_t i = 0; i < beside.size(); ++i) say("beside, share", shares[i], beside[i]);
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        ++g_fail;
    }
    std::printf("glm_read_beside_test: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
