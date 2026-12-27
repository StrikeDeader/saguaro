// models/hy4/tests/hy4_host_check.cpp - the card test of the host path (needs a GPU and a packed Hy4-Flash): the same
// two greedy chats once on today's engine with its own caches (--mode engine) and once through the family with the
// chats' memory in the host's Store (--mode host: read one after the other, then decoded side by side; a memory that
// grows; the first answer once more from its checkpoint).  One line a token and a hash of its logits: the two modes'
// outputs must be the same file.
//   hy4_host_check --pack <model>/saguaro-hy4 --mode engine|host --gpu N [--ctx 8192] [--gen 48] [--share 0.0]
#include "hy4/hy4_family.hpp"
#include "hy4/hy4_spec.hpp"
#include "hy4_model.hpp"

#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace sm = saguaro::model;
namespace hf = saguaro::model::hy4fam;

static int die(const std::string& e) {
    std::fprintf(stderr, "hy4_host_check: %s\n", e.c_str());
    return 1;
}
static uint64_t hash(const float* v, int n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < (size_t) n * 4; ++i) h = (h ^ ((const uint8_t*) v)[i]) * 1099511628211ull;
    return h;
}
static int32_t top(const float* v, int n) { return (int32_t) (std::max_element(v, v + n) - v); }

int main(int argc, char** argv) {
    std::string pack, mode;
    int gpu = -1, gen = 48;
    int64_t ctx = 8192;
    double share = 0.0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--pack") pack = v;
        else if (a == "--mode") mode = v;
        else if (a == "--gpu") gpu = std::atoi(v.c_str());
        else if (a == "--gen") gen = std::max(2, std::atoi(v.c_str()));
        else if (a == "--ctx") ctx = std::atoll(v.c_str());
        else if (a == "--share") share = std::atof(v.c_str());
        else return die("unknown " + a);
    }
    if (pack.empty() || gpu < 0 || (mode != "engine" && mode != "host")) return die("--pack, --gpu and --mode engine|host");
    hf::Geometry geo;
    std::string err;
    if (!hf::read_geometry(pack, geo, err)) return die(err);
    const int V = geo.pack.g.n_vocab;
    // the prompts: 1500 tokens (two chunks) and 40; the same ids in both modes, no text
    std::vector<std::vector<int32_t>> prompt(2);
    for (int i = 0; i < 1500; ++i) prompt[0].push_back((int32_t) (1000 + ((int64_t) i * i * 31 + i * 7919) % std::min(V - 1000, 50000)));
    for (int i = 0; i < 40; ++i) prompt[1].push_back((int32_t) (2000 + (i * 6151) % 40000));
    std::vector<std::vector<std::string>> out(2);
    std::vector<int32_t> next(2);
    auto note = [&](int c, const float* lg) {
        char b[80];
        next[(size_t) c] = top(lg, V);
        std::snprintf(b, sizeof b, "chat %d token %zu id %d logits %016llx", c, out[(size_t) c].size(), next[(size_t) c],
                      (unsigned long long) hash(lg, V));
        out[(size_t) c].push_back(b);
    };
    sm::ModelConfig cfg;
    cfg.pack = pack;
    cfg.max_context = ctx;
    cfg.devices = {gpu};
    cfg.parallel = 2;
    cfg.draft = 0;
    cfg.cache_slots = {(int64_t) (share * (double) hf::weights(geo.pack).slots + 0.5)};
    std::vector<float> lg((size_t) V * 2);

    if (mode == "engine") {
        hy4::Options o;
        o.pack = pack;
        o.gpus = {gpu};
        o.max_ctx = ctx;
        o.ring_slack = o.prefill_chunk = hf::kChunk;
        o.tp = 0, o.kv = 0, o.kv_streaming = 0, o.kv_spill = 0;
        o.vision = false;
        o.gpu_fetch = "off";
        o.vram_experts = share;
        hy4::Model m;
        if (!m.load(o, err)) return die(err);
        for (int c = 0; c < 2; ++c) {
            const std::vector<int32_t>& p = prompt[(size_t) c];
            const int n = (int) p.size();
            for (int at = 0; at < n; at += hf::kChunk) {   // (the host's chunks)
                const int t = std::min(hf::kChunk, n - at);
                if (!m.forward(p.data() + at, t, at, at + t == n ? 1 : 0, lg.data(), err)) return die(err);
            }
            note(c, lg.data());
            for (int i = 1; i < gen; ++i) {
                const int id = next[(size_t) c];
                if (!m.forward(&id, 1, n + i - 1, 1, lg.data(), err)) return die(err);
                note(c, lg.data());
            }
        }
    } else {
        const sm::ModelSpec spec = hf::describe_config(cfg);
        hf::Hy4Family fam(cfg);
        const sm::Status bs = fam.bind({});
        if (!bs.ok) return die(bs.message);
        auto mem = saguaro::mem::make_device_part_memory();
        saguaro::conv::StoreConfig sc;
        sc.initial_cells = 32;   // (small: the memory moves as the chats grow)
        sc.max_cells = ctx;
        for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.dev);
        saguaro::conv::Store st(spec, *mem, sc);
        saguaro::conv::Record* r[2] = {st.create(0, err), st.create(0, err)};
        if (!r[0] || !r[1]) return die(err);
        saguaro::sample::LogitsWindow w;
        w.rows = lg.data();
        w.n_rows = 2;
        w.vocab = V;
        auto view = [&](int c, int64_t pos) {
            sm::SeqView s;
            s.conv = (uint64_t) c;
            s.pos = pos;
            s.kv.parts = r[c]->views;
            return s;
        };
        for (int c = 0; c < 2; ++c) {
            const std::vector<int32_t>& p = prompt[(size_t) c];
            for (size_t at = 0; at < p.size(); at += (size_t) hf::kChunk) {
                const size_t t = std::min((size_t) hf::kChunk, p.size() - at);
                if (!st.ensure_cells(*r[c], (int64_t) (at + t), err)) return die(err);
                sm::ReadCtx rc;
                rc.logits = at + t == p.size() ? &w : nullptr;
                const sm::Status s = fam.prefill(view(c, (int64_t) at), {p.data() + at, t}, rc);
                if (!s.ok) return die(s.message);
                r[c]->fed.assign(p.begin(), p.begin() + (long) (at + t));
            }
            note(c, lg.data());
        }
        if (!st.checkpoint(*r[0], prompt[0], err)) return die(err);
        const int32_t first = next[0];
        sm::HandleSet hs;
        auto step = [&](std::vector<int> cs) {
            std::vector<sm::SeqView> rows;
            std::vector<int32_t> ids;
            for (int c : cs) {
                if (!st.ensure_cells(*r[c], (int64_t) r[c]->fed.size() + 1, err)) return sm::Status::fail(err);
                rows.push_back(view(c, (int64_t) r[c]->fed.size()));
                ids.push_back(next[(size_t) c]);
            }
            sm::Step s{rows, ids, {(int) cs.size(), 1}, {}, hs};
            sm::StepOut so;
            so.logits = w;
            const sm::Status d = fam.decode(s, so);
            if (!d.ok) return d;
            for (size_t k = 0; k < cs.size(); ++k) {
                r[cs[k]]->fed.push_back(ids[k]);
                note(cs[k], lg.data() + k * (size_t) V);
            }
            return sm::Status{};
        };
        for (int i = 1; i < gen; ++i) {
            const sm::Status s = step({0, 1});
            if (!s.ok) return die(s.message);
        }
        // the first chat's answer again from its checkpoint: the same lines
        const std::vector<std::string> was = out[0];
        if (!st.restore_checkpoint(*r[0], err)) return die(err);
        r[0]->fed = prompt[0];
        out[0].resize(1);
        next[0] = first;
        for (int i = 1; i < gen; ++i) {
            const sm::Status s = step({0});
            if (!s.ok) return die(s.message);
        }
        std::fprintf(stderr, "hy4_host_check: the answer from the checkpoint is %s\n", out[0] == was ? "the same" : "ANOTHER");
        if (out[0] != was) return 2;
    }
    for (const auto& c : out)
        for (const std::string& l : c) std::printf("%s\n", l.c_str());
    return 0;
}
