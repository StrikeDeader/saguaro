// models/ik2/tests/ik2_card_test.cpp - a card check of the family without the host: greedy tokens of one chat, its state in
// this program's memory, printed as saguaro-ik2 prints them ("generated: ..."), to compare with saguaro-ik2's own.
//   ik2_card_test --pack M.gguf --tokens @ids.txt --gen 64 [--devices 1|2] [--max-context N] [--move] [--slots N] [--chats N]
// --slots: at most N experts in VRAM, the others read from RAM. --chats: N chats (the prompt less its first 0 .. N - 1
// tokens) alone and then in shared steps, which must give the same ids.
// --move: the K/V in a region of just the prompt's size first, moved to a larger one half-way (what the host's growth does).
#include "ik2/ik2_model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>

using namespace saguaro::model;

static void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::fprintf(stderr, "ik2_card_test: %s: %s\n", what, cudaGetErrorString(e)), std::_Exit(1);
}
static void need(const Status& s, const char* what) {
    if (!s.ok) std::fprintf(stderr, "ik2_card_test: %s: %s\n", what, s.message.c_str()), std::_Exit(1);
}

int main(int argc, char** argv) {
    ModelConfig cfg;
    std::string toks;
    int gen = 64, n_dev = 1, chats = 0;
    bool move = false;
    cfg.max_context = 8192;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--move") {
            move = true;
            continue;
        }
        if (i + 1 >= argc) return std::fprintf(stderr, "ik2_card_test: %s needs a value\n", a.c_str()), 2;
        const std::string v = argv[++i];
        if (a == "--pack") cfg.pack = v;
        else if (a == "--tokens") toks = v;
        else if (a == "--gen") gen = std::atoi(v.c_str());
        else if (a == "--slots") cfg.cache_slots = {std::atoll(v.c_str())};
        else if (a == "--chats") chats = std::atoi(v.c_str());
        else if (a == "--devices") n_dev = std::atoi(v.c_str());
        else if (a == "--max-context") cfg.max_context = std::atoll(v.c_str());
        else return std::fprintf(stderr, "ik2_card_test: unknown %s\n", a.c_str()), 2;
    }
    if (!toks.empty() && toks[0] == '@') {
        std::ifstream in(toks.substr(1));
        toks.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    std::vector<int32_t> ids;
    for (char& ch : toks)
        if (ch == ',') ch = ' ';
    for (const char* p = toks.c_str(); *p;) {
        char* e = nullptr;
        const long x = std::strtol(p, &e, 10);
        if (e == p) break;
        ids.push_back((int32_t) x), p = e;
    }
    if (cfg.pack.empty() || ids.empty() || gen < 1) return std::fprintf(stderr, "ik2_card_test: --pack, --tokens and --gen are needed\n"), 2;
    cfg.devices.clear();
    for (int d = 0; d < n_dev; ++d) cfg.devices.push_back(d);
    cfg.parallel = std::max(1, chats);
    const int64_t P = (int64_t) ids.size();
    if (P + gen > cfg.max_context) return std::fprintf(stderr, "ik2_card_test: prompt + --gen pass --max-context\n"), 2;

    saguaro::model::ik2::register_ik2();
    const Family* f = find_family("ik2");
    const ModelSpec spec = f->describe(cfg);
    auto model = f->factory(cfg);
    need(model->bind({}), "bind");

    std::vector<PartView> parts;
    auto region = [&](const StatePart& p, int64_t cells) {
        PartView v;
        const size_t b = (size_t) (p.fixed_bytes + p.bytes_per_cell * (uint64_t) cells);
        void* at = nullptr;
        check(cudaSetDevice(p.dev), "cudaSetDevice");
        check(cudaMalloc(&at, b), "cudaMalloc");
        check(cudaMemset(at, 0x7f, b), "cudaMemset");   // (not zeros: the family clears what it needs cleared)
        v.vram = {at, b, p.bytes_per_cell ? cells : 0, p.dev};
        return v;
    };
    if (chats > 0) {
        const int N = chats;
        const size_t V = (size_t) spec.info.vocab;
        if (P <= N) return std::fprintf(stderr, "ik2_card_test: the prompt is too short for --chats\n"), 2;
        std::vector<float> lw(V * (size_t) N);
        std::vector<std::vector<int32_t>> alone((size_t) N), shared((size_t) N);
        std::vector<std::vector<PartView>> st((size_t) N);
        for (auto& s : st)
            for (const StatePart& p : spec.state) s.push_back(region(p, cfg.max_context));
        HandleSet hs;
        auto top = [&](size_t r) { return (int32_t) (std::max_element(lw.begin() + r * V, lw.begin() + (r + 1) * V) - (lw.begin() + r * V)); };
        auto read = [&](int c) {
            saguaro::sample::LogitsWindow w;
            w.rows = lw.data(), w.vocab = (int) V, w.n_rows = 1;
            SeqView r;
            r.conv = (uint64_t) c + 1, r.kv = KvView{st[(size_t) c]};
            ReadCtx rc;
            rc.logits = &w;
            need(model->prefill(r, std::span<const int32_t>(ids).subspan((size_t) c), rc), "prefill");
            return top(0);
        };
        auto step = [&](std::vector<std::vector<int32_t>>& out, int from, int n) {   // chats from .. from + n - 1, a token each
            std::vector<SeqView> rows((size_t) n);
            std::vector<int32_t> t((size_t) n);
            for (int i = 0; i < n; ++i) {
                const size_t c = (size_t) (from + i);
                rows[(size_t) i].conv = c + 1, rows[(size_t) i].kv = KvView{st[c]};
                rows[(size_t) i].pos = P - (int64_t) c + (int64_t) out[c].size() - 1;
                t[(size_t) i] = out[c].back();
            }
            StepOut so;
            so.logits.rows = lw.data(), so.logits.vocab = (int) V, so.logits.n_rows = n;
            const Step sp{rows, t, StepShape{n, 1}, ScratchView{}, hs};
            need(model->decode(sp, so), "decode");
            for (int i = 0; i < n; ++i) out[(size_t) (from + i)].push_back(top((size_t) i));
        };
        for (int c = 0; c < N; ++c) {
            alone[(size_t) c] = {read(c)};
            while ((int) alone[(size_t) c].size() < gen) step(alone, c, 1);
        }
        for (int c = 0; c < N; ++c) shared[(size_t) c] = {read(c)};
        while ((int) shared[0].size() < gen) step(shared, 0, N);
        int bad = 0;
        for (int c = 0; c < N; ++c) {
            const auto d = std::mismatch(alone[(size_t) c].begin(), alone[(size_t) c].end(), shared[(size_t) c].begin());
            const bool same = d.first == alone[(size_t) c].end();
            bad += !same;
            std::printf("chat %d: %s", c, same ? "the same ids alone and shared\n" : "differs at token ");
            if (!same) std::printf("%d\n", (int) (d.first - alone[(size_t) c].begin()));
        }
        std::fflush(stdout);
        std::_Exit(bad ? 1 : 0);
    }
    int64_t cells = move ? P + gen / 2 : cfg.max_context;
    for (const StatePart& p : spec.state) parts.push_back(region(p, cells));

    std::vector<float> lo((size_t) spec.info.vocab);
    saguaro::sample::LogitsWindow w;
    w.rows = lo.data(), w.vocab = spec.info.vocab, w.n_rows = 1;
    auto best = [&] { return (int32_t) (std::max_element(lo.begin(), lo.end()) - lo.begin()); };
    SeqView row;
    row.conv = 1, row.kv = KvView{parts};
    ReadCtx rc;
    rc.logits = &w;
    need(model->prefill(row, ids, rc), "prefill");
    std::vector<int32_t> out{best()};
    HandleSet hs;
    for (int64_t pos = P; (int) out.size() < gen; ++pos) {
        if (pos == cells) {   // the larger region, run by run
            for (size_t i = 0; i < parts.size(); ++i) {
                const StatePart& p = spec.state[i];
                const PartView n = region(p, cfg.max_context);
                const size_t runs = p.bytes_per_cell ? (size_t) p.blocks : 1;
                const size_t from = parts[i].vram.bytes / runs, to = n.vram.bytes / runs;
                for (size_t b = 0; b < runs; ++b)
                    check(cudaMemcpy((char*) n.vram.base + b * to, (char*) parts[i].vram.base + b * from, from, cudaMemcpyDeviceToDevice), "move");
                check(cudaMemset(parts[i].vram.base, 0x7f, parts[i].vram.bytes), "cudaMemset");
                parts[i] = n;
            }
            cells = cfg.max_context;
            std::fprintf(stderr, "ik2_card_test: the state moved at position %lld\n", (long long) pos);
        }
        row.pos = pos, row.kv = KvView{parts};
        const int32_t t = out.back();
        StepOut so{w};
        const Step st{std::span<const SeqView>(&row, 1), std::span<const int32_t>(&t, 1), StepShape{1, 1}, ScratchView{}, hs};
        need(model->decode(st, so), "decode");
        out.push_back(best());
    }
    std::printf("generated:");
    for (int32_t t : out) std::printf(" %d", t);
    std::printf("\n");
    std::fflush(stdout);
    std::_Exit(0);   // (the engine's thread and VRAM go with the process)
}
