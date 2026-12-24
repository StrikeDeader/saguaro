// src/ik2/metal/ik2_metal_main.cpp - saguaro-ik2-metal: Inkling-2-Mini (UD-Q4_K_XL) decode on Apple Metal.
//
//   saguaro-ik2-metal --gguf F --ids 1,2,3 [--n 32] [--max-context N] [--cpu] [--logits-out F]
//
// --ids: the prompt's token ids (the server tokenizes); prints the greedy continuation's ids and the speed.
// --cpu: the same engine over the CPU reference ops (ik2_metal_ref.hpp) - the parity runs' other side.
#include "ik2_metal_engine.hpp"
#include "ik2_metal_spec.hpp"
#include "mtl_ops.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <random>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace ik2;

namespace {

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ','))
        if (!t.empty()) v.push_back(std::atoi(t.c_str()));
    return v;
}

void usage() {
    std::printf(
        "saguaro-ik2-metal - Inkling-2-Mini on Apple Metal (UD-Q4_K_XL, text)\n"
        "  --gguf F            the model (llama.cpp-master inkling2_loop layout)\n"
        "  --ids a,b,c         prompt token ids; --ids-file F: the same from a file\n"
        "  --n N               greedy tokens to generate (default 32)\n"
        "  --max-context N     context (default 8192)\n"
        "  --chunk N           prompt tokens a pass (default 512, at most 1024)\n"
        "  --cpu               the CPU reference ops instead of Metal (slow; parity runs)\n"
        "  --logits-out F      write the last position's logits (F32) after the prompt and each token\n");
}

}  // namespace

// ---------------------------------------------------------------- --serve: the line protocol serve/server.py drives
// saguaro-ik2 with (its solo loop, ik2_main.cu:15480-16140): "GEN <max_new> [key=value ...] <ids>" in, "PP" a prompt
// pass, "T <id>" a token, "DONE <generated> <prompt> <prompt_ms> <decode_ms> <stop|length|cancel> 0 0 <reused> 0 0";
// STOP ends a request at its next pass or token, QUIT the engine.

std::atomic<bool> g_cancel{false}, g_busy{false};

// a token from the softcapped logits: temperature 0 the argmax, else top-k / top-p over the 1024 largest
int sample(const float* lg, int n, float temp, float top_p, int top_k, std::mt19937_64& rng) {
    const int m = std::min(n, top_k > 0 ? std::min(top_k, 1024) : 1024);
    std::vector<int> idx((size_t) n);
    for (int i = 0; i < n; ++i) idx[(size_t) i] = i;
    std::partial_sort(idx.begin(), idx.begin() + m, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    std::vector<double> p((size_t) m);
    double sum = 0;
    for (int i = 0; i < m; ++i) sum += (p[(size_t) i] = std::exp((double) (lg[idx[(size_t) i]] - lg[idx[0]]) / temp));
    int keep = m;
    if (top_p > 0 && top_p < 1) {
        double c = 0;
        for (int i = 0; i < m; ++i)
            if ((c += p[(size_t) i] / sum) >= top_p) { keep = i + 1; break; }
    }
    double tot = 0;
    for (int i = 0; i < keep; ++i) tot += p[(size_t) i];
    double u = std::uniform_real_distribution<double>(0, tot)(rng);
    for (int i = 0; i < keep; ++i)
        if ((u -= p[(size_t) i]) <= 0) return idx[(size_t) i];
    return idx[(size_t) keep - 1];
}

int serve(metal::Engine& eng, const metal::Ik2Config& c, int ctx, metal::Speculator* sp) {
    {   // (one token through every layer before READY: the GPU's first touch of the mapped file, ~9 s for
        //  Inkling-2-Mini UD-Q4_K_XL on an M2 Max, is the load's and not the first answer's; drafting: a window and
        //  a block of drafts too)
        const int t0 = 0;
        eng.forward(&t0, 1);
        (void) eng.head_argmax();
        if (sp) {
            sp->context(1, 0);
            const int w[metal::kWin] = {0, 1, 2, 3, 4, 5, 6, 7};
            eng.forward(w, metal::kWin, true);
            int g[metal::kWin];
            eng.window_argmax(g);
            eng.rollback(1);
            if (sp->dr) {
                eng.embed_row(5, sp->anchor_h);
                sp->dr->propose(5, sp->anchor_h, 1, 7, g);
            }
        }
        eng.reset();
    }
    const bool spec_on = sp != nullptr;
    // (the start lines the server's ik2 reader takes its Monitor facts from, ik2_log_facts)
    std::printf("saguaro ik2: %d layers (%d visits), %d experts (Metal, every expert resident)\n", c.n_layer,
                c.n_visit, c.E);
    std::printf("INFO engine=ik2-metal engine_kind=ik2 model=Inkling-2 kv=f16 ctx=%d gpus=1 dspark=%d lookup=%d "
                "drafting=%s experts=%d parallel=1 watchdog_s=600 path=resident lane=0\n", ctx,
                sp && sp->dr ? 1 : 0, sp && sp->lookup ? 1 : 0, sp ? "on" : "off", c.n_layer * c.E);
    std::printf("READY %d stop\n", ctx);
    std::fflush(stdout);
    static std::mutex in_m;
    static std::condition_variable in_cv;
    static std::deque<std::string> in_q;
    static bool in_eof = false;
    std::thread([]() {
        std::string l;
        while (std::getline(std::cin, l)) {
            if (l == "STOP" || l.rfind("STOP ", 0) == 0 || l == "PAUSE" || l == "PAUSE keep") {
                if (g_busy) g_cancel = true;
                continue;
            }
            std::lock_guard<std::mutex> lk(in_m);
            in_q.push_back(l);
            in_cv.notify_one();
        }
        std::lock_guard<std::mutex> lk(in_m);
        in_eof = true;
        in_cv.notify_one();
    }).detach();
    const std::vector<int> stops = {200006, 199999};   // (the GGUF's eos and Inkling 2's <|endoftext|>)
    std::vector<int> hist;                             // the tokens the engine's state holds, in order
    size_t prompt_end = SIZE_MAX;                      // where the last request's prompt ended in hist (its answer after)
    for (;;) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(in_m);
            in_cv.wait(lk, [] { return !in_q.empty() || in_eof; });
            if (in_q.empty()) return 0;
            line = in_q.front();
            in_q.pop_front();
        }
        std::istringstream in(line);
        std::string cmd;
        in >> cmd;
        if (cmd == "QUIT") return 0;
        if (cmd != "GEN" && cmd != "GENI") continue;
        int max_new = 0, top_k = 0, spec_key = 0;
        float temp = 0, top_p = 1;
        long long seed = -1;
        std::string ids_s, w;
        in >> max_new;
        while (in >> w) {
            const size_t eq = w.find('=');
            if (eq == std::string::npos) { ids_s = w; continue; }
            const std::string k = w.substr(0, eq), v = w.substr(eq + 1);
            if (k == "temperature") temp = (float) std::atof(v.c_str());
            else if (k == "top_p") top_p = (float) std::atof(v.c_str());
            else if (k == "top_k") top_k = std::atoi(v.c_str());
            else if (k == "seed") seed = std::atoll(v.c_str());
            else if (k == "spec") spec_key = std::atoi(v.c_str());   // (1: no drafting; 2 .. 8: the widest window)
        }
        const std::vector<int> ids = parse_ids(ids_s);
        if (cmd == "GENI" || ids.empty() || (int) ids.size() + max_new > ctx) {
            std::printf("ERR %s\nDONE 0 %zu 0 0 cancel 0 0 0 0 0\n",
                        cmd == "GENI" ? "pictures are not read by the Metal engine yet" :
                        ids.empty() ? "an empty prompt" :
                        ("the prompt and max_tokens pass the context (" + std::to_string(ctx) + ")").c_str(),
                        ids.size());
            std::fflush(stdout);
            continue;
        }
        g_cancel = false;
        g_busy = true;
        const double t0 = now_s();
        // the state continues where the new prompt extends what it holds by at least one token; a prompt that ends
        // inside the history (a thinking budget's close after a window ran on) goes back to it where the records reach
        size_t L = 0;
        while (L < hist.size() && L < ids.size() && hist[L] == ids[L]) ++L;
        if (L == ids.size() && L > 0) --L;   // (at least one token to read: its logits)
        const char* went = nullptr;   // (a prompt inside the history: how it was met, logged after the read)
        const size_t past = L < hist.size() ? hist.size() - L : 0;
        if (L < hist.size()) {
            static const bool trim = !std::getenv("SAGUARO_IK2_TRIM") || std::atoi(std::getenv("SAGUARO_IK2_TRIM"));
            if (L > 0 && trim && eng.trim_to((int) L)) {
                hist.resize(L);
                went = "went back to it";
            } else {
                if (L >= prompt_end) went = "past the records: read again from the start";   // (a resume, not a new one)
                eng.reset();
                hist.clear();
                L = 0;
            }
        }
        const int cached = (int) L;
        bool cancelled = false;
        double read_ms = 0;
        for (size_t p0 = L; p0 < ids.size();) {
            if (g_cancel) { cancelled = true; break; }
            const int n = (int) std::min<size_t>((size_t) eng.chunk(), ids.size() - p0);
            const double f0 = now_s();
            eng.forward(ids.data() + p0, n);
            if (sp) sp->context(n, (int) p0);   // (the drafter's context: every position, whoever drafts)
            hist.insert(hist.end(), ids.begin() + (long) p0, ids.begin() + (long) p0 + n);
            p0 += (size_t) n;
            eng.sync();   // (the pass has run before its PP line: its time is real)
            read_ms += (now_s() - f0) * 1e3;
            const double ms = (now_s() - t0) * 1e3;
            std::printf("PP %zu %zu %.0f %.1f %d new_read=%zu read_ms=%.1f\n", p0, ids.size(), ms,
                        (p0 - L) / std::max(1e-3, ms / 1e3), cached, p0 - L, read_ms);
            std::fflush(stdout);
        }
        if (went)
            std::fprintf(stderr, "ik2-metal: the prompt ends %zu tokens inside the history, %s (%zu tokens read in "
                         "%.0f ms)\n", past, went, ids.size() - L, read_ms);
        if (cancelled) {
            std::printf("DONE 0 %zu %.1f 0 cancel 0 0 %d 0 0\n", ids.size(), (now_s() - t0) * 1e3, cached);
            std::fflush(stdout);
            g_busy = false;
            continue;
        }
        std::mt19937_64 rng(seed >= 0 ? (uint64_t) seed : std::random_device{}());
        // (drafting for this request: spec=1 asks for none; the lookup's history the prompt; its noise a draw of rng)
        prompt_end = ids.size();
        const bool req_spec = spec_on && spec_key != 1;
        const int req_wmax = spec_key >= 2 ? std::min(spec_key, metal::kWin) : metal::kWin;
        const uint64_t salt = req_spec ? rng() : 0;
        const uint64_t kept0 = sp ? sp->ctl.kept() : 0, off0 = sp ? sp->ctl.offered() : 0;
        if (req_spec) {
            sp->ctl.new_request();
            sp->lk.reset();
            sp->lk.append(ids.data(), ids.size());
        }
        const double t1 = now_s();
        const char* reason = "length";
        int n_out = 0;
        int tok = temp <= 0 ? eng.head_argmax() : sample(eng.head_logits(), eng.n_rows(), temp, top_p, top_k, rng);
        std::vector<int> next;
        for (int i = 0; i < max_new; ++i) {
            if (g_cancel) { reason = "cancel"; break; }
            ++n_out;
            std::printf("T %d\n", tok);
            std::fflush(stdout);
            if (std::find(stops.begin(), stops.end(), tok) != stops.end()) { reason = "stop"; break; }
            if (i + 1 == max_new) break;
            if (req_spec) {   // (a window of drafts where one pays: the lookup's or the drafter's)
                sp->lk.append(tok);
                const int room = std::min(max_new - i - 1, ctx - eng.pos());
                if (sp->step(tok, room, temp, top_p, top_k, salt, stops, next, req_wmax)) {
                    hist.push_back(tok);
                    for (size_t j = 0; j + 1 < next.size(); ++j) {
                        std::printf("T %d\n", next[j]);
                        hist.push_back(next[j]);
                    }
                    std::fflush(stdout);
                    n_out += (int) next.size() - 1;
                    i += (int) next.size() - 1;
                    tok = next.back();
                    continue;
                }
            }
            const double tp = now_s();
            const int at = eng.pos();
            eng.forward(&tok, 1, sp != nullptr);   // (recorded where drafting is: a resent prompt can go back into it)
            if (sp) sp->context(1, at);
            hist.push_back(tok);
            tok = temp <= 0 ? eng.head_argmax() : sample(eng.head_logits(), eng.n_rows(), temp, top_p, top_k, rng);
            if (req_spec) sp->ctl.took_plain(now_s() - tp);
        }
        if (sp && std::getenv("SAGUARO_IK2_STATS"))
            std::fprintf(stderr, "speculative: drafter %llu windows %llu of %llu kept, lookup %llu windows %llu of %llu "
                         "kept, %llu plain; draft %.0f ms, windows %.0f ms\n", (unsigned long long) sp->ctl.m_steps,
                         (unsigned long long) sp->ctl.m_kept, (unsigned long long) sp->ctl.m_drafted,
                         (unsigned long long) sp->ctl.l_steps, (unsigned long long) sp->ctl.l_kept,
                         (unsigned long long) sp->ctl.l_drafted, (unsigned long long) sp->ctl.plain,
                         sp->ctl.draft_s * 1e3, sp->ctl.verify_s * 1e3);
        // (DONE's 6th and 7th fields: this answer's drafts kept and offered)
        std::printf("DONE %d %zu %.1f %.1f %s %llu %llu %d 0 0\n", n_out, ids.size(), (t1 - t0) * 1e3,
                    (now_s() - t1) * 1e3, reason, (unsigned long long) (sp ? sp->ctl.kept() - kept0 : 0),
                    (unsigned long long) (sp ? sp->ctl.offered() - off0 : 0), cached);
        std::fflush(stdout);
        g_busy = false;
    }
}

int main(int argc, char** argv) {
    std::string path, ids_s, logits_out, force_s, drafting = "off", draft_path;
    float temp = 0;
    int n = 32, ctx = 8192, chunk = 512, bench_rows = 0, window_check = 0;
    bool cpu = false, serve_mode = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        auto file = [&](const std::string& p) { std::ifstream f(p); std::stringstream ss; ss << f.rdbuf(); return ss.str(); };
        if (a == "--gguf" || a == "--model") path = next();
        else if (a == "--serve") serve_mode = true;
        else if (a == "--ids") ids_s = next();
        else if (a == "--ids-file") ids_s = file(next());
        else if (a == "--force-file") force_s = file(next());
        else if (a == "--n") n = std::atoi(next().c_str());
        else if (a == "--max-context") ctx = std::atoi(next().c_str());
        else if (a == "--cpu") cpu = true;
        else if (a == "--chunk") chunk = std::max(1, std::min(1024, std::atoi(next().c_str())));
        else if (a == "--logits-out") logits_out = next();
        else if (a == "--bench-rows") bench_rows = std::atoi(next().c_str());
        else if (a == "--window-check") window_check = std::atoi(next().c_str());
        else if (a == "--drafting") drafting = next();
        else if (a == "--draft") draft_path = next();
        else if (a == "--temp") temp = (float) std::atof(next().c_str());
        else if (a == "--help" || a == "-h") { usage(); return 0; }
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); usage(); return 2; }
    }
    if (path.empty()) { usage(); return 2; }
    for (std::string* s : {&ids_s, &force_s})
        for (char& ch : *s) if (ch == ' ' || ch == '\n') ch = ',';
    const std::vector<int> ids = parse_ids(ids_s), force = parse_ids(force_s);
    if (ids.empty() && !serve_mode) { std::fprintf(stderr, "no prompt ids\n"); return 2; }

    std::string err;
    metal::ModelFile f;
    metal::Ik2Config c;
    if (!f.open(path, err) || !metal::parse_config(f, c, err)) { std::fprintf(stderr, "ik2-metal: %s\n", err.c_str()); return 3; }
    std::unique_ptr<mtl::Context> mctx;
    std::unique_ptr<metal::MetalOps> mo;
    metal::CpuOps co;
    if (!cpu) {
        mctx = std::make_unique<mtl::Context>();
        if (!mctx->has_family_apple(7)) { std::fprintf(stderr, "ik2-metal: needs an Apple7 GPU (M1 or newer)\n"); return 3; }
        mo = std::make_unique<metal::MetalOps>(*mctx);
        size_t span = 0;
        for (const auto& kv : f.tensors) span = std::max(span, (size_t) kv.second.bytes);
        mo->wrap_mapping(f.mapped(), f.mapped_bytes(), span);
    }
    metal::Engine eng;
    const double t0 = now_s();
    if (!eng.load(f, c, ctx, cpu ? (metal::Ops&) co : (metal::Ops&) *mo, err, chunk)) {
        std::fprintf(stderr, "ik2-metal: %s\n", err.c_str());
        return 3;
    }
    std::fprintf(stderr, "ik2-metal: %d layers (%d visits), C %d, %d experts (%d a token), loaded in %.1f s (%s, "
                 "%.0f MB beside the file, chunk %d)\n", c.n_layer, c.n_visit, c.C, c.E, c.K, now_s() - t0,
                 cpu ? "CPU ops" : mctx->device_name().c_str(),
                 cpu ? 0.0 : (double) (mctx->allocated() - f.mapped_bytes()) / 1e6, chunk);
    // drafting: --drafting on (auto: the same - measured by the setup), with the drafter of --draft where it loads,
    // the prompt lookup always
    std::unique_ptr<metal::Drafter> dr;
    std::unique_ptr<metal::Speculator> sp;
    if (drafting == "on" || drafting == "auto") {
        if (chunk < metal::kWin) { std::fprintf(stderr, "ik2-metal: drafting wants --chunk %d or more\n", metal::kWin); return 2; }
        eng.enable_draft();
        if (!draft_path.empty()) {
            dr = std::make_unique<metal::Drafter>();
            const double td = now_s();
            if (!dr->load(draft_path, cpu ? (metal::Ops&) co : (metal::Ops&) *mo, eng, ctx, err,
                          [&](const void* p, size_t b, size_t sp_) { if (mo) mo->wrap_mapping(p, b, sp_); })) {
                std::printf("NOTE the drafter did not load (%s): drafting with the prompt lookup alone\n", err.c_str());
                dr.reset();
                err.clear();
            } else {
                std::fprintf(stderr, "ik2-metal: drafter %s, %.0f MB, its full-context layer %d positions, in %.1f s\n",
                             draft_path.c_str(), dr->bytes() / 1e6, dr->context_rows(), now_s() - td);
            }
        }
        sp = std::make_unique<metal::Speculator>();
        sp->init(eng, dr.get(), true);
    }
    if (serve_mode) return serve(eng, c, ctx, sp.get());
    if (window_check > 1) {   // (--window-check B: verify windows of B against one-token passes, logit for logit)
        const int B = std::min(window_check, metal::kWin);
        eng.enable_draft();
        eng.prompt(ids.data(), (int) ids.size());
        const int P0 = eng.pos();
        std::vector<int> ref;
        std::vector<std::vector<float>> rl;
        for (int i = 0; i < n + B; ++i) {
            const float* lg = eng.head_logits();
            rl.emplace_back(lg, lg + eng.n_rows());
            ref.push_back(mref::argmax(lg, eng.n_rows()));
            eng.forward(&ref.back(), 1);
        }
        eng.reset();
        eng.prompt(ids.data(), (int) ids.size());
        std::mt19937_64 rng(7);
        int i = 0, rows = 0, same = 0, top1 = 0, windows = 0;
        double maxd = 0;
        while (i + B <= n) {   // the window at step i: anchor ref[i], drafts ref[i+1..], one draft wrong at random
            std::vector<int> tk(ref.begin() + i, ref.begin() + i + B);
            const int bad = 1 + (int) (rng() % (uint64_t) B);   // (B: none wrong)
            if (bad < B) tk[(size_t) bad] = (tk[(size_t) bad] + 17) % eng.n_rows();
            eng.forward(tk.data(), B, true);
            eng.sync();
            const float* lg = eng.window_logits().as<float>();
            eng.sync();
            for (int j = 0; j < bad && j < B; ++j) {   // (rows up to the wrong draft see the true tokens)
                const float* a = lg + (size_t) j * eng.n_rows();
                const float* b = rl[(size_t) (i + j + 1)].data();   // (row j: after tk[j], the reference's next)
                same += !std::memcmp(a, b, (size_t) eng.n_rows() * 4);
                top1 += mref::argmax(a, eng.n_rows()) == ref[(size_t) (i + j + 1)];
                for (int v = 0; v < eng.n_rows(); ++v) maxd = std::max(maxd, (double) std::fabs(a[v] - b[v]));
                ++rows;
            }
            const int keep = std::min(bad, B);
            eng.rollback(keep);
            i += keep, ++windows;
        }
        std::printf("window check: %d windows of %d at %d, %d rows: %d the one-token pass's to the bit, top-1 %d, "
                    "max |dlogit| %.3g\n", windows, B, P0, rows, same, top1, maxd);
        return same == rows ? 0 : 1;
    }
    if (bench_rows > 0) {   // (--bench-rows R: forward(T) for T = 1 .. R at the prompt's depth, ms each)
        std::fprintf(stderr, "config: layers %d visits %d C %d H %d KV %d D %d E %d K %d F %d rows %d out type %d\n",
                     c.n_layer, c.n_visit, c.C, c.H, c.KV, c.D, c.E, c.K, c.F, c.n_rows, 0);
        eng.prompt(ids.data(), (int) ids.size());
        eng.sync();
        const int P = eng.pos();
        std::vector<int> tk(16, 1000);
        const char* only = std::getenv("IK2_BENCH_ONLY");   // (one width: a profile of its kernels)
        for (int T = only ? std::atoi(only) : 1; T <= (only ? std::atoi(only) : bench_rows); ++T) {
            double best = 1e9, sum = 0;
            for (int r = 0; r < 6; ++r) {
                eng.set_pos(P);
                const double a = now_s();
                eng.forward(tk.data(), T);
                eng.sync();
                const double ms = (now_s() - a) * 1e3;
                if (r) best = std::min(best, ms), sum += ms;
            }
            std::printf("rows %d: %.2f ms best, %.2f mean (%.2f x one row)\n", T, best, sum / 5, 0.0);
        }
        return 0;
    }
    FILE* lf = logits_out.empty() ? nullptr : std::fopen(logits_out.c_str(), "wb");
    const double t1 = now_s();
    eng.prompt(ids.data(), (int) ids.size());
    const float* lg0 = eng.head_logits();
    const double t_first = now_s();
    (void) lg0;
    // greedy (or forced) tokens; --logits-out: each step's logits, before its token is fed
    std::vector<int> out;
    const int steps = force.empty() ? n : (int) force.size();
    for (int i = 0; i < steps; ++i) {
        int tok;
        if (lf) {
            const float* lg = eng.head_logits();
            std::fwrite(lg, 4, (size_t) eng.n_rows(), lf);
            tok = mref::argmax(lg, eng.n_rows());
        } else {
            tok = eng.head_argmax();
        }
        out.push_back(tok);
        std::printf("%d%s", tok, i + 1 == steps ? "\n" : ",");
        std::fflush(stdout);
        if (i + 1 < steps) {
            const int feed = force.empty() ? tok : force[(size_t) i];
            eng.forward(&feed, 1);
        }
    }
    const double t2 = now_s();
    if (lf) std::fclose(lf);
    std::fprintf(stderr, "ik2-metal: prompt %zu tokens in %.2f s (%.1f tok/s), %d tokens in %.2f s (%.2f tok/s)\n",
                 ids.size(), t_first - t1, ids.size() / (t_first - t1), (int) out.size(), t2 - t_first,
                 out.size() > 1 ? (out.size() - 1) / (t2 - t_first) : 0.0);
    return 0;
}
