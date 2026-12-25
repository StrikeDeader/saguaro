// src/ds4/ds4_main.cpp - maya-ds4: DeepSeek-V4.1-Flash on Maya.
//
//   maya-ds4 --pack <model>/maya-ds4 --ids 0,128803,... --n 16          greedy tokens after the ids
//   maya-ds4 --pack ... --ids ... --dump-logits out.f32                every position's logits (the oracle's check)
//   maya-ds4 --pack ... --ids ... --graphs-check 64 [--n 0]            the same-state graphs check (SAGUARO_DS4_GRAPHS)
//   maya-ds4 --pack ... --serve                                       Maya's engine protocol on stdin / stdout
//
// --serve speaks what serve/server.py's StrataEngine expects: INFO lines, then `READY <context> stop pause
// multi=<n> keepread` (the two last words where they hold); per request
// `GEN <max_new> [key=value ...] <id,id,...>` answered by `T <id>` lines and `DONE <generated> <prompt> <prompt ms>
// <decode ms> <stop|length|cancel> <accepted> <offered> <reused> <hits> <lookups>` (the drafts; the decode's routed
// experts in VRAM / all); `STOP` ends a request early, `PAUSE` ends it the same way and keeps the conversation's
// state with what it read or wrote (the server's fair slices; `PAUSE keep` is its first-slice form - the slot keep
// sets the conversation aside either way - and beside --parallel both take a rid: `PAUSE <rid> [keep]`), `QUIT` the
// engine.  Right before a request's DONE, a
// `DP kept=<n> offered=<n> ds_kept=<n> ds_offered=<n> lk_kept=<n> lk_offered=<n> rounds=<n> [pos=1:k/r,...]` line
// splits the same drafts by source (#590): DSpark's kept/offered (the sums less the prompt lookup's), the lookup's
// own drafts and rounds, and per draft position kept/reached (the single-conversation path only - with several
// decoding, the per-position counters are the engine's over every conversation, so DP there carries no pos=).  A prompt that
// continues the state (the conversation so far) reuses it; one that only shares the last prompt's start goes back to
// that prompt's end; anything else starts over.  `GENI <max_new> [keys] <file> <ids>` carries the prompt's pictures
// (the file: see read_pics); the state is shared only where the same picture sits at the same place.  The
// conversations are kept when another one takes the model (a slot each: the state, the compressed KV included),
// and across runs in SAGUARO_DS4_SLOT_DIR - so a request that does not continue the state but does continue a kept
// conversation reads only its new tokens (on by default; SAGUARO_DS4_SLOT_KEEP=0 turns it off).  A kept conversation holds its pictures' marks too (a
// span's start, its pixels' fingerprint, its length): it comes back only for a prompt whose pictures are the same at
// the same places.  `marks=<pos>,...` and `shared=<pos>` on a GEN ask for restore points besides the end of the last
// prompt (the server's SAGUARO_DS4_RESTORE_POINTS: the start of the last user message, a point near the prompt's tail,
// the end of the system prompt and tools): the read stops at each to keep the state there, and a later prompt that
// leaves this one past one of them goes back to it (ds4_marks.hpp).  `logprobs=<k>` (0 .. 20) asks for an
// `LP <id> <logprob> <id>:<logprob> ...` line after each T line: the token's log-probability and its row's k most likely
// (ds4_logprobs.hpp; INFO logprobs=20 says the engine has them).
#include "ds4_arch_defaults.hpp"
#include "ds4_broker.hpp"   // (PLAN-p7-ds4-port-3: the Broker's driver - SAGUARO_DS4_BROKER, off by default)
#include "ds4_evt.hpp"
#include "ds4_logprobs.hpp"
#include "ds4_marks.hpp"
#include "ds4_gguf.cuh"       // (--pack-info: the types the kernels take, asked of them)
#include "ds4_iq.cuh"
#include "ds4_model.hpp"
#include "ds4_packinfo.hpp"
#include "ds4_slots.hpp"
#include "ds4_pipe_sched.hpp"
#include "ds4_serve_wire.hpp"
#include "ds4_sfx_skip.hpp"
#include "ds4_watchdog.hpp"
#include "saguaro/platform/saguaro_env.hpp"
using maya::platform::saguaro_env;
#include "saguaro/core/vram_mark.hpp"
#include "saguaro/platform/idle_gate.hpp"
#include "saguaro/platform/fatal_trace.hpp"
#include "saguaro/platform/protocol_out.hpp"   // (PLAN-p1-stdout-swap: the protocol fd - stdout carries only protocol lines)
#include "saguaro/program/restore.hpp"
#include "saguaro/program/session_cap.hpp"
#include "saguaro/program/bg_writer.hpp"
#include "saguaro/program/stall_watch.hpp"   // (PLAN-nhs-other-engines: the batch stall detector's policy and state)
#include "saguaro/program/vram_live.hpp"
#include "saguaro/program/read_beat.hpp"
#include "saguaro/program/read_layers.hpp"
#include "saguaro/spec/draft_policy.hpp"
#include "saguaro/spec/suffix_drafter.hpp"

#include <cuda_profiler_api.h>

// the commit and the release this binary was built from (--version, the --verbose "saguaro ds4: build" line):
// cmake/build_id.cmake writes them at every build
#if __has_include("maya_build_id.h")
#include "maya_build_id.h"
#endif
#ifndef MAYA_BUILD_ID
#define MAYA_BUILD_ID "unknown"
#endif
#ifndef MAYA_RELEASE
#define MAYA_RELEASE "?"
#endif

#include <cstring>
#if !defined(MAYA_USE_HIP) && defined(__linux__)
#include <cuda_runtime_api.h>
#include <dlfcn.h>
// DS4_MODULE_WARM: the runtime's kernel registrations recorded on their way to libcudart (host stub + device name)
namespace {
struct RegKernel {
    const void* stub;
    const char* name;
};
std::vector<RegKernel>& reg_kernels() {
    static std::vector<RegKernel> v;   // (static init order: built on the first registration)
    return v;
}
}  // namespace
extern "C" void __cudaRegisterFunction(void** h, const char* host_fun, char* device_fun, const char* device_name,
                                       int thread_limit, uint3* tid, uint3* bid, dim3* b_dim, dim3* g_dim, int* w_size) {
    using Fn = void (*)(void**, const char*, char*, const char*, int, uint3*, uint3*, dim3*, dim3*, int*);
    static const Fn real = (Fn) dlsym(RTLD_NEXT, "__cudaRegisterFunction");
    reg_kernels().push_back({host_fun, device_name});
    real(h, host_fun, device_fun, device_name, thread_limit, tid, bid, b_dim, g_dim, w_size);
}
#endif

namespace maya::ds4 {
bool module_warm_on() {
    static const bool on = [] {
        const char* v = std::getenv("SAGUARO_DS4_MODULE_WARM");
        const char* ep = std::getenv("SAGUARO_DS4_EP");
        const char* ml = std::getenv("CUDA_MODULE_LOADING");
        // (DS4_EP=1 always: a kernel's first load waits for the device's running work, and EP's spinning takes and
        //  hand-off waits are that work - CUDA's lazy-loading deadlock)
        const bool want = (v != nullptr && std::atoi(v) != 0) || (ep != nullptr && std::strcmp(ep, "1") == 0);
        return want && (ml == nullptr || std::strcmp(ml, "EAGER") != 0);
    }();
    return on;
}
std::pair<int, int> module_warm_current() {
    int n = 0, bad = 0;
#if !defined(MAYA_USE_HIP) && defined(__linux__)
    std::vector<std::string> skip;
    if (const char* v = std::getenv("SAGUARO_DS4_MODULE_WARM_SKIP"))
        for (const char *p = v, *e; *p != '\0'; p = *e != '\0' ? e + 1 : e) {
            e = std::strchr(p, ',');
            if (e == nullptr) e = p + std::strlen(p);
            if (e > p) skip.emplace_back(p, (size_t) (e - p));
        }
    for (const RegKernel& k : reg_kernels()) {
        bool skipped = false;
        for (const std::string& s : skip) skipped = skipped || std::strstr(k.name, s.c_str()) != nullptr;
        if (skipped) continue;
        cudaFuncAttributes a{};
        if (cudaFuncGetAttributes(&a, k.stub) == cudaSuccess) ++n;
        else (void) cudaGetLastError(), ++bad;
    }
#endif
    return {n, bad};
}
}  // namespace maya::ds4

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <set>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>
#if defined(_WIN32)
#include <io.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <timeapi.h>
#pragma comment(lib, "winmm.lib")
#else
#include <unistd.h>
#include <cerrno>
#if defined(__linux__)
#include <sys/syscall.h>
#endif
#endif

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// the bytes this process had the storage read for it (Linux's /proc/self/io; -1 where there is none): the Monitor's
// disk reads a token, the experts read in place from the model's files included
long long io_read_bytes() {
#ifdef __linux__
    std::FILE* f = std::fopen("/proc/self/io", "r");
    if (f == nullptr) return -1;
    char line[128];
    long long v = -1;
    while (std::fgets(line, sizeof line, f) != nullptr)
        if (std::sscanf(line, "read_bytes: %lld", &v) == 1) break;
    std::fclose(f);
    return v;
#else
    return -1;
#endif
}

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    const char* p = s.c_str();
    while (*p) {
        char* e = nullptr;
        const long x = std::strtol(p, &e, 10);
        if (e == p) break;
        v.push_back((int) x);
        p = e;
        while (*p == ',' || *p == ' ') ++p;
    }
    return v;
}

void usage() {
    std::fprintf(stderr,
                 "saguaro-ds4 --pack <model>/maya-ds4 [--gpus 0,1,...] [--max-context N] [--reserve-mib N]\n"
                 "           [--vram-experts F] [--cpu-threads N] [--expert-profile FILE|none] [--no-expert-cache] [--verbose]\n"
                 "           [--tp N] [--threads on|off] [--prefill-chunk N] [--dspark on|off|none] [--dspark-conf F]\n"
                 "           [--suffix-draft N]\n"
                 "           [--vision on|off] [--mmap-experts on|off|auto] [--experts N (lossy: the router's top N)]\n"
                 "           [--parallel N (--serve: N conversations at once)]\n"
                 "           [--ssd-cache GB|auto|off [--ssd-policy lru|lfu]]   (the in-place experts in a RAM store; opt-in)\n"
                 "           [--ablate DIRECTION.gguf|ADAPTER.gguf [--ablate-layer N] [--ablate-scale F]]\n"
                 "           (--ids I,J,... | @FILE [--images FILE] [--n N] [--dump-logits FILE] | --ppl FILE | --serve\n"
                 "           | --encode-image FILE.rgb --size WxH --dump-image OUT)\n"
                 "saguaro-ds4 --pack <model>/maya-ds4 --pack-info [--expert-profile FILE]   the pack described: no GPU, no "
                 "weights read\n"
                 "saguaro-ds4 --version   the release and the commit it was built from\n"
                 "saguaro-ds4 --pack ... --profile-run FILE [--profile-out OUT]   an expert profile from a corpus (a line "
                 "of ids each)\n"
                 "           [--profile-readonly] [--profile-out OUT]   any run: the profile never written back; this "
                 "run's counts alone to OUT\n"
                 "saguaro-ds4 --pack ... --spec-eval FILE [--n N]   the drafter's acceptance over prompts, every draft "
                 "verified (DS4_ROUND_LOG=<file>: a line a round)\n"
                 "saguaro-ds4 --pack ... --sampler-test N --ids I,J,...   speculative sampling against the model's own "
                 "draws\n");
}

// --pack-info: the types the kernels take, asked of them (ds4_gguf / ds4_iq: the routed experts' and the dense GEMVs'
// ggml types; the EXL3 kernels' bitrates with the mul1 codebook)
maya::ds4::KernelTypes kernel_types() {
    namespace gg = maya::ds4::gguf;
    maya::ds4::KernelTypes kt;
    kt.name = [](int t) { return gg::type_name(t); };
    kt.expert = [](int t) { return gg::expert_type_ok(t); };
    kt.dense = [](int t) { return t != gg::kTypeMXFP4 && gg::iq::mv_supported(t); };
    kt.exl3_k2 = [](int k2) { return maya::kernels::exl3::k2_supported(k2, 2); };
    return kt;
}

// stdin lines on a thread, so a request can see STOP while it decodes.  read(2), not std::cin - glibc's exit()
// flushes stdio and waits on stdin's lock, which getline holds while it waits for input (the GLM serve's pattern)
struct Lines {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> q;
    bool eof = false;
    std::atomic<bool> stop{false};
    // PAUSE (the server's fair slices and priority preemptions, as GLM's, hy4_main.cpp:448's and ling_main.cu:633's):
    // the cut lands where a STOP lands - at the next token boundary - and the state stays with it (the read's keep
    // points and restore points, the answer at the token it wrote: what a STOP already keeps here), so these flags
    // only say that the pause ended the request, not a plain cut (the note after its DONE), and `keep` is GLM's
    // first-slice form: the slot keep (SAGUARO_DS4_SLOT_KEEP, on by default) setting the conversation aside already
    // is that ask, so nothing else changes (ds4_serve_wire.hpp).
    std::atomic<bool> pause_req{false}, pause_keep{false};
    // --parallel: `STOP <rid>` ends that request alone (stop_rids), a bare STOP, QUIT or the input's end all of them;
    // PAUSE tags the requests the same way (the server sends PAUSE <rid> when READY said multi=)
    std::vector<long long> stop_rids, pause_rids;
    std::atomic<bool> stop_all{false}, pause_all{false};
    bool stopped(long long rid) {
        if (stop_all.load()) return true;
        std::lock_guard<std::mutex> lk(mu);
        return std::find(stop_rids.begin(), stop_rids.end(), rid) != stop_rids.end();
    }
    bool paused(long long rid) {   // (the same cuts, said as pauses: for the stderr note of where it stands)
        if (pause_all.load()) return true;
        std::lock_guard<std::mutex> lk(mu);
        return std::find(pause_rids.begin(), pause_rids.end(), rid) != pause_rids.end();
    }
    void forget(long long rid) {   // (the request is over: a late STOP of it changes nothing)
        std::lock_guard<std::mutex> lk(mu);
        stop_rids.erase(std::remove(stop_rids.begin(), stop_rids.end(), rid), stop_rids.end());
        pause_rids.erase(std::remove(pause_rids.begin(), pause_rids.end(), rid), pause_rids.end());
    }
    void start() {
        std::thread([this] {
            std::string l, buf;
            char chunk[4096];
            auto getline_fd = [&](std::string& out) -> bool {
                for (;;) {
                    const size_t nlpos = buf.find('\n');
                    if (nlpos != std::string::npos) {
                        out.assign(buf, 0, nlpos);
                        buf.erase(0, nlpos + 1);
                        return true;
                    }
#if defined(_WIN32)
                    const int n = _read(0, chunk, (unsigned) sizeof chunk);
#else
                    const ssize_t n = ::read(0, chunk, sizeof chunk);
                    if (n < 0 && errno == EINTR) continue;
#endif
                    if (n <= 0) {
                        if (buf.empty()) return false;
                        out.swap(buf);
                        buf.clear();
                        return true;
                    }
                    buf.append(chunk, (size_t) n);
                }
            };
            while (getline_fd(l)) {
                maya::platform::idle_poke();   // (the service threads asleep after a long quiet wake for this line)
                if (!l.empty() && l.back() == '\r') l.pop_back();
                const maya::ds4::wire::ControlHit hit = maya::ds4::wire::classify_control_line(l);
                std::lock_guard<std::mutex> lk(mu);
                if (hit.kind == maya::ds4::wire::Control::Stop) {
                    stop.store(true);
                    if (hit.all) stop_all.store(true);
                    else stop_rids.push_back(hit.rid);
                    cv.notify_all();
                    continue;
                }
                if (hit.kind == maya::ds4::wire::Control::Pause) {
                    pause_keep.store(hit.keep);
                    pause_req.store(true);
                    if (hit.all) pause_all.store(true);
                    else pause_rids.push_back(hit.rid);
                    stop.store(true);   // (the same cut: the read's stop checks and the decode's round checks take it)
                    if (hit.all) stop_all.store(true);
                    else stop_rids.push_back(hit.rid);
                    cv.notify_all();
                    continue;
                }
                if (l == "QUIT") stop.store(true), stop_all.store(true);
                q.push_back(l);
                cv.notify_all();
            }
            std::lock_guard<std::mutex> lk(mu);
            eof = true;
            stop.store(true);
            stop_all.store(true);
            cv.notify_all();
        }).detach();
    }
    bool next(std::string& l) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return !q.empty() || eof; });
        if (q.empty()) return false;
        l = q.front();
        q.pop_front();
        return true;
    }
};

// DS4_PROF: the GPU's time a decoded token by stage between two snapshots - the CLI's run, or a serve request's
// decode (one line a request whose decode was profiled, so a caller can count them)
void prof_line(const maya::ds4::Stats& s0, const maya::ds4::Stats& s) {
    if (s.prof_tokens <= s0.prof_tokens) return;
    const double pt = (double) (s.prof_tokens - s0.prof_tokens);
    double sum = 0;
    for (int i = 0; i < 6; ++i) sum += (s.prof_ms[i] - s0.prof_ms[i]) / pt;
    std::fprintf(stderr, "GPU per token (DS4_PROF): %.2f ms - between layers %.2f, attention %.2f, routing + shared "
                         "expert %.2f, experts gate/up %.2f, waiting for the CPU lane %.2f, down + post %.2f; %lld tokens\n",
                 sum, (s.prof_ms[0] - s0.prof_ms[0]) / pt, (s.prof_ms[1] - s0.prof_ms[1]) / pt,
                 (s.prof_ms[2] - s0.prof_ms[2]) / pt, (s.prof_ms[3] - s0.prof_ms[3]) / pt,
                 (s.prof_ms[4] - s0.prof_ms[4]) / pt, (s.prof_ms[5] - s0.prof_ms[5]) / pt,
                 (long long) (s.prof_tokens - s0.prof_tokens));
    // (each GPU apart, a step - a step being one token, or one verify window with DS4_PROF_T - and its rows)
    const double rows = (double) (s.prof_rows - s0.prof_rows) / pt;
    for (int dv = 0; dv < 2; ++dv) {
        double d[6], sd = 0;
        for (int i = 0; i < 6; ++i) sd += (d[i] = (s.prof_dev_ms[dv][i] - s0.prof_dev_ms[dv][i]) / pt);
        if (sd <= 0) continue;
        std::fprintf(stderr, "GPU%d per step (DS4_PROF): %.3f ms - between layers %.3f, attention %.3f, routing + shared "
                             "expert %.3f, experts gate/up %.3f, waiting for the CPU lane %.3f, down + post %.3f; %.2f rows a "
                             "step, %lld steps\n",
                     dv, sd, d[0], d[1], d[2], d[3], d[4], d[5], rows, (long long) (s.prof_tokens - s0.prof_tokens));
    }
}

// The drafts between two stats: each draft position (1st, 2nd, ..) - how often it was verified with every draft
// before it kept, and how often it was kept then
std::string per_position(const maya::ds4::Stats& s0, const maya::ds4::Stats& s1) {
    std::string pp = "per position (kept / reached):";
    for (int i = 0; i < 8; ++i) {
        const long long r = s1.draft_reached[i] - s0.draft_reached[i], k = s1.draft_kept[i] - s0.draft_kept[i];
        if (r <= 0) break;
        char b[64];
        std::snprintf(b, sizeof b, " %d: %lld/%lld %.0f%%", i + 1, k, r, 100.0 * (double) k / (double) r);
        pp += b;
    }
    return pp;
}

// The same per-position counters as per_position(), in the DP line's key=value form (" pos=1:k/r,2:k/r", empty
// when no draft was verified): one pair per position reached in this request's verify windows
std::string positions_kv(const maya::ds4::Stats& s0, const maya::ds4::Stats& s1) {
    std::string out;
    for (int i = 0; i < 8; ++i) {
        const long long r = s1.draft_reached[i] - s0.draft_reached[i], k = s1.draft_kept[i] - s0.draft_kept[i];
        if (r <= 0) break;
        char b[48];
        std::snprintf(b, sizeof b, "%s%d:%lld/%lld", i == 0 ? " pos=" : ",", i + 1, k, r);
        out += b;
    }
    return out;
}

// The drafts' cut on the product of their confidences (DeepInfer's cumulative rule, GLM's spec_cum): a draft is
// verified while the chance that it and every draft before it are kept stays at least this - a long window whose later
// drafts are likely lost is not verified whole.  SAGUARO_DS4_DSPARK_CUM=F (SAGUARO_DS4_DSPARK_CUM), a request's dspark_cum
// key; 0: off, only the floor on each draft's own confidence (dspark_conf).  0.5 by default: a Radeon 8065S, Maya-S,
// greedy over code / chat / a list, two runs: decode 12.04 -> 12.82 tok/s (+6.5%), the same tokens
float dspark_cum_default() {
    static const float v = [] {
        const char* e = std::getenv("SAGUARO_DS4_DSPARK_CUM");
        return e != nullptr ? (float) std::atof(e) : 0.5f;
    }();
    return v;
}

// Prompt lookup beside DSpark (the suffix drafter: the tokens that followed an earlier repeat of the context - code
// edits, quoted text, a list that comes back): a round whose lookup proposal starts with DSpark's first draft verifies
// the lookup's tokens instead where the draft policy (saguaro/spec/draft_policy.hpp) expects more committed tokens a
// millisecond from them - from this PC's round times by window size and the lookup drafts' acceptance, both measured
// as it decodes - so a lookup window may run past DSpark's block, up to verify_max().  Only which drafts are verified
// changes: verify() keeps a draft the drafter did not draw with probability p(d) (q a point at it), so every token is
// still the model's own draw.  Not beside DS4_DSPARK_SAMPLE=1's drawn drafts (the choice would then hang on a draw).
// A round with no drafter window (--dspark none or off, or DSpark resting after drafts below its confidence) weighs
// the lookup's drafts against a plain step the same way.  --suffix-draft N: the shortest match it proposes from (3; 0:
// off)
struct Lookup {
    maya::spec::SuffixDrafter sfx;
    maya::spec::DraftPolicy policy;   // (over the engine's life: the round times are this PC's)
    std::vector<int32_t> buf;
    // (SAGUARO_DS4_SFX_SKIP) the drafter's window the last round offered: the skip's gate weighs the lookup
    // against it (DraftPolicy::trust's t_mtp; 0 before any round - choose() reads it as one row).  round() sets
    // it after the drafter's cut, as MM3's lookup does.
    int t_mtp = 0;
    long long windows = 0, offered = 0, accepted = 0;   // the lookup's own rounds and drafts
    Lookup(int min_match, int max_t, size_t cap) : sfx(min_match, 64, cap), policy(max_t), buf((size_t) max_t) {}
    void start(const std::vector<int32_t>& ctx) {   // a request's history: what the state has consumed
        sfx.reset();
        sfx.append(ctx.data(), ctx.size());
    }
};

// DS4_ROUND_LOG=<file>: a line a decoding round that drafted (appended) - the tag (ids: the CLI's run, p<n>: a
// --spec-eval prompt, r<n> / rid<n>: a serve request), the position, the drafts' source (dspark / lookup), how many
// were made, verified and kept, and the drafter's confidences for its drafts (- for the lookup's): the drafter's
// acceptance read off afterwards, for any confidence floor.  The rounds of one conversation at a time (a --parallel
// step of several is not logged).  --spec-eval reads the last round's note (record) without a file too
struct RoundLog {
    std::FILE* f = nullptr;
    bool record = false;
    std::string tag = "-";
    // the last round's note: drafts made (-1: no drafter round), verified, kept; the drafter's confidences
    int made = -1, verified = 0, kept = 0;
    bool lookup = false;
    std::vector<float> conf;
    bool on() const { return f != nullptr || record; }
    void note(long long pos, bool lk, int made_, int verified_, int kept_, const std::vector<float>& c) {
        made = made_, verified = verified_, kept = kept_, lookup = lk;
        conf = c;
        if (f == nullptr) return;
        std::fprintf(f, "%s\t%lld\t%s\t%d\t%d\t%d\t", tag.c_str(), pos, lk ? "lookup" : "dspark", made_, verified_, kept_);
        if (lk || c.empty()) std::fputc('-', f);
        for (size_t i = 0; !lk && i < c.size(); ++i) std::fprintf(f, "%s%.4f", i ? "," : "", c[i]);
        std::fputc('\n', f);
        std::fflush(f);
    }
};
RoundLog& round_log() {
    static RoundLog r = [] {
        RoundLog x;
        if (const char* p = std::getenv("SAGUARO_DS4_ROUND_LOG")) {
            x.f = std::fopen(p, "a");
            if (x.f == nullptr) std::fprintf(stderr, "saguaro ds4: DS4_ROUND_LOG=%s: cannot open it\n", p);
            else std::fprintf(x.f, "# tag\tposition\tsource\tmade\tverified\tkept\tconfidences\n");
        }
        return x;
    }();
    return r;
}


// DS4_DRAFT_COST=1 (SAGUARO_DS4_DRAFT_COST): DSpark's window by what a verified row costs on this PC, in place of the
// fixed cut on the product of the confidences (SAGUARO_DS4_DSPARK_CUM) - the cost-aware window of
// saguaro/spec/draft_policy.hpp.  Under the floor on each draft's own confidence (dspark_conf), a request alone verifies
// the drafts that commit the most tokens a millisecond at the measured round time of its window's rows; with
// --parallel the windows of a step are planned together at the measured time of a step of that many requests by its
// rows in all, so a request's extra rows are charged for the time they add to the others' tokens too, and a request
// whose drafts are likelier to hold may take more than an even share of the 16 rows.  Every draft is still verified:
// the same tokens, only the speed moves.  A request's own dspark_cum key keeps the fixed cut for it.  Off by default
// (opt-in until measured on GPUs: a choice made from timings)
struct DraftCost {
    maya::spec::DraftPolicy alone;                 // a request alone (and the drafter's acceptance table for all)
    std::vector<maya::spec::DraftPolicy> shared;   // --parallel: steps of n requests at [n - 2], by their rows in all
    explicit DraftCost(int max_t) : alone(max_t), shared(7, maya::spec::DraftPolicy(max_t)) {}
    std::string text() const {   // (the log's line: the measured round times by rows, ms (rounds))
        std::string s = "alone " + alone.cost_text();
        for (size_t i = 0; i < shared.size(); ++i)
            if (!shared[i].cost_text().empty()) s += "; " + std::to_string(i + 2) + " at once " + shared[i].cost_text();
        return s;
    }
};

// SAGUARO_DS4_SFX_SKIP=1 (default off; Basalt #2403's port, QFN's SAGUARO_SFX_SKIP): a round whose prompt lookup
// holds a long reliable match skips its DSpark block draft launch - the lookup's proposal carries the verify
// window instead (round()'s skip; ds4_sfx_skip.hpp's gate).  Verification is exact for any window: the greedy
// tokens are identical on vs off - it moves speed only.  Default off, as QFN's is (both unmeasured on card): the
// four-arm A/B (skip off/on crossed with the drafter's window off/on, greedy answers byte-equal, decode not
// slower) is the manager's.
static const bool sfx_skip = maya::ds4::sfx_skip_env(saguaro_env("DS4_SFX_SKIP"));

// One round of decoding after `tok` (the token at pos(), not fed yet): with the drafter, its drafts while their
// confidence holds (at most `room` - 1 of them) - or the lookup's (lk, above) - verified together; else a plain step.
// `out` gets the tokens that follow tok (the accepted drafts, then the trunk's next), the last of them the next round's
// tok.  dc (DS4_DRAFT_COST, above): how many of the drafts by their cost
bool round(maya::ds4::Model& m, int tok, int room, bool spec, float conf_min, float temperature, float top_p, int top_k,
           float min_p, unsigned long long seed, unsigned long long& counter, std::vector<int>& out, int& offered,
           int& accepted, std::string& err, float cum_min = -1.0f, Lookup* lk = nullptr, DraftCost* dc = nullptr) {
    out.clear();
    offered = accepted = 0;
    const double t0 = now_ms();
    int match = 0;
    const bool drafter = spec && room > 1 && m.draft_block() > 0;
    RoundLog& rl = round_log();   // (DS4_ROUND_LOG, --spec-eval)
    const long long pos0 = rl.on() ? (long long) m.pos() : 0;
    if (rl.on()) rl.made = -1;
    if (drafter) {
        std::vector<int> drafts;
        std::vector<float> conf;
        // (the lookup's proposal first: with one, the drafter makes its first row even past the cut - the lazy head
        //  would skip it at a cut first draft, leaving none to weigh the lookup against; past it, the lazy cut)
        const int k = lk != nullptr ? lk->sfx.propose(std::min(room, m.verify_max()) - 1, lk->buf.data()) : 0;
        // SAGUARO_DS4_SFX_SKIP (Basalt #2403's port, QFN's SAGUARO_SFX_SKIP): the round's DSpark block draft
        // launch is skipped when the prompt lookup holds a long reliable match at the tail (ds4_sfx_skip.hpp's
        // gate: the match floor, the window's own room, the policy's trust) - the lookup's proposal carries the
        // verify window, the plan follows the text while the drafts are not ready, and the skipped round's lesson
        // is taken at the verdict (the policy observes it as a lookup window; verify() seeds the drafter's rings
        // with what it keeps, so the drafter's context still follows every token).  Verification is exact for any
        // window: the greedy tokens are identical on vs off - it moves speed only.
        if (sfx_skip && lk != nullptr && k > 0) {
            match = lk->sfx.last_match();
            const maya::ds4::SfxSkip sk =
                maya::ds4::sfx_skip_round(match, k, std::min(room, m.verify_max()), lk->t_mtp,
                                          m.drafts_sampled_at(temperature), lk->policy);
            if (sk.skip) {
                const std::vector<int> lkd(lk->buf.begin(), lk->buf.begin() + sk.drafts);
                int acc = 0, next = -1;
                if (!m.verify(tok, lkd, temperature, top_p, top_k, min_p, seed, counter, acc, next, err)) return false;
                if (rl.on()) rl.note(pos0, true, k, sk.drafts, acc, {});
                counter += (unsigned long long) acc + 1;
                for (int i = 0; i < acc; ++i) out.push_back(lkd[(size_t) i]);
                out.push_back(next);
                offered = sk.drafts;
                accepted = acc;
                const double ms = now_ms() - t0;
                lk->policy.observe(true, sk.drafts + 1, acc, match, ms);
                ++lk->windows;
                lk->offered += offered;
                lk->accepted += accepted;
                if (dc != nullptr) dc->alone.observe_cost(sk.drafts + 1, ms);
                return true;
            }
        }
        // the round's cut for the lazy drafter: the drafts-cost window keeps the drafts under the floor alone (no
        // running product), the plain cut the product too
        const bool dc_win = dc != nullptr && cum_min < 0;
        if (!dc_win && cum_min < 0) cum_min = dspark_cum_default();
        const int max_n = dc_win ? std::min(room - 1, maya::spec::DraftPolicy::kMaxT - 1) : room - 1;
        if (!m.draft(tok, drafts, conf, err, temperature, top_p, top_k, min_p, seed, counter, max_n, conf_min,
                     dc_win ? 0.0f : cum_min, k > 0 ? 1 : 0))
            return false;
        const int made = (int) drafts.size();
        int keep = 0;
        if (dc != nullptr) dc->alone.set_context(m.pos());
        if (dc != nullptr && cum_min < 0) {   // (the drafts under the floor; of those, the window that pays best)
            int n = 0;
            while (n < (int) drafts.size() && n < room - 1 && n < maya::spec::DraftPolicy::kMaxT - 1 &&
                   conf[(size_t) n] >= conf_min)
                ++n;
            double q[maya::spec::DraftPolicy::kMaxT];
            dc->alone.chain(conf.data(), n, q);
            keep = dc->alone.window(q, n, room) - 1;
        } else {
            if (cum_min < 0) cum_min = dspark_cum_default();
            float cum = 1.0f;
            while (keep < (int) drafts.size() && keep < room - 1 && conf[(size_t) keep] >= conf_min &&
                   (cum *= conf[(size_t) keep]) >= cum_min)
                ++keep;
        }
        if (lk != nullptr) lk->t_mtp = keep + 1;   // (the drafter's window this round offered: the skip's gate weighs the lookup against it next round)
        bool from_lk = false;
        if (lk != nullptr && !drafts.empty() && !m.drafts_sampled()) {
            match = lk->sfx.last_match();
            if (k > 0 && lk->buf[0] == drafts[0]) {
                const maya::spec::DraftPolicy::Pick pk = lk->policy.choose(keep + 1, k, match);
                if (pk.lookup) {
                    keep = pk.t - 1;
                    drafts.assign(lk->buf.begin(), lk->buf.begin() + keep);
                    from_lk = true;
                }
            }
        }
        if (keep > 0) {
            drafts.resize((size_t) keep);
            int acc = 0, next = -1;
            if (!m.verify(tok, drafts, temperature, top_p, top_k, min_p, seed, counter, acc, next, err)) return false;
            if (rl.on()) rl.note(pos0, from_lk, from_lk ? keep : made, keep, acc, conf);
            counter += (unsigned long long) acc + 1;
            for (int i = 0; i < acc; ++i) out.push_back(drafts[(size_t) i]);
            out.push_back(next);
            offered = keep;
            accepted = acc;
            if (dc != nullptr) {   // (the round's time by its rows, the lookup's windows too; DSpark's drafts' verdicts)
                dc->alone.observe_cost(keep + 1, now_ms() - t0);
                if (!from_lk) dc->alone.observe_drafts(conf.data(), keep, acc);
            }
            if (lk != nullptr) {
                lk->policy.observe(from_lk, keep + 1, acc, match, now_ms() - t0);
                if (from_lk) {
                    ++lk->windows;
                    lk->offered += keep;
                    lk->accepted += acc;
                }
            }
            return true;
        }
        if (rl.on() && made > 0) rl.note(pos0, false, made, 0, 0, conf);   // (drafts made, none confident enough)
    }
    // no drafter this round (DSpark not loaded or off, or resting after a round of drafts below its confidence): the
    // lookup's drafts alone, where the policy expects more committed tokens a millisecond from them than from a plain
    // step - each a point to verify(), as beside DSpark
    if (lk != nullptr && !drafter && room > 1) {
        const int k = lk->sfx.propose(std::min(room, m.verify_max()) - 1, lk->buf.data());
        match = lk->sfx.last_match();
        maya::spec::DraftPolicy::Pick pk;
        if (k > 0) pk = lk->policy.choose(1, k, match);
        if (pk.lookup && pk.t > 1) {
            const std::vector<int> drafts(lk->buf.begin(), lk->buf.begin() + (pk.t - 1));
            int acc = 0, next = -1;
            if (!m.verify(tok, drafts, temperature, top_p, top_k, min_p, seed, counter, acc, next, err)) return false;
            if (rl.on()) rl.note(pos0, true, k, (int) drafts.size(), acc, {});
            counter += (unsigned long long) acc + 1;
            for (int i = 0; i < acc; ++i) out.push_back(drafts[(size_t) i]);
            out.push_back(next);
            offered = (int) drafts.size();
            accepted = acc;
            lk->policy.observe(true, pk.t, acc, match, now_ms() - t0);
            ++lk->windows;
            lk->offered += offered;
            lk->accepted += acc;
            return true;
        }
    }
    if (!m.step(tok, true, err)) return false;
    out.push_back(m.sample(temperature, top_p, top_k, min_p, seed, counter++));
    if (lk != nullptr) lk->policy.observe(false, 1, 0, match, now_ms() - t0);
    if (dc != nullptr && drafter) dc->alone.observe_cost(1, now_ms() - t0);   // (drafted, none verified)
    return true;
}

struct Req {
    long long max_new = 0;
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    unsigned long long seed = 0;
    int spec = -1;          // spec=0|1: this request drafts or not (-1: as the engine was started)
    float conf = -1.0f;     // dspark_conf=F: the drafts' confidence floor for this request (-1: the engine's)
    float cum = -1.0f;      // dspark_cum=F: the cut on the product of the confidences (-1: the engine's, dspark_cum_default)
    int lookup = -1;        // suffix_draft=0|1: this request's prompt lookup off / on (-1: as the engine was started)
    // the penalties (penalty_last_n / _repeat / _freq / _present, llama.cpp's): over the last pen_n tokens of the state
    // (-1: the whole context, which the engine caps at its window; 0: none)
    int pen_n = 0;
    float pen_repeat = 1.0f, pen_freq = 0.0f, pen_present = 0.0f;
    // the thinking budget (think_budget=<n> think_end=<id>, the server's run config `thinking_budget`): a reasoning
    // block still open after n tokens of the answer is closed - its next token is think_end - and the answer follows
    long long think_budget = 0;
    int think_end = -1;
    // the soft close (#746; think_soft=<n> think_stop=<ids> think_weak=<ids> think_dig=<ids>, the server's THINK_GRACE
    // close): past n tokens, the first token that ends a sentence or line (think_stop; think_weak: a bare . ! ? that
    // does not follow a token ending in a digit or a dot, think_dig) ends the reasoning as the budget does - the
    // rounds are cut at n and are single steps past it, so the state ends at that token and the next token is
    // think_end: the prompt that follows is a continuation of the state (no re-read of the thinking)
    long long think_soft = 0;
    std::unordered_set<int> soft_stop, soft_weak, soft_dig;
    int soft_prev = -1;
    bool soft_hit = false;
    bool soft_check(int tok, long long produced) {
        bool hit = false;
        if (think_soft > 0 && produced >= think_soft)
            hit = soft_stop.count(tok) != 0 || (soft_weak.count(tok) != 0 && soft_dig.count(soft_prev) == 0);
        soft_prev = tok;
        return hit;
    }
    // a round's room under the soft close: cut at the soft point, single steps past it
    long long soft_room(long long room, long long produced) const {
        if (think_soft <= 0) return room;
        return produced < think_soft ? std::min(room, think_soft - produced) : std::min<long long>(room, 1);
    }
    std::string file;   // GENI: the pictures
    std::vector<int> ids;
    long long rid = -1;   // rid=<id> (--parallel: every request's, its lines tagged with it)
    // marks=<pos>,... and shared=<pos>: restore points the read keeps (the server's: the start of the last user
    // message, a point near the prompt's tail; the end of a start other conversations share, given up last) - a later
    // prompt that leaves this one past one of them goes back there (ds4_marks.hpp); none: as before
    std::vector<int64_t> marks;
    long long shared = -1;
    // tail=<pos>: the point near the prompt's tail (SAGUARO_DS4_RESTORE_TAIL), kept as the marks are unless its read stop
    // costs more on this PC than reading its tokens again (TailCost, ds4_marks.hpp); -1: none
    long long tail = -1;
    // logprobs=<k> (0 .. 20; the server's OpenAI logprobs / top_logprobs): after each T line an LP line - the token's
    // logprob and its row's k most likely (ds4_logprobs.hpp); -1: none, the request exactly as without
    int logprobs = -1;
    // logit_bias=<id>:<bias>,... (OpenAI's logit_bias; the server's ignore_eos bans the end tokens with -100): added to
    // the logits of every pick of the answer (Model::set_logit_bias); none: the picks exactly as without
    std::vector<std::pair<int, float>> bias;
    // PLAN-turbo-live (turbo_drop=N turbo_skip=ssd|ram, serve/turbo_live.py): this request's lossy speed options,
    // applied to its conversation's answer tokens only: top-k minus N experts (renormalised) and / or leaving out
    // what the SSD ("ssd") / non-VRAM ("ram") tiers would serve - the engine's DISK_SKIP / RAM_SKIP rule at the
    // bar 1.0 (Model::set_turbo; the windows' routes, the drafts' layers aside).  Absent: off, an exact request.
    int turbo_drop = 0, turbo_skip = 0;
};

// A prompt's picture: where its span starts, its pixels (the server's resize: RGB rows, both sides multiples of the
// patch size), a hash of them; once encoded, its span's rows
struct Pic {
    int64_t start = 0;
    int width = 0, height = 0;
    uint64_t hash = 0;
    size_t len = 0;   // the span (0: not known yet)
    std::vector<uint8_t> rgb;
};

// the same picture at the same place (start and pixel hash): `v` holds `q`.  Templated on the picture type: a
// slot keeps its pictures as SlotPic's start and hash alone (src/ds4/ds4_slots.hpp), a prompt's as Pic's
template <class H, class Q>
bool pic_same(const std::vector<H>& v, const Q& q) {
    for (const H& x : v)
        if (x.start == q.start && x.hash == q.hash) return true;
    return false;
}

// do `have` and `want` agree on every picture that starts before `c` - both ways (no picture in one, none missed in
// the other): the states up to `c` share their pictures (a slot's SlotPic's against a prompt's Pic's)
template <class H, class Q>
bool pics_match(const std::vector<H>& have, const std::vector<Q>& want, size_t c) {
    for (const Q& q : want)
        if ((size_t) q.start < c && !pic_same(have, q)) return false;
    for (const H& q : have)
        if ((size_t) q.start < c && !pic_same(want, q)) return false;
    return true;
}

// GENI's file: int32 'DSI1', int32 count, then per picture int64 start, int32 width, int32 height and its
// height x width x 3 RGB bytes, in prompt order
bool read_pics(const std::string& path, std::vector<Pic>& v, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "cannot open the pictures' file " + path;
        return false;
    }
    char magic[4] = {};
    int32_t n = 0;
    bool ok = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "DSI1", 4) == 0 && std::fread(&n, 4, 1, f) == 1 &&
              n >= 0 && n <= 4096;
    for (int i = 0; ok && i < n; ++i) {
        Pic p;
        int32_t wh[2] = {};
        ok = std::fread(&p.start, 8, 1, f) == 1 && std::fread(wh, 4, 2, f) == 2 && wh[0] > 0 && wh[1] > 0 &&
             (int64_t) wh[0] * wh[1] <= (64 << 20);
        if (!ok) break;
        p.width = wh[0], p.height = wh[1];
        p.rgb.resize((size_t) p.width * p.height * 3);
        ok = std::fread(p.rgb.data(), 1, p.rgb.size(), f) == p.rgb.size();
        uint64_t h = 1469598103934665603ull;   // FNV-1a over the size and the pixels
        for (int32_t x : wh)
            for (int b = 0; b < 4; ++b) h = (h ^ (uint8_t) (x >> (8 * b))) * 1099511628211ull;
        for (uint8_t b : p.rgb) h = (h ^ b) * 1099511628211ull;
        p.hash = h;
        v.push_back(std::move(p));
    }
    std::fclose(f);
    if (!ok) err = path + ": not a pictures' file (DSI1)";
    return ok;
}

// the encoded spans, the latest few (a conversation sends its pictures with every turn)
struct SpanCache {
    std::deque<std::pair<uint64_t, std::shared_ptr<const std::vector<uint16_t>>>> q;
    std::shared_ptr<const std::vector<uint16_t>> get(maya::ds4::Model& m, const Pic& p, std::string& err) {
        for (size_t i = 0; i < q.size(); ++i)
            if (q[i].first == p.hash) {
                auto r = q[i].second;
                q.erase(q.begin() + (long) i);
                q.emplace_front(p.hash, r);
                return r;
            }
        auto rows = std::make_shared<std::vector<uint16_t>>();
        if (!m.encode_image(p.rgb.data(), p.width, p.height, *rows, err)) return nullptr;
        q.emplace_front(p.hash, rows);
        if (q.size() > 8) q.pop_back();
        return rows;
    }
};

bool parse_gen(const std::string& line, Req& r, bool geni) {
    const char* p = line.c_str() + (geni ? 5 : 4);
    char* e = nullptr;
    r.max_new = std::strtoll(p, &e, 10);
    if (e == p) return false;
    p = e;
    for (;;) {
        while (*p == ' ') ++p;
        const char* s = p;
        while (*p && *p != ' ') ++p;
        if (p == s) break;
        const std::string tok(s, (size_t) (p - s));
        const size_t eq = tok.find('=');
        if (eq == std::string::npos && geni && r.file.empty()) {
            r.file = tok;
            continue;
        }
        if (eq == std::string::npos) {
            r.ids = parse_ids(tok);
            break;
        }
        const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
        if (k == "temperature") r.temperature = std::strtof(v.c_str(), nullptr);
        else if (k == "top_p") r.top_p = std::strtof(v.c_str(), nullptr);
        else if (k == "top_k") r.top_k = std::atoi(v.c_str());
        else if (k == "min_p") r.min_p = std::strtof(v.c_str(), nullptr);
        else if (k == "seed") r.seed = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "spec") r.spec = std::atoi(v.c_str()) != 0;
        else if (k == "dspark_conf") r.conf = std::strtof(v.c_str(), nullptr);
        else if (k == "dspark_cum" || k == "spec_cum") r.cum = std::strtof(v.c_str(), nullptr);
        else if (k == "spec_min_p") r.conf = std::strtof(v.c_str(), nullptr);   // (the server's strata_tune names)
        else if (k == "suffix_draft") r.lookup = std::atoi(v.c_str()) != 0;
        else if (k == "penalty_last_n") r.pen_n = std::atoi(v.c_str());
        else if (k == "penalty_repeat") r.pen_repeat = std::strtof(v.c_str(), nullptr);
        else if (k == "penalty_freq") r.pen_freq = std::strtof(v.c_str(), nullptr);
        else if (k == "penalty_present") r.pen_present = std::strtof(v.c_str(), nullptr);
        else if (k == "think_budget") r.think_budget = std::atoll(v.c_str());
        else if (k == "think_end") r.think_end = std::atoi(v.c_str());
        else if (k == "think_soft") r.think_soft = std::atoll(v.c_str());
        else if (k == "think_stop") { for (int x : parse_ids(v)) r.soft_stop.insert(x); }
        else if (k == "think_weak") { for (int x : parse_ids(v)) r.soft_weak.insert(x); }
        else if (k == "think_dig") { for (int x : parse_ids(v)) r.soft_dig.insert(x); }
        else if (k == "rid") r.rid = std::atoll(v.c_str());
        else if (k == "turbo_drop") r.turbo_drop = std::atoi(v.c_str());   // PLAN-turbo-live (serve/turbo_live.py)
        else if (k == "turbo_skip") r.turbo_skip = v == "ram" ? 2 : v == "ssd" ? 1 : 0;
        else if (k == "marks") {
            for (int x : parse_ids(v))
                if (x > 0) r.marks.push_back(x);
        } else if (k == "shared") r.shared = std::atoll(v.c_str());
        else if (k == "tail") r.tail = std::atoll(v.c_str());
        else if (k == "logprobs") {
            const int n = std::atoi(v.c_str());
            r.logprobs = n < 0 ? -1 : std::min(n, maya::ds4::kTopLogprobs);
        } else if (k == "logit_bias") {   // <id>:<bias>,... (the server checked them: ids in the vocabulary, -100..100)
            size_t at = 0;
            while (at < v.size()) {
                const size_t end = std::min(v.find(',', at), v.size()), colon = v.find(':', at);
                if (colon != std::string::npos && colon < end)
                    r.bias.emplace_back(std::atoi(v.substr(at, colon - at).c_str()),
                                        std::strtof(v.substr(colon + 1, end - colon - 1).c_str(), nullptr));
                at = end + 1;
            }
        }
    }
    return !r.ids.empty() && (!geni || !r.file.empty());
}

// logprobs=<k>: a pick's rows for its n tokens, the last first (as the serve loop keeps a round's tokens); a row the
// pick did not leave is empty (id -1), and its token gets no LP line
std::vector<maya::ds4::LogprobRow> lp_take(const maya::ds4::Model& m, size_t n) {
    std::vector<maya::ds4::LogprobRow> v = m.logprobs();
    v.resize(n);
    std::reverse(v.begin(), v.end());
    return v;
}
// ... and a token's LP line after its T line (rid >= 0: --parallel's tag)
void lp_out(long long rid, int tok, const maya::ds4::LogprobRow& row) {
    if (row.id == tok) maya::platform::protocol_printf("%s\n", maya::ds4::lp_line(rid, row).c_str());
}

// the serve watchdog (#539, #494): a request whose heartbeat - its prompt's progress, its tokens, the steps between -
// stops for SAGUARO_DS4_WATCHDOG_S seconds (600; 0: off) ends the engine with a line saying where each device's thread
// was, and the server starts it again for the next request (a run that never ends otherwise holds every request behind
// it until someone restarts the engine by hand).  A healthy request beats every few seconds - a prompt every chunk, a
// slow PC's chunk of a long prompt a minute or two
std::atomic<uint64_t> g_beats{0};
std::atomic<bool> g_busy{false};
void beat() { g_beats.fetch_add(1, std::memory_order_relaxed); }
void start_watchdog(const maya::ds4::Model& m) {
    const char* v = std::getenv("SAGUARO_DS4_WATCHDOG_S");
    const int limit = v != nullptr ? std::atoi(v) : 600;
    if (limit <= 0) return;
    std::thread([&m, limit] {
        maya::ds4::StallRule rule;   // (ds4_watchdog.hpp: the time since the last beat, never the request's length)
        rule.limit_s = limit;
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            const double now = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (!rule.stalled(g_busy.load(), g_beats.load(), now)) continue;
            std::fprintf(stderr, "saguaro ds4 serve: where it stopped: %s\n", m.where().c_str());
            // (the server reads the line with "issue #29" as the engine's own watchdog, not a lack of RAM)
            std::fprintf(stderr, "saguaro ds4 serve: no progress for %d s during a request - stopping the engine so the "
                                 "server starts it again (issue #29, #539; SAGUARO_DS4_WATCHDOG_S)\n", limit);
            std::fflush(stderr);
            std::_Exit(3);   // (not abort(): a core dump of the pinned expert tiers takes minutes)
        }
    }).detach();
}

std::vector<int> g_vram_gpus;   // --gpus (empty: every visible GPU): the cards the prompt line's free VRAM is asked of

int serve(maya::ds4::Model& m, const std::string& eos_list, bool spec, float conf_min, const std::string& pack,
          Lookup* lk, DraftCost* dc) {
    // PLAN-p1-stdout-swap: serve's first act - the protocol fd is the real stdout's dup, and fd 1 goes to stderr,
    // so a stray printf from here on (or from linked code) cannot corrupt a line the server reads
    maya::platform::protocol_init();
    std::vector<int> eos = parse_ids(eos_list);
    for (const std::string& l : m.info_lines()) maya::platform::protocol_printf("%s\n", l.c_str());
    maya::platform::protocol_printf("INFO logprobs=%d\n", maya::ds4::kTopLogprobs);   // (GEN logprobs=<k>: LP lines, k at most this)
    maya::platform::protocol_printf("INFO logit_bias=1\n");   // (GEN logit_bias=<id>:<bias>,...: added to the logits of every pick)
    // (#1026: this start came out short of --reserve-mib - the server starts the engine once more, which keeps it)
    if (m.reserve_short_mib() > 0) maya::platform::protocol_printf("INFO reserve_short=%d\n", m.reserve_short_mib());
    // keepread (P124k; the audit's §8.4): a prompt read that a STOP ends keeps its conversation live at the deepest state the
    // read already stores - the end of its last whole piece, which its keep checkpoints as the read goes, or the last
    // restore point at or before the run that was stopped - and says it as the DONE's reused, so the next request of
    // the same prompt shares it and reads the rest, as it shares a finished turn's conversation.  READY says keepread
    // only where this keep is real; SAGUARO_DS4_KEEP_READ=0 drops both the behaviour and the word.  The step is how
    // many tokens the read advances before its end stands as the keep point (0: no points of its own - the read keeps
    // only what the request's marks and its base checkpoint hold).
    static const bool keep_read = [] {
        const char* v = std::getenv("SAGUARO_DS4_KEEP_READ");
        return v == nullptr || std::atoi(v) != 0;
    }();
    static const size_t keep_step = [] {
        const char* v = std::getenv("SAGUARO_DS4_KEEP_READ_STEP");
        const long long n = v != nullptr ? std::atoll(v) : 8192;
        return n > 0 ? (size_t) n : (size_t) 0;
    }();
    const char* const keep_word = keep_read ? " keepread" : "";
    // (the a2 parity audit's gap 1: `pause` too, as GLM's, hy4_main.cpp:996's and ling_main.cu:976's READY say it -
    //  the server's fair slices and priority preemptions then send PAUSE / PAUSE keep (PAUSE <rid> beside multi=)
    //  instead of a bare STOP, and the request ends at its next token boundary with the state kept (the STOP's keep
    //  above is the same keep: the read's stop path keeps its deepest point, the decode's cancel clears nothing).
    //  It rides the keep_read switch like `keepread`: SAGUARO_DS4_KEEP_READ=0 drops the whole keep machinery, and a
    //  `pause` without the read's keep would promise cuts that lose what they read - so with the switch off neither
    //  word is said and reads are not cut at all, exactly as before.  serve/server.py takes can_pause from the word
    //  (its `"pause" in f[2:]`), solo as multi - no name list.)
    const char* const pause_word = keep_read ? " pause" : "";
    // PLAN-nhs-other-engines: the batch stall detector (the no-hard-stalls rule - nothing in normal serving may
    // freeze every conversation for seconds - ported from QFN's stall_watch.hpp).  This engine has no
    // batch-window loop: the gap is measured from the last token emitted for a running request (window_done at
    // the two T emits), and `decoding` is the watchdog's own g_busy - a request being served - so a held loop
    // is said only while there is something to stall.  The phase markers wrap the operations the audit names
    // as able to hold this loop: a conversation's save capture, a slot taken back, a shared start kept, the
    // elastic backing's per-card gives, an idle conversation's give-back, a prompt read's piece.
    maya::program::BatchStallWatch stall_watch;
    stall_watch.decoding = [] { return g_busy.load(); };
    maya::program::stall_watch_startup(stall_watch);   // (PLAN-nhs-other-engines: the detector says it is on, once)
    if (m.seq_count() > 1)   // (--parallel: n conversations at once, GEN rid=<id>)
        maya::platform::protocol_printf("READY %lld stop%s multi=%d%s\n", (long long) m.max_context(), pause_word, m.seq_count(), keep_word);
    else
        maya::platform::protocol_printf("READY %lld stop%s%s\n", (long long) m.max_context(), pause_word, keep_word);
    start_watchdog(m);
    std::fprintf(stderr,
                 "saguaro ds4 serve: GEN <max_new> [keys] <ids>; GENI <max_new> [keys] <pictures> <ids>; STOP, PAUSE, QUIT\n");
    Lines in;
    in.start();
    std::string line;
    unsigned long long counter = 0;
    long long log_req = 0;   // (DS4_ROUND_LOG's tags)
    std::vector<Pic> held;   // the pictures the state holds (start, hash, span)
    // a request that leaves a GPU's state unknown - a layer GPU's context took a fault inside a kernel (an illegal
    // address, ...), or the prompt path's room was not handed back (Model::broken): its last lines say so, END ahead of
    // its DONE (the server then takes this engine as ended, and the next request, even one already waiting, starts a
    // fresh one), and once that DONE is out the engine ends (exit 3, as its watchdog does).  Staying up, it refused
    // every later request until a restart by hand
    bool ending = false;
    const auto end_note = [&m, &ending] {   // (before a request's DONE)
        if (ending || !m.broken()) return;
        ending = true;
        maya::platform::protocol_printf("END a GPU's state is unknown after this request - the engine ends (exit 3); the next request "
                    "starts a fresh one\n");
        std::fprintf(stderr, "saguaro ds4 serve: a GPU's state is unknown after this request - the engine ends (exit 3) "
                             "so the server starts it again for the next request\n");
    };
    const auto end_if_broken = [&ending] {   // (after it)
        if (!ending) return;
        std::fflush(stderr);
        std::_Exit(3);   // (not abort(): a core dump of the pinned expert tiers takes minutes)
    };
    // (DS4_SERVE_DUMP=<prefix>, tests: request i's logits - the prompt's last row, then every decode step's rows - into
    //  <prefix>.<i>.f32, to compare a request's logits byte for byte across processes and histories)
    const char* dump_prefix = std::getenv("SAGUARO_DS4_SERVE_DUMP");
    int n_req = 0;
    std::vector<float> dump_lg;
    std::FILE* dump_f = nullptr;
    auto dump_rows = [&]() {
        if (dump_f != nullptr && m.logits(dump_lg)) std::fwrite(dump_lg.data(), 4, dump_lg.size(), dump_f);
    };
    SpanCache spans;
    const int img_tok = m.image_token();
    // the vision tower's room taken for a request's pictures and given back: the VRAM lines again, so the server's
    // Monitor shows the tower only while it reads them
    const auto print_vram_lines = [&m] {
        for (const std::string& l : m.info_lines())
            if (l.rfind("VRAM ", 0) == 0) maya::platform::protocol_printf("%s\n", l.c_str());
    };
    m.set_vision_note(print_vram_lines);
    // PLAN-vram-live: DS4_ELASTIC_CONV: the conversations take the pool's backed room and the coldest expert slots as
    // they grow and give them back when they end - the Monitor's map follows: a card whose bookkeeping moved re-prints
    // its VRAM lines (dirty a card at most every SAGUARO_VRAM_REPORT_S s, every card every 60 s; the beat thread is
    // outside every request's path, like the watchdog above; saguaro/program/vram_live.hpp).
    if (maya::program::vram_report_s() > 0) {
        static maya::program::VramLive vram_live;   // (the beat thread below owns it for the process)
        maya::program::VramLive::beat([&m, print_vram_lines] {
            // (info_lines is the lines' only source: one print round re-prints every card's, the server's map
            //  replaces each entry - a line that did not move replaces itself with itself)
            vram_live.tick(m.vram_live_fp(), [&](size_t) { print_vram_lines(); });
        });
    }
    // CONVERSATION SLOTS: a request that does not continue the conversation in the model first sets that one aside
    // (Model::slot_save: its window rings, the compressors' partial groups and every source's compressed KV and index
    // keys), then takes back the kept conversation this prompt does continue (slot_load) - chats, and an agent's side
    // requests, that interleave no longer re-read each other's prompts (70k and 185k tokens alternating: 75-200 s a
    // switch at ~930 tok/s).  They are on by default; SAGUARO_DS4_SLOT_KEEP=0 turns them off - with it they stay
    // across runs too, in SAGUARO_DS4_SLOT_DIR
    // (default <pack>/slots): a slot is a .bin (the state) and a .meta (this model's identity, the conversation's
    // tokens and its size), both written under a temporary name first; a slot whose .meta is missing, foreign or does
    // not match its file, or unused for SAGUARO_DS4_SLOT_DAYS (7) days, is removed at start.  SAGUARO_DS4_SLOT_CAP (4) is
    // the conversations kept in RAM; past it the least recently used is written to the folder and read back from there
    // (RAM first, the folder past the cap), and the engine's end writes the ones in RAM to the folder, so the next run
    // reads on from them.  (bl11: the folder write goes to a background writer - include/saguaro/program/bg_writer.hpp,
    // one per engine - not the serve thread: the slot keeps its RAM copy, counted in RAM until the write's result is
    // drained at the top of each request and after each slot_put; a slot whose write is in flight is never
    // resubmitted, and a take or a drop claims its key first so a conversation taken back is never written.
    // SAGUARO_DS4_SLOT_BG (on) turns it; 0: the serve thread writes, as before bl11.  The state rules live in
    // src/ds4/ds4_slots.hpp, unit tested on a CPU by tests/ds4_slots_test.cpp.)
    // SAGUARO_DS4_SLOT_RAM_GB (0, off) additionally caps their bytes in RAM after each save: the
    // incoming state is serialized first (the peak can exceed the cap), then the least recently used spills to the
    // folder, with one RAM conversation kept even when it alone is over the cap.  SAGUARO_DS4_SLOT_GB
    // (auto by default: the disk decides - the folder's use plus the free space less the 16 GB floor; a number still
    // caps, 0 is off) caps the folder's real use (every file, session_cap.hpp), held under the disk's
    // 16 GB floor: at start, and before every write, the folder's least recently used conversations are removed to
    // make room; a write that does not fit even then is refused (the conversation is read again when it comes back).
    // SAGUARO_DS4_SLOT_MIN (1024) is the shortest conversation set aside (a
    // shorter one is read again in about the time its slot would take).  Pictures travel as their marks: where a span
    // starts, the fingerprint of its pixels, its length - not the pixels, not the rows (the KV of the span is what the
    // rows did).  A conversation is taken back for a prompt whose pictures are the same at the same places; another
    // picture, or the same one elsewhere, shares no state past that place.
    const auto env_num = [](const char* k, double d) { const char* v = std::getenv(k); return v ? std::atof(v) : d; };
    const char* slot_keep_env = std::getenv("SAGUARO_DS4_SLOT_KEEP");
    const bool slot_keep = slot_keep_env == nullptr || std::atoi(slot_keep_env) != 0;   // (on unless told 0)
    // (bl11: on unless told 0 - 0 is today's synchronous folder write on the serve thread, as before bl11)
    const char* slot_bg_env = std::getenv("SAGUARO_DS4_SLOT_BG");
    const bool slot_bg = slot_bg_env == nullptr || std::atoi(slot_bg_env) != 0;
    int slot_max = slot_keep ? std::max(0, (int) env_num("SAGUARO_DS4_SLOT_CAP", 4)) : 0;
    const size_t slot_min = (size_t) std::max(1.0, env_num("SAGUARO_DS4_SLOT_MIN", 1024));
    const double slot_days = env_num("SAGUARO_DS4_SLOT_DAYS", 7);
    const uint64_t slot_budget = maya::session_cap::cap_setting(std::getenv("SAGUARO_DS4_SLOT_GB"), 0);   // (auto: the disk decides)
    maya::session_cap::Folder slot_folder;   // (set with slot_dir below)
    const uint64_t slot_ram_budget = [] {
        const char* k = "SAGUARO_DS4_SLOT_RAM_GB", *v = std::getenv(k);
        if (v == nullptr) return (uint64_t) 0;
        char* end = nullptr;
        const double gb = std::strtod(v, &end);
        while (end != nullptr && (*end == ' ' || *end == '\t')) ++end;
        const double max_gb = (double) (~(uint64_t) 0) / 1073741824.0;
        if (end == nullptr || end == v || *end != '\0' || !std::isfinite(gb) || gb < 0 || gb >= max_gb) {
            std::fprintf(stderr, "saguaro ds4 slots: invalid %s=%s, using 0 (count-limited only)\n", k, v);
            return (uint64_t) 0;
        }
        return (uint64_t) (gb * 1073741824.0);
    }();
    namespace fs = std::filesystem;
    std::filesystem::path slot_dir;
    // (bl11: the slot table's state rules - ram / writing / disk, the writer key, the cap loop's pick - live in
    //  src/ds4/ds4_slots.hpp, unit tested on a CPU by tests/ds4_slots_test.cpp; the folder write goes to the
    //  BgWriter below - slot_bgw, made beside the folder's setup - instead of the serve thread)
    maya::ds4::SlotTable slot_table;
    uint64_t slot_clock = 0, slot_seq = 0, slot_wkey = 0;   // (slot_wkey: the BgWriter's key counter, bl11)
    const std::string slot_identity = m.slot_identity();
    constexpr uint64_t kMetaMagic = 0x334154454d345344ull;   // "DS4META3" (little endian)
    const auto note = [&](const std::string& msg) {
        std::fprintf(stderr, "saguaro ds4 slots: %s\n", msg.c_str());
        maya::platform::protocol_printf("NOTE sessions: %s\n", msg.c_str());
    };
    const auto gb = [](uint64_t b) {
        char s[32];
        std::snprintf(s, sizeof s, "%.2f GB", (double) b / 1e9);
        return std::string(s);
    };
    const auto meta_of = [](const std::string& bin) { return bin.substr(0, bin.size() - 4) + ".meta"; };
    // (bl11: the .meta's writer - safe on the BgWriter's thread: it reads only what it is given (the slot's meta
    //  fields copied by value into the job) and the slot folder's identity, which never changes after setup)
    const auto meta_write = [&](const std::string& path, const std::vector<int32_t>& toks, uint64_t bytes,
                                const std::vector<int64_t>& cks, const std::vector<maya::ds4::SlotPic>& pics) -> bool {
        const std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            const uint64_t il = slot_identity.size(), nt = toks.size();
            f.write((const char*) &kMetaMagic, 8);
            f.write((const char*) &il, 8);
            f.write(slot_identity.data(), (std::streamsize) il);
            f.write((const char*) &bytes, 8);
            f.write((const char*) &nt, 8);
            f.write((const char*) toks.data(), (std::streamsize) (nt * sizeof(int32_t)));
            const uint64_t nc = cks.size();
            f.write((const char*) &nc, 8);
            f.write((const char*) cks.data(), (std::streamsize) (nc * sizeof(int64_t)));
            const uint64_t np = pics.size();   // (the pictures: where they start and their pixels' hash - the match
            f.write((const char*) &np, 8);      //  is judged from here, before the .bin is read)
            for (const maya::ds4::SlotPic& q : pics) {
                f.write((const char*) &q.start, 8);
                f.write((const char*) &q.hash, 8);
            }
            f.write((const char*) &kMetaMagic, 8);
            f.flush();
            if (!f) return false;
        }
        std::error_code ec;
        fs::rename(tmp, path, ec);
        return !ec;
    };
    // (bl11: the background writer - one per engine, made beside the slot folder's setup below; declared after
    //  everything its write jobs capture (meta_write, meta_of, slot_dir, slot_identity) so its destructor - which
    //  writes every queued job and joins the writer - runs before any of them dies)
    std::unique_ptr<maya::program::BgWriter> slot_bgw;
    // a .meta of this model -> its tokens, the slot's size and its pictures (false: foreign, damaged or not this
    // model's)
    const auto meta_read = [&](const std::string& path, std::vector<int32_t>& toks, uint64_t& bytes,
                               std::vector<int64_t>& cks, std::vector<maya::ds4::SlotPic>& pics) -> bool {
        std::ifstream f(path, std::ios::binary);
        uint64_t m0 = 0, il = 0, nt = 0, nc = 0, np = 0, m1 = 0;
        if (!f.read((char*) &m0, 8) || m0 != kMetaMagic || !f.read((char*) &il, 8) || il != slot_identity.size())
            return false;
        std::string id(il, '\0');
        if (!f.read(id.data(), (std::streamsize) il) || id != slot_identity) return false;
        if (!f.read((char*) &bytes, 8) || !f.read((char*) &nt, 8) || nt == 0 || nt > (uint64_t) m.max_context())
            return false;
        toks.resize(nt);
        if (!f.read((char*) toks.data(), (std::streamsize) (nt * sizeof(int32_t))) || !f.read((char*) &nc, 8) ||
            nc > 3 + (uint64_t) maya::ds4::kMarksMax)   // (the three checkpoints and the marks)
            return false;
        cks.resize(nc);
        if (!f.read((char*) cks.data(), (std::streamsize) (nc * sizeof(int64_t))) || !f.read((char*) &np, 8)) return false;
        if (np > 4096) return false;
        pics.clear();
        for (uint64_t k = 0; k < np; ++k) {
            maya::ds4::SlotPic q;
            if (!f.read((char*) &q.start, 8) || !f.read((char*) &q.hash, 8)) return false;
            if (q.start < 0 || (uint64_t) q.start >= nt || (k > 0 && q.start <= pics.back().start)) return false;
            pics.push_back(q);
        }
        if (!f.read((char*) &m1, 8) || m1 != kMetaMagic) return false;
        for (int64_t c : cks)
            if (c <= 0 || (uint64_t) c > nt) return false;
        return true;
    };
    const auto slot_age_days = [](const std::string& p) {
        std::error_code ec;
        const auto t = fs::last_write_time(p, ec);
        if (ec) return 1e9;
        return std::chrono::duration<double>(fs::file_time_type::clock::now() - t).count() / 86400.0;
    };
    // (PLAN-context-panel, output only) hand the parked bytes to the engine: its re-printed VRAM lines carry them
    // (`parked=`), and the Monitor's Context panel counts what sits parked in RAM outside the slots apart from
    // what is in them.  Every change to the RAM slots publishes here, so the beat re-prints on a park or a drop.
    // (bl11: a writing slot's copy still counts - the writer holds it until its result is drained)
    const auto slot_publish = [&]() { m.set_parked_bytes(slot_table.ram_bytes()); };
    // saved conversations' disk reads off the serve thread (saguaro/program/restore.hpp, QFN's SessionDir read
    // ported): a request waits for its own read, the others go on; slot_load's copy into the model stays here
    maya::restore::Restores restores;
    const auto slot_drop = [&](size_t i) {
        // (bl11: a dropped conversation is never written - a writing slot's key is claimed first (a queued write
        //  is dropped, a running one stops at its next block and is waited for); a file its write had already
        //  finished ok is the folder's no longer: it goes with the slot)
        std::string gone;
        if (slot_table.slots()[i].state == maya::ds4::SlotState::writing && slot_bgw != nullptr &&
            slot_bgw->claim(slot_table.slots()[i].wkey))
            gone = slot_table.slots()[i].wpath;
        if (slot_table.slots()[i].data)   // a RAM slot: its buffer simply dies
            slot_table.slots()[i].data.reset();
        else {
            std::error_code ec;
            std::filesystem::remove(slot_table.slots()[i].path, ec);
            std::filesystem::remove(meta_of(slot_table.slots()[i].path), ec);
            restores.forget(slot_table.slots()[i].path);
        }
        if (!gone.empty()) {
            std::error_code ec;
            std::filesystem::remove(gone, ec);
            std::filesystem::remove(meta_of(gone), ec);
        }
        slot_table.drop(i);
        slot_publish();
    };
    // room for `need` bytes in the folder (session_cap.hpp: its real use under SAGUARO_DS4_SLOT_GB and the disk's
    // floor): its least recently used conversations go first, never `keep`; false (+ why): it does not fit and
    // nothing went
    const auto slot_room = [&](uint64_t need, const std::string& keep, std::string* why) -> bool {
        std::vector<size_t> at;
        std::vector<std::vector<std::string>> files;
        std::vector<uint64_t> rec;
        std::vector<bool> busy;
        for (size_t i = 0; i < slot_table.size(); ++i) {
            const maya::ds4::SlotRec& s = slot_table.slots()[i];
            if (s.data) continue;   // (a RAM or writing slot: no file yet - a write in flight is on disk as its .tmp,
                                    //  counted in the folder's use and never evicted)
            at.push_back(i);
            files.push_back({s.path, meta_of(s.path)});
            rec.push_back(s.used);
            // (a file whose read is in flight or landed is in use too: restore.hpp's reader holds it)
            busy.push_back(s.path == keep || restores.in_flight(s.path) || restores.landed(s.path));
        }
        const maya::session_cap::Plan plan = slot_folder.plan(need, files, rec, busy);
        if (!plan.fits) {
            if (why != nullptr) *why = plan.why;
            return false;
        }
        const size_t dropped = maya::session_cap::drop_all(plan, [&](size_t k) { slot_drop(at[k]); });
        if (dropped > 0)
            note(std::to_string(dropped) + " least recently used conversation(s) removed to stay under the folder's cap (" +
                 gb(plan.cap) + ")");
        return true;
    };
    // the folder over its cap: its least recently used conversations go, never `keep` (bl11: only disk slots are
    // ever candidates - a writing slot still holds its RAM copy)
    const auto slot_trim = [&](const std::string& keep) { (void) slot_room(0, keep, nullptr); };
    // the file a write produces: its own stamp and the serve thread's sequence number
    const auto slot_next_path = [&]() {
        const auto stamp = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::system_clock::now().time_since_epoch()).count();
        return (slot_dir / ("slot-" + std::to_string(stamp) + "-" + std::to_string(++slot_seq) + ".bin")).string();
    };
    // (bl11 step 1: slot_write_file split in two.  (a) The pure writer - everything it needs copied by value (the
    //  data shared_ptr, the meta fields: tokens, checkpoints, pictures) and the path named, so it is safe on the
    //  BgWriter's thread: it never reads the slot table (meta_write reads only its arguments and the folder's
    //  identity).  The free-space guard runs in it - a refusal is a false, as a failed write's is.  The bytes go
    //  in blocks, so a claimed write stops at its next block (bg_writer.hpp's claim).  (b) The commit, on the
    //  serve thread alone: the slot becomes a file slot, the folder's cap runs, the VRAM lines follow.
    //  false: not written (the guard, a failed write, or the cancel flag set - its .tmp is removed)
    const auto slot_write_job = [&](std::shared_ptr<std::vector<uint8_t>> data, std::vector<int32_t> toks,
                                    std::vector<int64_t> cks, std::vector<maya::ds4::SlotPic> pics,
                                    const std::string& path) -> std::function<bool(const std::atomic<bool>&)> {
        return [path, data, toks = std::move(toks), cks = std::move(cks), pics = std::move(pics), &meta_write,
                &meta_of, &slot_dir](const std::atomic<bool>& cancel) -> bool {
            std::error_code ec;
            const auto space = std::filesystem::space(slot_dir, ec);
            if (!ec && space.available < ((uint64_t) 8 << 30)) {   // (8 GB free, the GLM engine's guard)
                std::fprintf(stderr, "saguaro ds4 slots: under 8 GB free in %s - the conversation is not written\n",
                             slot_dir.string().c_str());
                return false;
            }
            {
                std::ofstream f(path + ".tmp", std::ios::binary | std::ios::trunc);
                size_t off = 0;
                const size_t n = data->size(), block = (size_t) 8 << 20;
                while (off < n) {
                    if (cancel.load(std::memory_order_relaxed)) {   // (taken back: it stops at its next block)
                        f.close();
                        std::filesystem::remove(path + ".tmp", ec);
                        return false;
                    }
                    const size_t k = std::min(block, n - off);
                    f.write((const char*) data->data() + off, (std::streamsize) k);
                    off += k;
                }
                f.flush();
                if (!f) {
                    std::filesystem::remove(path + ".tmp", ec);
                    std::fprintf(stderr, "saguaro ds4 slots: writing %s.tmp failed (disk full?)\n", path.c_str());
                    return false;
                }
            }
            fs::rename(path + ".tmp", path, ec);
            if (ec || !meta_write(meta_of(path), toks, data->size(), cks, pics)) {
                std::filesystem::remove(path + ".tmp", ec);
                std::filesystem::remove(path, ec);
                std::fprintf(stderr, "saguaro ds4 slots: writing %s failed\n", path.c_str());
                return false;
            }
            return true;
        };
    };
    // (bl11 step 1's commit, on the serve thread: the write's file is on disk - the slot becomes a file slot (its
    //  RAM copy goes), the folder's cap runs over it (never the one just written), the VRAM lines follow)
    const auto slot_commit = [&](size_t i, const std::string& path) {
        slot_table.to_disk(i, path);
        slot_trim(path);
        slot_publish();
    };
    // a RAM slot into the folder, on this thread (today's slot_write_file: SAGUARO_DS4_SLOT_BG=0's path, and the
    //  cap loop's until the BgWriter takes it); false: not written - the caller drops the slot, as today
    // room before the write (session_cap.hpp: the folder's real use under its cap and the disk's floor; the state's
    // bytes and its .meta), on the serve thread: false (+ a note) - it does not fit and is not written
    // room before the write (session_cap.hpp: the folder's real use under its cap and the disk's floor; the state's
    // bytes and its .meta, plus the writes still in flight - their files are not on disk yet), on the serve thread:
    // false (+ a note) - it does not fit and is not written.  The room plan may drop disk slots, rows below `i`
    // among them: `i` is re-found by the slot's stamp afterwards (int-134 review: a stale index named another slot)
    const auto slot_room_for = [&](size_t& i) -> bool {
        const maya::ds4::SlotRec& s = slot_table.slots()[i];
        const uint64_t stamp = s.used;
        const uint64_t need = s.data->size() + s.tokens.size() * 4 + 65536 + slot_table.writing_bytes();
        std::string why;
        const bool ok = slot_room(need, "", &why);
        i = slot_table.index_of(stamp);   // (a RAM slot is never a room candidate: it is still there)
        if (ok) return true;
        std::fprintf(stderr, "saguaro ds4 slots: the conversation is not written - %s\n", why.c_str());
        return false;
    };
    // a RAM slot into the folder on this thread; false: not written - `i` then still names the slot (the caller
    // drops it)
    const auto slot_write_sync = [&](size_t& i) -> bool {
        if (!slot_room_for(i)) return false;
        const maya::ds4::SlotRec& s = slot_table.slots()[i];
        const std::string path = slot_next_path();
        const auto job = slot_write_job(s.data, s.tokens, s.cks, s.pics, path);
        std::atomic<bool> no_cancel{false};
        if (!job(no_cancel)) return false;
        slot_commit(i, path);
        return true;
    };
    // (bl11 step 2: the slot's folder write goes to the BgWriter instead of this thread - the cap loop submits
    //  the LRU slot that leaves RAM.  The slot keeps its RAM copy (it still counts in RAM and in the budget) and
    //  is marked writing until slot_drain commits the write's result; the cap loop skips writing slots, so one
    //  is never resubmitted.  SAGUARO_DS4_SLOT_BG=0, a refusal (the held cap, the writer ending) or no writer:
    //  today's synchronous write on this thread, its false dropping the slot as today)
    const auto slot_submit = [&](size_t i) {
        if (!slot_room_for(i)) {   // (i re-found after the room plan)   // (no room even after the folder's LRU went: dropped, as a failed write is)
            slot_drop(i);
            return;
        }
        const maya::ds4::SlotRec& s = slot_table.slots()[i];
        const std::string path = slot_next_path();
        const auto job = slot_write_job(s.data, s.tokens, s.cks, s.pics, path);
        if (slot_bg && slot_bgw != nullptr) {
            const uint64_t key = ++slot_wkey;
            maya::program::BgWriter::Job j;
            j.key = key;
            j.bytes = s.data->size();
            j.write = job;
            if (slot_bgw->submit(std::move(j))) {
                slot_table.mark_writing(i, key, path);
                return;
            }
        }
        std::atomic<bool> no_cancel{false};
        if (job(no_cancel)) slot_commit(i, path);
        else slot_drop(i);
    };
    // (bl11: the background writes' results, drained on the serve thread - at the top of each request and after
    //  each slot_put: a finished write commits its slot (its RAM copy goes, the folder's cap runs, the VRAM lines
    //  follow); a failed one drops the slot, as the synchronous write's false did.  A slot taken back or dropped
    //  in between has no key to find - claim forgot it - and its Result is skipped.  Returns how many writes
    //  committed here - the engine's end counts them in its "wrote N conversation(s)" note)
    const auto slot_drain = [&]() -> size_t {
        if (slot_bgw == nullptr) return 0;
        std::vector<maya::program::BgWriter::Result> res;
        slot_bgw->drain_done(res);
        size_t written = 0;
        for (const auto& r : res) {
            slot_bgw->forget(r.key);   // (a key is one write's: nothing asks after it again)
            const size_t i = slot_table.find_writing(r.key);
            if (i == SIZE_MAX) continue;
            const std::string path = slot_table.slots()[i].wpath;
            if (r.ok) {
                std::fprintf(stderr, "saguaro ds4 slots: wrote a conversation to %s (%.1f s)\n", path.c_str(), r.s);
                slot_commit(i, path);
                ++written;
            } else
                slot_drop(i);
        }
        return written;
    };
    // the conversation in the model into a slot (the state is lost otherwise: another one takes the model)
    const auto slot_put = [&](const char* why) {
        if (slot_max <= 0) return;
        const std::vector<int32_t>& t = m.tokens();
        if (t.size() < slot_min) return;   // (a fresh engine's 0-token state is no conversation: nothing to set aside)
        // PLAN-nhs-other-engines: the capture is the part that can hold the loop (the folder write goes to the
        // BgWriter, SAGUARO_DS4_SLOT_BG; a refused submit's synchronous write rides inside this scope)
        maya::program::BatchStallPhase _stp(stall_watch, "a conversation set aside (the state copied out of the cards)");
        std::vector<maya::ds4::PicMark> marks;   // (the state's pictures: what the slot keeps of them - no pixels,
                                                   //  no rows)
        for (const Pic& x : held)
            if (x.len > 0 && x.start >= 0 && (size_t) x.start + x.len <= (size_t) m.pos())
                marks.push_back({x.start, x.hash, (uint64_t) x.len});
        const auto t0 = std::chrono::steady_clock::now();
        auto buf = std::make_shared<std::vector<uint8_t>>();
        std::string e;
        const uint64_t bytes = m.slot_save(*buf, e, marks);   // (a state unchanged since it was taken refuses here:
        if (bytes == 0) {                                     // nothing changes, its slot stays)
            if (e != "it is already set aside")
                std::fprintf(stderr, "saguaro ds4 slots: setting the conversation aside failed (%s) - it is read from token 0 "
                                     "when it comes back\n", e.c_str());
            return;
        }
        for (size_t i = slot_table.size(); i-- > 0;)   // an earlier state of this conversation is superseded
            if (slot_table.slots()[i].tokens.size() <= t.size() &&
                std::equal(slot_table.slots()[i].tokens.begin(), slot_table.slots()[i].tokens.end(), t.begin()))
                slot_drop(i);
        maya::ds4::SlotRec s;
        s.tokens = t;
        s.bytes = bytes;
        s.used = ++slot_clock;
        s.data = buf;
        s.cks = m.check_positions();
        for (const auto& k : marks)
            s.pics.push_back({k.start, k.hash});   // (the .meta keeps start and hash; the span's length went with
                                                   //  the marks it was judged from)
        slot_table.add(std::move(s));
        while (true) {   // past either cap: the least recently used conversation in RAM to the folder, or gone
            int ram = 0, disk = 0;
            slot_table.count(ram, disk);
            const bool over_bytes = slot_ram_budget > 0 && ram > 1 && slot_table.ram_bytes() > slot_ram_budget;
            if (ram <= slot_max && !over_bytes) break;
            const size_t lru = slot_table.lru_ram();   // (writing slots are skipped: their write is in flight)
            if (lru == SIZE_MAX) break;
            slot_submit(lru);
        }
        int ram = 0, disk = 0;
        slot_table.count(ram, disk);
        char msg[256];
        std::snprintf(msg, sizeof msg, "saved a %zu-token conversation%s (%s in RAM in %.1f s); %d in RAM, %d in %s",
                      t.size(), why, gb(bytes).c_str(),
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), ram, disk,
                      slot_dir.string().c_str());
        note(msg);
        if (slot_ram_budget > 0) {
            std::snprintf(msg, sizeof msg, "RAM conversations: %s / %s; %d in RAM, %d in the folder",
                          gb(slot_table.ram_bytes()).c_str(), gb(slot_ram_budget).c_str(), ram, disk);
            note(msg);
        }
        slot_publish();   // (PLAN-context-panel: the parked bytes moved - the VRAM lines follow)
        slot_drain();     // (bl11: the writes' results that already ended commit here, as the plan asks - after
                          //  each slot_put, and at the top of each request (prompt_begin))
    };
    // the kept conversation this prompt shares the most of - past `floor` tokens, what the model itself can go back
    // to - back in the model: the tokens it covers (0: none).  A conversation the prompt continues whole comes back
    // whole (`whole`); one it leaves part way - a retried prompt, a history the client renders again without the
    // earlier reasoning - comes back at its latest checkpoint the prompt still agrees with (the end of a prompt, the
    // position before it, the anchor where its run of continued prompts began).  A conversation whose pictures (their
    // places, their pixels) the prompt agrees with up to that point comes back too: the KV of a picture's span needs
    // the same picture (the tokens alone are all the image token, whatever the image).
    // slot_best: the one slot_take takes back - its index (SIZE_MAX: none) and the tokens it covers (len) - nothing
    // loaded (prompt_begin asks it first where the state itself continues: #1272)
    const auto slot_best = [&](const std::vector<int>& prompt, const std::vector<Pic>& want, size_t floor,
                               size_t& len) -> size_t {
        size_t best = SIZE_MAX;
        len = 0;
        if (slot_max <= 0 || prompt.size() < 2) return best;
        for (size_t i = 0; i < slot_table.size(); ++i) {
            const auto& t = slot_table.slots()[i].tokens;
            const size_t lim = std::min(t.size(), prompt.size() - 1);   // (a prompt always reads its last token)
            size_t c = 0;
            while (c < lim && t[c] == prompt[c]) ++c;
            size_t u = c == t.size() ? c : 0;
            if (u == 0)
                for (int64_t k : slot_table.slots()[i].cks)
                    if ((size_t) k <= c && (size_t) k > u) u = (size_t) k;
            if (u == 0 || u <= len || u <= floor) continue;
            if (!pics_match(slot_table.slots()[i].pics, want, u)) continue;   // (another picture, another place: not this state)
            best = i;
            len = u;
        }
        return best;
    };
    const auto slot_take = [&](const std::vector<int>& prompt, const std::vector<Pic>& want, size_t floor,
                               bool& whole) -> size_t {
        whole = false;
        size_t len = 0;
        const size_t best = slot_best(prompt, want, floor, len);
        if (best == SIZE_MAX) return 0;
        // PLAN-nhs-other-engines: the take-back's copy into the model (and a writing slot's claim, which waits
        // its running write out) is what can hold the loop here
        maya::program::BatchStallPhase _stp(stall_watch, "a conversation taken back from a slot");
        const size_t whole_len = slot_table.slots()[best].tokens.size();
        const auto t0 = std::chrono::steady_clock::now();
        // (bl11: a writing slot is taken back from its RAM copy.  Its key is claimed at the END of this take -
        //  past every use of `best`, because the commit's slot_trim can drop other slots and shift the indices:
        //  a queued write is dropped, a running one stops at its next block and is waited for; a file the write
        //  had already finished ok commits the slot, a stopped or failed one leaves the slot in RAM as it was,
        //  its copy still held)
        auto data = slot_table.slots()[best].data;
        const bool writing = slot_table.slots()[best].state == maya::ds4::SlotState::writing;
        const uint64_t wkey = slot_table.slots()[best].wkey;
        const std::string wpath = slot_table.slots()[best].wpath;
        const bool ram = data != nullptr;
        std::string e;
        bool back = false;
        std::vector<maya::ds4::PicMark> marks;
        if (ram) back = m.slot_load(data->data(), data->size(), (int64_t) whole_len, e, &marks);
        else {
            std::vector<uint8_t> file;
            if (restores.take(slot_table.slots()[best].path, file, e))
                back = m.slot_load(file.data(), file.size(), (int64_t) whole_len, e, &marks);
        }
        if (!back) {
            note("taking a conversation back failed (" + (e.empty() ? std::string("it did not load") : e) +
                 ") - reading its prompt again");
            slot_drop(best);   // (a writing slot's key is claimed there: the one that failed to come back is not written)
            return 0;
        }
        if (len < whole_len && !(m.restore((int64_t) len) && (size_t) m.pos() == len)) {
            note("going back to token " + std::to_string(len) + " of a kept conversation failed - reading its prompt again");
            m.reset();
            return 0;   // (the slot stays as it was - a writing one keeps its write in flight)
        }
        {   // the pictures the state holds now (the ones past `len` went with the tokens the restore dropped)
            std::vector<Pic> hp;
            for (const maya::ds4::PicMark& k : marks)
                if (k.start >= 0 && k.len > 0 && (size_t) k.start + (size_t) k.len <= len)
                    hp.push_back({k.start, 0, 0, k.hash, (size_t) k.len, {}});
            held = std::move(hp);   // (the prompt's pictures that `from` no longer covers are encoded again below)
        }
        whole = len == whole_len;
        slot_table.slots()[best].used = ++slot_clock;
        if (!ram) {   // its age counts from its last use (a file slot's only)
            std::error_code ec;
            fs::last_write_time(meta_of(slot_table.slots()[best].path), fs::file_time_type::clock::now(), ec);
        }
        if (writing && slot_bgw != nullptr) {   // (bl11: resolve the write in flight now, past every `best` use)
            if (slot_bgw->claim(wkey))
                slot_commit(best, wpath);
            else
                slot_table.to_ram(best);
        }
        char msg[256];
        std::string part;
        if (!whole) part = " at token " + std::to_string(len) + " of " + std::to_string(whole_len);
        std::snprintf(msg, sizeof msg, "took back a %zu-token conversation%s from %s (%.1f s); %zu new tokens to read",
                      len, part.c_str(), ram ? "RAM" : "the folder",
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                      prompt.size() - len);
        note(msg);
        return len;
    };
    // (--parallel: the file a GEN line's best kept conversation must be read from, its read posted; empty: none
    //  to wait for.  Speculative - slot_take's floor may pick another slot, whose bytes it then reads itself.  A
    //  picture's request is not deferred: slot_best checks pictures read in prompt_begin.)
    const auto restore_wait = [&](const std::string& ln) -> std::string {   // the file's path the request waits
        const bool geni = ln.rfind("GENI ", 0) == 0;                        // for; empty: no deferral
        if (geni || ln.rfind("GEN ", 0) != 0) return {};
        Req r;
        if (!parse_gen(ln, r, false)) return {};
        size_t len = 0;
        const size_t best = slot_best(r.ids, {}, 0, len);
        if (best == SIZE_MAX) return {};
        const std::string& path = slot_table.slots()[best].path;
        if (slot_table.slots()[best].data || path.empty()) return {};   // (a RAM slot: nothing to read)
        return restores.want(path) ? path : std::string();
    };
    // SHARED STARTS (#607): the state at the end of a system prompt and its tools (the shared= restore point of a
    // prompt read from token 0) is also kept apart from its conversation, in RAM, so a NEW conversation behind the same
    // start - after an unrelated one, in another --parallel conversation, with or without SAGUARO_DS4_SLOT_KEEP - takes it
    // back and reads only the rest.  It is the state the read itself keeps at that point (a whole read up to it), so
    // the rest is read as a cold read of the same prompt reads it: the same tokens.  SAGUARO_DS4_PREFIX_KEEP (2) starts at
    // most, the least recently used giving way, SAGUARO_DS4_PREFIX_GB (2) their bytes at most, SAGUARO_DS4_PREFIX_MIN (1024)
    // the shortest start kept; SAGUARO_DS4_PREFIX_KEEP=0: none.  Starts with pictures are not kept.
    struct Prefix {
        std::vector<int32_t> tokens;
        std::vector<uint8_t> data;
        uint64_t used = 0;
    };
    std::vector<Prefix> prefixes;
    uint64_t prefix_clock = 0;
    const int prefix_max = m.marks_cap() > 0 ? std::max(0, (int) env_num("SAGUARO_DS4_PREFIX_KEEP", 2)) : 0;
    const uint64_t prefix_budget = (uint64_t) (std::max(0.0, env_num("SAGUARO_DS4_PREFIX_GB", 2)) * 1073741824.0);
    const size_t prefix_min = (size_t) std::max(1.0, env_num("SAGUARO_DS4_PREFIX_MIN", 1024));
    // the longest kept start the prompt begins with, past `floor` tokens and short of its last token (none: -1)
    const auto prefix_find = [&](const std::vector<int>& prompt, const std::vector<Pic>& want, size_t floor) -> int {
        int best = -1;
        for (size_t i = 0; i < prefixes.size(); ++i) {
            const auto& t = prefixes[i].tokens;
            if (t.size() <= floor || t.size() + 1 > prompt.size() ||
                (best >= 0 && t.size() <= prefixes[(size_t) best].tokens.size()))
                continue;
            if (!std::equal(t.begin(), t.end(), prompt.begin())) continue;
            bool pic = false;   // (a picture inside the start: its KV needs that picture - none is kept)
            for (const Pic& q : want) pic = pic || (size_t) q.start < t.size();
            if (!pic) best = (int) i;
        }
        return best;
    };
    // the state as the read keeps it at a shared start: kept apart (a copy of it), unless it already is
    const auto prefix_keep = [&]() {
        const std::vector<int32_t>& t = m.tokens();
        if (prefix_max <= 0 || t.size() < prefix_min) return;
        for (Prefix& p : prefixes)
            if (p.tokens == t) {
                p.used = ++prefix_clock;
                return;
            }
        // PLAN-nhs-other-engines: the shared start's capture (a whole read's state copied out of the cards)
        maya::program::BatchStallPhase _stp(stall_watch, "a shared start kept (the state copied out of the cards)");
        const auto t0 = std::chrono::steady_clock::now();
        Prefix p;
        std::string e;
        const uint64_t bytes = m.slot_save(p.data, e);
        if (bytes == 0) {
            std::fprintf(stderr, "saguaro ds4: keeping the shared start failed (%s)\n", e.c_str());
            return;
        }
        if (bytes > prefix_budget) return;
        p.tokens = t;
        p.used = ++prefix_clock;
        prefixes.push_back(std::move(p));
        uint64_t total = 0;
        for (const Prefix& x : prefixes) total += x.data.size();
        while (prefixes.size() > 1 && ((int) prefixes.size() > prefix_max || total > prefix_budget)) {
            size_t lru = 0;
            for (size_t i = 1; i < prefixes.size(); ++i)
                if (prefixes[i].used < prefixes[lru].used) lru = i;
            total -= prefixes[lru].data.size();
            prefixes.erase(prefixes.begin() + (long) lru);
        }
        std::fprintf(stderr, "saguaro ds4: kept a %zu-token shared start (%s in RAM in %.2f s); %zu kept, %s\n", t.size(),
                     gb(bytes).c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                     prefixes.size(), gb(total).c_str());
    };
    // kept start i back in the model (false: it did not load - the state is reset, and the start is dropped)
    const auto prefix_take = [&](int i) -> bool {
        Prefix& p = prefixes[(size_t) i];
        const auto t0 = std::chrono::steady_clock::now();
        std::string e;
        std::vector<maya::ds4::PicMark> marks;
        if (!m.slot_load(p.data.data(), p.data.size(), (int64_t) p.tokens.size(), e, &marks) || !marks.empty() ||
            (size_t) m.pos() != p.tokens.size()) {
            std::fprintf(stderr, "saguaro ds4: taking a shared start back failed (%s) - reading it again\n", e.c_str());
            prefixes.erase(prefixes.begin() + i);
            m.reset();
            return false;
        }
        p.used = ++prefix_clock;
        std::fprintf(stderr, "saguaro ds4: took back a %zu-token shared start (%.2f s)\n", p.tokens.size(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        return true;
    };
    if (slot_max > 0) {
        slot_dir = std::getenv("SAGUARO_DS4_SLOT_DIR") ? std::filesystem::path(std::getenv("SAGUARO_DS4_SLOT_DIR"))
                                                      : std::filesystem::path(pack) / "slots";
        std::error_code ec;
        std::filesystem::create_directories(slot_dir, ec);
        {
            maya::session_cap::Folder::Options fo;
            fo.dir = slot_dir.string();
            fo.max_bytes = slot_budget;
            fo.keep_free = maya::session_cap::keep_free_setting();
            fo.setting = "SAGUARO_DS4_SLOT_GB";
            fo.log = [&](const std::string& m) { note(m); };
            slot_folder = maya::session_cap::Folder(fo);
        }
        if (!std::filesystem::is_directory(slot_dir, ec)) {
            std::fprintf(stderr, "saguaro ds4 slots: %s is not writable - conversations are not set aside\n",
                         slot_dir.string().c_str());
            slot_max = 0;
        } else {
            struct Found {
                std::string bin;
                std::vector<int32_t> toks;
                uint64_t bytes;
                std::vector<int64_t> cks;
                std::vector<maya::ds4::SlotPic> pics;
                fs::file_time_type t;
            };
            std::vector<Found> found;
            size_t refused = 0;
            for (const auto& de : std::filesystem::directory_iterator(slot_dir, ec)) {   // a previous run's slots
                const std::string fn = de.path().filename().string(), p = de.path().string();
                if (fn.rfind("slot-", 0) != 0) continue;
                const bool is_bin = fn.size() > 9 && fn.compare(fn.size() - 4, 4, ".bin") == 0;
                const bool is_meta = fn.size() > 10 && fn.compare(fn.size() - 5, 5, ".meta") == 0;
                if (!is_bin && !is_meta) {   // a .tmp an interrupted write left
                    std::filesystem::remove(de.path(), ec);
                    continue;
                }
                if (!is_meta) continue;      // a .bin is judged by its .meta
                const std::string bin = p.substr(0, p.size() - 5) + ".bin";
                Found fd{bin, {}, 0, {}, {}, fs::last_write_time(de.path(), ec)};
                const uint64_t have = fs::exists(bin, ec) ? (uint64_t) fs::file_size(bin, ec) : 0;
                if (meta_read(p, fd.toks, fd.bytes, fd.cks, fd.pics) && have == fd.bytes && fd.bytes > 0 &&
                    slot_age_days(p) <= slot_days)
                    found.push_back(std::move(fd));
                else {
                    ++refused;
                    std::filesystem::remove(p, ec);
                    std::filesystem::remove(bin, ec);
                }
            }
            for (const auto& de : std::filesystem::directory_iterator(slot_dir, ec)) {   // a .bin without its .meta
                const std::string p = de.path().string(), fn = de.path().filename().string();
                if (fn.rfind("slot-", 0) == 0 && fn.size() > 9 && fn.compare(fn.size() - 4, 4, ".bin") == 0 &&
                    !fs::exists(meta_of(p), ec))
                    std::filesystem::remove(de.path(), ec);
            }
            std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.t < b.t; });
            uint64_t total = 0;
            for (auto& fd : found) {
                total += fd.bytes;
                maya::ds4::SlotRec s;
                s.tokens = std::move(fd.toks);
                s.path = fd.bin;
                s.bytes = fd.bytes;
                s.used = ++slot_clock;
                s.cks = std::move(fd.cks);
                s.pics = std::move(fd.pics);
                s.state = maya::ds4::SlotState::disk;   // (read back from the folder: the file is the copy)
                slot_table.add(std::move(s));
            }
            std::string msg = "folder " + slot_dir.string() + ": " + std::to_string(slot_table.size()) +
                              " conversation(s) kept from earlier runs (" + gb(total) + ")";
            if (refused) msg += ", " + std::to_string(refused) + " not this model's or incomplete - removed";
            note(msg);
            slot_trim("");   // (the folder over its cap: the least recently used conversations go first)
        }
    }
    // (bl11: one background writer per engine - the folder writes of the slots that leave RAM go to it instead of
    //  the serve thread (slot_submit).  The delay (SAGUARO_TURN_SAVE_DELAY_S, maya::program::turn_save_delay_s(),
    //  120 s by default): a slot's write waits out the delay, so a conversation taken back inside it is claimed -
    //  the queued write is dropped and the RAM copy serves (slot_take) - and =0 writes every slot at once again.
    //  The RAM the queued writes hold lasts up to the delay longer (the budget counts them until drained, as
    //  always); no held cap: the engine's own RAM budget decides.  `say` may fire on the writer thread: it only
    //  prints, never calls back into the writer.  SAGUARO_DS4_SLOT_BG=0: no writer - the serve thread writes, as
    //  before bl11)
    if (slot_max > 0 && slot_bg) {
        maya::program::BgWriter::Options bo;
        bo.delay_s = maya::program::turn_save_delay_s();
        bo.say = [](const std::string& msg) { std::fprintf(stderr, "saguaro ds4 slots: %s\n", msg.c_str()); };
        slot_bgw = std::make_unique<maya::program::BgWriter>(std::move(bo));
    }
    if (slot_max > 0 && slot_ram_budget > 0) {
        char msg[256];
        std::snprintf(msg, sizeof msg, "RAM conversation budget: %s (LRU states spill to the folder; one RAM slot is always kept)",
                      gb(slot_ram_budget).c_str());
        note(msg);
    }
    if (slot_max > 0) {
#if !defined(_WIN32)
        // (the server ends the engine with QUIT and waits for it; a SIGTERM to the whole process group - systemd
        // stopping a service, a supervisor killing the server's group - must not end it mid-write, and a server that
        // is already gone must not end it with SIGPIPE when it writes its last lines)
        std::signal(SIGTERM, SIG_IGN);
        std::signal(SIGINT, SIG_IGN);
        std::signal(SIGPIPE, SIG_IGN);
#else
        // (Windows sends a console's Ctrl+C and Ctrl+Break to every process on it, the engine too; the server stops
        // on them and ends the engine with QUIT)
        std::signal(SIGINT, SIG_IGN);
        std::signal(SIGBREAK, SIG_IGN);
#endif
    }
    // STAT for the Monitor over a decode so far (from t1, the counters s_dec and the storage's io_dec then): the GLM
    // engine's keys (speed, the VRAM hit, promotions a token) and DeepSeek's own - experts a token on the CPU lane, MB
    // a token the storage read (Linux), the n-gram memory's (Engram) read time a token, the drafts' acceptance
    const auto stat_text = [&](double t1, const maya::ds4::Stats& s_dec, long long io_dec, long long produced,
                               long long d_off, long long d_acc) -> std::string {
        const maya::ds4::Stats& s = m.stats();
        const double ms = now_ms() - t1;
        const double fed = (double) std::max<int64_t>(1, s.tokens - s_dec.tokens);
        const double ex = (double) (s.experts - s_dec.experts), cx = (double) (s.cpu_experts - s_dec.cpu_experts),
                     sx = (double) (s.stream_experts - s_dec.stream_experts),
                     hx = (double) (s.helper_experts - s_dec.helper_experts);
        std::string out = "STAT";
        char b[160];
        std::snprintf(b, sizeof b, " tok_s=%.2f ms_tok=%.2f vram_hit=%.4f cpu=%.3f ram=%.3f promo=%.3f engram_ms=%.3f",
                      ms > 0 ? 1000.0 * (double) produced / ms : 0.0, produced > 0 ? ms / (double) produced : 0.0,
                      ex > 0 ? 1.0 - (cx + sx + hx) / ex : 1.0, cx / fed, (double) (s.ram_experts - s_dec.ram_experts) / fed,
                      (double) (s.swaps - s_dec.swaps) / fed, (s.engram_ms - s_dec.engram_ms) / fed);
        out += b;
        if (sx > 0) {   // (the PCIe lane: experts a token streamed to the GPU)
            std::snprintf(b, sizeof b, " pcie=%.3f", sx / fed);
            out += b;
        }
        if (s.store_slots > 0) {   // (--ssd-cache: a token's CPU-lane experts from the RAM store, read into it; the
                                   //  lane's wait for its reads, ms a token)
            std::snprintf(b, sizeof b, " store_hit=%.3f store_miss=%.3f store_wait_ms=%.3f",
                          (double) (s.store_hits - s_dec.store_hits) / fed, (double) (s.store_misses - s_dec.store_misses) / fed,
                          (s.store_wait_ms - s_dec.store_wait_ms) / fed);
            out += b;
        }
        if (s.helper_held > 0) {   // (DS4_HELPER: experts a token the helper GPU computed, the CPU lane for it after
                                   //  a failure; the service thread's wait for it, ms a token; its pool; failed)
            std::snprintf(b, sizeof b, " helper=%.3f helper_fb=%.3f helper_ms=%.3f helper_held=%d helper_dead=%d",
                          hx / fed, (double) (s.helper_fallback - s_dec.helper_fallback) / fed,
                          (s.helper_ms - s_dec.helper_ms) / fed, s.helper_held, s.helper_dead);
            out += b;
        }
        const long long io = io_read_bytes();
        // the GLM engine's tier keys too: where the experts live (VRAM, RAM - copies or the read-ahead -, the rest on
        // the SSD) and, a token, the CPU lane's experts from the SSD (the storage's reads over an expert's bytes, at
        // most the CPU lane's) and from RAM (the rest of them)
        const maya::ds4::Model::Tiers tr = m.tiers();
        std::snprintf(b, sizeof b, " vram_used=%d vram_slots=%d ram_used=%d ram_slots=%d cpu_n=%d vram_gb=%.2f ram_gb=%.2f disk_gb=%.2f",
                      tr.vram, tr.vram_slots, tr.ram, tr.ram_slots, tr.cpu, tr.vram_gb, tr.ram_gb, tr.disk_gb);
        out += b;
        std::snprintf(b, sizeof b, " eg_cache_rows=%lld eg_cache_cap=%lld eg_cache_row_bytes=%lld eg_lookup_rows=%lld",
                      (long long) s.eg_cached, (long long) s.eg_cache_cap, (long long) s.eg_cache_row_bytes,
                      (long long) s.eg_rows);
        out += b;
        std::snprintf(b, sizeof b, " eg_lookup_hits=%lld eg_lookup_reads=%lld", (long long) s.eg_hits,
                      (long long) s.eg_reads);
        out += b;
        if (slot_max > 0) {
            int slot_ram = 0, slot_disk = 0;
            slot_table.count(slot_ram, slot_disk);
            std::snprintf(b, sizeof b, " slot_ram=%d slot_disk=%d slot_ram_bytes=%llu slot_ram_cap=%llu", slot_ram,
                          slot_disk, (unsigned long long) slot_table.ram_bytes(), (unsigned long long) slot_ram_budget);
            out += b;
        }
        if (s.eg_pf_rows > 0) {
            std::snprintf(b, sizeof b,
                          " eg_prefetch_rows=%lld eg_prefetch_hits=%lld eg_prefetch_reads=%lld "
                          "eg_prefetch_io_ms=%.2f eg_prefetch_wait_ms=%.2f",
                          (long long) s.eg_pf_rows, (long long) s.eg_pf_hits, (long long) s.eg_pf_reads,
                          s.eg_pf_io_ms, s.eg_pf_wait_ms);
            out += b;
        }
        if (io >= 0 && io_dec >= 0) {
            const double disk = tr.cpu_blob > 0 ? std::min(cx / fed, (double) (io - io_dec) / tr.cpu_blob / fed) : 0.0;
            std::snprintf(b, sizeof b, " disk_mb=%.3f disk=%.3f ram_fetch=%.3f", (double) (io - io_dec) / 1e6 / fed,
                          disk, std::max(0.0, cx / fed - disk));
            out += b;
        } else if (cx == 0) {   // (the storage's reads not measured here - but no expert ran on the CPU lane)
            out += " disk=0 ram_fetch=0";
        }
        // Existing host timers, over the same interval as this STAT: one request in serial mode, the engine's
        // busy interval with --parallel. These are measured regions, not GPU-only times or a wall-time breakdown.
        std::snprintf(b, sizeof b, " draft_rounds=%lld draft_ms=%.3f verify_ms=%.3f",
                      (long long) (s.drafts_rounds - s_dec.drafts_rounds), s.draft_ms - s_dec.draft_ms,
                      s.verify_ms - s_dec.verify_ms);
        out += b;
        if (d_off > 0) {
            std::snprintf(b, sizeof b, " drafts=%.3f draft_acc=%lld draft_off=%lld", (double) d_acc / (double) d_off,
                          (long long) d_acc, (long long) d_off);
            out += b;
        }
        if (s.skipped > s_dec.skipped) {   // (SAGUARO_DS4_DISK_SKIP_W: experts left out a token)
            std::snprintf(b, sizeof b, " skipped=%.3f", (double) (s.skipped - s_dec.skipped) / fed);
            out += b;
        }
        if (s.skip_on >= 0) {   // (... _AUTO: skipping now)
            std::snprintf(b, sizeof b, " skip_on=%d", s.skip_on);
            out += b;
        }
        return out;
    };
    // a request's prompt into the bound conversation (one conversation's requests and --parallel's alike), in three
    // steps: prompt_begin (its pictures read, the state it continues reused - in place, a checkpoint, or a kept
    // conversation), prompt_piece (the next tokens of the rest read: one conversation reads it in one piece, --parallel
    // a piece at a time with the other conversations' tokens between) and prompt_end (the state's checkpoints).  Its
    // lines carry `tag` (" <rid>" with --parallel), stop_now() is its STOP; false: it ended there (its ERR or DONE
    // written)
    struct Prompt {
        double t0 = 0;
        double read_ms = 0;      // (the read's own running time: the prompt runs only - no restore, no picture encode,
                                 //  no --parallel waits: the ms of its PP / DONE lines, parity 2)
        double feed_t0 = 0;      // (the prompt run in flight: when it began)
        maya::core::VramMark v0;   // (the free VRAM when the read began: the prompt-read line at its end)
        maya::ds4::Stats s0;   // (the request's own CPU lane share)
        size_t from = 0;         // the tokens the state already held
        size_t done = 0;         // the prompt's tokens in the state so far
        size_t run_start = 0;    // (the run in flight: where it began - a run stopped inside leaves the state past it
                                 //  unusable, so the keep lands on the deepest point stored at or before here)
        size_t keep_at = 0;      // (keepread: the next position its keep point stands at: checkpoint 0 where a run
                                 //  first ends at or past here - taken by progress, so runs shorter than the step
                                 //  (windows of 16) do not pay a snapshot of their own)
        size_t next_pp = 0;      // (the next PP line's)
        bool continued = false;  // (the conversation goes on - its anchor stays)
        std::vector<Pic> pics;
        std::vector<maya::ds4::MarkAt> cuts;   // the restore points the read stops at (ds4_marks.hpp)
        size_t next_cut = 0;                     // (the next of them)
        // the tail point the read stops at (-1: none) and what the read spent before it and after it (TailCost)
        int64_t tail_at = -1;
        double ms_main = 0.0, ms_tail = 0.0;
    };
    // SAGUARO_DS4_RESTORE_TAIL_AUTO (1): the tail point is left out where its cost is measured higher than reading its
    // tokens again; 0: kept on every read that reaches it, as before
    static const bool tail_auto = [] {
        const char* v = std::getenv("SAGUARO_DS4_RESTORE_TAIL_AUTO");
        return v == nullptr || std::atoi(v) != 0;
    }();
    maya::ds4::TailCost tail_cost;
    // PLAN-pa10: the live read beat (the RHB line the server parses for QFN) from the chunk loop's progress
    // callback - prompt_piece below
    maya::program::ReadBeat read_beat;
    const auto prompt_begin = [&](Req& r, bool geni, const std::string& tag, Prompt& P) -> bool {
        slot_drain();   // (bl11: the background writes that ended commit before this request's state is touched)
        const double t0 = now_ms();
        P.t0 = t0;
        P.v0 = maya::core::vram_mark(g_vram_gpus);
        P.s0 = m.stats();
        std::vector<Pic>& pics = P.pics;
        {
            std::string e;
            if (geni && img_tok < 0) e = "this engine has no vision tower, so it cannot read pictures";
            else if (geni && read_pics(r.file, pics, e))
                for (const Pic& q : pics)
                    if (q.start < 0 || (size_t) q.start >= r.ids.size() || r.ids[(size_t) q.start] != img_tok)
                        e = "a picture's span does not start at an image token of the prompt";
            if (!e.empty()) {
                maya::platform::protocol_printf("ERR%s %s\n", tag.c_str(), e.c_str());
                end_note();
                maya::platform::protocol_printf("DONE%s 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", tag.c_str(), r.ids.size());
                return false;
            }
        }
        const auto& st = m.tokens();
        const size_t n_state = st.size();
        size_t c = 0;
        while (c < n_state && c < r.ids.size() && st[c] == r.ids[c]) ++c;
        // the same tokens with another picture (or none) do not share the state from that picture's span on
        for (const Pic& q : pics)
            if ((size_t) q.start < c && !pic_same(held, q)) c = (size_t) q.start;
        for (const Pic& q : held)
            if ((size_t) q.start < c && !pic_same(pics, q)) c = (size_t) q.start;
        size_t from = 0;
        bool continued = false;
        // a kept shared start is no conversation: prefix_take leaves it in the model when a prompt that begins with it
        // takes it back, and a read that a STOP ends before it wrote a token leaves it there whole.  A prompt that
        // begins with it would then "continue" the start, while the conversation it does continue sits in a slot (just
        // set aside, in RAM) and is never taken back: the whole prompt reads again (a 190K-token conversation: ~73 s)
        bool state_is_prefix = false;
        for (const Prefix& p : prefixes) {
            if (p.tokens.size() != n_state) continue;
            state_is_prefix = std::equal(p.tokens.begin(), p.tokens.end(), st.begin());
            if (state_is_prefix) break;
        }
        // the conversation continues, reused in place - a conversation has to be in the model first: a fresh engine
        // (the start of a run, so every restart) holds 0 tokens, and every prompt "continues" that to token 0; taken
        // as a continuation, the take below would never run for the folder's conversations, the case they are for.
        // Nor when a kept conversation covers clearly more of the prompt than the state (#1272): a STOP during a read
        // leaves the conversation at the state its read began from - e.g. a start all of a client's conversations
        // share, which is no kept shared start - and the prompt that continues that state may continue a conversation
        // set aside a moment ago (597,305 tokens kept, 590K read again from a 7,022-token state).  The take below
        // brings it back, as it does on a conversation that holds another one; a gain under a prompt chunk's worth
        // (2048 tokens: the one-GPU chunk) is read in place
        const bool in_place = !state_is_prefix && n_state > 0 && c == n_state && n_state < r.ids.size();
        size_t slot_len = 0;
        // (upstream's `!abl && !r.cold`: this serve has no per-request ablation or cold=1 - nothing here forces a
        // cold read, so the take-back asks on the kept conversation alone)
        const bool slot_covers_more = in_place &&
                                      slot_best(r.ids, pics, n_state + (size_t) 2048, slot_len) != SIZE_MAX;
        if (in_place && !slot_covers_more) {
            from = n_state;
            continued = true;
        }
        else {
            // CONVERSATION SLOTS: this prompt does not continue the conversation in the model - that one is set aside
            // first (another one takes the model, and its state is lost otherwise), then the kept conversation this
            // prompt does continue is taken back - if it goes further back than the checkpoints the state itself holds
            if (slot_max > 0 && !state_is_prefix) slot_put("");   // (a shared start is nobody's conversation)
            beat();
            const int64_t limit = (int64_t) std::min(c, r.ids.size() - 1);
            const int64_t rs = m.restorable(limit);
            bool whole = false;
            // REWIND (SAGUARO_DS4_REWIND=1): the conversation in the model goes back to `limit` itself (its compressed
            // KV kept, ~5.4K tokens read again for the rings) when that reads less than going back to a restore
            // point - an agent's compaction cut or an edit far past its last restore point.  Not across a picture.
            static const bool rw_on = [] { const char* v = saguaro_env("DS4_REWIND"); return v != nullptr && std::atoi(v) > 0; }();
            int64_t rw = -1, rw_q = -1;
            if (rw_on && !state_is_prefix && n_state > 0 && (size_t) limit <= n_state) {
                const int64_t q = m.rewind_from(limit);
                bool pic_in = false;
                for (const Pic& pq : pics)
                    if (q >= 0 && pq.start < limit && pq.start + (int64_t) pq.len > q) pic_in = true;
                if (q >= 0 && !pic_in && limit - q + 2048 < limit - std::max<int64_t>(rs, 0)) rw = limit, rw_q = q;
            }
            // (a kept shared start, when it covers more than the state itself can go back to; a kept conversation
            //  only when it covers more than either)
            const int pi = prefix_find(r.ids, pics, rs > 0 ? (size_t) rs : 0);
            const size_t plen = pi >= 0 ? prefixes[(size_t) pi].tokens.size() : 0;
            // (a kept conversation still wins when its point reads less than the rewind would: past the rewind's start)
            const size_t back = slot_take(r.ids, pics, std::max({rs > 0 ? (size_t) rs : 0, plen, rw_q > 0 ? (size_t) rw_q : 0}), whole);
            beat();
            if (back > 0) {
                from = back;
                continued = whole;
            } else if (rw > 0 && (int64_t) plen < rw && [&] {
                           const double t0 = now_ms();
                           const int64_t q = m.rewind_from(rw);
                           std::string e;
                           const bool ok = m.rewind(r.ids.data(), rw, (int) ((int64_t) r.ids.size() - rw), e);
                           std::fprintf(stderr, "saguaro ds4 serve: rewind to %lld (re-read %lld..%lld, %.0f ms; a restore point "
                                                "would read from %lld)%s%s%s\n", (long long) rw, (long long) q,
                                        (long long) rw, now_ms() - t0, (long long) rs, ok ? "" : " FAILED: ",
                                        ok ? "" : e.c_str(), m.seq_count() > 1 ? " [parallel]" : "");
                           return ok;
                       }()) {
                from = (size_t) rw;
            } else if (pi >= 0 && prefix_take(pi)) {
                from = plen;
                held.clear();
            } else if (rs >= 0 && m.restore(limit))
                from = (size_t) m.pos();
            else m.reset();
        }
        if (from == 0) held.clear();   // (a slot that came back set held itself: its pictures' marks, not only start
                                       //  and hash, so the spans already in the KV are not encoded again)
        if ((int64_t) r.ids.size() + std::max(0LL, r.max_new) > m.max_context()) {
            maya::platform::protocol_printf("ERR%s the prompt (%zu tokens) and max_new %lld are more than the context %lld\n", tag.c_str(),
                        r.ids.size(),
                        r.max_new, (long long) m.max_context());
            return false;
        }
        std::string err;
        bool ok = true;
        // the pictures whose spans the prompt reads (the rest the state holds): encoded (or the cache's), checked
        if (!pics.empty()) {
            std::vector<maya::ds4::Image> imgs;
            const double te = now_ms();
            int encoded = 0;
            m.vision_hold();   // (one borrowing of the tower's room for all of them, given back before the prompt)
            for (Pic& q : pics) {
                for (const Pic& x : held)
                    if (x.start == q.start && x.hash == q.hash) q.len = x.len;
                if (q.len > 0 && (size_t) q.start + q.len <= from) continue;
                std::shared_ptr<const std::vector<uint16_t>> rows = spans.get(m, q, err);
                if (!rows) {
                    ok = false;
                    break;
                }
                ++encoded;
                beat();
                q.len = rows->size() / (size_t) m.dim();
                bool fits = (size_t) q.start + q.len <= r.ids.size() - 1;
                for (size_t i = 0; fits && i < q.len; ++i) fits = r.ids[(size_t) q.start + i] == img_tok;
                if (!fits) {
                    err = "a picture's span (" + std::to_string(q.len) + " tokens at " + std::to_string(q.start) +
                          ") is not a run of image tokens in the prompt";
                    ok = false;
                    break;
                }
                imgs.push_back({q.start, rows});
            }
            if (!m.vision_release() && ok) {
                ok = false;
                err = "vision: the expert slots lent for the pictures were not read back as they were";
            }
            if (ok) {
                m.set_images(std::move(imgs));
                std::fprintf(stderr, "saguaro ds4 serve: %zu pictures, %d read (%.0f ms)\n", pics.size(), encoded,
                             now_ms() - te);
            }
            for (Pic& q : pics) q.rgb = {};   // (only the start, hash and span stay)
        }
        if (!ok) {
            std::fprintf(stderr, "saguaro ds4: %s\n", err.c_str());
            maya::platform::protocol_printf("ERR%s %s\n", tag.c_str(), err.c_str());
            end_note();
            maya::platform::protocol_printf("DONE%s 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", tag.c_str(), r.ids.size());
            m.set_images({});
            m.reset();
            held.clear();
            return false;
        }
        // a STOP while the prompt is read ends it there (the engine's run of chunks at a layer or chunk, windows between
        // feeds, --parallel's between pieces) and goes back to the state before this prompt - kept here first, in
        // checkpoint 1, which the prompt's own end overwrites as before - so the next request still shares the
        // conversation up to it
        if (from > 0 && from < r.ids.size()) m.checkpoint(1);
        // (the read's base over the pipe, as the GLM engine says it before every read (generate.cpp's prep_prompt):
        //  what the state already holds and this read goes on from.  The server's continue line after a priority cut
        //  carries the engine's own figure (P124b), and its driver reads THIS line for it - a stopped read's keep
        //  reaches the line as the next read's reused, never as a claim the server had to guess)
        maya::platform::protocol_printf("RESUME%s %zu\n", tag.c_str(), from);
        P.from = from;
        P.done = from;
        P.keep_at = from + keep_step;   // (keepread: the first of the read's keep points, `keep_step` tokens in)
        P.next_pp = from + 64;
        P.continued = continued;
        // the restore points the request asks for (marks= / shared=; ds4_marks.hpp picks the ones this read reaches):
        // the read stops at each and keeps the state there.  The stretch up to each is read as runs of its own (a
        // piece ends at a point, and tells the model only of the prompt up to the next one: Model::feed's `after`),
        // so a long stretch's skip (SAGUARO_DS4_PROMPT_SKIP) runs every layer on its own last ~2,700 rows - the state kept at the point is the
        // one a whole read leaves (the later layers' window rings included), at the cost of up to that many rows
        // through the layers the skip leaves out (V4.1: 20-39) that one run would have skipped - as many as lie
        // between the point and the prompt's end, when that is less
        std::vector<maya::ds4::MarkAt>& cuts = P.cuts;
        cuts.clear();
        P.tail_at = -1;
        P.ms_main = P.ms_tail = 0.0;
        // the tail point (tail=): only where the read reaches it, and - once two reads measured it - where its run
        // costs no more than reading its tokens again (TailCost: most experts outside VRAM make it a whole pass)
        std::vector<int64_t> asked = r.marks;
        if (r.tail > (long long) from && r.tail < (long long) r.ids.size() - 1 && m.marks_cap() > 0) {
            const bool was = tail_cost.costly();
            if (!tail_auto || tail_cost.keep()) asked.push_back(r.tail);
            static bool said_off = false;
            if (tail_auto && was && !said_off) {
                std::fprintf(stderr, "saguaro ds4 serve: the tail restore point is left out on this PC: its read stop cost "
                                     "%.1fx a long read's time a token (more than reading its tokens again: the last "
                                     "tail run %zu tokens in %.0f ms, the long read %.2f ms a token); one in 32 still "
                                     "keeps it, to measure again (SAGUARO_DS4_RESTORE_TAIL_AUTO=0 keeps it always)\n",
                             tail_cost.ratio, tail_cost.last_tail_tokens, tail_cost.last_tail_ms,
                             tail_cost.last_main_ms_token);
                said_off = true;
            }
        }
        if ((!asked.empty() || r.shared >= 0) && m.marks_cap() > 0) {
            std::vector<std::pair<int64_t, int64_t>> spans;
            for (const Pic& q : pics) spans.push_back({q.start, (int64_t) q.len});
            m.marks_touch(asked, r.shared, (int64_t) from);   // (asked again behind the read: kept, no stop)
            cuts = maya::ds4::mark_plan(asked, r.shared, (int64_t) from, (int64_t) r.ids.size(), m.marks_cap(), 16, spans);
            for (const maya::ds4::MarkAt& c : cuts)
                if (c.pos == (int64_t) r.tail && c.pos > (int64_t) from) P.tail_at = c.pos;   // (the plan kept it there)
            static bool said = false;
            if (!said)
                std::fprintf(stderr, "saguaro ds4 serve: restore points a request asks for: up to %d a conversation, "
                                     "%.1f MB of RAM each (SAGUARO_DS4_RESTORE_POINTS)\n",
                             m.marks_cap(), (double) m.check_bytes() / 1e6);
            said = true;
        }
        P.next_cut = 0;
        if (!cuts.empty() && cuts[0].pos == (int64_t) from) m.mark(cuts[P.next_cut++].shared);   // (the state as it is)
        return true;
    };
    // the prompt's next `piece` tokens (or the rest) in windows (PP <read> <total> <ms> <tok/s> <reuse> every 64
    // tokens), its last with a checkpoint before its last token and one after it: the next turn re-renders this one,
    // and shares its start up to one of them
    // paused_now: whether this request's cut was armed by a PAUSE (the server's fair slice) rather than a plain
    // STOP - the same cut and the same keep, said as a pause in the stderr note of where the conversation stands
    const auto prompt_piece = [&](Req& r, const std::string& tag, const std::function<bool()>& stop_now,
                                  const std::function<bool()>& paused_now, Prompt& P, size_t piece) -> bool {
        const size_t total = r.ids.size();
        const size_t from = P.from;
        const size_t start = P.done;
        int64_t beat_at = -1;   // (the run's progress at the last beat)
        // (int-134: the live beat within a chunk - the devices' layer passes tick, read_layers.hpp)
        maya::program::read_layers::Beats layer_beats(read_beat, r.rid >= 0 ? r.rid : 0, (int64_t) from, (int64_t) total,
                                                      (int64_t) m.n_layers(), [&] {
                                                          return P.read_ms + (P.feed_t0 > 0 ? now_ms() - P.feed_t0 : 0.0);
                                                      });
        layer_beats.chunk_end((int64_t) P.done);   // (this piece starts there: every device past it)
        // (a run of chunks: each one through every layer)
        const std::function<void(int64_t)> progress = [&](int64_t d) {
            layer_beats.chunk_end((int64_t) (P.done + (size_t) d));
            // (a beat only when it moved: the run calls this every 50 ms with what is done so far - a wedged chunk run
            //  repeats its last value for hours, #539, and must not look alive to the watchdog)
            if (d + (int64_t) P.done != beat_at) {
                beat_at = d + (int64_t) P.done;
                beat();
            }
            const double ms = P.read_ms + (P.feed_t0 > 0 ? now_ms() - P.feed_t0 : 0.0);   // (the read's own time:
            //  what its runs have spent, this one so far - the waits between pieces and before the read are out)
            // (parity 1, as QFN's PP lines: new_read= this read's tokens from where it started (its reused base
            //  never counts) and read_ms= the time it has actually run - appended key=value, an old server reads
            //  the positional fields exactly as before)
            const size_t reread = P.done + (size_t) d - from;
            maya::platform::protocol_printf("PP%s %zu %zu %.1f %.1f %zu new_read=%zu read_ms=%.1f\n", tag.c_str(),
                        P.done + (size_t) d, total, ms, ms > 0 ? 1000.0 * (double) reread / ms : 0.0, from,
                        reread, ms);
            // (PLAN-pa10: the live beat - this callback runs while a chunk runs (about every 50 ms): the
            //  helper's rate limit keeps it to ~four a second per rid, the belt keeps done= from walking back)
            read_beat.beat(r.rid >= 0 ? r.rid : 0, (long long) reread, (long long) (total - from),
                           (long long) from, ms);
        };
        m.set_progress(progress);
        // (DS4_LAST_WINDOW=1: the last token in a window of its own after the checkpoint, as before - for A/B runs)
        static const bool last_window = std::getenv("SAGUARO_DS4_LAST_WINDOW") != nullptr;
        m.set_cancel(stop_now);
        std::string err;
        bool ok = true, stopped = false;
        // (the pictures' spans the stopped read must not cut in the middle - its own and those the state holds: no
        //  keep point stands inside one either, as mark_plan keeps its cuts out of them)
        std::vector<std::pair<int64_t, int64_t>> spans;
        for (const Pic& q : P.pics) spans.push_back({q.start, (int64_t) q.len});
        for (const Pic& x : held) spans.push_back({(int64_t) x.start, (int64_t) x.len});
        while (ok && P.done < total) {
            if (stop_now()) {
                stopped = true;
                break;
            }
            if (P.done - start >= piece) break;
            // (a restore point: the read stops there, and a piece tells the model of the prompt only up to it - the
            //  state kept at the point is the one a whole read up to it leaves)
            const size_t upto = P.next_cut < P.cuts.size() ? (size_t) P.cuts[P.next_cut].pos : total;
            // (keepread: runs of at most `keep_step` tokens, so the keep point a Stop inside a run falls back to lies
            //  at most one step behind that run's start)
            size_t n = std::min<size_t>({(size_t) m.feed_unit(), upto - P.done, piece - (P.done - start),
                                         keep_read && keep_step > 0 ? keep_step : (size_t) -1});
            // (the rest of the prompt in one read that keeps the restore points left on the way, where that costs
            //  at most a chunk's rows more than stopping at each - a run of chunks has a fixed cost of its own, the
            //  CPU lane's experts streamed for it: a point near the prompt's tail read alone cost as much as the rest)
            std::vector<std::pair<int64_t, bool>> inner;
            const size_t rest = total - P.done;
            // (not past a shared start a read from token 0 reaches first: the read stops there, and its state is kept
            //  apart for new conversations - prefix_keep keeps the state the model holds then; not as one run at all
            //  where the keep splits the read - a run stopped inside keeps nothing of the points it was carrying)
            const bool start_kept = prefix_max > 0 && P.from == 0 && P.next_cut == 0 && P.next_cut < P.cuts.size() &&
                                    P.cuts[0].shared && (size_t) P.cuts[0].pos >= prefix_min;
            if (P.next_cut < P.cuts.size() && !last_window && !start_kept && !(keep_read && keep_step > 0) &&
                rest <= (size_t) m.feed_unit() && rest <= piece - (P.done - start)) {
                std::vector<int64_t> rel;
                for (size_t j = P.next_cut; j < P.cuts.size(); ++j) rel.push_back(P.cuts[j].pos - (int64_t) P.done);
                if (m.marks_inside((int) rest, rel))
                    for (size_t j = P.next_cut; j < P.cuts.size(); ++j) inner.push_back({P.cuts[j].pos, P.cuts[j].shared});
            }
            if (!inner.empty()) n = rest;
            // (the prompt's end: the last token in the same run, the checkpoint before it kept on the way)
            const bool fin = P.done + n == total;
            size_t took = n;   // (fewer: a yield - the model ended the run early, the rest a later piece's)
            P.run_start = P.done;                          // (where this run began: a Stop inside it lands at or here)
            P.feed_t0 = now_ms();                          // (the run begins: its time is the read's own)
            const double f0 = P.tail_at >= 0 ? P.feed_t0 : 0.0;   // (TailCost: the run's wall time)
            if (!inner.empty()) {
                ok = m.feed_marks(r.ids.data() + P.done, (int) n, 1, 1, inner, err);
                if (ok) took = (size_t) m.fed();
                // (the points the read went past: kept by it)
                while (ok && P.next_cut < P.cuts.size() && (size_t) P.cuts[P.next_cut].pos < P.done + took) ++P.next_cut;
            } else if (fin && last_window) {
                ok = (n < 2 || m.feed(r.ids.data() + P.done, (int) n - 1, 0, err));
                if (ok && n >= 2 && (size_t) m.fed() < n - 1) took = (size_t) m.fed();
                else {
                    if (ok) m.checkpoint(1);
                    ok = ok && m.feed(r.ids.data() + P.done + n - 1, 1, 1, err);
                }
            } else {
                ok = fin ? m.feed_mark(r.ids.data() + P.done, (int) n, 1, 1, err)
                         : m.feed(r.ids.data() + P.done, (int) n, 0, err, (int) (upto - P.done - n));
                if (ok) took = (size_t) m.fed();
            }
            P.read_ms += now_ms() - P.feed_t0;   // (parity 2: the read ran this long; its waits and the other
            P.feed_t0 = 0.0;                     //  conversations' pieces between do not count)
            if (ok && P.tail_at >= 0) {
                const bool after = P.done >= (size_t) P.tail_at;
                (after ? P.ms_tail : P.ms_main) += now_ms() - f0;
                if (after && P.done + took == total && tail_auto) {   // (the read's end: its cost measured)
                    const bool was = tail_cost.costly(), known = tail_cost.measured();
                    if (tail_cost.add(P.ms_main, (size_t) P.tail_at - from, P.ms_tail, total - (size_t) P.tail_at) &&
                        ((was && !tail_cost.costly()) || (!known && tail_cost.measured() && !tail_cost.costly())))
                        std::fprintf(stderr, "saguaro ds4 serve: the tail restore point is kept%s: its read stop costs %.1fx "
                                             "a long read's time a token (2x or less: no more than reading its tokens "
                                             "again; the last tail run %zu tokens in %.0f ms, the long read %.2f ms a "
                                             "token)\n", was ? " again" : "", tail_cost.ratio, tail_cost.last_tail_tokens,
                                     tail_cost.last_tail_ms, tail_cost.last_main_ms_token);
                }
            }
            P.done += took;
            beat();
            if (ok && P.next_cut < P.cuts.size() && P.done == (size_t) P.cuts[P.next_cut].pos) {
                const bool sh = P.cuts[P.next_cut].shared;
                m.mark(sh);
                // (a shared start read from token 0 with no stop before it: the state a cold read keeps there - kept
                //  apart for new conversations, #607)
                bool pic = false;
                for (const Pic& q : P.pics) pic = pic || (size_t) q.start < P.done;
                if (sh && P.from == 0 && P.next_cut == 0 && !pic) prefix_keep();
                ++P.next_cut;
            }
            // (keepread: the read's own keep point, taken by *progress* and not by run end: checkpoint 0 where the read
            //  first stands at or past `keep_at` - a run cut short by `feed_unit` (windows of 16, `--prefill-chunk 0`)
            //  is no keep point of its own, while the whole piece's end still stands behind the run that follows it.
            //  None inside a picture's span: as the latest stored point it would be rejected at the landing, hiding
            //  the deeper ones behind it - the next run end clear of the span takes the point in its place)
            if (ok && keep_read && keep_step > 0 && P.done < total && P.done >= P.keep_at &&
                !maya::ds4::splits_span((int64_t) P.done, spans)) {
                m.checkpoint(0);
                P.keep_at = P.done + keep_step;
            }
            if (ok && (P.done >= P.next_pp || P.done == total)) {
                const double ms = P.read_ms;   // (the read's own running time, parity 2)
                // (parity 1: new_read= / read_ms=, QFN's meaning - this read's own tokens and its own running time)
                const size_t reread = P.done - from;
                maya::platform::protocol_printf("PP%s %zu %zu %.1f %.1f %zu new_read=%zu read_ms=%.1f\n", tag.c_str(), P.done,
                            total, ms, ms > 0 ? 1000.0 * (double) reread / ms : 0.0, from, reread, ms);
                P.next_pp = P.done + 64;
            }
            if (took < n) break;
        }
        m.set_cancel(nullptr);
        m.set_progress(nullptr);
        if (stopped || (!ok && m.cancelled())) {
            const bool paused = paused_now();   // (a PAUSE ended it: same cut, same keep - the note says the word)
            m.set_images({});
            // (keepread: the stopped read keeps its conversation live at the deepest state it already stores - the end
            //  of its last whole piece where the run that was going finished whole, else the deepest restore point at
            //  or before the stopped run's own start (the read's last mark, or the checkpoint its keep left at a piece
            //  end) - and says it as the DONE's reused, so the next request of the same prompt shares it and reads the
            //  rest, exactly as it shares a finished turn's conversation)
            if (keep_read) {
                const bool mid = !ok;   // (stopped inside a run: past its start the state of a stopped run is not usable)
                const int64_t stored = m.restorable((int64_t) (mid ? P.run_start : P.done));
                const int64_t land = maya::ds4::read_stop_landing(mid, (int64_t) P.done, stored, (int64_t) from, spans);
                const bool live = !mid && land == (int64_t) P.done;   // (the state stands there: the last run left it)
                if (land > 0 && (live || m.restore(land)) && (size_t) m.pos() == (size_t) land) {
                    const size_t keep = (size_t) land;
                    {   // the pictures the kept state holds: the spans read whole short of it (prompt_end's, at `keep`)
                        std::vector<Pic> nh;
                        for (const Pic& x : held)
                            if (x.len > 0 && (size_t) x.start + x.len <= keep && !pic_same(P.pics, x)) nh.push_back(x);
                        for (const Pic& x : P.pics)
                            if (x.len > 0 && (size_t) x.start + x.len <= keep) nh.push_back(x);
                        held = std::move(nh);
                    }
                    m.checkpoint(0);   // (the kept position stands as the conversation's checkpoint, as a prompt's end does)
                    std::fprintf(stderr,
                                 "saguaro ds4 serve: stopped while reading the prompt of %zu tokens, after %.0f ms: the "
                                 "conversation is kept live at %zu tokens%s\n",
                                 total, now_ms() - P.t0, keep,
                                 keep > from ? " (its read of the prompt included)" : "; the conversation before it");
                    if (paused)
                        std::fprintf(stderr,
                                     "saguaro ds4 serve: paused at %zu of %zu prompt tokens: the conversation is kept there\n",
                                     keep, total);
                    end_note();
                    maya::platform::protocol_printf("DONE%s 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", tag.c_str(), total, P.read_ms, keep);
                    return false;
                }
            }
            const bool back = from > 0 && m.restore((int64_t) from) && (size_t) m.pos() == from;
            if (!back) {
                m.reset();
                held.clear();
            }
            std::fprintf(stderr, "saguaro ds4 serve: stopped while reading the prompt of %zu tokens, after %.0f ms%s\n",
                         total, now_ms() - P.t0, back ? "; the conversation before it is kept" : "");
            if (paused)
                std::fprintf(stderr, "saguaro ds4 serve: paused at %zu of %zu prompt tokens: %s\n",
                             back ? from : (size_t) 0, total,
                             back ? "the conversation before the read is kept there" : "the read goes back");
            end_note();
            // (the read that partly happened: its own read ms and the reused base it read from, not 0)
            maya::platform::protocol_printf("DONE%s 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", tag.c_str(), total, P.read_ms, back ? from : (size_t) 0);
            return false;
        }
        if (!ok) {
            m.set_images({});
            std::fprintf(stderr, "saguaro ds4: %s\n", err.c_str());
            maya::platform::protocol_printf("ERR%s %s\n", tag.c_str(), err.c_str());
            end_note();
            // (a read that failed part-way: the ms and base it really had, as the STOP's DONE)
            maya::platform::protocol_printf("DONE%s 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", tag.c_str(), total, P.read_ms, from);
            m.reset();
            held.clear();
            return false;
        }
        return true;
    };
    const auto prompt_end = [&](Prompt& P) {
        {   // one line a prompt: the tokens read, the time, and the free VRAM before and after (issues #648, #438)
            const std::string vt = maya::core::vram_mark_text(P.v0, maya::core::vram_mark(g_vram_gpus));
            if (!vt.empty())
                std::fprintf(stderr, "saguaro ds4 serve: prompt read: %zu tokens in %.1f s; %s\n",
                             P.done > P.from ? P.done - P.from : (size_t) 0, (now_ms() - P.t0) / 1000.0, vt.c_str());
        }
        m.set_images({});
        {   // the pictures the state holds: the prompt's, and those the state kept short of `from` (a turn that adds no
            // picture still holds the ones the history above it has)
            std::vector<Pic> nh;
            nh.reserve(held.size() + P.pics.size());
            for (const Pic& x : held)
                if (x.len > 0 && (size_t) x.start + x.len <= P.from && !pic_same(P.pics, x)) nh.push_back(x);
            for (const Pic& x : P.pics) nh.push_back(x);
            held = std::move(nh);
        }
        m.checkpoint(0);
        if (!P.continued) m.pin();   // (a new run of prompts: where it may be rendered again from)
    };
    const auto prompt_in = [&](Req& r, bool geni, const std::string& tag, const std::function<bool()>& stop_now,
                               const std::function<bool()>& paused_now, Prompt& P) -> bool {
        if (!prompt_begin(r, geni, tag, P) || !prompt_piece(r, tag, stop_now, paused_now, P, r.ids.size())) return false;
        prompt_end(P);
        return true;
    };
    const bool multi = m.seq_count() > 1;
    // elastic KV (PLAN-ds4-elastic): back conversation 0 to `tokens` before its prompt is read - the pool's free
    // granules first, then the cards give the pool expert slots (DS4_ELASTIC_TAKE; between requests, the cards quiet).
    // One conversation: nobody else's backing to give up, so a prompt neither can back is refused, as one too long
    // for the caches always was
    const auto el_room = [&](int64_t tokens) -> bool {
        if (!m.elastic() || m.seq_backed(0) >= tokens) return true;
        std::string e;
        bool took = false;
        for (;;) {
            if (m.seq_reserve(0, tokens + 8192, e) || m.seq_reserve(0, tokens, e)) return true;
            if (!took) {
                took = true;
                if (m.el_take_for(0, tokens + 8192) || m.seq_can_back(0, tokens)) continue;
            }
            std::fprintf(stderr, "saguaro ds4 serve: %s\n", e.c_str());
            return false;
        }
    };
    while (!multi) {   // one conversation: a request at a time
        end_if_broken();   // (the last request's DONE is out, on every path that ended it)
        g_busy.store(false);   // (waiting for a request: no watchdog)
        if (!in.next(line) || line == "QUIT") break;
        beat();
        g_busy.store(true);
        const bool geni = line.rfind("GENI ", 0) == 0;
        if (!geni && line.rfind("GEN ", 0) != 0) {
            maya::platform::protocol_printf("ERR unsupported command '%s' (GEN, GENI, STOP, PAUSE and QUIT)\n", line.substr(0, line.find(' ')).c_str());
            continue;
        }
        in.stop.store(false);
        in.pause_req.store(false);
        in.pause_keep.store(false);
        Req r;
        if (!parse_gen(line, r, geni)) {
            maya::platform::protocol_printf("ERR expected: GEN <max_new> [keys] <id,id,...> or GENI <max_new> [keys] <file> <id,id,...>\n");
            continue;
        }
        m.begin_request();   // (DISK_SKIP_AUTO: between requests only)
        m.set_turbo(0, r.turbo_drop, r.turbo_skip);   // (PLAN-turbo-live: this request's own; absent: off, exact)
        if (round_log().f != nullptr) round_log().tag = "r" + std::to_string(++log_req);   // (DS4_ROUND_LOG)
        // a request's own seed: its draws from the start of its stream, so the same seed gives the same answer (the
        // counter ran on across requests: a seed was not reproducible); without one the stream runs on as before
        if (r.seed != 0) counter = 0;
        if (!el_room((int64_t) r.ids.size() + 64)) {   // (elastic KV: its positions backed before the read)
            maya::platform::protocol_printf("ERR the elastic KV cannot back a prompt of %zu tokens\n", r.ids.size());
            end_note();
            maya::platform::protocol_printf("DONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", r.ids.size());
            continue;
        }
        Prompt P;
        if (!prompt_in(r, geni, "", [&in] { return in.stop.load(); }, [&in] { return in.pause_req.load(); }, P))
            continue;
        const double t0 = P.t0;
        const maya::ds4::Stats s0 = P.s0;
        const size_t from = P.from;
        std::string err;
        const double t1 = now_ms();
        const maya::ds4::Stats sd = m.stats();   // (the decode's own counters: STAT lines, DONE's hit fields)
        long long produced = 0;
        const char* finish = "length";
        const long long limit = r.max_new > 0 ? r.max_new : m.max_context() - (long long) r.ids.size();
        long long d_off = 0, d_acc = 0;
        bool cool = false, cut_by_pause = false;   // (a PAUSE, not a STOP, ended the answer: the note says which)
        if (dump_prefix != nullptr) {
            if (dump_f != nullptr) std::fclose(dump_f);
            dump_f = std::fopen((std::string(dump_prefix) + "." + std::to_string(++n_req) + ".f32").c_str(), "wb");
            dump_rows();
        }
        // this request's penalties (a repeat penalty of 0 or below, or a value that is not a number: neutral) for every
        // pick of its answer, the drafts' verify included
        m.set_penalties(r.pen_n < 0 ? INT_MAX : r.pen_n,
                        std::isfinite(r.pen_repeat) && r.pen_repeat > 0.0f ? r.pen_repeat : 1.0f,
                        std::isfinite(r.pen_freq) ? r.pen_freq : 0.0f, std::isfinite(r.pen_present) ? r.pen_present : 0.0f);
        m.set_logit_bias(r.bias);
        m.set_logprobs(r.logprobs);   // (logprobs=<k>: each token's row, kept as its token is: tok_lp, got_lp)
        int tok = m.sample(r.temperature, r.top_p, r.top_k, r.min_p, r.seed, counter++);
        std::vector<int> got;
        maya::ds4::LogprobRow tok_lp;
        std::vector<maya::ds4::LogprobRow> got_lp;
        if (r.logprobs >= 0) tok_lp = lp_take(m, 1).back();
        if (lk) lk->start(m.tokens());
        const long long lk_w0 = lk ? lk->windows : 0, lk_o0 = lk ? lk->offered : 0, lk_a0 = lk ? lk->accepted : 0;
        // STAT for the Monitor every 8 tokens and at the end, over this answer so far: the GLM engine's keys (speed, the
        // VRAM hit, promotions a token) and DeepSeek's own - experts a token on the CPU lane, MB a token the storage
        // read (Linux), the n-gram memory's (Engram) read time a token, the drafts' acceptance
        const maya::ds4::Stats s_dec = m.stats();
        const long long io_dec = io_read_bytes();
        auto stat_line = [&]() {
            maya::platform::protocol_printf("%s\n", stat_text(t1, s_dec, io_dec, produced, d_off, d_acc).c_str());
        };
        // (#363: the budget was the GLM engine's only - DeepSeek reasoned past it to max_tokens.  A round never runs
        //  past the budget, and the round at it is a plain step whose next token, not fed yet, becomes think_end)
        bool in_think = r.think_budget > 0 && r.think_end >= 0;
        for (;;) {
            if (in.stop.load()) {
                finish = "cancel";
                cut_by_pause = in.pause_req.load();
                break;
            }
            if (tok < 0) {   // (a sample's CUDA error, printed by the sampler: no T -1 to the client)
                std::fprintf(stderr, "saguaro ds4: the sample failed\n");
                finish = "cancel";
                break;
            }
            maya::platform::protocol_printf("T %d\n", tok);
            stall_watch.window_done(std::chrono::steady_clock::now());   // (PLAN-nhs-other-engines: a token went out - the gap resets)
            if (r.logprobs >= 0) lp_out(-1, tok, tok_lp);
            beat();
            ++produced;
            if (lk) lk->sfx.append(tok);
            if (in_think && tok == r.think_end) in_think = false;   // (closed: by the model, or by the budget)
            else if (in_think && r.soft_check(tok, produced)) r.soft_hit = true;   // (#746: closed like the budget)
            if (produced % 8 == 0) stat_line();
            bool end = false;
            for (int e : eos) end = end || tok == e;
            if (end) {
                finish = "stop";
                break;
            }
            if (produced >= limit || m.pos() >= m.max_context()) break;
            if (got.empty()) {   // the next round: the drafts (if any) and the token after them
                int room = (int) std::min<long long>(limit - produced, m.max_context() - m.pos());
                if (!el_room(m.pos() + room + 64)) {   // (elastic KV: the answer ends where the pool can no longer grow)
                    std::fprintf(stderr, "saguaro ds4 serve: the elastic pool can grow no further: the answer ends at %lld "
                                         "positions (its DONE says length, but not for max_new_tokens)\n",
                                 (long long) m.pos());
                    finish = "length";
                    break;
                }
                const bool close_think = in_think && (produced >= r.think_budget || r.soft_hit);
                if (close_think) room = 1;
                else if (in_think) room = (int) r.soft_room(std::min<long long>(room, r.think_budget - produced), produced);
                int off = 0, acc = 0;
                // a round whose drafts were all below the confidence floor: the next one does without the drafter
                // (a request's spec / dspark_conf keys over the engine's: the speed calibration measures both ways)
                const bool try_spec = (r.spec < 0 ? spec : r.spec != 0) && !cool;
                m.set_logprobs(r.logprobs, close_think ? r.think_end : -1);
                if (!round(m, tok, room, try_spec, r.conf >= 0 ? r.conf : conf_min, r.temperature, r.top_p, r.top_k,
                           r.min_p, r.seed, counter, got,
                           off, acc, err, r.cum, r.lookup == 0 ? nullptr : lk, dc)) {
                    std::fprintf(stderr, "saguaro ds4: %s\n", err.c_str());
                    finish = "cancel";
                    break;
                }
                d_off += off;
                d_acc += acc;
                cool = try_spec && off == 0;
                if (close_think && !got.empty()) got.back() = r.think_end;   // (room 1: one token, not fed yet)
                std::reverse(got.begin(), got.end());
                if (r.logprobs >= 0) got_lp = lp_take(m, got.size());
                dump_rows();
            }
            tok = got.back();
            got.pop_back();
            if (!got_lp.empty()) {
                tok_lp = got_lp.back();
                got_lp.pop_back();
            }
        }
        m.set_logprobs(-1);
        // PAUSE on the answer side: the request ended where the cut landed and the conversation stands with what it
        // wrote (the round that was fed leaves the state at its verified end - the next prompt shares up to there),
        // as hy4_main.cpp:1314 and ling_main.cu's cut note say it
        if (cut_by_pause)
            std::fprintf(stderr, "saguaro ds4 serve: paused at %lld answer tokens: the state is kept there\n", produced);
        if (dump_f != nullptr) std::fflush(dump_f);
        // (a stop within accepted drafts leaves the state past it: the next prompt shares less with it, and goes back to
        //  the checkpoint at this prompt's end)
        stat_line();
        const double t2 = now_ms();
        const maya::ds4::Stats& se = m.stats();   // (hits / lookups: the decode's routed experts in VRAM / all)
        end_note();
        // (#590: the drafts by source, for the server's /metrics - DONE keeps their sum, DP splits them.  DSpark's
        //  kept/offered are the sums less the prompt lookup's, whose verified drafts are part of the same rounds;
        //  pos= is per draft position, kept/reached, over this request's verify windows)
        const long long lk_w = lk ? lk->windows - lk_w0 : 0, lk_o = lk ? lk->offered - lk_o0 : 0,
                        lk_a = lk ? lk->accepted - lk_a0 : 0;
        maya::platform::protocol_printf("DP kept=%lld offered=%lld ds_kept=%lld ds_offered=%lld lk_kept=%lld lk_offered=%lld "
                    "rounds=%lld%s\n",
                    d_acc, d_off, d_acc - lk_a, d_off - lk_o, lk_a, lk_o, lk_w, positions_kv(s_dec, se).c_str());
        maya::platform::protocol_printf("DONE %lld %zu %.1f %.1f %s %lld %lld %zu %lld %lld\n", produced, r.ids.size(), P.read_ms, t2 - t1,
                    finish, d_acc, d_off, from, (long long) ((se.experts - sd.experts) - (se.cpu_experts - sd.cpu_experts)),
                    (long long) (se.experts - sd.experts));
        const auto& s = m.stats();
        std::fprintf(stderr,
                     "saguaro ds4 serve: prompt %zu tokens = %zu reused + %zu read in %.0f ms (%.1f tok/s), %lld generated "
                     "in %.0f ms (%.2f tok/s); CPU lane %.1f%% of the experts\n",
                     r.ids.size(), from, r.ids.size() - from, t1 - t0,
                     t1 > t0 ? 1000.0 * (double) (r.ids.size() - from) / (t1 - t0) : 0.0, produced, t2 - t1,
                     t2 > t1 ? 1000.0 * (double) produced / (t2 - t1) : 0.0,
                     s.experts > s0.experts ? 100.0 * (double) (s.cpu_experts - s0.cpu_experts) / (double) (s.experts - s0.experts)
                                            : 0.0);
        if (d_off > 0) std::fprintf(stderr, "saguaro ds4 serve: drafts %lld of %lld kept (DSpark %lld of %lld); %s\n",
                                    d_acc, d_off, d_acc - lk_a, d_off - lk_o, per_position(s_dec, s).c_str());
        // (DS4_DRAFT_VRAM, read as SAGUARO_DS4_DRAFT_VRAM or DS4_DRAFT_VRAM: the cap's misses - this request's decode,
        //  the drafter's picks)
        if (std::getenv("SAGUARO_DS4_DRAFT_VRAM") != nullptr || std::getenv("SAGUARO_DS4_DRAFT_VRAM") != nullptr)
            std::fprintf(stderr, "saguaro ds4 serve: drafter experts: %lld picks, %lld of them on the CPU lane (this "
                                 "request's decode; DS4_DRAFT_VRAM)\n",
                         (long long) (s.draft_experts - s_dec.draft_experts),
                         (long long) (s.draft_cpu - s_dec.draft_cpu));
        if (s.hr_maps + s.hr_fails + s.hr_abandoned + s.hr_hits > 0 ||
            std::getenv("SAGUARO_DS4_HELPER_RECENT") != nullptr || std::getenv("SAGUARO_DS4_HELPER_RECENT") != nullptr)
            std::fprintf(stderr, "saguaro ds4 serve: helper recent slots: %lld picks served, %lld mapped, %lld let go, "
                                 "%lld fills not done, %lld left unmapped (this request)\n",
                         (long long) (s.hr_hits - s_dec.hr_hits), (long long) (s.hr_maps - s_dec.hr_maps),
                         (long long) (s.hr_evicts - s_dec.hr_evicts), (long long) (s.hr_fails - s_dec.hr_fails),
                         (long long) (s.hr_abandoned - s_dec.hr_abandoned));
        if (lk && lk->windows > lk_w0)
            std::fprintf(stderr, "saguaro ds4 serve: prompt lookup: %lld rounds, %lld of its %lld drafts kept (in the above)\n",
                         lk->windows - lk_w0, lk->accepted - lk_a0, lk->offered - lk_o0);
        if (dc != nullptr && d_off > 0)
            std::fprintf(stderr, "saguaro ds4 serve: draft cost (DS4_DRAFT_COST), ms a round by its rows: %s\n", dc->text().c_str());
        prof_line(s_dec, s);   // DS4_PROF: this request's decode (the CLI's line, a request at a time)
        m.save_profile();
        m.el_give_back_surplus(false);   // (elastic KV: the free granules past the budget back to the experts, cards quiet)
    }
    // ---- SEVERAL CONVERSATIONS AT ONCE (--parallel <n>: READY ... multi=<n>).  GEN lines carry rid=<id>, and every
    // line a request causes carries it after its keyword (T <rid> <id>, PP <rid> ..., DONE <rid> ..., ERR <rid> ...);
    // STOP <rid> ends that request, a bare STOP every one.  Each request runs in one of the n conversations the model
    // holds (Model::seq_bind): the idle one whose state its prompt reuses the most, else an empty one, else the least
    // recently used (whose conversation is set aside first with SAGUARO_DS4_SLOT_KEEP, as one conversation's is).  The
    // prompts being read take turns, a piece each (a chunk per pipeline stage: the split's stages all busy), and every
    // running request writes a token between two pieces - so a long prompt no longer holds every answer, and a short
    // question no longer waits for a long prompt read before it: a prompt whole in one piece goes ahead of the longer
    // reads (SAGUARO_DS4_READ_ORDER=arrival: each prompt whole as it comes, the others waiting).  A prompt read alone goes
    // in one run until a line comes (Model::set_yield: the run ends at a chunk every stage reaches), and a piece tells
    // the model how much of its prompt follows (the long prompt's skip counts from the prompt's end).  A prompt with pictures is
    // read whole (the tower borrows its room and gives it back before the prompt, with every other request between
    // two of its tokens).  A request alone decodes in its rounds as with one conversation (DSpark's drafts, the prompt
    // lookup); two or more in rounds together - each one's DSpark drafts (its share of a window), every one's token
    // and drafts through the model at once (Model::step_multi_spec, verify_multi), or with no drafts a token of each
    // (Model::step_multi).  With several running, each writes all of its round's tokens at once, so every one needs
    // the model in the same step again.
    // The loop runs on events (ds4_evt.hpp, rig's evt): the reader's lines, and the turns - a round of tokens or a
    // prompt's piece - each queueing the next as it ends; a line outranks a turn, and with nothing running it waits.
    if (multi) {
        struct Act {
            Req r;
            Prompt P;
            int seq = 0;
            double t1 = 0;
            maya::ds4::Stats sd;
            long long produced = 0, limit = 0, d_off = 0, d_acc = 0;
            long long lk_off = 0, lk_acc = 0, lk_win = 0;   // (the prompt lookup's own rounds/drafts, #590's split)
            const char* finish = "length";
            bool cool = false, in_think = false, done = false;
            bool cut_paused = false;   // a PAUSE, not a STOP, ended its answer (finish_act's note says which)
            bool reading = false;   // its prompt is being read, a piece a turn
            bool ended = false;     // it ended while its prompt was read (its DONE written)
            bool inflight = false;  // its token is in a pipelined step in flight (SAGUARO_DS4_PIPE)
            bool held = false;      // its token written, its step taken at the next round (the two groups evened)
            unsigned long long counter = 0;   // (its own: its picks the same alone or beside others)
            int tok = -1;                     // written next, not fed yet
            std::vector<int> got;             // a round's tokens still to write, the last first
            maya::ds4::LogprobRow tok_lp;   // (logprobs=<k>: tok's row, and got's rows as got)
            std::vector<maya::ds4::LogprobRow> got_lp;
            // (DS4_READER) its prompt read on the reader thread; the pool short for its next round (it waits a round);
            // its last round's end and the reader's exclusive sections by then (the stall log); DS4_CHECK_READER: its
            // KV's hash after its last round, over positions [0, kvh_pos)
            bool bg = false, el_wait = false;
            int bg_rounds = 0;   // (DS4_DBG_READ_PAUSE: its rounds beside background reads)
            double last_round = 0, pause_t0 = 0;
            long long last_bnd = -1;
            uint64_t kvh = 0;
            int64_t kvh_pos = -1;
        };
        // DS4_READER: the gate the serve loop holds for each event it runs and the reader thread for everything of a
        // read but its runs' device part; a reader that wants it goes first
        // (read_enter after a hand-back - read_leave(true) - first lets an event that waits for the gate run, so a read
        //  in windows (decode-like, exclusive) gives the answers a round between two windows; the reader's longest
        //  exclusive stretch since reset, for the stall lines)
        struct Gate {
            std::mutex mu;
            std::condition_variable cv;
            bool held = false;
            int want = 0, serve_waiting = 0;
            long long serve_cycles = 0, cycles_at_leave = -1;
            double r_in = 0;
            std::atomic<long long> excl_max_us{0};
            void serve_enter() {
                std::unique_lock<std::mutex> lk(mu);
                ++serve_waiting;
                cv.wait(lk, [&] { return !held && want == 0; });
                --serve_waiting;
                held = true;
            }
            void serve_leave() {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    held = false;
                    ++serve_cycles;
                }
                cv.notify_all();
            }
            void read_enter() {
                std::unique_lock<std::mutex> lk(mu);
                if (cycles_at_leave >= 0 && serve_waiting > 0)   // (an event waits: it runs first)
                    cv.wait(lk, [&] { return serve_cycles > cycles_at_leave || serve_waiting == 0; });
                cycles_at_leave = -1;
                ++want;
                cv.wait(lk, [&] { return !held; });
                --want;
                held = true;
                r_in = now_ms();
            }
            void read_leave(bool yield = false) {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    held = false;
                    cycles_at_leave = yield ? serve_cycles : -1;
                    const long long us = (long long) ((now_ms() - r_in) * 1000.0);
                    if (us > excl_max_us.load()) excl_max_us.store(us);
                }
                cv.notify_all();
            }
        };
        struct InGate {   // (an event's body: the gate held throughout, when on)
            Gate* g;
            explicit InGate(Gate* x) : g(x) {
                if (g != nullptr) g->serve_enter();
            }
            ~InGate() {
                if (g != nullptr) g->serve_leave();
            }
        };
        const int nseq = m.seq_count();
        std::vector<long long> seq_rid((size_t) nseq, -1);   // the request in each conversation (-1: idle)
        std::vector<uint64_t> seq_used((size_t) nseq, 0);    // (the least recently used goes first)
        std::vector<std::vector<Pic>> held_of((size_t) nseq);   // the pictures each one holds (`held`: the bound one's)
        uint64_t use_clock = 0;
        std::vector<std::unique_ptr<Act>> acts;
        std::deque<std::string> waiting;   // GEN lines no conversation is free for yet
        maya::restore::Deferred<std::string> deferred;   // GEN lines waiting for their conversation's read
        std::deque<Act*> read_line;        // the prompts being read, in turn: a piece each, then to the back
        const bool read_pieces = [] {
            const char* v = std::getenv("SAGUARO_DS4_READ_ORDER");
            return v == nullptr || std::string(v) != "arrival";
        }();
        // SAGUARO_DS4_READ_PIECE=<chunks>: a piece is that many chunks a pipeline stage (1); SAGUARO_DS4_READ_ROUNDS=<n>: the
        // running answers write n tokens each (n rounds) between two pieces (1); SAGUARO_DS4_READ_SHARE=<percent>: instead,
        // they write for that share of the time, their rounds' against the last piece's (a round at least; 0: off)
        constexpr int kReadPieceChunks = 1, kReadRounds = 1, kReadShareMax = 90;
        const auto env_count = [](const char* name, int dflt) {
            const char* v = std::getenv(name);
            const int x = v != nullptr ? std::atoi(v) : 0;
            return x > 0 ? x : dflt;
        };
        // (SAGUARO_DS4_READ_PIECE_TOKENS=<n>: pieces of n tokens instead, below a chunk a stage too - the answers write
        //  between them that much more often, each piece its own run through the stages; opt-in, to measure)
        const size_t read_piece = env_count("SAGUARO_DS4_READ_PIECE_TOKENS", 0) > 0
                                      ? (size_t) env_count("SAGUARO_DS4_READ_PIECE_TOKENS", 0)
                                  : m.prompt_chunk() > 0 ? (size_t) m.prompt_chunk() * (size_t) m.pipeline_stages() *
                                                             (size_t) env_count("SAGUARO_DS4_READ_PIECE", kReadPieceChunks)
                                                       : (size_t) m.feed_unit();
        const int read_rounds = env_count("SAGUARO_DS4_READ_ROUNDS", kReadRounds);
        const double read_share = std::min(env_count("SAGUARO_DS4_READ_SHARE", 0), kReadShareMax) / 100.0;
        // the reader's lines posted and taken: one waiting, a prompt read alone yields to it
        std::atomic<long long> lines_posted{0};
        long long lines_taken = 0;
        long long lk_owner = -1;           // the request the prompt lookup's history follows (its rounds alone)
        // DS4_READER (on by default since 1.3.10; =0 off; logs/maya/PLAN-ds4-reader.md): a prompt of
        // DS4_READER_MIN (a chunk a stage) tokens or more, with an answer running, is read on a thread of its
        // own in pieces of DS4_READER_PIECE_TOKENS (a piece's tokens): each piece's run goes through the cards
        // while the answers keep decoding; between two pieces the loop admits the requests that came and reads
        // the prompts whole in one piece, as at a piece boundary
        const bool bg_reader = m.reader_on();
        const size_t bg_min = env_count("SAGUARO_DS4_READER_MIN", m.prompt_chunk() > 0 ? m.prompt_chunk() : 8192);
        const size_t bg_piece = env_count("SAGUARO_DS4_READER_PIECE_TOKENS", (int) read_piece);
        static const bool bg_check = [] {
            const char* v = std::getenv("SAGUARO_DS4_CHECK_READER");
            return v != nullptr && std::atoi(v) != 0;
        }();
        int64_t eg_last_end[6] = {-1, 0, 0, 0, 0, 0};   // (Engram counters at the last read's end)
        Gate gate;
        Gate* const gp = bg_reader ? &gate : nullptr;
        Act* bg = nullptr;                 // the act whose prompt the reader thread reads (one at a time)
        std::thread bg_th;
        std::atomic<long long> bnd_seq{0};   // (the reader's exclusive sections entered: a run's start and end)
        bool bg_point_on = false, bg_stalled = false;
        std::mutex pt_mu;
        std::condition_variable pt_cv;
        bool pt_done = false;
        struct BgStat {   // (one background read's stall log)
            double t0 = 0, mid_max = 0, mid_sum = 0, bnd_max = 0, bnd_sum = 0, pause_max = 0, pause_sum = 0;
            long long mid_n = 0, bnd_n = 0, over_1s = 0, rounds = 0, tokens0 = 0, pauses = 0, bad = 0;
            uint64_t read_h = 0;
            int64_t eg0[6] = {0, 0, 0, 0, 0, 0};   // (Engram lookups at its start: decode's, the reads')
            int64_t read_h_pos = -1;
            std::vector<std::pair<int, uint64_t>> idle_h;   // (DS4_CHECK_READER: the idle conversations' at its start)
        } bs;
        if (bg_reader)
            std::fprintf(stderr, "saguaro ds4 serve: DS4_READER: prompts of %zu tokens or more read beside the running "
                                 "answers, in pieces of %zu tokens%s\n", bg_min, bg_piece,
                         bg_check ? " (DS4_CHECK_READER: KV hashes around every round)" : "");
        // the Monitor's counters: over everything written since the engine was last idle
        double busy_t1 = 0;
        long long busy_n = 0, busy_io = -1;
        maya::ds4::Stats busy_s;
        std::string err;
        std::fprintf(stderr,
                     "saguaro ds4 serve: %d conversations at once (--parallel): GEN needs rid=<id>; STOP <rid>, PAUSE <rid>\n",
                     nseq);
        std::function<void()> pipe_drain_fn;   // (set below: the pipelined steps in flight, done before the model is used)
        const auto bind = [&](int s) {
            if (pipe_drain_fn) pipe_drain_fn();
            const int b = m.seq_bound();
            if (s == b) return;
            held_of[(size_t) b] = std::move(held);
            m.seq_bind(s);
            held = std::move(held_of[(size_t) s]);
            held_of[(size_t) s].clear();
        };
        // DS4_ELASTIC_CONV: conversation s backed to `tokens` positions (a step past them when the pool has it).  Where
        // the pool is short (GLM's order): conversations idle for DS4_ELASTIC_HOLD_S (120 s) give theirs back, then
        // the cards take expert slots (DS4_ELASTIC_TAKE, down to their floor), then any idle conversation gives its
        // back - the least recently used first, each set aside first.  Between turns only: every card is quiet here
        std::vector<double> seq_idle_t((size_t) nseq, 0.0);   // (when each went idle)
        const double el_hold_ms = [] {
            const char* v = std::getenv("SAGUARO_DS4_ELASTIC_HOLD_S");
            return (v != nullptr ? std::max(0.0, std::atof(v)) : 120.0) * 1000.0;
        }();
        const auto el_release = [&](int v) {
            const int b = m.seq_bound();
            bind(v);
            slot_put(" (its memory went back to the elastic pool)");
            held.clear();
            bind(b);
            m.seq_release(v);
        };
        const auto el_idle_victim = [&](int s, double older_than_ms) {   // (-1: none)
            int v = -1;
            const double now = now_ms();
            for (int k = 0; k < nseq; ++k)
                if (k != s && seq_rid[(size_t) k] < 0 && m.seq_backed(k) > 0 && now - seq_idle_t[(size_t) k] >= older_than_ms &&
                    (v < 0 || seq_used[(size_t) k] < seq_used[(size_t) v]))
                    v = k;
            return v;
        };
        const auto el_room = [&](int s, int64_t tokens) -> bool {
            if (!m.elastic() || m.seq_backed(s) >= tokens) return true;
            // PLAN-nhs-other-engines: the elastic backing's room - the cards' expert-cache gives, one card at a
            // time, and the idle victims' release - is the per-card serial step the audit names here
            maya::program::BatchStallPhase _stp(stall_watch, "elastic backing's room reserved (the cards' gives)");
            std::string e;
            bool took = false;
            for (;;) {
                if (m.seq_reserve(s, tokens + 8192, e) || m.seq_reserve(s, tokens, e)) return true;
                int v = el_idle_victim(s, el_hold_ms);
                if (v >= 0) {
                    el_release(v);
                    continue;
                }
                // (DS4_DBG_TAKE_NO_READ=1, debug: no take while a prompt is being read - a request waits for it instead)
                static const bool no_read = std::getenv("SAGUARO_DS4_DBG_TAKE_NO_READ") != nullptr &&
                                            std::atoi(std::getenv("SAGUARO_DS4_DBG_TAKE_NO_READ")) != 0;
                if (!took && no_read &&
                    std::any_of(acts.begin(), acts.end(), [](const std::unique_ptr<Act>& x) { return x->reading; })) {
                    took = true;
                    std::fprintf(stderr, "saguaro ds4: DEBUG: DS4_DBG_TAKE_NO_READ: no take while a prompt is read\n");
                }
                if (!took) {
                    took = true;
                    if (m.el_take_for(s, tokens + 8192) || m.seq_can_back(s, tokens)) continue;
                }
                v = el_idle_victim(s, 0.0);
                if (v < 0) {
                    std::fprintf(stderr, "saguaro ds4 serve: %s\n", e.c_str());
                    return false;
                }
                el_release(v);
            }
        };
        // the engine idle: idle conversations past the DS4_ELASTIC_KEEP (2) most recently used give theirs back (each
        // set aside first), and the cards take back all the pool holds past its budget (GLM's idle_trim)
        const auto el_idle_trim = [&] {
            if (!m.elastic()) return;
            // PLAN-nhs-other-engines: the idle give-back's set-asides (each el_release's slot_put) run here; the
            // detector names them when they hold the loop while requests decode
            maya::program::BatchStallPhase _stp(stall_watch, "an idle conversation's memory given back");
            static const int keep = [] {
                const char* v = std::getenv("SAGUARO_DS4_ELASTIC_KEEP");
                return v != nullptr ? std::max(0, std::atoi(v)) : 2;
            }();
            std::vector<int> order;
            for (int k = 0; k < nseq; ++k)
                if (seq_rid[(size_t) k] < 0 && m.seq_backed(k) > 0) order.push_back(k);
            std::sort(order.begin(), order.end(), [&](int a, int b) { return seq_used[(size_t) a] > seq_used[(size_t) b]; });
            for (size_t i = (size_t) keep; i < order.size(); ++i) el_release(order[i]);
            m.el_give_back_surplus(true);
        };
        // PLAN-p7-ds4-port-3 step 2: the Broker's driver on this scheduling thread, behind
        // SAGUARO_DS4_BROKER, OFF by default - today's ds4_elastic path (el_room / el_idle_victim /
        // el_release / el_give_back_surplus / el_idle_trim) stays the default; with the switch on the
        // governance path (claims + the Broker's table walk + the settle give-back) runs at the seats
        // below.  One thread calls the driver - this one (broker.hpp:13-14's contract); a reader's
        // growth asks ride the Broker's queue (post from any thread, answered here at the quiet
        // points).  The driver governs, the pool backs: every figure comes through the hooks below
        // from the pool's own books (Model::el_* - the pool's figures, read or wrapped, no new device
        // call) and the serve loop's state.
        const bool broker_on = [] {
            const char* v = std::getenv("SAGUARO_DS4_BROKER");
            return v != nullptr && std::atoi(v) != 0;
        }();
        std::unique_ptr<maya::ds4::BrokerDriver> drv;
        if (broker_on && m.elastic()) {
            maya::ds4::GovHooks h;
            h.pool_free = [&](int di) { return m.el_idle_bytes(di); };
            h.conv = [&](int conv) {
                maya::ds4::ConvView v;
                v.idle = seq_rid[(size_t) conv] < 0;
                v.idle_ms = seq_rid[(size_t) conv] < 0 ? now_ms() - seq_idle_t[(size_t) conv] : 0.0;
                v.used = seq_used[(size_t) conv];
                return v;
            };
            h.conv_held = [&](int conv, int di) { return m.el_conv_held(conv, di); };
            h.release_conv = [&](int conv) {
                // (the engine's el_release shape: set aside, the slot note, seq_release - the
                //  conversation's whole backing back to the pool; the bytes given are its held bytes)
                size_t got = 0;
                for (int di = 0; di < (int) m.el_n_devs(); ++di) got += m.el_conv_held(conv, di);
                el_release(conv);
                return got;
            };
            h.expert_releasable = [&](int di) { return m.el_take_releasable(di); };
            h.take_experts = [&](int di, size_t want) { return m.el_take_n(di, want, "the Broker's table walk"); };
            h.pool_surplus = [&](int di, size_t band) { return m.el_surplus(di, band); };
            h.give_back_tail = [&](int di, size_t bytes) {
                return m.el_give_back_n(di, bytes, "the settle's give-back");
            };
            int64_t pool_cells = 0, bytes_per_cell = 0;
            m.el_claim_geometry(pool_cells, bytes_per_cell);
            if (pool_cells <= 0 || bytes_per_cell <= 0) {
                std::fprintf(stderr, "saguaro ds4 serve: SAGUARO_DS4_BROKER: the pool's claim geometry is not set "
                                     "(%lld cells, %lld bytes a position) - the governance path stays off\n",
                             (long long) pool_cells, (long long) bytes_per_cell);
            } else {
                try {
                    drv = std::make_unique<maya::ds4::BrokerDriver>(std::move(h), (int) m.el_n_devs(), nseq,
                                                                    pool_cells, bytes_per_cell);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "saguaro ds4 serve: SAGUARO_DS4_BROKER: the driver refused to seat (%s) - "
                                         "the governance path stays off\n", e.what());
                }
            }
            if (drv != nullptr) {
                const int keep_drv = [] {
                    const char* v = std::getenv("SAGUARO_DS4_ELASTIC_KEEP");
                    return v != nullptr ? std::max(0, std::atoi(v)) : 2;
                }();
                drv->set_keep_recent(keep_drv);   // (the engine's own ELASTIC_KEEP figure: the settle's keep set)
                std::fprintf(stderr, "saguaro ds4 serve: SAGUARO_DS4_BROKER: the governance path is on - claims at "
                                     "admission, the Broker's table walk (MEM-7) for growth, the settle give-back at "
                                     "quiet points (%d conversations, %zu cards, the pool's %lld cells)\n",
                             nseq, m.el_n_devs(), (long long) pool_cells);
            }
        }
        const auto penalties = [&](const Req& r) {   // (and its logit_bias: the request's picks, set before each)
            m.set_penalties(r.pen_n < 0 ? INT_MAX : r.pen_n,
                            std::isfinite(r.pen_repeat) && r.pen_repeat > 0.0f ? r.pen_repeat : 1.0f,
                            std::isfinite(r.pen_freq) ? r.pen_freq : 0.0f,
                            std::isfinite(r.pen_present) ? r.pen_present : 0.0f);
            m.set_logit_bias(r.bias);
        };
        // a request's next token: the thinking budget closes its reasoning (as one conversation's round at the budget)
        const auto close_think = [](const Act& a) {
            return a.in_think && (a.produced >= a.r.think_budget || a.r.soft_hit);
        };
        // the next of a round's tokens to write (and its row: logprobs=<k>)
        const auto next_tok = [](Act& a) {
            a.tok = a.got.back();
            a.got.pop_back();
            if (!a.got_lp.empty()) {
                a.tok_lp = a.got_lp.back();
                a.got_lp.pop_back();
            }
        };
        const auto release = [&](const Act& a) {   // (its conversation free for the next request)
            seq_rid[(size_t) a.seq] = -1;
            seq_used[(size_t) a.seq] = ++use_clock;
            seq_idle_t[(size_t) a.seq] = now_ms();
            m.set_turbo(a.seq, 0, 0);   // (PLAN-turbo-live: its request's bars end with it - the next one sets its own)
            in.forget(a.r.rid);
            if (lk_owner == a.r.rid) lk_owner = -1;
        };
        const auto finish_act = [&](Act& a) {
            const double t2 = now_ms();
            const maya::ds4::Stats& se = m.stats();   // (the engine's over the request's decode, the others' too)
            end_note();
            // (#590: as the single path's DP, without pos= - with several decoding, the per-position counters are the
            //  engine's over every conversation, so only this request's own splits are exact and printed)
            maya::platform::protocol_printf("DP %lld kept=%lld offered=%lld ds_kept=%lld ds_offered=%lld lk_kept=%lld lk_offered=%lld "
                        "rounds=%lld\n",
                        a.r.rid, a.d_acc, a.d_off, a.d_acc - a.lk_acc, a.d_off - a.lk_off, a.lk_acc, a.lk_off,
                        a.lk_win);
            maya::platform::protocol_printf("DONE %lld %lld %zu %.1f %.1f %s %lld %lld %zu %lld %lld\n", a.r.rid, a.produced, a.r.ids.size(),
                        a.P.read_ms, t2 - a.t1, a.finish, a.d_acc, a.d_off, a.P.from,
                        (long long) ((se.experts - a.sd.experts) - (se.cpu_experts - a.sd.cpu_experts)),
                        (long long) (se.experts - a.sd.experts));
            // PAUSE on the answer side: its conversation keeps the written tokens in its slot - the next prompt that
            // continues them reuses them as a finished turn's are (a STOP's cancel clears nothing either)
            if (a.cut_paused)
                std::fprintf(stderr, "saguaro ds4 serve: request %lld paused at %lld answer tokens: the state is kept there\n",
                             a.r.rid, a.produced);
            std::fprintf(stderr,
                         "saguaro ds4 serve: request %lld: prompt %zu tokens = %zu reused + %zu read in %.0f ms (%.1f tok/s), "
                         "%lld generated in %.0f ms (%.2f tok/s, %zu conversations running; drafts %lld of %lld kept, "
                         "DSpark %lld of %lld)\n",
                         a.r.rid, a.r.ids.size(), a.P.from, a.r.ids.size() - a.P.from, a.t1 - a.P.t0,
                         a.t1 > a.P.t0 ? 1000.0 * (double) (a.r.ids.size() - a.P.from) / (a.t1 - a.P.t0) : 0.0,
                         a.produced, t2 - a.t1, t2 > a.t1 ? 1000.0 * (double) a.produced / (t2 - a.t1) : 0.0, acts.size(),
                         a.d_acc, a.d_off, a.d_acc - a.lk_acc, a.d_off - a.lk_off);
            if (dc != nullptr && a.d_off > 0)
                std::fprintf(stderr, "saguaro ds4 serve: draft cost (DS4_DRAFT_COST), ms a round by its rows: %s\n",
                             dc->text().c_str());
            release(a);
        };
        // its prompt read: its first token picked, and it writes from the next turn on
        const auto start_answer = [&](Act& a) {
            if (bg_check)   // (every read's rows, alone or beside: two reads of one prompt compared bit for bit)
                std::fprintf(stderr, "saguaro ds4: DS4_CHECK_READER: request %lld's read ended: KV hash %016llx over %zu "
                                     "positions%s\n", a.r.rid,
                             (unsigned long long) m.kv_hash(a.seq, (int64_t) a.P.done), a.P.done,
                             a.bg ? " (read beside the answers)" : "");
            prompt_end(a.P);
            a.reading = false;
            a.t1 = now_ms();
            a.sd = m.stats();
            a.limit = a.r.max_new > 0 ? a.r.max_new : m.max_context() - (long long) a.r.ids.size();
            a.in_think = a.r.think_budget > 0 && a.r.think_end >= 0;
            penalties(a.r);
            m.set_logprobs(a.r.logprobs);
            a.tok = m.sample(a.r.temperature, a.r.top_p, a.r.top_k, a.r.min_p, a.r.seed, a.counter++);
            if (a.r.logprobs >= 0) a.tok_lp = lp_take(m, 1).back();
        };
        // the next `piece` tokens of its prompt into its conversation (a STOP ends it here, its DONE written); `yield`:
        // the piece ends early at a chunk the model reaches once a line is waiting
        // (DS4_LAYER_YIELD: the running answers' round between a chunk's layers - round_turn, set below it; the model
        //  calls it only with the setting on)
        std::function<void()> between_round;
        const auto read_turn = [&](Act& a, size_t piece, bool yield) {
            // PLAN-nhs-other-engines: the read's piece runs here, between the yields to the answers (the reader
            // gate); a piece that holds the loop past the bar while others decode is named
            maya::program::BatchStallPhase _stp(stall_watch, "a prompt read's piece (the chunks between the yields)");
            bind(a.seq);
            const long long rid = a.r.rid;
            if (yield) m.set_yield([&] { return lines_posted.load(std::memory_order_acquire) != lines_taken; });
            // (the round binds the answers' conversations: this one bound again before the chunk goes on)
            m.set_between([&] { return std::any_of(acts.begin(), acts.end(), [](const std::unique_ptr<Act>& p) {
                                  return !p->reading && !p->done;
                              }); },
                          [&, s = a.seq] {
                              between_round();
                              bind(s);
                          });
            const bool read =
                prompt_piece(a.r, " " + std::to_string(rid), [&in, rid] { return in.stopped(rid); },
                             [&in, rid] { return in.paused(rid); }, a.P, piece);
            m.set_yield(nullptr);
            m.set_between(nullptr, nullptr);
            if (!read) {
                a.ended = a.done = true;
                return;
            }
            if (a.P.done == a.r.ids.size()) start_answer(a);
        };
        // a prompt whole in one piece joins the line ahead of the longer reads, behind the other one-piece prompts: it
        // is through in its turn, so a short question does not wait a round of long reads' pieces
        const auto one_piece = [&](const Act* a) { return a->r.ids.size() - a->P.done <= read_piece; };
        const auto join_read = [&](Act* a) {
            if (!read_pieces || !one_piece(a)) {   // (arrival: in the order they came)
                read_line.push_back(a);
                return;
            }
            auto at = read_line.begin();
            while (at != read_line.end() && one_piece(*at)) ++at;
            read_line.insert(at, a);
        };
        bool admit_deferred = false;   // (admit set the line aside for its read: the ones behind go on)
        // a GEN line into a free conversation: its prompt begun, and read in turn (arrival, or with pictures: whole now)
        const auto admit = [&](const std::string& ln) -> bool {   // (false: it waits - deferred for its read,
            //  out of `waiting`, or put back first in line for room)
            const std::string rbin = restore_wait(ln);
            if (!rbin.empty()) {
                deferred.add(rbin, ln);
                admit_deferred = true;
                return false;
            }
            const bool geni = ln.rfind("GENI ", 0) == 0;
            auto a = std::make_unique<Act>();
            Req& r = a->r;
            if (!parse_gen(ln, r, geni)) {
                maya::platform::protocol_printf("ERR expected: GEN <max_new> [keys] <id,id,...> or GENI <max_new> [keys] <file> <id,id,...>\n");
                return true;
            }
            if (r.rid < 0) {
                maya::platform::protocol_printf("ERR this engine runs several conversations: GEN needs rid=<id>\n");
                return true;
            }
            // the conversation: the idle one the prompt reuses the most of (its whole state continued, else a
            // checkpoint it can go back to), else an empty one, else the least recently used
            int best = -1;
            int64_t best_u = -1;
            for (int s = 0; s < nseq; ++s) {
                if (seq_rid[(size_t) s] >= 0) continue;
                bind(s);
                const auto& st = m.tokens();
                size_t c = 0;
                while (c < st.size() && c < r.ids.size() && st[c] == r.ids[c]) ++c;
                int64_t u = 0;
                if (!st.empty() && c == st.size() && st.size() < r.ids.size()) u = (int64_t) st.size();
                else if (c > 0) u = std::max<int64_t>(0, m.restorable((int64_t) std::min(c, r.ids.size() - 1)));
                const bool better = best < 0 || u > best_u ||
                                    (u == best_u && (st.empty() != m.seq_tokens(best).empty()
                                                         ? st.empty()
                                                         : seq_used[(size_t) s] < seq_used[(size_t) best]));
                if (better) best = s, best_u = u;
            }
            if (best < 0) {   // (the server gives each conversation one request: a request over that waits)
                waiting.push_front(ln);
                return false;
            }
            // DS4_DBG_BIND_FILE=<path> (debug, an identity test at a fixed placement): a file there holds the
            // conversation this request goes to - read and deleted, that conversation's state cleared first
            static const char* dbg_bind = std::getenv("SAGUARO_DS4_DBG_BIND_FILE");
            if (dbg_bind != nullptr && *dbg_bind != '\0') {
                if (std::FILE* f = std::fopen(dbg_bind, "r")) {
                    int n = -1;
                    const bool got = std::fscanf(f, "%d", &n) == 1;
                    std::fclose(f);
                    std::remove(dbg_bind);
                    if (!got || n < 0 || n >= nseq)
                        std::fprintf(stderr, "saguaro ds4: DEBUG: DS4_DBG_BIND_FILE: no conversation 0..%d in %s - request %lld "
                                             "binds as usual\n", nseq - 1, dbg_bind, r.rid);
                    else if (seq_rid[(size_t) n] >= 0)
                        std::fprintf(stderr, "saguaro ds4: DEBUG: DS4_DBG_BIND_FILE: conversation %d is busy (request %lld) - "
                                             "request %lld binds as usual\n", n, seq_rid[(size_t) n], r.rid);
                    else {
                        bind(n);
                        m.reset();
                        held.clear();
                        best = n;
                        std::fprintf(stderr, "saguaro ds4: DEBUG: request %lld forced onto conversation %d (DS4_DBG_BIND_FILE)\n",
                                     r.rid, n);
                    }
                }
            }
            // DS4_ELASTIC_CONV: its prompt backed before it is read; one the pool cannot hold (idle conversations
            // given back first) waits for a running request to end.  With none running the read goes ahead: every
            // other conversation gave its memory back, and a prompt the whole pool cannot hold fails in its read
            // PLAN-p7-ds4-port-3 step 3 (SAGUARO_DS4_BROKER): the claim is booked at admission (MEM-6:
            // min(max_context, prompt + min(max_new, answer_reserve), the compiled ds4 reserve) and the Broker
            // grows the prompt's immediate backing through the table (MEM-7's victim order).  The claim never
            // refuses (D-001/CTX-1) - a wait is a wait, today's wait shape stands.  (The engine's
            // context_too_long check - CTX-2's only refusal - runs before admission, so kAtMaxContext cannot
            // arise here; a kAtMaxContext answer would be the defensive kWait below.)
            if (m.elastic()) {
                bool room;
                std::string e;
                if (drv != nullptr) {
                    const int64_t need = (int64_t) r.ids.size() + 64;
                    std::vector<maya::ds4::GovTarget> targets;
                    for (int di = 0; di < (int) m.el_n_devs(); ++di) {
                        const size_t lack = m.el_grow_lack(best, di, need);
                        if (lack > 0) targets.push_back({di, lack});
                    }
                    const int64_t max_new = r.max_new > 0 ? r.max_new : m.max_context() - (int64_t) r.ids.size();
                    const maya::ds4::GovDecision d =
                        drv->admit(best, (int64_t) r.ids.size(), max_new, m.max_context(), targets);
                    room = d == maya::ds4::GovDecision::kBacked &&
                           (m.seq_reserve(best, need + 8192, e) || m.seq_reserve(best, need, e));
                } else {
                    room = el_room(best, (int64_t) r.ids.size() + 64);
                }
                if (!room && !acts.empty()) {
                    std::fprintf(stderr, "saguaro ds4 serve: request %lld (%zu tokens) waits: the elastic pool holds too "
                                         "little until a running request ends\n", r.rid, r.ids.size());
                    waiting.push_front(ln);
                    return false;
                }
            }
            bind(best);
            if (bg != nullptr)   // (DS4_CHECK_READER: a conversation taken at a piece boundary is no longer an idle one)
                bs.idle_h.erase(std::remove_if(bs.idle_h.begin(), bs.idle_h.end(),
                                               [best](const std::pair<int, uint64_t>& x) { return x.first == best; }),
                                bs.idle_h.end());
            seq_used[(size_t) best] = ++use_clock;
            // PLAN-turbo-live: the request's bars belong to the conversation it got (its answer's windows route and
            // skip with them; release() clears them again); an absent request sets 0 - today's exact route
            m.set_turbo(best, r.turbo_drop, r.turbo_skip);
            if (acts.empty()) m.begin_request();   // (DISK_SKIP_AUTO: between requests only - none runs now)
            const long long rid = r.rid;
            if (!prompt_begin(r, geni, " " + std::to_string(rid), a->P)) {
                m.set_turbo(best, 0, 0);
                in.forget(rid);
                end_if_broken();
                return true;
            }
            a->seq = best;
            a->reading = true;
            // (arrival reads a prompt whole, unless an answer is running: it then writes tokens between the pieces)
            const bool answering_now = std::any_of(acts.begin(), acts.end(),
                                                   [](const std::unique_ptr<Act>& x) { return !x->reading; });
            if ((!read_pieces && !answering_now) || !a->P.pics.empty()) {
                read_turn(*a, r.ids.size(), false);
                if (a->ended) {
                    m.set_turbo(best, 0, 0);   // (PLAN-turbo-live: the read ended the request: the bars go with it)
                    in.forget(rid);
                    end_if_broken();
                    return true;
                }
            }
            seq_rid[(size_t) best] = rid;
            if (acts.empty()) {
                busy_t1 = now_ms();
                busy_n = 0;
                busy_s = m.stats();
                busy_io = io_read_bytes();
            }
            if (a->reading) join_read(a.get());
            acts.push_back(std::move(a));
            return true;
        };
        // the loop's events (ds4_evt.hpp, rig's evt), run one at a time on this thread: the reader's lines, then the
        // turns - a token of every answer running (a round), or the next prompt's piece, in turn.  A line outranks a
        // turn, so every request that came is admitted before the next one; nothing polls: with no request running
        // the engine waits for a line
        enum : int { kTurn = 1, kLine = 2 };
        maya::ds4::evt::Engine eng;
        bool quit = false;
        bool turn_queued = false;   // (one turn in the queue at a time: each queues the next as it ends)
        int rounds = 0;             // (the rounds since the last piece, and their time; the last piece's time)
        double rounds_ms = 0, piece_ms = 0;
        // (with a share, a prompt whole in one piece next goes after a round: its read is short and its first token
        //  the one waited for - the share is the answers' between a long read's pieces)
        const auto piece_due = [&] {
            if (read_share <= 0) return rounds >= read_rounds;
            if (rounds > 0 && !read_line.empty() && one_piece(read_line.front())) return true;
            return rounds > 0 && rounds_ms >= piece_ms * read_share / (1.0 - read_share);
        };
        const auto admit_waiting = [&] {
            if (bg != nullptr && !bg_point_on) return;   // (DS4_READER: between a background read's pieces only)
            while (!quit && !waiting.empty() && std::find(seq_rid.begin(), seq_rid.end(), -1LL) != seq_rid.end()) {
                const std::string g = waiting.front();
                waiting.pop_front();
                admit_deferred = false;
                if (!admit(g)) {
                    if (admit_deferred) continue;   // (deferred for its read - out of `waiting`: the ones behind go on)
                    break;   // (DS4_ELASTIC_CONV: no room yet - a running request's end tries again)
                }
                beat();
            }
        };
        // SAGUARO_DS4_PIPE=1 (Model::pipe_ready: a layer split): several conversations' plain rounds as two groups in
        // flight - a round submits the conversations ready for their next token as one group, then waits for the other
        // group's step (submitted the round before) and picks its tokens, so one group's later layers run on the later
        // GPU while the other's earlier ones run on the first.  From SAGUARO_DS4_PIPE_MIN conversations (4: with fewer,
        // DSpark's drafts fit a round); not with logprobs or a logit_bias (their rows go up on the head's own stream).
        // Drained - every group's step waited for and its tokens picked - before anything else uses the model (bind).
        struct PipeGroup {
            int slot = 0;
            std::vector<Act*> acts;
            std::vector<char> closing;
        };
        std::deque<PipeGroup> pipe_q;   // in flight, oldest first (two at most)
        const int pipe_min = [] {
            const char* v = std::getenv("SAGUARO_DS4_PIPE_MIN");
            const int x = v != nullptr ? std::atoi(v) : 0;
            return std::max(2, x > 0 ? x : 4);
        }();
        const auto pipe_put = [&](const std::vector<Act*>& grp) -> bool {
            PipeGroup pg;
            pg.slot = pipe_q.empty() ? 0 : pipe_q.back().slot ^ 1;
            std::vector<int> sv, tv;
            for (Act* a : grp) {
                sv.push_back(a->seq);
                tv.push_back(a->tok);
                pg.closing.push_back(close_think(*a) ? 1 : 0);
            }
            if (!m.pipe_submit(pg.slot, sv.data(), tv.data(), (int) grp.size(), err)) {
                std::fprintf(stderr, "saguaro ds4: %s\n", err.c_str());
                for (Act* a : grp) {
                    a->finish = "cancel";
                    a->done = true;
                }
                return false;
            }
            for (Act* a : grp) a->inflight = true;
            pg.acts = grp;
            pipe_q.push_back(std::move(pg));
            return true;
        };
        const auto pipe_take = [&] {   // the oldest group in flight: its step waited for, each row's token picked
            PipeGroup pg = std::move(pipe_q.front());
            pipe_q.pop_front();
            const bool ok = m.pipe_complete(pg.slot, err);
            if (!ok) std::fprintf(stderr, "saguaro ds4: %s\n", err.c_str());
            for (size_t i = 0; i < pg.acts.size(); ++i) {
                Act& a = *pg.acts[i];
                a.inflight = false;
                if (!ok) {
                    a.finish = "cancel";
                    a.done = true;
                    continue;
                }
                penalties(a.r);
                m.set_logprobs(a.r.logprobs, pg.closing[i] ? a.r.think_end : -1);
                a.tok = m.pipe_sample(pg.slot, (int) i, a.r.temperature, a.r.top_p, a.r.top_k, a.r.min_p, a.r.seed,
                                      a.counter++);
                if (pg.closing[i]) a.tok = a.r.think_end;
                a.cool = false;
            }
        };
        const auto pipe_drain = [&] {
            while (!pipe_q.empty()) pipe_take();
        };
        pipe_drain_fn = pipe_drain;
        // each running request writes its next token; those whose next one the model must make go below (with
        // several running, a round's tokens all at once: every one then needs the model in the same step, so
        // their rounds go through it together)
        const auto round_turn = [&] {
            std::vector<Act*> need;
            const long long n0 = busy_n;
            const bool several = acts.size() > 1;
            // DS4_ELASTIC_CONV: every running answer's next round backed (its rows and a verify window: +128), the
            // oldest request first; where the pool is short after the idle conversations gave theirs back, the newest
            // running answer ends ("length", its conversation set aside first) - the request itself when none is newer
            // (DS4_DBG_GIVEWAY_AT=<positions>, debug: with 2+ answers running, el_room below reports a short pool once
            //  where it in fact succeeded, for an answer backed past that many positions - the give-way runs as it
            //  would; each running request takes part once)
            static const long long dbg_gw = [] {
                const char* v = std::getenv("SAGUARO_DS4_DBG_GIVEWAY_AT");
                return v != nullptr ? std::atoll(v) : 0LL;
            }();
            static std::set<long long> dbg_gw_done;
            // (DS4_DBG_TAKE_AT=<positions>, debug: once, when a running answer is backed past that many positions,
            //  every card gives DS4_DBG_TAKE_MB (64) of expert slots through the real take - given back when idle)
            static const long long dbg_take = [] {
                const char* v = std::getenv("SAGUARO_DS4_DBG_TAKE_AT");
                return v != nullptr ? std::atoll(v) : 0LL;
            }();
            static bool dbg_take_done = false;
            // (SAGUARO_DS4_PIPE: a group in flight - the take / give-way below move experts and reset conversations
            //  on quiet cards; this round's rows are backed at their submit instead (Model::pipe_submit's el_cover))
            if (m.elastic() && dbg_take > 0 && !dbg_take_done && bg == nullptr && pipe_q.empty())
                for (const auto& x : acts)
                    if (!x->reading && !x->done && m.seq_backed(x->seq) > dbg_take) {
                        dbg_take_done = true;
                        const char* mv = std::getenv("SAGUARO_DS4_DBG_TAKE_MB");
                        const size_t mb = mv != nullptr && std::atoi(mv) > 0 ? (size_t) std::atoi(mv) : 64;
                        std::fprintf(stderr, "saguaro ds4: DEBUG: DS4_DBG_TAKE_AT=%lld: request %lld backed to %lld positions - "
                                             "every card gives %zu MB of expert slots now\n",
                                     dbg_take, x->r.rid, (long long) m.seq_backed(x->seq), mb);
                        const size_t g = m.el_force_take(mb);
                        std::fprintf(stderr, "saguaro ds4: DEBUG: DS4_DBG_TAKE_AT: %zu granules taken\n", g);
                        break;
                    }
            // (DS4_READER, a background read in flight: the pool's free granules only - no idle conversation given back,
            //  no take; short, the answer waits this round instead of ending)
            for (auto& ap : acts) ap->el_wait = false;
            if (m.elastic() && bg != nullptr)
                for (auto& ap : acts) {
                    Act& a = *ap;
                    if (a.reading || a.done) continue;
                    const int64_t need = m.seq_pos(a.seq) + 128;
                    std::string e;
                    a.el_wait = !(m.seq_backed(a.seq) >= need || m.seq_reserve(a.seq, need + 8192, e) ||
                                  m.seq_reserve(a.seq, need, e));
                    // (DS4_DBG_READ_PAUSE=<n>, debug: after n of its rounds beside a background read, an answer's room
                    //  check fails once, as a short pool would - the real wait path; each request once)
                    static const int dbg_rp = [] {
                        const char* v = std::getenv("SAGUARO_DS4_DBG_READ_PAUSE");
                        return v != nullptr ? std::atoi(v) : 0;
                    }();
                    static std::set<long long> dbg_rp_done;
                    if (dbg_rp > 0 && !a.el_wait && ++a.bg_rounds > dbg_rp && dbg_rp_done.insert(a.r.rid).second) {
                        a.el_wait = true;
                        std::fprintf(stderr, "saguaro ds4: DEBUG: DS4_DBG_READ_PAUSE: request %lld's room check fails once (read "
                                             "beside)\n", a.r.rid);
                    }
                    if (a.el_wait && a.pause_t0 == 0) {
                        a.pause_t0 = now_ms();
                        ++bs.pauses;
                        std::fprintf(stderr, "saguaro ds4 serve: request %lld waits for pool space until the read beside it "
                                             "ends\n", a.r.rid);
                    } else if (!a.el_wait && a.pause_t0 > 0) {
                        const double ms = now_ms() - a.pause_t0;
                        bs.pause_sum += ms;
                        bs.pause_max = std::max(bs.pause_max, ms);
                        a.pause_t0 = 0;
                    }
                }
            if (bg != nullptr)   // (none can run: no turn until the reader's next piece boundary or its end)
                bg_stalled = std::none_of(acts.begin(), acts.end(), [](const std::unique_ptr<Act>& x) {
                    return !x->reading && !x->done && !x->el_wait;
                });
            // (SAGUARO_DS4_PIPE: skipped while a group is in flight - its take / give-way below need quiet cards;
            //  the round's rows are backed at their submit instead, and a short pool then ends them at the submit)
            if (m.elastic() && bg == nullptr && pipe_q.empty())
                for (size_t i = 0; i < acts.size(); ++i) {
                    Act& a = *acts[i];
                    if (a.reading || a.done || a.inflight) continue;   // (in flight: at its next round, drained)
                    bool armed = dbg_gw > 0 && !dbg_gw_done.count(a.r.rid) &&
                                 std::count_if(acts.begin(), acts.end(), [](const std::unique_ptr<Act>& x) {
                                     return !x->reading && !x->done;
                                 }) >= 2;
                    const auto room = [&]() -> bool {
                        // PLAN-p7-ds4-port-3 step 3 (SAGUARO_DS4_BROKER): the claim's growth check at the
                        // step boundary (piece 3, ARCH 5.4) - inside the claim, growth always succeeds
                        // (MEM-6); at the claim's edge the Broker's table walk gives way (MEM-7's victim
                        // order); at max_context the answer ends `length` (CTX-2's only end).  A wait
                        // (kWait/kWaitVision) falls to the interim's end-newest shape below: DESIGN piece 4 -
                        // the wait becomes a counted heartbeat (SCHED-11) and the end-an-answer give-way a
                        // pause via the park path (LIFE-8; SCHED-9); until then the 1.3.10 item E interim
                        // holds.  (DS4_DBG_GIVEWAY_AT's forcing applies to the default path.)
                        if (drv != nullptr) {
                            const int64_t pos = m.seq_pos(a.seq);
                            const int64_t need = pos + 128;
                            std::vector<maya::ds4::GovTarget> targets;
                            for (int di = 0; di < (int) m.el_n_devs(); ++di) {
                                const size_t lack = m.el_grow_lack(a.seq, di, need);
                                if (lack > 0) targets.push_back({di, lack});
                            }
                            const maya::ds4::GovDecision d = drv->grow(a.seq, pos + 1, targets);
                            if (d == maya::ds4::GovDecision::kAtMaxContext) {
                                a.done = true;   // (finish "length" - the claim reached max_context)
                                std::fprintf(stderr, "saguaro ds4 serve: request %lld ends at %lld positions: its "
                                                     "claim reached max_context (CTX-2's only end)\n",
                                             a.r.rid, (long long) pos);
                                return false;
                            }
                            if (d != maya::ds4::GovDecision::kBacked) return false;   // (a wait: the interim below)
                            std::string e;
                            if (m.seq_reserve(a.seq, need + 8192, e) || m.seq_reserve(a.seq, need, e)) return true;
                            // (F-B: the claim's pool check is a prediction - the Broker is the authority on the
                            //  bytes (claims.hpp's book_grant note) and nothing ties charged_cells to the pool's
                            //  free list.  When the reserve still fails inside the claim, give way the way the
                            //  default path's el_room does: free the shortfall through the table (MEM-7's ranks;
                            //  the running conversation is never its own victim - MEM-5's idle gate) and retry
                            //  once; only when the table cannot cover it does the answer fall to the
                            //  end-newest shape below.)
                            bool gave = false;
                            for (int di = 0; di < (int) m.el_n_devs(); ++di) {
                                const size_t lack = m.el_grow_lack(a.seq, di, need + 8192);
                                if (lack == 0) continue;
                                const saguaro::mem::GrowResult g =
                                    drv->broker().grow((saguaro::mem::ConvId) a.seq + 1,
                                                       saguaro::mem::Where::device, di, lack);
                                if (g.outcome == saguaro::mem::GrowOutcome::granted) gave = true;
                            }
                            return gave && (m.seq_reserve(a.seq, need + 8192, e) || m.seq_reserve(a.seq, need, e));
                        }
                        const bool ok = el_room(a.seq, m.seq_pos(a.seq) + 128);
                        const bool fire = ok && armed && m.seq_backed(a.seq) > dbg_gw;
                        armed = false;
                        if (!fire) return ok;
                        for (const auto& x : acts)
                            if (!x->reading && !x->done) dbg_gw_done.insert(x->r.rid);
                        std::fprintf(stderr, "saguaro ds4: DEBUG: DS4_DBG_GIVEWAY_AT=%lld: forcing a pool shortage this round "
                                             "(request %lld backed to %lld positions)\n",
                                     dbg_gw, a.r.rid, (long long) m.seq_backed(a.seq));
                        return false;
                    };
                    while (!a.done && !room()) {
                        Act* v = &a;
                        for (size_t j = acts.size(); j-- > i + 1;)
                            if (!acts[j]->reading && !acts[j]->done && !acts[j]->inflight) {
                                v = acts[j].get();
                                break;
                            }
                        std::fprintf(stderr, "saguaro ds4 serve: request %lld ends at %lld positions: the elastic pool "
                                             "holds no more (DS4_ELASTIC_CONV_TOKENS)%s\n", v->r.rid,
                                     (long long) m.seq_pos(v->seq), v == &a ? "" : " - it gives way to an older request");
                        v->done = true;   // (finish "length")
                        if (v != &a) {
                            const int b = m.seq_bound();
                            bind(v->seq);
                            slot_put(" (its request ended: the elastic pool ran short)");
                            held.clear();
                            bind(b);
                            m.seq_release(v->seq);
                        }
                    }
                }
            // (DS4_READER: each answer's gap since its last round, mid-run or across the reader's exclusive part;
            //  DS4_CHECK_READER: its KV as its last round left it, and the read's rows before this round)
            const double r_t0 = now_ms();
            const long long bnd_now = bnd_seq.load();
            if (bg != nullptr)
                for (auto& ap : acts) {
                    Act& a = *ap;
                    if (a.reading || a.done || a.el_wait || a.last_round <= 0) continue;
                    const double gap = r_t0 - a.last_round;
                    if (a.last_bnd != bnd_now) {
                        ++bs.bnd_n;
                        bs.bnd_sum += gap;
                        bs.bnd_max = std::max(bs.bnd_max, gap);
                    } else {
                        ++bs.mid_n;
                        bs.mid_sum += gap;
                        bs.mid_max = std::max(bs.mid_max, gap);
                    }
                    bs.over_1s += gap > 1000.0;
                    if (gap > 1000.0)
                        std::fprintf(stderr, "saguaro ds4 serve: reader: request %lld waited %.0f ms between two rounds (%s; "
                                             "the reader's longest exclusive stretch in it %.0f ms)\n", a.r.rid, gap,
                                     a.last_bnd != bnd_now ? "across a run's start or end" : "mid-run",
                                     (double) gate.excl_max_us.load() / 1000.0);
                    if (bg_check && a.kvh_pos >= 0 && m.kv_hash(a.seq, a.kvh_pos) != a.kvh) {
                        ++bs.bad;
                        std::fprintf(stderr, "saguaro ds4: DS4_CHECK_READER: request %lld's KV CHANGED between two of its rounds "
                                             "while a read ran beside it\n", a.r.rid);
                    }
                }
            const int64_t rd_from = bg != nullptr && bg_check ? (int64_t) bg->P.done : -1;
            const uint64_t rd_h0 = rd_from > 0 ? m.kv_hash(bg->seq, rd_from) : 0;
            const std::function<void()> bg_after = [&] {   // (the round's end)
                if (bg == nullptr) return;
                ++bs.rounds;
                gate.excl_max_us.store(0);
                const double t = now_ms();
                for (auto& ap : acts) {
                    Act& a = *ap;
                    if (a.reading || a.done || a.el_wait) continue;
                    a.last_round = t;
                    a.last_bnd = bnd_seq.load();
                    if (bg_check) {
                        a.kvh_pos = m.seq_pos(a.seq);
                        a.kvh = m.kv_hash(a.seq, a.kvh_pos);
                    }
                }
                if (rd_from > 0 && m.kv_hash(bg->seq, rd_from) != rd_h0) {
                    ++bs.bad;
                    std::fprintf(stderr, "saguaro ds4: DS4_CHECK_READER: the reading conversation's KV before position %lld "
                                         "CHANGED across a decode round\n", (long long) rd_from);
                }
            };
            struct AfterRound {
                const std::function<void()>& f;
                ~AfterRound() { f(); }
            } after_round_{bg_after};
            for (auto& ap : acts) {
                Act& a = *ap;
                if (a.reading || a.done || a.el_wait || a.inflight) continue;   // (in flight: its token at its round)
                if (a.held) {   // (its token written last round: its step now)
                    a.held = false;
                    if (in.stopped(a.r.rid)) {
                        a.finish = "cancel";
                        a.done = true;
                    } else
                        need.push_back(&a);
                    continue;
                }
                for (;;) {
                    if (in.stopped(a.r.rid)) {
                        a.finish = "cancel";
                        a.cut_paused = in.paused(a.r.rid);
                        a.done = true;
                        break;
                    }
                    if (a.tok < 0) {   // (a sample's CUDA error, printed by the sampler: no T -1 to the client)
                        std::fprintf(stderr, "saguaro ds4: the sample failed\n");
                        a.finish = "cancel";
                        a.done = true;
                        break;
                    }
                    maya::platform::protocol_printf("T %lld %d\n", a.r.rid, a.tok);
                    stall_watch.window_done(std::chrono::steady_clock::now());   // (PLAN-nhs-other-engines: a token went out - the gap resets)
                    if (a.r.logprobs >= 0) lp_out(a.r.rid, a.tok, a.tok_lp);
                    beat();
                    ++a.produced;
                    ++busy_n;
                    if (lk && lk_owner == a.r.rid) lk->sfx.append(a.tok);
                    if (a.in_think && a.tok == a.r.think_end) a.in_think = false;
                    else if (a.in_think && a.r.soft_check(a.tok, a.produced)) a.r.soft_hit = true;
                    bool eos_tok = false;
                    for (int e : eos) eos_tok = eos_tok || a.tok == e;
                    if (eos_tok) {
                        a.finish = "stop";
                        a.done = true;
                        break;
                    }
                    if (a.produced >= a.limit || m.seq_pos(a.seq) >= m.max_context()) {
                        a.done = true;
                        break;
                    }
                    if (!a.got.empty()) {
                        next_tok(a);
                        if (several) continue;
                        break;
                    }
                    need.push_back(&a);
                    break;
                }
            }
            if (busy_n / 8 != n0 / 8) {   // the Monitor's line, every 8 tokens of all of them
                std::string st = stat_text(busy_t1, busy_s, busy_io, busy_n, 0, 0);
                st += " active=" + std::to_string(acts.size());
                maya::platform::protocol_printf("%s\n", st.c_str());
            }
            // pipelined rounds (SAGUARO_DS4_PIPE, above): this round's ready conversations submitted, the older group
            // taken - or, not pipelined (the model refuses, too few at once, a logprobs / logit_bias request running,
            // or a background read beside), any group in flight drained first and the round as it would be
            size_t in_air = 0;
            for (const PipeGroup& pg : pipe_q) in_air += pg.acts.size();
            bool pipe_ok = need.size() + in_air >= (size_t) pipe_min && m.pipe_ready() && bg == nullptr;
            for (size_t i = 0; pipe_ok && i < acts.size(); ++i) {
                const Act& a = *acts[i];
                if (!a.reading && !a.done && (a.r.logprobs >= 0 || !a.r.bias.empty())) pipe_ok = false;
            }
            const maya::ds4::PipeAction pa =
                maya::ds4::pipe_action(need.size(), in_air, pipe_q.empty() ? 0 : pipe_q.front().acts.size(), pipe_min,
                                       pipe_ok, m.pipe_tick_due());
            if (pa != maya::ds4::PipeAction::kDrain) {
                if (pa == maya::ds4::PipeAction::kTick) {   // (the expert cache's tick: with none in flight - then two even groups again)
                    for (Act* a : need) a->held = true;
                    pipe_drain();
                    m.pipe_tick();
                } else if (pa == maya::ds4::PipeAction::kHold) {
                    // (far fewer ready than in flight: they wait for that group - both then go as even halves)
                    for (Act* a : need) a->held = true;
                    pipe_take();
                } else if (pa == maya::ds4::PipeAction::kSplit) {   // (none in flight: the ready ones as two groups)
                    const size_t h = need.size() / 2;
                    const std::vector<Act*> ga(need.begin(), need.begin() + (long) h);
                    const std::vector<Act*> gb(need.begin() + (long) h, need.end());
                    if (pipe_put(ga) && pipe_put(gb)) pipe_take();
                    else pipe_drain();
                } else {   // (kSubmit: this round's ready ones, then the older group's step - its later layers ran
                           //  beside this round's earlier ones)
                    if (need.empty() || pipe_put(need)) pipe_take();
                    else pipe_drain();
                }
                return;
            }
            pipe_drain();   // (not pipelined: any group in flight first)
            if (need.size() == 1) {   // alone (or the last of several still running): its rounds, as with one conversation
                Act& a = *need[0];
                bind(a.seq);
                if (round_log().f != nullptr) round_log().tag = "rid" + std::to_string(a.r.rid);   // (DS4_ROUND_LOG)
                int room = (int) std::min<long long>(a.limit - a.produced, m.max_context() - m.pos());
                const bool closing = close_think(a);
                if (closing) room = 1;
                else if (a.in_think)
                    room = (int) a.r.soft_room(std::min<long long>(room, a.r.think_budget - a.produced), a.produced);
                // (the prompt lookup alone only: its history follows one request)
                Lookup* L = a.r.lookup == 0 || acts.size() > 1 ? nullptr : lk;
                if (L != nullptr && lk_owner != a.r.rid) {   // (its history: what it consumed, then the token written)
                    L->start(m.tokens());
                    L->sfx.append(a.tok);
                    lk_owner = a.r.rid;
                }
                penalties(a.r);
                m.set_logprobs(a.r.logprobs, closing ? a.r.think_end : -1);
                int off = 0, acc = 0;
                const bool try_spec = (a.r.spec < 0 ? spec : a.r.spec != 0) && !a.cool;
                const long long lw0 = L ? L->windows : 0, lo0 = L ? L->offered : 0, la0 = L ? L->accepted : 0;
                if (!round(m, a.tok, room, try_spec, a.r.conf >= 0 ? a.r.conf : conf_min, a.r.temperature, a.r.top_p,
                           a.r.top_k, a.r.min_p, a.r.seed, a.counter, a.got, off, acc, err, a.r.cum, L, dc)) {
                    std::fprintf(stderr, "saguaro ds4: %s\n", err.c_str());
                    a.finish = "cancel";
                    a.done = true;
                } else {
                    a.d_off += off;
                    a.d_acc += acc;
                    if (L != nullptr) {   // (this round's lookup drafts, to split them from DSpark's at DONE)
                        a.lk_win += L->windows - lw0;
                        a.lk_off += L->offered - lo0;
                        a.lk_acc += L->accepted - la0;
                    }
                    a.cool = try_spec && off == 0;
                    if (closing && !a.got.empty()) a.got.back() = a.r.think_end;
                    std::reverse(a.got.begin(), a.got.end());
                    if (a.r.logprobs >= 0) a.got_lp = lp_take(m, a.got.size());
                    next_tok(a);
                }
            } else if (need.size() > 1) {   // several: a round of each through the model together
                // each one's drafts (DSpark, a conversation at a time: its own drafter rings) while their confidence
                // holds, its share of a window at most; then every one's token and drafts through the model at once
                // (step_multi_spec) and each its verdict (verify_multi).  No drafts this round: a token of each.
                // DS4_DRAFT_COST (DraftCost): the windows planned together instead, the rows in all a window at most
                const int nn = (int) need.size(), share = m.verify_max() / nn;
                const double t_step = now_ms();   // (DS4_DRAFT_COST: the step's time, its drafting included)
                const auto cancel_all = [&] {
                    std::fprintf(stderr, "saguaro ds4: %s\n", err.c_str());
                    for (Act* a : need) {
                        a->finish = "cancel";
                        a->done = true;
                    }
                };
                std::vector<std::vector<int>> drafts((size_t) nn);
                std::vector<std::vector<float>> confs((size_t) nn);
                std::vector<char> tried((size_t) nn, 0), closing((size_t) nn, 0);
                std::vector<int> rooms((size_t) nn, 1), dsv, dys, dix;   // (the ones that draft: conversation, y, index)
                std::vector<int> room_all((size_t) nn, 1);   // (DS4_DRAFT_COST: the room past the even share)
                bool any = false, failed = false, stepped = false;
                for (int i = 0; i < nn; ++i) {
                    Act& a = *need[(size_t) i];
                    int room = (int) std::min<long long>(a.limit - a.produced, m.max_context() - m.seq_pos(a.seq));
                    closing[(size_t) i] = close_think(a);
                    if (closing[(size_t) i]) room = 1;
                    else if (a.in_think)
                        room = (int) a.r.soft_room(std::min<long long>(room, a.r.think_budget - a.produced), a.produced);
                    room_all[(size_t) i] = room;
                    rooms[(size_t) i] = room = std::min(room, share);
                    if (!((a.r.spec < 0 ? spec : a.r.spec != 0) && !a.cool && room > 1 && m.draft_block() > 0)) continue;
                    tried[(size_t) i] = 1;
                    dsv.push_back(a.seq);
                    dys.push_back(a.tok);
                    dix.push_back(i);
                }
                // their drafts: in one drafter pass where they fit one (Model::draft_multi), else one after another
                // (the drafter's argmax either way: verify_multi takes each draft as a point)
                const int nd = (int) dsv.size();
                const bool one_pass = nd > 1 && m.can_draft_multi(dsv.data(), nd);
                if (nd > 1 && !one_pass) {   // (more drafters than one pass holds - four with DSpark's block: a drafter
                                             //  pass each cost more than their drafts won, so a token of each)
                    for (int j : dix) tried[(size_t) j] = 0;
                } else if (one_pass) {
                    std::vector<std::vector<int>> dd;
                    std::vector<std::vector<float>> cc;
                    failed = !m.draft_multi(dsv.data(), dys.data(), nd, dd, cc, err);
                    for (int j = 0; j < nd && !failed; ++j) {
                        drafts[(size_t) dix[(size_t) j]] = std::move(dd[(size_t) j]);
                        confs[(size_t) dix[(size_t) j]] = std::move(cc[(size_t) j]);
                    }
                } else
                    for (int j = 0; j < nd && !failed; ++j) {
                        bind(dsv[(size_t) j]);
                        failed = !m.draft(dys[(size_t) j], drafts[(size_t) dix[(size_t) j]], confs[(size_t) dix[(size_t) j]], err);
                    }
                // DS4_DRAFT_COST: each drafting request's drafts under its floor (their chain from the drafter's
                // acceptance table), planned together at the measured time of a step of nn requests by its rows in
                // all; a request with its own dspark_cum keeps its cut, beside the plan as one that does not draft
                maya::spec::DraftPolicy* sp = dc != nullptr && !failed && nd > 0
                                                    ? &dc->shared[(size_t) (std::min(nn, (int) dc->shared.size() + 1) - 2)]
                                                    : nullptr;
                std::vector<std::vector<double>> qs((size_t) nn);
                std::vector<const double*> pq;
                std::vector<int> plen, pcap, pix;
                int fixed_rows = 0;
                double fixed_tok = 0.0;
                for (int i = 0; i < nn && !failed; ++i) {
                    if (!tried[(size_t) i]) {
                        ++fixed_rows;   // (its token: a row, a token)
                        fixed_tok += 1.0;
                        continue;
                    }
                    Act& a = *need[(size_t) i];
                    const int room = rooms[(size_t) i];
                    std::vector<int>& d = drafts[(size_t) i];
                    const std::vector<float>& conf = confs[(size_t) i];
                    const float cmin = a.r.conf >= 0 ? a.r.conf : conf_min;
                    if (sp != nullptr && a.r.cum < 0) {
                        int n = 0;
                        while (n < (int) d.size() && n < room_all[(size_t) i] - 1 &&
                               n < maya::spec::DraftPolicy::kMaxT - 1 && conf[(size_t) n] >= cmin)
                            ++n;
                        qs[(size_t) i].resize((size_t) n);
                        dc->alone.chain(conf.data(), n, qs[(size_t) i].data());
                        pq.push_back(qs[(size_t) i].data());
                        plen.push_back(n);
                        pcap.push_back(room_all[(size_t) i]);
                        pix.push_back(i);
                        continue;
                    }
                    const float cum_min = a.r.cum >= 0 ? a.r.cum : dspark_cum_default();
                    int keep = 0;
                    float cum = 1.0f;
                    while (keep < (int) d.size() && keep < room - 1 && conf[(size_t) keep] >= cmin &&
                           (cum *= conf[(size_t) keep]) >= cum_min)
                        ++keep;
                    d.resize((size_t) keep);
                    any = any || keep > 0;
                    if (sp != nullptr) {   // (its own cut: its rows, and the tokens they likely commit)
                        qs[(size_t) i].resize((size_t) keep);
                        dc->alone.chain(conf.data(), keep, qs[(size_t) i].data());
                        fixed_rows += keep + 1;
                        fixed_tok += maya::spec::DraftPolicy::tokens(qs[(size_t) i].data(), keep);
                    }
                }
                if (sp != nullptr && !failed) {
                    int64_t ctx = 0;   // (the band: the longest context of the step)
                    for (Act* a : need) ctx = std::max<int64_t>(ctx, m.seq_pos(a->seq));
                    sp->set_context(ctx);
                    std::vector<int> prow(pix.size(), 1);
                    sp->plan(pq.data(), plen.data(), pcap.data(), (int) pix.size(), m.verify_max(), fixed_rows, fixed_tok,
                             prow.data());
                    for (size_t j = 0; j < pix.size(); ++j) {
                        drafts[(size_t) pix[j]].resize((size_t) (prow[j] - 1));
                        any = any || prow[j] > 1;
                    }
                }
                if (failed) cancel_all();
                else if (!any) {
                    std::vector<int> sv, tv;
                    for (Act* a : need) {
                        sv.push_back(a->seq);
                        tv.push_back(a->tok);
                    }
                    if (!m.step_multi(sv.data(), tv.data(), nn, err)) cancel_all();
                    else {
                        for (int i = 0; i < nn; ++i) {
                            Act& a = *need[(size_t) i];
                            penalties(a.r);
                            m.set_logprobs(a.r.logprobs, closing[(size_t) i] ? a.r.think_end : -1);
                            a.tok = m.sample_multi(i, a.r.temperature, a.r.top_p, a.r.top_k, a.r.min_p, a.r.seed,
                                                   a.counter++);
                            if (closing[(size_t) i]) a.tok = a.r.think_end;
                            if (a.r.logprobs >= 0) a.tok_lp = lp_take(m, 1).back();
                            a.cool = tried[(size_t) i] != 0;   // (its drafter tried and kept none: rests a round)
                        }
                        stepped = true;
                    }
                } else {
                    std::vector<std::vector<int>> rows((size_t) nn);
                    std::vector<const int*> tp((size_t) nn);
                    std::vector<int> sv((size_t) nn), lens((size_t) nn);
                    for (int i = 0; i < nn; ++i) {
                        rows[(size_t) i].push_back(need[(size_t) i]->tok);
                        rows[(size_t) i].insert(rows[(size_t) i].end(), drafts[(size_t) i].begin(), drafts[(size_t) i].end());
                        tp[(size_t) i] = rows[(size_t) i].data();
                        lens[(size_t) i] = (int) rows[(size_t) i].size();
                        sv[(size_t) i] = need[(size_t) i]->seq;
                    }
                    if (!m.step_multi_spec(sv.data(), tp.data(), lens.data(), nn, err)) cancel_all();
                    else
                        for (int i = 0; i < nn; ++i) {
                            Act& a = *need[(size_t) i];
                            const std::vector<int>& d = drafts[(size_t) i];
                            penalties(a.r);
                            m.set_logprobs(a.r.logprobs, closing[(size_t) i] ? a.r.think_end : -1);
                            int acc = 0, next = -1;
                            if (!m.verify_multi(i, d, a.r.temperature, a.r.top_p, a.r.top_k, a.r.min_p, a.r.seed,
                                                a.counter, acc, next, err)) {
                                cancel_all();
                                break;
                            }
                            stepped = i == nn - 1;   // (every verdict taken)
                            if (dc != nullptr && !d.empty()) dc->alone.observe_drafts(confs[(size_t) i].data(), (int) d.size(), acc);
                            a.counter += (unsigned long long) acc + 1;
                            a.d_off += (long long) d.size();
                            a.d_acc += acc;
                            a.cool = tried[(size_t) i] && d.empty();
                            a.got.assign(d.begin(), d.begin() + acc);
                            a.got.push_back(next);
                            if (closing[(size_t) i]) a.got.back() = a.r.think_end;
                            std::reverse(a.got.begin(), a.got.end());
                            if (a.r.logprobs >= 0) a.got_lp = lp_take(m, a.got.size());
                            next_tok(a);
                        }
                }
                if (sp != nullptr && stepped) {   // (DS4_DRAFT_COST: the step's time by its rows in all)
                    int rows_all = 0;
                    for (const std::vector<int>& d : drafts) rows_all += 1 + (int) d.size();
                    sp->observe_cost(rows_all, now_ms() - t_step);
                }
            }
        };
        between_round = round_turn;
        // the next prompt in line reads a piece (its first token picked once it is all read), then goes to the back.
        // Alone - no other prompt read, no answer running - the rest of it in one run, the pipeline full throughout,
        // until a line comes (a request: the run ends at the next chunk all stages reach, and pieces again)
        const auto read_turn_next = [&](bool answering) {
            Act* a = read_line.front();
            read_line.pop_front();
            const bool alone = read_line.empty() && !answering;
            if (!a->done) read_turn(*a, alone ? a->r.ids.size() : read_piece, alone);
            if (a->reading && !a->done) {   // (arrival: the prompt in front keeps its turn, the later ones wait for it)
                if (read_pieces) read_line.push_back(a);
                else read_line.push_front(a);
            }
        };
        std::function<void()> settle;
        // DS4_READER: the reader thread - act a's prompt in pieces; each piece's runs release the gate for their device
        // part; between two pieces an event of the loop's admits the requests that came (bg_point); at its end kRead
        // (bg_end).  STOP, ERR and the first token are read_turn's own, inside the gate
        std::function<void()> bg_point, bg_end;
        const auto bg_start = [&](Act* a) {
            pipe_drain();   // (SAGUARO_DS4_PIPE: a background read never starts beside a group in flight - the reader
                            //  thread's runs and bind()s then find the model's steps all done)
            bg = a;
            a->bg = true;
            bg_stalled = false;
            bs = BgStat();
            bs.t0 = now_ms();
            bs.tokens0 = busy_n;
            m.reader_eg_counts(bs.eg0);
            // (every answer's gap and KV hash from this read on: a round of the last read's is no gap of this one's)
            for (auto& x : acts) {
                x->last_round = 0;
                x->last_bnd = -1;
                x->kvh_pos = -1;
            }
            if (eg_last_end[0] >= 0 && bs.eg0[0] > eg_last_end[0])   // (decode's Engram between two reads: the base)
                std::fprintf(stderr, "saguaro ds4 serve: reader: Engram since the last read (no read beside) - %lld lookups, "
                                     "%.1f %% from the row cache (decode, and the prompts read meanwhile)\n",
                             (long long) (bs.eg0[0] - eg_last_end[0]),
                             100.0 * (double) (bs.eg0[1] - eg_last_end[1]) / (double) (bs.eg0[0] - eg_last_end[0]));
            if (bg_check) {
                for (int s = 0; s < nseq; ++s)
                    if (s != a->seq && seq_rid[(size_t) s] < 0 && m.seq_pos(s) > 0)
                        bs.idle_h.push_back({s, m.kv_hash(s, m.seq_pos(s))});
            }
            if (bg_th.joinable()) bg_th.join();
            bg_th = std::thread([&, a] {
                gate.read_enter();
                ++bnd_seq;
                Act* cur = a;   // (the act being read: the long one, or a short one that came - its conversation bound)
                // (set only while this thread holds the gate: bg_point's admissions run on the loop's thread - a
                //  rewind there is a run of chunks of its own, exclusive)
                const auto gate_on = [&] {
                    m.set_reader_gate([&](bool yield) { gate.read_leave(yield); },
                                      [&] {
                                          gate.read_enter();
                                          ++bnd_seq;
                                          bind(cur->seq);
                                      });
                };
                gate_on();
                for (;;) {
                    cur = a;
                    bind(a->seq);
                    read_turn(*a, bg_piece, false);
                    if (!a->reading || a->done) break;
                    std::unique_lock<std::mutex> lk(pt_mu);   // (a piece boundary: the loop's turn to admit)
                    pt_done = false;
                    m.set_reader_gate(nullptr, nullptr);
                    eng.add([&] { bg_point(); }, kLine);
                    gate.read_leave();
                    pt_cv.wait(lk, [&] { return pt_done; });
                    lk.unlock();
                    gate.read_enter();
                    ++bnd_seq;
                    gate_on();
                    // the prompts whole in one piece that came: read now, here - their runs beside the answers too
                    // (as at a piece boundary, without holding the answers for their whole read)
                    bool any = false;
                    while (!read_line.empty() && one_piece(read_line.front())) {
                        Act* x = read_line.front();
                        read_line.pop_front();
                        if (x->done) continue;
                        x->bg = true;
                        cur = x;
                        read_turn(*x, x->r.ids.size(), false);
                        x->bg = false;
                        any = true;
                    }
                    if (any) eng.add([&] {   // (their answers start, or their ends are settled)
                        InGate ig(gp);
                        settle();
                    }, kLine);
                }
                m.set_reader_gate(nullptr, nullptr);
                gate.read_leave();
                eng.add([&] { bg_end(); }, kLine);
            });
        };
        bg_point = [&] {
            InGate ig(gp);
            bg_point_on = true;
            bg_stalled = false;
            admit_waiting();   // (their prompts in one piece: the reader reads them next)
            bg_point_on = false;
            {
                std::lock_guard<std::mutex> lk(pt_mu);
                pt_done = true;
            }
            pt_cv.notify_all();
            settle();
        };
        bg_end = [&] {
            InGate ig(gp);
            if (bg_th.joinable()) bg_th.join();
            Act* a = bg;   // (compared only: dereferenced only once found in acts - settle leaves an act with bg set)
            bool found = false;
            for (const auto& x : acts) found = found || x.get() == a;
            const double ms = now_ms() - bs.t0;
            if (bg_check)
                for (const auto& ih : bs.idle_h)
                    if (seq_rid[(size_t) ih.first] < 0 && m.kv_hash(ih.first, m.seq_pos(ih.first)) != ih.second) {
                        ++bs.bad;
                        std::fprintf(stderr, "saguaro ds4: DS4_CHECK_READER: idle conversation %d's KV CHANGED across a read\n",
                                     ih.first);
                    }
            {   // (Engram during the read: decode's lookups and row-cache hits beside it, the read's own)
                int64_t e1[6];
                m.reader_eg_counts(e1);
                const int64_t dr = e1[0] - bs.eg0[0], dh = e1[1] - bs.eg0[1], rr = e1[3] - bs.eg0[3],
                              rh = e1[4] - bs.eg0[4];
                if (dr + rr > 0)
                    std::fprintf(stderr, "saguaro ds4 serve: reader: Engram during the read - decode %lld lookups, %.1f %% "
                                         "from the row cache, %lld read; the read %lld lookups, %.1f %% cached, %lld "
                                         "read\n", (long long) dr, dr > 0 ? 100.0 * (double) dh / (double) dr : 0.0,
                                 (long long) (e1[2] - bs.eg0[2]), (long long) rr,
                                 rr > 0 ? 100.0 * (double) rh / (double) rr : 0.0, (long long) (e1[5] - bs.eg0[5]));
            }
            for (auto& x : acts)   // (an answer still waiting for pool space: its wait so far)
                if (x->pause_t0 > 0) {
                    const double pm = now_ms() - x->pause_t0;
                    bs.pause_sum += pm;
                    bs.pause_max = std::max(bs.pause_max, pm);
                    x->pause_t0 = 0;
                }
            std::fprintf(stderr,
                         "saguaro ds4 serve: reader: request %lld's read beside the answers ended after %.1f s (%s); %lld "
                         "rounds, %lld tokens written meanwhile; gaps between an answer's rounds - mid-run %lld, max "
                         "%.0f ms, total %.0f ms; across a run's start or end %lld, max %.0f ms, total %.0f ms; over 1 s "
                         "%lld; pool-space waits %lld, max %.0f ms, total %.0f ms%s\n",
                         found ? a->r.rid : -1LL, ms / 1000.0, !found || a->done ? "stopped or failed" : "read",
                         bs.rounds, busy_n - bs.tokens0, bs.mid_n, bs.mid_max, bs.mid_sum, bs.bnd_n, bs.bnd_max,
                         bs.bnd_sum, bs.over_1s, bs.pauses, bs.pause_max, bs.pause_sum,
                         bg_check ? (std::string("; DS4_CHECK_READER: ") + std::to_string(bs.bad) + " KV changes, " +
                                     std::to_string(m.reader_check_notes()) + " syncs or off-thread run calls in all")
                                        .c_str()
                                  : "");
            if (found) a->bg = false;
            m.reader_eg_counts(eg_last_end);
            bg = nullptr;
            bg_stalled = false;
            admit_waiting();
            settle();
        };
        // the next turn: a piece once the rounds since the last one are due (piece_due) while a prompt is being read,
        // else a round while an answer runs
        const auto queue_turn = [&] {
            if (turn_queued || acts.empty()) return;
            if (bg != nullptr && (bg_stalled || std::none_of(acts.begin(), acts.end(), [](const std::unique_ptr<Act>& x) {
                                      return !x->reading;
                                  })))
                return;   // (DS4_READER: nothing to write beside the read - the reader's events wake the loop)
            turn_queued = true;
            eng.add([&] {
                InGate ig(gp);
                turn_queued = false;
                const bool answering = std::any_of(acts.begin(), acts.end(),
                                                   [](const std::unique_ptr<Act>& a) { return !a->reading; });
                // DS4_READER: a long prompt next in line, an answer running - read beside it
                if (bg_reader && bg == nullptr && answering && !read_line.empty() && !read_line.front()->done &&
                    read_line.front()->P.pics.empty() &&
                    read_line.front()->r.ids.size() - read_line.front()->P.done >= bg_min) {
                    Act* a = read_line.front();
                    read_line.pop_front();
                    bg_start(a);
                }
                if (bg != nullptr) {
                    if (answering && !bg_stalled) round_turn();
                } else if (!read_line.empty() && (!answering || piece_due())) {
                    const double t = now_ms();
                    read_turn_next(answering);
                    if (answering) piece_ms = now_ms() - t;
                    rounds = 0;
                    rounds_ms = 0;
                } else if (answering) {
                    const double t = now_ms();
                    round_turn();
                    rounds_ms += now_ms() - t;
                    ++rounds;
                }
                settle();
            }, kTurn);
        };
        // after every event: a STOP of a prompt waiting for its turn (ended now, the conversation before it kept), the
        // requests ended (their conversations to the requests waiting), then the next turn - or, none running, idle
        settle = [&] {
            // (PLAN-p7-ds4-port-3 step 2: the quiet point - the Broker's growth queue answered here,
            //  the reader's thread having posted; ARCH 2.3's flag check: an idle boundary costs one
            //  flag check, the pump runs only when an ask stands)
            if (drv != nullptr && drv->broker().growth_queued()) drv->quiet_point();
            for (auto& ap : acts)   // (a background read's STOP is its run's cancel)
                if (ap->reading && !ap->done && !ap->bg && in.stopped(ap->r.rid)) read_turn(*ap, 0, false);
            bool freed = false;
            for (size_t i = 0; i < acts.size();) {
                if (!acts[i]->done || acts[i]->bg) {   // (the reader's: erased once bg_end ran)
                    ++i;
                    continue;
                }
                std::unique_ptr<Act> a = std::move(acts[i]);
                acts.erase(acts.begin() + (long) i);
                read_line.erase(std::remove(read_line.begin(), read_line.end(), a.get()), read_line.end());
                if (a->ended) release(*a);   // (its DONE written as its prompt was read)
                else finish_act(*a);
                freed = true;
            }
            if (freed) end_if_broken();   // (the other conversations' state is the same GPUs': lost with it)
            if (freed) admit_waiting();
            // PLAN-p7-ds4-port-3 step 3 (SAGUARO_DS4_BROKER): the give-back at the quiet point (piece
            // 5) - the driver's settle: the idle conversations' surplus past keep_recent through
            // Broker::settle (the table's one mechanism, MEM-7), the pool's tail surplus with the
            // compiled band (kSettleHysteresisBytes; 0 when idle), regrow after (D-008).  The default
            // path keeps today's shape (el_give_back_surplus / el_idle_trim).
            if (drv != nullptr) {
                if (freed && acts.empty()) {
                    drv->settle(/*idle*/ true);
                } else if (freed && !acts.empty() &&   // (not while a prompt holds its room)
                           std::none_of(acts.begin(), acts.end(), [](const std::unique_ptr<Act>& x) { return x->reading; })) {
                    drv->settle(/*idle*/ false);
                }
            } else if (freed && !acts.empty() &&   // (DS4_ELASTIC_TAKE: past the hysteresis; not while a prompt holds its room)
                       std::none_of(acts.begin(), acts.end(), [](const std::unique_ptr<Act>& x) { return x->reading; })) {
                m.el_give_back_surplus(false);
            }
            if (!acts.empty()) {
                queue_turn();
                return;
            }
            if (freed && drv == nullptr) el_idle_trim();   // (the driver's settle(true) above ran the idle give-back)
            if (quit) {
                eng.stop();
                return;
            }
            if (waiting.empty() && deferred.empty()) {
                g_busy.store(false);   // (waiting for a request: no watchdog)
                m.save_profile();
            }
        };
        // (the landed reads, applied on this thread - posted here by the worker's notify through the rig - and the
        //  requests that waited for them back in line)
        const auto restore_land = [&] {
            const auto file_slot = [&](const std::string& path) {
                for (size_t i = 0; i < slot_table.size(); ++i)
                    if (slot_table.slots()[i].path == path && !slot_table.slots()[i].data) return i;
                return SIZE_MAX;
            };
            restores.land([&](const std::string& path) { return file_slot(path) != SIZE_MAX; },
                          [&](const std::string& path) { slot_drop(file_slot(path)); },
                          [&](const std::string& msg) { note(msg); });
            deferred.release(restores, [&](std::string ln) { waiting.push_back(std::move(ln)); });
            admit_waiting();
            settle();
        };
        restores.pool.set_notify([&eng, &restore_land] { eng.add([&] { restore_land(); }, kLine); });
        // a line: a request (admitted when a conversation is free), QUIT (every request stopped, the engine's end once
        // they are), anything else answered at once (STOP <rid> is the reader's)
        const auto on_line = [&](const std::string& ln) {
            InGate ig(gp);
            ++lines_taken;
            g_busy.store(true);
            beat();
            if (ln == "QUIT") {
                quit = true;
                in.stop_all.store(true);
            } else if (ln.rfind("GEN ", 0) == 0 || ln.rfind("GENI ", 0) == 0) {
                waiting.push_back(ln);
                admit_waiting();
            } else {
                maya::platform::protocol_printf("ERR unsupported command '%s' (GEN, GENI, STOP, PAUSE and QUIT)\n",
                            ln.substr(0, ln.find(' ')).c_str());
            }
            settle();
        };
        std::thread reader([&] {   // (the reader's lines into the loop; the input's end is a QUIT)
            std::string l;
            bool quit_seen = false;
            while (!quit_seen && in.next(l)) {
                quit_seen = l == "QUIT";
                lines_posted.fetch_add(1, std::memory_order_release);
                eng.add([&, l] { on_line(l); }, kLine);
            }
            if (!quit_seen) {
                lines_posted.fetch_add(1, std::memory_order_release);
                eng.add([&] { on_line("QUIT"); }, kLine);
            }
        });
        eng.run();
        reader.join();
        if (bg_th.joinable()) bg_th.join();
        // (the engine's end: no more notes to the rig, then every read in flight lands)
        restores.pool.set_notify(nullptr);
        restores.pool.flush();
        // Each idle sequence still owns its conversation when the parallel scheduler exits.
        if (slot_max > 0) {
            for (int s = 0; s < nseq; ++s) {
                bind(s);
                slot_put(" as the parallel engine ended");
            }
        }
    }
    // the engine ends (QUIT or the end of its input): the conversation in the model is set aside, and every one in
    // RAM is written to the folder, so the next run reads on from them
    if (slot_max > 0) {
        if (!multi) slot_put(" as the engine ended");
        size_t written = 0;
        if (slot_bg && slot_bgw != nullptr) {
            while (true) {   // (bl11: every RAM slot is submitted - the writing ones are already in the writer and
                             //  lru_ram skips them; a write can take the folder's least recently used conversation
                             //  away: the list is asked again)
                const size_t i = slot_table.lru_ram();
                if (i == SIZE_MAX) break;
                slot_submit(i);
            }
            // (bl11: the exit budget - the server gives SAGUARO_ENGINE_QUIT_S (50 by default) to QUIT; the flush
            //  runs to 5 s before it, at most 600 s as QFN's exit save.  Past the deadline the queued writes are
            //  given up on (drop_queued: what is on disk stays what the last write left) so the exit is never
            //  blocked by them)
            const double quit_s = [] {
                const char* v = std::getenv("SAGUARO_ENGINE_QUIT_S");
                return v != nullptr ? std::atof(v) : 50.0;
            }();
            const double budget = std::min(std::max(quit_s - 5.0, 1.0), 600.0);
            const auto deadline = std::chrono::steady_clock::now() +
                                  std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                      std::chrono::duration<double>(budget));
            if (!slot_bgw->flush_until(deadline, "exit")) slot_bgw->drop_queued();
            written = slot_drain();
        } else {
            while (true) {   // (SAGUARO_DS4_SLOT_BG=0: today's synchronous write on this thread, as before bl11)
                size_t i = slot_table.lru_ram();
                if (i == SIZE_MAX) break;
                if (slot_write_sync(i)) ++written;   // (i re-found after the room plan)
                else slot_drop(i);   // (its state could not be written: there is nothing more to do at the engine's end)
            }
        }
        if (written > 0) {
            int ram = 0, disk = 0;
            slot_table.count(ram, disk);
            char msg[256];
            std::snprintf(msg, sizeof msg, "wrote %zu conversation(s) to %s; %d there in all", written,
                          slot_dir.string().c_str(), disk);
            note(msg);
        }
    }
    m.save_profile();
    return 0;
}

// --multi-check (tests, with --parallel N): N conversations - the first len - 5 i tokens of the --ids prompt each -
// decode n greedy tokens alone (a plain step at a time, one conversation after another), then all of them together
// (Model::step_multi).  Each row's logits must be its own step's alone bit for bit, its tokens the same.  (The times
// are the steps' alone and together on tiers the first pass warmed; the server's real questions are the measure.)
// --profile-run FILE: an expert profile from a corpus - each line of FILE a run of ids (BOS + text, as --ppl's) fed
// from a fresh state, no logits but its last row; what the runs route is counted, and saved as it goes (every 10 lines
// or minute, and at the end) to --profile-out: this run's counts alone, while the pack's profile places the experts and
// stays as it was.  A line longer than the context is cut there.  tools/ds4/profile.py make takes such files
int profile_run(maya::ds4::Model& m, const std::string& path, const std::string& out) {
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "saguaro ds4: --profile-run: cannot open %s\n", path.c_str());
        return 1;
    }
    std::string line, err;
    long long lines = 0, tokens = 0, cut = 0;
    const double t0 = now_ms();
    double saved = t0;
    while (std::getline(in, line)) {
        std::vector<int> seq = parse_ids(line);
        if (seq.empty()) continue;
        if (seq.size() > (size_t) m.max_context()) {
            seq.resize((size_t) m.max_context());
            ++cut;
        }
        m.reset();
        for (size_t done = 0; done < seq.size();) {
            const size_t k = std::min<size_t>((size_t) m.feed_unit(), seq.size() - done);
            if (!m.feed(seq.data() + done, (int) k, done + k == seq.size() ? 1 : 0, err)) {
                std::fprintf(stderr, "saguaro ds4: --profile-run, line %lld: %s\n", lines + 1, err.c_str());
                m.save_profile();
                return 1;
            }
            done += k;
        }
        ++lines;
        tokens += (long long) seq.size();
        const double now = now_ms();
        std::fprintf(stderr, "profile-run %lld: %zu tokens, %lld in all, %.0f s, %.0f tok/s\n", lines, seq.size(), tokens,
                     (now - t0) / 1000.0, 1000.0 * (double) tokens / std::max(1.0, now - t0));
        if (lines % 10 == 0 || now - saved > 60000.0) {
            m.save_profile();
            saved = now;
        }
    }
    m.save_profile();
    std::fprintf(stderr, "profile-run: %lld lines, %lld tokens (%lld lines cut at the context) in %.0f s; the counts in %s "
                         "(python tools/ds4/profile.py make --pack <pack> --out <profile> %s ...)\n",
                 lines, tokens, cut, (now_ms() - t0) / 1000.0, out.c_str(), out.c_str());
    return lines > 0 ? 0 : 1;
}

// a prompt from a fresh state, its last row's logits kept (mark: the state before its last token kept in checkpoint 1)
bool feed_prompt(maya::ds4::Model& m, const std::vector<int>& ids, bool mark, std::string& err) {
    m.reset();
    for (size_t done = 0; done < ids.size();) {
        const size_t k = std::min<size_t>((size_t) m.feed_unit(), ids.size() - done);
        const bool fin = done + k == ids.size();
        if (!(fin && mark ? m.feed_mark(ids.data() + done, (int) k, 1, 1, err)
                          : m.feed(ids.data() + done, (int) k, fin ? 1 : 0, err)))
            return false;
        done += k;
    }
    return true;
}

// --spec-eval FILE --n N: the drafter's acceptance over prompts (a line of ids each, BOS and text as --ppl's), each from
// a fresh state, N tokens decoded after it (greedy, or --temperature / --seed) with every draft verified - no
// confidence floor or cut, no prompt lookup - so what a floor would have kept can be read off afterwards.  Per prompt
// and in all: rounds, tokens a round, the drafts kept per position and by the drafter's confidence; DS4_ROUND_LOG gets
// a line a round
int spec_eval(maya::ds4::Model& m, const std::string& path, int n, float temp, unsigned long long seed) {
    if (m.draft_block() <= 0) {
        std::fprintf(stderr, "saguaro ds4: --spec-eval needs the DSpark drafter (a pack with it, --dspark on)\n");
        return 2;
    }
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "saguaro ds4: --spec-eval: cannot open %s\n", path.c_str());
        return 1;
    }
    RoundLog& rl = round_log();
    rl.record = true;
    const int top_k = temp > 0 ? 64 : 1;
    const maya::ds4::Stats s0 = m.stats();
    long long prompts = 0, all_tok = 0, all_rounds = 0, all_off = 0, all_acc = 0;
    long long reach[10] = {}, kept[10] = {};   // drafts by the drafter's confidence (tenths): verified with all before
                                              // them kept, and kept
    std::string line, err;
    const double t_all = now_ms();
    while (std::getline(in, line)) {
        const std::vector<int> ids = parse_ids(line);
        if (ids.empty()) continue;
        if ((long long) ids.size() + n + 16 > m.max_context()) {
            std::fprintf(stderr, "spec-eval: a prompt of %zu tokens and %d more do not fit the context: left out\n",
                         ids.size(), n);
            continue;
        }
        rl.tag = "p" + std::to_string(++prompts);
        if (!feed_prompt(m, ids, false, err)) {
            std::fprintf(stderr, "saguaro ds4: --spec-eval, prompt %lld: %s\n", prompts, err.c_str());
            return 1;
        }
        unsigned long long counter = 0;
        int tok = m.sample(temp, 1.0f, top_k, 0.0f, seed, counter++);
        long long produced = 1, rounds = 0, off_p = 0, acc_p = 0;
        std::vector<int> got;
        const double t0 = now_ms();
        bool end = tok == 1;
        while (!end && produced < n) {
            int off = 0, acc = 0;
            if (!round(m, tok, (int) (n - produced), true, 0.0f, temp, 1.0f, top_k, 0.0f, seed, counter, got, off, acc,
                       err, 0.0f, nullptr)) {
                std::fprintf(stderr, "saguaro ds4: --spec-eval, prompt %lld: %s\n", prompts, err.c_str());
                return 1;
            }
            ++rounds;
            off_p += off;
            acc_p += acc;
            for (int i = 0; rl.made > 0 && !rl.lookup && i < rl.verified && i < (int) rl.conf.size(); ++i) {
                const int b = std::min(9, std::max(0, (int) (rl.conf[(size_t) i] * 10.0f)));
                reach[b] += i <= rl.kept;
                kept[b] += i < rl.kept;
            }
            for (int t : got) {
                ++produced;
                if (t == 1) {
                    end = true;
                    break;
                }
            }
            tok = got.back();
        }
        const double ms = now_ms() - t0;
        std::fprintf(stderr, "spec-eval %lld: prompt %zu tokens, %lld written in %lld rounds (%.2f a round), %lld of %lld "
                             "drafts kept (%.0f%%), %.1f tok/s\n",
                     prompts, ids.size(), produced, rounds, rounds > 0 ? (double) (produced - 1) / (double) rounds : 0.0,
                     acc_p, off_p, off_p > 0 ? 100.0 * (double) acc_p / (double) off_p : 0.0,
                     ms > 0 ? 1000.0 * (double) (produced - 1) / ms : 0.0);
        all_tok += produced - 1;
        all_rounds += rounds;
        all_off += off_p;
        all_acc += acc_p;
    }
    rl.record = false;
    const maya::ds4::Stats& s1 = m.stats();
    const double nr = (double) std::max<int64_t>(1, s1.drafts_rounds - s0.drafts_rounds);
    maya::platform::protocol_printf("spec-eval: %lld prompts, %lld tokens after their first in %lld rounds (%.2f a round), %lld of %lld drafts "
                "kept (%.1f%%); drafting %.2f ms a round, verifying %.2f ms a round; %.0f s\n",
                prompts, all_tok, all_rounds, all_rounds > 0 ? (double) all_tok / (double) all_rounds : 0.0, all_acc,
                all_off, all_off > 0 ? 100.0 * (double) all_acc / (double) all_off : 0.0, (s1.draft_ms - s0.draft_ms) / nr,
                (s1.verify_ms - s0.verify_ms) / nr, (now_ms() - t_all) / 1000.0);
    maya::platform::protocol_printf("spec-eval %s\n", per_position(s0, s1).c_str());
    std::string bc = "spec-eval by the drafter's confidence (kept / reached):";
    for (int b = 0; b < 10; ++b) {
        if (reach[b] == 0) continue;
        char s[96];
        std::snprintf(s, sizeof s, " %.1f-%.1f %lld/%lld %.0f%%", b / 10.0, (b + 1) / 10.0, kept[b], reach[b],
                      100.0 * (double) kept[b] / (double) reach[b]);
        bc += s;
    }
    maya::platform::protocol_printf("%s\n", bc.c_str());
    return prompts > 0 ? 0 : 1;
}

// the chi-square distribution's upper tail at x with df degrees of freedom: Q(df / 2, x / 2), the regularized upper
// incomplete gamma function - its series below a + 1, its continued fraction (Lentz) above
double chi2_tail(double x, int df) {
    const double a = 0.5 * df, z = 0.5 * x;
    if (df <= 0 || z <= 0) return 1.0;
    const double front = std::exp(-z + a * std::log(z) - std::lgamma(a));
    if (z < a + 1.0) {
        double term = 1.0 / a, sum = term;
        for (int i = 1; i < 10000 && term > sum * 1e-15; ++i) {
            term *= z / (a + i);
            sum += term;
        }
        return std::min(1.0, std::max(0.0, 1.0 - front * sum));
    }
    const double tiny = 1e-300;
    double b = z + 1.0 - a, c = 1.0 / tiny, d = 1.0 / b, h = d;
    for (int i = 1; i < 10000; ++i) {
        const double an = -i * (i - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < tiny) d = tiny;
        c = b + an / c;
        if (std::fabs(c) < tiny) c = tiny;
        d = 1.0 / d;
        h *= d * c;
        if (std::fabs(d * c - 1.0) < 1e-15) break;
    }
    return std::min(1.0, std::max(0.0, front * h));
}

// whether two samples of tokens come from one distribution: the two-sample chi-square over the tokens they drew (those
// whose expected count in the smaller sample is under 5 pooled into one group), its groups and p-value
struct Chi {
    double x = 0.0, p = 1.0;
    int groups = 0;
};
Chi two_sample(const std::vector<int>& a, const std::vector<int>& b) {
    std::map<int, std::pair<double, double>> n;
    for (int t : a) n[t].first += 1.0;
    for (int t : b) n[t].second += 1.0;
    const double na = (double) a.size(), nb = (double) b.size(), fewer = std::min(na, nb);
    std::vector<std::pair<double, double>> g;
    double ra = 0.0, rb = 0.0;
    for (const auto& kv : n) {
        const auto& c = kv.second;
        if ((c.first + c.second) * fewer / (na + nb) >= 5.0) {
            g.push_back(c);
        } else {
            ra += c.first;
            rb += c.second;
        }
    }
    if (ra + rb > 0.0) g.emplace_back(ra, rb);
    Chi r;
    if (na <= 0.0 || nb <= 0.0) return r;
    const double ka = std::sqrt(nb / na), kb = std::sqrt(na / nb);
    for (const auto& [x, y] : g) r.x += (ka * x - kb * y) * (ka * x - kb * y) / (x + y);
    r.groups = (int) g.size();
    r.p = chi2_tail(r.x, r.groups - 1);
    return r;
}

// --sampler-test N --ids I,J,...: speculative sampling against the model's own draws.  After the prompt and its greedy
// next token y, the token after y is drawn 20 N times from the model's own row (sample(): a plain step's draw), and N
// times as a drafted round writes it - the drafter's drafts (drawn from its own distribution with DS4_DSPARK_SAMPLE=1,
// set unless given; else its argmax) verified by verify()'s rule, the state taken back to the prompt each time
// (checkpoint 1, its last token fed again).  The two samples are compared with a chi-square test for four sampling
// chains, the last with penalties (its drafts are the argmax: points); a p-value under 0.001 is a mismatch (exit 1).
// The plain draws' two halves are the test's own reference.  A prompt whose next token is nearly certain is said: the
// test then sees little
int sampler_test(maya::ds4::Model& m, const std::vector<int>& ids, int n, unsigned long long seed) {
    if (m.draft_block() <= 0) {
        std::fprintf(stderr, "saguaro ds4: --sampler-test needs the DSpark drafter (a pack with it, --dspark on)\n");
        return 2;
    }
    if (ids.size() < 2 || n < 50) {
        std::fprintf(stderr, "saguaro ds4: --sampler-test N (50 or more) needs --ids of two tokens or more\n");
        return 2;
    }
    std::string err;
    const int64_t P = (int64_t) ids.size();
    if (!feed_prompt(m, ids, true, err)) {
        std::fprintf(stderr, "saguaro ds4: --sampler-test: %s\n", err.c_str());
        return 1;
    }
    const int y = m.sample(0.0f, 1.0f, 1, 0.0f, 0, 0);
    // back to the prompt's end: the state before its last token, that token fed again (y's logits)
    const auto back = [&]() -> bool {
        if (!m.restore(P - 1) || m.pos() != P - 1) {
            err = "the state before the prompt's last token did not come back";
            return false;
        }
        return m.feed(ids.data() + P - 1, 1, 1, err);
    };
    struct Chain {
        float t, top_p, min_p;
        int top_k, pen_n;
        float rep, freq, pres;
    };
    const Chain chains[] = {{1.0f, 1.0f, 0.0f, 64, 0, 1.0f, 0.0f, 0.0f},
                            {0.8f, 0.95f, 0.0f, 20, 0, 1.0f, 0.0f, 0.0f},
                            {0.7f, 0.9f, 0.05f, 40, 0, 1.0f, 0.0f, 0.0f},
                            {0.8f, 0.95f, 0.0f, 20, 64, 1.3f, 0.1f, 0.1f}};
    int bad = 0, cases = 0;
    std::fprintf(stderr, "sampler-test: prompt %lld tokens, y = %d; %d plain draws and %d drafted rounds a chain\n",
                 (long long) P, y, 20 * n, n);
    for (const Chain& c : chains) {
        m.set_penalties(c.pen_n, c.rep, c.freq, c.pres);
        if (!back() || !m.step(y, true, err)) {
            std::fprintf(stderr, "saguaro ds4: --sampler-test: %s\n", err.c_str());
            return 1;
        }
        std::vector<int> plain((size_t) 20 * n), spec;
        std::map<int, int> seen;
        for (size_t i = 0; i < plain.size(); ++i) {
            plain[i] = m.sample(c.t, c.top_p, c.top_k, c.min_p, seed, i);
            ++seen[plain[i]];
        }
        int top = 0;
        for (const auto& kv : seen) top = std::max(top, kv.second);
        long long first_kept = 0, no_draft = 0;
        bool drawn = false;
        for (int i = 0; i < n; ++i) {
            const uint64_t ctr = (1ull << 32) + (uint64_t) i * 64;   // (apart from the plain draws' and each other's)
            std::vector<int> drafts;
            std::vector<float> conf;
            int acc = 0, next = -1;
            if (!back() || !m.draft(y, drafts, conf, err, c.t, c.top_p, c.top_k, c.min_p, seed, ctr)) {
                std::fprintf(stderr, "saguaro ds4: --sampler-test: %s\n", err.c_str());
                return 1;
            }
            drawn = drawn || m.drafts_sampled();
            if (drafts.empty()) {
                ++no_draft;
                continue;
            }
            if ((int) drafts.size() > m.verify_max() - 1) drafts.resize((size_t) (m.verify_max() - 1));
            if (!m.verify(y, drafts, c.t, c.top_p, c.top_k, c.min_p, seed, ctr, acc, next, err)) {
                std::fprintf(stderr, "saguaro ds4: --sampler-test: %s\n", err.c_str());
                return 1;
            }
            spec.push_back(acc > 0 ? drafts[0] : next);
            first_kept += acc > 0;
        }
        const Chi x = two_sample(plain, spec);
        const std::vector<int> h0(plain.begin(), plain.begin() + (long) (plain.size() / 2)),
            h1(plain.begin() + (long) (plain.size() / 2), plain.end());
        const Chi ref = two_sample(h0, h1);
        const bool ok = x.p >= 1e-3;
        ++cases;
        bad += !ok;
        maya::platform::protocol_printf("sampler-test T %.2f top_k %d top_p %.2f min_p %.2f%s: %zu plain draws of %zu tokens (the most drawn "
                    "%.0f%%%s), %zu drafted rounds (%s drafts, the first kept %lld times%s): chi-square %.1f over %d "
                    "groups, p %.4f (the plain halves: p %.4f) - %s\n",
                    c.t, c.top_k, c.top_p, c.min_p, c.pen_n > 0 ? " penalties" : "", plain.size(), seen.size(),
                    100.0 * top / (double) plain.size(), top > 0.95 * (double) plain.size() ? ": nearly certain" : "",
                    spec.size(), drawn ? "drawn" : "argmax", first_kept,
                    no_draft > 0 ? (", " + std::to_string(no_draft) + " without drafts").c_str() : "", x.x, x.groups,
                    x.p, ref.p, ok ? "the same distribution" : "MISMATCH");
    }
    m.set_penalties(0, 1.0f, 0.0f, 0.0f);
    maya::platform::protocol_printf("sampler-test: %s\n", bad == 0 ? "speculative sampling gave the model's own draws in every chain"
                                                : (std::to_string(bad) + " of " + std::to_string(cases) +
                                                   " chains MISMATCH").c_str());
    return bad == 0 ? 0 : 1;
}

int check_multi(maya::ds4::Model& m, const std::vector<int>& ids, int n) {
    const int N = m.seq_count(), V = m.vocab();
    std::string err;
    std::vector<std::vector<int>> prompts((size_t) N);
    for (int i = 0; i < N; ++i) {
        const size_t len = ids.size() > (size_t) (5 * i + 2) ? ids.size() - (size_t) (5 * i) : ids.size();
        prompts[(size_t) i].assign(ids.begin(), ids.begin() + (long) len);
    }
    const auto prompt = [&](int i) -> bool {
        m.seq_bind(i);
        m.reset();
        const std::vector<int>& p = prompts[(size_t) i];
        for (size_t done = 0; done < p.size();) {
            const size_t k = std::min<size_t>((size_t) m.feed_unit(), p.size() - done);
            if (!m.feed(p.data() + done, (int) k, done + k == p.size() ? 1 : 0, err)) return false;
            done += k;
        }
        return true;
    };
    std::vector<std::vector<int>> alone((size_t) N), together((size_t) N);
    std::vector<std::vector<std::vector<float>>> lg_alone((size_t) N);
    std::vector<float> lg;
    double ms_alone = 0, ms_together = 0;
    // (each pass's decode steps: the CPU lane's time and experts a step, against the step's wall time)
    maya::ds4::Stats sa{}, st0{};
    const auto acc = [&](maya::ds4::Stats& a, const maya::ds4::Stats& b, const maya::ds4::Stats& e) {
        a.tokens += e.tokens - b.tokens;
        a.experts += e.experts - b.experts;
        a.cpu_experts += e.cpu_experts - b.cpu_experts;
        a.stream_experts += e.stream_experts - b.stream_experts;
        a.cpu_ms += e.cpu_ms - b.cpu_ms;
        a.layer_ms += e.layer_ms - b.layer_ms;
        a.head_ms += e.head_ms - b.head_ms;
        a.engram_ms += e.engram_ms - b.engram_ms;
    };
    maya::ds4::Stats s_alone{}, s_together{};
    for (int i = 0; i < N; ++i) {
        if (!prompt(i)) {
            std::fprintf(stderr, "multi check: %s\n", err.c_str());
            return 1;
        }
        int tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
        alone[(size_t) i].push_back(tok);
        const double t0 = now_ms();
        sa = m.stats();
        const char* pv = std::getenv("SAGUARO_DS4_PROFILE");
        const bool prof_a = i == 0 && pv != nullptr && std::strcmp(pv, "alone") == 0;   // (conversation 0's steps alone)
        for (int k = 1; k < n; ++k) {
            if (prof_a && k == std::min(n - 1, 8)) cudaProfilerStart();
            if (!m.step(tok, true, err) || !m.logits(lg)) {
                std::fprintf(stderr, "multi check: %s\n", err.c_str());
                return 1;
            }
            lg_alone[(size_t) i].push_back(lg);
            tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
            alone[(size_t) i].push_back(tok);
        }
        ms_alone += now_ms() - t0;
        if (prof_a) cudaProfilerStop();
        acc(s_alone, sa, m.stats());
    }
    for (int i = 0; i < N; ++i) {
        if (!prompt(i)) {
            std::fprintf(stderr, "multi check: %s\n", err.c_str());
            return 1;
        }
        together[(size_t) i].push_back(m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0));
    }
    long long rows = 0, same_rows = 0;
    double max_d = 0;
    std::vector<int> sv((size_t) N), tv((size_t) N);
    const bool prof = std::getenv("SAGUARO_DS4_PROFILE") != nullptr &&   // (nsys --capture-range=cudaProfilerApi: the steps
                      std::strcmp(std::getenv("SAGUARO_DS4_PROFILE"), "alone") != 0;   //  together; =alone: conversation 0's alone)
    for (int k = 1; k < n; ++k) {
        if (prof && k == std::min(n - 1, 8)) cudaProfilerStart();
        for (int i = 0; i < N; ++i) {
            sv[(size_t) i] = i;
            tv[(size_t) i] = together[(size_t) i].back();
        }
        const double t0 = now_ms();
        st0 = m.stats();
        if (!m.step_multi(sv.data(), tv.data(), N, err) || !m.logits(lg) || lg.size() < (size_t) N * V) {
            std::fprintf(stderr, "multi check: %s\n", err.empty() ? "no logits" : err.c_str());
            return 1;
        }
        for (int i = 0; i < N; ++i) together[(size_t) i].push_back(m.sample_multi(i, 0.0f, 1.0f, 0, 0.0f, 0, 0));
        ms_together += now_ms() - t0;
        acc(s_together, st0, m.stats());
        for (int i = 0; i < N; ++i) {   // (while the tokens agree: the same history, so the same logits are due)
            if (together[(size_t) i][(size_t) k - 1] != alone[(size_t) i][(size_t) k - 1]) continue;
            const float* a = lg_alone[(size_t) i][(size_t) k - 1].data();
            const float* b = lg.data() + (size_t) i * V;
            ++rows;
            if (std::memcmp(a, b, (size_t) V * 4) == 0) ++same_rows;
            else
                for (int v = 0; v < V; ++v) max_d = std::max(max_d, (double) std::fabs(a[v] - b[v]));
        }
    }
    if (prof) cudaProfilerStop();
    bool tokens_same = true;
    for (int i = 0; i < N; ++i) {
        size_t d = 0;
        while (d < alone[(size_t) i].size() && alone[(size_t) i][d] == together[(size_t) i][d]) ++d;
        const bool same = d == alone[(size_t) i].size();
        tokens_same = tokens_same && same;
        maya::platform::protocol_printf("multi check: conversation %d (%zu prompt tokens): %d tokens %s", i, prompts[(size_t) i].size(), n,
                    same ? "the same alone and together\n" : "");
        if (!same) maya::platform::protocol_printf("differ from token %zu on\n", d);
    }
    const double steps = (double) (n - 1);
    maya::platform::protocol_printf("multi check: %d conversations x %d tokens: logits bit for bit in %lld of %lld rows (max |d| %.3g); "
                "tokens the same: %s; alone %.2f tok/s, together %.2f tok/s in all (x%.2f)\n",
                N, n, same_rows, rows, max_d, tokens_same ? "yes" : "NO",
                ms_alone > 0 ? 1000.0 * steps * N / ms_alone : 0.0, ms_together > 0 ? 1000.0 * steps * N / ms_together : 0.0,
                ms_together > 0 ? ms_alone / ms_together : 0.0);
    const auto said = [&](const char* what, const maya::ds4::Stats& a, double ms, double nstep) {
        if (nstep <= 0) return;
        maya::platform::protocol_printf("multi check: %s: %.1f ms a step (%lld tokens), the layers %.1f, the CPU lane %.1f ms a step for "
                    "%.1f of %.1f routed experts (%.1f streamed), the head's wait %.1f, Engram %.1f\n", what,
                    ms / nstep, (long long) a.tokens, a.layer_ms / nstep, a.cpu_ms / nstep, a.cpu_experts / nstep,
                    a.experts / nstep, a.stream_experts / nstep, a.head_ms / nstep, a.engram_ms / nstep);
    };
    said("alone", s_alone, ms_alone, steps * N);
    said("together", s_together, ms_together, steps);
    // DS4_MC_COUNTS=2,3 (a benchmark): then the first c conversations together, fresh from their prompts, for each c
    if (const char* cv = std::getenv("SAGUARO_DS4_MC_COUNTS"))
        for (const int c : parse_ids(cv)) {
            if (c < 1 || c > N) continue;
            for (int i = 0; i < c; ++i) {
                if (!prompt(i)) {
                    std::fprintf(stderr, "multi check: %s\n", err.c_str());
                    return 1;
                }
                tv[(size_t) i] = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
                sv[(size_t) i] = i;
            }
            maya::ds4::Stats sc{};
            double ms = 0;
            for (int k = 1; k < n; ++k) {
                const double t0 = now_ms();
                st0 = m.stats();
                if (!m.step_multi(sv.data(), tv.data(), c, err) || !m.logits(lg)) {
                    std::fprintf(stderr, "multi check: %s\n", err.empty() ? "no logits" : err.c_str());
                    return 1;
                }
                for (int i = 0; i < c; ++i) tv[(size_t) i] = m.sample_multi(i, 0.0f, 1.0f, 0, 0.0f, 0, 0);
                ms += now_ms() - t0;
                acc(sc, st0, m.stats());
            }
            maya::platform::protocol_printf("multi check: %d together: %.2f tok/s in all\n", c, ms > 0 ? 1000.0 * steps * c / ms : 0.0);
            said((std::to_string(c) + " together").c_str(), sc, ms, steps);
        }
    // ... then with the drafter, greedy, so the tokens alone are due again - every draft verified, whatever its
    // confidence, so rejected windows are undone often: each conversation alone (draft / verify, one conversation's
    // rounds), then together (step_multi_spec / verify_multi, as the server's rounds, each conversation's drafts its
    // share of a window) with the drafts made one conversation after another, then in one drafter pass (draft_multi)
    bool spec_same = true;
    double ms_spec_alone = 0;
    for (int pass = 0; pass < 3 && m.draft_block() > 0; ++pass) {
        std::vector<std::vector<int>> spec_t((size_t) N);
        long long offered = 0, kept = 0, rounds = 0, one_pass = 0;
        double ms_spec = 0;
        for (int i = 0; i < N; ++i) {
            if (!prompt(i)) {
                std::fprintf(stderr, "multi check: %s\n", err.c_str());
                return 1;
            }
            spec_t[(size_t) i].push_back(m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0));
        }
        if (pass == 0)
            for (int i = 0; i < N; ++i) {
                std::vector<int>& got = spec_t[(size_t) i];
                m.seq_bind(i);
                const double t0 = now_ms();
                while ((int) got.size() < n) {
                    const int room = std::min(m.verify_max(), n - (int) got.size());
                    std::vector<int> drafts;
                    std::vector<float> conf;
                    int acc = 0, next = -1;
                    if (room > 1 && !m.draft(got.back(), drafts, conf, err)) {
                        std::fprintf(stderr, "multi check: %s\n", err.c_str());
                        return 1;
                    }
                    if ((int) drafts.size() > room - 1) drafts.resize((size_t) std::max(0, room - 1));
                    if (drafts.empty()) {
                        if (!m.step(got.back(), true, err)) {
                            std::fprintf(stderr, "multi check: %s\n", err.c_str());
                            return 1;
                        }
                        next = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
                    } else if (!m.verify(got.back(), drafts, 0.0f, 1.0f, 0, 0.0f, 0, 0, acc, next, err)) {
                        std::fprintf(stderr, "multi check: %s\n", err.c_str());
                        return 1;
                    }
                    got.insert(got.end(), drafts.begin(), drafts.begin() + acc);
                    got.push_back(next);
                    offered += (long long) drafts.size();
                    kept += acc;
                    ++rounds;
                }
                ms_spec += now_ms() - t0;
            }
        else {
            const int share = m.verify_max() / N;
            const double t0 = now_ms();
            for (;;) {
                std::vector<int> sv;
                for (int i = 0; i < N; ++i)
                    if ((int) spec_t[(size_t) i].size() < n) sv.push_back(i);
                if (sv.empty()) break;
                const int k = (int) sv.size();
                std::vector<std::vector<int>> rws((size_t) k), drafts((size_t) k);
                std::vector<const int*> tp((size_t) k);
                std::vector<int> lens((size_t) k), dsv, dys, dix;
                for (int j = 0; j < k; ++j) {
                    const std::vector<int>& got = spec_t[(size_t) sv[(size_t) j]];
                    if (std::min(share, n - (int) got.size()) > 1) {
                        dsv.push_back(sv[(size_t) j]);
                        dys.push_back(got.back());
                        dix.push_back(j);
                    }
                }
                const int nd = (int) dsv.size();
                if (pass == 2 && nd > 1 && m.can_draft_multi(dsv.data(), nd)) {
                    std::vector<std::vector<int>> dd;
                    std::vector<std::vector<float>> cc;
                    if (!m.draft_multi(dsv.data(), dys.data(), nd, dd, cc, err)) {
                        std::fprintf(stderr, "multi check: %s\n", err.c_str());
                        return 1;
                    }
                    for (int j = 0; j < nd; ++j) drafts[(size_t) dix[(size_t) j]] = dd[(size_t) j];
                    ++one_pass;
                } else
                    for (int j = 0; j < nd; ++j) {
                        std::vector<float> conf;
                        m.seq_bind(dsv[(size_t) j]);
                        if (!m.draft(dys[(size_t) j], drafts[(size_t) dix[(size_t) j]], conf, err)) {
                            std::fprintf(stderr, "multi check: %s\n", err.c_str());
                            return 1;
                        }
                    }
                for (int j = 0; j < k; ++j) {
                    const std::vector<int>& got = spec_t[(size_t) sv[(size_t) j]];
                    const int room = std::min(share, n - (int) got.size());
                    if ((int) drafts[(size_t) j].size() > room - 1) drafts[(size_t) j].resize((size_t) std::max(0, room - 1));
                    rws[(size_t) j].push_back(got.back());
                    rws[(size_t) j].insert(rws[(size_t) j].end(), drafts[(size_t) j].begin(), drafts[(size_t) j].end());
                    tp[(size_t) j] = rws[(size_t) j].data();
                    lens[(size_t) j] = (int) rws[(size_t) j].size();
                }
                if (!m.step_multi_spec(sv.data(), tp.data(), lens.data(), k, err)) {
                    std::fprintf(stderr, "multi check: %s\n", err.c_str());
                    return 1;
                }
                for (int j = 0; j < k; ++j) {
                    int acc = 0, next = -1;
                    if (!m.verify_multi(j, drafts[(size_t) j], 0.0f, 1.0f, 0, 0.0f, 0, 0, acc, next, err)) {
                        std::fprintf(stderr, "multi check: %s\n", err.c_str());
                        return 1;
                    }
                    std::vector<int>& got = spec_t[(size_t) sv[(size_t) j]];
                    got.insert(got.end(), drafts[(size_t) j].begin(), drafts[(size_t) j].begin() + acc);
                    got.push_back(next);
                    offered += (long long) drafts[(size_t) j].size();
                    kept += acc;
                }
                ++rounds;
            }
            ms_spec = now_ms() - t0;
        }
        if (pass == 0) ms_spec_alone = ms_spec;
        bool same_all = true;
        for (int i = 0; i < N; ++i) {
            size_t d = 0;
            while (d < alone[(size_t) i].size() && alone[(size_t) i][d] == spec_t[(size_t) i][d]) ++d;
            const bool same = d == alone[(size_t) i].size();
            same_all = same_all && same;
            if (!same) maya::platform::protocol_printf("multi check: conversation %d with the drafter (pass %d): differs from token %zu on\n", i, pass, d);
        }
        spec_same = spec_same && same_all;
        static const char* const what[3] = {"alone with the drafter", "together, drafts one after another",
                                            "together, drafts in one pass"};
        maya::platform::protocol_printf("multi check: %d conversations x %d tokens %s: tokens the same: %s; %lld rounds%s, drafts %lld of "
                    "%lld kept; %.2f tok/s in all (x%.2f over together without, x%.2f over alone with the drafter)\n",
                    N, n, what[pass], same_all ? "yes" : "NO", rounds,
                    pass == 2 ? (" (" + std::to_string(one_pass) + " drafted in one pass)").c_str() : "", kept, offered,
                    ms_spec > 0 ? 1000.0 * steps * N / ms_spec : 0.0, ms_spec > 0 ? ms_together / ms_spec : 0.0,
                    ms_spec > 0 ? ms_spec_alone / ms_spec : 0.0);
    }
    return tokens_same && spec_same && same_rows == rows ? 0 : 1;
}

// --parts-check (tests): the --ids prompt read as the server reads it - in one call (feed_mark: the last row's logits,
// the checkpoint before the last token) - then again in parts of one chunk (Model::feed_plan / feed_part), with
// --parallel 2 or more another conversation read and stepped between every two parts, as a prompt read beside a
// running request.  The last row's logits must be the same bit for bit, the n greedy tokens after them the same, and
// the state before the last token too (the last token stepped again from that checkpoint: the same logits).
// (--no-expert-cache keeps the experts where the load put them, so the flow sums a chunk's experts in the same order
// in both reads.)
int check_parts(maya::ds4::Model& m, const std::vector<int>& ids, int n) {
    std::string err;
    const int N = (int) ids.size();
    if (N < 2) {
        std::fprintf(stderr, "parts check: --ids needs two tokens at least\n");
        return 2;
    }
    struct Read {
        std::vector<float> last, again;
        std::vector<int> toks;
        int parts = 0;
        double eg_ms = 0;   // (the devices' waits for Engram rows while the prompt was fed)
    };
    // the other conversation: its prompt (the --ids' first 300 tokens at most) read at the first pause, a greedy step
    // at each one after
    const bool beside = m.seq_count() > 1;
    const std::vector<int> other(ids.begin(), ids.begin() + std::min(N - 1, 300));
    int other_tok = -1, other_steps = 0;
    // (its tokens between the parts: the first pause reads its prompt - the room a GGUF's GPUs lend handed back for
    //  it - the later ones step it beside the kept room)
    std::vector<int> other_toks;
    const auto pause = [&]() -> bool {
        if (!beside) return true;
        m.seq_bind(1);
        bool ok = true;
        if (other_tok < 0) {
            m.reset();
            ok = m.feed(other.data(), (int) other.size(), 1, err);
        } else {
            ok = m.step(other_tok, true, err);
            ++other_steps;
        }
        if (ok) other_tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
        if (ok) other_toks.push_back(other_tok);
        m.seq_bind(0);
        return ok;
    };
    const auto read = [&](bool in_parts, Read& rd) -> bool {
        m.seq_bind(0);
        m.reset();
        if (!in_parts) {
            const double eg0 = m.stats().engram_ms;
            if (!m.feed_mark(ids.data(), N, 1, 1, err)) return false;
            rd.eg_ms = m.stats().engram_ms - eg0;
            rd.parts = 1;
        } else {
            maya::ds4::FeedPlan plan;
            if (!m.feed_plan(N, 1, 1, plan)) {
                err = "the prompt is not a run of two chunks or more here (a longer --ids, or a smaller "
                      "--prefill-chunk)";
                return false;
            }
            const int nk = (int) plan.ends.size();
            for (int k = 0; k < nk; ++k) {
                const double eg0 = m.stats().engram_ms;
                if (!m.feed_part(plan, ids.data(), k, k + 1, err)) return false;
                rd.eg_ms += m.stats().engram_ms - eg0;
                if (k + 1 < nk && !pause()) return false;
            }
            rd.parts = nk;
        }
        if (!m.logits(rd.last)) {
            err = "no logits";
            return false;
        }
        int tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
        rd.toks.push_back(tok);
        for (int k = 1; k < n; ++k) {
            if (!m.step(tok, true, err)) return false;
            tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
            rd.toks.push_back(tok);
        }
        // the checkpoint the prompt's end kept, before its last token: back there, and the last token again
        if (!m.restore(N - 1) || m.pos() != N - 1) {
            err = "the checkpoint before the prompt's last token is not there";
            return false;
        }
        if (!m.step(ids.back(), true, err) || !m.logits(rd.again)) {
            if (err.empty()) err = "no logits";
            return false;
        }
        return true;
    };
    Read one, parts;
    if (!read(false, one)) {
        std::fprintf(stderr, "parts check: %s\n", err.c_str());
        return 1;
    }
    const maya::ds4::Stats s0 = m.stats();
    if (!read(true, parts)) {
        std::fprintf(stderr, "parts check: %s\n", err.c_str());
        return 1;
    }
    const maya::ds4::Stats s1 = m.stats();
    // the other conversation alone: its prompt, then as many greedy steps - its tokens beside the parts against these
    // (informational: between the parts the experts kept lent ran on the CPU lane, whose rounding can differ in the
    // last bits, as between two runs)
    size_t ot = 0;
    if (beside && !other_toks.empty()) {
        std::vector<int> alone;
        m.seq_bind(1);
        m.reset();
        bool ok = m.feed(other.data(), (int) other.size(), 1, err);
        int tok = ok ? m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0) : -1;
        if (ok) alone.push_back(tok);
        while (ok && alone.size() < other_toks.size()) {
            ok = m.step(tok, true, err);
            if (ok) alone.push_back(tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0));
        }
        m.seq_bind(0);
        if (!ok) {
            std::fprintf(stderr, "parts check: %s\n", err.c_str());
            return 1;
        }
        while (ot < alone.size() && other_toks[ot] == alone[ot]) ++ot;
    }
    const auto diff = [](const std::vector<float>& a, const std::vector<float>& b, bool& same) {
        same = a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
        double d = 0;
        for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) d = std::max(d, (double) std::fabs(a[i] - b[i]));
        return d;
    };
    bool same_last = false, same_again = false;
    const double d_last = diff(one.last, parts.last, same_last), d_again = diff(one.again, parts.again, same_again);
    size_t t = 0;
    while (t < one.toks.size() && t < parts.toks.size() && one.toks[t] == parts.toks[t]) ++t;
    const bool same_toks = t == one.toks.size() && t == parts.toks.size();
    maya::platform::protocol_printf("parts check: %d prompt tokens in one call and in %d parts%s: the last row's logits %s (max |d| %.3g); "
                "the state before the last token %s (max |d| %.3g); %d greedy tokens %s\n",
                N, parts.parts, beside ? (", another conversation stepped " + std::to_string(other_steps) +
                                          " times between them").c_str() : "",
                same_last ? "bit for bit" : "DIFFER", d_last, same_again ? "bit for bit" : "DIFFERS", d_again, n,
                same_toks ? "the same" : ("differ from token " + std::to_string(t) + " on").c_str());
    if (beside && !other_toks.empty())
        maya::platform::protocol_printf("parts check: the other conversation's %zu tokens between the parts %s its own alone\n",
                    other_toks.size(),
                    ot == other_toks.size() ? "the same as"
                                            : ("differ from token " + std::to_string(ot) + " on from").c_str());
    maya::platform::protocol_printf("parts check: the prompt path's room: %lld experts kept out of VRAM between the parts (summed over the "
                "pauses), %lld of the other conversation's picks on them, %lld experts read back in %.0f ms; %lld "
                "Engram lookups read ahead for the parts' first chunks, the devices' Engram waits %.0f ms (one call: "
                "%.0f ms)\n",
                (long long) (s1.lend_kept - s0.lend_kept), (long long) (s1.lend_picks - s0.lend_picks),
                (long long) (s1.lent_back - s0.lent_back), s1.lent_back_ms - s0.lent_back_ms,
                (long long) (s1.eg_ahead - s0.eg_ahead), parts.eg_ms, one.eg_ms);
    return same_last && same_again && same_toks ? 0 : 1;
}

// --yield-check (tests, with --parallel N and DS4_LAYER_YIELD): the --ids prompt read in conversation 0 alone (its
// last row's logits), and conversations 1..N-1 - the --ids prompt's first 64 + 8 i tokens each - n greedy tokens alone;
// then the answers started again and the prompt read again with Model::set_between stepping them (step_multi) in every
// pause between a chunk's layers, the rest of their tokens after it.  The read's logits must be the same bit for bit;
// the answers' rows are counted as --multi-check's are (with borrowed slots the experts under the chunk's buffers are
// on the CPU lane during a round, so their last bits can follow it).  --no-expert-cache keeps the experts where the
// load put them in both passes.
int check_yield(maya::ds4::Model& m, const std::vector<int>& ids, int n) {
    const int N = m.seq_count(), V = m.vocab(), A = N - 1;
    std::string err;
    const auto fail = [&](const char* what) {
        std::fprintf(stderr, "yield check: %s: %s\n", what, err.empty() ? "no logits" : err.c_str());
        return 1;
    };
    const auto read = [&](int i, const std::vector<int>& p) -> bool {
        m.seq_bind(i);
        m.reset();
        for (size_t done = 0; done < p.size();) {
            const size_t k = std::min<size_t>((size_t) m.feed_unit(), p.size() - done);
            if (!m.feed(p.data() + done, (int) k, done + k == p.size() ? 1 : 0, err)) return false;
            done += k;
        }
        return true;
    };
    std::vector<std::vector<int>> asks((size_t) A);
    for (int a = 0; a < A; ++a)
        asks[(size_t) a].assign(ids.begin(), ids.begin() + (long) std::min(ids.size(), (size_t) (64 + 8 * a)));
    std::vector<float> lg, read_alone;
    if (!read(0, ids) || !m.logits(read_alone)) return fail("the read alone");
    std::vector<std::vector<int>> alone((size_t) A), together((size_t) A);
    std::vector<std::vector<std::vector<float>>> lg_alone((size_t) A);
    for (int a = 0; a < A; ++a) {
        if (!read(a + 1, asks[(size_t) a])) return fail("an answer's prompt");
        int tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
        alone[(size_t) a].push_back(tok);
        for (int k = 1; k < n; ++k) {
            if (!m.step(tok, true, err) || !m.logits(lg)) return fail("an answer alone");
            lg_alone[(size_t) a].push_back(lg);
            tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
            alone[(size_t) a].push_back(tok);
        }
    }
    for (int a = 0; a < A; ++a) {
        if (!read(a + 1, asks[(size_t) a])) return fail("an answer's prompt");
        together[(size_t) a].push_back(m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0));
    }
    long long rows = 0, same_rows = 0;
    double max_d = 0;
    // (a row is compared while its answer's tokens so far are all the ones alone: the same history - after a token
    //  that differs, its logits are another context's; split_gap: at the first token that differs, its two logits' margins)
    std::vector<char> same_so_far((size_t) A, 1);
    std::vector<std::pair<float, float>> split_gap((size_t) A);
    int rounds = 0, k_at = 1;   // (k_at: the answers' next token; rounds: the steps taken between a chunk's layers)
    bool ok = true;
    std::vector<int> sv((size_t) A), tv((size_t) A);
    const auto round = [&]() -> bool {   // (one token each, as the server's round)
        for (int a = 0; a < A; ++a) {
            sv[(size_t) a] = a + 1;
            tv[(size_t) a] = together[(size_t) a].back();
        }
        if (!m.step_multi(sv.data(), tv.data(), A, err) || !m.logits(lg) || lg.size() < (size_t) A * V) return false;
        for (int a = 0; a < A; ++a) {
            together[(size_t) a].push_back(m.sample_multi(a, 0.0f, 1.0f, 0, 0.0f, 0, 0));
            if (!same_so_far[(size_t) a]) continue;
            const float* x = lg_alone[(size_t) a][(size_t) k_at - 1].data();
            const float* y = lg.data() + (size_t) a * V;
            ++rows;
            if (std::memcmp(x, y, (size_t) V * 4) == 0) ++same_rows;
            else
                for (int v = 0; v < V; ++v) max_d = std::max(max_d, (double) std::fabs(x[v] - y[v]));
            const int ta = alone[(size_t) a][(size_t) k_at], tt = together[(size_t) a].back();
            if (ta != tt) {   // (alone's pick against together's, in each pass's logits: how near a tie it was)
                same_so_far[(size_t) a] = 0;
                split_gap[(size_t) a] = {x[ta] - x[tt], y[tt] - y[ta]};
            }
        }
        ++k_at;
        return true;
    };
    m.set_between([&] { return ok && k_at < n; },
                  [&] {
                      ok = ok && round();
                      if (ok) ++rounds;
                      m.seq_bind(0);   // (the reading conversation bound again before the chunk goes on)
                  });
    std::vector<float> read_together;
    const bool read_ok = read(0, ids) && m.logits(read_together);
    m.set_between(nullptr, nullptr);
    if (!read_ok) return fail("the read beside the answers");
    if (!ok) return fail("a round between layers");
    while (k_at < n)
        if (!round()) return fail("an answer after the read");
    const bool read_same = read_together.size() == read_alone.size() &&
                           std::memcmp(read_alone.data(), read_together.data(), read_alone.size() * 4) == 0;
    double read_d = 0;
    if (!read_same && read_together.size() == read_alone.size())
        for (size_t v = 0; v < read_alone.size(); ++v)
            read_d = std::max(read_d, (double) std::fabs(read_alone[v] - read_together[v]));
    bool tokens_same = true;
    for (int a = 0; a < A; ++a) {
        size_t d = 0;
        while (d < alone[(size_t) a].size() && alone[(size_t) a][d] == together[(size_t) a][d]) ++d;
        tokens_same = tokens_same && d == alone[(size_t) a].size();
        if (d < alone[(size_t) a].size())
            maya::platform::protocol_printf("yield check: answer %d differs from token %zu on (alone's pick ahead by %.3g there, the other's "
                        "by %.3g in its own logits)\n", a + 1, d, split_gap[(size_t) a].first, split_gap[(size_t) a].second);
    }
    maya::platform::protocol_printf("yield check: a %zu-token read beside %d answers, %d of their tokens between its layers%s; the read's "
                "logits %s; the answers' logits, while their tokens are the ones alone, bit for bit in %lld of %lld rows (max |d| "
                "%.3g), their tokens the same: "
                "%s\n", ids.size(), A, rounds, rounds == 0 ? " (none: DS4_LAYER_YIELD not set, or not used for this run)" : "",
                read_same ? "the same bit for bit" : "DIFFER", same_rows, rows, max_d,
                tokens_same ? "yes" : "no");
    if (!read_same) maya::platform::protocol_printf("yield check: the read's logits differ by up to %.3g\n", read_d);
    return read_same && rounds > 0 ? 0 : 1;
}

// --marks-check (tests): the --ids prompt with restore points at every whole chunk short of its end, read as the server
// reads such a prompt - in one call that keeps them on the way (feed_marks) - and as it stopped at each before (feed()
// up to it, mark() there, feed_mark() of the rest).  With the points on the chunks' bounds both reads take the same
// chunks: the last row's logits must be the same bit for bit, the n greedy tokens after them the same, and from each
// point the prompt's rest read again must give the same logits too (the state kept there is the same).
// (--no-expert-cache keeps the experts where the load put them.)
// --rewind-check (tests): for each p (DS4_REWIND_AT=p,p,..., default 4 spots), the state at p two ways - a read of
// [0, p) as a prompt's first part, and a read of all N tokens then rewind(p) - compared: the slot bytes (compressed rows
// + index keys must be the same bit for bit; window rings + partial groups: how many bytes differ), then the rest
// [p, N) read on each and its last row's logits (max diff, KL) and n greedy tokens.  Exit 0: rows the same, tokens the same.
int check_rewind(maya::ds4::Model& m, const std::vector<int>& ids, int n) {
    std::string err;
    const int N = (int) ids.size();
    std::vector<int64_t> ps;
    if (const char* v = std::getenv("SAGUARO_DS4_REWIND_AT")) {
        for (const char* c = v; *c;) {
            ps.push_back(std::atoll(c));
            while (*c && *c != ',') ++c;
            if (*c) ++c;
        }
    } else {
        const int64_t h = N / 2;
        ps = {h - h % 128, h - h % 128 + 2, h - h % 128 + 65, N - 1000};   // (on a group, mid ratio-4, mid ratio-128, near the end)
    }
    int bad = 0;
    for (const int64_t p : ps) {
        if (p <= 0 || p >= N - 1) {
            maya::platform::protocol_printf("rewind check p=%lld: not inside the %d tokens\n", (long long) p, N);
            continue;
        }
        std::vector<uint8_t> A, B;
        std::vector<float> la, lb;
        std::vector<int> ta, tb;
        const auto rest = [&](std::vector<float>& lg, std::vector<int>& tk) -> bool {
            if (!m.feed(ids.data() + p, N - (int) p, 1, err) || !m.logits(lg)) return false;
            int tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
            tk.push_back(tok);
            for (int k = 1; k < n; ++k) {
                if (!m.step(tok, true, err)) return false;
                tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
                tk.push_back(tok);
            }
            return true;
        };
        m.reset();
        if (!m.feed(ids.data(), N, 0, err)) break;
        const int64_t q = m.rewind_from(p);
        if (q < 0) {
            maya::platform::protocol_printf("rewind check p=%lld: too close to the start (falls back, as it should)\n", (long long) p);
            continue;
        }
        std::vector<uint8_t> C;   // (the full read's own state: its rows up to p are what the rewind must leave)
        if (m.slot_save(C, err) == 0) break;
        const std::vector<uint64_t> h0 = m.rows_hash(p);   // (every device's copy, the readers' too)
        const double t2 = now_ms();
        if (!m.rewind(ids.data(), p, N - (int) p, err)) break;
        const double t3 = now_ms();
        const bool devs_same = m.rows_hash(p) == h0;
        if (m.slot_save(B, err) == 0) break;
        m.reset();   // (slot_save marked the state set aside: reset clears it)
        if (!m.feed(ids.data(), N, 0, err) || !m.rewind(ids.data(), p, N - (int) p, err) || !rest(lb, tb)) break;
        m.reset();
        const double t0 = now_ms();
        if (!m.feed(ids.data(), (int) p, 0, err, N - (int) p) || m.slot_save(A, err) == 0) break;
        const double t1 = now_ms();
        m.reset();
        if (!m.feed(ids.data(), (int) p, 0, err, N - (int) p) || !rest(la, ta)) break;
        std::vector<uint8_t> A2;   // (peer, 4u: a second identical read to p - do two plain reads already differ in rows?)
        m.reset();
        if (!m.feed(ids.data(), (int) p, 0, err, N - (int) p) || m.slot_save(A2, err) == 0) break;
        int64_t ring_aa = 0;
        const int64_t rows_aa = m.slot_rows_diff(A, A2, ring_aa);
        maya::platform::protocol_printf("rewind check p=%lld: two identical plain reads to p: rows %lld bytes differ, rings+groups %lld bytes differ\n",
                    (long long) p, (long long) rows_aa, (long long) ring_aa);
        std::vector<float> lc;   // (a second read to p: the run-to-run spread the rewind is judged against)
        std::vector<int> tc;
        m.reset();
        if (!m.feed(ids.data(), (int) p, 0, err, N - (int) p) || !rest(lc, tc)) break;
        std::vector<float> le;   // (control E, peer: a plain read to p in two pieces [0, q) + [q, p), no rewind)
        std::vector<int> te;
        m.reset();
        if (!m.feed(ids.data(), (int) q, 0, err, N - (int) q) || !m.feed(ids.data() + q, (int) (p - q), 0, err, N - (int) p) ||
            !rest(le, te))
            break;
        std::vector<float> ld;   // (today's way: a full read keeping a restore point at p, then back to it)
        std::vector<int> td;
        std::vector<uint8_t> Dsl;   // (its state at p: the same rows as the rewind's, rings captured mid-read)
        m.reset();
        {
            const std::vector<std::pair<int64_t, bool>> at1{{p, false}};
            if (!m.feed_marks(ids.data(), N, 1, 1, at1, err)) break;
            if (!m.restore(p) || m.pos() != p || m.slot_save(Dsl, err) == 0) {
                if (err.empty()) err = "the restore point at " + std::to_string(p) + " is not there";
                break;
            }
        }
        m.reset();
        {
            const std::vector<std::pair<int64_t, bool>> at1{{p, false}};
            if (!m.feed_marks(ids.data(), N, 1, 1, at1, err)) break;
            if (!m.restore(p) || m.pos() != p) {
                err = "the restore point at " + std::to_string(p) + " is not there";
                break;
            }
            if (!rest(ld, td)) break;
        }
        int64_t ring_diff = 0, ring_cb = 0;
        const int64_t row_diff = m.slot_rows_diff(C, B, ring_cb);    // nothing wrote them
        const int64_t row_ab = m.slot_rows_diff(A, B, ring_diff);    // (a read to p: also its chunks' rounding)
        const bool lay = row_diff >= 0 && row_ab >= 0;
        double md = la.size() == lb.size() ? 0.0 : 1e30, klv = 0.0;
        if (la.size() == lb.size()) {
            double za = 0, zb = 0, mxa = -1e30, mxb = -1e30;
            for (size_t i = 0; i < la.size(); ++i) {
                md = std::max(md, (double) std::fabs(la[i] - lb[i]));
                mxa = std::max(mxa, (double) la[i]);
                mxb = std::max(mxb, (double) lb[i]);
            }
            for (size_t i = 0; i < la.size(); ++i) {
                za += std::exp(la[i] - mxa);
                zb += std::exp(lb[i] - mxb);
            }
            for (size_t i = 0; i < la.size(); ++i) {
                const double pa = std::exp(la[i] - mxa) / za, lpa = la[i] - mxa - std::log(za), lpb = lb[i] - mxb - std::log(zb);
                klv += pa * (lpa - lpb);
            }
        }
        const auto klf = [](const std::vector<float>& x, const std::vector<float>& y) {
            if (x.size() != y.size() || x.empty()) return 1e30;
            double mx = -1e30, my = -1e30, zx = 0, zy = 0, k = 0;
            for (size_t i = 0; i < x.size(); ++i) mx = std::max(mx, (double) x[i]), my = std::max(my, (double) y[i]);
            for (size_t i = 0; i < x.size(); ++i) zx += std::exp(x[i] - mx), zy += std::exp(y[i] - my);
            for (size_t i = 0; i < x.size(); ++i)
                k += std::exp(x[i] - mx) / zx * ((x[i] - mx - std::log(zx)) - (y[i] - my - std::log(zy)));
            return k;
        };
        const double kl_base = klf(la, lc);
        const double kl_mark = klf(la, ld);
        int64_t ring_bd = 0;
        const int64_t rows_bd = m.slot_rows_diff(B, Dsl, ring_bd);   // (the same full read under both: rows the same)
        const double kl_bd = klf(lb, ld);   // the rebuild's own error: rewind vs the point kept mid-read
        const double kl_be = klf(lb, le), kl_ae = klf(la, le);
        int same_be = 0;
        while (same_be < (int) tb.size() && same_be < (int) te.size() && tb[same_be] == te[same_be]) ++same_be;
        int same_bd = 0;
        while (same_bd < (int) tb.size() && same_bd < (int) td.size() && tb[same_bd] == td[same_bd]) ++same_bd;
        int same_mark = 0;
        while (same_mark < (int) ta.size() && same_mark < (int) td.size() && ta[same_mark] == td[same_mark]) ++same_mark;
        int same_base = 0;
        while (same_base < (int) ta.size() && same_base < (int) tc.size() && ta[same_base] == tc[same_base]) ++same_base;
        int same = 0;
        while (same < (int) ta.size() && same < (int) tb.size() && ta[same] == tb[same]) ++same;
        // (Maya is not bit-repeatable: the rewind passes on its rows, and on logits within ~3x two plain reads' spread)
        const bool ok = lay && row_diff == 0 && devs_same && kl_bd <= 2.0 * std::max(kl_base, 1e-4);
        bad += !ok;
        maya::platform::protocol_printf("rewind check p=%lld: every device's rows (%zu copies) %s\n", (long long) p, h0.size(),
                    devs_same ? "unchanged" : "CHANGED");
        maya::platform::protocol_printf("rewind check p=%lld: two plain reads to p: logits KL %.3g, %d/%zu greedy tokens the same (the spread)\n",
                    (long long) p, kl_base, same_base, ta.size());
        maya::platform::protocol_printf("rewind check p=%lld: a restore point at p (today's way) vs a read to p: logits KL %.3g, %d/%zu greedy "
                    "tokens the same\n", (long long) p, kl_mark, same_mark, ta.size());
        maya::platform::protocol_printf("rewind check p=%lld: CONTROL E (a read to p in pieces [0,%lld)+[%lld,p)): REWIND vs E logits KL %.3g, %d/%zu "
                    "greedy the same; a one-piece read to p vs E KL %.3g\n", (long long) p, (long long) q, (long long) q,
                    kl_be, same_be, tb.size(), kl_ae);
        maya::platform::protocol_printf("rewind check p=%lld: REWIND vs the restore point at p (same full read): rows %lld bytes differ, rings+groups "
                    "%lld bytes differ, logits KL %.3g, %d/%zu greedy tokens the same\n", (long long) p, (long long) rows_bd,
                    (long long) ring_bd, kl_bd, same_bd, tb.size());
        maya::platform::protocol_printf("rewind check p=%lld (from %lld): rows vs the full read's %s (%lld bytes differ), vs a read to p %lld "
                    "bytes differ; rings+groups vs a read to p %lld bytes differ; logits max diff %.3g KL %.3g; %d/%zu greedy "
                    "tokens the same; read to p %.0f ms, rewind %.0f ms%s\n",
                    (long long) p, (long long) q, !lay ? "LAYOUT DIFFERS" : row_diff == 0 ? "the same" : "DIFFER",
                    (long long) row_diff, (long long) row_ab, (long long) ring_diff, md, klv, same, ta.size(),
                    t1 - t0, t3 - t2, ok ? "" : "  <-- FAIL");
    }
    if (!err.empty()) {
        std::fprintf(stderr, "rewind check: %s\n", err.c_str());
        return 1;
    }
    return bad ? 1 : 0;
}

int check_marks(maya::ds4::Model& m, const std::vector<int>& ids, int n) {
    std::string err;
    const int N = (int) ids.size(), C = m.prompt_chunk();
    std::vector<std::pair<int64_t, bool>> at;
    for (int p = C; C > 0 && p < N - 1 && at.size() < 4; p += C) at.push_back({p, false});
    if (at.empty()) {
        std::fprintf(stderr, "marks check: --ids needs more than one chunk of tokens (--prefill-chunk %d)\n", C);
        return 2;
    }
    struct Read {
        std::vector<float> last;
        std::vector<std::vector<float>> again;   // (from each point, the rest read again)
        std::vector<int> toks;
    };
    const auto read = [&](bool inside, Read& rd) -> bool {
        m.reset();
        if (inside) {
            if (!m.feed_marks(ids.data(), N, 1, 1, at, err)) return false;
        } else {
            int done = 0;
            for (const auto& a : at) {
                if (!m.feed(ids.data() + done, (int) a.first - done, 0, err)) return false;
                done = (int) a.first;
                m.mark(a.second);
            }
            if (!m.feed_mark(ids.data() + done, N - done, 1, 1, err)) return false;
        }
        if (!m.logits(rd.last)) {
            err = "no logits";
            return false;
        }
        int tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
        rd.toks.push_back(tok);
        for (int k = 1; k < n; ++k) {
            if (!m.step(tok, true, err)) return false;
            tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
            rd.toks.push_back(tok);
        }
        for (auto it = at.rbegin(); it != at.rend(); ++it) {   // (latest first: going back drops the later ones)
            const int p = (int) it->first;
            if (!m.restore(p) || m.pos() != p) {
                err = "the restore point at " + std::to_string(p) + " is not there";
                return false;
            }
            rd.again.emplace_back();
            if (!m.feed_mark(ids.data() + p, N - p, 1, 1, err) || !m.logits(rd.again.back())) {
                if (err.empty()) err = "no logits";
                return false;
            }
        }
        return true;
    };
    Read one, split;
    const double t0 = now_ms();
    if (!read(true, one)) {
        std::fprintf(stderr, "marks check: %s\n", err.c_str());
        return 1;
    }
    const double t1 = now_ms();
    if (!read(false, split)) {
        std::fprintf(stderr, "marks check: %s\n", err.c_str());
        return 1;
    }
    const double t2 = now_ms();
    const auto diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        double d = a.size() == b.size() ? 0.0 : 1e30;
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) d = std::max(d, (double) std::fabs(a[i] - b[i]));
        return d;
    };
    const bool same_last = one.last == split.last;
    bool same_again = one.again.size() == split.again.size();
    double d_again = 0;
    for (size_t i = 0; same_again && i < one.again.size(); ++i) {
        same_again = one.again[i] == split.again[i];
        d_again = std::max(d_again, diff(one.again[i], split.again[i]));
    }
    size_t t = 0;
    while (t < one.toks.size() && t < split.toks.size() && one.toks[t] == split.toks[t]) ++t;
    const bool same_toks = t == one.toks.size() && t == split.toks.size();
    // (the distributions' KL, one read's against the other's: the size of a difference, rounding or not)
    const auto kl = [](const std::vector<float>& a, const std::vector<float>& b) {
        if (a.size() != b.size() || a.empty()) return -1.0;
        const double ma = *std::max_element(a.begin(), a.end()), mb = *std::max_element(b.begin(), b.end());
        double za = 0, zb = 0;
        for (size_t i = 0; i < a.size(); ++i) za += std::exp(a[i] - ma), zb += std::exp(b[i] - mb);
        double k = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double pa = std::exp(a[i] - ma) / za;
            if (pa > 0) k += pa * ((a[i] - ma - std::log(za)) - (b[i] - mb - std::log(zb)));
        }
        return k;
    };
    double kl_again = 0;
    for (size_t i = 0; i < one.again.size() && i < split.again.size(); ++i) kl_again = std::max(kl_again, kl(one.again[i], split.again[i]));
    maya::platform::protocol_printf("marks check: %d tokens, %zu restore points (every %d); the last row's logits %s (max diff %.3g, KL "
                "%.3g), from each point the rest again %s (max diff %.3g, KL %.3g), %d greedy tokens %s; one read %.0f "
                "ms, stopping at each %.0f ms (each with the reads again)\n",
                N, at.size(), C, same_last ? "bit for bit" : "DIFFER", diff(one.last, split.last), kl(one.last, split.last),
                same_again ? "bit for bit" : "DIFFER", d_again, kl_again, n,
                same_toks ? "the same" : ("differ from token " + std::to_string(t) + " on").c_str(), t1 - t0, t2 - t1);
    if (const char* f = std::getenv("SAGUARO_DS4_MARKS_DUMP")) {   // (the last rows' logits of both reads: <f>.one, <f>.split)
        for (const auto& w : {std::make_pair(std::string(".one"), &one.last), std::make_pair(std::string(".split"), &split.last)})
            if (FILE* fp = std::fopen((std::string(f) + w.first).c_str(), "wb")) {
                std::fwrite(w.second->data(), 4, w.second->size(), fp);
                std::fclose(fp);
            }
    }
    return same_last && same_again && same_toks ? 0 : 1;
}

// DeepSeek's shipped expert profile (data/expert-profile-ds4.bin, tools/ds4/profile.py), found from this program's own
// path (build-*/maya-ds4 beside data/) or the working folder; "" where there is none
std::string shipped_profile(const char* argv0) {
    namespace fs = std::filesystem;
    std::string self;
#if defined(_WIN32)
    char buf[MAX_PATH * 4];
    const DWORD n = GetModuleFileNameA(nullptr, buf, (DWORD) sizeof buf);
    if (n > 0 && n < sizeof buf) self.assign(buf, n);
#else
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n > 0) self.assign(buf, (size_t) n);
#endif
    if (self.empty() && argv0 != nullptr) self = argv0;
    std::vector<fs::path> at;
    std::error_code ec;
    if (!self.empty()) {
        const fs::path dir = fs::path(self).parent_path();
        for (const fs::path& up : {dir, dir.parent_path(), dir.parent_path().parent_path()})
            if (!up.empty()) at.push_back(up / "data" / "expert-profile-ds4.bin");
    }
    at.push_back(fs::path("data") / "expert-profile-ds4.bin");
    for (const fs::path& p : at)
        if (fs::is_regular_file(p, ec)) return p.string();
    return "";
}

}  // namespace

// setenv(name, value, 0) on every OS: MSVC has no setenv (_putenv_s, only while the name is unset)
static void env_default(const char* name, const char* value) {
#if defined(_WIN32)
    if (std::getenv(name) == nullptr) _putenv_s(name, value);
#else
    setenv(name, value, 0);
#endif
}

int main(int argc, char** argv) {
    // a fatal signal prints the stack to the engine log before the default action (G1, 1.2.5; QFN's 3b94f71dc)
    maya::platform::install_fatal_trace();
#ifndef SAGUARO_BUILD_STAMP
#define SAGUARO_BUILD_STAMP "unknown"
#endif
    // The engine's first load line: the build stamp it was compiled from (PLAN-build-stamp-1310) - the digest
    // saguaro.py's build hashed this tree with, written to build/<target>.stamp and shown in /health; --update
    // rebuilds the engine from a clean build dir when the tree's stamp is not this one.  "unknown": no saguaro.py.
    std::fprintf(stderr, "saguaro: build stamp %s\n", SAGUARO_BUILD_STAMP);
    // DS4_MODULE_WARM=1: lazy loading with this binary's kernels loaded at each device's start (Impl): cuBLAS's sm_75
    // kernels (~125 MB a card) then load only as used - that much more VRAM for experts than EAGER below
    if (maya::ds4::module_warm_on() && std::getenv("CUDA_MODULE_LOADING") == nullptr) env_default("CUDA_MODULE_LOADING", "LAZY");
    // DS4_READ_HELP: every kernel loaded at CUDA's start - a lazy first launch on a card waits for the card while it
    // spins on a hand-off that waits for the launching thread (two threads in cuLaunchKernel, the read stopped; 11-09)
    if (const char* rh = std::getenv("SAGUARO_DS4_READ_HELP"); rh != nullptr && rh[0] != '\0' && std::getenv("CUDA_MODULE_LOADING") == nullptr)
        env_default("CUDA_MODULE_LOADING", "EAGER");
    if (const char* rh = std::getenv("SAGUARO_DS4_READ_HELP"); rh != nullptr && rh[0] != '\0')
        env_default("SAGUARO_DS4_XFER_WAIT1", "1");   // (the helper's kernels need SMs beside a card's hand-off waits)
#if defined(__linux__)
    // the kernel's NUMA balancing (kernel.numa_balancing=1) scans memory whose policy migrates on fault: every thread
    // then takes hinting faults - the launch thread hundreds a second, the CPU lane's workers on their shared scratch,
    // each phase as slow as its straggler (a 2-socket Xeon: 3k faults/s decoding).  MPOL_LOCAL as the task policy,
    // before any thread (they inherit it), allocates as the default does but takes the process out of the scan.
    // DS4_NUMA_BALANCE=1: left to the kernel.  (A container needs SYS_NICE for set_mempolicy / mbind.)
    // A policy the user set (numactl --interleave / --membind around the engine) is left as it is: only the default one
    // is replaced.
    int pol_mode = 0;
    const bool pol_default = syscall(SYS_get_mempolicy, &pol_mode, nullptr, 0, nullptr, 0) != 0 || pol_mode == 0;
    if (const char* nb = std::getenv("SAGUARO_DS4_NUMA_BALANCE"); pol_default && (nb == nullptr || std::atoi(nb) == 0))
        if (syscall(SYS_set_mempolicy, 4 /* MPOL_LOCAL */, nullptr, 0) != 0)
            std::fprintf(stderr, "saguaro ds4: set_mempolicy(MPOL_LOCAL) failed (%s): NUMA balancing still scans the engine\n",
                         std::strerror(errno));
#endif
    // cuBLAS gives the same bits run after run only with one stream active or with its workspace pinned (its notes on
    // reproducibility): the chunked prompt path's GEMMs run beside the copy and hc streams, and without this each
    // process could pick other kernels - a long prompt's logits differing from one start to the next.  Before any
    // cuBLAS handle; a setting the caller made stays
    if (std::getenv("CUBLAS_WORKSPACE_CONFIG") == nullptr) {
#if defined(_WIN32)
        _putenv_s("CUBLAS_WORKSPACE_CONFIG", ":4096:8");
#else
        setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8", 0);
#endif
    }
#if defined(_WIN32)
    // Windows sleeps in 15.6 ms ticks unless a process asks for finer ones: the CPU lane's service thread naps
    // (sleep_for 20 us) between tokens, and the device's first wait of the next token then waits out the tick.
    // SAGUARO_DS4_TIMER_MS=0: leave the system's resolution alone.
    {
        const char* v = std::getenv("SAGUARO_DS4_TIMER_MS");
        const int ms = v != nullptr ? std::atoi(v) : 1;
        if (ms > 0) timeBeginPeriod((UINT) ms);
    }
#endif
    maya::ds4::Options o;
    std::string ids_s, dump, eos, ppl;   // (eos: --eos, else the pack's eos_token_id)
    int n = 0, window = 16, suffix_draft = 3;
    int graphs_check = 0;   // (--graphs-check N: the same-state graphs check - decode N eager, restore, N replayed)
    bool spec = true;
    bool dspark_on_asked = false;   // (--dspark on given: a pack without drafter blocks is then told)
    float temp = 0.0f;   // the CLI's sampling (0: greedy)
    unsigned long long cli_seed = 1;
    bool rewind_check = false;
    bool serve_mode = false, multi_check = false, yield_check = false, parts_check = false, marks_check = false, describe = false, dspark_set = false;
    std::string prof_run, prof_out, spec_eval_path;
    int sampler_n = 0;
    std::string images, enc_rgb, enc_out;
    int enc_w = 0, enc_h = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        // a number that really is one, in [lo, hi]: atof("abc") is 0, and 0 means "the file's own scale" - a typo (or
        // a 1e-50 that rounds to float 0) must not quietly become a default-strength run
        auto num = [&](const char* what, double lo, double hi, bool whole) -> double {
            const std::string v = val(what);
            char* end = nullptr;
            const double d = std::strtod(v.c_str(), &end);
            if (v.empty() || end == v.c_str() || *end != '\0' || !(d >= lo && d <= hi) || (whole && std::trunc(d) != d)) {
                std::fprintf(stderr, "%s needs a %s from %g to %g, not \"%s\"\n", what, whole ? "whole number" : "number",
                             lo, hi, v.c_str());
                std::exit(2);
            }
            return d;
        };
        if (a == "--pack") o.pack = val("--pack");
        else if (a == "--gpus") {
            for (int g : parse_ids(val("--gpus"))) o.gpus.push_back(g);
        } else if (a == "--max-context") o.max_context = std::atoll(val("--max-context").c_str());
        else if (a == "--reserve-mib") o.reserve_mib = std::atoll(val("--reserve-mib").c_str()), o.reserve_given = true;
        else if (a == "--vram-experts") o.vram_experts = std::atof(val("--vram-experts").c_str());
        else if (a == "--cpu-threads") o.cpu_threads = std::atoi(val("--cpu-threads").c_str());
        else if (a == "--expert-profile") o.profile = val("--expert-profile");
        else if (a == "--eos") eos = val("--eos");
        else if (a == "--no-expert-cache") o.expert_cache = false;
        else if (a == "--dspark") {
            const std::string v = val("--dspark");
            spec = v != "off";
            o.dspark = v != "none";   // none: not even loaded
            dspark_on_asked = v == "on";
            dspark_set = true;
        } else if (a == "--dspark-conf") o.dspark_conf = (float) std::atof(val("--dspark-conf").c_str());
        else if (a == "--suffix-draft") suffix_draft = std::max(0, std::atoi(val("--suffix-draft").c_str()));
        else if (a == "--tp") o.tp = std::max(1, std::atoi(val("--tp").c_str()));
        else if (a == "--prefill-chunk") o.prefill_chunk = std::max(0, std::atoi(val("--prefill-chunk").c_str()));
        else if (a == "--threads") o.threads = val("--threads") != "off";
        else if (a == "--vision") o.vision = val("--vision") != "off";
        else if (a == "--mmap-experts") {
            const std::string v = val("--mmap-experts");
            o.mmap_experts = v == "on" ? 1 : v == "off" ? 0 : -1;
        } else if (a == "--ssd-cache") {   // (the RAM expert store: GB, auto - the free RAM less 12 GB - or off)
            const std::string v = val("--ssd-cache");
            char* end = nullptr;
            const double gb = std::strtod(v.c_str(), &end);
            if (v == "auto") o.ssd_cache_gb = -1.0;
            else if (v == "off") o.ssd_cache_gb = 0.0;
            else if (!v.empty() && end != v.c_str() && *end == '\0' && gb >= 0.0 && gb <= 1e6) o.ssd_cache_gb = gb;
            else {
                std::fprintf(stderr, "--ssd-cache needs a size in GB, auto or off, not \"%s\"\n", v.c_str());
                return 2;
            }
        } else if (a == "--ssd-policy") {
            const std::string v = val("--ssd-policy");
            if (v != "lru" && v != "lfu") {
                std::fprintf(stderr, "--ssd-policy needs lru or lfu, not \"%s\"\n", v.c_str());
                return 2;
            }
            o.ssd_policy = v == "lfu" ? 1 : 0;
        } else if (a == "--experts") o.experts = std::max(1, std::atoi(val("--experts").c_str()));
        else if (a == "--images") images = val("--images");
        else if (a == "--encode-image") enc_rgb = val("--encode-image");
        else if (a == "--dump-image") enc_out = val("--dump-image");
        else if (a == "--size") {
            const std::string v = val("--size");
            enc_w = std::atoi(v.c_str());
            enc_h = v.find('x') != std::string::npos ? std::atoi(v.c_str() + v.find('x') + 1) : 0;
        }
        else if (a == "--temperature") temp = (float) std::atof(val("--temperature").c_str());
        else if (a == "--seed") cli_seed = std::strtoull(val("--seed").c_str(), nullptr, 10);
        else if (a == "--verbose" || a == "-v") o.verbose = true;
        else if (a == "--version") {
            maya::platform::protocol_printf("saguaro-ds4 %s (build %s)\n", MAYA_RELEASE, MAYA_BUILD_ID);
            return 0;
        }
        else if (a == "--ids") {   // (@FILE: the ids from a file - a long prompt's are more than one argument may hold)
            ids_s = val("--ids");
            if (!ids_s.empty() && ids_s[0] == '@') {
                std::ifstream f(ids_s.substr(1));
                if (!f) {
                    std::fprintf(stderr, "--ids: cannot read %s\n", ids_s.c_str() + 1);
                    return 2;
                }
                ids_s.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
            }
        }
        else if (a == "--n") n = std::atoi(val("--n").c_str());
        else if (a == "--window") window = std::max(1, std::atoi(val("--window").c_str()));   // (> 16: the chunked prompt path)
        else if (a == "--dump-logits") dump = val("--dump-logits");
        else if (a == "--graphs-check") graphs_check = std::max(1, std::atoi(val("--graphs-check").c_str()));
        else if (a == "--ppl") ppl = val("--ppl");
        else if (a == "--ablate") o.ablate = val("--ablate");
        else if (a == "--ablate-layer") o.ablate_layer = (int) num("--ablate-layer", 1, 4096, true);
        else if (a == "--ablate-scale") o.ablate_scale = (float) num("--ablate-scale", 1e-6, 1e6, false);
        else if (a == "--serve") serve_mode = true;
        else if (a == "--parallel") o.seqs = (int) num("--parallel", 1, 8, true);   // (--serve: conversations at once)
        else if (a == "--multi-check") multi_check = true;   // (tests: --parallel's rows against each alone)
        else if (a == "--parts-check") parts_check = true;   // (tests: a prompt in parts against one call)
        else if (a == "--yield-check") yield_check = true;   // (tests: a read paused between layers against it alone)
        else if (a == "--marks-check") marks_check = true;   // (tests: restore points kept in one read, or stopping at each)
        else if (a == "--rewind-check") rewind_check = true;   // (tests: rewind(p) against a read to p)
        else if (a == "--pack-info") describe = true;
        else if (a == "--profile-run") prof_run = val("--profile-run");
        else if (a == "--profile-out") prof_out = val("--profile-out");
        else if (a == "--profile-readonly") o.profile_readonly = true;
        else if (a == "--spec-eval") spec_eval_path = val("--spec-eval");
        else if (a == "--sampler-test") sampler_n = (int) num("--sampler-test", 50, 1e6, true);
        else if (a == "--layer-split") (void) val("--layer-split");   // the server's (this engine balances its own split)
        else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (o.verbose) std::fprintf(stderr, "saguaro ds4: build %s (Saguaro %s)\n", MAYA_BUILD_ID, MAYA_RELEASE);
    if (describe) {   // the pack's description alone, before anything that would touch a GPU
        if (o.pack.empty()) {
            usage();
            return 2;
        }
        return maya::ds4::pack_info(o.pack, o.profile, kernel_types(), stdout);
    }
    if (marks_check && ids_s.empty()) {
        std::fprintf(stderr, "--marks-check needs --ids (a prompt of two chunks or more)\n");
        return 2;
    }
    if (parts_check && ids_s.empty()) {
        std::fprintf(stderr, "--parts-check needs --ids (a prompt of two chunks or more)\n");
        return 2;
    }
    if (yield_check && (o.seqs < 2 || ids_s.empty())) {
        std::fprintf(stderr, "--yield-check needs --parallel 2..8, --ids (a prompt of a chunk or more) and DS4_LAYER_YIELD\n");
        return 2;
    }
    if (multi_check && (o.seqs < 2 || ids_s.empty())) {
        std::fprintf(stderr, "--multi-check needs --parallel 2..8 and --ids\n");
        return 2;
    }
    if (sampler_n > 0 && ids_s.empty()) {
        std::fprintf(stderr, "--sampler-test needs --ids (a prompt whose next tokens are open)\n");
        return 2;
    }
    if (o.pack.empty() || (!serve_mode && ids_s.empty() && enc_rgb.empty() && ppl.empty() && prof_run.empty() &&
                           spec_eval_path.empty())) {
        usage();
        return 2;
    }
    if (o.profile.empty()) {   // the pack's own ("none": no profile); while it has none, the shipped one is read
        o.profile = o.pack + "/expert-profile.bin";
        o.profile_seed = shipped_profile(argc > 0 ? argv[0] : "");
    }
    if (o.profile == "none") o.profile.clear();
    o.profile_out = prof_out;
    if (!prof_run.empty()) {   // (a profile run: the pack's profile read only, the run's counts to their own file)
        o.profile_readonly = true;
        if (o.profile_out.empty()) o.profile_out = prof_run + ".profile.bin";
        if (!dspark_set) o.dspark = false;   // (it never drafts: the drafter's VRAM to experts)
        suffix_draft = 0;
        // every layer routes every token, as a decode's do: the prompt skip (layers 21-39 of a long run's earlier
        // tokens left out) off unless set
        const bool skip_set = std::getenv("SAGUARO_DS4_YOCO") != nullptr || std::getenv("SAGUARO_DS4_PROMPT_SKIP") != nullptr;
        if (!skip_set) {
#if defined(_WIN32)
            _putenv_s("SAGUARO_DS4_YOCO", "0");
#else
            setenv("SAGUARO_DS4_YOCO", "0", 1);
#endif
        }
        std::fprintf(stderr, "profile-run: %s's routing counted into %s; the expert profile %s is only read%s\n",
                     prof_run.c_str(), o.profile_out.c_str(), o.profile.empty() ? "(none)" : o.profile.c_str(),
                     skip_set ? "" : "; every layer on every token (the prompt skip off)");
    }
    if (!spec_eval_path.empty() || sampler_n > 0) {   // (the drafter's tools: it loaded, no prompt lookup)
        if (!dspark_set) o.dspark = true;
        suffix_draft = 0;
    }
    if (sampler_n > 0 && std::getenv("SAGUARO_DS4_DSPARK_SAMPLE") == nullptr) {   // (drafts drawn from the drafter's q)
#if defined(_WIN32)
        _putenv_s("SAGUARO_DS4_DSPARK_SAMPLE", "1");
#else
        setenv("SAGUARO_DS4_DSPARK_SAMPLE", "1", 1);
#endif
    }
    o.vision_only = !enc_rgb.empty();
    // (--graphs-check: the expert cache holds still for the check's length - a swap landing in or between the
    //  two stretches changes the arithmetic an expert runs in (measured, TP2, eager against eager: with swaps
    //  free the two stretches of one state diverge ~3 of 8 times, with the swap rule beyond every expert's heat
    //  0 of 8) - the check compares engines, not placements.  Set here, before the engine reads the rule)
    if (graphs_check > 0) {
#if defined(_WIN32)
        _putenv_s("SAGUARO_DS4_CACHE_MARGIN", "1e9");
#else
        setenv("SAGUARO_DS4_CACHE_MARGIN", "1e9", 1);
#endif
    }
    // Prompt-only runs (--ppl - each sequence one forward, no token decoded; --profile-run - the profile read
    // and the routing counted) never decode, so their lane verdicts are not decode sessions': reading or
    // writing the shared <pack>/lane-times.txt from them could stick a "lane off" verdict onto the host's
    // later decode starts (#1561).  An explicit SAGUARO_DS4_LANE_CAL still wins.
    if ((!ppl.empty() || !prof_run.empty()) && std::getenv("SAGUARO_DS4_LANE_CAL") == nullptr) {
#if defined(_WIN32)
        _putenv_s("SAGUARO_DS4_LANE_CAL", "none");
#else
        setenv("SAGUARO_DS4_LANE_CAL", "none", 1);
#endif
    }
    // The per-architecture defaults tables (src/ds4/ds4_arch_defaults.hpp; PLAN-ds4-arch-tables.md, Brief 2
    // of ref/REPORT-ds4-qfn-ideas.md): applied before the model's load reads any switch (they are read at
    // load), and only when every visible device has the one architecture - a mixed box keeps the old
    // defaults, QFN's generate.cpp's rule for its own tables (the HIP branch tightens QFN's device-0-alone
    // call the same way: a per-arch table on a mixed box would set the wrong arch's defaults).  A setting
    // the user made wins whatever it is (the tables' apply skips what is set).  Here rather than beside the
    // env_default block at the top of main: the --pack-info / --version / --help returns above never touch a
    // GPU, and this is the first point the run is known to be one.
#if defined(MAYA_USE_HIP)
    {
        int nd = 0;
        if (cudaGetDeviceCount(&nd) == cudaSuccess && nd > 0) {
            cudaDeviceProp ad{};
            if (cudaGetDeviceProperties(&ad, 0) == cudaSuccess) {
                bool same = true;
                for (int d = 1; same && d < nd; ++d) {
                    cudaDeviceProp od{};
                    same = cudaGetDeviceProperties(&od, d) == cudaSuccess &&
                           std::strncmp(od.gcnArchName, ad.gcnArchName, 7) == 0;
                    if (!same) (void) cudaGetLastError();
                }
                if (same) maya::ds4::apply_ds4_defaults(ad.gcnArchName);
            } else {
                (void) cudaGetLastError();
            }
        } else {
            (void) cudaGetLastError();
        }
    }
#else
    {   // (QFN's generate.cpp's CUDA block, the same shape: every visible card the one compute capability)
        int nd = 0;
        if (cudaGetDeviceCount(&nd) == cudaSuccess && nd > 0) {
            int m0 = 0, n0 = 0;
            bool same = cudaDeviceGetAttribute(&m0, cudaDevAttrComputeCapabilityMajor, 0) == cudaSuccess &&
                        cudaDeviceGetAttribute(&n0, cudaDevAttrComputeCapabilityMinor, 0) == cudaSuccess;
            for (int d = 1; same && d < nd; ++d) {
                int m = 0, n = 0;
                same = cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                       cudaDeviceGetAttribute(&n, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess && m == m0 && n == n0;
            }
            if (same) maya::ds4::apply_ds4_defaults(m0, n0);
        }
        (void) cudaGetLastError();
    }
#endif
    maya::ds4::Model m;
    std::string err;
    o.lookup = suffix_draft > 0;   // (its verify windows' buffers, with no drafter too)
    if (maya::ds4::module_warm_on()) {   // (room kept for kernels still loaded lazily later: cuBLAS's; DS4_MODULE_WARM_MB)
        const char* v = std::getenv("SAGUARO_DS4_MODULE_WARM_MB");
        o.reserve_mib += v != nullptr ? std::max(0, std::atoi(v)) : 16;
    }
    if (!m.load(o, err)) {
        std::fprintf(stderr, "saguaro ds4: %s\n", err.c_str());
        return 1;
    }
    if (!o.vision_only) std::fprintf(stderr, "%s", m.describe().c_str());
    if (dspark_on_asked && !o.vision_only && !m.has_drafter())
        std::fprintf(stderr, "saguaro ds4: warning: --dspark on, but this pack has no DSpark drafter blocks (mtp.* tensors): "
                             "decoding with prompt lookup only (no drafter)\n");
    std::unique_ptr<Lookup> lk;   // (prompt lookup beside DSpark, or alone: one policy over every request of this run)
    if (suffix_draft > 0)
        lk = std::make_unique<Lookup>(suffix_draft, m.verify_max(), (size_t) m.max_context() + 4096);
    if (sfx_skip && lk != nullptr)
        std::fprintf(stderr, "saguaro ds4: SAGUARO_DS4_SFX_SKIP: a round whose prompt lookup holds a long reliable "
                             "match skips its DSpark draft launch (opt-in; the same tokens)\n");
    std::unique_ptr<DraftCost> dc;   // (DS4_DRAFT_COST: DSpark's window by this PC's measured cost, over the run)
    if (const char* v = saguaro_env("DS4_DRAFT_COST"); v != nullptr && std::atoi(v) != 0 && m.draft_block() > 0) {
        dc = std::make_unique<DraftCost>(m.verify_max());
        std::fprintf(stderr, "saguaro ds4: DS4_DRAFT_COST: DSpark's window by the measured cost of its rows (opt-in; the "
                             "same tokens)\n");
    } else if (saguaro_env("DS4_DRAFT_COST") != nullptr && std::atoi(saguaro_env("DS4_DRAFT_COST")) != 0)
        std::fprintf(stderr, "saguaro ds4: DS4_DRAFT_COST: no DSpark drafter loaded, nothing to size\n");
    if (serve_mode) {
        g_vram_gpus = o.gpus;
        return serve(m, eos.empty() ? m.eos() : eos, spec, o.dspark_conf, o.pack, lk.get(), dc.get());
    }
    if (!prof_run.empty()) return profile_run(m, prof_run, o.profile_out);
    if (!spec_eval_path.empty()) return spec_eval(m, spec_eval_path, n > 0 ? n : 256, temp, cli_seed);
    if (sampler_n > 0) {
        if (!ids_s.empty() && ids_s[0] == '@') {   // (--ids @FILE, as the CLI's run takes it)
            std::ifstream f(ids_s.substr(1));
            ids_s.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        }
        return sampler_test(m, parse_ids(ids_s), sampler_n, cli_seed);
    }
    if (multi_check) return check_multi(m, parse_ids(ids_s), std::max(2, n));
    if (parts_check) return check_parts(m, parse_ids(ids_s), std::max(2, n));
    if (yield_check) return check_yield(m, parse_ids(ids_s), std::max(2, n));
    if (marks_check) return check_marks(m, parse_ids(ids_s), std::max(2, n));
    if (rewind_check) return check_rewind(m, parse_ids(ids_s), std::max(2, n));
    if (!ppl.empty()) {   // --ppl FILE: a line a sequence of ids (BOS + text), each in one forward, tokens 2.. scored
        std::ifstream in(ppl);
        std::string line;
        double nll = 0.0;
        long long scored = 0;
        int k = 0;
        std::vector<float> lg;
        const int V = m.vocab();
        while (std::getline(in, line)) {
            const std::vector<int> seq = parse_ids(line);
            if (seq.size() < 2) continue;
            m.reset();
            if (!m.feed(seq.data(), (int) seq.size(), (int) seq.size(), err) || !m.logits(lg) ||
                lg.size() < (seq.size() - 1) * (size_t) V) {
                std::fprintf(stderr, "saguaro ds4: sequence %d: %s\n", k, err.empty() ? "no logits" : err.c_str());
                return 1;
            }
            double s_nll = 0.0;
            for (size_t i = 0; i + 1 < seq.size(); ++i) {   // row i: the next token's log-probability
                const float* r = lg.data() + i * (size_t) V;
                float mx = r[0];
                for (int v = 1; v < V; ++v) mx = std::max(mx, r[v]);
                double z = 0.0;
                for (int v = 0; v < V; ++v) z += std::exp((double) (r[v] - mx));
                s_nll += (double) mx + std::log(z) - (double) r[seq[i + 1]];
            }
            nll += s_nll;
            scored += (long long) seq.size() - 1;
            std::fprintf(stderr, "ppl: sequence %d, %zu tokens: %.4f\n", k++, seq.size(), std::exp(s_nll / (double) (seq.size() - 1)));
        }
        maya::platform::protocol_printf("perplexity %.4f over %lld tokens of %d sequences\n", scored ? std::exp(nll / (double) scored) : 0.0,
                    scored, k);
        return 0;
    }

    if (!enc_rgb.empty()) {   // the vision tower alone: a picture's span rows (BF16 [rows][dim]) into --dump-image
        std::vector<uint8_t> px((size_t) std::max(0, enc_w) * std::max(0, enc_h) * 3);
        std::FILE* f = std::fopen(enc_rgb.c_str(), "rb");
        const bool got = f != nullptr && !px.empty() && std::fread(px.data(), 1, px.size(), f) == px.size();
        if (f != nullptr) std::fclose(f);
        if (!got) {
            std::fprintf(stderr, "saguaro ds4: %s: expected %d x %d RGB bytes (--size WxH)\n", enc_rgb.c_str(), enc_w, enc_h);
            return 1;
        }
        std::vector<uint16_t> span;
        for (int k = 0; k < 2; ++k) {   // (the second: warm)
            const double te = now_ms();
            if (!m.encode_image(px.data(), enc_w, enc_h, span, err)) {
                std::fprintf(stderr, "saguaro ds4: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "vision: %d x %d pixels -> a span of %zu rows in %.0f ms\n", enc_w, enc_h,
                         span.size() / (size_t) m.dim(), now_ms() - te);
        }
        std::FILE* o2 = enc_out.empty() ? nullptr : std::fopen(enc_out.c_str(), "wb");
        if (o2 != nullptr) {
            std::fwrite(span.data(), 2, span.size(), o2);
            std::fclose(o2);
        }
        return 0;
    }
    if (!ids_s.empty() && ids_s[0] == '@') {   // --ids @FILE: the ids from a file (a long prompt passes no argv limit)
        std::FILE* f = std::fopen(ids_s.c_str() + 1, "rb");
        if (f == nullptr) {
            std::fprintf(stderr, "saguaro ds4: cannot open %s\n", ids_s.c_str() + 1);
            return 1;
        }
        std::string all;
        char buf[1 << 16];
        for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) all.append(buf, n);
        std::fclose(f);
        ids_s = all;
    }
    const std::vector<int> ids = parse_ids(ids_s);
    if (!images.empty()) {   // --images: a GENI file's pictures, for the prompt's spans
        std::vector<Pic> pics;
        if (!read_pics(images, pics, err)) {
            std::fprintf(stderr, "saguaro ds4: %s\n", err.c_str());
            return 1;
        }
        std::vector<maya::ds4::Image> imgs;
        for (const Pic& q : pics) {
            auto rows = std::make_shared<std::vector<uint16_t>>();
            const double te = now_ms();
            if (!m.encode_image(q.rgb.data(), q.width, q.height, *rows, err)) {
                std::fprintf(stderr, "saguaro ds4: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "picture at %lld: %d x %d pixels, %zu tokens, %.0f ms\n", (long long) q.start, q.width,
                         q.height, rows->size() / (size_t) m.dim(), now_ms() - te);
            imgs.push_back({q.start, rows});
        }
        m.set_images(std::move(imgs));
    }
    // DS4_BENCH_REPEAT=N: the prompt and the decode N times, the state reset between them and the expert cache kept
    // (the later passes measure a warmed cache, as a server's requests run)
    const int reps = std::max(1, std::getenv("SAGUARO_DS4_BENCH_REPEAT") ? std::atoi(std::getenv("SAGUARO_DS4_BENCH_REPEAT")) : 1);
    for (int rep = 0; rep < reps; ++rep) {
    if (rep > 0) {
        m.reset();
        std::fprintf(stderr, "pass %d of %d\n", rep + 1, reps);
    }
    // (repeated: each pass's logits to a file of its own, <dump>.<pass> - a run's determinism, one load)
    const std::string dpath = reps > 1 ? dump + "." + std::to_string(rep) : dump;
    std::FILE* df = dump.empty() ? nullptr : std::fopen(dpath.c_str(), "wb");
    std::vector<float> lg;
    m.begin_request();
    // DS4_PROFILE_PROMPT: the prompt alone in the capture (nsys --capture-range=cudaProfilerApi), the last pass
    const bool prof_prompt = std::getenv("SAGUARO_DS4_PROFILE_PROMPT") != nullptr && rep == reps - 1;
    const maya::ds4::Stats sp = m.stats();
    if (prof_prompt) cudaProfilerStart();
    const double t0 = now_ms();
    for (size_t a = 0; a < ids.size();) {
        const int T = (int) std::min<size_t>((size_t) window, ids.size() - a);
        const bool last = a + (size_t) T == ids.size();
        if (!m.feed(ids.data() + a, T, df != nullptr ? T : (last ? 1 : 0), err)) {
            std::fprintf(stderr, "saguaro ds4: %s\n", err.c_str());
            return 1;
        }
        if (df != nullptr && m.logits(lg)) std::fwrite(lg.data(), 4, lg.size(), df);
        a += (size_t) T;
    }
    m.set_images({});
    const double t1 = now_ms();
    if (prof_prompt) cudaProfilerStop();
    std::fprintf(stderr, "prompt: %zu tokens in %.0f ms (%.2f tok/s, windows of %d)\n", ids.size(), t1 - t0,
                 1000.0 * (double) ids.size() / (t1 - t0), window);
    if (const char* dl = std::getenv("SAGUARO_DS4_DUMP_LAST")) {   // the prompt's last row of logits, <file>.<pass>
        std::vector<float> ll;
        std::FILE* f = m.logits(ll) ? std::fopen((std::string(dl) + "." + std::to_string(rep)).c_str(), "wb") : nullptr;
        if (f != nullptr) {
            const size_t V = (size_t) m.vocab();
            std::fwrite(ll.data() + ll.size() - V, 4, V, f);
            std::fclose(f);
        }
    }
    const maya::ds4::Stats s0 = m.stats();
    if (s0.eg_rows > 0)
        std::fprintf(stderr, "prompt's Engram rows: %lld, %.1f%% without a read (repeats and the row cache), %lld read\n",
                     (long long) s0.eg_rows, 100.0 * (double) s0.eg_hits / (double) s0.eg_rows, (long long) s0.eg_reads);
    const long long io0 = io_read_bytes();
    std::fprintf(stderr, "prompt's host time: layers %.0f ms, head wait %.0f, Engram waits %.0f, CPU lane %.0f\n",
                 s0.layer_ms - sp.layer_ms, s0.head_ms - sp.head_ms, s0.engram_ms - sp.engram_ms, s0.cpu_ms - sp.cpu_ms);
    if (graphs_check > 0) {
        // (--graphs-check N, the same-state graphs check: this base's prompt path is not deterministic across runs
        // - measured, eager against eager, the FP16 GEMM experts of a multi-row prompt - so a replay is proven
        // against a reference decoded from the very state it starts from: N greedy steps eager, the state
        // slot_load'ed back, the same N steps with the graphs on, the two token streams one.  With
        // SAGUARO_DS4_GRAPHS unset the second stretch runs eager too, and the check proves only itself; the first
        // divergence, if any, says where)
        std::vector<uint8_t> slot;
        std::string cerr_;
        // the expert cache settles first: its swaps move experts between the lane and the GPU as the heat builds,
        // and a stretch whose cache moves under it compares placements, not engines - the warmup runs the check's
        // own length once, discarded and eager, before the state is taken (so the replayed stretch captures its
        // buckets fresh, too)
        m.graphs_arm(false);
        int wtok = -1;
        for (int i = 0; i < graphs_check; ++i) {
            if (wtok < 0) wtok = m.sample(0.0f, 1.0f, 1, 0.0f, cli_seed, 0);
            if (wtok < 0 || !m.step(wtok, true, cerr_)) {
                std::fprintf(stderr, "saguaro ds4: graphs check: the warmup failed: %s\n", cerr_.c_str());
                return 1;
            }
            wtok = m.sample(0.0f, 1.0f, 1, 0.0f, cli_seed, 0);
            if (wtok < 0) return 1;
        }
        const int64_t spos = m.pos();
        if (m.slot_save(slot, cerr_) == 0) {
            std::fprintf(stderr, "saguaro ds4: graphs check: the state would not save: %s\n", cerr_.c_str());
            return 1;
        }
        // the state's own next token: the logits of its last position, taken now (a slot restores the conversation,
        // not the logits buffer - sampling it after the load would read whatever the stretch before left there, and
        // the two stretches would compare that staleness, not the engines).  Greedy's own rule, the largest score
        // then the lowest index
        std::vector<float> lg;
        int tok0 = -1;
        if (m.logits(lg)) {
            float best = -1e30f;
            for (size_t i = 0; i < lg.size(); ++i)
                if (lg[i] > best) {
                    best = lg[i];
                    tok0 = (int) i;
                }
        }
        if (tok0 < 0) {
            std::fprintf(stderr, "saguaro ds4: graphs check: the state's logits would not read\n");
            return 1;
        }
        unsigned long long sc = 0;
        auto stretch = [&](std::vector<int>& toks_out) {
            // the decode loop the run itself runs - the prompt lookup's rounds with their verify windows (a
            // T=3 window's every replay), the resting steps (a T=1 window's), one after another: both stretches
            // see the same proposals from the same state, and every kind of window the replay will ever meet
            toks_out.clear();
            int tok = tok0;   // (both stretches start from the state's own next token, not a sample)
            if (tok < 0) return false;
            std::vector<int> got;
            for (;;) {
                toks_out.push_back(tok);
                if (tok == 1 || (int) toks_out.size() >= graphs_check) break;
                if (got.empty()) {
                    int off = 0, acc = 0;
                    if (!round(m, tok, graphs_check - (int) toks_out.size(), true, o.dspark_conf, 0.0f, 1.0f, 1,
                               0.0f, cli_seed, sc, got, off, acc, cerr_, -1.0f, lk.get(), nullptr)) {
                        std::fprintf(stderr, "saguaro ds4: graphs check: a round failed: %s\n", cerr_.c_str());
                        return false;
                    }
                    std::reverse(got.begin(), got.end());
                }
                tok = got.back();
                got.pop_back();
            }
            return true;
        };
        m.graphs_arm(false);
        std::vector<int> eager_toks;
        if (!stretch(eager_toks)) return 1;
        if (!m.slot_load(slot.data(), slot.size(), spos, cerr_)) {
            std::fprintf(stderr, "saguaro ds4: graphs check: the state would not load back: %s\n", cerr_.c_str());
            return 1;
        }
        m.graphs_arm(true);
        std::vector<int> replayed_toks;
        if (!stretch(replayed_toks)) return 1;
        m.graphs_arm(false);
        size_t at = 0;
        while (at < eager_toks.size() && at < replayed_toks.size() && eager_toks[at] == replayed_toks[at]) ++at;
        const bool same = at == eager_toks.size() && at == replayed_toks.size();
        std::string verdict = same ? std::string("eager and replayed identical")
                                   : "DIVERGED: first at " + std::to_string(at) + ", eager " +
                                         std::to_string(at < eager_toks.size() ? eager_toks[at] : -1) + ", replayed " +
                                         std::to_string(at < replayed_toks.size() ? replayed_toks[at] : -1);
        std::fprintf(stderr, "graphs check: %s (%zu tokens)\n", verdict.c_str(), at);
        maya::platform::protocol_printf("GC %s %zu %zu\n", same ? "IDENTICAL" : "DIVERGED", eager_toks.size(), replayed_toks.size());
    }
    const bool prof = std::getenv("SAGUARO_DS4_PROFILE") != nullptr;   // (nsys --capture-range=cudaProfilerApi: the decode alone)
    if (prof && rep == reps - 1) cudaProfilerStart();   // (the last pass)
    std::vector<int> out;
    unsigned long long counter = 0;
    long long d_off = 0, d_acc = 0, rounds = 0;
    bool cool = false;
    if (n > 0) {
        int tok = m.sample(temp, 1.0f, temp > 0 ? 64 : 1, 0.0f, cli_seed, counter++);
        std::vector<int> got;
        round_log().tag = "ids";   // (DS4_ROUND_LOG)
        if (lk) lk->start(m.tokens());
        const long long lk_w0 = lk ? lk->windows : 0, lk_o0 = lk ? lk->offered : 0, lk_a0 = lk ? lk->accepted : 0;
        for (;;) {
            if (tok < 0) {   // (a sample's CUDA error, printed by the sampler)
                std::fprintf(stderr, "saguaro ds4: the sample failed\n");
                return 1;
            }
            out.push_back(tok);
            maya::platform::protocol_printf("%d,", tok);
            if (lk) lk->sfx.append(tok);
            if (tok == 1 || (int) out.size() >= n) break;
            if (got.empty()) {
                int off = 0, acc = 0;
                const bool try_spec = spec && !cool;
                if (!round(m, tok, n - (int) out.size(), try_spec, o.dspark_conf, temp, 1.0f, temp > 0 ? 64 : 1, 0.0f,
                           cli_seed, counter, got, off, acc, err, -1.0f, lk.get(), dc.get())) {
                    std::fprintf(stderr, "saguaro ds4: %s\n", err.c_str());
                    return 1;
                }
                d_off += off;
                d_acc += acc;
                ++rounds;
                cool = try_spec && off == 0;
                std::reverse(got.begin(), got.end());
            }
            tok = got.back();
            got.pop_back();
        }
        maya::platform::protocol_printf("\n");
        if (df != nullptr && m.logits(lg)) std::fwrite(lg.data(), 4, lg.size(), df);
        if (lk && lk->windows > lk_w0)
            std::fprintf(stderr, "prompt lookup: %lld rounds, %lld of its %lld drafts kept (in the dspark line's)\n",
                         lk->windows - lk_w0, lk->accepted - lk_a0, lk->offered - lk_o0);
        if (dc != nullptr) std::fprintf(stderr, "draft cost (DS4_DRAFT_COST), ms a round by its rows: %s\n", dc->text().c_str());
    }
    if (prof && rep == reps - 1) cudaProfilerStop();
    if (spec && rounds > 0) {
        const auto& s1 = m.stats();
        const double nv = (double) std::max<int64_t>(1, s1.drafts_rounds - s0.drafts_rounds);
        std::fprintf(stderr, "dspark: %lld rounds, %lld drafts offered, %lld accepted (%.2f tokens a round); drafting "
                             "%.2f ms a round, verifying %.1f ms in all (%lld windows)\n",
                     rounds, d_off, d_acc, (double) out.size() / (double) rounds, (s1.draft_ms - s0.draft_ms) / nv,
                     s1.verify_ms - s0.verify_ms, (long long) (s1.drafts_offered > 0 ? 0 : 0));
        std::fprintf(stderr, "dspark %s\n", per_position(s0, s1).c_str());
    }
    const double t2 = now_ms();
    const auto& s = m.stats();
    const double nt = std::max<double>(1.0, (double) (s.tokens - s0.tokens));
    std::fprintf(stderr, "decode: %zu tokens in %.0f ms (%.2f tok/s); CPU lane: %lld of %lld experts, streamed to the GPU: "
                         "%lld; the cache moved %lld (%lld in all)\n", out.size(), t2 - t1,
                 out.size() > 1 ? 1000.0 * (double) (out.size() - 1) / (t2 - t1) : 0.0,
                 (long long) (s.cpu_experts - s0.cpu_experts), (long long) (s.experts - s0.experts),
                 (long long) (s.stream_experts - s0.stream_experts), (long long) (s.swaps - s0.swaps),
                 (long long) s.swaps);
    std::fprintf(stderr, "decode per token: layers %.2f ms (of it: routing waits %.2f, CPU lane %.2f, the rest host launches), "
                         "head wait %.2f, Engram reads %.2f\n",
                 (s.layer_ms - s0.layer_ms) / nt, (s.gpu_wait_ms - s0.gpu_wait_ms) / nt, (s.cpu_ms - s0.cpu_ms) / nt,
                 (s.head_ms - s0.head_ms) / nt, (s.engram_ms - s0.engram_ms) / nt);
    if (s.store_slots > 0)   // --ssd-cache
        std::fprintf(stderr, "RAM store: a token's CPU-lane experts %.2f from it, %.2f read (%.2f of them in place: no slot); "
                             "the lane waited %.2f ms a token for its reads; %lld put in from VRAM, %lld guesses (%lld "
                             "asked for, %lld dropped unread), %lld given up, %lld reads failed; %lld of %lld slots held\n",
                     (double) (s.store_hits - s0.store_hits) / nt, (double) (s.store_misses - s0.store_misses) / nt,
                     (double) (s.store_no_slot - s0.store_no_slot) / nt, (s.store_wait_ms - s0.store_wait_ms) / nt,
                     (long long) (s.store_put - s0.store_put), (long long) (s.store_guesses - s0.store_guesses),
                     (long long) (s.store_guess_used - s0.store_guess_used),
                     (long long) (s.store_cancelled - s0.store_cancelled), (long long) (s.store_evicted - s0.store_evicted),
                     (long long) (s.store_failed - s0.store_failed), (long long) s.store_held, (long long) s.store_slots);
    if (s.helper_held > 0)   // DS4_HELPER
        std::fprintf(stderr, "decode helper: %lld experts on the helper GPU (%d held), %lld on the CPU lane after it failed%s; "
                             "waits for it %.2f ms a token\n",
                     (long long) (s.helper_experts - s0.helper_experts), s.helper_held,
                     (long long) (s.helper_fallback - s0.helper_fallback), s.helper_dead ? " (it failed)" : "",
                     (s.helper_ms - s0.helper_ms) / nt);
    if (s.eg_rows > s0.eg_rows) {   // the Engram rows: how many the row cache served, the reads' time behind the layers
        const double rows = (double) (s.eg_rows - s0.eg_rows);
        std::fprintf(stderr, "Engram per token: %.0f rows, %.1f%% without a read (the row cache holds %lld of %lld), "
                             "%.1f read, the reads %.2f ms from asking to the last one (left to wait: %.2f)\n",
                     rows / nt, 100.0 * (double) (s.eg_hits - s0.eg_hits) / rows, (long long) s.eg_cached,
                     (long long) s.eg_cache_cap, (double) (s.eg_reads - s0.eg_reads) / nt, (s.eg_io_ms - s0.eg_io_ms) / nt,
                     (s.engram_ms - s0.engram_ms) / nt);
    }
    const long long io1 = io_read_bytes();
    if (io0 >= 0 && io1 >= 0)
        std::fprintf(stderr, "decode reads from the disk: %.1f MB a token\n", (double) (io1 - io0) / 1e6 / nt);
    if (s.skipped > s0.skipped)   // SAGUARO_DS4_DISK_SKIP_W
        std::fprintf(stderr, "decode left out %.1f experts a token not in RAM (%.1f%% of the routed)\n",
                     (double) (s.skipped - s0.skipped) / nt,
                     100.0 * (double) (s.skipped - s0.skipped) / std::max<double>(1.0, (double) (s.experts - s0.experts)));
    if (s.skip_on >= 0)
        std::fprintf(stderr, "DISK_SKIP auto: %s at the end, %lld switches\n", s.skip_on ? "on" : "off",
                     (long long) s.skip_switches);
    if (s.ahead_picks > s0.ahead_picks) {   // lookahead
        const double p = (double) (s.ahead_picks - s0.ahead_picks), c = (double) (s.ahead_cold - s0.ahead_cold);
        std::fprintf(stderr, "lookahead: the guesses a layer before held %.1f%% of the picks (their top k %.1f%%, two layers "
                             "before %.1f%%); file-read picks asked for early %.1f%% (%lld of %lld); %.1f experts asked "
                             "for early a token\n",
                     100.0 * (double) (s.ahead_hit - s0.ahead_hit) / p, 100.0 * (double) (s.ahead_hit_k - s0.ahead_hit_k) / p,
                     100.0 * (double) (s.ahead_hit2 - s0.ahead_hit2) / p,
                     c > 0 ? 100.0 * (double) (s.ahead_cold_hit - s0.ahead_cold_hit) / c : 0.0,
                     (long long) (s.ahead_cold_hit - s0.ahead_cold_hit), (long long) (s.ahead_cold - s0.ahead_cold),
                     (double) (s.ahead_pf - s0.ahead_pf) / nt);
        std::string rk = "lookahead: picked by the guess's rank (1 ..):";
        for (int i = 0; i < 16; ++i) {
            const long long n = (long long) (s.ahead_rank_n[i] - s0.ahead_rank_n[i]);
            if (n <= 0) break;
            char b[24];
            std::snprintf(b, sizeof b, " %.0f%%", 100.0 * (double) (s.ahead_rank_hit[i] - s0.ahead_rank_hit[i]) / (double) n);
            rk += b;
        }
        std::fprintf(stderr, "%s\n", rk.c_str());
    }
    if (s.pf_recent > s0.pf_recent) {   // SAGUARO_DS4_PREFETCH_RECENT
        std::fprintf(stderr, "recent-pick guesses: %lld handed, %lld of the picks at the layers they led were theirs\n",
                     (long long) (s.pf_recent - s0.pf_recent), (long long) (s.pf_recent_hit - s0.pf_recent_hit));
    }
    prof_line(s0, s);   // DS4_PROF
    if (df != nullptr) std::fclose(df);
    }
    m.save_profile();
    return 0;
}
