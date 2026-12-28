// src/mm3/mm3_main.cpp - maya-mm3: MiniMax-M3.1-Flash (EXL3) on NVIDIA GPUs.
//
//   maya-mm3 --pack <model>/maya-mm3 --serve [options]     Maya's engine protocol on stdin / stdout
//
// --serve speaks what serve/server.py's StrataEngine expects: INFO lines, then
// `READY <context> stop pause keepread`; per request
// `GEN <max_new> [key=value ...] <id,id,...>` answered by `PP <read> <total> <ms> <tok/s> <reused>` while the prompt
// is read, `T <id>` lines, `STAT ...` every 8 tokens and `DONE <generated> <prompt> <prompt ms> <decode ms>
// <stop|length|cancel> 0 0 <reused> <hits> <lookups>` (the decode's routed experts in VRAM / all); `STOP` ends a
// request early, `PAUSE` ends it the same way and keeps the conversation's state with what it read or wrote (the
// server's fair slices; `PAUSE keep` is its first-slice form - the slot keep sets a displaced conversation aside
// either way - and beside --parallel both take a rid: `PAUSE <rid> [keep]`), `QUIT` the engine.  A prompt that shares
// a start with the state (the last conversation) reads only the rest.
// Keys: temperature, top_p, top_k, min_p, seed, penalty_last_n / _repeat / _freq / _present,
// think_budget + think_end (a reasoning block still open after that many tokens is closed with think_end), and the
// per-request live Turbo (PLAN-turbo-live): turbo_drop=N (route top-k minus N, renormalised), turbo_skip=ssd|ram
// (leave out what the SSD / a non-VRAM read would serve) - this request's answer tokens only, absent is exact.
// With --vision on, `GENI <max_new> [keys] <file> <ids>` carries the prompt's pictures (the file: see read_pics; each
// picture's image tokens take its rows); the state is shared only where the same picture sits at the same place.
//
//   maya-mm3 --pack <model>/maya-mm3 --encode-image FILE.rgb --size WxH --dump-image OUT [--gpus N]
//
// The vision tower alone (no experts loaded): a picture's rows, F32 [tokens][hidden] (tools/mm3/vision_ref.py's).
//
//   maya-mm3 --pack <model>/maya-mm3 --ids @prompt.txt [--gen N] [--dump-logits out.bin --last N]
//            [--gpus 0,1,...] [--max-context N] [--chunk N] [--staging N] [--resident-cap N] [--reserve-gb X]
//            [--profile FILE] [--profile-out FILE] [--no-pin-pool] [--no-fast-decode]
//
// --ids: comma- or whitespace-separated token ids, or @FILE holding them.  --gen: greedy tokens after the prompt
// (their ids printed).  --dump-logits: the logits of the prompt's last --last positions (default 1), as
//   "MM3L" int32 rows, int32 vocab, int32 n_ids, int32 ids[n_ids], int32 pos[rows], float logits[rows][vocab]
// (tools/mm3/compare.py reads it beside tools/mm3/ref.py's dump).
#include <algorithm>
#include <cmath>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <fstream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include "mm3_cands.hpp"
#include "mm3_cpu.hpp"
#include "mm3_env.hpp"
#include "mm3_kernels.cuh"
#include "mm3_kv_relief.hpp"
#include "mm3_lane_plan.hpp"
#include "mm3_meta.hpp"
#include "mm3_model.hpp"
#include "mm3_os.hpp"
#include "mm3_pack.hpp"
#include "mm3_park.hpp"
#include "mm3_sample.hpp"
#include "mm3_serve_wire.hpp"
#include "mm3_slots.hpp"
#include "mm3_vision.hpp"
#include "saguaro/program/prompt_chunks.hpp"
#include "saguaro/platform/fatal_trace.hpp"
#include "saguaro/platform/protocol_out.hpp"   // (PLAN-p1-stdout-swap: the protocol fd - stdout carries only protocol lines)
#include "saguaro/program/restore.hpp"
#include "saguaro/program/bg_writer.hpp"   // (turn_save_delay_s: SAGUARO_TURN_SAVE_DELAY_S - the write-behind delay
                                        //  of a park's file write, 120 s by default)
#include "saguaro/program/exit_save.hpp"
#include "saguaro/program/session_cap.hpp"
#include "saguaro/program/stall_watch.hpp"   // (PLAN-nhs-other-engines: the batch stall detector's policy and state)
#include "saguaro/program/vram_live.hpp"
#include "saguaro/program/read_beat.hpp"
#include "saguaro/program/read_layers.hpp"
#include "saguaro/spec/draft_policy.hpp"
#include "saguaro/spec/suffix_drafter.hpp"
#if defined(_WIN32)
#include <timeapi.h>
#pragma comment(lib, "winmm.lib")
#endif

namespace {

using namespace mm3::sample;

std::vector<int> parse_ids(const std::string& a) {
    std::string src = a;
    if (!a.empty() && a[0] == '@') {
        std::ifstream f(a.substr(1));
        std::stringstream ss;
        ss << f.rdbuf();
        src = ss.str();
    }
    for (char& c : src)
        if (c == ',') c = ' ';
    std::vector<int> v;
    std::istringstream is(src);
    for (long x; is >> x;) v.push_back((int) x);
    return v;
}

std::vector<int> parse_list(const std::string& a) {
    std::vector<int> v;
    std::istringstream is(a);
    for (std::string x; std::getline(is, x, ',');)
        if (!x.empty()) v.push_back(std::atoi(x.c_str()));
    return v;
}

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// GENI's file (serve/mm3_vision.py): int32 'MMI1', int32 count, then per picture int64 start (the position of its
// first image token), int32 width, int32 height, height x width x 3 RGB bytes
struct Pic {
    long long start = 0;
    int width = 0, height = 0;
    std::vector<uint8_t> rgb;
    uint64_t hash = 0;   // (FNV-1a over its size and pixels: the state's pictures told apart)
};

bool read_pics(const std::string& path, std::vector<Pic>& v, std::string& err) {
    v.clear();
    std::ifstream f(path, std::ios::binary);
    char magic[4];
    int32_t n = 0;
    if (!f.read(magic, 4) || std::memcmp(magic, "MMI1", 4) != 0 || !f.read((char*) &n, 4) || n < 0 || n > 4096) {
        err = path + ": not a pictures file (MMI1)";
        return false;
    }
    for (int i = 0; i < n; ++i) {
        Pic q;
        int64_t st = 0;
        int32_t wh[2] = {0, 0};
        if (!f.read((char*) &st, 8) || !f.read((char*) wh, 8) || wh[0] <= 0 || wh[1] <= 0 ||
            (long long) wh[0] * wh[1] > (1LL << 26)) {
            err = path + ": picture " + std::to_string(i) + " is cut short";
            return false;
        }
        q.start = st;
        q.width = wh[0];
        q.height = wh[1];
        q.rgb.resize((size_t) wh[0] * wh[1] * 3);
        if (!f.read((char*) q.rgb.data(), (std::streamsize) q.rgb.size())) {
            err = path + ": picture " + std::to_string(i) + " is cut short";
            return false;
        }
        uint64_t h = 1469598103934665603ull;
        auto mix = [&](const uint8_t* b, size_t k) {
            for (size_t j = 0; j < k; ++j) h = (h ^ b[j]) * 1099511628211ull;
        };
        mix((const uint8_t*) wh, 8);
        mix(q.rgb.data(), q.rgb.size());
        q.hash = h;
        v.push_back(std::move(q));
    }
    return true;
}

// the pictures' spans in ids: ]<]start of image[>[, its image tokens, ]<]end of image[>[ - and no image token outside
// one; their rows for those that end at or after position `from` (the others' positions are the state's already)
bool picture_rows(mm3::Model& m, const std::vector<Pic>& pics, const std::vector<int>& ids, size_t from,
                  std::vector<mm3::Model::Image>& out, std::string& err) {
    out.clear();
    const mm3::VisionGeo* vg = m.vision();
    if (!vg) {
        err = "this engine has no vision tower (start it with --vision on), so it cannot read pictures";
        return false;
    }
    std::vector<char> covered(ids.size(), 0);
    for (size_t i = 0; i < pics.size(); ++i) {
        const Pic& q = pics[i];
        const int f = vg->factor();
        const long long n = q.width % f || q.height % f ? 0 : (long long) (q.height / f) * (q.width / f);
        if (n == 0 || (long long) q.width * q.height > vg->max_pixels) {
            err = "picture " + std::to_string(i) + ": " + std::to_string(q.width) + " x " + std::to_string(q.height) +
                  " pixels (sides multiples of " + std::to_string(f) + ", at most " + std::to_string(vg->max_pixels) +
                  " pixels)";
            return false;
        }
        if (q.start < 1 || q.start + n >= (long long) ids.size() || ids[(size_t) q.start - 1] != vg->image_start ||
            ids[(size_t) (q.start + n)] != vg->image_end) {
            err = "picture " + std::to_string(i) + "'s span (" + std::to_string(n) + " image tokens at " +
                  std::to_string(q.start) + ") is not between the prompt's start and end of image tokens";
            return false;
        }
        for (long long k = q.start; k < q.start + n; ++k) {
            if (ids[(size_t) k] != vg->image_token || covered[(size_t) k]) {
                err = "picture " + std::to_string(i) + "'s span is not a run of image tokens of its own";
                return false;
            }
            covered[(size_t) k] = 1;
        }
        if (q.start + n > (long long) from) {
            mm3::Model::Image im;
            im.start = (int) q.start;
            if (!m.encode_image(q.rgb.data(), q.width, q.height, im.rows, err)) return false;
            out.push_back(std::move(im));
        }
    }
    for (size_t k = 0; k < ids.size(); ++k)
        if (ids[k] == vg->image_token && !covered[k]) {
            err = "an image token at " + std::to_string(k) + " without its picture";
            return false;
        }
    return true;
}

// stdin's lines on a thread of their own: STOP is seen while a request runs
struct Lines {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> q;
    bool eof = false;
    std::atomic<bool> stop{false};
    std::atomic<bool> wrap{false};   // (WRAP: the server is stopping - a request still thinking closes it and answers)
    // PAUSE (the server's fair slices and priority preemptions, as GLM's, hy4_main.cpp:448's, ling_serve_wire.hpp's
    // and ds4_serve_wire.hpp's): the cut lands where a STOP lands - the read between its chunks, the answer at its
    // next token - and the state stays with it (what a read read stands in the conversation - P124j - and the answer
    // stands at the token it wrote), so these flags only say that the pause, not a plain cut, ended the request
    // (the note after its DONE), and `keep` is GLM's first-slice form: the slot keep (SAGUARO_MM3_SLOT_DIR) setting
    // a displaced conversation aside whole already is that ask, so nothing else changes (mm3_serve_wire.hpp).
    std::atomic<bool> pause_req{false}, pause_keep{false}, pause_all{false};
    std::vector<int> stops;          // (--parallel: STOP <rid> - that request alone; under mu)
    std::vector<int> pauses;         // (--parallel: PAUSE <rid> - its cut said pause; under mu)
    bool stopped(int rid) {          // (the request's STOP <rid> taken, if one came)
        std::lock_guard<std::mutex> lk(mu);
        const auto it = std::find(stops.begin(), stops.end(), rid);
        if (it == stops.end()) return false;
        stops.erase(it);
        return true;
    }
    bool paused(int rid) {           // (the request's cut was armed by a PAUSE: the note says which word ended it)
        if (pause_all.load()) return true;
        std::lock_guard<std::mutex> lk(mu);
        return std::find(pauses.begin(), pauses.end(), rid) != pauses.end();
    }
    void forget(int rid) {
        std::lock_guard<std::mutex> lk(mu);
        stops.erase(std::remove(stops.begin(), stops.end(), rid), stops.end());
        pauses.erase(std::remove(pauses.begin(), pauses.end(), rid), pauses.end());
    }
    bool try_next(std::string& out) {   // (a line if one is waiting, without waiting)
        std::lock_guard<std::mutex> lk(mu);
        if (q.empty()) return false;
        out = std::move(q.front());
        q.pop_front();
        return true;
    }
    bool ended() {
        std::lock_guard<std::mutex> lk(mu);
        return eof && q.empty();
    }
    void start() {
        std::thread([this] {
            std::string buf;
            char chunk[4096];
            for (;;) {
                const long n = mm3::os::read_stdin(chunk, sizeof chunk);
                if (n <= 0) break;
                buf.append(chunk, (size_t) n);
                for (size_t nl; (nl = buf.find('\n')) != std::string::npos;) {
                    std::string l = buf.substr(0, nl);
                    buf.erase(0, nl + 1);
                    if (!l.empty() && l.back() == '\r') l.pop_back();
                    const mm3::wire::ControlHit hit = mm3::wire::classify_control_line(l);
                    if (hit.kind == mm3::wire::Control::Stop) {
                        if (hit.all) {
                            stop.store(true);
                        } else {
                            std::lock_guard<std::mutex> lk(mu);   // (--parallel: one request's)
                            if (stops.size() >= 256) stops.erase(stops.begin());   // (stale: requests already ended)
                            const int rid = (int) hit.rid;   // (the reader's old rule for a text tail: 0)
                            if (rid >= 0) stops.push_back(rid);
                        }
                        continue;
                    }
                    if (hit.kind == mm3::wire::Control::Wrap) {
                        wrap.store(true);
                        continue;
                    }
                    if (hit.kind == mm3::wire::Control::Pause) {
                        pause_keep.store(hit.keep);
                        pause_req.store(true);
                        std::lock_guard<std::mutex> lk(mu);
                        if (hit.all) {
                            pause_all.store(true);
                            stop.store(true);   // (the same cut for all: the read's chunk gate and the decode's checks)
                        } else {
                            if (pauses.size() >= 256) pauses.erase(pauses.begin());   // (stale, as the stops above)
                            const int rid = (int) hit.rid;
                            if (rid >= 0) {
                                if (stops.size() >= 256) stops.erase(stops.begin());
                                stops.push_back(rid);   // (the cut lands through the stop flags a STOP arms)
                                pauses.push_back(rid);  // (... and the note of where it stands says pause)
                            }
                        }
                        continue;
                    }
                    std::lock_guard<std::mutex> lk(mu);
                    q.push_back(std::move(l));
                    cv.notify_one();
                }
            }
            std::lock_guard<std::mutex> lk(mu);
            eof = true;
            cv.notify_one();
        }).detach();
    }
    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return !q.empty() || eof; });
        if (q.empty()) return false;
        out = std::move(q.front());
        q.pop_front();
        return true;
    }
};

bool parse_gen(const std::string& line, Req& r) {
    const bool geni = line.rfind("GENI ", 0) == 0;
    std::istringstream is(line.substr(geni ? 5 : 4));
    if (!(is >> r.max_new)) return false;
    for (std::string tok; is >> tok;) {
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) {
            if (geni && r.file.empty()) {
                r.file = tok;
                continue;
            }
            r.ids = parse_ids(tok);
            break;
        }
        const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
        if (k == "temperature") r.temperature = std::strtof(v.c_str(), nullptr);
        else if (k == "top_p") r.top_p = std::strtof(v.c_str(), nullptr);
        else if (k == "top_k") r.top_k = std::atoi(v.c_str());
        else if (k == "min_p") r.min_p = std::strtof(v.c_str(), nullptr);
        else if (k == "seed") r.seed = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "penalty_last_n") r.pen_n = std::atoi(v.c_str());
        else if (k == "penalty_repeat") r.pen_repeat = std::strtof(v.c_str(), nullptr);
        else if (k == "penalty_freq") r.pen_freq = std::strtof(v.c_str(), nullptr);
        else if (k == "penalty_present") r.pen_present = std::strtof(v.c_str(), nullptr);
        else if (k == "think_budget") r.think_budget = std::atoll(v.c_str());
        else if (k == "think_end") r.think_end = std::atoi(v.c_str());
        else if (k == "spec") r.spec = std::atoi(v.c_str()) != 0;
        else if (k == "dspark_conf" || k == "spec_min_p") r.conf = std::strtof(v.c_str(), nullptr);
        else if (k == "suffix_draft") r.lookup = std::atoi(v.c_str()) != 0;
        else if (k == "lookup_trust") r.trust = std::atoi(v.c_str()) != 0;
        else if (k == "rid") r.rid = std::atoi(v.c_str());
        else if (k == "ablate") r.ablate = std::atoi(v.c_str()) != 0;
        else if (k == "turbo_drop") r.turbo_drop = std::atoi(v.c_str());   // PLAN-turbo-live (serve/turbo_live.py)
        else if (k == "turbo_skip") r.turbo_skip = v == "ram" ? 2 : v == "ssd" ? 1 : 0;
        // (keys this engine does not use are taken and ignored)
    }
    return !r.ids.empty();
}

// --serve's first lines: the load's notes, the Monitor's GPU map, the INFO facts (READY follows)
void serve_header(mm3::Model& m, bool spec_on, const std::string& kv_fmt) {
    for (const std::string& l : m.info_lines()) maya::platform::protocol_printf("NOTE %s\n", l.c_str());
    for (const std::string& l : m.vram_lines()) maya::platform::protocol_printf("%s\n", l.c_str());   // (the Monitor's GPU map)
    // PLAN-vram-live: SAGUARO_MM3_ELASTIC maps a conversation's index keys as it grows and the coldest resident
    // experts give their slots (ctx_take) and take them back (ctx_give), and a prompt's read borrows gather slots -
    // the Monitor's map follows: a card whose bookkeeping moved re-prints its VRAM lines (dirty a card at most every
    // SAGUARO_VRAM_REPORT_S s, every card every 60 s; saguaro/program/vram_live.hpp). The first print is seconds away,
    // READY is already out; the beat thread is outside every request's path.
    if (maya::program::vram_report_s() > 0) {
        static maya::program::VramLive vram_live;   // (the beat thread below owns it for the process)
        maya::program::VramLive::beat([&m] {
            vram_live.tick(m.vram_live_fp(), [&](size_t) {   // (the device is asked only on a print round)
                for (const std::string& l : m.vram_lines_live()) maya::platform::protocol_printf("%s\n", l.c_str());
            });
        });
    }
    const auto& st0 = m.stats();
    maya::platform::protocol_printf("INFO engine=mm3 engine_kind=mm3 model=MiniMax-M3.1-Flash experts_vram=%ld experts=%ld "
                "expert_slots=%ld ram_slots=%ld dspark=%d kv=%s cpu_threads=%d cpu_experts=%ld ctx=%d", st0.resident,
                st0.experts, st0.resident, st0.pooled, m.draft_block() > 0 && spec_on ? 1 : 0, kv_fmt.c_str(),
                st0.cpu_threads, st0.experts - st0.resident, m.max_ctx());
    if (st0.kv_ring > 0) maya::platform::protocol_printf(" kv_resident=%d", st0.kv_ring);   // (KV streaming: a layer's positions in VRAM)
    // the engine's own K/V bytes of a position (every layer, the formats in use), and the pinned host K/V streaming holds
    maya::platform::protocol_printf(" kv_bytes_token=%lld", st0.kv_pos_bytes);
    if (st0.kv_ring > 0) maya::platform::protocol_printf(" kv_ram_bytes=%lld", st0.kv_host_bytes);
    maya::platform::protocol_printf("\n");
    // the same facts in the engine log (stderr) - the lines above reach the server only - for --report and a look at
    // where the model went, as the run without --serve prints them
    std::fprintf(stderr, "saguaro mm3: loaded in %.1f s, %ld of %ld experts in VRAM, %.1f GB pinned pool\n", st0.load_s,
                 st0.resident, st0.experts, st0.pinned_gb);
    for (const std::string& l : m.info_lines()) std::fprintf(stderr, "saguaro mm3: %s\n", l.c_str());
    for (const std::string& l : m.vram_lines()) std::fprintf(stderr, "saguaro mm3: %s\n", l.c_str());
    if (m.ablate_loaded())   // (--ablate: GEN ablate=0|1 turns its projection off / on for the request)
        maya::platform::protocol_printf("INFO ablate=1 ablate_default=%d\n", m.ablating() ? 1 : 0);
    if (!m.vision()) maya::platform::protocol_printf("INFO vision=off\n");   // (no tower: the server answers text only)
    if (const mm3::VisionGeo* vg = m.vision())   // (serve/mm3_vision.py's Geometry.from_info)
        maya::platform::protocol_printf("INFO vision=mm3 image_token=%d image_start=%d image_end=%d vision_patch=%d vision_merge=%d "
                    "vision_max_pixels=%d vision_min_pixels=%d\n", vg->image_token, vg->image_start, vg->image_end,
                    vg->patch, vg->merge, vg->max_pixels, vg->min_pixels);
    // (#1026: a start that came out short of its VRAM reserve - the server starts the engine once more, which keeps
    //  what this one measured free beside it)
    if (const int short_mib = m.late_check(true); short_mib > 0) maya::platform::protocol_printf("INFO reserve_short=%d\n", short_mib);
}

// Prompt lookup (--suffix-draft N, maya-ds4's): the suffix drafter (saguaro/spec/suffix_drafter.hpp) proposes the tokens
// that followed an earlier repeat of the context - a file edit, a tool call's arguments, quoted text - and a round
// whose proposal starts with DSpark's first draft verifies the lookup's tokens instead where the draft policy
// (saguaro/spec/draft_policy.hpp) expects more committed tokens a millisecond from them, from this PC's round times by
// window size and the lookup drafts' acceptance, both measured as it decodes; a lookup window may run past DSpark's
// block, up to 16 tokens (the decode window's most).  A proposal the policy trusts (a long match whose windows measured
// hold) is verified alone, the draft not made that round (the draft's context comes from the target's forwards, so it
// stays current; the round's time counts with the draft's measured time added, so the policy keeps comparing rounds
// that drafted).  Without DSpark (off, or a request's spec=0) the lookup's windows are weighed against a plain step.
// The drafts are verified as DSpark's are (greedy: the target's argmax; sampling: kept with the target's probability
// of the draft, else drawn without it), so every token is still the target's own.  Not beside MM3_SAMPLED_DRAFTS (its
// drafts' distributions).  N: the shortest match proposed from (3); 0: off.  A request's suffix_draft=0|1 key turns
// it off / on for that request (on: with N 3 when the engine started with it off).  SAGUARO_MM3_LOOKUP_TRUST=0 (a
// request's lookup_trust=0|1 over it): no trusted rounds, every round with DSpark drafts first.
struct Lookup {
    static constexpr int kMaxT = 16;   // (the decode window's tokens at most: kWin in mm3_model.cu / mm3_tp.cu)
    maya::spec::SuffixDrafter sfx;
    maya::spec::DraftPolicy policy;   // (over the engine's life: the round times are this PC's)
    std::vector<int32_t> buf;
    long long windows = 0, offered = 0, accepted = 0, trusted = 0;   // the lookup's rounds (trusted: no draft), drafts
    double draft_ms = 0.0;                                           // a draft's time (EMA)
    int t_mtp = 1;                                                   // the last drafted window's tokens
    Lookup(int min_match, size_t cap) : sfx(min_match, 64, cap), policy(kMaxT), buf((size_t) kMaxT) {}
};

// ---- saved conversations (SAGUARO_MM3_SLOT_DIR, every conversation the engine runs - streamed or resident, solo or
// --parallel; Model::state_ok / mm3_state_gate.hpp): the conversation in a cache is written to the folder when a
// request that does not continue it would drop it (it is at least SAGUARO_MM3_SLOT_MIN tokens, 1024) and when the
// engine ends (QUIT: the server's unload), and a request whose prompt continues a saved one (all of its tokens, more
// than the cache shares with the request) reads it back instead of reading those tokens again - across model swaps
// and restarts.  A conversation: conv-<hash>.bin (Model::state_save) and .meta (this model's identity, the tokens),
// written under temporary names first; a newer save of a conversation removes its older, shorter ones.  The
// streamed and the resident layout write the same bytes, so a conversation saved by --kv-streaming continues after a
// start that runs it in VRAM (and under --parallel, where every conversation has its own cache, saved and read back
// into the sequence that takes it).  The folder's real use is kept under SAGUARO_MM3_SLOT_GB (auto by default: the
// disk decides - the folder's use plus the free space less the 16 GB floor; a number still caps, 0 is off) and the
// disk's 16 GB floor, room made before each save, least recently used first out (session_cap.hpp);
// older than SAGUARO_MM3_SLOT_DAYS (7) days: removed at start.  Conversations with pictures are not
// saved.
struct SlotStore {
    struct Slot {
        std::string bin;
        std::vector<int> toks;
        uint64_t bytes = 0;
    };
    std::filesystem::path dir;
    mm3::MetaFmt fmt;   // (the .meta's bytes for this model's identity, and where its tokens are: mm3_meta.hpp)
    std::vector<Slot> slots;
    size_t min_tokens = 1024;
    uint64_t cap = 64ull << 30;
    bool on = false;
    maya::session_cap::Folder folder;   // (the cap on the folder's real use, the disk's floor: session_cap.hpp)
    maya::session_cap::Rate rate;       // (bytes a token of the last save: the room made before the next one)
    // ---- S7: a conversation set aside off the serve thread (parity item 11, mm3_park.hpp).  A park copies the
    // cache into a block of the pool (sized once, out of the engine's RAM budget, reused park after park) and
    // writes its files on the park worker, while the serve loop goes on decoding the others; the conversation is
    // "parking" until its copy lands, which is all a request that comes back to that cache waits for - the file
    // itself keeps being written behind.  A park the pool cannot hold is written inline as before.
    struct Park {
        long long key = -1;   // (this park's own id)
        long long cache = -1; // (the cache it was copied from: 0 solo, the sequence's number under --parallel)
        long lease = -1;      // (its pool block: the state's image, then the .meta's bytes)
        int job = -1;         // (Model::park_begin's id)
        std::string bin, meta;
        size_t n = 0;
        size_t img = 0;       // (the state image's bytes at the block's start)
        size_t toks_off = 0;  // (... and where its tokens are, inside the .meta's bytes staged after it)
        uint64_t bytes = 0;   // (the .bin's size, once it is written)
        double t0 = 0, secs = 0;
        std::string err;
        const int* toks(const mm3::ParkPool& pool) const {   // (the tokens parked with the state)
            return (const int*) (pool.at(lease) + toks_off);
        }
    };
    mm3::ParkPool pool;
    std::map<long long, std::unique_ptr<Park>> parks;   // (parking and finished-until-reaped, by key)
    // (declared after pool and parks on purpose: members destruct in reverse, and ~ParkQueue joins its threads,
    //  whose drained jobs hold a raw Park* and use the pool - both must still be alive when it runs, in case an
    //  exception or a future early return skips finish() and the drain happens here instead of there)
    mm3::ParkQueue queue;
    long long park_next = 1;
    bool park_on = false;
    // saved conversations' disk reads off the serve thread (saguaro/program/restore.hpp, QFN's SessionDir read
    // ported): a request waits for its own read, the others go on; state_load's copy stays on the serve thread
    maya::restore::Restores restores;
    static uint64_t fnv(const std::vector<int>& t) {
        uint64_t h = 1469598103934665603ull;
        for (int x : t) {
            h ^= (uint32_t) x;
            h *= 1099511628211ull;
        }
        return h;
    }
    static void note(const std::string& m) {
        std::fprintf(stderr, "mm3 sessions: %s\n", m.c_str());
        maya::platform::protocol_printf("NOTE sessions: %s\n", m.c_str());
    }
    void open(const std::string& d, const std::string& id) {
        namespace fs = std::filesystem;
        fmt = mm3::MetaFmt(id);
        dir = d;
        if (const char* v = ::mm3::env("MM3_SLOT_MIN")) min_tokens = (size_t) std::max(1, std::atoi(v));
        cap = maya::session_cap::cap_setting(::mm3::env("MM3_SLOT_GB"), 0);   // (auto: the disk decides, a number caps, 0: none)
        const double days = ::mm3::env("MM3_SLOT_DAYS") ? std::atof(::mm3::env("MM3_SLOT_DAYS")) : 7.0;
        std::error_code ec;
        fs::create_directories(dir, ec);
        if (!fs::is_directory(dir, ec)) {
            note("folder " + dir.string() + " not usable: conversations are not saved");
            return;
        }
        on = true;
        {
            maya::session_cap::Folder::Options fo;
            fo.dir = dir.string();
            fo.max_bytes = cap;
            fo.keep_free = maya::session_cap::keep_free_setting();
            fo.setting = "SAGUARO_MM3_SLOT_GB";
            fo.log = [](const std::string& m) { note(m); };
            folder = maya::session_cap::Folder(fo);
        }
        size_t aged = 0, bad = 0;
        double oldest_aged = 0;
        for (const auto& de : fs::directory_iterator(dir, ec)) {
            const std::string pth = de.path().string();
            if (de.path().extension() == ".tmp") {
                fs::remove(de.path(), ec);
                continue;
            }
            if (de.path().extension() != ".bin") continue;
            const std::string meta = pth.substr(0, pth.size() - 4) + ".meta";
            Slot sl;
            sl.bin = pth;
            const auto age = std::chrono::duration<double>(fs::file_time_type::clock::now() -
                                                           fs::last_write_time(de.path(), ec)).count() / 86400.0;
            if (age > days) {   // (the age limit, named separately from foreign/incomplete below)
                ++aged;
                oldest_aged = std::max(oldest_aged, age);
                fs::remove(de.path(), ec);
                fs::remove(meta, ec);
                continue;
            }
            if (!fmt.read(meta, sl.toks)) {
                ++bad;
                fs::remove(de.path(), ec);
                fs::remove(meta, ec);
                continue;
            }
            sl.bytes = (uint64_t) fs::file_size(de.path(), ec);
            slots.push_back(std::move(sl));
        }
        trim("");
        std::string msg = "folder " + dir.string() + ": " + std::to_string(slots.size()) + " saved conversation(s)";
        if (aged) {
            char age_b[128];
            std::snprintf(age_b, sizeof age_b, ", %zu older than the age limit (%.1f days at most, %.1f days since last use) - removed",
                          aged, days, oldest_aged);
            msg += age_b;
        }
        if (bad) msg += ", " + std::to_string(bad) + " not this model's or incomplete - removed";
        note(msg);
    }
    void drop(size_t i) {
        std::error_code ec;
        std::filesystem::remove(slots[i].bin, ec);
        std::filesystem::remove(slots[i].bin.substr(0, slots[i].bin.size() - 4) + ".meta", ec);
        restores.forget(slots[i].bin);
        slots.erase(slots.begin() + (long) i);
    }
    /// room for `need` bytes in the folder (session_cap.hpp: its real use under the cap and the disk's floor), the
    /// least recently written going first, never `keep`; false (+ why): it does not fit, nothing was dropped
    bool room(uint64_t need, const std::string& keep, std::string* why = nullptr) {
        namespace fs = std::filesystem;
        std::vector<std::vector<std::string>> files;
        std::vector<uint64_t> rec;
        std::vector<bool> busy;
        for (const Slot& x : slots) {
            std::error_code ec;
            files.push_back({x.bin, x.bin.substr(0, x.bin.size() - 4) + ".meta"});
            rec.push_back((uint64_t) fs::last_write_time(x.bin, ec).time_since_epoch().count());
            // (a file whose read is in flight or landed is in use too: restore.hpp's reader holds it)
            busy.push_back(x.bin == keep || restores.in_flight(x.bin) || restores.landed(x.bin));
        }
        const maya::session_cap::Plan p = folder.plan(need, files, rec, busy);
        if (!p.fits) {
            if (why != nullptr) *why = p.why;
            return false;
        }
        const size_t dropped = maya::session_cap::drop_all(p, [&](size_t i) { drop(i); });
        if (dropped > 0) note(maya::session_cap::size_limit_line(p, dropped));
        return true;
    }
    /// the folder back under its cap (`keep`: the save just written stays when anything else can go); a save the
    /// cap cannot hold even alone goes too
    void trim(const std::string& keep) {
        std::string why;
        if (room(0, keep, &why) || keep.empty()) return;
        for (size_t i = slots.size(); i-- > 0;)
            if (slots[i].bin == keep) {
                drop(i);
                note("a conversation not kept: " + why);
            }
    }
    static bool prefix_of(const std::vector<int>& a, const std::vector<int>& b) {   // a is a prefix of b
        return a.size() <= b.size() && std::equal(a.begin(), a.end(), b.begin());
    }
    // ---- the park worker (S7): the copy off the serve thread, out of the pool, into files written behind it
    /// the pool's size: SAGUARO_MM3_PARK_MB MiB; else a quarter of the RAM the engine keeps pinned for its
    /// conversations' streamed K / V (INFO kv_ram_bytes), clamped to [512 MiB, 32 GiB] and to half of the RAM this
    /// host can still give; 0 turns the background park off, and a conversation is then set aside inline on the
    /// serve thread exactly as before.  The top clamp has to clear a whole park: a 100K-token conversation stages
    /// 8 GB+ (the card test: 7.88 GB), and a pool that does not reach that turns every park of the exact size class
    /// this exists for back into an inline write on the serve thread (clamping to 4 GiB did just that).  A quarter
    /// of the engine's K/V RAM budget is RAM the host has already proven it holds for one parked conversation's
    /// size; if the arena still cannot be opened (or touched), parks stay inline.
    void park_setup(mm3::Model& m) {
        if (!on) return;
        size_t mb;
        if (const char* v = ::mm3::env("MM3_PARK_MB")) mb = (size_t) std::max(0, std::atoi(v));
        else {
            long long want = m.stats().kv_host_bytes / 4;
            if (const uint64_t avail = mm3::os::ram_avail()) want = std::min(want, (long long) (avail / 2));
            mb = (size_t) std::min<long long>(32768, std::max<long long>(512, want / (1 << 20)));
        }
        if (mb == 0 || !pool.open(mb << 20)) return;
        park_on = true;
        // (the write-behind delay, SAGUARO_TURN_SAVE_DELAY_S - 120 s by default: a park's file write waits out
        //  the delay from its post - its copy into the pool lands first, always - so a cache taken back inside
        //  the delay has its write urged (queue.wait) instead of waiting the delay out, and the exit's flush
        //  writes every queued park now)
        queue.delay_s = maya::program::turn_save_delay_s();
        char msg[160];
        std::snprintf(msg, sizeof msg, "conversations are set aside off the serve thread, into %.1f GB of pooled RAM "
                                       "(SAGUARO_MM3_PARK_MB)", (double) mb / 1024.0);
        note(msg);
    }
    // (the .meta's bytes - the size, the image staged behind a park's state, and the reader that opens the folder -
    //  are mm3::MetaFmt in mm3_meta.hpp: one definition of the layout, and of where its tokens begin)
    /// the parks that finished: their conversations are saved ones now and their blocks go back to the pool.  The
    /// serve loop prints the NOTE lines, inline saves and background parks alike, so nothing but its own protocol
    /// lines ever lands between two of those.
    void reap() {
        for (const mm3::ParkQueue::Done& d : queue.reap()) {
            const auto it = parks.find(d.key);
            if (it == parks.end()) continue;
            const std::unique_ptr<Park> p = std::move(it->second);
            parks.erase(it);
            if (d.ok)
                commit(p->bin, std::vector<int>(p->toks(pool), p->toks(pool) + p->n), p->bytes, p->secs);
            else
                note("a conversation not saved: " + (p->err.empty() ? (d.err.empty() ? std::string("the file") : d.err)
                                                                     : p->err));
            pool.release(d.lease);   // (the park is over and its copies were waited for: its block is nobody's)
        }
    }
    /// a cache about to be written over (a request reading into it, a conversation read back into it): wait for the
    /// copy of what was just parked there, and for nothing else - its file is still written behind, while the
    /// request reads and decodes, and other conversations' parks run beside it.
    void await_cache(long long cache) {
        if (!park_on) return;
        queue.wait_cache_copy(cache);
        reap();   // (every request passes here, so a finished park's conversation is a saved one again soon after
    }             //  its file landed - its pool block does not sit held until the next save or load)
    /// every park of this run on disk, then the worker's threads gone and the pool's RAM back (the engine's end)
    void finish() {
        restores.pool.flush();   // (the reads in flight land first, then the park worker's)
        queue.flush();
        reap();
        queue.stop();
        pool.close();
        park_on = false;
    }
    /// a conversation whose files are whole: the older, shorter saves of it go, the folder is trimmed to its cap,
    /// and the NOTE says what was set aside
    void commit(const std::string& bin, std::vector<int> toks, uint64_t bytes, double secs) {
        std::error_code ec;
        for (size_t i = slots.size(); i-- > 0;)   // (its older, shorter saves)
            if (prefix_of(slots[i].toks, toks)) drop(i);
        Slot sl;
        sl.bin = bin;
        sl.toks = std::move(toks);
        sl.bytes = bytes != 0 ? bytes : (uint64_t) std::filesystem::file_size(bin, ec);
        maya::exit_save::rate().note(sl.bytes, secs);   // (this run's write rate: the exit's estimate)
        rate.learn(sl.bytes, sl.toks.size());
        slots.push_back(std::move(sl));
        trim(bin);
        if (slots.empty() || slots.back().bin != bin) return;   // (over the cap alone: trim dropped it and said so)
        char msg[160];
        std::snprintf(msg, sizeof msg, "saved a conversation of %zu tokens (%.2f GB) in %.1f s",
                      slots.back().toks.size(), (double) slots.back().bytes / 1e9, secs);
        note(msg);
    }
    /// the park on the worker: park_capture lands the copy (the block stays pending until every copy it queued
    /// completed - P125z's rule), then its files are written under the names the serve thread chose and renamed
    /// into place; the outcome reaches the serve loop through reap().
    void park_post(mm3::Model& m, std::unique_ptr<Park> p) {
        Park* pr = p.get();
        mm3::ParkQueue::Job j;
        j.key = pr->key;
        j.cache = pr->cache;
        j.lease = pr->lease;
        j.copy = [&m, pr, this](std::string& err) {
            const bool ok = m.park_capture(pr->job, err);
            // (park_capture waited for every copy it queued: the rows it read may be written over from here, and
            //  its block holds nothing a GPU may still write, so the pool may give it to the next park)
            pool.copy_done(pr->lease);
            if (!ok) {
                m.park_end(pr->job);   // (a whole job lives on until its write put the image in the file)
                pr->err = err;
            }
            return ok;
        };
        j.write = [&m, pr, this](std::string& err) {
            std::string e;
            bool ok = false;
            {
                std::FILE* f = std::fopen((pr->bin + ".tmp").c_str(), "wb");
                ok = f != nullptr && m.park_write(pr->job, f, e);
                if (f != nullptr && std::fclose(f) != 0) ok = false;
            }
            if (ok) {
                std::ofstream mf(pr->meta + ".tmp", std::ios::binary | std::ios::trunc);
                mf.write((const char*) (pool.at(pr->lease) + pr->img), (std::streamsize) fmt.bytes(pr->n));
                ok = (bool) mf;
            }
            m.park_end(pr->job);   // (the image is written out: the job and its block are free again)
            std::error_code ec;
            if (ok) {
                std::filesystem::rename(pr->bin + ".tmp", pr->bin, ec);
                ok = !ec;
                std::filesystem::rename(pr->meta + ".tmp", pr->meta, ec);
                ok = ok && !ec;
            }
            if (ok) pr->bytes = (uint64_t) std::filesystem::file_size(pr->bin, ec);
            if (!ok) {
                std::filesystem::remove(pr->bin + ".tmp", ec);
                std::filesystem::remove(pr->meta + ".tmp", ec);
                err = e.empty() ? std::string("writing its files") : e;
            }
            pr->secs = now() - pr->t0;
            return ok;
        };
        parks[p->key] = std::move(p);
        queue.post(std::move(j));
    }
    /// the conversation in the cache (state, n tokens) to the folder - copied into a pooled block and written by the
    /// park worker while the serve loop goes on with the other conversations, or (no pool, no room in it, or the park
    /// would not start) inline on this thread as before.
    /// save() would write `state` (on, long enough, not already saved or parking)
    bool would_save(const std::vector<int>& state) {
        if (!on || state.size() < min_tokens) return false;
        reap();
        for (const Slot& x : slots)
            if (prefix_of(state, x.toks)) return false;
        for (const auto& kv : parks) {
            const Park& pr = *kv.second;
            const int* t = pr.toks(pool);
            if (t != nullptr && state.size() <= pr.n && std::equal(state.begin(), state.end(), t)) return false;
        }
        return true;
    }
    void save(mm3::Model& m, const std::vector<int>& state, long long cache = 0) {
        if (!on || state.size() < min_tokens) return;
        reap();
        for (const Slot& x : slots)
            if (prefix_of(state, x.toks)) return;   // (already there, or a longer save of it)
        for (const auto& kv : parks) {   // ... or a longer one of it is still parking, which covers this
            const Park& pr = *kv.second;
            const int* t = pr.toks(pool);
            if (t != nullptr && state.size() <= pr.n && std::equal(state.begin(), state.end(), t)) return;
        }
        if (folder.off()) return;   // (SAGUARO_MM3_SLOT_GB=0: nothing is written)
        const double t0 = now();
        char nm[64];
        std::snprintf(nm, sizeof nm, "conv-%016llx", (unsigned long long) fnv(state));
        const std::string bin = (dir / (std::string(nm) + ".bin")).string(), meta = (dir / (std::string(nm) + ".meta")).string();
        {   // room before the write (session_cap.hpp): the state image's bytes, as the park and the inline save write them
            const size_t need = m.park_bytes((int) state.size());
            std::string why;
            if (!room(need != 0 ? need + fmt.bytes(state.size()) : rate.guess(state.size()), "", &why)) {
                note("a conversation not saved: " + why);
                return;
            }
        }
        if (park_on) {
            const size_t img = m.park_bytes((int) state.size());
            const long lease = img != 0 ? pool.lease(img + fmt.bytes(state.size())) : -1;
            std::string perr;
            int job = -1;
            if (lease >= 0) {
                // (the pool holds this block for the park from here: pending from the moment its gate is recorded,
                //  so no other park is given bytes a copy of this one may still write)
                pool.copy_pending(lease);
                job = m.park_begin((int) state.size(), pool.at(lease), img, perr);
            }
            if (job >= 0) {
                fmt.image(pool.at(lease) + img, state);   // (the .meta's bytes staged with the image)
                auto p = std::make_unique<Park>();
                p->key = park_next++;
                p->cache = cache;
                p->lease = lease;
                p->job = job;
                p->bin = bin;
                p->meta = meta;
                p->n = state.size();
                p->img = img;
                p->toks_off = img + fmt.toks_off();   // (inside the .meta's bytes staged after the image: the tokens
                                                      //  begin after magic, il, ident and nt - mm3_meta.hpp)
                p->t0 = t0;
                char pmsg[160];
                std::snprintf(pmsg, sizeof pmsg, "parking a conversation of %zu tokens: background, into the pool of %.1f GB",
                              state.size(), (double) pool.cap() / 1e9);   // (the card test reads the log for WHICH path a park
                                                      //  took; a park off this thread must say so the moment it is queued)
                note(pmsg);
                park_post(m, std::move(p));
                return;
            }
            if (lease >= 0) {   // (the park did not start: the block goes back and this one is written right here)
                pool.copy_done(lease);
                pool.release(lease);
            }
            char pmsg[160];     // (and the fallback says so too: with the pool ON but a park that could not start, the
                                //  serve thread is back to writing inline - the log must not let that hide as a background park)
            if (lease < 0)
                std::snprintf(pmsg, sizeof pmsg, "parking a conversation of %zu tokens: inline, no room in the pool of %.1f GB",
                              state.size(), (double) pool.cap() / 1e9);
            else
                std::snprintf(pmsg, sizeof pmsg, "parking a conversation of %zu tokens: inline, %s",
                              state.size(), perr.c_str());
            note(pmsg);
        }
        std::string err;
        {
            std::FILE* f = std::fopen((bin + ".tmp").c_str(), "wb");
            bool ok = f != nullptr && m.state_save((int) state.size(), f, err);
            if (f != nullptr && std::fclose(f) != 0) ok = false;
            if (!ok) {
                std::error_code ec;
                std::filesystem::remove(bin + ".tmp", ec);
                note("a conversation not saved: " + (err.empty() ? std::string("the file") : err));
                return;
            }
        }
        {
            // (the same bytes the park worker puts in the file: one image, from the one layout in mm3_meta.hpp)
            std::vector<uint8_t> mimg(fmt.bytes(state.size()));
            fmt.image(mimg.data(), state);
            std::ofstream f(meta + ".tmp", std::ios::binary | std::ios::trunc);
            f.write((const char*) mimg.data(), (std::streamsize) mimg.size());
        }
        std::error_code ec;
        std::filesystem::rename(bin + ".tmp", bin, ec);
        std::filesystem::rename(meta + ".tmp", meta, ec);
        commit(bin, state, (uint64_t) std::filesystem::file_size(bin, ec), now() - t0);
    }
    // the saved conversation the request continues best, past `from` tokens: read back (its tokens into state)
    // (1: read back; 0: none fits; -1: a read failed - the cache's rows may be part-written)
    int load(mm3::Model& m, const std::vector<int>& ids, size_t from, std::vector<int>& state) {
        if (!on) return 0;
        reap();
        // (a conversation still parking that this request continues further than the cache does: its file is the
        //  read this request wants, so wait for that one park - and take it once it landed)
        for (const auto& kv : parks) {
            const Park& pr = *kv.second;
            const int* t = pr.toks(pool);
            if (t == nullptr) continue;   // (the same guard save()'s duplicate-park check makes: a park's tokens are
                                          //  read out of its pool block, and a block that is not there is no match)
            size_t n = 0;
            while (n < pr.n && n + 1 < ids.size() && t[n] == ids[n]) ++n;
            if (n > from + 256 && n >= min_tokens / 2) {
                queue.wait(pr.key);
                reap();
                break;
            }
        }
        size_t bl = 0;   // (the shared start with the request: what is read back - the last token always read again)
        const int best = pick(ids, from, bl);
        if (best < 0) return 0;
        const double t0 = now();
        Slot& sl = slots[(size_t) best];
        std::string err;
        const bool ok = load_state(m, sl, bl, err);
        if (!ok) {
            note("a saved conversation not read (" + (err.empty() ? std::string("the file") : err) + "): removed");
            drop((size_t) best);
            return -1;
        }
        std::error_code ec;
        std::filesystem::last_write_time(sl.bin, std::filesystem::file_time_type::clock::now(), ec);   // (recently used)
        state.assign(sl.toks.begin(), sl.toks.begin() + (long) bl);
        char msg[160];
        std::snprintf(msg, sizeof msg, "read back a saved conversation of %zu tokens in %.1f s", state.size(), now() - t0);
        note(msg);
        return 1;
    }
    /// the best slot this request continues past `from` (the pick load() makes): its index, or -1 (none); `bl` the
    /// tokens it covers.  serve_multi's deferral asks it before admitting, so a request whose conversation's file is
    /// still being read waits for its own read instead of blocking the loop.
    int pick(const std::vector<int>& ids, size_t from, size_t& bl) const {
        int best = -1;
        bl = 0;
        for (size_t i = 0; i < slots.size(); ++i) {
            const auto& t = slots[i].toks;
            size_t n = 0;
            while (n < t.size() && n + 1 < ids.size() && t[n] == ids[n]) ++n;
            if (n > from + 256 && n >= min_tokens / 2 && n > bl) best = (int) i, bl = n;
        }
        return best;
    }
    /// the landed reads applied (each serve_multi pass): bytes kept by file, a failed read's slot dropped
    void reap_restores() {
        const auto at = [&](const std::string& bin) {
            for (size_t i = 0; i < slots.size(); ++i)
                if (slots[i].bin == bin) return i;
            return SIZE_MAX;
        };
        restores.land([&](const std::string& bin) { return at(bin) != SIZE_MAX; },
                      [&](const std::string& bin) { drop(at(bin)); },
                      [&](const std::string& msg) { note(msg); });
    }
    /// the saved conversation's state into the model from the worker's bytes through a memory stream (the file
    /// read here only where the C library has none: Windows)
    bool load_state(mm3::Model& m, Slot& sl, size_t bl, std::string& err) {
        if constexpr (maya::restore::kMemStream) {
            std::vector<uint8_t> bytes;
            if (!restores.take(sl.bin, bytes, err)) return false;
            if (std::FILE* mf = maya::restore::open_bytes(bytes)) {
                const bool ok = m.state_load((int) bl, mf, err, (int) sl.toks.size());
                std::fclose(mf);
                return ok;
            }
        }
        std::FILE* f = std::fopen(sl.bin.c_str(), "rb");
        const bool ok = f != nullptr && m.state_load((int) bl, f, err, (int) sl.toks.size());
        if (f != nullptr) std::fclose(f);
        return ok;
    }
};

int serve(mm3::Model& m, const std::vector<int>& eos, int chunk, bool spec_on, float conf_floor, float draft_cost,
          const std::string& kv_fmt, const std::string& profile_out, int suffix_draft, const std::string& pack = "") {
    serve_header(m, spec_on, kv_fmt);
    SlotStore slots;
    if (const char* sd = ::mm3::env("MM3_SLOT_DIR")) {
        if (m.state_ok()) {
            slots.open(sd, m.state_id() + " pack=" + pack);
            slots.park_setup(m);   // (S7: the pool the parks are copied into, off this thread)
        } else
            SlotStore::note(m.state_refusal());
    }
    // (the prompt lookup: one policy over every request of this run)
    std::unique_ptr<Lookup> lk;
    auto lookup_for = [&](const Req& rq) -> Lookup* {
        const bool on = rq.lookup < 0 ? suffix_draft > 0 : rq.lookup != 0;
        if (!on) return nullptr;
        if (!lk) lk = std::make_unique<Lookup>(suffix_draft > 0 ? suffix_draft : 3, (size_t) m.max_ctx() + 4096);
        return lk.get();
    };
    static const bool trust_on = [] {
        const char* e = ::mm3::env("MM3_LOOKUP_TRUST");
        return e == nullptr || std::atoi(e) != 0;
    }();
    const bool abl_default = m.ablating();   // (a GEN without ablate=: as the engine started)
    // PLAN-pa10: the live read beat (the RHB line the server parses for QFN) from the chunk loop's pp_line below
    maya::program::ReadBeat read_beat;
    // PLAN-nhs-other-engines: the batch stall detector (the no-hard-stalls rule ported from QFN's stall_watch.hpp).
    // Solo serve runs one request at a time: the gap is measured from the last emitted token (window_done at the
    // T emit), and `decoding` is `serving` - set while a request is being served - so a held loop is said only
    // while there is something to stall.  The markers wrap the operations the audit names: a conversation set
    // aside, a cache's parked copy waited for, a conversation read back.
    maya::program::BatchStallWatch stall_watch;
    bool serving = false;
    stall_watch.decoding = [&serving] { return serving; };
    maya::program::stall_watch_startup(stall_watch);   // (PLAN-nhs-other-engines: the detector says it is on, once)
    // (parity audit, shared/server gap: READY says its own `keepread` - P124j's keep of a STOPped read has no switch
    //  here, so the word always rides: the tokens it read stand in the state, its cancel DONE reports how far it read
    //  (the DONE's reused), and the next request of the same prompt reads only the rest.  serve/server.py takes
    //  keeps_stopped_read from the word; its engine_kind=mm3 rule is only the fallback for a binary predating the word.)
    // (the a2 parity audit's MiniMax gap 1: `pause` too, as GLM's, hy4_main.cpp:996's, ling_main.cu:976's and
    //  ds4_main.cpp's READY say it - the server's fair slices and priority preemptions then send PAUSE / PAUSE keep
    //  (PAUSE <rid> beside --parallel) instead of a bare STOP, and the request ends at its next boundary with the
    //  state kept (the STOP's keep above is the same keep: the read's cancel keeps what it read, the answer's cancel
    //  clears nothing - the conversation stands with the tokens it wrote).  It rides with `keepread`, which has no
    //  switch here either.  serve/server.py takes can_pause from the word (its `"pause" in f[2:]`), solo as multi -
    //  no name list.)
    maya::platform::protocol_printf("READY %d stop pause keepread\n", m.max_ctx());
    std::fprintf(stderr, "saguaro mm3 serve: GEN <max_new> [keys] <ids>; GENI <max_new> [keys] <file> <ids>; "
                         "STOP, PAUSE, QUIT\n");
#if defined(SIGPIPE)
    std::signal(SIGPIPE, SIG_IGN);
#endif
    Lines in;
    in.start();
    std::vector<int> state;   // the tokens in the cache, positions 0 ..
    struct Held {
        long long start;
        uint64_t hash;
    };
    std::vector<Held> held;   // the pictures in the cache (their first image token's position, their pixels' hash)
    std::vector<float> lg((size_t) m.vocab());
    unsigned long long counter = 0;
    std::string line, err;
    while (in.next(line)) {
        serving = false;   // (PLAN-nhs-other-engines: between requests nothing is served - the detector is quiet)
        if (line == "QUIT") {
            if (held.empty() && slots.would_save(state)) {   // (the conversation in the cache: the next start reads on)
                // (A2 item 2: the exit's estimate said to the server, which waits that long instead of its fixed 50 s)
                maya::exit_save::Exit ex("mm3 sessions", m.park_bytes((int) state.size()) + (64ull << 20), 1);
                slots.save(m, state);
                slots.finish();
                ex.finish(1);
            }
            break;
        }
        if (line.rfind("GEN ", 0) != 0 && line.rfind("GENI ", 0) != 0) {
            maya::platform::protocol_printf("ERR unsupported command '%s' (GEN, GENI, STOP, PAUSE and QUIT)\n",
                        line.substr(0, line.find(' ')).c_str());
            continue;
        }
        (void) m.late_check(false);   // (#1026: what the requests before allocated, against the reserve)
        in.stop.store(false);
        in.pause_req.store(false);   // (a new request: what its predecessor's pause said is not its promise)
        in.pause_keep.store(false);
        in.pause_all.store(false);
        Req r;
        if (!parse_gen(line, r) || (line.rfind("GENI ", 0) == 0 && r.file.empty())) {
            maya::platform::protocol_printf("ERR expected: GEN <max_new> [keys] <id,id,...> (GENI: the pictures' file before the ids)\n");
            maya::platform::protocol_printf("DONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", r.ids.size());
            continue;
        }
        serving = true;   // (PLAN-nhs-other-engines: this request is being served - the detector watches the loop)
        std::vector<Pic> pics;
        if (!r.file.empty() && !read_pics(r.file, pics, err)) {
            maya::platform::protocol_printf("ERR %s\n", err.c_str());
            maya::platform::protocol_printf("DONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", r.ids.size());
            continue;
        }
        if ((long long) r.ids.size() + std::max(0LL, r.max_new) > m.max_ctx()) {
            maya::platform::protocol_printf("ERR the prompt (%zu tokens) and max_new %lld are more than the context %d\n", r.ids.size(),
                        r.max_new, m.max_ctx());
            maya::platform::protocol_printf("DONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", r.ids.size());
            continue;
        }
        // the state's shared start (the last token is always read again: its logits are this request's first)
        size_t from = 0;
        while (from < state.size() && from + 1 < r.ids.size() && state[from] == r.ids[from]) ++from;
        // (a picture before `from` in either the state or the request must be in both, at the same place)
        for (const Held& q : held)
            if (q.start < (long long) from &&
                std::none_of(pics.begin(), pics.end(), [&](const Pic& x) { return x.start == q.start && x.hash == q.hash; }))
                from = (size_t) q.start;
        for (const Pic& x : pics)
            if (x.start < (long long) from &&
                std::none_of(held.begin(), held.end(), [&](const Held& q) { return x.start == q.start && x.hash == q.hash; }))
                from = (size_t) x.start;
        // abliteration: a cache read with the projection on shares nothing with a request that has it off (and back)
        const bool abl = m.ablate_loaded() && (r.ablate >= 0 ? r.ablate != 0 : abl_default);
        if (m.ablate_loaded() && abl != m.ablating()) from = 0;
        m.set_ablate(abl);
        // PLAN-turbo-live: this request's live Turbo on the one conversation (0/off: exact, today's answer).  The
        // next request sets its own; nothing routes between requests.
        m.set_turbo(0, r.turbo_drop, r.turbo_skip);
        if (slots.on && !abl && pics.empty()) {
            // the conversation in the cache, about to be dropped past `from`: set aside first (S7: copied into the
            // pool and written by the park worker, so this thread is done with it here)
            if (from + slots.min_tokens / 2 < state.size() && held.empty()) {
                // PLAN-nhs-other-engines: the pool's park is off this thread; the inline fallback (no room in the
                // pool, a park that could not start) is the part that can hold the loop
                maya::program::BatchStallPhase _stp(stall_watch, "a conversation set aside (the state copied out of the cards)");
                slots.save(m, state);
            }
        }
        // (S7: this cache's park, if one is still copying, lands its copy before anything is read into these rows -
        //  that copy only, and only now: its file keeps being written while this request reads and decodes)
        {
            maya::program::BatchStallPhase _stp(stall_watch, "a cache's parked copy waited for");   // (PLAN-nhs-other-engines)
            slots.await_cache(0);
        }
        if (slots.on && !abl && pics.empty()) {
            // ... and a saved one the request continues further than the cache does, read back
            std::vector<int> got;
            int lr = 0;
            {
                maya::program::BatchStallPhase _stp(stall_watch, "a conversation read back into its cache");   // (PLAN-nhs-other-engines)
                lr = slots.load(m, r.ids, from, got);
            }
            if (lr > 0) {
                state = std::move(got);
                held.clear();
                from = state.size();
            } else if (lr < 0) {
                state.clear();   // (nothing in the cache trusted: read from the start)
                held.clear();
                from = 0;
            }
        }
        state.resize(from);
        held.clear();
        // (parity 2: the read's own clock - it starts after the restore block above, so the conversation save and
        //  read-back that ran there are not charged to this read; PP and both DONEs below report this clock)
        const double t0 = now() * 1e3;
        std::vector<mm3::Model::Image> rows;
        if (!(pics.empty() && std::find(r.ids.begin(), r.ids.end(), m.vision() ? m.vision()->image_token : -1) ==
                                  r.ids.end()) &&
            !picture_rows(m, pics, r.ids, from, rows, err)) {
            maya::platform::protocol_printf("ERR %s\n", err.c_str());
            maya::platform::protocol_printf("DONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", r.ids.size());
            continue;
        }
        for (const Pic& x : pics) held.push_back({x.start, x.hash});
        m.set_images(std::move(rows));
        const auto s_pre = m.stats();
        bool ok = true, cancel = false;
        // (the sampler's rows as the head GPU's candidates unless MM3_FULL_LOGITS or the request needs whole rows)
        const bool full_env = std::getenv("MM3_FULL_LOGITS") != nullptr;
        mm3::Cands cd;
        bool use_c = false;
        // (the tensor-parallel path takes the rest of the prompt in one call - its chunks pipelined over the GPU
        //  groups - and reports each chunk done; else calls of `chunk` tokens)
        const bool whole = m.pipelined();
        const int C = std::max(1, m.chunk() > 0 ? m.chunk() : chunk);   // (the model's: prefill-tune.txt applies there)
        // (PF1: equal chunks of the read, a light tail kept - saguaro/program/prompt_chunks.hpp)
        const int W = (int) std::max<int64_t>(1, maya::program::even_chunk((int64_t) (r.ids.size() - from), C));
        auto pp_line = [&](size_t done) {
            const double ms = now() * 1e3 - t0;
            // (parity 1, as QFN's PP lines: new_read= this read's tokens from where it started (its reused base
            //  never counts) and read_ms= the time it has actually run, parity 2's clock - appended key=value,
            //  an old server reads the positional fields exactly as before)
            maya::platform::protocol_printf("PP %zu %zu %.1f %.1f %zu new_read=%zu read_ms=%.1f\n", done, r.ids.size(), ms,
                        ms > 0 ? 1000.0 * (double) (done - from) / ms : 0.0, from, done - from, ms);
            // (PLAN-pa10: the live beat - done= is the new tokens finished from the reused base; the whole
            //  (pipelined) path's chunks land here as they finish, the helper rate-limits them)
            read_beat.beat(0, (long long) (done - from), (long long) (r.ids.size() - from), (long long) from, ms);
        };
        // (int-134: the live beat within a chunk - the layers tick, read_layers.hpp)
        maya::program::read_layers::Beats layer_beats(read_beat, 0, (int64_t) from, (int64_t) r.ids.size(),
                                                      (int64_t) m.n_layers(), [&] { return now() * 1e3 - t0; });
        for (size_t a = from; a < r.ids.size();) {
            const int T = (int) (whole ? r.ids.size() - a : std::min<size_t>((size_t) W, r.ids.size() - a));
            const bool last = a + (size_t) T == r.ids.size();
            if (last) use_c = !full_env && cands_for(r, r.ids, {}, cd);   // (the first token's history: the prompt)
            if (whole)
                m.set_progress([&, a](int d) {
                    pp_line(a + (size_t) d);
                    return !in.stop.load();
                });
            const bool fok = last && use_c ? m.forward_cands(r.ids.data() + a, T, (int) a, 1, cd, err)
                                           : m.forward(r.ids.data() + a, T, (int) a, last ? 1 : 0,
                                                       last ? lg.data() : nullptr, err);
            if (whole) m.set_progress({});
            if (!fok) {
                ok = false;
                break;
            }
            const int done = whole ? m.done() : T;
            state.insert(state.end(), r.ids.begin() + (long) a, r.ids.begin() + (long) a + done);
            a += (size_t) done;
            if (!whole || T <= 16) pp_line(a);   // (a short call: a window, no chunks reported)
            // (P124j: a STOP during the LAST chunk ends the read after it too - what it read stands in the state,
            //  the resumed read below re-reads the last token alone; before, it fell through to decode)
            if (done < T || in.stop.load()) {
                cancel = true;
                break;
            }
        }
        const double t1 = now() * 1e3;
        m.set_images({});
        m.read_end();
        if (!ok) {
            maya::platform::protocol_printf("ERR %s\n", err.c_str());
            // (parity 3: a read that partly happened reports its real end: the time it ran and the base it read
            //  from - not the zeros of a read that never began)
            maya::platform::protocol_printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", r.ids.size(), t1 - t0, from);
            state.clear();
            held.clear();
            continue;
        }
        if (cancel) {
            // PAUSE on the read side: the cut landed where a STOP lands and the conversation stands with what it
            // read (as above, P124j) - the note says which word ended it, as hy4_main.cpp:1149's says it
            if (in.pause_req.load())
                std::fprintf(stderr,
                             "saguaro mm3 serve: paused at %zu of %zu prompt tokens: the conversation is kept there\n",
                             state.size(), r.ids.size());
            // (P124r nit 3: the cancelled read reports its OWN expert counters, as the normal DONE reports the
            //  decode's - what its forwards routed, in VRAM and all; the literal 0 0 hid them)
            const auto& se = m.stats();
            const long long look = se.profiled - s_pre.profiled, cpu = se.cpu_experts - s_pre.cpu_experts;
            maya::platform::protocol_printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu %lld %lld\n", r.ids.size(), t1 - t0, from, look - cpu, look);
            continue;
        }
        // (a request's own seed alone: the same seed, the same answer - mixed with the request count it was not
        //  reproducible; without one each request still gets a stream of its own)
        ++counter;
        std::mt19937_64 rng(r.seed != 0 ? r.seed : 0x9E3779B97F4A7C15ull * counter);
        const auto s_dec = m.stats();
        long long produced = 0;
        const char* finish = "length";
        bool in_think = r.think_budget > 0 && r.think_end >= 0;
        int tok = draw(use_c ? dist_c(cd.top[0], cd.extra, cd.ex[0], r, state) : dist(lg.data(), m.vocab(), r, state),
                       rng);
        // (the Monitor's tier keys too: the experts in VRAM, in the pinned pool - the CPU lane computes those from it -
        //  and a token the CPU lane's experts and the promotions; without a pool the misses come from the mapped files)
        long long d_off = 0, d_acc = 0;
        auto stat_line = [&]() {
            const auto& s = m.stats();
            const double per0 = produced > 0 ? 1.0 / (double) produced : 0.0;
            char extra[160] = "";
            int ne = 0;
            if (s.staged > s_dec.staged)
                ne += std::snprintf(extra + ne, sizeof extra - ne, " pcie=%.3f", (double) (s.staged - s_dec.staged) * per0);
            if (d_off > 0) std::snprintf(extra + ne, sizeof extra - ne, " drafts=%.3f draft_acc=%lld draft_off=%lld",
                                                           (double) d_acc / (double) d_off, d_acc, d_off);
            const double ms = now() * 1e3 - t1;
            const double ex = (double) ((s.profiled - s_dec.profiled)), cx = (double) (s.cpu_experts - s_dec.cpu_experts);
            const double per = produced > 0 ? 1.0 / (double) produced : 0.0;
            maya::platform::protocol_printf("STAT tok_s=%.2f ms_tok=%.2f vram_hit=%.4f cpu=%.3f vram_used=%ld ram_used=%ld vram_gb=%.2f "
                        "ram_gb=%.2f %s=%.3f %s=0 promo=%.3f disk_gb=%.2f%s\n",
                        ms > 0 ? 1000.0 * (double) produced / ms : 0.0, produced > 0 ? ms / (double) produced : 0.0,
                        ex > 0 ? 1.0 - cx / ex : 1.0, cx * per, s.resident, s.pooled, s.vram_gb, s.pinned_gb,
                        s.pooled ? "ram_fetch" : "disk", (double) (s.staged - s_dec.staged) * per,
                        s.pooled ? "disk" : "ram_fetch",
                        (double) (s.promoted - s_dec.promoted) * per, std::max(0.0, s.all_gb - s.vram_gb - s.pinned_gb),
                        extra);
        };
        // DSpark: a round drafts after the token, verifies the token and its drafts in one forward and keeps the drafts
        // the target agrees with - greedy: its argmax; sampling: a draft d (the draft's argmax) kept with the target's
        // probability of d, else the token drawn from the target's distribution without d - so every token comes from
        // the target's own distribution p (MM3_SAMPLED_DRAFTS: each draft drawn from the draft's own distribution q,
        // kept with min(1, p(d) / q(d)), else drawn from max(0, p - q) - speculative sampling, exact too; it kept ~3%
        // more drafts at temperature 1 but its draws cost more than that); then the target's next token after the last
        // kept one.  A round verifies the drafts up
        // to the first whose confidence is below the floor, or (draft_cost > 0) whose confidences' product is below
        // draft_cost - each one's from the drafts before it alone, so the cut leaves the sampling exact.
        const int B = m.draft_block();
        const bool spec = B > 0 && (r.spec < 0 ? spec_on : r.spec != 0);
        const float floor = r.conf >= 0.0f ? r.conf : conf_floor;
        const bool sampled = r.temperature > 0.0f && std::getenv("MM3_SAMPLED_DRAFTS") != nullptr;
        mm3::DraftSampling ds;
        ds.temperature = r.temperature;
        ds.top_p = r.top_p;
        ds.min_p = r.min_p;
        ds.top_k = r.top_k > 0 ? std::min(r.top_k, 64) : 64;
        Lookup* L = sampled ? nullptr : lookup_for(r);   // (the prompt lookup: its history the state, then each token)
        if (L != nullptr) {
            L->sfx.reset();
            L->sfx.append(state.data(), state.size());
        }
        const long long lk_w0 = L ? L->windows : 0, lk_o0 = L ? L->offered : 0, lk_a0 = L ? L->accepted : 0,
                        lk_t0 = L ? L->trusted : 0;
        const int wrows = std::max(spec ? B + 1 : 1, L != nullptr ? Lookup::kMaxT : 1);   // (a window's logits rows)
        std::vector<float> lgw(spec || L != nullptr ? (size_t) wrows * m.vocab() : 0);
        std::vector<int> drafts;
        std::vector<float> confs, draws((size_t) std::max(B, 1));
        std::vector<std::vector<std::pair<int, float>>> qd;
        // row i's distribution of the last forward (candidates or the whole row)
        auto row_dist = [&](int i, const std::vector<int>& hist) {
            return use_c ? dist_c(cd.top[(size_t) i], cd.extra, cd.ex[(size_t) i], r, hist)
                         : dist(lgw.data() + (size_t) i * m.vocab(), m.vocab(), r, hist);
        };
        std::string fail;   // (a forward or a draft that failed while the answer is written)
        // one token out: false when the answer ends with it (an end token, max_new, the context)
        auto emit = [&](int t) -> bool {
            maya::platform::protocol_printf("T %d\n", t);
            stall_watch.window_done(std::chrono::steady_clock::now());   // (PLAN-nhs-other-engines: a token went out - the gap resets)
            ++produced;
            if (L != nullptr) L->sfx.append(t);
            if (in_think && t == r.think_end) in_think = false;
            if (produced % 8 == 0) stat_line();
            for (int e : eos)
                if (t == e) {
                    finish = "stop";
                    return false;
                }
            return produced < r.max_new && (int) state.size() < m.max_ctx();
        };
        for (;;) {
            if (in.stop.load()) {
                finish = "cancel";
                break;
            }
            if (in_think && (produced >= r.think_budget || in.wrap.load()) && tok != r.think_end)
                tok = r.think_end;   // (the budget, or WRAP)
            if (!emit(tok)) break;
            const int pos = (int) state.size();
            int k = 0;
            const double t_round = now() * 1e3;   // (the round's time, the lookup policy's)
            // (the drafts that can still be answer tokens: max_new, the context, the thinking budget)
            long long room = std::min<long long>(r.max_new - produced, (long long) m.max_ctx() - pos - 1);
            if (in_think) room = std::min<long long>(room, r.think_budget - produced);
            if (in_think && in.wrap.load()) room = 0;
            int klk = 0, match = 0;   // the lookup's proposal (Lookup, above)
            bool from_lk = false, trusted = false;
            if (L != nullptr && room > 0) {
                klk = L->sfx.propose((int) std::min<long long>(room, Lookup::kMaxT - 1), L->buf.data());
                match = L->sfx.last_match();
            }
            if (spec && klk > 0 && (r.trust < 0 ? trust_on : r.trust != 0) && L->draft_ms > 0.0 &&
                L->policy.trust(L->t_mtp, klk, match)) {
                k = L->policy.choose(L->t_mtp, klk, match).t - 1;   // (trusted: verified alone, no draft)
                drafts.assign(L->buf.begin(), L->buf.begin() + k);
                from_lk = trusted = true;
            } else if (spec) {
                if (room > 0) {
                    const double td = now() * 1e3;
                    if (sampled) {
                        for (float& u : draws) u = (float) std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                        if (!m.draft_sampled(tok, pos, B, ds, draws, drafts, confs, qd, err)) {
                            fail = err;
                            break;
                        }
                    } else if (!m.draft(tok, pos, B, drafts, confs, err)) {
                        fail = err;
                        break;
                    }
                    double surv = 1.0;
                    while (k < (int) drafts.size() && k < room && confs[(size_t) k] >= floor) {
                        surv *= confs[(size_t) k];
                        if (draft_cost > 0.0f && surv < draft_cost) break;
                        ++k;
                    }
                    if (L != nullptr) {   // (a lookup that starts with DSpark's first draft: the window that pays best)
                        const double dms = now() * 1e3 - td;
                        L->draft_ms = L->draft_ms > 0.0 ? 0.9 * L->draft_ms + 0.1 * dms : dms;
                        L->t_mtp = k + 1;
                        if (klk > 0 && !drafts.empty() && L->buf[0] == drafts[0]) {
                            const maya::spec::DraftPolicy::Pick pk = L->policy.choose(k + 1, klk, match);
                            if (pk.lookup) {
                                k = pk.t - 1;
                                drafts.assign(L->buf.begin(), L->buf.begin() + k);
                                from_lk = true;
                            }
                        }
                    }
                }
            } else if (klk > 0) {   // (no DSpark: the lookup's window against a plain step)
                const maya::spec::DraftPolicy::Pick pk = L->policy.choose(1, klk, match);
                if (pk.lookup && pk.t > 1) {
                    k = pk.t - 1;
                    drafts.assign(L->buf.begin(), L->buf.begin() + k);
                    from_lk = true;
                }
            }
            std::vector<int> win(1, tok);
            win.insert(win.end(), drafts.begin(), drafts.begin() + k);
            {   // (the window's candidates: the penalised ids of the history with the window's tokens)
                std::vector<int> more(win);
                use_c = !full_env && cands_for(r, state, more, cd);
            }
            if (k == 0) {
                if (!(use_c ? m.forward_cands(&tok, 1, pos, 1, cd, err)
                            : m.forward(&tok, 1, pos, 1, lgw.empty() ? lg.data() : lgw.data(), err))) {
                    fail = err;
                    break;
                }
                state.push_back(tok);
                tok = draw(use_c ? row_dist(0, state)
                                 : dist(lgw.empty() ? lg.data() : lgw.data(), m.vocab(), r, state), rng);
                if (L != nullptr) L->policy.observe(false, 1, 0, match, now() * 1e3 - t_round);
                continue;
            }
            const long long acc0 = d_acc;
            if (!(use_c ? m.forward_cands(win.data(), k + 1, pos, k + 1, cd, err)
                        : m.forward(win.data(), k + 1, pos, k + 1, lgw.data(), err))) {
                fail = err;
                break;
            }
            state.push_back(tok);
            d_off += k;
            bool more = true;
            int next = -1;
            for (int i = 0; i <= k && more; ++i) {
                const auto d = row_dist(i, state);
                if (i == k) {   // every draft kept: the target's token after them
                    next = draw(d, rng);
                    break;
                }
                const int x = drafts[(size_t) i];
                double px = 0, qx = 1;
                for (const auto& [t, q] : d)
                    if (t == x) px = q;
                if (sampled)
                    for (const auto& [t, q] : qd[(size_t) i])
                        if (t == x) qx = q;
                const bool keep = r.temperature > 0.0f
                                      ? std::uniform_real_distribution<double>(0.0, 1.0)(rng) * qx < px
                                      : d[0].first == x;
                if (!keep) {
                    next = r.temperature > 0.0f ? (sampled ? draw_residual(d, qd[(size_t) i], rng) : draw(d, rng, x))
                                                : d[0].first;
                    break;
                }
                ++d_acc;
                if (in.stop.load()) {
                    finish = "cancel";
                    more = false;
                    break;
                }
                more = emit(x);
                state.push_back(x);
            }
            if (L != nullptr) {   // (the round's window, its kept drafts and its time; a trusted one's as if drafted)
                const int acc = (int) (d_acc - acc0);
                L->policy.observe(from_lk, k + 1, acc, match, now() * 1e3 - t_round + (trusted ? L->draft_ms : 0.0));
                if (from_lk) {
                    ++L->windows;
                    L->offered += k;
                    L->accepted += acc;
                    if (trusted) ++L->trusted;
                }
            }
            if (!more) break;
            tok = next;
        }
        if (spec && d_off > 0)
            std::fprintf(stderr, "saguaro mm3 serve: DSpark kept %lld of %lld drafts\n", d_acc, d_off);
        if (L != nullptr && L->windows > lk_w0)
            std::fprintf(stderr, "saguaro mm3 serve: prompt lookup: %lld rounds (%lld without a draft), %lld of its %lld "
                         "drafts kept (in the above)\n", L->windows - lk_w0, L->trusted - lk_t0, L->accepted - lk_a0,
                         L->offered - lk_o0);
        if (!fail.empty()) {
            std::fprintf(stderr, "mm3: %s\n", fail.c_str());
            maya::platform::protocol_printf("ERR %s\n", fail.c_str());
            finish = "cancel";
            state.clear();
            held.clear();
        }
        // PAUSE on the answer side: the request ended at the next token boundary and the conversation stands with
        // the tokens it wrote (the state holds them; the next prompt shares up to there), as hy4_main.cpp:1315's
        // note says it - `fail` set above means the cut was a GPU error's, not a pause's
        if (std::strcmp(finish, "cancel") == 0 && in.pause_req.load() && fail.empty())
            std::fprintf(stderr, "saguaro mm3 serve: paused at %lld answer tokens: the state is kept there\n",
                         produced);
        stat_line();
        const double t2 = now() * 1e3;
        const auto& se = m.stats();
        const long long look = se.profiled - s_dec.profiled, cpu = se.cpu_experts - s_dec.cpu_experts;
        maya::platform::protocol_printf("DONE %lld %zu %.1f %.1f %s %lld %lld %zu %lld %lld\n", produced, r.ids.size(), t1 - t0, t2 - t1,
                    finish, d_acc, d_off, from, look - cpu, look);
        if (!profile_out.empty()) {   // (this PC's routing learned: the next start places its experts by it)
            std::string perr;
            const std::string tmp = profile_out + ".tmp";
            if (!m.save_profile(tmp, perr) || !maya::ds4::os::replace_file(tmp, profile_out))
                std::fprintf(stderr, "mm3: the expert profile %s not saved %s\n", profile_out.c_str(), perr.c_str());
        }
        std::fprintf(stderr,
                     "saguaro mm3 serve: prompt %zu tokens = %zu reused + %zu read in %.0f ms (%.1f tok/s), %lld generated "
                     "in %.0f ms (%.2f tok/s); CPU lane %.1f%% of the experts\n",
                     r.ids.size(), from, r.ids.size() - from, t1 - t0,
                     t1 > t0 ? 1000.0 * (double) (r.ids.size() - from) / (t1 - t0) : 0.0, produced, t2 - t1,
                      t2 > t1 ? 1000.0 * (double) produced / (t2 - t1) : 0.0, look > 0 ? 100.0 * cpu / look : 0.0);
    }
    slots.finish();   // (S7: every conversation set aside during this run reached its file before the engine goes)
    return 0;
}

// --serve with --parallel N (N > 1): several conversations at once, as the GLM engine runs them (serve/server.py's
// multi protocol).  READY ... multi=<n>; GEN / GENI lines carry rid=<id> and every line a request causes carries it
// after its keyword (T <rid> <id>, PP <rid> ..., DONE <rid> ..., ERR <rid> ...); STOP <rid> ends one request, STOP
// alone all of them; PAUSE / PAUSE keep / PAUSE <rid> [keep] cut the same requests through the same stop flags and
// say the conversation is kept with what it read or wrote (serve/server.py's fair slices, its first-slice `keep`
// form and its rid tag included).  A request takes one of the n sequences (a KV cache each): the idle one whose
// tokens its prompt extends the most (only the rest is read), else the least recently used.  A prompt is read in
// chunks with a decode step of the running requests between two (not a prompt with pictures: the chunks' rows are
// its pictures'); the running requests decode together, a token each a step (Model::forward_rows; a request alone:
// the token path) - greedy, each request's tokens are its tokens alone (the CPU lane's experts aside: their last
// bits differ from the GPU's, and which experts the CPU lane takes depends on what runs beside).  No DSpark drafting.
int serve_multi(mm3::Model& m, const std::vector<int>& eos, int chunk, const std::string& kv_fmt,
                const std::string& profile_out, const std::string& pack = "") {
    const int N = m.seqs();
    serve_header(m, false, kv_fmt);
    SlotStore slots;   // (each conversation's cache: saved / read back as serve()'s one, the sequence bound first)
    if (const char* sd = ::mm3::env("MM3_SLOT_DIR")) {
        if (m.state_ok()) {
            slots.open(sd, m.state_id() + " pack=" + pack);
            slots.park_setup(m);   // (S7: the pool the parks are copied into, off this thread - one conversation's
        } else                     //  copy landing while the others decode is the whole point of --parallel here)
            SlotStore::note(m.state_refusal());
    }
    const bool abl_default = m.ablating();   // (a GEN without ablate=: as the engine started)
    // PLAN-pa10: the live read beat (the RHB line the server parses for QFN) from the chunk loop below
    maya::program::ReadBeat read_beat;
    // PLAN-nhs-other-engines: the batch stall detector (the no-hard-stalls rule ported from QFN's stall_watch.hpp).
    // This engine has no batch-window loop: the gap is measured from the last emitted token (window_done at the
    // T emit), and `decoding` is "a request is running" (wired once `run` exists, below).  The markers wrap the
    // operations the audit names: a conversation set aside, a cache's parked copy waited for, a conversation read
    // back, a prompt read's chunk.
    maya::program::BatchStallWatch stall_watch;
    maya::program::stall_watch_startup(stall_watch);   // (PLAN-nhs-other-engines: the detector says it is on, once)
    // (the same words as solo's: a STOP <rid> keeps that sequence's read (its state holds the tokens it read, the
    //  cancel DONE reports how far, release() hands the sequence back holding them, and the next request of that
    //  prompt takes the sequence whose tokens it extends the most) - P124j - and `pause` says the server's fair
    //  slices and priority cuts land through PAUSE <rid> [keep] the same way, the answer standing at the token it
    //  wrote; serve/server.py tags them with the rid because this line says multi=, and takes can_pause from the word)
    maya::platform::protocol_printf("READY %d stop pause multi=%d keepread\n", m.max_ctx(), N);
    std::fprintf(stderr, "saguaro mm3 serve: %d conversations at once (--parallel); GEN <max_new> [keys] rid=<id> <ids>; "
                         "STOP <rid>, PAUSE <rid>, STOP, PAUSE, QUIT\n", N);
#if defined(SIGPIPE)
    std::signal(SIGPIPE, SIG_IGN);
#endif
    Lines in;
    in.start();
    struct Held {
        long long start;
        uint64_t hash;
    };
    struct Seq {
        std::vector<int> state;   // the tokens in its cache, positions 0 ..
        std::vector<Held> held;   // the pictures in its cache
        bool abl = false;         // its cache read with the --ablate projection (set by each request it takes)
        bool busy = false;
        unsigned long long used = 0;
    };
    std::vector<Seq> seqs((size_t) N);
    unsigned long long clock = 0, counter = 0;
    struct Gen {
        int rid = -1, seq = 0;
        Req r;
        std::mt19937_64 rng;
        long long produced = 0;
        const char* finish = "length";
        bool in_think = false, done = false, use_c = false;
        bool shown = false;        // (tok written, not read yet)
        bool flight = false;       // (tok in the pipeline)
        bool cut_paused = false;   // a PAUSE, not a plain STOP, ended it (finish()'s note says which)
        int tok = -1;              // the next token: written at the next step, then read
        size_t from = 0;
        double t0 = 0, t1 = 0;
        double gap_ms = 0;       // (decode steps of the others taken inside its read: out of its PP / DONE ms)
        long long d_acc = 0, d_off = 0;   // (its own drafts kept / offered: none - serve_multi has no drafter)
        long prof0 = 0, cpu0 = 0;  // (the engine's routings / CPU lane experts when its decode began)
        mm3::Cands cd;
    };
    std::vector<std::unique_ptr<Gen>> run;
    // PLAN-nhs-other-engines: the stall detector's "requests were decoding" - a request is running (done ones
    // leave at the next sweep)
    stall_watch.decoding = [&run] {
        return std::any_of(run.begin(), run.end(), [](const std::unique_ptr<Gen>& g) { return !g->done; });
    };
    std::deque<std::string> waiting;   // GEN lines no idle sequence could take yet
    maya::restore::Deferred<std::string> deferred;   // GEN lines waiting for their conversation's read
    const bool full_env = std::getenv("MM3_FULL_LOGITS") != nullptr;
    const int V = m.vocab();
    std::vector<float> lg, lg1((size_t) V);
    std::vector<std::pair<int, float>> top;
    std::vector<float> ex;
    // (the Monitor's STAT line: everything decoded since the engine was last idle)
    unsigned long long multi_n = 0;
    double busy_t0 = 0;
    mm3::Stats busy_s0;
    auto stat_line = [&]() {
        const auto& s = m.stats();
        const double ms = now() * 1e3 - busy_t0, n = (double) std::max(1ULL, multi_n);
        const double xp = (double) (s.profiled - busy_s0.profiled), cx = (double) (s.cpu_experts - busy_s0.cpu_experts);
        maya::platform::protocol_printf("STAT tok_s=%.2f ms_tok=%.2f vram_hit=%.4f cpu=%.3f vram_used=%ld ram_used=%ld vram_gb=%.2f "
                    "ram_gb=%.2f %s=%.3f %s=0 promo=%.3f disk_gb=%.2f active=%zu\n",
                    ms > 0 ? 1000.0 * (double) multi_n / ms : 0.0, ms / n, xp > 0 ? 1.0 - cx / xp : 1.0, cx / n,
                    s.resident, s.pooled, s.vram_gb, s.pinned_gb, s.pooled ? "ram_fetch" : "disk",
                    (double) (s.staged - busy_s0.staged) / n,   // (parity 14: the named tier's real host-fetch lane:
                    s.pooled ? "disk" : "ram_fetch",            //  staged copies - the other tier carries none)
                    (double) (s.promoted - busy_s0.promoted) / n,
                    std::max(0.0, s.all_gb - s.vram_gb - s.pinned_gb), run.size());
    };
    auto release = [&](int s) {
        seqs[(size_t) s].busy = false;
        seqs[(size_t) s].used = ++clock;
        m.set_turbo(s, 0, 0);   // PLAN-turbo-live: its request's bars end with it; the next one sets its own
    };
    // a request's end: its DONE line (the engine's counters over its decode are shared with the others meanwhile)
    auto finish = [&](Gen& g) {
        const double t2 = now() * 1e3;
        const auto& se = m.stats();
        const long long look = se.profiled - g.prof0, cpu = se.cpu_experts - g.cpu0;
        // (its read's own ms: the decode steps of the others between its chunks are not read time; the drafts fields
        //  are its own counters - real, and zero: this path has no drafter, unlike serve()'s DSpark / lookup)
        maya::platform::protocol_printf("DONE %d %lld %zu %.1f %.1f %s %lld %lld %zu %lld %lld\n", g.rid, g.produced, g.r.ids.size(),
                    g.t1 - g.t0 - g.gap_ms, t2 - g.t1, g.finish, g.d_acc, g.d_off, g.from, look - cpu, look);
        // PAUSE on the answer side: its conversation keeps the written tokens in its sequence - the next prompt that
        // continues them takes the sequence whose tokens it extends the most, as a finished turn's do (a STOP's
        // cancel clears nothing either)
        if (g.cut_paused)
            std::fprintf(stderr, "saguaro mm3 serve: request %d paused at %lld answer tokens: the state is kept "
                                 "there\n", g.rid, g.produced);
        std::fprintf(stderr,
                     "saguaro mm3 serve: request %d (sequence %d): prompt %zu tokens = %zu reused + %zu read in %.0f ms, "
                     "%lld generated in %.0f ms (%.2f tok/s, %zu running) - %s\n",
                     g.rid, g.seq, g.r.ids.size(), g.from, g.r.ids.size() - g.from, g.t1 - g.t0, g.produced, t2 - g.t1,
                     t2 > g.t1 ? 1000.0 * (double) g.produced / (t2 - g.t1) : 0.0, run.size(), g.finish);
        release(g.seq);
        in.forget(g.rid);
        g.done = true;
    };
    auto emit = [&](Gen& g, int t) -> bool {
        maya::platform::protocol_printf("T %d %d\n", g.rid, t);
        stall_watch.window_done(std::chrono::steady_clock::now());   // (PLAN-nhs-other-engines: a token went out - the gap resets)
        ++g.produced;
        ++multi_n;
        if (g.in_think && t == g.r.think_end) g.in_think = false;
        if (multi_n % 8 == 0) stat_line();
        for (int e : eos)
            if (t == e) {
                g.finish = "stop";
                return false;
            }
        return g.produced < g.r.max_new && (int) seqs[(size_t) g.seq].state.size() < m.max_ctx();
    };
    auto sweep = [&]() {
        run.erase(std::remove_if(run.begin(), run.end(), [](const std::unique_ptr<Gen>& p) { return p->done; }),
                  run.end());
        if (!run.empty()) return;
        in.stop.store(false);   // (a STOP for all: every request it found has ended)
        in.pause_all.store(false);   // (... and the same for a bare PAUSE: its note flag says so no longer)
        in.pause_req.store(false);
        in.pause_keep.store(false);
        if (!profile_out.empty()) {   // (this PC's routing learned: the next start places its experts by it)
            std::string perr;
            const std::string tmp = profile_out + ".tmp";
            if (!m.save_profile(tmp, perr) || !maya::ds4::os::replace_file(tmp, profile_out))
                std::fprintf(stderr, "mm3: the expert profile %s not saved %s\n", profile_out.c_str(), perr.c_str());
        }
    };
    // the tokens drawn and not written yet: written (T lines); a request that ends there finishes
    auto show = [&]() {
        for (auto& gp : run) {
            Gen& g = *gp;
            if (g.done || g.flight || g.shown) continue;
            if (in.stop.load() || in.stopped(g.rid)) {
                g.finish = "cancel";
                g.cut_paused = in.paused(g.rid);   // (the note in finish() says which word armed this cut)
                finish(g);
                continue;
            }
            if (g.in_think && (g.produced >= g.r.think_budget || in.wrap.load()) && g.tok != g.r.think_end)
                g.tok = g.r.think_end;   // (the budget, or WRAP)
            if (!emit(g, g.tok)) {
                finish(g);
                continue;
            }
            g.shown = true;
        }
    };
    // the requests whose written token is to be read
    auto ready = [&]() {
        std::vector<Gen*> v;
        for (auto& gp : run)
            if (!gp->done && !gp->flight && gp->shown) v.push_back(gp.get());
        return v;
    };
    // rows' tokens, sequences, positions, and each one's candidates (the penalised ids of the history with its token)
    auto rows_of = [&](const std::vector<Gen*>& rows, std::vector<int>& ids, std::vector<int>& sq, std::vector<int>& ps) {
        ids.clear();
        sq.clear();
        ps.clear();
        for (Gen* gp : rows) {
            Gen& g = *gp;
            const std::vector<int>& st = seqs[(size_t) g.seq].state;
            ids.push_back(g.tok);
            sq.push_back(g.seq);
            ps.push_back((int) st.size());
            g.use_c = !full_env && cands_for(g.r, st, std::vector<int>(1, g.tok), g.cd);
        }
    };
    // a request's token read, its logits back: the next token drawn
    auto took = [&](Gen& g, const float* row) {
        std::vector<int>& st = seqs[(size_t) g.seq].state;
        st.push_back(g.tok);
        if (g.use_c) {   // (as Model::forward_cands on the layer split: the row's candidates on the host)
            mm3::host_cands(row, V, g.cd.kc, g.cd.extra, top, ex);
            g.tok = draw(dist_c(top, g.cd.extra, ex, g.r, st), g.rng);
        } else {
            g.tok = draw(dist(row, V, g.r, st), g.rng);
        }
        g.shown = false;
        g.flight = false;
    };
    auto failed = [&](Gen& g, const std::string& err) {   // (its cache may hold part of the step: read again)
        maya::platform::protocol_printf("ERR %d %s\n", g.rid, err.c_str());
        seqs[(size_t) g.seq].state.clear();
        seqs[(size_t) g.seq].held.clear();
        g.flight = false;
        g.finish = "cancel";
        finish(g);
    };
    // a decode step: the written tokens of every request going on read together (Model::forward_rows)
    std::vector<int> ids_, sq_, ps_;
    // (SAGUARO_MM3_ELASTIC) a row whose conversation needs index keys the GPUs cannot give: that request alone fails
    auto room = [&](std::vector<Gen*>& rows) {
        std::string err;
        rows.erase(std::remove_if(rows.begin(), rows.end(), [&](Gen* gp) {
                       const int pos = (int) seqs[(size_t) gp->seq].state.size();
                       if (m.ctx_room(gp->seq) > pos || m.ctx_fit(gp->seq, pos + 1, err)) return false;
                       std::fprintf(stderr, "mm3: %s\n", err.c_str());
                       failed(*gp, err);
                       return true;
                   }), rows.end());
    };
    auto feed = [&](std::vector<Gen*> rows) {
        room(rows);
        if (rows.empty()) return;
        rows_of(rows, ids_, sq_, ps_);
        lg.resize(rows.size() * (size_t) V);
        std::string err;
        if (!m.forward_rows(ids_.data(), sq_.data(), ps_.data(), (int) rows.size(), lg.data(), err)) {
            std::fprintf(stderr, "mm3: %s\n", err.c_str());
            for (Gen* gp : rows) failed(*gp, err);
        } else {
            for (size_t i = 0; i < rows.size(); ++i) took(*rows[i], lg.data() + i * (size_t) V);
        }
    };
    auto step = [&]() {
        show();
        feed(ready());
        sweep();
    };
    // a layer split's pipeline (Model::pipe_tick; SAGUARO_MM3_PIPE=0: off - the requests read together instead): each
    // tick a group of the ready requests enters the first GPU - about 1 / stages of all the requests, so the GPUs each
    // hold one - and the groups past the last GPU draw their next tokens
    const int stages = mm3::env("MM3_PIPE") && std::atoi(mm3::env("MM3_PIPE")) == 0 ? 1 : m.pipe_stages();
    std::map<int, std::vector<Gen*>> groups;
    int ptag = 0;
    auto pipe_fail = [&](const std::string& err, std::vector<Gen*> also) {
        std::fprintf(stderr, "mm3: %s\n", err.c_str());
        for (auto& kv : groups) also.insert(also.end(), kv.second.begin(), kv.second.end());
        groups.clear();
        m.pipe_drop();
        for (Gen* gp : also)
            if (!gp->done) failed(*gp, err);
    };
    auto tick = [&](const std::vector<Gen*>& group) {
        std::string err;
        int tag = -1;
        if (!group.empty()) {
            rows_of(group, ids_, sq_, ps_);
            tag = ++ptag;
            groups[tag] = group;
            for (Gen* gp : group) gp->flight = true;
        }
        if (!m.pipe_tick(ids_.data(), sq_.data(), ps_.data(), (int) group.size(), tag, err)) {
            pipe_fail(err, {});
            return;
        }
        std::vector<float> lgp;
        while (m.pipe_take(tag, lgp)) {
            auto it = groups.find(tag);
            if (it == groups.end()) continue;
            for (size_t i = 0; i < it->second.size(); ++i) took(*it->second[i], lgp.data() + i * (size_t) V);
            groups.erase(it);
        }
    };
    auto drain = [&]() {   // (before a prompt's read: every group out of the pipeline)
        while (m.pipe_busy() > 0) tick({});
    };
    auto pipe_step = [&]() {
        show();
        std::vector<Gen*> rows = ready();
        for (Gen* gp : rows) {   // (SAGUARO_MM3_ELASTIC: index keys past the free VRAM - the pipeline empty first)
            const int pos = (int) seqs[(size_t) gp->seq].state.size();
            std::string err;
            if (m.pipe_busy() > 0 && m.ctx_room(gp->seq) <= pos && !m.ctx_fit(gp->seq, pos + 1, err)) {
                drain();
                return;
            }
        }
        if (m.pipe_busy() == 0) room(rows);
        if (m.pipe_busy() == 0 && rows.size() <= 1) {   // (a request alone: the token path)
            feed(rows);
            sweep();
            return;
        }
        const int free_ = std::max(1, stages - std::min(stages - 1, m.pipe_busy()));
        size_t n = std::min<size_t>(rows.size(), (rows.size() + (size_t) free_ - 1) / (size_t) free_);
        n = std::min<size_t>(n, 16);
        rows.resize(n);
        tick(rows);
        sweep();
    };
    auto idle_seq = [&]() {
        for (const Seq& s : seqs)
            if (!s.busy) return true;
        return false;
    };
    // a GEN / GENI line: its sequence, its prompt read, its first token drawn - then it runs with the others
    auto admit = [&](const std::string& line) {
        Req r;
        std::string err;
        const bool geni = line.rfind("GENI ", 0) == 0;
        const bool parsed = parse_gen(line, r) && !(geni && r.file.empty());
        if (r.rid < 0) {
            maya::platform::protocol_printf("ERR expected rid=<id> in each GEN line (this engine runs %d conversations at once)\n", N);
            return;
        }
        auto refuse = [&](const std::string& why) {
            maya::platform::protocol_printf("ERR %d %s\n", r.rid, why.c_str());
            maya::platform::protocol_printf("DONE %d 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", r.rid, r.ids.size());
            in.forget(r.rid);
        };
        if (!parsed) return refuse("expected: GEN <max_new> [keys] <id,id,...> (GENI: the pictures' file before the ids)");
        if (in.stopped(r.rid)) {   // (stopped while it waited)
            maya::platform::protocol_printf("DONE %d 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", r.rid, r.ids.size());
            in.forget(r.rid);   // (... and its PAUSE <rid>, if the cut said pause: nothing here was kept or lost)
            return;
        }
        std::vector<Pic> pics;
        if (!r.file.empty() && !read_pics(r.file, pics, err)) return refuse(err);
        if ((long long) r.ids.size() + std::max(0LL, r.max_new) > m.max_ctx())
            return refuse("the prompt (" + std::to_string(r.ids.size()) + " tokens) and max_new " +
                          std::to_string(r.max_new) + " are more than the context " + std::to_string(m.max_ctx()));
        // the sequence: idle, the longest shared start (the last token always read again: its logits are this
        // request's first; a picture before it in either must be in both, at the same place), else least recently
        // used - a short shared start never takes a longer conversation's cache while one drops nothing (pick_slot)
        const bool abl = m.ablate_loaded() && (r.ablate >= 0 ? r.ablate != 0 : abl_default);
        std::vector<mm3::SlotView> views((size_t) N);
        for (int s = 0; s < N; ++s) {
            const Seq& S = seqs[(size_t) s];
            views[(size_t) s].busy = S.busy;
            views[(size_t) s].size = S.state.size();
            views[(size_t) s].used = S.used;
            if (S.busy) continue;
            size_t from = 0;
            while (from < S.state.size() && from + 1 < r.ids.size() && S.state[from] == r.ids[from]) ++from;
            if (S.abl != abl) from = 0;   // (abliteration: the other setting's cache shares nothing)
            for (const Held& q : S.held)
                if (q.start < (long long) from && std::none_of(pics.begin(), pics.end(), [&](const Pic& x) {
                        return x.start == q.start && x.hash == q.hash;
                    }))
                    from = (size_t) q.start;
            for (const Pic& x : pics)
                if (x.start < (long long) from && std::none_of(S.held.begin(), S.held.end(), [&](const Held& q) {
                        return x.start == q.start && x.hash == q.hash;
                    }))
                    from = (size_t) x.start;
            views[(size_t) s].from = from;
        }
        const int best = mm3::pick_slot(views);
        const size_t bfrom = best >= 0 ? views[(size_t) best].from : 0;
        if (best < 0) {   // (every sequence busy - the server sends at most n at once: after one ends)
            waiting.push_back(line);
            return;
        }
        // (its kept conversation's file not read yet: the read posted, the line set aside while the others decode;
        //  it comes back once the read has landed.  Speculative - load()'s own pick may differ, then it reads that
        //  file itself.  Pictures' and abliterated requests skip load().)
        if (maya::restore::kMemStream && slots.on && r.file.empty() && !abl) {
            size_t bl = 0;
            const int sbest = slots.pick(r.ids, bfrom, bl);
            if (sbest >= 0) {
                const std::string& bin = slots.slots[(size_t) sbest].bin;
                if (slots.restores.want(bin)) {
                    deferred.add(bin, line);
                    return;
                }
            }
        }
        if (stages > 1) drain();   // (the pipeline empty: the prompt's forwards and its pictures use every GPU)
        if (run.empty()) {   // (a STOP for all before this request: nothing it could stop)
            in.stop.store(false);
            in.pause_all.store(false);
            in.pause_req.store(false);
            in.pause_keep.store(false);
        }
        Seq& S = seqs[(size_t) best];
        size_t bfrom2 = bfrom;
        if (slots.on && !abl && pics.empty()) {   // (as serve(): the cache it drops set aside, a saved one read back)
            m.bind(best);
            if (bfrom + slots.min_tokens / 2 < S.state.size() && S.held.empty()) {
                // PLAN-nhs-other-engines: the pool's park is off this thread; the inline fallback (no room in the
                // pool, a park that could not start) is the part that can hold the loop
                maya::program::BatchStallPhase _stp(stall_watch, "a conversation set aside (the state copied out of the cards)");
                slots.save(m, S.state, best);
            }
        }
        // (S7: the park of THIS sequence's cache lands its copy before this request reads into those rows - the
        //  conversations decoding beside it keep running, and their parks (and every park's file write) run behind)
        {
            maya::program::BatchStallPhase _stp(stall_watch, "a cache's parked copy waited for");   // (PLAN-nhs-other-engines)
            slots.await_cache(best);
        }
        if (slots.on && !abl && pics.empty()) {
            std::vector<int> got;
            int lr = 0;
            {
                maya::program::BatchStallPhase _stp(stall_watch, "a conversation read back into its cache");   // (PLAN-nhs-other-engines)
                lr = slots.load(m, r.ids, bfrom, got);
            }
            if (lr > 0) {
                S.state = std::move(got);
                S.held.clear();
                bfrom2 = S.state.size();
            } else if (lr < 0) {
                S.state.clear();
                S.held.clear();
                bfrom2 = 0;
            }
        }
        S.busy = true;
        auto gp = std::make_unique<Gen>();
        Gen& g = *gp;
        g.rid = r.rid;
        g.seq = best;
        g.r = std::move(r);
        g.t0 = now() * 1e3;
        g.from = bfrom2;
        const std::vector<int>& ids = g.r.ids;
        S.state.resize(bfrom2);
        S.held.clear();
        S.abl = abl;
        if (!m.ctx_fit(best, (int) ids.size(), err)) {   // (SAGUARO_MM3_ELASTIC: its index keys' VRAM, the rest given back)
            maya::platform::protocol_printf("ERR %d %s\n", g.rid, err.c_str());
            maya::platform::protocol_printf("DONE %d 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", g.rid, ids.size());
            S.state.clear();
            release(best);
            in.forget(g.rid);
            return;
        }
        m.bind(best);
        m.set_ablate(abl);
        // PLAN-turbo-live: this request's lossy options go on its conversation for its whole answer (release()
        // clears them again when it ends - the others decoding beside it keep theirs).  Absent: 0/off, exact.
        m.set_turbo(best, g.r.turbo_drop, g.r.turbo_skip);
        std::vector<mm3::Model::Image> rows;
        if (!(pics.empty() && std::find(ids.begin(), ids.end(), m.vision() ? m.vision()->image_token : -1) ==
                                  ids.end()) &&
            !picture_rows(m, pics, ids, bfrom2, rows, err)) {
            release(best);
            return refuse(err);
        }
        for (const Pic& x : pics) S.held.push_back({x.start, x.hash});
        const bool between = rows.empty();   // (decode steps of the others between its chunks)
        m.bind(best);
        m.set_images(std::move(rows));
        const int C = std::max(1, m.chunk() > 0 ? m.chunk() : chunk);
        const int W = (int) std::max<int64_t>(1, maya::program::even_chunk((int64_t) (ids.size() - bfrom2), C));   // (PF1)
        const auto s_pre = m.stats();   // (the read's routing base: a cancelled read reports it, as finish() the decode's)
        bool ok = true, cancel = false;
        // (int-134: the live beat within a chunk - the layers tick, read_layers.hpp; the steps between are out)
        maya::program::read_layers::Beats layer_beats(read_beat, g.rid, (int64_t) bfrom2, (int64_t) ids.size(),
                                                      (int64_t) m.n_layers(),
                                                      [&] { return now() * 1e3 - g.t0 - g.gap_ms; });
        for (size_t a = bfrom2; a < ids.size();) {
            // PLAN-nhs-other-engines: one chunk's forward - the others' decode steps run between the chunks, so a
            // chunk that holds the loop past the bar is named
            maya::program::BatchStallPhase _stp(stall_watch, "a prompt read's chunk");
            const int T = (int) std::min<size_t>((size_t) W, ids.size() - a);
            const bool last = a + (size_t) T == ids.size();
            if (last) g.use_c = !full_env && cands_for(g.r, ids, {}, g.cd);   // (the first token's history: the prompt)
            m.bind(best);
            if (!m.forward(ids.data() + a, T, (int) a, last ? 1 : 0, last ? lg1.data() : nullptr, err)) {
                ok = false;
                break;
            }
            S.state.insert(S.state.end(), ids.begin() + (long) a, ids.begin() + (long) a + T);
            a += (size_t) T;
            const double ms = now() * 1e3 - g.t0 - g.gap_ms;   // (the read's own time: the steps between are out)
            // (parity 1: new_read= / read_ms=, QFN's meaning - this read's own tokens and its own running time)
            maya::platform::protocol_printf("PP %d %zu %zu %.1f %.1f %zu new_read=%zu read_ms=%.1f\n", g.rid, a, ids.size(), ms,
                        ms > 0 ? 1000.0 * (double) (a - bfrom2) / ms : 0.0, bfrom2, a - bfrom2, ms);
            // (PLAN-pa10: the live beat - the chunk just finished is [a - T, a))
            read_beat.beat(g.rid, (long long) (a - bfrom2), (long long) (ids.size() - bfrom2), (long long) bfrom2,
                           ms, 0.0, (long long) (a - (size_t) T), (long long) T);
            // (P124j: the STOP is taken after the LAST chunk too - before, `last` broke to decode first;
            //  the cancel path below keeps what this request read)
            if (in.stop.load() || in.stopped(g.rid)) {
                cancel = true;
                break;
            }
            if (last) break;
            if (between && !run.empty()) {   // (the running requests' next token: the read waits, its clock does not)
                const double tg = now() * 1e3;
                step();
                g.gap_ms += now() * 1e3 - tg;
            }
        }
        m.set_images({});
        m.read_end();
        g.t1 = now() * 1e3;
        if (!ok) {
            maya::platform::protocol_printf("ERR %d %s\n", g.rid, err.c_str());
            // (parity 3: the read that partly happened: its real end - the time it ran and the base it read from)
            maya::platform::protocol_printf("DONE %d 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", g.rid, ids.size(), g.t1 - g.t0 - g.gap_ms, bfrom2);
            S.state.clear();
            S.held.clear();
            release(best);
            in.forget(g.rid);
            return;
        }
        if (cancel) {
            // (P124r nit 3: the cancelled read reports its OWN expert counters, as finish() reports the decode's -
            //  what its forwards routed, in VRAM and all; the literal 0 0 hid them)
            const auto& se = m.stats();
            const long long look = se.profiled - s_pre.profiled, cpu = se.cpu_experts - s_pre.cpu_experts;
            maya::platform::protocol_printf("DONE %d 0 %zu %.1f 0.0 cancel 0 0 %zu %lld %lld\n", g.rid, ids.size(),
                        g.t1 - g.t0 - g.gap_ms, bfrom2, look - cpu, look);
            // PAUSE on the read side: the cut landed where a STOP <rid> lands and the sequence keeps the tokens it
            // read (P124j, as above) - the note says which word ended it
            if (in.paused(g.rid))
                std::fprintf(stderr,
                             "saguaro mm3 serve: request %d paused at %zu of %zu prompt tokens: the conversation is "
                             "kept there\n",
                             g.rid, S.state.size(), ids.size());
            release(best);
            in.forget(g.rid);
            return;
        }
        // (a request's own seed alone, as with one conversation: the same seed, the same answer)
        ++counter;
        g.rng.seed(g.r.seed != 0 ? g.r.seed : 0x9E3779B97F4A7C15ull * counter);
        g.in_think = g.r.think_budget > 0 && g.r.think_end >= 0;
        if (g.use_c) {
            mm3::host_cands(lg1.data(), V, g.cd.kc, g.cd.extra, top, ex);
            g.tok = draw(dist_c(top, g.cd.extra, ex, g.r, S.state), g.rng);
        } else {
            g.tok = draw(dist(lg1.data(), V, g.r, S.state), g.rng);
        }
        if (run.empty()) {   // (the STAT lines' window: from the engine's first busy moment)
            busy_t0 = now() * 1e3;
            busy_s0 = m.stats();
            multi_n = 0;
        }
        const auto& s = m.stats();
        g.prof0 = s.profiled;
        g.cpu0 = s.cpu_experts;
        run.push_back(std::move(gp));
    };
    bool quit = false;
    auto handle = [&](const std::string& l) {
        if (l == "QUIT") {
            quit = true;
        } else if (l.rfind("GEN ", 0) == 0 || l.rfind("GENI ", 0) == 0) {
            (void) m.late_check(false);   // (#1026: what the requests before allocated, against the reserve)
            admit(l);
        } else {
            maya::platform::protocol_printf("ERR unsupported command '%s' (GEN, GENI, STOP, PAUSE and QUIT)\n",
                        l.substr(0, l.find(' ')).c_str());
        }
    };
    // kv-priority (Ken 12-07 RULE context-wins-over-caches): the relief a growing conversation's K/V takes from
    // before its elastic host K/V's pin refuses - the idle conversations' pinned host K/V, least recently used
    // first, never the growing one (it is the request being admitted).  Each victim gives its whole elastic host
    // K/V back to the OS (m.kvh_release_conv, which syncs the cards quiet first) and its serve-side cache is
    // cleared, so it reads from token 0 - or its saved file, slots.load's own - when it comes back: "parked
    // first under pressure".  The expert RAM tier and the index cache's host tier are NOT walked (the inventory,
    // scratch/kvp-mm3/inventory.md): each is ONE pinned region with no granular give-back, and the setup sizes
    // them (saguaro.py's mm3_context_limit / mm3_recommended_context).  serve()'s single sequence has no idle
    // conversation to take from, so only this multi-conversation loop registers the walk.  It runs on the serve
    // thread only - every ctx_ensure caller (admit, the decode steps, state_load's copy, :495) is this thread -
    // so the seqs it walks need no lock.
    mm3::set_kv_relief([&](uint64_t bytes, int growing) -> uint64_t {
        std::vector<int> order(seqs.size());
        for (size_t i = 0; i < seqs.size(); ++i) order[i] = (int) i;
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return seqs[(size_t) a].used < seqs[(size_t) b].used; });
        uint64_t got = 0;
        for (int s : order) {
            if (got >= bytes) break;
            if (s == growing || seqs[(size_t) s].busy) continue;   // (never the growing conversation, nor a running one)
            const size_t freed = m.kvh_release_conv(s);
            if (freed == 0) continue;                              // (nothing pinned here)
            seqs[(size_t) s].state.clear();                        // (its cache is gone: it reads from token 0, or its file, on)
            seqs[(size_t) s].held.clear();
            got += freed;
            std::fprintf(stderr,
                         "saguaro mm3: KV streaming: conversation %d gave %.2f MB of pinned host K / V back to "
                         "conversation %d's grow (%.2f of %.2f MB asked)\n",
                         s, (double) freed / 1048576.0, growing, (double) got / 1048576.0,
                         (double) bytes / 1048576.0);
        }
        return got;
    });
    struct KvReliefScope {
        ~KvReliefScope() { mm3::set_kv_relief(nullptr); }
    } kv_relief_scope;
    std::string line;
    while (!quit) {
        if (run.empty() && waiting.empty() && deferred.empty() && !m.ctx_give(0.25)) {
            if (!in.next(line)) break;   // (idle: experts back, then wait for a line - nothing running, waiting,
            handle(line);                //  or deferred for a read)
        }
        while (!quit && in.try_next(line)) handle(line);
        if (quit) break;
        slots.reap_restores();
        deferred.release(slots.restores, [&](std::string l) { waiting.push_back(std::move(l)); });
        while (!waiting.empty() && idle_seq()) {
            line = std::move(waiting.front());
            waiting.pop_front();
            admit(line);
        }
        if (!run.empty()) stages > 1 ? pipe_step() : step();
        else if (waiting.empty() && deferred.empty() && in.ended()) break;
        else if (run.empty() && (!waiting.empty() || !deferred.empty()))
            slots.restores.pool.wait_any(25);   // (only reads to wait for: the next landing, input re-polled)
    }
    // (A2: QUIT with requests still running - the server sends STOP first - ends them at their next step as a STOP
    //  does, each keeping the tokens it wrote, so their conversations are saved below too; before, QUIT left the
    //  loop at once and every busy conversation was lost)
    if (quit && !run.empty()) {
        in.stop.store(true);
        for (int k = 0; k < 256 && !run.empty(); ++k) stages > 1 ? pipe_step() : step();
    }
    if (slots.on) {   // (the engine ends - the server's unload: each idle conversation's cache saved for the next start)
        if (stages > 1) drain();
        std::vector<int> todo;
        uint64_t est = 0;
        for (int s = 0; s < N; ++s)
            if (!seqs[(size_t) s].busy && seqs[(size_t) s].held.empty() && !seqs[(size_t) s].abl &&
                slots.would_save(seqs[(size_t) s].state)) {
                todo.push_back(s);
                est += m.park_bytes((int) seqs[(size_t) s].state.size()) + (64ull << 20);
            }
        if (!todo.empty()) {   // (A2 item 2: the exit's estimate, the server waits that long; past it none starts)
            maya::exit_save::Exit ex("mm3 sessions", est, todo.size());
            size_t n = 0;
            for (int s : todo) {
                if (!ex.time_left()) {
                    ex.skipped();
                    continue;
                }
                m.bind(s);
                slots.save(m, seqs[(size_t) s].state, s);   // (S7: parked, and the parks of the sequences land one
                ++n;                                        //  after the other off this thread)
            }
            slots.finish();
            ex.finish(n);
        }
    }
    slots.finish();   // (... and all of them are on disk before the engine goes)
    return 0;
}

// --rows-check G with --parallel N (2 or more) and --ids: forward_rows against each token alone.  Sequence s reads part
// s of the ids (N equal parts); then G steps, each first every sequence's token alone (bind + forward, the token path)
// and then the same tokens together (forward_rows: 2 sequences on the even steps, all N on the odd ones) - the
// logits compared bit for bit - and each sequence's greedy token next.  Run it with the CPU lane off (--cpu-threads -1):
// the lane's experts may come out with other last bits.
int rows_check(mm3::Model& m, const std::vector<int>& ids, int steps) {
    const int N = m.seqs(), V = m.vocab();
    if (N < 2 || (int) ids.size() < 2 * N) {
        std::fprintf(stderr, "--rows-check: --parallel 2 or more, and --ids with at least 2 tokens a sequence\n");
        return 2;
    }
    const size_t part = ids.size() / (size_t) N;
    std::vector<int> tok((size_t) N), pos((size_t) N);
    std::vector<float> one((size_t) N * V), rows((size_t) N * V);
    std::string err;
    auto argmax = [&](const float* r) { return (int) (std::max_element(r, r + V) - r); };
    for (int s = 0; s < N; ++s) {
        m.bind(s);
        if (!m.forward(ids.data() + (size_t) s * part, (int) part, 0, 1, one.data(), err)) {
            std::fprintf(stderr, "saguaro mm3: %s\n", err.c_str());
            return 1;
        }
        tok[(size_t) s] = argmax(one.data());
        pos[(size_t) s] = (int) part;
    }
    long bad = 0;
    for (int k = 0; k < steps; ++k) {
        const int R = k % 2 == 0 ? 2 : N;
        std::vector<int> sq((size_t) R);
        for (int r = 0; r < R; ++r) {
            sq[(size_t) r] = R == N ? r : (k / 2 + r) % N;   // (the pairs move through the sequences)
            m.bind(sq[(size_t) r]);
            if (!m.forward(&tok[(size_t) sq[(size_t) r]], 1, pos[(size_t) sq[(size_t) r]], 1,
                           one.data() + (size_t) r * V, err)) {
                std::fprintf(stderr, "saguaro mm3: %s\n", err.c_str());
                return 1;
            }
        }
        std::vector<int> t((size_t) R), p((size_t) R);
        for (int r = 0; r < R; ++r) {
            t[(size_t) r] = tok[(size_t) sq[(size_t) r]];
            p[(size_t) r] = pos[(size_t) sq[(size_t) r]];
        }
        if (!m.forward_rows(t.data(), sq.data(), p.data(), R, rows.data(), err)) {
            std::fprintf(stderr, "saguaro mm3: %s\n", err.c_str());
            return 1;
        }
        int same = 0;
        float worst = 0.0f;
        for (int r = 0; r < R; ++r) {
            const float* a = one.data() + (size_t) r * V;
            const float* b = rows.data() + (size_t) r * V;
            same += std::memcmp(a, b, (size_t) V * 4) == 0;
            for (int i = 0; i < V; ++i) worst = std::max(worst, std::fabs(a[i] - b[i]));
            tok[(size_t) sq[(size_t) r]] = argmax(a);
            ++pos[(size_t) sq[(size_t) r]];
        }
        bad += R - same;
        maya::platform::protocol_printf("rows check: step %d, %d rows: %d bit for bit, max |diff| %g\n", k, R, same, worst);
    }
    // a layer split's pipeline (Model::pipe_tick): each step every sequence's token alone first, then the same tokens
    // as groups through the pipeline - the even steps one sequence a group, the odd ones two - entering a tick apart
    for (int k = 0; k < steps && m.pipe_stages() > 1; ++k) {
        for (int s = 0; s < N; ++s) {
            m.bind(s);
            if (!m.forward(&tok[(size_t) s], 1, pos[(size_t) s], 1, one.data() + (size_t) s * V, err)) {
                std::fprintf(stderr, "saguaro mm3: %s\n", err.c_str());
                return 1;
            }
        }
        const int gs = k % 2 == 0 ? 1 : 2;
        for (int s0 = 0, tag = 0; s0 < N || m.pipe_busy() > 0; s0 += gs, ++tag) {
            const int n = s0 < N ? std::min(gs, N - s0) : 0;
            std::vector<int> sq((size_t) n), t((size_t) n), p((size_t) n);
            for (int i = 0; i < n; ++i) {
                sq[(size_t) i] = s0 + i;
                t[(size_t) i] = tok[(size_t) (s0 + i)];
                p[(size_t) i] = pos[(size_t) (s0 + i)];
            }
            if (!m.pipe_tick(t.data(), sq.data(), p.data(), n, n ? s0 : -1, err)) {
                std::fprintf(stderr, "saguaro mm3: %s\n", err.c_str());
                return 1;
            }
            int first;
            std::vector<float> lgp;
            while (m.pipe_take(first, lgp))
                for (size_t i = 0; i < lgp.size() / (size_t) V; ++i)
                    std::memcpy(rows.data() + (size_t) (first + (int) i) * V, lgp.data() + i * V, (size_t) V * 4);
        }
        int same = 0;
        float worst = 0.0f;
        for (int s = 0; s < N; ++s) {
            const float* a = one.data() + (size_t) s * V;
            const float* b = rows.data() + (size_t) s * V;
            same += std::memcmp(a, b, (size_t) V * 4) == 0;
            for (int i = 0; i < V; ++i) worst = std::max(worst, std::fabs(a[i] - b[i]));
            tok[(size_t) s] = argmax(a);
            ++pos[(size_t) s];
        }
        bad += N - same;
        maya::platform::protocol_printf("rows check: pipeline step %d (%d GPUs, groups of %d): %d of %d bit for bit, max |diff| %g\n", k,
                    m.pipe_stages(), gs, same, N, worst);
    }
    maya::platform::protocol_printf("rows check: %s (%ld rows differ)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 1;
}

// --score FILE [--write-ref OUT]: the quality check against a reference's top-K log-probs (tools/mm3/kv_gate.py writes
// FILE from ref_topk.npz, or from another run's --write-ref).  FILE: "MM3R", int32 rows, int32 T, int32 K, then per row
// int32 ids[T], int32 ref_ids[T][K], float ref_lp[T][K] (K 0: none), uint8 mask[T - 1] (position t predicts ids[t + 1];
// 1: an assistant token).  Each row runs from position 0; per position t < T - 1: KL(ref || engine) over the
// reference's top K plus the rest of the vocabulary as one bucket (calib_mm31.py's), whether the top tokens agree, and
// the target's NLL - summed over the assistant tokens and over all.  OUT: this engine's own top 64 in FILE's format
// (the reference for another KV format's run).  Prints "SCORE ..." lines (one a row, then all).
int score_main(mm3::Model& m, const std::string& path, const std::string& out_path) {
    std::ifstream f(path, std::ios::binary);
    char magic[4];
    int32_t hdr[3];
    if (!f.read(magic, 4) || std::memcmp(magic, "MM3R", 4) != 0 || !f.read((char*) hdr, 12)) {
        std::fprintf(stderr, "%s: not a reference file (MM3R)\n", path.c_str());
        return 2;
    }
    const int rows = hdr[0], T = hdr[1], K = hdr[2], V = m.vocab(), KO = 64;
    if (T < 2 || T > m.max_ctx()) {
        std::fprintf(stderr, "%s: rows of %d tokens, the context is %d (--max-context)\n", path.c_str(), T, m.max_ctx());
        return 2;
    }
    std::FILE* fo = out_path.empty() ? nullptr : std::fopen(out_path.c_str(), "wb");
    if (!out_path.empty() && !fo) {
        std::fprintf(stderr, "%s: cannot write\n", out_path.c_str());
        return 2;
    }
    if (fo) {
        const int32_t oh[3] = {rows, T, KO};
        std::fwrite("MM3R", 1, 4, fo);
        std::fwrite(oh, 4, 3, fo);
    }
    const int C = 256;   // (the logits of 256 positions at a time: 205 MB)
    std::vector<float> lg((size_t) C * V);
    double kl_a = 0, kl_all = 0, same_a = 0, same_all = 0, nll_a = 0, nll_all = 0;
    long n_a = 0, n_all = 0;
    std::string err;
    for (int r = 0; r < rows; ++r) {
        std::vector<int32_t> ids((size_t) T), rid((size_t) T * K);
        std::vector<float> rlp((size_t) T * K);
        std::vector<uint8_t> mask((size_t) T - 1);
        if (!f.read((char*) ids.data(), 4 * (std::streamsize) T) ||
            !f.read((char*) rid.data(), 4 * (std::streamsize) rid.size()) ||
            !f.read((char*) rlp.data(), 4 * (std::streamsize) rlp.size()) ||
            !f.read((char*) mask.data(), (std::streamsize) mask.size())) {
            std::fprintf(stderr, "%s: row %d cut short\n", path.c_str(), r);
            return 2;
        }
        std::vector<int32_t> oid((size_t) T * KO);
        std::vector<float> olp((size_t) T * KO);
        double rk = 0, rka = 0, rs = 0, rsa = 0, rn = 0, rna = 0;
        long ra = 0;
        const double t0 = now();
        for (int a = 0; a < T; a += C) {
            const int n = std::min(C, T - a);
            if (!m.forward(ids.data() + a, n, a, n, lg.data(), err)) {
                std::fprintf(stderr, "saguaro mm3: %s\n", err.c_str());
                return 1;
            }
            for (int i = 0; i < n; ++i) {
                const int t = a + i;
                const float* row = lg.data() + (size_t) i * V;
                double mx = row[0];
                int am = 0;
                for (int v = 1; v < V; ++v)
                    if (row[v] > mx) {
                        mx = row[v];
                        am = v;
                    }
                double se = 0;
                for (int v = 0; v < V; ++v) se += std::exp((double) row[v] - mx);
                const double lse = mx + std::log(se);
                if (fo) {   // (this engine's top 64)
                    std::vector<std::pair<float, int>> top((size_t) V);
                    for (int v = 0; v < V; ++v) top[(size_t) v] = {row[v], v};
                    std::partial_sort(top.begin(), top.begin() + KO, top.end(),
                                      [](const auto& x, const auto& y) { return x.first > y.first; });
                    for (int j = 0; j < KO; ++j) {
                        oid[(size_t) t * KO + j] = top[(size_t) j].second;
                        olp[(size_t) t * KO + j] = (float) ((double) top[(size_t) j].first - lse);
                    }
                }
                if (t + 1 >= T) continue;
                const double nll = lse - (double) row[ids[(size_t) t + 1]];
                double kl = 0, same = 0;
                if (K > 0) {
                    double pr_sum = 0, q_sum = 0;
                    for (int j = 0; j < K; ++j) {
                        const double rl = rlp[(size_t) t * K + j];
                        const double ql = (double) row[rid[(size_t) t * K + j]] - lse;
                        const double pr = std::exp(rl);
                        kl += pr * (rl - ql);
                        pr_sum += pr;
                        q_sum += std::exp(ql);
                    }
                    const double rest_r = std::max(1e-12, 1.0 - pr_sum), rest_q = std::max(1e-12, 1.0 - q_sum);
                    kl += rest_r * (std::log(rest_r) - std::log(rest_q));
                    same = am == rid[(size_t) t * K] ? 1.0 : 0.0;
                }
                rk += kl;
                rs += same;
                rn += nll;
                if (mask[(size_t) t]) {
                    rka += kl;
                    rsa += same;
                    rna += nll;
                    ++ra;
                }
            }
        }
        const long rnall = T - 1;
        kl_all += rk;
        same_all += rs;
        nll_all += rn;
        n_all += rnall;
        kl_a += rka;
        same_a += rsa;
        nll_a += rna;
        n_a += ra;
        maya::platform::protocol_printf("SCORE row=%d tokens=%d asst=%ld asst_kl=%.5f asst_same=%.4f asst_nll=%.4f all_kl=%.5f all_same=%.4f "
                    "all_nll=%.4f s=%.1f\n", r, T, ra, ra ? rka / ra : 0.0, ra ? rsa / ra : 0.0, ra ? rna / ra : 0.0,
                    rk / rnall, rs / rnall, rn / rnall, now() - t0);
        if (fo) {
            std::fwrite(ids.data(), 4, ids.size(), fo);
            std::fwrite(oid.data(), 4, oid.size(), fo);
            std::fwrite(olp.data(), 4, olp.size(), fo);
            std::fwrite(mask.data(), 1, mask.size(), fo);
        }
    }
    if (fo) std::fclose(fo);
    maya::platform::protocol_printf("SCORE all rows=%d tokens=%ld asst=%ld asst_kl=%.5f asst_same=%.4f asst_nll=%.4f all_kl=%.5f "
                "all_same=%.4f all_nll=%.4f\n", rows, n_all, n_a, n_a ? kl_a / n_a : 0.0, n_a ? same_a / n_a : 0.0,
                n_a ? nll_a / n_a : 0.0, n_all ? kl_all / n_all : 0.0, n_all ? same_all / n_all : 0.0,
                n_all ? nll_all / n_all : 0.0);
    return 0;
}

// --calibrate-prefill OUT: the prompt path's settings measured on THIS PC - the chunk a forward takes (up to the one the
// load sized its buffers for) and the dense GEMMs' backend (the BLAS, or hipBLASLt with each shape's kernel measured,
// on AMD) - over a prompt of `ids` (--ids, a real text's tokens; repeated to the length) from position 0, each setting
// twice and its faster run taken.  The GEMMs first at the largest chunk, then the chunks with the faster GEMMs; a
// chunk above the default only where every routed expert is in VRAM at the largest one (else a larger chunk's
// buffers would take room from the experts).  The fastest setting is kept for this PC in the pack's
// prefill-tune.txt (the next starts take it) unless it beats the defaults by less than kKeepGain; OUT gets the
// measurements (JSON) for the setup.  Where not every expert is in VRAM the larger chunks are measured too (after the
// rest: what is kept does not change) with the decode of this load's placement - each chunk stages the experts VRAM
// does not hold, so there a larger one reads prompts much faster (#552: 4096 2.2x 1024's on one 48 GB GPU) - and
// the setup (tools/calibrate_mm3_prefill.py) keeps one when a start with the default chunk does not decode faster.
// decode_rate: tokens decoded one by one after the prompt's (whose logits are in lg), the faster of two runs
// (-1: an error, 0: no room in the context)
constexpr int kDecodeTokens = 32;
double decode_rate(mm3::Model& m, int N, std::vector<float>& lg) {
    if (N + kDecodeTokens >= m.max_ctx()) return 0.0;
    const auto argmax = [&] { return (int) (std::max_element(lg.begin(), lg.end()) - lg.begin()); };
    const int tok0 = argmax();
    std::string err;
    double best = 0;
    for (int r = 0; r < 2; ++r) {
        int tok = tok0;
        const double t0 = now();
        for (int i = 0; i < kDecodeTokens; ++i) {
            if (!m.forward(&tok, 1, N + i, 1, lg.data(), err)) {
                std::fprintf(stderr, "saguaro mm3: calibration: %s\n", err.c_str());
                return -1.0;
            }
            tok = argmax();
        }
        best = std::max(best, (double) kDecodeTokens / (now() - t0));
    }
    std::fprintf(stderr, "calibration: decode %.2f tok/s (%ld of %ld experts in VRAM)\n", best,
                 (long) m.stats().resident, (long) m.stats().experts);
    return best;
}

// the calibration's prompt: `ids` (a real text's tokens) repeated to N - the calibration's 4096 or its largest chunk -
// or, without them, a fixed pseudo-random text
int calib_prompt(const mm3::Model& m, std::vector<int>& ids) {
    const int N = std::max(1, std::min(m.max_ctx() - 1, std::max(4096, m.chunk_max())));
    if (ids.empty() || (ids.size() == 1 && ids[0] == 0)) {   // (no text: a fixed pseudo-random one)
        ids.clear();
        unsigned x = 12345u;
        for (int i = 0; i < N; ++i) {
            x = x * 1664525u + 1013904223u;
            ids.push_back(1000 + (int) ((x >> 8) % (unsigned) std::max(1, m.vocab() - 2000)));
        }
    }
    for (size_t i = 0; ids.size() < (size_t) N; ++i) ids.push_back(ids[i]);
    ids.resize((size_t) N);
    return N;
}

// --calibrate-decode OUT (the setup's decode check, tools/calibrate_mm3_prefill.py): this load's decode - its placement
// beside the buffers of its --chunk - after the calibration's prompt: {"decode_tok_s", "resident", "experts"}
int calibrate_decode(mm3::Model& m, std::vector<int> ids, const std::string& out_path) {
    const int N = calib_prompt(m, ids);
    std::vector<float> lg((size_t) m.vocab());
    std::string err;
    if (!m.forward(ids.data(), N, 0, 1, lg.data(), err)) {
        std::fprintf(stderr, "saguaro mm3: calibration: %s\n", err.c_str());
        return 1;
    }
    const double dec = decode_rate(m, N, lg);
    if (dec < 0) return 1;
    char buf[256];
    std::snprintf(buf, sizeof buf, "{\"decode_tok_s\": %.2f, \"chunk\": %d, \"resident\": %ld, \"experts\": %ld}\n", dec,
                  m.chunk_max(), (long) m.stats().resident, (long) m.stats().experts);
    std::ofstream f(out_path, std::ios::binary | std::ios::trunc);
    f << buf;
    if (!f) {
        std::fprintf(stderr, "%s: cannot write\n", out_path.c_str());
        return 1;
    }
    return 0;
}

int calibrate_prefill(mm3::Model& m, std::vector<int> ids, const std::string& out_path) {
    constexpr double kKeepGain = 0.02;
    constexpr int kDefChunk = 1024;
    const double t_start = now();
    const auto& st = m.stats();
    const int cmax = m.chunk_max();
    const bool all_res = st.resident >= st.experts;
    const int N = calib_prompt(m, ids);
    std::vector<float> lg((size_t) m.vocab());
    std::string err;
    struct Trial {
        int chunk, gemm;
        double tok_s;
    };
    std::vector<Trial> trials;
    auto measure = [&](int c, int gm) -> double {
        for (const Trial& t : trials)
            if (t.chunk == c && t.gemm == gm) return t.tok_s;
        m.set_chunk(c);
        m.set_prefill_gemm(gm);
        double best = 0;
        for (int r = 0; r < 2; ++r) {   // (the first also measures hipBLASLt's kernels for its shapes)
            const double t0 = now();
            if (!m.forward(ids.data(), N, 0, 1, lg.data(), err)) {
                std::fprintf(stderr, "saguaro mm3: calibration: %s\n", err.c_str());
                return -1;
            }
            best = std::max(best, (double) N / (now() - t0));
        }
        trials.push_back({c, gm, best});
        std::fprintf(stderr, "calibration: chunk %d, %s GEMMs: %.1f tok/s\n", c, gm == 1 ? "hipBLASLt" : "BLAS", best);
        return best;
    };
    std::vector<int> chunks, wide;   // (wide: the larger ones where not every expert is in VRAM - measured last)
    for (int c : {1024, 2048, 4096})
        if (c <= cmax) (all_res || c <= kDefChunk ? chunks : wide).push_back(c);
    if (chunks.empty()) chunks.push_back(cmax);
    const int top = chunks.back();
    std::vector<int> gemms{0};
    if (m.lt_available()) gemms.push_back(1);
    int bg = 0;
    double bt = -1;
    for (int gm : gemms) {
        const double r = measure(top, gm);
        if (r < 0) return 1;
        if (r > bt) bt = r, bg = gm;
    }
    int bc = top;
    for (int c : chunks) {
        const double r = measure(c, bg);
        if (r < 0) return 1;
        if (r > bt) bt = r, bc = c;
    }
    const int dc = std::min(kDefChunk, cmax);
    const double def = measure(dc, 0);
    if (def < 0) return 1;
    if (bt < def * (1.0 + kKeepGain)) bc = dc, bg = 0, bt = def;   // (the defaults, unless the best is clearly faster)
    int wc = 0;
    double wt = 0, dec = 0;
    for (int c : wide) {   // (with the kept GEMMs; the prompt's logits of the last one stay in lg for the decode)
        const double r = measure(c, bg);
        if (r < 0) return 1;
        if (r > wt) wt = r, wc = c;
    }
    if (!wide.empty()) {
        dec = decode_rate(m, N, lg);
        if (dec < 0) return 1;
    }
    char set[256];
    std::snprintf(set, sizeof set, "chunk=%d gemm=%d tok_s=%.1f default_tok_s=%.1f tokens=%d", bc, bg, bt, def, N);
    if (!m.write_tune(set, err)) {
        std::fprintf(stderr, "saguaro mm3: calibration: %s\n", err.c_str());
        return 1;
    }
    std::string js = "{\"key\": \"" + m.tune_key() + "\", \"file\": \"";
    for (char ch : m.tune_file()) js += ch == '\\' ? std::string("\\\\") : std::string(1, ch);
    char buf[512], wbuf[256] = "";
    if (wc > 0)   // (the setup's decode check: this load's decode - its buffers the largest chunk's)
        std::snprintf(wbuf, sizeof wbuf, "\"wide_chunk\": %d, \"wide_tok_s\": %.1f, \"decode_tok_s\": %.2f, "
                      "\"resident\": %ld, \"experts\": %ld, ", wc, wt, dec, (long) st.resident, (long) st.experts);
    std::snprintf(buf, sizeof buf, "\", \"chunk\": %d, \"gemm\": \"%s\", \"tok_s\": %.1f, \"default_tok_s\": %.1f, "
                  "\"tokens\": %d, \"all_resident\": %s, \"lt_available\": %s, \"seconds\": %.0f, %s\"trials\": [",
                  bc, bg == 1 ? "hipblaslt" : "blas", bt, def, N, all_res ? "true" : "false",
                  m.lt_available() ? "true" : "false", now() - t_start, wbuf);
    js += buf;
    for (size_t i = 0; i < trials.size(); ++i) {
        std::snprintf(buf, sizeof buf, "%s{\"chunk\": %d, \"gemm\": \"%s\", \"tok_s\": %.1f}", i ? ", " : "",
                      trials[i].chunk, trials[i].gemm == 1 ? "hipblaslt" : "blas", trials[i].tok_s);
        js += buf;
    }
    js += "]}\n";
    std::fprintf(stderr, "calibration: chunk %d, %s GEMMs: %.1f tok/s (the defaults %.1f) - kept for this PC in %s\n", bc,
                 bg == 1 ? "hipBLASLt" : "BLAS", bt, def, m.tune_file().c_str());
    if (!out_path.empty() && out_path != "-") {
        std::ofstream f(out_path, std::ios::binary | std::ios::trunc);
        f << js;
        if (!f) {
            std::fprintf(stderr, "%s: cannot write\n", out_path.c_str());
            return 1;
        }
    } else {
        maya::platform::protocol_printf("%s", js.c_str());
    }
    return 0;
}

int usage() {
    std::fprintf(stderr,
                 "usage: saguaro-mm3 --pack DIR --ids IDS|@FILE [--gen N] [--dump-logits FILE --last N] [--gpus LIST]\n"
                 "                [--max-context N] [--chunk N] [--staging N] [--resident-cap N] [--reserve-gb X]\n"
                 "                [--vision on|off] [--vision-gpu I] [--images FILE] [--layer-split auto|L,L,...]\n"
                 "                [--tp 1|2|4] [--cache-gb X] [--kv-cache F|K,V (bf16 int8 fp8 fp4; default int8)]\n"
                 "                [--kv-rot on|off] [--kv-streaming on|off] [--expert-profile FILE]\n"
                 "                [--score REF [--write-ref OUT]] [--cpu-threads N] [--dspark on|off]\n"
                 "                [--kv-resident N] [--tp-chunk N] [--tp-ffn-rows N] [--dspark-cost X] [--suffix-draft N]\n"
                 "                [--prefill-gemm blas|hipblaslt|auto] [--prefill-tune FILE] [--no-prefill-tune]\n"
                 "                [--calibrate-prefill OUT.json [--ids @prompt]] [--calibrate-decode OUT.json] [--verbose]\n"
                 "                [--serve [--parallel N (1-8: conversations at once)]] [--parallel N --rows-check G]\n"
                 "                [--ablate DIRECTION.gguf [--ablate-layer N] [--ablate-scale F]\n"
                 "                 [--ablate-default on|off]]   (--serve: GEN ablate=0|1 per request)\n"
                 "       saguaro-mm3 --pack DIR --encode-image FILE.rgb --size WxH --dump-image OUT [--gpus N]\n");
    return 2;
}

}  // namespace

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
    // cuBLAS gives the same bits run after run only with its workspace pinned (its notes on reproducibility): before
    // any handle; a setting the caller made stays
    if (std::getenv("CUBLAS_WORKSPACE_CONFIG") == nullptr) {
#if defined(_WIN32)
        _putenv_s("CUBLAS_WORKSPACE_CONFIG", ":4096:8");
#else
        setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8", 0);
#endif
    }
#if defined(_WIN32)
    // Windows sleeps in 15.6 ms ticks unless a process asks for finer ones (the CPU lane's idle workers, the waits'
    // naps).  SAGUARO_MM3_TIMER_MS=0: leave the system's resolution alone
    {
        const char* v = std::getenv("SAGUARO_MM3_TIMER_MS");
        const int ms = v != nullptr ? std::atoi(v) : 1;
        if (ms > 0) timeBeginPeriod((UINT) ms);
    }
#endif
    mm3::Options o;
    std::string ids_arg, dump, profile_out, batch, eos_arg, images, enc_rgb, enc_size, enc_out, score_path, ref_out, learned;
    std::string calib_out, calib_dec;
    bool serve_mode = false;
    int kv_stream = -1;   // (--kv-streaming: -1 not given)
    int gen = 0, last = 1, ppl = 0, rows_steps = 0;
    float dspark_conf = 0.7f;   // the drafts' confidence floor: a round verifies the drafts before the first below it
    float dspark_cost = 0.0f;   // (> 0) ... and those before the first whose confidences' product is below it
    int suffix_draft = 0;       // --suffix-draft N: the prompt lookup (Lookup), its shortest match; 0: off (the setup
                                //  writes 3 on one GPU)
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s: needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        // (--ablate's numbers: a typo exits rather than falling back to the file's strength)
        auto num = [&](double lo, double hi, bool whole) -> double {
            const std::string v = val();
            char* end = nullptr;
            const double d = std::strtod(v.c_str(), &end);
            if (v.empty() || end == v.c_str() || *end != '\0' || !(d >= lo && d <= hi) || (whole && std::trunc(d) != d)) {
                std::fprintf(stderr, "%s needs a %s from %g to %g, not \"%s\"\n", a.c_str(),
                             whole ? "whole number" : "number", lo, hi, v.c_str());
                std::exit(2);
            }
            return d;
        };
        if (a == "--pack") o.pack = val();
        else if (a == "--ids") ids_arg = val();
        else if (a == "--gen") gen = std::atoi(val().c_str());
        else if (a == "--dump-logits") dump = val();
        else if (a == "--last") last = std::atoi(val().c_str());
        else if (a == "--gpus") o.gpus = parse_list(val());
        else if (a == "--max-context") o.max_ctx = std::atoi(val().c_str());
        else if (a == "--chunk") {
            o.chunk = std::atoi(val().c_str());
            o.chunk_given = true;
        }
        else if (a == "--prefill-gemm") {   // (the prefill calibration's choice by default: auto)
            const std::string v = val();
            o.prefill_gemm = v == "auto" ? -1 : v == "hipblaslt" || v == "lt" ? 1 : v == "blas" ? 0 : -2;
            if (o.prefill_gemm == -2) return usage();
        }
        else if (a == "--prefill-tune") o.prefill_tune = val();
        else if (a == "--no-prefill-tune") o.tune = false;
        else if (a == "--calibrate-prefill") calib_out = val();
        else if (a == "--calibrate-decode") calib_dec = val();
        else if (a == "--staging") o.staging = std::atoi(val().c_str());
        else if (a == "--resident-cap") o.resident_cap = std::atoi(val().c_str());
        else if (a == "--reserve-gb") o.reserve_gb = std::atof(val().c_str());
        else if (a == "--profile") o.profile = val();
        else if (a == "--profile-out") profile_out = val();
        else if (a == "--no-pin-pool") o.pin_pool = false;
        else if (a == "--no-fast-decode") o.fast_decode = false;
        else if (a == "--no-promote") o.promote = false;
        else if (a == "--promote-lag") o.promote_lag = std::max(1, std::atoi(val().c_str()));
        else if (a == "--ppl") ppl = std::atoi(val().c_str());
        else if (a == "--batch") batch = val();
        else if (a == "--cpu-threads")   // (the lane's threads, the caller included: its workers one fewer - #552)
            o.cpu_threads = mm3::lane_workers_of_threads(std::atoi(val().c_str()));
        else if (a == "--dspark") {
            const std::string v = val();
            o.dspark = v != "off" && v != "none";
        }
        else if (a == "--expert-profile") learned = val();
        else if (a == "--vision") {   // (on by default when the pack has the tower; --vision on: it must)
            o.vision = val() != "off";
            o.vision_auto = false;
        }
        else if (a == "--tp") o.tp = std::atoi(val().c_str());
        else if (a == "--cache-gb") o.cache_gb = std::atof(val().c_str());
        else if (a == "--tp-chunk") o.tp_chunk = std::atoi(val().c_str());
        else if (a == "--tp-ffn-rows") o.tp_ffn_rows = std::atoi(val().c_str());
        else if (a == "--kv-streaming") {   // (on: --kv-resident 32768 unless that is given; the context above it)
            const std::string v = val();
            if (v != "on" && v != "off") return usage();
            kv_stream = v == "on" ? 1 : 0;
        } else if (a == "--kv-resident") o.kv_resident = std::max(0, std::atoi(val().c_str()));
        else if (a == "--kv-cache") {   // (one format for K and V, "K,V", or kXvY: k8v4, k16v4, ki8vi8)
            std::string v = val(), kf = v, vf = v;
            if (const size_t c = v.find(','); c != std::string::npos) {
                kf = v.substr(0, c);
                vf = v.substr(c + 1);
            } else if (v.size() > 2 && v[0] == 'k' && v.find('v') != std::string::npos) {
                kf = v.substr(1, v.find('v') - 1);
                vf = v.substr(v.find('v') + 1);
            }
            const int K = mm3::k::kv_parse(kf.c_str()), V = mm3::k::kv_parse(vf.c_str());
            if (K < 0 || V < 0) return usage();
            o.kv_k = K;
            o.kv_v = V;
        } else if (a == "--kv-rot" || a == "--kv-rotate") {   // (#490's name too)
            const std::string v = val();
            if (v != "on" && v != "off") return usage();
            o.kv_rot = v == "on";
        }
        else if (a == "--layer-split") {   // (serve/server.py's: "auto", or the first layer of each later GPU's share)
            const std::string v = val();
            o.layer_split = v == "auto" ? std::vector<int>{} : parse_list(v);
        }
        else if (a == "--vision-gpu") o.vision_gpu = std::atoi(val().c_str());
        else if (a == "--images") images = val();
        else if (a == "--encode-image") enc_rgb = val();
        else if (a == "--size") enc_size = val();
        else if (a == "--dump-image") enc_out = val();
        else if (a == "--dspark-conf") dspark_conf = (float) std::atof(val().c_str());
        else if (a == "--dspark-cost") dspark_cost = (float) std::atof(val().c_str());
        else if (a == "--suffix-draft") suffix_draft = std::max(0, std::atoi(val().c_str()));
        else if (a == "--score") score_path = val();
        else if (a == "--write-ref") ref_out = val();
        else if (a == "--serve") serve_mode = true;
        else if (a == "--parallel") o.seqs = std::atoi(val().c_str());   // (--serve: conversations at once, 1-8)
        else if (a == "--rows-check") rows_steps = std::atoi(val().c_str());
        else if (a == "--eos") eos_arg = val();
        else if (a == "--ablate") {
            o.ablate = val();
            if (o.ablate.empty()) {
                std::fprintf(stderr, "--ablate needs a file (a control vector GGUF)\n");
                std::exit(2);
            }
        }
        else if (a == "--ablate-layer") o.ablate_layer = (int) num(1, 4096, true);
        else if (a == "--ablate-scale") o.ablate_scale = (float) num(1e-6, 1e6, false);
        else if (a == "--ablate-default") {   // on (as before: every forward) | off (loaded; GEN ablate=1 turns it on)
            const std::string v = val();
            if (v != "on" && v != "off" && v != "1" && v != "0") {
                std::fprintf(stderr, "--ablate-default: on or off\n");
                std::exit(2);
            }
            o.ablate_default = v == "on" || v == "1";
        }
        else if (a == "--verbose") o.verbose = true;
        else return usage();
    }
    if (o.ablate.empty() && (o.ablate_layer != 0 || o.ablate_scale != 0.0f)) {   // (not silently off)
        std::fprintf(stderr, "%s without --ablate FILE: nothing to project out\n",
                     o.ablate_layer != 0 ? "--ablate-layer" : "--ablate-scale");
        std::exit(2);
    }
    if (!enc_rgb.empty()) {   // the vision tower alone: a picture's rows into --dump-image
        int w = 0, h = 0;
        if (o.pack.empty() || enc_out.empty() || std::sscanf(enc_size.c_str(), "%dx%d", &w, &h) != 2) return usage();
        mm3::Pack pk;
        mm3::Vision v;
        std::string err;
        std::ifstream f(enc_rgb, std::ios::binary);
        std::vector<uint8_t> px((size_t) w * h * 3);
        if (!f.read((char*) px.data(), (std::streamsize) px.size())) {
            std::fprintf(stderr, "%s: not %d x %d x 3 bytes\n", enc_rgb.c_str(), w, h);
            return 1;
        }
        if (!pk.load(o.pack, err) || !mm3::Vision::in_pack(pk) || !v.load(pk, o.gpus.empty() ? 0 : o.gpus[0], err)) {
            std::fprintf(stderr, "saguaro mm3: %s\n", err.empty() ? "the pack has no vision tower" : err.c_str());
            return 1;
        }
        void* lent = nullptr;   // (SAGUARO_MM3_VISION_LEND=1: the lender's path tested - a room lent, given back)
        if (const char* fl = mm3::env("MM3_VISION_LEND"); fl && std::atoi(fl) == 1)
            v.set_lender([&lent](size_t b) { return cudaMalloc(&lent, b) == cudaSuccess ? lent : nullptr; },
                         [&lent]() {
                             cudaFree(lent);
                             lent = nullptr;
                             std::fprintf(stderr, "vision: the lent room given back\n");
                         });
        std::vector<float> rows;
        size_t fr0 = 0, fr1 = 0, tot = 0;
        double first_ms = 0;
        cudaSetDevice(v.device());
        cudaMemGetInfo(&fr0, &tot);
        for (int rep = 0; rep < 2; ++rep) {   // (the second one timed)
            const double t0 = now();
            if (!v.encode(px.data(), w, h, rows, err)) {
                std::fprintf(stderr, "saguaro mm3: %s\n", err.c_str());
                return 1;
            }
            if (rep == 1)
                std::fprintf(stderr, "vision: %d x %d pixels -> %zu rows in %.0f ms (%zu MB of CUDA%d during it, the "
                             "first %.0f ms)\n", w, h, rows.size() / (size_t) v.geo().out_dim, 1e3 * (now() - t0),
                             v.last_bytes() >> 20, v.device(), 1e3 * first_ms);
            else
                first_ms = now() - t0;
        }
        cudaMemGetInfo(&fr1, &tot);
        std::fprintf(stderr, "vision: CUDA%d free %zu MB before, %zu MB after (the tower in VRAM between pictures: %zu "
                     "MB)\n", v.device(), fr0 >> 20, fr1 >> 20, v.bytes() >> 20);
        std::FILE* fo = std::fopen(enc_out.c_str(), "wb");
        if (!fo || std::fwrite(rows.data(), 4, rows.size(), fo) != rows.size()) {
            std::fprintf(stderr, "%s: cannot write\n", enc_out.c_str());
            return 1;
        }
        std::fclose(fo);
        return 0;
    }
    if (o.pack.empty() || (ids_arg.empty() && batch.empty() && !serve_mode && score_path.empty() && calib_out.empty() &&
                           calib_dec.empty()))
        return usage();
    if (!calib_out.empty()) {   // (the calibration: buffers for its largest chunk, measured from scratch - no cache)
        if (!o.chunk_given) o.chunk = 4096;
        o.chunk_given = true;
        o.tune = false;
        if (o.prefill_gemm < 0) o.prefill_gemm = 0;
    } else if (!calib_dec.empty()) {   // (its decode check: the --chunk given, not a calibration's)
        o.tune = false;
        if (o.prefill_gemm < 0) o.prefill_gemm = 0;
    }
    if (kv_stream == 0) o.kv_resident = 0;
    else if (kv_stream == 1 && o.kv_resident == 0) o.kv_resident = 32768;
    if (!images.empty()) {
        o.vision = true;
        o.vision_auto = false;
        o.vision_must = true;
    }
    if (!learned.empty()) {   // (this PC's own routing: read when it exists, else the shipped --profile; saved)
        if (std::FILE* f = std::fopen(learned.c_str(), "rb")) {
            std::fclose(f);
            o.profile = learned;
        }
        if (profile_out.empty()) profile_out = learned;
    }
    if (o.cpu_threads == -2) o.cpu_threads = mm3::CpuLane::auto_workers();   // (no --cpu-threads: this host's cores)
    std::vector<int> ids = ids_arg.empty() ? std::vector<int>{0} : parse_ids(ids_arg);
    if (ids.empty()) {
        std::fprintf(stderr, "no token ids\n");
        return 2;
    }
    mm3::Model m;
    std::string err;
    if (!m.load(o, err)) {
        std::fprintf(stderr, "saguaro mm3: %s\n", err.c_str());
        return 1;
    }
    if (!calib_out.empty()) {
        for (const auto& l : m.info_lines()) std::fprintf(stderr, "  %s\n", l.c_str());
        return calibrate_prefill(m, ids_arg.empty() ? std::vector<int>{} : ids, calib_out);
    }
    if (!calib_dec.empty()) {
        for (const auto& l : m.info_lines()) std::fprintf(stderr, "  %s\n", l.c_str());
        return calibrate_decode(m, ids_arg.empty() ? std::vector<int>{} : ids, calib_dec);
    }
    if (rows_steps > 0) return rows_check(m, ids, rows_steps);
    if (!score_path.empty()) {
        for (const auto& l : m.info_lines()) std::fprintf(stderr, "  %s\n", l.c_str());
        return score_main(m, score_path, ref_out);
    }
    if (serve_mode) {
        // PLAN-p1-stdout-swap: serve's first act - the protocol fd is the real stdout's dup, and fd 1 goes to
        // stderr, so a stray printf from here on (or from linked code) cannot corrupt a line the server reads
        maya::platform::protocol_init();
        std::vector<int> eos = eos_arg.empty() ? std::vector<int>{m.eos()} : parse_list(eos_arg);
        const std::string kvf = o.kv_k == o.kv_v ? std::string(mm3::k::kv_name(o.kv_k))
                                                 : std::string(mm3::k::kv_name(o.kv_k)) + "," + mm3::k::kv_name(o.kv_v);
        if (m.seqs() > 1) return serve_multi(m, eos, o.chunk, kvf, profile_out, o.pack);
        return serve(m, eos, o.chunk, o.dspark, dspark_conf, dspark_cost, kvf, profile_out, suffix_draft, o.pack);
    }
    const auto& st = m.stats();
    std::fprintf(stderr, "saguaro mm3: loaded in %.1f s, %ld of %ld experts in VRAM, %.1f GB pinned pool\n", st.load_s,
                 st.resident, st.experts, st.pinned_gb);
    for (const auto& l : m.info_lines()) std::fprintf(stderr, "  %s\n", l.c_str());
    if (!batch.empty()) {   // one prompt a line (ids), each from position 0: the expert profile's corpus
        std::ifstream bf(batch);
        int k = 0;
        long tok = 0;
        const double b0 = now();
        for (std::string line; std::getline(bf, line);) {
            std::vector<int> b = parse_ids(line);
            if (b.empty()) continue;
            if ((int) b.size() > m.max_ctx()) b.resize((size_t) m.max_ctx());
            if (!m.forward(b.data(), (int) b.size(), 0, 0, nullptr, err)) {
                std::fprintf(stderr, "saguaro mm3: %s\n", err.c_str());
                return 1;
            }
            tok += (long) b.size();
            std::fprintf(stderr, "batch %d: %zu tokens\n", ++k, b.size());
        }
        std::fprintf(stderr, "batch: %d prompts, %ld tokens in %.1f s\n", k, tok, now() - b0);
        if (!profile_out.empty()) {
            if (!m.save_profile(profile_out, err)) {
                std::fprintf(stderr, "saguaro mm3: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "wrote the expert profile %s (%ld routings)\n", profile_out.c_str(),
                         m.stats().profiled);
        }
        if (ids_arg.empty()) return 0;
    }
    const int n = (int) ids.size();
    if (ppl > 0 && o.tp > 0) {   // (the tensor-parallel path: one prompt, the NLL taken chunk by chunk)
        if (!m.forward_ppl(ids.data(), n, err)) {
            std::fprintf(stderr, "saguaro mm3: %s\n", err.c_str());
            return 1;
        }
        const std::vector<double>& nl = m.ppl_nll();
        double sum = 0, bsum = 0;
        int bn = 0, cnt = 0;
        for (int p = 0; p + 1 < n && p < (int) nl.size(); ++p) {
            sum += nl[(size_t) p];
            bsum += nl[(size_t) p];
            ++cnt;
            if (++bn == ppl) {
                maya::platform::protocol_printf("positions %6d-%6d: NLL %.4f  ppl %.3f\n", p + 1 - ppl, p, bsum / bn, std::exp(bsum / bn));
                bsum = 0;
                bn = 0;
            }
        }
        if (bn) maya::platform::protocol_printf("positions %6d-%6d: NLL %.4f  ppl %.3f\n", n - 1 - bn, n - 2, bsum / bn, std::exp(bsum / bn));
        maya::platform::protocol_printf("all %d positions: NLL %.4f  ppl %.3f\n", cnt, sum / cnt, std::exp(sum / cnt));
        return 0;
    }
    if (ppl > 0) {   // the next-token NLL of every position, by buckets of `ppl` positions
        const int C = o.chunk;
        std::vector<float> lg((size_t) C * m.vocab());
        double sum = 0, bsum = 0;
        int bn = 0, cnt = 0;
        for (int a0 = 0; a0 < n - 1; a0 += C) {
            const int T = std::min(C, n - a0);
            if (!m.forward(ids.data() + a0, T, a0, T, lg.data(), err)) {
                std::fprintf(stderr, "saguaro mm3: %s\n", err.c_str());
                return 1;
            }
            for (int t = 0; t < T && a0 + t + 1 < n; ++t) {
                const float* r = lg.data() + (size_t) t * m.vocab();
                double mx = r[0];
                for (int i = 1; i < m.vocab(); ++i) mx = std::max(mx, (double) r[i]);
                double se = 0;
                for (int i = 0; i < m.vocab(); ++i) se += std::exp((double) r[i] - mx);
                const double nll = mx + std::log(se) - r[ids[(size_t) a0 + t + 1]];
                sum += nll;
                bsum += nll;
                ++cnt;
                if (++bn == ppl) {
                    maya::platform::protocol_printf("positions %6d-%6d: NLL %.4f  ppl %.3f\n", a0 + t + 1 - ppl, a0 + t, bsum / bn,
                                std::exp(bsum / bn));
                    bsum = 0;
                    bn = 0;
                }
            }
        }
        if (bn) maya::platform::protocol_printf("positions %6d-%6d: NLL %.4f  ppl %.3f\n", n - 1 - bn, n - 2, bsum / bn, std::exp(bsum / bn));
        maya::platform::protocol_printf("all %d positions: NLL %.4f  ppl %.3f\n", cnt, sum / cnt, std::exp(sum / cnt));
        return 0;
    }
    if (!images.empty()) {   // --images: an MMI1 file's pictures, for the prompt's spans
        std::vector<Pic> pics;
        std::vector<mm3::Model::Image> rows;
        for (const std::string& l : m.vram_lines()) std::fprintf(stderr, "before the pictures: %s\n", l.c_str());
        const double t0 = now();
        if (!read_pics(images, pics, err) || !picture_rows(m, pics, ids, 0, rows, err)) {
            std::fprintf(stderr, "saguaro mm3: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "pictures: %zu encoded in %.0f ms\n", pics.size(), 1e3 * (now() - t0));
        for (const std::string& l : m.vram_lines()) std::fprintf(stderr, "after the pictures: %s\n", l.c_str());
        m.set_images(std::move(rows));
    }
    last = std::max(1, std::min(last, n));
    std::vector<float> logits((size_t) last * m.vocab());
    double t0 = now();
    if (!m.forward(ids.data(), n, 0, last, logits.data(), err)) {
        std::fprintf(stderr, "saguaro mm3: %s\n", err.c_str());
        return 1;
    }
    double t1 = now();
    m.set_images({});
    std::fprintf(stderr, "prompt: %d tokens in %.2f s (%.1f tok/s), %ld experts staged\n", n, t1 - t0,
                 n / (t1 - t0), m.stats().staged);
    if (!dump.empty()) {
        std::FILE* f = std::fopen(dump.c_str(), "wb");
        if (!f) {
            std::fprintf(stderr, "%s: cannot write\n", dump.c_str());
            return 1;
        }
        const int hdr[3] = {last, m.vocab(), n};
        std::fwrite("MM3L", 1, 4, f);
        std::fwrite(hdr, 4, 3, f);
        std::fwrite(ids.data(), 4, ids.size(), f);
        for (int r = 0; r < last; ++r) {
            const int p = n - last + r;
            std::fwrite(&p, 4, 1, f);
        }
        std::fwrite(logits.data(), 4, logits.size(), f);
        std::fclose(f);
        std::fprintf(stderr, "wrote %s (%d positions)\n", dump.c_str(), last);
    }
    auto argmax = [&](const float* row) {
        int b = 0;
        for (int i = 1; i < m.vocab(); ++i)
            if (row[i] > row[b]) b = i;
        return b;
    };
    int next = argmax(logits.data() + (size_t) (last - 1) * m.vocab());
    maya::platform::protocol_printf("next %d\n", next);
    // (debugging, MM3_STRESS=N [MM3_STRESS_T=T]: one verify window's forward N more times - its logits may not change)
    if (const char* sv = ::mm3::env("MM3_STRESS"); sv && m.draft_block() > 0) {
        const int iters = std::atoi(sv);
        const int tw = ::mm3::env("MM3_STRESS_T") ? std::atoi(::mm3::env("MM3_STRESS_T")) : 4;
        std::vector<int> drafts;
        std::vector<float> conf;
        if (!m.draft(next, n, m.draft_block(), drafts, conf, err)) return 1;
        std::vector<int> win(1, next);
        for (int i = 0; i + 1 < tw && i < (int) drafts.size(); ++i) win.push_back(drafts[(size_t) i]);
        const size_t W = win.size() * (size_t) m.vocab();
        std::vector<float> ref(W), cur(W);
        int bad = 0;
        for (int it = 0; it <= iters; ++it) {
            if (!m.forward(win.data(), (int) win.size(), n, (int) win.size(), it == 0 ? ref.data() : cur.data(), err)) {
                std::fprintf(stderr, "saguaro mm3: %s\n", err.c_str());
                return 1;
            }
            if (it == 0) continue;
            if (std::memcmp(ref.data(), cur.data(), W * 4) != 0) {
                ++bad;
                double mx = 0;
                std::string rows;
                for (size_t r = 0; r < win.size(); ++r) {
                    bool d = false;
                    for (int v = 0; v < m.vocab(); ++v) {
                        const double e = std::fabs((double) ref[r * m.vocab() + v] - cur[r * m.vocab() + v]);
                        if (e > 0) d = true;
                        mx = std::max(mx, e);
                    }
                    if (d) rows += " " + std::to_string(r);
                }
                std::fprintf(stderr, "STRESS iteration %d differs: rows%s, max |diff| %.3g\n", it, rows.c_str(), mx);
            }
        }
        std::fprintf(stderr, "STRESS %d forwards of %zu tokens at %d: %d differ\n", iters, win.size(), n, bad);
        return 0;
    }
    if (gen > 0 && m.draft_block() > 0) {   // greedy decode in DSpark rounds: draft, verify in one forward, keep
        const int B = m.draft_block();
        std::vector<float> lg((size_t) (B + 1) * m.vocab());
        std::vector<int> out, drafts;
        std::vector<float> conf;
        t0 = now();
        int pos = n, rounds = 0, offered = 0, accepted = 0, drafted = 0;
        double t_draft = 0, t_verify = 0;
        const auto s0 = m.stats();
        while ((int) out.size() < gen) {
            out.push_back(next);
            if (next == m.eos()) break;
            if (const char* ns = ::mm3::env("MM3_NSYS")) {   // (profiling: rounds 20 .. 20 + N under nsys's capture)
                if (rounds == 20) cudaProfilerStart();
                if (rounds == 20 + std::atoi(ns)) cudaProfilerStop();
            }
            const double td = now();
            int k = 0;
            if (!m.draft(next, pos, B, drafts, conf, err)) {
                std::fprintf(stderr, "saguaro mm3: %s\n", err.c_str());
                return 1;
            }
            while (k < (int) drafts.size() && conf[(size_t) k] >= dspark_conf) ++k;
            ++drafted;
            t_draft += now() - td;
            if (::mm3::env("MM3_CONF") && k > 0) {   // (debugging: each round's confidences)
                std::fprintf(stderr, "conf");
                for (float c : conf) std::fprintf(stderr, " %.3f", c);
                std::fprintf(stderr, " -> %d\n", k);
            }
            std::vector<int> win(1, next);
            win.insert(win.end(), drafts.begin(), drafts.begin() + k);
            const double tv = now();
            if (!m.forward(win.data(), (int) win.size(), pos, (int) win.size(), lg.data(), err)) {
                std::fprintf(stderr, "saguaro mm3: %s\n", err.c_str());
                return 1;
            }
            t_verify += now() - tv;
            int j = 0;
            for (; j < k; ++j) {
                if (drafts[(size_t) j] != argmax(lg.data() + (size_t) j * m.vocab())) break;
                out.push_back(drafts[(size_t) j]);
                if (drafts[(size_t) j] == m.eos()) break;
            }
            ++rounds;
            offered += k;
            accepted += j;
            if (j < k && drafts[(size_t) j] == m.eos()) break;
            if (j > 0 && out.back() == m.eos()) break;
            next = argmax(lg.data() + (size_t) j * m.vocab());
            pos += j + 1;
        }
        t1 = now();
        for (size_t i = 0; i < out.size(); ++i) maya::platform::protocol_printf("%d%s", out[i], i + 1 < out.size() ? " " : "\n");
        std::fprintf(stderr, "decode (DSpark): %zu tokens in %.2f s (%.2f tok/s), %d rounds, %d of %d drafts kept "
                     "(%.2f a round), drafting %.1f ms a draft (%d drafts)\n", out.size(), t1 - t0, out.size() / (t1 - t0),
                     rounds, accepted, offered, rounds ? (double) accepted / rounds : 0.0,
                     drafted ? 1e3 * t_draft / drafted : 0.0, drafted);
        if (rounds) {
            const auto& s1 = m.stats();
            std::fprintf(stderr, "  experts promoted into staging slots: %ld (their copies waited for %.1f ms a round)\n",
                         s1.promoted - s0.promoted, 1e3 * (s1.t_promo - s0.t_promo) / rounds);
            std::fprintf(stderr, "  a round: verify %.1f ms (routing waits %.1f, CPU lane %.1f, %.1f experts on the CPU, "
                         "%.1f staged)\n", 1e3 * t_verify / rounds, 1e3 * (s1.t_sync - s0.t_sync) / rounds,
                         1e3 * (s1.t_lane - s0.t_lane) / rounds, (double) (s1.cpu_experts - s0.cpu_experts) / rounds,
                         (double) (s1.staged - s0.staged) / rounds);
        }
        gen = 0;
    }
    if (gen > 0) {
        std::vector<float> lg((size_t) m.vocab());
        std::string out;
        t0 = now();
        int pos = n, done = 0;
        for (int g = 0; g < gen; ++g) {
            maya::platform::protocol_printf("%d%s", next, g + 1 < gen ? " " : "\n");
            if (next == m.eos()) {
                maya::platform::protocol_printf("\n");
                break;
            }
            if (const char* ns = ::mm3::env("MM3_NSYS")) {   // (profiling: tokens 8 .. 8 + N under nsys's capture)
                if (g == 8) cudaProfilerStart();
                if (g == 8 + std::atoi(ns)) cudaProfilerStop();
            }
            if (!m.forward(&next, 1, pos++, 1, lg.data(), err)) {
                std::fprintf(stderr, "saguaro mm3: %s\n", err.c_str());
                return 1;
            }
            ++done;
            next = argmax(lg.data());
        }
        t1 = now();
        std::fprintf(stderr, "decode: %d tokens in %.2f s (%.2f tok/s), %ld experts staged in all, %ld on the CPU\n",
                     done, t1 - t0, done / (t1 - t0), m.stats().staged, m.stats().cpu_experts);
        if (::mm3::env("MM3_TIMING") && done > 0) {
            const auto& s2 = m.stats();
            std::fprintf(stderr, "  a token: %.1f ms - routing waits %.1f ms, CPU lane %.1f ms, promotions' copies %.1f ms "
                         "(%ld promoted)\n", 1e3 * s2.t_token / done, 1e3 * s2.t_sync / done, 1e3 * s2.t_lane / done,
                         1e3 * s2.t_promo / done, s2.promoted);
        }
    }
    if (!profile_out.empty()) {
        if (!m.save_profile(profile_out, err)) {
            std::fprintf(stderr, "saguaro mm3: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "wrote the expert profile %s (%ld routings)\n", profile_out.c_str(), m.stats().profiled);
    }
    return 0;
}
