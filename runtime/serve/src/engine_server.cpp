// runtime/serve/src/engine_server.cpp - the model host's wire 3 session (engine_server.hpp has the design).
#include "saguaro/serve/engine_server.hpp"

#include "handshake.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <io.h>
#include <windows.h>
#define SAGUARO_READ _read
#define SAGUARO_WRITE _write
#else
#include <cerrno>
#include <poll.h>
#include <unistd.h>
#define SAGUARO_READ ::read
#define SAGUARO_WRITE ::write
#endif

namespace saguaro::serve {

namespace {

bool read_exact(int fd, uint8_t* p, size_t n) {
    while (n) {
        const auto k = SAGUARO_READ(fd, p, (unsigned) n);
        if (k <= 0) return false;
        p += k;
        n -= (size_t) k;
    }
    return true;
}

double num(const wire::Value& v) {
    switch (v.t) {
        case wire::Value::T::Int: return (double) v.i;
        case wire::Value::T::Real: return v.d;
        case wire::Value::T::Bool: return v.b ? 1.0 : 0.0;
        default: return std::strtod(v.s.c_str(), nullptr);
    }
}

wire::Value str(const std::string& s) {
    wire::Value v;
    v.t = wire::Value::T::Str;
    v.s = s;
    return v;
}

}  // namespace

sample::Params params_from(const wire::Kv& kv, std::vector<int32_t>* stop) {
    sample::Params p;
    p.greedy = true;
    p.temperature = 0.0f;
    p.top_p = 1.0f;   // QFN's request path's own default (admission_parse.hpp:221,279): absent = the cut off,
                      // not the Params struct's 0.95 - a request that names no top_p sampled the whole list there
    for (const auto& [k, v] : kv) {
        const double x = num(v);
        if (k == "temperature" && x > 0) p.temperature = (float) x, p.greedy = false;
        else if (k == "top_p") p.top_p = (float) x;
        else if (k == "top_k") p.top_k = (int) x;
        else if (k == "min_p") p.min_p = (float) std::clamp(x, 0.0, 1.0);   // QFN's parse clamps it to 0..1
                                                          // (admission_parse.hpp:282): above 1 keeps the head alone there
        else if (k == "penalty_repeat") p.penalty_repeat = (float) x;
        else if (k == "penalty_freq") p.penalty_freq = (float) x;
        else if (k == "penalty_present") p.penalty_present = (float) x;
        else if (k == "penalty_last_n")   // QFN's window: 0..4096 (admission_parse.hpp:283's std::max, then
            p.penalty_last_n = (int) std::clamp(x, 0.0, 4096.0);   // generate.cpp:1084's cap at :17020)
        else if (k == "seed") p.seed = (uint64_t) x;
        else if (k == "stop" && stop) {
            const std::string s = v.t == wire::Value::T::Str ? v.s : std::to_string((long long) x);
            size_t i = 0;
            while (i < s.size()) {
                const size_t j = s.find(',', i);
                const std::string part = s.substr(i, j == std::string::npos ? std::string::npos : j - i);
                if (!part.empty()) stop->push_back((int32_t) std::strtol(part.c_str(), nullptr, 10));
                if (j == std::string::npos) break;
                i = j + 1;
            }
        }
    }
    return p;
}

// ---- FrameIO

bool FrameIO::await(const std::atomic<bool>& stop) {
    while (!stop) {
#ifdef _WIN32
        DWORD n = 0;
        if (!PeekNamedPipe((HANDLE) _get_osfhandle(in_), nullptr, 0, nullptr, &n, nullptr) || n) return true;   // (not a pipe, or closed: read says)
        Sleep(2);
#else
        pollfd p{in_, POLLIN, 0};
        const int r = ::poll(&p, 1, 100);
        if (r > 0 || (r < 0 && errno != EINTR)) return true;
#endif
    }
    return false;
}

bool FrameIO::read(std::vector<uint8_t>& frame) {
    uint8_t head[4];
    if (!read_exact(in_, head, 4)) return false;
    const uint32_t len = (uint32_t) head[0] | ((uint32_t) head[1] << 8) | ((uint32_t) head[2] << 16) |
                         ((uint32_t) head[3] << 24);
    if (len > wire::kMaxFrame) throw wire::wire_error("frame: length " + std::to_string(len) + " over the cap");
    frame.resize(4 + (size_t) len);
    std::memcpy(frame.data(), head, 4);
    return len == 0 || read_exact(in_, frame.data() + 4, len);
}

void FrameIO::write(const std::vector<uint8_t>& frame) {
    std::lock_guard lk(wmu_);
    const uint8_t* p = frame.data();
    size_t n = frame.size();
    while (n) {
        const auto k = SAGUARO_WRITE(out_, p, (unsigned) n);
        if (k <= 0) return;   // the server is gone: the reader's EOF ends the session
        p += k;
        n -= (size_t) k;
    }
}

// ---- the handshake and the load's lines

bool EngineServer::handshake(const std::string& family, const std::string& version, const std::string& stamp,
                             const wire::Kv& caps, wire::Kv& settings, std::string& err) {
    io_.write(wire::engine_hello(family, version, stamp, caps));
    std::vector<uint8_t> f;
    try {
        if (!io_.read(f)) {
            err = "handshake: the server closed the pipe before its hello_ack";
            return false;
        }
        settings = wire::check_hello_ack(f).settings;
    } catch (const wire::wire_error& e) {
        err = e.what();
        return false;
    }
    return true;
}

void EngineServer::info(const wire::Kv& entries) { io_.write(wire::encode_info(wire::Info{entries})); }

void EngineServer::ready(int64_t max_context) { io_.write(wire::encode_ready(wire::Ready{max_context, false})); }

void EngineServer::error(const std::string& msg) { io_.write(wire::encode_err(wire::Err{msg})); }

void EngineServer::fatal(const std::string& msg) { io_.write(wire::encode_fatal(wire::Fatal{msg})); }

// ---- the session

int EngineServer::take_slot(std::optional<int32_t> asked) {
    std::lock_guard lk(smu_);
    if (asked && *asked >= 0) {
        if (live_.count(*asked)) return -1;
        live_.insert(*asked);
        return *asked;
    }
    // in turn, not the lowest free: a freed handle is placed again only after every other one was, so a late
    // bstop of its last request (sent before that consumer read its bdone) cannot reach the next request on it
    for (int k = 0; k < kHandles; ++k) {
        const int s = (next_ + k) % kHandles;
        if (live_.count(s)) continue;
        live_.insert(s);
        next_ = (s + 1) % kHandles;
        return s;
    }
    return -1;
}

void EngineServer::reader(sched::HostLoop& loop) {
    std::vector<uint8_t> f;
    for (;;) {
        try {
            if (!io_.await(over_)) return;   // (the loop ended by itself)
            if (!io_.read(f)) {
                why_ = "the server closed the pipe";
                break;
            }
            const uint8_t kind = f.size() > 4 ? f[4] : 0;
            if (kind == wire::Bgen::msg_kind || kind == wire::Bgeni::msg_kind) {
                // (host-pictures-141 step 1: bgeni is bgen's picture form - the same request with the
                //  IMG1 blob's path; the host's picture step encodes it and the rows go in at the image
                //  tokens' places, host_loop.cpp)
                wire::Bgen b;
                std::string pictures;
                std::vector<uint64_t> img_keys;
                if (kind == wire::Bgeni::msg_kind) {
                    wire::Bgeni bi = wire::decode_bgeni(f);
                    pictures = std::move(bi.file);
                    b.slot = bi.slot;
                    b.max_new = bi.max_new;
                    b.rank = bi.rank;
                    b.sampling = std::move(bi.sampling);
                    b.conv = bi.conv;
                    b.gt = bi.gt;
                    b.tokens = std::move(bi.tokens);
                    // (host-pictures-141 step 4) the request's picture keys, comma-joined hex in prompt
                    // order (the server's hash of each picture's prepared pixels - QFN #2228's img_keys):
                    // the conversation's identity (conv::Store's match).  A key that is not hex takes
                    // none - the token match alone, as before (the server's own validation is the gate)
                    if (b.sampling) {
                        auto it = b.sampling->find("img_keys");
                        if (it != b.sampling->end() && it->second.t == wire::Value::T::Str) {
                            const std::string s = it->second.s;
                            size_t i = 0;
                            bool ok = !s.empty();
                            while (ok && i <= s.size()) {
                                const size_t j = s.find(',', i);
                                const std::string part =
                                    s.substr(i, j == std::string::npos ? std::string::npos : j - i);
                                ok = !part.empty() && part.size() <= 16 &&
                                     part.find_first_not_of("0123456789abcdefABCDEF") == std::string::npos;
                                if (ok) img_keys.push_back((uint64_t) std::strtoull(part.c_str(), nullptr, 16));
                                if (j == std::string::npos) break;
                                i = j + 1;
                            }
                            if (!ok) img_keys.clear();
                        }
                    }
                } else {
                    b = wire::decode_bgen(f);
                }
                const int slot = take_slot(b.slot);
                if (slot < 0) {
                    io_.write(wire::encode_badm(wire::Badm{b.slot.value_or(-1), false, "busy"}));
                    continue;
                }
                sched::Submit s;
                s.slot = slot;
                s.prompt = std::move(b.tokens);
                s.max_new = b.max_new;
                s.params = params_from(b.sampling.value_or(wire::Kv{}), &s.stop);
                // host-logprobs-142: the request's logprobs=<n> (the server's OpenAI logprobs / top_logprobs,
                // checked against this host's INFO logprobs=<n>): the alternatives a token's row reports, 0..20.
                // Absent or not a number: none asked, none paid
                if (b.sampling) {
                    if (auto it = b.sampling->find("logprobs"); it != b.sampling->end()) {
                        const double x = num(it->second);
                        s.lp_top = x > 0 ? (int) std::min<double>(x, (double) sample::kTopLogprobs) : 0;
                    }
                }
                if (b.sampling) {
                    if (auto it = b.sampling->find("logit_bias"); it != b.sampling->end() && it->second.t == wire::Value::T::Str) {
                        const char* c = it->second.s.c_str();   // <id>:<bias>,...
                        while (*c) {
                            char* e = nullptr;
                            const long id = std::strtol(c, &e, 10);
                            if (e == c || *e != ':') break;
                            c = e + 1;
                            const float x = std::strtof(c, &e);
                            if (e == c) break;
                            s.bias.emplace_back((int32_t) id, x);
                            c = *e == ',' ? e + 1 : e;
                        }
                    }
                }
                if (b.sampling) {   // (the server's turbo_keys)
                    if (auto it = b.sampling->find("turbo_drop"); it != b.sampling->end())
                        s.turbo_drop = std::clamp((int) num(it->second), 0, 9);
                    if (auto it = b.sampling->find("turbo_skip"); it != b.sampling->end() && it->second.t == wire::Value::T::Str)
                        s.turbo_skip = it->second.s == "ram" ? 2 : it->second.s == "ssd" ? 1 : 0;
                }
                s.hint = b.conv.value_or(0);
                s.rank = b.rank.value_or(5);
                s.pictures = std::move(pictures);
                s.img_keys = std::move(img_keys);
                // (the bgen k=v `root_doc`: a named shared-document cut, read as a number; anything else
                //  is no cut - the host's root_scan stands, as for a request that names none)
                if (b.sampling) {
                    auto it = b.sampling->find("root_doc");
                    if (it != b.sampling->end() && it->second.t == wire::Value::T::Int && it->second.i >= 0)
                        s.root_doc = it->second.i;
                }
                loop.submit(std::move(s));
            } else if (kind == wire::Bstop::msg_kind) {
                loop.cancel(wire::decode_bstop(f).slot);
            } else if (kind == wire::ConvOut::msg_kind) {
                wire::ConvOut m = wire::decode_conv_out(f);
                loop.send_out(m.id, std::move(m.tokens));
            } else if (kind == wire::ConvIn::msg_kind) {
                loop.take_in(wire::decode_conv_in(f).file);
            } else if (kind == wire::Quit::msg_kind) {
                why_ = "quit";
                break;
            } else if (kind == wire::Gen::msg_kind || kind == wire::Geni::msg_kind) {
                error("the model host takes bgen requests (no solo gen)");
            } else {
                // vram_target / vlend / vreclaim / byield / stop: no give-way yet (the follow-up) - said, not refused
                std::fprintf(stderr, "[host] wire: frame kind %d is not served by the model host yet\n", (int) kind);
            }
        } catch (const wire::wire_error& e) {
            why_ = std::string("wire error: ") + e.what();
            std::fprintf(stderr, "[host] %s\n", why_.c_str());
            break;
        }
    }
    loop.quit();
}

std::string EngineServer::serve(sched::HostLoop& loop) {
    over_ = false;
    std::thread rd([&] { reader(loop); });
    loop.run();
    // the loop can end before the server closes the pipe; the reader never outlives it (it calls loop.quit())
    over_ = true;
    rd.join();
    return lost_ ? std::string("the device failed") : why_;
}

// ---- the events (the sched thread)

void EngineServer::placed(int slot, const char* mode, const char* tier, int64_t hint) {
    wire::Bplace m{slot, mode, tier, std::nullopt};
    if (hint) m.conv = hint;
    io_.write(wire::encode_bplace(m));
}

void EngineServer::queued(int slot, bool admitted) {
    io_.write(wire::encode_bq(wire::Bq{slot, admitted}));
    if (!admitted) io_.write(wire::encode_bwait(wire::Bwait{slot, "rows"}));
}

void EngineServer::waiting(int slot, const char* reason) { io_.write(wire::encode_bwait(wire::Bwait{slot, reason})); }

void EngineServer::read_progress(int slot, int64_t pos, int64_t total, double ms, int64_t fresh) {
    io_.write(wire::encode_brp(wire::Brp{slot, pos, total, 0.0, ms, fresh, ms, std::nullopt}));
}

void EngineServer::read_done(int slot, int64_t prompt, int64_t reused, double read_ms, double wait_ms) {
    wire::Bra m{};
    m.slot = slot;
    m.ok = true;
    m.prompt = prompt;
    m.reused = reused;
    m.read_ms = read_ms;
    m.wait_ms = wait_ms;
    io_.write(wire::encode_bra(m));
}

void EngineServer::token(int slot, int32_t tok) {
    io_.write(wire::encode_batch_token(wire::BatchToken{(uint32_t) slot, {tok}, (uint16_t) slot}));
}

void EngineServer::token_lp(int slot, int32_t tok, const sample::LogprobRow& lp) {
    io_.write(wire::encode_blp(wire::Blp{slot, sample::lp_fields(lp)}));   // (before the token's batch_token)
    token(slot, tok);
}

void EngineServer::done(int slot, int64_t produced, const char* finish, double ms, int64_t accepted,
                        int64_t offered) {
    wire::Bdone m{};
    m.slot = slot;
    m.produced = produced;
    m.finish = finish;
    m.ms = ms;
    m.drafts_accepted = accepted;
    m.drafts_offered = offered;
    {
        std::lock_guard lk(smu_);   // free before the bdone: a bgen naming this handle after it is honoured
        live_.erase(slot);
    }
    io_.write(wire::encode_bdone(m));
}

void EngineServer::failed(int slot, const std::string& msg) { io_.write(wire::encode_bre(wire::Bre{slot, msg})); }

void EngineServer::sent(const conv::Sent& s) { io_.write(wire::encode_conv_sent(wire::ConvSent{s.id, s.ok, s.file, s.held})); }

void EngineServer::lost(const std::string& msg) {
    lost_ = true;
    fatal(msg);
}

}  // namespace saguaro::serve
