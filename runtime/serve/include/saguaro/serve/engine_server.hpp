// runtime/serve/include/saguaro/serve/engine_server.hpp - the engine side of wire 3 for the model host
// (ref/ARCH-saguaro.md 1 and 2.1: serve/'s EngineServer - codec, handshake, command queue, event writer; D-006).
//
// The protocol fd pair: frames in on fd 0, frames out on the protocol fd (include/saguaro/platform/protocol_out.hpp:
// fd 1 is dup'd for the frames and pointed at stderr, so stray output from linked code cannot corrupt a frame).
// The codec is runtime/wire's generated one (wire_gen.hpp, from wire/schema.toml); the handshake is
// runtime/wire/handshake.hpp's two stages.
//
// Threads: io-in (this class's reader) decodes every frame and turns it into a HostLoop command (submit / cancel /
// quit); the sched thread runs HostLoop::run() and calls the Events below, which write frames under one lock (the
// ARCH's io-out is that lock - a frame is one write).
//
// The batch protocol is QFN's (wire/schema.toml's bgen / bstop / bplace / bq / brp / bra / batch_token / bdone /
// bre, generate.cpp's BGEN path): every request is a bgen, the host places it (D-003: a bgen naming a slot keeps
// that slot as its handle, one naming none gets the lowest free handle) and answers bplace at intake.
#pragma once

#include "saguaro/sched/host_loop.hpp"

#include "wire_gen.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace saguaro::serve {

// The request's sampling table (wire Kv, QE's sampling_keys names: temperature, top_p, top_k, min_p,
// penalty_repeat, penalty_freq, penalty_present, penalty_last_n, seed) as the one sampler's Params; `stop` gets
// the end-of-turn ids the table's "stop" key lists ("1,2,3"). A table without a positive temperature is greedy -
// QFN's default (QE sends no temperature key for a greedy request).
sample::Params params_from(const wire::Kv& kv, std::vector<int32_t>* stop);

class FrameIO {
public:
    FrameIO(int in_fd, int out_fd) : in_(in_fd), out_(out_fd) {}
    bool await(const std::atomic<bool>& stop);   // until there is something to read (or EOF); false when `stop` came first
    bool read(std::vector<uint8_t>& frame);   // false at EOF or a short frame
    void write(const std::vector<uint8_t>& frame);

private:
    int in_, out_;
    std::mutex wmu_;
};

class EngineServer final : public sched::Events {
public:
    explicit EngineServer(FrameIO& io) : io_(io) {}

    // Stage 1 (our hello) and stage 2 (the server's hello_ack, checked: one line with both values on a mismatch,
    // ERR-12). False with `err` - the load stops.
    bool handshake(const std::string& family, const std::string& version, const std::string& stamp,
                   const wire::Kv& caps, wire::Kv& settings, std::string& err);
    void info(const wire::Kv& entries);
    void ready(int64_t max_context);
    void error(const std::string& msg);   // err
    void fatal(const std::string& msg);   // fatal: the engine cannot go on

    // Serve until quit or EOF: the reader thread feeds `loop`, this thread runs it. Returns why it ended.
    std::string serve(sched::HostLoop& loop);

    // ---- sched::Events (the sched thread)
    void placed(int slot, const char* mode, const char* tier, int64_t hint) override;
    void queued(int slot, bool admitted) override;
    void waiting(int slot, const char* reason) override;
    void read_progress(int slot, int64_t pos, int64_t total, double ms, int64_t fresh) override;
    void read_done(int slot, int64_t prompt, int64_t reused, double read_ms, double wait_ms) override;
    void token(int slot, int32_t tok) override;
    void token_lp(int slot, int32_t tok, const sample::LogprobRow& lp) override;   // blp, then batch_token
    void done(int slot, int64_t produced, const char* finish, double ms, int64_t accepted, int64_t offered) override;
    void lost(const std::string& msg) override;
    void failed(int slot, const std::string& msg) override;
    void sent(const conv::Sent& s) override;

private:
    void reader(sched::HostLoop& loop);
    static constexpr int kHandles = 256;   // the handles the driver routes (serve/model_host.py MAX_SLOTS)
    int take_slot(std::optional<int32_t> asked);

    FrameIO& io_;
    std::mutex smu_;
    std::set<int> live_;          // the handles in flight (taken at intake, given back at bdone)
    int next_ = 0;                // the next handle to hand out (in turn over kHandles)
    std::atomic<bool> over_{false};   // the loop ended: the reader stops waiting
    bool lost_ = false;           // the device failed (lost(): fatal sent)
    std::string why_ = "quit";
};

}  // namespace saguaro::serve
