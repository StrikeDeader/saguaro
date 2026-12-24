// runtime/sched/include/saguaro/sched/host_loop.hpp - the model host's step loop (ref/ARCH-saguaro.md 2.2, 3, 7, 8;
// SCHED-1/2/3, D-003, D-010): one loop, on the sched thread, over any registered family's Model.
//
// QFN is the reference (engines/qfn/src/program/generate.cpp's batch path): the loop's turn is QFN's -
//   drain the commands (BGEN / BSTOP intake, generate.cpp:24689-24760), admit into free rows (the BQ answer,
//   24756), read the admitted prompts in chunks between the decode steps (the slot reads beside the running
//   rows: stage_prefill 20763, the BRA line 19080), one decode step over every decoding row x (1 + drafts)
//   (pump 19540 / regroup 19439: ONE window for all rows - SCHED-1, no solo path), the picks verified by the one
//   sampler (QFN's verify.cpp through runtime/sample, D-010), the tokens out (BT 19208), a finished row out
//   (BDONE 18443: stop / length / cancel), its conversation kept (persist_slot 20073 -> conv::Store).
// What QFN has no answer for, invented here and named: the conversation is a record the rows view (ARCH 5.5 -
// QFN's slot IS its conversation), so placement is a free row + the Store's continuation match, and a parked
// or saved conversation comes back into any row; the reply-start checkpoint is the generic form of QFN's turn
// checkpoint (store.hpp).
//
// Threads (ARCH 2.1): submit / cancel / quit are called from the io-in thread (a locked queue + a condition
// variable); everything else - the Model, the Store, the rows, the events - runs on the thread that calls run()
// (or step(), the tests' single-threaded drive).
#pragma once

#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"
#include "saguaro/model/model.hpp"
#include "saguaro/sample/sampler.hpp"

#include <functional>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace saguaro::sched {

struct HostConfig {
    int rows = 2;            // decode rows (the conversations decoded at once; SCHED-3's free rows)
    int max_draft = 0;       // drafts a row a step (0: off; capped by the drafter's max_drafts())
    int chunk = 512;         // prompt tokens a prefill call
    int head_dev = 0;        // the device the logits window lives on (the head's; -1: host)
    double age_step_s = 60;  // ARCH 7's admission aging: +1 rank a step, at most +3, at most 9
    double save_delay_s = 120;  // a conversation idle this long is saved to the session dir (QFN's turn-save
                                // delay), while the loop has nothing else to do; < 0: only at exit
    int32_t turn_token = -1; // the turn-start id (<|im_start|>): the reply-start checkpoint stands before the
                             // prompt's last one (QFN's held_prefix); -1: one token before the prompt's end
    std::function<void()> on_quiet;   // the host's own quiet point before the family's (book as used: take_back)
};

// One request (the wire's bgen). `slot` is the request's handle on the wire (batch_token's flags), chosen by
// the host at intake (D-003: the server picks no row).
struct Submit {
    int slot = -1;
    std::vector<int32_t> prompt;
    int64_t max_new = 0;
    sample::Params params;
    std::vector<int32_t> stop;   // end-of-turn ids: the reply ends after one ("stop")
    int64_t hint = 0;            // the server's conversation id (a display key; never the match)
    int rank = 5;
    uint64_t seq = 0;            // the loop's arrival order (set by submit(): a cancel ends only what came before it)
};

// The loop's outputs, in wire 3's words (the EngineServer writes them as frames; the tests record them).
class Events {
public:
    virtual ~Events() = default;
    virtual void placed(int slot, const char* mode, const char* tier, int64_t hint) = 0;     // bplace
    virtual void queued(int slot, bool admitted) = 0;                                         // bq (+ bwait)
    virtual void read_progress(int slot, int64_t pos, int64_t total, double ms, int64_t fresh) = 0;   // brp
    virtual void read_done(int slot, int64_t prompt, int64_t reused, double read_ms, double wait_ms) = 0;   // bra
    virtual void token(int slot, int32_t tok) = 0;                                            // batch_token
    virtual void done(int slot, int64_t produced, const char* finish, double ms, int64_t accepted,
                      int64_t offered) = 0;                                                   // bdone
    virtual void failed(int slot, const std::string& msg) = 0;                                // bre
    // The device is gone (a sticky error: every later call would fail too) - the session ends (fatal); the
    // server starts a fresh engine (QFN's EngineFault: the engine ends after the failed step).
    virtual void lost(const std::string& msg) = 0;                                           // fatal
};

struct LoopStats {
    uint64_t steps = 0, step_rows = 0, prefill_calls = 0, prefill_tokens = 0, tokens = 0;
    uint64_t drafts_offered = 0, drafts_accepted = 0, admitted = 0, finished = 0, cancelled = 0;
    int max_rows_seen = 0;
    double host_us = 0;   // the loop's own time around the model calls (ARCH 2.4's budget, summed)
    // The acceptance per draft position, engine-wide (llama.cpp's n_acc_tokens_per_pos, speculative.cpp:195:
    // a round that accepted a drafts credits position i for every i < a).  drafts_acc_per_pos[i] counts the
    // rounds that accepted at least i + 1 drafts; draft_rounds the rounds a row was offered drafts - the
    // rate per position is drafts_acc_per_pos[i] / draft_rounds ("accepted tok/round" by position, the
    // figure the engine's done line and the ended line carry).
    std::vector<uint64_t> drafts_acc_per_pos;
    uint64_t draft_rounds = 0;
};

class HostLoop {
public:
    HostLoop(model::Model& m, const model::ModelSpec& spec, conv::Store& store, mem::PartMemory& memory,
             HostConfig cfg, Events& ev);
    ~HostLoop();
    HostLoop(const HostLoop&) = delete;
    HostLoop& operator=(const HostLoop&) = delete;

    // ---- the io-in thread's side (thread-safe)
    void submit(Submit s);
    void cancel(int slot);
    void quit();               // the loop ends once nothing runs (the running rows finish as cancelled)

    // ---- the sched thread
    void run();                // until quit()
    bool step();               // one turn; false when there was nothing to do
    bool idle() const;         // no row, nothing queued
    bool ready() const { return window_ != nullptr; }   // false: the logits window did not allocate (the load fails)
    const LoopStats& stats() const { return stats_; }
    int vocab() const { return vocab_; }

private:
    using Clock = std::chrono::steady_clock;
    enum class Phase : uint8_t { reading, decoding };
    struct Row {
        bool used = false;
        Submit req;
        conv::Record* rec = nullptr;
        Phase phase = Phase::reading;
        int64_t reused = 0;
        int64_t ckpt_at = -1;       // the read's checkpoint position (-1: none this read)
        int32_t pending = 0;        // the last sampled token, not yet in the state
        int64_t produced = 0;
        int64_t accepted = 0, offered = 0;
        // The draft measurement (nc-gl-draft-measure), the per-request line finish() prints: the decode steps
        // the row took part in, the drafter's and the verify step's wall time in microseconds - booked only on
        // the steps the row ran ALONE on (a step's time is shared by every row of it and is never split;
        // solo_steps says how many steps were booked) - and the drafts' acceptance by position (position 0 is
        // the first draft; tested when a draft at that position was offered, ok when it was accepted).
        int64_t steps = 0, solo_steps = 0, draft_us = 0, decode_us = 0;
        std::vector<int64_t> pos_ok, pos_tested;
        // The row's acceptance per draft position (llama.cpp's n_acc_tokens_per_pos's shape): acc_pos[i]
        // the rounds that accepted at least i + 1 drafts, rounds the rounds a draft was offered - the
        // done line's "acc/pos" figure (accepted / rounds).
        std::vector<int64_t> acc_pos;
        int64_t rounds = 0;
        bool cancel = false;
        Clock::time_point t_submit, t_admit, t_first;
    };
    struct Pending {
        Submit req;
        Clock::time_point t;
        bool told = false;
    };

    void drain();
    void admit();
    bool read_one(Row& r);
    bool decode_all();
    void finish(Row& r, const char* why);
    void fail(Row& r, const std::string& msg, bool drop_conv);
    int effective_rank(const Pending& p, Clock::time_point now) const;
    bool emit(Row& r, int32_t tok);   // true when the reply ended at this token
    float* window_host(int rows, int width);
    bool device_lost();   // after a failed model call: does the head's device still answer a copy?
    void end_lost(const std::string& msg);
    double save_idle();   // one due turn save (the session dir): 0 when one was written, else the seconds to the
                          // next due one (< 0: none)

    model::Model& m_;
    model::ModelSpec spec_;
    conv::Store& store_;
    mem::PartMemory& mem_;
    HostConfig cfg_;
    Events& ev_;
    model::spec::ModelDrafter* drafter_ = nullptr;
    sample::Sampler sampler_;
    int vocab_ = 0, max_width_ = 1;

    std::vector<Row> rows_;
    std::deque<Pending> queue_;
    // the logits window (ARCH 3.1: the runtime's, planned for the largest step) and its host copy
    float* window_ = nullptr;
    size_t window_floats_ = 0;
    std::vector<float> window_host_;
    std::vector<int32_t> hist_;   // penalty_rows' scratch

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::vector<Submit> in_submit_;
    std::vector<std::pair<int, uint64_t>> in_cancel_;   // (slot, arrival order)
    uint64_t seq_ = 0;
    bool quit_ = false;
    LoopStats stats_;
};

}  // namespace saguaro::sched
