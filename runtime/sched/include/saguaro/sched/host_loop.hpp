// runtime/sched/include/saguaro/sched/host_loop.hpp - the model host's step loop (ref/ARCH-saguaro.md 2.2, 3, 7, 8;
// SCHED-1/2/3, D-003, D-010): one loop, on the sched thread, over any registered family's Model.
//
// QFN is the reference (engines/qfn/src/program/generate.cpp's batch path): the loop's turn is QFN's -
//   drain the commands (BGEN / BSTOP intake, generate.cpp:24689-24760), admit into free rows (the BQ answer,
//   24756), read the admitted prompts in chunks between the decode steps (the slot reads beside the running
//   rows: stage_prefill 20763, the BRA line 19080), one decode step a lane over an even share of the decoding
//   rows x (1 + drafts) (pump 19540; one lane: every row - SCHED-1, no solo path; QFN's groups are fixed slots that
//   regroup 19439 evens out, here a group is formed anew from the free rows), the picks verified by the one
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
#include "saguaro/sample/logprobs.hpp"
#include "saguaro/sample/picker.hpp"
#include "saguaro/sched/img1.hpp"
#include "saguaro/sample/sampler.hpp"

#include "saguaro/sched/draft_width.hpp"
#include "saguaro/sched/grow_wait.hpp"

#include <algorithm>
#include <functional>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <list>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace saguaro::sched {

struct HostConfig {
    int rows = 2;            // decode rows (the conversations decoded at once; SCHED-3's free rows)
    int max_draft = 0;       // drafts a row a step (0: off; capped by the drafter's max_drafts())
    bool fixed_draft = false;   // verify every draft; else the step's width follows acceptance and cost (draft_width.hpp)
    sample::WindowPicker* picker = nullptr;   // picks on the head's card (the caller's; null: every row on the host)
    bool check_picks = false;   // tests: the host picks every row too, a difference is logged and counted
    int lanes = 0;           // steps under way at once, at most the model's lanes() (0: those)
    int group_min = 4;       // ... each with this many chats at least: on two T4 pairs one step over 6 chats beats two over 3
                             // (103 against 95 tok/s); at 4 and at 8 chats both ways are level
    double gather_ms = 0;    // after a request is placed, wait this long for the next: the server sends it once it has the answer
    bool keep_lanes = false; // a chat decodes in one lane, the lanes level within one chat (QFN's slot groups and
                             // SAGUARO_REGROUP); group_min is then 1
    int chunk = 512;         // prompt tokens a prefill call
    int64_t lone_chunk = 0;  // ... while that read is the only work (Model::lone_read; 0: chunk)
    // Beside decoding rows, one row's call at a time.  0: a call of about beside_ms (at least beside_least tokens), then one step.
    // Above 0 (QFN: SAGUARO_BATCH_DECODE_SHARE, 0.5; 1 for its reads on a layer split): decoding gets up to this share of the
    // read's time - within the call where the model reads beside steps (Model::reads_beside), else after such a call.
    double decode_share = 0;
    double beside_ms = 1000;   // (Model::read_turn_ms)
    int64_t beside_least = 512;   // ... and never fewer tokens than this
    int64_t read_turn = 2048;   // a part of a read that takes turns with others (QFN's SAGUARO_READ_YIELD_CHUNK)
    double read_starve_s = 20;   // beside decoding rows the read with the least left goes first, one that got no call for this long before it (QFN's)
    int64_t read_alone_over = 2048;   // while nothing decodes, a read with more than this left goes alone (Model::reads_yield)
    size_t keep_freed = (size_t) 1 << 30;   // so much memory chats gave up is kept beside steps before they land for it (quiet_memory.hpp)
    int head_dev = 0;        // the device the logits window lives on (the head's; -1: host)
    int vision_dev = -1;     // the card a picture is encoded on: the one the plan books the loan on (-1: none)
    double age_step_s = 60;  // ARCH 7's admission aging: +1 rank a step, at most +3, at most 9
    double save_delay_s = 120;  // a conversation idle this long is saved to the session dir (QFN's turn-save
                                // delay), while the loop has nothing else to do; < 0: only at exit
    int64_t save_min_tokens = 0;   // a shorter conversation is not saved at its turns (QFN's SAGUARO_TURN_SAVE_MIN_TOKENS)
    bool save_quiet = false;       // turn saves begin only while no row runs (SAGUARO_TURN_SAVE_QUIET)
    double idle_give_s = 0;  // a conversation idle this long gives its card memory back, its copy stays in RAM (QFN's
                             // SAGUARO_ELASTIC_IDLE_S), while no row runs; 0: only when another needs the room
    std::function<bool()> cache_short;   // the family's cache misses room the chats took: with nothing run for `short_rest_s`
    double short_rest_s = 15;            // every idle chat but the newest rests before idle_give_s (QFN's settled rest)
    int32_t turn_token = -1; // the turn-start id (<|im_start|>): the reply-start checkpoint stands before the
                             // prompt's last one (QFN's held_prefix); -1: one token before the prompt's end
    int32_t root_token = -1; // the turn-start id the shared opening is found by (conv/root.hpp); -1: turn_token
    int64_t root_min = 2048; // a shorter opening is read again (QFN's --prompt-cache-root); 0: no roots
    bool root_doc = false;   // a request's named cut inside its first user message (Submit::root_doc) is a
                             // root_at too (docs/research/SHARED-OPENINGS.md section 3); off until measured
                             // on a card: a named cut is then ignored and root_scan stands
    int64_t retry_ms = grow_wait::kRetryMs, stuck_ms = grow_wait::kStuckMs;   // (tests shorten them)
    // SAGUARO_HOST_WAIT_ON_SHORTFALL (host_main reads it; off by default): a memory shortfall holds the row and
    // retries on the hold timer instead of ending one answer after stuck_ms.  Only a `length` end at max_cells,
    // a cancel, or a failure that is not a memory shortage (a need past max_cells, a copy or prefill failure -
    // the callers fail those, they never hold) ends it: there is no stuck-clock end behind the switch.
    bool wait_on_shortfall = false;
    // The picture encoder's room on a card: the family's cache gives `bytes` way (Model::give_way; the bytes it gave) and
    // takes them back after card_back().  Unset: only parked chats make room for it.
    std::function<uint64_t(int dev, uint64_t bytes)> card_lend;
    std::function<void(int dev)> card_back;
    std::function<void()> on_ended;   // beside other answers: some have ended, no chat opens or is read (at most once in `ended_every_s`)
    double ended_every_s = 1;
    std::function<void()> on_quiet;   // the host's own quiet point before the family's (book as used: take_back)
    std::function<void(int slot, int64_t tokens)> on_done;   // an answer ended, its room is settled (the RAM ledger's line)
    std::string vision_file;          // the picture encoder's file (the mmproj): part of every picture's cache key
                                      // (mmproj-reserve-142 step 2; empty: the key is the picture alone)
    double pic_idle_s = 10;           // the picture encoder's memory goes back after this long without an encode
    int64_t watchdog_ms = 0, watchdog_io_ms = 0;   // run(): no progress for this long ends the process (watchdog.hpp; 0: off)
    std::function<void()> on_stall;   // (the tests': in the place of that end)
    int pic_cache_cap = 64;           // the picture-encoding cache's entries (QFN's Vision cap, serve/qfn_engine.py):
                                      // host RAM, oldest out; 0: every request encodes again
    uint64_t pic_cache_bytes = kPicCacheBytes;   // ... and its bytes: the oldest leave past either
};

// One request (the wire's bgen). `slot` is the request's handle on the wire (batch_token's flags), chosen by
// the host at intake (D-003: the server picks no row).
struct Submit {
    int slot = -1;
    std::vector<int32_t> prompt;
    int64_t max_new = 0;
    sample::Params params;
    int lp_top = -1;            // the wire's bgen `logprobs=<n>` (host-logprobs-142): -1 the request asked none
                                // (no blp, no host copy, no host pick forced); 0..sample::kTopLogprobs it asked
                                // - how many alternatives a token's row reports (0: the token's logprob alone),
                                // clamped at intake
    int turbo_drop = 0, turbo_skip = 0;   // the wire's bgen `turbo_drop=<n>` and `turbo_skip=ssd|ram` (1 | 2): model.hpp's SeqView
    std::vector<std::pair<int32_t, float>> bias;   // the wire's bgen `logit_bias`: token ids and what their logits get (-100: never)
    std::vector<float> bias_row;                   // ... as Params::logit_bias takes it, written by the loop
    std::vector<int32_t> stop;   // end-of-turn ids: the reply ends after one ("stop")
    int64_t hint = 0;            // the server's conversation id (a display key; never the match)
    int rank = 5;
    int64_t root_doc = -1;       // the wire's bgen k=v `root_doc`: a named shared-document cut in this
                                 // prompt - the first root_doc tokens are a document other chats begin
                                 // with, kept as a root at that position when HostConfig::root_doc is on
                                 // (conv::root_cut checks it); -1: none named
    uint64_t seq = 0;            // the loop's arrival order (set by submit(): a cancel ends only what came before it)
    std::string pictures;        // the wire's bgeni `file`: the request's IMG1 blob's path (empty: a text
                                 // request).  The host's picture step (host_loop.cpp) encodes it with the
                                 // family's tower and the rows go in at the image tokens' places.
    std::vector<uint64_t> img_keys;   // (host-pictures-141 step 4) the request's picture keys, in prompt
                                      // order (the server's hash of each picture's prepared pixels - QFN
                                      // #2228's img_keys): the conversation's identity - a record matches
                                      // only while its own keys are a prefix of these, so a changed
                                      // picture is another chat (conv::Store's match / Record::img_keys).
                                      // Empty: a text request, or a client that sends none.
};

// The loop's outputs, in wire 3's words (the EngineServer writes them as frames; the tests record them).
class Events {
public:
    virtual ~Events() = default;
    virtual void placed(int slot, const char* mode, const char* tier, int64_t hint) = 0;     // bplace
    virtual void queued(int slot, bool admitted) = 0;                                         // bq (+ bwait)
    virtual void waiting(int /*slot*/, const char* /*reason*/) {}                              // bwait
    virtual void read_progress(int slot, int64_t pos, int64_t total, double ms, int64_t fresh) = 0;   // brp
    virtual void read_done(int slot, int64_t prompt, int64_t reused, double read_ms, double wait_ms) = 0;   // bra
    virtual void token(int slot, int32_t tok) = 0;                                            // batch_token
    // The written token's logprob row (the wire's blp, before the token's batch_token): the request asked for
    // logprobs (Submit.lp_top).  The default is the token itself - an Events that does not care about
    // logprobs loses them, never fails (host-logprobs-142).
    virtual void token_lp(int slot, int32_t tok, const sample::LogprobRow& /*lp*/) { token(slot, tok); }
    virtual void done(int slot, int64_t produced, const char* finish, double ms, int64_t accepted,
                      int64_t offered) = 0;                                                   // bdone
    virtual void failed(int slot, const std::string& msg) = 0;                                // bre
    virtual void sent(const conv::Sent& /*s*/) {}                                              // conv_sent
    // The device is gone (a sticky error: every later call would fail too) - the session ends (fatal); the
    // server starts a fresh engine (QFN's EngineFault: the engine ends after the failed step).
    virtual void lost(const std::string& msg) = 0;                                           // fatal
};

struct LoopStats {
    uint64_t steps = 0, step_rows = 0, prefill_calls = 0, prefill_tokens = 0, tokens = 0;
    uint64_t drafts_offered = 0, drafts_accepted = 0, admitted = 0, finished = 0, cancelled = 0;
    int max_rows_seen = 0;
    uint64_t held = 0, paused = 0, memory_ends = 0;   // answers that waited for memory / gave theirs meanwhile / ended for it
    double host_us = 0;   // the loop's own time around the model calls (ARCH 2.4's budget, summed)
    // The acceptance per draft position, engine-wide (llama.cpp's n_acc_tokens_per_pos, speculative.cpp:195:
    // a round that accepted a drafts credits position i for every i < a).  drafts_acc_per_pos[i] counts the
    // rounds that accepted at least i + 1 drafts; draft_rounds the rounds a row was offered drafts - the
    // rate per position is drafts_acc_per_pos[i] / draft_rounds ("accepted tok/round" by position, the
    // figure the engine's done line and the ended line carry).
    std::vector<uint64_t> drafts_acc_per_pos;
    uint64_t draft_rounds = 0;
    // The decode steps by their chats (index chats - 1): how many, their summed width, and the time in the drafter,
    // the verify call and the picks.
    struct StepTime {
        uint64_t steps = 0, width = 0;
        double draft_ms = 0, verify_ms = 0, pick_ms = 0;
        double every_ms = 0;   // the step's share of the clock: since it began or the step before ended, the later
    };
    std::vector<StepTime> by_rows;
    uint64_t picks_card = 0, picks_host = 0, picks_differ = 0;   // chats' steps picked on each side; check_picks' differences (tokens)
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
    void send_out(int64_t id, std::vector<int32_t> tokens);   // conv_out: Store::send_out, the answer Events::sent
    void take_in(std::string file);                           // conv_in: Store::adopt, before any later submit
    void quit();               // the loop ends once nothing runs (the running rows finish as cancelled)

    // ---- the sched thread
    void run();                // until quit()
    bool step();               // one turn; false when there was nothing to do
    bool idle() const;         // no row, nothing queued
    bool ready() const { return window_ != nullptr; }   // false: the logits window did not allocate (the load fails)
    const LoopStats& stats() const { return stats_; }
    const DraftWidth& draft_widths() const { return widths_; }
    int vocab() const { return vocab_; }

    /// The steps this loop asks the model for over `lanes` lanes, up to `width` cells a row; the last is the largest.
    static std::vector<model::StepShape> step_shapes(const HostConfig& cfg, int lanes, int width);

private:
    static size_t group_count(size_t chats, int group_min, size_t lanes) {
        return std::clamp(chats / (size_t) std::max(1, group_min), size_t(1), lanes);
    }
    using Clock = std::chrono::steady_clock;
    // opening: admitted, its conversation still to come (its file is being read, or memory for it is short)
    enum class Phase : uint8_t { opening, reading, decoding };
    // One picture request's encode (the host's picture step): the IMG1 blob's path, the SVE1 answer's
    // path the tower writes, and the completion the read waits on.  The encoder thread owns the job while
    // it runs (the queue holds a shared_ptr); the row holds it too, and drops it (and the answer file) at
    // finish / fail / a cancel - `abandoned` then stops the encoder before it writes.
    struct PicJob {
        std::string blob;   // the request's IMG1 blob (the wire's bgeni `file`)
        std::string out;    // the tower's SVE1 answer's path (the host's temp folder)
        std::atomic<bool> done{false};        // the encode ended (ok or not): set after err
        std::atomic<bool> failed{false};      // the tower refused or failed: err says why
        std::atomic<bool> abandoned{false};   // the row ended before the read: the encoder skips it
        std::string err;                      // the tower's words (written before done / failed)
        int slot = -1;                        // the request's (the log lines')
        // chosen when the encode starts (pic_place), before the encoder thread has the job
        bool gpu = false;
        std::vector<uint64_t> parked;         // the chats parked for its room, by Record::id: one may be dropped meanwhile
    };
    struct Row {
        bool used = false;
        Submit req;
        conv::Record* rec = nullptr;
        Phase phase = Phase::opening;
        conv::Match match;          // opening: the conversation it goes on from
        grow_wait::Hold hold;       // memory is short: the row sits out, the others go on
        int64_t wide_next = 0;      // room for drafts was refused: asked again then
        int64_t reused = 0;
        bool root_tried = false;    // a shared opening's copy was tried and failed: read as if there were none
        int64_t root_at = -1;       // the prompt's shared opening ends here (-1: none, or the state is past it)
        int64_t msg_at = -1, point_at = -1;   // ... and its next restore points (StoreConfig::point_every)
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
        DraftRates rates;           // the chat's recent acceptance by draft probability
        bool cancel = false;
        // the picture step (host-pictures-141 step 1): a bgeni request's encode and, once the read has
        // it, the rows built from the tower's answer (absolute positions - the IMG1 records' `start`)
        std::shared_ptr<PicJob> pic;
        std::vector<Img1Header> pic_heads;
        bool pic_built = false;
        std::vector<model::PictureRows> pic_rows;
        std::vector<std::vector<float>> pic_bufs;
        int lane = -1;              // the step it is in
        int home = -1;              // keep_lanes: the lane it decodes in
        uint64_t turn = 0;          // its last step: the group takes the chats that waited longest
        Clock::time_point t_submit, t_admit, t_first, t_read;   // t_read: its read's last call, or its start
    };
    // One step under way: a group of the decoding chats, from its drafts to its picks.
    struct Group {
        std::vector<Row*> rows;
        std::vector<int> nd, want;        // per row: the drafts verified, and asked for
        std::vector<int32_t> tokens;      // rows x width
        std::vector<float> dq;            // rows x max_draft: the drafts' probabilities
        std::vector<int32_t> first;       // per row: its first draft, -1: none
        int asked = 0;                    // rows the drafter was asked for
        std::vector<model::SeqView> views;
        model::HandleSet handles;
        model::StepOut out;
        float* window = nullptr;          // the lane's part of the logits window
        int width = 1;
        int64_t depth = 0;
        bool alone = false, beside_read = false;   // no other step / a prompt read ran meanwhile
        double draft_ms = 0;
        Clock::time_point t0, t_model;
    };
    struct Pending {
        Submit req;
        Clock::time_point t;
        bool told = false;
    };

    void drain();
    struct Reading {
        Row* row = nullptr;       // whose call is under way (null: none)
        int64_t pos = 0, n = 0;
        model::SeqView view;
        sample::LogitsWindow logits;
        model::ReadCtx ctx;
        bool over = false;        // answered before the call's end (Model::read_part_over)
    };
    // a lone call's restore points, copied card by card at the ends of its chunks
    struct {
        std::mutex mu;
        std::map<int, int64_t> last;    // [card] where its last one stands
        std::list<conv::Point> points;
        int64_t most = 0;               // (what the RAM takes)
    } ahead_;
    void join_reads(bool& worked);    // the rows that wait to be read go into the call under way
    bool part_over();             // one of the call's parts is through and not yet answered
    void parts_ended();
    void admit();
    void read_rows(double& model_ms, bool& worked);
    bool read_one(Row& r);
    bool read_ready(Row& r, bool& worked);   // its next chunk stands in reading_
    bool read_group(bool& worked);           // several rows' chunks in one call (Model::reads_together)
    void reads_begin();
    void reads_ended(model::Status st);      // the call over reading_ is over: its rows go on
    bool read_ended(Reading& c, model::Status st, bool ended);
    bool reads_beside() const { return cfg_.decode_share > 0 && m_.reads_beside(); }
    bool open(Row& r);            // its conversation back, or a new one; false: it waits
    /// Memory for `r` is short (or it is paused): it holds, or - nothing can help any more and
    /// wait_on_shortfall is off - one answer ends.
    void hold(Row& r, const std::string& what);
    bool resume(Row& r);          // a held row's conversation on the cards again; false: it holds on
    void pause_newest();          // every running row holds: the newest gives its card memory to the others
    double hold_due() const;      // seconds to the next held row's retry (< 0: none)
    bool any_row() const;
    bool open_with_root(Row& r);   // at position 0: a kept root copied in; true: another row reads it now, wait
    bool decoding() const;
    int64_t read_chunk() const;
    bool lone_read(const Row& r) const;   // r's read is all there is to do
    /// Fills the free lanes: each takes the free decoding chats that waited longest, an even share of all of them.
    bool start_groups();
    bool start_homes();
    void begin_group(int lane, std::vector<Row*> rows);
    void finish_group(int lane);
    bool decode_turn();   // fills the lanes and finishes the oldest step, with those of any other that has landed
    void finish(Row& r, const char* why);
    void fail(Row& r, const std::string& msg, bool drop_conv);
    int effective_rank(const Pending& p, Clock::time_point now) const;
    void find_state(Row& r);
    void keep_checkpoint(Row& r);
    bool emit(Row& r, int32_t tok, const sample::LogprobRow* lp = nullptr);   // true when the reply ended at this token
    /// Every row's tokens: on the card where it can, else that row's logits are copied and picked here.  False: a copy failed.
    bool pick_rows(std::span<sample::PickRow> rows);
    bool pick_on_host(const sample::PickRow& r, int32_t* out);
    /// A written token's logprob row (host-logprobs-142): the cell's logits on the host, the penalties over
    /// `hist` (the cell's window row, null without penalties).  False: the copy failed (the device is gone -
    /// the caller fails the row, as on a pick failure; a request that asked is never answered without them).
    bool lp_row_for(const Row& r, const float* logits, const int32_t* hist, int32_t tok, sample::LogprobRow& out);
    bool device_lost();   // after a failed model call: does the head's device still answer a copy?
    void end_lost(const std::string& msg);
    double idle_due() const;   // the seconds to the next chat's rest (HostConfig::idle_give_s; < 0: none)
    double rest_after(const conv::Record& rec) const;   // the seconds until this idle chat is due for it
    bool rest_idle();     // the chats due go to RAM; true: one did
    double save_due();    // the turn saves that are due begin (the session dir); the seconds to the next one (< 0: none)
    // The picture step (host-pictures-141 step 1): one encode at a time on its own thread, so a text
    // answer keeps running beside an encode.  `encode_loop` is that thread; `pic_start` books an admitted
    // picture request's encode; a read whose encode has not landed is skipped, never blocked on, and
    // `pics_ready` ends the loop's wait.
    void encode_loop();
    // One encode through the picture cache (mmproj-reserve-142 step 2): the blob's pictures already kept are
    // reused, only the rest go to the tower (in one filtered blob), and the merged answer is written to
    // job->out for pic_build.  False + err: the blob or the tower's answer would not read.  The cache is
    // this thread's alone (encode_loop is the only caller); the HostLoop destructor frees it (unload).
    bool encode_cached(const std::shared_ptr<PicJob>& job, std::string& err);
    bool run_tower(const PicJob& job, const std::string& blob, const std::string& out, std::string& err);
    void pic_start(Row& r);   // the row's encode is asked for
    bool pic_turn();          // the encodes, one at a time: a landed one's room back, the next one placed and started
    int64_t first_picture(const Row& r, int64_t pos) const;
    void note_pictures(Row& r, int64_t end);
    bool pic_build(Row& r, int64_t total, std::string& err);
    bool tower_room();    // once a second: the encoder's room is kept free while it is on a card (QFN's VRAM floor with
                          // VLEND), and goes back after its idle time; true: it went back
    bool pics_ready() const;
    /// A row whose encode has not landed yet: it is not running (no card work of its own, no memory
    /// to give) - the give-way's `runs` count (hold()) does not count it, so a waiting encode cannot
    /// hold up the stuck clock or the pause of a held row.
    bool pic_waiting(const Row& r) const { return r.pic && !r.pic_built && !r.pic->done.load(); }
    void pic_drop(Row& r);   // the row's encode's answer file gone (finish / fail / a cancel)
    // (gl-pictures-141 step 5) R1's order for a picture request's encode, from the facts at the moment it starts
    // (host_loop.cpp): the free VRAM now; else the K/V park, then the encode; else the CPU.
    void pic_place(Row& r);
    void restore_pics(const PicJob& job);

    model::Model& m_;
    model::ModelSpec spec_;
    conv::Store& store_;
    mem::PartMemory& mem_;
    HostConfig cfg_;
    Events& ev_;
    model::spec::ModelDrafter* drafter_ = nullptr;
    model::vision::Tower* tower_ = nullptr;   // the family's picture encoder (nullptr: no pictures)
    int tower_lent_ = -1;                     // the card whose cache gave way for it
    bool tower_busy_ = false;   // it is on a card, or on its way there
    Clock::time_point tower_seen_{};
    sample::Sampler sampler_;
    DraftWidth widths_{1, 1};
    int vocab_ = 0, max_width_ = 1;

    std::vector<Row> rows_;
    std::deque<Pending> queue_;
    std::vector<Row*> read_order_;   // read_rows' scratch
    uint64_t pic_next_ = 0;          // the request with pictures a call of others ended for (0: none)
    double read_rate_ = 0;        // prompt tokens a ms, measured (0: not yet)
    double decode_due_ms_ = 0;    // decode time owed since the last read beside it
    std::vector<Reading> reading_;   // the read call under way, its rows (empty: none)
    std::vector<model::Model::ReadPart> parts_;
    bool reads(const Row* r) const { return std::any_of(reading_.begin(), reading_.end(), [&](const Reading& c) { return c.row == r && !c.over; }); }
    grow_wait::StuckClock stuck_;
    // the logits window (ARCH 3.1: the runtime's, planned for the largest step) and its host copy
    // the last cell is the prompt read's: steps may be under way while a read ends
    float* window_ = nullptr;
    size_t window_floats_ = 0;
    float* read_cell_ = nullptr;
    std::vector<Group> groups_;   // [lane]
    std::deque<int> under_way_;   // the lanes in the order they began
    uint64_t turn_ = 0;
    Clock::time_point last_done_{};
    std::vector<float> window_host_;   // one row at a time, sized by the first that needs it
    std::vector<int32_t> hist_;   // penalty_rows' scratch
    std::vector<float> lp_host_;   // one cell's logits at a time, for the logprob rows (host-logprobs-142)
    std::vector<sample::LogprobRow> lp_rows_;   // the step's rows' logprob rows, by emitted cell (same)

    // the picture cache (mmproj-reserve-142 step 2): one entry per picture, oldest first, in host RAM
    // (the encode thread's alone; freed when the loop is destroyed).  A hit is the newest use: it moves to the back.
    std::deque<std::pair<std::string, Sve1Record>> pic_cache_;
    uint64_t pic_cache_held_ = 0;   // its rows' bytes
    std::deque<std::shared_ptr<PicJob>> pic_queue_;   // the encodes asked for, in order (this thread's)
    std::shared_ptr<PicJob> pic_running_;             // ... and the one the encoder thread has
    // the picture step's encoder thread (started at the first picture request, joined at the loop's end)
    std::thread enc_th_;
    std::mutex enc_mu_;
    std::condition_variable enc_cv_;
    std::deque<std::shared_ptr<PicJob>> enc_queue_;
    bool enc_quit_ = false;
    uint64_t enc_n_ = 0;          // the answer files' counter (the unique names)

    // the watchdog's view of the loop: finished work, whether some is under way, where the loop is
    std::atomic<uint64_t> beats_{0};
    std::atomic<bool> busy_{false};
    std::atomic<int64_t> allow_until_ms_{0};
    std::atomic<const char*> at_{"the loop"};
    std::thread::native_handle_type thread_{};   // the loop's own (run())
    [[noreturn]] void stalled();
    std::atomic<bool> stop_{false};   // the model's stop flag: quit() sets it, or the cancel of the chat being read; prefill pieces see it
    mutable std::mutex mu_;
    bool lone_call_ = false;          // (with mu_) a read of up to lone_chunk is under way
    bool open_call_ = false;          // (with mu_) rows join the call under way (Model::read_join): a request does not end it
    std::atomic<bool> yield_{false};  // a request came while a read was under way (ReadCtx::yield)
    std::atomic<bool> news_{false};   // in_submit_ holds a request
    std::vector<int> read_slots_;     // the slots whose read is under way
    // A read that began while nothing else read or decoded goes on alone: only a prompt with under half its length left goes
    // before it (#656, serve/qfn_engine.py's _shorter_waiting), others wait for its end.  Its request (0: none).
    uint64_t lone_seq_ = 0;
    bool ended_ = false;   // an answer ended since on_ended
    Clock::time_point t_ended_{};
    int64_t starved_part_ = 0;   // > 0: starved rows go before others, for this much each (read_rows)
    bool starved(const Row& r, Clock::time_point now) const { return std::chrono::duration<double>(now - r.t_read).count() >= cfg_.read_starve_s; }
    static bool goes_before(size_t left, size_t lone) { return left * 2 <= lone; }
    std::condition_variable cv_;
    std::vector<Submit> in_submit_;
    bool taking_ = false;       // drain() has taken requests that are not in queue_ yet (idle() asks from other threads)
    struct Move {
        int64_t id = 0;
        std::vector<int32_t> tokens;   // out
        std::string file;              // in ("": out)
    };
    std::vector<Move> in_moves_;
    std::vector<std::pair<int, uint64_t>> in_cancel_;   // (slot, arrival order)
    uint64_t seq_ = 0;
    bool quit_ = false;
    bool io_ = false;             // the session folder's threads have something for the loop
    LoopStats stats_;
};

}  // namespace saguaro::sched
