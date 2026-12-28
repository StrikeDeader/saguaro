// models/qfn/qfn_read.hpp - a prompt's read on the model host: the host's chunk through QFN's prompt path (qfn_prompt.hpp)
// into the row's bound state (qfn_state.hpp), alone or on a thread of its own beside the decode windows.  Translated from
// generate.cpp's adm_read / adm_run / fl_take; queueing, checkpoints and shared openings are the host loop's.
#pragma once

#include "qfn_prompt.hpp"
#include "qfn_state.hpp"

#include <atomic>
#include <chrono>
#include <deque>
#include <list>
#include <mutex>
#include <functional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace saguaro::model::qfn {

void own_cpus();   // the calling thread off the host thread's core

class ReadPath {
public:
    explicit ReadPath(LoadState& st);
    ~ReadPath();
    ReadPath(const ReadPath&) = delete;
    ReadPath& operator=(const ReadPath&) = delete;

    // ---- what the engine gives before init(); the first four are required
    std::function<bool(const SeqView&, int64_t end, int64_t total, RowState&, std::string&)> hold;   // HostEngine::hold
    std::function<void(const RowState&, int64_t pos, std::span<const int32_t> tail)> stand;     // HostEngine::stand
    std::function<SeqState(const RowState&, int64_t pos, std::span<const int32_t> tail)> seq_at;   // StateBinding::seq_at
    std::function<void(const RowState&, bool)> busy;                                            // StateBinding::busy
    // Tokens through the decode windows, beside the steps under way (StepPipe::rows_begin / rows_landed).
    std::function<bool(std::span<RowRun>, const std::atomic<bool>* stop, std::string&)> rows_begin;
    std::function<bool(std::span<RowRun>)> rows_landed;
    std::function<bool(std::string&)> land_steps;      // every step under way has landed: before experts' slots are lent
    std::function<bool(std::string&)> room;            // VRAM for the launches of a read (HostEngine's card_room)
    std::function<bool(std::string&)> quiet_experts;   // the adaptive tier moves nothing any more (TierLoop::quiesce)
    std::function<void()> res_upload;                  // the residency tables to every card (AdaptTier::res_upload)
    // The drafter's K/V from a chunk's last residual rows, on the last stage's card (SeatDrafts::prompt_rows): rows, the
    // chunk's tokens, its position, the token after it (-1: not known yet), the prompt's length, the last stage's path.
    std::function<bool(const RowState&, const SeqView&, const float* rows, std::span<const int32_t>, int64_t pos, int32_t next,
                       int64_t total, strata::prefill::Prefill*, std::string&)> on_rows;
    // A read's pictures: the positions' table and the embedding rows by absolute position (null: text); called with an
    // empty span to put the table back.
    std::function<bool(const RowState&, std::span<const PictureRows>, int64_t reach, const float* const*& rows, std::string&)> pictures;
    const std::atomic<bool>* stop = nullptr;

    bool init(std::string& err);                       // PromptPath::setup() and the reads' own buffers

    int64_t chunk() const;                             // what the host should hand over at once
    int64_t lone_read() const;                         // ... and while nothing else runs (0: no more)
    double turn_ms() const { return turn_ms_; }
    bool beside() const { return serial_ == nullptr; } // a read may run beside the decode windows
    Status read(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx);
    Status begin(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx);
    int together() const;                              // prompts in one shared chunk (SAGUARO_BATCH_READS), 1: off
    Status begin(std::span<Model::ReadPart> parts);    // several rows' reads at once, by the prompt path's queue
    bool landed();                                     // on the host's thread: the last tokens go into the windows meanwhile
    Status finish();
    bool join(Model::ReadPart& part);                  // Model::read_join
    bool part_over(Model::ReadPart& part);   // a short read among several: its last token is through (Model::read_part_over)
    int64_t short_most() const { return std::max<int64_t>(lane_max_, st_.options->short_read); }
    bool reading() const { return busy_; }
    void print_stack();   // the read's thread's, for the watchdog
    void cut_short() { cut_.store(true, std::memory_order_release); }   // the read under way ends at its next chunk
    // The last window's last-layer rows of a seat (StepPipe::residuals), for on_rows after a window.
    std::function<const float*(int seat)> window_rows;
    bool loan_out() const { return lent_; }            // experts' slots hold a read's buffers: the tier keeps still
    int64_t lent_from(size_t stage) const {            // the first slot of that stage's cache a read has out; -1: none
        if (!lent_ || stage >= prompt.pf_parts.size()) return -1;
        const PromptPath::PfPart& p = prompt.pf_parts[stage];
        return p.lent_chunk > 0 ? p.first_now : -1;
    }

    // Around every decode step: a read stands back while steps are wanted, and a loan nobody reads on goes back.
    void step_begins();
    bool step_due(std::string& err);

    PromptPath prompt;

private:
    using Clock = std::chrono::steady_clock;
    bool start(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx, bool beside, std::string& err);
    bool lend(int64_t tokens, int64_t reach, const RowState& seat, std::string& err);
    bool give_back(std::string& err);
    bool run(std::string& err);                        // on the read's thread
    bool sync(std::string& err);
    void settle(bool ok, std::string err);
    void settle_shared();
    void settle_done();                                // the read's thread has ended
    Status end();
    Status refuse(std::string err);
    // A chunk's tokens from `from` on through the windows: into runs_, all of those run, how far one came.
    void add_run(const RowState& seat, const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx, int64_t from, int64_t ahead) {
        fill_run(runs_.emplace_back(), seat, row, chunk, ctx, from, ahead);
    }
    void fill_run(RowRun& r, const RowState& seat, const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx, int64_t from, int64_t ahead);
    void run_rows();
    static Status ran(const RowRun& r, int64_t from);
    // SAGUARO_FAST_LANE(_MAX): so few tokens left to read go through the windows
    bool short_left(int64_t n) const { return n - 1 <= short_most(); }
    strata::prefill::Prefill& stage_prefill(size_t k) { return k == 0 ? prompt.sp : st_.stages[k - 1]->sp; }

    LoadState& st_;
    const char* serial_ = nullptr;
    double turn_ms_ = 0;
    int64_t lane_max_ = 0;                             // SAGUARO_FAST_LANE_MAX while the lane is on
    float* ple_scratch_ = nullptr;
    float* ple_emb_ = nullptr;

    // one row's part of a shared read
    struct Shared {
        Model::ReadPart* part = nullptr;
        RowState seat;
        int64_t ahead = 0, pipe_n = 0, fed = 0;
        bool skip = false;                             // ends through the windows
        bool over = false;                             // told by part_over()
        std::atomic<int64_t> done{0};
        std::atomic<int> inflight{0};
        std::atomic<bool> failed{false};
        std::mutex mu;
        std::string err;
        std::vector<RowRun> run;                       // (an open call: its tokens through the windows, once they began)
    };
    std::deque<Shared> shared_;
    // A call others join (begin() beside steps): the read's thread feeds what stands in `parts` until all of it is read.
    // The host's thread sees to each part's last tokens and adds the new ones.
    struct {
        bool on = false;
        std::mutex mu;                                 // parts, their `fed`, closed
        std::list<std::shared_ptr<Shared>> parts;
        bool closed = true;                            // the thread takes no more
        bool more = false;                             // a part's prompt goes on after it
        const std::atomic<bool>* yield = nullptr;
    } open_;
    Status begin_open(std::span<Model::ReadPart> parts);
    void run_open();
    void open_tail(Shared& s, int64_t from);
    bool open_over(Shared& s);
    bool open_landed();
    Status end_open();
    std::shared_ptr<strata::prefill::PromptJob> job_of(std::shared_ptr<Shared> s, int64_t a, int64_t z, bool urgent);
    bool covers(int64_t tokens, int64_t reach, const RowState& seat);
    // ... before it begins: its seat, its room
    struct Prepared {
        Model::ReadPart* part = nullptr;
        RowState seat;
        int64_t ahead = 0, pipe_n = 0;
    };
    void lend_together(std::vector<Prepared>& in, const std::function<void(Model::ReadPart&, const std::string&)>& out);
    std::vector<RowRun> runs_;
    bool tails_ = false;                               // the prompt path is done, runs_ holds what is left
    Status settled_;
    bool lane_ = false;                                // the read under way goes through the windows alone
    Model::ReadPart one_;                              // ... a single one's part
    void run_shared();
    Status end_shared();
    void take_seat(const RowState& seat, bool beside);
    void stand_back(size_t stage, double ms);
    std::atomic<bool> cut_{false};
    // The read ends at its next chunk: a cancel, another request that waits, memory an answer needs.
    bool ends_here(const ReadCtx& c) const {
        return halted() || cut_.load(std::memory_order_acquire) || (c.yield != nullptr && c.yield->load(std::memory_order_acquire));
    }
    bool halted() const { return stop != nullptr && stop->load(std::memory_order_acquire); }

    // the read under way
    bool busy_ = false;
    std::thread thr_;
    std::atomic<bool> done_{false};
    bool ok_ = false;
    std::string thr_err_;
    SeqView row_;
    RowState seat_;
    std::span<const int32_t> chunk_;
    ReadCtx* ctx_ = nullptr;
    int64_t ahead_ = 0;                                // the prompt's tokens after this chunk
    int64_t pipe_n_ = 0;                               // of the chunk's tokens, those the prompt path reads
    int64_t read_n_ = 0;                               // ... and has read
    double share_ = -1.0;
    std::vector<Clock::time_point> chunk_at_;
    // the segment's chunk size, planned once on the whole read (generate.cpp's PromptPlan)
    uint64_t plan_conv_ = 0;
    int64_t plan_end_ = 0, plan_from_ = 0, plan_chunk_ = 0, plan_cap_ = 0;
    int64_t yield_chunk_ = 0;                          // SAGUARO_READ_YIELD_CHUNK, 0: no give-way (SAGUARO_READ_YIELD)
    int64_t loan_chunk_ = 0;                           // SAGUARO_SLOT_ADMIT_CHUNK: the experts' slots a read borrows are for chunks of so many tokens (0: any)
    bool decode_turns_ = true;                         // the reads stand back for the answers' share
    int64_t turn_chunk() const;                        // what a chunk may hold: a waiting request goes in after it

    bool lent_ = false;
    bool lone_ = false, lone_loan_ = false;            // the call is the host's only work; ... and the loan is for the whole chunk
    Clock::time_point loan_at_{};
    double chunk_ms_ = 0.0;
    std::atomic<int64_t> step_ns_{0};                  // when a step last began
};

}  // namespace saguaro::model::qfn
