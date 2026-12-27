// models/qfn/qfn_read.hpp - a prompt's read on the model host: the host's chunk through QFN's prompt path (qfn_prompt.hpp)
// into the row's bound state (qfn_state.hpp), alone or on a thread of its own beside the decode windows.  Translated from
// generate.cpp's adm_read / adm_run / fl_take; queueing, checkpoints and shared openings are the host loop's.
#pragma once

#include "qfn_prompt.hpp"
#include "qfn_state.hpp"

#include <atomic>
#include <chrono>
#include <functional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace saguaro::model::qfn {

class ReadPath {
public:
    explicit ReadPath(LoadState& st);
    ~ReadPath();
    ReadPath(const ReadPath&) = delete;
    ReadPath& operator=(const ReadPath&) = delete;

    // ---- what the engine gives before init(); the first four are required
    std::function<bool(const SeqView&, int64_t end, int64_t total, RowState&, std::string&)> hold;   // HostEngine::hold
    std::function<void(const RowState&, int64_t pos, std::span<const int32_t> tail)> stand;     // HostEngine::stand
    std::function<void(const RowState&, bool)> busy;                                            // StateBinding::busy
    // Tokens of one conversation through the decode windows (at most `max_window` a call), all kept; the last row's logits
    // to `dst` when set.  Steps under way on other lanes land first (their results stay for finish()).
    std::function<bool(const RowState&, const int32_t* tokens, int n, int64_t pos, float* dst, bool on_device, std::string&)> window;
    int max_window = 4;
    std::function<bool(std::string&)> land_steps;      // every step under way has landed: before experts' slots are lent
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
    bool beside() const { return serial_ == nullptr; } // a read may run beside the decode windows
    Status read(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx);
    Status begin(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx);
    bool landed() const { return !busy_ || done_.load(std::memory_order_acquire); }
    Status finish();
    bool reading() const { return busy_; }
    // The last window's last-layer rows of a seat (StepPipe::residuals), for on_rows after window().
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
    bool lend(std::string& err);
    bool give_back(std::string& err);
    bool run(std::string& err);                        // on the read's thread
    bool sync(std::string& err);
    Status end(bool ok, std::string err);
    Status refuse(std::string err);
    strata::prefill::Prefill& stage_prefill(size_t k) { return k == 0 ? prompt.sp : st_.stages[k - 1]->sp; }

    LoadState& st_;
    const char* serial_ = nullptr;
    float* ple_scratch_ = nullptr;
    float* ple_emb_ = nullptr;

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
    int64_t plan_end_ = 0, plan_from_ = 0, plan_chunk_ = 0;

    bool lent_ = false;
    Clock::time_point loan_at_{};
    double chunk_ms_ = 0.0;
    std::atomic<int64_t> step_ns_{0};                  // when a step last began
};

}  // namespace saguaro::model::qfn
