// models/qfn/qfn_draft.hpp - QFN's MTP drafts behind the host's drafter interface: --batch-mtp's slot drafters
// (generate.cpp), one a seat of the state binding, over the conversation's own drafter parts (the last two of
// ModelSpec::state).  The solo drafter of the load holds the weights alone.
//
//   init()         once, after the state binding and the verify windows exist.
//   prompt_rows()  after a chunk of a read (ReadPath::on_rows).
//   window_ran()   after a decode window, once a drafting row: keeps the window's last-layer rows for the next proposal.
//   propose()      the host's; `hold` binds the row's state first (HostEngine::hold), `stand` is not needed: a proposal
//                  moves nothing the conversation stands on.
// On the host's loop thread, but prompt_rows().
#pragma once

#include "saguaro/model/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>

namespace strata::prefill { class Prefill; }
namespace strata::core { struct QsaState; }

namespace saguaro::model::qfn {

struct LoadState;
class StateBinding;

class SeatDrafts final : public spec::ModelDrafter {
public:
    SeatDrafts();
    ~SeatDrafts() override;

    // `rows`: Verifier::final_R_all() of the windows' last stage (the solo drafter binds there).
    // `hold`: the row's state bound; its seat, or -1 with err.
    bool init(LoadState& st, StateBinding& state, const float* rows, std::function<int(const SeqView&, std::string&)> hold,
              std::string& err);

    // The cells from `pos` on, `tokens` of them, with their last-layer rows; `next`: the token after them, -1 when not
    // known yet.  `total`: the prompt's length (the cells the draft layer's window will never see are skipped).  `sp`: the
    // last stage's Prefill, for the batched pass (null: the drafter's own).  On the read's own thread, if it has one: the
    // seat is then the read's alone.  A drafter that fails here or in window_ran() is off for its chat until the next
    // prompt; the chat and the others go on.
    void prompt_rows(int seat, const SeqView& row, const float* rows, std::span<const int32_t> tokens, int64_t pos, int32_t next,
                     int64_t total, strata::prefill::Prefill* sp);

    // A window of `n` tokens from cell row.pos; `rows`: its first row; `after`: the stream they were written on (it
    // waits for the copy before it writes them again).
    void window_ran(int seat, const SeqView& row, const float* rows, std::span<const int32_t> tokens, cudaStream_t after);

    // The store is about to move, park or save the conversation's parts: nothing of its drafter writes them any more.
    bool idle(uint64_t conv, std::string& err);

    std::function<uint64_t()> captures;   // window graphs captured so far
    std::function<bool()> reading;        // a prompt is being read
    // settings.spec_pipe: the window ahead of a chat that decodes alone.  `guessed` (StepPipe::ahead_drafts): the drafts of
    // the one that runs already, when this proposal is for it.  ahead(): StepPipe::ahead, the tokens for the next.
    void set_ahead(std::function<int(uint64_t conv, int64_t pos, int32_t anchor, int room, int32_t* out)> guessed);
    int ahead(int seat, const int32_t* tok, int S, int64_t pos, int32_t* out);
    int64_t ahead_copied() const;   // how many of those were copied text

    std::function<void()> meanwhile;   // while a proposal waits for the card: the other steps' windows go on

    // The row's drafter K/V for a move of its cells (YaRN); null: its drafter failed.
    const strata::core::QsaState* kv(int seat, const SeqView& row);

    uint64_t bytes() const;   // what init() took on the card

    DraftKind kind() const override { return DraftKind::mtp; }
    int max_drafts() const override;
    int max_drafts_beside() const override;
    bool sizes_alone() const override;
    Status propose(std::span<const spec::DraftReq> reqs, spec::DraftOut& out) override;

private:
    struct Impl;
    bool take_prompt(int seat, const SeqView& row, const float* rows, std::span<const int32_t> tokens, int64_t pos, int32_t next,
                     int64_t total, strata::prefill::Prefill* sp, std::string& err);
    std::unique_ptr<Impl> p_;
};

}  // namespace saguaro::model::qfn
