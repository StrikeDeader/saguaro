// models/qfn/qfn_lookup.hpp - drafts copied from the conversation's own text (--suffix-draft), as saguaro-qfn's batch loop
// has them (generate.cpp plan_slot / plan_round / learn_round, window_plan.hpp): for a chat that decodes alone, where the
// draft policy expects more of them than of the MTP's.
#pragma once

#include "saguaro_qfn/program/window_plan.hpp"
#include "saguaro_qfn/spec/draft_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace saguaro::model::qfn {

class TextDrafts {
public:
    // `widest`: the tokens a window may hold.
    TextDrafts(int seats, int min_match, int widest)
        : policy_(widest), copy_(widest - 1), text_((size_t) seats, strata::program::window_plan::SlotText(min_match)) {}

    int most() const { return copy_; }

    // The window's drafts: `n` MTP ones of which `sure` are to be verified, or a copy written over them.  How many there are.
    int pick(int seat, std::span<const int32_t> text, int32_t next, uint64_t request, int room, int32_t* drafts, float* prob, int n, int sure) {
        now_ = {};
        now_.request = request;
        int w = std::min(sure, room);
        if (n > 0) {
            strata::program::window_plan::SlotText& t = text_[(size_t) seat];
            t.follow(text, next, (int64_t) request);
            int32_t copied[strata::kernels::kVerifyMaxT] = {};
            const int k = t.drafter().propose(copy_, copied);
            now_.match = t.drafter().last_match();
            if (k > 0 && copied[0] == drafts[0])   // the MTP's own first guess has to agree
                if (const auto p = policy_.choose(1 + w, k, now_.match); p.lookup) {
                    now_.copy = true;
                    w = std::min(p.t - 1, room);
                    std::copy(copied, copied + w, drafts);
                    if (prob != nullptr) std::fill(prob, prob + w, (float) policy_.lookup_rate(now_.match));
                }
        }
        now_.rows = 1 + w;
        return w;
    }

    // The window of the last pick() kept `kept` of its rows and took `ms` with the drafts after it.  `request`: whose turn
    // it is now.  Another request's: `ms` also holds the wait between the two and the prompt's read, no window's time.
    void learn(uint64_t request, int kept, double ms) {
        if (request != now_.request) return forget();
        if (now_.rows > 0) policy_.observe(now_.copy, now_.rows, kept - 1, now_.match, ms);
        if (now_.copy) ++windows_, taken_ += kept - 1, offered_ += now_.rows - 1;
        now_ = {};
    }
    void forget() { now_ = {}; }   // (beside a read or another chat, or it captured a graph: nothing to learn from)

    int64_t windows() const { return windows_; }
    int64_t taken() const { return taken_; }
    int64_t offered() const { return offered_; }

private:
    struct Round { uint64_t request = 0; int rows = 0, match = 0; bool copy = false; } now_;
    strata::spec::DraftPolicy policy_;
    int copy_;
    std::vector<strata::program::window_plan::SlotText> text_;
    int64_t windows_ = 0, taken_ = 0, offered_ = 0;
};

}  // namespace saguaro::model::qfn
