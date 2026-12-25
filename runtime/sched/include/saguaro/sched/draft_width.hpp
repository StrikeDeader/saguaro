// saguaro/sched/draft_width.hpp - how many drafts a shared decode step verifies.
//
// QFN's cost-aware window (engines/qfn spec/draft_policy: draft_rate, keep_draft, cost_ms) for a step of several
// rows: a draft's chance to hold is the acceptance measured for its probability, the step's width is the one with
// the most expected tokens a millisecond of the measured step time.  One width serves every row (model.hpp's Step).
#pragma once

#include <array>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace saguaro::sched {

/// Acceptance by draft probability (QFN's pa_ok_ / pa_n_), fading, so that it follows the text.
struct DraftRates {
    std::array<double, 8> ok{}, n{};
    int full = 0;        // steps in a row whose drafts all held
    double won = 0;      // ms the recent proposals won against a bare step, on average
    int asked = 0;       // proposals so far
    int skipped = 0;     // steps since the last one
    bool resting = false;   // the last one was only a try
    double longer = 0.5; // the share of the recent proposals that held all a short one brings
    void observe(std::span<const float> p, int accepted, double keep);
};

class DraftWidth {
public:
    DraftWidth(int max_rows, int max_width);

    struct RowDrafts {
        std::span<const float> p;           // the drafts' probabilities, in order
        const DraftRates* rates = nullptr;  // the chat's own
    };
    /// The width (1 + drafts) for `step_rows` rows, at most 1 + the longest proposal; rows without drafts count in the cost.
    int choose(std::span<const RowDrafts> drafts, int step_rows, long long depth) const;

    /// Whether this step drafts, for all its chats or none (one width serves them all, so a chat that drafts alone pays
    /// for every row): while their recent proposals won time together, else now and then.
    bool propose(std::span<DraftRates* const> chats, int step_rows, long long depth) const;

    /// The drafts to ask for, the same for all chats of the step: a short proposal while it brings all that hold.
    int ask(std::span<DraftRates* const> chats) const;

    /// After a step no row was drafted for: its time is what a step costs without the drafter.
    void observe_undrafted(int step_rows, long long depth, double ms);
    /// After a step: its wall time (draft, verify, sampling); draft_ms: the draft pass alone, 0 when steps overlapped.
    void observe_cost(int step_rows, int width, long long depth, double ms, double draft_ms = 0);
    /// A chat's tested drafts: those of its step, or at width 1 its first draft against the token picked.
    void observe_row(DraftRates& own, std::span<const float> p, int accepted);
    /// What a chat's proposal won: `extra` accepted drafts in a step of this shape, `asked` chats sharing the draft pass.
    void observe_proposal(DraftRates& own, int extra, int asked, int step_rows, int width, long long depth) const;

    double rate(const DraftRates& own, double p) const;
    double cost_ms(int step_rows, int width, long long depth) const;
    double bare_ms(int step_rows, long long depth) const;
    /// The measured widths of one row count, for the log: "w4 71.2 (n 55), ..."; empty: none.
    std::string table(int step_rows) const;
    /// The (rows, width) steps to expect with up to `rows` rows and `width` cells a row, one chat's first.
    static std::vector<std::pair<int, int>> shapes(int rows, int width);

private:
    static constexpr int kDepths = 3;
    struct Cost {
        double ms = 0;
        double n = 0;       // 0: never run; the first run of a shape counts, its time does not (graph capture)
        double last = 0;    // the round it was last measured in
    };
    int next_width(int w) const;     // the next wider one a step may take; w: none
    int max_rows_, max_width_;
    double rounds_ = 0;
    double draft_ms_ = 0;            // a draft pass, on average
    DraftRates all_;                 // every chat's: what a new chat starts from
    std::vector<Cost> cost_;         // [depth][rows][width]
    std::vector<Cost> bare_;         // [depth][rows]: width 1 without a draft pass
    void learn_bare(int step_rows, long long depth, double ms);
    static void learn(Cost& c, double ms, double known, double round);
    const Cost& at(int d, int r, int w) const { return cost_[(size_t) ((d * max_rows_ + r - 1) * max_width_ + w - 1)]; }
    Cost& at(int d, int r, int w) { return cost_[(size_t) ((d * max_rows_ + r - 1) * max_width_ + w - 1)]; }
};

}  // namespace saguaro::sched
