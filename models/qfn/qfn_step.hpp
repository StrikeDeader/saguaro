// models/qfn/qfn_step.hpp - the host's decode step on QFN's batch windows: 1 to 16 chats over one stage or several.
//
// A step's rows are packed into windows of at most kVerifyMaxT cells, a row's cells together.  A stage runs one window
// at a time; a window goes from stage to stage while the next one follows it (generate.cpp's pump, with the host's lanes
// for its slot groups).  A lone chat takes the same path.  Drafted steps commit the kept prefix alone, at keep().
//
// The window ahead (settings.spec_pipe, two stages, a chat that decodes alone): while the chat's window runs on the last
// stage, the first one runs the next, made of guesses that suppose every token of it kept.  keep() and begin() decide: the
// step the host asks for is that window - it goes on to the last stage - or the first stage takes its state back.
//
// On the host's loop thread, but for the doorbells: the stages' threads (StageServing) or, beside a read, one of ours.
#pragma once

#include "qfn_split.hpp"
#include "qfn_state.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace saguaro::model::qfn {

// SAGUARO_QFN_STEP_TRACE=<file>: what the host's thread did when, a line an event, written at the end (nothing without it).
void step_mark(const char* what, int lane);

class StepPipe {
public:
    struct Setup {
        std::vector<strata::core::Verifier*> stages;   // initialized with kVerifyMaxT rows and `handoff_rows`
        StateBinding* state = nullptr;                 // its seats: init_slots() is done here
        // the engine's hold() and stand(): a row bound with its RoPE level settled for `total` cells; moved on
        std::function<bool(const SeqView&, int64_t total, RowState&, std::string&)> hold;
        std::function<void(const RowState&, int64_t pos, std::span<const int32_t> tail)> stand;
        std::function<void(const SeqView&, RowState&)> turbo;   // the row's Turbo onto its sessions (null: every step is exact)
        Drive* drive = nullptr;
        SplitDrive* split = nullptr;                   // null: one stage
        StageServing* serving = nullptr;               // its threads serve the windows' doorbells (null, empty: this one)
        int64_t vocab = 0, residual = 0;               // floats a row: the logits; the last layer's output (hc x n_embd)
        int handoff_rows = 0;
        int chats = 1;                                 // the most conversations decoding at once
    };
    StepPipe() = default;
    ~StepPipe();
    StepPipe(const StepPipe&) = delete;
    StepPipe& operator=(const StepPipe&) = delete;

    bool init(const Setup& s, std::string& err);
    int lanes() const { return (int) s_.stages.size(); }
    bool reserve(const StepShape& largest, std::string& err);

    // Model::begin / landed / finish / keep / settle (model.hpp).
    bool begin(int lane, const Step& step, StepOut& out, std::string& err);
    bool landed(int lane);
    bool finish(int lane, std::string& err);
    bool keep(int lane, std::span<const int> cells, std::string& err);
    bool settle(uint64_t conv, std::string& err);

    // Serves what runs and starts what can start; anything that keeps the loop's thread for long calls it now and then.
    bool turn() { verdict_ = -1; return pump(false); }
    /// The window ahead of the chat, when it begins with `anchor` at `pos`: its other tokens, at most `room` (0: none).
    int ahead_drafts(uint64_t conv, int64_t pos, int32_t anchor, int room, int32_t* out) const;
    bool drain();                                      // until no window runs, the lanes keep their results; false: one failed
    // Prompts' tokens through the windows, all kept (RowRun), beside the lanes' steps: a window a stage under way at most.
    // The caller holds the rows and `runs` until rows_landed().
    bool rows_begin(std::span<RowRun> runs, const std::atomic<bool>* stop, std::string& err);
    bool rows_landed();                                // false: still at work; else each run says how far it came
    bool idle() const { return windows_.empty() && !ahead_.w && !dead_; }
    bool pumping() const { return pumping_; }          // the caller is inside a launch or a landing (no drain there)
    bool none_runs() const {                           // no stage has a window on its card
        for (const Window* w : on_)
            if (w != nullptr) return false;
        return true;
    }
    // A read on another thread: the doorbells get a thread of their own meanwhile (nothing with StageServing).
    void read_beside(bool on);
    /// Before every read: threads that inherited the host thread's core (the prompt path's copy threads; some start only
    /// with a later read) leave it.
    void clear_host_core();

    // The last layer's output of the row's cells in its last step, [cell][residual floats] on the last stage's card: what
    // the MTP drafter reads.  Complete once the step landed, valid until the seat's next one lands.
    const float* residuals(int seat) const { return res_ + (size_t) seat * strata::kernels::kVerifyMaxT * (size_t) s_.residual; }

    // Around the windows (the adaptive expert tier): `quiet_launch` before a window that starts with none under way,
    // `ran` after each, `quiet` when the last one has ended.  `step_begins`: at the start of every step (a read's loan).
    std::function<bool(std::string&)> quiet_launch, step_begins;
    std::function<std::string()> told_more;   // the timing line's end
    std::function<void()> ran, quiet;
    // A step's row keeps `tokens`, from cell row.pos on; its residuals() stand (the drafter's catch-up).
    std::function<void(const SeqView& row, int seat, std::span<const int32_t> tokens)> kept;
    // The window ahead (unset: never).  `ahead`: the tokens guessed to follow the window `tok` (S of them from `pos` on) of
    // the seat; how many, -1: ask again.  `ahead_fits`: the row's memory holds `n` tokens from `pos` on as it stands.
    std::function<int(int seat, const int32_t* tok, int S, int64_t pos, int32_t* out)> ahead;
    std::function<bool(const RowState& row, int64_t pos, int n)> ahead_fits;
    std::function<int64_t()> ahead_copied;             // for the timing line: how many were copied text
    static constexpr uint64_t kCardRoom = 128ull << 20;   // free on a card before a read or a new graph
    cudaStream_t copies() const { return copy_; }      // what residuals() are written on

private:
    static constexpr int kRows = strata::kernels::kVerifyMaxT;
    struct Window {
        int lane = 0, hbase = 0, S = 0;
        int rows[kRows] = {};                          // the seat of each cell
        int32_t tok[kRows] = {};
        int64_t pos[kRows] = {};
        size_t cell[kRows] = {};                       // its place in the step's logits
        int stage = 0;                                 // the stage it runs on or waits for
        bool on = false, drafts = false;
        bool asked = false;                            // no window ahead of it
        int run[kRows] = {};                           // lane -1: the RowRun of each cell
        std::chrono::steady_clock::time_point t0{};
    };
    struct LaneRow {
        RowState state;
        SeqView view;
        int64_t pos = 0;
        int hbase = 0;
        const int32_t* tok = nullptr;
    };
    struct Lane {
        std::vector<LaneRow> rows;                     // the step's order
        std::vector<int> hbases;
        int width = 1, left = 0;                       // left: windows still under way
        StepOut* out = nullptr;
        std::string err;
        bool open = false;                             // begun, not kept yet
    };
    struct Seat {
        uint64_t version = 0, conv = 0;
        int hbase = -1;                                // of its last commit, while that may still run (-1: none)
    };
    // The window ahead: over the window at `hbase`, `S` tokens of the lane's only row.  `kept`: all of them were.
    struct Ahead {
        std::unique_ptr<Window> w;
        int lane = -1, seat = -1, hbase = 0, S = 0;
        uint64_t conv = 0;
        bool kept = false;
    };
    bool run_ahead();
    bool drop_ahead(std::string& err);
    void started(Window& w);
    void rest();                                       // `quiet`, once nothing is under way
    int hbase_of(int lane, int window) const { return (base_[(size_t) lane] * lane_windows_ + window) * kRows; }
    int per_window(int width) const { return std::max(1, kRows / std::max(1, width)); }
    strata::core::Verifier& stage(int k) { return *s_.stages[(size_t) k]; }
    bool pump(bool wait);
    bool launch(Window& w);
    bool land(Window& w, std::string& err);
    bool land_runs(Window& w, std::string& err);
    bool logits_down(int t, float* host);                    // on copy_: there when it was waited for
    void feed_runs();
    bool commit_ran(int hbase);
    void graphs_of(const RowState& row, uint64_t conv);
    void wreck(const std::string& why);
    void refuse(Window& w, const std::string& why);
    void timing_line();                                // saguaro-qfn's: a window's time, where its experts were

    Setup s_;
    strata::core::PoolMultiFn pool_ = nullptr;
    void* pool_user_ = nullptr;
    struct Told {
        int64_t windows = 0, rows = 0, vram = 0, pcie = 0, cpu = 0;
        double ms = 0;
        std::chrono::steady_clock::time_point last{};
    } told_;                                           // since the last timing_line()
    std::deque<std::unique_ptr<Window>> windows_;      // in the order they began
    std::vector<Window*> on_;                          // a stage's window
    bool pumping_ = false;
    std::vector<Lane> lanes_;
    std::vector<int> base_;                            // a lane's hand-off rows (the window ahead takes the other lane's)
    Ahead ahead_;
    std::unique_ptr<Window> dead_;                     // a wrong guess: it ends with its stage
    uint64_t dead_conv_ = 0;
    int64_t aheads_ = 0, aheads_kept_ = 0;
    std::chrono::steady_clock::time_point ahead_from_{};   // not before (the card refused one)
    // The lane whose step just landed: its commits and drafts go to the last card before the next window there
    // (generate.cpp's order; behind it they waited that whole window).  Until begin()/turn(), or 3 ms.
    int verdict_ = -1;
    std::chrono::steady_clock::time_point verdict_at_{};
    std::vector<Seat> seats_;
    int lane_windows_ = 1;
    float* res_ = nullptr;
    cudaStream_t copy_ = nullptr;
    bool copy_mine_ = true;
    bool told_quiet_ = true;
    std::span<RowRun> runs_;
    const std::atomic<bool>* runs_stop_ = nullptr;
    int runs_on_ = 0, runs_seq_ = 0;                    // their windows under way; all so far

    std::thread bell_;
    std::atomic<bool> bell_on_{false}, bell_waiting_{false};
    std::mutex bell_mu_;
    std::condition_variable bell_cv_;
};

}  // namespace saguaro::model::qfn
