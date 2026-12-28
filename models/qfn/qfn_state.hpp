// models/qfn/qfn_state.hpp - a host row's state parts (SeqView::kv) as the sessions QFN's kernels work on: one
// SessionState a seat and stage.
//
// The parts belong to the host's conversation store: it allocates, grows, parks, saves and checkpoints them.  A seat is
// the engine's side of one conversation in use - QFN's batch slot without its memory: it owns the small per-session
// arrays (counts, positions) and takes the RoPE table and the scratch from its stage's own session; everything else in
// its SessionStates points into the parts.
//
//   init()   once at bind(): every seat's sessions exist from here on, at addresses that never change, so a Verifier
//            may be set up over session(stage, seat) before any conversation is there.
//   bind()   at the start of every call that touches a row (prefill, decode, draft): finds or takes the conversation's
//            seat and points its sessions at the row's parts.  It costs a few compares when nothing moved.
//   stand()  after the row's state was moved on: where it stands now and the tokens that led there.
//
// On the host's loop thread alone.  Work under way on one conversation (a read beside steps) does not keep another from
// being bound; the conversation itself is not bound again before its work ended, and its seat is not given away.
#pragma once

#include "qfn_spec.hpp"
#include "saguaro/model/model.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace strata::core {
struct ModelGeometry;
struct SessionState;
}  // namespace strata::core

namespace saguaro::model::qfn {

// One stage of the layer split; `own` is its own session (GpuStage::ss; the first stage's: LoadState::ss).
struct StateStage {
    int dev = 0;
    int64_t layer_begin = 0, layer_end = 0;
    const strata::core::SessionState* own = nullptr;
};

// A bound row.  Valid until the next bind() of the same conversation.
struct RowState {
    int seat = -1;                                            // 0 .. seats - 1: the batch windows' slot
    std::span<strata::core::SessionState* const> stages;      // in stage order
    // Moves when any device address in `stages` did: what was built over the older ones (pointer tables in device
    // memory, captured graphs) is built again.  A conversation that takes a seat over the same memory (StatePart::in_place) keeps it.
    uint64_t version = 0;
    bool lost = false;                                        // a refused hold(): its cells may be half moved
};

// `n` prompt tokens of one conversation from `pos` on through the decode windows, all kept; the last one's logits to `dst`.
struct RowRun {
    RowState row;
    uint64_t conv = 0;
    const int32_t* tokens = nullptr;
    int64_t n = 0, pos = 0;
    float* dst = nullptr;
    bool on_device = false;
    std::function<bool(int64_t at, int n, std::string&)> landed;   // cells [at, at + n) stand: before the next window lands
    int64_t fed = 0, done = 0;
    std::string err;
    const std::atomic<bool>* stop = nullptr;   // set: no further window
    int turn = 0, on = 0;   // StepPipe's: the hand-off rows it takes, its windows under way
    std::string held;   // no memory for its next window, nothing of which ran: `done` stands, the rest can be asked for again
};

class StateBinding {
public:
    StateBinding();
    ~StateBinding();
    StateBinding(const StateBinding&) = delete;
    StateBinding& operator=(const StateBinding&) = delete;

    // `seats`: the most conversations with work under way at once (the parallel rows, one more for a read beside them).
    // `parts`: ModelSpec::state as qfn_spec.hpp's state_parts() declared it for the same stages.
    bool init(const strata::core::ModelGeometry& g, std::span<const StateStage> stages, std::span<const StatePart> parts,
              int seats, int64_t max_cells, std::string& err);
    int seats() const;
    strata::core::SessionState& session(size_t stage, int seat) const;
    uint64_t device_bytes(size_t stage) const;                // what init() took on the stage's card

    // The row's state must stand at row.pos (0: it is cleared here).  Another position is an error with words: a
    // position inside the last decode window is the step's to settle before it binds.
    // The card windows of a streamed K/V hold what the call reaches (`end` cells, in steps); false: a card is short, `dev`.
    // `room`: called before a card's windows take that many bytes more.
    bool fit_window(const RowState& row, int64_t end, int& dev, const std::function<void(int dev, uint64_t bytes)>& room = {});
    std::function<void()> grows;                              // before a seat's own arrays take card memory (unset: nothing)
    bool bind(const SeqView& row, RowState& out, std::string& err);

    // The state of the bound row now stands at `pos`; `tail`: the tokens before it (the last two count, fewer only when
    // the conversation is that short).  Kept in the parts, so a parked, saved or restored conversation has them.
    void stand(const RowState& row, int64_t pos, std::span<const int32_t> tail);
    // What stand() would keep in the "seq" part, the state left as it is (a restore point of a read under way).
    SeqState seq_at(const RowState& row, int64_t pos, std::span<const int32_t> tail);
    int64_t standing(const RowState& row) const;

    // The bound state's RoPE level, kept in its parts at once (YaRN: 1).
    void set_level(const RowState& row, int level);
    int level(const RowState& row) const;
    bool any_long() const;                                    // a seat's state is at YaRN
    // A state restored from before its K/V moved to YaRN: its dead key's rotary values times `k`, as the move did.
    bool turn_dead_key(const RowState& row, float k, std::string& err);

    // The conversation's pictures (their cells rotate by 2-D positions): `from`: those at or past this cell are dropped,
    // a read writes them anew.  positions(): (t, h, w) of the cells [0, n) and what a text cell from there on adds to its
    // own index.  pictures_key(): 0 without any, else another number for every other set of them.
    void drop_pictures(const RowState& row, int64_t from);
    bool add_pictures(const RowState& row, std::span<const PictureRows> pictures, std::string& err);
    int pictures(const RowState& row) const;
    int64_t pictures_end(const RowState& row) const;          // the cell after the last one
    uint64_t pictures_key(const RowState& row) const;
    int32_t positions(const RowState& row, int64_t n, std::vector<int32_t>& thw) const;

    // Work on the seat begins and ends: a busy seat is never given to another conversation.
    void busy(const RowState& row, bool on);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace saguaro::model::qfn
