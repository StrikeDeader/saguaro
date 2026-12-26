// runtime/experts/include/saguaro/experts/upload_ring.hpp - the bookkeeping of experts on their way to a card; the
// copies themselves are the backend's, which this knows only by a token it hands back.
//
//   UploadRing: a few spare slots a card keeps for experts copied ahead of use while decoding.
//     From QFN's ForesightSwap (engines/qfn/src/core/expert_source.cpp request_locked, take, hold) and its slot rule
//     (include/saguaro_qfn/core/qfn_prefetch.hpp ring_pick_slot).  QFN keeps slots for each layer, here a card's
//     slots serve all its layers.
//   StreamRing: the host buffers a prompt read streams a whole layer's experts through.
//     From QFN's Stager (engines/qfn/src/prefill/prefill.cpp).
#pragma once

#include "saguaro/experts/source.hpp"
#include "saguaro/experts/work_queue.hpp"

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <vector>

namespace saguaro::experts {

/// What the backend knows a queued copy by (an event); 0: no copy.
using CopyToken = uint64_t;
using CopyDone = std::function<bool(CopyToken)>;   ///< has it landed?  Must not wait.

struct UploadOptions {
    int slots = 0;
    uint64_t slot_bytes = 0;   ///< the card's memory a slot takes: the largest expert of its layers
    int depth = 2;             ///< steps that may still read a slot after the one that last named it was planned
    int budget = 8;            ///< copies started a step at most
    int admit = 1;             ///< a miss is copied when it was missed this often within 4 steps (guesses at once)
};

struct UploadStats {
    uint64_t copies = 0, guesses = 0, hits = 0, guess_hits = 0;
    uint64_t late = 0;          // asked for while still on its way
    uint64_t wasted = 0;        // copied and replaced before it was used
    uint64_t over_budget = 0, full = 0, failed = 0;
};

class UploadRing {
public:
    UploadRing(const Geometry& geo, const UploadOptions& o);

    /// Books a slot for the expert.  -1: nothing to do - it is there or on its way, held, not missed often enough, over
    /// the step's budget, or every slot can still be read.  Otherwise the caller queues the copy into the slot and
    /// calls issued(), or failed() when it cannot.
    int request(int64_t layer, int64_t expert, bool guess, const CopyDone& done);
    /// The copy into `slot` is queued; `src` is kept until it has landed, so a give-way waits for it.
    void issued(int slot, Batch&& src, CopyToken token);
    /// No copy is under way (one that was begun has been waited for): the slot is free again.
    void failed(int slot);

    /// The slot that holds the expert for the step being planned, or -1: compute it another way.
    int take(int64_t layer, int64_t expert, const CopyDone& done);
    /// A planned step has finished on the card.
    void step_done();
    /// Lets go of the sources of copies that have landed.
    void settle(const CopyDone& done);

    /// The residency is moving this expert into the card's cache: the ring neither serves nor copies it until unhold().
    void hold(int64_t layer, int64_t expert);
    void unhold(int64_t layer, int64_t expert);

    /// The card's memory the plan books.
    uint64_t bytes() const { return (uint64_t) slot_.size() * o_.slot_bytes; }
    UploadStats stats() const;

private:
    static constexpr int32_t kNone = -1, kHeld = -2;
    struct Slot {
        int64_t key = -1;           // -1: free, or its expert was taken out by hold()
        enum State : uint8_t { idle, booked, flying, ready } state = idle;
        bool guess = false, used = false;
        uint64_t last = 0;          // the step count when a plan last named it
        CopyToken token = 0;
        Batch src;
    };
    bool in_range(int64_t l, int64_t e) const { return l >= 0 && l < geo_.n_layers && e >= 0 && e < geo_.n_expert; }
    bool landed(Slot& s, const CopyDone& done);   // mu_ held

    Geometry geo_;
    UploadOptions o_;
    mutable std::mutex mu_;
    std::vector<Slot> slot_;
    std::vector<int32_t> where_;            // expert -> slot, kNone, kHeld
    std::vector<uint8_t> misses_;
    std::vector<uint64_t> missed_at_;
    uint64_t steps_ = 0;
    int started_ = 0;                       // copies this step
    UploadStats st_;
};

/// A layer's experts streamed in order through `buffers` host buffers: job j goes through buffer j % buffers.  Reader
/// threads fill ahead of the thread that queues the copies.
class StreamRing {
public:
    explicit StreamRing(int buffers) : token_((size_t) std::max(buffers, 1), 0) {}

    int buffers() const { return (int) token_.size(); }
    int buffer(int job) const { return job % buffers(); }

    /// Opens a layer of `jobs`; the last one's jobs must all be issued.  Returns its number for claim(), 0 when stopped
    /// or out of range.
    uint32_t start(int jobs);
    /// A reader's next jobs, at most `want` in a row and never more than there are buffers.  -1: none left.
    int claim(uint32_t layer, int want, int& got) { return queue_.claim(layer, std::min(want, buffers()), got); }
    /// Waits until the copy that last used the job's buffer is queued.  Then `before` must have landed before the buffer
    /// is written (0: nothing to wait for).  False: stopped.
    bool wait_buffer(int job, CopyToken& before);
    void filled(int job);
    /// The copying thread: waits until the job's bytes are in its buffer.  False: stopped (a read failed).
    bool wait_filled(int job);
    /// Its copy is queued.  Jobs are issued in order; a job nobody needs is issued with token 0.
    void issued(int job, CopyToken token);
    void stop();

private:
    WorkQueue queue_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<CopyToken> token_;   // the last copy out of each buffer, across layers
    std::vector<char> full_;
    int issued_ = 0;
    bool stop_ = false;
};

}  // namespace saguaro::experts
