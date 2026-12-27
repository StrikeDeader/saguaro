// runtime/experts/include/saguaro/experts/reader_fence.hpp - the fence a RAM give-way waits on before it discards
// (PLAN-relief-reader-fence-142; ref/SECOND-LOOKS-142B.md section 1 fault 1).  The expert RAM tier's relief
// (FileExpertSource::relieve_ram_floor) flips its offsets (phase 1) and then hands the trimmed pages back
// (phase 2).  A CPU-lane reader that latched a blob pointer before the flip may still be reading those bytes:
// past the old 250 ms grace sleep it read zero pages (silent wrong weights) or, with the range locked on AMD,
// ended the process.  The sleep was a guess at "no reader is that slow"; this fence makes it a fact: a reader
// marks its start and end, and the relief waits until every reader that started before the flip is done.
//
// The reader's side costs next to nothing (PLAN-relief-reader-fence-142 step 2): one per-thread slot - a
// thread's own cache line, assigned once - an epoch load, and two stores to that slot.  No shared lock, no
// atomic read-modify-write on the hot path; the relief's side (open_epoch / wait_quiet) runs off the serve
// path and leaves the pages to the next relief when a reader takes too long.
//
// The protocol, and why the two fences below are seq_cst (the classic store-buffer race):
//   reader:  e = epoch_.load(acquire); slot.epoch = e; slot.depth = 1;
//            atomic_thread_fence(seq_cst);            <- (1) publish before the caller's next load
//            ... the caller reads the offset (blob()) and latches the pointer if it is live ...
//            slot.depth = 0;
//   relief:  phase 1 flips the offsets; epoch = open_epoch() (a seq_cst RMW, after the flips);
//            atomic_thread_fence(seq_cst);            <- (2) scan after the bump
//            scan: any slot with depth != 0 and epoch < `epoch` is a pre-flip reader - wait for it.
// If the relief's scan misses the reader's publish, the reader's post-fence offset load must see the flip
// (the reader routed to the files); if the reader's offset load saw a live offset, the scan saw the publish
// and the relief waited.  Without the two seq_cst fences an x86 store buffer could do both at once - the
// reader latches a live pointer the relief never waited for.
//
// Nesting: a thread inside a mark that enters again gets an empty (no-op) mark - the outer mark's window
// covers the nested one (same thread, so the outer's exit is after the nested read).  Nesting is read off
// the slot's depth (overflow: the issuing thread's overflow count, reached through the Mark), so a Mark
// moved across threads still clears the issuing thread's state on release.
//
// Two kinds of instance.  reader_fence::global() is the engine's: the relief of any FileExpertSource waits on it, and a
// reader of one source is waited on by another's relief - conservative, and the engine runs one source per part with its
// own relief anyway.  Its slots are per thread and recycled by the thread_local's destructor.  Every other instance
// belongs to one store (RamStore): its Marks each take a slot of its own table and return it on release, so nothing of it
// is kept with the thread (it may go before the thread does) and a nested mark is simply a second one.  Either way more
// concurrent readers than kSlots fall back to one overflow counter the relief waits on whole.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace saguaro::experts::reader_fence {

class ReaderFence;
// The process-wide fence every FileExpertSource's relief and every reader mark ride (defined below).
ReaderFence& global();

class ReaderFence {
public:
    // More concurrent marked readers than this fall back to the overflow counter (a mark is still taken, the
    // relief waits for the counter to drain).  The engine's threads (serve, pool, stager, prefill, pump,
    // take-back) are far below it; the bound exists so the slot table never wraps onto a live slot.
    static constexpr int kSlots = 256;

private:
    struct ThreadState;   // defined below; a Mark holds a pointer to its issuing thread's state
public:

    // The reader's RAII mark: held from the latch (or the window's start) to the last touch of the bytes.
    // Slot Marks are thread-independent (release touches only the fence's slot table).  An OVERFLOW
    // Mark is not: its release decrements the issuing thread's ThreadState::overflow_depth, so an
    // overflow Mark MUST be released before its issuing thread exits - moving one across threads is
    // fine, letting it outlive its thread is not (the ThreadState is thread_local storage).
    class Mark {
    public:
        Mark() = default;
        ~Mark() { release(); }
        Mark(const Mark&) = delete;
        Mark& operator=(const Mark&) = delete;
        Mark(Mark&& o) noexcept
            : f_(o.f_), slot_(o.slot_), held_(o.held_), ts_(o.ts_), overflow_(o.overflow_) {
            o.f_ = nullptr;
            o.slot_ = -1;
            o.held_ = false;
            o.ts_ = nullptr;
            o.overflow_ = false;
        }
        Mark& operator=(Mark&& o) noexcept {
            if (this != &o) {
                release();
                f_ = o.f_;
                slot_ = o.slot_;
                held_ = o.held_;
                ts_ = o.ts_;
                overflow_ = o.overflow_;
                o.f_ = nullptr;
                o.slot_ = -1;
                o.held_ = false;
                o.ts_ = nullptr;
                o.overflow_ = false;
            }
            return *this;
        }
        bool held() const { return held_; }

    private:
        friend class ReaderFence;
        Mark(ReaderFence* f, int slot, bool held, ThreadState* ts, bool overflow)
            : f_(f), slot_(slot), held_(held), ts_(ts), overflow_(overflow) {}
        void release() {
            if (!held_) return;
            held_ = false;
            if (f_ == nullptr) return;
            if (slot_ >= 0) {
                f_->slots_[(size_t) slot_].depth.store(0, std::memory_order_release);
                if (ts_ == nullptr) f_->retire_slot(slot_);   // (a store's fence: the slot was this mark's alone)
            }
            else f_->overflow_.fetch_sub(1, std::memory_order_release);
            // Nesting state lives with the thread's slot depth / overflow count, reached through ts_ - never
            // through the destroying thread's thread_local, so a Mark moved across threads clears the
            // issuing thread's state, not the destroyer's (the old clear_nesting() bug).  ts_ is the
            // issuing thread's thread_local: an overflow Mark must be released before that thread
            // exits (see Mark's comment); a slot Mark never dereferences it.
            if (overflow_ && ts_ != nullptr && ts_->overflow_depth > 0) --(ts_->overflow_depth);
            ts_ = nullptr;
        }
        ReaderFence* f_ = nullptr;
        int slot_ = -1;   // -1: the overflow counter
        bool held_ = false;
        ThreadState* ts_ = nullptr;
        bool overflow_ = false;
    };

    // A stored-pointer / async-copy hold: unlike a Mark, it survives the acquiring thread and may be
    // released by another thread once the device copy it guards has landed (the foresight filler, the
    // adaptive tier's job thread).  Epoch-tagged like a Mark - acquired BEFORE the latch, released after
    // the last touch - so wait_quiet holds the discard for holds that started before the flip.  Relief-only
    // call sites, so the per-epoch count under a mutex costs nothing on the hot path.
    class AsyncHold {
    public:
        AsyncHold() = default;
        ~AsyncHold() { release(); }
        AsyncHold(const AsyncHold&) = delete;
        AsyncHold& operator=(const AsyncHold&) = delete;
        AsyncHold(AsyncHold&& o) noexcept : f_(o.f_), epoch_(o.epoch_), held_(o.held_) {
            o.f_ = nullptr; o.held_ = false;
        }
        AsyncHold& operator=(AsyncHold&& o) noexcept {
            if (this != &o) {
                release();
                f_ = o.f_; epoch_ = o.epoch_; held_ = o.held_;
                o.f_ = nullptr; o.held_ = false;
            }
            return *this;
        }
        bool held() const { return held_; }
        uint64_t epoch() const { return epoch_; }
        void detach() { held_ = false; }   // the holder takes over the epoch (a Slot / pending entry)

    private:
        friend class ReaderFence;
        AsyncHold(ReaderFence* f, uint64_t epoch) : f_(f), epoch_(epoch), held_(true) {}
        void release() {
            if (!held_ || f_ == nullptr) return;
            held_ = false;
            f_->release_async(epoch_);
        }
        ReaderFence* f_ = nullptr;
        uint64_t epoch_ = 0;
        bool held_ = false;
    };

    // Drop a hold taken over by a detach()ed AsyncHold, once its device copy has landed.
    void release_async_hold(uint64_t epoch) { release_async(epoch); }

    AsyncHold hold_async() {
        const uint64_t e = epoch_.load(std::memory_order_acquire);
        {
            std::lock_guard<std::mutex> lk(async_mu_);
            ++async_by_epoch_[e];
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);   // publish before the caller's next load
        return AsyncHold(this, e);
    }

    // The reader's side: mark the start of a window that ends when the returned Mark dies.  Cheap by design
    // (see the protocol above): a thread_local slot, one epoch load, two stores to the thread's own line.
    Mark enter() {
        if (!thread_slots_) return enter_own();
        ThreadState& ts = tls();
        if (ts.slot < 0) ts.slot = acquire_slot();
        // Nested: the slot's depth (or the thread's overflow count) is still up - the outer mark's window
        // covers this one, on whatever thread the outer Mark was issued from
        if (ts.slot >= 0 && ts.slot < kSlots) {
            if (slots_[(size_t) ts.slot].depth.load(std::memory_order_acquire) != 0) return Mark();
            const uint64_t e = epoch_.load(std::memory_order_acquire);
            Slot& s = slots_[(size_t) ts.slot];
            s.epoch.store(e, std::memory_order_relaxed);
            s.depth.store(1, std::memory_order_release);
            std::atomic_thread_fence(std::memory_order_seq_cst);   // (1)
            return Mark(this, ts.slot, true, &ts, false);
        }
        if (ts.overflow_depth > 0) return Mark();
        overflow_.fetch_add(1, std::memory_order_release);
        std::atomic_thread_fence(std::memory_order_seq_cst);   // (1)
        ++ts.overflow_depth;
        return Mark(this, -1, true, &ts, true);
    }

    // The give-way's side, after phase 1's offset flips: open a new epoch and answer it.  Readers that enter
    // from here see an epoch >= the answer and read the trimmed slots from the files; readers that entered
    // before are the ones wait_quiet holds the discard for.
    uint64_t open_epoch() { return epoch_.fetch_add(1, std::memory_order_seq_cst) + 1; }

    // Wait until every reader that entered before `epoch` is done: no marked slot below the epoch, and the
    // overflow counter drained.  True when quiet; false when the timeout ran out first - the caller
    // keeps the pages and tries later.  Once true for an epoch, true for good: no reader enters below it.
    bool wait_quiet(uint64_t epoch, long timeout_ms) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto limit = std::chrono::milliseconds(timeout_ms);
        for (;;) {
            std::atomic_thread_fence(std::memory_order_seq_cst);   // (2)
            // Any non-zero overflow counter counts as busy regardless of epoch: post-flip overflow
            // readers needlessly stall the wait (conservative, correct - the counter carries no epoch)
            bool busy = overflow_.load(std::memory_order_acquire) != 0;
            {   // async holds started before `epoch` (stored pointers, async H2D): the discard waits for
                // their device copies to land, not just for the issuing call to return
                std::lock_guard<std::mutex> lk(async_mu_);
                for (const auto& kv : async_by_epoch_)
                    if (kv.first < epoch && kv.second > 0) { busy = true; break; }
            }
            for (int i = 0; !busy && i < kSlots; ++i) {
                const Slot& s = slots_[(size_t) i];
                // depth first (acquire), then the epoch the publisher stored before it: a marked slot below
                // the epoch is a reader that entered before the flip
                if (s.depth.load(std::memory_order_acquire) != 0 &&
                    s.epoch.load(std::memory_order_relaxed) < epoch)
                    busy = true;
            }
            if (!busy) return true;
            if (std::chrono::steady_clock::now() - t0 >= limit) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

private:
    struct alignas(64) Slot {
        std::atomic<uint64_t> epoch{0};
        std::atomic<uint32_t> depth{0};
    };

    // enter() on a store's own fence: the thread_local below is the global fence's, so the slot goes with the Mark.
    Mark enter_own() {
        const int i = acquire_slot();
        if (i < kSlots) {
            Slot& s = slots_[(size_t) i];
            s.epoch.store(epoch_.load(std::memory_order_acquire), std::memory_order_relaxed);
            s.depth.store(1, std::memory_order_release);
        } else {
            overflow_.fetch_add(1, std::memory_order_release);
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);   // (1)
        return i < kSlots ? Mark(this, i, true, nullptr, false) : Mark(this, -1, true, nullptr, true);
    }

    struct ThreadState {
        ReaderFence* fence = nullptr;
        int slot = -1;
        int overflow_depth = 0;   // overflow marks currently held by this thread (slot marks nest on depth)
        ~ThreadState() {
            if (fence != nullptr && slot >= 0 && slot < kSlots) fence->retire_slot(slot);
        }
    };

    // One thread_local per program, the global fence's alone (enter() asks for it on no other instance).
    static ThreadState& tls() {
        static thread_local ThreadState ts;
        if (ts.fence == nullptr) ts.fence = &global();
        return ts;
    }

    int acquire_slot() {
        std::lock_guard<std::mutex> lk(slot_mu_);
        if (free_slots_.empty()) return kSlots;   // (overflow)
        const int i = free_slots_.back();
        free_slots_.pop_back();
        return i;
    }

    void retire_slot(int i) {
        std::lock_guard<std::mutex> lk(slot_mu_);
        free_slots_.push_back(i);
    }

    void release_async(uint64_t epoch) {
        std::lock_guard<std::mutex> lk(async_mu_);
        auto it = async_by_epoch_.find(epoch);
        if (it != async_by_epoch_.end() && --(it->second) == 0) async_by_epoch_.erase(it);
    }

    std::mutex async_mu_;
    std::unordered_map<uint64_t, uint32_t> async_by_epoch_;
    Slot slots_[kSlots];
    std::atomic<uint32_t> overflow_{0};
    std::atomic<uint64_t> epoch_{0};
    std::mutex slot_mu_;
    std::vector<int> free_slots_;
    const bool thread_slots_;   // the global fence: one slot a thread, kept until the thread ends

    friend ReaderFence& global();
    explicit ReaderFence(bool thread_slots) : thread_slots_(thread_slots) {
        free_slots_.reserve(kSlots);
        for (int i = 0; i < kSlots; ++i) free_slots_.push_back(i);
    }

public:
    ReaderFence() : ReaderFence(false) {}
};

// reader_fence::Mark - the name the call sites use (the mark is ReaderFence's nested class: it touches the
// slot table's depth and the nesting state, and only a mark may).
using Mark = ReaderFence::Mark;
// reader_fence::AsyncHold - the stored-pointer / async-copy counterpart (thread-independent release).
using AsyncHold = ReaderFence::AsyncHold;

// The process-wide fence every FileExpertSource's relief and every reader mark ride.
inline ReaderFence& global() {
    static ReaderFence f(true);
    return f;
}

}  // namespace saguaro::experts::reader_fence