#pragma once
// include/saguaro/program/bg_writer.hpp - one shared background save writer for the src/ engines (DS4, IK2, Hy4,
// Ling; MM3/GLM later): a saved conversation goes to disk on a writer thread's queue, never on the serve thread.
//
// Today every engine but QFN writes a saved conversation to disk ON THE SERVE THREAD: every request waits for a
// multi-GB write (DS4 slot_write_file <- slot_put, IK2 conv_write <- trim_parked, Hy4 SlotStore::save, Ling
// push_snap -> save_restore_disk).  QFN is the reference: its writer is engines/qfn/include/saguaro_qfn/core/
// session_dir.hpp (class SessionDir) + engines/qfn/src/core/session_dir.cpp - "the conversations the engine
// parks are written to it behind the engine's back (a writer thread, after a short delay so a conversation
// taken back at once is never written)" (session_dir.hpp:2-3).  This is a small engine-neutral copy of those
// rules for the src/ engines (namespace maya::program, no QFN headers - different tree); the engines adopt it
// in bl11-bl14.  Pure host code: no CUDA, no engine headers.
//
// The rules ported from SessionDir, quoted where they come from:
//   * the delay: a job is written `delay_s` after it was submitted, so a conversation taken back at once is
//     never written (session_dir.hpp:2-3; write_delay, session_dir.hpp:135).
//   * claim: "a queued write of it is dropped; a running one is cancelled - it stops at its next block ... -
//     and waited for until it has stopped" (session_dir.hpp:173-177).  The write fn polls the cancel flag it
//     is given and returns false when it sees it.
//   * the states: "enum class Saved { no, queued, writing, yes }" (session_dir.hpp:183) - here State.
//   * urge: "RAM is wanted: `image`'s queued write starts now instead of after write_delay" (session_dir.hpp:
//     185-187) - expedite there.
//   * the held bytes: "The RAM of images only the writer still holds (queued or being written): it comes back
//     as their writes end" (session_dir.hpp:189-190) - orphan_bytes there; here held_bytes(), and the cap on
//     it: a submit that would pass max_held_bytes is refused and the caller writes synchronously, as today
//     (no RAM blow-up).
//   * a resubmit of a key with a job still queued replaces it: "a queued image of the same conversation,
//     older: this one replaces it (never written twice)" (session_dir.cpp:230).
//   * flush_until: "Write every queued image now and wait until they are on disk ... false: writes were still
//     queued or running when the deadline passed - drop_queued() gives up on them so the exit is never blocked
//     by them" (session_dir.hpp:226-231).
//   * drop_queued: "The save ran out of time: forget the queued writes and cancel the running one (it stops at
//     its next block).  What is on disk stays what the last turn left" (session_dir.hpp:232-234).
//   * the destructor: "writes every queued image, then stops" (session_dir.hpp:154) - here flush + join.
//
// Threading, read this before adopting it:
//   * ONE writer thread, started by the constructor.  `write` runs on it, never on the caller's.
//   * `done` runs on the WRITER thread: an engine that sets it must only touch its own bookkeeping there,
//     under its own mutex (the writer holds this one while it calls, so `done` must not call back into the
//     BgWriter - dead lock).  An engine whose slot tables are serve-thread-only (DS4, IK2, Hy4 are) leaves
//     `done` empty and polls `drain_done` from its serve thread instead.
//   * `say` may fire on the writer thread or a caller's thread, with the writer's lock held, like QFN's log
//     (session_dir.hpp:149 "Called with the folder's lock held"): it must be thread-safe and must not call
//     back into the BgWriter - dead lock.
//   * A cancelled write (claim or drop_queued asked for it and the write fn saw the flag) reports NOTHING:
//     no `done`, no drained Result - the caller of claim() already knows from its return, and a late report
//     for a key the engine has moved on would corrupt its tables.  A write that finished on its own - ok or
//     failed - always reports.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace maya::program {

/// SAGUARO_TURN_SAVE_DELAY_S (QFN's switch, engines/qfn/src/core/session_dir.cpp:145-156): how long a
/// conversation's save waits before it is written - the write-behind delay.  Unset: 120 s (QFN's default since
/// the commit d2cb779c4a: a week of mangonel's real logs replayed, ~19% of the writes of saving every turn;
/// card A/B on 4x T4, returning turns' first token 1.23 s median vs 1.48 s).  Set to 0 (or a negative or garbage
/// value): due at once - every save written as soon as the writer gets to it.  (Not exactly Hy4's pre-switch
/// behaviour: Hy4's rc5 BgWriter ran the Options default delay_s 2.0, never set, so there =0 writes at once
/// where rc5 batched inside a 2 s window - more writes, never fewer.)  The parse is QFN's - atoll, <= 0 or
/// garbage = 0 - plus a week's cap: the writers cast the delay to steady-clock nanoseconds, which overflows past
/// ~292 years and lands the due in the past (a write at once, the opposite of a huge delay's intent); a week is
/// far past any real delay.  An engine wires it into its writer's delay (BgWriter::Options::delay_s
/// here; SlotWriterQ::delay_s for GLM, ParkQueue for MM3) and keeps its own drop-on-go-on: where the engine can
/// serve a returning conversation from RAM it claims the queued write (claim here, cancel for GLM), where the
/// file is the only copy it urges it (wait here, wait for GLM and ParkQueue).
inline double turn_save_delay_s() {
    const char* v = std::getenv("SAGUARO_TURN_SAVE_DELAY_S");
    if (v == nullptr) return 120.0;
    const long long s = std::atoll(v);
    if (s <= 0) return 0.0;
    constexpr long long kMaxDelayS = 7 * 24 * 3600;   // (a week: past it the due's nanosecond cast overflows)
    return s > kMaxDelayS ? (double) kMaxDelayS : (double) s;
}

/// One background save: the writer calls `write` on its own thread after `delay_s` (or at a flush/urge) and
/// reports the outcome.  `key` names the thing being saved (the engine's own id for it: a slot's conversation,
/// a parked image); `bytes` is the RAM the writer holds for it until the write ends, counted against
/// Options::max_held_bytes.  `write` returns true when the file is complete, false when it failed - or when
/// `cancel` was set and it stopped at its next block (a cancelled write returns false).  `done`, when set, is
/// called on the WRITER thread with (ok, seconds) - see the header's threading note; empty, the Result is
/// queued for drain_done instead.
struct BgWriterJob {
    uint64_t key = 0;
    uint64_t bytes = 0;
    std::function<bool(const std::atomic<bool>& cancel)> write;
    std::function<void(bool ok, double s)> done;
};

/// One finished write's outcome, for drain_done: the key, whether the file is complete, and the seconds the
/// write took.  A write cancelled by claim()/drop_queued() is not queued here (the caller knows).
struct BgWriterResult {
    uint64_t key = 0;
    bool ok = false;
    double s = 0.0;
};

/// The shared background save writer.  Header-only, like include/saguaro/program/conv_cache.hpp and
/// include/saguaro/program/vram_live.hpp; the state machine is QFN's SessionDir writer's, engine-neutral.
class BgWriter {
public:
    /// Where a key stands (QFN's SessionDir::Saved, session_dir.hpp:183): `no` - never submitted, or its write
    /// failed or was dropped, so no complete file is known; `queued` - waiting out the delay; `writing` - the
    /// writer is in its write fn now; `yes` - the last write of this key finished ok, its file is complete.
    enum class State { no, queued, writing, yes };
    using Job = BgWriterJob;
    using Result = BgWriterResult;

    struct Options {
        /// How long a submitted job waits before it is written (seconds): a conversation taken back inside the
        /// delay is never written (claim drops it).  0: written as soon as the writer gets to it.
        double delay_s = 2.0;
        /// The RAM cap: a submit whose bytes would take held_bytes() past this is refused (submit returns
        /// false) and the caller writes synchronously, as today - no RAM blow-up.  0: no cap (the engines'
        /// own budgets decide, as QFN's max_bytes 0 leaves it to the disk, session_dir.hpp:125).
        uint64_t max_held_bytes = 0;
        /// One log line per event (a refusal, a flush, a drop, a cancelled write), as QFN's log.  May fire on
        /// the writer thread or a caller's thread, with the writer's lock held: it must be thread-safe and
        /// must not call back into the BgWriter.
        std::function<void(const std::string&)> say;
    };

    explicit BgWriter(Options o) : o_(std::move(o)) {
        th_ = std::thread([this] { writer_loop(); });
    }
    // Writes every queued job and waits for it, then stops the thread (QFN's destructor, session_dir.hpp:154:
    // "writes every queued image, then stops").  An engine with an exit budget calls flush_until() +
    // drop_queued() first so the exit is never blocked by a slow write; after the destructor starts, no other
    // method may be called.
    ~BgWriter() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            flushing_ = true;   // the delay does not hold the exit: every queued job is written
            cv_.notify_all();
        }
        th_.join();
    }
    BgWriter(const BgWriter&) = delete;
    BgWriter& operator=(const BgWriter&) = delete;

    /// Queue `job` to be written after Options::delay_s.  A queued job of the same key is replaced by this
    /// one ("never written twice", session_dir.cpp:230).  False when the write fn is empty, the writer is
    /// being destroyed, or the job's bytes would pass max_held_bytes - in the last case the caller writes
    /// synchronously, as today (no RAM blow-up).
    bool submit(Job job) {
        if (!job.write) return false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) return false;
            if (o_.max_held_bytes != 0 && held_ + job.bytes > o_.max_held_bytes) {
                say_locked("bg write refused: " + std::to_string(job.bytes) + " bytes would pass the held cap " +
                           std::to_string(o_.max_held_bytes) + " (key " + std::to_string(job.key) + ")");
                return false;
            }
            auto it = jobs_.begin();
            while (it != jobs_.end()) {   // this key's queued job, older: replaced (never written twice)
                if (it->job.key == job.key) {
                    held_ -= it->job.bytes;
                    it = jobs_.erase(it);
                } else {
                    ++it;
                }
            }
            done_.erase(job.key);   // the key's older file state is superseded by the save now in flight
            Pending p;
            p.job = std::move(job);
            p.due = std::chrono::steady_clock::now() +
                    std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                        std::chrono::duration<double>(o_.delay_s));
            held_ += p.job.bytes;
            jobs_.push_back(std::move(p));
        }
        cv_.notify_all();
        return true;
    }

    /// The caller takes the thing behind `key` back (its RAM is wanted again, or it is being re-saved):
    /// "a queued write of it is dropped; a running one is cancelled - it stops at its next block ... - and
    /// waited for until it has stopped" (session_dir.hpp:173-177).  Returns whether the file is complete:
    /// true when the write had finished ok (a cancel that arrives after the finish still leaves the file -
    /// QFN indexes it the same way, session_dir.cpp:457-460), false when it was dropped, cancelled or never
    /// ran.  The key is forgotten either way (its queued Result dropped): from here the caller owns the
    /// file's fate.
    bool claim(uint64_t key) {
        std::unique_lock<std::mutex> lk(mu_);
        auto it = jobs_.begin();
        while (it != jobs_.end()) {   // dropped before it ever ran: no write, no report
            if (it->job.key == key) {
                held_ -= it->job.bytes;
                it = jobs_.erase(it);
            } else {
                ++it;
            }
        }
        if (writing_ && writing_key_ == key) {
            cancel_tok_->store(true, std::memory_order_relaxed);   // stops at its next block
            cv_.wait(lk, [&] { return !writing_ || writing_key_ != key; });
        }
        auto ri = done_ready_.begin();
        while (ri != done_ready_.end()) {   // a Result queued for a key just taken back is the caller's now
            if (ri->key == key) ri = done_ready_.erase(ri);
            else ++ri;
        }
        const bool complete = done_.erase(key) != 0;
        cv_.notify_all();
        return complete;
    }

    /// Where `key` stands: State::no / queued / writing / yes (see State).
    State state(uint64_t key) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (writing_ && writing_key_ == key) return State::writing;
        for (const Pending& p : jobs_)
            if (p.job.key == key) return State::queued;
        return done_.count(key) != 0 ? State::yes : State::no;
    }

    /// RAM is wanted: `key`'s queued write starts now instead of after the delay (QFN's expedite,
    /// session_dir.hpp:185-188).  Returns how many jobs were moved up.
    size_t urge(uint64_t key) {
        std::unique_lock<std::mutex> lk(mu_);
        const size_t n = urge_locked([&](const Pending& p) { return p.job.key == key; });
        lk.unlock();
        cv_.notify_all();
        return n;
    }
    /// The same for every queued job (QFN's expedite(nullptr)).
    size_t urge() {
        std::unique_lock<std::mutex> lk(mu_);
        const size_t n = urge_locked([](const Pending&) { return true; });
        lk.unlock();
        cv_.notify_all();
        return n;
    }

    /// Urge `key`'s write and block until its file is complete or failed - for engines whose read-back takes
    /// a FILE* and must not race the writer (Hy4's state_load).  When it returns the key is neither queued
    /// nor writing: state(key) says which way it went (yes: the file is complete; no: it failed, or the key
    /// was never submitted).  A key that was never submitted returns at once.
    void wait(uint64_t key) {
        std::unique_lock<std::mutex> lk(mu_);
        urge_locked([&](const Pending& p) { return p.job.key == key; });
        // the writer may be parked in cv_.wait_until with the ORIGINAL due captured - rewriting p.due does
        // not wake it, so the urge is lost and the write still waits out the delay (the common path: an idle
        // writer).  Notify it now, like every other mutator does (QFN's expedite ends with notify_all,
        // session_dir.cpp:302); notifying under the lock is fine - cv_.wait below releases it.
        cv_.notify_all();
        cv_.wait(lk, [&] {
            if (writing_ && writing_key_ == key) return false;
            for (const Pending& p : jobs_)
                if (p.job.key == key) return false;
            return true;
        });
    }

    /// The bytes the writer still holds: the queued jobs' and the running write's (QFN's orphan_bytes,
    /// session_dir.hpp:189-190 - "it comes back as their writes end").  What the cap in submit counts.
    uint64_t held_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return held_;
    }

    /// Write every queued job now (the delay is bypassed, as flushing_ does in QFN's writer_loop,
    /// session_dir.cpp:400) and wait until they are on disk, but only until `deadline`.  `what` names the
    /// phase in the log lines ("exit").  False when writes were still queued or running when the deadline
    /// passed: drop_queued() then gives up on them so the exit is never blocked by them
    /// (session_dir.hpp:226-234).
    bool flush_until(std::chrono::steady_clock::time_point deadline, const char* what) {
        std::unique_lock<std::mutex> lk(mu_);
        const auto queued = [&] { return jobs_.size() + (writing_ ? 1u : 0u); };
        if (what != nullptr)
            say_locked(std::string("flushing ") + std::to_string(queued()) + " write(s) at " + what);
        const auto t0 = std::chrono::steady_clock::now();
        flushing_ = true;
        cv_.notify_all();
        const auto done = [&] { return jobs_.empty() && !writing_; };
        bool ok = done();
        if (!ok) {
            const auto left = deadline - std::chrono::steady_clock::now();
            if (left > std::chrono::steady_clock::duration::zero()) ok = cv_.wait_for(lk, left, done);
        }
        flushing_ = stop_;
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (what != nullptr)
            say_locked(ok ? "flush done after " + std::to_string((long long) (s * 1000.0)) + " ms"
                          : "flush TIMED OUT after " + std::to_string((long long) s) + " s: " +
                                std::to_string(queued()) + " write(s) still queued");
        return ok;
    }

    /// The exit save ran out of time: "forget the queued writes and cancel the running one (it stops at its
    /// next block).  What is on disk stays what the last turn left" (session_dir.hpp:232-234).  Does not
    /// wait: the cancelled write ends at its next block, and the destructor still joins it.
    void drop_queued() {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t n = jobs_.size();
        for (const Pending& p : jobs_) held_ -= p.job.bytes;
        jobs_.clear();
        if (writing_) cancel_tok_->store(true, std::memory_order_relaxed);   // stops at its next block
        cv_.notify_all();
        say_locked("dropped " + std::to_string(n) + " queued write(s) at exit: what is on disk is what the "
                                                     "last write left");
    }

    /// The finished writes' outcomes, in the order they ended, for the engines whose slot tables are
    /// serve-thread-only (DS4, IK2, Hy4 are): their jobs carry no `done`, and the serve thread polls this
    /// instead of letting the writer touch its tables.  Appends to `out` and empties the queue.
    void drain_done(std::vector<Result>& out) {
        std::lock_guard<std::mutex> lk(mu_);
        out.insert(out.end(), done_ready_.begin(), done_ready_.end());
        done_ready_.clear();
    }

    /// The caller is done with `key` (its drained Result committed or dropped, and the key is never reused):
    /// its "finished ok" mark goes, so done_ does not keep one entry per write for the engine's life.
    void forget(uint64_t key) {
        std::lock_guard<std::mutex> lk(mu_);
        done_.erase(key);
    }

private:
    struct Pending {
        Job job;
        std::chrono::steady_clock::time_point due;
    };

    // QFN's expedite body (session_dir.cpp:289-304): the moved-up jobs' due is now, oldest due first.
    template <class Pred>
    size_t urge_locked(Pred pick) {
        size_t n = 0;
        const auto now = std::chrono::steady_clock::now();
        for (Pending& p : jobs_)
            if (pick(p) && p.due > now) {
                p.due = now;
                ++n;
            }
        // the writer takes the front job when it is due: the ones moved up go first, in their order
        std::stable_sort(jobs_.begin(), jobs_.end(),
                         [](const Pending& a, const Pending& b) { return a.due < b.due; });
        return n;
    }

    void say_locked(const std::string& m) const {
        if (o_.say) o_.say(m);
    }

    void writer_loop() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            if (jobs_.empty()) {
                if (stop_) return;
                cv_.wait(lk);
                continue;
            }
            const auto now = std::chrono::steady_clock::now();
            if (!flushing_ && jobs_.front().due > now) {
                cv_.wait_until(lk, jobs_.front().due);   // (a claim, an urge or a flush wakes it too)
                continue;
            }
            Pending p = std::move(jobs_.front());
            jobs_.pop_front();
            writing_ = true;
            writing_key_ = p.job.key;
            cancel_tok_ = std::make_shared<std::atomic<bool>>(false);
            const std::shared_ptr<std::atomic<bool>> tok = cancel_tok_;
            lk.unlock();

            bool ok = false;
            const auto t0 = std::chrono::steady_clock::now();
            try {
                ok = p.job.write(*tok);
            } catch (...) {
                ok = false;   // a throwing write fn is a failed write, never a dead writer
            }
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const bool cancelled = tok->load(std::memory_order_relaxed);

            lk.lock();
            writing_ = false;
            writing_key_ = 0;
            cancel_tok_.reset();
            held_ -= p.job.bytes;   // the writer's hold on it ends with the write (session_dir.hpp:189-190)
            if (ok) {
                // (a cancel that arrived after the write finished still leaves the file: QFN indexes it the
                // same way, session_dir.cpp:457-460 - the ok branch first)
                done_[p.job.key] = State::yes;
                if (p.job.done)
                    p.job.done(true, s);   // the WRITER thread: the engine's own mutex, and no call back here
                else
                    done_ready_.push_back({p.job.key, true, s});
            } else if (cancelled) {
                // claim() or drop_queued() asked for it and the write fn saw it: the caller knows from
                // claim()'s return - no done, no Result (a late report would corrupt tables it moved on from)
                say_locked("write of key " + std::to_string(p.job.key) + " stopped after " +
                           std::to_string((long long) (s * 1000.0)) + " ms: the conversation was taken back");
            } else {
                say_locked("write of key " + std::to_string(p.job.key) + " failed after " +
                           std::to_string((long long) (s * 1000.0)) + " ms");
                if (p.job.done)
                    p.job.done(false, s);
                else
                    done_ready_.push_back({p.job.key, false, s});
            }
            cv_.notify_all();
        }
    }

    Options o_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Pending> jobs_;                 // submitted, not yet written, in due order
    std::unordered_map<uint64_t, State> done_;   // the keys whose last write finished ok (State::yes)
    std::vector<Result> done_ready_;           // finished writes' outcomes waiting for drain_done
    bool writing_ = false;
    uint64_t writing_key_ = 0;
    std::shared_ptr<std::atomic<bool>> cancel_tok_;   // the running write's cancel flag (claim / drop_queued)
    uint64_t held_ = 0;                        // the bytes queued + running jobs hold (held_bytes)
    bool stop_ = false, flushing_ = false;
    std::thread th_;
};

}  // namespace maya::program