// src/mm3/mm3_park.hpp - where a parked conversation's bytes go, and who moves them.
//
// A conversation set aside (SAGUARO_MM3_SLOT_DIR, mm3_main.cpp's SlotStore) used to be copied and written on the
// serve thread, allocating its buffers as it went, so every other conversation waited for the whole copy.  These
// two types are the other half of that: ParkPool is the staging RAM, sized ONCE out of the engine's RAM budget and
// reused park after park; ParkQueue is the worker that copies the state into a pooled block and writes its file
// after the serve loop has gone on decoding the others.
//
// Host-only on purpose - the copies are handed in as functions - so the pool's rules (reused, capped, and never
// freed while a copy is still pending) are testable without a GPU: tests/mm3_park_test.cpp.
//
// The rule a park must keep (the lesson of the QFN host-K/V fault, P125z2): a host buffer a queued GPU copy may
// still read or write is never freed, unregistered, or handed to the next park until that copy has completed.  In
// the pool that is the pending flag below: release() refuses to give a block back while it is set, and a block that
// was not given back is never leased to anyone.  The park's worker sets it around its copies and clears it only
// once they are waited for (mm3_model.cu's park_capture / park_end).
#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace mm3 {

/// The parked conversations' staging RAM: one arena opened once, first-fit blocks out of it, every block back in the
/// free list when its park ends.  Nothing is allocated for a park: the arena and the block slots are all there from
/// open(), so a park on the hot path only picks a hole and marks it used.
class ParkPool {
public:
    static constexpr size_t kAlign = 64;   // (the copies start on a cache line, and the file's bytes read alike)

    ParkPool() = default;
    ~ParkPool() { close(); }
    ParkPool(const ParkPool&) = delete;
    ParkPool& operator=(const ParkPool&) = delete;

    /// the arena (ONE allocation, never grown) and `blocks` block slots (a park in flight at most).  0 cap, an out
    /// of memory, or a pool already open: false - and with a 0 cap the parks stay inline, as before this existed.
    /// The arena's pages are touched here, once: pages a park would otherwise fault in one by one across the 8 GB+
    /// it stages land inside its COPY phase, and that phase is the one wait a request coming back to the parked
    /// cache still pays on the serve thread (ParkQueue::wait_cache_copy) - faulting the GB here, at open, turns a
    /// park's copy into a memory-bandwidth pass instead (huge pages where the kernel hands them: the arena is
    /// GB-scale and a 4 KiB-page TLB walks it needlessly).  A multi-GB memset costs ~a second of engine start.
    bool open(size_t cap, size_t blocks = 8) {
        std::lock_guard<std::mutex> lk(mu);
        if (cap == 0 || arena != nullptr) return false;
        arena.reset(new (std::nothrow) uint8_t[cap]);   // (not value-initialized: nobody reads it before writing)
        if (arena == nullptr) return false;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        (void) ::madvise(arena.get(), cap, MADV_HUGEPAGE);   // (advisory: refused (small or unaligned run, THP off)
                                                             //  changes nothing but the page size a fault brings in)
#endif
        std::memset(arena.get(), 0, cap);   // (touch: every page backed before any park can lease it)
        cap_ = cap;
        holes.assign(1, {0, cap});
        used.assign(blocks, Block{});
        return true;
    }
    /// the arena back.  False, and nothing given up, while a block is leased or a copy is pending on one.
    bool close() {
        std::lock_guard<std::mutex> lk(mu);
        for (const Block& b : used)
            if (b.used) return false;
        arena.reset();
        cap_ = 0;
        holes.clear();
        used.clear();
        return true;
    }

    uint8_t* base() const { return arena.get(); }
    size_t cap() const {
        std::lock_guard<std::mutex> lk(mu);
        return cap_;
    }
    size_t held() const {   // bytes inside a block (a pending copy's included)
        std::lock_guard<std::mutex> lk(mu);
        size_t h = 0;
        for (const Block& b : used)
            if (b.used) h += b.len;
        return h;
    }
    size_t room() const {   // the bytes a park may still be given
        std::lock_guard<std::mutex> lk(mu);
        size_t r = 0;
        for (const auto& h : holes) r += h.second;
        return r;
    }
    bool empty() const {
        std::lock_guard<std::mutex> lk(mu);
        for (const Block& b : used)
            if (b.used) return false;
        return true;
    }

    /// a block of `bytes`, kAlign-aligned: the first hole that holds it, cut out of it.  -1 when none does (the pool
    /// never grows: a park too big for it is the caller's to write inline, or to wait a finished park for).
    long lease(size_t bytes) {
        std::lock_guard<std::mutex> lk(mu);
        if (arena == nullptr || bytes == 0) return -1;
        for (size_t h = 0; h < holes.size(); ++h) {
            const size_t hs = holes[h].first, he = holes[h].first + holes[h].second;
            const size_t off = (hs + kAlign - 1) / kAlign * kAlign;
            if (he - off < bytes) continue;
            size_t slot = used.size();
            for (size_t i = 0; i < used.size(); ++i)
                if (!used[i].used) { slot = i; break; }
            if (slot == used.size()) return -1;   // (every block slot is a park in flight already)
            used[slot] = Block{off, bytes, true, false};
            holes.erase(holes.begin() + (long) h);
            if (off > hs) insert_hole(hs, off - hs);   // (the alignment's slack, and the run past the block)
            if (he > off + bytes) insert_hole(off + bytes, he - off - bytes);
            return (long) slot;
        }
        return -1;
    }
    uint8_t* at(long id) const {
        std::lock_guard<std::mutex> lk(mu);
        return valid(id) ? arena.get() + used[(size_t) id].off : nullptr;
    }
    size_t bytes(long id) const {
        std::lock_guard<std::mutex> lk(mu);
        return valid(id) ? used[(size_t) id].len : 0;
    }
    bool leased(long id) const {
        std::lock_guard<std::mutex> lk(mu);
        return valid(id) && used[(size_t) id].used;
    }

    // A copy a GPU may still write this block: pending from the moment it is queued until it has completed.  While
    // it is set the block stays held - release() says no, and its bytes are never leased to the next park.
    void copy_pending(long id) {
        std::lock_guard<std::mutex> lk(mu);
        if (valid(id) && used[(size_t) id].used) used[(size_t) id].pend = true;
    }
    void copy_done(long id) {
        std::lock_guard<std::mutex> lk(mu);
        if (valid(id)) used[(size_t) id].pend = false;
    }
    bool pending(long id) const {
        std::lock_guard<std::mutex> lk(mu);
        return valid(id) && used[(size_t) id].pend;
    }
    /// the block back in the free list.  False, and nothing given back, while a copy is pending on it.
    bool release(long id) {
        std::lock_guard<std::mutex> lk(mu);
        if (!valid(id) || !used[(size_t) id].used || used[(size_t) id].pend) return false;
        const size_t off = used[(size_t) id].off, len = used[(size_t) id].len;
        used[(size_t) id] = Block{};
        insert_hole(off, len);
        return true;
    }

private:
    struct Block {
        size_t off = 0, len = 0;
        bool used = false, pend = false;
    };
    bool valid(long id) const { return arena != nullptr && id >= 0 && (size_t) id < used.size(); }
    /// holes stay ascending and never touching: an inserted run merges with its neighbours, so a park that follows
    /// the one before it gets the whole run back rather than a hole too small for it.
    void insert_hole(size_t off, size_t len) {
        if (len == 0) return;
        size_t i = 0;
        while (i < holes.size() && holes[i].first < off) ++i;
        holes.insert(holes.begin() + (long) i, {off, len});
        if (i + 1 < holes.size() && holes[i].first + holes[i].second == holes[i + 1].first) {
            holes[i].second += holes[i + 1].second;
            holes.erase(holes.begin() + (long) (i + 1));
        }
        if (i > 0 && holes[i - 1].first + holes[i - 1].second == holes[i].first) {
            holes[i - 1].second += holes[i].second;
            holes.erase(holes.begin() + (long) i);
        }
    }

    mutable std::mutex mu;
    std::unique_ptr<uint8_t[]> arena;
    size_t cap_ = 0;
    std::vector<Block> used;
    std::vector<std::pair<size_t, size_t>> holes;   // (the free runs: begin, length, ascending)
};

/// The park worker, in two stages of their own: a job's COPY lands its bytes in its pooled block (a pass over the
/// state: the fast part, and the only one a conversation that comes straight back has to wait for), and only then
/// is its file WRITTEN (the SSD's seconds, with the serve loop decoding beside it).  Two threads so a slow write
/// never holds up the next park's copy - and every job names both its own id and the cache it was copied from, so a
/// wait can ask for one park ("that copy only") or for everything of one cache, and never for another conversation.
///
/// The write-behind delay (delay_s, SAGUARO_TURN_SAVE_DELAY_S - the engine sets it before the first post): a job's
/// WRITE waits out the delay from its post (its COPY lands first, always - the delay is the file write's, not the
/// staging's), so a cache set aside and taken back inside the delay has its write urged (wait) instead of waiting
/// the delay out.  0: written as soon as stage 2 gets to it.  The exit never waits a delay out: flush() and stop()
/// write every queued park now.
class ParkQueue {
public:
    struct Job {
        long long key = -1;     // (this park's own id)
        long long cache = -1;   // (the conversation / cache it was copied from: parks of one cache share it)
        long lease = -1;        // (its pool block: the caller frees it when the job shows up in reap())
        std::function<bool(std::string&)> copy;   // (stage 1: the bytes land in the block)
        std::function<bool(std::string&)> write;  // (stage 2: the files, after THIS job's own copy)
    };
    struct Done {
        long long key = -1;
        long long cache = -1;
        long lease = -1;
        bool ok = false;
        std::string err;
    };

    ParkQueue() = default;
    ~ParkQueue() { stop(); }
    ParkQueue(const ParkQueue&) = delete;
    ParkQueue& operator=(const ParkQueue&) = delete;

    // the write-behind delay in seconds (SAGUARO_TURN_SAVE_DELAY_S, maya::program::turn_save_delay_s() - the
    // engine sets it before the first post; 0: stage 2 writes as soon as it gets to the job)
    double delay_s = 0.0;

    void post(Job j) {
        std::lock_guard<std::mutex> lk(mu);
        const auto e = std::make_shared<Entry>();
        e->job = std::move(j);
        e->due = std::chrono::steady_clock::now() +
                 std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                     std::chrono::duration<double>(delay_s));
        live.push_back(e);
        q1.push_back(e);
        if (!t1.joinable()) t1 = std::thread([this] { run1(); });
        if (!t2.joinable()) t2 = std::thread([this] { run2(); });
        cv.notify_all();
    }
    bool busy(long long key) {
        std::lock_guard<std::mutex> lk(mu);
        return any(key, false, false);
    }
    bool pending_copy(long long key) {
        std::lock_guard<std::mutex> lk(mu);
        return any(key, false, true);
    }
    bool cache_busy(long long cache) {
        std::lock_guard<std::mutex> lk(mu);
        return any(cache, true, false);
    }
    bool cache_pending_copy(long long cache) {
        std::lock_guard<std::mutex> lk(mu);
        return any(cache, true, true);
    }
    /// until that park's copy landed: from here the rows it read may be written over, and its block is whole
    void wait_copy(long long key) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return !any(key, false, true); });
    }
    /// ... of every park taken from one cache (the serve loop is about to write over that cache again)
    void wait_cache_copy(long long cache) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return !any(cache, true, true); });
    }
    /// ... and until that park is wholly finished: its file is in place, and reap() has its outcome
    void wait(long long key) {
        std::unique_lock<std::mutex> lk(mu);
        for (const auto& e : live)
            if (e->job.key == key) e->due = std::chrono::steady_clock::now();   // (the read of a returning
        cv.notify_all();                                                        //  conversation wants the file
        cv.wait(lk, [&] { return !any(key, false, false); });                   //  now: the delay does not hold it)
    }
    /// until nothing is queued or running (the engine's end: every park of this run reached its file)
    void flush() {
        std::unique_lock<std::mutex> lk(mu);
        flushing = true;   // (the exit writes every queued park now - the delay does not hold it)
        cv.notify_all();
        cv.wait(lk, [&] { return q1.empty() && q2.empty() && live.empty(); });
        flushing = stopped;
    }
    /// the finished jobs, out of the queue: the caller frees their pool blocks and applies their outcomes
    std::vector<Done> reap() {
        std::lock_guard<std::mutex> lk(mu);
        std::vector<Done> out;
        for (const auto& e : fin) {
            Done d;
            d.key = e->job.key;
            d.cache = e->job.cache;
            d.lease = e->job.lease;
            d.ok = e->ok;
            d.err = e->err;
            out.push_back(std::move(d));
        }
        fin.clear();
        return out;
    }
    size_t queued() const {
        std::lock_guard<std::mutex> lk(mu);
        return q1.size() + q2.size();
    }
    /// the threads join - their queues drain first, so a park asked for is a park that lands
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stopped = true;
            cv.notify_all();
        }
        if (t1.joinable()) t1.join();
        if (t2.joinable()) t2.join();
    }

private:
    struct Entry {
        Job job;
        int phase = 0;   // 0 queued, 1 copying, 2 copied, 3 writing, 4 finished
        bool ok = true;
        std::string err;
        std::chrono::steady_clock::time_point due{};   // (the write-behind delay: when stage 2 may write it -
                                                       //  post sets it from delay_s, wait() urges it to now)
    };
    // (mu held) a park still in flight: by its own id, or every park of one cache; `copies_only` asks only for the
    // ones whose copy has not landed yet
    bool any(long long id, bool by_cache, bool copies_only) const {
        for (const auto& e : live) {
            if (id != (by_cache ? e->job.cache : e->job.key)) continue;
            if (!copies_only || e->phase < 2) return true;
        }
        return false;
    }
    void run1() {   // the copies
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&] { return (stopped && q1.empty()) || !q1.empty(); });
            if (q1.empty()) return;
            const auto e = q1.front();
            q1.pop_front();
            e->phase = 1;
            lk.unlock();
            const bool ok = e->job.copy ? e->job.copy(e->err) : true;
            lk.lock();
            if (ok) {
                e->phase = 2;
                q2.push_back(e);
            } else {
                e->ok = false;
                e->phase = 4;
                live.erase(std::find(live.begin(), live.end(), e));
                fin.push_back(e);
            }
            cv.notify_all();
        }
    }
    void run2() {   // the writes, each after its own job's copy
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&] { return (stopped && q2.empty()) || !q2.empty(); });
            if (q2.empty()) return;
            const auto e = q2.front();
            // the write-behind delay: the job waits out its due before its write - a wait()'s urge, a flush or
            // the stop wakes it (a job posted at delay_s 0 is due at once)
            if (!stopped && !flushing && e->due > std::chrono::steady_clock::now()) {
                cv.wait_until(lk, e->due);
                continue;
            }
            q2.pop_front();
            e->phase = 3;
            lk.unlock();
            const bool ok = e->job.write ? e->job.write(e->err) : true;
            lk.lock();
            e->ok = e->ok && ok;
            e->phase = 4;
            live.erase(std::find(live.begin(), live.end(), e));
            fin.push_back(e);
            cv.notify_all();
        }
    }

    mutable std::mutex mu;
    std::condition_variable cv;
    std::deque<std::shared_ptr<Entry>> q1, q2, fin;
    std::vector<std::shared_ptr<Entry>> live;
    std::thread t1, t2;
    bool stopped = false;
    bool flushing = false;   // (flush(): every queued park is written now, the delay does not hold it)
};

}  // namespace mm3
