#pragma once

// Host RAM the engine holds only to save work later: the turn captures kept for the next park, the session files
// read ahead of a request, the park pool's idle blocks and the heap's freed pages.  All of it goes back before any expert, K/V or conversation gives way.

#include "saguaro_qfn/core/conversation_buffer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <thread>
#if defined(__GLIBC__)
#include <malloc.h>
#if __GLIBC_PREREQ(2, 33)   // (nested: other C libraries cannot parse the macro's call)
#define SAGUARO_HEAP_STATS 1
#endif
#elif defined(__APPLE__)
#include <malloc/malloc.h>
#endif

namespace strata::core {

/// The whole turn captures a park may still adopt (TurnHold): the newest `max_count`, at most `max_bytes` in all.
/// Any thread may call it: a K/V growth on a read's thread gives them back.
class TurnCaptures {
public:
    static constexpr size_t kMaxCount = 2;
    static size_t default_max_bytes() { return host_ram_share((size_t) 4 << 30); }
    explicit TurnCaptures(size_t max_bytes = default_max_bytes(), size_t max_count = kMaxCount)
        : max_bytes_(max_bytes), max_count_(max_count) {}

    /// Holds `c`; 0 when it alone is over the cap.  The oldest leave for it.
    uint64_t put(std::shared_ptr<const void> c, size_t bytes) {
        if (!c || bytes > max_bytes_ || max_count_ == 0) return 0;
        std::list<Held> out;   // freed after the lock
        std::lock_guard<std::mutex> lk(mu_);
        while (!held_.empty() && (held_.size() >= max_count_ || bytes_ + bytes > max_bytes_)) move_out(held_.begin(), out);
        held_.push_back({++next_, std::move(c), bytes});
        bytes_ += bytes;
        return next_;
    }
    /// The capture, no longer held here; null when it was given back meanwhile.
    std::shared_ptr<const void> take(uint64_t id) {
        std::list<Held> out;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto it = held_.begin(); it != held_.end(); ++it)
                if (it->id == id) { move_out(it, out); break; }
        }
        return out.empty() ? nullptr : std::move(out.front().c);
    }
    void drop(uint64_t id) { if (id != 0) (void) take(id); }
    /// Lets go of captures whose save has landed (the file holds them), the oldest first, until `want` bytes are
    /// freed; one its writer still holds stays.  Returns the bytes freed.
    size_t drop_landed(size_t want = SIZE_MAX) {
        std::list<Held> out;
        {
            std::lock_guard<std::mutex> lk(mu_);
            size_t got = 0;
            for (auto it = held_.begin(); it != held_.end() && got < want;) {
                const auto at = it++;
                if (at->c.use_count() != 1) continue;
                got += at->bytes;
                move_out(at, out);
            }
        }
        return only_here(out);
    }
    /// The bytes held here alone (a capture its writer still holds is one of the turn saves).
    size_t bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return only_here(held_);
    }
    size_t count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return held_.size();
    }

private:
    struct Held { uint64_t id; std::shared_ptr<const void> c; size_t bytes; };
    void move_out(std::list<Held>::iterator it, std::list<Held>& out) {
        bytes_ -= it->bytes;
        out.splice(out.end(), held_, it);
    }
    static size_t only_here(const std::list<Held>& l) {
        size_t n = 0;
        for (const Held& h : l) if (h.c.use_count() == 1) n += h.bytes;
        return n;
    }
    size_t max_bytes_, max_count_;
    mutable std::mutex mu_;
    std::list<Held> held_;
    size_t bytes_ = 0;
    uint64_t next_ = 0;
};
inline TurnCaptures& turn_captures() {
    static TurnCaptures& t = *new TurnCaptures;   // (never destroyed: its blocks go to the park pool, gone first at exit)
    return t;
}

/// What the last trim gave back: glibc goes on counting those pages as free.
inline std::atomic<size_t>& heap_returned() {
    static std::atomic<size_t> n{0};
    return n;
}
/// The heap's freed bytes the OS has not got back (glibc; an upper bound: some may be untouched).  0 elsewhere.
inline size_t heap_free_bytes() {
#ifdef SAGUARO_HEAP_STATS
    const size_t all = (size_t) mallinfo2().fordblks;
    size_t back = heap_returned().load();
    while (back > all && !heap_returned().compare_exchange_weak(back, all)) {}   // (some of them are in use again)
    return all - std::min(back, all);
#else
    return 0;
#endif
}
/// Hands them back on a thread of its own: the walk takes about 0.5 s a GiB and holds one arena's lock at a time.
/// At most once in `every_s`, and not for under 256 MiB.  True when a walk was started.
inline bool heap_trim_beside(double every_s = 60.0) {
#if defined(__GLIBC__) || defined(__APPLE__)
    static std::mutex mu;
    static std::chrono::steady_clock::time_point last{};
    static std::atomic<bool> busy{false};
    std::unique_lock<std::mutex> lk(mu, std::try_to_lock);
    if (!lk.owns_lock() || busy.load()) return false;
    const auto now = std::chrono::steady_clock::now();
    if (last.time_since_epoch().count() != 0 && std::chrono::duration<double>(now - last).count() < every_s) return false;
#ifdef SAGUARO_HEAP_STATS
    if (heap_free_bytes() < ((size_t) 256 << 20)) return false;
#endif
    last = now;
    busy = true;
    try {
        std::thread([] {
#if defined(__APPLE__)
            (void) malloc_zone_pressure_relief(nullptr, 0);
#else
            (void) malloc_trim(0);
#ifdef SAGUARO_HEAP_STATS
            heap_returned() = (size_t) mallinfo2().fordblks;
#endif
#endif
            busy = false;
        }).detach();
    } catch (...) {
        busy = false;
        return false;
    }
    return true;
#else
    (void) every_s;
    return false;
#endif
}

/// THE HOOK for any path short of RAM, from any thread: landed turn captures (oldest first, until `bytes_wanted`)
/// go back to the OS.  Returns the bytes freed; the cost is one slower park of that conversation.
inline size_t drop_landed_captures(size_t bytes_wanted = SIZE_MAX) {
    const size_t pooled = parked_block_pool_held();
    const size_t got = turn_captures().drop_landed(bytes_wanted);
    if (got > 0) (void) parked_block_pool_trim(pooled);   // (their 16 MiB blocks went to the pool)
    return got;
}

/// The captures and the park pool's idle blocks, for a RAM check about to refuse: takes no owner's lock.
inline size_t give_captures_and_pool() {
    const size_t got = drop_landed_captures();
    return got + parked_block_pool_trim(0);
}

/// Owners elsewhere with RAM of this kind (the session folder's untaken pre-reads): each lets go of all of it.
class IdleRamGivers {
public:
    void add(const void* who, std::function<size_t()> give) {
        std::lock_guard<std::mutex> lk(mu_);
        l_.push_back({who, std::move(give)});
    }
    void remove(const void* who) {
        std::lock_guard<std::mutex> lk(mu_);
        l_.remove_if([&](const Giver& g) { return g.who == who; });
    }
    size_t give() {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const Giver& g : l_) n += g.give();
        return n;
    }

private:
    struct Giver { const void* who; std::function<size_t()> give; };
    std::mutex mu_;
    std::list<Giver> l_;
};
inline IdleRamGivers& idle_ram_givers() {
    static IdleRamGivers g;
    return g;
}

struct IdleHostGiven {
    size_t captures = 0, pre_reads = 0, pool = 0;
    size_t total() const { return captures + pre_reads + pool; }
};
/// Everything above, back to the OS now (the heap's freed pages a moment later, not in the count).
/// `want`: at most this many bytes are given back - the caller's ask (the host_relief hook passes the K/V
/// growth's `bytes`); SIZE_MAX = all of it.  Given captures first, then the park pool's idle blocks, then
/// the pre-reads LAST: once `want` is met the rest stays (a pre-read dropped is a request's read-ahead lost).
inline IdleHostGiven give_idle_host_ram(size_t want = SIZE_MAX) {
    IdleHostGiven g;
    g.captures = drop_landed_captures(want);
    if (g.captures < want) g.pool = parked_block_pool_trim(0);
    if (g.total() < want) {
        g.pre_reads = idle_ram_givers().give();
        (void) parked_block_pool_trim(0);   // (their own 16 MiB blocks went to the pool as they dropped: in the pre_reads count)
    }
    (void) heap_trim_beside();
    return g;
}

}  // namespace strata::core
