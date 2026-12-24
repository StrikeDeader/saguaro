// include/saguaro/program/restore.hpp - a saved conversation's disk read off the serve thread, for every engine
// (GLM src/program/generate.cpp, DeepSeek src/ds4/ds4_main.cpp, Inkling src/ik2/ik2_main.cu, MiniMax
// src/mm3/mm3_main.cpp).  One implementation; each engine hands in only what is its own: the read (a reader,
// e.g. GLM waits for the slot's background save first), whether the slot still stands, how a failed slot goes,
// its log, and - an engine with an event rig - the notify that posts the landing to its serve thread.
//
// QFN's design, ported: its SessionDir reads saved conversations on a thread of its own
// (engines/qfn/src/core/session_dir.cpp, preload_loop: "a request's own read goes first"; a read that fails
// drops its entry, "unreadable"), lands them in RAM, and the serve side takes them (take_preloaded) and copies
// the state into the model itself.  Here: Pool is the thread, Restores the landed bytes by file and the rules
// around them - the request that wants a conversation waits for its own read and nothing else does; the copy
// into the model stays on the serve thread, from the same bytes the file holds.
//
// Host-only (no GPU, no model) so all of it is unit-tested: tests/restore_test.cpp.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace maya::restore {

/// One file's read: its bytes in host RAM once `ok`, else `err`.
struct Fetch {
    std::string path;
    std::vector<uint8_t> bytes;
    std::string err;
    bool ok = false;
    double secs = 0.0;
    std::atomic<bool> done{false};   // set on the worker's thread when the read has landed
};

using Reader = std::function<bool(const std::string&, std::vector<uint8_t>&, std::string&)>;

/// The file's bytes, read whole.
inline bool read_file(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot read " + path;
        return false;
    }
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    f.seekg(0, std::ios::beg);
    if (n <= 0) {
        err = path + " is empty";
        return false;
    }
    out.resize((size_t) n);
    if (!f.read((char*) out.data(), n)) {
        err = "reading " + path + " failed";
        return false;
    }
    return true;
}

/// A C stream over bytes in RAM, for an engine whose state parse reads a FILE* (MiniMax, Inkling).  Null where
/// the C library has no memory stream (Windows): the caller opens the file itself there.
inline constexpr bool kMemStream =
#if defined(_WIN32)
    false;
#else
    true;
#endif
inline std::FILE* open_bytes(std::vector<uint8_t>& b) {
#if defined(_WIN32)
    (void) b;
    return nullptr;
#else
    return b.empty() ? nullptr : fmemopen(b.data(), b.size(), "rb");
#endif
}

/// The worker: one thread, reads in posted order.  A read asked for is a read that lands (the destructor
/// drains, then joins).  A fetch stays in the pool ("in flight") from post until reap() or forget().
class Pool {
public:
    Pool() = default;
    ~Pool() {
        flush();
        {
            std::lock_guard<std::mutex> lk(mu_);
            stopped_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    /// Runs on the worker's thread after a read lands, before flush() can return (so clearing it and
    /// flushing at the engine's end leaves no note pending against what it posts to).
    void set_notify(std::function<void()> n) {
        std::lock_guard<std::mutex> lk(mu_);
        notify_ = std::move(n);
    }
    void set_reader(Reader r) {
        std::lock_guard<std::mutex> lk(mu_);
        reader_ = std::move(r);
    }

    std::shared_ptr<Fetch> post(const std::string& path) {
        auto f = std::make_shared<Fetch>();
        f->path = path;
        std::lock_guard<std::mutex> lk(mu_);
        if (stopped_) {   // (the engine is ending: refused, not waited for forever)
            f->err = "the read was not asked for: the engine is ending";
            f->done.store(true, std::memory_order_release);
            return f;
        }
        q_.push_back(f);
        live_.push_back(f);
        if (!th_.joinable()) th_ = std::thread([this] { run(); });
        cv_.notify_all();
        return f;
    }
    std::shared_ptr<Fetch> find(const std::string& path) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& f : live_)
            if (f->path == path) return f;
        return nullptr;
    }
    bool in_flight(const std::string& path) const { return find(path) != nullptr; }
    static bool done(const std::shared_ptr<Fetch>& f) { return f->done.load(std::memory_order_acquire); }
    void wait(const std::shared_ptr<Fetch>& f) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return done(f); });
    }
    /// Until any read in flight has landed, or `ms` pass (a serve loop re-polls its input at the latest).
    bool wait_any(int ms) {
        std::unique_lock<std::mutex> lk(mu_);
        return cv_.wait_for(lk, std::chrono::milliseconds(ms), [&] {
            for (const auto& f : live_)
                if (done(f)) return true;
            return false;
        });
    }
    /// The landed reads, out of the pool, in posted order.
    std::vector<std::shared_ptr<Fetch>> reap() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<std::shared_ptr<Fetch>> out;
        for (auto it = live_.begin(); it != live_.end();) {
            if (done(*it)) {
                out.push_back(*it);
                it = live_.erase(it);
            } else
                ++it;
        }
        return out;
    }
    /// One landed read out of the pool (its taker has used it: no one reaps it after).
    void forget(const std::shared_ptr<Fetch>& f) {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = live_.begin(); it != live_.end(); ++it)
            if (*it == f) {
                live_.erase(it);
                return;
            }
    }
    size_t queued() const {
        std::lock_guard<std::mutex> lk(mu_);
        return q_.size() + live_.size();
    }
    /// The paths of the reads posted and not yet reaped or taken (in flight): what a byte cap counts as
    /// read-ahead beside the landed bytes.
    std::vector<std::string> live_paths() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<std::string> out;
        out.reserve(live_.size());
        for (const auto& f : live_)
            out.push_back(f->path);
        return out;
    }
    /// Until nothing is queued or running (and its notify has run).
    void flush() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return q_.empty() && !busy_; });
    }

private:
    void run() {
        for (;;) {
            std::shared_ptr<Fetch> f;
            std::function<void()> note;
            Reader read;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stopped_ || !q_.empty(); });
                if (q_.empty()) return;   // (stopped and drained)
                f = q_.front();
                q_.pop_front();
                busy_ = true;
                note = notify_;
                read = reader_;
            }
            const auto t0 = std::chrono::steady_clock::now();
            f->ok = read(f->path, f->bytes, f->err);
            f->secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            {
                // (done under the lock: a waiter's predicate check cannot miss the wake)
                std::lock_guard<std::mutex> lk(mu_);
                f->done.store(true, std::memory_order_release);
            }
            cv_.notify_all();
            if (note) note();   // (before busy_ clears: flush() covers it)
            {
                std::lock_guard<std::mutex> lk(mu_);
                busy_ = false;
            }
            cv_.notify_all();
        }
    }

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Fetch>> q_, live_;
    std::function<void()> notify_;
    Reader reader_ = read_file;
    std::thread th_;
    bool stopped_ = false, busy_ = false;
};

/// An engine's restores: the worker plus the landed bytes by file until a request takes them.  Serve thread
/// only, except the Pool's own thread.  A byte cap (`set_cap`) bounds the read-ahead - the landed bytes plus the
/// reads in flight - so a run that wants many conversations at once does not read them all into RAM past its budget:
/// past the cap `want` posts no new read (the request is serialized - it reads its own file when it runs), and a
/// refused read is posted again once room frees (a taken or dropped one, or a failed read).  0 (the default) = no
/// cap, every want posted as before.
class Restores {
public:
    Pool pool;

    /// The read-ahead byte cap: the landed bytes (`fetched_`) plus the reads in flight at most.  0 = no cap.
    void set_cap(uint64_t b) { cap_ = b; }
    uint64_t cap() const { return cap_; }
    /// The landed read-ahead bytes held now (the in-flight reads' files are not in it; `read_ahead` counts both).
    uint64_t held() const { return held_; }

    /// The landed bytes for this file are here.
    bool landed(const std::string& path) const { return fetched_.count(path) != 0; }
    bool in_flight(const std::string& path) const { return pool.in_flight(path); }
    /// True while this path's read was refused for the cap: not posted, posted again once read-ahead drops under it.
    bool cap_blocked(const std::string& path) const { return cap_blocked_.count(path) != 0; }
    /// A request that will want this file: its read posted unless landed or in flight.  True: the request
    /// must wait for it (defer); false: its bytes are here.  Past the cap the read is not posted (the path is
    /// marked cap-blocked and posted when room frees), and the request still waits for it.
    bool want(const std::string& path) {
        if (landed(path)) return false;
        if (!pool.in_flight(path)) {
            if (cap_ && read_ahead() >= cap_) {   // (read-ahead at the cap: this read is not posted now)
                cap_blocked_.insert(path);
                return true;
            }
            pool.post(path);
        }
        return true;
    }
    /// The file's bytes for the request that loads them: the landed ones, else the read in flight (posted if
    /// none) waited for here - the request waits for its own read alone.  False: the read failed (`err`).
    bool take(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
        const auto it = fetched_.find(path);
        if (it != fetched_.end()) {
            held_ -= it->second.size();
            out = std::move(it->second);
            fetched_.erase(it);
            repost_blocked();
            return true;
        }
        auto f = pool.find(path);
        if (!f) f = pool.post(path);
        pool.wait(f);
        pool.forget(f);   // (taken here: land() never sees an emptied fetch)
        if (!f->ok) {
            err = f->err;
            return false;
        }
        out = std::move(f->bytes);
        return true;
    }
    /// The slot whose file this is went: its landed bytes go with it.
    void forget(const std::string& path) {
        const auto it = fetched_.find(path);
        if (it != fetched_.end()) {
            held_ -= it->second.size();
            fetched_.erase(it);
        }
        repost_blocked();
    }

    /// The landed reads applied on the serve thread: bytes kept by file while `kept(path)` (the slot still
    /// stands), a failed read's slot gone through `drop(path)`, each said through `note(line)`.  The count of
    /// reads it finished.
    template <class Kept, class Drop, class Note>
    size_t land(Kept&& kept, Drop&& drop, Note&& note) {
        const auto done = pool.reap();
        for (const auto& f : done) {
            if (!kept(f->path)) continue;   // (the slot went while its file was read)
            if (f->ok) {
                char msg[200];
                std::snprintf(msg, sizeof msg, "read a saved conversation's file (%.2f GB in %.1f s; off the serve thread)",
                              (double) f->bytes.size() / 1e9, f->secs);
                held_ += f->bytes.size();
                fetched_[f->path] = std::move(f->bytes);
                note(std::string(msg));
            } else {
                note("taking a conversation's file back failed (" +
                     (f->err.empty() ? std::string("it did not read") : f->err) + "): its slot goes");
                drop(f->path);
            }
        }
        repost_blocked();
        return done.size();
    }

private:
    /// The read-ahead bytes: the landed ones plus the reads in flight's files (best effort - a file that cannot
    /// be stat'd counts as nothing).
    uint64_t read_ahead() const {
        uint64_t b = held_;
        for (const auto& p : pool.live_paths()) {
            std::error_code ec;
            const auto s = std::filesystem::file_size(p, ec);
            if (!ec && s > 0) b += (uint64_t) s;
        }
        return b;
    }
    /// Post the reads the cap refused once the read-ahead is under it again.
    void repost_blocked() {
        if (!cap_) return;
        for (auto it = cap_blocked_.begin(); it != cap_blocked_.end();) {
            if (!landed(*it) && !pool.in_flight(*it) && read_ahead() < cap_) {
                pool.post(*it);
                it = cap_blocked_.erase(it);
            } else
                ++it;
        }
    }

    std::map<std::string, std::vector<uint8_t>> fetched_;
    std::set<std::string> cap_blocked_;
    uint64_t cap_ = 0;
    uint64_t held_ = 0;
};

/// Requests set aside while their conversation's file is read (out of the engine's waiting queue, so it is not
/// re-parsed each pass and the requests behind it go on).  T: what the engine re-admits (a GEN line).
template <class T>
class Deferred {
public:
    void add(std::string path, T item) { items_.push_back({std::move(path), std::move(item)}); }
    bool empty() const { return items_.empty(); }
    size_t size() const { return items_.size(); }
    /// Each item whose read is no longer in flight (landed, or failed and its slot gone) to `back`, in order.
    /// An item whose read the byte cap refused (not posted; `Restores::cap_blocked`) stays set aside until the
    /// cap posts it again - it is not "done", only waiting for room.
    template <class Back>
    void release(const Restores& r, Back&& back) {
        for (auto it = items_.begin(); it != items_.end();) {
            if (!r.in_flight(it->first) && !r.cap_blocked(it->first)) {
                back(std::move(it->second));
                it = items_.erase(it);
            } else
                ++it;
        }
    }

private:
    std::deque<std::pair<std::string, T>> items_;
};

}  // namespace maya::restore
