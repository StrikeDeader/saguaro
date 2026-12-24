// src/core/glm_slot_writer.hpp - the background writer of GLM slot files: the queue, and nothing else.
//
// A slot's file is written by one thread, one job at a time, in order: a job is pending by its final path until it
// is renamed there (+ its after() run) or abandoned (cancelled, or the write failed: the temporary file removed).
// The queue logic is host-only - the job's host image (Buf: the engine's HostBuf, pinned while the cache has room,
// else malloc'd - glm_fast_path.cu) and the hand that gives a job's buffer back when its job ends (Release: the
// engine's hostbuf_put, a pinned buffer back to the pool, a malloc'd one freed) are handed in - so its ordering
// (push / wait(path) / cancel / flush, the failed-write list, the queue cap) is testable without CUDA:
// tests/glm_slot_writer_test.cpp.  The write step (the job's bytes to its temporary file) is the member `write`:
// the engine leaves it at the default (open, write, close), a test replaces it to hold a job in flight.
// A job's write waits out `delay_s` (SAGUARO_TURN_SAVE_DELAY_S, maya::program::turn_save_delay_s() - the engine
// sets it) before it runs: a conversation superseded or dropped inside the delay is cancelled whole and never
// written, a returning conversation's read urges its job (wait), and flush()/the destructor write every queued job
// now - the exit never waits out a delay.
#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace maya::core {

// The background writer of slot files: one job at a time, in order.  A job is pending by its final path until it is
// renamed there (+ its after() run) or abandoned (cancelled, or the write failed: the temporary file removed).
// Buf: the job's host image (at least `.p`, the bytes, for the default write step).  Release: a job's buffer back
// when its job ends (done).
template <class Buf, void (*Release)(const Buf&)>
class SlotWriterQ {
public:
    struct Job {
        std::string tmp, path;
        Buf buf;
        size_t bytes = 0;
        std::function<bool(uint64_t)> after;
        bool cancelled = false;
        std::chrono::steady_clock::time_point due{};   // (the write-behind delay: when the write may run - push sets
                                                       //  it from delay_s, wait() urges a job to now)
    };

    // a save's turn to take an image of `bytes`: while the pending images and it exceed SAGUARO_GLM_SLOT_FAST_QUEUE_MB
    // (8192), wait for the writer (an empty queue always admits one); the seconds waited.  At exit the queue holds at
    // most this plus the image in flight: ~8 s to write at ~1 GB/s, inside the server's 50 s quit (SAGUARO_ENGINE_QUIT_S,
    // serve/server.py) - flush waits for it, and a failed write is reported (generate.cpp's slot_reap)
    double admit(size_t bytes) {
        static const size_t cap = (size_t) std::max(0.0, getenv("SAGUARO_GLM_SLOT_FAST_QUEUE_MB")
                                                             ? std::atof(getenv("SAGUARO_GLM_SLOT_FAST_QUEUE_MB")) : 8192.0) << 20;
        const auto t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return pending.empty() || queued + bytes <= cap; });
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    void push(std::shared_ptr<Job> j) {
        std::lock_guard<std::mutex> lk(mu);
        if (!th.joinable()) th = std::thread([this] { run(); });
        j->due = std::chrono::steady_clock::now() +
                 std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                     std::chrono::duration<double>(delay_s));
        queued += j->bytes;
        q.push_back(j);
        pending.push_back(std::move(j));
        cv.notify_all();
    }
    bool is_pending(const std::string& path) {
        for (const auto& j : pending)
            if (j->path == path) return true;
        return false;
    }
    void wait(const std::string& path) {
        std::unique_lock<std::mutex> lk(mu);
        for (const auto& j : q)
            if (j->path == path) j->due = std::chrono::steady_clock::now();   // (the read wants the file now: the
        cv.notify_all();                                                      //  delay does not hold a returning
        cv.wait(lk, [&] { return !is_pending(path); });                       //  conversation's queued write)
    }
    void cancel(const std::string& path) {
        std::lock_guard<std::mutex> lk(mu);
        for (size_t i = 0; i < q.size(); ++i)
            if (q[i]->path == path) {   // not started: gone
                const auto j = q[i];
                q.erase(q.begin() + (long) i);
                done(j);
                return;
            }
        for (const auto& j : pending)
            if (j->path == path) j->cancelled = true;   // being written: removed when the write ends
    }
    // (jobs, bytes) waited for
    std::pair<size_t, size_t> flush() {
        std::unique_lock<std::mutex> lk(mu);
        const std::pair<size_t, size_t> r{pending.size(), queued};
        flushing = true;   // (the exit writes every queued job now - the delay does not hold it)
        cv.notify_all();
        cv.wait(lk, [&] { return pending.empty(); });
        flushing = stop;
        return r;
    }
    std::vector<std::string> failures() {
        std::lock_guard<std::mutex> lk(mu);
        std::vector<std::string> r;
        r.swap(failed);
        return r;
    }
    // the write-behind delay in seconds (SAGUARO_TURN_SAVE_DELAY_S, maya::program::turn_save_delay_s() - the engine
    // sets it before the first push; 0: due at once, every save written as soon as the writer gets to it).  A job
    // waits out its delay before it runs: a conversation superseded or dropped inside it is cancelled whole (cancel:
    // the write never happens); wait(path) urges a returning conversation's job (the file is its only copy: the read
    // writes now); flush() and the destructor write every queued job now - the exit never waits out a delay.
    double delay_s = 0.0;
    // the write step: the job's bytes to its temporary file, whole or not (true: written).  The engine leaves it at
    // the default (open, write, close - below); a test replaces it to hold a job in flight (cancel / wait against it)
    std::function<bool(const std::shared_ptr<Job>&)> write = &default_write;

    // (the delay is set here, once, where the engine constructs the writer: maya::program::turn_save_delay_s())
    explicit SlotWriterQ(double delay = 0.0) : delay_s(delay) {}
    ~SlotWriterQ() {
        {
            std::unique_lock<std::mutex> lk(mu);
            flushing = true;   // (the delay does not hold the exit: every queued job is written now)
            cv.notify_all();
            cv.wait(lk, [&] { return q.empty(); });   // (what was queued is written: a normal exit keeps it)
            stop = true;
            cv.notify_all();
        }
        if (th.joinable()) th.join();
    }
    SlotWriterQ(const SlotWriterQ&) = delete;
    SlotWriterQ& operator=(const SlotWriterQ&) = delete;

private:
    // the engine's write step, the default of `write`: open the temporary file, write the job's bytes, close
    static bool default_write(const std::shared_ptr<Job>& j) {
        if (FILE* f = std::fopen(j->tmp.c_str(), "wb")) {
            bool ok = std::fwrite(j->buf.p, 1, j->bytes, f) == j->bytes;
            return std::fclose(f) == 0 && ok;
        }
        return false;
    }
    void done(const std::shared_ptr<Job>& j) {   // (mu held)
        pending.erase(std::find(pending.begin(), pending.end(), j));
        queued -= j->bytes;
        Release(j->buf);
        j->buf = {};
        cv.notify_all();
    }
    void run() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&] { return stop || !q.empty(); });
            if (q.empty()) return;
            const auto j = q.front();
            // the write-behind delay: the job waits out its due before its turn - an urge (wait), a cancel, a flush
            // or the stop wakes it (a job pushed at delay_s 0 is due at once)
            if (!stop && !flushing && j->due > std::chrono::steady_clock::now()) {
                cv.wait_until(lk, j->due);
                continue;
            }
            q.pop_front();
            lk.unlock();
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = write(j);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            lk.lock();
            std::error_code ec;
            if (!ok || j->cancelled) {
                std::filesystem::remove(j->tmp, ec);
                if (!ok) {
                    std::fprintf(stderr, "glm slots: background write of %s failed (disk full?) - not kept\n",
                                 j->path.c_str());
                    failed.push_back(j->path);
                }
            } else {
                std::filesystem::rename(j->tmp, j->path, ec);
                if (ec || (j->after && !j->after((uint64_t) j->bytes))) {
                    std::filesystem::remove(j->tmp, ec);
                    std::filesystem::remove(j->path, ec);
                    std::fprintf(stderr, "glm slots: committing %s failed - not kept\n", j->path.c_str());
                    failed.push_back(j->path);
                } else {
                    std::fprintf(stderr, "glm slots: fast save written in the background: %.2f GB in %.1f s (%.2f GB/s)\n",
                                 j->bytes / 1e9, s, s > 0 ? j->bytes / 1e9 / s : 0.0);
                }
            }
            j->after = nullptr;
            done(j);
        }
    }

    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::shared_ptr<Job>> q;
    std::vector<std::shared_ptr<Job>> pending;
    std::vector<std::string> failed;   // final paths whose write or commit failed, until failures() takes them
    size_t queued = 0;                 // bytes of the pending jobs' images
    std::thread th;
    bool stop = false;
    bool flushing = false;   // (flush() / the destructor: every queued job is written now, the delay does not hold it)
};

}  // namespace maya::core
