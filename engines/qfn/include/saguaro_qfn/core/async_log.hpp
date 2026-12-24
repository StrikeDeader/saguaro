// include/saguaro_qfn/core/async_log.hpp - qe2 idea 9 (QEngine's QE_LOG_ASYNC; its issue #32: a rate-limited journal
// stalled a tee and the stall ended the process at a slot hand-off) - the engine's stderr never holds a GPU step.
//
// The engine fprintfs to stderr from every thread, the step threads above all.  A log reader that stalls (a tee
// under journald's rate limit, a slow pipe) used to stall the step that wrote next: the write(2) into a full
// stderr waits for the reader.  With SAGUARO_LOG_ASYNC (on by default; 0 = the synchronous fprintf as before)
// --serve redirects fd 2 through a pipe into a bounded queue of whole lines (LogQueue below: 1024 lines of
// 1 KiB, a line longer than its slot cut) and runs two threads: a drain passes the pipe's bytes into the queue -
// full queue, the OLDEST line goes and is counted, and the writer says the count once a burst is through - and a
// writer passes the queue to the real stderr (the fd --serve found behind fd 2).  A log write copies a line into
// the queue and returns however the reader is doing; the queue is the only thing that can fill, and a full queue
// drops.  The lines' order within the stream is kept (one writer, in order).  The exit paths flush (atexit; the
// watchdog before its abort; the engine's _Exit sites); a crash's own stack trace is written past the queue (the
// fatal handler's raw writes go to async_log_real_fd); a hard kill can lose the queue's last lines.
// Header-only; async_log_test pins the queue and the whole path on the CPU - a stalled reader there is a pipe
// nobody reads.
#pragma once

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#else
#include <poll.h>
#include <unistd.h>
#endif

#if defined(__linux__) || defined(__APPLE__)
#include "saguaro_qfn/platform/thread_name.hpp"
#endif

namespace strata::core {

/// The bounded queue of whole log lines: kSlots lines of kLineBytes bytes each (1 MiB), drop-oldest with a count
/// when full, a line longer than its slot cut to it.  The drain thread pushes, the writer thread and an exit-path
/// flush pop; one mutex serialises both.  Pure logic - async_log_test pins it without a device.
class LogQueue {
public:
    static constexpr int kSlots = 1024;
    static constexpr int kLineBytes = 1024;   // a slot's bytes: the payload cap (a cut line's marker included)

    struct Stats {
        uint64_t pushed = 0, popped = 0, dropped = 0, truncated = 0;
    };

    /// One line into the queue.  `bytes`/`n` the line as the drain split it (its '\n' included, except a cut
    /// line's): n >= kLineBytes cuts the line to kLineBytes - 3 bytes and appends "~\n" (counted); a line whose
    /// last byte is not '\n' gets one.  Full: the oldest line goes (counted) and this one takes its place - the
    /// push never waits, however stalled the reader is.
    void push(const char* bytes, size_t n) {
        char slot[kLineBytes];
        const bool cut = n >= (size_t) kLineBytes;
        size_t len = cut ? (size_t) (kLineBytes - 3) : n;
        std::memcpy(slot, bytes, len);
        if (cut) {
            slot[len++] = '~';
            slot[len++] = '\n';
        } else if (len == 0 || slot[len - 1] != '\n') {
            slot[len++] = '\n';
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            if (count == kSlots) {
                tail = (tail + 1) % kSlots;   // the slot at head IS the oldest line: it goes
                ++fig.dropped;
            } else {
                ++count;
            }
            std::memcpy(slots[head], slot, len);
            lens[head] = (uint16_t) len;
            head = (head + 1) % kSlots;
            ++fig.pushed;
            if (cut) ++fig.truncated;
        }
        cv.notify_one();
    }

    /// The oldest line into `out` (kLineBytes bytes of room), its length - 0 when the queue is empty.
    int pop(char* out) {
        std::lock_guard<std::mutex> lk(mu);
        if (count == 0) return 0;
        const size_t len = lens[tail];
        std::memcpy(out, slots[tail], len);
        tail = (tail + 1) % kSlots;
        --count;
        ++fig.popped;
        return (int) len;
    }

    int size_locked() const { return count; }   ///< the caller holds mu
    int size() const {
        std::lock_guard<std::mutex> lk(mu);
        return count;
    }
    uint64_t drops() const {
        std::lock_guard<std::mutex> lk(mu);
        return fig.dropped;
    }
    Stats stats() const {
        std::lock_guard<std::mutex> lk(mu);
        return fig;
    }

    mutable std::mutex mu;   ///< mutable: size/drops/stats read the figures from any thread
    std::condition_variable cv;

private:
    char slots[kSlots][kLineBytes];
    uint16_t lens[kSlots];
    int head = 0, tail = 0, count = 0;
    Stats fig;
};

struct AsyncLog {
    LogQueue q;
    int real_fd = 2;                        ///< the engine's stderr as --serve found it
    int pipe_read = -1;                     ///< the drain's end of the pipe fd 2 now is
    std::atomic<bool> installed{false};
    std::atomic<bool> drain_stop{false};    ///< the exit paths: the drain takes what is left and stops
    std::atomic<bool> drain_done{false};
    std::atomic<bool> exit_stop{false};     ///< the exit paths: the writer empties the queue and stops
    std::atomic<bool> writer_done{false};
    std::atomic<uint64_t> written{0};
};

/// The singleton, leaked on purpose: the two threads outlive everything that touches it (a destroyed mutex under
/// a running detached thread is worse than 1 MiB kept to the end).
inline AsyncLog& async_log() {
    static AsyncLog* a = new AsyncLog();
    return *a;
}

/// The fd the engine's real stderr lives behind once the async log is installed (2 before, or with SAGUARO_LOG_ASYNC=0):
/// the fatal-signal handler's raw writes go here, so a crash's stack trace never waits on the queue.
inline std::atomic<int>& async_log_real_fd() {
    static std::atomic<int> fd{2};
    return fd;
}

namespace detail {

inline void log_write_all(int fd, const char* bytes, size_t n) {
    size_t done = 0;
    while (done < n) {
#if defined(_WIN32)
        const int w = _write(fd, bytes + done, (unsigned) (n - done));
        if (w <= 0) break;   // the reader is gone: the line is lost, the engine goes on
#else
        const ssize_t w = ::write(fd, bytes + done, n - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (w == 0) break;
#endif
        done += (size_t) w;
    }
}

#if defined(_WIN32)
inline bool pipe_available(int fd, DWORD* avail) {
    HANDLE h = (HANDLE) _get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) return false;
    DWORD a = 0;
    if (!PeekNamedPipe(h, nullptr, 0, nullptr, &a, nullptr)) return false;
    *avail = a;
    return a > 0;
}
#else
inline bool pipe_available(int fd) {
    struct pollfd p;
    p.fd = fd;
    p.events = POLLIN;
    p.revents = 0;
    const int r = poll(&p, 1, 0);
    return r > 0 && (p.revents & POLLIN) != 0;
}
#endif

/// The drain thread: the pipe's bytes into the queue, whole lines, until the exit paths stop it.  It never touches
/// the real stderr, so however stalled the reader is, the pipe keeps being emptied and the engine's log writes
/// (fd 2 = the pipe) never wait on it.
inline void drain_loop(AsyncLog& a) {
#if defined(__linux__) || defined(__APPLE__)
    strata::platform::name_this_thread("saguaro-log-drain");
#endif
    std::string acc;
    char buf[4096];
    for (;;) {
        if (a.drain_stop.load()) break;
#if defined(_WIN32)
        DWORD avail = 0;
        if (!pipe_available(a.pipe_read, &avail)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }
        const int n = _read(a.pipe_read, buf, (int) sizeof buf);
#else
        struct pollfd p;
        p.fd = a.pipe_read;
        p.events = POLLIN;
        p.revents = 0;
        const int pr = poll(&p, 1, 50);   // 50 ms: the idle wake that notices drain_stop; data wakes it at once
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0 || (p.revents & POLLIN) == 0) continue;
        const int n = (int) ::read(a.pipe_read, buf, sizeof buf);
#endif
        if (n <= 0) break;   // EOF (fd 2 closed under us) or an error: nothing more to drain
        acc.append(buf, (size_t) n);
        size_t from = 0, nl;
        while ((nl = acc.find('\n', from)) != std::string::npos) {
            a.q.push(acc.data() + from, nl + 1 - from);
            from = nl + 1;
        }
        if (from > 0) acc.erase(0, from);
        if (acc.size() >= 8 * (size_t) LogQueue::kLineBytes) {
            a.q.push(acc.data(), acc.size());   // a "line" that never ends: cut (the queue counts it)
            acc.clear();
        }
    }
    // the exit paths' last pass: whatever the pipe holds goes into the queue (a producer's bytes after this are
    // lost - the process is going anyway), and it is split into lines just like the main loop's: the tail that
    // never got its newline goes as one line, and push adds the newline
    for (;;) {
#if defined(_WIN32)
        DWORD avail = 0;
        if (!pipe_available(a.pipe_read, &avail)) break;
        const int n = _read(a.pipe_read, buf, (int) sizeof buf);
#else
        if (!pipe_available(a.pipe_read)) break;
        const int n = (int) ::read(a.pipe_read, buf, sizeof buf);
#endif
        if (n <= 0) break;
        acc.append(buf, (size_t) n);
    }
    size_t from = 0, nl;
    while ((nl = acc.find('\n', from)) != std::string::npos) {
        a.q.push(acc.data() + from, nl + 1 - from);
        from = nl + 1;
    }
    if (from < acc.size()) a.q.push(acc.data() + from, acc.size() - from);
    a.drain_done.store(true);
}

/// The writer thread: the queue to the real stderr, one line at a time in order.  It may wait on a stalled reader
/// (that is the design: the queue absorbs the wait and drops the oldest); `exit_stop` empties it and ends it.
inline void writer_loop(AsyncLog& a) {
#if defined(__linux__) || defined(__APPLE__)
    strata::platform::name_this_thread("saguaro-log-write");
#endif
    char line[LogQueue::kLineBytes];
    uint64_t reported = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(a.q.mu);
            a.q.cv.wait(lk, [&] { return a.q.size_locked() > 0 || a.exit_stop.load(); });
        }
        while (true) {
            const int len = a.q.pop(line);
            if (len <= 0) break;
            log_write_all(a.real_fd, line, (size_t) len);
            a.written.fetch_add(1);
        }
        const uint64_t drops = a.q.drops();
        if (drops != reported) {   // said once a burst is through (the pop loop ends with the queue empty)
            reported = drops;
            char msg[160];
            const int n = std::snprintf(msg, sizeof msg,
                                        "saguaro log: dropped %llu line(s) behind a stalled log reader "
                                        "(SAGUARO_LOG_ASYNC)\n",
                                        (unsigned long long) drops);
            if (n > 0) log_write_all(a.real_fd, msg, (size_t) n);
        }
        if (a.exit_stop.load() && a.q.size() == 0) {
            a.writer_done.store(true);
            break;
        }
    }
}

}  // namespace detail

/// The exit paths' flush: the drain takes what the pipe holds into the queue, then the queue goes to the real
/// stderr - both bounded by `deadline_ms` (a stalled reader ends the wait with the lines behind it lost; the
/// process is going anyway).  Idempotent, safe from any thread: the watchdog calls it before its abort, atexit
/// on the engine's own exits, and the _Exit sites beside their fflush.
inline void async_log_flush(int64_t deadline_ms = 2000) {
    AsyncLog& a = async_log();
    if (!a.installed.load()) return;
    const auto over = [t0 = std::chrono::steady_clock::now()](int64_t ms) {
        return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() > ms;
    };
    a.drain_stop.store(true);
    while (!a.drain_done.load() && !over(deadline_ms)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    a.exit_stop.store(true);
    a.q.cv.notify_all();
    while (!a.writer_done.load() && !over(deadline_ms)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

/// Install (once; --serve calls it before READY): fd 2 through the pipe, the two threads up, the exit paths'
/// atexit flush registered.  SAGUARO_LOG_ASYNC=0: off - the synchronous stderr as before.  False when off or the
/// pipe/dup failed (the engine keeps its synchronous log; nothing is lost by the attempt failing).
inline bool async_log_install() {
    AsyncLog& a = async_log();
    if (a.installed.load()) return true;
    const char* v = std::getenv("SAGUARO_LOG_ASYNC");
    if (v != nullptr && std::atoi(v) == 0) return false;
    int p[2];
#if defined(_WIN32)
    if (_pipe(p, 65536, _O_BINARY) != 0) return false;
#else
    if (pipe(p) != 0) return false;
#endif
#if defined(_WIN32)
    const int real = _dup(2);
#else
    const int real = dup(2);
#endif
    if (real < 0) {
#if defined(_WIN32)
        _close(p[0]);
        _close(p[1]);
#else
        close(p[0]);
        close(p[1]);
#endif
        return false;
    }
#if defined(_WIN32)
    const int redirected = _dup2(p[1], 2);
#else
    const int redirected = dup2(p[1], 2);
#endif
    if (redirected < 0) {
#if defined(_WIN32)
        _close(real);
        _close(p[0]);
        _close(p[1]);
#else
        close(real);
        close(p[0]);
        close(p[1]);
#endif
        return false;
    }
#if defined(_WIN32)
    _close(p[1]);
#else
    close(p[1]);
#endif
    a.real_fd = real;
    a.pipe_read = p[0];
    async_log_real_fd().store(real);
    std::thread([&a] { detail::drain_loop(a); }).detach();
    std::thread([&a] { detail::writer_loop(a); }).detach();
    a.installed.store(true);
    std::atexit([] { async_log_flush(); });
    return true;
}

struct InstallStats {
    bool installed = false;
    int queued = 0;
    uint64_t pushed = 0, popped = 0, dropped = 0, truncated = 0, written = 0;
};

/// The queue's and the writer's figures (async_log_test; an engine line could price them at exit).
inline InstallStats async_log_stats() {
    AsyncLog& a = async_log();
    const LogQueue::Stats s = a.q.stats();
    InstallStats out;
    out.installed = a.installed.load();
    out.queued = a.q.size();
    out.pushed = s.pushed;
    out.popped = s.popped;
    out.dropped = s.dropped;
    out.truncated = s.truncated;
    out.written = a.written.load();
    return out;
}

}  // namespace strata::core