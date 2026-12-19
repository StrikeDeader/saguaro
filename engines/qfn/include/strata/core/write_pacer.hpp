// include/strata/core/write_pacer.hpp - PLAN-disk-stall-writes (issue #16) item 3: the session folder's save
// writes are paced so unwritten (dirty) data cannot pile up past what the disk takes.  The saves fill the page
// cache faster than a slow disk writes it out, and then small synchronous writes by the server to the same
// filesystem block - the server's log mid-answer, the savings count before a `done` event.  The folder's writer
// (session_dir.cpp's writer thread - never a request's thread) acts after each save write:
//   - kick: start writeback now without waiting (sync_file_range's SYNC_FILE_RANGE_WRITE): the cache begins
//     flushing while the writer goes on to the next save;
//   - wait: the unwritten pile has reached the cap - the writer blocks on a full sync of the file it just
//     wrote (sync_file_range's WAIT_BEFORE|WAIT_AFTER, fsync elsewhere) before taking the next job.  The
//     ceiling: the writer thread waits, the request path never does, and no save is dropped or lost;
//   - none: the pile is under the cap and a kick would be too soon - leave it be.
// Header-only; write_pacer_test pins the decisions on a fake clock and the wiring through SessionDir.
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::core {

/// What the folder's writer does after a save write: nothing, start writeback without waiting, or block on a
/// full sync of the file (the dirty cap reached - see the header comment).
enum class PaceAction { none, kick, wait };

/// The platform's sync of one file: `blocking` false starts writeback and returns (a kick), true waits for
/// the file's dirty pages to be on the disk.  Linux: sync_file_range.  Other POSIX: fsync.  Windows:
/// FlushFileBuffers for the wait; a kick is a no-op there (no non-blocking
/// knob - the pile still counts up to the cap, which FlushFileBuffers then drains).
inline bool pacer_sync_file(const std::string& path, bool blocking) {
#if defined(_WIN32)
    if (!blocking) return true;
    const HANDLE h = ::CreateFileA(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                   FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    const bool ok = ::FlushFileBuffers(h) != 0;
    ::CloseHandle(h);
    return ok;
#elif defined(__linux__)
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    int flags = SYNC_FILE_RANGE_WRITE;
    if (blocking) flags |= SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WAIT_AFTER;
    const int rc = ::sync_file_range(fd, 0, 0, flags);
    ::close(fd);
    return rc == 0;
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    const int rc = ::fsync(fd);   // (no Linux sync_file_range here: fsync covers data and metadata)
    ::close(fd);
    return rc == 0;
#endif
}

/// The writer's pace: after each save write, `after_write` says what the writer thread does next (the writer
/// performs it through `sync` - the platform's, or a test's).  Pure logic on the caller's clock: the tests run
/// it on a fake one.  One thread touches it (the folder's writer), so it carries no lock of its own.
class WritePacer {
public:
    struct Options {
        uint64_t cap_bytes = 0;        ///< the unwritten pile that makes the writer wait (0: pacing off)
        double min_kick_s = 1.0;       ///< at most one non-blocking kick this often
        std::function<double()> now;   ///< the clock, in seconds (unset: steady_clock)
        std::function<bool(const std::string&, uint64_t, bool)> sync;   ///< (path, bytes, blocking; unset: the platform's)
    };

    WritePacer() = default;
    explicit WritePacer(Options o) : o_(std::move(o)) { init(); }

    void configure(Options o) {
        o_ = std::move(o);
        init();
    }

    /// After a save of `bytes` landed at `path`: the action, performed (through `sync`).  A wait resets the
    /// pile - the blocking sync covers everything written so far - and a kick does not (it starts writeback;
    /// how much of the pile reaches the disk by then is the disk's to say).
    PaceAction after_write(const std::string& path, uint64_t bytes) {
        const PaceAction a = decide(bytes);
        perform(path, bytes, a);
        return a;
    }

    /// The decision alone (the pile updated, nothing performed): what the writer would do after a save of
    /// `bytes`.  Exposed for the tests' fake clock.
    PaceAction decide(uint64_t bytes) {
        if (o_.cap_bytes == 0) return PaceAction::none;
        dirty_ += bytes;
        const double now = o_.now();
        if (dirty_ >= o_.cap_bytes) {
            dirty_ = 0;
            last_kick_ = now;
            return PaceAction::wait;
        }
        if (now - last_kick_ >= o_.min_kick_s) {
            last_kick_ = now;
            return PaceAction::kick;
        }
        return PaceAction::none;
    }

    void perform(const std::string& path, uint64_t bytes, PaceAction a) {
        if (a != PaceAction::none && o_.sync) o_.sync(path, bytes, a == PaceAction::wait);
    }

    uint64_t dirty() const { return dirty_; }
    uint64_t caps() const { return o_.cap_bytes; }

private:
    void init() {
        if (!o_.now) {
            o_.now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        }
        if (!o_.sync) o_.sync = [](const std::string& p, uint64_t, bool blocking) { return pacer_sync_file(p, blocking); };
    }

    Options o_;
    uint64_t dirty_ = 0;
    double last_kick_ = -1e9;
};

}  // namespace strata::core