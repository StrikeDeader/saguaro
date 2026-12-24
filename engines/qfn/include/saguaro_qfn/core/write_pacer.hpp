// include/saguaro_qfn/core/write_pacer.hpp - PLAN-disk-stall-writes (issue #16) item 3: the session folder's save
// writes are paced so unwritten (dirty) data cannot pile up past what the disk takes.  The saves fill the page
// cache faster than a slow disk writes it out, and then small synchronous writes by the server to the same
// filesystem block - the server's log mid-answer, the savings count before a `done` event.  The folder's writer
// (session_dir.cpp's writer thread - never a request's thread) acts after each save write:
//   - kick: start writeback of the file now without waiting (Linux sync_file_range SYNC_FILE_RANGE_WRITE), so
//     the cache drains at the disk's pace instead of piling up until the kernel's dirty limits;
//   - wait: the bytes written since the last wait reached the cap - the writer blocks until every file written
//     since then is on the disk (sync_file_range WAIT_BEFORE|WRITE|WAIT_AFTER; fsync elsewhere) before its next
//     job.  On a disk that keeps up the kicks have already written it and the wait returns at once.
// Header-only; write_pacer_test pins the decisions on a fake clock and the wiring through SessionDir.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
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
/// the file's dirty pages to be on the disk.  Linux: sync_file_range.  Other POSIX: fsync for the wait,
/// Windows: FlushFileBuffers; a kick is a no-op on both (no non-blocking knob - the cap's wait drains the pile).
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
    if (!blocking) return true;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    const int rc = ::fsync(fd);   // (no Linux sync_file_range here: fsync covers data and metadata)
    ::close(fd);
    return rc == 0;
#endif
}

/// The writer's pace: after each save write, `after_write` says what the writer thread does next and does it
/// (through `sync` - the platform's, or a test's).  Pure logic on the caller's clock: the tests run it on a fake
/// one.  One thread touches it (the folder's writer), so it carries no lock of its own.
class WritePacer {
public:
    struct Options {
        uint64_t cap_bytes = 0;        ///< bytes written since the last wait that make the writer wait (0: off)
        double min_kick_s = 0.0;       ///< at most one kick this often (0: after every write)
        std::function<double()> now;   ///< the clock, in seconds (unset: steady_clock)
        std::function<bool(const std::string&, uint64_t, bool)> sync;   ///< (path, bytes, blocking; unset: the platform's)
    };

    WritePacer() = default;
    explicit WritePacer(Options o) : o_(std::move(o)) { init(); }

    void configure(Options o) {
        o_ = std::move(o);
        init();
    }

    /// After a save of `bytes` landed at `path`: the action, performed.  A kick starts that file's writeback; a
    /// wait syncs every file written since the last wait (the pile is theirs, not only this one's) and resets it.
    PaceAction after_write(const std::string& path, uint64_t bytes) {
        const PaceAction a = decide(path, bytes);
        if (a == PaceAction::kick) {
            o_.sync(path, bytes, false);
        } else if (a == PaceAction::wait) {
            for (const auto& f : since_wait_) o_.sync(f.first, f.second, true);
            since_wait_.clear();
        }
        return a;
    }

    /// The decision alone (the pile and the files since the last wait updated, nothing performed).
    PaceAction decide(const std::string& path, uint64_t bytes) {
        if (o_.cap_bytes == 0) return PaceAction::none;
        dirty_ += bytes;
        auto it = std::find_if(since_wait_.begin(), since_wait_.end(), [&](const auto& f) { return f.first == path; });
        if (it == since_wait_.end()) since_wait_.emplace_back(path, bytes);
        else it->second += bytes;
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

    uint64_t dirty() const { return dirty_; }
    size_t files_since_wait() const { return since_wait_.size(); }
    uint64_t caps() const { return o_.cap_bytes; }

private:
    void init() {
        if (!o_.now) {
            o_.now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        }
        if (!o_.sync) o_.sync = [](const std::string& p, uint64_t, bool blocking) { return pacer_sync_file(p, blocking); };
        dirty_ = 0;
        since_wait_.clear();
    }

    Options o_;
    uint64_t dirty_ = 0;
    double last_kick_ = -1e9;
    std::vector<std::pair<std::string, uint64_t>> since_wait_;   // (the files written since the last wait)
};

}  // namespace strata::core