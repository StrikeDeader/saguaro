// include/saguaro/program/exit_save.hpp - the exit save's estimate and budget, one implementation for every engine
// (GLM src/program/generate.cpp, MiniMax src/mm3/mm3_main.cpp, Hy4 src/hy4/hy4_main.cpp, Inkling src/ik2/ik2_main.cu,
// Ling src/ling/ling_main.cu), beside restore.hpp (the read side).
//
// QFN's design, ported (engines/qfn/src/program/generate.cpp at QUIT, session_dir.hpp exit_save_budget_s): the engine
// sums what is left to write, times it by this run's measured write rate (an assumed 100 MB/s before any write), +50 %,
// +5 s, in 10-600 s, prints `INFO exit_save_s=<s> exit_save_bytes=<n>` through the protocol writer (PLAN-p1-
// stdout-swap: the protocol fd, fd 1 before the swap) - the server (serve/server.py close()) waits that long
// instead of its fixed SAGUARO_ENGINE_QUIT_S - and stops starting new writes past the deadline (what is
// on disk stays what the last save left).  SAGUARO_EXIT_SAVE_S=<seconds> pins the budget (QFN's --session-dir-exit-s).
// A save is written under <name>.tmp and renamed when whole; remove_stale_tmp() deletes the .tmp an interrupted save
// left, at the next start.
//
// Host-only (no GPU, no model): tests/exit_save_test.cpp.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "saguaro/platform/protocol_out.hpp"   // (PLAN-p1-stdout-swap: the INFO line is a protocol line)

namespace maya::exit_save {

constexpr double kAssumedRate = 100e6, kMinS = 10.0, kMaxS = 600.0;

/// The budget for `bytes` at `rate` bytes/s (0: none measured - kAssumedRate, a slow SATA disk's): half again the
/// plain write time plus 5 s, in [kMinS, kMaxS].  QFN's exit_save_budget_s, the same numbers.
inline double budget_s(uint64_t bytes, double rate) {
    const double r = rate > 0.0 ? rate : kAssumedRate;
    const double s = (double) bytes / r * 1.5 + 5.0;
    return s < kMinS ? kMinS : s > kMaxS ? kMaxS : s;
}

/// This run's write rate: every save to the folder notes its bytes and seconds.
class Rate {
public:
    void note(uint64_t bytes, double seconds) {
        if (bytes == 0 || !(seconds > 0.0)) return;
        bytes_.fetch_add(bytes, std::memory_order_relaxed);
        us_.fetch_add((uint64_t) (seconds * 1e6) + 1, std::memory_order_relaxed);
    }
    /// bytes/s measured so far, 0 when nothing was written (budget_s then assumes kAssumedRate)
    double rate() const {
        const uint64_t us = us_.load(std::memory_order_relaxed);
        return us ? (double) bytes_.load(std::memory_order_relaxed) / ((double) us / 1e6) : 0.0;
    }
private:
    std::atomic<uint64_t> bytes_{0}, us_{0};
};

inline Rate& rate() {
    static Rate r;
    return r;
}

/// Times one write into rate(): `Timed t; ...write...; t.done(bytes);`
class Timed {
public:
    void done(uint64_t bytes) const {
        rate().note(bytes, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count());
    }
private:
    std::chrono::steady_clock::time_point t0_ = std::chrono::steady_clock::now();
};

/// SAGUARO_EXIT_SAVE_S: seconds (> 0) pins the budget; unset, "auto", empty or anything else: -1 (estimated).
inline double override_s(const char* v) {
    if (v == nullptr || *v == '\0') return -1.0;
    char* end = nullptr;
    const double s = std::strtod(v, &end);
    return (end != v && *end == '\0' && s > 0.0) ? s : -1.0;
}

/// The exit save under way: made at QUIT with what is left to write; says the budget (the INFO line for the server
/// - through the protocol writer, PLAN-p1-stdout-swap: it is a protocol line, and `say` says whether this run has
/// a server to tell - one stderr line for the log); time_left() says whether another write may start.
class Exit {
public:
    Exit(const char* engine, uint64_t bytes, size_t conversations, bool say = true, FILE* log = stderr,
         double pinned_s = override_s(std::getenv("SAGUARO_EXIT_SAVE_S")))
        : engine_(engine), bytes_(bytes), log_(log) {
        const double r = rate().rate();
        budget_ = pinned_s > 0.0 ? pinned_s : budget_s(bytes, r);
        deadline_ = t0_ + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                              std::chrono::duration<double>(budget_));
        if (say)
            maya::platform::protocol_printf("INFO exit_save_s=%.1f exit_save_bytes=%llu\n", budget_,
                                            (unsigned long long) bytes);
        if (log)
            std::fprintf(log, "%s: exit save: %zu conversation(s), about %llu MiB to write at %.0f MB/s (%s) = %.0f s "
                              "(%s)\n",
                         engine, conversations, (unsigned long long) (bytes >> 20), (r > 0.0 ? r : kAssumedRate) / 1e6,
                         r > 0.0 ? "measured this run" : "assumed: nothing written yet", budget_,
                         pinned_s > 0.0 ? "SAGUARO_EXIT_SAVE_S" : "auto");
    }
    double budget() const { return budget_; }
    bool time_left() const { return std::chrono::steady_clock::now() < deadline_; }
    /// one conversation left unwritten because the budget ran out
    void skipped() { ++skipped_; }
    /// the closing log line
    void finish(size_t written) const {
        if (!log_) return;
        const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
        if (skipped_)
            std::fprintf(log_, "%s: exit save stopped after %.1f s (budget %.0f s): %zu written, %zu left as their last "
                               "save left them\n", engine_, took, budget_, written, skipped_);
        else
            std::fprintf(log_, "%s: exit save done in %.1f s (estimate %.0f s for about %llu MiB): %zu written\n",
                         engine_, took, budget_, (unsigned long long) (bytes_ >> 20), written);
        std::fflush(log_);
    }
private:
    const char* engine_;
    uint64_t bytes_;
    FILE* log_;
    double budget_ = 0.0;
    size_t skipped_ = 0;
    std::chrono::steady_clock::time_point t0_ = std::chrono::steady_clock::now(), deadline_;
};

/// The .tmp files an interrupted save left in `dir` (regular files whose name ends in ".tmp"), removed; how many.
inline size_t remove_stale_tmp(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    size_t n = 0;
    if (dir.empty() || !fs::is_directory(dir, ec)) return 0;
    std::vector<fs::path> stale;   // (collected first: no removal under the iterator)
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string fn = it->path().filename().string();
        std::error_code e2;
        if (fn.size() > 4 && fn.compare(fn.size() - 4, 4, ".tmp") == 0 && it->is_regular_file(e2))
            stale.push_back(it->path());
    }
    for (const auto& p : stale)
        if (fs::remove(p, ec)) ++n;
    return n;
}

}  // namespace maya::exit_save
