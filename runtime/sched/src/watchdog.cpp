#include "saguaro/sched/watchdog.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#elif defined(__APPLE__)
#include <sys/resource.h>
#endif

namespace saguaro::sched {

WatchdogVerdict WatchdogState::tick(const WatchdogSample& s, int64_t limit_ms, int64_t io_limit_ms) {
    // no sample for much longer than their pace (a second): the machine slept (macOS's steady clock goes on) or stood still
    // for this thread too - that time says nothing about the work
    if (const int64_t gap = s.now_ms - std::exchange(last_ms, s.now_ms); gap > 10000 && gap < s.now_ms) beat_ms += gap, active_ms += gap, away_ms += gap;
    if (!s.busy || s.beats != last_beats) {
        last_beats = s.beats;
        beat_ms = active_ms = s.now_ms;
        away_ms = 0;
        activity = s.activity;
        noted = false;
        return WatchdogVerdict::Keep;
    }
    // 16 faults + MiB in a second: busy; a thread in D with bytes moving: a slow drive; with none moving: a hang
    if (s.activity >= activity + 16 || (s.d_threads > 0 && s.activity > activity)) active_ms = s.now_ms;
    activity = s.activity;
    if (s.now_ms - beat_ms < limit_ms) return WatchdogVerdict::Keep;
    if (io_limit_ms > limit_ms && s.now_ms - beat_ms < io_limit_ms && s.now_ms - active_ms < 10000) {
        if (noted) return WatchdogVerdict::Keep;
        noted = true;
        return WatchdogVerdict::NoteSlow;
    }
    if (s.now_ms < s.allow_until_ms + away_ms) return WatchdogVerdict::Keep;
    return WatchdogVerdict::Fire;
}

int64_t steady_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// (host_telemetry.cpp's file_tier_activity)
uint64_t file_activity() {
    uint64_t total = 0;
#if defined(__linux__)
    if (std::ifstream f("/proc/self/stat"); f) {
        std::string line;
        std::getline(f, line);
        unsigned long long majflt = 0;
        const size_t p = line.rfind(')');
        if (p != std::string::npos && p + 2 < line.size() &&
            std::sscanf(line.c_str() + p + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %llu", &majflt) == 1)
            total += majflt;
    }
    std::ifstream io("/proc/self/io");
    for (std::string line; std::getline(io, line);) {
        unsigned long long v = 0;
        if (std::sscanf(line.c_str(), "read_bytes: %llu", &v) == 1) total += v >> 20;
    }
#elif defined(_WIN32)
    IO_COUNTERS io{};
    if (GetProcessIoCounters(GetCurrentProcess(), &io)) total += io.ReadTransferCount >> 20;
    PROCESS_MEMORY_COUNTERS pmc{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) total += pmc.PageFaultCount >> 3;
#elif defined(__APPLE__)
    rusage u{};
    if (getrusage(RUSAGE_SELF, &u) == 0) total += (uint64_t) u.ru_majflt + (uint64_t) u.ru_inblock;
#endif
    return total;
}

uint64_t disk_wait_threads() {
    uint64_t waiting = 0;
#if defined(__linux__)
    std::error_code ec;
    for (std::filesystem::directory_iterator it("/proc/self/task", ec), end; !ec && it != end; it.increment(ec)) {
        std::ifstream st(it->path() / "stat");
        std::string line;
        std::getline(st, line);
        const size_t p = line.rfind(')');
        waiting += p != std::string::npos && p + 2 < line.size() && line[p + 2] == 'D';
    }
#endif
    return waiting;
}

Watchdog::Watchdog(Config c) : c_(std::move(c)), thr_([this] { run(); }) {}

Watchdog::~Watchdog() {
    {
        std::lock_guard lk(mu_);
        quit_ = true;
    }
    cv_.notify_all();
    thr_.join();
}

void Watchdog::run() {
    const auto sample = [this] {
        WatchdogSample s;
        s.now_ms = steady_ms();
        s.beats = c_.beats();
        s.busy = c_.busy();
        s.allow_until_ms = c_.allow_until_ms();
        if (s.busy) s.activity = file_activity(), s.d_threads = disk_wait_threads();
        return s;
    };
    const auto every = std::chrono::milliseconds(std::clamp<int64_t>(c_.limit_ms / 5, 1, 1000));
    WatchdogState st;
    st.tick(sample(), c_.limit_ms, c_.io_limit_ms);
    std::unique_lock lk(mu_);
    while (!cv_.wait_for(lk, every, [this] { return quit_; })) {
        const WatchdogVerdict v = st.tick(sample(), c_.limit_ms, c_.io_limit_ms);
        if (v == WatchdogVerdict::NoteSlow)
            std::fprintf(stderr, "[host] no step finished for %lld s, but the drive is still being read (slow storage or low RAM): "
                                 "waiting up to %lld s in all (SAGUARO_WATCHDOG_IO_S)\n",
                         (long long) (c_.limit_ms / 1000), (long long) (c_.io_limit_ms / 1000));
        if (v != WatchdogVerdict::Fire) continue;
        lk.unlock();
        c_.fire();
        return;
    }
}

}  // namespace saguaro::sched
