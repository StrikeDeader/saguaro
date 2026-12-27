// runtime/sched/include/saguaro/sched/watchdog.hpp - issue #29 for the model host: an engine whose work stops moving
// ends itself, so that the server starts it again.  WatchdogState is saguaro-qfn's (engines/qfn/include/saguaro_qfn/
// core/progress.hpp), its thread generate.cpp's: SAGUARO_WATCHDOG_S (60; 0: off) without progress, up to
// SAGUARO_WATCHDOG_IO_S (10 x that) while the drive is still read (#1407).
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>

namespace saguaro::sched {

struct WatchdogSample {
    int64_t now_ms = 0;
    uint64_t beats = 0;       // finished work: a step, a read's part, a turn of the loop
    bool busy = false;        // work is under way
    uint64_t activity = 0;    // major faults + MiB read (0: unknown)
    uint64_t d_threads = 0;   // threads in state D, almost always a disk wait
    int64_t allow_until_ms = 0;   // a long call that says nothing of itself may take until then
};

enum class WatchdogVerdict { Keep, NoteSlow, Fire };

struct WatchdogState {
    uint64_t last_beats = 0, activity = 0;
    int64_t beat_ms = 0, active_ms = 0, last_ms = 0, away_ms = 0;   // away_ms: the time nobody sampled, since the last beat
    bool noted = false;

    WatchdogVerdict tick(const WatchdogSample& s, int64_t limit_ms, int64_t io_limit_ms);
};

int64_t steady_ms();
uint64_t file_activity();
uint64_t disk_wait_threads();

// Samples on its own thread, from construction to destruction.  `fire` is called once.
class Watchdog {
public:
    struct Config {
        int64_t limit_ms = 0, io_limit_ms = 0;
        std::function<uint64_t()> beats;
        std::function<bool()> busy;
        std::function<int64_t()> allow_until_ms;
        std::function<void()> fire;
    };
    explicit Watchdog(Config c);
    ~Watchdog();
    Watchdog(const Watchdog&) = delete;
    Watchdog& operator=(const Watchdog&) = delete;

private:
    void run();
    Config c_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool quit_ = false;
    std::thread thr_;
};

}  // namespace saguaro::sched
