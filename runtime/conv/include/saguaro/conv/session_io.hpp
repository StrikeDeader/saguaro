// runtime/conv/include/saguaro/conv/session_io.hpp - the session folder's threads: one writer, a few readers (QFN's
// SessionDir writer and fetch pool, engines/qfn/src/core/session_dir.cpp), and one that flushes the written files to the
// disk itself.  The sched thread never waits for the disk:
// it queues a file, hands over the card bytes in pieces (feed) and learns the end (Save::state, Fetch::state).
//
// A Save writes from the record's own host memory: whoever changes or frees that memory first calls stop(), which
// returns once the writer has let go of it (QFN's claim).
#pragma once

#include "saguaro/conv/session_log.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace saguaro::conv {

enum class IoState : uint8_t { queued, running, done, failed, stopped };

// A file's piece: bytes of its own, host memory that stays put, or card memory (dev >= 0).
struct Piece {
    std::vector<uint8_t> own;
    const void* src = nullptr;
    int dev = -1;
    size_t n = 0;
};

// A save into a growing file (session_log.hpp).  The Save's pieces are the arrays' bytes from `skip` on, array by array.
struct LogPlan {
    struct Array {
        uint64_t a = 0, b = 0, size = 0;
        uint64_t skip = 0;           // unchanged since `base`: that commit's chunks (up to a chunk's end)
        uint64_t claim = 0;          // verify: read all the same, and compared up to here
    };
    std::vector<uint8_t> head;       // the commit record before its table
    std::vector<Array> arrays;
    uint64_t base = 0;               // the commit of Save::old this goes on from (its hash; 0: none)
    bool append = false;             // onto that file; false: a new one, the skipped chunks copied
    // the writer's answer
    bool stale = false;              // the file is not at `base`: the whole conversation is needed
    LogCommit done;                  // (without its record)
    uint64_t bad = 0, checked = 0;   // chunks under `claim`: those that differ, all of them
};

struct Save {
    std::string path, old;           // `old`: the file this one replaces ("" or == path: none)
    std::vector<Piece> pieces;       // file order
    uint64_t bytes = 0;
    std::atomic<uint64_t> written{0};   // of `bytes`, gone through
    uint64_t wrote = 0;              // what went to the disk
    std::unique_ptr<LogPlan> log;    // null: a whole file
    std::atomic<IoState> state{IoState::queued};
    std::string err;                 // read once state is failed
    // SessionIo's own
    std::atomic<bool> stop{false};
    std::deque<std::vector<uint8_t>> fed;   // the card bytes, file order (under SessionIo's lock)
    size_t fed_bytes = 0, piece = 0, at = 0;   // ... and the sched thread's place in them
};

struct Fetch {
    std::function<bool(std::string& err)> read;   // on a reader thread; touches only what it owns
    uint64_t bytes = 0;
    double ms = 0;                                // the read's own time (without the queue)
    std::atomic<IoState> state{IoState::queued};
    std::string err;
};

class SessionIo {
public:
    using CardCopy = std::function<bool(void* dst, const void* src, int dev, size_t n)>;
    // `tap`: tests - called on the io threads before each block written and each file read
    // `start`: called first on each io thread (it inherits the CPUs of the thread that asked)
    SessionIo(CardCopy copy, int readers, std::function<void(bool write)> tap = {}, std::function<void()> start = {});
    ~SessionIo();   // queued work is dropped, running work stopped
    void on_change(std::function<void()> f);   // called on the io threads: a job ended, or the writer wants card bytes

    void save(std::shared_ptr<Save> s);
    void fetch(std::shared_ptr<Fetch> f);
    // The sched thread: up to `budget` card bytes to the save under way. The bytes handed over.
    size_t feed(size_t budget);
    // The save ends here if it has not ended yet, and the writer no longer reads its pieces.
    void stop(Save& s);
    void wait_change(double seconds);   // until a job ends or the writer wants bytes
    uint64_t owed() const;              // the bytes queued saves still have to write
    bool writing() const;
    std::function<void()> flush_tap_;   // tests: before each flush (set before the first save)
    double rate() const { return rate_.load(); }   // the disk's measured bytes a second (0: not yet)

private:
    void writer();
    void reader();
    void flusher();
    struct Place {                      // the writer's place in a Save's pieces
        size_t piece = 0, at = 0;
        std::vector<uint8_t> cur;       // the card bytes being written
        size_t cur_at = 0;
    };
    size_t next(Save& s, Place& w, size_t most, const uint8_t*& p);   // the next bytes in one piece; 0: the end, or stop
    void run(Save& s);
    bool whole(Save& s, const std::string& tmp, double& busy_s);
    bool grown(Save& s, const std::string& tmp, double& busy_s);
    void tell();

    CardCopy copy_;
    std::function<void(bool)> tap_;
    std::function<void()> start_;
    int readers_n_;
    std::mutex call_mu_;                // held through a call of on_change_: its owner may go once it is unset
    std::function<void()> on_change_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool end_ = false;
    std::deque<std::shared_ptr<Save>> saves_;   // the front one is being written
    std::deque<std::shared_ptr<Fetch>> fetches_;
    std::vector<std::vector<uint8_t>> spare_;   // the card pieces' buffers, used again
    std::atomic<double> rate_{0};
    struct Flush {
        std::string path, old;   // `old`: the file it replaces, deleted once `path` is on the disk ("": none)
    };
    std::deque<Flush> flushes_;
    bool end_flush_ = false;
    std::thread writer_, flusher_;
    std::vector<std::thread> readers_;
};

// QFN's exit_save_budget_s (session_dir.hpp): how long the exit may write.
inline double exit_save_budget_s(uint64_t bytes, double rate) {
    const double s = (double) bytes / (rate > 0 ? rate : 100e6) * 1.5 + 5.0;
    return s < 10.0 ? 10.0 : s > 600.0 ? 600.0 : s;
}

}  // namespace saguaro::conv
