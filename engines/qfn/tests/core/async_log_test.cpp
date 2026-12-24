// The engine's async log (include/saguaro_qfn/core/async_log.hpp - qe2 idea 9, QEngine's QE_LOG_ASYNC and its issue #32:
// a rate-limited journal stalled a tee and the stall ended the process at a slot hand-off).  Two halves, CPU, no
// device: the bounded line queue on its own (order, the cut of an over-long line, drop-oldest with its count), then
// the whole --serve path with a pipe standing in for the journal - fd 2 through the pipe into the queue, the two
// threads carrying it to the real stderr, a reader that stalls (the pipe nobody reads) costing the engine dropped
// lines instead of a stalled step, the drops said once, the lines' order kept, and the exit paths' bounded flush.
// POSIX only for the second half (pipe/dup2/poll); the queue itself is pinned everywhere.
#include "saguaro_qfn/core/async_log.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <poll.h>
#include <unistd.h>
#endif

namespace {

int failures = 0;
/// Where check() writes.  fd 2 until the install phase below turns fd 2 into the pipe under test - a failure found
/// then would otherwise be captured by the very log it is about, and lost when the test's pipe end closes.
int report_fd = 2;
void check(bool ok, const char* what) {
    if (!ok) {
        char msg[256];
        const int n = std::snprintf(msg, sizeof msg, "FAIL: %s\n", what);
        if (n > 0) strata::core::detail::log_write_all(report_fd, msg, (size_t) n);
        ++failures;
    }
}

using strata::core::LogQueue;

constexpr int kLine = 100;            // the producers' line length
constexpr int kPer = 1000;            // 3 x 1000 of them: 300 KiB past the queue's 1024 slots and the 64 KiB pipe
constexpr const char* kDropped = "saguaro log: dropped";   // the writer's one line per burst of drops

void make_line(char* out, char tag, int n) {
    int len = std::snprintf(out, (size_t) kLine, "%c %05d ", tag, n);
    while (len < kLine - 1) out[len++] = '.';
    out[len] = '\n';
    out[kLine] = '\0';
}

struct Rec {
    char tag = 0;
    int n = 0;
};

/// "A 00007 ....\n" -> {'A', 7}; anything else (the drop summary, a partial line) is not one of ours.
bool parse_rec(const std::string& s, Rec& r) {
    if (s.size() < 8 || s[1] != ' ') return false;
    char* end = nullptr;
    const long v = std::strtol(s.c_str() + 2, &end, 10);
    if (end == s.c_str() + 2 || *end != ' ') return false;
    r.tag = s[0];
    r.n = (int) v;
    return true;
}

std::vector<std::string> split_lines(const std::string& cap) {
    std::vector<std::string> out;
    size_t from = 0, nl;
    while ((nl = cap.find('\n', from)) != std::string::npos) {
        out.emplace_back(cap.data() + from, nl - from);
        from = nl + 1;
    }
    return out;
}

void queue_checks() {
    // whole lines, in order; a line with no newline of its own gets one
    {
        LogQueue q;
        check(q.size() == 0, "a new queue is empty");
        char out[LogQueue::kLineBytes];
        check(q.pop(out) == 0, "popping an empty queue says nothing came");
        q.push("one\n", 4);
        q.push("two", 3);
        check(q.size() == 2, "two lines in");
        int n = q.pop(out);
        check(n == 4 && std::memcmp(out, "one\n", 4) == 0, "the oldest line comes first");
        n = q.pop(out);
        check(n == 4 && std::memcmp(out, "two\n", 4) == 0, "the missing newline is added");
        check(q.pop(out) == 0, "and the queue is empty again");
        check(q.stats().pushed == 2 && q.stats().popped == 2, "the figures count both");
    }
    // a line longer than its slot is cut to it, marked, and counted
    {
        LogQueue q;
        const std::string big((size_t) LogQueue::kLineBytes * 2, 'x');
        q.push(big.data(), big.size());
        char out[LogQueue::kLineBytes];
        const int n = q.pop(out);
        check(n == LogQueue::kLineBytes - 1, "the cut line fills its slot");
        check(out[n - 2] == '~' && out[n - 1] == '\n', "the cut is marked and the line still ends");
        check(q.stats().truncated == 1, "the cut counted");
        check(q.stats().dropped == 0, "and a cut is not a drop");
    }
    // full: the oldest line goes, the count says so, the push never waits, and what is left keeps its order
    {
        LogQueue q;
        for (int i = 0; i < LogQueue::kSlots + 10; ++i) {
            char line[64];
            const int n = std::snprintf(line, sizeof line, "line %d\n", i);
            q.push(line, (size_t) n);
        }
        check(q.size() == LogQueue::kSlots, "the queue holds exactly its slots");
        check(q.drops() == 10, "the ten oldest went");
        char out[LogQueue::kLineBytes];
        const int n = q.pop(out);
        check(n == 8 && std::memcmp(out, "line 10\n", 8) == 0, "what is left starts at the first kept line");
        int drained = 0;
        while (q.pop(out) > 0) ++drained;
        check(drained == LogQueue::kSlots - 1, "and the rest drains, in order");
        check(q.stats().dropped == 10, "the count does not move while draining");
    }
    // the wrap: a queue pushed three rounds over keeps dropping and the slots come back round
    {
        LogQueue q;
        for (int i = 0; i < LogQueue::kSlots * 3; ++i) {
            char line[64];
            const int n = std::snprintf(line, sizeof line, "line %d\n", i);
            q.push(line, (size_t) n);
        }
        check(q.size() == LogQueue::kSlots, "three rounds fill it once");
        check(q.drops() == (uint64_t) LogQueue::kSlots * 2, "and drop twice over");
        char out[LogQueue::kLineBytes];
        const int n = q.pop(out);
        check(n == 10 && std::memcmp(out, "line 2048\n", 10) == 0, "the survivor is the 2049th line");
    }
}

#if !defined(_WIN32)

void install_checks() {
    // SAGUARO_LOG_ASYNC=0 leaves the synchronous stderr exactly as it was
    setenv("SAGUARO_LOG_ASYNC", "0", 1);
    check(!strata::core::async_log_install(), "SAGUARO_LOG_ASYNC=0 does not install");
    check(strata::core::async_log_real_fd().load() == 2, "and fd 2 is still the engine's own stderr");

    // the real path: a pipe stands in for the journal, fd 2 goes through it, the queue and the two threads carry it
    int tp[2];
    check(pipe(tp) == 0, "the test's pipe");
    const int saved = dup(2);
    check(saved >= 0, "the engine's stderr saved");
    report_fd = saved;   // this test's own findings go past the log under test from here on
    check(dup2(tp[1], 2) == 2, "fd 2 is the pipe the journal would be");
    setenv("SAGUARO_LOG_ASYNC", "1", 1);
    check(strata::core::async_log_install(), "SAGUARO_LOG_ASYNC=1 installs");
    check(strata::core::async_log_stats().installed, "and says so");
    check(strata::core::async_log_real_fd().load() != 2, "the real stderr now lives behind another fd");

    // the reader: stalled until the stall phase is over, then it reads whatever the writer puts out
    std::atomic<bool> go{false}, stop{false};
    std::string cap;
    std::thread reader([&] {
        while (!stop.load()) {
            if (!go.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                continue;
            }
            struct pollfd p;
            p.fd = tp[0];
            p.events = POLLIN;
            p.revents = 0;
            if (poll(&p, 1, 100) <= 0) continue;
            char buf[65536];
            const ssize_t n = read(tp[0], buf, sizeof buf);
            if (n > 0) {
                cap.append(buf, (size_t) n);
            } else if (n < 0) {
                break;
            }
        }
    });

    // a stalled reader: three writers in lockstep put 3000 lines past the queue and none of them waits
    std::atomic<int> done{0};
    std::atomic<bool> write_failed{false};
    auto produce = [&](char tag) {
        char line[kLine + 1];
        for (int i = 0; i < kPer; ++i) {
            make_line(line, tag, i);
            size_t sent = 0;
            while (sent < (size_t) kLine) {
                const ssize_t w = write(2, line + sent, (size_t) kLine - sent);
                if (w <= 0) {
                    write_failed.store(true);
                    return;
                }
                sent += (size_t) w;
            }
            done.fetch_add(1);
            // the three keep step together (so the survivors mix): wait for all three of this round to be in
            while (done.load() < 3 * (i + 1) && !write_failed.load()) std::this_thread::yield();
        }
    };
    const auto t0 = std::chrono::steady_clock::now();
    std::thread a(produce, 'A'), b(produce, 'B'), c(produce, 'C');
    a.join();
    b.join();
    c.join();
    const int64_t ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    check(!write_failed.load(), "every line reached fd 2");
    check(ms < 5000, "a stalled log reader costs the engine no waiting step");
    check(strata::core::async_log_stats().dropped > 0, "the queue full behind a stalled reader drops the oldest");

    // the reader starts: the backlog goes out, then one writer's 200 lines arrive whole and in order.  The wait is
    // for the drain to have put every line it owes into the queue AND the queue to be empty - an empty queue with
    // the drain still owing lines would let the ordered phase's lines be dropped behind them.
    go.store(true);
    for (int i = 0; i < 500; ++i) {
        const strata::core::InstallStats s = strata::core::async_log_stats();
        if (s.pushed >= 3 * (uint64_t) kPer && s.queued == 0) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    check(strata::core::async_log_stats().queued == 0, "once the reader reads, the backlog drains");
    bool ordered_written = true;
    {
        char line[kLine + 1];
        for (int i = 0; i < 200; ++i) {
            make_line(line, 'Z', i);
            if (write(2, line, (size_t) kLine) != kLine) ordered_written = false;
        }
    }
    check(ordered_written, "the ordered phase's lines reached fd 2");

    // the exit paths: bounded, and the lines behind them are out
    const auto t1 = std::chrono::steady_clock::now();
    strata::core::async_log_flush(5000);
    const int64_t flushed =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t1).count();
    check(flushed < 5000, "the flush is bounded by its deadline");
    const uint64_t final_dropped = strata::core::async_log_stats().dropped;
    stop.store(true);
    reader.join();
    // the reader stopped on a poll timeout: whatever the writer left in the pipe is read here, alone
    for (int idle = 0; idle < 3;) {
        struct pollfd p;
        p.fd = tp[0];
        p.events = POLLIN;
        p.revents = 0;
        if (poll(&p, 1, 100) <= 0) {
            ++idle;
            continue;
        }
        char buf[65536];
        const ssize_t n = read(tp[0], buf, sizeof buf);
        if (n > 0) {
            cap.append(buf, (size_t) n);
            idle = 0;
        } else {
            break;
        }
    }

    // what the journal would have seen
    std::vector<Rec> mixed[3], whole;
    int summaries = 0;
    uint64_t last_reported = 0;
    for (const std::string& ln : split_lines(cap)) {
        if (ln.rfind(kDropped, 0) == 0) {
            ++summaries;
            char* end = nullptr;
            const unsigned long long v = std::strtoull(ln.c_str() + 21, &end, 10);
            if (end != ln.c_str() + 21) last_reported = v;
            continue;
        }
        Rec r;
        if (!parse_rec(ln, r)) continue;
        if (r.tag == 'Z') {
            whole.push_back(r);
        } else if (r.tag >= 'A' && r.tag <= 'C') {
            mixed[r.tag - 'A'].push_back(r);
        }
    }
    check(summaries >= 1, "the drops are said once");
    check(last_reported == final_dropped, "and the figure said is the queue's own");
    for (int t = 0; t < 3; ++t) {
        char what[80];
        std::snprintf(what, sizeof what, "the %d stalled writer's lines came through", t);
        check(!mixed[t].empty(), what);
        bool ascending = true;
        for (size_t i = 1; i < mixed[t].size(); ++i)
            if (mixed[t][i].n <= mixed[t][i - 1].n) ascending = false;
        std::snprintf(what, sizeof what, "the %d stalled writer's survivors keep their order", t);
        check(ascending, what);
    }
    check(whole.size() == 200, "the ordered phase's 200 lines all came through");
    bool whole_order = !whole.empty();
    for (size_t i = 0; i < whole.size() && whole_order; ++i)
        if (whole[i].n != (int) i) whole_order = false;
    check(whole_order, "in order, none cut and none dropped");
    const uint64_t arrived = mixed[0].size() + mixed[1].size() + mixed[2].size() + whole.size();
    check(strata::core::async_log_stats().written == arrived, "the writer's figure is what the journal saw");

    // fd 2 back to what it was, the test's pipe closed
    check(dup2(saved, 2) == 2, "fd 2 restored");
    report_fd = 2;
    close(saved);
    close(tp[0]);
    close(tp[1]);
}

#endif

}  // namespace

int main() {
    queue_checks();
#if !defined(_WIN32)
    install_checks();
#else
    std::printf("async_log_test: the pipe path is POSIX only; the queue is pinned above\n");
#endif
    if (failures != 0) return EXIT_FAILURE;
    std::printf("async_log_test: ok\n");
    return EXIT_SUCCESS;
}