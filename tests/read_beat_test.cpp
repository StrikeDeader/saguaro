// tests/read_beat_test.cpp - PLAN-pa10 (parity item 10): the shared read beat (include/saguaro/program/read_beat.hpp)
// the six non-QFN engines print from inside their chunk loops.  Host only - no GPU, no model: the beats' format
// (the line serve/server.py parses for QFN), the ~four-a-second rate limit per rid, the done= belt (never
// decreasing within a read, starting over on a new one) and the no-unit / unit shapes (pos0=-1 chunk=0 vs the
// chunk just finished).  The beats' stdout is captured through a pipe swapped onto fd 1.
#include "../include/saguaro/program/read_beat.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

static int g_fail = 0;
#define EXPECT(cond, msg, ...)                                                                   \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__);  \
            ++g_fail;                                                                            \
        }                                                                                        \
    } while (0)

namespace {

/// Redirects fd 1 onto a pipe while `fn` runs; -> the bytes it wrote (the beats' printf + fflush land there).
std::string capture(std::function<void()> fn) {
    std::fflush(stdout);
    int p[2];
    EXPECT(pipe(p) == 0, "the capture pipe");
    int saved = dup(1);
    dup2(p[1], 1);
    close(p[1]);
    fn();
    std::fflush(stdout);
    dup2(saved, 1);
    close(saved);
    std::string out;
    char buf[4096];
    ssize_t n;
    while ((n = read(p[0], buf, sizeof buf)) > 0) out.append(buf, (size_t) n);
    close(p[0]);
    return out;
}

std::vector<std::string> lines_of(const std::string& s) {
    std::vector<std::string> v;
    size_t p = 0;
    while (p < s.size()) {
        size_t e = s.find('\n', p);
        if (e == std::string::npos) e = s.size();
        if (e > p) v.push_back(s.substr(p, e - p));
        p = e + 1;
    }
    return v;
}

int field(const std::string& ln, const char* name) {
    const std::string k = std::string(name) + "=";
    size_t p = ln.find(k);
    if (p == std::string::npos) return -12345;
    p += k.size();
    size_t e = ln.find_first_of(" ", p);
    return std::atoi(ln.substr(p, e == std::string::npos ? e : e - p).c_str());
}

}  // namespace

static void test_format() {
    maya::program::ReadBeat b;
    const std::string out = capture([&] { b.beat(0, 1500, 4000, 1000, 2500.0); });
    const auto ls = lines_of(out);
    EXPECT(ls.size() == 1, "one beat, one line");
    if (ls.size() != 1) return;
    const std::string& ln = ls[0];
    EXPECT(ln.rfind("RHB ", 0) == 0, "the line is an RHB beat: %s", ln.c_str());
    EXPECT(field(ln, "rid") == 0, "rid= is the request's id on the wire (0 solo)");
    EXPECT(field(ln, "done") == 1500, "done= is the new tokens done");
    EXPECT(field(ln, "new") == 4000, "new= is the read's new tokens in total");
    EXPECT(field(ln, "reused") == 1000, "reused= is the base");
    EXPECT(field(ln, "ms") == 2500, "ms= is the read's own running time");
    EXPECT(field(ln, "stage_ms") == 0, "stage_ms= is 0 when nothing said (these engines stage before the read)");
    EXPECT(field(ln, "pos0") == -1 && field(ln, "chunk") == 0, "no unit named: pos0=-1 chunk=0 (QFN's shape)");
    EXPECT(ln.find("pass=0/0") != std::string::npos, "no unit: pass=0/0");
    EXPECT(ln.find("stage=read") != std::string::npos, "stage=read");
}

static void test_unit_named() {
    maya::program::ReadBeat b;
    const std::string out = capture([&] { b.beat(3, 2048, 8192, 0, 900.0, 0.0, 2048, 2048); });
    const auto ls = lines_of(out);
    EXPECT(ls.size() == 1, "one line");
    if (ls.size() != 1) return;
    EXPECT(field(ls[0], "pos0") == 2048 && field(ls[0], "chunk") == 2048, "the unit just finished is named");
    EXPECT(ls[0].find("pass=1/1") != std::string::npos, "a finished unit: pass=1/1");
    EXPECT(field(ls[0], "rid") == 3, "the rid rides the line (multi's routes)");
}

static void test_rate_limit_per_rid() {
    maya::program::ReadBeat b;
    const std::string out = capture([&] {
        b.beat(0, 100, 1000, 0, 100.0);
        b.beat(0, 200, 1000, 0, 150.0);   // (within 230 ms of the first: held back)
        b.beat(1, 50, 1000, 0, 160.0);    // (another rid: never held back by the first's gate)
        b.beat(0, 300, 1000, 0, 170.0);
    });
    const auto ls = lines_of(out);
    EXPECT(ls.size() == 2, "the same rid prints at most one line per 230 ms, another rid's is not held: %zu lines",
           ls.size());
    std::this_thread::sleep_for(std::chrono::milliseconds(240));
    const std::string out2 = capture([&] { b.beat(0, 400, 1000, 0, 500.0); });
    EXPECT(lines_of(out2).size() == 1, "past the 230 ms the same rid prints again");
}

static void test_belt() {
    maya::program::ReadBeat b;
    const std::string out = capture([&] {
        b.beat(0, 500, 1000, 0, 100.0);
        std::this_thread::sleep_for(std::chrono::milliseconds(240));
        b.beat(0, 300, 1000, 0, 340.0);   // (a figure back down - a progress callback repeating itself: belted)
        std::this_thread::sleep_for(std::chrono::milliseconds(240));
        b.beat(0, 300, 2000, 0, 580.0);   // (a new read - another `new`: the belt starts over)
    });
    const auto ls = lines_of(out);
    EXPECT(ls.size() == 3, "three beats printed");
    if (ls.size() == 3) {
        EXPECT(field(ls[0], "done") == 500, "the first beat: done=500");
        EXPECT(field(ls[1], "done") == 500, "a done that went back prints the belt (500, never 300)");
        EXPECT(field(ls[2], "done") == 300, "a new read (new=2000) starts the belt over: done=300");
    }
}

static void test_belt_per_rid() {   // (--parallel: two rids' reads interleaved never reset each other's belt)
    maya::program::ReadBeat b;
    const std::string out = capture([&] {
        b.beat(1, 500, 1000, 0, 100.0);
        b.beat(2, 50, 4000, 0, 100.0);
        std::this_thread::sleep_for(std::chrono::milliseconds(240));
        b.beat(1, 300, 1000, 0, 340.0);   // (rid 1 repeats an older figure after rid 2's beat: still belted)
    });
    const auto ls = lines_of(out);
    EXPECT(ls.size() == 3, "three beats printed");
    if (ls.size() == 3) EXPECT(field(ls[2], "rid") == 1 && field(ls[2], "done") == 500, "rid 1's belt held: done=500");
}

static void test_same_rid_next_read() {   // (solo: every request is rid 0; a next read of the same size starts over)
    maya::program::ReadBeat b;
    const std::string out = capture([&] {
        b.beat(0, 800, 1000, 0, 900.0);
        std::this_thread::sleep_for(std::chrono::milliseconds(240));
        b.beat(0, 100, 1000, 0, 50.0);   // (the next request's read: its clock is back near 0)
    });
    const auto ls = lines_of(out);
    EXPECT(ls.size() == 2 && field(ls[1], "done") == 100, "a new read of the same rid and size: done=100");
}

static void test_rids_bounded() {   // (a long run's rids: the oldest are forgotten, a new one still prints at once)
    maya::program::ReadBeat b;
    const std::string out = capture([&] {
        for (long long r = 1; r <= 200; ++r) b.beat(r, 1, 10, 0, 1.0);
    });
    EXPECT(lines_of(out).size() == 200, "every new rid's first beat prints: %zu", lines_of(out).size());
}

static void test_warm_run_no_line() {
    maya::program::ReadBeat b;
    const std::string out = capture([&] { b.beat(0, 0, 0, 500, 10.0); });   // (nothing of this read is new)
    EXPECT(out.empty(), "a read with no new tokens prints nothing");
}

int main() {
    test_format();
    test_unit_named();
    test_rate_limit_per_rid();
    test_belt();
    test_belt_per_rid();
    test_same_rid_next_read();
    test_rids_bounded();
    test_warm_run_no_line();
    if (g_fail) {
        std::fprintf(stderr, "%d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("read_beat_test: OK\n");
    return 0;
}