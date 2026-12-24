// src/program/vram_live_exit_test.cpp - #28: exit(1) under a ticking VramLive beat must not run the beat's fn
// against destroyed statics.  The field crash: a failed slot save exited the engine (kv_stream's check()) while the
// detached beat was alive; exit() ran the statics' destructors - the beat's VramLive's last_ string vector was freed
// - and the beat's next tick assigned into it (free(): invalid pointer, SIGABRT).  beat() now registers stop() with
// atexit: it runs before any static constructed before the beat is destroyed, so no fn is in flight when teardown
// starts.  CPU only (header-only): a forked child takes the exit path with a beat fn in flight; with the fix stop()
// waits for it (the fn's second tick lands and FN-COMPLETED is printed), without it the process died first and the
// fn never reported.
#include "saguaro_qfn/program/vram_live.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

namespace {

strata::program::VramLive vl;   // (namespace scope: its destructor is registered before main, as generate.cpp's static is)
std::atomic<bool> started{false};

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

// The child: a beat fn ticks (filling last_), pauses in flight, ticks again - the vector<string> assignment at the
// field's crash site - and reports; the process then takes the field's exit(1) path.  std::exit, not _exit: the
// atexit handlers and the statics' destructors are exactly what this test is about.
void child_scenario() {
    strata::program::VramLive::beat([&] {
        std::vector<std::string> fp1{"0:1", "1:2"};
        vl.tick(fp1, [](size_t) {});
        started.store(true);
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        std::vector<std::string> fp2{"0:9", "1:8", "2:7"};   // (a different size: tick's first-look branch assigns last_ = fp)
        vl.tick(fp2, [](size_t) {});
        std::printf("FN-COMPLETED\n");
        std::fflush(stdout);
    });
    while (!started.load()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    std::exit(1);   // (the field path: check()'s exit while the detached beat is alive)
}

} // namespace

int main() {
    int fds[2];
    if (::pipe(fds) != 0) { std::perror("pipe"); return 1; }
    const pid_t pid = ::fork();
    if (pid < 0) { std::perror("fork"); return 1; }
    if (pid == 0) {
        ::close(fds[0]);
        ::dup2(fds[1], STDOUT_FILENO);
        ::close(fds[1]);
        child_scenario();   // (does not return: it exits)
    }
    ::close(fds[1]);
    std::string out;
    char buf[256];
    ssize_t n;
    while ((n = ::read(fds[0], buf, sizeof buf)) > 0) out.append(buf, (size_t) n);
    ::close(fds[0]);
    int status = 0;
    check(::waitpid(pid, &status, 0) == pid, "the child was reaped");
    check(WIFEXITED(status) && WEXITSTATUS(status) == 1, "the child took the exit(1) path");
    check(out.find("FN-COMPLETED") != std::string::npos,
          "the beat's fn completed before the exit's teardown ran (atexit's stop() waited for it)");
    std::printf("vram_live_exit_test: %d checks passed\n", checks);
    return 0;
}
