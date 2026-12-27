// include/saguaro/platform/fatal_trace.hpp - a fatal signal prints the engine's stack to its log (stderr) before the
// default action: SIGSEGV/SIGBUS/SIGABRT/SIGFPE/SIGILL.  The engines map tens of GB of pinned host memory, too large
// for a core to finish writing before the server restarts them, so the stack is what survives a crash.  Resolve the
// frames with addr2line -f -C -e <exe> <frame - (the address printed - nm -C <exe> | grep saguaro_fatal_trace)>.
// Debug aid, not a guarantee: backtrace() and snprintf are not formally async-signal-safe (only backtrace_symbols_fd
// is), there is no sigaltstack so a stack-overflow SIGSEGV prints nothing, and a handler that faults on an already
// corrupted stack dies by the kernel's hand - a missing or 3-frame trace means the stack itself was the damage.
// QFN's own copy (engines/qfn/src/program/generate.cpp, commit 3b94f71dc) is the same handler and the same line;
// every engine installs this one at start, before the model loads.  Linux only, as QFN's is.
#pragma once

#if defined(__linux__)

#include <csignal>
#include <cstdio>
#include <execinfo.h>
#include <initializer_list>
#include <pthread.h>
#include <unistd.h>

namespace maya::platform {

inline void saguaro_fatal_trace(int sig) {
    void* f[64];
    const int n = backtrace(f, 64);
    char head[160];
    const int len = std::snprintf(head, sizeof head, "saguaro: FATAL signal %d - stack (%d frames), saguaro_fatal_trace at %p:\n", sig, n,
                                  (void*) &saguaro_fatal_trace);
    if (len > 0) (void) !write(2, head, (size_t) len);
    backtrace_symbols_fd(f, n, 2);
    std::signal(sig, SIG_DFL);
    std::raise(sig);
}

inline void install_fatal_trace() {
    for (int sig : {SIGSEGV, SIGBUS, SIGABRT, SIGFPE, SIGILL}) std::signal(sig, saguaro_fatal_trace);
}

// The stack of one other thread, printed by that thread itself: where a hang is.
inline const char* stack_title = "";
inline void print_stack_of(pthread_t t, const char* title) {
    stack_title = title;
    std::signal(SIGUSR2, [](int) {
        void* f[64];
        const int n = backtrace(f, 64);
        (void) !write(2, stack_title, __builtin_strlen(stack_title));
        backtrace_symbols_fd(f, n, 2);
    });
    if (pthread_kill(t, SIGUSR2) == 0) usleep(500000);
}

}  // namespace maya::platform

#else

namespace maya::platform {
inline void install_fatal_trace() {}   // (no backtrace() off Linux: QFN's handler is Linux-only too)
}

#endif
