// app/model_host/stop_signals.hpp - SIGTERM / SIGINT as a clean stop of the serve session: blocked in every
// thread (block_stop_signals, before the first thread starts), taken by one watcher thread (on_stop_signal), whose
// callback asks the loop to quit - the running rows end as cancelled and the exit save writes every conversation
// (a service stop - systemd, llama-swap - kept only the ones already spilled to the session dir).
#pragma once

#include <functional>
#include <thread>

#if !defined(_WIN32)
#include <csignal>
#include <pthread.h>
#endif

namespace saguaro::app {

inline void block_stop_signals() {
#if !defined(_WIN32)
    sigset_t s;
    sigemptyset(&s);
    sigaddset(&s, SIGTERM);
    sigaddset(&s, SIGINT);
    pthread_sigmask(SIG_BLOCK, &s, nullptr);
#endif
}

// The watcher: `stop` runs once, on the watcher thread, at the first SIGTERM / SIGINT (a second one ends the
// process at once: the default action, restored). Detached: the process may end with it still waiting.
inline void on_stop_signal(std::function<void()> stop) {
#if !defined(_WIN32)
    std::thread([stop = std::move(stop)] {
        sigset_t s;
        sigemptyset(&s);
        sigaddset(&s, SIGTERM);
        sigaddset(&s, SIGINT);
        int sig = 0;
        if (sigwait(&s, &sig) != 0) return;
        std::signal(SIGTERM, SIG_DFL);
        std::signal(SIGINT, SIG_DFL);
        stop();
        pthread_sigmask(SIG_UNBLOCK, &s, nullptr);   // (this thread: the next one takes the default action)
    }).detach();
#else
    (void) stop;
#endif
}

}  // namespace saguaro::app
