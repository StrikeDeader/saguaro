// src/ik2/ik2_hosted_call.hpp - the calls between the model host's thread and the hosted engine's own (ik2_main.cu's
// hosted_serve): one at a time, and none waits for a thread that has ended. No GPU in here (models/ik2/tests).
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <string>

namespace ik2::host {

template <class Call>   // (Call::err: the call's failure in words)
class CallGate {
public:
    // The load's start; false + err where there was one before.
    bool begin(std::string& err) {
        std::lock_guard<std::mutex> g(mu_);
        if (state_ != State::none) {
            err = "one Inkling 2 engine a process: it was loaded before";
            return false;
        }
        state_ = State::loading;
        return true;
    }
    // Waits for the load's end; false + err where it failed.
    bool loaded(std::string& err) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return state_ != State::loading; });
        if (state_ != State::ready) err = why_;
        return state_ == State::ready;
    }
    void failed(const std::string& why) { end(why); }

    // The engine's thread from its load on: runs every call. Returns only after a call threw: what the engine's tables
    // hold then is not known, so that call and every later one are refused with the reason.
    template <class Run>
    void serve(Run&& run) {
        std::unique_lock<std::mutex> lk(mu_);
        state_ = State::ready;
        cv_.notify_all();
        for (;;) {
            cv_.wait(lk, [&] { return call_ != nullptr; });
            Call* c = call_;
            lk.unlock();
            const char* what = nullptr;
            std::string why;
            try {
                run(*c);
            } catch (const std::exception& e) {
                what = "";
                try { why = e.what(); } catch (...) {}
            } catch (...) {
                what = "an unknown exception";
            }
            lk.lock();
            if (what) state_ = State::failed;   // (first: the words below may find no memory either)
            call_ = nullptr;
            if (what) {
                try {
                    why_ = "the engine stopped at an error and must be started again: " + (why.empty() ? std::string(what) : why);
                } catch (...) {}
            }
            cv_.notify_all();
            if (what) return;
        }
    }

    // Runs `c` on the engine's thread; false + err where it failed or the engine has stopped.
    bool call(Call& c, std::string& err) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return state_ != State::ready || call_ == nullptr; });
        if (state_ == State::ready) {
            call_ = &c;
            cv_.notify_all();
            cv_.wait(lk, [&] { return call_ != &c; });
        }
        if (state_ != State::ready) {
            err = state_ == State::failed ? (why_.empty() ? "the engine stopped at an error" : why_) : "the engine is not loaded";
            return false;
        }
        err = c.err;
        return err.empty();
    }

private:
    enum class State { none, loading, ready, failed };
    void end(const std::string& why) {
        std::lock_guard<std::mutex> g(mu_);
        why_ = why;
        state_ = State::failed;
        cv_.notify_all();
    }
    std::mutex mu_;
    std::condition_variable cv_;
    State state_ = State::none;
    Call* call_ = nullptr;
    std::string why_;
};

// n tokens in passes of at most `chunk`: pass(at, count, last). The stop flag is read before every pass, the first
// included; the tokens done.
template <class Pass>
int in_passes(int n, int chunk, const std::atomic<bool>* stop, Pass&& pass) {
    int at = 0;
    while (at < n && !(stop && stop->load(std::memory_order_relaxed))) {
        const int k = std::min(chunk, n - at);
        pass(at, k, at + k == n);
        at += k;
    }
    return at;
}

}  // namespace ik2::host
