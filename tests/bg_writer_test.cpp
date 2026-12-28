// The shared background save writer (include/saguaro/program/bg_writer.hpp, bl10): the delay drops a claimed job,
// claim cancels a running one, the held-bytes cap refuses a submit that would pass it, flush_until times out and
// drop_queued gives up on the rest, drain_done reports in order, wait() blocks a queued job out, the destructor
// flushes.  Pure C++, no CUDA, no engine: fake jobs with 1 ms sleeps, total under 2 s.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "saguaro/program/bg_writer.hpp"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using maya::program::BgWriter;
using State = BgWriter::State;

namespace {

// Poll `f` once a millisecond until it is true or `limit` seconds pass: the writer thread's beats, never a fixed
// sleep that would flake on a loaded machine.
template <class F>
bool within(double limit_s, F f) {
    const auto t0 = std::chrono::steady_clock::now();
    while (!f()) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > limit_s) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

BgWriter::Job make_job(uint64_t key, uint64_t bytes, std::function<bool(const std::atomic<bool>&)> write) {
    BgWriter::Job j;
    j.key = key;
    j.bytes = bytes;
    j.write = std::move(write);
    return j;
}

// A log collector that is safe from both threads (say may fire on the writer's or a caller's, bg_writer.hpp).
struct Lines {
    mutable std::mutex mu;
    mutable std::vector<std::string> v;
    void operator()(const std::string& s) const {
        std::lock_guard<std::mutex> lk(mu);
        v.push_back(s);
    }
    size_t count_with(const char* what) const {
        std::lock_guard<std::mutex> lk(mu);
        size_t n = 0;
        for (const std::string& s : v)
            if (s.find(what) != std::string::npos) ++n;
        return n;
    }
};

}  // namespace

int main() {
    // 1. the delay drops a claimed job: taken back inside the delay, the queued write is never written
    //    (session_dir.hpp:2-3: "a short delay so a conversation taken back at once is never written")
    {
        BgWriter::Options o;
        o.delay_s = 0.03;
        BgWriter w(std::move(o));
        std::atomic<bool> ran{false};
        assert(w.submit(make_job(1, 4, [&](const std::atomic<bool>&) {
                            ran = true;
                            return true;
                        })));
        assert(!w.claim(1));   // dropped before it ran: the file is not complete
        std::this_thread::sleep_for(std::chrono::milliseconds(50));   // past the 30 ms delay
        assert(!ran.load());
        assert(w.state(1) == State::no);
        assert(w.held_bytes() == 0);
    }

    // 2. claim cancels a running job: the write fn loops on cancel and stops at its next block
    //    (session_dir.hpp:173-177), and claim waited for it to stop
    {
        BgWriter::Options o;
        o.delay_s = 0.0;
        BgWriter w(std::move(o));
        std::atomic<bool> saw_cancel{false}, stopped{false};
        assert(w.submit(make_job(7, 10, [&](const std::atomic<bool>& cancel) {
                            for (int i = 0; i < 2000 && !cancel.load(); ++i)
                                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                            saw_cancel = cancel.load();
                            stopped = true;
                            return !saw_cancel.load();
                        })));
        assert(within(1.0, [&] { return w.state(7) == State::writing; }));
        assert(!w.claim(7));   // cancelled: no complete file
        assert(stopped.load());          // claim returned only after the write had stopped
        assert(saw_cancel.load());       // and the write fn saw the cancel flag
        assert(w.state(7) == State::no);
        assert(w.held_bytes() == 0);
    }

    // 3. the held-bytes cap refuses a submit that would pass it: the caller writes synchronously, as today
    {
        BgWriter::Options o;
        o.delay_s = 0.05;
        o.max_held_bytes = 1000;
        Lines lines;
        o.say = [&lines](const std::string& s) { lines(s); };
        BgWriter w(std::move(o));
        std::atomic<int> runs{0};
        auto bump = [&](const std::atomic<bool>&) {
            ++runs;
            return true;
        };
        assert(w.submit(make_job(1, 600, bump)));
        assert(w.held_bytes() == 600);
        assert(!w.submit(make_job(2, 500, bump)));   // 1100 would pass the cap
        assert(!w.submit(make_job(3, 500, bump)));   // still refused while key 1 is held
        assert(w.held_bytes() == 600);
        assert(lines.count_with("refused") == 2);
        assert(!w.claim(1));                         // dropped before it ran
        assert(w.held_bytes() == 0);
        assert(w.submit(make_job(2, 500, bump)));    // room now
        assert(within(2.0, [&] { return w.state(2) == State::yes; }));
        assert(w.held_bytes() == 0);                 // it comes back as the write ends
        assert(w.submit(make_job(3, 600, bump)));
        assert(w.held_bytes() == 600);
        assert(!w.claim(3));
        assert(w.held_bytes() == 0);
        assert(w.submit(make_job(4, 1000, bump)));   // exactly at the cap: fits ("would be passed" is over)
        assert(w.held_bytes() == 1000);
        assert(runs.load() == 1);                    // only key 2 ever wrote
    }

    // 4. flush_until times out false, then drop_queued gives up on the rest: the exit is never blocked
    //    (session_dir.hpp:226-234)
    {
        BgWriter::Options o;
        o.delay_s = 0.0;
        Lines lines;
        o.say = [&lines](const std::string& s) { lines(s); };
        BgWriter w(std::move(o));
        std::atomic<bool> saw_cancel{false}, stopped{false};
        assert(w.submit(make_job(1, 5, [&](const std::atomic<bool>& cancel) {
                            for (int i = 0; i < 300 && !cancel.load(); ++i)   // ~300 ms: over the budget below
                                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                            saw_cancel = cancel.load();
                            stopped = true;
                            return false;   // a slow write that did not land
                        })));
        assert(within(0.5, [&] { return w.state(1) == State::writing; }));
        assert(!w.flush_until(std::chrono::steady_clock::now() + std::chrono::milliseconds(20), "exit"));
        assert(lines.count_with("TIMED OUT") == 1);
        w.drop_queued();
        assert(within(1.0, [&] { return stopped.load(); }));
        assert(saw_cancel.load());
        assert(within(1.0, [&] { return w.held_bytes() == 0; }));   // (the writer books the end after the write returned)
        assert(w.state(1) == State::no);
    }

    // 5. drain_done: the finished writes' outcomes, in the order they ended (the serve-thread-only engines'
    //    poll - DS4, IK2, Hy4)
    {
        BgWriter::Options o;
        o.delay_s = 0.0;
        BgWriter w(std::move(o));
        std::mutex m;
        std::vector<uint64_t> ran;
        for (uint64_t k = 1; k <= 4; ++k) {
            assert(w.submit(make_job(k, 1, [&m, &ran, k](const std::atomic<bool>&) {
                                std::lock_guard<std::mutex> lk(m);
                                ran.push_back(k);
                                return true;
                            })));
        }
        std::vector<BgWriter::Result> res;
        assert(within(2.0, [&] {
            w.drain_done(res);
            return res.size() == 4;
        }));
        {
            std::lock_guard<std::mutex> lk(m);
            assert((ran == std::vector<uint64_t>{1, 2, 3, 4}));   // one writer thread, queue order
        }
        for (size_t i = 0; i < res.size(); ++i) {
            assert(res[i].key == i + 1);
            assert(res[i].ok);
            assert(res[i].s >= 0.0);
        }
        w.drain_done(res);
        assert(res.size() == 4);   // drained: a second poll adds nothing
        for (uint64_t k = 1; k <= 4; ++k) {   // forget: a drained key's "finished ok" mark goes (no entry per write
            assert(w.state(k) == State::yes);  //  for the engine's life - DS4's slot_drain)
            w.forget(k);
            assert(w.state(k) == State::no);
        }
    }

    // 6. wait() on a queued job: urges it and returns only after its write landed (Hy4's state_load's FILE*)
    {
        BgWriter::Options o;
        o.delay_s = 0.05;
        BgWriter w(std::move(o));
        std::atomic<int> runs{0};
        assert(w.submit(make_job(3, 2, [&](const std::atomic<bool>&) {
                            ++runs;
                            return true;
                        })));
        assert(w.state(3) == State::queued || w.state(3) == State::writing);
        w.wait(3);
        assert(runs.load() == 1);   // wait returned after the write, not before it
        assert(w.state(3) == State::yes);
    }

    // 7. the destructor flushes: a job waiting out a 60 s delay is written at scope end, then the thread joins
    //    (session_dir.hpp:154: "writes every queued image, then stops")
    std::atomic<bool> dtor_ran{false};
    {
        BgWriter::Options o;
        o.delay_s = 60.0;
        BgWriter w(std::move(o));
        assert(w.submit(make_job(9, 1, [&](const std::atomic<bool>&) {
                            dtor_ran = true;
                            return true;
                        })));
        assert(w.state(9) == State::queued);
    }
    assert(dtor_ran.load());

    // 8. done() runs on the writer thread with (ok, seconds), and a done job queues no Result for drain_done
    {
        BgWriter::Options o;
        o.delay_s = 0.0;
        BgWriter w(std::move(o));
        std::mutex m;
        std::vector<std::pair<bool, double>> outs;
        BgWriter::Job j = make_job(5, 1, [](const std::atomic<bool>&) { return true; });
        j.done = [&](bool ok, double s) {
            std::lock_guard<std::mutex> lk(m);
            outs.push_back({ok, s});
        };
        assert(w.submit(std::move(j)));
        assert(within(2.0, [&] {
            std::lock_guard<std::mutex> lk(m);
            return !outs.empty();
        }));
        {
            std::lock_guard<std::mutex> lk(m);
            assert(outs.size() == 1 && outs[0].first && outs[0].second >= 0.0);
        }
        std::vector<BgWriter::Result> res;
        w.drain_done(res);
        assert(res.empty());
    }

    // 9. a write that fails on its own reports ok=false through drain_done and leaves the key at State::no
    {
        BgWriter::Options o;
        o.delay_s = 0.0;
        Lines lines;
        o.say = [&lines](const std::string& s) { lines(s); };
        BgWriter w(std::move(o));
        assert(w.submit(make_job(6, 1, [](const std::atomic<bool>&) { return false; })));
        std::vector<BgWriter::Result> res;
        assert(within(2.0, [&] {
            w.drain_done(res);
            return res.size() == 1;
        }));
        assert(res[0].key == 6 && !res[0].ok);
        assert(w.state(6) == State::no);
        assert(lines.count_with("failed") == 1);
    }

    // 10. a resubmit of a key with a job still queued replaces it: "never written twice" (session_dir.cpp:230)
    {
        BgWriter::Options o;
        o.delay_s = 0.03;
        BgWriter w(std::move(o));
        std::atomic<int> runs{0};
        auto bump = [&](const std::atomic<bool>&) {
            ++runs;
            return true;
        };
        assert(w.submit(make_job(8, 1, bump)));
        assert(w.submit(make_job(8, 1, bump)));
        assert(w.held_bytes() == 1);   // the replaced job's bytes gave way to the new one's
        assert(within(2.0, [&] { return w.state(8) == State::yes; }));
        assert(runs.load() == 1);
    }

    // 11. urge: one key, and every queued job (RAM wanted: write now, session_dir.hpp:185-188)
    {
        BgWriter::Options o;
        o.delay_s = 60.0;
        BgWriter w(std::move(o));
        std::atomic<int> runs{0};
        auto bump = [&](const std::atomic<bool>&) {
            ++runs;
            return true;
        };
        assert(w.submit(make_job(11, 1, bump)));
        assert(w.state(11) == State::queued);
        assert(w.urge(11) == 1);
        assert(within(2.0, [&] { return w.state(11) == State::yes; }));
        assert(runs.load() == 1);

        assert(w.submit(make_job(12, 1, bump)));
        assert(w.submit(make_job(13, 1, bump)));
        assert(w.urge() == 2);
        assert(within(2.0, [&] { return w.state(12) == State::yes && w.state(13) == State::yes; }));
        assert(runs.load() == 3);
    }

    // 12. wait()'s urge is not lost: a job queued under a 5 s delay is written NOW, so wait() returns well
    //     under the delay (regression for the missing notify: a writer parked in cv_.wait_until holds the
    //     ORIGINAL due, so urge_locked's p.due rewrite alone never starts the write - without the notify in
    //     wait() this blocks for delay_s + write time).  The sleep lets the writer park on the 5 s due first:
    //     without it the writer may still wake from submit's notify only after wait() rewrote the due, which
    //     hides the bug in a race the test would not reliably catch.
    {
        BgWriter::Options o;
        o.delay_s = 5.0;
        BgWriter w(std::move(o));
        std::atomic<int> runs{0};
        assert(w.submit(make_job(14, 2, [&](const std::atomic<bool>&) {
                            ++runs;
                            return true;
                        })));
        assert(w.state(14) == State::queued);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));   // the writer is parked on the 5 s due
        const auto t0 = std::chrono::steady_clock::now();
        w.wait(14);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        assert(runs.load() == 1);
        assert(s < 2.0);   // urged: the write started now, not at the 5 s due
        assert(w.state(14) == State::yes);
    }

    // 13. turn_save_delay_s (include/saguaro/program/bg_writer.hpp): SAGUARO_TURN_SAVE_DELAY_S - unset is 120 s (the
    //     qfn default since d2cb779c4a); 0, negative or garbage is 0 (due at once); a
    //     positive value is that many seconds (qfn's parse: atoll, the fraction cut), past a week clamped to a
    //     week (the due's nanosecond cast overflows past ~292 years - the review's L1)
    {
        unsetenv("SAGUARO_TURN_SAVE_DELAY_S");
        assert(maya::program::turn_save_delay_s() == 120.0);
        setenv("SAGUARO_TURN_SAVE_DELAY_S", "0", 1);
        assert(maya::program::turn_save_delay_s() == 0.0);
        setenv("SAGUARO_TURN_SAVE_DELAY_S", "-5", 1);
        assert(maya::program::turn_save_delay_s() == 0.0);
        setenv("SAGUARO_TURN_SAVE_DELAY_S", "junk", 1);
        assert(maya::program::turn_save_delay_s() == 0.0);
        setenv("SAGUARO_TURN_SAVE_DELAY_S", "30", 1);
        assert(maya::program::turn_save_delay_s() == 30.0);
        setenv("SAGUARO_TURN_SAVE_DELAY_S", "12.9", 1);
        assert(maya::program::turn_save_delay_s() == 12.0);
        setenv("SAGUARO_TURN_SAVE_DELAY_S", "604800", 1);
        assert(maya::program::turn_save_delay_s() == 604800.0);   // (a week: the cap itself stands)
        setenv("SAGUARO_TURN_SAVE_DELAY_S", "604801", 1);
        assert(maya::program::turn_save_delay_s() == 604800.0);   // (a second past: clamped)
        setenv("SAGUARO_TURN_SAVE_DELAY_S", "9223372036854775807", 1);
        assert(maya::program::turn_save_delay_s() == 604800.0);   // (the overflow shape L1 names: clamped, not UB)
        unsetenv("SAGUARO_TURN_SAVE_DELAY_S");
    }

    std::printf("bg_writer_test: OK\n");
    return 0;
}