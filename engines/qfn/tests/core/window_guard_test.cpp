// The quiet hold against a serving loop that launches windows and must answer each one (window_guard.hpp): no hold
// stands with a window in flight, no window starts under a hold, neither side stops, and the check names exactly the
// waits that break the rule.  CPU only: threads, no device.
#include <saguaro_qfn/core/window_guard.hpp>

#include <mutex>
#include <vector>

using namespace strata::core;
static int fails = 0;
static void check(bool ok, const char* what) {
    if (!ok) { ++fails; std::printf("FAIL %s\n", what); }
}

int main() {
    check(!off_window_server(), "no serving thread yet: nobody is off it");
    { QuietDevice q(0); check(window_state(0).load() == 0, "before serving a hold is free"); }
    set_window_server();
    check(!off_window_server(), "the serving thread is on it");
    {
        WindowMark m;
        m.begin(1); m.begin(1);
        check(windows_in_flight(1) == 1, "a window is counted once");
        check(!wait_breaks_rule(1), "the serving thread's own waits are its own affair");
        bool breaks = false, other = true;
        std::thread([&] { breaks = wait_breaks_rule(1); other = wait_breaks_rule(0); }).join();
        check(breaks, "another thread's whole-device wait beside a window breaks the rule");
        check(!other, "on another card it does not");
        m.end(); m.end();
        check(windows_in_flight(1) == 0, "and ended once");
    }
    {   // a lock both sides want, taken under the hold: the loop must never stand still
        std::mutex lock;
        std::atomic<bool> stop{false}, window{false};
        std::atomic<int> bad{0}, holds{0};
        std::vector<std::thread> th;
        for (int i = 0; i < 3; ++i)
            th.emplace_back([&] {
                while (!stop.load()) {
                    QuietDevice q(0);
                    if (window.load()) ++bad;
                    std::lock_guard<std::mutex> lk(lock);
                    QuietDevice nested(0);
                    if (wait_breaks_rule(0) || window.load()) ++bad;
                    ++holds;
                }
            });
        WindowMark m;
        int64_t windows = 0;
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(1500)) {
            m.begin(0);
            window.store(true);
            std::this_thread::sleep_for(std::chrono::microseconds(100));
            { std::lock_guard<std::mutex> lk(lock); }
            window.store(false);
            m.end();
            ++windows;
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
        stop.store(true);
        for (auto& t : th) t.join();
        check(bad.load() == 0, "no hold stands with a window in flight");
        check(windows > 100, "the windows went on");
        check(holds.load() > 10, "the holds had their turns");
        check(window_state(0).load() == 0, "nothing is left over");
    }
    {   // windows back to back: a hold that waits still gets its turn
        std::atomic<bool> stop{false};
        std::atomic<int> holds{0}, refused{0};
        std::thread t([&] {
            for (int i = 0; i < 200; ++i) {
                QuietDevice q(2);
                ++(q.ok() ? holds : refused);
            }
            stop.store(true);
        });
        WindowMark a;
        while (!stop.load()) { a.begin(2); std::this_thread::sleep_for(std::chrono::microseconds(50)); a.end(); }
        t.join();
        check(holds.load() == 200 && refused.load() == 0, "every hold got its turn between back-to-back windows");
    }
    {   // a window that cannot end: the hold is refused, and leaves nothing behind
        WindowMark a;
        a.begin(3);
        bool ok = true;
        std::thread([&] { QuietDevice q(3, std::chrono::milliseconds(50)); ok = q.ok(); }).join();
        check(!ok, "a hold without a gap is refused");
        check(window_state(3).load() == 1 && quiet_wanted(3).load() == 0, "and leaves nothing behind");
        a.end();
        a.begin(3);
        a.end();
        check(window_state(3).load() == 0, "the next window starts at once");
    }
    {   // the model host's gate: what is let go beside a window waits for the serving thread's next quiet launch
        static std::atomic<int> gone{0};
        auto back = [](void*) { return ++gone, 0; };
        check(!beside_windows(4), "the gate is off: nothing is kept");
        device_gate().store(true);
        bool other = false;
        std::thread([&] { other = beside_windows(4); }).join();
        check(other && !beside_windows(4), "another thread always keeps, the serving one only beside a window");
        WindowMark a, b;
        a.begin(4);
        check(beside_windows(4), "a window is up");
        keep_for_later(4, back, nullptr);
        b.begin(4);
        check(gone.load() == 0, "a second window beside it gives nothing back");
        a.end(), b.end();
        {
            ReadMark r;
            a.begin(4), a.end();
            check(gone.load() == 0, "nor one beside a read");
        }
        std::thread([&] { give_back_kept(4); }).join();
        check(gone.load() == 0, "nor another thread");
        a.begin(4), a.end();
        check(gone.load() == 1 && kept_list(4).n.load() == 0, "the first quiet launch does");
        device_gate().store(false);
    }
    {   // saguaro-qfn: the rule for one thread's scope only
        static std::atomic<int> gone{0};
        auto back = [](void*) { return ++gone, 0; };
        WindowMark a;
        a.begin(5);
        bool in = false, after = true, kept = false;
        std::thread([&] {
            {
                const GateHere outer;
                { const GateHere inner; }
                in = beside_windows(5);
                if (in) keep_for_later(5, back, nullptr);
                kept = gone.load() == 0;
            }
            after = beside_windows(5);
        }).join();
        check(in && kept, "a read's thread in the scope keeps what it lets go");
        check(!after && !beside_windows(5), "outside it, and on other threads, nothing changes");
        a.end();
        a.begin(5), a.end();
        check(gone.load() == 1, "given back before the next window");
    }
    std::printf("%s\n", fails == 0 ? "window_guard_test: all passed" : "window_guard_test: FAILED");
    return fails != 0;
}
