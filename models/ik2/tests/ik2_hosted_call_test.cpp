// models/ik2/tests/ik2_hosted_call_test.cpp - the calls between the host's thread and the hosted engine's: a call that
// throws ends in an error and not in a wait, on every thread that waits; a read's stop flag. No GPU.
#include "../../../src/ik2/ik2_hosted_call.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <new>
#include <thread>
#include <vector>

struct Call {
    int what = 0;
    int got = 0;
    std::string err;
};
using Gate = ik2::host::CallGate<Call>;

static int g_fail = 0, g_checks = 0;
static void expect(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_fail, std::printf("FAIL: %s\n", what.c_str());
}

int main() {
    std::thread([] {   // (the fault under test is a wait without end)
        std::this_thread::sleep_for(std::chrono::seconds(20));
        std::printf("FAIL: a caller still waits\n");
        std::fflush(stdout);
        std::_Exit(1);
    }).detach();

    Gate g;
    std::string err;
    Call c;
    expect(!g.call(c, err) && err.find("not loaded") != std::string::npos, "a call before the load");
    expect(g.begin(err) && !g.begin(err), "one load");
    std::promise<void> held, go;
    std::thread engine([&] {
        g.serve([&](Call& x) {
            if (x.what == 1) x.got = 7;
            if (x.what == 2) x.err = "refused";
            if (x.what == 3) {
                held.set_value();
                go.get_future().wait();
                throw std::bad_alloc();
            }
        });
    });
    expect(g.loaded(err), "loaded");
    c.what = 1;
    expect(g.call(c, err) && c.got == 7, "a call runs");
    c = {}, c.what = 2;
    expect(!g.call(c, err) && err == "refused", "a call's own error");
    c = {}, c.what = 1;
    expect(g.call(c, err), "... and the next one runs");

    std::string e1, e2;
    bool r1 = true, r2 = true;
    std::thread a([&] { Call x; x.what = 3; r1 = g.call(x, e1); });
    held.get_future().wait();
    std::thread b([&] { Call x; x.what = 1; r2 = g.call(x, e2); });   // (waits its turn behind the one that throws)
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    go.set_value();
    a.join(), b.join(), engine.join();
    expect(!r1 && e1.find("bad_alloc") != std::string::npos, "the call that threw says so: " + e1);
    expect(!r2 && e2 == e1, "the one behind it is refused");
    c = {}, c.what = 1;
    expect(!g.call(c, err) && err == e1 && c.got == 0, "and every later one");

    Gate f;
    expect(f.begin(err), "a second engine's load");
    std::thread([&] { f.failed("no card"); }).join();
    expect(!f.loaded(err) && err == "no card" && !f.call(c, err), "a failed load");

    std::atomic<bool> stop{false};
    std::vector<int> at;
    auto pass = [&](int p, int n, bool last) { at.push_back(p), at.push_back(n), at.push_back(last); };
    expect(ik2::host::in_passes(5, 2, &stop, pass) == 5 && at == std::vector<int>({0, 2, 0, 2, 2, 0, 4, 1, 1}), "a read's passes");
    at.clear();
    expect(ik2::host::in_passes(5, 2, &stop, [&](int, int, bool) { stop = true; }) == 2, "stopped after a pass");
    expect(ik2::host::in_passes(5, 2, &stop, pass) == 0 && at.empty(), "stopped before the first");
    expect(ik2::host::in_passes(1, 2, nullptr, pass) == 1, "no flag");
    std::printf("ik2_hosted_call_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
