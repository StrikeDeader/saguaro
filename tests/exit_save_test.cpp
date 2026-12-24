// @rule PERS-4
// @rule LIFE-15
// tests/exit_save_test.cpp - include/saguaro/program/exit_save.hpp: the exit save's budget, its override, the INFO line
// the server reads, the deadline, and the start's .tmp cleanup (CPU only).
#include "saguaro/program/exit_save.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <thread>
#include <unistd.h>

namespace es = maya::exit_save;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    // QFN's numbers: 10 s floor, +50 % +5 s, 600 s ceiling, 100 MB/s assumed
    CHECK(es::budget_s(0, 0) == 10.0);
    CHECK(std::fabs(es::budget_s(1000000000ull, 0) - 20.0) < 1e-9);          // 1 GB / 100 MB/s * 1.5 + 5
    CHECK(std::fabs(es::budget_s(1000000000ull, 1e9) - 10.0) < 1e-9);        // 1.5 + 5 -> floor
    CHECK(std::fabs(es::budget_s(8000000000ull, 200e6) - 65.0) < 1e-9);      // 40 * 1.5 + 5
    CHECK(std::fabs(es::budget_s(36000000000ull, 0) - 545.0) < 1e-9);       // 1M Hy4 (~36 GB) at the assumed rate
    CHECK(es::budget_s(50000000000ull, 0) == 600.0);                         // the ceiling
    // the override
    CHECK(es::override_s(nullptr) < 0 && es::override_s("") < 0 && es::override_s("auto") < 0);
    CHECK(es::override_s("0") < 0 && es::override_s("-3") < 0 && es::override_s("12x") < 0);
    CHECK(es::override_s("90") == 90.0 && es::override_s("2.5") == 2.5);
    // the rate
    {
        es::Rate r;
        CHECK(r.rate() == 0.0);
        r.note(0, 1.0);
        r.note(100, 0.0);
        CHECK(r.rate() == 0.0);
        r.note(200000000ull, 1.0);
        CHECK(std::fabs(r.rate() - 200e6) / 200e6 < 1e-3);
    }
    // the INFO line and the deadline.  PLAN-p1-stdout-swap: the INFO line goes through the protocol writer, so
    // the capture points fd 1 at a file (the swap's own shape) and reads the file back.
    {
        namespace fs = std::filesystem;
        const fs::path cap_path = fs::temp_directory_path() / ("exit_save_test_info_" + std::to_string(::getpid()));
        std::string buf;
        {
            const int saved = dup(1);
            const int cap_fd = open(cap_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
            CHECK(cap_fd >= 0);
            dup2(cap_fd, 1);
            close(cap_fd);
            es::Exit ex("test", 1000000000ull, 2, true, nullptr, -1.0);
            CHECK(ex.budget() >= 10.0 && ex.time_left());
            dup2(saved, 1);
            close(saved);
            std::ifstream f(cap_path);
            buf.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        }
        fs::remove(cap_path);
        CHECK(buf.size() > 17 && buf.compare(0, 17, "INFO exit_save_s=") == 0);
        CHECK(buf.find("exit_save_bytes=1000000000\n") != std::string::npos);
        es::Exit pinned("test", 1ull << 40, 1, false, nullptr, 0.05);   // (say off: nothing more on the test's stdout)
        CHECK(pinned.budget() == 0.05);
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        CHECK(!pinned.time_left());
    }
    // the .tmp an interrupted save left goes at the next start; nothing else does
    {
        namespace fs = std::filesystem;
        const fs::path d = fs::temp_directory_path() / ("exit_save_test_" + std::to_string(::getpid()));
        fs::create_directories(d / "sub.tmp");
        for (const char* f : {"a.bin.tmp", "slot-1.ik2c.tmp", "keep.bin", "keep.meta", "tmp"})
            std::ofstream(d / f) << "x";
        CHECK(es::remove_stale_tmp(d) == 2);
        CHECK(fs::exists(d / "keep.bin") && fs::exists(d / "keep.meta") && fs::exists(d / "tmp") &&
              fs::is_directory(d / "sub.tmp") && !fs::exists(d / "a.bin.tmp"));
        CHECK(es::remove_stale_tmp(d / "missing") == 0);
        fs::remove_all(d);
    }
    if (fails) return 1;
    std::printf("exit_save_test: ok\n");
    return 0;
}
