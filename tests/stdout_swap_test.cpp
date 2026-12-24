// tests/stdout_swap_test.cpp - PLAN-p1-stdout-swap: the engine's stdout carries only protocol lines
// (include/saguaro/platform/protocol_out.hpp).  An engine-like harness in one process: fd 1 stands in for the
// server's pipe, fd 2 for the engine log.  The harness prints junk to stdout through every stray spelling -
// printf, puts, fprintf(stdout), fputs(..., stdout), fwrite(..., stdout) - and the protocol lines through the
// writer; the server's capture must hold exactly the protocol lines, in order, and nothing of the junk, which
// must have landed on stderr instead.  And before the swap the writer falls back to fd 1, so a line written
// outside serve mode lands where it always did.  CPU only, no GPU.
// Build: g++ -std=c++20 -O2 -Iinclude tests/stdout_swap_test.cpp -o stdout_swap_test
#include "saguaro/platform/protocol_out.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#if defined(_WIN32)
#include <io.h>
#include <process.h>
#define SW_OPEN(p, fl) _open((p), (fl), 0600)
#define SW_DUP _dup
#define SW_DUP2 _dup2
#define SW_CLOSE _close
#define SW_GETPID _getpid
#define SW_WRONLY _O_WRONLY
#define SW_CREAT _O_CREAT
#define SW_TRUNC _O_TRUNC
#else
#include <fcntl.h>
#include <unistd.h>
#define SW_OPEN(p, fl) open((p), (fl), 0600)
#define SW_DUP dup
#define SW_DUP2 dup2
#define SW_CLOSE close
#define SW_GETPID getpid
#define SW_WRONLY O_WRONLY
#define SW_CREAT O_CREAT
#define SW_TRUNC O_TRUNC
#endif

static int failures = 0;
#define CHECK(c)                                                            \
    do {                                                                    \
        if (!(c)) {                                                         \
            std::fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++failures;                                                     \
        }                                                                   \
    } while (0)

namespace {

std::string read_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

void drop(const std::filesystem::path& p) {
    std::error_code ec;
    std::filesystem::remove(p, ec);
}

}   // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path();
    const std::string tag = "stdout_swap_test_" + std::to_string((long) SW_GETPID());
    const fs::path cap_pre = dir / (tag + ".pre");
    const fs::path cap_server = dir / (tag + ".server");
    const fs::path cap_log = dir / (tag + ".log");

    // before the swap the writer is fd 1: a line written outside serve mode (--version and friends) lands
    // where it always did
    {
        const int cap = SW_OPEN(cap_pre.c_str(), SW_WRONLY | SW_CREAT | SW_TRUNC);
        CHECK(cap >= 0);
        const int saved = SW_DUP(1);
        SW_DUP2(cap, 1);
        SW_CLOSE(cap);
        maya::platform::protocol_printf("PRE %d\n", 7);
        CHECK(!maya::platform::protocol_swapped());
        CHECK(maya::platform::protocol_fd() == 1);
        SW_DUP2(saved, 1);
        SW_CLOSE(saved);
        CHECK(read_file(cap_pre) == "PRE 7\n");
        drop(cap_pre);
    }

    // the swap: fd 1 is the server's pipe, fd 2 the engine log; init dups fd 1 for the writer and points
    // fd 1 at stderr - then junk on every stray spelling must reach the log, and only the writer's lines the
    // server's capture
    {
        const int server = SW_OPEN(cap_server.c_str(), SW_WRONLY | SW_CREAT | SW_TRUNC);
        const int log = SW_OPEN(cap_log.c_str(), SW_WRONLY | SW_CREAT | SW_TRUNC);
        CHECK(server >= 0 && log >= 0);
        const int saved1 = SW_DUP(1);
        const int saved2 = SW_DUP(2);
        SW_DUP2(server, 1);
        SW_CLOSE(server);
        SW_DUP2(log, 2);
        SW_CLOSE(log);

        maya::platform::protocol_init();
        CHECK(maya::platform::protocol_swapped());
        CHECK(maya::platform::protocol_fd() != 1);

        // the junk: every spelling a stray printf takes, through stdio - it must not touch the protocol stream
        std::printf("junk printf %d\n", 1);
        std::fflush(stdout);
        std::puts("junk puts");
        std::fflush(stdout);
        std::fprintf(stdout, "junk fprintf\n");
        std::fputs("junk fputs\n", stdout);
        std::fwrite("junk fwrite\n", 1, 12, stdout);
        std::fflush(stdout);

        // the protocol lines: through the writer, each whole - and one past the stack buffer (the heap path)
        maya::platform::protocol_printf("READY %d stop\n", 4096);
        maya::platform::protocol_printf("T %d\n", 42);
        const std::string big(5000, 'x');
        maya::platform::protocol_printf("%s\n", big.c_str());
        maya::platform::protocol_write("DONE 0 0\n", 9);
        std::fflush(stdout);   // (any junk stdio still holds)

        SW_DUP2(saved1, 1);
        SW_CLOSE(saved1);
        SW_DUP2(saved2, 2);
        SW_CLOSE(saved2);

        const std::string want = std::string("READY 4096 stop\nT 42\n") + big + "\nDONE 0 0\n";
        CHECK(read_file(cap_server) == want);
        const std::string log_text = read_file(cap_log);
        for (const char* j : {"junk printf 1\n", "junk puts\n", "junk fprintf\n", "junk fputs\n", "junk fwrite\n"}) {
            if (log_text.find(j) == std::string::npos) {
                std::fprintf(stderr, "FAILED: the junk line %s never reached stderr's capture\n", j);
                ++failures;
            }
        }
        CHECK(log_text.find("READY") == std::string::npos);   // (no protocol line on the log)
        CHECK(log_text.find("DONE 0 0") == std::string::npos);
        drop(cap_server);
        drop(cap_log);
    }

    if (failures) {
        std::fprintf(stderr, "stdout_swap_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("stdout_swap_test: ok\n");
    return 0;
}