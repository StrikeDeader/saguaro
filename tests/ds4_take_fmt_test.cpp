// tests/ds4_take_fmt_test.cpp - the elastic take's format rule (PLAN-bl21-ds4-elastic-exl3): which expert formats may
// move out of VRAM given the CPU lane's EXL3 kernels (src/ds4/ds4_take_fmt.hpp; pure functions, no GPU, no CUDA - as
// tests/ds4_ep_test.cpp).
#include "../src/ds4/ds4_take_fmt.hpp"

#include <cstdio>

using maya::ds4::el_take_fmt_ok;
using maya::ds4::kElFmtMXFP4;

static int g_fail = 0;
#define EXPECT(cond, msg, ...)                                                                    \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
            ++g_fail;                                                                             \
        }                                                                                         \
    } while (0)

static void test_mxfp4() {
    // a GGUF's MXFP4 experts: the CPU lane reads them wherever the engine runs (the file or the RAM tier), so they
    // take with or without the EXL3 kernels
    EXPECT(el_take_fmt_ok(kElFmtMXFP4, false), "MXFP4 takes with no EXL3 CPU lane");
    EXPECT(el_take_fmt_ok(kElFmtMXFP4, true), "MXFP4 takes with the EXL3 CPU lane too");
}

static void test_exl3() {
    // native EXL3 (any other fmt, the trellis layout): its RAM copy is read only by the CPU lane's x86 kernels
    EXPECT(!el_take_fmt_ok(0, false), "EXL3 is refused where the CPU lane has no EXL3 kernels (an ARM / portable host)");
    EXPECT(el_take_fmt_ok(0, true), "EXL3 takes where the CPU lane can compute it (any x86, the scalar loop on AVX1)");
    // the other GGUF formats an expert layer never carries follow EXL3: refused without the CPU lane
    EXPECT(!el_take_fmt_ok(1, false), "a non-MXFP4 format is refused without the CPU lane");
    EXPECT(el_take_fmt_ok(1, true), "a non-MXFP4 format takes with the CPU lane");
}

int main() {
    test_mxfp4();
    test_exl3();
    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_take_fmt_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("ds4_take_fmt_test: all checks passed\n");
    return 0;
}
