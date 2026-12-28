// app/model_host/tests/host_devices_test.cpp - a CPU-only build with --devices: the refusal (host_main.cpp's
// cpu_only_devices_refusal, and the serve path's fatal on it), and the toy / test packs that still run.
// CPU only: the host seat (make_host_part_memory), no card, no pack file - the toy family describes itself.
#include "../host_main.hpp"
#include "toy_family.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                 \
    do {                                                              \
        ++g_checks;                                                   \
        if (!(c)) {                                                   \
            ++g_fail;                                                 \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                               \
        }                                                             \
    } while (0)

const uint64_t kBig = 30ull << 30;   // a 30B model's declared weights, in bytes

void refusal_cases() {
    const std::string big = saguaro::app::cpu_only_devices_refusal({0, 1}, true, kBig, false);
    CHECK(!big.empty(), "a named --devices on a CPU-only build with a real model is refused");
    CHECK(big.find("--devices 0,1") != std::string::npos, "the refusal names the devices asked for: %s", big.c_str());
    CHECK(big.find("no CUDA, HIP or Metal support") != std::string::npos,
          "the refusal says the build has no CUDA / HIP / Metal support: %s", big.c_str());
    CHECK(big.find("MAYA_ENABLE_CUDA=ON") != std::string::npos && big.find("MAYA_ENABLE_HIP=ON") != std::string::npos &&
              big.find("MAYA_KERNELS_METAL=ON") != std::string::npos,
          "the refusal says how to build it: %s", big.c_str());
    CHECK(saguaro::app::cpu_only_devices_refusal({0}, true, 0, false).empty(), "the toy pack (no weights) still runs");
    CHECK(saguaro::app::cpu_only_devices_refusal({0, 1}, true, 1ull << 20, false).empty(),
          "a tiny test pack still runs");
    CHECK(saguaro::app::cpu_only_devices_refusal({0}, false, kBig, false).empty(),
          "no --devices named (the default {0}): as before, no refusal");
    CHECK(saguaro::app::cpu_only_devices_refusal({0}, true, kBig, true).empty(), "a device seat takes --devices");
}

void toy_describe() {
    // the toy family on the host seat, --devices named: describe still answers (the exemption end to end)
    char exe[] = "saguaro-model-toy", pack[] = "--pack", toy[] = "toy", fam[] = "--family", name[] = "toy",
         dev[] = "--devices", zero[] = "0", mode[] = "--describe";
    char* argv[] = {exe, pack, toy, fam, name, dev, zero, mode};
    CHECK(saguaro::app::host_main(8, argv, &saguaro::mem::make_host_part_memory) == 0,
          "the toy family describes on the host seat with --devices named");
}

}  // namespace

int main() {
    toy::register_toy();
    refusal_cases();
    toy_describe();
    if (g_fail) {
        std::fprintf(stderr, "%d of %d checks failed\n", g_fail, g_checks);
        return 1;
    }
    std::fprintf(stderr, "host_devices_test: %d checks ok\n", g_checks);
    return 0;
}
