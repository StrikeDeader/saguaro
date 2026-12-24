// @rule LIFE-16
// P125z: the sticky device-error classifier (include/saguaro_qfn/core/device_error.hpp) - which runtime codes mean
// the context is POISONED (cudaGetLastError/hipGetLastError keeps returning them and the serve loop must exit)
// and which are ordinary refusals a serving engine lives through. Pure value checks: no GPU, no device call.
// The error CODES are asserted as numbers, not names: HIP mirrors CUDA's 700-719 values but not every CUDA
// name (its 702 is hipErrorLaunchTimeExceed, its 719 doubles as hipErrorExecFailed), and the HIP compat layer
// (include/saguaro/hip_compat) maps only the cuda* names the engine uses - so the numbers are the one portable
// spelling.
#include "saguaro_qfn/core/device_error.hpp"

#include <cuda_runtime.h>

#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    using strata::core::device_error_is_sticky;

    // ---- sticky: work that FAILED ON THE CARD. Every one of these keeps returning from cudaGetLastError
    // and makes every later call answer the same code - the zombie of the mortar's P125z fault.
    CHECK(device_error_is_sticky(static_cast<cudaError_t>(700)));   // illegal address: the P125z fault itself
    CHECK(device_error_is_sticky(static_cast<cudaError_t>(702)));   // launch timeout: the watchdog reset the device
    CHECK(device_error_is_sticky(static_cast<cudaError_t>(710)));   // device-side assert
    CHECK(device_error_is_sticky(static_cast<cudaError_t>(716)));   // misaligned address
    CHECK(device_error_is_sticky(static_cast<cudaError_t>(717)));   // invalid address space
    CHECK(device_error_is_sticky(static_cast<cudaError_t>(718)));   // invalid program counter
    CHECK(device_error_is_sticky(static_cast<cudaError_t>(719)));   // unspecified launch failure / hipErrorExecFailed:
                                                                    // what a poisoned context answers "700" with later

    // ---- NOT sticky: the recoverable refusals of a busy card - serving through them is correct, exiting on
    // them would kill a healthy engine (the classifier is exactly this line).
    CHECK(!device_error_is_sticky(cudaSuccess));
    CHECK(!device_error_is_sticky(cudaErrorMemoryAllocation));      // 2: out of memory - the fit checks live with it
    CHECK(!device_error_is_sticky(static_cast<cudaError_t>(1)));     // invalid value
    CHECK(!device_error_is_sticky(static_cast<cudaError_t>(701)));   // too many resources for launch: the NEXT launch works
    CHECK(!device_error_is_sticky(cudaErrorNotReady));              // 600: cudaEventQuery's "not yet"
    CHECK(!device_error_is_sticky(static_cast<cudaError_t>(712)));   // host memory already registered
    CHECK(!device_error_is_sticky(static_cast<cudaError_t>(713)));   // pointer not registered
    CHECK(!device_error_is_sticky(static_cast<cudaError_t>(999)));   // unknown: not on the sticky family list

    std::printf("device_error_test: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
