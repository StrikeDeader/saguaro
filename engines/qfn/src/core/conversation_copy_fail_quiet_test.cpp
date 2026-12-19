// src/core/conversation_copy_fail_quiet_test.cpp - #28: a failed snapshot copy reports its error to the caller and
// leaves the thread's last-error slot clean.  Before the fix the failed copy's error sat in the slot and the next
// cudaGetLastError() reader - kv_stream's check() - printed it and exited the engine (the save was a cache, re-readable
// from 0; it must not end the process).
// Needs a device: the contract is only observable where errors are clearable.  With no device visible the runtime
// latches cudaErrorNoDevice (code 100), which cudaGetLastError() cannot clear (measured on CUDA 13.1) - the test
// skips (77) then.  The failing copy is a pointer that is neither host nor device memory: cudaMemcpyDefault cannot
// resolve it, so cudaMemcpyAsync fails with cudaErrorInvalidValue - the field's error class, returned synchronously
// (split_copy.hpp), and clearable on a machine with a device.
#include "conversation_copy.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
} // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) {
        std::printf("conversation_copy_fail_quiet_test: skipping, no CUDA device visible (the latched "
                    "cudaErrorNoDevice cannot be cleared; the slot contract needs a device)\n");
        (void) cudaGetLastError();
        return 77;
    }
    char* bad = reinterpret_cast<char*>(static_cast<uintptr_t>(0xdeadbeef000));   // (neither host nor device memory)
    const cudaError_t e = strata::core::conversation_detail::copy_nonblocking(bad, bad, 64);
    check(e != cudaSuccess, "the copy fails (an unresolvable pointer)");
    const cudaError_t slot = cudaGetLastError();
    check(slot == cudaSuccess, "the failure left the last-error slot clean (a later check() must not find it and exit)");
    std::printf("conversation_copy_fail_quiet_test: %d checks passed\n", checks);
    return 0;
}
