// include/saguaro_qfn/core/device_error.hpp - P125z: the STICKY device errors, and the serve loop's one-shot exit on one.
//
// A kernel that writes an unmapped address poisons the CUDA/HIP context. The mortar's P125z fault is exactly
// that: an amdgpu gfxhub page fault "in page starting at address 0x00007f1b90401000 ... RW: 0x1" (a SHADER
// WRITING a host address the GPU had no mapping for). From then on the runtime's last error is STICKY -
// cudaGetLastError/hipGetLastError keeps returning the code, every later call answers it again, and what the
// zombie engine printed for minutes was "no VRAM is left for this request's context" (the fit checks fail
// because every allocation after the fault fails, generate.cpp via qsa_dev_pin_failed). Nothing in-process
// recovers a poisoned context: the right answer is one FATAL line and a non-zero exit, and serve/server.py
// starts the engine again (every conversation is on disk).
//
// What this must NOT catch: the ordinary recoverable refusals of a busy card - out of memory (2), a launch
// that does not fit (701), a pointer that is not registered (713) - the serve loop keeps serving through
// those, and the classifier is exactly the line between them. Unit test: tests/core/device_error_test.cpp.
#pragma once

#include <cuda_runtime.h>

#include <saguaro_qfn/core/host_ring.hpp>
#include <saguaro_qfn/platform/protocol_out.hpp>   // (PLAN-p1-stdout-swap: the FATAL line is a protocol line)

#include <cstdio>
#include <cstdlib>

namespace strata::core {

/// The codes that poison the context: what the GPU reports for work that FAILED ON THE CARD while it ran -
/// illegal address, a launch the watchdog terminated, a device-side assert, misaligned address, invalid
/// address space, invalid PC, unspecified launch failure. The numbers are IDENTICAL in the CUDA and the HIP
/// enum (HIP mirrors CUDA's 700-719 family), but not every name exists on both sides (CUDA's 716-718 have no
/// HIP spelling; HIP's hipErrorExecFailed is CUDA's 719), so this classifies the VALUES. Deliberately NOT
/// sticky: 701 cudaError/hipError-style "too many resources requested for launch" - a failed launch with a
/// living context; 2 out of memory; 712/713 host-register bookkeeping; 999 unknown.
inline bool device_error_is_sticky(cudaError_t e) {
    switch ((int) e) {
        case 700:   // cudaErrorIllegalAddress / hipErrorIllegalAddress: the P125z fault
        case 702:   // cudaErrorLaunchTimeout / hipErrorLaunchTimeExceed: the watchdog reset the device
        case 710:   // cudaErrorAssert / hipErrorAssert: a device-side assert
        case 716:   // cudaErrorMisalignedAddress
        case 717:   // cudaErrorInvalidAddressSpace
        case 718:   // cudaErrorInvalidPc
        case 719:   // cudaErrorLaunchFailure / hipErrorExecFailed: the "illegal memory access" catch-all
            return true;
        default:
            return false;
    }
}

/// The serve loop's guard against the zombie: when the runtime's PENDING error is sticky, print ONE FATAL
/// line naming `call` (the call this site just made, or the point it checked at) and end the process with a
/// non-zero exit, so the server restarts the engine instead of answering every further request with the same
/// dead-context error. PEEKS, never cudaGetLastError: a NON-sticky pending error must stay pending for the
/// code that is about to check it - and a sticky one cannot be cleared anyway. Returns false while the
/// context is alive; never returns when it is not.
inline bool device_fatal_if_sticky(const char* call) {
    const cudaError_t e = cudaPeekAtLastError();
    if (!device_error_is_sticky(e)) return false;
    const char* what = call != nullptr ? call : "the serve loop";
    strata::platform::protocol_printf("FATAL sticky device error at %s: %s (%s, code %d): the GPU context is gone - exiting so "
                "the server restarts the engine\n",
                what, cudaGetErrorString(e), cudaGetErrorName(e), (int) e);
    std::fprintf(stderr, "saguaro serve: FATAL sticky device error at %s: %s (%s, code %d)\n", what,
                 cudaGetErrorString(e), cudaGetErrorName(e), (int) e);
    std::fflush(stderr);
    // P125z2: the host-range ring, printed ONLY here (and on SIGUSR1). The last 64 pins/unpins/re-registrations
    // and bound failures, so dmesg's fault address can be matched to the range whose unpin sat between a pin
    // and this line. Serving with no fault never reaches this and prints nothing new.
    std::fprintf(stderr, "saguaro serve: the last %d host-range events (ring):\n", 64);
    std::fflush(stderr);   // P125z2 FIX-FIRST 7: the ring writes its lines with raw write(2)s (no flush, so the
    // SIGUSR1 handler can call dump too), so the buffered header above is flushed HERE (normal context) before it
    // - otherwise _Exit below would drop it and the header could trail the unbuffered lines.
    strata::core::host_ring::dump(stderr, 64);
    std::_Exit(1);   // never unwind onto a dead context (P124s' rule for a stuck GPU): the process ends now
}

}  // namespace strata::core
