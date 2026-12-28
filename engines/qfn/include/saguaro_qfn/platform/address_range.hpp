// include/saguaro_qfn/platform/address_range.hpp - a reserved address range whose pages are backed only where used: the
// elastic K/V host copies (layer.cpp's HostPool) reserve the whole context as address space and pin pieces of it.
// The same four calls as Maya's include/saguaro/core/granule_arena.hpp (reserve_ / back_ / unback_ / unmap_):
//   Linux / macOS: mmap(MAP_NORESERVE) - a page is backed when the driver's register touches it; madvise(MADV_DONTNEED)
//   gives it back; munmap.
//   Windows: VirtualAlloc(MEM_RESERVE) - address only; MEM_COMMIT before a range is registered (cudaHostRegister /
//   hipHostRegister need committed pages; committing again is a no-op); VirtualFree(MEM_DECOMMIT) gives it back;
//   VirtualFree(MEM_RELEASE) of the reservation's base.
#pragma once

#include <cstdint>
#include <cerrno>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif

// AMD on Linux: ROCm keeps a range's registration in the driver after hipHostUnregister returned success, and the
// driver faults the discarded pages in again some ms later (RX 9070 XT, ROCm 7.1; tools/card_tests/host_lock_probe.cpp).
// So a range given back is also locked, and commit_range opens it again before the next registration.
#if (defined(SAGUARO_USE_HIP) || defined(SAGUARO_HIP_GFX906)) && defined(__linux__) && !defined(SAGUARO_RANGE_LOCK)
#define SAGUARO_RANGE_LOCK 1
#endif

namespace strata::platform {

/// `bytes` of address space, no RAM; nullptr when refused.
inline void* reserve_range(uint64_t bytes) {
#if defined(_WIN32)
    return ::VirtualAlloc(nullptr, (SIZE_T) bytes, MEM_RESERVE, PAGE_READWRITE);
#else
    void* m = ::mmap(nullptr, (size_t) bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return m == MAP_FAILED ? nullptr : m;
#endif
}

/// The whole reservation back (`p`: what reserve_range returned).
inline void release_range(void* p, uint64_t bytes) {
#if defined(_WIN32)
    (void) bytes;
    ::VirtualFree(p, 0, MEM_RELEASE);
#else
    ::munmap(p, (size_t) bytes);
#endif
}

/// Back [p, p + bytes) before the driver registers it.  Windows commits (zeroed pages); elsewhere nothing to do - the
/// register faults the pages in.  False: the OS refused (Windows: the commit limit).
inline bool commit_range(void* p, uint64_t bytes) {
#if defined(_WIN32)
    return ::VirtualAlloc(p, (SIZE_T) bytes, MEM_COMMIT, PAGE_READWRITE) != nullptr;
#elif defined(SAGUARO_RANGE_LOCK)
    return ::mprotect(p, (size_t) bytes, PROT_READ | PROT_WRITE) == 0;   // (discard_range locked it)
#else
    (void) p, (void) bytes;
    return true;
#endif
}

/// Give [p, p + bytes)'s RAM back (after it is unregistered); the addresses stay reserved, read as zero when backed again.
/// 0 when the RAM went back; the errno when the OS refused - the pages then STAY populated, so the caller must count
/// them as still held, not given back (the trim's give-back line names the refused bytes: amd-host-trim-keeps-ram).
/// Windows: VirtualFree's failure code (GetLastError); 0 on success.
inline int discard_range(void* p, uint64_t bytes) {
#if defined(_WIN32)
    return ::VirtualFree(p, (SIZE_T) bytes, MEM_DECOMMIT) ? 0 : (int) ::GetLastError();
#else
#if defined(SAGUARO_RANGE_LOCK)
    if (::mprotect(p, (size_t) bytes, PROT_NONE) != 0) return errno;
#endif
    return ::madvise(p, (size_t) bytes, MADV_DONTNEED) == 0 ? 0 : errno;
#endif
}

}  // namespace strata::platform
