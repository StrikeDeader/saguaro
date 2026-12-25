// tools/card_tests/host_trim_probe.cpp - the amd-host-trim-keeps-ram card probe (PLAN-qfn-small-141 step 1d).
//
// The engine's elastic host K/V copies reserve ONE address range for the whole context and pin pieces of it as a
// conversation grows; a trim gives the tail back by unregistering it and madvise(MADV_DONTNEED)-ing the run the new
// prefix no longer covers (layer.cpp host_prefix_reregister_locked's trim branch; the pieces mode's host_unpin_locked
// unpins+madvises piece by piece).  On the RX 9070 XT a finished long chat's RssAnon did not fall after the trim even
// though the ledger's K/V bytes did - the kept RAM is reused when the slot grows (bounded, not a growing leak), but
// small-RAM AMD PCs feel it.  This probe answers, ON THE CARD, why: does the discard's madvise actually return the
// pages after a hipHostUnregister, and does the prefix path (one big registration) behave differently from the pieces
// path (many small ones)?
//
// For BOTH paths it reserves, registers, touches, unregisters, discards and prints RssAnon after each step, then
// cleans up.  It reads its OWN /proc/self/status - never a running engine's smaps (the job's rule).  The manager runs
// it on the RX 9070 XT after the 1.4.0 soak; nothing here starts the engine or touches a model.
//
// Build (AMD - the card this is for):   hipcc -O2 -o host_trim_probe host_trim_probe.cpp
// Build (CUDA, for comparison):         nvcc -O2 -x cu host_trim_probe.cpp -o host_trim_probe
// Run:   ./host_trim_probe [MiB]     (default 1024; the pieces path pins in 2 MiB pieces, the engine's kHostPiece)
//
// Read the output as: after "discarded", RssAnon should fall back to ~the kept head (prefix path) or ~0 (pieces
// path).  If it stays at the peak, the discard did NOT return the pages - then the errno line says whether madvise
// refused, or (rc=0 but RssAnon flat) the pages are still pinned/locked by the driver after the unpin.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <cstdint>

#include <sys/mman.h>

// One source for the two builds, the engine's own shape (mem_route.hpp): the cuda* names on CUDA, the hip* names on
// HIP.  hipcc defines __HIPCC__; nvcc does not, so it takes the CUDA branch.
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_NVIDIA__)
#include <hip/hip_runtime.h>
#define HREG(p, n, f)   hipHostRegister((p), (n), (f))
#define HUNREG(p)       hipHostUnregister(p)
#define HGETDP(a, d, f) hipHostGetDevicePointer((d), (a), (f))
#define HPORTABLE       hipHostRegisterPortable
#define HMAPPED         hipHostRegisterMapped
#define HSETDEV(d)      hipSetDevice(d)
#define HINIT()         hipFree(0)
#define HSUCC           hipSuccess
#define HNAME           "hip"
#else
#include <cuda_runtime.h>
#define HREG(p, n, f)   cudaHostRegister((p), (n), (f))
#define HUNREG(p)       cudaHostUnregister(p)
#define HGETDP(a, d, f) cudaHostGetDevicePointer((d), (a), (f))
#define HPORTABLE       cudaHostRegisterPortable
#define HMAPPED         cudaHostRegisterMapped
#define HSETDEV(d)      cudaSetDevice(d)
#define HINIT()         cudaFree(0)
#define HSUCC           cudaSuccess
#define HNAME           "cuda"
#endif

static const uint64_t kPiece = (uint64_t) 2 << 20;   // the engine's kHostPiece (split_copy.hpp): 2 MiB

// This process's anonymous resident set, in MiB (-1 when it cannot be read).  /proc/self/status, not smaps.
static double rss_anon_mib() {
    std::FILE* f = std::fopen("/proc/self/status", "r");
    if (f == nullptr) return -1.0;
    char line[256];
    double mib = -1.0;
    while (std::fgets(line, sizeof line, f) != nullptr) {
        if (std::strncmp(line, "RssAnon:", 8) == 0) {
            mib = std::atol(line + 8) / 1024.0;   // the field is in kB
            break;
        }
    }
    std::fclose(f);
    return mib;
}

static void mark(const char* what) {
    std::printf("  %-30s RssAnon %8.1f MiB\n", what, rss_anon_mib());
    std::fflush(stdout);
}

// A driver/madvise result line: the rc, and the errno when it failed.
static void say_rc(const char* what, int rc) {
    if (rc == 0) { std::printf("  %s rc=0\n", what); return; }
    char b[192];
    std::snprintf(b, sizeof b, "  %s rc=%d errno=%d (%s)", what, rc, errno, std::strerror(errno));
    std::puts(b);
}

static void* reserve_range(uint64_t bytes) {
    void* m = ::mmap(nullptr, (size_t) bytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return m == MAP_FAILED ? nullptr : m;
}

// The prefix path: ONE registration over the whole range, then the engine's trim - unregister the whole run and
// madvise the tail the new (smaller) prefix no longer covers.  Mirrors host_prefix_reregister_locked.
static void run_prefix(uint64_t bytes) {
    std::printf("== prefix path: one %sHostRegister over the whole range, the trim gives the tail back ==\n", HNAME);
    uint8_t* base = (uint8_t*) reserve_range(bytes);
    if (base == nullptr) { std::printf("  reserve refused (errno %d)\n", errno); return; }
    mark("reserved");
    void* d = nullptr;
    int e = HREG(base, (size_t) bytes, HPORTABLE | HMAPPED);
    say_rc("register", e);
    if (e == HSUCC) {
        int e2 = HGETDP(base, &d, 0);
        std::printf("  device pointer rc=%d (%s)\n", e2, d == (void*) base ? "same address" : "a different alias");
    }
    mark("registered");
    std::memset(base, 1, (size_t) bytes);   // touch: fault every page in (the engine's copies are written as it grows)
    mark("touched");
    const uint64_t lo = bytes / 2;          // the trim keeps the first half (the live prefix), gives the tail back
    say_rc("unregister", HUNREG(base));
    mark("unregistered");
    say_rc("discard tail", ::madvise(base + lo, (size_t) (bytes - lo), MADV_DONTNEED));
    mark("discarded tail");   // RssAnon should now be ~the kept head (lo) if the discard returned the tail
    // give the kept head back too and let the address space go, so the process ends clean
    say_rc("discard head", ::madvise(base, (size_t) lo, MADV_DONTNEED));
    ::munmap(base, (size_t) bytes);
    mark("unmapped");
}

// The pieces path: the range registered in kHostPiece pieces, then every piece unregistered and madvised one by one
// (interleaved, as host_unpin_locked does).  Mirrors the pieces mode's trim.
static void run_pieces(uint64_t bytes) {
    std::printf("== pieces path: %sHostRegister in %llu MiB pieces, each unregistered and discarded ==\n",
                HNAME, (unsigned long long) (kPiece >> 20));
    uint8_t* base = (uint8_t*) reserve_range(bytes);
    if (base == nullptr) { std::printf("  reserve refused (errno %d)\n", errno); return; }
    mark("reserved");
    const uint64_t npieces = (bytes + kPiece - 1) / kPiece;
    uint64_t reg_fail = 0;
    for (uint64_t i = 0; i < npieces; ++i)
        if (HREG(base + i * kPiece, (size_t) kPiece, HPORTABLE | HMAPPED) != HSUCC) ++reg_fail;
    std::printf("  registered %llu pieces (%llu refused)\n", (unsigned long long) npieces, (unsigned long long) reg_fail);
    mark("registered");
    std::memset(base, 1, (size_t) bytes);
    mark("touched");
    const uint64_t every = npieces / 16 ? npieces / 16 : 1;   // a progress sample, so a flat RssAnon is visible mid-way
    uint64_t unreg_fail = 0, disc_fail = 0;
    int last_errno = 0;
    for (uint64_t i = 0; i < npieces; ++i) {
        uint8_t* a = base + i * kPiece;
        if (HUNREG(a) != HSUCC) ++unreg_fail;
        if (::madvise(a, (size_t) kPiece, MADV_DONTNEED) != 0) { ++disc_fail; last_errno = errno; }
        if ((i + 1) % every == 0 || i + 1 == npieces) {
            char b[96];
            std::snprintf(b, sizeof b, "  gave back %llu/%llu pieces", (unsigned long long) (i + 1), (unsigned long long) npieces);
            mark(b);
        }
    }
    if (disc_fail) std::printf("  unregister refusals=%llu discard refusals=%llu (last errno=%d %s)\n",
                               (unsigned long long) unreg_fail, (unsigned long long) disc_fail, last_errno, std::strerror(last_errno));
    else           std::printf("  unregister refusals=%llu discard refusals=0\n", (unsigned long long) unreg_fail);
    mark("all given back");   // RssAnon should now be ~0 if every discard returned its piece
    ::munmap(base, (size_t) bytes);
    mark("unmapped");
}

int main(int argc, char** argv) {
    uint64_t mib = 1024;
    if (argc > 1) {
        long n = std::atol(argv[1]);
        if (n > 0) mib = (uint64_t) n;
    }
    const uint64_t bytes = mib << 20;
    std::printf("host_trim_probe: %llu MiB per path, %s build\n", (unsigned long long) mib, HNAME);
    mark("start");
    // a context, as the engine has one (the registration's device mapping needs it; the probe still runs without)
    if (HSETDEV(0) != HSUCC) std::printf("  (set device failed - continuing)\n");
    if (HINIT() != HSUCC) std::printf("  (context init failed - continuing; the driver may not map the pages)\n");
    run_prefix(bytes);
    run_pieces(bytes);
    mark("end");
    return 0;
}