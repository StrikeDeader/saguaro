// src/ds4/ds4_startup.cpp - what saguaro-ds4 sets up before its model loads, moved out of ds4_main.cpp as it was, so
// that the model host (models/ds4/ds4_runtime.cpp) starts the engine the same way.
#include "ds4_startup.hpp"

#include "ds4_arch_defaults.hpp"
#include "ds4_evt.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <timeapi.h>
#pragma comment(lib, "winmm.lib")
#else
#include <unistd.h>
#include <cerrno>
#if defined(__linux__)
#include <sys/syscall.h>
#endif
#endif

namespace maya::ds4 {

// setenv(name, value, 0) on every OS: MSVC has no setenv (_putenv_s, only while the name is unset)
static void env_default(const char* name, const char* value) {
#if defined(_WIN32)
    if (std::getenv(name) == nullptr) _putenv_s(name, value);
#else
    setenv(name, value, 0);
#endif
}

// DeepSeek's shipped expert profile (data/expert-profile-ds4.bin, tools/ds4/profile.py), found from this program's own
// path (build-*/maya-ds4 beside data/) or the working folder; "" where there is none
static std::string shipped_profile(const char* argv0) {
    namespace fs = std::filesystem;
    std::string self;
#if defined(_WIN32)
    char buf[MAX_PATH * 4];
    const DWORD n = GetModuleFileNameA(nullptr, buf, (DWORD) sizeof buf);
    if (n > 0 && n < sizeof buf) self.assign(buf, n);
#else
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n > 0) self.assign(buf, (size_t) n);
#endif
    if (self.empty() && argv0 != nullptr) self = argv0;
    std::vector<fs::path> at;
    std::error_code ec;
    if (!self.empty()) {
        const fs::path dir = fs::path(self).parent_path();
        for (const fs::path& up : {dir, dir.parent_path(), dir.parent_path().parent_path()})
            if (!up.empty()) at.push_back(up / "data" / "expert-profile-ds4.bin");
    }
    at.push_back(fs::path("data") / "expert-profile-ds4.bin");
    for (const fs::path& p : at)
        if (fs::is_regular_file(p, ec)) return p.string();
    return "";
}

void startup_profile(Options& o, const char* argv0) {
    o.profile = o.pack + "/expert-profile.bin";
    o.profile_seed = shipped_profile(argv0);
}

void startup_env() {
    // DS4_MODULE_WARM=1: lazy loading with this binary's kernels loaded at each device's start (Impl): cuBLAS's sm_75
    // kernels (~125 MB a card) then load only as used - that much more VRAM for experts than EAGER below
    if (maya::ds4::module_warm_on() && std::getenv("CUDA_MODULE_LOADING") == nullptr) env_default("CUDA_MODULE_LOADING", "LAZY");
    // DS4_READ_HELP: every kernel loaded at CUDA's start - a lazy first launch on a card waits for the card while it
    // spins on a hand-off that waits for the launching thread (two threads in cuLaunchKernel, the read stopped; 11-09)
    if (const char* rh = std::getenv("SAGUARO_DS4_READ_HELP"); rh != nullptr && rh[0] != '\0' && std::getenv("CUDA_MODULE_LOADING") == nullptr)
        env_default("CUDA_MODULE_LOADING", "EAGER");
    if (const char* rh = std::getenv("SAGUARO_DS4_READ_HELP"); rh != nullptr && rh[0] != '\0')
        env_default("SAGUARO_DS4_XFER_WAIT1", "1");   // (the helper's kernels need SMs beside a card's hand-off waits)
#if defined(__linux__)
    // the kernel's NUMA balancing (kernel.numa_balancing=1) scans memory whose policy migrates on fault: every thread
    // then takes hinting faults - the launch thread hundreds a second, the CPU lane's workers on their shared scratch,
    // each phase as slow as its straggler (a 2-socket Xeon: 3k faults/s decoding).  MPOL_LOCAL as the task policy,
    // before any thread (they inherit it), allocates as the default does but takes the process out of the scan.
    // DS4_NUMA_BALANCE=1: left to the kernel.  (A container needs SYS_NICE for set_mempolicy / mbind.)
    // A policy the user set (numactl --interleave / --membind around the engine) is left as it is: only the default one
    // is replaced.
    int pol_mode = 0;
    const bool pol_default = syscall(SYS_get_mempolicy, &pol_mode, nullptr, 0, nullptr, 0) != 0 || pol_mode == 0;
    if (const char* nb = std::getenv("SAGUARO_DS4_NUMA_BALANCE"); pol_default && (nb == nullptr || std::atoi(nb) == 0))
        if (syscall(SYS_set_mempolicy, 4 /* MPOL_LOCAL */, nullptr, 0) != 0)
            std::fprintf(stderr, "saguaro ds4: set_mempolicy(MPOL_LOCAL) failed (%s): NUMA balancing still scans the engine\n",
                         std::strerror(errno));
#endif
    // cuBLAS gives the same bits run after run only with one stream active or with its workspace pinned (its notes on
    // reproducibility): the chunked prompt path's GEMMs run beside the copy and hc streams, and without this each
    // process could pick other kernels - a long prompt's logits differing from one start to the next.  Before any
    // cuBLAS handle; a setting the caller made stays
    if (std::getenv("CUBLAS_WORKSPACE_CONFIG") == nullptr) {
#if defined(_WIN32)
        _putenv_s("CUBLAS_WORKSPACE_CONFIG", ":4096:8");
#else
        setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8", 0);
#endif
    }
#if defined(_WIN32)
    // Windows sleeps in 15.6 ms ticks unless a process asks for finer ones: the CPU lane's service thread naps
    // (sleep_for 20 us) between tokens, and the device's first wait of the next token then waits out the tick.
    // SAGUARO_DS4_TIMER_MS=0: leave the system's resolution alone.
    {
        const char* v = std::getenv("SAGUARO_DS4_TIMER_MS");
        const int ms = v != nullptr ? std::atoi(v) : 1;
        if (ms > 0) timeBeginPeriod((UINT) ms);
    }
#endif
}

void startup_arch_defaults() {
    // The per-architecture defaults tables (src/ds4/ds4_arch_defaults.hpp; PLAN-ds4-arch-tables.md, Brief 2
    // of ref/REPORT-ds4-qfn-ideas.md): applied before the model's load reads any switch (they are read at
    // load), and only when every visible device has the one architecture - a mixed box keeps the old
    // defaults, QFN's generate.cpp's rule for its own tables (the HIP branch tightens QFN's device-0-alone
    // call the same way: a per-arch table on a mixed box would set the wrong arch's defaults).  A setting
    // the user made wins whatever it is (the tables' apply skips what is set).
#if defined(MAYA_USE_HIP)
    {
        int nd = 0;
        if (cudaGetDeviceCount(&nd) == cudaSuccess && nd > 0) {
            cudaDeviceProp ad{};
            if (cudaGetDeviceProperties(&ad, 0) == cudaSuccess) {
                bool same = true;
                for (int d = 1; same && d < nd; ++d) {
                    cudaDeviceProp od{};
                    same = cudaGetDeviceProperties(&od, d) == cudaSuccess &&
                           std::strncmp(od.gcnArchName, ad.gcnArchName, 7) == 0;
                    if (!same) (void) cudaGetLastError();
                }
                if (same) maya::ds4::apply_ds4_defaults(ad.gcnArchName);
            } else {
                (void) cudaGetLastError();
            }
        } else {
            (void) cudaGetLastError();
        }
    }
#else
    {   // (QFN's generate.cpp's CUDA block, the same shape: every visible card the one compute capability)
        int nd = 0;
        if (cudaGetDeviceCount(&nd) == cudaSuccess && nd > 0) {
            int m0 = 0, n0 = 0;
            bool same = cudaDeviceGetAttribute(&m0, cudaDevAttrComputeCapabilityMajor, 0) == cudaSuccess &&
                        cudaDeviceGetAttribute(&n0, cudaDevAttrComputeCapabilityMinor, 0) == cudaSuccess;
            for (int d = 1; same && d < nd; ++d) {
                int m = 0, n = 0;
                same = cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                       cudaDeviceGetAttribute(&n, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess && m == m0 && n == n0;
            }
            if (same) maya::ds4::apply_ds4_defaults(m0, n0);
        }
        (void) cudaGetLastError();
    }
#endif
}

void startup_reserve(Options& o) {
    if (maya::ds4::module_warm_on()) {   // (room kept for kernels still loaded lazily later: cuBLAS's; DS4_MODULE_WARM_MB)
        const char* v = std::getenv("SAGUARO_DS4_MODULE_WARM_MB");
        o.reserve_mib += v != nullptr ? std::max(0, std::atoi(v)) : 16;
    }
}

}  // namespace maya::ds4
