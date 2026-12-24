// src/core/device.cu - P2.S1: the CUDA side of the runtime core.
#include "saguaro/core/device.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace maya::core {

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw CudaError(std::string(what) + ": " + cudaGetErrorString(e), (int) e);
    }
}

// A NaN pattern, not zero.  Zeros read from uninitialised memory are indistinguishable from real zeros in a
// dequantized weight or a masked attention score, which is exactly the kind of wrong-but-plausible value the
// Phase 1 harnesses kept catching.
__global__ void poison_kernel(float* p, uint64_t n_floats) {
    const uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_floats) p[i] = __int_as_float(0x7fc00000);
}

#if defined(MAYA_USE_HIP)
#if !defined(MAYA_HIP_ARCHS)
#error "MAYA_HIP_ARCHS (the compiled HIP architectures) is set by cmake/hip_backend.cmake"
#endif
// "gfx1201:sramecc-:xnack-" -> "gfx1201"
std::string base_arch(const char* gcn_arch_name) {
    std::string arch(gcn_arch_name);
    const size_t colon = arch.find(':');
    if (colon != std::string::npos) arch.resize(colon);
    return arch;
}

bool compiled_for(const std::string& arch) {
    const std::string list = MAYA_HIP_ARCHS;
    size_t a = 0;
    while (a <= list.size()) {
        size_t b = list.find(',', a);
        if (b == std::string::npos) b = list.size();
        if (!arch.empty() && list.compare(a, b - a, arch) == 0 && b - a == arch.size()) return true;
        a = b + 1;
    }
    return false;
}

std::string arch_problem(const cudaDeviceProp& p, int ordinal) {
    const std::string arch = base_arch(p.gcnArchName);
    const std::string card = "GPU " + std::to_string(ordinal) + " (" + p.name + ", " + arch + ")";
    if (!compiled_for(arch)) {
        return card + " is not an architecture this Saguaro engine was compiled for (" + MAYA_HIP_ARCHS +
               "); compile it for this card (./saguaro.sh --backend hip, or -DCMAKE_HIP_ARCHITECTURES=" + arch +
               ", docs/AMD_SAGUARO.md) or choose another GPU with HIP_VISIBLE_DEVICES";
    }
    if (p.warpSize != 32) {
        // The wave64 compat path (gfx908): the hip_compat layer maps a CUDA warp onto a logical 32-lane half of
        // the 64-lane wavefront, so a wave64 card is fine when the engine was compiled for its exact arch.
        if (p.warpSize != 64) {
            return card + " runs wave" + std::to_string(p.warpSize) + "; Maya's HIP kernels need wave32 (or wave64 via the compat layer)";
        }
    }
    return "";
}
#endif

}  // namespace

const char* compiled_gpu_archs() {
#if defined(MAYA_USE_HIP)
    return MAYA_HIP_ARCHS;
#else
    return "";
#endif
}

// SAGUARO_CUDA_STACK_BYTES: see the declaration in device.hpp.  Strata PR 9092 + #8973's opt-in, ported: the
// driver's default per-thread stack limit stands unless the variable names a positive byte count, and the
// limit is then raised on each device the engine binds (each a context of its own, and cudaDeviceSetLimit is
// per context).  The stack limit decides only whether a kernel whose compiled stack frame is larger than the
// limit launches at all; no kernel's arithmetic reads it, so the switch is 0-ULP by construction.  A value
// BELOW a kernel's frame breaks that kernel's launches - the frames the engines compile to, and the safe
// values, are in docs/SETTINGS.md.
void apply_stack_limit(int ordinal) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    static const long long bytes = [] {
        const char* v = std::getenv("SAGUARO_CUDA_STACK_BYTES");
        if (v == nullptr || v[0] == '\0') return 0LL;   // unset: the driver's default, no call below
        char* end = nullptr;
        const long long n = std::strtoll(v, &end, 10);
        if (end == v || *end != '\0' || n <= 0) {
            std::fprintf(stderr,
                         "saguaro: SAGUARO_CUDA_STACK_BYTES='%s' is not a positive byte count; the driver's stack "
                         "limit stands\n",
                         v);
            return 0LL;
        }
        return n;
    }();
    if (bytes <= 0) return;
    // the one-shot idiom the engines use (qsa_select.cu's said + exchange), one flag a device: applied, or
    // refused, once - the engine binds a card again and again, and the line would repeat with it
    static std::atomic<bool> said[64]{};
    std::atomic<bool>* const flag = (ordinal >= 0 && ordinal < 64) ? &said[ordinal] : nullptr;
    if (flag != nullptr && flag->exchange(true)) return;
    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(ordinal) != cudaSuccess) {
        (void) cudaGetLastError();
        if (flag != nullptr) flag->store(false);   // not applied: a later call may still bind the card
        std::fprintf(stderr, "saguaro: SAGUARO_CUDA_STACK_BYTES=%lld: cannot bind CUDA%d; the driver's stack limit "
                             "stands\n",
                     bytes, ordinal);
        return;
    }
    const cudaError_t e = cudaDeviceSetLimit(cudaLimitStackSize, (size_t) bytes);
    if (previous >= 0) (void) cudaSetDevice(previous);
    if (e != cudaSuccess) {
        if (flag != nullptr) flag->store(false);
        std::fprintf(stderr, "saguaro: SAGUARO_CUDA_STACK_BYTES=%lld: cudaDeviceSetLimit(cudaLimitStackSize) on CUDA%d "
                             "failed: %s; the driver's stack limit stands\n",
                     bytes, ordinal, cudaGetErrorString(e));
        return;
    }
    std::fprintf(stderr, "saguaro: SAGUARO_CUDA_STACK_BYTES=%lld: CUDA%d's kernel stack limit set to %lld bytes a "
                         "thread\n",
                 bytes, ordinal, bytes);
#else
    static const bool warned = [] {
        const char* v = std::getenv("SAGUARO_CUDA_STACK_BYTES");
        if (v != nullptr && v[0] != '\0') {
            std::fprintf(stderr,
                         "saguaro: SAGUARO_CUDA_STACK_BYTES='%s' has no effect on this build - the GPU's stack / "
                         "scratch size is fixed at compile time; ignored\n",
                         v);
            return true;
        }
        return false;
    }();
    (void) warned;
#endif
}

DeviceInfo device_info(int ordinal) {
    int count = 0;
    check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    if (count == 0) {
#if defined(MAYA_USE_HIP)
        throw CudaError(std::string("no HIP device is present; this engine was compiled for ") + MAYA_HIP_ARCHS, -1);
#else
        throw CudaError("no CUDA device is present; this engine needs an NVIDIA GPU (RTX 20 series or newer)", -1);
#endif
    }
    if (ordinal < 0 || ordinal >= count) {
        throw CudaError("device ordinal " + std::to_string(ordinal) + " is out of range (have " +
                            std::to_string(count) + ")",
                        -1);
    }
    DeviceInfo d;
    d.ordinal = ordinal;
    check(cudaSetDevice(ordinal), "cudaSetDevice");
    apply_stack_limit(ordinal);   // SAGUARO_CUDA_STACK_BYTES: the device's stack limit before anything launches on it

    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p, ordinal), "cudaGetDeviceProperties");
    d.name = p.name;
    d.cc_major = p.major;
    d.cc_minor = p.minor;
    d.multi_processor_count = p.multiProcessorCount;

    size_t free_b = 0, total_b = 0;
    check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    d.free_bytes = free_b;
    d.total_bytes = total_b;

    check(cudaDriverGetVersion(&d.driver_version), "cudaDriverGetVersion");
    check(cudaRuntimeGetVersion(&d.runtime_version), "cudaRuntimeGetVersion");

    // The engine supports compute capability 6.0 and newer - the floor CMake and saguaro.py's MIN_CC hold (Pascal
    // experimental, Volta, Turing and newer: the QSA scorer's tf32 mma has a portable fp32-FMA fallback below sm_80,
    // the tensor-core prompt kernels refuse and fall back; upstream 5873ce314).  Compiling for a
    // supported arch is enforced by CMake; RUNNING on an older card is caught here, because a binary can be carried
    // to a machine with an older card and would otherwise silently take whatever path the driver chose.  The HIP
    // backend checks the compiled architecture list and requires wave32 (wave64 gfx908 runs through the
    // hip_compat half-wavefront layer).
#if defined(MAYA_USE_HIP)
    d.arch = base_arch(p.gcnArchName);
    if (const std::string why = arch_problem(p, ordinal); !why.empty()) throw CudaError(why, -1);
#else
    if (d.cc_major * 10 + d.cc_minor < 60) {
        throw CudaError("device " + d.name + " reports compute capability " + std::to_string(d.cc_major) +
                            "." + std::to_string(d.cc_minor) +
                            "; this engine needs compute capability 6.0 or newer (Pascal experimental, Volta / V100, "
                            "RTX 20 / 30 / 40 / 50 series)",
                        -1);
    }
#endif
    return d;
}

DeviceArena::DeviceArena(uint64_t bytes, int ordinal, bool poison)
    : capacity_(bytes), ordinal_(ordinal), poison_(poison) {
    if (bytes == 0) throw CudaError("DeviceArena of 0 bytes", -1);
    check(cudaSetDevice(ordinal), "cudaSetDevice");
    // One allocation for the whole region.  cudaMalloc of a large block is the thing that can fail late, so it
    // happens once, here, before anything depends on it.
    check(cudaMalloc(&base_, (size_t) bytes), "cudaMalloc");
    if (poison_) {
        const int threads = 256;
        const uint64_t n = bytes / sizeof(float);
        const uint64_t blocks = (n + threads - 1) / threads;
        // gridDim.x is 32-bit, so a large region needs a loop.  12 GB of floats is 3e9 elements = 1.2e7
        // blocks, which fits, but the loop keeps it correct for any size rather than for today's sizes.
        const uint64_t max_blocks = 0x7FFFFFFFull;
        for (uint64_t b = 0; b < blocks; b += max_blocks) {
            const uint64_t chunk = (blocks - b < max_blocks) ? (blocks - b) : max_blocks;
            poison_kernel<<<(unsigned) chunk, threads>>>((float*) base_ + b * threads, n - b * threads);
            check(cudaGetLastError(), "poison_kernel");
        }
        check(cudaDeviceSynchronize(), "poison sync");
    }
}

DeviceArena::~DeviceArena() {
    if (base_) cudaFree(base_);          // best effort: a destructor must not throw
}

void* DeviceArena::alloc(uint64_t bytes, uint64_t align) {
    if (bytes == 0) return nullptr;
    if (align == 0 || (align & (align - 1)) != 0) {
        throw CudaError("DeviceArena::alloc alignment must be a power of two", -1);
    }
    const uint64_t start = (used_ + align - 1) & ~(align - 1);
    if (start + bytes > capacity_) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "DeviceArena out of memory: asked for %llu B at offset %llu (align %llu) in a %llu B "
                      "region - the plan from P1.S9 did not close",
                      (unsigned long long) bytes, (unsigned long long) start, (unsigned long long) align,
                      (unsigned long long) capacity_);
        throw CudaError(msg, -1);
    }
    used_ = start + bytes;
    return (char*) base_ + start;
}

}  // namespace maya::core
