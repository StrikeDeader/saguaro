// src/kernels/metal/launch.hpp - what the Metal launchers share: compile and dispatch a kernel, the null-stream sync, and
// host memory's address on the GPU.
#pragma once

#include "saguaro_qfn/gpu/metal.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace maya::kernels::metal {
namespace gpu = strata::gpu;

inline void check(const std::string& what, gpu::Error e) {
    if (e != gpu::kSuccess) throw std::runtime_error(what + ": " + gpu::error_string(e));
}

/// `library` names the MSL source (compiled once); the grid is in threadgroups, as a CUDA launch's is in blocks.
template <class A>
void launch(const char* library, const char* source, const std::string& fn, const A& args, gpu::metal::Grid groups,
            uint32_t threads, void* stream) {
    std::string err;
    MTL::ComputePipelineState* p = gpu::metal::pipeline(library, source, fn.c_str(), err);
    if (!p) throw std::runtime_error(std::string(library) + " " + fn + ": " + err);
    check(fn, gpu::metal::dispatch((gpu::Stream) stream, p, &args, sizeof args, groups, {threads, 1, 1}));
}

/// A null stream means the caller reads the result next, as on CUDA.
inline void sync(const char* what, void* stream) {
    if (!stream) check(what, gpu::device_synchronize());
}

/// The address a kernel reads `p` at: device memory as it is, pinned host memory by its buffer's GPU address (its CPU
/// address means nothing there), null for memory the GPU cannot reach.
template <class T>
const T* gpu_view(const T* p) {
    int kind = 0, dev = -1;
    if (gpu::pointer_kind(p, &kind, &dev) != gpu::kSuccess || kind == 0) return nullptr;
    if (kind == 2) return p;
    void* d = nullptr;
    check("host_device_pointer", gpu::host_device_pointer(&d, (void*) p));
    return (const T*) d;
}

/// Staged host data where a kernel can read it: pinned staging in place (a copy would end the step's compute encoder),
/// anything else through the caller's device buffer.
template <class T>
const T* staged(const T* host, T* dev, size_t n, void* stream) {
    if (const T* p = gpu_view(host)) return p;
    check("staging copy", gpu::memcpy_async(dev, host, n * sizeof(T), gpu::kHostToDevice, (gpu::Stream) stream));
    return dev;
}

}  // namespace maya::kernels::metal
