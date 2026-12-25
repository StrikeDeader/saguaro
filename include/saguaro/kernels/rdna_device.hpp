// include/saguaro/kernels/rdna_device.hpp - host side of a HIP build: does the current device run the gfx12 (RDNA 4,
// wave32) kernel bodies.  A CUDA build answers no.
#pragma once

#include <cuda_runtime.h>

#include <cstring>

namespace maya::kernels {

/// glm_mmvq.hpp's card class of a gfx12 device, beside CUDA's compute capabilities (75, 61, ...).
inline constexpr int kCcRdna4 = 1200;

inline bool rdna4_device() {
#if defined(__HIPCC__)
    static int ok[16] = {};   // 0 unknown, 1 yes, -1 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;
        ok[dev] = std::strncmp(prop.gcnArchName, "gfx12", 5) == 0 ? 1 : -1;
    }
    return ok[dev] > 0;
#else
    return false;
#endif
}

}  // namespace maya::kernels
