// include/saguaro_qfn/kernels/grid_pad.hpp - RDNA4 (gfx12) matvec launch-geometry padding (Strata #2492, gho-cl0de, port).
//
// "Some RDNA 4 matvec launches stall near a whole multiple of the GPU's wave slots.  STRATA_GRID_PAD=1 adds
// workgroups that exit before touching output rows."  Our SAGUARO_GRID_PAD=1 does the same for the native MMVQ and
// bf16 mmvf families (native_mmvq.cu, native_bf16.cu): a launch whose grid sits exactly on, or within `window`
// blocks below, a whole multiple of the device's wave slots is padded past it with workgroups the kernels' entry
// guards retire before any row indexing, so no output bit depends on the padding (the guards already existed for
// partial last blocks; the wave kernel's `row0 >= n_out` return is the same idiom).  The padded grid is bounded by
// the device geometry: at most one wave slot plus `window + 1` workgroups are ever added, and the slots themselves
// come from the device's own multiProcessorCount / maxThreadsPerMultiProcessor / warpSize.
//
// Opt-in, DEFAULT OFF: upstream measured +14.6-22% decode on an RX 9070 XT and an R9700 (ROCm 7.14.1); our box runs
// ROCm 7.1.0 and the A/B on our stack is the decision gate (REPORT-port-grid-pad.md) - the default moves only if
// the card test proves exact and faster (house rule), joining the gfx12 defaults table (arch_defaults.cpp) then.
// CUDA builds and every non-gfx12 AMD part keep their launch geometry: grid_pad_apply() is the identity there.
#pragma once

#include <cstdlib>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_runtime.h>

#include "saguaro_qfn/kernels/gfx_arch.hpp"
#endif

namespace strata::kernels {

/// SAGUARO_GRID_PAD=1 turns the padding on; unset or anything else keeps the unpadded geometry.  Read per call
/// (a getenv; the launches are tens of microseconds), so a test can toggle it.
inline bool grid_pad_on() {
    const char* v = std::getenv("SAGUARO_GRID_PAD");
    return v != nullptr && v[0] == '1';
}

/// The device's wave slots from its own geometry: multiProcessorCount CUs times the wavefronts a CU holds
/// (maxThreadsPerMultiProcessor / wave size).  0 when any input is missing or absurd - the caller keeps the grid.
inline unsigned grid_pad_slots(int multi_processor_count, int max_threads_per_multi_processor, int wave_size) {
    if (multi_processor_count <= 0 || max_threads_per_multi_processor <= 0 || wave_size <= 0) return 0;
    const long long per_cu = max_threads_per_multi_processor / wave_size;
    if (per_cu <= 0) return 0;
    const long long total = per_cu * multi_processor_count;
    return total > 0x3fffffffLL ? 0x3fffffffu : static_cast<unsigned>(total);
}

/// The padded workgroup count for a launch of `blocks`.  A grid is "near a whole multiple of the wave slots" when
/// it sits exactly on one (rem == 0) or within `window` blocks below it; such a launch is padded to `window + 1`
/// blocks PAST the nearest multiple at or above the grid - past it, not onto it, or the stall point returns.  The
/// added workgroups never exceed one slot plus `window + 1` (the geometry bound), and a grid farther than `window`
/// below a multiple keeps its geometry.  The extra workgroups return at the kernel's entry guard, so the padded
/// launch computes the same bits as the unpadded one.
inline unsigned grid_pad_blocks(unsigned blocks, unsigned slots, unsigned window = 2) {
    if (blocks == 0 || slots == 0) return blocks;
    const unsigned rem = blocks % slots;
    if (rem != 0 && rem < slots - window) return blocks;
    const unsigned to_multiple = rem == 0 ? 0 : slots - rem;
    return blocks + to_multiple + window + 1;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
/// `blocks` padded when SAGUARO_GRID_PAD=1 and this device is gfx12 (RDNA4); otherwise `blocks` unchanged - the
/// switch off, a CUDA build (the gcnArchName probe is a ROCm extension, so the device query is HIP-only and a CUDA
/// build keeps its geometry), another arch, or a geometry query that fails.  The slots are queried once per device
/// (the dev_class idiom of native_mmvq.cu): state 0 unknown, -1 no padding, >0 slots.
inline unsigned grid_pad_apply(unsigned blocks) {
#if defined(__HIPCC__)
    if (!grid_pad_on()) return blocks;
    static int state[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return blocks;
    if (state[dev] == 0) {
        state[dev] = -1;
        cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess && gfx_arch_is_gfx12(p.gcnArchName))
            state[dev] = static_cast<int>(grid_pad_slots(p.multiProcessorCount, p.maxThreadsPerMultiProcessor, p.warpSize));
        cudaGetLastError();
    }
    return state[dev] > 0 ? grid_pad_blocks(blocks, static_cast<unsigned>(state[dev])) : blocks;
#else
    return blocks;   // CUDA build: cudaDeviceProp has no gcnArchName (a ROCm extension) - the geometry stays as launched
#endif
}
#endif

}  // namespace strata::kernels
