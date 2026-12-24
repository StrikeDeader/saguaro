#pragma once
// Included only by HIP builds. CUDA builds use NVIDIA headers. This is Saguaro's ONE CUDA->HIP layer, and the
// entry every engine's HIP build force-includes or intercepts: the root tree's build force-includes it
// (cmake/hip_backend.cmake), engines/qfn's wave32 build force-includes it between its own hip_qfn_pre/post.h
// (engines/qfn/cmake/hip_backend.cmake), and engines/qfn's gfx906 build (SAGUARO_HIP_GFX906) puts this
// directory first on the include path, so its <cuda_runtime.h> include lands here. The SAGUARO_HIP_GFX906
// branches carry the map engines/qfn's gfx906 path had in its own copy
// (engines/qfn/include/saguaro_qfn/platform/hip_compat/, deleted by the merge - PLAN-p1-hip-compat item 2); each
// build preprocesses to the same calls as before (the -E probe of the merge report's section 3).
#if defined(MAYA_HIP_WAVE64) || defined(SAGUARO_HIP_GFX906)
// On wave64 cards (gfx908; and the gfx906 compat path) HIP's own warp-sync builtins would run across the whole
// 64-lane wavefront and break every kernel's reduction order; disable them and let the logical-32-lane-half
// mapping (intrinsics.hpp) take over. Must come before hip_runtime.h. Wave32 builds leave HIP's builtins
// alone: they compile exactly as before.
#ifndef HIP_DISABLE_WARP_SYNC_BUILTINS
#define HIP_DISABLE_WARP_SYNC_BUILTINS 1
#endif
#endif
#include <hip/hip_runtime.h>
#if defined(SAGUARO_HIP_GFX906)
// (the gfx906 set's own includes, verbatim from the deleted strata_hip.h: its cuda_fp16.h / cuda_runtime.h /
// cublas_v2.h entries all began there, so a source that included any of them had the whole set)
#include <hip/hip_fp16.h>

#include <cstdint>
#include <cstdlib>
#endif
// CUDA's annotation avoids per-thread copies of const kernel parameters. HIP
// passes the same const values without this CUDA-only optimization annotation.
#ifndef __grid_constant__
#define __grid_constant__
#endif
// Do not let HIP's legacy macro corrupt libstdc++ attribute names.
#ifdef __noinline__
#undef __noinline__
#endif
#if defined(SAGUARO_HIP_GFX906)
// (the gfx906 set spells the opt-in limit's fallback itself; the other builds take HIP's constant as it is)
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeSharedMemPerBlockOptin
#else
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeMaxSharedMemoryPerBlock
#endif
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrMaxThreadsPerMultiProcessor hipDeviceAttributeMaxThreadsPerMultiProcessor
#define cudaDevAttrClockRate hipDeviceAttributeClockRate
#define cudaDevAttrKernelExecTimeout hipDeviceAttributeKernelExecTimeout
#define cudaDevAttrMemoryClockRate hipDeviceAttributeMemoryClockRate
#define cudaDevAttrGlobalMemoryBusWidth hipDeviceAttributeMemoryBusWidth
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define cudaDevAttrCanUseHostPointerForRegisteredMem hipDeviceAttributeCanUseHostPointerForRegisteredMem
#define cudaDevAttrIntegrated hipDeviceAttributeIntegrated
#if defined(SAGUARO_HIP_GFX906)
// The shared-memory opt-in limit: some HIP versions report 0 for it on GCN cards; the real ceiling there is
// the plain per-block limit (64 KB of LDS on gfx906).
inline hipError_t strata_device_get_attribute(int* v, hipDeviceAttribute_t a, int dev) {
    hipError_t e = hipDeviceGetAttribute(v, a, dev);
    if (e == hipSuccess && a == hipDeviceAttributeSharedMemPerBlockOptin && *v <= 0)
        e = hipDeviceGetAttribute(v, hipDeviceAttributeMaxSharedMemoryPerBlock, dev);
    return e;
}
#define cudaDeviceGetAttribute strata_device_get_attribute
#else
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#endif
#define cudaDeviceGetPCIBusId hipDeviceGetPCIBusId
#define cudaDeviceGetStreamPriorityRange hipDeviceGetStreamPriorityRange
#define cudaDeviceCanAccessPeer hipDeviceCanAccessPeer
#define cudaDeviceEnablePeerAccess hipDeviceEnablePeerAccess
#define cudaDeviceDisablePeerAccess hipDeviceDisablePeerAccess
#define cudaErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled
#define cudaMemcpyPeerAsync hipMemcpyPeerAsync
#define cudaMemcpyPeer hipMemcpyPeer
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
#define cudaDeviceProp hipDeviceProp_t
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDriverGetVersion hipDriverGetVersion
#define cudaErrorNotReady hipErrorNotReady
#define cudaErrorUnknown hipErrorUnknown
#define cudaErrorInvalidConfiguration hipErrorInvalidConfiguration
#define cudaErrorMemoryAllocation hipErrorOutOfMemory
#define cudaErrorStreamCaptureUnsupported hipErrorStreamCaptureUnsupported
#define cudaError_t hipError_t
#define cudaEventCreate hipEventCreate
#define cudaEventBlockingSync hipEventBlockingSync
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventBlockingSync hipEventBlockingSync
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventQuery hipEventQuery
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEvent_t hipEvent_t
#define cudaFree hipFree
#if defined(SAGUARO_HIP_GFX906)
#define cudaFreeHost hipHostFree
#else
#define cudaFreeHost hipFreeHost
#endif
#if defined(SAGUARO_HIP_GFX906)
// Mapped host memory is how the GPU and the CPU talk inside a running graph (the doorbells, the CPU experts'
// results, the verify flags): a kernel spins on a word the CPU writes, and the CPU on a word the kernel writes.
// On AMD that needs FINE-GRAINED (coherent) memory - coarse-grained host memory may sit in the GPU's L2 for the
// whole kernel and the spin never sees the other side.  So every mapped allocation is made coherent here.
inline hipError_t strata_host_alloc(void** p, size_t bytes, unsigned int flags) {
    if (flags & hipHostMallocMapped) flags |= hipHostMallocCoherent;
    return hipHostMalloc(p, bytes, flags);
}
template <typename T> inline hipError_t strata_host_alloc(T** p, size_t bytes, unsigned int flags) {
    return strata_host_alloc(reinterpret_cast<void**>(p), bytes, flags);
}
#define cudaHostAlloc strata_host_alloc
#elif defined(MAYA_HIP_WAVE64)
// Mapped host memory is how the GPU and the CPU talk inside a running graph (the doorbells, the staging buffers):
// a kernel spins on a word the CPU writes and the CPU on a word the kernel writes. On AMD that needs
// FINE-GRAINED (coherent) memory — coarse-grained host memory may sit in the GPU's L2 for the whole kernel and
// the spin never sees the other side. Wave64 builds make every mapped allocation coherent; wave32 builds keep
// the plain hipHostMalloc of old (the Strix Halo / RDNA and APU paths depend on that behaviour).
inline hipError_t cudaHostAlloc(void** p, size_t bytes, unsigned int flags) {
    if (flags & hipHostMallocMapped) flags |= hipHostMallocCoherent;
    return hipHostMalloc(p, bytes, flags);
}
template <typename T>
inline hipError_t cudaHostAlloc(T** p, size_t bytes, unsigned int flags) {
    return cudaHostAlloc(reinterpret_cast<void**>(p), bytes, flags);
}
#else
#define cudaHostAlloc hipHostMalloc
#endif  // SAGUARO_HIP_GFX906 / MAYA_HIP_WAVE64
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaGetDevice hipGetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphExec_t hipGraphExec_t
#define cudaGraphGetNodes hipGraphGetNodes
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphUpload hipGraphUpload
#define cudaGraph_t hipGraph_t
#if defined(SAGUARO_HIP_GFX906)
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaHostAllocPortable hipHostMallocPortable
#else
#define cudaHostAllocDefault hipHostAllocDefault
#define cudaHostAllocMapped hipHostAllocMapped
#define cudaHostAllocPortable hipHostAllocPortable
#endif
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaHostRegister hipHostRegister
#define cudaHostRegisterMapped hipHostRegisterMapped
#define cudaHostRegisterPortable hipHostRegisterPortable
#define cudaHostUnregister hipHostUnregister
#define cudaLaunchCooperativeKernel hipLaunchCooperativeKernel
#define cudaLaunchHostFunc hipLaunchHostFunc
#define cudaLaunchKernel hipLaunchKernel
#define cudaMalloc hipMalloc
#if defined(SAGUARO_HIP_GFX906)
#define cudaMallocHost(ptr, size) hipHostMalloc(ptr, size, hipHostMallocDefault)
#else
#define cudaMallocHost(...) (::maya::hip_compat::malloc_host(__VA_ARGS__))
#endif
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemcpy hipMemcpy
#define cudaMemcpy2D hipMemcpy2D
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaMemcpyKind hipMemcpyKind
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyKind hipMemcpyKind
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaPeekAtLastError hipPeekAtLastError
#define cudaRuntimeGetVersion hipRuntimeGetVersion
#define cudaSetDevice hipSetDevice
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureStatus hipStreamCaptureStatus
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamCreateWithPriority hipStreamCreateWithPriority
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamLegacy hipStreamLegacy
#define cudaStreamQuery hipStreamQuery
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStream_t hipStream_t
#define cudaSuccess hipSuccess
// (engines/qfn's names)
#define cudaFuncAttributePreferredSharedMemoryCarveout hipFuncAttributePreferredSharedMemoryCarveout
#define cudaHostRegisterDefault hipHostRegisterDefault
#define cudaHostRegisterReadOnly hipHostRegisterReadOnly
#if defined(SAGUARO_HIP_GFX906)
#define cudaHostAllocWriteCombined hipHostMallocWriteCombined
#else
#define cudaHostAllocWriteCombined hipHostAllocWriteCombined
#endif
#define cudaStreamCaptureMode hipStreamCaptureMode
#define cudaStreamCaptureModeGlobal hipStreamCaptureModeGlobal
#define cudaStreamCaptureModeRelaxed hipStreamCaptureModeRelaxed
#define cudaPointerAttributes hipPointerAttribute_t
#define cudaPointerGetAttributes hipPointerGetAttributes
#define cudaMemoryTypeHost hipMemoryTypeHost
#define cudaMemoryTypeDevice hipMemoryTypeDevice
#define cudaMemoryTypeManaged hipMemoryTypeManaged
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorNotSupported hipErrorNotSupported
#define cudaEventDefault hipEventDefault
#define cudaGetErrorName hipGetErrorName
// The gfx906 set's own names (the deleted strata_hip.h): the device-scheduling flags, the graph-node queries
// and the device-flags setter, which the other builds' sources never call.
#if defined(SAGUARO_HIP_GFX906)
#define cudaGraphNode_t hipGraphNode_t
#define cudaStreamCaptureStatusActive hipStreamCaptureStatusActive
#define cudaDeviceScheduleSpin hipDeviceScheduleSpin
#define cudaDeviceScheduleYield hipDeviceScheduleYield
#define cudaDeviceScheduleBlockingSync hipDeviceScheduleBlockingSync
#define cudaDeviceMapHost hipDeviceMapHost
// CUDA's cudaSharedmemCarveoutMaxShared is a percentage (100 = give the block all of the carveout); HIP has no
// counterpart constant, so spell it out (the carveout attribute takes an int percentage).
#define cudaSharedmemCarveoutMaxShared 100
#define cudaSetDeviceFlags hipSetDeviceFlags
#define cudaGraphNodeType hipGraphNodeType
#define cudaGraphNodeGetType hipGraphNodeGetType
#define cudaGraphNodeTypeKernel hipGraphNodeTypeKernel
#define cudaGraphNodeTypeMemcpy hipGraphNodeTypeMemcpy
#define cudaGraphNodeTypeMemset hipGraphNodeTypeMemset
#define cudaKernelNodeParams hipKernelNodeParams
#define cudaGraphKernelNodeGetParams hipGraphKernelNodeGetParams
#endif
#if !defined(SAGUARO_HIP_GFX906)
namespace maya::hip_compat {
template <typename T>
inline hipError_t malloc_host(T** pointer, size_t bytes) {
    return hipHostMalloc(reinterpret_cast<void**>(pointer), bytes, hipHostMallocDefault);
}
}  // namespace maya::hip_compat
#endif
#if defined(SAGUARO_HIP_GFX906)
inline hipError_t cudaFuncGetName(const char** name, const void*) { *name = nullptr; return hipErrorNotSupported; }
#endif
// A function, not a macro: the call sites pass kernels as cudaFuncSetAttribute(kernel<A, B, C>, ...) and a
// function-like macro would split its arguments on the commas inside the template argument list (0.1.38's
// hip_compat/cuda_runtime.h had this as a template function too; the macro broke fused_gr.cu on ROCm 7.2.1).
template <typename Kernel>
inline hipError_t cudaFuncSetAttribute(Kernel kernel, hipFuncAttribute attribute, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void*>(kernel), attribute, value);
}
#if defined(SAGUARO_HIP_GFX906)
inline hipError_t cudaGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph, unsigned long long flags) {
    return hipGraphInstantiateWithFlags(exec, graph, flags);
}
inline hipError_t cudaGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph, hipGraphNode_t* err_node,
                                       char* log, size_t log_size) {
    return hipGraphInstantiate(exec, graph, err_node, log, log_size);
}
#else
inline hipError_t cudaGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph, unsigned long long flags) {
    return hipGraphInstantiateWithFlags(exec, graph, flags);
}
inline hipError_t cudaGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph,
                                     hipGraphNode_t* error, char* log, size_t size) {
    return hipGraphInstantiate(exec, graph, error, log, size);
}
#endif
#if defined(SAGUARO_HIP_GFX906)
// cudaInitDevice(dev, deviceFlags, flags): initialise a device and its scheduling flags WITHOUT making it the
// current device (CUDA's contract; the layer split relies on it - a changed current device put GPU 0's expert
// cache on GPU 1).
inline hipError_t cudaInitDevice(int device, unsigned int device_flags, unsigned int /*flags*/) {
    int prev = 0;
    hipError_t e = hipGetDevice(&prev);
    if (e != hipSuccess) return e;
    e = hipSetDevice(device);
    if (e != hipSuccess) return e;
    if (hipSetDeviceFlags(device_flags) != hipSuccess) (void) hipGetLastError();   // context already active
    return hipSetDevice(prev);
}
#endif
#define __trap() __builtin_trap()   // the compiled-out sm_80 paths (never selected on AMD)
#define cudaMemcpyToSymbol(symbol, ...) hipMemcpyToSymbol(HIP_SYMBOL(symbol), __VA_ARGS__)
#define cudaMemcpyToSymbolAsync(symbol, ...) hipMemcpyToSymbolAsync(HIP_SYMBOL(symbol), __VA_ARGS__)
#define cudaMemcpyFromSymbol(dst, symbol, ...) hipMemcpyFromSymbol(dst, HIP_SYMBOL(symbol), __VA_ARGS__)

#include "intrinsics.hpp"
