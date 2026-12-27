// runtime/mem/src/part_memory_device.cpp - the device seat of part_memory.hpp. Allocation through the
// mem::Backend (MEM-1: backend_cuda.cpp holds the raw calls); the copies and the zero fill through the device
// runtime. One source for CUDA, HIP (include/saguaro/hip_compat) and gpu::fake (src/gpu/fake/compat).
#include "saguaro/mem/backend.hpp"
#include "saguaro/mem/part_memory.hpp"

#include <cuda_runtime.h>

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace saguaro::mem {
namespace {

class DevicePartMemory final : public PartMemory {
public:
    DevicePartMemory() : be_(make_cuda_backend()) {}

    void* alloc(int dev, size_t bytes) override {
        if (dev < 0) return std::calloc(bytes ? bytes : 1, 1);
        if (cudaSetDevice(dev) != cudaSuccess) return nullptr;
        void* p = nullptr;
        if (be_->alloc_device(dev, bytes ? bytes : 1, &p) != BackendError::ok) return nullptr;
        if (cudaMemset(p, 0, bytes ? bytes : 1) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
            be_->free_device(p);
            return nullptr;
        }
        return p;
    }
    void release(void* p, int dev) override {
        if (p == nullptr) return;
        if (dev < 0) {
            std::free(p);
            return;
        }
        cudaSetDevice(dev);
        be_->free_device(p);
    }
    void* alloc_pinned(size_t bytes) override {
        void* p = nullptr;
        if (be_->alloc_host(bytes ? bytes : 1, true, &p) != BackendError::ok || p == nullptr) return nullptr;
        std::memset(p, 0, bytes ? bytes : 1);
        return p;
    }
    void release_pinned(void* p) override {
        if (p != nullptr) be_->free_host(p);
    }
    bool copy(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes) override {
        if (bytes == 0) return true;
        if (dst_dev < 0 && src_dev < 0) {
            std::memmove(dst, src, bytes);
            return true;
        }
        const cudaMemcpyKind k = dst_dev < 0 ? cudaMemcpyDeviceToHost
                                 : src_dev < 0 ? cudaMemcpyHostToDevice
                                               : cudaMemcpyDeviceToDevice;
        if (cudaSetDevice(dst_dev >= 0 ? dst_dev : src_dev) != cudaSuccess) return false;
        return cudaMemcpy(dst, src, bytes, k) == cudaSuccess;
    }
    bool device_backed() const override { return true; }
    void mem_info(int dev, size_t* f, size_t* t) override {
        *f = 0, *t = 0;
        if (dev < 0 || cudaSetDevice(dev) != cudaSuccess) return;
        be_->mem_get_info(dev, f, t);
    }
    bool unified() override {
#if defined(MAYA_USE_HIP)
        return false;   // (an APU's carve-out is a region of its own beside the RAM)
#else
        int yes = 0;
        if (cudaDeviceGetAttribute(&yes, cudaDevAttrIntegrated, 0) == cudaSuccess) return yes != 0;
        cudaGetLastError();
        return false;
#endif
    }
    const char* name() const override { return be_->name(); }
    // the card's PCI bus id -> sysfs' numa_node (QFN's numa_node_of_pci, engines/qfn/src/platform/numa.cpp:51)
    int numa_node(int dev) override {
#if defined(__linux__)
        char bus[64] = {0};
        if (dev < 0 || cudaDeviceGetPCIBusId(bus, (int) sizeof bus, dev) != cudaSuccess) return -1;
        std::string id;
        for (const char* c = bus; *c; ++c) id += (char) std::tolower((unsigned char) *c);
        const size_t colon = id.find(':');
        if (colon != std::string::npos && colon > 4) id = id.substr(colon - 4);   // CUDA's 8-digit domain -> sysfs' 4
        std::FILE* f = std::fopen(("/sys/bus/pci/devices/" + id + "/numa_node").c_str(), "r");
        if (f == nullptr) return -1;
        int node = -1;
        if (std::fscanf(f, "%d", &node) != 1) node = -1;
        std::fclose(f);
        return node;
#else
        (void) dev;
        return -1;
#endif
    }
    bool can_access_peer(int a, int b) override {
        int can = 0;
        return a >= 0 && b >= 0 && a != b && cudaDeviceCanAccessPeer(&can, a, b) == cudaSuccess && can != 0;
    }
    bool compute_capability(int dev, int* major, int* minor) override {
        int a = 0, b = 0;
        if (dev < 0) return false;
        if (cudaDeviceGetAttribute(&a, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || a <= 0 ||
            cudaDeviceGetAttribute(&b, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        *major = a, *minor = b;
        return true;
    }

private:
    Backend* be_;
};

}  // namespace

std::unique_ptr<PartMemory> make_device_part_memory() { return std::make_unique<DevicePartMemory>(); }

}  // namespace saguaro::mem
