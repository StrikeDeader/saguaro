// runtime/mem/src/part_memory_device.cpp - the device seat of part_memory.hpp. Allocation through the
// mem::Backend (MEM-1: backend_cuda.cpp holds the raw calls); the copies and the zero fill through the device
// runtime. One source for CUDA, HIP (include/saguaro/hip_compat) and gpu::fake (src/gpu/fake/compat).
#include "saguaro/mem/backend.hpp"
#include "saguaro/mem/gpu_queues.hpp"
#include "saguaro/mem/part_memory.hpp"

#include <cuda_runtime.h>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace saguaro::mem {
namespace {

class DevicePartMemory final : public PartMemory {
public:
    DevicePartMemory() : be_(make_cuda_backend()) {}
    ~DevicePartMemory() override {
        while (!ranges_.empty()) range_close(ranges_.begin()->first);
        for (const auto& [dev, s] : own_)
            if (s.mine && s.s != nullptr && cudaSetDevice(dev) == cudaSuccess) (void) cudaStreamDestroy(s.s);
    }

    void* alloc(int dev, size_t bytes) override {
        if (dev < 0) return std::calloc(bytes ? bytes : 1, 1);
        if (cudaSetDevice(dev) != cudaSuccess) return nullptr;
        void* p = nullptr;
        if (be_->alloc_device(dev, bytes ? bytes : 1, &p) != BackendError::ok) return nullptr;
        if (!zero(dev, p, bytes ? bytes : 1)) {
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
    void* range_open(int dev, int64_t runs, size_t stride) override {
        Range r;
        r.dev = dev;
        r.runs = runs;
        r.stride = stride;
        size_t gran = kPiece;
        if (dev >= 0) {
            if (cudaSetDevice(dev) != cudaSuccess || be_->vmm_granularity(dev, &gran) != BackendError::ok || gran == 0) return nullptr;
            gran = (std::max(gran, kPiece) + gran - 1) / gran * gran;
        }
        r.gran = gran;
        const size_t n = ((size_t) runs * stride + gran - 1) / gran;
        if (n == 0) return nullptr;
        r.held.assign(n, 0);
        if (dev >= 0) {
            void* p = nullptr;
            if (be_->vmm_reserve(dev, n * gran, 0, &p) != BackendError::ok || p == nullptr) return nullptr;
            r.base = r.va = p;
            r.va_bytes = n * gran;
        } else {
#if defined(__linux__)
            r.va_bytes = (n + 1) * gran;   // (the pieces lie at whole multiples of their size: the engines' copies split there)
            r.va = mmap(nullptr, r.va_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (r.va == MAP_FAILED) return nullptr;
            r.base = (void*) (((uintptr_t) r.va + gran - 1) / gran * gran);
            if (!same_address(r.base, gran)) {
                munmap(r.va, r.va_bytes);
                return nullptr;
            }
#else
            return nullptr;
#endif
        }
        void* const base = r.base;
        ranges_.emplace(base, std::move(r));
        return base;
    }
    size_t range_more(void* p, size_t want) override {
        const auto it = ranges_.find(p);
        size_t n = 0;
        if (it != ranges_.end())
            for (const auto& [a, b] : missing(it->second, want)) n += (b - a) * it->second.gran;
        return n;
    }
    size_t range_held(void* p) override {
        const auto it = ranges_.find(p);
        return it == ranges_.end() ? 0 : (size_t) std::count(it->second.held.begin(), it->second.held.end(), (char) 1) * it->second.gran;
    }
    bool range_fit(void* p, size_t want) override {
        const auto it = ranges_.find(p);
        if (it == ranges_.end()) return false;
        Range& r = it->second;
        if (r.dev >= 0 && cudaSetDevice(r.dev) != cudaSuccess) return false;
        if (want == 0) {
            for (const Map& m : r.maps) unback(r, m);
            r.maps.clear();
            std::fill(r.held.begin(), r.held.end(), 0);
            return true;
        }
        for (const auto& [a, b] : missing(r, want)) {
            Map m{a, b, 0};
            if (!back(r, m)) return false;   // (what landed stays: the next try or the close finds it)
            r.maps.push_back(m);
            std::fill(r.held.begin() + (std::ptrdiff_t) a, r.held.begin() + (std::ptrdiff_t) b, 1);
        }
        return true;
    }
    void range_close(void* p) override {
        const auto it = ranges_.find(p);
        if (it == ranges_.end()) return;
        (void) range_fit(p, 0);
        Range& r = it->second;
        if (r.dev >= 0) (void) be_->vmm_addr_free(r.va, r.va_bytes);
#if defined(__linux__)
        else munmap(r.va, r.va_bytes);
#endif
        ranges_.erase(it);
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
        // (not cudaMemcpy: its stream may lie behind a step on AMD, and it returns before a card-to-card copy is done)
        cudaStream_t s = own_stream(dst_dev >= 0 ? dst_dev : src_dev);
        return s != nullptr && cudaMemcpyAsync(dst, src, bytes, k, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess;
    }
    bool zero(void* p, int dev, size_t bytes) override {
        if (dev < 0) return std::memset(p, 0, bytes), true;
        return cudaSetDevice(dev) == cudaSuccess && zero(dev, p, bytes);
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
    static constexpr size_t kPiece = (size_t) 2 << 20;   // one pinned piece (QFN's kSplitCopyBytes), and a card's least
    struct Map {
        size_t a = 0, b = 0;   // chunks [a, b), one allocation or registration
        uint64_t handle = 0;
    };
    struct Range {
        int dev = -1;
        int64_t runs = 1;
        size_t stride = 0, gran = 0, va_bytes = 0;
        void *base = nullptr, *va = nullptr;
        std::vector<char> held;   // a chunk each
        std::vector<Map> maps;
    };

    cudaStream_t own_stream(int dev) {
        std::lock_guard<std::mutex> lk(own_mu_);   // (the saves copy on their own thread)
        Own& o = own_[dev];
        if (o.s == nullptr) o.s = host_wait_stream(dev, o.mine);
        return o.s;
    }
    // Zeroed on a stream of its own: the card's other work (a step waiting for its experts) is not waited for.
    bool zero(int dev, void* p, size_t bytes) {
        cudaStream_t s = own_stream(dev);
        return s != nullptr && cudaMemsetAsync(p, 0, bytes, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess;
    }
    // The chunks the first `want` bytes of every run lie in that hold no memory, as spans; a pinned span is one piece.
    static std::vector<std::pair<size_t, size_t>> missing(const Range& r, size_t want) {
        std::vector<std::pair<size_t, size_t>> out;
        want = std::min(want, r.stride);
        size_t next = 0;
        for (int64_t k = 0; k < r.runs && want > 0; ++k) {
            const size_t at = (size_t) k * r.stride;
            for (size_t c = std::max(next, at / r.gran); c < (at + want + r.gran - 1) / r.gran; ++c) {
                next = c + 1;
                if (r.held[c]) continue;
                if (r.dev >= 0 && !out.empty() && out.back().second == c) ++out.back().second;
                else out.push_back({c, c + 1});
            }
        }
        return out;
    }
    bool back(Range& r, Map& m) {
        char* const at = (char*) r.base + m.a * r.gran;
        const size_t bytes = (m.b - m.a) * r.gran;
        if (r.dev < 0) return pin(at, bytes);
        if (be_->vmm_create(r.dev, bytes, &m.handle) != BackendError::ok || m.handle == 0) return false;
        if (be_->vmm_map(r.dev, at, bytes, m.handle) != BackendError::ok) {
            (void) be_->vmm_release(m.handle);
            return false;
        }
        if (be_->vmm_set_access(r.dev, at, 0, bytes) == BackendError::ok && zero(r.dev, at, bytes)) return true;
        unback(r, m);
        return false;
    }
    void unback(Range& r, const Map& m) {
        char* const at = (char*) r.base + m.a * r.gran;
        const size_t bytes = (m.b - m.a) * r.gran;
        if (r.dev >= 0) {
            (void) be_->vmm_unmap(r.dev, at, bytes);
            (void) be_->vmm_release(m.handle);
            return;
        }
        (void) be_->unregister_host(at);
#if defined(__linux__)
        (void) madvise(at, bytes, MADV_DONTNEED);
#endif
    }
    static bool pin(void* p, size_t bytes) {
        if (cudaHostRegister(p, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess) return true;
        (void) cudaGetLastError();
        return false;
    }
    // One pointer a run needs a registered page's address on the card to be its own (asked once, with a real piece).
    bool same_address(void* p, size_t bytes) {
        if (same_ < 0) {
            void* d = nullptr;
            same_ = 0;
            if (pin(p, bytes)) {
                same_ = cudaHostGetDevicePointer(&d, p, 0) == cudaSuccess && d == p ? 1 : 0;
                (void) cudaGetLastError();
                (void) be_->unregister_host(p);
            }
            if (same_ == 0) std::fprintf(stderr, "[mem] pinned memory cannot grow in place on this card: a chat's part in RAM moves as it grows\n");
        }
        return same_ == 1;
    }

    Backend* be_;
    std::map<void*, Range> ranges_;
    struct Own {
        cudaStream_t s = nullptr;
        bool mine = true;
    };
    std::map<int, Own> own_;
    std::mutex own_mu_;
    int same_ = -1;
};

}  // namespace

std::unique_ptr<PartMemory> make_device_part_memory() { return std::make_unique<DevicePartMemory>(); }

}  // namespace saguaro::mem
