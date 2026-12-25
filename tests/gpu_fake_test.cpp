// tests/gpu_fake_test.cpp - gpu::fake's own unit tests (PLAN-p1-gpu-fake item 1; ARCH 0: new runtime code is a
// library with its own unit tests from its first commit).  No GPU, no card: the fake IS the device.
//
//   cmake: gpu_fake_test   (or:  c++ -std=c++20 -Isrc/gpu/fake -Isrc/gpu/fake/compat
//                                 tests/gpu_fake_test.cpp src/gpu/fake/gpu_fake.cpp
//                                 src/gpu/fake/compat/cuda_compat.cpp -pthread -o gpu_fake_test)
//
// The last block drives the compat shim's names - the interface the engines' memory code calls - including the
// driver entry-point query the segmented expert cache and the elastic K/V resolve cuMem* through.

#include <cuda_runtime.h>   // the fake's compat shim (src/gpu/fake/compat), first on the include path

#include "gpu_fake.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace gf = maya::gpu::fake;

static int checks = 0;
static void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}
static constexpr size_t M = 1ull << 20;

static gf::Config small_vram() {
    gf::Config c;
    c.vram_bytes = 64 * M;
    return c;
}

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
    // ---- the shape: a configurable VRAM size, one device
    {
        gf::configure(small_vram());
        int n = 0;
        check(gf::get_device_count(&n) == gf::kSuccess && n == 1, "device count");
        size_t free_b = 0, total_b = 0;
        check(gf::mem_get_info(&free_b, &total_b) == gf::kSuccess, "mem_get_info");
        check(total_b == 64 * M && free_b == 64 * M, "a fresh card is whole");
        check(gf::device_integrated(&n, 0) == gf::kSuccess && n == 0, "discrete by default");
    }

    // ---- device memory: capacity is the card's, and the free figure follows it
    {
        gf::configure(small_vram());
        void* a = nullptr;
        check(gf::malloc_device(&a, 40 * M) == gf::kSuccess, "malloc 40 MiB");
        size_t free_b = 0, total_b = 0;
        check(gf::mem_get_info(&free_b, &total_b) == gf::kSuccess && free_b == 24 * M, "40 MiB gone from free");
        check(gf::allocated_bytes() == 40 * M, "allocated_bytes counts it");
        void* b = nullptr;
        check(gf::malloc_device(&b, 24 * M) == gf::kSuccess, "the card's last 24 MiB");
        // (40 + 24 is the whole 64 MiB card; the next byte does not fit)
        void* c = nullptr;
        check(gf::malloc_device(&c, 1) == gf::kErrorMemoryAllocation, "a whole card refuses one more byte");
        check(gf::free_device(a) == gf::kSuccess, "free");
        check(gf::free_device(b) == gf::kSuccess, "free");
        check(gf::mem_get_info(&free_b, &total_b) == gf::kSuccess && free_b == 64 * M, "free comes back");
        check(gf::malloc_device(&c, 64 * M) == gf::kSuccess && gf::free_device(c) == gf::kSuccess, "the whole card");
    }

    // ---- memset and copies: host <-> device, bytes land
    {
        gf::configure(small_vram());
        void* d = nullptr;
        check(gf::malloc_device(&d, 4096) == gf::kSuccess, "malloc");
        check(gf::memset_device(d, 7, 4096) == gf::kSuccess, "memset");
        std::vector<unsigned char> h(4096, 0);
        check(gf::memcpy_sync(h.data(), d, 4096, 2) == gf::kSuccess, "device -> host");
        bool all7 = true;
        for (unsigned char x : h) all7 = all7 && x == 7;
        check(all7, "the bytes are the memset's");
        std::vector<unsigned char> src(64, 3);
        check(gf::memcpy_sync(d, src.data(), 64, 1) == gf::kSuccess, "host -> device");
        std::vector<unsigned char> back(64, 0);
        check(gf::memcpy_sync(back.data(), d, 64, 2) == gf::kSuccess, "and back");
        check(back[0] == 3 && back[63] == 3, "the copy landed");
    }

    // ---- NUMA nodes: placement, per-node free, and a full node refusing (the asymmetric host)
    {
        gf::Config c;
        c.vram_bytes = 16 * M;
        c.numa_nodes = 2;
        c.node_bytes = 32 * M;
        c.node_caps = {32 * M, 8 * M};   // node 1 is the small one (the two-node fake host of SPEC's rejection)
        gf::configure(c);
        check(gf::numa_node_count() == 2, "two nodes");
        check(gf::device_node(0) == 0, "device 0 sits on node 0");
        check(gf::node_free_bytes(0) == 32 * M && gf::node_free_bytes(1) == 8 * M, "the nodes' own sizes");
        void* p = nullptr;
        check(gf::host_alloc(&p, 8 * M, 1) == gf::kSuccess, "node 1 takes its 8 MiB");
        check(gf::node_free_bytes(1) == 0, "node 1 is full");
        void* q = nullptr;
        check(gf::host_alloc(&q, 1, 1) == gf::kErrorMemoryAllocation, "a full node refuses");
        check(gf::host_alloc(&q, 1, 0) == gf::kSuccess, "node 0 still has room");
        check(gf::host_node_of(p) == 1 && gf::host_node_of(q) == 0, "the node is remembered");
        check(gf::free_host(p) == gf::kSuccess && gf::free_host(q) == gf::kSuccess, "free");
        check(gf::node_free_bytes(1) == 8 * M, "node 1's room comes back");
    }

    // ---- the TTM-style pinned limit: pinned bytes over the cap refuse (the ROCm TTM shape)
    {
        gf::Config c;
        c.vram_bytes = 16 * M;
        c.pinned_cap_bytes = 16 * M;   // a fake ROCm host: 16 MiB of pinned memory, full stop
        gf::configure(c);
        void* p = nullptr;
        check(gf::host_alloc(&p, 12 * M) == gf::kSuccess, "12 of the 16 pinned MiB");
        void* q = nullptr;
        check(gf::host_alloc(&q, 8 * M) == gf::kErrorMemoryAllocation, "60 GB of pinned K/V on a 49 GB TTM: refused");
        check(gf::pinned_bytes() == 12 * M, "the pinned figure");
        // host_register counts against the same cap
        std::vector<char> plain(8 * M, 0);
        check(gf::host_register(plain.data(), 8 * M) == gf::kErrorMemoryAllocation, "register over the cap refuses");
        check(gf::host_register(plain.data(), 4 * M) == gf::kSuccess, "register inside the cap");
        check(gf::host_unregister(plain.data()) == gf::kSuccess, "unregister");
        check(gf::free_host(p) == gf::kSuccess, "free");
        check(gf::host_alloc(&q, 8 * M) == gf::kSuccess, "the room comes back");
        check(gf::free_host(q) == gf::kSuccess, "free");
    }

    // ---- p1-gpu-fake 2: registered and allocated host memory are kept apart - free_host must not unmap
    //      a registered buffer (the caller's), and host_unregister must not drop an allocation's mapping
    {
        gf::configure(small_vram());
        void* a = nullptr;
        check(gf::host_alloc(&a, 4 * M) == gf::kSuccess, "an allocation");
        std::vector<char> plain(4 * M, 0);
        check(gf::host_register(plain.data(), 4 * M) == gf::kSuccess, "a registration");
        check(gf::free_host(plain.data()) == gf::kErrorInvalidValue,
              "free_host refuses a registered buffer - the fake never mapped it");
        check(gf::host_unregister(a) == gf::kErrorInvalidValue,
              "host_unregister refuses an allocation - freeing it is how that goes away");
        check(gf::host_unregister(plain.data()) == gf::kSuccess, "the registered buffer unregisters");
        check(gf::free_host(a) == gf::kSuccess, "the allocation frees");
    }

    // ---- timed no-op kernels: the launch costs wall clock and computes nothing
    {
        gf::Config c = small_vram();
        c.kernel_seconds = 0.05;
        gf::configure(c);
        double t0 = now_s();
        check(gf::launch_noop() == gf::kSuccess, "the config's kernel costs its time");
        double spent = now_s() - t0;
        check(spent >= 0.04, "a no-op kernel is not free");
        t0 = now_s();
        check(gf::launch_noop(0.0) == gf::kSuccess, "a zero-cost kernel");
        check(now_s() - t0 < 0.04, "zero-cost means now");
        gf::Stream s = nullptr;
        check(gf::stream_create(&s) == gf::kSuccess, "stream");
        t0 = now_s();
        check(gf::launch_noop_on(s, 0.02) == gf::kSuccess, "a kernel on a stream");
        check(now_s() - t0 >= 0.015, "the stream's kernel costs its time");
        check(gf::stream_synchronize(s) == gf::kSuccess, "immediate: the sync is done");
        check(gf::stream_destroy(s) == gf::kSuccess, "destroy");
    }

    // ---- fault injection: the next N refuse, then a size rule
    {
        gf::configure(small_vram());
        gf::fail_next_allocations(2);
        void* p = nullptr;
        check(gf::malloc_device(&p, M) == gf::kErrorMemoryAllocation, "the first refuses");
        check(gf::malloc_device(&p, M) == gf::kErrorMemoryAllocation, "and the second");
        check(gf::malloc_device(&p, M) == gf::kSuccess, "the third goes through");
        gf::free_device(p);
        gf::fail_allocations_at_least(4 * M);
        check(gf::malloc_device(&p, 4 * M) == gf::kErrorMemoryAllocation, "4 MiB and up refuse");
        check(gf::malloc_device(&p, M) == gf::kSuccess, "below the rule goes through");
        gf::free_device(p);
        gf::fail_allocations_at_least(0);
        check(gf::malloc_device(&p, 4 * M) == gf::kSuccess, "the rule off");
        check(gf::free_device(p) == gf::kSuccess, "free");
    }

    // ---- the fake foreign process: the card is taken, then freed again (the game-pressure case)
    {
        gf::configure(small_vram());
        size_t free_b = 0, total_b = 0;
        gf::grab_vram(48 * M);
        check(gf::mem_get_info(&free_b, &total_b) == gf::kSuccess && free_b == 16 * M, "the grab shows as used");
        void* p = nullptr;
        check(gf::malloc_device(&p, 20 * M) == gf::kErrorMemoryAllocation, "an admission under the grab refuses");
        gf::release_vram(48 * M);
        check(gf::mem_get_info(&free_b, &total_b) == gf::kSuccess && free_b == 64 * M, "the give-back shows as free");
        check(gf::malloc_device(&p, 20 * M) == gf::kSuccess && gf::free_device(p) == gf::kSuccess, "and admits");
    }

    // ---- streams, events, capture: immediate, and the capture discipline runs
    {
        gf::configure(small_vram());
        gf::Stream s = nullptr;
        gf::Event e = nullptr;
        check(gf::stream_create(&s) == gf::kSuccess, "stream");
        check(gf::event_create(&e) == gf::kSuccess, "event");
        check(gf::event_record(e, s) == gf::kSuccess, "record");
        check(gf::stream_wait_event(s, e) == gf::kSuccess, "wait");
        check(gf::event_synchronize(e) == gf::kSuccess, "the event is done");
        check(gf::device_synchronize() == gf::kSuccess, "device sync");
        gf::Graph g = nullptr;
        check(gf::stream_begin_capture(s, 1) == gf::kSuccess, "begin capture");
        check(gf::stream_end_capture(s, &g) == gf::kSuccess && g != nullptr, "end capture");
        delete static_cast<int*>(g);
        check(gf::event_destroy(e) == gf::kSuccess && gf::stream_destroy(s) == gf::kSuccess, "destroy");
    }

    // ---- VMM: one address range, physical chunks mapped and unmapped; bytes survive the cycle
    {
        gf::Config c = small_vram();
        c.vram_bytes = 16 * M;   // the card the two 8 MiB chunks will fill
        gf::configure(c);
        uint64_t va = 0;
        check(gf::vmm_address_reserve(&va, 16 * M) == gf::kSuccess && va != 0, "reserve");
        uint64_t h1 = 0, h2 = 0;
        check(gf::vmm_create(&h1, 8 * M) == gf::kSuccess, "chunk 1");
        check(gf::vmm_create(&h2, 8 * M) == gf::kSuccess, "chunk 2");
        check(gf::vmm_map(va, 8 * M, 0, h1) == gf::kSuccess, "map chunk 1 at 0");
        check(gf::vmm_map(va + 8 * M, 8 * M, 0, h2) == gf::kSuccess, "map chunk 2 at 8 MiB");
        check(gf::vmm_set_access(va, 16 * M) == gf::kSuccess, "access");
        // the card is whole with the two chunks mapped: a third refuses (the give-way's "the driver has no VRAM")
        uint64_t h3 = 0;
        check(gf::vmm_create(&h3, 8 * M) == gf::kErrorMemoryAllocation, "the card is whole: create refuses");
        // bytes through the range, and they survive an unmap + map of the same chunk
        std::vector<unsigned char> src(4096, 9), back(4096, 0);
        check(gf::memcpy_sync(reinterpret_cast<void*>(va), src.data(), 4096, 1) == gf::kSuccess, "host -> range");
        check(gf::memcpy_sync(back.data(), reinterpret_cast<void*>(va), 4096, 2) == gf::kSuccess, "range -> host");
        check(back[0] == 9 && back[4095] == 9, "the bytes landed through the range");
        check(gf::vmm_unmap(va + 8 * M, 8 * M) == gf::kSuccess, "unmap chunk 2");
        check(gf::memcpy_sync(reinterpret_cast<void*>(va + 8 * M), back.data(), 16, 1) == gf::kErrorInvalidValue,
              "the unmapped part refuses");
        check(gf::vmm_map(va + 8 * M, 8 * M, 0, h2) == gf::kSuccess, "map it again at the same address");
        std::vector<unsigned char> again(4096, 0);
        check(gf::memcpy_sync(again.data(), reinterpret_cast<void*>(va), 4096, 2) == gf::kSuccess, "read chunk 1");
        check(again[0] == 9, "chunk 1 kept its bytes across the cycle");
        check(gf::vmm_release(h1) == gf::kSuccess && gf::vmm_release(h2) == gf::kSuccess, "release");
        check(gf::vmm_address_free(va, 16 * M) == gf::kSuccess, "free the addresses");
        size_t free_b = 0, total_b = 0;
        check(gf::mem_get_info(&free_b, &total_b) == gf::kSuccess && free_b == 16 * M, "the card is whole again");
    }

    // ---- p1-gpu-fake 3: a mapping may not run past its physical chunk (the range can have the room)
    {
        gf::Config c = small_vram();
        c.vram_bytes = 16 * M;
        gf::configure(c);
        uint64_t va = 0;
        check(gf::vmm_address_reserve(&va, 16 * M) == gf::kSuccess, "reserve");
        uint64_t h = 0;
        check(gf::vmm_create(&h, 8 * M) == gf::kSuccess, "an 8 MiB chunk");
        check(gf::vmm_map(va, 8 * M, 0, h) == gf::kSuccess, "the whole chunk maps at offset 0");
        check(gf::vmm_map(va, 8 * M, 4 * M, h) == gf::kErrorInvalidValue,
              "offset 4 MiB + 8 MiB runs past an 8 MiB chunk: refused though the range has room");
        check(gf::vmm_map(va, 16 * M, 0, h) == gf::kErrorInvalidValue, "16 MiB into an 8 MiB chunk: refused");
        check(gf::vmm_release(h) == gf::kSuccess, "release");
        check(gf::vmm_address_free(va, 16 * M) == gf::kSuccess, "free the addresses");
    }

    // ---- the shim: the runtime names the engines' memory code calls, on the fake
    {
        // (the fake's shape is configured through the library; the shim reads it)
        gf::Config c = small_vram();
        gf::configure(c);
        int n = 0;
        check(cudaGetDeviceCount(&n) == cudaSuccess && n == 1, "cudaGetDeviceCount");
        int dev = -1;
        check(cudaGetDevice(&dev) == cudaSuccess && dev == 0, "cudaGetDevice");
        size_t free_b = 0, total_b = 0;
        check(cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b == 64 * M, "cudaMemGetInfo");
        void* d = nullptr;
        check(cudaMalloc(&d, 8 * M) == cudaSuccess, "cudaMalloc");
        check(cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b == 56 * M, "the allocation shows");
        check(cudaMemset(d, 5, 8 * M) == cudaSuccess, "cudaMemset");
        std::vector<unsigned char> h(8 * M, 0);
        check(cudaMemcpy(h.data(), d, 8 * M, cudaMemcpyDeviceToHost) == cudaSuccess, "cudaMemcpy D2H");
        check(h[0] == 5 && h[8 * M - 1] == 5, "the memset's bytes");
        check(cudaFree(d) == cudaSuccess, "cudaFree");
        check(cudaGetErrorString(cudaErrorMemoryAllocation) != nullptr, "cudaGetErrorString");
        // host memory through the shim: the TTM cap applies to cudaHostAlloc too
        gf::Config c2 = small_vram();
        c2.pinned_cap_bytes = 4 * M;
        gf::configure(c2);
        void* hp = nullptr;
        check(cudaHostAlloc(&hp, 8 * M, cudaHostAllocDefault) == cudaErrorMemoryAllocation,
              "cudaHostAlloc over the pinned cap refuses");
        check(cudaHostAlloc(&hp, 4 * M, cudaHostAllocDefault) == cudaSuccess, "cudaHostAlloc inside the cap");
        check(cudaFreeHost(hp) == cudaSuccess, "cudaFreeHost");
    }

    // ---- the shim's driver entry points: the query the segmented cache and the elastic K/V run, end to end
    {
        gf::configure(small_vram());
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q{};
        check(cudaGetDriverEntryPoint("cuMemCreate", &p, cudaEnableDefault, &q) == cudaSuccess &&
                  q == cudaDriverEntryPointSuccess && p != nullptr,
              "the query resolves cuMemCreate");
        auto create = reinterpret_cast<CUresult CUDAAPI (*)(CUmemGenericAllocationHandle*, size_t,
                                                            const CUmemAllocationProp*, unsigned long long)>(p);
        check(cudaGetDriverEntryPoint("cuMemAddressReserve", &p, cudaEnableDefault, &q) == cudaSuccess, "reserve");
        auto reserve = reinterpret_cast<CUresult CUDAAPI (*)(CUdeviceptr*, size_t, size_t, CUdeviceptr,
                                                             unsigned long long)>(p);
        check(cudaGetDriverEntryPoint("cuMemMap", &p, cudaEnableDefault, &q) == cudaSuccess, "map");
        auto map = reinterpret_cast<CUresult CUDAAPI (*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle,
                                                         unsigned long long)>(p);
        check(cudaGetDriverEntryPoint("cuMemSetAccess", &p, cudaEnableDefault, &q) == cudaSuccess, "set access");
        auto set_access = reinterpret_cast<CUresult CUDAAPI (*)(CUdeviceptr, size_t, const CUmemAccessDesc*,
                                                                size_t)>(p);
        check(cudaGetDriverEntryPoint("cuMemUnmap", &p, cudaEnableDefault, &q) == cudaSuccess, "unmap");
        auto unmap = reinterpret_cast<CUresult CUDAAPI (*)(CUdeviceptr, size_t)>(p);
        check(cudaGetDriverEntryPoint("cuMemRelease", &p, cudaEnableDefault, &q) == cudaSuccess, "release");
        auto release = reinterpret_cast<CUresult CUDAAPI (*)(CUmemGenericAllocationHandle)>(p);
        check(cudaGetDriverEntryPoint("cuMemAddressFree", &p, cudaEnableDefault, &q) == cudaSuccess, "address free");
        auto address_free = reinterpret_cast<CUresult CUDAAPI (*)(CUdeviceptr, size_t)>(p);
        check(cudaGetDriverEntryPoint("cuMemGetAllocationGranularity", &p, cudaEnableDefault, &q) == cudaSuccess,
              "granularity");
        auto granularity = reinterpret_cast<CUresult CUDAAPI (*)(size_t*, const CUmemAllocationProp*,
                                                                 CUmemAllocationGranularity_flags)>(p);
        check(cudaGetDriverEntryPoint("cuDeviceGetAttribute", &p, cudaEnableDefault, &q) == cudaSuccess,
              "device attribute");
        auto attribute = reinterpret_cast<CUresult CUDAAPI (*)(int*, CUdevice_attribute, CUdevice)>(p);
        check(cudaGetDriverEntryPoint("no_such_entry_point", &p, cudaEnableDefault, &q) == cudaSuccess &&
                  q == cudaDriverEntryPointMissing,
              "a missing name says so");
        size_t gran = 0;
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = 0;
        check(granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) == CUDA_SUCCESS && gran == 2 * M,
              "the granularity is the card's");
        int vmm = 0;
        check(attribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, 0) == CUDA_SUCCESS && vmm == 1,
              "VMM is supported");
        CUdeviceptr va = 0;
        check(reserve(&va, 8 * M, 0, 0, 0) == CUDA_SUCCESS && va != 0, "reserve through the query");
        CUmemGenericAllocationHandle h = 0;
        check(create(&h, 8 * M, &prop, 0) == CUDA_SUCCESS, "create through the query");
        CUmemAccessDesc access{};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = 0;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        check(map(va, 8 * M, 0, h, 0) == CUDA_SUCCESS, "map through the query");
        check(set_access(va, 8 * M, &access, 1) == CUDA_SUCCESS, "set access through the query");
        std::vector<unsigned char> src(512, 6), back(512, 0);
        check(cudaMemcpy(reinterpret_cast<void*>(va), src.data(), 512, cudaMemcpyHostToDevice) == cudaSuccess,
              "write through the mapped range");
        check(cudaMemcpy(back.data(), reinterpret_cast<void*>(va), 512, cudaMemcpyDeviceToHost) == cudaSuccess,
              "read it back");
        check(back[0] == 6 && back[511] == 6, "the bytes rode the entry points");
        check(unmap(va, 8 * M) == CUDA_SUCCESS, "unmap through the query");
        check(release(h) == CUDA_SUCCESS, "release through the query");
        check(address_free(va, 8 * M) == CUDA_SUCCESS, "address free through the query");
    }

    std::printf("gpu_fake_test: %d checks OK\n", checks);
    return 0;
}