// runtime/mem/include/saguaro/mem/part_memory.hpp - the memory seat a conversation's state parts and the
// step's logits window are allocated through (ref/ARCH-saguaro.md 3, 3.1 and 5.5: the runtime allocates every
// StatePart the model declared and the logits window; the model only reads and writes them through views).
//
// Two seats:
//   - make_host_part_memory(): every region is host memory, a "device" region included. The CPU build's seat
//     (a family's CPU backend reads device-tagged regions as host memory) and the host tier's.
//   - make_device_part_memory(): device regions through the mem::Backend (MEM-1: the raw allocation calls stay
//     in runtime/mem/src/backend_cuda.cpp), copies and zeroing through the device runtime. CUDA and HIP are one
//     source (hip_compat); the CPU tests compile it against gpu::fake's compat shim. Defined only in a build
//     that links runtime/mem/src/part_memory_device.cpp.
//
// Every call is synchronous: the seat is used off the decode stream (admission, park, restore, growth), never
// inside a step (ARCH 2.4's budget). A region of `dev` -1 is host memory in either seat.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace saguaro::mem {

class PartMemory {
public:
    virtual ~PartMemory() = default;
    // `bytes` zeroed bytes on `dev` (-1: host). nullptr when the memory is not there.
    virtual void* alloc(int dev, size_t bytes) = 0;
    virtual void release(void* p, int dev) = 0;
    // A host tier's region (StoreConfig::window_cells): host memory the cards read in place - pinned on a card
    // seat (QFN pins its streamed host K/V as it grows), plain host memory otherwise. Zeroed; a region of dev -1.
    virtual void* alloc_pinned(size_t bytes) { return alloc(-1, bytes); }
    virtual void release_pinned(void* p) { release(p, -1); }
    // A blocking copy of `bytes` between two regions (either side may be host, -1, or a device).
    virtual bool copy(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes) = 0;
    // Zeroes a region of alloc()'s, alloc_pinned()'s or a range's: done when it returns.
    virtual bool zero(void* p, int dev, size_t bytes) {
        if (dev < 0 || !device_backed()) return std::memset(p, 0, bytes), true;
        const std::vector<char> none(std::min<size_t>(bytes, (size_t) 4 << 20), 0);
        for (size_t at = 0; at < bytes; at += none.size())
            if (!copy(static_cast<char*>(p) + at, dev, none.data(), -1, std::min(none.size(), bytes - at))) return false;
        return true;
    }
    // A region that grows where it is: the addresses of `runs` runs, `stride` bytes apart, of which range_fit() backs the
    // first `want` bytes each with memory (zeroed when new; 0: all of it goes back, the addresses stay).  dev -1: host
    // memory pinned as alloc_pinned's.  Null: this seat has none - regions move when they grow.
    virtual void* range_open(int /*dev*/, int64_t /*runs*/, size_t /*stride*/) { return nullptr; }
    virtual bool range_fit(void* /*p*/, size_t /*want*/) { return false; }
    virtual size_t range_more(void* /*p*/, size_t /*want*/) { return 0; }   // the memory range_fit(want) would add
    virtual size_t range_held(void* /*p*/) { return 0; }   // the memory it has now, whole pieces (0: not known)
    virtual void range_close(void* /*p*/) {}
    // True when a device region is device memory (the logits window then needs a copy to the host).
    virtual bool device_backed() const = 0;
    // Free and total bytes of `dev` (0, 0 when not known: the host seat).
    virtual void mem_info(int dev, size_t* free_bytes, size_t* total_bytes) = 0;
    // True when the cards' memory and the host's are one pool: a host tier then frees nothing (host_main.cpp resolve_window).
    virtual bool unified() { return false; }
    virtual const char* name() const = 0;
    // The load's topology probe (exec::TopologyFacts' figures for the host's device set): `dev`'s NUMA node (-1:
    // not known) and whether `a` copies straight to `b` (peer access). The host seat knows neither.
    virtual int numa_node(int /*dev*/) { return -1; }
    virtual bool can_access_peer(int /*a*/, int /*b*/) { return false; }
    // `dev`'s compute capability (sm_75: 7, 5; an AMD card's gfx version, gfx1201: 12, 0). False: not known (Metal, the host seat).
    virtual bool compute_capability(int /*dev*/, int* /*major*/, int* /*minor*/) { return false; }
};

std::unique_ptr<PartMemory> make_host_part_memory();
std::unique_ptr<PartMemory> make_device_part_memory();

}  // namespace saguaro::mem
