// src/gpu/fake/gpu_fake.cpp - gpu::fake's implementation. The fake never touches a card: device memory and VMM
// chunks are ordinary host memory, a VMM address range is a real reserved range, and the maps below are what
// cudaMemcpy / cudaMemset resolve a range's addresses through. One mutex guards every table (the fake is for
// tests and the engine stand-in, not for throughput); the _unlocked helpers below run under it.

#include "gpu_fake.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>

#if defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace maya::gpu::fake {

// The stream / event handles: empty here (immediate streams hold nothing), complete so the destroys are defined
// (the header forward-declares them at this namespace's scope).
struct StreamImpl {};
struct EventImpl {};

namespace {

struct DevAlloc {
    size_t bytes = 0;
    int dev = 0;
};
struct HostAlloc {
    size_t bytes = 0;
    int node = 0;
    bool registered = false;   // (p1-gpu-fake 2: host_register's caller buffer - the fake never mapped it,
                               //  so free_host must not unmap it; host_alloc's memory is the fake's own)
};
struct Mapping {
    size_t placement = 0;      // where in the reserved range the mapping sits (cuMemMap's ptr, range-relative)
    size_t bytes = 0;
    size_t chunk_offset = 0;   // the offset inside the physical chunk (cuMemMap's offset argument)
    uint64_t handle = 0;
};
struct Range {
    uint64_t va = 0;
    size_t bytes = 0;
    std::vector<Mapping> maps;
};
struct Chunk {
    void* ptr = nullptr;
    size_t bytes = 0;
    int dev = 0;
};

struct State {
    Config cfg;
    int current = 0;
    std::unordered_map<void*, DevAlloc> dev_allocs;   // device memory (malloc_device)
    uint64_t foreign = 0;                             // what the fake foreign process holds (grab_vram)
    std::unordered_map<void*, HostAlloc> host_allocs; // host memory (host_alloc / host_register)
    std::vector<size_t> node_used;                    // host RAM used per NUMA node
    std::vector<Range> ranges;                        // VMM address ranges
    std::unordered_map<uint64_t, Chunk> chunks;       // VMM physical chunks
    uint64_t next_handle = 1;
    int fail_next = 0;                                // the next N allocation attempts refuse
    size_t fail_min = 0;                              // every allocation of at least this refuses (0: off)
    uint64_t register_calls = 0;                      // host_register calls made (p3-host-arena's "no register on the step path")
};

std::mutex& mtx() {
    static std::mutex m;
    return m;
}
State& st() {
    static State* s = new State;   // never destroyed: the tables outlive any static destructor's frees
    return *s;
}
thread_local Error t_last = kSuccess;

void set_err(Error e) { t_last = e; }

int cur_or(int dev) { return dev < 0 ? st().current : dev; }   // (lock held)

size_t node_cap(int node) {   // (lock held)
    const State& s = st();
    if (!s.cfg.node_caps.empty() && node < (int) s.cfg.node_caps.size()) return s.cfg.node_caps[node];
    return s.cfg.node_bytes;
}

size_t node_count() {   // (lock held)
    const size_t n = st().cfg.numa_nodes > 0 ? (size_t) st().cfg.numa_nodes : 1;
    return n;
}

size_t live_device_bytes(int dev) {   // (lock held)
    const State& s = st();
    size_t b = 0;
    for (const auto& [p, a] : s.dev_allocs)
        if (a.dev == dev) b += a.bytes;
    for (const auto& [h, c] : s.chunks)
        if (c.dev == dev) b += c.bytes;
    return b + (dev == s.current ? (size_t) s.foreign : 0);
}

/// The unified pool's live bytes (MU-4): every device allocation, VMM chunk, host allocation and the
/// foreign process's grab - the one pool counted once (CTX-3).  (lock held)
size_t live_pool_bytes() {
    const State& s = st();
    size_t b = 0;
    for (const auto& [p, a] : s.dev_allocs) b += a.bytes;
    for (const auto& [h, c] : s.chunks) b += c.bytes;
    for (const auto& [p, a] : s.host_allocs) b += a.bytes;
    return b + (size_t) s.foreign;
}

/// The unified pool's capacity: the planner's unified_capacity rule over the same facts
/// (planner.hpp's Metal branch - pool - OS allowance, then the lesser of the raised wired limit and the
/// working-set ceiling), so the fake's ceiling and the planner's unified_capacity are one number.
uint64_t unified_capacity_of(const Config& cfg) {
    const UnifiedFacts& f = cfg.unified_facts;
    uint64_t cap = f.pool_bytes > f.os_allowance_bytes ? f.pool_bytes - f.os_allowance_bytes : 0;
    if (f.recommended_max_working_set_bytes != 0)
        cap = std::min(cap, f.recommended_max_working_set_bytes);
    if (f.wired_limit_bytes != 0) cap = std::min(cap, f.wired_limit_bytes);
    return cap;
}

size_t pinned_now() {   // (lock held)
    size_t b = 0;
    for (const auto& [p, a] : st().host_allocs) b += a.bytes;
    return b;
}

int node_of(int dev) {   // (lock held): the NUMA node a device's host memory is placed on
    const int n = (int) node_count();
    return (cur_or(dev) % n + n) % n;
}

/// The allocation gate: the fault-injection rules, in their order.
bool alloc_allowed(size_t bytes) {
    State& s = st();
    if (s.fail_next > 0) {
        --s.fail_next;
        set_err(kErrorMemoryAllocation);
        return false;
    }
    if (s.fail_min != 0 && bytes >= s.fail_min) {
        set_err(kErrorMemoryAllocation);
        return false;
    }
    return true;
}

/// A device address resolves to the memory behind it AND the bytes contiguous with it in that backing (a VMM
/// span crosses chunk boundaries, so the callers - memset, memcpy - work a mapping's worth at a time).  An
/// allocation's own addresses resolve whole (the allocation is one run); a range's addresses resolve per mapping.
bool resolve_piece(const void* p, char** mem, size_t* avail) {
    State& s = st();
    if (p == nullptr) return false;
    const auto up = reinterpret_cast<uintptr_t>(p);
    for (auto& [base, a] : s.dev_allocs) {
        const auto b = reinterpret_cast<uintptr_t>(base);
        if (up >= b && up < b + a.bytes) {
            *mem = (char*) p;
            *avail = (size_t) (b + a.bytes - up);
            return true;
        }
    }
    for (const Range& r : s.ranges) {
        if (up < r.va || up >= r.va + r.bytes) continue;
        for (const Mapping& m : r.maps) {
            const uintptr_t lo = r.va + m.placement;
            if (up < lo || up >= lo + m.bytes) continue;
            const auto it = s.chunks.find(m.handle);
            if (it == s.chunks.end()) return false;
            *mem = static_cast<char*>(it->second.ptr) + m.chunk_offset + (up - lo);
            *avail = (size_t) (lo + m.bytes - up);
            return true;
        }
    }
    return false;
}

size_t roundup(size_t v, size_t r) { return r == 0 ? v : (v + r - 1) / r * r; }

void* host_map(size_t bytes) {
#if defined(__linux__) || defined(__APPLE__)
    // zeroed, like the fake's device memory: a slot read before it is filled is a deterministic wrong answer
    void* p = mmap(nullptr, bytes == 0 ? 1 : bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
#else
    return calloc(bytes == 0 ? 1 : bytes, 1);
#endif
}

void host_unmap(void* p, size_t bytes) {
#if defined(__linux__) || defined(__APPLE__)
    munmap(p, bytes == 0 ? 1 : bytes);
#else
    free(p);
#endif
}

}  // namespace

void configure(const Config& cfg) {
    std::lock_guard<std::mutex> g(mtx());
    State& s = st();
    s = State{};
    s.cfg = cfg;
    s.node_used.assign(node_count(), 0);
}

const Config& config() {
    std::lock_guard<std::mutex> g(mtx());
    return st().cfg;
}

Error get_device_count(int* n) {
    std::lock_guard<std::mutex> g(mtx());
    if (n == nullptr) return kErrorInvalidValue;
    *n = st().cfg.device_count;
    return kSuccess;
}

Error get_device(int* dev) {
    std::lock_guard<std::mutex> g(mtx());
    if (dev == nullptr) return kErrorInvalidValue;
    *dev = st().current;
    return kSuccess;
}

Error set_device(int dev) {
    std::lock_guard<std::mutex> g(mtx());
    if (dev < 0 || dev >= st().cfg.device_count) {
        set_err(kErrorInvalidValue);
        return kErrorInvalidValue;
    }
    st().current = dev;
    return kSuccess;
}

Error device_synchronize() { return kSuccess; }   // immediate streams: nothing is ever in flight

Error device_integrated(int* v, int dev) {
    std::lock_guard<std::mutex> g(mtx());
    if (v == nullptr || dev >= st().cfg.device_count) return kErrorInvalidValue;
    // unified mode is unified by definition (MU-4): the one pool IS the integrated device's memory
    *v = (st().cfg.unified || st().cfg.integrated) ? 1 : 0;
    return kSuccess;
}

Error device_get_attribute(int attr, int* v, int dev) {
    std::lock_guard<std::mutex> g(mtx());
    if (v == nullptr || dev >= st().cfg.device_count) return kErrorInvalidValue;
    if (attr == kAttrIntegrated) {
        *v = (st().cfg.unified || st().cfg.integrated) ? 1 : 0;
        return kSuccess;
    }
    if (attr == kAttrCcMajor || attr == kAttrCcMinor) {
        *v = attr == kAttrCcMajor ? st().cfg.major : st().cfg.minor;
        return kSuccess;
    }
    set_err(kErrorInvalidValue);
    return kErrorInvalidValue;
}

Error mem_get_info(size_t* free_b, size_t* total_b, int dev) {
    std::lock_guard<std::mutex> g(mtx());
    if (free_b == nullptr || total_b == nullptr) return kErrorInvalidValue;
    dev = cur_or(dev);
    if (st().cfg.unified) {
        // the one pool (MU-4): the total is the footprint cap and the free figure follows every byte on
        // it - the device's and the host's alike (CTX-3: one pool counted once)
        const size_t cap = (size_t) unified_capacity_of(st().cfg);
        const size_t live = live_pool_bytes();
        *total_b = cap;
        *free_b = live >= cap ? 0 : cap - live;
        return kSuccess;
    }
    const size_t total = st().cfg.vram_bytes;
    const size_t live = live_device_bytes(dev);
    *total_b = total;
    *free_b = live >= total ? 0 : total - live;
    return kSuccess;
}

bool is_unified() {
    std::lock_guard<std::mutex> g(mtx());
    return st().cfg.unified;
}

uint64_t unified_capacity() {
    std::lock_guard<std::mutex> g(mtx());
    return st().cfg.unified ? unified_capacity_of(st().cfg) : 0;
}

uint64_t unified_used_bytes() {
    std::lock_guard<std::mutex> g(mtx());
    return st().cfg.unified ? live_pool_bytes() : 0;
}

int device_node(int dev) {
    std::lock_guard<std::mutex> g(mtx());
    return node_of(dev);
}

Error malloc_device(void** p, size_t bytes, int dev) {
    std::lock_guard<std::mutex> g(mtx());
    if (p == nullptr || bytes == 0) {
        set_err(kErrorInvalidValue);
        return kErrorInvalidValue;
    }
    dev = cur_or(dev);
    if (!alloc_allowed(bytes)) return t_last;
    const size_t cap = st().cfg.unified ? (size_t) unified_capacity_of(st().cfg) : st().cfg.vram_bytes;
    const size_t live = st().cfg.unified ? live_pool_bytes() : live_device_bytes(dev);
    if (bytes > cap - std::min(live, cap)) {
        set_err(kErrorMemoryAllocation);
        return kErrorMemoryAllocation;
    }
    void* q = host_map(bytes);
    if (q == nullptr) {
        set_err(kErrorMemoryAllocation);
        return kErrorMemoryAllocation;
    }
    st().dev_allocs.emplace(q, DevAlloc{bytes, dev});
    *p = q;
    return kSuccess;
}

Error free_device(void* p) {
    std::lock_guard<std::mutex> g(mtx());
    auto it = st().dev_allocs.find(p);
    if (it == st().dev_allocs.end()) {
        set_err(kErrorInvalidValue);
        return kErrorInvalidValue;
    }
    host_unmap(it->first, it->second.bytes);
    st().dev_allocs.erase(it);
    return kSuccess;
}

uint64_t allocated_bytes() {
    std::lock_guard<std::mutex> g(mtx());
    return live_device_bytes(st().current);
}

uint64_t purged_bytes() { return 0; }   // nothing is purged while held on the fake

Error memset_device(void* p, int value, size_t bytes) {
    std::lock_guard<std::mutex> g(mtx());
    // a span crosses chunk boundaries one mapping at a time (the engine memsets a whole segmented arena)
    size_t done = 0;
    while (done < bytes) {
        char* q = nullptr;
        size_t avail = 0;
        if (!resolve_piece(static_cast<char*>(p) + done, &q, &avail)) {
            set_err(kErrorInvalidValue);
            return kErrorInvalidValue;
        }
        std::memset(q, value, std::min(bytes - done, avail));
        done += std::min(bytes - done, avail);
    }
    return kSuccess;
}

Error memcpy_sync(void* dst, const void* src, size_t bytes, int kind) {
    std::lock_guard<std::mutex> g(mtx());
    const bool dst_dev = (kind == 1 || kind == 3 || kind == 4);
    const bool src_dev = (kind == 2 || kind == 3 || kind == 4);
    if (kind > 4) {
        set_err(kErrorInvalidValue);
        return kErrorInvalidValue;
    }
    // the device sides resolve a mapping's worth at a time (a span crosses chunk boundaries); the host sides
    // are plain memory
    size_t done = 0;
    while (done < bytes) {
        const size_t left = bytes - done;
        char* d = static_cast<char*>(dst) + done;
        char* s = const_cast<char*>(static_cast<const char*>(src) + done);
        size_t n = left;
        if (dst_dev) {
            size_t avail = 0;
            if (!resolve_piece(d, &d, &avail)) {
                set_err(kErrorInvalidValue);
                return kErrorInvalidValue;
            }
            n = std::min(n, avail);
        }
        if (src_dev) {
            size_t avail = 0;
            if (!resolve_piece(s, &s, &avail)) {
                set_err(kErrorInvalidValue);
                return kErrorInvalidValue;
            }
            n = std::min(n, avail);
        }
        std::memcpy(d, s, n);
        done += n;
    }
    return kSuccess;
}

Error memcpy_async(void* dst, const void* src, size_t bytes, int kind) {
    return memcpy_sync(dst, src, bytes, kind);   // immediate streams: the copy is done on return
}

Error host_alloc(void** p, size_t bytes, int node) {
    std::lock_guard<std::mutex> g(mtx());
    if (p == nullptr || bytes == 0) {
        set_err(kErrorInvalidValue);
        return kErrorInvalidValue;
    }
    State& s = st();
    if (!alloc_allowed(bytes)) return t_last;
    node = node < 0 ? node_of(s.current) : node;
    if (node < 0 || node >= (int) node_count()) {
        set_err(kErrorInvalidValue);
        return kErrorInvalidValue;
    }
    if (s.cfg.unified) {
        // the one pool (MU-4): host bytes draw the same capacity device bytes do; the per-node caps and the
        // TTM-style pinned limit do not bind - there is no separate host tier (D-045)
        const size_t cap = (size_t) unified_capacity_of(s.cfg);
        const size_t live = live_pool_bytes();
        if (bytes > cap - std::min(live, cap)) {
            set_err(kErrorMemoryAllocation);
            return kErrorMemoryAllocation;
        }
    } else if (s.node_used[node] + bytes > node_cap(node) ||
               (s.cfg.pinned_cap_bytes != 0 && pinned_now() + bytes > s.cfg.pinned_cap_bytes)) {
        // the node's RAM, then the TTM-style pinned cap over the whole fake host
        set_err(kErrorMemoryAllocation);
        return kErrorMemoryAllocation;
    }
    void* q = host_map(bytes);
    if (q == nullptr) {
        set_err(kErrorMemoryAllocation);
        return kErrorMemoryAllocation;
    }
    s.host_allocs.emplace(q, HostAlloc{bytes, node});
    s.node_used[node] += bytes;
    *p = q;
    return kSuccess;
}

Error free_host(void* p) {
    std::lock_guard<std::mutex> g(mtx());
    auto it = st().host_allocs.find(p);
    if (it == st().host_allocs.end()) {
        set_err(kErrorInvalidValue);
        return kErrorInvalidValue;
    }
    if (it->second.registered) {   // (p1-gpu-fake 2: registered memory is the caller's - the fake never
        set_err(kErrorInvalidValue);   //  mapped it, so it must not munmap/free it; unregister it instead)
        return kErrorInvalidValue;
    }
    st().node_used[(size_t) it->second.node] -= it->second.bytes;
    host_unmap(it->first, it->second.bytes);
    st().host_allocs.erase(it);
    return kSuccess;
}

Error host_register(void* p, size_t bytes, int node) {
    std::lock_guard<std::mutex> g(mtx());
    if (p == nullptr || bytes == 0) {
        set_err(kErrorInvalidValue);
        return kErrorInvalidValue;
    }
    State& s = st();
    ++s.register_calls;   // counted before the cap checks: a refused registration is still a call (p3-host-arena)
    if (!alloc_allowed(bytes)) return t_last;
    node = node < 0 ? node_of(s.current) : node;
    if (node < 0 || node >= (int) node_count()) {
        set_err(kErrorInvalidValue);
        return kErrorInvalidValue;
    }
    if (s.cfg.unified) {
        // the one pool (MU-4): the registered bytes draw the shared capacity too; the node and pinned
        // caps do not bind (no separate host tier - D-045)
        const size_t cap = (size_t) unified_capacity_of(s.cfg);
        const size_t live = live_pool_bytes();
        if (bytes > cap - std::min(live, cap)) {
            set_err(kErrorMemoryAllocation);
            return kErrorMemoryAllocation;
        }
    } else if (s.node_used[node] + bytes > node_cap(node) ||
               (s.cfg.pinned_cap_bytes != 0 && pinned_now() + bytes > s.cfg.pinned_cap_bytes)) {
        set_err(kErrorMemoryAllocation);
        return kErrorMemoryAllocation;
    }
    s.host_allocs.emplace(p, HostAlloc{bytes, node, true});   // the caller's buffer: registered, not mapped
    s.node_used[node] += bytes;
    return kSuccess;
}

Error host_unregister(void* p) {
    std::lock_guard<std::mutex> g(mtx());
    auto it = st().host_allocs.find(p);
    if (it == st().host_allocs.end()) {
        set_err(kErrorInvalidValue);
        return kErrorInvalidValue;
    }
    if (!it->second.registered) {   // (p1-gpu-fake 2: allocated memory is the fake's own mapping - freeing
        set_err(kErrorInvalidValue);   //  it is how it goes away, not unregistering, which would leak it)
        return kErrorInvalidValue;
    }
    st().node_used[(size_t) it->second.node] -= it->second.bytes;
    st().host_allocs.erase(it);   // the buffer is the caller's: nothing is unmapped here
    return kSuccess;
}

Error host_get_device_pointer(void** dev, void* host) {
    std::lock_guard<std::mutex> g(mtx());
    if (dev == nullptr || host == nullptr) {
        set_err(kErrorInvalidValue);
        return kErrorInvalidValue;
    }
    // the fake's host memory is the device's: the device pointer is the host address (unified, as the Mac's is)
    *dev = host;
    return kSuccess;
}

int host_node_of(const void* p) {
    std::lock_guard<std::mutex> g(mtx());
    auto it = st().host_allocs.find(const_cast<void*>(p));
    return it == st().host_allocs.end() ? -1 : it->second.node;
}

size_t node_free_bytes(int node) {
    std::lock_guard<std::mutex> g(mtx());
    if (node < 0 || node >= (int) node_count()) return 0;
    if (st().cfg.unified) {
        // the one pool (MU-4): the pool's free figure is the node's figure - there is no separate host RAM
        const size_t cap = (size_t) unified_capacity_of(st().cfg);
        const size_t live = live_pool_bytes();
        return live >= cap ? 0 : cap - live;
    }
    return node_cap(node) - st().node_used[node];
}

int numa_node_count() {
    std::lock_guard<std::mutex> g(mtx());
    return (int) node_count();
}

size_t pinned_bytes() {
    std::lock_guard<std::mutex> g(mtx());
    return pinned_now();
}

uint64_t register_count() {
    std::lock_guard<std::mutex> g(mtx());
    return st().register_calls;
}

Error stream_create(Stream* s, unsigned) {
    if (s == nullptr) return kErrorInvalidValue;
    *s = new StreamImpl;
    return kSuccess;
}

Error stream_destroy(Stream s) {
    delete s;
    return kSuccess;
}

Error stream_synchronize(Stream) { return kSuccess; }
Error stream_query(Stream) { return kSuccess; }
Error stream_wait_event(Stream, Event, unsigned) { return kSuccess; }

Error event_create(Event* e, unsigned) {
    if (e == nullptr) return kErrorInvalidValue;
    *e = new EventImpl;
    return kSuccess;
}

Error event_destroy(Event e) {
    delete e;
    return kSuccess;
}

Error event_record(Event, Stream) { return kSuccess; }
Error event_query(Event) { return kSuccess; }
Error event_synchronize(Event) { return kSuccess; }

Error stream_begin_capture(Stream, int mode) {
    if (mode < 0 || mode > 2) {
        set_err(kErrorInvalidValue);
        return kErrorInvalidValue;
    }
    return kSuccess;   // the fake records nothing
}

Error stream_end_capture(Stream, Graph* g) {
    if (g == nullptr) return kErrorInvalidValue;
    *g = new int(0);   // an opaque handle; nothing is ever replayed
    return kSuccess;
}

Error launch_noop(double seconds) {
    double secs;
    {
        std::lock_guard<std::mutex> g(mtx());
        secs = seconds < 0 ? st().cfg.kernel_seconds : seconds;
    }
    if (secs > 0) std::this_thread::sleep_for(std::chrono::duration<double>(secs));
    return kSuccess;
}

Error launch_noop_on(Stream s, double seconds) {
    if (s == nullptr) {
        set_err(kErrorInvalidValue);
        return kErrorInvalidValue;
    }
    return launch_noop(seconds);
}

void fail_next_allocations(int n) {
    std::lock_guard<std::mutex> g(mtx());
    st().fail_next = n;
}

void fail_allocations_at_least(size_t bytes) {
    std::lock_guard<std::mutex> g(mtx());
    st().fail_min = bytes;
}

void grab_vram(size_t bytes) {
    std::lock_guard<std::mutex> g(mtx());
    st().foreign += bytes;
}

void release_vram(size_t bytes) {
    std::lock_guard<std::mutex> g(mtx());
    State& s = st();
    s.foreign = bytes >= s.foreign ? 0 : s.foreign - bytes;
}

bool vmm_supported(int dev) {
    std::lock_guard<std::mutex> g(mtx());
    return cur_or(dev) < st().cfg.device_count;
}

uint64_t vmm_granularity() {
    std::lock_guard<std::mutex> g(mtx());
    return st().cfg.vmm_granularity;
}

Error vmm_address_reserve(uint64_t* va, size_t bytes) {
    std::lock_guard<std::mutex> g(mtx());
    if (va == nullptr || bytes == 0) {
        set_err(kErrorInvalidValue);
        return kErrorInvalidValue;
    }
#if defined(__linux__) || defined(__APPLE__)
    const size_t n = roundup(bytes, st().cfg.vmm_granularity);
    void* p = mmap(nullptr, n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
        set_err(kErrorMemoryAllocation);
        return kErrorMemoryAllocation;
    }
    st().ranges.push_back(Range{reinterpret_cast<uint64_t>(p), n, {}});
    *va = reinterpret_cast<uint64_t>(p);
    return kSuccess;
#else
    set_err(kErrorInvalidValue);
    return kErrorInvalidValue;   // the fake's VMM is POSIX' (Linux, macOS)
#endif
}

Error vmm_address_free(uint64_t va, size_t) {
    std::lock_guard<std::mutex> g(mtx());
    State& s = st();
    for (auto it = s.ranges.begin(); it != s.ranges.end(); ++it) {
        if (it->va != va) continue;
#if defined(__linux__) || defined(__APPLE__)
        munmap(reinterpret_cast<void*>(va), it->bytes);
#endif
        s.ranges.erase(it);
        return kSuccess;
    }
    set_err(kErrorInvalidValue);
    return kErrorInvalidValue;
}

Error vmm_create(uint64_t* handle, size_t bytes, int dev) {
    std::lock_guard<std::mutex> g(mtx());
    if (handle == nullptr || bytes == 0) {
        set_err(kErrorInvalidValue);
        return kErrorInvalidValue;
    }
    State& s = st();
    dev = cur_or(dev);
    if (!alloc_allowed(bytes)) return t_last;
    const size_t n = roundup(bytes, st().cfg.vmm_granularity);
    // the one pool (MU-4): a VMM chunk draws the shared capacity like every other allocation
    const size_t cap = s.cfg.unified ? (size_t) unified_capacity_of(s.cfg) : st().cfg.vram_bytes;
    const size_t live = s.cfg.unified ? live_pool_bytes() : live_device_bytes(dev);
    if (n > cap - std::min(live, cap)) {
        set_err(kErrorMemoryAllocation);
        return kErrorMemoryAllocation;
    }
    void* q = host_map(n);
    if (q == nullptr) {
        set_err(kErrorMemoryAllocation);
        return kErrorMemoryAllocation;
    }
    const uint64_t h = s.next_handle++;
    s.chunks.emplace(h, Chunk{q, n, dev});
    *handle = h;
    return kSuccess;
}

Error vmm_release(uint64_t handle) {
    std::lock_guard<std::mutex> g(mtx());
    State& s = st();
    auto it = s.chunks.find(handle);
    if (it == s.chunks.end()) {
        set_err(kErrorInvalidValue);
        return kErrorInvalidValue;
    }
    // lenient where the driver is pedantic: a chunk still mapped lets its mappings go first (the engine's own
    // paths always unmap before releasing; the fake refuses nothing the engine's code does)
    for (Range& r : s.ranges)
        r.maps.erase(std::remove_if(r.maps.begin(), r.maps.end(),
                                    [handle](const Mapping& m) { return m.handle == handle; }),
                     r.maps.end());
    host_unmap(it->second.ptr, it->second.bytes);
    s.chunks.erase(it);
    return kSuccess;
}

Error vmm_map(uint64_t va, size_t bytes, size_t offset, uint64_t handle) {
    std::lock_guard<std::mutex> g(mtx());
    State& s = st();
    const auto chunk = s.chunks.find(handle);
    if (chunk == s.chunks.end()) {
        set_err(kErrorInvalidValue);
        return kErrorInvalidValue;
    }
    // (p1-gpu-fake 3: cuMemMap is pedantic on the physical side too - the bytes from the offset must fit
    //  the chunk, or resolve_piece would hand out pointers past the chunk's real memory)
    if (offset > chunk->second.bytes || bytes > chunk->second.bytes - offset) {
        set_err(kErrorInvalidValue);
        return kErrorInvalidValue;
    }
    // cuMemMap's shape: `va` is where in the reserved range the mapping sits, `offset` the offset inside the
    // physical chunk (the engine maps every segment at its own address with the chunk's offset 0)
    for (Range& r : s.ranges) {
        if (va < r.va || va + bytes > r.va + r.bytes) continue;
        r.maps.push_back(Mapping{static_cast<size_t>(va - r.va), bytes, offset, handle});
        return kSuccess;
    }
    set_err(kErrorInvalidValue);
    return kErrorInvalidValue;
}

Error vmm_unmap(uint64_t va, size_t bytes) {
    std::lock_guard<std::mutex> g(mtx());
    State& s = st();
    for (Range& r : s.ranges) {
        if (va < r.va || va + bytes > r.va + r.bytes) continue;
        r.maps.erase(std::remove_if(r.maps.begin(), r.maps.end(), [&](const Mapping& m) {
                         const uintptr_t lo = r.va + m.placement;
                         return lo < va + bytes && va < lo + m.bytes;
                     }),
                     r.maps.end());
        return kSuccess;
    }
    set_err(kErrorInvalidValue);
    return kErrorInvalidValue;
}

Error vmm_set_access(uint64_t, size_t) { return kSuccess; }   // the fake's memory is always readable and writable

const void* vmm_resolve(const void* p) {
    std::lock_guard<std::mutex> g(mtx());
    char* mem = nullptr;
    size_t avail = 0;
    return resolve_piece(p, &mem, &avail) ? static_cast<const void*>(mem) : nullptr;
}

Error last_error() { return t_last; }

const char* error_string(Error e) {
    switch (e) {
        case kSuccess: return "no error";
        case kErrorInvalidValue: return "invalid value";
        case kErrorMemoryAllocation: return "out of memory";
        case kErrorNotReady: return "device is still busy executing previous requests";
        default: return "unknown error";
    }
}

}  // namespace maya::gpu::fake