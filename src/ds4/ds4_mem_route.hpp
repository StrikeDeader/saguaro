// src/ds4/ds4_mem_route.hpp - the DS4 engine's allocations route through the Ledger here
// (PLAN-p7-ds4-port-1 unit 1; ref/ARCH-saguaro.md 5.1 + 18, SPEC MEM-1/MEM-2; the pattern is QFN's
// engines/qfn/include/saguaro_qfn/core/mem_route.hpp, p2-route-allocs).
//
// MEM-1: the Ledger is the one component that knows every device and pinned-host allocation, each with
// an owner tag. Unlike QFN's route (P2), this route makes no raw call of its own: the engine keeps its
// raw calls - the direct cudaMalloc/cudaHostAlloc sites of ds4_model.cu stay until units 2-3 route them
// (the allowlist entry tools/lint/raw_alloc_allow.txt names src/ds4/ until then) - and the engine's two
// central allocation shapes record through here: dalloc (device memory) and halloc/hmap (pinned host,
// with the NUMA node ns_alloc placed them on). The frees un-record BEFORE the raw call (QFN's review
// F2's shape: between a successful free and its un-record another thread's allocation can be handed the
// same address, and a late un-record would then erase the NEW allocation's record).
//
// Observe-only, as P2 was: the Ledger counts (the owner rows, the conversation rows, the per-slot
// backed bytes); nothing is admitted on it yet - the engine's own sizing stays the engine's until
// units 2-3 (the design's U1/U2: the planner sizes, the claims book). The backend refuses everything:
// the raw calls are the engine's, and the Ledger never allocates in unit 1.
//
// Pure host C++: no CUDA, no HIP (the CPU unit test - models/ds4/tests/ds4_mem_route_test.cpp - runs
// it against the Ledger directly, and the engine's HIP build compiles it unchanged).
#pragma once

#include "saguaro/mem/backend.hpp"
#include "saguaro/mem/ledger.hpp"
#include "saguaro/mem/types.hpp"

#include <cstddef>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace maya::ds4::mem_route {

using saguaro::mem::Backend;
using saguaro::mem::BackendError;
using saguaro::mem::ConvId;
using saguaro::mem::kNoConv;
using saguaro::mem::kNoDevice;
using saguaro::mem::kNoNode;
using saguaro::mem::Ledger;
using saguaro::mem::Owner;
using saguaro::mem::Table;
using saguaro::mem::Tag;
using saguaro::mem::Where;

// The rejecting backend: the engine makes the raw calls itself, so the Ledger's backend is never asked
// to allocate in unit 1 (QFN's ObserverBackend, same shape).
class ObserverBackend final : public Backend {
public:
    BackendError alloc_device(int dev, size_t bytes, void** ptr) override {
        (void) dev; (void) bytes; (void) ptr;
        return BackendError::unsupported;
    }
    BackendError free_device(void* ptr) override { (void) ptr; return BackendError::unsupported; }
    BackendError alloc_host(size_t bytes, bool pinned, void** ptr) override {
        (void) bytes; (void) pinned; (void) ptr;
        return BackendError::unsupported;
    }
    BackendError free_host(void* ptr) override { (void) ptr; return BackendError::unsupported; }
    BackendError register_host(void* ptr, size_t bytes) override {
        (void) ptr; (void) bytes;
        return BackendError::unsupported;
    }
    BackendError unregister_host(void* ptr) override { (void) ptr; return BackendError::unsupported; }
    BackendError mem_get_info(int dev, size_t* free_bytes, size_t* total_bytes) override {
        (void) dev; (void) free_bytes; (void) total_bytes;
        return BackendError::unsupported;
    }
    const char* name() const override { return "observer"; }
};

inline Backend& observer_backend() {
    static Backend* b = new ObserverBackend;   // leaked on purpose: the process ends with it
    return *b;
}

// The one Ledger of the process (ARCH 5.1: the one shared structure). Leaked, never destroyed: a routed
// free can run at process exit, and a destroyed Ledger would make that undefined (QFN's route's note).
inline Ledger& ledger() {
    static Ledger* l = new Ledger(observer_backend());
    return *l;
}

// The whole ledger at one instant (MEM-2; the load table and /metrics read it from here).
inline Table table() { return ledger().table(); }

// ---- the ambient owner scope --------------------------------------------------------------------------

// Who holds the bytes right now, on this thread (QFN's Scope, same shape). The engine opens a Scope
// around the allocation phases it knows the owner of (unit 1: place_experts -> experts, el_fill -> kv);
// a routed allocation outside any Scope is recorded as Owner::other. The stack is thread-local: a
// conversation's own thread tags its own bytes.
class Scope {
public:
    Scope(Owner owner, int dev = kNoDevice, ConvId conv = kNoConv) : tag_{owner, conv, dev} {
        stack().push_back(this);
    }
    ~Scope() { stack().pop_back(); }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

    Owner owner() const { return tag_.owner; }
    ConvId conv() const { return tag_.conv; }
    int dev() const { return tag_.dev; }

    // The innermost open Scope, or nullptr.
    static const Scope* current() {
        const std::vector<const Scope*>& s = stack();
        return s.empty() ? nullptr : s.back();
    }

private:
    Tag tag_;
    static std::vector<const Scope*>& stack() {
        static thread_local std::vector<const Scope*> s;
        return s;
    }
};

// The tag a routed allocation gets: the innermost Scope's owner / conversation / device. Unlike QFN's
// route there is no device probe here (no CUDA in this header): the caller passes the device it
// allocated on (dalloc's Dev::id; the host kinds take the node), so the tag's device is the Scope's or
// kNoDevice.
inline Tag ambient_tag() {
    Tag tag;
    const Scope* s = Scope::current();
    if (s != nullptr) {
        tag.owner = s->owner();
        tag.conv = s->conv();
        tag.dev = s->dev();
    }
    return tag;
}

// ---- the tracked pointers (the frees' half of the pair) ------------------------------------------------

struct Record {
    Where where = Where::device;
    int dev = kNoDevice;
    int node = kNoNode;
    size_t bytes = 0;
    Tag tag;
};

inline std::mutex& tracked_mu() {
    static std::mutex m;
    return m;
}

inline std::unordered_map<void*, Record>& tracked() {
    static std::unordered_map<void*, Record> t;
    return t;
}

// Record an allocation the caller already made: the pointer goes into the route's map (so its free
// finds it) and the bytes into the Ledger (so the owner row, the conversation row and the view's backed
// bytes grow). The map entry is keyed by the pointer alone, so this assignment would silently overwrite
// a live record if one were still there - the routed frees never leave one (they untrack before the raw
// call), so the overwrite only ever replaces a record the route itself is about to fail to remove.
inline void track_alloc(void* p, Where where, int dev, int node, size_t bytes, const Tag& tag) {
    if (p == nullptr || bytes == 0) return;
    {
        std::lock_guard lock(tracked_mu());
        tracked()[p] = Record{where, dev, node, bytes, tag};
    }
    (void) ledger().note_alloc(where, dev, node, bytes, tag);
}

// The un-record half of the pair: erase the pointer's record and charge the Ledger's un-record with the
// removed record's own where/dev/node/bytes/tag. Returns false when the route never saw the pointer (a
// raw allocation the route does not cover yet - one of the engine's direct sites, or another
// library's): a pure pass-through, nothing to un-record. Callers run this BEFORE the raw free (F2).
// The `out` overload hands the removed record back, so a routed free can re-record it if the raw call
// then fails (retrack below); the plain overload is the callers that free unconditionally.
inline bool untrack(void* p, Record* out) {
    if (p == nullptr || out == nullptr) return false;
    bool found = false;
    {
        std::lock_guard lock(tracked_mu());
        auto it = tracked().find(p);
        if (it != tracked().end()) {
            *out = it->second;
            tracked().erase(it);
            found = true;
        }
    }
    if (found) ledger().note_free(out->where, out->dev, out->node, out->bytes, out->tag);
    return found;
}

inline bool untrack(void* p) {
    Record out;
    return untrack(p, &out);
}

// Re-record what untrack removed when the raw free then FAILED: the bytes are still live, so the map
// entry goes back and the Ledger charges them again with the same record (QFN's route, same reason - a
// failed free of a tracked pointer must not lose count of memory that still exists). No concurrent
// thread can hold the address in between (the raw free failed, so the allocation stands).
inline void retrack(void* p, const Record& r) {
    if (p == nullptr || r.bytes == 0) return;
    {
        std::lock_guard lock(tracked_mu());
        tracked()[p] = r;
    }
    (void) ledger().note_alloc(r.where, r.dev, r.node, r.bytes, r.tag);
}

// The tracked pointers' count (the tests' pairing check).
inline size_t tracked_count() {
    std::lock_guard lock(tracked_mu());
    return tracked().size();
}

// ---- the routed wrappers (PLAN-p7-ds4-port-2 unit 2; QFN's mem_route pattern, p2-route-allocs) ------------
//
// The engine's direct cudaMalloc/cudaHostAlloc/cudaMallocHost sites route through these: each wrapper
// makes the exact raw call - flags, device and error codes untouched, observe-only, the admission does
// not change - and records the result under the ambient owner Scope. The frees are the inverted shape:
// they un-record BEFORE the raw call and re-record if it fails (F2), so a just-freed address can never
// be handed to another thread's allocation under this thread's stale record. One source for the CUDA and
// HIP builds: <cuda_runtime.h> resolves to the real CUDA header or, on HIP, to include/saguaro/hip_compat's
// shim (force-included by the HIP build and the syntax check), so the raw calls below ARE cudaMalloc on
// CUDA and hipMalloc on HIP. The device rows carry the current device (cudaGetDevice); the host kinds
// carry kNoNode - the node is not in the ambient Tag here (QFN's route's known gap, same): the central
// halloc/hmap record the NUMA node ns_alloc placed them on, and these direct sites do not know it.
#if defined(__CUDACC__) || defined(MAYA_USE_HIP) || defined(__HIPCC__)

#if __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#else
#include <hip/hip_runtime.h>
#endif

inline int route_current_device() {
    int d = kNoDevice;
    if (cudaGetDevice(&d) != cudaSuccess) {
        (void) cudaGetLastError();
        d = kNoDevice;
    }
    return d;
}

// The tag a routed allocation gets: the ambient Scope's owner / conversation, the Scope's device or the
// current device when the Scope named none.
inline Tag route_tag() {
    Tag tag = ambient_tag();
    if (tag.dev == kNoDevice) tag.dev = route_current_device();
    return tag;
}

template <class T>
inline cudaError_t routed_cudaMalloc(T** p, size_t bytes) {
    cudaError_t e = cudaMalloc(p, bytes);
    if (e == cudaSuccess) {
        const Tag tag = route_tag();
        track_alloc(*p, Where::device, tag.dev, kNoNode, bytes, tag);
    }
    return e;
}

// Records a device allocation the caller made with a raw call the routed wrappers do not cover (the
// peer all-reduce's hipExtMallocWithFlags - uncached / fine-grained VRAM, whose shape differs per
// toolkit): the same record routed_cudaMalloc would make - the ambient Scope's owner / conversation,
// the Scope's device or the current device. The matching free is routed_cudaFree (un-record before
// the raw call, F2).
inline void route_record_device(void* p, size_t bytes) {
    const Tag tag = route_tag();
    track_alloc(p, Where::device, tag.dev, kNoNode, bytes, tag);
}

inline cudaError_t routed_cudaFree(void* p) {
    Record r;
    const bool had = untrack(p, &r);
    cudaError_t e = cudaFree(p);
    if (had && e != cudaSuccess) retrack(p, r);
    return e;
}

template <class T>
inline cudaError_t routed_cudaHostAlloc(T** p, size_t bytes, unsigned flags) {
    cudaError_t e = cudaHostAlloc(p, bytes, flags);
    if (e == cudaSuccess) {
        const Tag tag = ambient_tag();
        track_alloc(*p, Where::host_pinned, kNoDevice, kNoNode, bytes, tag);
    }
    return e;
}

inline cudaError_t routed_cudaFreeHost(void* p) {
    Record r;
    const bool had = untrack(p, &r);
    cudaError_t e = cudaFreeHost(p);
    if (had && e != cudaSuccess) retrack(p, r);
    return e;
}

template <class T>
inline cudaError_t routed_cudaMallocHost(T** p, size_t bytes) {
    cudaError_t e = cudaMallocHost(p, bytes);
    if (e == cudaSuccess) {
        const Tag tag = ambient_tag();
        track_alloc(*p, Where::host_pinned, kNoDevice, kNoNode, bytes, tag);
    }
    return e;
}

#endif  // the routed wrappers (GPU builds)

}  // namespace maya::ds4::mem_route