// runtime/mem/ledger.hpp - the memory Ledger (p2-ledger-lib, ref/ARCH-saguaro.md 5.1 + 2.1;
// SPEC MEM-1, MEM-2, MEM-3, MEM-11).
//
// The one shared structure: per-owner byte counters are atomics, read lock-free by `stat` (bytes()/peak()
// take no lock); the mutex is taken for reserve/commit/unback/release/retag, the table() snapshot and the
// observe-only note_alloc/note_free - the first group runs on the `mem` thread or at a quiet point, never
// on the steady decode path (ARCH 2.1), while the notes run on whatever engine thread allocates (the
// routed wrappers of p2-route-allocs call them from every allocation site). Per device and per host the
// Ledger knows capacity, named fixed overheads, reserved and backed bytes, per owner and per conversation,
// current and peak (MEM-2).
//
// P2 is observe-only: the engine records through the route (engines/qfn's include/saguaro_qfn/core/mem_route.hpp,
// the raw calls and the tags live there) but does not allocate THROUGH the Ledger yet - no admission reads
// it (PLAN-migration P2 item 4). The backend is injected, so the CPU unit test runs the whole ledger
// against a fake backend (no GPU).
#pragma once

#include "saguaro/mem/backend.hpp"
#include "saguaro/mem/types.hpp"

#include <array>
#include <atomic>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace saguaro::mem {

// The Ledger's mutex, with a test hook (p3-step-overhead item 2; SPEC PERF-9: the hot path "takes no
// ledger lock ... in steady state"; ARCH 2.1/2.4).  Built with -DSAGUARO_MEM_LEDGER_TEST_HOOKS=1
// every acquisition of the mutex is counted, so a test can prove the count did not move across a
// run (tests/perf/step_overhead.cpp); the counter is a relaxed atomic, only read by the hook's own
// tests.  OFF by default: a production build keeps std::mutex and pays nothing for the hook.
#ifdef SAGUARO_MEM_LEDGER_TEST_HOOKS
class LedgerMutex {
public:
    void lock() {
        locks().fetch_add(1, std::memory_order_relaxed);
        mu_.lock();
    }
    bool try_lock() {
        if (mu_.try_lock()) {                 // (p3-step-overhead 1: a failed try_lock is not an acquisition)
            locks().fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        return false;
    }
    void unlock() { mu_.unlock(); }

    static std::atomic<uint64_t>& locks() {
        static std::atomic<uint64_t> n{0};
        return n;
    }
    static void reset_lock_count() { locks().store(0, std::memory_order_relaxed); }

private:
    std::mutex mu_;
};
#else
using LedgerMutex = std::mutex;
#endif

inline bool owner_valid(Owner owner) {
    return static_cast<size_t>(owner) < static_cast<size_t>(Owner::kOwnerCount);
}

inline const char* owner_name(Owner owner) {
    static constexpr const char* kNames[] = {
        "weights", "kv", "experts", "vision", "scratch", "blas_ws", "graph_pool",
        "comm", "driver", "pinned_staging", "ple", "drafter", "other",
    };
    static_assert(sizeof(kNames) / sizeof(kNames[0]) == static_cast<size_t>(Owner::kOwnerCount));
    return owner_valid(owner) ? kNames[static_cast<size_t>(owner)] : "??";
}

inline const char* backend_error_name(BackendError e) {
    switch (e) {
        case BackendError::ok: return "ok";
        case BackendError::invalid_argument: return "invalid_argument";
        case BackendError::out_of_memory: return "out_of_memory";
        case BackendError::unsupported: return "unsupported";
        case BackendError::unknown: return "unknown";
    }
    return "??";
}

// The Ledger. Header-only like the rest of the pure runtime pieces (the kv_ctx_guarantee.hpp pattern):
// one translation unit per engine that routes through it, no build-graph change until P2 item 4.
class Ledger {
public:
    // Slot space: the per-owner counters are a fixed array indexed by (owner, slot), so `stat` reads them
    // lock-free (ARCH 2.1). 16 slots per kind: devices 0-15, unified 0-15, the host kinds by NUMA node.
    static constexpr int kMaxSlots = 16;
    static constexpr int kSlots = 4 * kMaxSlots;

    explicit Ledger(Backend& backend) : backend_(backend) {}

    Ledger(const Ledger&) = delete;
    Ledger& operator=(const Ledger&) = delete;

    // ---- registration at load (MEM-2) ---------------------------------------------------------------

    // The capacity of one device or host kind. Registering a slot makes it appear in table().
    void register_capacity(Where where, int dev, int node, uint64_t total_bytes) {
        int slot = slot_of(where, dev, node);
        if (slot < 0) return;
        std::lock_guard lock(mu_);
        registered_[slot] = true;
        capacity_[slot] = total_bytes;
    }

    // A named fixed overhead at load (MEM-3, D-007): the driver delta around context creation, the BLAS
    // workspace, the graph pools, NCCL/RCCL, the vision runtime. Names are kept for the reconcile report.
    // For the host kinds the `dev` argument is the NUMA node.
    void note_overhead(Where where, int dev, std::string_view name, uint64_t bytes) {
        int slot = slot_of(where, dev, kNoNode);
        if (slot < 0) return;
        std::lock_guard lock(mu_);
        registered_[slot] = true;
        overheads_[slot].emplace_back(name, bytes);
    }

    // A named overhead measured again and again (the P3 exit's MU-1: the Mac's host heap, refreshed with the
    // engine's report): the row of that name takes the new figure, or is added the first time.
    void set_overhead(Where where, int dev, std::string_view name, uint64_t bytes) {
        int slot = slot_of(where, dev, kNoNode);
        if (slot < 0) return;
        std::lock_guard lock(mu_);
        registered_[slot] = true;
        for (auto& o : overheads_[slot])
            if (o.first == name) {
                o.second = bytes;
                return;
            }
        overheads_[slot].emplace_back(name, bytes);
    }

    // ---- reserve / commit / release (ARCH 5.1) --------------------------------------------------------

    // Reserve `bytes` of a slot's room for one owner: accounting only, nothing is allocated yet. The host
    // kinds take the NUMA node from the tag's node, falling back to `dev`, then to node 0.
    bool reserve(Where where, int dev, size_t bytes, const Tag& tag, Reservation* out) {
        if (out == nullptr || bytes == 0 || !owner_valid(tag.owner)) return false;
        int node = is_host(where) ? host_index(tag.node, dev) : kNoNode;
        int slot = slot_of(where, dev, node);
        if (slot < 0) return false;
        std::lock_guard lock(mu_);
        registered_[slot] = true;   // a slot with a reservation is always in the table, capacity or not
        ResState st;
        st.res.id = next_res_++;
        st.res.where = where;
        st.res.dev = dev;
        st.res.node = node;
        st.res.tag = tag;
        st.res.bytes = bytes;
        st.res.live = true;
        reserved_[slot].fetch_add(bytes, std::memory_order_relaxed);
        res_state_.emplace(st.res.id, std::move(st));
        *out = res_state_[st.res.id].res;
        return true;
    }

    // Back [lo, hi) of a reservation physically through the backend and charge it to the owner.
    // The window must lie inside the reservation and must not overlap a committed chunk of it.
    bool commit(const Reservation& r, size_t lo, size_t hi, void** ptr) {
        std::lock_guard lock(mu_);
        return commit_locked(r, lo, hi, ptr, nullptr);
    }

    // Give [lo, hi) of a reservation back: the window must be exactly one committed chunk (P2 allocates
    // through the backend's pointer primitives, so a chunk is the granularity a commit/unback pair moves;
    // VMM sub-chunk unback arrives with the DeviceArena in P3). A failed backend free keeps the chunk and
    // its accounting: the bytes stay counted rather than vanish from the table.
    void unback(const Reservation& r, size_t lo, size_t hi) {
        if (hi <= lo) return;
        std::lock_guard lock(mu_);
        auto it = res_state_.find(r.id);
        if (it == res_state_.end() || !it->second.res.live) return;
        for (auto cit = chunks_.begin(); cit != chunks_.end(); ++cit) {
            const Chunk& c = cit->second;
            if (c.res != r.id || c.lo != lo || c.bytes != hi - lo) continue;
            if (!free_raw(c)) return;
            int slot = slot_of(c.where, c.dev, c.node);
            uncharge(slot, c.tag, c.bytes);
            backed_[slot].fetch_sub(c.bytes, std::memory_order_relaxed);
            chunks_.erase(cit);
            drop_range(it->second, lo, hi);
            return;
        }
    }

    // Give a whole reservation back: every committed chunk, then the reservation itself. A chunk whose
    // backend free fails stays counted (see unback).
    void release(const Reservation& r) {
        std::lock_guard lock(mu_);
        release_locked(r);
    }

    // Dedicated mode (MEM-11): move a committed chunk between owners without unpinning it - the give-way
    // between our own owners. The chunk's where / dev / node stand (a retag never moves memory between
    // devices); only the owner and the conversation change.
    bool retag(ChunkId chunk, const Tag& tag) {
        if (!owner_valid(tag.owner)) return false;
        std::lock_guard lock(mu_);
        auto it = chunks_.find(chunk);
        if (it == chunks_.end()) return false;
        Chunk& c = it->second;
        if ((tag.dev != kNoDevice && tag.dev != c.dev) || (tag.node != kNoNode && tag.node != c.node)) return false;
        if (c.tag.owner == tag.owner && c.tag.conv == tag.conv) return true;
        int slot = slot_of(c.where, c.dev, c.node);
        uncharge(slot, c.tag, c.bytes);
        c.tag.owner = tag.owner;
        c.tag.conv = tag.conv;
        charge(slot, c.tag, c.bytes);
        return true;
    }

    // ---- observe-only accounting (p2-route-allocs, PLAN-migration P2 item 4) --------------------------

    // Record an allocation the caller already made. The routed wrappers in engines/qfn
    // (include/saguaro_qfn/core/mem_route.hpp) perform the raw runtime calls themselves - flags, device and
    // error codes untouched, P2 is observe-only - and record each result here, so the Ledger is the one
    // component that knows every allocation (MEM-1) without the Ledger's backend being in the engine
    // build yet. No reservation and no chunk: the bytes are charged to the owner and the conversation row
    // and counted in the view's backed bytes, exactly as a commit would count them; `reserved` stays the
    // planner's room (P3's DeviceArena fills it). Returns false when the slot or the tag cannot hold the
    // bytes (nothing is counted, the caller's allocation stands either way).
    bool note_alloc(Where where, int dev, int node, size_t bytes, const Tag& tag) {
        if (bytes == 0 || !owner_valid(tag.owner)) return false;
        int slot = slot_of(where, dev, node);
        if (slot < 0) return false;
        std::lock_guard lock(mu_);
        registered_[slot] = true;   // a slot with a noted allocation is always in the table, capacity or not
        charge(slot, tag, bytes);
        backed_[slot].fetch_add(bytes, std::memory_order_relaxed);
        return true;
    }

    // The matching un-record: the routed free of a pointer the route tracked. The route only calls this
    // for pointers it recorded (and, since review F2, un-records before the raw free, so the pair stays
    // balanced even against a concurrent re-allocation of the address); should a note_free ever arrive
    // without its note_alloc anyway, the clamps - the owner row in uncharge and the view's backed bytes
    // here - keep the table honest instead of wrapping.
    void note_free(Where where, int dev, int node, size_t bytes, const Tag& tag) {
        if (bytes == 0 || !owner_valid(tag.owner)) return;
        int slot = slot_of(where, dev, node);
        if (slot < 0) return;
        std::lock_guard lock(mu_);
        uncharge(slot, tag, bytes);
        uint64_t b = backed_[slot].load(std::memory_order_relaxed);
        if (b >= bytes) backed_[slot].fetch_sub(bytes, std::memory_order_relaxed);
    }

    // ---- the one-shot shape (ARCH 5.1's `Block alloc(Where, size_t, Tag)`) ---------------------------

    bool alloc(Where where, int dev, size_t bytes, const Tag& tag, Block* out) {
        if (out == nullptr) return false;
        *out = Block{};
        Reservation r;
        if (!reserve(where, dev, bytes, tag, &r)) return false;
        void* p = nullptr;
        ChunkId chunk = kNoChunk;
        std::lock_guard lock(mu_);
        if (!commit_locked(r, 0, bytes, &p, &chunk)) {
            release_locked(r);
            return false;
        }
        out->ptr = p;
        out->bytes = bytes;
        out->where = where;
        out->dev = dev;
        out->tag = tag;
        out->res = r.id;
        out->chunk = chunk;
        out->live = true;
        return true;
    }

    void free_block(Block& block) {
        if (!block.live) return;
        std::lock_guard lock(mu_);
        auto rit = res_state_.find(block.res);
        if (rit == res_state_.end() || !rit->second.res.live) { block = Block{}; return; }
        ResState& st = rit->second;
        auto cit = chunks_.find(block.chunk);
        if (cit != chunks_.end() && cit->second.res == block.res) {
            const Chunk& c = cit->second;
            if (free_raw(c)) {
                int slot = slot_of(c.where, c.dev, c.node);
                size_t lo = c.lo, bytes = c.bytes;   // copied out: the node goes with the erase below
                uncharge(slot, c.tag, bytes);
                backed_[slot].fetch_sub(bytes, std::memory_order_relaxed);
                chunks_.erase(cit);
                drop_range(st, lo, lo + bytes);
            }
        }
        int slot = slot_of(st.res.where, st.res.dev, st.res.node);
        reserved_[slot].fetch_sub(st.res.bytes, std::memory_order_relaxed);
        st.res.live = false;
        res_state_.erase(rit);
        block = Block{};
    }

    // ---- views (lock-free atomics for bytes()/peak(); the mutex only for the snapshot) ---------------

    // Bytes held by one owner on one device (ARCH 5.1's shape: Where::device).
    uint64_t bytes(Owner owner, int dev) const {
        return bytes(owner, Where::device, dev);
    }

    // Bytes held by one owner in one slot: `dev` is the device index for Where::device / Where::unified
    // and the NUMA node for the host kinds. Lock-free (ARCH 2.1: `stat` reads these).
    uint64_t bytes(Owner owner, Where where, int dev) const {
        if (!owner_valid(owner)) return 0;
        int slot = slot_of(where, dev, kNoNode);
        if (slot < 0) return 0;
        return cur_[static_cast<size_t>(owner)][slot].load(std::memory_order_relaxed);
    }

    uint64_t peak(Owner owner, int dev) const { return peak_of(owner, Where::device, dev); }

    uint64_t peak_of(Owner owner, Where where, int dev) const {
        if (!owner_valid(owner)) return 0;
        int slot = slot_of(where, dev, kNoNode);
        if (slot < 0) return 0;
        return peak_[static_cast<size_t>(owner)][slot].load(std::memory_order_relaxed);
    }

    uint64_t reserved(Where where, int dev) const {
        int slot = slot_of(where, dev, kNoNode);
        if (slot < 0) return 0;
        return reserved_[slot].load(std::memory_order_relaxed);
    }

    // The current bytes per owner, summed across every slot (p2-reconcile: the leak detector's input -
    // an owner whose bytes only grow across idle periods). Lock-free reads (ARCH 2.1).
    void owner_totals(std::array<uint64_t, static_cast<size_t>(Owner::kOwnerCount)>& out) const {
        for (size_t o = 0; o < out.size(); ++o) {
            uint64_t sum = 0;
            for (int slot = 0; slot < kSlots; ++slot) {
                sum += cur_[o][slot].load(std::memory_order_relaxed);
            }
            out[o] = sum;
        }
    }

    uint64_t backed(Where where, int dev) const {
        int slot = slot_of(where, dev, kNoNode);
        if (slot < 0) return 0;
        return backed_[slot].load(std::memory_order_relaxed);
    }

    // The whole ledger at one instant: one view per registered slot (capacity, named overheads, reserved,
    // backed; per-owner rows carry conv == kNoConv, per-conversation rows their conv), plus the totals.
    Table table() const {
        std::lock_guard lock(mu_);
        Table t;
        for (int slot = 0; slot < kSlots; ++slot) {
            if (!registered_[slot]) continue;
            DeviceTable v;
            v.where = view_where(slot);
            v.dev = view_dev(slot);
            v.node = view_node(slot);
            v.capacity = capacity_[slot];
            v.overhead_rows = overheads_[slot];
            for (const auto& [name, bytes] : v.overhead_rows) v.overheads += bytes;
            v.reserved = reserved_[slot].load(std::memory_order_relaxed);
            v.backed = backed_[slot].load(std::memory_order_relaxed);
            int row_dev = is_device_like(v.where) ? v.dev : kNoDevice;
            for (size_t o = 0; o < static_cast<size_t>(Owner::kOwnerCount); ++o) {
                uint64_t cur = cur_[o][slot].load(std::memory_order_relaxed);
                if (cur == 0) continue;
                v.owners.push_back(OwnerRow{static_cast<Owner>(o), kNoConv, row_dev, cur,
                                            peak_[o][slot].load(std::memory_order_relaxed)});
            }
            for (const auto& [key, vals] : conv_) {
                if (key.slot != slot || (vals.current == 0 && vals.peak == 0)) continue;
                v.owners.push_back(OwnerRow{key.owner, key.conv, row_dev, vals.current, vals.peak});
            }
            t.views.push_back(std::move(v));
            t.total_reserved += reserved_[slot].load(std::memory_order_relaxed);
            t.total_backed += backed_[slot].load(std::memory_order_relaxed);
        }
        return t;
    }

    // Diagnostics for the tests.
    size_t reservation_count() const {
        std::lock_guard lock(mu_);
        return res_state_.size();
    }
    size_t chunk_count() const {
        std::lock_guard lock(mu_);
        return chunks_.size();
    }

private:
    struct ResState {
        Reservation res;
        std::vector<std::pair<size_t, size_t>> ranges;   // committed [lo, hi) windows
    };

    struct ConvKey {
        Owner owner = Owner::other;
        ConvId conv = kNoConv;
        int slot = -1;
        bool operator==(const ConvKey& o) const { return owner == o.owner && conv == o.conv && slot == o.slot; }
    };
    struct ConvKeyHash {
        size_t operator()(const ConvKey& k) const {
            return static_cast<size_t>(static_cast<uint16_t>(k.owner)) * 1315423911u ^
                   static_cast<size_t>(k.conv) * 2654435761u ^ static_cast<size_t>(k.slot) * 97u;
        }
    };
    struct ConvVals {
        uint64_t current = 0;
        uint64_t peak = 0;
    };

    // The slot space: [device 0..15][unified 16..31][host_pageable 32..47][host_pinned 48..63].
    static bool is_host(Where where) { return where == Where::host_pageable || where == Where::host_pinned; }
    static bool is_device_like(Where where) { return where == Where::device || where == Where::unified; }

    // The kind each slot band holds, in slot order - the one source base_of AND view_where read, so the
    // slot layout and the table's labels can never drift apart (the Where enum's order - device,
    // host_pageable, host_pinned, unified - is NOT the slot order).
    static constexpr Where kSlotKinds[4] = {Where::device, Where::unified, Where::host_pageable, Where::host_pinned};

    static int base_of(Where where) {
        for (int i = 0; i < 4; ++i) {
            if (kSlotKinds[i] == where) return i * kMaxSlots;
        }
        return -1;
    }

    // The host kinds' index: the node, else the dev argument, else 0.
    static int host_index(int node, int dev) {
        if (node != kNoNode) return node;
        if (dev != kNoDevice) return dev;
        return 0;
    }

    static int slot_of(Where where, int dev, int node) {
        int base = base_of(where);
        if (base < 0) return -1;
        int idx = is_host(where) ? host_index(node, dev) : dev;
        if (idx < 0 || idx >= kMaxSlots) return -1;
        return base + idx;
    }

    static Where view_where(int slot) {
        int kind = slot / kMaxSlots;
        return (kind >= 0 && kind < 4) ? kSlotKinds[kind] : Where::device;
    }
    static int view_dev(int slot) { return is_device_like(view_where(slot)) ? slot % kMaxSlots : kNoDevice; }
    static int view_node(int slot) { return is_host(view_where(slot)) ? slot % kMaxSlots : kNoNode; }

    // Charge / uncharge one owner's counters and the per-conversation row (both under the mutex).
    void charge(int slot, const Tag& tag, size_t bytes) {
        auto& c = cur_[static_cast<size_t>(tag.owner)][slot];
        uint64_t now = c.fetch_add(bytes, std::memory_order_relaxed) + bytes;
        auto& p = peak_[static_cast<size_t>(tag.owner)][slot];
        uint64_t old_peak = p.load(std::memory_order_relaxed);
        if (now > old_peak) p.store(now, std::memory_order_relaxed);
        if (tag.conv != kNoConv) {
            ConvVals& vals = conv_[ConvKey{tag.owner, tag.conv, slot}];
            vals.current += bytes;
            if (vals.current > vals.peak) vals.peak = vals.current;
        }
    }

    // uncharge clamps EVERY row it touches - the owner row here and the conversation row below (note_free
    // clamps the view's backed bytes alongside) - so an unpaired un-record can never wrap a counter
    // (review F3): the table degrades to "this owner holds nothing more", never to 2^64 - 1. Writers all
    // hold mu_, so the load/store pair is as safe as the fetch_sub it replaces.
    void uncharge(int slot, const Tag& tag, size_t bytes) {
        auto& c = cur_[static_cast<size_t>(tag.owner)][slot];
        uint64_t now = c.load(std::memory_order_relaxed);
        c.store(now >= bytes ? now - bytes : 0, std::memory_order_relaxed);
        if (tag.conv != kNoConv) {
            auto it = conv_.find(ConvKey{tag.owner, tag.conv, slot});
            if (it != conv_.end()) {
                it->second.current = it->second.current >= bytes ? it->second.current - bytes : 0;
            }
        }
    }

    // The raw backend calls, by kind. The Ledger's only path to a backend; the raw allocation calls
    // themselves live in the backend file behind this interface (MEM-1).
    bool alloc_raw(Where where, int dev, size_t bytes, void** ptr) {
        BackendError e = BackendError::unknown;
        switch (where) {
            case Where::device: e = backend_.alloc_device(dev, bytes, ptr); break;
            case Where::unified: e = backend_.alloc_device(dev >= 0 ? dev : 0, bytes, ptr); break;
            case Where::host_pinned: e = backend_.alloc_host(bytes, true, ptr); break;
            case Where::host_pageable: e = backend_.alloc_host(bytes, false, ptr); break;
        }
        return e == BackendError::ok;
    }

    bool free_raw(const Chunk& c) {
        switch (c.where) {
            case Where::device:
            case Where::unified: return backend_.free_device(c.ptr) == BackendError::ok;
            case Where::host_pinned:
            case Where::host_pageable: return backend_.free_host(c.ptr) == BackendError::ok;
        }
        return false;
    }

    static void drop_range(ResState& st, size_t lo, size_t hi) {
        for (auto it = st.ranges.begin(); it != st.ranges.end(); ++it) {
            if (it->first == lo && it->second == hi) { st.ranges.erase(it); return; }
        }
    }

    // The bodies of commit() / release(), for callers that already hold the mutex (alloc's one lock
    // acquisition covers reserve's state, the commit and the chunk lookup alike).
    bool commit_locked(const Reservation& r, size_t lo, size_t hi, void** ptr, ChunkId* out_chunk) {
        if (ptr != nullptr) *ptr = nullptr;
        if (hi <= lo) return false;
        auto it = res_state_.find(r.id);
        if (it == res_state_.end() || !it->second.res.live) return false;
        ResState& st = it->second;
        if (hi > st.res.bytes) return false;
        for (const auto& [blo, bhi] : st.ranges) {
            if (lo < bhi && blo < hi) return false;   // overlap
        }
        size_t bytes = hi - lo;
        void* p = nullptr;
        if (!alloc_raw(st.res.where, st.res.dev, bytes, &p)) return false;
        Chunk c;
        c.id = next_chunk_++;
        c.res = st.res.id;
        c.where = st.res.where;
        c.dev = st.res.dev;
        c.node = st.res.node;
        c.tag = st.res.tag;
        c.lo = lo;
        c.bytes = bytes;
        c.ptr = p;
        int slot = slot_of(c.where, c.dev, c.node);
        chunks_[c.id] = c;
        st.ranges.emplace_back(lo, hi);
        charge(slot, c.tag, bytes);
        backed_[slot].fetch_add(bytes, std::memory_order_relaxed);
        if (ptr != nullptr) *ptr = p;
        if (out_chunk != nullptr) *out_chunk = c.id;
        return true;
    }

    void release_locked(const Reservation& r) {
        auto it = res_state_.find(r.id);
        if (it == res_state_.end() || !it->second.res.live) return;
        ResState& st = it->second;
        for (auto cit = chunks_.begin(); cit != chunks_.end();) {
            if (cit->second.res != r.id) { ++cit; continue; }
            const Chunk& c = cit->second;
            if (!free_raw(c)) { ++cit; continue; }
            int slot = slot_of(c.where, c.dev, c.node);
            size_t bytes = c.bytes;   // copied out: the node goes with the erase below
            uncharge(slot, c.tag, bytes);
            backed_[slot].fetch_sub(bytes, std::memory_order_relaxed);
            cit = chunks_.erase(cit);
        }
        int slot = slot_of(st.res.where, st.res.dev, st.res.node);
        reserved_[slot].fetch_sub(st.res.bytes, std::memory_order_relaxed);
        st.res.live = false;
        res_state_.erase(it);
    }

    Backend& backend_;
    mutable LedgerMutex mu_;

    std::atomic<uint64_t> cur_[static_cast<size_t>(Owner::kOwnerCount)][kSlots] = {};
    std::atomic<uint64_t> peak_[static_cast<size_t>(Owner::kOwnerCount)][kSlots] = {};
    std::atomic<uint64_t> reserved_[kSlots] = {};
    std::atomic<uint64_t> backed_[kSlots] = {};
    bool registered_[kSlots] = {};
    uint64_t capacity_[kSlots] = {};
    std::vector<std::pair<std::string, uint64_t>> overheads_[kSlots];

    std::map<ReservationId, ResState> res_state_;
    std::map<ChunkId, Chunk> chunks_;
    std::unordered_map<ConvKey, ConvVals, ConvKeyHash> conv_;
    ReservationId next_res_ = 1;
    ChunkId next_chunk_ = 1;
};

}  // namespace saguaro::mem