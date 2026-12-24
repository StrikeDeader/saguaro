// runtime/mem/host_arena.hpp - the HostArena (p3-host-arena, 1.4 P3 item 7;
// ref/ARCH-saguaro.md 5.6 "K/V tiers and the host arena" + 2.4 "Hot-path budget";
// ref/SPEC-saguaro.md CTX-3a, MEM-1, PERF-9).
//
// The problem this solves (ARCH 5.6): QFN's streamed host K/V used to grow by registering
// pieces as it went - `cudaHostRegister` at layer.cpp's grow (ms to 100s of ms, holds
// mmap_lock, ARCH 5.6) reached from a slot's grow, i.e. from the DECODE path.  PERF-9 puts
// the runtime's own host work per step at <= 50 us with "growth backed ahead of need, off the
// step", and ARCH 2.4 states the rule plainly: "Host K/V growth takes pages from a
// pre-registered HostArena, so cudaHostRegister never runs on the step path."
//
// The HostArena is that pre-registration.  Per NUMA node it keeps chunks of 1 GiB
// (kChunkBytes), each allocated on that node (numa_place.cpp's binding) and registered for
// DMA through the Ledger backend AHEAD of need:
//   * shared mode (default): registration is lazy - `ensure_ahead()` keeps ONE chunk past the
//     pre-grow watermark registered, so a growing conversation sub-allocates from room that is
//     already pinned;
//   * dedicated mode (MEM-11; p3-memory-modes sets the flag): `ensure_all()` registers every
//     chunk at load, and nothing is ever registered afterwards.
// Growth is then a sub-allocation plus a ledger retag to `kv` + the conversation id - no raw
// allocation, no registration, no device sync on the step path.
//
// Item 2's adopt shape (p3-host-arena review B1): layer.cpp's elastic host K/V is grow-in-place
// (one contiguous VA per pool, stable device pointers baked into captured graphs), which the
// bump-chunk sub-allocation cannot back - so the engine's pools ADOPT their array runs here
// (adopt_range) and the arena puts their DMA registration ahead of need (ensure_ahead's range
// shapes), run off the step; the growth path skips the registration when is_backed() says the
// arena already holds it.  The chunk shapes above stay the sub-allocation mechanism for the
// bump-model arenas (p3-conv-owned-kv / the P3 DeviceArena would consume them).
//
// ROCm (ARCH 5.6, CTX-3a): DMA-pinned host memory is at most the TTM `pages_limit` (hipHostRegister
// does not pin, so the pinned chunks come from `hipHostMalloc` within the limit - the backend's
// `alloc_host(pinned)`).  PAST the limit the arena stops pinning: the chunk stays pageable and is
// staged through a small pinned bounce ring, a measured speed trade, logged ONCE (kLogOnce).
//
// MEM-1: this file makes no raw allocation call.  Every allocation, registration and free goes
// through the injected `HostArenaOps` (which the engine wires to the Ledger's backend / numa_place
// and the CPU unit test wires to gpu::fake), and every byte is recorded in the `Ledger` under
// Owner::kv on its NUMA node.  The arena is header-only like the rest of runtime/mem (the
// kv_ctx_guarantee.hpp / ledger.hpp pattern): one translation unit per consumer, no build-graph
// change until the engine links it.
//
// Threading: `ensure_ahead` / `ensure_all` run off the decode step, and the `mem` worker
// (mem_worker.hpp; p3-mem-thread-pregrow) is what runs them - post arena_ensure_chunk_job /
// arena_ensure_range_job and its handler calls in here, so the DMA registration never lands on the
// step.  An engine whose call sites are not yet moved keeps running them where a slot is backed a
// step ahead - generate.cpp's slot_admit_fit tail.  `alloc` / `release` run on whatever thread
// owns the conversation; the arena's own mutex guards its chunk table, and the Ledger guards its own.
#pragma once

#include "saguaro/mem/ledger.hpp"
#include "saguaro/mem/types.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace saguaro::mem {

// When the arena registers its chunks (ARCH 5.6).  `shared` registers lazily, one chunk past the
// pre-grow watermark; `dedicated` (MEM-11) registers everything at load and never again.
enum class HostArenaMode : uint8_t {
    shared = 0,
    dedicated = 1,
};

inline constexpr size_t kHostArenaChunkBytes = 1ull << 30;   // ARCH 5.6: 1 GiB chunks per NUMA node

struct HostArenaConfig {
    size_t chunk_bytes = kHostArenaChunkBytes;   // one chunk's size (ARCH 5.6)
    HostArenaMode mode = HostArenaMode::shared;  // shared: lazy ahead-of-need; dedicated: all at load
    size_t ttm_limit_bytes = 0;                  // ROCm TTM pages_limit (CTX-3a); 0 = no limit.  Past it the
                                                 // arena stops pinning and falls back to the bounce ring.
    size_t pregrow_watermark_bytes = 0;          // the pre-grow watermark: ensure_ahead keeps one chunk past
                                                 // the bytes the node's conversations have backed so far
    size_t bounce_ring_bytes = 4ull << 20;       // the pinned bounce ring staged past the TTM limit (ARCH 5.6)
    size_t alignment = 4096;                     // a sub-allocation's alignment (a page)
};

// The host-memory operations the arena needs, injected so the SAME arena runs against gpu::fake
// (NUMA nodes + the TTM pinned cap) in the CPU unit test and against the real CUDA / HIP /
// numa_place in the engine.  `reg` is the DMA pin (cudaHostRegister / hipHostRegister through the
// Ledger backend): the arena calls it ONLY from ensure_ahead() / ensure_all() - never from alloc()
// - which is exactly what keeps cudaHostRegister off the decode path (PERF-9, ARCH 2.4).
struct HostArenaOps {
    // Allocate `bytes` of host memory intended for NUMA `node` (node < 0: the allocator's choice).
    // Pageable for now - `reg` pins it.  nullptr on refusal (the node is full, the OS said no).
    std::function<void* (size_t bytes, int node)> alloc;
    // Free a chunk's memory (the matching `free` of `alloc`).
    std::function<void (void* p, size_t bytes)> free;
    // Register [p, p + bytes) for DMA on NUMA `node` (the Ledger backend's register_host).  True on
    // success; false on refusal - on ROCm that is the TTM pinned cap (CTX-3a), and the arena then
    // leaves the chunk pageable and stages it through the bounce ring (ARCH 5.6).
    std::function<bool (void* p, size_t bytes, int node)> reg;
    // Unregister [p, p + bytes).  True on success.
    std::function<bool (void* p)> unreg;
    // The one-shot log (the bounce-ring notice, ARCH 5.6 "logged once").  Defaults to a single
    // stderr line the first time it is asked.
    std::function<void (const std::string& msg)> log_once;
};

// The HostArena: pre-registered host K/V chunks per NUMA node, sub-allocated on the growth path.
class HostArena {
public:
    HostArena(Ledger* ledger, HostArenaOps ops, HostArenaConfig cfg = HostArenaConfig{})
        : ledger_(ledger), ops_(std::move(ops)), cfg_(cfg) {
        if (cfg_.chunk_bytes == 0) cfg_.chunk_bytes = kHostArenaChunkBytes;
        if (cfg_.alignment == 0) cfg_.alignment = 4096;
    }
    ~HostArena() {
        std::lock_guard<std::mutex> g(mu_);
        for (Chunk& c : chunks_) {
            if (c.registered && ops_.unreg) (void) ops_.unreg(c.ptr);
            if (ops_.free) ops_.free(c.ptr, c.bytes);
        }
        // Adopted ranges are NOT touched here: the arena owns their registration's bookkeeping, not
        // their memory (the engine's pools outlive every arena; the registrations die with the process).
        chunks_.clear();
        for (auto& [node, r] : rings_) {
            if (r.ptr == nullptr) continue;
            if (r.registered && ops_.unreg) (void) ops_.unreg(r.ptr);
            if (ops_.free) ops_.free(r.ptr, r.bytes);
        }
        rings_.clear();
    }

    HostArena(const HostArena&) = delete;
    HostArena& operator=(const HostArena&) = delete;

    // ---- registration ahead of need (OFF the decode step; PERF-9, ARCH 5.6) -----------------

    // Keep `node` registered one chunk past its pre-grow watermark: while the node's chunks cover
    // fewer than `backed_bytes + chunk_bytes` bytes, allocate and register the next chunk.  This is
    // the ONLY path (besides ensure_all) that registers, and the caller runs it off the step - the
    // `mem` worker posts it as arena_ensure_chunk_job (mem_worker.hpp), until an engine's call sites
    // move it there (generate.cpp's slot_admit_fit tail runs it inline today).  Returns the chunks
    // added (0: already ahead).
    // Dedicated mode (MEM-11, review N5) refuses here: everything was registered at load by
    // ensure_all, and nothing is ever registered again - the mode is enforced by the arena, not left
    // to the caller never calling this.
    int ensure_ahead(int node, size_t backed_bytes) {
        if (cfg_.mode == HostArenaMode::dedicated) return 0;
        std::lock_guard<std::mutex> g(mu_);
        const size_t target = backed_bytes + cfg_.chunk_bytes;   // one chunk PAST the watermark
        return ensure_locked(node, target);
    }

    // Dedicated mode's load-time call (MEM-11, ARCH 5.7): register every chunk `node` will need, up
    // to `total_bytes`.  After this nothing is ever registered again - growth only sub-allocates.
    // Returns the chunks added.
    int ensure_all(int node, size_t total_bytes) {
        std::lock_guard<std::mutex> g(mu_);
        return ensure_locked(node, total_bytes);
    }

    // ---- the host-pressure pin pause (p3-foreign-pressure item A step 3; MEM-9) -----------------

    // Pause the pinning of NEW chunks: while paused, a chunk ensure() makes stays PAGEABLE and stages
    // through the bounce ring (ARCH 5.6's measured speed trade - slower, alive) instead of being
    // DMA-registered, so a growing conversation's NEW K/V host copy costs swappable memory, not pinned
    // memory (pinned host memory is the real Linux OOM risk: it cannot swap).  The pressure's end resumes
    // pinning.  Chunks already pinned are untouched (unpinning a standing registration would move the
    // device aliases the kernels hold), and the bounce ring itself still pins - small, and staging needs
    // it.  The engine drives this from the host-pressure give order's step 3 (layer.cpp's
    // qsa_set_host_unpin); the CPU test drives it against gpu::fake's pinned cap.
    void set_pin_paused(bool paused) {
        std::lock_guard<std::mutex> g(mu_);
        pin_paused_ = paused;
    }
    bool pin_paused() const {
        std::lock_guard<std::mutex> g(mu_);
        return pin_paused_;
    }

    // ---- growth (the decode path's sub-allocation; NO registration, NO ledger lock on a pass) -

    // Sub-allocate `bytes` of host K/V on `node`, charged to conversation `conv` under Owner::kv.
    // Hands out a window of an ALREADY-registered (or, past the TTM limit, pageable-bounce) chunk -
    // a bump over the node's chunks - and records the bytes in the Ledger under Owner::kv + conv on
    // that node.  This never registers and never takes the Ledger's mutex on the fast path beyond
    // the note itself (PERF-9: the growth check only compares; the backing was put ahead of need).
    // `node` < 0 is the ops contract's "the allocator's choice": any node's chunk serves it, and
    // the bytes are recorded on the chunk's OWN node (the Ledger's row stays honest - review N1).
    // Returns nullptr when no chunk has the room: ensure_ahead() must have stayed ahead (the mem
    // thread's job), exactly as ARCH 2.4's "growth is backed ahead of need" requires.
    void* alloc(size_t bytes, int node, ConvId conv) {
        if (bytes == 0) return nullptr;
        const size_t want = align_up(bytes, cfg_.alignment);
        std::lock_guard<std::mutex> g(mu_);
        for (Chunk& c : chunks_) {
            if (node >= 0 && c.node != node) continue;   // node < 0: the allocator's choice (any node)
            if (c.used + want > c.bytes) continue;
            void* p = (void*) ((uint8_t*) c.ptr + c.used);
            c.used += want;
            subs_[p] = Sub{p, want, c.node, conv, c.registered};
            conv_bytes_[conv] += want;
            note(kv_tag(c.node, conv), want, /*back=*/true, c.registered);
            return p;
        }
        return nullptr;   // ensure_ahead() did not stay ahead: the caller waits (BWAIT), never registers here
    }

    // Give a sub-allocation back (a conversation trims or ends).  Un-records the bytes from the
    // Ledger.  The chunk's bump does not shrink (a trim's give-back is the broker's / retag's, not
    // the arena's - p3-broker-lib, ARCH 5.3); the address stays reserved so a captured graph that
    // still holds it reads zeros, never another conversation's bytes.
    void release(void* p) {
        if (p == nullptr) return;
        std::lock_guard<std::mutex> g(mu_);
        auto it = subs_.find(p);
        if (it == subs_.end()) return;
        const Sub s = it->second;
        note(kv_tag(s.node, s.conv), s.bytes, /*back=*/false, s.registered);
        auto& cb = conv_bytes_[s.conv];
        cb = cb >= s.bytes ? cb - s.bytes : 0;
        subs_.erase(it);
    }

    // Re-charge a live sub-allocation to another conversation (the dedicated give-way's move within
    // the locked set, MEM-11 / ARCH 5.7: retag, never unpin).  Accounting-level: the Ledger's bytes
    // move from the old conversation's row to the new one under Owner::kv.  (The give-way retag over
    // the Ledger's own committed chunks - Ledger::retag - arrives with p3-memory-modes, which wires
    // the Ledger's backend to allocate the chunks; the arena's chunks are allocated through
    // HostArenaOps, so the retag here is the note_alloc/note_free pair that keeps the table honest.)
    bool retag(void* p, ConvId conv) {
        if (p == nullptr) return false;
        std::lock_guard<std::mutex> g(mu_);
        auto it = subs_.find(p);
        if (it == subs_.end()) return false;
        Sub& s = it->second;
        if (s.conv == conv) return true;
        note(kv_tag(s.node, s.conv), s.bytes, /*back=*/false, s.registered);
        uint64_t& old = conv_bytes_[s.conv];
        old = old >= s.bytes ? old - s.bytes : 0;
        s.conv = conv;
        conv_bytes_[conv] += s.bytes;
        note(kv_tag(s.node, conv), s.bytes, /*back=*/true, s.registered);
        return true;
    }

    // ---- adopted ranges: the engine's elastic host pools (p3-host-arena item 2) ----------------
    //
    // layer.cpp's elastic host K/V is grow-in-place: one contiguous VA range per pool, re-registered
    // as a superset on every grow, one stable device pointer per array (captured graphs bake it).
    // The arena's bump-chunk sub-allocation cannot back that (report open question 1), so item 2 is
    // delivered in the ADOPT shape: the pool keeps its own VA, and the arena ADOPTS the pool's array
    // runs and puts their DMA registration AHEAD of need - the registration moves off the decode step
    // (PERF-9, ARCH 2.4: "Host K/V growth takes pages from a pre-registered HostArena"), and the
    // growth path skips the registration when is_backed() says the arena already holds it.
    //
    // The arena owns the registration of an adopted range, never the memory: the pool's VA is the
    // engine's (the arena never frees or unmaps it; at process end the registrations die with it).
    // No Ledger note is made for an adopted range's registration: the engine's ops.reg routes through
    // mem_route::routed_cudaHostRegister, which already records those bytes (report open question 4 -
    // a second note would double-count them).

    // What ensure_ahead()'s range shape did with an adopted range (the engine's growth path and its
    // off-step ensure read this to decide what to refresh).
    enum class RangeEnsure : uint8_t {
        already,     // the range already covers `bytes` - nothing was done
        registered,  // the registration now covers `bytes` (a fresh run, or the cycle's new superset)
        restored,    // the cycle's new registration was refused and the OLD prefix stands again
        lost,        // the cycle lost the old prefix and the new one was refused too - nothing stands
        refused,     // not adopted, past the adopted extent, or dedicated mode (MEM-11) - nothing done
    };

    // Adopt the externally-owned range [ptr, ptr + bytes) on `node`: the arena records it and (from
    // here) owns its registration.  Idempotent on `ptr` (a second adoption of the same range is a
    // no-op).  Dedicated mode (MEM-11) registers the whole range right here - adoption IS the pool's
    // load-time moment - and nothing is ever registered for it afterwards.
    void adopt_range(int node, void* ptr, size_t bytes) {
        if (ptr == nullptr || bytes == 0) return;
        std::lock_guard<std::mutex> g(mu_);
        for (const Adopted& a : adopted_)
            if (a.base == ptr) return;   // already adopted
        Adopted a;
        a.base = ptr;
        a.bytes = bytes;
        a.node = node;
        a.registered = 0;
        if (cfg_.mode == HostArenaMode::dedicated && ops_.reg) {
            ++reg_calls_;
            if (ops_.reg(ptr, bytes, node)) a.registered = bytes;
        }
        adopted_.push_back(a);
    }

    // ensure_ahead, the range shape (item 2): bring the adopted range's registration up to `bytes` -
    // the ONLY registration the adopted ranges ever get besides adopt_range's dedicated-mode call,
    // and the caller runs it OFF the step (generate.cpp's slot_admit_fit tail, until p3-mem-thread-
    // pregrow moves it to the mem thread).  Two shapes, because the two growth modes register
    // differently:
    //
    //  * grain == 0 (prefix mode): ONE registration per array prefix.  A standing prefix [base,
    //    base + registered) must go before the superset [base, base + bytes) can be registered (a
    //    registration may not overlap another), so this CYCLES: unregister, register the superset,
    //    and restore the old prefix when the new one is refused.  The device alias the kernels hold
    //    may MOVE with the cycle - the caller must own the state's launches, keep the device quiet
    //    and refresh its pointers (the pool's grow's own rule), reading RangeEnsure to tell.
    //  * grain > 0 (pieces mode): the coverage is `grain`-byte pieces (kHostPiece), each its own
    //    registration.  [base + registered, base + bytes) is registered piece by piece; NO existing
    //    registration is touched, so no standing alias moves.  Stops at the first refusal.
    //
    // Returns what happened; `already`/`refused` mean the standing state is untouched.
    RangeEnsure ensure_ahead(void* ptr, size_t bytes, size_t grain = 0) {
        if (ptr == nullptr || bytes == 0) return RangeEnsure::refused;
        std::lock_guard<std::mutex> g(mu_);
        Adopted* a = find_adopted_locked(ptr);
        if (a == nullptr || bytes > a->bytes) return RangeEnsure::refused;
        if (a->registered >= bytes) return RangeEnsure::already;
        if (cfg_.mode == HostArenaMode::dedicated) return RangeEnsure::refused;   // N5: nothing after load
        if (!ops_.reg) return RangeEnsure::refused;
        if (grain == 0) {
            if (a->registered > 0) {
                // the cycle: the old prefix goes, the superset comes, the old prefix is restored on refusal
                if (ops_.unreg) (void) ops_.unreg(a->base);
                const size_t was = a->registered;
                ++reg_calls_;
                if (ops_.reg(a->base, bytes, a->node)) {
                    a->registered = bytes;
                    return RangeEnsure::registered;
                }
                ++reg_calls_;
                if (ops_.reg(a->base, was, a->node)) return RangeEnsure::restored;
                a->registered = 0;   // nothing stands - the caller's pointers are dead (RangeEnsure::lost)
                return RangeEnsure::lost;
            }
            ++reg_calls_;
            if (!ops_.reg(a->base, bytes, a->node)) return RangeEnsure::refused;
            a->registered = bytes;
            return RangeEnsure::registered;
        }
        // pieces mode: register the uncovered pieces one at a time (disjoint registrations; the
        // standing ones - and their aliases - are untouched).  `grain` divides nothing: the tail past
        // `bytes` stays a partial piece, registered whole (the caller's `bytes` is whole pieces).
        uint8_t* base = (uint8_t*) a->base;
        const size_t was = a->registered;
        size_t done = was;
        while (done < bytes) {
            const size_t step = std::min(grain, bytes - done);
            ++reg_calls_;
            if (!ops_.reg(base + done, step, a->node)) break;   // refused (the TTM cap): stop where we are
            done += step;
        }
        a->registered = done;
        if (done >= bytes) return RangeEnsure::registered;
        return done > was ? RangeEnsure::registered : RangeEnsure::refused;
    }

    // True when [ptr, ptr + bytes) lies inside an adopted range AND inside its registered prefix -
    // what the growth path checks before it registers (SAGUARO_KV_HOST_ARENA): true means the pages
    // are already pinned, so cudaHostRegister never runs on the step (PERF-9).  Lock-free callers
    // aside, this takes the arena's mutex only to read the table.
    bool is_backed(const void* ptr, size_t bytes) const {
        if (ptr == nullptr || bytes == 0) return false;
        const uint8_t* lo = (const uint8_t*) ptr;
        const uint8_t* hi = lo + bytes;
        std::lock_guard<std::mutex> g(mu_);
        for (const Adopted& a : adopted_) {
            const uint8_t* ab = (const uint8_t*) a.base;
            if (lo < ab || hi > ab + a.bytes) continue;
            return a.registered >= (size_t) (hi - ab);   // the registered prefix covers the query
        }
        return false;
    }

    // The pool's own on-step registration cycle registered [ptr, ptr + bytes) itself (the arena's
    // ensure could not cover it - the first grow, a trim's re-register, a refusal fallback): the
    // bookkeeping follows, so is_backed/ensure_ahead stay honest about what stands.  Max semantics -
    // a partial coverage never LOWERS the recorded prefix (the pool's pieces and the arena's pieces
    // are contiguous from the range's base, so the union is one prefix).
    void note_registered(void* ptr, size_t bytes) {
        std::lock_guard<std::mutex> g(mu_);
        Adopted* a = find_adopted_locked(ptr);
        if (a == nullptr) return;
        if (bytes > a->bytes) bytes = a->bytes;
        if (bytes > a->registered) a->registered = bytes;
    }

    // The pool is about to (un)register an adopted range itself (its re-register cycle's unregister
    // half, a pieces trim's give-back, a no-alias bail): whatever the arena recorded for the range
    // may no longer stand, so the arena forgets it (registered = 0) rather than vouch for bytes that
    // are not pinned.  Conservative: is_backed then answers false and the growth path falls back to
    // its own registration - today's behaviour - until the next off-step ensure re-covers it.
    void forget_registration(void* ptr) {
        std::lock_guard<std::mutex> g(mu_);
        Adopted* a = find_adopted_locked(ptr);
        if (a != nullptr) a->registered = 0;
    }

    // The adopted range's registered prefix now (the off-step ensure logs the ring's pin/unpin around
    // what it changed; 0 when `ptr` is not an adopted range).
    size_t adopted_registered(void* ptr) const {
        std::lock_guard<std::mutex> g(mu_);
        const Adopted* a = find_adopted_locked(ptr);
        return a == nullptr ? 0 : a->registered;
    }

    // ---- views (lock-free reads where possible; the mutex only for the chunk table) ----------

    // DMA-registered (pinned) bytes on `node` - what counts against the TTM limit (CTX-3a).
    size_t registered_bytes(int node) const {
        std::lock_guard<std::mutex> g(mu_);
        size_t n = 0;
        for (const Chunk& c : chunks_)
            if (c.node == node && c.registered) n += c.bytes;
        return n;
    }
    // Every chunk byte on `node` (registered or pageable-bounce): the room the node holds.
    size_t chunk_bytes_total(int node) const {
        std::lock_guard<std::mutex> g(mu_);
        size_t n = 0;
        for (const Chunk& c : chunks_)
            if (c.node == node) n += c.bytes;
        return n;
    }
    size_t chunk_count(int node) const {
        std::lock_guard<std::mutex> g(mu_);
        size_t n = 0;
        for (const Chunk& c : chunks_)
            if (c.node == node) ++n;
        return n;
    }
    // Sub-allocated (live) bytes across every conversation.
    size_t live_bytes() const {
        std::lock_guard<std::mutex> g(mu_);
        size_t n = 0;
        for (const auto& [p, s] : subs_) n += s.bytes;
        return n;
    }
    uint64_t conv_bytes(ConvId conv) const {
        std::lock_guard<std::mutex> g(mu_);
        auto it = conv_bytes_.find(conv);
        return it == conv_bytes_.end() ? 0 : it->second;
    }
    // True once the TTM limit was reached and a chunk fell back to pageable + the bounce ring.
    bool bouncing() const {
        std::lock_guard<std::mutex> g(mu_);
        return bouncing_;
    }
    // The pinned bounce rings' total bytes (review N3: one ring PER NODE that bounced, so a two-node
    // box past the cap holds two rings and neither node's staging crosses nodes; 0 when none is in).
    size_t bounce_ring_bytes() const {
        std::lock_guard<std::mutex> g(mu_);
        size_t n = 0;
        for (const auto& [node, r] : rings_) n += r.bytes;
        return n;
    }
    // How many registrations this arena made (always from ensure_ahead / ensure_all, never alloc).
    uint64_t reg_calls() const {
        std::lock_guard<std::mutex> g(mu_);
        return reg_calls_;
    }
    const HostArenaConfig& config() const { return cfg_; }

private:
    struct Chunk {
        void* ptr = nullptr;
        size_t bytes = 0;
        int node = -1;
        bool registered = false;   // DMA-registered (pinned); false = pageable, staged via the bounce ring
        size_t used = 0;           // sub-allocated bytes (the bump)
    };
    struct Sub {
        void* ptr = nullptr;
        size_t bytes = 0;
        int node = -1;
        ConvId conv = kNoConv;
        bool registered = false;   // the chunk's status at sub-allocation: pinned, or pageable-bounce
    };
    struct BounceRing {
        void* ptr = nullptr;
        size_t bytes = 0;
        bool registered = false;
    };
    // An adopted range (item 2's adopt model): the engine's pool-owned VA whose DMA registration the
    // arena owns.  `registered` is the contiguous covered prefix [base, base + registered) - the
    // pool's own pieces and the arena's are contiguous from the base, so one prefix describes it.
    struct Adopted {
        void* base = nullptr;
        size_t bytes = 0;       // the adopted extent (the pool's whole array run)
        size_t registered = 0;  // the registered prefix (0: nothing stands - is_backed answers false)
        int node = -1;
    };

    Adopted* find_adopted_locked(void* ptr) {
        for (Adopted& a : adopted_)
            if (a.base == ptr) return &a;
        return nullptr;
    }
    const Adopted* find_adopted_locked(void* ptr) const {
        for (const Adopted& a : adopted_)
            if (a.base == ptr) return &a;
        return nullptr;
    }

    static size_t align_up(size_t n, size_t a) { return a == 0 ? n : (n + a - 1) / a * a; }

    static Tag kv_tag(int node, ConvId conv) {
        Tag t;
        t.owner = Owner::kv;
        t.conv = conv;
        t.dev = kNoDevice;
        t.node = node;
        return t;
    }

    // Record (or un-record) bytes in the Ledger under the given tag.  The arena's only Ledger path.
    // The row's kind follows the chunk's real status (review N2, CTX-3a): a DMA-registered chunk's
    // bytes are Where::host_pinned; a chunk past the TTM limit that stayed pageable and stages
    // through the bounce ring is Where::host_pageable - the two capacities CTX-3a keeps apart, so
    // the ledger's rows never conflate them.
    void note(const Tag& tag, size_t bytes, bool back, bool registered) {
        if (ledger_ == nullptr || bytes == 0) return;
        const Where where = registered ? Where::host_pinned : Where::host_pageable;
        if (back)
            (void) ledger_->note_alloc(where, kNoDevice, tag.node, bytes, tag);
        else
            (void) ledger_->note_free(where, kNoDevice, tag.node, bytes, tag);
    }

    // Allocate + register one chunk on `node` (the caller holds mu_).  On a registration refusal
    // (the TTM cap) the chunk stays pageable and the bounce ring is put in place, logged once.
    // Returns the chunk's pointer, or nullptr when the memory itself could not be had.
    void* make_chunk_locked(int node) {
        if (!ops_.alloc) return nullptr;
        void* p = ops_.alloc(cfg_.chunk_bytes, node);
        if (p == nullptr) return nullptr;
        Chunk c;
        c.ptr = p;
        c.bytes = cfg_.chunk_bytes;
        c.node = node;
        c.registered = false;
        if (ops_.reg && !pin_paused_) {
            ++reg_calls_;
            if (ops_.reg(p, cfg_.chunk_bytes, node)) {
                c.registered = true;
            } else {
                // past the TTM limit (CTX-3a): pageable, staged through the bounce ring (ARCH 5.6)
                bouncing_ = true;
                ensure_bounce_ring_locked(node);
                log_bounce_once_locked();
            }
        } else if (ops_.reg) {
            // p3-foreign-pressure item A step 3: the host is short of RAM - the chunk stays pageable and
            // stages through the bounce ring (slower, alive) instead of adding to the pinned bytes.
            bouncing_ = true;
            ensure_bounce_ring_locked(node);
            log_bounce_once_locked();
        }
        chunks_.push_back(c);
        return p;
    }

    // The caller holds mu_.  Register chunks on `node` until they cover `target` bytes.
    int ensure_locked(int node, size_t target) {
        int added = 0;
        while (chunk_bytes_total_locked(node) < target) {
            if (make_chunk_locked(node) == nullptr) break;   // the node (or the OS) is full
            ++added;
        }
        return added;
    }

    size_t chunk_bytes_total_locked(int node) const {
        size_t n = 0;
        for (const Chunk& c : chunks_)
            if (c.node == node) n += c.bytes;
        return n;
    }

    // The pinned bounce ring staged past the TTM limit (ARCH 5.6) - ONE PER NODE (review N3): a
    // two-node box past the cap gets a ring on each node that bounced, so neither node's staging
    // crosses nodes.  Put in place on the first bounce; small, so it fits in the room the refused
    // chunk left.  A ring that cannot be pinned stays pageable (degraded, but the K/V still runs).
    void ensure_bounce_ring_locked(int node) {
        if (rings_.count(node) != 0 || !ops_.alloc || cfg_.bounce_ring_bytes == 0) return;
        void* r = ops_.alloc(cfg_.bounce_ring_bytes, node);
        if (r == nullptr) return;
        BounceRing ring;
        ring.ptr = r;
        ring.bytes = cfg_.bounce_ring_bytes;
        ring.registered = ops_.reg && ops_.reg(r, cfg_.bounce_ring_bytes, node);
        rings_[node] = ring;
    }

    void log_bounce_once_locked() {
        if (bounce_logged_) return;
        bounce_logged_ = true;
        const std::string msg =
            "saguaro: HostArena: the host K/V passed the TTM pinned limit; it is now pageable and "
            "staged through the pinned bounce ring (a measured speed trade, logged once)";
        if (ops_.log_once)
            ops_.log_once(msg);
        else
            std::fprintf(stderr, "%s\n", msg.c_str());
    }

    Ledger* ledger_;
    HostArenaOps ops_;
    HostArenaConfig cfg_;
    mutable std::mutex mu_;
    std::vector<Chunk> chunks_;
    std::unordered_map<void*, Sub> subs_;
    std::unordered_map<ConvId, uint64_t> conv_bytes_;
    std::vector<Adopted> adopted_;            // the engine's pool-owned ranges (item 2's adopt model)
    uint64_t reg_calls_ = 0;
    bool bouncing_ = false;
    bool pin_paused_ = false;   // p3-foreign-pressure item A step 3: new chunks stay pageable (set_pin_paused)
    std::unordered_map<int, BounceRing> rings_;   // one bounce ring per node that bounced (review N3)
    bool bounce_logged_ = false;
};

}  // namespace saguaro::mem