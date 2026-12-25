// engines/qfn/metal/src/mtl_ledger.hpp - MU-1 (1.4 P3; ref/DESIGN-metal-unify.md section 6, ref/MU-1-row.md):
// the thin recording route every mtl::Context allocation passes through.
//
// The window's buffers - the dense weights, the arena chunks, the K/V, the prompt buffers, the wraps - are
// made by mtl::Context (src/mtl_rt.mm), the second Metal face beside strata::gpu, and the Ledger could not
// see any of them (DESIGN 1: "The Ledger cannot see the window's K/V, arena, dense weights or prompt
// buffers").  MEM-1 wants the opposite: the Ledger is the one component that knows every allocation, each
// with its owner.  So Context::alloc / alloc_lazy / wrap / rewrap / free / free_lazy record each result
// here - the observe-only half of the route, exactly as saguaro_qfn/core/mem_route.hpp does for the cudaX names
// (P2 records; nothing allocates THROUGH the Ledger yet).
//
// The bytes land in the process Ledger (the one strata::mem_route::ledger() returns) under Where::unified,
// device 0 - one pool, counted once (CTX-3) - with the owner the allocating call site names (the DESIGN 4
// table: weights, experts, kv, drafter, scratch).  The engine wires the two together once, at the window's
// init (window.cpp's `ledger_route::use(&mem_route::ledger())`); until then, and in the standalone kernel
// programs (which link mtl_rt alone), the route records into a fallback Ledger of its own, so nothing is
// lost and nothing changes.
//
// The frees are the one inverted shape, as in mem_route (review F2): a buffer's record is un-tracked BEFORE
// its MTLBuffer is released, and the record travels with the mtl::Buffer (its `owner`), so a rewrap (the
// streamed arena giving way to a K/V and growing back) moves the bytes to the new buffer under the same
// owner.  A note_free for a pointer the route never saw is a pure no-op; the Ledger's own clamps keep the
// table honest against an unpaired un-record.
//
// Pure C++ and header-only like the rest of the runtime's pieces: the host unit test
// (tests/mtl_ledger_test.cpp, a ctest seat beside mem_ledger_test) drives it with a fake context on Linux -
// no GPU, no Metal, no macOS.
#pragma once

#include "saguaro/mem/ledger.hpp"
#include "platform/mac/mac_memory.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#if defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace mtl {
namespace ledger_route {

using saguaro::mem::Backend;
using saguaro::mem::BackendError;
using saguaro::mem::kNoConv;
using saguaro::mem::kNoDevice;
using saguaro::mem::kNoNode;
using saguaro::mem::Ledger;
using saguaro::mem::Owner;
using saguaro::mem::Tag;
using saguaro::mem::Where;

// The one device index the route records under: the process has one Metal device (mtl_rt makes it).
inline constexpr int kDev = 0;

// A backend that refuses everything.  The route never calls the Ledger's backend - note_alloc / note_free
// only count bytes (the ObserverBackend pattern in saguaro_qfn/core/mem_route.hpp, whose header needs the CUDA
// runtime names this file must not pull in) - so the fallback Ledger's backend is only ever a formality.
class NullBackend final : public Backend {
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
        (void) dev;
        *free_bytes = 0;
        *total_bytes = 0;
        return BackendError::unsupported;
    }
    const char* name() const override { return "mtl-null"; }
};

// ---- the Ledger the route records into -------------------------------------------------------------------

// The injected Ledger (the process one, once the engine has wired it), else the fallback's.
inline Ledger*& injected() {
    static Ledger* t = nullptr;
    return t;
}
inline Ledger& fallback() {
    static Ledger* l = new Ledger(*new NullBackend);   // leaked on purpose, as mem_route's Ledger is
    return *l;
}
inline Ledger& ledger() {
    Ledger* t = injected();
    return t != nullptr ? *t : fallback();
}
// The engine's one call: every later record goes into `l` (the process Ledger).  nullptr: back to the
// fallback (the tests').
inline void use(Ledger* l) { injected() = l; }

// ---- the tracked buffers (the frees' half of the pair) ------------------------------------------------------

struct Record {
    size_t bytes = 0;            // the bytes booked in the Ledger now
    Owner owner = Owner::other;
    const void* ptr = nullptr;   // a resident-booked record's memory (null: booked at its size)
    size_t span = 0;             // ... and its logical length
};

// ---- the resident booking (the P3 exit's MU-1 reconcile) -------------------------------------------------------
//
// THE BOOKING RULE.  A buffer mtl::Context made (alloc: newBuffer + memset) is committed whole: booked at its size.
// A no-copy wrap of memory the engine mapped itself (alloc_lazy's K/V and scratch, the expert arena's chunks, the
// weights file's map) is booked at what the process footprint is charged for it - its ANONYMOUS pages in RAM or in
// the compressor/swap (mincore: MINCORE_ANONYMOUS with MINCORE_INCORE or MINCORE_PAGED_OUT), read in footprint mode
// (vm.self_region_footprint: a page the GPU alone faulted in or wrote through the no-copy wrap is not the footprint's
// and mincore then says so - round 3's measured over-booking of the arena's tails, the K/V and the prompt buffers).  Untouched pages are
// nothing yet (a lazy K/V's capacity, a revived arena slot no read has filled), and a file's clean pages are
// macOS's file cache, not phys_footprint.  The P3 exit measured the old rule (every record at its size) against
// phys_footprint at +3.4 GB at load.  settle() re-measures the resident records (the engine's 2 s report) so
// the booking follows the pages as they are touched and given back.
using ResidentProbe = uint64_t (*)(const void* p, size_t bytes);
inline uint64_t mincore_charged(const void* p, size_t bytes) {
#if defined(__APPLE__)
    (void) saguaro::mem::mac_region_footprint_mode();   // round 3: mincore in phys_footprint's terms (mac_memory.hpp)
    const size_t pg = (size_t) getpagesize();
    const uintptr_t a = (uintptr_t) p, a0 = a / pg * pg;
    const size_t len = (size_t) (a + bytes - a0), n = (len + pg - 1) / pg;
    std::vector<char> v(n);
    if (n == 0 || mincore((void*) a0, len, v.data()) != 0) return bytes;
    uint64_t r = 0;
    for (char c : v)
        if ((c & MINCORE_ANONYMOUS) && (c & (MINCORE_INCORE | MINCORE_PAGED_OUT))) r += pg;
    return r < bytes ? r : bytes;
#else
    (void) p;
    return bytes;   // (no page figure: the size, the old rule)
#endif
}
inline ResidentProbe& probe() {
    static ResidentProbe f = mincore_charged;
    return f;
}
// The tests' fake page table (nullptr: back to mincore).
inline void use_probe(ResidentProbe f) { probe() = f != nullptr ? f : mincore_charged; }

inline std::mutex& tracked_mu() {
    static std::mutex m;
    return m;
}
inline std::unordered_map<void*, Record>& tracked() {
    static std::unordered_map<void*, Record> t;
    return t;
}

// The tag a record gets: the owner the call site named, no conversation (MU-1 records owners; the
// conversations' claims are MU-2's), the one device, no NUMA node.
inline Tag tag_of(Owner owner) {
    return Tag{owner, kNoConv, kDev, kNoNode};
}

// ---- the change counter and the report's gate (ledger-report-race-141) --------------------------------------
//
// The 12-23 Mac run: one 2 s memory report was 2039 MiB over the real footprint while the expert arena grew
// back 790 slots - it held 20 untagged 128 MiB regions with records=0, and 6 s later it was right again.
// The report composes two views at two instants: the kernel's region walk (mac_memory.hpp's
// mac_untagged_regions, hundreds of ms over a big process) and the records' copy (the tracked() snapshot
// check_regions takes, and the Ledger's table the mem rows read).  An arena move between them - a region
// mapped after the copy (grow_back mmaps the tail, THEN rewraps the record over it), or a record taken
// away before the walk (give_way rewraps, then drops the tail; a free un-records before the release, F2) -
// leaves the walk seeing bytes the copy does not know: regions with records=0, their charged bytes booked
// as unrecorded (host_untagged), the report over by their sum.
//
// The fix is a counter, not a lock: every record move below bumps it, and the arena bumps it alongside its
// raw region mappings (stream.cpp's give_way / grow_back / make_arena / standalone_region).  The report
// reads the counter around its whole take (walk + copy + table); a move during the take means the views
// are not of one instant - it re-takes, bounded, then keeps the last good report and says so.  No lock is
// held over the walk: an answer must never wait for a report (the counter is one atomic, and the takes
// run on the reporter thread alone).
inline std::atomic<uint64_t>& change_seq() {
    static std::atomic<uint64_t> s{0};
    return s;
}
inline uint64_t change_count() { return change_seq().load(std::memory_order_acquire); }
inline void bump_change() { change_seq().fetch_add(1, std::memory_order_acq_rel); }
// The arena's raw region mappings (stream.cpp's mmap / munmap / MAP_FIXED seats): a region can move before
// its record does (grow_back maps, then rewraps) or after (give_way rewraps, then drops the tail), so the
// mapping itself - not only the record - moves the counter.
inline void note_region_change() { bump_change(); }

// The report's take under the gate: `take` composes the region walk and the records' copy; the counter is
// read around it and a move during it re-takes, at most `tries` takes (kReportTries by default).  False
// when the take itself failed (the walk could not run - not churn), or when the arena never stood still
// through the takes: the report then keeps its last good one and says so.  `attempts` (optional): the
// takes run, for the test and the skip's line.
inline constexpr int kReportTries = 3;
template <typename Fn>
bool take_if_quiet(Fn&& take, int tries = kReportTries, uint64_t* attempts = nullptr) {
    for (int i = 1; i <= tries; ++i) {
        if (attempts != nullptr) *attempts = (uint64_t) i;
        const uint64_t c0 = change_count();
        if (!take()) return false;
        if (change_count() == c0) return true;
    }
    return false;
}

// Record one allocation the caller already made (Context::alloc / alloc_lazy / wrap, after the MTLBuffer
// exists): the buffer's handle keys the record (its free finds it), the bytes go into the Ledger under the
// owner.  A null handle or zero bytes records nothing (an empty Buffer has nothing to count).
// (Every Ledger move below is made under tracked_mu, with its record's change: the reporter thread's settle and the
// serve thread's frees used to interleave between the two - a free subtracted the record's new size before settle
// added the growth, the Ledger clamped at 0, and the owner row drifted low for good (round 3's live run: experts
// 7997 MiB booked against 14804 MiB in the records).)
inline void note_alloc(void* handle, size_t bytes, Owner owner) {
    if (handle == nullptr || bytes == 0) return;
    std::lock_guard lock(tracked_mu());
    tracked()[handle] = Record{bytes, owner};
    bump_change();   // (the report's gate: the records moved - ledger-report-race-141)
    (void) ledger().note_alloc(Where::unified, kDev, kNoNode, bytes, tag_of(owner));
}

// The un-record half: erase the handle's record and charge the Ledger's un-record with the removed record's
// own bytes and owner.  Returns false when the route never saw the handle (a buffer made before the route,
// or one made unrecorded): a pure pass-through, nothing to un-record.  Called BEFORE the raw release, as
// mem_route's routed frees are (F2): the handle cannot be re-taken under this record.
inline bool note_free(void* handle) {
    if (handle == nullptr) return false;
    std::lock_guard lock(tracked_mu());
    auto it = tracked().find(handle);
    if (it == tracked().end()) return false;
    const Record r = it->second;
    tracked().erase(it);
    bump_change();   // (the report's gate: the records moved - ledger-report-race-141)
    if (r.bytes > 0) (void) ledger().note_free(Where::unified, kDev, kNoNode, r.bytes, tag_of(r.owner));
    return true;
}

// The rewrap's pair (mtl::Context::rewrap): the old buffer's bytes out, the new buffer's in, under the
// same owner - one call so the two halves cannot drift apart.
inline void note_replace(void* handle, size_t bytes, Owner owner) {
    note_free(handle);
    note_alloc(handle, bytes, owner);
}

// A no-copy wrap's record (the booking rule above): booked at the pages the footprint is charged for now.
inline void note_alloc_resident(void* handle, const void* ptr, size_t bytes, Owner owner) {
    if (handle == nullptr || bytes == 0) return;
    const size_t booked = (size_t) probe()(ptr, bytes);
    std::lock_guard lock(tracked_mu());
    tracked()[handle] = Record{booked, owner, ptr, bytes};
    bump_change();   // (the report's gate: the records moved - ledger-report-race-141)
    if (booked > 0) (void) ledger().note_alloc(Where::unified, kDev, kNoNode, booked, tag_of(owner));
}

// Re-measure every resident-booked record and move the Ledger by the difference (the pages touched since, the
// pages given back).  Returns the bytes the resident records book after it.
inline uint64_t settle() {
    // the probes run outside the lock (mincore over ~35 GB takes ~0.5 s: the serve thread's allocations must not
    // wait on it); each record's move is then applied under the lock, and only if the record is still the one
    // measured (a record freed or replaced meanwhile is left as its free/alloc booked it)
    struct Probe { void* h; const void* ptr; size_t span; size_t now; };
    std::vector<Probe> ps;
    {
        std::lock_guard lock(tracked_mu());
        for (const auto& [h, r] : tracked())
            if (r.ptr != nullptr) ps.push_back(Probe{h, r.ptr, r.span, 0});
    }
    for (Probe& p : ps) p.now = (size_t) probe()(p.ptr, p.span);
    uint64_t total = 0;
    std::lock_guard lock(tracked_mu());
    for (const Probe& p : ps) {
        auto it = tracked().find(p.h);
        if (it == tracked().end() || it->second.ptr != p.ptr || it->second.span != p.span) continue;
        Record& r = it->second;
        if (p.now > r.bytes) (void) ledger().note_alloc(Where::unified, kDev, kNoNode, p.now - r.bytes, tag_of(r.owner));
        if (p.now < r.bytes) ledger().note_free(Where::unified, kDev, kNoNode, r.bytes - p.now, tag_of(r.owner));
        if (p.now != r.bytes) bump_change();   // (the report's gate: the records moved - ledger-report-race-141; a settle that moved nothing moves nothing)
        r.bytes = p.now;
        total += p.now;
    }
    return total;
}

// Diagnostics for the tests (and the reconcile's curiosity): the live records' count, and one owner's
// current bytes on the unified pool.
inline size_t live_count() {
    std::lock_guard lock(tracked_mu());
    return tracked().size();
}
inline bool live(void* handle) {
    std::lock_guard lock(tracked_mu());
    return tracked().find(handle) != tracked().end();
}
inline uint64_t owner_bytes(Owner owner) { return ledger().bytes(owner, Where::unified, kDev); }

// ---- the region self-check (MU-1 round 3) ----------------------------------------------------------------------
//
// The kernel's view of the engine's untagged (tag 0) regions - the arena chunks, the lazy K/V, the drafter's, the
// prompt region - against the resident records inside each one.  `charged` is what phys_footprint holds for the
// region (its dirtied plus swapped pages, less malloc-style reusable ones); `booked` is what the records lying in it
// book now (a record the region cuts is re-probed over the overlap).  A region the two disagree on by more than
// `bound` is a Mismatch, named by its biggest record (or "unrecorded": an untagged mapping no record knows).
struct Region {
    uintptr_t lo = 0, hi = 0;
    uint64_t charged = 0;    // the kernel's figure for the region (bytes)
    uint64_t resident = 0;   // its resident pages (bytes), for the line
};
struct Mismatch {
    Region region;
    uint64_t booked = 0;
    int records = 0;
    std::string biggest;     // "<owner> <MiB> MiB at 0x..." or "unrecorded"
};

// The bytes the resident (no-copy) records book now, and the committed (newBuffer) ones - the two halves the region
// check's summary sets against the kernel's untagged and IOAccelerator figures.
inline void booked_split(uint64_t* resident, uint64_t* committed) {
    uint64_t r = 0, c = 0;
    std::lock_guard lock(tracked_mu());
    for (const auto& [h, rec] : tracked()) (rec.ptr != nullptr ? r : c) += rec.bytes;
    *resident = r;
    *committed = c;
}

// `unrecorded` (optional): the charged bytes of the regions no record lies in - untagged memory the engine did not
// map itself (Metal's and the libraries' own anonymous mappings), the ledger's host_untagged row.
inline std::vector<Mismatch> check_regions(const std::vector<Region>& regions, uint64_t bound,
                                           const char* (*name)(Owner), uint64_t* unrecorded = nullptr) {
    if (unrecorded) *unrecorded = 0;
    struct Snap { uintptr_t lo, hi; size_t bytes; Owner owner; };
    std::vector<Snap> recs;
    {
        std::lock_guard lock(tracked_mu());
        for (const auto& [h, r] : tracked())
            if (r.ptr != nullptr) recs.push_back(Snap{(uintptr_t) r.ptr, (uintptr_t) r.ptr + r.span, r.bytes, r.owner});
    }
    std::sort(recs.begin(), recs.end(), [](const Snap& a, const Snap& b) { return a.lo < b.lo; });
    std::vector<Mismatch> out;
    for (const Region& g : regions) {
        uint64_t booked = 0, top = 0;
        int n = 0;
        const Snap* big = nullptr;
        for (auto it = recs.begin(); it != recs.end() && it->lo < g.hi; ++it) {
            if (it->hi <= g.lo) continue;
            const uintptr_t lo = std::max(it->lo, g.lo), hi = std::min(it->hi, g.hi);
            const uint64_t b = (lo == it->lo && hi == it->hi) ? it->bytes : probe()((const void*) lo, hi - lo);
            booked += b;
            ++n;
            if (b >= top) { top = b; big = &*it; }
        }
        if (n == 0 && unrecorded) *unrecorded += g.charged;
        const uint64_t d = booked > g.charged ? booked - g.charged : g.charged - booked;
        if (d <= bound) continue;
        Mismatch m{g, booked, n, "unrecorded"};
        if (big != nullptr) {
            char buf[96];
            std::snprintf(buf, sizeof buf, "%s %.0f MiB at 0x%lx", name ? name(big->owner) : "?", big->bytes / 1048576.0,
                          (unsigned long) big->lo);
            m.biggest = buf;
        }
        out.push_back(m);
    }
    return out;
}

}  // namespace ledger_route
}  // namespace mtl