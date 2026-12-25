// engines/qfn/metal/tests/mtl_ledger_test.cpp - mu-1-metal-ledger (1.4 P3; ref/DESIGN-metal-unify.md section 6,
// ref/MU-1-row.md): the host unit test of the mtl_rt recording route (src/mtl_ledger.hpp).
//
// A fake context drives the route exactly as mtl_rt.mm's Context does - every allocation's handle, bytes and
// owner go through ledger_route::note_alloc / note_free / note_replace in the same order - and the plan's two
// shapes are pinned: an allocation lands in the Ledger as an entry with its owner and its bytes, and its free
// takes the entry gone.  CPU only: no GPU, no Metal, no macOS (the ledger_test.cpp pattern; the test is also
// a ctest seat beside mem_ledger_test in the top CMakeLists.txt, and the metal project builds it on a Mac too).
#include "mtl_ledger.hpp"
#include "mtl_rt.h"   // the header alone compiles here (the .mm is macOS-only): Buffer's owner field and the route's types

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <sys/mman.h>
#include <cstring>
#include <cstdlib>

using namespace saguaro::mem;
namespace lr = mtl::ledger_route;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

// The fake context: the exact sequence Context::alloc / alloc_lazy / wrap / wrap_view / free / rewrap run
// (mtl_rt.mm), on fake handles - distinct, stable, and never real pointers.
class FakeContext {
public:
    mtl::Buffer alloc(size_t bytes, Owner owner) {
        mtl::Buffer r;
        r.handle = handle();
        r.ptr = r.handle;
        r.bytes = bytes;
        r.owner = owner;
        lr::note_alloc(r.handle, bytes, owner);
        return r;
    }
    mtl::Buffer alloc_lazy(size_t bytes, Owner owner) {
        // (the page-rounded wrap, recorded, then the record replaced at the logical bytes - mtl_rt.mm's order)
        const size_t pg = 16384, sz = (bytes + pg - 1) / pg * pg;
        mtl::Buffer r = wrap(handle(), sz, owner);
        r.bytes = bytes;
        lr::note_free(r.handle);
        lr::note_alloc_resident(r.handle, r.ptr, bytes, owner);
        return r;
    }
    mtl::Buffer wrap(void* p, size_t bytes, Owner owner) {
        mtl::Buffer r;
        r.handle = handle();
        r.ptr = p;
        r.bytes = bytes;
        r.owner = owner;
        lr::note_alloc_resident(r.handle, p, bytes, owner);   // (the P3 exit's booking rule: the footprint's pages)
        return r;
    }
    mtl::Buffer wrap_view(void* p, size_t bytes) {
        mtl::Buffer r;
        r.handle = handle();
        r.ptr = p;
        r.bytes = bytes;
        return r;   // (recorded nowhere: a view over memory the Ledger already counts)
    }
    void free(mtl::Buffer& b) {
        lr::note_free(b.handle);   // (before the release, as Context::free does)
        b = mtl::Buffer{};
    }
    void rewrap(mtl::Buffer& b, size_t bytes) {
        void* p = b.ptr;
        const Owner owner = b.owner;
        free(b);
        b = wrap(p, bytes, owner);
    }
    void free_lazy(mtl::Buffer& b) { free(b); }   // (the munmap is the context's; the record is the route's)

    static void* handle() {
        static std::atomic<uint64_t> n{0};
        return (void*) (uintptr_t) (0x1000 + n.fetch_add(1) * 16);
    }
};

// The backend the injected Ledger is built over: the route never calls it (note_alloc / note_free only
// count bytes), so any call here is a bug the test would rather not survive quietly.
class LoudBackend final : public Backend {
public:
    BackendError alloc_device(int, size_t, void**) override { std::fprintf(stderr, "FAIL: the route called the backend\n"); std::exit(1); }
    BackendError free_device(void*) override { std::fprintf(stderr, "FAIL: the route called the backend\n"); std::exit(1); }
    BackendError alloc_host(size_t, bool, void**) override { std::fprintf(stderr, "FAIL: the route called the backend\n"); std::exit(1); }
    BackendError free_host(void*) override { std::fprintf(stderr, "FAIL: the route called the backend\n"); std::exit(1); }
    BackendError register_host(void*, size_t) override { std::fprintf(stderr, "FAIL: the route called the backend\n"); std::exit(1); }
    BackendError unregister_host(void*) override { std::fprintf(stderr, "FAIL: the route called the backend\n"); std::exit(1); }
    BackendError mem_get_info(int, size_t*, size_t*) override { std::fprintf(stderr, "FAIL: the route called the backend\n"); std::exit(1); }
    const char* name() const override { return "loud"; }
};

FakeContext fc;

// The route's first shape (the plan's): an allocation lands in the Ledger as an entry with its owner and
// its bytes; the free takes the entry gone.  Run before use(): the records land in the route's fallback
// Ledger (no injection yet - the standalone kernel programs' world), which proves the fallback works.
void test_alloc_free_fallback() {
    const uint64_t before = lr::owner_bytes(Owner::weights);
    mtl::Buffer b = fc.alloc(4096, Owner::weights);
    check(lr::owner_bytes(Owner::weights) == before + 4096, "alloc: the owner's bytes grew by the allocation");
    check(lr::live(b.handle), "alloc: the buffer is tracked");
    check(b.owner == Owner::weights, "alloc: the Buffer carries its owner");
    fc.free(b);
    check(lr::owner_bytes(Owner::weights) == before, "free: the owner's bytes are back");
    check(!lr::live(b.handle), "free: the buffer is un-tracked");
    check(!lr::note_free(b.handle), "free: a second un-record is a no-op");
}

// The injected Ledger (the engine's wiring: window.cpp's use(&mem_route::ledger())).
Ledger the_ledger{*new LoudBackend};

void test_owner_and_bytes() {
    lr::use(&the_ledger);
    check(the_ledger.bytes(Owner::weights, Where::unified, lr::kDev) == 0, "inject: the new Ledger starts empty");
    mtl::Buffer w = fc.alloc(1u << 20, Owner::weights);
    mtl::Buffer k = fc.alloc_lazy(2u << 20, Owner::kv);
    mtl::Buffer a = fc.wrap(nullptr, 3u << 20, Owner::experts);
    mtl::Buffer s = fc.alloc(4096, Owner::scratch);
    mtl::Buffer d = fc.alloc_lazy(512, Owner::drafter);
    check(the_ledger.bytes(Owner::weights, Where::unified, lr::kDev) == (1u << 20), "weights: its own bytes");
    check(the_ledger.bytes(Owner::kv, Where::unified, lr::kDev) == (2u << 20), "kv: its own bytes");
    check(the_ledger.bytes(Owner::experts, Where::unified, lr::kDev) == (3u << 20), "experts: its own bytes");
    check(the_ledger.bytes(Owner::scratch, Where::unified, lr::kDev) == 4096, "scratch: its own bytes");
    check(the_ledger.bytes(Owner::drafter, Where::unified, lr::kDev) == 512, "drafter: its own bytes");
    check(the_ledger.bytes(Owner::other, Where::unified, lr::kDev) == 0, "other: nothing charged to it");
    check(the_ledger.peak_of(Owner::weights, Where::unified, lr::kDev) >= (1u << 20), "peak: at least the live bytes");
    // the table (the reconcile's and the Monitor's view): the unified device 0 slot with the five owner rows
    Table t = the_ledger.table();
    bool seen = false;
    for (const DeviceTable& v : t.views) {
        if (v.where != Where::unified || v.dev != 0) continue;
        int rows = 0;
        for (const OwnerRow& r : v.owners)
            if (r.conv == kNoConv && r.current > 0) ++rows;
        check(rows == 5, "table: the unified slot carries the five owner rows");
        seen = true;
    }
    check(seen, "table: the unified device 0 slot is there");
    // alloc_lazy counts the logical bytes, not the page rounding (the K/V's shape)
    check(the_ledger.bytes(Owner::kv, Where::unified, lr::kDev) == (2u << 20), "alloc_lazy: the logical bytes, not the pages");
    fc.free(w); fc.free(k); fc.free(a); fc.free(s); fc.free(d);
    check(the_ledger.bytes(Owner::weights, Where::unified, lr::kDev) == 0, "free: weights gone");
    check(the_ledger.bytes(Owner::kv, Where::unified, lr::kDev) == 0, "free: kv gone");
    check(the_ledger.bytes(Owner::experts, Where::unified, lr::kDev) == 0, "free: experts gone");
    check(the_ledger.bytes(Owner::scratch, Where::unified, lr::kDev) == 0, "free: scratch gone");
    check(the_ledger.bytes(Owner::drafter, Where::unified, lr::kDev) == 0, "free: drafter gone");
}

// The rewrap (the streamed arena giving way to a K/V and growing back): the bytes move to the new buffer
// under the same owner, one record for the one buffer.
void test_rewrap() {
    mtl::Buffer chunk = fc.wrap(nullptr, 100u << 20, Owner::experts);
    const size_t live0 = lr::live_count();
    fc.rewrap(chunk, 50u << 20);
    check(the_ledger.bytes(Owner::experts, Where::unified, lr::kDev) == (50u << 20), "rewrap: the new size under the same owner");
    check(lr::live_count() == live0, "rewrap: still one record (the old one out, the new one in)");
    check(chunk.owner == Owner::experts, "rewrap: the Buffer keeps its owner");
    fc.free(chunk);
    check(the_ledger.bytes(Owner::experts, Where::unified, lr::kDev) == 0, "rewrap: the free takes it all");
}

// A wrap_view records nothing: a prompt buffer inside an arena chunk is a second view over memory the
// Ledger already counts (the pages are charged once, by the arena's own buffer).
void test_wrap_view() {
    mtl::Buffer chunk = fc.wrap(nullptr, 64u << 20, Owner::experts);
    const size_t live0 = lr::live_count();
    mtl::Buffer view = fc.wrap_view(chunk.ptr, 1u << 20);
    check(the_ledger.bytes(Owner::experts, Where::unified, lr::kDev) == (64u << 20), "view: the arena still counts once");
    check(the_ledger.bytes(Owner::scratch, Where::unified, lr::kDev) == 0, "view: nothing under scratch");
    check(!lr::live(view.handle), "view: the view has no record of its own");
    check(lr::live_count() == live0, "view: the record count did not move");
    fc.free(view);   // (a no-op for the Ledger: the route never saw the handle)
    check(the_ledger.bytes(Owner::experts, Where::unified, lr::kDev) == (64u << 20), "view: the free of a view changes nothing");
    fc.free(chunk);
}

// The degenerate shapes: an unpaired un-record, a null handle, zero bytes - all no-ops, the table stays honest.
void test_degenerate() {
    const size_t live0 = lr::live_count();
    check(!lr::note_free((void*) 0xdeadbeef), "degenerate: an unknown handle is not found");
    lr::note_alloc(nullptr, 4096, Owner::weights);
    lr::note_alloc((void*) 0x1234, 0, Owner::weights);
    check(lr::live_count() == live0, "degenerate: nothing tracked by them");
    check(the_ledger.bytes(Owner::weights, Where::unified, lr::kDev) == 0, "degenerate: nothing counted");
}

// mtl_rt.h alone: a default Buffer carries Owner::other (the route's default for a caller that names none).
void test_header() {
    mtl::Buffer b{};
    check(b.owner == Owner::other, "header: a default Buffer's owner is other");
    check(b.handle == nullptr && b.bytes == 0, "header: a default Buffer is empty");
}

// The existing shapes book every byte (a probe that says all of it is charged): the rows they pin are the sizes.
uint64_t all_charged(const void*, size_t bytes) { return bytes; }

// The P3 exit's MU-1 booking rule, on a fake page table: a wrap is booked at its charged pages, settle() follows
// them as they are touched and given back, a committed alloc stays at its size.
std::atomic<uint64_t> g_charged{0};
uint64_t fake_charged(const void*, size_t bytes) {
    const uint64_t c = g_charged.load();
    return c < bytes ? c : bytes;
}
void test_resident_booking() {
    lr::use(nullptr);
    lr::use_probe(fake_charged);
    FakeContext cx;
    const uint64_t kv0 = lr::owner_bytes(Owner::kv), ex0 = lr::owner_bytes(Owner::experts), w0 = lr::owner_bytes(Owner::weights);
    g_charged = 0;
    mtl::Buffer kv = cx.alloc_lazy(1u << 30, Owner::kv);
    check(lr::owner_bytes(Owner::kv) == kv0, "resident: a lazy K/V nobody wrote books nothing (its capacity is no memory yet)");
    mtl::Buffer w = cx.wrap(cx.handle(), 512u << 20, Owner::weights);
    check(lr::owner_bytes(Owner::weights) == w0, "resident: a file map's clean pages are not the footprint's");
    g_charged = 64u << 20;
    check(lr::settle() >= 2 * (64ull << 20), "resident: settle re-measures every resident record");
    check(lr::owner_bytes(Owner::weights) == w0 + (64u << 20), "resident: the map's written pages are booked");
    check(lr::owner_bytes(Owner::kv) == kv0 + (64u << 20), "resident: the K/V's touched pages are booked");
    mtl::Buffer ex = cx.wrap(cx.handle(), 256u << 20, Owner::experts);
    check(lr::owner_bytes(Owner::experts) == ex0 + (64u << 20), "resident: a new wrap is booked at its pages now");
    g_charged = 300u << 20;
    (void) lr::settle();
    check(lr::owner_bytes(Owner::experts) == ex0 + (256u << 20), "resident: never past the buffer's own length");
    cx.rewrap(ex, 128u << 20);
    check(lr::owner_bytes(Owner::experts) == ex0 + (128u << 20), "resident: a rewrap (the arena giving way) books the kept part");
    g_charged = 16u << 20;
    (void) lr::settle();
    check(lr::owner_bytes(Owner::experts) == ex0 + (16u << 20) && lr::owner_bytes(Owner::kv) == kv0 + (16u << 20),
          "resident: pages given back leave the booking (the regrow's empty slots, a K/V trimmed)");
    mtl::Buffer sc = cx.alloc(1u << 20, Owner::scratch);
    g_charged = 0;
    (void) lr::settle();
    check(lr::owner_bytes(Owner::scratch) >= (1u << 20), "resident: a committed alloc stays at its size (settle skips it)");
    cx.free(kv);
    cx.free(w);
    cx.free(ex);
    cx.free(sc);
    check(lr::owner_bytes(Owner::kv) == kv0 && lr::owner_bytes(Owner::experts) == ex0 && lr::owner_bytes(Owner::weights) == w0,
          "resident: the frees take exactly what is booked");
    lr::use_probe(all_charged);
}

void test_region_check() {
    lr::use(nullptr);
    lr::use_probe(all_charged);
    FakeContext cx;
    const uintptr_t A = 0x7000000000ull, M = 1ull << 20;
    mtl::Buffer kv = cx.wrap((void*) A, 256 * M, Owner::kv);
    using R = lr::Region;
    auto bad = lr::check_regions({R{A, A + 256 * M, 256 * M, 256 * M}}, 64 * M, &saguaro::mem::owner_name);
    check(bad.empty(), "region check: a region its record books exactly is no mismatch");
    bad = lr::check_regions({R{A, A + 256 * M, 100 * M, 120 * M}}, 64 * M, &saguaro::mem::owner_name);
    check(bad.size() == 1 && bad[0].booked == 256 * M && bad[0].records == 1 &&
              bad[0].biggest.rfind("kv 256 MiB", 0) == 0,
          "region check: booked over what the kernel charges by > 64 MiB names the record");
    bad = lr::check_regions({R{A, A + 128 * M, 128 * M, 128 * M}, R{A + 128 * M, A + 256 * M, 128 * M, 128 * M}}, 64 * M,
                            &saguaro::mem::owner_name);
    check(bad.empty(), "region check: a record two regions cut is re-probed over each overlap");
    uint64_t unrec = 0;
    bad = lr::check_regions({R{A + 512 * M, A + 768 * M, 200 * M, 200 * M}, R{A, A + 256 * M, 256 * M, 256 * M}}, 64 * M,
                            &saguaro::mem::owner_name, &unrec);
    check(unrec == 200 * M, "region check: the unrecorded regions' charged bytes are summed (host_untagged)");
    check(bad.size() == 1 && bad[0].biggest == "unrecorded" && bad[0].booked == 0,
          "region check: an untagged region no record knows is named unrecorded");
    bad = lr::check_regions({R{A, A + 256 * M, 200 * M, 200 * M}}, 64 * M, &saguaro::mem::owner_name);
    check(bad.empty(), "region check: within the bound is no mismatch");
    cx.free(kv);
}

// The real probe in footprint mode (macOS only): CPU-written pages count, untouched ones do not.  (The GPU-only case -
// a no-copy wrap the GPU wrote, 0 by phys_footprint - needs Metal; measured in the REPORT, round 3.)
void test_real_probe() {
#if defined(__APPLE__)
    const size_t n = 16u << 20;
    void* p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    check(p != MAP_FAILED, "real probe: a 16 MiB anonymous map");
    check(lr::mincore_charged(p, n) == 0, "real probe: untouched pages are not the footprint's");
    std::memset(p, 7, n / 2);
    check(lr::mincore_charged(p, n) == n / 2, "real probe: the CPU-written half is");
    check(saguaro::mem::mac_region_footprint_mode(), "real probe: footprint mode is on (vm.self_region_footprint)");
    munmap(p, n);
#endif
}

// A free between settle's probe and its booking (the reporter thread's settle against the serve thread's frees):
// the freed record's bytes leave the owner exactly once and the row never drifts.
FakeContext* g_cx_mid = nullptr;
mtl::Buffer* g_buf_mid = nullptr;
uint64_t probe_freeing(const void*, size_t bytes) {
    if (g_buf_mid != nullptr) {   // the first probe frees the other record (another thread, in the engine)
        mtl::Buffer* b = g_buf_mid;
        g_buf_mid = nullptr;
        g_cx_mid->free(*b);
    }
    return bytes;
}
void test_settle_race() {
    lr::use(nullptr);
    lr::use_probe(fake_charged);
    FakeContext cx;
    const uint64_t ex0 = lr::owner_bytes(Owner::experts);
    g_charged = 1u << 20;
    mtl::Buffer a = cx.wrap(cx.handle(), 64u << 20, Owner::experts);
    mtl::Buffer b = cx.wrap(cx.handle(), 64u << 20, Owner::experts);
    check(lr::owner_bytes(Owner::experts) == ex0 + (2u << 20), "race: two records at 1 MiB each");
    g_cx_mid = &cx;
    g_buf_mid = &b;
    lr::use_probe(probe_freeing);   // the records grow to 64 MiB; one is freed mid-settle
    (void) lr::settle();
    check(lr::owner_bytes(Owner::experts) == ex0 + (64u << 20),
          "race: the survivor books its growth, the freed one leaves exactly what it had booked");
    cx.free(a);
    check(lr::owner_bytes(Owner::experts) == ex0, "race: back to the start - no drift");
    lr::use_probe(all_charged);
}

void test_set_overhead() {
    Ledger& L = lr::fallback();
    L.set_overhead(Where::unified, 0, "host_heap", 100);
    L.set_overhead(Where::unified, 0, "host_heap", 250);
    L.set_overhead(Where::unified, 0, "metal_driver", 7);
    uint64_t heap = 0, driver = 0;
    int heap_rows = 0;
    for (const auto& v : L.table().views)
        for (const auto& [name, bytes] : v.overhead_rows) {
            if (name == "host_heap") { heap = bytes; ++heap_rows; }
            if (name == "metal_driver") driver = bytes;
        }
    check(heap_rows == 1 && heap == 250, "set_overhead: a refreshed overhead replaces its row");
    check(driver == 7, "set_overhead: another name is its own row");
}

// ---- ledger-report-race-141: the report's gate ------------------------------------------------------------------
//
// The 12-23 Mac run: one 2 s memory report was 2039 MiB over the real footprint while the expert arena grew
// back 790 slots - it held 20 untagged 128 MiB regions with records=0, and 6 s later it was right again.  The
// report (window.cpp's mem_report_once) composes the kernel's region walk and the records' copy at two
// instants; the tests below drive that composition on Linux with a fake walk (the real walk is macOS's
// mac_untagged_regions - this file IS the Linux path the gate runs on: the counter, the gate and the check
// are platform-free) that changes the arena in the middle of the walk.  The old, ungated composition shows
// the gap; the gated take re-takes and does not.

void test_report_gate() {
    lr::use(nullptr);
    lr::use_probe(all_charged);
    FakeContext cx;
    using R = lr::Region;
    const uintptr_t A = 0x7100000000ull, B = 0x7200000000ull, C = 0x7300000000ull, D = 0x7400000000ull;
    const uint64_t M = 1ull << 20, HEAD = 256 * M, TAIL = 128 * M;   // TAIL: the 12-23 report's regions' size

    // ---- the counter moves with the records and the arena's regions --------------------------------------------
    const uint64_t c0 = lr::change_count();
    mtl::Buffer pin = cx.alloc(4096, Owner::weights);
    check(lr::change_count() == c0 + 1, "gate: a record in moves the counter");
    cx.free(pin);
    check(lr::change_count() == c0 + 2, "gate: a record out moves the counter");
    lr::note_region_change();
    check(lr::change_count() == c0 + 3, "gate: the arena's region move moves the counter");
    check(!lr::note_free((void*) 0xfeedface), "gate: an unknown handle is not found");
    check(lr::change_count() == c0 + 3, "gate: a no-op un-record moves nothing");
    lr::fallback().set_overhead(Where::unified, 0, "gate_probe", 1);
    check(lr::change_count() == c0 + 3, "gate: the report's own overhead writes do not move it (they are the report's)");
    (void) lr::settle();
    const uint64_t c1 = lr::change_count();
    (void) lr::settle();
    check(lr::change_count() == c1, "gate: a settle that moved nothing moves nothing");

    // ---- the old code shows the gap: a region mapped after the copy (grow_back's order) -------------------------
    // The chunk's record covers the 256 MiB head; the arena's grow has mapped the 128 MiB tail and its pages
    // are charged, but the rewrap that would record the tail has not landed.  The walk (the kernel's view)
    // holds both regions; the records' copy (check_regions' snapshot) knows only the head - exactly the
    // interleaving the ungated report could hit.  The tail reads as an untagged region with records=0 and its
    // charged bytes are booked as unrecorded: the 12-23 report's shape, and its 2039 MiB of over-report.
    mtl::Buffer chunk = cx.wrap((void*) A, HEAD, Owner::experts);
    {
        std::vector<R> walked = {R{A, A + HEAD, HEAD, HEAD}, R{A + HEAD, A + HEAD + TAIL, TAIL, TAIL}};
        uint64_t unrec = 0;
        const auto bad = lr::check_regions(walked, 64 * M, &saguaro::mem::owner_name, &unrec);
        check(unrec == TAIL, "gate/old: the tail the copy does not know is booked as unrecorded - the gap");
        check(bad.size() == 1 && bad[0].records == 0 && bad[0].biggest == "unrecorded",
              "gate/old: the region shows records=0, named unrecorded - the 12-23 report's shape");
    }
    // the grow lands: the rewrap moves the record over head + tail (the counter with it)
    cx.rewrap(chunk, HEAD + TAIL);

    // ---- the new code does not: the gated take, the fake walk changing the arena in the middle ------------------
    // The walk emits the head, the arena maps the tail mid-walk (grow_back's mmap seat: the region change),
    // and the walk emits the tail.  The first take's copy cannot know the tail - the ungated report would
    // publish exactly the gap above - but the counter moved, so the gate re-takes; the second take lands the
    // grow's rewrap first, and the third (the rewrap's own moves also landed inside the second take) is of a
    // settled arena: consistent, and the report it would publish is right.
    mtl::Buffer chunk2 = cx.wrap((void*) B, HEAD, Owner::kv);
    int takes = 0;
    uint64_t unrec1 = 0, unrec = 0;
    std::vector<lr::Mismatch> bad1, bad;
    uint64_t attempts = 0;
    const bool quiet = lr::take_if_quiet(
        [&] {
            ++takes;
            std::vector<R> walked{R{B, B + HEAD, HEAD, HEAD}};
            if (takes == 1) {
                lr::note_region_change();   // (grow_back's mmap landed mid-walk: the tail is mapped and charged)
            } else if (takes == 2) {
                cx.rewrap(chunk2, HEAD + TAIL);   // (the grow's rewrap lands before the next take's copy)
            }
            walked.push_back(R{B + HEAD, B + HEAD + TAIL, TAIL, TAIL});   // the walk's view: the tail is there
            bad = lr::check_regions(walked, 64 * M, &saguaro::mem::owner_name, &unrec);
            if (takes == 1) {
                unrec1 = unrec;
                bad1 = bad;
            }
            return true;
        },
        lr::kReportTries, &attempts);
    check(unrec1 == TAIL && bad1.size() == 1 && bad1[0].records == 0,
          "gate/new: the first take DID see the gap (the fake walk changed the arena in it)");
    check(quiet, "gate/new: the gated take re-took until the arena stood still");
    check(attempts == (uint64_t) lr::kReportTries, "gate/new: bounded - the takes ran, the last one published");
    check(unrec == 0 && bad.empty(), "gate/new: the published take is consistent - no gap, no records=0 region");

    // ---- one clean re-take: the whole grow lands inside the first take ------------------------------------------
    // Both halves (the region and the record) move during the first take: its own result is already
    // consistent, but the counter moved - the gate still re-takes once and publishes the stable second take.
    mtl::Buffer chunk4 = cx.wrap((void*) D, HEAD, Owner::scratch);
    int takes2 = 0;
    uint64_t unrec2 = 0, attempts2 = 0;
    std::vector<lr::Mismatch> bad2;
    const bool quiet2 = lr::take_if_quiet(
        [&] {
            ++takes2;
            if (takes2 == 1) {
                lr::note_region_change();
                cx.rewrap(chunk4, HEAD + TAIL);
            }
            const std::vector<R> walked{R{D, D + HEAD + TAIL, HEAD + TAIL, HEAD + TAIL}};
            bad2 = lr::check_regions(walked, 64 * M, &saguaro::mem::owner_name, &unrec2);
            return true;
        },
        lr::kReportTries, &attempts2);
    check(quiet2 && takes2 == 2 && attempts2 == 2, "gate/new: a move during one take re-takes once");
    check(unrec2 == 0 && bad2.empty(), "gate/new: the re-taken report is consistent");

    // ---- the other order: a record taken away before the walk (give_way's order) --------------------------------
    // The chunk's rewrap (the give-way's first half) has landed - the record shrank to the head - but the
    // kernel still charges the full region (the tail's drop is the second half, not done).  The walk sees
    // bytes the record no longer covers: booked under charged by the tail.  The gate re-takes; the second
    // walk is of the dropped tail's absence and the report is consistent.
    mtl::Buffer chunk3 = cx.wrap((void*) C, HEAD + TAIL, Owner::other);
    int takes3 = 0;
    uint64_t unrec3 = 0, attempts3 = 0;
    std::vector<lr::Mismatch> bad3;
    const bool quiet3 = lr::take_if_quiet(
        [&] {
            ++takes3;
            if (takes3 == 1) cx.rewrap(chunk3, HEAD);   // (give_way's rewrap lands mid-take: the record shrinks)
            R full{C, C + HEAD + TAIL, HEAD + TAIL, HEAD + TAIL};
            if (takes3 > 1) { full.hi = C + HEAD; full.charged = HEAD; full.resident = HEAD; }   // (the tail's drop completed)
            bad3 = lr::check_regions({full}, 64 * M, &saguaro::mem::owner_name, &unrec3);
            return true;
        },
        lr::kReportTries, &attempts3);
    check(takes3 == 2 && bad3.empty() && unrec3 == 0 && quiet3,
          "gate/new: the record-taken-away order re-takes once and publishes consistently");
    check(attempts3 == 2, "gate/new: the give-way order needed exactly the two takes");

    // ---- the arena never stands still: the gate gives up (the report keeps its last good one and says so) --------
    uint64_t attempts4 = 0;
    const bool never = lr::take_if_quiet([&] { lr::note_region_change(); return true; }, lr::kReportTries, &attempts4);
    check(!never && attempts4 == (uint64_t) lr::kReportTries,
          "gate/new: churn through every take answers false - the report keeps its last good one");

    // ---- a take that failed is not churn: the gate answers at once ------------------------------------------------
    uint64_t attempts5 = 0;
    const bool failed = lr::take_if_quiet([&] { return false; }, lr::kReportTries, &attempts5);
    check(!failed && attempts5 == 1, "gate/new: a failed take (the walk could not run) is answered at once");

    cx.free(chunk);
    cx.free(chunk2);
    cx.free(chunk3);
    cx.free(chunk4);
    check(lr::owner_bytes(Owner::experts) == 0 && lr::owner_bytes(Owner::kv) == 0 &&
              lr::owner_bytes(Owner::other) == 0 && lr::owner_bytes(Owner::scratch) == 0,
          "gate: the test's arena left nothing booked");
}

}  // namespace

int main() {
    lr::use_probe(all_charged);
    test_alloc_free_fallback();
    test_header();
    test_owner_and_bytes();
    test_rewrap();
    test_wrap_view();
    test_degenerate();
    test_resident_booking();
    test_set_overhead();
    test_region_check();
    test_report_gate();
    test_real_probe();
    test_settle_race();
    std::printf("mtl_ledger_test: %d checks OK\n", checks);
    return 0;
}