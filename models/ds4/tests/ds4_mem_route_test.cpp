// models/ds4/tests/ds4_mem_route_test.cpp - the DS4 engine's Ledger boundary (src/ds4/ds4_mem_route.hpp,
// PLAN-p7-ds4-port-1 unit 1; the untrack(out)/retrack half, PLAN-p7-ds4-port-2 unit 2): the
// record/un-record pairing against the Ledger - the owner rows, the per-slot backed bytes, the ambient
// scope's tag, the conversation rows, the host kinds' NUMA slots, and the routed free's
// un-record-before-the-raw-call / re-record-on-failure pair (the F2 shape's pure-host half; the routed
// wrappers themselves are GPU-guarded and the CPU test does not compile them).
// CPU only: no GPU, no engine (the route's backend refuses everything by design - the engine makes the
// raw calls; the pointers here are integers, never touched).
#include "ds4_mem_route.hpp"

#include <cstdint>
#include <cstdio>

using namespace saguaro::mem;
namespace mr = maya::ds4::mem_route;
using mr::ledger;

static int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #cond);   \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

// A fake pointer: the route never touches the memory, it only records what the caller says it holds.
static void* fake(int n) { return (void*) (uintptr_t) (0xAAAA0000 + n); }

static void test_track_untrack_pair() {
    const uint64_t base = ledger().bytes(Owner::other, Where::device, 3);
    const uint64_t backed_base = ledger().backed(Where::device, 3);
    CHECK(mr::tracked_count() == 0);

    mr::track_alloc(fake(1), Where::device, 3, kNoNode, 4096, mr::ambient_tag());
    CHECK(mr::tracked_count() == 1);
    // no scope open: the ambient tag is Owner::other
    CHECK(ledger().bytes(Owner::other, Where::device, 3) == base + 4096);
    CHECK(ledger().backed(Where::device, 3) == backed_base + 4096);

    CHECK(mr::untrack(fake(1)));
    CHECK(mr::tracked_count() == 0);
    CHECK(ledger().bytes(Owner::other, Where::device, 3) == base);
    CHECK(ledger().backed(Where::device, 3) == backed_base);
}

static void test_untrack_unknown_passes_through() {
    const uint64_t base = ledger().bytes(Owner::other, Where::device, 4);
    CHECK(!mr::untrack(fake(2)));   // the route never saw it: a raw allocation its sites have not covered
    CHECK(ledger().bytes(Owner::other, Where::device, 4) == base);
    CHECK(mr::tracked_count() == 0);
}

static void test_zero_bytes_and_null() {
    CHECK(mr::tracked_count() == 0);
    mr::track_alloc(fake(3), Where::device, 0, kNoNode, 0, mr::ambient_tag());   // 0 bytes: nothing recorded
    CHECK(mr::tracked_count() == 0);
    mr::track_alloc(nullptr, Where::device, 0, kNoNode, 64, mr::ambient_tag());   // null: nothing recorded
    CHECK(mr::tracked_count() == 0);
    CHECK(!mr::untrack(nullptr));
}

static void test_ambient_scope() {
    const uint64_t kv_base = ledger().bytes(Owner::kv, Where::device, 1);
    {
        const mr::Scope scope(Owner::kv, 1);
        const Tag tag = mr::ambient_tag();
        CHECK(tag.owner == Owner::kv);
        CHECK(tag.dev == 1);
        mr::track_alloc(fake(4), Where::device, 1, kNoNode, 8192, tag);
        CHECK(ledger().bytes(Owner::kv, Where::device, 1) == kv_base + 8192);
        {
            // the innermost scope's tag wins (a conversation's own thread tags its own bytes)
            const mr::Scope inner(Owner::scratch, 1, 77);
            CHECK(mr::ambient_tag().owner == Owner::scratch);
            CHECK(mr::ambient_tag().conv == 77);
        }
        CHECK(mr::ambient_tag().owner == Owner::kv);
        CHECK(mr::untrack(fake(4)));
        CHECK(ledger().bytes(Owner::kv, Where::device, 1) == kv_base);
    }
    CHECK(mr::tracked_count() == 0);
}

static void test_host_kinds_take_the_node() {
    // the pinned bytes on their NUMA node (the host kinds' slots are indexed by the node, not the device)
    const uint64_t base = ledger().bytes(Owner::pinned_staging, Where::host_pinned, 2);
    const uint64_t node0 = ledger().bytes(Owner::pinned_staging, Where::host_pinned, 0);
    Tag tag;
    tag.owner = Owner::pinned_staging;
    mr::track_alloc(fake(5), Where::host_pinned, kNoDevice, 2, 1024 * 1024, tag);
    CHECK(ledger().bytes(Owner::pinned_staging, Where::host_pinned, 2) == base + 1024 * 1024);
    CHECK(ledger().bytes(Owner::pinned_staging, Where::host_pinned, 0) == node0);   // node 0's row untouched
    CHECK(mr::untrack(fake(5)));
    CHECK(ledger().bytes(Owner::pinned_staging, Where::host_pinned, 2) == base);
}

static void test_conversation_rows() {
    Tag tag;
    tag.owner = Owner::kv;
    tag.conv = 7;
    mr::track_alloc(fake(6), Where::device, 0, kNoNode, 2048, tag);
    // the conversation's row shows in the table (MEM-2: per owner and per conversation)
    bool seen = false;
    uint64_t current = 0;
    for (const DeviceTable& v : ledger().table().views) {
        if (v.dev != 0 || v.where != Where::device) continue;
        for (const OwnerRow& r : v.owners)
            if (r.owner == Owner::kv && r.conv == 7) seen = true, current = r.current;
    }
    CHECK(seen);
    CHECK(current == 2048);
    CHECK(mr::untrack(fake(6)));
    // the un-record empties the row (the peak stays - the table's row is current + peak, MEM-2)
    seen = false;
    current = 1;
    for (const DeviceTable& v : ledger().table().views) {
        if (v.dev != 0 || v.where != Where::device) continue;
        for (const OwnerRow& r : v.owners)
            if (r.owner == Owner::kv && r.conv == 7) seen = true, current = r.current;
    }
    CHECK(seen);
    CHECK(current == 0);
}

static void test_frees_never_double_count() {
    // the engine's teardown shape: untrack BEFORE the raw free, and a second un-record of the same
    // pointer is a pass-through (the clamps keep the table honest - ledger.hpp's uncharge note)
    const uint64_t base = ledger().bytes(Owner::experts, Where::device, 5);
    Tag tag;
    tag.owner = Owner::experts;
    mr::track_alloc(fake(7), Where::device, 5, kNoNode, 512, tag);
    CHECK(ledger().bytes(Owner::experts, Where::device, 5) == base + 512);
    CHECK(mr::untrack(fake(7)));
    CHECK(!mr::untrack(fake(7)));
    CHECK(ledger().bytes(Owner::experts, Where::device, 5) == base);
}

// ---- the routed free's pure-host half (PLAN-p7-ds4-port-2 unit 2): untrack(p, &out) + retrack --------
//
// The routed wrappers (routed_cudaFree & co) are GPU-guarded and the CPU test does not compile them, but
// their F2 shape - un-record BEFORE the raw call, re-record if the call then fails - is built from these
// two pure-host functions, so the pairing is tested here directly.

static void test_untrack_out_hands_back_the_record() {
    const uint64_t base = ledger().bytes(Owner::scratch, Where::device, 6);
    Tag tag;
    tag.owner = Owner::scratch;
    tag.conv = 9;
    mr::track_alloc(fake(8), Where::device, 6, 2, 3072, tag);
    mr::Record out;
    CHECK(mr::untrack(fake(8), &out));
    CHECK(mr::tracked_count() == 0);
    CHECK(ledger().bytes(Owner::scratch, Where::device, 6) == base);
    // the removed record comes back whole: where/dev/node/bytes/tag, so a retrack restores it exactly
    CHECK(out.where == Where::device);
    CHECK(out.dev == 6);
    CHECK(out.node == 2);
    CHECK(out.bytes == 3072);
    CHECK(out.tag.owner == Owner::scratch);
    CHECK(out.tag.conv == 9);
}

static void test_retrack_restores_the_record() {
    // the routed free whose raw call FAILED: the bytes are still live, so retrack puts the removed
    // record back - the map entry and the Ledger's count - with the same where/dev/node/bytes/tag
    const uint64_t base = ledger().bytes(Owner::kv, Where::host_pinned, 1);
    Tag tag;
    tag.owner = Owner::kv;
    mr::track_alloc(fake(9), Where::host_pinned, kNoDevice, 1, 2048, tag);
    mr::Record out;
    CHECK(mr::untrack(fake(9), &out));
    CHECK(ledger().bytes(Owner::kv, Where::host_pinned, 1) == base);
    mr::retrack(fake(9), out);
    CHECK(mr::tracked_count() == 1);
    CHECK(ledger().bytes(Owner::kv, Where::host_pinned, 1) == base + 2048);
    // and the restored record untracks exactly like the original: the pair still closes
    CHECK(mr::untrack(fake(9)));
    CHECK(mr::tracked_count() == 0);
    CHECK(ledger().bytes(Owner::kv, Where::host_pinned, 1) == base);
}

static void test_untrack_out_unknown_leaves_out_alone() {
    mr::Record out;
    out.bytes = 12345;   // a sentinel: an un-found untrack must not write through the pointer
    CHECK(!mr::untrack(fake(10), &out));
    CHECK(out.bytes == 12345);
    CHECK(mr::tracked_count() == 0);
}

static void test_retrack_zero_bytes_is_noop() {
    // a 0-byte record was never tracked (track_alloc ignores them), so retrack ignores them too
    mr::Record r;   // bytes == 0
    mr::retrack(fake(11), r);
    CHECK(mr::tracked_count() == 0);
}

int main() {
    test_track_untrack_pair();
    test_untrack_unknown_passes_through();
    test_zero_bytes_and_null();
    test_ambient_scope();
    test_host_kinds_take_the_node();
    test_conversation_rows();
    test_frees_never_double_count();
    test_untrack_out_hands_back_the_record();
    test_retrack_restores_the_record();
    test_untrack_out_unknown_leaves_out_alone();
    test_retrack_zero_bytes_is_noop();
    if (g_failures != 0) {
        std::fprintf(stderr, "ds4_mem_route_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ds4_mem_route_test: ok\n");
    return 0;
}