// models/glm/tests/glm_mem_route_test.cpp - the GLM engine's Ledger boundary (src/core/glm_mem_route.hpp,
// PLAN-p7-glm-port-1 unit 1): the record/un-record pairing against the Ledger - the owner rows, the
// per-slot backed bytes, the ambient scope's tag, the conversation rows, the host kinds' NUMA slots.
// CPU only: no GPU, no engine (the route's backend refuses everything by design - the engine makes the
// raw calls; the pointers here are integers, never touched). The route is observe-only in unit 1: the
// engine's central arenas are wired through it in a later unit (the plan's part 2), so nothing in the
// engine path calls track_alloc / untrack yet - this test drives the route directly.
#include "glm_mem_route.hpp"

#include <cstdint>
#include <cstdio>

using namespace saguaro::mem;
namespace mr = glm::mem_route;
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
static void* fake(int n) { return (void*) (uintptr_t) (0xBBBB0000 + n); }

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
    // the engine's scopes (the later unit's wiring): the load's expert pool (Owner::experts), the
    // sequence arenas' state (Owner::kv) - the route's Scope stack tags each routed allocation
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

static void test_host_registration_pair() {
    // a pinned host range registered once and un-registered once records and un-records - the bytes
    // are the registered range's (the route's shape for the engine's host pins when wired)
    const uint64_t base = ledger().bytes(Owner::kv, Where::host_pinned, kNoDevice);
    mr::track_alloc(fake(8), Where::host_pinned, kNoDevice, kNoNode, 65536,
                    Tag{Owner::kv, kNoConv, kNoDevice, kNoNode});
    CHECK(ledger().bytes(Owner::kv, Where::host_pinned, kNoDevice) == base + 65536);
    CHECK(mr::untrack(fake(8)));
    CHECK(ledger().bytes(Owner::kv, Where::host_pinned, kNoDevice) == base);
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

int main() {
    test_track_untrack_pair();
    test_untrack_unknown_passes_through();
    test_zero_bytes_and_null();
    test_ambient_scope();
    test_host_kinds_take_the_node();
    test_host_registration_pair();
    test_conversation_rows();
    test_frees_never_double_count();
    if (g_failures != 0) {
        std::fprintf(stderr, "glm_mem_route_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("glm_mem_route_test: ok\n");
    return 0;
}