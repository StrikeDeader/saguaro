// tools/mem_route_mini/route_mini_test.cpp - the strata::mem_route wrapper test (p2-route-allocs; review
// F7 moved it out of scratch: it is the pin for the include-order / no-recursion property and for the
// F2 un-record-before-free ordering). CPU-only, over the CUDA stub in stub/ (cudaMalloc is std::malloc);
// run it through tools/test_mem_route_mini.py (C++17 and C++20).
#include "saguaro_qfn/core/mem_route.hpp"

#include <cstdio>
#include <cstdlib>
#include <set>

static std::set<void*> g_freed;
static int g_registers = 0;
static void* g_fail_free = nullptr;        // the pointer the stub's raw cudaFree refuses (the F2 checks)
static bool g_watch_row_at_free = false;   // when set, stub_free_report snapshots the weights row
static uint64_t g_row_at_free = 0;         // ... captured INSIDE the raw free

void* stub_malloc(size_t n) { return std::malloc(n == 0 ? 1 : n); }
bool stub_free_fails(void* p) { return p == g_fail_free; }
bool stub_register(void*, size_t) { ++g_registers; return true; }

using namespace strata::mem_route;
using saguaro::mem::Owner;
using saguaro::mem::Where;

#if defined(SAGUARO_GPU_METAL)
constexpr Where kDev = Where::unified;
#else
constexpr Where kDev = Where::device;
#endif

static uint64_t obytes(Owner o) { return ledger().bytes(o, kDev, 0); }

// The stub's raw free lands here: record the pointer and (the F2 checks) snapshot the weights row AT the
// raw call - the route's un-record must already have run by then.
void stub_free_report(void* p) {
    g_freed.insert(p);
    if (g_watch_row_at_free) g_row_at_free = obytes(Owner::weights);
}

static int checks = 0;


#define CHECK(ok, label)                      \
    do {                                      \
        ++checks;                             \
        if (!(ok)) {                          \
            std::fprintf(stderr, "FAIL: %s\n", label); \
            std::exit(1);                     \
        }                                     \
    } while (0)

int main() {

    // a device allocation under a weights scope: the owner row grows, the pointer is tracked
    uint64_t w_before = obytes(Owner::weights);
    {
        Scope s{Owner::weights};
        CHECK(s.owner() == Owner::weights && Scope::current() == &s, "the scope is the innermost");
        int* p = nullptr;
        CHECK(routed_cudaMalloc(&p, 4096) == cudaSuccess && p != nullptr, "routed_cudaMalloc");
        CHECK(obytes(Owner::weights) == w_before + 4096, "the weights row grew by the allocation");
        {   // a nested scope tags its own bytes
            Scope inner{Owner::kv, 0, 7};
            char* q = nullptr;
            CHECK(routed_cudaMalloc((void**) &q, 1024) == cudaSuccess, "routed_cudaMalloc (void)");
            CHECK(obytes(Owner::kv) == 1024, "the nested scope tags kv, conv 7");
            CHECK(routed_cudaFree(q) == cudaSuccess, "routed_cudaFree");
            CHECK(obytes(Owner::kv) == 0, "the free un-charged the conversation");
        }
        CHECK(Scope::current() == &s, "the inner scope popped");
        CHECK(routed_cudaFree(p) == cudaSuccess, "routed_cudaFree (typed)");
        CHECK(obytes(Owner::weights) == w_before, "the free un-charged the owner");
        CHECK(ledger().peak(Owner::weights, 0) >= w_before + 4096, "the peak kept the high-water");
    }
    CHECK(Scope::current() == nullptr, "the scope popped");

    // outside any scope: Owner::other on the current device
    {
        void* p = nullptr;
        CHECK(routed_cudaMalloc(&p, 512) == cudaSuccess, "routed_cudaMalloc untagged");
        CHECK(obytes(Owner::other) >= 512, "unscoped bytes land on Owner::other");
        CHECK(routed_cudaFree(p) == cudaSuccess, "routed_cudaFree untagged");
    }

    // host pinned: cudaHostAlloc / cudaFreeHost / cudaMallocHost / cudaHostRegister / cudaHostUnregister
    {
        Scope s{Owner::pinned_staging};
        uint64_t ps = ledger().bytes(Owner::pinned_staging, Where::host_pinned, 0);
        void* p = nullptr;
        CHECK(routed_cudaHostAlloc(&p, 2048, 0x01) == cudaSuccess, "routed_cudaHostAlloc");
        CHECK(ledger().bytes(Owner::pinned_staging, Where::host_pinned, 0) == ps + 2048, "the pinned row grew");
        CHECK(routed_cudaFreeHost(p) == cudaSuccess, "routed_cudaFreeHost");
        CHECK(ledger().bytes(Owner::pinned_staging, Where::host_pinned, 0) == ps, "the pinned row went back");
        int* hp = nullptr;
        CHECK(routed_cudaMallocHost(&hp, 1024) == cudaSuccess, "routed_cudaMallocHost");
        CHECK(routed_cudaFreeHost((void*) hp) == cudaSuccess, "routed_cudaFreeHost (typed)");
        int host = 0;
        CHECK(routed_cudaHostRegister(&host, sizeof host, 0) == cudaSuccess, "routed_cudaHostRegister");
        CHECK(g_registers == 1, "the raw register ran");
        CHECK(routed_cudaHostUnregister(&host) == cudaSuccess, "routed_cudaHostUnregister");
    }

    // a pointer the route never saw: the free is a pass-through, the ledger does not move
    {
        uint64_t o = obytes(Owner::other);
        int stranger = 0;
        CHECK(routed_cudaFree(&stranger) == cudaSuccess, "freeing an untracked pointer");
        CHECK(g_freed.count(&stranger) == 1, "the raw free still ran");
        CHECK(obytes(Owner::other) == o, "the ledger did not move");
    }

    // F2: the un-record runs BEFORE the raw free (a just-freed address can never be re-taken and
    // re-tracked under this thread's stale record), and a raw free that FAILS re-tracks: the bytes are
    // still live, so the owner row keeps them until a free succeeds. The snapshot inside the stub's raw
    // free pins the ordering; the race window itself needs threads and stays with the real builds.
    {
        Scope s{Owner::weights};
        uint64_t w = obytes(Owner::weights);
        void* p = nullptr;
        CHECK(routed_cudaMalloc(&p, 2048) == cudaSuccess, "routed_cudaMalloc for the F2 checks");
        CHECK(obytes(Owner::weights) == w + 2048, "the allocation charged");
        g_fail_free = p;
        CHECK(routed_cudaFree(p) == cudaErrorInvalidValue, "the raw free failed");
        g_fail_free = nullptr;
        CHECK(obytes(Owner::weights) == w + 2048, "the failed free re-tracked: the row keeps the bytes");
        g_watch_row_at_free = true;
        CHECK(routed_cudaFree(p) == cudaSuccess, "routed_cudaFree after the failed one");
        g_watch_row_at_free = false;
        CHECK(g_row_at_free == w, "the un-record ran before the raw free");
        CHECK(obytes(Owner::weights) == w, "the row went back");
    }

    // the guard-macro interaction: a cudaFree macro defined AFTER this header must not reach the wrappers'
    // bodies (they captured the raw call while mem_route.hpp was preprocessed - guarded_waits.hpp's shape)
#define cudaFree(p) (::cudaFree(p), 0)
    {
        void* p = nullptr;
        CHECK(routed_cudaMalloc(&p, 256) == cudaSuccess, "routed_cudaMalloc under a later cudaFree macro");
        CHECK(routed_cudaFree(p) == cudaSuccess, "routed_cudaFree under a later cudaFree macro");
        CHECK(g_freed.count(p) == 1, "the raw free ran exactly once - no guard recursion");
    }
#undef cudaFree

    // table() is reachable (P2 item 5's /metrics reads it from here)
    CHECK(!ledger().table().views.empty(), "table()");

    std::printf("mem_route mini test: %d checks OK\n", checks);
    return 0;
}