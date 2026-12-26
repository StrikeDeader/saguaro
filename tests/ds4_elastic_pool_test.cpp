// tests/ds4_elastic_pool_test.cpp - the rewired elastic pool over gpu::fake's driver surface (fix pass 3, the
// review's item 5; MANAGER RULING 12-21 Q3; DESIGN-p7-ds4 piece 1 "the mem backend owns the VMM calls ... not a
// second implementation").  The pool (src/ds4/ds4_elastic.hpp) calls the runtime's VMM family through a
// saguaro::mem::Backend* - CudaBackend (runtime/mem/src/backend_cuda.cpp, the one source of the CUDA driver-
// entry and the HIP hipMem* forms) over the fake's compat shim, the gpu_fake_unified_test pattern - so the
// pool's whole path runs on CPU: init's granularity and refusals, add's reservations, fill's granules, grow's
// map + grant + zero (and its all-or-nothing rollback against a failing map / grant, the review's "~35 call
// sites whose error semantics must be translated"), release, the tail's give / take-back (the bytes as they
// were left), audit, and the destructor.  No GPU, no CUDA toolkit, no SAGUARO_* env knobs.
//
//   cmake: ds4_elastic_pool_test   (registered under MAYA_BUILD_TESTS; no GPU, no CUDA toolkit)

#include "gpu_fake.hpp"

#include "../src/ds4/ds4_elastic.hpp"

#include "saguaro/mem/backend.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace gf = maya::gpu::fake;
namespace sm = saguaro::mem;
namespace el = maya::ds4::elastic;

static int checks = 0;
static void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}
static constexpr size_t M = 1ull << 20;

// The backend without the family: the interface's additive default refuses every call (backend.hpp), so the
// pool's init refuses on it - the Metal build, gfx906, the DS4 route's rejecting observer and a HIP build
// whose ROCm ships no hipMem* all behave exactly as before the family existed.
struct BareBackend final : sm::Backend {
    sm::BackendError alloc_device(int, size_t, void** ptr) override {
        *ptr = nullptr;
        return sm::BackendError::ok;
    }
    sm::BackendError free_device(void*) override { return sm::BackendError::ok; }
    sm::BackendError alloc_host(size_t, bool, void** ptr) override {
        *ptr = nullptr;
        return sm::BackendError::ok;
    }
    sm::BackendError free_host(void*) override { return sm::BackendError::ok; }
    sm::BackendError register_host(void*, size_t) override { return sm::BackendError::ok; }
    sm::BackendError unregister_host(void*) override { return sm::BackendError::ok; }
    sm::BackendError mem_get_info(int, size_t* f, size_t* t) override {
        *f = 0;
        *t = 0;
        return sm::BackendError::ok;
    }
    const char* name() const override { return "bare"; }
};

// The flaky wrapper: CudaBackend over the fake with the Nth family call made to fail (1-based; 0: never) -
// the pool's error paths run for real: grow's rollback (a run all or nothing, its fresh granules back in the
// free list), tail_alloc's cleanup (the handles released, the reservation left to the destructor), add's and
// fill's refusals.  The unwrappable calls (unmap / release / addr_free) always pass: the pool's own cleanup
// paths ride them.
struct FlakyBackend final : sm::Backend {
    sm::Backend* inner;
    int fail_reserve = 0, fail_create = 0, fail_map = 0, fail_access = 0;
    int n_reserve = 0, n_create = 0, n_map = 0, n_access = 0;
    explicit FlakyBackend(sm::Backend* b) : inner(b) {}

    sm::BackendError alloc_device(int dev, size_t bytes, void** ptr) override {
        return inner->alloc_device(dev, bytes, ptr);
    }
    sm::BackendError free_device(void* ptr) override { return inner->free_device(ptr); }
    sm::BackendError alloc_host(size_t bytes, bool pinned, void** ptr) override {
        return inner->alloc_host(bytes, pinned, ptr);
    }
    sm::BackendError free_host(void* ptr) override { return inner->free_host(ptr); }
    sm::BackendError register_host(void* ptr, size_t bytes) override { return inner->register_host(ptr, bytes); }
    sm::BackendError unregister_host(void* ptr) override { return inner->unregister_host(ptr); }
    sm::BackendError mem_get_info(int dev, size_t* f, size_t* t) override {
        return inner->mem_get_info(dev, f, t);
    }
    sm::BackendError vmm_supported(int dev, bool* s) override { return inner->vmm_supported(dev, s); }
    sm::BackendError vmm_granularity(int dev, size_t* g) override { return inner->vmm_granularity(dev, g); }
    sm::BackendError vmm_reserve(int dev, size_t bytes, size_t alignment, void** ptr) override {
        if (++n_reserve == fail_reserve) {
            if (ptr != nullptr) *ptr = nullptr;
            return sm::BackendError::out_of_memory;
        }
        return inner->vmm_reserve(dev, bytes, alignment, ptr);
    }
    sm::BackendError vmm_addr_free(void* ptr, size_t bytes) override { return inner->vmm_addr_free(ptr, bytes); }
    sm::BackendError vmm_create(int dev, size_t bytes, uint64_t* handle) override {
        if (++n_create == fail_create) {
            if (handle != nullptr) *handle = 0;
            return sm::BackendError::out_of_memory;
        }
        return inner->vmm_create(dev, bytes, handle);
    }
    sm::BackendError vmm_release(uint64_t handle) override { return inner->vmm_release(handle); }
    sm::BackendError vmm_map(int dev, void* ptr, size_t bytes, uint64_t handle) override {
        if (++n_map == fail_map) return sm::BackendError::unknown;
        return inner->vmm_map(dev, ptr, bytes, handle);
    }
    sm::BackendError vmm_unmap(int dev, void* ptr, size_t bytes) override { return inner->vmm_unmap(dev, ptr, bytes); }
    sm::BackendError vmm_set_access(int dev, void* base, size_t off, size_t bytes) override {
        if (++n_access == fail_access) return sm::BackendError::unknown;
        return inner->vmm_set_access(dev, base, off, bytes);
    }
    const char* name() const override { return inner->name(); }
};

// the granule's host bytes behind a mapped VA (the fake's resolve: what cudaMemset wrote through).  Each
// granule is its own chunk on the fake, so a run's bytes are resolved a granule at a time, never from its base.
static const unsigned char* host_of(const void* va) {
    return static_cast<const unsigned char*>(gf::vmm_resolve(va));
}

static bool run_zeroed(const uint8_t* base, size_t bytes, size_t gran) {
    for (size_t off = 0; off < bytes; off += gran) {
        const unsigned char* hg = host_of(base + off);
        if (hg == nullptr) return false;
        for (size_t i = 0; i < gran; ++i)
            if (hg[i] != 0) return false;
    }
    return true;
}

static bool run_dirty(const uint8_t* base, size_t bytes, size_t gran, unsigned char byte) {
    for (size_t off = 0; off < bytes; off += gran) {
        unsigned char* hg = const_cast<unsigned char*>(host_of(base + off));
        if (hg == nullptr) return false;
        std::memset(hg, byte, gran);
    }
    return true;
}

// The Ledger's per-conversation row: the bytes one (owner, conv) holds on one device (the table's owner rows
// carry their device; kNoDevice matches any).  Item 9's conversation-owned K/V reads back through here.
static uint64_t conv_bytes(const sm::Table& t, sm::Owner owner, sm::ConvId conv, int dev) {
    uint64_t n = 0;
    for (const auto& v : t.views)
        for (const auto& r : v.owners)
            if (r.owner == owner && r.conv == conv && (dev < 0 || r.dev == dev || r.dev == sm::kNoDevice))
                n += r.current;
    return n;
}

int main() {
    // ---- the shape: one 64 MiB card, the fake's 2 MiB VMM granule (32 granules of room)
    gf::Config c;
    c.vram_bytes = 64 * M;
    c.device_count = 1;
    gf::configure(c);
    std::unique_ptr<sm::Backend> real(sm::make_cuda_backend());

    // ---- init: the refusals first (a null backend, a backend without the family)
    {
        el::Pool p;
        check(!p.init({0}, 1, nullptr), "init refuses without a backend");
    }
    {
        el::Pool p;
        BareBackend bare;
        check(!p.init({0}, 1, &bare), "init refuses a backend without the family (the additive default)");
    }
    {
        el::Pool p;
        check(p.init({0}, 2, real.get()), "init: the fake offers virtual memory");
        check(p.gran == 2 * M, "the granule is the fake's 2 MiB");
        check(p.idle.size() == 1 && p.made[0] == 0 && p.taken_in[0] == 0, "init lays the books out");
    }

    // ---- the happy path: fill, add, can, grow (mapped, granted, zeroed), grow past the pool, release
    {
        el::Pool pool;
        check(pool.init({0}, 2, real.get()), "init");
        const size_t G = pool.gran;
        check(pool.fill(0, 8 * M), "fill makes 4 granules");
        check(pool.made[0] == 4 && pool.idle[0].size() == 4, "the granules stand idle");
        // conversation 0: one buffer of 2048 rows of 4096 B, one row a position - an 8 MiB reservation, 4 granules
        uint8_t* ckv0 = pool.add(0, 0, 4096, 1, 2048);
        check(ckv0 != nullptr, "add reserves the conversation's rows");
        check(pool.seqs[0].b.size() == 1 && pool.seqs[0].b[0].cap == 8 * M, "the reservation is the rounded capacity");
        check(pool.lack(0, 0, 2048) == 4, "the buffer lacks its 4 granules");
        check(pool.can(0, 2048), "the idle granules cover it");
        size_t added = 0;
        check(pool.grow(0, 2048, added), "grow backs the buffer");
        check(added == 8 * M, "the grow added the run");
        check(pool.held(0) == 8 * M && pool.seqs[0].tokens == 2048, "the conversation holds its 4 granules");
        check(pool.idle[0].empty(), "the free list is empty");
        check(pool.audit().empty(), "the books agree");
        check(host_of(ckv0) != nullptr, "the reservation's VA resolves to the fake's chunk");
        check(run_zeroed(ckv0, 8 * M, G), "the fresh granules are zeroed");
        // dirty them, give them back, and grow again: the re-map zeros what was there before
        check(run_dirty(ckv0, 8 * M, G, 0xAB), "the run's granules are dirtied");
        check(pool.release(0) == 8 * M, "release gives every granule back");
        check(pool.seqs[0].tokens == 0 && pool.held(0) == 0 && pool.idle[0].size() == 4, "the books follow");
        check(pool.audit().empty(), "the books still agree");
        added = 0;
        check(pool.grow(0, 2048, added), "grow re-maps the released granules");
        check(run_zeroed(ckv0, 8 * M, G), "the re-mapped granules are zeroed again");
        // past the pool: a second conversation's buffer the free list cannot cover refuses before it maps
        uint8_t* ckv1 = pool.add(1, 0, 4096, 1, 2048);
        check(ckv1 != nullptr && !pool.can(1, 2048), "the second buffer lacks granules the pool has not");
        added = 0;
        check(!pool.grow(1, 2048, added), "grow refuses what the pool cannot back");
        check(added == 0 && pool.held(1) == 0, "nothing was mapped");
        check(pool.fill(0, 8 * M), "fill makes the shortfall");
        added = 0;
        check(pool.grow(1, 2048, added), "grow backs it once the pool has the granules");
        check(pool.audit().empty(), "the books agree with two conversations");
    }

    // ---- item 9: conversation-owned K/V - the Ledger charges each conversation's backed granules under its
    // kv tag, reserves its whole-context VA, and un-charges what release gives back.  A fresh Ledger (the pool
    // makes the VMM calls through the backend and records them here; observe-only, as the route is).
    {
        gf::configure(c);
        sm::Ledger ledger(*real);   // reserve / note_alloc / note_free / release are pure accounting here
        el::Pool pool;
        check(pool.init({0}, 2, real.get(), &ledger), "init seats the ledger");
        check(pool.fill(0, 8 * M), "fill");
        // conversation 0: an 8 MiB reservation (2048 rows of 4096 B), slot 0 -> conv 1 (kNoConv is 0)
        check(pool.add(0, 0, 4096, 1, 2048) != nullptr, "add");
        check(ledger.reserved(sm::Where::device, 0) == 8 * M, "the ledger reserves the conversation's whole-context VA");
        check(conv_bytes(ledger.table(), sm::Owner::kv, 1, 0) == 0, "nothing charged before it is backed");
        size_t added = 0;
        check(pool.grow(0, 2048, added), "grow backs the 4 granules");
        check(ledger.bytes(sm::Owner::kv, 0) == 8 * M, "the backed granules are charged to the kv owner");
        check(conv_bytes(ledger.table(), sm::Owner::kv, 1, 0) == 8 * M, "and to conversation 0's own row (conv 1)");
        check(ledger.backed(sm::Where::device, 0) == 8 * M, "the view's backed bytes follow");
        check(pool.release(0) == 8 * M, "release gives the granules back");
        check(ledger.bytes(sm::Owner::kv, 0) == 0, "release un-charges the kv owner");
        check(conv_bytes(ledger.table(), sm::Owner::kv, 1, 0) == 0, "and the conversation's row");
        check(ledger.reserved(sm::Where::device, 0) == 8 * M, "the reservation stands through release");
        // a second conversation charges its own row beside the first's
        check(pool.add(1, 0, 4096, 1, 2048) != nullptr, "add conversation 1");
        check(pool.fill(0, 8 * M), "fill the shortfall");
        added = 0;
        check(pool.grow(1, 2048, added), "grow conversation 1");
        check(conv_bytes(ledger.table(), sm::Owner::kv, 2, 0) == 8 * M, "conversation 1 charges under conv 2");
        check(conv_bytes(ledger.table(), sm::Owner::kv, 1, 0) == 0, "conversation 0's row is empty after its release");
        check(ledger.bytes(sm::Owner::kv, 0) == 8 * M, "the kv owner holds the one backed conversation");
    }

    // ---- item 9: a rolled-back grow charges nothing - the Ledger's backed bytes follow what is really mapped
    {
        gf::configure(c);
        sm::Ledger ledger(*real);
        std::unique_ptr<FlakyBackend> flaky(new FlakyBackend(real.get()));
        el::Pool pool;
        check(pool.init({0}, 1, flaky.get(), &ledger), "init over the flaky backend with the ledger");
        check(pool.fill(0, 8 * M), "fill");
        check(pool.add(0, 0, 4096, 1, 2048) != nullptr, "add");
        size_t added = 0;
        flaky->fail_map = 3;
        check(!pool.grow(0, 2048, added), "grow refuses when a map fails mid-run");
        check(ledger.bytes(sm::Owner::kv, 0) == 0, "the rolled-back run charges nothing");
        check(conv_bytes(ledger.table(), sm::Owner::kv, 1, 0) == 0, "and the conversation's row stays empty");
        flaky->fail_map = 0;
        added = 0;
        check(pool.grow(0, 2048, added), "the next grow backs the run");
        check(ledger.bytes(sm::Owner::kv, 0) == 8 * M, "and charges it once");
    }

    // ---- a pool with no ledger (null) tags nothing and runs exactly as before item 9
    {
        gf::configure(c);
        el::Pool pool;
        check(pool.init({0}, 1, real.get()), "init without a ledger");
        check(pool.fill(0, 8 * M) && pool.add(0, 0, 4096, 1, 2048) != nullptr, "fill + add");
        size_t added = 0;
        check(pool.grow(0, 2048, added), "grow");
        check(pool.held(0) == 8 * M && pool.audit().empty(), "the pool's own books stand, untagged");
        check(pool.release(0) == 8 * M, "release");
    }

    // ---- grow's rollback: a failing map or grant leaves the run all or nothing, its granules back in the list
    {
        gf::configure(c);   // a fresh fake (the flaky backend below draws its own granules)
        std::unique_ptr<FlakyBackend> flaky(new FlakyBackend(real.get()));
        el::Pool pool;
        check(pool.init({0}, 1, flaky.get()), "init over the flaky backend");
        check(pool.fill(0, 8 * M), "fill");
        check(pool.add(0, 0, 4096, 1, 2048) != nullptr, "add");
        size_t added = 0;
        flaky->fail_map = 3;   // the third granule's map refuses
        check(!pool.grow(0, 2048, added), "grow refuses when a map fails mid-run");
        check(pool.held(0) == 0 && pool.idle[0].size() == 4, "the run rolled back: its granules are back");
        check(pool.audit().empty(), "the books agree after the rollback");
        flaky->fail_map = 0;
        flaky->fail_access = 1;   // the grant refuses
        added = 0;
        check(!pool.grow(0, 2048, added), "grow refuses when the grant fails");
        check(pool.held(0) == 0 && pool.idle[0].size() == 4, "the run rolled back: no mapped-but-ungranted row");
        check(pool.audit().empty(), "the books agree after the grant rollback");
        flaky->fail_access = 0;
        added = 0;
        check(pool.grow(0, 2048, added), "the next grow backs the whole run");
        check(pool.held(0) == 8 * M && pool.audit().empty(), "and the books agree");
    }

    // ---- add's and fill's refusals
    {
        gf::configure(c);
        std::unique_ptr<FlakyBackend> flaky(new FlakyBackend(real.get()));
        el::Pool pool;
        check(pool.init({0}, 1, flaky.get()), "init");
        flaky->fail_reserve = 1;   // the reservation refuses
        check(pool.add(0, 0, 4096, 1, 64) == nullptr, "add refuses when the reservation fails");
        flaky->fail_reserve = 0;
        flaky->fail_create = 2;   // the second granule's create refuses
        check(!pool.fill(0, 8 * M), "fill refuses when a create fails");
        check(pool.made[0] == 1 && pool.idle[0].size() == 1, "the granules made before the refusal stand");
        check(pool.audit().empty(), "the books agree");
        flaky->fail_create = 0;
        check(pool.fill(0, 6 * M), "fill completes on the next call");
        check(pool.made[0] == 4 && pool.audit().empty(), "the pool holds its 4 granules");
    }

    // ---- the tail (DS4_ELASTIC_TAKE): alloc, give, take back - the bytes as they were left
    {
        gf::configure(c);
        std::unique_ptr<FlakyBackend> flaky(new FlakyBackend(real.get()));
        el::Pool pool;
        check(pool.init({0}, 1, flaky.get()), "init");
        check(pool.fill(0, 2 * M), "fill one granule for the take-back");
        uint8_t* tail = pool.tail_alloc(0, 4 * M);
        check(tail != nullptr, "tail_alloc backs and zeroes the tail");
        check(pool.tails[0].h.size() == 2 && pool.taken_in[0] == 0, "the tail holds its 2 granules");
        check(run_zeroed(tail, 4 * M, pool.gran), "the tail is zeroed");
        check(run_dirty(tail + 2 * M, 2 * M, pool.gran, 0xCD), "the tail's second granule is dirtied");
        check(pool.tail_give(0, 1), "the tail's second granule goes to the pool");
        check(pool.taken_in[0] == 1 && pool.idle[0].size() == 2 && pool.tails[0].h[1] == 0, "the books follow");
        check(pool.audit().empty(), "the books agree");
        check(pool.tail_take_back(0, 1), "the granule comes back");
        check(pool.taken_in[0] == 0 && pool.idle[0].size() == 1 && pool.tails[0].h[1] != 0, "the books follow back");
        check(pool.audit().empty(), "the books agree");
        bool kept = true;
        for (size_t i = 0; i < 2 * M; ++i) kept = kept && host_of(tail + 2 * M)[i] == 0xCD;
        check(kept, "the given granule's bytes were kept as they were left");
        // the refusals: a failing create mid-tail and a failing grant leave nothing mapped
        std::unique_ptr<FlakyBackend> flaky2(new FlakyBackend(real.get()));
        el::Pool pool2;
        check(pool2.init({0}, 1, flaky2.get()), "init");
        flaky2->fail_create = 2;
        check(pool2.tail_alloc(0, 4 * M) == nullptr, "tail_alloc refuses when a create fails");
        check(pool2.audit().empty(), "the books agree after the refusal");
        std::unique_ptr<FlakyBackend> flaky3(new FlakyBackend(real.get()));
        el::Pool pool3;
        check(pool3.init({0}, 1, flaky3.get()), "init");
        flaky3->fail_access = 1;
        check(pool3.tail_alloc(0, 4 * M) == nullptr, "tail_alloc refuses when the grant fails");
        check(pool3.tails[0].h.size() == 2 && pool3.tails[0].h[0] == 0 && pool3.tails[0].h[1] == 0,
              "the failed tail's handles are released");
        check(pool3.audit().empty(), "the books agree after the grant refusal");
    }

    // ---- audit names a disagreement (a granule counted in two places)
    {
        gf::configure(c);
        el::Pool pool;
        check(pool.init({0}, 1, real.get()), "init");
        check(pool.fill(0, 2 * M) && pool.add(0, 0, 4096, 1, 512) != nullptr, "fill + add");
        size_t added = 0;
        check(pool.grow(0, 512, added), "grow");
        const uint64_t held_handle = pool.seqs[0].b[0].h[0];
        pool.idle[0].push_back(held_handle);   // (the same granule now in the free list and a buffer)
        check(!pool.audit().empty(), "audit names the granule in two places");
        pool.idle[0].pop_back();   // (the books whole again for the destructor)
        check(pool.audit().empty(), "the books agree once it is out");
    }

    {
        gf::configure(c);
        el::Pool pool;
        check(pool.init({0}, 1, real.get()), "init");
        check(pool.fill(0, 8 * M), "fill");
        uint8_t* kv = pool.add(0, 0, 4096, 1, 2048);
        check(kv != nullptr, "add");
        check(pool.seqs[0].b.size() == 1 && pool.seqs[0].b[0].va == (uintptr_t) kv, "the record holds the reserved VA");
        size_t added = 0;
        check(pool.grow(0, 2048, added), "grow");
        check(pool.seqs[0].b[0].va == (uintptr_t) kv, "grow keeps the VA");
        check(pool.release(0) == 8 * M, "release");
        check(pool.seqs[0].b[0].va == (uintptr_t) kv, "release keeps the VA");
        added = 0;
        check(pool.grow(0, 2048, added), "grow again");
        check(pool.seqs[0].b[0].va == (uintptr_t) kv, "regrow keeps the VA");
    }
    {
        gf::configure(c);
        el::Pool pool;
        check(pool.init({0}, 1, real.get()), "init");
        check(pool.fill(0, 2 * M), "fill");
        uint8_t* tail = pool.tail_alloc(0, 4 * M);
        check(tail != nullptr, "tail_alloc");
        check(pool.tails.size() == 1 && pool.tails[0].va == (uintptr_t) tail, "the record holds the tail VA");
        check(pool.tail_give(0, 1), "tail_give");
        check(pool.tails[0].va == (uintptr_t) tail, "tail_give keeps the VA");
        check(pool.tail_take_back(0, 1), "tail_take_back");
        check(pool.tails[0].va == (uintptr_t) tail, "tail_take_back keeps the VA");
    }

    std::printf("ds4_elastic_pool_test: %d checks OK\n", checks);
    return 0;
}