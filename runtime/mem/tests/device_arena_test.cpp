// runtime/mem/tests/device_arena_test.cpp - the DeviceArena's CPU unit test (PLAN-rt-device-arena
// item 4; ref/ARCH-saguaro.md 5.5's rows-as-views, 2.3's quiet points, 5.1's Ledger; SPEC MEM-1,
// MEM-6, MEM-7, MEM-9; ref/DECISIONS.md D-025).
//
// The whole arena runs against gpu::fake - no GPU, no CUDA toolkit, no engine (the host_arena_test /
// gpu_fake_binding_selftest_test pattern).  Two things make this more than a bookkeeping test:
//
//   * the ops are the REAL backends (runtime/mem/src/device_arena_backend.cpp) compiled against the
//     fake's compat shim, so the driver's entry-point resolution, the granule's map / access / unmap /
//     release and the pool's cudaMalloc / cudaFree are the code the card would run.  gpu::fake answers
//     the VMM-support attribute with 1 and its cuMem* names are capacity-accounted, so the fake IS the
//     card here.
//   * every write and read goes THROUGH the arena's addresses with the fake's memcpy, which resolves a
//     device address only where a granule is actually mapped - so "backed" is proved by the bytes, not
//     by a counter.
//
// What is pinned here, per the plan's item 4:
//   grow              ensure_ahead / ensure back granules and charge them to the Ledger;
//   shrink            give_back unmaps and un-charges, and refuses a range with live data in it;
//   reuse             the space given back is re-taken at the same address, and the fresh granule is
//                     zeroed (a reader of a position never written reads zero, granule_arena's rule);
//   addresses stay    a live allocation's address never moves across a neighbour's give-back and
//                     re-back, and its bytes survive it;
//   fragmentation     10K random grow / release: every one fits, no two live slots overlap, and at the
//                     end the free list is one block again (first fit + coalescing);
//   refusal + give-way a grow the card refuses asks the Broker for the whole shortfall and lands, with
//                     MEM-7's one mem.give line; a grow nothing can cover ends with false and never
//                     throws;
//   release during a step  the release waits for the fence: nothing is freed on the step's thread, the
//                     granule cannot be given back while the release waits, and it runs off the step;
//   accounting        the Ledger's backed figure IS what is backed, at every point and after the end;
//   the pointer table a backend with no virtual memory takes the pool's shape and the caller asks for
//                     the current address per step (D-025).
#include "saguaro/mem/device_arena.hpp"

#include "gpu_fake.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

using namespace saguaro::mem;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

constexpr size_t KIB = 1024;
constexpr size_t MIB = 1ull << 20;
constexpr size_t GRAN = 64 * KIB;   // the tests' granule (the card's is 2 MiB; the fake's is configurable)

// The fake's shape: one card, VMM on, a small granule so the ranges stay small.  configure() resets
// every counter and every allocation, so each section starts from a known card.
maya::gpu::fake::Config fake_cfg() {
    maya::gpu::fake::Config c;
    c.device_count = 1;
    c.vram_bytes = 1ull << 30;
    c.vmm_granularity = GRAN;
    return c;
}

// The Ledger's backend is never touched by note_alloc / note_free (observe-only accounting) and the
// arena never routes an allocation through the Ledger either - its only path to memory is the injected
// ops - so a backend that refuses everything satisfies the constructor and proves MEM-1's rule.
class RejectBackend : public Backend {
public:
    BackendError alloc_device(int, size_t, void** p) override { *p = nullptr; return BackendError::unsupported; }
    BackendError free_device(void*) override { return BackendError::unsupported; }
    BackendError alloc_host(size_t, bool, void** p) override { *p = nullptr; return BackendError::unsupported; }
    BackendError free_host(void*) override { return BackendError::unsupported; }
    BackendError register_host(void*, size_t) override { return BackendError::unsupported; }
    BackendError unregister_host(void*) override { return BackendError::unsupported; }
    BackendError mem_get_info(int, size_t* f, size_t* t) override { *f = 0; *t = 0; return BackendError::unsupported; }
    const char* name() const override { return "reject"; }
};

// The give-way's holder for the refusal test: rank 7 (the compiled table's expert VRAM cache row,
// evictable.hpp:33's kBrokerLastRank), giving up to its floor per ask.  A give of 0 is the cache at
// its floor, which is what stops the relief loop (vmm_grow.hpp:49-50).
class Giver : public Evictable {
public:
    explicit Giver(size_t floor_bytes) : left_(floor_bytes) {}
    Owner owner() const override { return Owner::experts; }
    GiveRank rank() const override { return 7; }
    size_t releasable(Where, int) const override { return left_; }
    double cost_per_byte() const override { return 1.0; }
    size_t release(Where, int, size_t want, QuietPoint) override {
        const size_t got = want < left_ ? want : left_;
        left_ -= got;
        given_ += got;
        return got;
    }
    size_t given_ = 0;

private:
    size_t left_;
};

// The give-way's holder that reaches BACK into the arena it serves: the expert VRAM cache's rank-7
// release frees the cache's slots, and those slots are sub-allocations of the arena - so the Broker's
// walk calls the arena again while the arena is asking it.  That is why the ask runs outside the
// arena's mutex (a non-recursive one would deadlock on that round trip), and this holder is what pins
// it: without the rule the test hangs and ctest's timeout fails it.
class ReentrantGiver : public Evictable {
public:
    ReentrantGiver(DeviceArena* arena, uint64_t id) : arena_(arena), id_(id) {}
    Owner owner() const override { return Owner::experts; }
    GiveRank rank() const override { return 7; }
    size_t releasable(Where, int) const override { return 1; }
    double cost_per_byte() const override { return 1.0; }
    size_t release(Where, int, size_t want, QuietPoint) override {
        if (arena_->release(id_)) ++freed_;
        return want;
    }
    int freed_ = 0;

private:
    DeviceArena* arena_;
    uint64_t id_;
};

Tag kv_tag(ConvId conv) {
    Tag t;
    t.owner = Owner::kv;
    t.conv = conv;
    t.dev = 0;
    t.node = kNoNode;
    return t;
}

// Write `value` through a device address (the fake resolves it only where a granule is mapped) and
// read it back; both directions go through the arena's own pointer.
bool write_device(void* at, uint8_t value, size_t bytes) {
    std::vector<uint8_t> src(bytes, value);
    return maya::gpu::fake::memcpy_sync(at, src.data(), bytes, 1) == maya::gpu::fake::kSuccess;
}
bool read_device(void* at, uint8_t* out, size_t bytes) {
    return maya::gpu::fake::memcpy_sync(out, at, bytes, 2) == maya::gpu::fake::kSuccess;
}

}  // namespace

int main() {
    // ---- the shipped defaults ------------------------------------------------------------------------
    {
        DeviceArenaConfig d;
        check(d.granule_bytes == kDeviceArenaGranuleBytes && kDeviceArenaGranuleBytes == (2ull << 20),
              "the default granule is 2 MiB (the cards' VMM chunk, vmm.cpp:330-332)");
        check(d.alignment == 256, "the sub-allocation's alignment is maya DeviceArena's 256 (device.hpp:67)");
    }

    // ---- grow: a reserve backs nothing, an ensure_ahead backs granules and charges them ---------------
    {
        maya::gpu::fake::configure(fake_cfg());
        RejectBackend backend;
        Ledger ledger(backend);
        DeviceArenaOps ops = make_vmm_ops(0);
        check(ops.granularity(0) == GRAN, "the backend answers the card's granularity (the fake's VMM)");
        check(std::string(device_arena_reason(0)).size() > 0, "and the load's one line has a reason");
        DeviceArenaConfig cfg;
        cfg.granule_bytes = GRAN;
        DeviceArena arena(&ledger, ops, cfg);
        std::string err;
        check(arena.reserve(4 * MIB, 0, kv_tag(7), &err), "reserve: the address range is taken");
        check(arena.shape() == DeviceArenaShape::vmm, "the shape is vmm where the card has virtual memory");
        check(arena.reserved_bytes() == 4 * MIB, "the range is 4 MiB");
        check(arena.granule_count() == 4 * MIB / GRAN, "divided into granules");
        check(arena.backed_bytes() == 0, "a reserve backs nothing (granule_arena.hpp:68-70)");
        check(ledger.backed(Where::device, 0) == 0, "and the Ledger counts nothing");
        check(arena.ensure_ahead(MIB, 7, &err), "ensure_ahead backs the first MiB");
        check(arena.backed_bytes() == MIB, "one MiB is backed");
        check(arena.backed_granule_count() == MIB / GRAN, "one granule per 64 KiB");
        check(ledger.backed(Where::device, 0) == arena.backed_bytes(),
              "the Ledger's backed figure IS what is backed (MEM-1)");
        check(ledger.bytes(Owner::kv, Where::device, 0) == MIB, "charged to the claim's owner");
        check(ledger.reserved(Where::device, 0) == 0, "and nothing is reserved: a note is not a reservation");

        // the bytes are really there: a write through the address lands and reads back
        ArenaSlot s = arena.alloc(4 * KIB);
        check(s.id != kNoArenaSlot, "a sub-allocation comes out of the backed room");
        check(s.off == 0 && s.bytes == 4 * KIB, "at the front of the range, aligned");
        check(s.ptr == arena.address_of(s.id), "the address alloc hands out is the one address_of answers");
        check(write_device(s.ptr, 0xA5, 4 * KIB), "the granule is mapped: a write through it lands");
        uint8_t back[4 * KIB] = {0};
        check(read_device(s.ptr, back, 4 * KIB), "and reads back");
        bool all = true;
        for (size_t i = 0; i < sizeof back; ++i) all = all && back[i] == 0xA5;
        check(all, "byte for byte");
    }

    // ---- shrink: give_back unmaps and un-charges, and refuses a range with live data in it ------------
    {
        maya::gpu::fake::configure(fake_cfg());
        RejectBackend backend;
        Ledger ledger(backend);
        DeviceArena arena(&ledger, make_vmm_ops(0), DeviceArenaConfig{});
        std::string err;
        check(arena.reserve(4 * MIB, 0, kv_tag(7), &err), "reserve");
        check(arena.ensure(0, 4 * MIB, 7, &err), "the whole range is backed");
        check(ledger.backed(Where::device, 0) == 4 * MIB, "and counted");
        ArenaSlot live = arena.alloc(4 * KIB);   // at offset 0, inside the first granule
        check(!arena.give_back(0, MIB, &err), "a range with live data in it is refused");
        check(std::string(err).find("live data") != std::string::npos, "and says why");
        check(arena.backed_bytes() == 4 * MIB, "nothing was given back");
        check(arena.release(live.id), "the live sub-allocation is released");
        check(arena.give_back(0, MIB, &err), "and the range is then given back");
        check(arena.backed_bytes() == 3 * MIB, "three MiB stand");
        check(ledger.backed(Where::device, 0) == arena.backed_bytes(), "the Ledger follows (accounting = backed)");
        check(arena.backed_granule_count() == 3 * MIB / GRAN, "granule by granule");
    }

    // ---- reuse: the space given back is re-taken at the same address, and the fresh granule is zeroed -
    {
        maya::gpu::fake::configure(fake_cfg());
        RejectBackend backend;
        Ledger ledger(backend);
        DeviceArena arena(&ledger, make_vmm_ops(0), DeviceArenaConfig{});
        std::string err;
        check(arena.reserve(2 * MIB, 0, kv_tag(7), &err), "reserve");
        check(arena.ensure(0, MIB, 7, &err), "the first MiB is backed");
        ArenaSlot first = arena.alloc(64 * KIB);
        check(write_device(first.ptr, 0x5C, 64 * KIB), "written");
        check(arena.release(first.id), "given back");
        check(arena.give_back(0, MIB, &err), "the granule is given back");
        check(arena.ensure(0, MIB, 7, &err), "and taken again");
        ArenaSlot second = arena.alloc(64 * KIB);
        check(second.ptr == first.ptr, "the space is reused at the same address (granule_arena.hpp:142-143)");
        uint8_t back[64 * KIB] = {0};
        check(read_device(second.ptr, back, sizeof back), "the fresh granule reads");
        bool zeroed = true;
        for (size_t i = 0; i < sizeof back; ++i) zeroed = zeroed && back[i] == 0;
        check(zeroed, "and is zeroed: a position never written reads zero, not the last conversation's bytes");
    }

    // ---- addresses stay: a live allocation's address never moves, and its bytes survive a neighbour ---
    {
        maya::gpu::fake::configure(fake_cfg());
        RejectBackend backend;
        Ledger ledger(backend);
        DeviceArena arena(&ledger, make_vmm_ops(0), DeviceArenaConfig{});
        std::string err;
        check(arena.reserve(4 * MIB, 0, kv_tag(7), &err), "reserve");
        check(arena.ensure(0, 2 * MIB, 7, &err), "two MiB are backed");
        ArenaSlot a = arena.alloc(MIB);   // granules 0..15
        ArenaSlot b = arena.alloc(MIB);   // granules 16..31
        check(a.ptr != b.ptr, "two live sub-allocations get two addresses");
        check(write_device(a.ptr, 0x11, MIB), "a is written");
        check(write_device(b.ptr, 0x22, MIB), "b is written");
        check(arena.release(b.id), "b is given back");
        check(arena.give_back(2 * MIB, MIB, &err), "b's MiB is given back");
        check(arena.give_back(3 * MIB, MIB, &err), "and the MiB past it");
        check(arena.address_of(a.id) == a.ptr, "a's address never moved");
        check(arena.ensure(2 * MIB, 2 * MIB, 7, &err), "the two MiB are taken again");
        check(arena.address_of(a.id) == a.ptr, "and a's address still never moved (vmm.hpp:2-4)");
        uint8_t back[MIB] = {0};
        check(read_device(a.ptr, back, MIB), "a reads");
        bool intact = true;
        for (size_t i = 0; i < sizeof back; ++i) intact = intact && back[i] == 0x11;
        check(intact, "a's bytes survived the neighbour's give-back and re-back");
        // the pointer table's per-step ask answers the same figure while the block stands
        check(arena.address_of(a.id) == a.ptr, "the per-step ask answers the same address");
        check(arena.address_of(a.id + 999999) == nullptr, "an id the arena does not hold has no address");
    }

    // ---- fragmentation: 10K random grow / release ----------------------------------------------------
    {
        maya::gpu::fake::configure(fake_cfg());
        RejectBackend backend;
        Ledger ledger(backend);
        DeviceArena arena(&ledger, make_vmm_ops(0), DeviceArenaConfig{});
        std::string err;
        const size_t range = 32 * MIB;   // 512 granules of 64 KiB: room enough that a fit always exists
        check(arena.reserve(range, 0, kv_tag(7), &err), "reserve");
        check(arena.ensure(0, range, 7, &err), "the whole range is backed up front");
        // A tiny deterministic generator: the test must not depend on the standard library's seeds.
        uint64_t state = 0x9E3779B97F4A7C15ull;
        auto rnd = [&state]() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            return state;
        };
        std::vector<ArenaSlot> live;
        size_t live_bytes = 0;
        int grown = 0;
        int shrunk = 0;
        for (int i = 0; i < 10000; ++i) {
            const bool want_grow = live.empty() || (live.size() < 64 && (rnd() & 1) != 0);
            if (want_grow) {
                const size_t n = 4 * KIB + (rnd() % (256 * KIB));
                // The live total stays under half the range, so a fit always EXISTS: what the run asks
                // is that the free list stays usable (first fit + coalescing), not that the card has
                // room it does not have.
                if (live_bytes + n > range / 2) {
                    check(!live.empty(), "the run always has something to release");
                    const size_t k = rnd() % live.size();
                    check(arena.release(live[k].id), "every release of the 10K random ones is accepted");
                    live_bytes -= live[k].bytes;
                    live.erase(live.begin() + static_cast<long>(k));
                    ++shrunk;
                    continue;
                }
                const ArenaSlot s = arena.alloc(n);
                check(s.id != kNoArenaSlot, "every grow of the 10K random ones fits (first fit + coalescing)");
                for (const ArenaSlot& o : live)
                    check(!(s.off < o.off + o.bytes && o.off < s.off + s.bytes),
                          "no two live sub-allocations overlap");
                live.push_back(s);
                live_bytes += s.bytes;
                ++grown;
            } else {
                const size_t k = rnd() % live.size();
                check(arena.release(live[k].id), "every release of the 10K random ones is accepted");
                live_bytes -= live[k].bytes;
                live.erase(live.begin() + static_cast<long>(k));
                ++shrunk;
            }
        }
        check(grown > 0 && shrunk > 0, "the run grew and shrank for real");
        for (const ArenaSlot& s : live) {
            check(arena.release(s.id), "and every one of them is given back at the end");
            live_bytes -= s.bytes;
        }
        // The free list is one block again: the whole backed range takes one sub-allocation.
        const ArenaSlot whole = arena.alloc(range);
        check(whole.id != kNoArenaSlot && whole.bytes == range,
              "the coalesced free list is one block over the whole range (no fragmentation left behind)");
        check(live_bytes == 0, "and nothing is live");
    }

    // ---- refusal + give-way: the card refuses, the Broker is asked, the grow lands --------------------
    {
        maya::gpu::fake::configure(fake_cfg());
        RejectBackend backend;
        Ledger ledger(backend);
        Giver giver(2 * MIB);   // the give-way's holder: rank 7, 2 MiB at its floor
        Broker broker([](Where, int) { return 0; });   // no free bytes: the table must give
        std::vector<std::string> lines;
        broker.set_log_sink([&lines](std::string_view line) { lines.push_back(std::string(line)); });
        broker.add(&giver);
        DeviceArena arena(&ledger, make_vmm_ops(0), DeviceArenaConfig{});
        arena.set_broker(&broker);
        std::string err;
        check(arena.reserve(2 * MIB, 0, kv_tag(7), &err), "reserve");
        maya::gpu::fake::fail_next_allocations(1);   // the card's next allocation refuses
        check(arena.ensure(0, MIB, 7, &err), "a grow the card refuses asks the Broker and lands");
        check(arena.relief_asks() == 1, "the ask happened exactly once");
        check(arena.relief_bytes_given() > 0, "and the table gave bytes back");
        check(arena.backed_bytes() == MIB, "the granule is backed");
        check(ledger.backed(Where::device, 0) == MIB, "and counted");
        check(!lines.empty() && lines[0].rfind("mem.give{", 0) == 0,
              "MEM-7's one log line per give (the broker's shape, broker.hpp:204-206)");
        check(giver.given_ > 0, "the evictable really gave");
    }

    // ---- a granule whose access could not be set is not backed (vmm.cpp:239-243's commit_run) ----------
    {
        maya::gpu::fake::configure(fake_cfg());
        RejectBackend backend;
        Ledger ledger(backend);
        DeviceArenaOps ops = make_vmm_ops(0);
        ops.access = [](void*, size_t) -> bool { return false; };   // the card refuses the access
        DeviceArena arena(&ledger, ops, DeviceArenaConfig{});
        std::string err;
        check(arena.reserve(MIB, 0, kv_tag(7), &err), "reserve");
        check(!arena.ensure(0, MIB, 7, &err), "a granule whose access was refused is not backed");
        check(arena.backed_bytes() == 0, "and nothing counts as backed");
        check(ledger.backed(Where::device, 0) == 0, "nor is anything counted");
        check(arena.alloc(4 * KIB).id == kNoArenaSlot, "so nothing is sub-allocatable");
    }

    // ---- what landed by a refused call stays landed (vmm.hpp:66-68; granule_arena.hpp:113-114) --------
    {
        maya::gpu::fake::configure(fake_cfg());
        RejectBackend backend;
        Ledger ledger(backend);
        DeviceArenaOps ops = make_vmm_ops(0);
        int calls = 0;
        const auto real_make = ops.make;
        ops.make = [real_make, &calls](int dev, size_t bytes) -> uint64_t {
            if (++calls == 17) return 0;   // the card refuses the 17th chunk of the run
            return real_make(dev, bytes);
        };
        DeviceArena arena(&ledger, ops, DeviceArenaConfig{});
        std::string err;
        check(arena.reserve(2 * MIB, 0, kv_tag(7), &err), "reserve");
        check(!arena.ensure(0, 2 * MIB, 7, &err), "the grow ends with false at the refusal");
        check(arena.backed_bytes() == MIB, "the 16 granules that landed stay landed");
        check(ledger.backed(Where::device, 0) == MIB, "and are counted");
        check(arena.alloc(MIB).id != kNoArenaSlot, "so the landed MiB is usable");
    }

    // ---- refusal with nothing to give: false, with numbers, and never a throw --------------------------
    {
        maya::gpu::fake::configure(fake_cfg());
        maya::gpu::fake::fail_allocations_at_least(1);   // every allocation refuses while the rule stands
        RejectBackend backend;
        Ledger ledger(backend);
        DeviceArena arena(&ledger, make_vmm_ops(0), DeviceArenaConfig{});
        std::string err;
        check(arena.reserve(MIB, 0, kv_tag(7), &err), "reserve");
        bool threw = false;
        bool ok = true;
        try {
            ok = arena.ensure(0, MIB, 7, &err);
        } catch (...) {
            threw = true;
        }
        check(!threw, "a grow that does not fit never throws (MEM-9: waiting is not refusing)");
        check(!ok, "and ends with false");
        check(err.find("give-way") != std::string::npos, "with the numbers and the give-way's answer in it");
        check(arena.backed_bytes() == 0, "nothing counts as backed");
        check(ledger.backed(Where::device, 0) == 0, "and the Ledger counts nothing");
        check(arena.alloc(4 * KIB).id == kNoArenaSlot, "and a sub-allocation of unbacked room is refused, not crashed");
    }

    // ---- the give-way reaches back into the arena: no deadlock on that round trip ---------------------
    {
        maya::gpu::fake::configure(fake_cfg());
        RejectBackend backend;
        Ledger ledger(backend);
        DeviceArena arena(&ledger, make_vmm_ops(0), DeviceArenaConfig{});
        std::string err;
        check(arena.reserve(4 * MIB, 0, kv_tag(7), &err), "reserve");
        check(arena.ensure(0, 2 * MIB, 7, &err), "two MiB are backed");
        const ArenaSlot held = arena.alloc(MIB);   // a slot of THIS arena, the give-way will free
        check(held.id != kNoArenaSlot, "the slot is live");
        ReentrantGiver giver(&arena, held.id);
        Broker broker([](Where, int) { return 0; });
        std::vector<std::string> lines;
        broker.set_log_sink([&lines](std::string_view line) { lines.push_back(std::string(line)); });
        broker.add(&giver);
        arena.set_broker(&broker);
        maya::gpu::fake::fail_next_allocations(1);   // the card's next allocation refuses
        check(arena.ensure(2 * MIB, MIB, 7, &err),
              "the grow that does not fit asks the give-way, which reaches back into this arena, and lands");
        check(giver.freed_ == 1, "the slot it released was really released");
        check(lines.size() == 1, "and MEM-7's one line was logged for it");
        check(!arena.release(held.id), "and releasing it a second time is refused: it is gone");
        check(arena.backed_bytes() == 3 * MIB, "three MiB stand");
        check(ledger.backed(Where::device, 0) == arena.backed_bytes(), "and the Ledger follows");
    }

    // ---- the relief's round cap: a card that keeps refusing is asked at most kVmmReliefRounds times ----
    {
        maya::gpu::fake::configure(fake_cfg());
        maya::gpu::fake::fail_allocations_at_least(1);   // every allocation refuses while the rule stands
        RejectBackend backend;
        Ledger ledger(backend);
        Giver giver(64 * MIB);   // the relief has plenty to give ...
        Broker broker([](Where, int) { return 0; });
        std::vector<std::string> lines;
        broker.set_log_sink([&lines](std::string_view line) { lines.push_back(std::string(line)); });
        broker.add(&giver);
        DeviceArena arena(&ledger, make_vmm_ops(0), DeviceArenaConfig{});
        arena.set_broker(&broker);
        std::string err;
        check(arena.reserve(MIB, 0, kv_tag(7), &err), "reserve");
        check(!arena.ensure(0, MIB, 7, &err), "... and the card still refuses, so the grow ends with false");
        // vmm_grow.hpp:44's kVmmReliefRounds: the ask repeats while the relief keeps handing back bytes
        // (round 9's "a card that gave 70 MiB and refused has more to give"), and 24 of them stop it.
        check(arena.relief_asks() == 24, "the relief is asked at most kVmmReliefRounds (24) times");
        check(giver.given_ > 0, "and it did keep giving - the cap, not the relief, ended the run");
        check(lines.size() == 24, "one mem.give line per give, and none lost");
        check(arena.backed_bytes() == 0, "nothing counts as backed");
    }

    // ---- release during a step: it waits for the fence; nothing is freed on the step's thread ---------
    {
        maya::gpu::fake::configure(fake_cfg());
        RejectBackend backend;
        Ledger ledger(backend);
        DeviceArena arena(&ledger, make_vmm_ops(0), DeviceArenaConfig{});
        std::string err;
        check(arena.reserve(2 * MIB, 0, kv_tag(7), &err), "reserve");
        check(arena.ensure(0, 2 * MIB, 7, &err), "the range is backed");
        const size_t backed = arena.backed_bytes();
        arena.step_begin();
        const ArenaSlot s = arena.alloc(64 * KIB);
        check(s.id != kNoArenaSlot, "a step may still sub-allocate (the growth check's compare)");
        check(arena.release(s.id), "the release is accepted while the step runs");
        check(arena.pending_releases() == 1, "and waits for the fence");
        check(arena.live_bytes() == s.bytes, "the bytes are still live: nothing was freed on the step's thread");
        check(arena.drain_releases() == 0, "draining during the step does nothing (the fence has not arrived)");
        check(arena.address_of(s.id) != nullptr, "the slot still stands");
        check(!arena.give_back(0, MIB, &err), "and its granule cannot be given back while the release waits");
        check(arena.backed_bytes() == backed, "the backing stands");
        check(ledger.backed(Where::device, 0) == backed, "and the Ledger still counts it");
        check(arena.step_end() == 1, "the fence arrives with one release waiting");
        check(arena.pending_releases() == 1, "still waiting to be run off the step");
        check(arena.drain_releases() == 1, "and it runs off the step's thread");
        check(arena.live_bytes() == 0, "the sub-allocation is gone");
        check(arena.give_back(0, MIB, &err), "and the granule can now be given back");
        check(arena.backed_bytes() == backed - MIB, "one MiB less");
        check(ledger.backed(Where::device, 0) == arena.backed_bytes(), "and the Ledger follows");
    }

    // ---- accounting = what is backed, at every point and after the end --------------------------------
    {
        maya::gpu::fake::configure(fake_cfg());
        RejectBackend backend;
        Ledger ledger(backend);
        {
            DeviceArena arena(&ledger, make_vmm_ops(0), DeviceArenaConfig{});
            std::string err;
            check(arena.reserve(4 * MIB, 0, kv_tag(7), &err), "reserve");
            for (size_t i = 0; i < 4 * MIB; i += MIB) {
                check(arena.ensure(i, MIB, 7, &err), "a MiB is backed");
                check(ledger.backed(Where::device, 0) == arena.backed_bytes(),
                      "the Ledger's backed figure is exactly what is backed, granule by granule");
                check(ledger.bytes(Owner::kv, Where::device, 0) == arena.backed_bytes(),
                      "and it is the claim's own bytes (MEM-6: charged once, to the conversation)");
            }
            const ArenaSlot s = arena.alloc(MIB);
            check(arena.live_bytes() == MIB, "a sub-allocation is live inside the backed room");
            check(ledger.backed(Where::device, 0) == arena.backed_bytes(),
                  "and makes no second note: it lies inside granules already counted");
            check(arena.release(s.id), "given back");
            check(arena.give_back(3 * MIB, MIB, &err), "and the last MiB is given back");
            check(ledger.backed(Where::device, 0) == arena.backed_bytes(), "the Ledger follows");
        }
        check(ledger.backed(Where::device, 0) == 0,
              "the arena's end gives every granule back, to the driver and to the Ledger alike");
        check(ledger.bytes(Owner::kv, Where::device, 0) == 0, "and the claim holds nothing");
    }

    // ---- the pointer table: a backend with no virtual memory (D-025; ARCH 5.5's third binding) --------
    {
        maya::gpu::fake::configure(fake_cfg());
        RejectBackend backend;
        Ledger ledger(backend);
        DeviceArenaOps ops = make_pool_ops(0);
        std::vector<std::string> notices;
        ops.log_once = [&notices](const std::string& m) { notices.push_back(m); };
        check(ops.granularity(0) == 0, "the pool's granularity is 0: this backend has no virtual memory");
        DeviceArenaConfig cfg;
        cfg.granule_bytes = MIB;   // the pool's block
        DeviceArena arena(&ledger, ops, cfg);
        std::string err;
        check(arena.reserve(4 * MIB, 0, kv_tag(7), &err), "reserve: no address is taken, only the range is booked");
        check(arena.shape() == DeviceArenaShape::pointer_table, "the shape is the pointer table");
        check(notices.size() == 1 && notices[0].find("pointer table") != std::string::npos,
              "and the one-shot notice says the pool runs on the pointer table (logged once)");
        check(arena.reserved_bytes() == 4 * MIB, "the range is booked");
        check(arena.alloc(64 * KIB).id == kNoArenaSlot, "nothing is sub-allocatable before a block is taken");
        check(arena.ensure(0, 2 * MIB, 7, &err), "ensure takes the pool's blocks");
        check(arena.backed_bytes() == 2 * MIB, "two blocks stand");
        check(ledger.backed(Where::device, 0) == 2 * MIB, "and the Ledger counts them");
        const ArenaSlot a = arena.alloc(64 * KIB);
        check(a.id != kNoArenaSlot, "the sub-allocation comes out of the block");
        void* p = arena.address_of(a.id);
        check(p != nullptr, "the caller asks for the current address and gets one");
        check(write_device(p, 0x77, 64 * KIB), "the block is real device memory: a write lands");
        uint8_t back[64 * KIB] = {0};
        check(read_device(p, back, sizeof back), "and reads back");
        bool ok = true;
        for (size_t i = 0; i < sizeof back; ++i) ok = ok && back[i] == 0x77;
        check(ok, "byte for byte");
        check(arena.address_of(a.id) == p, "and the address is stable while the slot lives");
        check(arena.release(a.id), "the sub-allocation is given back");
        check(arena.give_back(0, MIB, &err), "the block is given back");
        check(arena.backed_bytes() == MIB, "one block stands");
        check(arena.ensure(0, MIB, 7, &err), "and taken again");
        const ArenaSlot b = arena.alloc(64 * KIB);
        check(b.id != kNoArenaSlot && arena.address_of(b.id) != nullptr,
              "the re-taken block answers the per-step ask again");
        check(ledger.backed(Where::device, 0) == arena.backed_bytes(), "the Ledger follows");
    }

    // ---- the pointer table's one-block rule: a slot never crosses a block (REVIEW-RESULT's medium
    // finding - address_of answers the block behind the slot's FIRST granule, so a crossing slot's
    // address would run past that block's end) -------------------------------------------------------
    {
        maya::gpu::fake::configure(fake_cfg());
        RejectBackend backend;
        Ledger ledger(backend);
        DeviceArenaOps ops = make_pool_ops(0);
        DeviceArenaConfig cfg;
        cfg.granule_bytes = MIB;   // the pool's block
        DeviceArena arena(&ledger, ops, cfg);
        std::string err;
        check(arena.reserve(4 * MIB, 0, kv_tag(7), &err), "reserve");
        check(arena.ensure(0, 3 * MIB, 7, &err), "three blocks stand");
        check(arena.alloc(2 * MIB).id == kNoArenaSlot,
              "a slot larger than one block is refused: its address would run past the first block");
        // A free block whose front granule is too short: two 64 KiB slots at the front, the first given
        // back, and the next 1 MiB slot must stand at block 0's next WHOLE granule (offset 1 MiB), not
        // at 64 KiB - where it would cross into block 1.
        const ArenaSlot front = arena.alloc(64 * KIB);
        check(front.id != kNoArenaSlot && front.off == 0, "the first slot stands at the range's front");
        const ArenaSlot second = arena.alloc(64 * KIB);
        check(second.id != kNoArenaSlot && second.off == 64 * KIB, "and the second right behind it");
        check(arena.release(front.id), "the front slot is given back");
        const ArenaSlot whole = arena.alloc(MIB);
        check(whole.id != kNoArenaSlot, "the 1 MiB slot still fits (block 1 is whole)");
        check(whole.off == MIB,
              "and it stands at the block's first whole granule, not at the free block's 64 KiB front "
              "(the one-block rule places it, it does not cross)");
        check(whole.bytes == MIB, "at its whole size");
        void* p = arena.address_of(whole.id);
        check(p != nullptr, "the per-step ask answers an address");
        check(write_device(p, 0x31, MIB), "the slot is writable through that address");
        uint8_t back[MIB] = {0};
        check(read_device(p, back, sizeof back), "and readable");
        bool ok = true;
        for (size_t i = 0; i < sizeof back; ++i) ok = ok && back[i] == 0x31;
        check(ok, "byte for byte");
        check(arena.release(second.id) && arena.release(whole.id), "both slots are given back");
        check(arena.give_back(0, 3 * MIB, &err), "and the three blocks go");
        check(arena.backed_bytes() == 0, "nothing stands");
        check(ledger.backed(Where::device, 0) == 0, "and the Ledger follows");
    }

    // ---- make_device_arena_ops picks the shape the card has ------------------------------------------
    {
        maya::gpu::fake::configure(fake_cfg());
        RejectBackend backend;
        Ledger ledger(backend);
        DeviceArena arena(&ledger, make_device_arena_ops(0), DeviceArenaConfig{});
        std::string err;
        check(arena.reserve(MIB, 0, kv_tag(7), &err), "reserve");
        check(arena.shape() == DeviceArenaShape::vmm,
              "the fake card reports virtual memory, so the load's one choice is the VMM ops");
    }

    std::printf("device_arena_test: %d checks OK\n", checks);
    return 0;
}