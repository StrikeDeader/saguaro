// src/program/conv_chunks_test.cpp - the conversation-owned K/V registry's rule (PLAN-p3-conv-owned-kv item
// 3; ref/ARCH-saguaro.md 5.5; ref/SPEC-saguaro.md MEM-6, LIFE-I1, LIFE-I2, SCHED-3).  A fake window and a
// fake Ledger backend - no GPU, no CUDA, no engine (the vmm_grow_test / ledger_test pattern).
//
//   1. bind/unbind keeps the conversation's bytes charged ONCE to its Ledger row (MEM-6): own() charges, a
//      bind-unbind cycle neither re-charges nor un-charges;
//   2. a second slot cannot bind a conversation a slot already holds (SCHED-3: one row at a time); binding
//      the SAME slot again is a no-op true;
//   3. unbind frees nothing: the conversation keeps its handles and its charge, the window only unmapped;
//   4. a captured-pointer checksum survives a remap: the window's base is fixed, the conversation's chunks
//      keep their bytes across an unbind-rebind, so reading through the same base yields the same checksum;
//   5. a re-own that would drop the old handles is refused (REVIEW N4): the registry cannot free them, so
//      own() refuses before mutating when the caller takes no `out`;
//   6. a release that would drop the handles is refused (REVIEW N-R3-1): the registry cannot free them, so
//      release() refuses before mutating when the caller takes no `out` - the same refusal own() makes;
//   7. a re-own while a slot shows the conversation unbinds the slot first (REVIEW N-R5-1): the window never
//      keeps the old chunks mapped, the unbind unmaps exactly what bind mapped, and the N4 refusal still
//      stands before any unbind.
//
// Each block registers the slots it uses with its OWN window (the registry holds Window*, so a window must
// outlive every bind/unbind that touches it); each block leaves its conversations unbound.
#include "conv_chunks.hpp"

#include "saguaro/mem/backend.hpp"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <string>
#include <vector>

using namespace strata::program::conv_chunks;
using saguaro::mem::Backend;
using saguaro::mem::BackendError;
using saguaro::mem::ConvId;
using saguaro::mem::Ledger;
using saguaro::mem::Owner;
using saguaro::mem::OwnerRow;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

constexpr uint64_t G = 2ull << 20;   // the VMM chunk (2 MiB), as vmm_grow_test uses
constexpr ConvId kConvA = 7;
constexpr ConvId kConvB = 9;
constexpr int kDev = 0;
constexpr size_t kChunkBytes = 4096;   // the bytes each fake chunk holds (the checksum reads these)

// The fake device backend (ledger_test's shape).  The registry never allocates through it (it charges the
// Ledger for handles the engine made); the Ledger needs a backend and the test proves the accounting.
class FakeBackend : public Backend {
public:
    BackendError alloc_device(int, size_t, void**) override { return BackendError::unsupported; }
    BackendError free_device(void*) override { return BackendError::unsupported; }
    BackendError alloc_host(size_t, bool, void**) override { return BackendError::unsupported; }
    BackendError free_host(void*) override { return BackendError::unsupported; }
    BackendError register_host(void*, size_t) override { return BackendError::unsupported; }
    BackendError unregister_host(void*) override { return BackendError::unsupported; }
    BackendError mem_get_info(int, size_t* f, size_t* t) override {
        *f = 8ull << 30;
        *t = 16ull << 30;
        return BackendError::ok;
    }
    const char* name() const override { return "fake"; }
};

// The fake window: a fixed VA (the window object IS the captured pointer) of `n` chunk slots, each mapped to
// a physical chunk handle whose bytes live in `store_`.  map_range hands the conversation's handles in,
// unmap hands them back and keeps the bytes (nothing is freed here).  Every op is recorded.
class FakeWindow : public Window {
public:
    explicit FakeWindow(int64_t n) : n_(n) { slots_.assign((size_t) n, (VmmChunk) 0); }

    bool map_range(int64_t lo, int64_t hi, const std::function<VmmChunk()>& take) override {
        for (int64_t i = lo; i < hi; ++i) {
            if (slots_[(size_t) i] != 0) continue;   // already mapped: skip, as VmmRange::map_range does
            const VmmChunk h = take();
            if (h == 0) return false;                // the fake never makes a chunk: bind hands its own
            slots_[(size_t) i] = h;
            events_.push_back("map");
            ++mapped_;
        }
        return true;
    }
    VmmChunk unmap(int64_t i) override {
        if (i < 0 || i >= n_ || slots_[(size_t) i] == 0) return 0;
        const VmmChunk h = slots_[(size_t) i];
        slots_[(size_t) i] = 0;
        events_.push_back("unmap");
        --mapped_;
        return h;
    }
    int64_t n_chunks() const override { return n_; }

    // The physical bytes behind a handle (the fake's "VRAM").  A chunk is filled once and never freed here.
    void fill(VmmChunk h, const std::vector<uint8_t>& bytes) { store_[h] = bytes; }
    const std::vector<uint8_t>* bytes_of(VmmChunk h) const {
        auto it = store_.find(h);
        return it != store_.end() ? &it->second : nullptr;
    }
    // Read through the window (the captured pointer) at chunk slot i: the bytes of whatever it maps now.
    const std::vector<uint8_t>* read_slot(int64_t i) const {
        return i >= 0 && i < n_ && slots_[(size_t) i] != 0 ? bytes_of(slots_[(size_t) i]) : nullptr;
    }
    int64_t mapped_count() const { return mapped_; }
    int op_count(const char* op) const {
        int n = 0;
        for (const std::string& e : events_) if (e == op) ++n;
        return n;
    }

private:
    int64_t n_;
    int64_t mapped_ = 0;
    std::vector<VmmChunk> slots_;
    std::map<VmmChunk, std::vector<uint8_t>> store_;
    std::vector<std::string> events_;
};

// The bytes conversation chunk `i` holds: a deterministic pattern, independent of where it is mapped.
std::vector<uint8_t> pattern(int i) {
    std::vector<uint8_t> v(kChunkBytes);
    for (size_t j = 0; j < v.size(); ++j) v[j] = (uint8_t) ((i * 131 + j * 17 + (j / 7)) ^ (i * 31));
    return v;
}

// The FNV-1a checksum of a run of chunks, in window order.  A null chunk (an unmapped slot) yields ~0.
uint64_t checksum(const std::vector<const std::vector<uint8_t>*>& parts) {
    uint64_t h = 1469598103934665603ull;
    for (const std::vector<uint8_t>* p : parts) {
        if (p == nullptr) return ~0ull;
        for (uint8_t b : *p) {
            h ^= b;
            h *= 1099511628211ull;
        }
    }
    return h;
}

// The conversation's K/V bytes in the Ledger (MEM-6: charged once, to the conversation).
uint64_t conv_bytes(const Ledger& led, ConvId conv) {
    uint64_t total = 0;
    for (const auto& view : led.table().views)
        for (const OwnerRow& r : view.owners)
            if (r.owner == Owner::kv && r.conv == conv) total += r.current;
    return total;
}

std::vector<VmmChunk> make_handles(int n, uint64_t base) {
    std::vector<VmmChunk> h((size_t) n);
    for (int i = 0; i < n; ++i) h[(size_t) i] = (VmmChunk) (base + (uint64_t) i);
    return h;
}

}  // namespace

int main() {
    FakeBackend backend;
    Ledger led(backend);
    ConvChunks reg(led, G);

    // A conversation with 3 chunks on CUDA0, part 0.  own() charges 3 chunks to its Ledger row, once.
    const std::vector<VmmChunk> a_handles = make_handles(3, 0x1000);
    check(reg.own(kConvA, kDev, 0, a_handles), "own registers the conversation's chunks");
    const uint64_t a_bytes = 3 * G;
    check(conv_bytes(led, kConvA) == a_bytes, "own charges the conversation's bytes once (MEM-6)");

    // 1. BIND / UNBIND KEEPS THE BYTES CHARGED ONCE.  A bind-unbind cycle maps and unmaps; it never touches
    //    the Ledger, so the conversation's row stands at its charge however many times the cycle runs.
    {
        FakeWindow win(4);
        reg.set_slot(0, kDev, win);
        for (int cycle = 0; cycle < 3; ++cycle) {
            check(reg.bind(0, kConvA), "bind maps the conversation's chunks into the slot's window");
            check(win.mapped_count() == 3, "the window maps exactly the conversation's 3 chunks");
            check(reg.bound_conv(0) == kConvA && reg.bound_slot(kConvA) == 0, "the slot shows the conversation");
            check(conv_bytes(led, kConvA) == a_bytes, "bind does not re-charge (MEM-6: charged once)");
            reg.unbind(0);
            check(win.mapped_count() == 0, "unbind unmaps every chunk");
            check(conv_bytes(led, kConvA) == a_bytes, "unbind does not un-charge (MEM-6: charged once)");
            check(reg.bound_slot(kConvA) == kNoSlot && reg.bound_conv(0) == kNoConv,
                  "unbind clears the slot's conversation");
        }
        check(win.op_count("map") == 9 && win.op_count("unmap") == 9, "three cycles: nine maps, nine unmaps");
    }

    // 2. A SECOND SLOT CANNOT BIND A BOUND CONVERSATION (SCHED-3: one row at a time).  Slot 1 is refused while
    //    slot 0 holds the conversation; binding the SAME slot again is a no-op true; after an unbind slot 1 may.
    {
        FakeWindow win0(4), win1(4);
        reg.set_slot(0, kDev, win0);   // this block's own window for slot 0
        reg.set_slot(1, kDev, win1);
        check(reg.bound_slot(kConvA) == kNoSlot, "the conversation is free at the block's start");
        check(reg.bind(0, kConvA), "slot 0 binds the free conversation");
        check(!reg.bind(1, kConvA), "a second slot cannot bind a conversation a slot already holds");
        check(win1.mapped_count() == 0, "the refused slot maps nothing");
        check(reg.bound_slot(kConvA) == 0, "and the conversation stays on slot 0");
        check(reg.bind(0, kConvA), "binding the same slot again is a no-op true");
        check(win0.mapped_count() == 3, "and maps nothing new");
        reg.unbind(0);
        check(reg.bind(1, kConvA), "once unbound, another slot may bind it");
        check(reg.bound_slot(kConvA) == 1, "the conversation moved to slot 1");
        reg.unbind(1);
        check(reg.bound_slot(kConvA) == kNoSlot, "and unbind clears it again");
    }

    // 3. UNBIND FREES NOTHING.  After an unbind the conversation still holds its handles and its charge; the
    //    window only unmapped (the fake's chunk store still holds the bytes).
    {
        FakeWindow win(4);
        reg.set_slot(2, kDev, win);
        for (int i = 0; i < 3; ++i) win.fill(a_handles[(size_t) i], pattern(i));
        check(reg.bind(2, kConvA), "bind for the frees-nothing check");
        reg.unbind(2);
        const std::vector<VmmChunk>* still = reg.chunks(kConvA, kDev, 0);
        check(still != nullptr && still->size() == 3, "the conversation keeps its 3 handles after unbind");
        check(still != nullptr && (*still)[0] == a_handles[0] && (*still)[2] == a_handles[2],
              "and the handles are the ones it registered (nothing was freed or replaced)");
        check(conv_bytes(led, kConvA) == a_bytes, "the charge stands (unbind freed nothing)");
        for (const VmmChunk h : a_handles)
            check(win.bytes_of(h) != nullptr, "the window's chunk store still holds the bytes (unbind freed nothing)");
        reg.unbind(2);   // idempotent
        check(reg.bound_slot(kConvA) == kNoSlot, "unbind is idempotent");
    }

    // 4. A CAPTURED-POINTER CHECKSUM SURVIVES A REMAP.  The window's base is fixed (the window object is the
    //    captured pointer); the conversation's chunks keep their bytes across an unbind-rebind, so the
    //    checksum read through the same base after a remap matches the one before - and each slot still maps
    //    its own chunk.
    {
        FakeWindow win(4);
        reg.set_slot(3, kDev, win);
        for (int i = 0; i < 3; ++i) win.fill(a_handles[(size_t) i], pattern(i));
        // the expectation: the conversation's chunks in window order, from stable storage
        std::vector<std::vector<uint8_t>> pats = {pattern(0), pattern(1), pattern(2)};
        std::vector<const std::vector<uint8_t>*> exp_parts;
        for (auto& p : pats) exp_parts.push_back(&p);
        const uint64_t want = checksum(exp_parts);
        check(want != ~0ull, "the expectation is a real checksum");

        check(reg.bind(3, kConvA), "bind before the remap");
        std::vector<const std::vector<uint8_t>*> before;
        for (int64_t i = 0; i < 3; ++i) before.push_back(win.read_slot(i));
        const uint64_t sum_before = checksum(before);
        check(sum_before == want, "the window reads its chunks through the captured pointer (before)");

        // a remap: unbind, then bind the same conversation's chunks back into the same fixed window
        reg.unbind(3);
        check(reg.bind(3, kConvA), "rebind after the remap");
        std::vector<const std::vector<uint8_t>*> after;
        for (int64_t i = 0; i < 3; ++i) after.push_back(win.read_slot(i));
        const uint64_t sum_after = checksum(after);
        check(sum_before == sum_after, "the captured-pointer checksum survives the remap (bitwise)");
        check(sum_after == want, "and it is the conversation's own data");
        for (int64_t i = 0; i < 3; ++i) {
            const std::vector<uint8_t>* b = win.read_slot(i);
            check(b != nullptr && *b == pats[(size_t) i], "each mapped slot maps its own chunk, bytes intact");
        }
        reg.unbind(3);
    }

    // A second conversation is independent: its own chunks, its own charge, its own binding.
    {
        const std::vector<VmmChunk> b_handles = make_handles(2, 0x2000);
        check(reg.own(kConvB, kDev, 0, b_handles), "a second conversation registers its own chunks");
        check(conv_bytes(led, kConvB) == 2 * G, "its bytes are charged to IT, not to the first");
        check(conv_bytes(led, kConvA) == a_bytes, "and the first conversation's charge is untouched");
        FakeWindow win(4);
        reg.set_slot(4, kDev, win);
        check(reg.bind(4, kConvB), "the second conversation binds its own chunks");
        check(win.mapped_count() == 2, "and maps only its own 2 chunks");
        reg.unbind(4);
    }

    // 5. A RE-OWN THAT WOULD DROP THE OLD HANDLES IS REFUSED (REVIEW N4): the registry cannot free them, so a
    //    caller that takes no `out` cannot replace them - own() refuses before mutating, and the old handles,
    //    their charge and the Ledger row stand.  With the old handles taken, the re-own goes through and the
    //    charge moves with them (still counted once).
    {
        const std::vector<VmmChunk> bigger = make_handles(5, 0x3000);
        check(!reg.own(kConvA, kDev, 0, bigger, nullptr), "re-owning without taking the old handles is refused");
        const std::vector<VmmChunk>* still = reg.chunks(kConvA, kDev, 0);
        check(still != nullptr && still->size() == 3 && (*still)[0] == a_handles[0],
              "and the conversation keeps its old handles (nothing was dropped)");
        check(conv_bytes(led, kConvA) == a_bytes, "and the charge stands");
        std::vector<VmmChunk> old;
        check(reg.own(kConvA, kDev, 0, bigger, &old), "with the old handles taken, the re-own goes through");
        check(old.size() == 3 && old[0] == a_handles[0] && old[2] == a_handles[2],
              "the old handles come back to the caller (it frees them)");
        check(conv_bytes(led, kConvA) == 5 * G, "and the charge moves with the handles, counted once");
    }

    // 6. A RELEASE THAT WOULD DROP THE HANDLES IS REFUSED (REVIEW N-R3-1): the registry cannot free them, so a
    //    caller that takes no `out` cannot give them back - release() refuses before mutating, and the handles,
    //    their charge and the slot's binding stand.  With the handles taken, the release goes through: the slot
    //    unbinds first, the handles come back to the caller, and the charge leaves the Ledger.
    {
        FakeWindow win(6);
        reg.set_slot(5, kDev, win);
        check(reg.bind(5, kConvA), "bind before the release check");
        check(win.mapped_count() == 5, "the window maps the conversation's 5 chunks");
        check(!reg.release(kConvA, kDev, 0, nullptr), "a release that takes no handles is refused");
        const std::vector<VmmChunk>* still = reg.chunks(kConvA, kDev, 0);
        check(still != nullptr && still->size() == 5 && (*still)[0] == (VmmChunk) 0x3000,
              "and the conversation keeps its handles (nothing was destroyed)");
        check(conv_bytes(led, kConvA) == 5 * G, "and the charge stands");
        check(reg.bound_slot(kConvA) == 5, "and the slot still shows the conversation (nothing was unbound)");
        check(win.mapped_count() == 5, "and the window still maps the chunks");
        std::vector<VmmChunk> gone;
        check(reg.release(kConvA, kDev, 0, &gone), "with the handles taken, the release goes through");
        check(gone.size() == 5 && gone[0] == (VmmChunk) 0x3000 && gone[4] == (VmmChunk) 0x3004,
              "the handles come back to the caller (it frees them)");
        check(conv_bytes(led, kConvA) == 0, "and the charge leaves the Ledger");
        check(reg.bound_slot(kConvA) == kNoSlot && reg.bound_conv(5) == kNoConv,
              "the slot unbound first (release freed the conversation's row)");
        check(win.mapped_count() == 0, "and the window unmapped every chunk");
        check(reg.chunks(kConvA, kDev, 0) == nullptr, "the conversation holds nothing for that part");
    }

    // 7. A RE-OWN WHILE A SLOT SHOWS THE CONVERSATION UNBINDS THE SLOT FIRST (REVIEW N-R5-1): the window must
    //    never keep the old chunks mapped under the conversation; the unbind unmaps exactly what bind mapped
    //    (the count at bind time, not the new one), the old handles come back, and the charge moves with
    //    them.  The N4 refusal still stands while bound - it refuses before any unbind.
    {
        const std::vector<VmmChunk> three = make_handles(3, 0x4000);
        check(reg.own(kConvA, kDev, 0, three), "the conversation registers its chunks for the re-own check");
        FakeWindow win(6);
        reg.set_slot(6, kDev, win);
        check(reg.bind(6, kConvA), "bind before the re-own check");
        check(win.mapped_count() == 3, "the window maps the conversation's 3 chunks");
        check(!reg.own(kConvA, kDev, 0, make_handles(4, 0x5000), nullptr),
              "a re-own that would drop the old handles is refused even while the conversation is bound");
        check(reg.bound_slot(kConvA) == 6 && reg.bound_conv(6) == kConvA,
              "and the refusal changed nothing: the slot still shows the conversation");
        check(win.mapped_count() == 3, "and the window still maps the old chunks (no unbind on refusal)");
        const std::vector<VmmChunk> four = make_handles(4, 0x5000);
        std::vector<VmmChunk> old;
        check(reg.own(kConvA, kDev, 0, four, &old), "with the old handles taken, the re-own goes through");
        check(reg.bound_slot(kConvA) == kNoSlot && reg.bound_conv(6) == kNoConv,
              "the slot unbound first (the window is not left mapped to the old chunks)");
        check(win.mapped_count() == 0 && win.op_count("unmap") == 3,
              "and the unbind unmapped exactly the 3 chunks bind mapped (not the new count)");
        check(old.size() == 3 && old[0] == (VmmChunk) 0x4000 && old[2] == (VmmChunk) 0x4002,
              "the old handles come back to the caller (it frees them)");
        const std::vector<VmmChunk>* now = reg.chunks(kConvA, kDev, 0);
        check(now != nullptr && now->size() == 4 && (*now)[0] == (VmmChunk) 0x5000,
              "and the conversation holds the new handles");
        check(conv_bytes(led, kConvA) == 4 * G, "the charge moved with the handles, counted once (MEM-6)");
        reg.unbind(6);   // idempotent: the slot is already unbound
        check(win.op_count("unmap") == 3, "and the idempotent unbind unmapped nothing more");
    }

    std::printf("conv_chunks_test: %d checks OK\n", checks);
    return 0;
}
