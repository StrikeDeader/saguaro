// runtime/mem/include/saguaro/mem/device_arena.hpp - the DeviceArena: the card's one memory pool
// (PLAN-rt-device-arena; ref/ARCH-saguaro.md 53's "mem/: ... DeviceArena (VMM or pointer table)",
// 5.5's conversation-owned K/V and rows-as-views, 2.3's quiet points, 2.4's hot-path budget;
// ref/DECISIONS.md D-025).
//
// The problem this solves (ref/REPORT-p7-mm3-port-2.md's blocked row, ref/BLOCKED.md): every engine
// today hand-rolls its own card pool - QFN's VmmRange (engines/qfn/include/saguaro_qfn/core/vmm.hpp),
// MM3's mm3_vmm.hpp, DS4's elastic::Pool (src/ds4/ds4_elastic.hpp), maya's own bump DeviceArena
// (include/saguaro/core/device.hpp:60) - and none of them is the Ledger's.  This is the one the runtime
// owns: reserve a large address range, back it with memory as it is used, give it back in granules,
// and the address of live data never changes.
//
// The shape, per ref/ARCH-saguaro.md 5.5: a row owns a FIXED VA window per state part because
// captured graphs keep their pointers, so the window's addresses are taken once and never move -
// what moves is the memory UNDER them.  Two shapes, chosen by what the backend has:
//
//   vmm           a reserved address range whose granules are mapped physical chunks
//                 (cuMemAddressReserve / cuMemCreate / cuMemMap; hipMem* where ROCm ships them).
//                 The address of live data never changes, backed or not - a pointer taken once stays
//                 valid across backing, giving back and re-backing (granule_arena.hpp:102-103's claim,
//                 vmm.hpp:2-4's "neither moves: every captured graph and stored pointer stays valid").
//   pointer_table a backend with no virtual memory (D-025's fallback; ARCH 5.5's third binding): the
//                 range is a list of blocks from a dynamic pool, and the CALLER ASKS FOR THE CURRENT
//                 ADDRESS PER STEP - address_of(id).  A live block never moves either (a block is given
//                 back only when every sub-allocation in it has been released), so the address is
//                 stable while a slot lives; what changes is which block stands behind an offset, and
//                 that is exactly what the per-step ask reads.
//
// WHAT IS PORTED FROM QFN (the reference; each rule with its file:line):
//   * vmm.hpp:3-4,56-59  reserve once, unmap in chunks of the DEVICE's granularity, and neither moves
//                        - the arena's reserve() + ensure() + address_of().
//   * vmm.hpp:66-68      "Maps chunks [lo, hi) that are not mapped yet ... false: out of memory (what
//                        was mapped stays mapped)" - ensure()'s partial-backing rule: a refusal leaves
//                        the granules this call already backed backed (granule_arena.hpp:113-114 says
//                        the same for its pins).
//   * vmm.cpp:239-243    a granule whose access could not be set is unmapped and dropped again, so no
//                        granule counts as backed without access (commit_run).
//   * vmm_grow.hpp:44    kVmmReliefRounds = 24 - the relief is asked at most this many times per grow,
//                        and a relief that answers 0 stops the loop (vmm_grow.hpp:49-50, 66).
//   * vmm_grow.hpp:46-74 the ORDER: the room is asked for BEFORE the map is retried, the whole
//                        remaining shortfall at a time, and a card that gave bytes and still refused is
//                        asked again (round 9's "a card that gave 70 MiB and refused has more to give").
//   * vmm.cpp:64-78      a driver-API refusal leaves cudaGetLastError() clean, so the failing call
//                        records itself for the caller's failure line (the backend file's last_error()).
//   * granule_arena.hpp:68-87  reserve address space with no RAM committed; :100-103 the addresses
//                        never move; :142-157 give it back and re-ensure() takes it again - and the
//                        caller must have nothing in flight that touches the arena, which is the
//                        step's fence below.
//   * vmm.cpp:429-438    ROCm's map does not flush the GPU's translations, so a map is followed by a
//                        flush (the backend file's HIP branch).
//
// The Ledger (item 2): every granule's backing and every give-back is a note through the Ledger under
// the arena's Tag (its kind - Owner + conv + dev), so the table's "backed" figure IS what the arena
// has physically backed and nothing else (host_arena.hpp:257-259's reason for not double-noting an
// adopted range).  The sub-allocation itself makes no note: it lies inside granules already counted.
//
// The Broker (item 2): a grow that does not fit asks the Broker for the whole remaining shortfall
// (MEM-7's table, ranks 1..7) and retries; a grow the table cannot cover ends with false and the
// numbers, never an exception and never a refusal thrown from inside a step (MEM-9: "waiting is not
// refusing").  The Broker is owned by sched and has no internal lock (broker.hpp:13-14), so the arena
// calls it only from the thread that owns the growth - the `mem` worker's handler, or the caller at a
// quiet point - never from the decode step.
//
// The step's fence (item 2; the 1.3.3 stall): a release that arrives WHILE A STEP RUNS does not free.
// It waits for the step's end, and the free runs off the step's thread (the `mem` worker's handler,
// mem_worker.hpp's JobKind::unback).  The 1.3.3 stall is exactly this: a prompt read growing its
// FP16 conversion buffer freed the old one with cudaFree, which waits for the whole GPU while a decode
// window on that GPU waits for the host - a deadlock over the driver's lock (CHANGELOG 1.3.3; the
// card test gemm_grow_beside_spin_test).  ARCH 2.3 states the rule: work that frees memory a kernel
// may still touch waits only for the stream sets that can touch it - the decode set's step-end event,
// <= 1 step - and mem_worker.hpp:23-25 states that such work is NOT a `mem` job until the quiet point
// has arrived.  So: step_begin() / step_end(), pending_releases(), drain_releases().
//
// MEM-1: this file makes no raw allocation call.  Every map, unmap, chunk create and free goes through
// the injected DeviceArenaOps (the HostArenaOps pattern: the engine wires them to the driver's VMM
// entry points, the CPU unit test to gpu::fake), and the raw calls live only in the backend file
// (runtime/mem/src/device_arena_backend.cpp, the same boundary as backend_cuda.cpp).
//
// Threading: one mutex guards the arena's own tables (host_arena.hpp:46-48's shape).  `alloc` /
// `release` / `address_of` run on whatever thread owns the claim; `ensure` / `give_back` / the Broker
// ask run off the step.  Nothing here throws: every failure is a false and a reason string.
#pragma once

#include "saguaro/mem/broker.hpp"
#include "saguaro/mem/ledger.hpp"
#include "saguaro/mem/types.hpp"

#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace saguaro::mem {

// The backing granule's default size.  The cards' VMM chunk is 2 MiB (QFN rounds the driver's minimum
// granularity up to it - vmm.cpp:330-332: the HIP branch does that rounding, because a card like gfx1201
// reports a 4 KiB minimum; a CUDA driver's own VMM minimum is 2 MiB, so the CUDA branch takes the
// driver's answer as-is - and the CPU tests pin that pass-through with a small fake granularity).  A
// granule is the unit backing moves in, so it is also the unit the give-way gives and re-takes
// (granule_arena.hpp:14-15: "Pinning is not free ... so it belongs on the granule, not the page or the
// token").
inline constexpr size_t kDeviceArenaGranuleBytes = 2ull << 20;

// What the backend gave the arena (the shape reserve() picks; binding.hpp's three bindings are the
// row-binding's choice, this is the pool's).
enum class DeviceArenaShape : uint8_t {
    vmm,           // a reserved address range, granules mapped physical chunks: the address never moves
    pointer_table, // no virtual memory: blocks from a dynamic pool, the caller asks per step (D-025)
};

inline const char* device_arena_shape_name(DeviceArenaShape s) {
    switch (s) {
        case DeviceArenaShape::vmm: return "vmm";
        case DeviceArenaShape::pointer_table: return "pointer_table";
    }
    return "?";
}

struct DeviceArenaConfig {
    // The backing granule.  In the vmm shape the driver's own granularity wins outright (a chunk must be
    // a whole multiple of it, and the pass-through is what the CPU tests pin with a small fake
    // granularity); in the pointer_table shape this is the block's size.
    size_t granule_bytes = kDeviceArenaGranuleBytes;
    // A sub-allocation's alignment: 256, maya's own DeviceArena's default (device.hpp:67 - "256 keeps
    // every sub-allocation at a sector boundary").
    size_t alignment = 256;
};

// The device-memory operations the arena needs, injected so the SAME arena runs against gpu::fake in
// the CPU unit test (the test wires them to maya::gpu::fake's VMM), against the driver's virtual memory
// on a card that has it, and against the dynamic pool on one that does not.  Every call is synchronous
// and returns a bool / a handle; none of them throws.
//
//   granularity  the device's chunk size in bytes; 0 says the backend has NO virtual memory and the
//                arena takes the pointer_table shape (the pool's blocks then come from block_alloc at
//                cfg.granule_bytes).
//   reserve      address space for `bytes` on `dev`, nothing mapped; false: no address space.
//   free_va      the matching give-back of the whole range.
//   make         one physical chunk of `bytes` on `dev`; 0 when the card is out (the driver's refusal,
//                recorded by the backend for the caller's failure line - vmm.cpp:64-78).
//   drop         the matching release of a chunk.
//   map          put chunk `handle` at `at`, `bytes` long (inside the reserved range).
//   unmap        take `bytes` back out of `at`.
//   access       make [at, at + bytes) readable and writable (cuMemSetAccess / hipMemSetAccess).
//   block_alloc  the pointer_table shape's block (a plain device allocation); nullptr: out of memory.
//   block_free   the matching free of a block.
//   log_once     the one-shot log (the pointer-table notice); defaults to one stderr line.
struct DeviceArenaOps {
    std::function<uint64_t (int dev)> granularity;
    std::function<bool (int dev, size_t bytes, void** base)> reserve;
    std::function<bool (void* base, size_t bytes)> free_va;
    std::function<uint64_t (int dev, size_t bytes)> make;
    std::function<bool (uint64_t handle)> drop;
    std::function<bool (void* at, uint64_t handle, size_t bytes)> map;
    std::function<bool (void* at, size_t bytes)> unmap;
    std::function<bool (void* at, size_t bytes)> access;
    std::function<void* (int dev, size_t bytes)> block_alloc;
    std::function<bool (void* block, size_t bytes)> block_free;
    std::function<void (const std::string& msg)> log_once;
};

inline constexpr uint64_t kNoArenaSlot = 0;

// One sub-allocation of the arena.  `id` is the arena's key for it (kNoArenaSlot: no slot); `ptr` is
// its current device address - the same figure address_of(id) returns, and in the vmm shape the figure
// that never changes for as long as the slot lives.
struct ArenaSlot {
    uint64_t id = kNoArenaSlot;
    void* ptr = nullptr;
    size_t off = 0;
    size_t bytes = 0;
};

class DeviceArena {
public:
    DeviceArena(Ledger* ledger, DeviceArenaOps ops, DeviceArenaConfig cfg = DeviceArenaConfig{});
    // Everything the arena still holds goes back: the granules unmapped and dropped (the
    // pointer_table shape's blocks freed), then the address range itself.  Best effort and best
    // ordered - a granule whose unmap fails stays counted rather than vanishing from the Ledger
    // (ledger.hpp:172-173's rule for a failed backend free).
    ~DeviceArena();

    DeviceArena(const DeviceArena&) = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;

    // ---- the address range (ARCH 5.5: a row owns a fixed VA window; the arena is one claim's window) --

    // Reserve `bytes` of address space on `dev` for one claim, divided into granules.  Nothing is
    // backed and nothing is charged: the range is ADDRESS space only (granule_arena.hpp:68-70 -
    // "No RAM is committed and nothing is pinned: only the mapping's address range is taken").
    // `tag` is the claim's kind (Owner + conv + dev) and is what every granule's backing is recorded
    // under.  The vmm shape's address comes from ops.reserve; the pointer_table shape reserves no
    // address at all and takes its blocks from the pool as they are used.
    // Returns false with `err`: no address space, or a granularity the ops did not answer.
    bool reserve(size_t bytes, int dev, const Tag& tag, std::string* err);

    // The give-way's thread the arena asks when a grow does not fit (the Broker; broker.hpp:13-14 -
    // owned by sched, one thread calls it).  Null: a grow that does not fit simply says so.
    void set_broker(Broker* broker) { broker_ = broker; }
    Broker* broker() const { return broker_; }

    // The shape this arena took (vmm where the backend has virtual memory, pointer_table where it does
    // not - D-025 / ARCH 5.5's fallback).
    DeviceArenaShape shape() const;
    int device() const;
    size_t granule_bytes() const;
    size_t reserved_bytes() const;
    bool empty() const;

    // ---- backing (the `mem` worker's work, off the step; ARCH 2.3: "Mapping new memory ... needs no
    //      quiet point", so a map may run while a step runs - it is a FREE that may not) ----------------

    // Back every granule [off, off + len) that is not backed yet, charging each one to the Ledger
    // under the claim's tag.  Already-backed granules cost a compare.  A refusal (the card is out)
    // asks the Broker for the whole remaining shortfall and retries - at most the relief's round cap
    // (QFN's kVmmReliefRounds = 24, vmm_grow.hpp:44) and never past a relief that answers 0
    // (vmm_grow.hpp:49-50) - and then returns false with the numbers in `err`.  WHAT LANDED STAYS
    // LANDED (vmm.hpp:67): a granule whose map or access failed is dropped again, so no granule counts
    // as backed without access (vmm.cpp:239-243).
    //
    // This never throws and never refuses a request: the caller's growth waits (MEM-9) or posts again
    // at the next step, exactly as the HostArena's ensure_ahead does for its registration.
    bool ensure(size_t off, size_t len, ConvId conv, std::string* err);

    // ensure() over [0, backed_bytes) - the pre-grow shape (ARCH 2.2's "backed_hi - pos < 4096 cells ?
    // post a back job to `mem`"): the mem worker's handler calls this, so the backing is ahead of need
    // and the step's own work stays the compares (ARCH 2.4).
    bool ensure_ahead(size_t backed_bytes, ConvId conv, std::string* err) {
        return ensure(0, backed_bytes, conv, err);
    }

    // Give the granules [off, off + len) back: unmap, drop, un-charge.  A QUIET-POINT operation
    // (granule_arena.hpp:144: "The caller must have nothing in flight that touches the arena - its own
    // stream/device synchronize first"): the caller runs it at the decode set's step end or a reader's
    // layer boundary, never inside a step.  Refused - nothing given back - while a live sub-allocation
    // lies inside the range: the caller releases those first (they wait for the fence, below).
    bool give_back(size_t off, size_t len, std::string* err);

    // ---- the sub-allocation (the claim's own use of the backed room) ----------------------------------

    // Sub-allocate `bytes` from the backed room: an address inside the range whose granules are ALL
    // backed.  No mapping, no Ledger note, no driver call - the backing was put ahead of need, so the
    // step's cost is the search (host_arena.hpp:182-190's rule, and ARCH 2.4: "The only per-row costs
    // are the comparisons").  Returns an id of kNoArenaSlot when the backed room has no fit:
    // ensure_ahead() must have stayed ahead, exactly as the HostArena's alloc does.
    //
    // In the pointer_table shape a slot stays inside ONE backed block: address_of() answers the block
    // behind the slot's first granule, so a slot crossing a granule boundary would run past that block's
    // end (REVIEW-RESULT's medium finding).  A slot larger than the block size is therefore refused
    // (kNoArenaSlot), and a free block whose first granule is too short stands the slot at its next
    // whole granule instead.  The vmm shape's addresses are contiguous over the whole range: no limit.
    ArenaSlot alloc(size_t bytes);

    // Give a sub-allocation back.  With a step running this does NOT free: it waits for the fence (the
    // 1.3.3 stall's rule, above), so no cudaFree / cuMemRelease ever lands on the step's thread.
    // Outside a step it runs at once.
    bool release(uint64_t id);

    // The current device address of a sub-allocation: the vmm shape's is stable for the slot's whole
    // life; the pointer_table shape's is the one the caller re-reads PER STEP and writes into its
    // device table (ARCH 5.5's pointer-table binding).  nullptr for an id the arena does not hold.
    void* address_of(uint64_t id) const;

    // The slot's bytes (0 for an id the arena does not hold).
    size_t slot_bytes(uint64_t id) const;

    // ---- the step's fence (the 1.3.3 stall; ARCH 2.3) --------------------------------------------------

    // The step's thread: a step is running.  From here a release waits for the fence instead of
    // freeing (nothing is unmapped, nothing dropped, nothing un-charged - the bytes are still backed
    // and still counted, because they still are).
    void step_begin();
    // The fence: the step ended.  The releases that waited become runnable; this does NOT free them -
    // it hands them to whoever the caller wired (the `mem` worker's JobKind::unback job, whose handler
    // calls drain_releases()).  Returns how many became runnable.
    size_t step_end();
    // Releases waiting for the fence, or for the caller to run them off the step.
    size_t pending_releases() const;
    // Run the releases that waited (the mem worker's handler, or the serve loop at the step boundary
    // once the fence has arrived).  Returns how many ran; 0 while a step is running (they wait).
    size_t drain_releases();

    // ---- views (the Ledger's counterpart figures; the mutex only for the tables) ----------------------

    // Physically backed bytes: what the Ledger was told to count (the "accounting = what is backed"
    // figure - ledger.backed(Where::device, dev) equals this and nothing else the arena did).
    size_t backed_bytes() const;
    // Bytes handed out to sub-allocations that have not been given back (the fence's pending ones are
    // still live: they are still backed and still counted).
    size_t live_bytes() const;
    size_t granule_count() const;
    size_t backed_granule_count() const;
    // How many times the card refused a chunk and the Broker was asked, and what the table gave back
    // (the give-way's readings; vmm_grow.hpp:34-38's VmmRoomStat in the arena's own words).
    uint64_t relief_asks() const;
    uint64_t relief_bytes_given() const;
    const DeviceArenaConfig& config() const { return cfg_; }

private:
    struct Slot {
        uint64_t id = kNoArenaSlot;
        size_t off = 0;
        size_t bytes = 0;
    };
    struct FreeBlock {
        size_t off = 0;
        size_t bytes = 0;
    };

    static size_t align_up(size_t n, size_t a) { return a == 0 ? n : (n + a - 1) / a * a; }

    bool range_backed(size_t off, size_t len) const;
    bool slot_overlaps(size_t off, size_t len) const;
    // One granule's room, the card's chunk: 0 when the card is out.
    uint64_t take_chunk();
    // What backing one granule landed on.
    enum class BackResult : uint8_t {
        backed,    // this call backed it
        already,   // it was backed already
        no_room,   // the card is out (the relief is asked, then the grow ends)
        broken,    // the map or the access failed: the granule is dropped again, the grow ends
    };
    // Back one granule, the relief asked OUTSIDE the arena's mutex: the give-way's holder may reach
    // back into this arena (the expert VRAM cache's rank-7 release frees the cache's slots, and those
    // are sub-allocations of this arena), so a mutex held across the ask would deadlock on that round
    // trip.  The caller holds no lock.
    BackResult back_granule(size_t i, ConvId conv, size_t need, std::string* err);
    BackResult back_chunk_locked(size_t i, std::string* err);
    BackResult back_block_locked(size_t i, std::string* err);
    // The first free block that fits `want` and whose granules are all backed; its index in *out_idx and
    // the slot's placement inside it in *out_place.  In the pointer_table shape the block must also hold
    // a one-block window for the slot (slot_place).
    bool free_find(size_t want, size_t* out_idx, size_t* out_place) const;
    // Where a slot of `want` bytes stands inside the free block f: the block's front, or - in the
    // pointer_table shape's one-block rule - its first whole granule when the front's partial granule is
    // too short.  kNoPlace when the block holds no one-block window for the slot (want over gran_, or no
    // window): the slot is refused rather than left crossing a block boundary (REVIEW-RESULT's medium
    // finding - address_of answers the block behind the slot's first granule).
    static constexpr size_t kNoPlace = static_cast<size_t>(-1);
    size_t slot_place(const FreeBlock& f, size_t want) const;
    void free_insert(size_t off, size_t bytes);
    // The current address of an offset (the vmm shape's is the range's; the pointer_table shape's is
    // the block standing behind the granule).  The caller holds mu_.
    void* address_of_locked(size_t off) const;
    void* address_locked(uint64_t id) const;

    void note(size_t bytes, bool back);
    size_t ask_broker(ConvId conv, size_t want);
    void close();

    Ledger* ledger_;
    DeviceArenaOps ops_;
    DeviceArenaConfig cfg_;
    Broker* broker_ = nullptr;

    mutable std::mutex mu_;
    DeviceArenaShape shape_ = DeviceArenaShape::vmm;
    int dev_ = kNoDevice;
    Tag tag_;
    void* base_ = nullptr;          // the vmm shape's reserved address (null in the pointer_table shape)
    size_t total_ = 0;              // the range's bytes, whole granules
    size_t gran_ = 0;               // the granule (vmm: the driver's; pointer_table: cfg's block size)
    std::vector<uint64_t> state_;   // per granule: 0 = unbacked, else the physical chunk's handle
    std::vector<void*> blocks_;     // the pointer_table shape's blocks, by granule (null: none)
    size_t backed_ = 0;             // physically backed bytes

    std::vector<Slot> slots_;           // the live sub-allocations
    std::vector<FreeBlock> free_;       // sorted by off, disjoint, coalesced
    std::vector<uint64_t> pending_;     // the releases that waited for the fence
    uint64_t next_id_ = 1;
    bool in_step_ = false;
    uint64_t relief_asks_ = 0;
    uint64_t relief_given_ = 0;
};

// ---- the backends (runtime/mem/src/device_arena_backend.cpp; the raw calls live there alone, MEM-1) ----
//
// The three the plan names (item 3): the fake one (every test wires its own over gpu::fake, the
// host_arena_test pattern), the CUDA VMM one, and the HIP one - a dynamic pool, as today's engines do
// where the card has no virtual memory (engines/qfn's expert_cache.cpp:542 falls back to a plain
// cudaMalloc, and vmm.cpp:460-476 is the same refusal).  Metal is the unified binding: one pool the
// device and the host share, stated here and NOT written (ARCH 17.1 / D-049 - the Mac's arena fills to
// the footprint cap and gives way to K/V, D-046); its ops are the pool's over the Metal build's own
// allocation, which metal_compat already forwards.

// The virtual-memory ops for `dev`: the driver's cuMem* / hipMem* through the runtime's entry-point
// query (nothing links the driver library - vmm.cpp:30-44).  `granularity` answers 0 where the card
// reports no virtual memory, which sends the arena to the pointer-table shape.
DeviceArenaOps make_vmm_ops(int dev);

// The dynamic-pool ops for `dev`: blocks are plain device allocations taken as they are used and given
// back when the granules are, so the pool's size is dynamic.  `granularity` answers 0 - the arena
// takes the pointer-table shape and the caller asks for the current address per step (D-025).
DeviceArenaOps make_pool_ops(int dev);

// The one the load uses: the VMM ops where `dev` reports virtual memory, the pool's where it does not.
DeviceArenaOps make_device_arena_ops(int dev);

// This thread's last failing driver call, in the driver's own words ("" when nothing failed) - a
// driver-API refusal leaves cudaGetLastError() clean, which is why the grow's failure line used to
// read "no error" (vmm.cpp:64-78, vmm_grow.hpp:16-19).
const char* device_arena_last_error();

// What the lookup decided for `dev`, for the load's one line (vmm.hpp:35-38's vmm_reason).
std::string device_arena_reason(int dev);

}  // namespace saguaro::mem