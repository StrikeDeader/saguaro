// runtime/mem/src/device_arena.cpp - the DeviceArena's body (PLAN-rt-device-arena item 1;
// runtime/mem/include/saguaro/mem/device_arena.hpp states the rules this file keeps, each with the
// QFN file:line it was ported from).
//
// Compiled into whatever links the arena: the CPU unit test (runtime/mem/tests/device_arena_test.cpp,
// on gpu::fake), and the engine that adopts it.  Like the rest of runtime/mem it makes no raw
// allocation call - every driver act is an injected DeviceArenaOps entry (MEM-1).
#include "saguaro/mem/device_arena.hpp"

#include <algorithm>
#include <cstdio>

namespace saguaro::mem {
namespace {

// The relief's round cap, ported from QFN's grow (engines/qfn/include/saguaro_qfn/core/vmm_grow.hpp:44,
// "kVmmReliefRounds = 24"): the card's relief frees in stages, and a card that gave 70 MiB and still
// refused has more to give - so the ask repeats - but a relief that answers 0, or 24 rounds, stops it.
constexpr int kReliefRounds = 24;

void set_err(std::string* err, const std::string& msg) {
    if (err != nullptr) *err = msg;
}

}  // namespace

DeviceArena::DeviceArena(Ledger* ledger, DeviceArenaOps ops, DeviceArenaConfig cfg)
    : ledger_(ledger), ops_(std::move(ops)), cfg_(cfg) {
    if (cfg_.granule_bytes == 0) cfg_.granule_bytes = kDeviceArenaGranuleBytes;
    if (cfg_.alignment == 0) cfg_.alignment = 256;
}

DeviceArena::~DeviceArena() { close(); }

// ---- the address range -------------------------------------------------------------------------------

bool DeviceArena::reserve(size_t bytes, int dev, const Tag& tag, std::string* err) {
    std::lock_guard<std::mutex> g(mu_);
    if (total_ != 0) {
        set_err(err, "the device arena is already reserved");
        return false;
    }
    if (bytes == 0) {
        set_err(err, "the device arena has nothing to reserve");
        return false;
    }
    dev_ = dev;
    tag_ = tag;
    const uint64_t driver_gran = ops_.granularity ? ops_.granularity(dev) : 0;
    if (driver_gran == 0) {
        // No virtual memory on this backend: the pointer table (D-025; ARCH 5.5's third binding).  The
        // range is the pool's blocks and the caller asks for the current address per step.
        if (!ops_.block_alloc) {
            set_err(err, "this backend has no virtual memory and gave no pointer-table path "
                         "(make_pool_ops / make_device_arena_ops)");
            return false;
        }
        shape_ = DeviceArenaShape::pointer_table;
        gran_ = cfg_.granule_bytes;
        total_ = align_up(bytes, gran_);
        state_.assign(total_ / gran_, 0);
        blocks_.assign(total_ / gran_, nullptr);
        free_.push_back(FreeBlock{0, total_});
        const std::string msg =
            "saguaro: DeviceArena: this card has no virtual memory; the pool runs on the pointer table "
            "and the caller asks for the current address per step (D-025)";
        if (ops_.log_once)
            ops_.log_once(msg);
        else
            std::fprintf(stderr, "%s\n", msg.c_str());
        return true;
    }
    if (!ops_.reserve || !ops_.make || !ops_.map || !ops_.access || !ops_.unmap || !ops_.drop) {
        set_err(err, "the backend's virtual-memory ops are incomplete (a partial make_vmm_ops)");
        return false;
    }
    shape_ = DeviceArenaShape::vmm;
    // The driver's granularity is the chunk's size: a chunk must be a whole multiple of it, so the
    // range is rounded up to whole granules of it (vmm.cpp:182-184's reserve does the same).
    gran_ = static_cast<size_t>(driver_gran);
    total_ = align_up(bytes, gran_);
    void* base = nullptr;
    const size_t want = total_;   // the size asked for, before the reset below zeroes it (REVIEW-RESULT's nit 2)
    if (!ops_.reserve || !ops_.reserve(dev, want, &base) || base == nullptr) {
        base_ = nullptr;
        total_ = 0;
        gran_ = 0;
        set_err(err, "the device arena could not reserve " + std::to_string(want) + " bytes of address space");
        return false;
    }
    base_ = base;
    state_.assign(total_ / gran_, 0);
    free_.push_back(FreeBlock{0, total_});
    return true;
}

DeviceArenaShape DeviceArena::shape() const {
    std::lock_guard<std::mutex> g(mu_);
    return shape_;
}
int DeviceArena::device() const {
    std::lock_guard<std::mutex> g(mu_);
    return dev_;
}
size_t DeviceArena::granule_bytes() const {
    std::lock_guard<std::mutex> g(mu_);
    return gran_;
}
size_t DeviceArena::reserved_bytes() const {
    std::lock_guard<std::mutex> g(mu_);
    return total_;
}
bool DeviceArena::empty() const {
    std::lock_guard<std::mutex> g(mu_);
    return total_ == 0;
}

// ---- backing -----------------------------------------------------------------------------------------

// One granule's room, the card's chunk: 0 when the card is out (the relief is asked OUTSIDE the
// arena's mutex by the caller - see back_granule's comment).
uint64_t DeviceArena::take_chunk() { return ops_.make ? ops_.make(dev_, gran_) : 0; }

// Back one granule, the relief asked OUTSIDE the arena's mutex.  That is not a detail: the give-way's
// holder is the very owner of this arena's bytes (the expert VRAM cache's rank-7 release frees the
// cache's slots, and those slots are sub-allocations of THIS arena), so the Broker's walk reaches back
// into the arena - and a non-recursive mutex held across the ask would deadlock on that round trip.
// The loop is vmm_grow.hpp:46-74's: the whole remaining shortfall is asked for before the map is
// retried, and again while the relief keeps handing back bytes (round 9's "a card that gave 70 MiB and
// refused has more to give"), stopping at kReliefRounds or at a relief that answers 0.
DeviceArena::BackResult DeviceArena::back_granule(size_t i, ConvId conv, size_t need, std::string* err) {
    int round = 0;
    for (;;) {
        BackResult r;
        {
            std::lock_guard<std::mutex> g(mu_);
            r = shape_ == DeviceArenaShape::pointer_table ? back_block_locked(i, err)
                                                          : back_chunk_locked(i, err);
        }
        if (r != BackResult::no_room) return r;
        const size_t gave = ask_broker(conv, need);
        if (gave == 0 || ++round >= kReliefRounds) return BackResult::no_room;
    }
}

DeviceArena::BackResult DeviceArena::back_chunk_locked(size_t i, std::string* err) {
    if (state_[i] != 0) return BackResult::already;   // a compare (granule_arena.hpp:112)
    const uint64_t handle = take_chunk();
    if (handle == 0) return BackResult::no_room;
    void* at = static_cast<uint8_t*>(base_) + i * gran_;
    bool ok = ops_.map && ops_.map(at, handle, gran_);
    if (ok && ops_.access && !ops_.access(at, gran_)) ok = false;
    if (!ok) {
        // No granule counts as backed without access (vmm.cpp:239-243's commit_run).
        (void) (!ops_.unmap || ops_.unmap(at, gran_));
        (void) (!ops_.drop || ops_.drop(handle));
        set_err(err, "the device arena could not map a granule at +" + std::to_string(i * gran_));
        return BackResult::broken;
    }
    state_[i] = handle;
    backed_ += gran_;
    note(gran_, true);
    return BackResult::backed;
}

DeviceArena::BackResult DeviceArena::back_block_locked(size_t i, std::string* err) {
    (void) err;   // this shape's refusal carries no words of its own: ensure() says them
    if (state_[i] != 0) return BackResult::already;
    // The pointer-table shape's backing IS the block: a plain device allocation standing behind the
    // granule, and the address of it is what the caller re-reads per step.
    void* block = ops_.block_alloc ? ops_.block_alloc(dev_, gran_) : nullptr;
    if (block == nullptr) return BackResult::no_room;
    blocks_[i] = block;
    state_[i] = 1;   // this shape has no physical handle: 1 says "backed"
    backed_ += gran_;
    note(gran_, true);
    return BackResult::backed;
}

bool DeviceArena::ensure(size_t off, size_t len, ConvId conv, std::string* err) {
    if (len == 0) return true;
    size_t g0 = 0, g1 = 0, gran = 0;
    {
        std::lock_guard<std::mutex> g(mu_);
        if (total_ == 0) {
            set_err(err, "the device arena is not reserved");
            return false;
        }
        if (off + len > total_) {
            set_err(err, "the device arena's grow runs past its range (" + std::to_string(off + len) + " of " +
                             std::to_string(total_) + ")");
            return false;
        }
        g0 = off / gran_;
        g1 = (off + len - 1) / gran_;
        gran = gran_;
    }
    for (size_t i = g0; i <= g1; ++i) {
        const BackResult r = back_granule(i, conv, (g1 - i + 1) * gran, err);
        if (r == BackResult::no_room) {
            // The two relief counters are read under the mutex like every other reader's (REVIEW-RESULT's
            // nit 3): the ask runs with mu_ released, so an unlocked read here would race it.
            uint64_t asks = 0, given = 0;
            {
                std::lock_guard<std::mutex> g(mu_);
                asks = relief_asks_;
                given = relief_given_;
            }
            set_err(err, "the device arena could not back a granule at +" + std::to_string(i * gran) + " (" +
                             std::to_string(gran) + " bytes); the card is out and the give-way gave nothing" +
                             (asks != 0 ? " (" + std::to_string(given) + " bytes given)" : ""));
            return false;   // what landed by this call stays landed (vmm.hpp:67)
        }
        if (r == BackResult::broken) return false;   // err is set by back_chunk_locked
    }
    return true;
}

bool DeviceArena::give_back(size_t off, size_t len, std::string* err) {
    if (len == 0) return true;
    std::lock_guard<std::mutex> g(mu_);
    if (total_ == 0) {
        set_err(err, "the device arena is not reserved");
        return false;
    }
    if (off + len > total_) {
        set_err(err, "the device arena's give-back runs past its range");
        return false;
    }
    if (slot_overlaps(off, len)) {
        // A live sub-allocation lies inside: the caller releases it first (and its release waits for
        // the fence while a step runs - granule_arena.hpp:144's "nothing in flight").
        set_err(err, "the device arena still has live data in the range it was asked to give back");
        return false;
    }
    const size_t g0 = off / gran_;
    const size_t g1 = (off + len - 1) / gran_;
    for (size_t i = g0; i <= g1; ++i) {
        if (state_[i] == 0) continue;
        if (shape_ == DeviceArenaShape::pointer_table) {
            if (blocks_[i] != nullptr && ops_.block_free && !ops_.block_free(blocks_[i], gran_)) {
                set_err(err, "the device arena could not give a block back at +" + std::to_string(i * gran_));
                return false;
            }
            blocks_[i] = nullptr;
        } else {
            void* at = static_cast<uint8_t*>(base_) + i * gran_;
            const bool unmapped = !ops_.unmap || ops_.unmap(at, gran_);
            const bool dropped = !ops_.drop || ops_.drop(state_[i]);
            if (!unmapped || !dropped) {
                // A granule the driver would not take back stays counted rather than vanishing from
                // the Ledger (ledger.hpp:172-173's rule for a failed backend free).
                set_err(err, "the device arena could not give a granule back at +" + std::to_string(i * gran_));
                return false;
            }
        }
        state_[i] = 0;
        backed_ -= gran_;
        note(gran_, false);
    }
    return true;
}

// ---- the sub-allocation -------------------------------------------------------------------------------

bool DeviceArena::range_backed(size_t off, size_t len) const {
    if (gran_ == 0 || len == 0 || off + len > total_) return false;
    const size_t g0 = off / gran_;
    const size_t g1 = (off + len - 1) / gran_;
    for (size_t i = g0; i <= g1; ++i)
        if (state_[i] == 0) return false;
    return true;
}

bool DeviceArena::slot_overlaps(size_t off, size_t len) const {
    for (const Slot& s : slots_)
        if (s.off < off + len && off < s.off + s.bytes) return true;
    return false;
}

// Where a slot of `want` bytes stands inside the free block f (see the header): the block's front, or -
// in the pointer_table shape's one-block rule - its first whole granule when the front's partial granule
// is too short; kNoPlace when the block holds no one-block window for the slot.
size_t DeviceArena::slot_place(const FreeBlock& f, size_t want) const {
    if (shape_ != DeviceArenaShape::pointer_table) return f.off;
    if (want > gran_) return kNoPlace;   // a slot larger than one block is refused, not left crossing
    const size_t b = align_up(f.off, gran_);
    if (f.off + want <= b) return f.off;              // inside the block's first (partial) granule
    if (b + want <= f.off + f.bytes) return b;        // at the block's first whole granule
    return kNoPlace;
}

bool DeviceArena::free_find(size_t want, size_t* out_idx, size_t* out_place) const {
    for (size_t i = 0; i < free_.size(); ++i) {
        const FreeBlock& f = free_[i];
        if (f.bytes < want) continue;
        const size_t place = slot_place(f, want);
        if (place == kNoPlace) continue;   // no one-block window in this block (the pointer table's rule)
        if (!range_backed(place, want)) continue;   // room, but not backed: ensure_ahead's job
        *out_idx = i;
        *out_place = place;
        return true;
    }
    return false;
}

void DeviceArena::free_insert(size_t off, size_t bytes) {
    if (bytes == 0) return;
    size_t at = 0;
    while (at < free_.size() && free_[at].off < off) ++at;
    free_.insert(free_.begin() + static_cast<long>(at), FreeBlock{off, bytes});
    // Coalesce with the neighbours it now touches: a fragmented free list is what makes a long run
    // of grow / release fail, and merging is what keeps it from happening (with first-fit above it,
    // the arena's whole answer to fragmentation).
    for (size_t i = 0; i + 1 < free_.size();) {
        const FreeBlock& a = free_[i];
        const FreeBlock& b = free_[i + 1];
        if (a.off + a.bytes != b.off) {
            ++i;
            continue;
        }
        free_[i] = FreeBlock{a.off, a.bytes + b.bytes};
        free_.erase(free_.begin() + static_cast<long>(i + 1));
    }
}

ArenaSlot DeviceArena::alloc(size_t bytes) {
    ArenaSlot out;
    if (bytes == 0) return out;
    std::lock_guard<std::mutex> g(mu_);
    if (total_ == 0) return out;
    const size_t want = align_up(bytes, cfg_.alignment);
    size_t idx = 0;
    size_t place = 0;
    if (!free_find(want, &idx, &place)) return out;   // the backed room has no fit: ensure_ahead stayed behind
    const size_t at = free_[idx].off;
    const size_t left = at + free_[idx].bytes - place - want;
    if (left == 0)
        free_.erase(free_.begin() + static_cast<long>(idx));
    else
        free_[idx] = FreeBlock{place + want, left};
    // The pointer_table shape's one-block rule can stand the slot past the free block's front (at its
    // first whole granule); the sliver before it goes back to the free list (free_insert coalesces it
    // with whatever now touches it).
    if (place > at) free_insert(at, place - at);
    Slot s;
    s.id = next_id_++;
    s.off = place;
    s.bytes = want;
    slots_.push_back(s);
    out.id = s.id;
    out.off = s.off;
    out.bytes = s.bytes;
    out.ptr = address_of_locked(s.off);
    return out;
}

bool DeviceArena::release(uint64_t id) {
    std::lock_guard<std::mutex> g(mu_);
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].id != id) continue;
        const Slot s = slots_[i];
        if (in_step_) {
            // The fence's rule: a free beside a spinning window is the 1.3.3 stall, so this release
            // waits for the step's end and the free runs off the step's thread.
            pending_.push_back(id);
            return true;
        }
        slots_.erase(slots_.begin() + static_cast<long>(i));
        free_insert(s.off, s.bytes);
        return true;
    }
    return false;
}

void* DeviceArena::address_of_locked(size_t off) const {
    if (total_ == 0 || gran_ == 0 || off >= total_) return nullptr;
    if (shape_ == DeviceArenaShape::vmm) return static_cast<uint8_t*>(base_) + off;
    // The pointer table's ask: the block standing behind this granule, at the offset inside it.  A
    // block that is not there yet (or was given back) has no address - the caller asks again next step.
    const size_t g = off / gran_;
    if (g >= blocks_.size() || blocks_[g] == nullptr) return nullptr;
    return static_cast<uint8_t*>(blocks_[g]) + (off - g * gran_);
}

void* DeviceArena::address_of(uint64_t id) const {
    std::lock_guard<std::mutex> g(mu_);
    return address_locked(id);
}

void* DeviceArena::address_locked(uint64_t id) const {
    for (const Slot& s : slots_) {
        if (s.id != id) continue;
        return address_of_locked(s.off);
    }
    return nullptr;
}

size_t DeviceArena::slot_bytes(uint64_t id) const {
    std::lock_guard<std::mutex> g(mu_);
    for (const Slot& s : slots_)
        if (s.id == id) return s.bytes;
    return 0;
}

// ---- the step's fence ----------------------------------------------------------------------------------

void DeviceArena::step_begin() {
    std::lock_guard<std::mutex> g(mu_);
    in_step_ = true;
}

size_t DeviceArena::step_end() {
    std::lock_guard<std::mutex> g(mu_);
    in_step_ = false;
    return pending_.size();
}

size_t DeviceArena::pending_releases() const {
    std::lock_guard<std::mutex> g(mu_);
    return pending_.size();
}

size_t DeviceArena::drain_releases() {
    std::lock_guard<std::mutex> g(mu_);
    if (in_step_) return 0;   // the fence has not arrived: they wait
    size_t ran = 0;
    for (const uint64_t id : pending_) {
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].id != id) continue;
            const Slot s = slots_[i];
            slots_.erase(slots_.begin() + static_cast<long>(i));
            free_insert(s.off, s.bytes);
            ++ran;
            break;
        }
    }
    pending_.clear();
    return ran;
}

// ---- views --------------------------------------------------------------------------------------------

size_t DeviceArena::backed_bytes() const {
    std::lock_guard<std::mutex> g(mu_);
    return backed_;
}

size_t DeviceArena::live_bytes() const {
    std::lock_guard<std::mutex> g(mu_);
    size_t n = 0;
    for (const Slot& s : slots_) n += s.bytes;
    return n;
}

size_t DeviceArena::granule_count() const {
    std::lock_guard<std::mutex> g(mu_);
    return state_.size();
}

size_t DeviceArena::backed_granule_count() const {
    std::lock_guard<std::mutex> g(mu_);
    size_t n = 0;
    for (const uint64_t h : state_)
        if (h != 0) ++n;
    return n;
}

uint64_t DeviceArena::relief_asks() const {
    std::lock_guard<std::mutex> g(mu_);
    return relief_asks_;
}

uint64_t DeviceArena::relief_bytes_given() const {
    std::lock_guard<std::mutex> g(mu_);
    return relief_given_;
}

// ---- the arena's own helpers ----------------------------------------------------------------------------

void DeviceArena::note(size_t bytes, bool back) {
    if (ledger_ == nullptr || bytes == 0) return;
    if (back)
        (void) ledger_->note_alloc(Where::device, dev_, kNoNode, bytes, tag_);
    else
        (void) ledger_->note_free(Where::device, dev_, kNoNode, bytes, tag_);
}

// The relief's ask (vmm_grow.hpp:46-74's order).  The Broker is called with the arena's mutex NOT
// held: the give-way's holder may reach back into this arena (see back_granule), and the counters are
// the only state the arena keeps across the call.
size_t DeviceArena::ask_broker(ConvId conv, size_t want) {
    if (broker_ == nullptr || want == 0) return 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        ++relief_asks_;
    }
    const GrowResult result = broker_->grow(conv, Where::device, dev_, want, QuietPoint::decode_step_end);
    if (result.outcome != GrowOutcome::granted) return 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        relief_given_ += result.granted;
    }
    return result.granted;
}

void DeviceArena::close() {
    std::lock_guard<std::mutex> g(mu_);
    if (total_ == 0) return;
    for (size_t i = 0; i < state_.size(); ++i) {
        if (state_[i] == 0) continue;
        if (shape_ == DeviceArenaShape::pointer_table) {
            if (blocks_[i] != nullptr && ops_.block_free) (void) ops_.block_free(blocks_[i], gran_);
            blocks_[i] = nullptr;
        } else {
            void* at = static_cast<uint8_t*>(base_) + i * gran_;
            (void) (!ops_.unmap || ops_.unmap(at, gran_));
            (void) (!ops_.drop || ops_.drop(state_[i]));
        }
        state_[i] = 0;
        backed_ -= gran_;
        note(gran_, false);
    }
    if (shape_ == DeviceArenaShape::vmm && base_ != nullptr && ops_.free_va)
        (void) ops_.free_va(base_, total_);
    base_ = nullptr;
    total_ = 0;
    gran_ = 0;
    state_.clear();
    blocks_.clear();
    slots_.clear();
    free_.clear();
    pending_.clear();
}

}  // namespace saguaro::mem