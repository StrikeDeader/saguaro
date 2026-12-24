// src/program/conv_chunks.hpp - the conversation owns its K/V chunks; a row is a view bound at admission
// (PLAN-p3-conv-owned-kv item 1; ref/ARCH-saguaro.md 5.5; ref/SPEC-saguaro.md MEM-6, LIFE-I1, LIFE-I2, SCHED-3).
//
// Today a --batch slot owns per-card SessionState `bslot_ss[k][b]` whose VRAM window is a VmmRange, and a
// turn that comes back to another slot is COPIED in (copy_to_slot / copy_from_slot in generate.cpp).  Here the
// physical chunks belong to the CONVERSATION: each conversation keeps its chunk handles per card per state
// part, tagged in the Ledger under Owner::kv and its conversation id, charged ONCE (MEM-6).  A slot keeps a
// fixed VA window (the captured graphs keep their pointers, batch_graph_layouts); `bind(slot, conv)` maps the
// conversation's chunks into that window through VmmRange::map_range's take(), `unbind(slot)` unmaps them
// again WITHOUT freeing - the conversation keeps its bytes and its handles.  Binding happens at admission and
// resume only, never inside a step: rows never rotate (SCHED-3), so a conversation keeps its row from
// admission to IDLE or PAUSED and a second slot can never bind a conversation a slot already holds.
//
// The window is an interface, not a VmmRange, so the whole rule runs on CPU against a fake (the
// conv_chunks_test pattern): production binds a slot session's elastic VmmRange through a thin adapter, the
// test binds a recorder that stores bytes per chunk handle and proves a captured-pointer checksum survives a
// remap.  Nothing here calls a driver: the Ledger is header-only and the window is injected.
#pragma once

#include "saguaro/mem/ledger.hpp"
#include "saguaro_qfn/core/vmm.hpp"   // VmmChunk (the chunk handle type); the header is declarations only

#include <cstdint>
#include <functional>
#include <map>
#include <vector>

namespace strata::program::conv_chunks {

using saguaro::mem::ConvId;
using saguaro::mem::kNoConv;
using saguaro::mem::kNoNode;
using saguaro::mem::Ledger;
using saguaro::mem::Owner;
using saguaro::mem::Tag;
using saguaro::mem::Where;
using strata::core::VmmChunk;

/// A slot with no conversation bound (the shape of an empty row).
inline constexpr int kNoSlot = -1;

/// The physical window a row binds its state into.  Production: the slot session's elastic VmmRange
/// (include/saguaro_qfn/core/vmm.hpp), reached through a thin adapter that forwards to VmmRange::map_range /
/// unmap.  The CPU test: a fake that records the maps and unmaps and stores bytes per chunk handle, no
/// driver.  bind() maps the conversation's chunks in through map_range's take(); unbind() takes them back
/// out through unmap().
class Window {
public:
    virtual ~Window() = default;
    /// Map window chunks [lo, hi).  take() hands each an unmapped slot a physical chunk handle (0: the
    /// window would make one - bind() never lets that happen, it hands the conversation's own handles).
    virtual bool map_range(int64_t lo, int64_t hi, const std::function<VmmChunk()>& take) = 0;
    /// Unmap window chunk i and hand its physical chunk back (0: it was not mapped).  The handle is the
    /// caller's to keep or free; unbind() keeps it (the conversation owns it).
    virtual VmmChunk unmap(int64_t i) = 0;
    /// The window's chunk slots.
    virtual int64_t n_chunks() const = 0;
};

/// One conversation's physical chunks on one card, for one state part (a K/V pool, the indexer, ...).  The
/// conversation owns the handles; their bytes are charged once to its Ledger row (MEM-6) when they are
/// registered by ConvChunks::own, and never again by a bind or an unbind.
struct Part {
    std::vector<VmmChunk> handles;   ///< the conversation's chunks, in window order
};

/// The key a conversation's chunks are kept under: the card and the state part.
struct PartKey {
    int dev = -1;
    int part = 0;
    bool operator<(const PartKey& o) const {
        return dev != o.dev ? dev < o.dev : part < o.part;
    }
};

/// A registered slot: the window it shows and the card it lives on.  Set once at slot setup
/// (ConvChunks::set_slot); bind(slot, conv) reads it.
struct Slot {
    int dev = -1;
    Window* window = nullptr;
};

/// The conversation-owned K/V registry.  One per engine: it knows every conversation's chunks on every card
/// and which slot each is bound into.  A conversation's bytes are charged to it exactly once (MEM-6); binding
/// maps, unbinding unmaps, neither copies and neither re-charges.  Binding happens at admission and resume
/// only (ARCH 5.5, SCHED-3).
///
/// THREADING (REVIEW N3): the registry holds NO lock of its own - it is pure bookkeeping over four std::maps
/// and the Ledger, whose mutex is taken inside note_alloc/note_free and never nests (the registry calls them
/// holding nothing).  Today it has no caller, so no race exists; when the bind sites open (the plan's
/// amendment, 2-wiring), the admission/resume call sites must serialize against each other OR this class
/// grows a lock - the wiring plan must say which (carried in the amendment's entry conditions).
class ConvChunks {
public:
    /// `granularity` is the device's VMM chunk size in bytes (the Ledger charges each handle one chunk).
    ConvChunks(Ledger& ledger, uint64_t granularity) : ledger_(ledger), gran_(granularity) {}

    ConvChunks(const ConvChunks&) = delete;
    ConvChunks& operator=(const ConvChunks&) = delete;

    // ---- slots ---------------------------------------------------------------------------------------

    /// Register (or replace) slot `slot`: the window it shows and the card it lives on.  A slot that held a
    /// conversation is unbound first (its window keeps whatever the conversation's chunks were mapped to -
    /// the caller has already unbound or is about to).
    void set_slot(int slot, int dev, Window& window);

    /// The card a slot lives on (-1: no such slot).
    int slot_dev(int slot) const;

    // ---- the conversation's chunks -------------------------------------------------------------------

    /// Register `handles` as conversation `conv`'s chunks for (dev, part), charging their bytes to the
    /// conversation's Ledger row exactly once (Owner::kv, MEM-6).  Re-registering (conv, dev, part) gives the
    /// old handles back through `out` (the caller frees them) and re-charges for the new ones - the
    /// conversation grew, so the charge moves with it, still counted once.
    /// A slot that shows the conversation is UNBOUND FIRST (REVIEW N-R5-1, the way release() does), so a
    /// re-own never leaves a window mapped to chunks the conversation no longer holds.
    /// Returns false when `granularity` is 0 (nothing can be charged), `handles` is empty, or the re-own
    /// would have to DROP old handles the caller has not taken (`out_old == nullptr` with handles already
    /// registered: the registry cannot free them, so it refuses before mutating anything - REVIEW N4).
    bool own(ConvId conv, int dev, int part, std::vector<VmmChunk> handles, std::vector<VmmChunk>* out_old = nullptr);

    /// Give conversation `conv`'s (dev, part) chunks back: unbinds a slot that holds the conversation first,
    /// hands the handles back through `out` (the caller frees them) and un-charges the Ledger.  True when a
    /// part was there to give.  False when there is no such conversation/part, or when `out == nullptr` with
    /// handles registered - the registry cannot free them, so a caller that takes none cannot give them
    /// back: it refuses before mutating anything (the same refusal own() makes - REVIEW N-R3-1).
    bool release(ConvId conv, int dev, int part, std::vector<VmmChunk>* out);

    /// The conversation's chunks for (dev, part), or null when it holds none.
    const std::vector<VmmChunk>* chunks(ConvId conv, int dev, int part) const;

    /// Every chunk the conversation holds on `dev` (all its state parts, in part order) - what bind() maps
    /// into a slot on that card.
    std::vector<VmmChunk> chunks_on(ConvId conv, int dev) const;

    // ---- binding -------------------------------------------------------------------------------------

    /// Bind conversation `conv` into slot `slot`'s window: map the conversation's chunks for the slot's card
    /// into the window's first chunks, in part order.  Maps only - it never copies and never re-charges
    /// (MEM-6).  False when the slot is not registered, the conversation holds no chunks on the slot's card,
    /// its chunks do not fit the window, or ANOTHER slot already holds the conversation (a conversation owns
    /// one row at a time, SCHED-3).  Binding a conversation a slot already holds is a no-op true.
    /// Note (REVIEW N2): the real VmmRange::map_range skips already-mapped slots, so on a partially-mapped
    /// window a bind's take() would hand the conversation's handles to the UNMAPPED slots only and the
    /// part-order layout can shift - the wiring must bind into windows it owns (carried in the plan's
    /// amendment as a 2-wiring entry condition).
    bool bind(int slot, ConvId conv);

    /// Unbind slot: unmap its window's chunks (handing them back - the conversation keeps them and its bytes;
    /// unbind frees nothing) and clear the slot's conversation.  Idempotent: an empty slot does nothing.
    void unbind(int slot);

    /// The conversation a slot shows (kNoConv: none).
    ConvId bound_conv(int slot) const;
    /// The slot a conversation is bound into (kNoSlot: none).
    int bound_slot(ConvId conv) const;
    /// How many conversations the registry holds (diagnostics).
    size_t conv_count() const { return convs_.size(); }

private:
    void unbind_locked(int slot);
    Tag tag_for(ConvId conv, int dev) const {
        Tag t;
        t.owner = Owner::kv;
        t.conv = conv;
        t.dev = dev;
        t.node = kNoNode;
        return t;
    }
    void charge(ConvId conv, int dev, size_t chunks);
    void uncharge(ConvId conv, int dev, size_t chunks);

    Ledger& ledger_;
    uint64_t gran_;                                   ///< the device's VMM chunk size (bytes per handle)
    std::map<int, Slot> slots_;                       ///< slot -> the window it shows and its card
    std::map<ConvId, std::map<PartKey, Part>> convs_; ///< conversation -> its chunks per (card, state part)
    std::map<int, ConvId> slot_conv_;                 ///< slot -> the conversation it shows
    std::map<ConvId, int> conv_slot_;                 ///< conversation -> the slot that shows it
};

}  // namespace strata::program::conv_chunks
