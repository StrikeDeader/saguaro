// models/nemochonk/model/nc_state.hpp - a NemoChonk conversation's state parts (N1.1; ARCH 3's KvView, 5.5: the
// conversation's state is the runtime's, the model reads and writes it only through the views a call hands it).
//
// The parts, in the declaration's order (nc_spec.hpp turns them into StateParts; the layout inside each region
// is this file's):
//
//   per attention block b (the trunk's DSA blocks, then the MTP head's when the drafter is on), per cell:
//     kv.<b>            int8 (Ken Q5): K's dim codes, V's dim codes, K's then V's f32 block scales - mqa.hpp's
//                       quant_kv_token row, 528 B at Nano's 256; tiers both (Q7: rows past a VRAM window go to
//                       host RAM - N1.4; this row binds split == 0 only and names the refusal)
//     index_keys.<b>    the indexer key's dim int8 codes (dsa.hpp's quant_key), VRAM (Q7)
//     index_scales.<b>  its one f32 scale, VRAM - a part of its own so the codes stay the dense rows
//                       index_scores_i8 reads (codes + scales = section 3's 132 B a cell)
//   per GDP block b, fixed:
//     gdp.<b>           the recurrent state (d, h, v) f32 then the conv history ((K-1), C) f32; tiers both
//     gdp_window.<b>    (windows on) the verify window: the state + conv at each of the last decode step's
//                       token boundaries, max_window + 1 slots; VRAM, transient (a stale window is never read:
//                       nc_meta says whether it holds the conversation's last step).  N2's replay arm writes
//                       the same slots' widths: the base state in slot 0, the conv at every boundary, and the
//                       boundary's staged scan inputs in the state halves (nc_meta's rollback names the mode)
//   mtp_h               (drafter on) the trunk's h row the MTP head's next entry reads, then the window's
//                       max_window + 1 rows of it; VRAM, fixed
//   nc_meta             host, fixed 64 B: the depth the recurrent parts hold, the window's base and count.
//                       The K/V needs no depth (a call's pos says where it writes); the GDP state cannot be
//                       rewound without knowing which position it holds.
//
// The f32 reference stores (f32_kv, f32_keys) are the correctness paths the tiny goldens judge at the f32 bar -
// kv.<b> holds K as f32 rows and kv_v.<b> V; index_keys.<b> the f32 keys with no index_scales.  They are never
// a serving format (Q5): the factory never selects them.
//
// This file allocates nothing of a conversation's own except in PartArena - the stand-in runtime the tests and
// the card harness use (the runtime proper allocates the parts from the spec and moves them as bytes).  No kernel
// runs here, so the gpu::fake state test compiles it as it is.
#pragma once

#include "nemochonk/loader/gguf_loader.hpp"
#include "nemochonk/model/nc_dev.hpp"
#include "saguaro/model/model.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nemochonk::model {

namespace sm = saguaro::model;

enum class PartKind : uint8_t { kv, kv_v, index_keys, index_scales, gdp, gdp_window, mtp_h, meta };

struct PartDesc {
    std::string name;
    PartKind kind = PartKind::kv;
    int block = -1;   // the GGUF block (-1: the whole model's)
    int slot = -1;    // the attention / GDP slot it belongs to (flat under a TP placement: block slot x tp + member)
    int member = 0;   // the TP group member the part belongs to (PLAN-nc-speed-ep: a GDP part is one member's
                      // head share, a DSA block's K/V / indexer parts are the group's replicated copies)
    uint64_t per_cell = 0, fixed = 0;
    sm::Tier tier = sm::Tier::vram;
};

struct StateLayout {
    bool f32_kv = false;     // the f32 reference K/V (kv.<b> K rows, kv_v.<b> V rows)
    bool f32_keys = false;   // the f32 reference indexer keys (index_keys.<b> f32 rows, no index_scales)
    uint32_t format() const { return (f32_kv ? 1u : 0u) | (f32_keys ? 2u : 0u); }
    bool mtp = false;          // the MTP head's attention slot is the last one, and mtp_h exists
    bool windows = false;      // decode steps wider than one token (drafts) keep a verify window
    int max_window = 1;        // tokens a row at most (1 + drafts)
    int n_attn = 0, n_gdp = 0;
    int tp = 1;                // the placement's TP width (PLAN-nc-speed-ep): the parts of a TP placement are
                               // per-member - a GDP block's state one member's head share, a DSA block's
                               // K/V / indexer parts the group's replicated copies; 1: single / layer_split
    int kv_dim = 0, key_dim = 0;
    int64_t gdp_elems = 0, conv_elems = 0, h_dim = 0;
    int64_t gdp_elems_m = 0, conv_elems_m = 0;   // one TP member's state / conv elems (the whole at tp 1)
    std::vector<int> attn_blocks, gdp_blocks;
    std::vector<PartDesc> parts;

    int kv_blocks() const { return (kv_dim + 127) / 128; }   // dsa.hpp's kKvBlock
    // the attention stores' row strides (bytes) inside their per-cell parts
    size_t kv_row() const { return f32_kv ? (size_t) kv_dim * 4 : (size_t) 2 * kv_dim + (size_t) 2 * kv_blocks() * 4; }
    size_t key_row() const { return f32_keys ? (size_t) key_dim * 4 : (size_t) key_dim; }
    size_t gdp_slot_bytes() const { return (size_t) (gdp_elems + conv_elems) * 4; }
    // the flat slot counts under a TP placement (the MTP block's parts are the last stage's rank 0's alone)
    int n_attn_slots() const { return (n_attn - (mtp ? 1 : 0)) * tp + (mtp ? 1 : 0); }
    int n_gdp_slots() const { return n_gdp * tp; }
    size_t gdp_slot_bytes_m() const { return (size_t) (gdp_elems_m + conv_elems_m) * 4; }
};

// The layout of a geometry: f32_kv / f32_keys (tests only), mtp (the drafter on and the pack carries the head), windows
// (steps wider than one token: the drafter or prompt lookup), max_window (1 + the deepest draft), tp (the
// placement's TP width, PLAN-nc-speed-ep: 1 - single / layer_split - the parts as before; > 1 - tp / tp-stages -
// the GDP parts per member (each the member's h / tp heads' state and conv share) and the DSA block's K/V /
// indexer parts replicated per member; the MTP block's parts the last stage's rank 0's alone).
StateLayout make_layout(const loader::Geometry& g, bool f32_kv, bool f32_keys, bool mtp, bool windows,
                        int max_window, int tp = 1);

// Each block's VRAM state at a serving shape, for the layer split's balance (nc_place.hpp cut_by_bytes): `rows`
// conversations at `ctx` positions, a Tier::both per-cell part at min(ctx, window) cells (the host's K/V window;
// window <= 0: all ctx), the fixed parts x rows. Index b: trunk block b; the MTP block's at n_trunk. The int8 layout
// with the drafter's windows (the serving one), so describe() and bind() cut alike whatever their test options.
std::vector<uint64_t> state_balance(const loader::Geometry& g, int64_t ctx, int rows, int64_t window, int max_window);

// ---- nc_meta's 64 bytes
struct Meta {
    uint32_t magic = 0, format = 0;   // format: StateLayout::format()
    int64_t len = 0;        // positions the recurrent parts (gdp.*, mtp_h) hold
    int64_t win_base = -1;  // the last decode step's first position (-1: no window)
    int32_t win_n = 0;      // its tokens
    int32_t has_pend = 0;   // mtp_h's row 0 holds h[len - 1]
    int32_t has_pend_win0 = 0;
    int32_t rollback = 0;   // N2: the window's rollback mode - 0 snapshot (the per-position state copies),
                            // 1 replay (the positions' staged scan inputs in the state slots); a window read
                            // under the other mode is refused by name (the slots would misread)
    int32_t pad[6] = {};
};
static_assert(sizeof(Meta) == 64, "nc_meta is 64 bytes");
inline constexpr uint32_t kMetaMagic = 0x4d434e31;   // "1NCM"

// ---- one call's view of one conversation (pointers into the runtime's regions)
struct AttnSlot {
    void* kv = nullptr;     // int8: kv rows; f32_ref: K rows (under the host tier: the VRAM window, position split)
    void* kv_host = nullptr;   // N1.4: the host tier's kv rows, positions [0, split) (host memory)
    int64_t split = 0;
    void* kv_v = nullptr;   // f32_ref: V rows
    void* keys = nullptr;   // index key codes (int8) / f32 keys
    float* scales = nullptr;
    int64_t cells = 0;      // the positions every store of the slot holds
};
struct GdpSlot {
    float* state = nullptr;
    float* conv = nullptr;
    // slot j at win + j * (gdp_elems + conv_elems): the state, then the conv.  Snapshot mode: the state half of
    // slot j holds the state at the window's j-th boundary.  Replay mode (N2): slot 0 keeps the base state, the
    // other slots' state halves hold the boundary's staged scan inputs (q | k | v | decay | beta, the gdp_step's
    // own inputs, bit for bit) and the rewind replays the scan over them instead of reading a snapshot
    float* win = nullptr;
};
struct ConvView {
    Meta* meta = nullptr;
    std::vector<AttnSlot> attn;
    std::vector<GdpSlot> gdp;
    float* mtp_h = nullptr;   // row 0 the pending row, rows 1 .. max_window + 1 the window's
};

// Bind a call's KvView onto the layout: every part present and large enough, the per-cell parts in their VRAM
// region (split 0 - the host tier is N1.4's), nc_meta in host memory.  A meta that does not carry the magic (a
// fresh, unwritten part) reads as an empty conversation.
// devs (N1.2's placement: each part's card, part_devices()) when given: a device-memory region must sit on its
// part's card (a layer split's call reads every part from its block's card).
sm::Status bind_view(const StateLayout& L, const sm::KvView& kv, ConvView& out, const std::vector<int>* devs = nullptr);

// ---- the stand-in runtime: every part of one conversation allocated for `cells` positions, its views, and
// the parts' bytes out and back (the runtime's save / restore moves regions as bytes - ARCH 3).
class PartArena {
public:
    // devs: each part's card (part_devices(); empty: the current card)
    void alloc(const StateLayout& L, int64_t cells, const std::vector<int>& devs = {});
    sm::KvView kv() const { return sm::KvView{std::span<const sm::PartView>(views_)}; }
    std::vector<std::vector<uint8_t>> save() const;
    void load(const std::vector<std::vector<uint8_t>>& bytes);
    size_t device_bytes() const;

    // ---- N1.4: the host tier as the runtime will run it (ARCH 5.6) - the kv parts' rows past a VRAM window live
    // in a host region reserved for `max_cells` positions (mmap MAP_NORESERVE / VirtualAlloc MEM_RESERVE: context
    // not in use costs nothing; the rows a spill writes are committed before it writes them),
    // the index keys / scales in VRAM grown in steps of `key_step` cells; the other parts as alloc()
    void alloc_tiered(const StateLayout& L, int64_t window, int64_t max_cells, int64_t key_step,
                      const std::vector<int>& devs = {});
    // before a call that ends at position `need`: the keys grown to hold it, the kv windows' oldest rows spilled
    // to the host so that [need - window / 2, need) sits in VRAM (a verify window must be narrower)
    void ensure(const StateLayout& L, int64_t need);
    // park / restore: positions [0, used) of every part as bytes (the split folded out), back into this arena
    // at its own split (another window size restores the same conversation)
    std::vector<std::vector<uint8_t>> park(const StateLayout& L, int64_t used) const;
    void restore(const StateLayout& L, const std::vector<std::vector<uint8_t>>& bytes, int64_t used);
    int64_t split(size_t part) const { return views_[part].split; }
    size_t host_bytes_touched() const;   // the host regions' resident bytes (mincore; Windows: the committed bytes)
    ~PartArena();

private:
    struct Map {
        void* p = nullptr;
        size_t n = 0;
    };
    std::vector<Map> maps_;   // the tiered parts' host regions
    std::vector<int> devs_;
    int64_t window_ = 0, max_cells_ = 0, key_step_ = 0;
    bool tiered_ = false;
    std::vector<sm::PartView> views_;
    std::vector<dev::Buf> dev_;
    std::vector<std::vector<uint8_t>> host_;
};

}  // namespace nemochonk::model
