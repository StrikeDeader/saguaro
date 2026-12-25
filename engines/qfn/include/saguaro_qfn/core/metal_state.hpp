// engines/qfn/include/saguaro_qfn/core/metal_state.hpp - MU-6b: the Metal decode window's eight state parts, DECLARED
// in the form the conversation store consumes (ref/DESIGN-metal-unify.md section 2 rule 2: "State is declared,
// not owned by the window.  MetalStep's ModelSpec::state declares its parts ... The store saves and restores parts
// through mem copies (ARCH 3: 'the model never writes sessions').  window_checkpoint_* and kv_pools are deleted.").
//
// The eight parts are the design's, in the design's order - the same eight strata::core::StatePart names
// step.hpp declares (MU-6a), here as saguaro::model::StatePart entries (runtime/conv's Store reads a
// ModelSpec::state, one entry per part):
//
//   kv_q8        K and V int8, 512 + 512 bytes a cell, per QSA layer
//   kv_scale     the K and V int8 scales, 16 + 16 bytes a cell, per QSA layer
//   pooled       the pooled index rows, 128 bytes a cell, per QSA layer
//   gdn          the GDN recurrence state (fixed)
//   conv_hist    the GDN conv history (fixed)
//   ple_hist     the PLE history (fixed)
//   indexer_tail each QSA layer's indexer tail (fixed)
//   mtp_kv       the MTP drafter's K/V - the same as the kv parts, one set per drafting conversation
//
// THE FIGURES.  The per-cell parts take their bytes-per-cell from step.hpp's state_part_bytes_per_cell (512+512,
// 16+16, 128 - the pooled figure settled by the MSL stride, at the part below).  The fixed parts' sizes are
// the Metal decode window's own (engines/qfn/metal/src/engine/window.cpp), read off the compiled geometry
// (saguaro_qfn/core/compiled_geo.hpp, set once at load by select()): slot_alloc's per-slot buffers and
// checkpoint_save's byte counts.  The mapping, and the two figures MU-6b flagged for the store unit, are at each
// part below - both are now settled (qfn-mu6b-2): pooled at 128 a cell, indexer_tail at the family's declared
// (session) shape, the window's checkpoint shape a superset of it.
//
// PURE (ARCH 3): this header declares; it allocates nothing, touches no device, reads no environment.  The parts
// are DECLARED here, not owned by the window: the store saves and restores them through mem copies, and a saved
// conversation stays backend-specific (the layouts differ; D-013 accepts drops).  Nothing consumes them yet -
// wiring the store to the Metal window's conversations, and deleting the window's own slots/checkpoints, is MU-6's
// store unit (REPORT-qfn-mu6b-metal-step.md names why it is not this branch) - so this is the declaration
// section 2 rule 2 asks for, the foundation the store wiring builds on.
#pragma once

#include "saguaro/model/model.hpp"

#include "saguaro_qfn/core/compiled_geo.hpp"
#include "saguaro_qfn/core/step.hpp"

#include <vector>

namespace strata::core {

/// The Metal decode window's state parts as the runtime's ModelSpec::state (runtime/conv's Store: one entry per
/// part, the design's order).  The geometry the fixed parts' sizes come from is strata::geo's (compiled_geo.hpp),
/// set at load by select() - as the window itself reads it (window.cpp's geo aliases).  Call it after select().
inline std::vector<saguaro::model::StatePart> metal_state_parts() {
    using SP = saguaro::model::StatePart;
    using Tier = saguaro::model::Tier;

    const int qsa = geo::kQsaLayers;    // the QSA (attention) layers: one K/V set, one indexer tail each
    const int ngdn = geo::kGdnLayers;   // the GDN layers: one recurrence state and conv history each

    // The window's fixed-part figures (window.cpp slot_alloc / checkpoint_save), off the compiled geometry:
    //   gst per GDN layer   4 * 128 * kVHeads * 128   (slot_alloc's x->gst; checkpoint_save's gs)
    //   ghist per GDN layer 4 * kC * 3                (slot_alloc's x->ghist; checkpoint_save's hs, the current hp)
    //   pleHist             4 * 9 * kHCD              (slot_alloc's x->pleHist; checkpoint_save's c.ple)
    //   tail per QSA layer  4 * 4 * 128               (checkpoint_save's ts: the [4][128] persistent tail rows)
    //   dead per QSA layer  4 * 128                   (checkpoint_save's dsz: the dead keys)
    const uint64_t gdn_layer = 4ull * 128 * (uint64_t) geo::kVHeads * 128;
    const uint64_t conv_layer = 4ull * (uint64_t) geo::kC * 3;
    const uint64_t ple = 4ull * 9 * (uint64_t) geo::kHCD;
    const uint64_t tail_layer = 4ull * 4 * 128;
    const uint64_t dead_layer = 4ull * 128;

    std::vector<SP> out;

    // -- the per-cell parts (per QSA layer).  bytes_per_cell is step.hpp's committed figure; `layers` is the
    //    part's extent over the model's layers (the QSA layers).  The window holds each QSA layer's K and V as
    //    separate buffers (kq, vq; ksc, vsc) and pooled as one - whether the store lays a part out as one run or
    //    one run per buffer (StatePart::blocks) is the store unit's call, measured against the window's layout. --
    auto per_cell = [&](const char* name, StatePart part) {
        SP p;
        p.name = name;
        p.tiers = Tier::vram;
        p.bytes_per_cell = state_part_bytes_per_cell(part);
        p.fixed_bytes = 0;
        p.layers = saguaro::model::LayerRange{0, qsa};
        out.push_back(p);
    };
    // kv_q8: kq + vq, 512 + 512 a cell (window.cpp kv_cell_bytes's figure)
    per_cell("kv_q8", StatePart::kKvQ8);
    // kv_scale: ksc + vsc, 16 + 16 a cell
    per_cell("kv_scale", StatePart::kKvScale);
    // pooled: the pooled index rows - 128 bytes a cell, per QSA layer.  SETTLED (qfn-mu6b-2): the MSL stride is
    // the referee - qsa.metal's qsa_prep writes pooled[b * ID + tid] at ID = 128 floats (one 512-byte row per
    // idx_block = 4 cells = 128 a cell), qsa.hpp's contract reads "(max_cells/idx_block + 1, idx_dim) f32", and
    // the window's own kv_cell_bytes counts 128 a cell with slot_alloc sizing 4 * (max_cells/4 + 2) * 128 bytes
    // (~128 a cell).  MU-6a's first figure (128 per four cells, 32 a cell) misread the block-row stride; step.hpp
    // now carries 128 and this declaration follows it.  SAGUARO_IDX_FP16 (HIP-only, opt-in) halves it - the
    // family's declaration (qfn_spec.hpp) takes the fp32 default.
    per_cell("pooled", StatePart::kPooled);

    // -- the fixed parts (the design's rule 2: fixed_bytes, moved whole).  `layers` is left empty: these are
    //    per-layer-count states, not one layer range. --
    auto fixed = [&](const char* name, uint64_t bytes) {
        SP p;
        p.name = name;
        p.tiers = Tier::vram;
        p.bytes_per_cell = 0;
        p.fixed_bytes = bytes;
        out.push_back(p);
    };
    // gdn: the GDN recurrence state, one gst per GDN layer
    fixed("gdn", (uint64_t) ngdn * gdn_layer);
    // conv_hist: the GDN conv history, the current hp's ghist per GDN layer (checkpoint_save's hs)
    fixed("conv_hist", (uint64_t) ngdn * conv_layer);
    // ple_hist: the PLE history (one set, not per layer)
    fixed("ple_hist", ple);
    // indexer_tail: each QSA layer's indexer tail rows and dead keys (the checkpoint's ts + dsz; the design's
    // one "indexer_tail" part covers both the window saves for the indexer).  SETTLED (qfn-mu6b-2): the store's
    // part figure is the family's declared (session) shape - (idx_block - 1) x idx_dim tail floats + idx_dim
    // dead floats a layer (qfn_spec.hpp; layer.cpp's qsa_state_bytes) - and this figure is the window's
    // checkpoint shape, a superset of it: the window's ring is [idx_block][idx_dim] (ts = 4 * 4 * 128 bytes),
    // one row more than the session's.  The extra row is the block's 4th cell, which BOTH backends pool on
    // completion and the session never stores in the tail (native_qsa_indexer.cu writes `slot < R - 1` rows;
    // qsa.metal pools at (cell & 3) == 3) - so the declared 3-row tail is the live state and the window's 4th
    // ring row is redundant with pooled.  This figure stays the window's own checkpoint_save shape until the
    // deletions retire it; the store unit's Metal binding maps the declared shape onto the ring (the MSL
    // kernel reads the ring's 4 slots at a block completion - the binding keeps slot 3 consistent across a
    // restore, the store unit's call, flagged for the Mac round).
    fixed("indexer_tail", (uint64_t) qsa * (tail_layer + dead_layer));

    // -- mtp_kv: the MTP drafter's K/V (window.cpp's mkq_/mvq_/mksc_/mvsc_/mpooled_), the same as the kv parts,
    //    one set per drafting conversation.  Declared here as one per-cell part carrying the kv parts' combined
    //    bytes-per-cell; the store unit gives it to a drafting conversation only (DRAFT-3: the drafter's parts
    //    included). --
    SP mtp;
    mtp.name = "mtp_kv";
    mtp.tiers = Tier::vram;
    mtp.bytes_per_cell = state_part_bytes_per_cell(StatePart::kKvQ8) + state_part_bytes_per_cell(StatePart::kKvScale) +
                         state_part_bytes_per_cell(StatePart::kPooled);
    mtp.fixed_bytes = 0;
    mtp.layers = saguaro::model::LayerRange{0, qsa};
    out.push_back(mtp);

    return out;
}

}  // namespace strata::core