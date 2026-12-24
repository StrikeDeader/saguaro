// src/mm3/mm3_state_gate.hpp - the one rule for which loaded engine may set conversations aside
// (SAGUARO_MM3_SLOT_DIR, mm3_main.cpp's SlotStore), the words said when it may not, and the byte sizes
// of a conversation's file and its park image - shared by BOTH cache layouts.
//
// The resident layout (no KV streaming: every position's K / V in the VRAM caches, the shape --parallel
// runs and --kv-streaming off gives solo) saves beside the streamed one: the .bin's rows are the same
// bytes either way - the streamed path reads them out of the host copy the ring streams from, the
// resident path out of the VRAM cache over the PCIe bus - so a file written by one layout restores on
// the other, and the folder's identity string (.meta) says nothing about which wrote it.  Under
// --parallel it is per conversation: every sequence's cache is set aside as it is displaced and read
// back into a sequence whose prompt continues it.
//
// The tensor-parallel path saves too (bl5): its caches live in the --tp engine's own body, whose
// state_save / state_load gather the members' head shards into these same rows (mm3_tp.cu), so a file
// written under --tp restores on a layer-split start and the reverse.  The DSpark drafter no longer
// stands in the way (bl4): its ring rows ride the file's trailing "dspark" section (below), placed at
// their positions by the run that reads them - a restored conversation drafts against its own rows,
// and a file saved without the drafter restores with the window reset (the drafts are weak until
// `window` new positions were read, not wrong - the target verifies them); --parallel runs without the
// drafter anyway, the load turns it off with a NOTE.
//
// Host-only on purpose - tests/mm3_state_gate_test.cpp pins the rule, the notes and the sizes without a card.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace mm3 {

/// whether this loaded engine saves and restores conversations: every engine does now - the layouts are
/// not asked (above), the drafter is not asked (bl4: its ring rows ride the file's trailing "dspark"
/// section), and the tensor-parallel path carries state_save / state_load of its own (bl5: TpEngine
/// gathers the members' head shards into these same rows, mm3_tp.cu).
inline bool state_ok_rule() { return true; }

/// the engine's own words when it may not ("" when it may): SAGUARO_MM3_SLOT_DIR is ignored, and why.
/// No engine refuses now (bl5), so the words are empty - the shape stays for the caller's sake.
inline std::string state_refusal_note() { return ""; }

/// One layer's per-position file rows: K's codes, K's scales (0: a BF16 K has none), V's codes, V's
/// scales and the index keys - the .bin's order within a layer, and the park image's order alike
/// (a park writes its staged bytes in one fwrite, so the image and the file must be the same size).
struct StateRows {
    std::size_t kcb = 0, ksb = 0, vcb = 0, vsb = 0, icb = 0;
    std::size_t per_pos() const { return kcb + ksb + vcb + vsb + icb; }
};

/// the bytes of a conversation of n positions in one layer - both layouts: streamed and resident
/// write and read the same rows, out of different memory.
inline std::size_t state_layer_bytes(const StateRows& r, std::size_t n) { return n * r.per_pos(); }

/// the bytes of a conversation's .bin (and of its park's staged image): every layer's rows, back to back.
inline std::size_t state_file_bytes(const StateRows& r, std::size_t n, std::size_t layers) {
    return state_layer_bytes(r, n) * layers;
}

// ---- (bl5) the tensor-parallel head order.  The .bin's rows hold every layer's ALL n_kv KV heads per
// position (the layer-split path's caches do); a --tp run's caches hold them cut over the group's
// members - member m the global heads [m*mkv, (m+1)*mkv) (mkv = n_kv / t: the cut upload_slice makes
// of k_proj / v_proj), its cache rows [rows][mkv][cb], cb one head's bytes of the array.  The gather /
// scatter helpers below move one position's rows between the file's full rows and the members'
// shards - the one rule the --tp path's save and load share (mm3_tp.cu), so a file written under
// --tp restores on a layer-split start and the reverse.  Host-only, pinned in the test below.

/// the bytes of one member's shard of a row: mkv heads of cb bytes each.
inline std::size_t tp_shard_bytes(int mkv, std::size_t cb) { return (std::size_t) mkv * cb; }

/// the offset of member m's shard within a full row: the members' shards sit back to back in member
/// order, member m's at m * mkv * cb.
inline std::size_t tp_shard_at(int m, int mkv, std::size_t cb) {
    return (std::size_t) m * tp_shard_bytes(mkv, cb);
}

/// gather one position's full row - every KV head, the t members' shards back to back in member order
/// (src[m]: that member's shard of mkv * cb bytes) - into dst.
inline void tp_gather_row(std::uint8_t* dst, std::uint8_t* const* src, int t, int mkv, std::size_t cb) {
    for (int m = 0; m < t; ++m) std::memcpy(dst + tp_shard_at(m, mkv, cb), src[m], tp_shard_bytes(mkv, cb));
}

/// the reverse: one position's full row from the file scattered back into the t members' shards.
inline void tp_scatter_row(std::uint8_t* const* dst, const std::uint8_t* src, int t, int mkv, std::size_t cb) {
    for (int m = 0; m < t; ++m) std::memcpy(dst[m], src + tp_shard_at(m, mkv, cb), tp_shard_bytes(mkv, cb));
}

// ---- (bl4) the trailing "dspark" section: the DSpark drafter's ring rows, after the target's
// layers.  A 40-byte header - five u64s in the host's order, as MetaFmt's fields are - then the
// rows: per draft layer K's rows in position order, then V's; a row is kv = n_kv * hd BF16 values.
// Position order, not ring order: a file restores on a ring of another size (the rows are placed at
// pos % ring by the run that reads them).  `rows` is what the save actually wrote: min(n, window)
// in the ordinary case, less when the drafter's valid run is shorter - a restore without a section
// marks the window empty (Draft::reset), and rows never written are another conversation's bytes,
// which are not saved.  An old file (no section) and a file whose section this draft's geometry
// does not match restore with the window reset; a section on a run without the drafter is never
// reached - the target's rows end the read and the caller closes the file.
struct DsparkSection {
    std::uint64_t magic = 0, window = 0, kv = 0, layers = 0, rows = 0;
};

inline constexpr std::uint64_t kDsparkMagic = 0x314b505344334d4dull;   // "MM3DSPK1"
inline constexpr std::size_t kDsparkHeaderBytes = 40;

/// the header's bytes into `at` (kDsparkHeaderBytes of room).
inline void dspark_header_put(const DsparkSection& s, std::uint8_t* at) {
    const std::uint64_t f[5] = {s.magic, s.window, s.kv, s.layers, s.rows};
    for (int i = 0; i < 5; ++i) std::memcpy(at + 8 * i, &f[i], 8);
}
/// the header's bytes from `at` - no validation; dspark_header_ok says whether they are one.
inline void dspark_header_get(const std::uint8_t* at, DsparkSection& s) {
    std::uint64_t f[5];
    for (int i = 0; i < 5; ++i) std::memcpy(&f[i], at + 8 * i, 8);
    s.magic = f[0];
    s.window = f[1];
    s.kv = f[2];
    s.layers = f[3];
    s.rows = f[4];
}
/// whether a header read back is one this codec wrote with numbers a run can hold (the magic, and
/// every field within what a draft's geometry and a conversation can reach).
inline bool dspark_header_ok(const DsparkSection& s) {
    return s.magic == kDsparkMagic && s.window > 0 && s.window <= (1ull << 24) && s.kv > 0 && s.kv <= (1ull << 20) &&
           s.layers > 0 && s.layers <= (1ull << 16) && s.rows <= s.window;
}
/// the section's bytes for a header: the header, then the rows (layers * 2 * rows * kv BF16 values).
inline std::size_t dspark_section_bytes(const DsparkSection& s) {
    return kDsparkHeaderBytes + (std::size_t) s.layers * 2 * (std::size_t) s.rows * (std::size_t) s.kv * 2;
}

}  // namespace mm3
