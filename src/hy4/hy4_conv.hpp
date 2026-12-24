// src/hy4/hy4_conv.hpp - saguaro-hy4's saved conversation files (Model::state_save / state_load, hy4_main.cpp's
// HY4_SLOT_DIR folder): the arithmetic of what a file holds and where a start puts it back - no GPU, so
// tests/hy4_conv_test.cpp can drive it (the house pattern of hy4_ring.hpp and hy4_snap.hpp; the engine side is
// hy4_model.cu).
//
// conv2 (1.2.7): an indexed layer's latent rows stand in the file in POSITION order [0, n) whatever layout wrote
// them - VRAM (no streaming), the pinned rows with the VRAM ring's newest ones beside them (KV streaming), or the
// spill tier plus the spill drive (KV spill) - so a start reads the same bytes back into whatever layout it runs.
// The rings' rows (the sliding-window layers' latent rows, the indexer's value | gate rows and the head ring's
// trunk states the MTP block reads) are the window the rings still held at the save: [lo, n) with lo = save_lo.
// The MTP block's rows, when the save ran with a drafter loaded, trail the trunk's: the block is a layer of its
// own and its rows stand valid for [0, md), zeros past - behind its mark they were never written, and a start
// loading the file with its drafter on re-derives what it lacks at the next draft step (draft() from the head
// ring, which the file carries too; a file saved without a drafter leaves mtp_done 0 and the same re-derivation).
// A file of N positions reads back as its first n (a request continuing part of it) where resume_ok holds: the
// window a forward at n reads stands in the file's ring rows, and the drafter's mark comes back cut to n - the
// block's rows the prefix holds stand, what the cut leaves out re-derives at the next draft step like a
// blockless file's.
#pragma once

#include <algorithm>
#include <cstdint>

namespace hy4 {
namespace conv {

// The file's magic: "HY4CONV2".  conv1 (the 1.2.6 file: no streamed rows, no drafter's rows, no head ring) is
// not read - its folder entry fails the identity in the .meta (state_id says conv2) and goes as a stale file.
constexpr char kMagic[8] = {'H', 'Y', '4', 'C', 'O', 'N', 'V', '2'};

// The header words after the magic (int64 little endian as they are written): n_file, lo, n_layer, flags, md.
constexpr int kHeaderWords = 5;
constexpr int64_t kFlagMtp = 1;          // (the file carries the MTP block's rows, between the trunk and the ring)
constexpr int64_t kFlagMtpSwa = 2;       // (that block was a sliding-window layer: ring rows [lo, n), not latent
                                         //  rows [0, n) plus pools - the file says in its own words how the block
                                         //  was written, so a start without a drafter skips the right span of a
                                         //  pack that declares its MTP layer swa; the packs of today do not)
constexpr int64_t kKnownFlags = kFlagMtp | kFlagMtpSwa;

// The first position a save's ring rows start at: the lowest position the rings still hold of the conversation
// [0, end) - ring_lo never drops below it across rewinds (#1091), and the ring itself covers end - rows.  `end`
// is the end the caches run to, which is what the rings physically hold: a save of a shorter prefix (a drafter
// left its rejected drafts' rows past the conversation, end runs past its n) takes its ring rows from save_lo of
// that end - the rows below it are the ones those drafts wrote over.
inline int64_t save_lo(int64_t ring_lo, int64_t end, int64_t rows) {
    return std::max<int64_t>(ring_lo, std::max<int64_t>(0, end - rows));
}

// The part of a read-back header that says "not a conversation of this model and length": the layer count, the
// file's length against the read-back length and the context, the ring rows the file claims against the start's
// ring, flags this format must know, and the MTP count standing within the file's own length (the save's
// mtp_valid(mtp_done, n_save) guarantees it: mtp_done tracks the conversation's end while the drafter drafts, so
// a read-back of a prefix sees md above its n - that is the file saved mid-draft, not a damaged one, and the
// load clamps the mark to n).  The window's reach is the separate resume_ok - the one a request that merely
// starts too far back in the file takes.
inline bool load_ok(int64_t n, int64_t n_file, int64_t lo, int64_t n_layer, int64_t md, int64_t flags,
                    int64_t want_layers, int64_t max_ctx, int64_t ring) {
    if (n_layer != want_layers) return false;
    if (n_file <= 0 || n <= 0 || n > n_file || n > max_ctx) return false;
    if (lo < 0 || lo > n_file) return false;
    if (n_file - lo > ring) return false;
    if ((flags & ~kKnownFlags) != 0) return false;
    if ((flags & kFlagMtpSwa) != 0 && (flags & kFlagMtp) == 0) return false;   // (the block's swa bit rides it)
    return md >= 0 && md <= n_file;
}

// Whether the file's ring rows [lo, n_file) can carry a forward at the prefix n: the `back` positions its window
// reads before it (max(n_swa, ix_kpool) - 1, the same reach hy4_ring.hpp keeps) stand in the file - clamped at 0,
// a conversation shorter than the window resumes at its next token.
inline bool resume_ok(int64_t n, int64_t lo, int64_t back) {
    return std::max<int64_t>(0, n - back) >= lo;
}

// A streamed indexed layer's parts of the positions [0, n): the VRAM ring holds the newest res rows, from
// vram_ring_start up; the host's rows hold the positions from host_tier_start up in their newest-tier slots
// p % hres (with spill - below it the rows wait on the drive), or every position at its own place (without).
inline int64_t vram_ring_start(int64_t n, int64_t res) { return std::max<int64_t>(0, n - res); }
inline int64_t host_tier_start(int64_t n, int64_t hres) { return std::max<int64_t>(0, n - hres); }

// The save side of a spilled layer: where the row of position p stands, given the tag its newest-tier slot
// carries and the mark below which the drive holds the rows.  Gone: neither (the conversation moved past its own
// rows - the engine says so as a bug, as slot_save does).
enum class RowSrc { Ram, Drive, Gone };
inline RowSrc row_src(int64_t tag, int64_t p, int64_t done) {
    if (tag == p) return RowSrc::Ram;
    return p < done ? RowSrc::Drive : RowSrc::Gone;
}

// The MTP block's rows a save may take of a conversation of n positions: the ones its cache really holds.  Past
// the drafter's mark the rows were never written: the file says zeros, the next draft step re-derives its own.
inline int64_t mtp_valid(int64_t mtp_done, int64_t n) { return std::min<int64_t>(mtp_done, n); }

// The serve loop's displacement decision (hy4_main.cpp: a request whose prompt does not continue the cached
// conversation is about to drop it past `from`): write that conversation (n_state tokens) out first, when it is
// worth a file (at least min_tokens long, and the request leaves more than half that behind unused), holds no
// pictures, and the caches still hold its rows.  The rows condition is n_state <= end, not equality: a loaded
// drafter leaves its REJECTED drafts' rows in the caches at positions [n_state, end) - end tracks the rows the
// last verification forward read, the conversation ends at its last real token - and a conversation is exactly
// as restorable from its first n_state rows with those stale ones past them as without them (state_save saves
// [0, n_state) rows, mtp_valid cuts the block to the same span, and the file's rows are positions, so streaming,
// the spill tier and the drafter's layout all ride it either way).  end below n_state: the caches hold less than
// the serve loop's token list claims - nothing trustworthy to save.
inline bool save_on_displace(int64_t from, int64_t n_state, int64_t end, int64_t min_tokens, bool pics) {
    return from + min_tokens / 2 < n_state && n_state >= min_tokens && !pics && n_state <= end;
}

}  // namespace conv
}  // namespace hy4
