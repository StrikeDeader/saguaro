// models/glimmer/kernels/glm_read_split.hpp - the arithmetic of the split global read (glm_read_split.cuh), shared by the
// kernel, its launch, the plan and the CPU test.
#pragma once

#include "saguaro/kernels/f16_bits.hpp"   // MAYA_HD

#include <cstddef>
#include <cstdint>

namespace glimmer::kernels {

inline constexpr int kSplitPos = 16;          // positions (warps) a block: one block fills an SM
inline constexpr int kSplitTile = 32;         // keys a tile
inline constexpr int64_t kSplitRoom = 5;      // the partials' room, in key ranges for a full pass
inline constexpr int64_t kSplitMinTiles = 8;  // a range below this is mostly start-up

/// The INT4 unpack: word w of eight packed values holds dimensions w and w + 4, so two codes leave one shift and mask.
/// The keys, the queries and the output all use this order, slot 2w = w and 2w + 1 = w + 4.
MAYA_HD inline int glm_split_dim(int slot) { return (slot >> 1) + 4 * (slot & 1); }
/// Word w as two FP16 values of 1024 + code.
MAYA_HD inline uint32_t glm_split_code_pair(uint32_t codes, int w) { return ((codes >> (4 * w)) & 0x000f000fu) | 0x64006400u; }

/// Where a tile keeps eight `o` of key `key`, in 16-byte places: the 8 keys an ldmatrix reads together stand in 8 different
/// bank groups (glm_read.cu's slot()).
MAYA_HD inline int glm_split_slot(int key, int o) { return key * 16 + (o ^ (key & 7)); }

/// How many of tile `tile`'s keys the row that sees keys [0, hi] takes, 0 .. kSplitTile.
MAYA_HD inline int glm_split_visible(int64_t hi, int64_t tile) {
    const int64_t c = hi + 1 - tile * kSplitTile;
    return c <= 0 ? 0 : c >= kSplitTile ? kSplitTile : (int) c;
}
/// Range s of `splits` over `tiles`.
MAYA_HD inline int64_t glm_split_begin(int64_t tiles, int64_t splits, int64_t s) { return s * tiles / splits; }

/// The key ranges for m positions over `len` keys on a card of `units` SMs with room for `room` blocks of partials: the
/// fewest that leave the smallest share of the SMs idle in the launch's last round.
inline int64_t glm_split_count(int64_t len, int64_t m, int64_t n_kv, int64_t units, int64_t room) {
    const int64_t blocks = (m + kSplitPos - 1) / kSplitPos * n_kv, tiles = (len + kSplitTile - 1) / kSplitTile;
    int64_t most = tiles / kSplitMinTiles;
    if (most > 64) most = 64;   // (the merge's most)
    if (blocks > 0 && most > room / blocks) most = room / blocks;
    int64_t best = 1;
    double fill = 0.0;
    for (int64_t s = 1; s <= most; ++s) {
        const int64_t b = blocks * s, rounds = (b + units - 1) / units;
        const double f = (double) b / (double) (rounds * units);
        if (f > fill + 1e-9) best = s, fill = f;
    }
    return best;
}
/// The partials' room for passes of up to m positions: in blocks, and in bytes.
inline int64_t glm_split_room(int64_t m, int64_t n_kv) { return kSplitRoom * ((m + kSplitPos - 1) / kSplitPos) * n_kv; }
inline size_t glm_split_bytes(int64_t m, int64_t n_kv, int64_t gqa, int64_t head_dim) {
    return (size_t) (glm_split_room(m, n_kv) * kSplitPos * gqa * (2 + head_dim)) * sizeof(float);
}

}  // namespace glimmer::kernels
