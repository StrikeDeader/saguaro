// include/saguaro_qfn/program/picture_keys.hpp - what the placement tells pictures apart by (header-only, CPU): a
// picture's place in the prompt and a mark, the hash of its grid and of its first rows (or of the server's key for it,
// #2228).  The marks only choose a slot: the read compares the whole keys (ImgKey) before it goes on from a state.
#pragma once

#include "saguaro_qfn/core/conversation_cache.hpp"   // strata::core::ConversationImageKey

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::program {

/// FNV-1a 64.
inline uint64_t picture_hash(const void* data, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* p = (const uint8_t*) data;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}
inline uint64_t picture_grid_hash(int64_t n, int64_t nx, int64_t ny) {
    const int64_t grid[3] = {n, nx, ny};
    return picture_hash(grid, sizeof grid);
}

/// The first bytes of a picture's rows its mark takes: the tower attends over the whole picture, so its first rows
/// already differ, and the placement runs on the serving thread (whole files: 0.1 s for 8 pictures of 1024 tokens).
inline constexpr size_t kPictureMarkBytes = 16 << 10;

/// The marks of the prompt's pictures, from the request's embeddings file.  false: the file cannot be read or does not
/// fit the prompt (the read refuses the request with its own words).
template <class Token>
bool read_picture_marks(const std::string& path, const std::vector<Token>& prompt, int32_t image_pad,
                              const std::vector<uint64_t>& server_keys, std::vector<core::ConversationImageKey>& out) {
    out.clear();
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    std::vector<uint64_t> grid, rows;
    std::vector<int64_t> cells;
    std::vector<char> buf(kPictureMarkBytes);
    int32_t hdr[5];
    bool ok = true;
    for (size_t got; ok && (got = std::fread(hdr, sizeof(int32_t), 5, f)) != 0;) {
        ok = got == 5 && hdr[0] == 0x31455653 && hdr[1] > 0 && hdr[4] > 0;
        if (!ok) break;
        uint64_t h = picture_grid_hash(hdr[1], hdr[2], hdr[3]);
        grid.push_back(h);
        cells.push_back(hdr[1]);
        const size_t bytes = (size_t) hdr[1] * (size_t) hdr[4] * sizeof(float), n = std::min(bytes, buf.size());
        ok = std::fread(buf.data(), 1, n, f) == n && std::fseek(f, (long) (bytes - n), SEEK_CUR) == 0;
        if (ok) h = picture_hash(buf.data(), n, h);
        rows.push_back(h);
    }
    std::fclose(f);
    size_t k = 0;
    for (size_t i = 0; ok && i < prompt.size();) {
        if (prompt[i] != image_pad) { ++i; continue; }
        ok = k < cells.size();
        if (!ok) break;
        out.push_back({(int64_t) i, server_keys.size() == cells.size()
                                        ? picture_hash(&server_keys[k], sizeof(uint64_t), grid[k]) : rows[k]});
        i += (size_t) cells[k++];
    }
    return ok && k == cells.size();
}

}  // namespace strata::program
