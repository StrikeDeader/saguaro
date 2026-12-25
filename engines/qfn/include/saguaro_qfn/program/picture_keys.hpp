// include/saguaro_qfn/program/picture_keys.hpp - a picture request's keys (header-only, CPU): a picture is its place in
// the prompt and its key, the hash of its grid and of its embeddings (or of the server's key for it, #2228).
#pragma once

#include "saguaro_qfn/core/conversation_cache.hpp"   // strata::core::ConversationImageKey

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::program {

/// FNV-1a 64, as conv/checkpoint.hpp's fnv1a: the keys of the saved conversations are compared with these.
inline uint64_t picture_hash(const void* data, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* p = (const uint8_t*) data;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}
inline uint64_t picture_grid_hash(int64_t n, int64_t nx, int64_t ny) {
    const int64_t grid[3] = {n, nx, ny};
    return picture_hash(grid, sizeof grid);
}

/// The keys of the prompt's pictures, read from the request's embeddings file without keeping its rows.  false: the
/// file cannot be read or does not fit the prompt (the read refuses the request with its own words).
inline bool read_picture_keys(const std::string& path, const std::vector<int32_t>& prompt, int32_t image_pad,
                              const std::vector<uint64_t>& server_keys, std::vector<core::ConversationImageKey>& out) {
    out.clear();
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    std::vector<uint64_t> grid, rows;
    std::vector<int64_t> cells;
    std::vector<char> buf((size_t) 1 << 20);
    int32_t hdr[5];
    bool ok = true;
    for (size_t got; ok && (got = std::fread(hdr, sizeof(int32_t), 5, f)) != 0;) {
        ok = got == 5 && hdr[0] == 0x31455653 && hdr[1] > 0 && hdr[4] > 0;
        if (!ok) break;
        uint64_t h = picture_grid_hash(hdr[1], hdr[2], hdr[3]);
        grid.push_back(h);
        cells.push_back(hdr[1]);
        for (size_t left = (size_t) hdr[1] * (size_t) hdr[4] * sizeof(float); ok && left > 0;) {
            const size_t n = std::min(left, buf.size());
            ok = std::fread(buf.data(), 1, n, f) == n;
            if (ok) h = picture_hash(buf.data(), n, h);
            left -= n;
        }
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
