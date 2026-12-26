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
/// One picture's mark, from its rows (at least the first kPictureMarkBytes of their `bytes`) or the server's key.
inline uint64_t picture_mark(int64_t n, int64_t nx, int64_t ny, const void* rows, size_t bytes, const uint64_t* server_key) {
    const uint64_t grid = picture_grid_hash(n, nx, ny);
    return server_key != nullptr ? picture_hash(server_key, sizeof *server_key, grid)
                                 : picture_hash(rows, std::min(bytes, kPictureMarkBytes), grid);
}

/// The 64-bit place in a file (an embeddings file of many pictures passes 2 GiB).  A seek past the end fails.
inline int64_t file_at(std::FILE* f) {
#ifdef _WIN32
    return (int64_t) _ftelli64(f);
#else
    return (int64_t) ftello(f);
#endif
}
inline bool file_goto(std::FILE* f, int64_t at, int from) {
#ifdef _WIN32
    return _fseeki64(f, at, from) == 0;
#else
    return fseeko(f, (off_t) at, from) == 0;
#endif
}
inline bool file_seek(std::FILE* f, int64_t at) {
    if (!file_goto(f, 0, SEEK_END) || file_at(f) < at) return false;
    return file_goto(f, at, SEEK_SET);
}

/// How many pictures an embeddings file holds, from its headers alone; the file is at its start again.  0: malformed.
inline size_t count_pictures(std::FILE* f) {
    size_t k = 0;
    int32_t hdr[5];
    bool ok = file_goto(f, 0, SEEK_SET);
    for (size_t got; ok && (got = std::fread(hdr, sizeof(int32_t), 5, f)) != 0; ++k)
        ok = got == 5 && hdr[0] == 0x31455653 && hdr[1] > 0 && hdr[4] > 0 &&
             file_seek(f, file_at(f) + (int64_t) hdr[1] * hdr[4] * (int64_t) sizeof(float));
    file_goto(f, 0, SEEK_SET);
    return ok ? k : 0;
}

/// The marks of the prompt's pictures, from the request's embeddings file.  false: the file cannot be read or does not
/// fit the prompt (the read refuses the request with its own words).  `delta`: what the text after the last picture adds
/// to its cell for its position (a picture takes the longer side of its grid).
inline bool read_picture_marks(const std::string& path, const std::vector<int32_t>& prompt, int32_t image_pad,
                               const std::vector<uint64_t>& server_keys, std::vector<core::ConversationImageKey>& out,
                               int64_t* delta = nullptr) {
    out.clear();
    if (delta != nullptr) *delta = 0;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    struct Picture { int64_t n, nx, ny; size_t bytes, at; };
    std::vector<Picture> pics;
    std::vector<char> rows;   // each picture's first rows
    int32_t hdr[5];
    bool ok = true;
    for (size_t got; ok && (got = std::fread(hdr, sizeof(int32_t), 5, f)) != 0;) {
        ok = got == 5 && hdr[0] == 0x31455653 && hdr[1] > 0 && hdr[4] > 0;
        if (!ok) break;
        const size_t bytes = (size_t) hdr[1] * (size_t) hdr[4] * sizeof(float), n = std::min(bytes, kPictureMarkBytes), at = rows.size();
        rows.resize(at + n);
        ok = std::fread(rows.data() + at, 1, n, f) == n && std::fseek(f, (long) (bytes - n), SEEK_CUR) == 0;
        pics.push_back({hdr[1], hdr[2], hdr[3], bytes, at});
        if (delta != nullptr) *delta += std::max(hdr[2], hdr[3]) - (int64_t) hdr[1];
    }
    std::fclose(f);
    size_t k = 0;
    for (size_t i = 0; ok && i < prompt.size();) {
        if (prompt[i] != image_pad) { ++i; continue; }
        ok = k < pics.size();
        if (!ok) break;
        const Picture& c = pics[k];
        out.push_back({(int64_t) i, picture_mark(c.n, c.nx, c.ny, rows.data() + c.at, c.bytes,
                                                 server_keys.size() == pics.size() ? &server_keys[k] : nullptr)});
        i += (size_t) c.n;
        ++k;
    }
    return ok && k == pics.size();
}

}  // namespace strata::program
