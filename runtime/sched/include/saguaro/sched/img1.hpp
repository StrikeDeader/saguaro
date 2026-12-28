// runtime/sched/include/saguaro/sched/img1.hpp - the host's picture step's two files (host-pictures-141
// step 1): the IMG1 blob a picture request carries and the SVE1 embeddings file the family's tower
// answers.  Both formats are serve/img1.py's (the one picture ABI, P8 item 2); this is the host side's
// reader - the same limits transcribed (D-026's bounds), header-only, no device.  The families keep their
// own copies (models/glimmer/vision/glm_vision.hpp's img1_read / sve1_read, models/nemochonk/vision/
// img1.hpp): the tower's encode reads the blob itself; the host reads the HEADERS (the pictures' `start`
// positions, to place the rows) and the ANSWER (the rows, to hand the model).
//
// The IMG1 blob (little-endian):
//   int32 magic b"IMG1"; int32 count (1 .. MAX_COUNT);
//   per picture, in prompt order: int64 start (the position of the picture's first image token in the
//   prompt's ids; -1: the tower places no embeddings itself), int32 width, int32 height, then the
//   height x width x 3 RGB888 bytes.
// The SVE1 embeddings file (the tower's answer, one record per picture in prompt order):
//   int32 {magic 0x31455653, n_tokens, nx, ny, n_embd} then n_tokens x n_embd float32 rows, row-major.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace saguaro::sched {

// IMG1's limits (serve/img1.py): a blob's pictures, one side's pixels, one picture's pixels.
inline constexpr int32_t kImg1MaxCount = 4096;
inline constexpr int32_t kImg1MaxSide = 8192;
inline constexpr int32_t kImg1MaxPixels = 4194304;
inline constexpr int32_t kSve1Magic = 0x31455653;
// The host RAM the kept picture encodings take at most (HostConfig::pic_cache_bytes): booked in the host's plan.
inline constexpr uint64_t kPicCacheBytes = 512ull << 20;

// One IMG1 picture record's header (the pixels skipped: the tower reads them, the host does not).
struct Img1Header {
    int64_t start = -1;
    int32_t width = 0;
    int32_t height = 0;
};

// An IMG1 blob's picture headers, in prompt order.  False with `err`: not IMG1 (short, magic, count,
// sides, pixels) - the request's ValueError wording's counterpart, never a crash.
inline bool img1_headers(const std::string& path, std::vector<Img1Header>& out, std::string& err) {
    out.clear();
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "the picture file cannot be opened: " + path;
        return false;
    }
    struct Close {
        FILE* f;
        ~Close() { std::fclose(f); }
    } close{f};
    int32_t magic = 0, count = 0;
    if (std::fread(&magic, 4, 1, f) != 1 || std::fread(&count, 4, 1, f) != 1) {
        err = "not an IMG1 picture file (short header)";
        return false;
    }
    if (magic != 0x31474d49) {   // "IMG1"
        err = "not an IMG1 picture file (magic)";
        return false;
    }
    if (count < 1 || count > kImg1MaxCount) {
        err = "an IMG1 file claims " + std::to_string(count) + " pictures: IMG1 reads 1 .. " +
              std::to_string(kImg1MaxCount);
        return false;
    }
    for (int32_t i = 0; i < count; ++i) {
        int64_t start = -1;
        int32_t w = 0, h = 0;
        if (std::fread(&start, 8, 1, f) != 1 || std::fread(&w, 4, 1, f) != 1 || std::fread(&h, 4, 1, f) != 1) {
            err = "not an IMG1 picture file (short record)";
            return false;
        }
        if (w < 1 || w > kImg1MaxSide || h < 1 || h > kImg1MaxSide) {
            err = "an IMG1 picture is " + std::to_string(w) + " x " + std::to_string(h) +
                  ": IMG1 reads sides of 1 .. " + std::to_string(kImg1MaxSide);
            return false;
        }
        if ((int64_t) w * h > kImg1MaxPixels) {
            err = "not an IMG1 picture file (pixels)";
            return false;
        }
        out.push_back(Img1Header{start, w, h});
        if (std::fseek(f, (long) w * h * 3, SEEK_CUR) != 0) {
            err = "not an IMG1 picture file (pixels)";
            return false;
        }
    }
    return true;
}

// One SVE1 record: the header's five ints then the rows (n_tokens x n_embd, f32, row-major).
struct Sve1Record {
    int32_t n_tokens = 0;
    int32_t nx = 0;
    int32_t ny = 0;
    int32_t n_embd = 0;
    std::vector<float> rows;
};

// An SVE1 embeddings file's records, in prompt order.  False with `err`: not SVE1 (empty, short, magic,
// trailing bytes) or the rows will not read.
inline bool sve1_read(const std::string& path, std::vector<Sve1Record>& out, std::string& err) {
    out.clear();
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "the tower's embeddings file cannot be opened: " + path;
        return false;
    }
    struct Close {
        FILE* f;
        ~Close() { std::fclose(f); }
    } close{f};
    for (;;) {
        int32_t head[5];
        const size_t got = std::fread(head, 4, 5, f);
        if (got == 0) break;
        if (got != 5) {
            err = "not an SVE1 embeddings file (short record)";
            return false;
        }
        if (head[0] != kSve1Magic || head[1] <= 0 || head[4] <= 0) {
            err = "not an SVE1 embeddings file";
            return false;
        }
        Sve1Record r;
        r.n_tokens = head[1];
        r.nx = head[2];
        r.ny = head[3];
        r.n_embd = head[4];
        r.rows.resize((size_t) r.n_tokens * (size_t) r.n_embd);
        if (!r.rows.empty() &&
            std::fread(r.rows.data(), 4, r.rows.size(), f) != r.rows.size()) {
            err = "not an SVE1 embeddings file (short record)";
            return false;
        }
        out.push_back(std::move(r));
    }
    if (out.empty()) {
        err = "not an SVE1 embeddings file (empty)";
        return false;
    }
    return true;
}

}  // namespace saguaro::sched