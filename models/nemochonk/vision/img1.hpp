// models/nemochonk/vision/img1.hpp - IMG1 on the C++ side: the one picture ABI's reader.
//
// IMG1 is serve/img1.py's blob (P8 item 2, D-012 / D-026 / D-031): the server's picture half writes it, and every
// tower reads it - an in-engine tower (this one, ds4, mm3, hy4, ling) encodes the pixels itself and places the rows
// at each picture's `start`; an external vision process (D-012) reads the same blob and answers an SVE1 embeddings
// file plus the picture's token count.  One format, so the server never knows which tower reads it.
//
// The layout, little-endian, byte-compatible with the DSI1 and MMI1 blobs it unions:
//
//     int32   magic          b"IMG1"
//     int32   count          the pictures, 1 .. kMaxCount
//     per picture, in prompt order:
//       int64   start        the position of the picture's first image token in the prompt's ids (-1: the reader
//                            does not place the embeddings itself)
//       int32   width        the picture's width in pixels, 1 .. kMaxSide
//       int32   height       the picture's height in pixels, 1 .. kMaxSide
//       bytes   rgb          height * width * 3, 8-bit RGB, row-major, top row first (RGB888)
//
// The limits are serve/img1.py's, transcribed: a picture is at most kMaxPixels pixels and a blob at most kMaxCount
// pictures, so the worst case is known at load and the vision loan (D-031) is planned against it.  A tower that
// reads a smaller maximum (NemoChonk's cap is 1540 a side, Geo's max_side) refuses past its own, not past IMG1's.
//
// Header-only and host-only: the blob is the server's file, read before any card is involved.  Errors are
// std::runtime_error naming the picture and the field that failed - the same wording serve/img1.py's readers use.
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nemochonk::vision {

inline constexpr int32_t kImg1Magic = 0x31474d49;   // "IMG1" as a little-endian int32 ('I'=0x49,'M'=0x4d,'G'=0x47,'1'=0x31)
inline constexpr int32_t kMaxCount = 4096;
inline constexpr int32_t kMaxSide = 8192;
inline constexpr int64_t kMaxPixels = 4194304;
inline constexpr int64_t kImg1Header = 8;
inline constexpr int64_t kImg1Record = 16;

/// One picture's header (the pixels skipped).
struct Img1Header {
    int64_t start = -1;
    int32_t width = 0;
    int32_t height = 0;
};

/// One picture, pixels included.
struct Img1Picture {
    Img1Header head;
    std::vector<uint8_t> rgb;   // height * width * 3, RGB888
};

namespace img1_detail {

inline int32_t rd_i32(const uint8_t* p) {
    int32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}
inline int64_t rd_i64(const uint8_t* p) {
    int64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}

}  // namespace img1_detail

/// A blob's picture headers, the pixels skipped.  Throws on anything IMG1 is not.
inline std::vector<Img1Header> img1_read_headers(const uint8_t* data, size_t n) {
    if (n < static_cast<size_t>(kImg1Header)) throw std::runtime_error("IMG1: file is too small");
    if (img1_detail::rd_i32(data) != kImg1Magic) throw std::runtime_error("IMG1: bad magic (expected IMG1)");
    const int32_t count = img1_detail::rd_i32(data + 4);
    if (count < 1 || count > kMaxCount) {
        throw std::runtime_error("IMG1: a file claims " + std::to_string(count) + " pictures: IMG1 reads 1 .. " +
                                 std::to_string(kMaxCount));
    }
    std::vector<Img1Header> out;
    out.reserve(static_cast<size_t>(count));
    int64_t off = kImg1Header;
    for (int32_t i = 0; i < count; ++i) {
        if (off + kImg1Record > static_cast<int64_t>(n)) {
            throw std::runtime_error("IMG1: truncated record for picture " + std::to_string(i));
        }
        Img1Header h;
        h.start = img1_detail::rd_i64(data + off);
        h.width = img1_detail::rd_i32(data + off + 8);
        h.height = img1_detail::rd_i32(data + off + 12);
        off += kImg1Record;
        if (h.width < 1 || h.width > kMaxSide || h.height < 1 || h.height > kMaxSide) {
            throw std::runtime_error("IMG1: picture " + std::to_string(i) + " is " + std::to_string(h.width) + " x " +
                                     std::to_string(h.height) + ": IMG1 reads sides of 1 .. " +
                                     std::to_string(kMaxSide));
        }
        const int64_t px = static_cast<int64_t>(h.width) * static_cast<int64_t>(h.height);
        if (px > kMaxPixels) {
            throw std::runtime_error("IMG1: picture " + std::to_string(i) + " is " + std::to_string(px) +
                                     " pixels: IMG1 reads at most " + std::to_string(kMaxPixels));
        }
        if (off + px * 3 > static_cast<int64_t>(n)) {
            throw std::runtime_error("IMG1: truncated pixels for picture " + std::to_string(i));
        }
        out.push_back(h);
        off += px * 3;
    }
    if (off != static_cast<int64_t>(n)) throw std::runtime_error("IMG1: trailing bytes at end of file");
    return out;
}

/// A blob's pictures, pixels included.  Throws on anything IMG1 is not, and on trailing bytes.
inline std::vector<Img1Picture> img1_read(const uint8_t* data, size_t n) {
    const std::vector<Img1Header> heads = img1_read_headers(data, n);
    std::vector<Img1Picture> out;
    out.reserve(heads.size());
    int64_t off = kImg1Header;
    for (const Img1Header& h : heads) {
        Img1Picture p;
        p.head = h;
        const size_t px = static_cast<size_t>(h.width) * static_cast<size_t>(h.height) * 3u;
        p.rgb.assign(data + off + kImg1Record, data + off + kImg1Record + px);
        off += kImg1Record + static_cast<int64_t>(px);
        out.push_back(std::move(p));
    }
    return out;
}

/// A blob from a file.  Throws when the file cannot be opened or sized.
inline std::vector<Img1Picture> img1_read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("IMG1: cannot open '" + path + "'");
    const std::streamoff sz = in.tellg();
    if (sz < 0) throw std::runtime_error("IMG1: cannot size '" + path + "'");
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    if (sz > 0 && !in.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("IMG1: read failed for '" + path + "'");
    }
    return img1_read(buf.data(), buf.size());
}

}  // namespace nemochonk::vision