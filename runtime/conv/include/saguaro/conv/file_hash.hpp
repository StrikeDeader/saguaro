// runtime/conv/include/saguaro/conv/file_hash.hpp - the saved conversation's checksum and trailer, one definition for
// the writer (session_io.cpp) and the reader (store.cpp).
//
// The hash is QFN's SessionHasher design (engines/qfn/src/core/conversation_file.cpp): four 64-bit lanes, streaming and
// in one piece agree.  Against torn and damaged files, not against an attacker.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace saguaro::conv {

class FileHash {
public:
    void update(const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        total_ += n;
        if (held_) {
            const size_t k = std::min(n, sizeof tail_ - held_);
            std::memcpy(tail_ + held_, p, k);
            held_ += k, p += k, n -= k;
            if (held_ < sizeof tail_) return;
            blocks(tail_, 1);
            held_ = 0;
        }
        blocks(p, n / 32);
        p += n / 32 * 32, n %= 32;
        if (n) std::memcpy(tail_, p, n);
        held_ = n;
    }
    uint64_t total() const { return total_; }
    uint64_t digest() const {
        uint64_t h = rotl(a_, 1) + rotl(b_, 7) + rotl(c_, 12) + rotl(d_, 18);
        for (uint64_t l : {a_, b_, c_, d_}) h = (h ^ round(0, l)) * P1 + P4;
        h += total_;
        for (size_t i = 0; i < held_; ++i) h = rotl(h ^ (tail_[i] * P5), 11) * P1;
        h ^= h >> 33, h *= P2, h ^= h >> 29, h *= P3, h ^= h >> 32;
        return h;
    }

private:
    static constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full, P3 = 0x165667B19E3779F9ull,
                              P4 = 0x85EBCA77C2B2AE63ull, P5 = 0x27D4EB2F165667C5ull;
    static uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
    static uint64_t round(uint64_t l, uint64_t x) { return rotl(l + x * P2, 31) * P1; }
    static uint64_t load(const uint8_t* p) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        return v;
    }
    void blocks(const uint8_t* p, size_t n) {
        uint64_t a = a_, b = b_, c = c_, d = d_;
        for (; n; --n, p += 32)
            a = round(a, load(p)), b = round(b, load(p + 8)), c = round(c, load(p + 16)), d = round(d, load(p + 24));
        a_ = a, b_ = b, c_ = c, d_ = d;
    }
    uint64_t a_ = P1 + P2, b_ = P2, c_ = 0, d_ = 0 - P1;
    uint8_t tail_[32] = {};
    size_t held_ = 0;
    uint64_t total_ = 0;
};

// The file's last bytes: a mark, the bytes before the trailer, their hash.  Versions before it read their own fields
// and ignore what follows; a file without it is one of theirs.
constexpr size_t kTrailer = 24;
constexpr char kTrailerMark[8] = {'S', 'G', 'C', 'V', 'E', 'N', 'D', '1'};

}  // namespace saguaro::conv
