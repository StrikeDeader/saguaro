// src/mm3/mm3_meta.hpp - a saved conversation's .meta: the tokens its .bin's rows were cut at, in the bytes the
// slot folder has always held (two magics, the model identity, the count, the tokens).  The inline save writes them,
// a background park stages the same bytes into its pooled block behind the state's image (mm3_park.hpp), and a park
// that is still parking is asked which tokens those are through toks_off() - so the offset is ONE definition here
// rather than arithmetic at the call site (the review's H1: magic + il + ident + nt = 8 + 8 + ident + 8 = 24 bytes
// before the tokens, not 32).  tests/mm3_park_test.cpp pins the bytes, the size and the offset without a GPU.
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace mm3 {

/// The folder's .meta format, for one model identity (the model + pack the .bin was cut with).
class MetaFmt {
public:
    static constexpr uint64_t kMagic = 0x3154415453334d4dull;   // "MM3STAT1"

    MetaFmt() = default;
    explicit MetaFmt(std::string id) : ident(std::move(id)) {}

    /// a .meta's whole size for n tokens: the two magics, il, ident, nt and the tokens
    std::size_t bytes(std::size_t n) const { return 32 + ident.size() + n * 4; }
    /// where a .meta's tokens begin inside its bytes: magic, il, ident, nt come first
    std::size_t toks_off() const { return 24 + ident.size(); }

    /// the whole image of a .meta for `toks`, written at `at` - `bytes(toks.size())` of room there.  The same bytes
    /// the inline path writes to the file, so a park's worker only has to put the block it was given into the file.
    void image(uint8_t* at, const std::vector<int>& toks) const {
        const uint64_t il = ident.size(), nt = toks.size();
        std::memcpy(at, &kMagic, 8);
        std::memcpy(at + 8, &il, 8);
        at += 16;
        std::memcpy(at, ident.data(), ident.size());
        at += ident.size();
        std::memcpy(at, &nt, 8);
        at += 8;
        std::memcpy(at, toks.data(), toks.size() * 4);
        at += toks.size() * 4;
        std::memcpy(at, &kMagic, 8);
    }

    /// a .meta's bytes read back: its tokens, when the two magics and the identity say they are this model's.
    /// A count of 0 or an absurd one is refused the way the folder's reader always did (a half-written file).
    bool read(std::istream& f, std::vector<int>& toks) const {
        uint64_t m0 = 0, il = 0, nt = 0, m1 = 0;
        if (!f.read((char*) &m0, 8) || m0 != kMagic || !f.read((char*) &il, 8) || il != ident.size()) return false;
        std::string id(il, '\0');
        if (!f.read(id.data(), (std::streamsize) il) || id != ident || !f.read((char*) &nt, 8) || nt == 0 ||
            nt > (64ull << 20))
            return false;
        toks.resize(nt);
        if (!f.read((char*) toks.data(), (std::streamsize) (nt * 4)) || !f.read((char*) &m1, 8) || m1 != kMagic)
            return false;
        return true;
    }
    bool read(const std::string& path, std::vector<int>& toks) const {
        std::ifstream f(path, std::ios::binary);
        return read(f, toks);
    }

private:
    std::string ident;
};

}  // namespace mm3
