// src/hy4/hy4_state.hpp - a conversation's state as the model host keeps it (Options::external_state): what a position
// takes in each part and where a layer's rows start.  The engine binds its layers by it and models/hy4 declares the
// parts by it.  (No GPU: models/hy4/tests/hy4_spec_test.cpp.)
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hy4 {

// the tokens before a position the Engram lookup reads: a ring by position (an n-gram has at most 8 tokens)
inline constexpr int kStateTail = 8;

struct StateShape {
    size_t row_b = 0;            // a latent row's bytes
    size_t pool_b = 0;           // a pooled key's value's bytes
    int ix_dim = 0, kpool = 1;
    int64_t ring = 0;            // the rings' rows
    std::vector<int> swa;        // a trunk layer: 1 sliding window, 0 indexed

    int indexed() const {
        int n = 0;
        for (int s : swa) n += s ? 0 : 1;
        return n;
    }
    // the bytes of one position in one indexed layer's run
    size_t latent_cell() const { return row_b; }
    size_t pool_cell() const { return (size_t) ix_dim * pool_b / (size_t) kpool; }
    bool whole() const { return kpool > 0 && ((size_t) ix_dim * pool_b) % (size_t) kpool == 0; }
    // a layer's ring in the fixed part (256-byte steps, as the engine's own buffers)
    size_t ring_bytes(int il) const {
        const size_t b = (size_t) ring * (swa[(size_t) il] ? row_b : 2 * (size_t) ix_dim * pool_b);
        return (b + 255) & ~(size_t) 255;
    }
    size_t ring_at(int il) const {
        size_t at = 0;
        for (int i = 0; i < il; ++i) at += ring_bytes(i);
        return at;
    }
    size_t rings_bytes() const { return ring_at((int) swa.size()); }
};

// the rings' rows for a context, a chunk and a slack
inline int64_t state_ring(int64_t max_ctx, int n_swa, int slack, int chunk) {
    const int64_t r = (int64_t) n_swa + (slack > chunk ? slack : chunk);
    return r < max_ctx ? r : max_ctx;
}

// one conversation's memory for a call: `cells` positions a run in latent and pool
struct StateView {
    uint8_t* latent = nullptr;
    uint8_t* pool = nullptr;
    uint8_t* rings = nullptr;
    const int32_t* tail = nullptr;   // (host) token at position p in slot p % kStateTail
    int64_t cells = 0;
    size_t latent_bytes = 0, pool_bytes = 0, rings_bytes = 0;   // what the three hold
};

// whether a view holds `cells` positions of this shape and pos is one of them
inline bool state_holds(const StateShape& s, const StateView& v, int64_t pos, std::string& err) {
    const size_t nix = (size_t) s.indexed();
    auto runs = [&](const uint8_t* p, size_t have, size_t cell) {   // (by division: no product to overflow)
        return nix == 0 || cell == 0 || (p != nullptr && have / nix / cell >= (size_t) v.cells);
    };
    if (!s.whole() || v.cells < 0 || v.tail == nullptr || pos < 0 || pos > v.cells) {
        err = "position " + std::to_string(pos) + " of a state of " + std::to_string(v.cells) + " positions";
        return false;
    }
    if (!runs(v.latent, v.latent_bytes, s.latent_cell()) || !runs(v.pool, v.pool_bytes, s.pool_cell()) ||
        v.rings == nullptr || v.rings_bytes < s.rings_bytes()) {
        err = "the conversation's memory is smaller than its " + std::to_string(v.cells) + " positions (latent " +
              std::to_string(v.latent_bytes) + ", ix_pool " + std::to_string(v.pool_bytes) + ", rings " +
              std::to_string(v.rings_bytes) + " bytes; the rings take " + std::to_string(s.rings_bytes()) + ")";
        return false;
    }
    return true;
}

// n tokens from position pos on into a tail (the last kStateTail stay)
inline void tail_put(int32_t* tail, int64_t pos, const int32_t* ids, size_t n) {
    for (size_t i = n > (size_t) kStateTail ? n - kStateTail : 0; i < n; ++i) tail[(pos + (int64_t) i) % kStateTail] = ids[i];
}

}  // namespace hy4
