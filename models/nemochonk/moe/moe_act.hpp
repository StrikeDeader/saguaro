// models/nemochonk/moe/moe_act.hpp - one MoE layer's activation buffers at T rows: the sizes moe_plan (moe_buffers.cpp)
// allocates beside the layer's weights, one cudaMalloc each.  Shared with the placement report (nc_place.hpp), which
// books them per card, so the plan and the allocation cannot drift apart.  No device code.
#pragma once

#include <cstddef>
#include <cstdint>

namespace nemochonk::moe {

struct ActSizes {
    size_t x = 0, routed_in = 0, logits = 0, probs = 0, sel = 0, ids = 0, weights = 0, latent = 0, acc = 0,
           routed = 0, a = 0, slots = 0, shared_inter = 0, shared = 0, y = 0, counts = 0, offsets = 0, items_t = 0,
           items_j = 0;
    static constexpr int kBuffers = 19;
    size_t at(int i) const {
        const size_t v[kBuffers] = {x,      routed_in, logits,       probs,  sel, ids,    weights,
                                    latent, acc,       routed,       a,      slots, shared_inter,
                                    shared, y,         counts,       offsets, items_t, items_j};
        return v[i];
    }
    size_t total() const {
        size_t s = 0;
        for (int i = 0; i < kBuffers; ++i) s += at(i);
        return s;
    }
};

// the rows whose picks' activations are held at once: a longer read's experts run in batches (moe_read.hpp)
inline constexpr size_t kPickRows = 512;

inline ActSizes act_sizes(size_t dim, size_t experts, size_t top_k, size_t latent, size_t ffn, size_t T) {
    ActSizes s;
    s.x = s.routed_in = s.shared = s.y = T * dim * 4;
    s.logits = s.probs = s.sel = T * experts * 4;
    s.ids = s.weights = s.items_t = s.items_j = T * top_k * 4;
    s.latent = s.acc = s.routed = T * latent * 4;
    const size_t Tl = T < kPickRows ? T : kPickRows;
    s.a = Tl * top_k * ffn * 4;
    s.slots = Tl * top_k * latent * 4;
    s.shared_inter = T * ffn * 4;
    s.counts = experts * 4;
    s.offsets = (experts + 1) * 4;
    return s;
}

}  // namespace nemochonk::moe
