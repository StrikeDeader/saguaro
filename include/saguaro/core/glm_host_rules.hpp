// include/saguaro/core/glm_host_rules.hpp - what the engine under the model host (src/core/glm_host.cu) and its plan
// (models/glm/glm_pack.hpp) must size alike. Arithmetic only, no device.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace maya::core {

// What a card keeps free past the expert pool for what the kernels allocate on first use. The plan books it.
inline constexpr uint64_t kHostLateBytes = 448ull << 20;

// One more token at `pos`: the conversation has a cell for it and the context a position.
inline bool host_step_fits(int64_t pos, int64_t cells, int64_t max_ctx) { return pos + 1 <= cells && pos + 1 <= max_ctx; }

// The expert pool's bytes under the host: the plan's `pool`, but never the free VRAM the prompt path takes later.
// `late`: what this machine's runs were seen to take after the pool (past what the plan booked, the pool pays);
// `cut`: found short once written; `floor`: what the pool needs at least.
inline uint64_t host_pool_avail(uint64_t pool, uint64_t free, uint64_t late, uint64_t cut, uint64_t floor) {
    const auto less = [](uint64_t a, uint64_t b) { return a > b ? a - b : 0; };
    const uint64_t most = std::min(pool, free);
    const uint64_t kept = std::min(less(pool, less(late, kHostLateBytes)), less(free, std::max(late, kHostLateBytes)));
    return less(std::max(kept, std::min(most, floor)), cut);
}

// The verify window's arena on a card (Glm5Model::win_alloc), which the grouped rows' route state uses too.
struct GlmWindowShape {
    size_t T = 0, TS = 0;   // its tokens; the pipelined slots, if more
    size_t n_embd = 0, d_inner = 0, hc = 0, n_ff = 0, n_ff_exp = 0, n_ff_dense = 0, q_lora = 0, kv_lora = 0, idx_key = 0,
           idx_heads = 0, n_head = 0, qk_nope = 0, v_head = 0, kda_head_dim = 0, n_expert = 0, n_sel_max = 0, vocab = 0;
    size_t n_kda = 0;       // the card's KDA layers
    bool head = false, exl3 = false;
};
inline size_t glm_window_kin(const GlmWindowShape& w) { return w.T * (3 * w.d_inner + 2 * w.kda_head_dim + w.n_head); }
inline size_t glm_window_bytes(const GlmWindowShape& w) {
    const size_t T = w.T, TS = w.TS, TL = w.head ? TS : 1, E = w.n_embd, FF = w.n_ff, f4 = sizeof(float), q8 = 36;
    const auto al = [](size_t b) { return (b + 255u) & ~(size_t) 255u; };
    return 2 * al(T * w.hc * E * f4) + al(T * E * f4) * 3 + al(T * 8 * f4) * 2 + al(T * 16 * f4) + al(T * (E / 32 * q8)) +
           al(T * (w.d_inner / 32 * q8)) + 2 * al(T * w.q_lora * f4) + al(T * (w.q_lora / 32 * q8)) + al(T * w.kv_lora * f4) +
           2 * al(T * w.idx_key * f4) + al(T * w.idx_heads * f4) + al(T * w.n_head * w.qk_nope * f4) +
           al(T * w.idx_heads * w.idx_key * f4) + al(T * (w.n_head * w.v_head / 32 * q8)) + al(T * w.n_expert * f4) +
           2 * al(T * FF * f4) + 2 * al(T * w.n_ff_dense * f4) + al(T * (w.n_ff_dense / 32 * q8)) + al(TS * E * f4) +
           al(TS * (E / 32 * q8)) + al(TL * w.vocab * f4) + al(TS * sizeof(int)) + al(TS * E * f4) +
           al(w.n_kda * glm_window_kin(w) * f4) +
           // the absorbed MLA's rows and the tokens' cells
           2 * al(T * w.n_head * w.kv_lora * f4) + al(T * w.n_sel_max * sizeof(int)) +
           // the batched MoE
           2 * al(T * 8 * 8) + 2 * al(T * 8 * f4) + al(T * E * f4) + al(T * f4) + al(T * (FF / 32 * q8)) + al(T * E * f4) +
           al(T * 8 * (w.n_ff_exp / 32 * q8)) + al(T * 8 * E * f4) + al(T * 8 * 8) + 3 * al((T * 8 + 1) * f4) + al(64) +
           al(T * 64) + (w.exl3 ? al(T * 8 * w.n_ff_exp * f4) : 0);
}

// The pinned RAM of a card's prompt path for chunks of T tokens (prefill_setup): the tokens' embeddings, the rows it hands
// to the next card, the CPU lane's inputs, and the ring the disk reads land in (3 % of the free RAM, 12 to 96 experts).
inline uint64_t glm_prompt_pinned(int64_t T, int64_t n_embd, int64_t hc, bool hands_on, uint64_t slot, uint64_t free_ram,
                                  int64_t land = 0) {
    const uint64_t rows = (uint64_t) T * (uint64_t) n_embd * 4;
    uint64_t ring = 0;
    if (slot > 0) {
        const uint64_t n = land > 0 ? std::max<uint64_t>(12, (uint64_t) land)
                                    : std::min<uint64_t>(96, std::max<uint64_t>(12, (uint64_t) (0.03 * (double) free_ram / (double) slot)));
        ring = n * slot;
    }
    return 2 * rows + (hands_on ? 2 * (uint64_t) hc * rows : 0) + ring;
}

}  // namespace maya::core
