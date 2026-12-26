// models/nemochonk/model/nc_scratch.hpp - the Model's per-card step scratch, planned (N1.2): every slot the layer
// walk uses, its bytes as a function of the planned shape (tokens a pass, rows a step, the context the indexer
// scores), and the carve - one buffer a stage, the slots at fixed offsets, so nothing grows on the decode path
// (ARCH 3: no allocation inside a step).  The same table answers the declaration's ScratchFn (per device) and
// sizes bind's own buffers; a step's ScratchView, when it is on the stage's card and large enough, is carved
// instead of the owned buffer.
#pragma once

#include "nemochonk/loader/gguf_loader.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace nemochonk::model {

enum Slot : int {
    S_EMB, S_STREAMS, S_MID, S_CUR, S_SHORT, S_FIN, S_Y, S_H, S_UP, S_LOG, S_PIN, S_POUT,
    G_QP, G_KP, G_VP, G_QKV, G_MIX, G_Q, G_K, G_V, G_BETA, G_ALPHA, G_GG, G_O, G_GATE, G_NORMED, G_BSTATE, G_BCONV,
    G_SEQ,
    A_Q, A_K, A_V, A_IK0, A_IK, A_XQ, A_IQ, A_IW, A_O, A_SCORE, A_PICKS, A_MARGIN, A_HROWS, A_HMAP, A_HSTAGE,
    MT_EMB, MT_HIN, MT_E, MT_HH, MT_CAT, MT_X, MT_CUR, MT_ATT, MT_RES, MT_CUR2, MT_ROUT, MT_MOE, MT_Y, MT_MH, MT_LOG,
    M_SLOTS, M_LANE,
    kSlots
};

// The planned shape: T tokens a pass (max(read chunk, rows x width)), R rows a step, ctx the context the
// indexer's score tile may span, the logits tile (rows of 262K-wide logits a pass holds at once), the host
// tier's gather tile (rows whose picked K/V rows are staged at once).
struct ScratchShape {
    int64_t T = 1, R = 1, ctx = 0, score_budget = 1 << 22, logit_tile = 64, host_tile = 16;
    bool gdp = true, dsa = true, last = true, moe = true;   // the slot groups this stage's blocks use
};

inline int64_t logit_rows(const ScratchShape& s) { return std::min(s.T, s.logit_tile); }

// bytes of each slot at the shape (0: the stage does not use it)
inline std::vector<size_t> slot_bytes(const loader::Geometry& g, const ScratchShape& s) {
    std::vector<size_t> b((size_t) kSlots, 0);
    const int64_t T = s.T, E = g.dim, S = g.n_stream, V = g.vocab_size;
    const int64_t h = g.gdp_qk_heads, d = g.gdp_qk_dim, v = g.gdp_v_dim, r = g.num_householder, K = g.conv_kernel;
    const int64_t C = g.gdp_channels(), hd = h * d, rhd = r * h * d, rhv = r * h * v, hv = h * v;
    const int64_t ge = h * d * v, ce = (K - 1) * C;
    const int64_t nh = g.n_heads, ad = g.head_dim, ih = g.idx_heads, idim = g.idx_dim, topk = g.idx_topk;
    const int64_t kv_row = 2 * ad + 2 * ((ad + 127) / 128) * 4;
    auto F = [&](Slot sl, int64_t n) { b[(size_t) sl] = (size_t) std::max<int64_t>(n, 1) * 4; };
    F(S_EMB, T * E);
    F(S_STREAMS, T * S * E);
    F(S_MID, T * S * E);
    F(S_CUR, T * E);
    F(S_SHORT, T * E);
    F(S_FIN, T * E);
    F(S_Y, T * E);
    F(S_UP, T * std::max<int64_t>(g.hidden_dim, 1));
    F(S_PIN, T * E);
    F(S_POUT, T * E);
    if (s.last) {
        F(S_H, T * E);
        F(S_LOG, logit_rows(s) * V);
    }
    if (s.gdp) {
        F(G_QP, T * hd);
        F(G_KP, T * rhd);
        F(G_VP, T * rhv);
        F(G_QKV, T * C);
        F(G_MIX, T * C);
        F(G_Q, T * hd);
        F(G_K, T * rhd);
        F(G_V, T * rhv);
        F(G_BETA, T * r * h);
        F(G_ALPHA, T * h);
        F(G_GG, T * h);
        F(G_O, T * hv);
        F(G_GATE, T * hv);
        F(G_NORMED, T * hv);
        F(G_BSTATE, s.R * ge);
        F(G_BCONV, s.R * ce);
        F(G_SEQ, (T + K - 1) * C);
    }
    const bool attn = s.dsa || s.last;   // the MTP head's attention runs on the last stage
    if (attn) {
        F(A_Q, T * nh * ad);
        F(A_K, T * ad);
        F(A_V, T * ad);
        F(A_IK0, T * idim);
        F(A_IK, T * idim);
        F(A_XQ, T * E);
        F(A_IQ, T * ih * idim);
        F(A_IW, T * ih);
        F(A_O, T * nh * ad);
        F(A_SCORE, std::max<int64_t>(s.score_budget, s.ctx + T));
        F(A_PICKS, T * topk);
        F(A_MARGIN, T);
        const int64_t ht = std::min(T, s.host_tile);
        b[(size_t) A_HROWS] = (size_t) (ht * topk * kv_row);   // the picked rows a host-tier tile gathers
        F(A_HMAP, std::min<int64_t>(T, 16 * s.host_tile) * topk);   // (a tile's tokens share rows: more of them than ht)
        F(A_HSTAGE, 2 * ht * topk);   // the VRAM rows' gather pairs (compact row, window row)
    }
    if (s.last) {
        for (Slot sl : {MT_EMB, MT_HIN, MT_E, MT_HH, MT_X, MT_CUR, MT_ATT, MT_RES, MT_CUR2, MT_ROUT, MT_MOE, MT_Y, MT_MH})
            F(sl, T * E);
        F(MT_CAT, T * 2 * E);
        F(MT_LOG, logit_rows(s) * V);
    }
    if (s.moe || s.last) {
        F(M_SLOTS, T * g.topk * g.latent);   // the CPU lane's picks' slots on their way to the card
        b[(size_t) M_LANE] = 0;
    }
    return b;
}

// the carve: offsets 256-aligned, the total
struct ScratchPlan {
    std::vector<size_t> off, cap;
    size_t total = 0;
};

inline ScratchPlan plan_scratch(const loader::Geometry& g, const ScratchShape& s) {
    ScratchPlan p;
    p.cap = slot_bytes(g, s);
    p.off.assign(p.cap.size(), 0);
    size_t at = 0;
    for (size_t i = 0; i < p.cap.size(); ++i) {
        p.off[i] = at;
        at += (p.cap[i] + 255) & ~(size_t) 255;
    }
    p.total = at;
    return p;
}

// One stage's planned shape: the trunk blocks [b0, b1) pick the slot groups (bind() and describe()'s per-card
// report plan the same carve).
inline ScratchShape stage_shape(const loader::Geometry& g, int b0, int b1, bool last, int64_t T, int64_t R, int64_t ctx,
                                int64_t score_budget) {
    ScratchShape sh;
    sh.T = T;
    sh.R = R;
    sh.ctx = ctx;
    sh.score_budget = score_budget;
    sh.last = last;
    sh.gdp = sh.dsa = sh.moe = false;
    for (const loader::Block& b : g.blocks) {
        if (b.mtp || b.index < b0 || b.index >= b1) continue;
        sh.gdp |= b.mixer == 'g';
        sh.dsa |= b.mixer == 'd';
        sh.moe |= b.ffn == 'm';
    }
    return sh;
}

}  // namespace nemochonk::model
