// src/ds4/ds4_work_mem.hpp - the bytes of the DS4 engine's own buffers on a card, counted from the pack's numbers: for
// the model host's plan (models/ds4/ds4_pack.hpp), before anything is loaded. One card, no drafter, no ERNIE-5.5, the
// default switches. The lists are ds4_model.cu's (load()'s window buffers, chunk_dims() + lay_chunk(), alloc_seqs());
// Ds4Model::bind compares the sums with what the engine really allocated and says a difference. Pure host code.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace maya::ds4 {

struct WorkGeo {
    size_t vocab = 0, dim = 0, hc = 0, heads = 0, hd = 0, q_lora = 0, o_lora = 0, o_groups = 0, ff = 0, win = 0;
    size_t ix_heads = 0, ix_hd = 0, ix_topk = 0, cand_topk = 0, cand_blk = 0;
    bool cand_src = false;                      // the pack names a candidate source layer
    size_t eg_layers = 0, eg_cols = 0, eg_hd = 0;   // Engram: its layers, (ngram - 1) x heads, a head's width
    size_t ctx = 0;
};

namespace work_mem {
constexpr size_t W = 16, Picks = 8;             // kWin, kPicks (ds4_kernels.cuh)
struct Sum {                                    // dalloc()'s rounding
    size_t n = 0;
    void add(size_t count, size_t elem) { n += (count * elem + 255) / 256 * 256; }
};
inline size_t topk_stride(const WorkGeo& g) { return std::max<size_t>(g.ix_topk, 32); }
inline size_t cand_stride(const WorkGeo& g) { return std::max<size_t>(g.cand_topk, 32); }
inline size_t bm_stride(const WorkGeo& g) {
    return g.cand_src ? (g.ctx + 64) / std::max<size_t>(1, g.cand_blk) + 64 : 64;
}
}  // namespace work_mem

/// load()'s window buffers and the logit rows (Dev::scratch less the multi steps' rows)
inline size_t window_work_bytes(const WorkGeo& g) {
    using namespace work_mem;
    Sum s;
    const size_t P = W * Picks, D = g.dim, TR = 8;
    const size_t TP = std::max<size_t>(2, std::min<size_t>(64, (g.ctx + 16383) / 16384));   // (tks_p)
    for (size_t n : {W * g.hc * D, W * g.hc * D, W * D, W * g.q_lora, W * g.heads * g.hd, W * g.hd, W * g.hd, W * g.hd,
                     W * g.hd, W * g.ix_hd, W * g.ix_heads * g.ix_hd, W * 64, W * (g.ctx + 64)})
        s.add(n, 4);                            // h h2 x qr q kvr ckr cgr latent ikr iq iw scores
    s.add(TR * TP * g.ix_topk, 4), s.add(TR * TP * g.ix_topk, 4), s.add(TR * TP, 4), s.add(TR * TP, 4);   // tks
    for (size_t n : {W * bm_stride(g), W * g.heads * g.hd, W * g.o_groups * g.o_lora, W * D, W * 32, W * 8, W * 8, W * 64,
                     W * 8, W * 8, W * 64, W * 8, W * 1024, 2 * W * 1024, W * Picks, W * Picks, W * D, W * g.ff, W * g.ff,
                     W * g.ff, W * D, W * D, (size_t) 64, (size_t) 64, W * topk_stride(g), W * cand_stride(g), (size_t) 16})
        s.add(n, 4);                            // bm o oa ao mix a_* f_* pre glog glog_a rw ridx moe_out sg su sh sh_out
                                                // cpu_part freqs_win freqs_comp topk cand tok
    s.add(W * D, 2), s.add((g.win + W) * g.hd, 2);                                            // emb_rows ext
    s.add(P * D, 4), s.add(P * g.ff, 4), s.add(P * g.ff, 4), s.add(P * g.ff, 4), s.add(P * D, 4);   // xe xg xu xhh ed
    s.add(P, 8), s.add(1, 4);                                                                 // plan_ptr cpu_any
    s.add(7 * topk_stride(g) * g.hd, 2), s.add(1, 4);                                         // attn_scr pub_cnt
    if (g.eg_layers > 0)
        s.add(W * g.eg_cols * (g.eg_hd + g.eg_hd / 32), 1), s.add(W * g.eg_cols * g.eg_hd, 4),
            s.add(W * (g.hc + 1) * D, 4);
    s.add(W * g.vocab, 4);
    return s.n;
}

/// alloc_seqs()'s rows of a multi step: the gathered compressed rows (scratch) and DS4_MULTI_ATTN's (caches)
inline size_t multi_work_bytes(const WorkGeo& g, size_t ckv_row, size_t ik_row) {
    using namespace work_mem;
    Sum s;
    s.add(W * (ckv_row + ik_row), 1), s.add(W * (g.win + 1) * g.hd, 2), s.add(W * topk_stride(g) * g.hd, 2);
    return s.n;
}

/// The prompt path's buffers of a fixed size on a card of `mem` bytes, and with rows > 0 those of a chunk of that many
/// tokens (a card whose experts are read from a GGUF lends the rows from its expert slots: rows 0)
inline size_t chunk_work_bytes(const WorkGeo& g, size_t mem, size_t rows) {
    using namespace work_mem;
    const size_t HQ = std::max<size_t>(1, g.heads * g.hd), OG = g.o_groups, D = g.dim, HD = g.hd, FF = g.ff;
    const size_t row_b = HQ * 10 + OG * g.o_lora * 6;
    size_t mb = 8;
    for (size_t m = 64; m > 8 && mem > 0; m /= 2)
        if ((double) (std::max<size_t>(64, (m << 20) / HQ / 64 * 64) * row_b + ((2 * m) << 20)) <= 0.03 * (double) mem) {
            mb = m;
            break;
        }
    const size_t A = std::max<size_t>(64, (mb << 20) / HQ / 64 * 64);
    const size_t AI = std::max<size_t>(32, std::min<size_t>(128, ((size_t) 64 << 20) / ((g.ctx + 64) * 4) / 32 * 32));
    Sum s;
    s.add(A * HQ, 4), s.add(A * HQ, 4), s.add(A * HQ, 2), s.add(A * OG * g.o_lora, 4), s.add(A * OG * g.o_lora, 2);
    s.add(AI * g.ix_heads * g.ix_hd, 4), s.add(AI * (g.ctx + 64), 4), s.add(AI * bm_stride(g), 4), s.add(2048, 4);
    s.add((2 * mb) << 19, 2);
    if (g.eg_layers > 0)
        s.add(256 * g.eg_cols * g.eg_hd, 4), s.add(256 * g.eg_cols * g.eg_hd, 2), s.add(256 * (g.hc + 1) * D, 4);
    if (rows > 0) {
        const size_t Z = rows, ZP = Z * Picks;
        for (size_t n : {Z * g.hc * D, Z * D, Z * D, Z * g.q_lora, Z * HD, Z * HD, Z * HD, (Z + 2) * HD, (Z + 2) * g.ix_hd,
                         Z * 64, Z * topk_stride(g), Z * cand_stride(g), Z * 32, Z * 8, Z * 8, Z * 64, Z * 8, Z * 8, Z * 64,
                         Z * 8, Z * 1024, ZP, ZP, ZP, ZP, Z * FF, Z * FF, Z * D + 32})
            s.add(n, 4);                        // h x acc qr kvr ckr cgr latent ikr iw topk cand mix a_* f_* pre glog
                                                // ridx rw row_tok pos sg su y
        for (size_t n : {Z * D, Z * g.q_lora, (Z + 2) * HD, (g.win + Z) * HD, Z * FF, Z * FF, Z * D})
            s.add(n, 2);                        // x16 qr16 lat16 ext sh16 h16 emb
        if (g.eg_layers > 0) s.add(Z * g.eg_cols * (g.eg_hd + g.eg_hd / 32), 1);
    }
    return s.n;
}

/// The prompt path's ring at most (ring_slots: its size is the link's, measured at load)
inline size_t ring_work_bytes(size_t expert) {
    const size_t stride = (expert + 255) / 256 * 256;
    return stride == 0 ? 0 : std::max<size_t>(1, ((size_t) 400 << 20) / stride / 4) * 4 * stride;
}

/// The prompt path's pinned rows: two chunks' embedding rows, and Engram rows
inline size_t chunk_pinned_bytes(const WorkGeo& g, size_t rows) {
    return 2 * rows * g.dim * 2 + 2 * rows * g.eg_layers * g.eg_cols * (g.eg_hd + g.eg_hd / 32);
}

}  // namespace maya::ds4
