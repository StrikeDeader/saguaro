// src/hy4/hy4_scratch.hpp - the step's buffers by the model's geometry: the engine's plan (hy4_model.cu scratch_bytes)
// and the model host's (models/hy4/hy4_spec.hpp) count them by these same sums.  (No GPU: hy4_spec_test.cpp.)
#pragma once

#include "hy4_pack.hpp"
#include "hy4_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace hy4 {

// (the kernels' own constants, held equal there by static_asserts)
inline constexpr size_t kScrSub = 64;                     // Impl::kSub
inline constexpr size_t kScrBand = 32u << 20;             // Impl::kBand (F16 values)
inline constexpr size_t kScrWCache = 80u << 20;           // Impl::kWCache (F16 values)
inline constexpr int kScrDenseBase = 8192, kScrDenseTop = 65536;

struct ScratchIn {
    size_t T = 1024;        // a prompt chunk's rows
    size_t A = 1024;        // the attention's (HY4_ATTN_SUB's sub-chunk, else T)
    int64_t max_ctx = 0;    // rounded up to whole groups of ix_kpool
    size_t dense_max = kScrDenseBase;
    size_t H = 64, ff = 0;  // the most heads / the widest dense FFN a GPU runs (ff 0: the model's)
    bool lat16 = false;
};

inline size_t scratch_floats(const Geo& g, const Engram& eg, const ScratchIn& in, size_t& f16, size_t& ints) {
    const size_t ff = in.ff == 0 ? (size_t) g.n_ff : in.ff, H = in.H, W = kScrWin;
    const size_t E = g.n_embd, hc = g.hc, maxk = (size_t) g.ix_top_k + g.ix_kpool, T = in.T, A = in.A;
    const size_t lat = g.n_lat, ffe = g.n_ff_exp, npool = (size_t) (in.max_ctx / g.ix_kpool + 1);
    const size_t egc = (size_t) std::max(1, eg.cols()) * std::max(1, eg.head_dim);
    size_t f = T * hc * E + 2 * T * E + 4 * A * E + T * hc + 2 * A * g.q_lora + A * H * g.k_mla + A * H * g.kv_row() +
               A * g.kv_row() + A * H * g.kv_lora + 2 * A * H * g.v_mla + std::max(3 * A * ff, 3 * T * ffe) +
               T * g.n_expert + T * 16 + 2 * T * lat;
    f += W * lat * 2 / 32 + 16 * W * ffe + 16 * W * ffe / 32 + 16 * W * lat;               // (the token path)
    f += attn_ws_values(kScrSub, H, (size_t) g.kv_lora, maxk) + kScrSub * npool;           // (the sub-batches)
    f += A * (g.ix_heads * g.ix_dim + 3 * g.ix_dim + g.ix_heads) + A + A * egc + A * (hc + 1) * E + T * E;
    f += 16 * T * lat + W * E + (size_t) W * g.n_vocab;                                     // (the sets' y, head)
    f += W * E / 32;                                                                        // (the side stream's)
    const size_t qk = std::max({H * (size_t) g.v_mla, ff, H * (size_t) g.kv_lora, (size_t) g.q_lora, egc, E});
    f16 = std::max(A * qk, T * std::max({E, lat, ffe})) + kScrBand + 16 * T * ffe + (in.lat16 ? T * lat : 0) +
          (A < T ? kScrWCache : 0);
    ints = T * 16 + 3 * T + A * maxk + A + 2 * 16 * T + 1024 + 4 * 16 * W + W * qk / 4 + 2 * W * lat / 4 +
           16 * W * ffe / 4 + A * egc / 4 + W * E / 4;
    return f;
}

// (without KV streaming's picked rows: Impl::pick_bytes)
inline size_t scratch_bytes(const Geo& g, const Engram& eg, const ScratchIn& in) {
    size_t f16 = 0, ints = 0;
    const size_t f = scratch_floats(g, eg, in, f16, ints);
    const size_t att = dense_att_values(kScrSub, in.H, (size_t) g.n_swa, in.dense_max);
    const size_t deq = dense_kbuf_rows((size_t) g.n_swa, in.A, in.dense_max, kScrSub);
    return f * 4 + f16 * 2 + ints * 4 + att * 6 + kScrSub * in.dense_max * 4 + deq * g.kv_row() * 2 + (96u << 20);
}

// What a load without a warm-up still allocates on the card at its first request: the light sets' rows (ds4_iq.cu
// light_buf: 512 experts x 16 rows of 8192 int8 and their float twins, for the one stream that runs sets), the
// hyper-connections' sums (hy4_kernels.cu hc_part_buf, hc_wsum_buf, hc_cnt_buf, rms_wsum_buf), the staging's second map.
// AMD: the engine's own charge there (plan()'s hip_later).  cuBLAS's workspace is not measured: Options::reserve_gb's.
inline constexpr size_t kScrLight = 512u * 16u * 8192u + 512u * 16u * 1024u;
inline size_t first_use_bytes(size_t T, bool hip) {
    if (hip) return 2 * kScrLight + (320u << 20);
    const size_t R = std::max<size_t>(T, 1024);
    return kScrLight + (T * kScrHcBlocks * (kScrHcM + 1) + 16 * R + R + 256) * 4 + (64u << 10);
}

// The pinned host memory of a load on one GPU: the Engram's gather, the CPU lane's hand-off, the streamed experts'
// bounce (kStage blobs), as Impl::load and Impl::stream_two allocate them.
inline constexpr size_t kScrStage = 128;   // Impl::kStage
inline size_t pinned_bytes(const Geo& g, const Engram& eg, size_t T, size_t blob, bool eg_scales) {
    const size_t mods = (size_t) std::max(1, eg.modules), cols = (size_t) std::max(1, eg.cols());
    size_t b = 4 * T * g.hc * g.n_embd + mods * T * cols * std::max(1, eg.head_dim) + 4 * T + 3 * 4 * T;   // (h_x, h_eg, h_valid, h_pos)
    if (eg_scales) b += 4 * mods * T * cols;                                             // (h_egs)
    b += 2 * 4 * T * 16 + 2 * 4 * T * g.n_lat + blob * kScrStage + 2 * 4 * g.n_expert;   // (h_ids, h_w, h_lat, h_cpu, h_stage, the maps)
    return b;
}

}  // namespace hy4
