// models/glimmer/kernels/dflash2_metal.cpp - the DFlash-2 drafter's Metal backend: the kernels in MSL (dflash2_metal_msl.inc),
// everything else shared with the CUDA / HIP backend unchanged.  The class, the gate, the load-time widening and the host
// helpers come from dflash2_host.inc and dflash2_class.inc (the same two files dflash2.cu includes); only the launchers
// between them are Metal's.  The CUDA runtime names the shared code uses (cudaMalloc, streams, cudaMemcpy2DAsync) are the
// metal_compat shim over strata::gpu, so the one project builds on this third backend with no Mac copy of the drafter.
#include "dflash2.hpp"

#include "head.hpp"

#include "dflash2_body.inc"

#include <cuda_runtime.h>   // the metal_compat shim: cudaMalloc / streams / cudaMemcpy2DAsync over strata::gpu

#include "../../../src/kernels/metal/launch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace glimmer::kernels {

#include "dflash2_host.inc"

namespace {

const char* const kMsl =
#include "dflash2_metal_msl.inc"
    ;

template <class A>
void launch(const std::string& fn, const A& a, int64_t groups, uint32_t threads, void* stream, int64_t groups_y = 1) {
    maya::kernels::metal::launch("dflash2", kMsl, fn, a, {(uint32_t) groups, (uint32_t) groups_y}, threads, stream);
}
// (sync(what, stream) comes from dflash2_host.inc - cudaDeviceSynchronize on a null stream, the launchers' barrier)

// The MSL arg structs' host mirrors (a device pointer is its 8-byte GPU address).
struct ConvArgs {
    const float* x; const float* dyn; const float* base; const float* resid; float* out;
    uint64_t dyn_stride; uint32_t rows, block, H, group, kernel, has_resid;
};
struct RopeTableArgs { const int32_t* pos; float* table; uint32_t rows, rope_dim; float ts; };
struct NormRopeArgs {
    const float* q; const float* k; const float* gq; const float* gk; const float* table; float* qo; float* ko;
    uint32_t block, q_block, q_heads, k_heads, head_dim; float eps;
};
struct AttnArgs {
    const float* q; const float* kblk; const float* vblk; float* out; const float* k[8]; const float* v[8]; int64_t s[8];
    int32_t slots, window, rows, q_rows, q_heads, kv_heads, hd, causal;
};
struct TopkArgs {
    const float* logits; float* cval; int32_t* cidx; float* val; int32_t* tok; int64_t lstride, n; int32_t top_k, chunks;
};
struct SelectArgs {
    const float* hp; const float* val; const int32_t* tok; const float* pred_cb; const float* succ_cb;
    int32_t* out_tok; float* out_prob; int32_t anchor[8]; int32_t rank, top_k, rows;
};
static_assert(kDf2Chats == 8, "the MSL structs hold 8 conversations");
struct KvRingArgs {
    const float* kin; const float* vin; const float* gk; const int32_t* pos; const float* table;
    float* kring[8]; float* vring[8]; uint64_t first, each, slots; uint32_t rows, heads, head_dim; float eps;
};

// df2_conv over blocks of `block` rows, one a conversation (the CUDA conv_rows' contract): the shift stays inside each.
void conv_rows(const float* x, const float* dyn, int64_t dyn_stride, const float* base, const float* resid,
               float* out, int64_t rows, int64_t block, int64_t H, int64_t group, int64_t kernel, void* stream) {
    if (rows <= 0) return;
    const int64_t n = rows * H;
    const ConvArgs a{x, dyn, base, resid, out, (uint64_t) dyn_stride, (uint32_t) rows, (uint32_t) block,
                     (uint32_t) H, (uint32_t) group, (uint32_t) kernel, resid != nullptr};
    launch("df2_conv", a, (n + 255) / 256, 256, stream);
    sync("glimmer::kernels::df2_conv", stream);
}

}  // namespace

void df2_rope_table(const int32_t* pos, int64_t rows, float theta, int64_t rope_dim, float* table, void* stream) {
    if (rows <= 0) return;
    const float ts = std::pow(theta, (float) (-2.0 / (double) rope_dim));   // f32, as rope_table_row computes it
    const RopeTableArgs a{pos, table, (uint32_t) rows, (uint32_t) rope_dim, ts};
    launch("df2_rope_table", a, (rows * (rope_dim / 2) + 255) / 256, 256, stream);
    sync("glimmer::kernels::df2_rope_table", stream);
}

namespace {

/// The drafter's float matrices: the shared lane's GEMV reads a weight row once for 8 rows.
void df2_gemv_wide(int type, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t rows, void* stream) {
    gemv(type, w, x, y, n_in, n_out, rows, stream);
}

// df2_norm_rope_qk over blocks of `block` rows; q (and qo) hold only the first q_block rows of each.  A simdgroup a (row,
// head) over q_heads then k_heads; a q row past q_block is skipped in the kernel.
void norm_rope_rows(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo,
                    float* ko, int64_t rows, int64_t block, int64_t q_block, int64_t q_heads, int64_t k_heads,
                    int64_t head_dim, float eps, void* stream) {
    if (rows <= 0) return;
    if (head_dim > 256) throw std::runtime_error("glimmer::kernels::df2_norm_rope_qk: head_dim above 256 (the kernel's head scratch)");
    const NormRopeArgs a{q, k, gq, gk, table, qo, ko, (uint32_t) block, (uint32_t) q_block, (uint32_t) q_heads,
                         (uint32_t) k_heads, (uint32_t) head_dim, eps};
    launch("df2_norm_rope_qk", a, rows * (q_heads + k_heads), 32, stream);
    sync("glimmer::kernels::df2_norm_rope_qk", stream);
}

// df2_kv_ring for several conversations: row r is conversation (first + r) / each's.  A simdgroup a (row, head).
void ring_rows(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table,
               const Rings& krings, const Rings& vrings, int64_t first, int64_t each, int64_t slots, int64_t rows,
               int64_t heads, int64_t head_dim, float eps, void* stream) {
    if (rows <= 0) return;
    if (head_dim > 256) throw std::runtime_error("glimmer::kernels::df2_kv_ring: head_dim above 256 (the kernel's head scratch)");
    KvRingArgs a{kin, vin, gk, pos, table, {}, {}, (uint64_t) first, (uint64_t) each, (uint64_t) slots,
                 (uint32_t) rows, (uint32_t) heads, (uint32_t) head_dim, eps};
    for (int i = 0; i < kDf2Chats; ++i) { a.kring[i] = krings.at[i]; a.vring[i] = vrings.at[i]; }
    launch("df2_kv_ring", a, rows * heads, 32, stream);
    sync("glimmer::kernels::df2_kv_ring", stream);
}

/// df2_attention for `m` conversations: the first q_rows queries of each over its ring and all `rows` of its block's keys.
void attention_rows(const float* q, const AttnChats& chats, int64_t m, const float* kblk, const float* vblk, int64_t slots,
                    int64_t window, int64_t rows, int64_t q_rows, int64_t q_heads, int64_t kv_heads, int64_t head_dim,
                    bool causal, float* out, void* stream) {
    if (rows <= 0 || q_rows <= 0 || m <= 0) return;
    if (head_dim > kHeadDimMax) throw std::invalid_argument("glimmer::kernels::df2_attention: head_dim above 256");
    AttnArgs a{q, kblk, vblk, out, {}, {}, {}, (int32_t) slots, (int32_t) window, (int32_t) rows, (int32_t) q_rows,
               (int32_t) q_heads, (int32_t) kv_heads, (int32_t) head_dim, causal};
    for (int64_t i = 0; i < m; ++i) a.k[i] = chats.k[i], a.v[i] = chats.v[i], a.s[i] = chats.s[i];
    const char* const fn = head_dim <= 32 ? "df2_attention_u1" : head_dim <= 64 ? "df2_attention_u2"
                         : head_dim <= 128 ? "df2_attention_u4" : "df2_attention_u8";
    launch(fn, a, (q_rows * (q_heads / kv_heads) + 15) / 16, 64, stream, m * kv_heads);
    sync("glimmer::kernels::df2_attention", stream);
}

/// df2_select for `m` conversations of `rows` rows each, every walk from its own anchor.
void select_rows(const float* hp, const float* val, const int32_t* tok, int cb_type, const float* pred_cb,
                 const float* succ_cb, int64_t rank, int64_t top_k, int64_t rows, const Anchors& anchors, int64_t m, int32_t* out_tok,
                 float* out_prob, void* stream) {
    if (rows <= 0 || m <= 0) return;
    if (cb_type != kF32) throw std::invalid_argument("glimmer::kernels::df2_select: the codebooks are F32 here");
    if (rank > 256 || top_k > 256) throw std::invalid_argument("glimmer::kernels::df2_select: rank / top_k above 256");
    SelectArgs a{hp, val, tok, pred_cb, succ_cb, out_tok, out_prob, {}, (int32_t) rank, (int32_t) top_k, (int32_t) rows};
    for (int64_t i = 0; i < m; ++i) a.anchor[i] = anchors.tok[i];
    launch("df2_select", a, m, 256, stream);
    sync("glimmer::kernels::df2_select", stream);
}

}  // namespace

void df2_topk(const float* logits, int64_t lstride, int64_t n, int64_t rows, int64_t top_k, float* val, int32_t* tok,
              void* stream) {
    if (rows <= 0 || top_k <= 0) return;
    const int64_t chunks = (n + 4095) / 4096;
    const size_t cells = (size_t) (rows * chunks * top_k);
    uint8_t* const scr = dev_scratch(kScrTopk, cells * 8);
    if (scr == nullptr) throw std::runtime_error("glimmer::kernels::df2_topk: no memory for the slices' lists");
    const TopkArgs a{logits, (float*) scr, (int32_t*) scr + cells, val, tok, lstride, n, (int32_t) top_k, (int32_t) chunks};
    launch("df2_topk_part", a, rows, 256, stream, chunks);
    launch("df2_topk_merge", a, rows, 256, stream);
    sync("glimmer::kernels::df2_topk", stream);
}

#include "dflash2_class.inc"

}  // namespace glimmer::kernels
