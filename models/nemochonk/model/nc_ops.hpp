// models/nemochonk/model/nc_ops.hpp - the NemoChonk Model's composite ops (N1.1): the calls whose host and device
// entries differ in the N0 libraries (the DSA indexer's scores / picks, the MQA attention, the MoE layer, the
// row norms the MTP head runs) behind one signature, plus the few element ops the Model's wiring needs (add,
// scale, the int8 K/V and key stores).  One implementation per build, the kernels libraries' rule:
// nc_ops_cpu.cpp (host pointers, the parity tests' backend) or nc_ops_gpu.cu (device pointers, CUDA / HIP).
// The arithmetic is the libraries' own - nothing here re-implements a kernel (the nc-n0-fixes rule): the
// stores call dsa.hpp / mqa.hpp's inline quantizers, the norms the libraries' norm rows.
//
// The hc / mm / gdp / gdp_chunk libraries already take one API on every backend; the Model calls them directly.
#pragma once

#include "nemochonk/kernels/mqa.hpp"
#include "nemochonk/moe/moe_types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace nemochonk::model::ops {

// ---- the dense matmul over any weight type the backend runs: y (rows, out) = x (rows, in) @ W^T
struct Mat {
    const void* w = nullptr;   // the backend's copy of the raw GGUF rows
    uint32_t type = 0;         // the ggml type id
    int64_t in = 0, out = 0;
};
bool mat_supported(uint32_t type);   // F32 / BF16 / Q8_0 / Q4_K / Q5_K / Q6_K everywhere (mm.hpp, the K-quants
                                     // PLAN-nc-dense-kquant-gpu); the CPU build also every other moe.hpp type
                                     // (its matmul falls back to moe::dense_mm)
void matmul(const Mat& m, const float* x, float* y, int64_t rows);
// several weights over one input (rows ldy apart in y; 0: out): one launch and one activation rounding where the
// backend groups them (Q8_0 decode rows on a card), else matmul by matmul
struct MatOut {
    const Mat* m = nullptr;
    float* y = nullptr;
    int64_t ldy = 0;
};
void matmul_multi(const MatOut* outs, int n, const float* x, int64_t rows);
// frees the ops' grow-only staging on every card (the model's destructor: nothing of it outlives the model)
void release_scratch();
// the kernels' activation scratch a card needs, reserved at bind so no step allocates (a captured step cannot):
// the largest shapes the card's layers run
struct KernelScratchShape {
    int64_t rows = 0;                  // tokens a pass (max_chunk, max_rows x max_width)
    int64_t mm_in = 0, mm_out = 0;     // the largest dense product's in / out
    int64_t moe_in = 0, moe_items = 0; // the MoE inputs' width (gate / latent); the picks' rows x expert width
    int64_t gdp_rh = 0;                // the chunked scan's rows x heads (0: no GDP layer on the card)
    int gdp_tier = 0;
    int mqa_heads = 0, mqa_dim = 0, mqa_topk = 0;   // the sparse attention (0: none on the card)
    bool native = false;   // the file has dense matrices of the native route's types (kernels/mm_route.hpp): its scratch too
    void merge(const KernelScratchShape& o);
};
size_t nc_kernel_scratch_bytes(int dev, const KernelScratchShape& s);
// allocates them on `dev` for the calling host thread (the buffers are per thread); idempotent, cheap when held
bool kernel_scratch_reserve(int dev, const KernelScratchShape& s);
// the pair split's gather: segment i's T rows of `rows_i` floats, packed one segment after another in `stage`, into
// y_i + t * ldy_i (up to 8 segments)
struct ScatterSeg {
    float* y = nullptr;
    int64_t ldy = 0, rows = 0;
};
void scatter_segs(const float* stage, const ScatterSeg* segs, int n, int64_t T);
// out[r] = the first index of row r's largest value (rows of V floats, `out` int32 on the rows' side)
void argmax_rows(const float* x, int64_t V, int64_t rows, int32_t* out);

// ---- the element ops
void rms_norm_rows(const float* x, const float* w, float* y, int64_t rows, int64_t n, float eps);
void layer_norm_rows(const float* x, const float* w, const float* b, float* y, int64_t rows, int64_t n, float eps);
// The MTP entries' two norms and their concat in one launch (PLAN-nc-fuse-141 item 2): cat (rows, 2n) = the
// embedding row's rms norm then the trunk row's - the norms are rms_norm_rows's bits, the layout the
// caller's copy2d's bytes.  The caller gates (nc_fuse.hpp's fuse_norm_on); the unfused path stays the two
// norms and the two copies at the call site.
void mtp_entry_norms(const float* emb, const float* hin, const float* ew, const float* hw, float eps, float* cat,
                     int64_t rows, int64_t n);
void add(float* y, const float* a, const float* b, int64_t n);   // y = a + b (y may alias a or b)
void scale(float* x, float s, int64_t n);

// ---- the TP group's all-reduce sum (PLAN-nc-speed-ep; nc_tp_comm.hpp's complete_reduce): out[i] = the
// members' partials added in MEMBER ORDER (parts.p[0] .. parts.p[nm - 1], ik2's --tp invariant: the same
// bits on every member so the replicated parts stay identical).  The body is one order on every backend
// (the glm_tp_sum.inc rule, saguaro/q1-gl-speed-tp:models/glimmer/kernels/glm_tp_sum.inc:24-29); `stream`
// the card's stream (null: the current one)
struct NcTpPartsF32 {
    const float* p[8] = {};   // kNcTpMax's bound (nc_tp_comm.hpp): a group of at most 8 needs no device-side array
};
void tp_sum_f32(const NcTpPartsF32& parts, int64_t nm, float* out, int64_t n, void* stream);

// ---- the GDP conv over a read's chunk in one launch (N1.2's fusion): seq ((T + K - 1), C) = the conv history's
// K - 1 rows then the chunk's qkv rows; out (T, C)[t] from seq rows t .. t + K - 1 - kernels/gdp_body.inc's
// gdp_conv_elem per channel, the step kernel's own op order (bit for bit the token-by-token conv)
void gdp_conv_seq(const float* seq, const float* kW, float* out, int64_t T, int64_t C, int64_t K);

// ---- N1.4's host tier: dst row pairs[2i] <- src row pairs[2i + 1] (row_bytes each, a multiple of 4; pairs on
// the device)
void gather_rows(void* dst, const void* src, size_t row_bytes, const int* pairs, int n);

// ---- the stores (Ken Q5: int8 K/V and int8 indexer keys at every context; dsa.hpp's row formats)
// rows store rows from `code` / `scale` on, code_stride bytes / scale_stride floats apart: K then V a row
// (mqa.hpp's quant_kv_token: 2 * dim codes, 2 * kv_blocks(dim) scales); the indexer key (dsa.hpp's quant_key:
// dim codes, one scale) into dense rows
void kv_store(std::int8_t* code, long long code_stride, float* scale, long long scale_stride, const float* k,
              const float* v, int64_t rows, int dim);
void key_store(std::int8_t* code, float* scale, const float* ik, int64_t rows, int dim);
// The indexer's k norm and the key store in one launch (PLAN-nc-fuse-141 item 2): code / scale from the raw
// kn rows `x` (the norm's input), the norm dsa_launch.cu's layer_norm_rows_kernel's own body and block_sum
// and the store dsa.hpp's quant_key over the shared row - the store's bytes are the two launches'.  The
// caller gates; the unfused path stays layer_norm_rows + key_store.
void key_store_ln(std::int8_t* code, float* scale, const float* x, const float* w, const float* b, float eps,
                  int64_t rows, int dim);

// ---- the DSA indexer (kernels/dsa.hpp): row t of the (T, n) matrix sees n0 + t + 1 positions
void index_scores_i8(const float* iq, const float* iw, const std::int8_t* kcode, const float* kscale, int n0, int T,
                     int n, int heads, int dim, float* out);
void index_scores_f32(const float* iq, const float* iw, const float* ik, int n0, int T, int n, int heads, int dim,
                      float* out);
// picks (T, topk) in position order, -1 past each row's count; the counts min(n0 + t + 1, topk)
void index_picks(const float* score, long long stride, int n0, int T, int topk, int* picks, float* margin);

// ---- the attention over the picks: the int8 store through N0.6's MQA (decode split-K + merge), or the
// f32 reference store through N0.10's per-head core (the correctness path, kv_ref)
// call_T: the rows of the call these T are a part of (0: T) - it picks the kernel, so a part's bits are the whole's
void mqa_i8(const float* q, const std::int8_t* code, long long code_stride, const float* scale,
            long long scale_stride, const int* picks, int n0, int T, const mqa::Config& c, int splits, float* out,
            int call_T = 0);
void attn_f32(const float* q, const float* K, const float* V, const int* picks, int T, int heads, int head_dim,
              int topk, float* out);
// mqa_i8's workspace on the current card at its largest shape (a 64-row tile, all topk picks; nc_place.hpp
// stage_buffers books it): bind() reserves it, so a first long read allocates nothing
void mqa_reserve(int heads, int dim, int topk, int splits, size_t max_T);
// the current card's ops scratch released (the model leaving the card: ~NcModel)
void scratch_release();

// ---- the MoE layer (N0.7's library: the CPU core, or moe_gpu.cu over the layer's device buffer plan)
struct MoeLayer;
struct MoeLayerDeleter {
    void operator()(MoeLayer* p) const;
};
using MoeLayerPtr = std::unique_ptr<MoeLayer, MoeLayerDeleter>;
// `host` points at the GGUF's host rows; the GPU build uploads them once (the plan's buffers for max_T rows)
// experts_on_card false (N1.3's residency): no expert buffers - moe_experts reads the residency's tables
MoeLayerPtr moe_make(const moe::Layer& host, size_t max_T, bool experts_on_card = true);
// y (T, dim) = the layer on x (the FFN read) and routed (the shortcut read); T <= max_T
void moe_run(MoeLayer& L, const float* x, const float* routed, size_t T, float* y);
// the experts' and the layer's own device bytes (0 on the CPU build: the weights are read in place)
size_t moe_device_bytes(const MoeLayer& L);

// ---- the same layer in parts (N1.3: the residency's lane and the shortcut overlap - moe_run is front, experts
// with the layer's own rows, back).  front: the router and the latent down on the shortcut read, the picks
// (T, k) and the latent (T, latent) to host.  put_slots: the lane's slots (host, (T, k, latent)) into the slot
// buffer - before experts, which overwrite the rows of the experts their tables hold.  experts: the grouped
// experts whose table entries are set (device pointer arrays, n entries; null = the lane's).  back: the
// weighted slots in pick order, the routed norm, the shared expert on x, latent up + add into y.
void moe_front(MoeLayer& L, const float* routed, size_t T, int32_t* ids_h, float* latent_h);
void moe_put_slots(MoeLayer& L, size_t T, const float* slots_h);
void moe_experts(MoeLayer& L, size_t T, const uint8_t* const* up_tab, const uint8_t* const* down_tab);
void moe_back(MoeLayer& L, const float* x, size_t T, float* y);
const moe::Layer& moe_layer(const MoeLayer& L);
// expert parallel within a P2P pair (DS4_EP's split, src/ds4/ds4_model.cu ep_*: the partner computes its share of
// the picks on its own card and the owner takes the result): after moe_front on the owner (the current card), the
// picks and the latent go to `far_dev` over P2P, the far card runs the experts its tables hold into its own slot
// buffer, the rows come back, and the owner's slots take them where its own table has none and the far table has
// one (`far_up_own`: the far up table's copy on the owner) - a pick neither card holds keeps the slot the CPU lane
// wrote.  Event-ordered, no host wait.
void moe_experts_ep(MoeLayer& L, size_t T, const uint8_t* const* up_tab, const uint8_t* const* down_tab, int own_dev,
                    int far_dev, const uint8_t* const* far_up, const uint8_t* const* far_down,
                    const uint8_t* const* far_up_own);
// a read's MoE through grouped integer products (moe/moe_read.hpp; the card builds with the MMQ library): ready() when
// the layer's card and types have them and the read is wide enough, front() the route and the latent (as moe_front,
// the picks stay on the card), finish() the experts of both cards' tables, the shared expert and the sum into y.
// reserve() once at bind, on the owner and the partner (far_dev -1: none)
bool moe_read_ready(const MoeLayer& L, size_t T);
// each row's first maximum and its softmax probability, on the card: idx[r], p[r]
void argmax_prob_rows(const float* x, int64_t V, int64_t rows, int32_t* idx, float* p);
// a prepared step's pending h rows (nc_step.inc): tab (on the card) holds two addresses a row, its window's rows and the
// row it starts from.  in: hin (R x w rows) = the start row, then h's; out: the window and the pending row move on
void step_pend_in(const void* tab, const float* h, float* hin, int R, int w, int64_t E);
void step_pend_out(const void* tab, const float* h, const float* hin, int R, int w, int64_t E);
size_t moe_read_bytes(size_t dim, size_t experts, size_t top_k, size_t latent, size_t ffn, size_t max_T);   // a card's
void moe_read_reserve(MoeLayer& L, int far_dev);
void moe_picks_install();   // the per-pick kernels (moe/moe_pick.cu), once before the first step
void moe_read_front(MoeLayer& L, const float* routed, size_t T);
void moe_read_finish(MoeLayer& L, const float* x, size_t T, float* y, const uint8_t* const* up_tab,
                     const uint8_t* const* down_tab, int far_dev, const uint8_t* const* far_up,
                     const uint8_t* const* far_down);
// the merge alone (the device test's entry): slots[i] = far_slots[i] where !up_tab[ids[i]] && far_up_own[ids[i]]
void ep_merge(float* slots, const float* far_slots, const int32_t* ids, const uint8_t* const* up_tab,
              const uint8_t* const* far_up_own, int64_t items, int lat);
// EP's work buffers for the pair (own, far) at the layer's planned rows, reserved at bind (no step allocates)
void moe_ep_reserve(MoeLayer& L, int own_dev, int far_dev);
// the backend's card computes these expert types (the CPU build: all; a card build: not F32 / BF16)
bool moe_experts_on_card_ok(uint32_t t_up, uint32_t t_down);
// moe_front with no host copies keeps the picks for moe_experts (the card build; the CPU core needs them on host)
bool moe_routes_on_card();

}  // namespace nemochonk::model::ops
