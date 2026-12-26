// models/nemochonk/mtp/mtp.hpp - NemoChonk's MTP head (Mistral 5 Nano's next-token layer), job N0.10.
//
// The MTP layer is the model's one draft layer (PLAN-nemochonk section 3's "MTP layer", section 4's MTP row):
// one block after the trunk (the tiny model's blk.7, the nano model's last), DSA + MoE, eh_proj 2*dim -> dim,
// sharing the trunk's head.  ref.py (tools/nemochonk) transcribes llama.cpp 3ea58b12's graph; this library is
// its C++ transcription, held to the same goldens at every seam the family's fixtures carry (the MTP block's
// indexer scores / picks, the attention output, the MoE seams, h_nextn and the logits).
//
// What is NEW here (section 4's MTP row): the e + h norms, eh_proj on concat(emb, h), the layer's own DSA
// K/V + indexer state (a growable store the draft chain appends to and rolls back by row count), the depth-3
// draft chain, and the draft head over a likely-vocabulary subset (the QFN MtpDrafter's --mtp-draft-vocab
// precedent: a validated int32 id subset the head scores instead of the whole matrix).  The indexer's scores
// and picks are kernels/dsa.hpp's (N0.5), the MoE layer is moe/moe.hpp's (N0.7), and every matmul is
// moe.hpp's dense_mm; the rms norms are this header's mtp_rms_norm, op-order-identical to moe.hpp's rms_norm
// (moe.hpp's is not device-marked) - one arithmetic, no divergent copy, so a kernel checked against another
// copy of itself proves nothing.  The device norm kernel runs its own warp-shuffle reduction (mtp.cu:4-6).
//
// The attention over the picked rows (ref.py's dsa() tail) is this library's: one K/V head (MQA), the picks
// shared across the query heads, the softmax in double the way ref.py's einsum runs.  It is the correctness
// reference; the tuned MQA-256 kernel over 2048 picked rows is N0.6's.
//
// BACKENDS.  mtp.cpp is the host backend (the parity tests'); mtp.cu is the CUDA / HIP single source (nvcc
// sm_75+, hipcc wave32) carrying the layer's own device kernels - the attention and the rms norms - over the
// same inline core (mtp_attn_head, NEMOCHONK_HD), so a row's op order is the same on every backend.  The
// projections, the indexer and the MoE reach the device through their own libraries' kernels (dsa.cu,
// moe_gpu.cu) and the runtime's GEMV (N0.9); this library does not restate them.
//
// Library, not a runtime piece (N0): the step allocates its scratch, the chain state is the caller's, no
// device, no env knobs (CFG-2).  Pointer space follows the backend: host pointers for mtp.cpp, device
// pointers for mtp.cu (the API copies nothing itself).
#pragma once

#include "nemochonk/kernels/dsa.hpp"
#include "nemochonk/moe/moe.hpp"

#include <cstdint>
#include <string>
#include <vector>

// host and device under nvcc / hipcc, nothing in a plain C++ build (kernels/dsa.hpp's macro)
#if defined(__CUDACC__) || defined(__HIPCC__)
#ifndef NEMOCHONK_HD
#define NEMOCHONK_HD __host__ __device__
#endif
#else
#ifndef NEMOCHONK_HD
#define NEMOCHONK_HD
#endif
#endif

namespace nemochonk::mtp {

using nemochonk::dsa::Config;   // the indexer's geometry (heads, dim, topk, eps)

// The MTP layer's geometry.  Nano: dim 3072, 16 query heads x 256 over 1 K/V head of 256, indexer 4 x 128
// top-2048, depth 3.  Tiny: dim 128, 4 x 64, indexer 4 x 32 top-8.
struct Shapes {
    int64_t dim = 0;      // the hidden size (embedding_length)
    int64_t heads = 0;    // attention.head_count: the query heads (MQA: one K/V head serves them all)
    int64_t head_dim = 0; // attention.key_length: the K/V head dim
    Config indexer;       // the lightning indexer's own geometry
    int64_t depth = 3;    // the draft chain's depth (nextn_predict_layers x the chain length)
    float eps = 1e-5f;    // attention.layer_norm_rms_epsilon: the rms norms'
    float dsa_eps = 1e-6f; // attention.layer_norm_epsilon: the indexer's LayerNorms' own
};

// One MTP layer's weights, as raw GGUF rows (numpy order: a 2-D weight is (out, in)).  The 1-D norms are F32
// and handed as float; the 2-D weights as their raw bytes plus ggml type, exactly as moe::Layer takes them, so
// dense_mm reads them.  pre_exp_norm_w is null when the block carries no ffn_pre_exp_norm (the shortcut MoE
// read); the MTP block does (ref.py's mtp() falls back to the FFN input when it is absent).
struct Weights {
    // nextn: the e + h norms, eh_proj, the shared head norm
    const float *enorm_w = nullptr, *hnorm_w = nullptr, *shared_head_norm_w = nullptr;
    uint32_t t_eh_proj = moe::kTypeF32;
    const uint8_t *eh_proj_w = nullptr;   // (dim, 2 * dim)
    // the DSA layer's projections (MQA: k and v are one head)
    uint32_t t_q = moe::kTypeF32, t_k = moe::kTypeF32, t_v = moe::kTypeF32, t_o = moe::kTypeF32;
    const uint8_t *q_w = nullptr, *k_w = nullptr, *v_w = nullptr, *o_w = nullptr;
    // the lightning indexer's projections and its two LayerNorms
    uint32_t t_iq = moe::kTypeF32, t_ik = moe::kTypeF32, t_iw = moe::kTypeF32;
    const uint8_t *iq_w = nullptr, *ik_w = nullptr, *iw_w = nullptr;
    const float *q_norm_w = nullptr, *q_norm_b = nullptr, *k_norm_w = nullptr, *k_norm_b = nullptr;
    // the two FFN-input norms
    const float *attn_norm_w = nullptr, *ffn_norm_w = nullptr, *pre_exp_norm_w = nullptr;
    // the MoE layer (N0.7's library)
    moe::Layer moe;
    // the shared head (output.weight, (vocab, dim)); the draft head scores a subset of its rows
    uint32_t t_head = moe::kTypeF32;
    const uint8_t *head_w = nullptr;
    int64_t vocab = 0;
};

// The layer's own DSA K/V + indexer state: the rows the draft chain has appended, f32 for the correctness path
// (the goldens' arithmetic).  Section 3's int8 K/V + key store (528 B / 132 B a row) is the card's memory
// layout - kernels/dsa.hpp's quant_kv / quant_key quantise these rows for it - and N1.4's host tier streams
// it; what this library owns is the store's growth and its rollback by row count (the draft chain's rejects).
struct State {
    int64_t cap = 0;   // rows the buffers hold
    int64_t n = 0;     // rows present (the causal end the next step sees)
    std::vector<float> k, v;   // (cap, head_dim)
    std::vector<float> ik;     // (cap, indexer.dim)
    void reserve(int64_t rows, int64_t head_dim, int64_t idim);
    // append `rows` rows from the (rows, head_dim) k / v and (rows, idim) ik buffers
    void append(const float* k, const float* v, const float* ik, int64_t rows, int64_t head_dim, int64_t idim);
    // drop the last `rows` rows (a draft the verify rejected); clamped to [0, n]
    void rollback(int64_t rows);
    void clear() { n = 0; }
};

// Every seam the MTP block's goldens carry, for T rows.  The MoE seams are moe::MoeResult's (N0.7 fills them).
struct Result {
    std::vector<float> x;        // (T, dim): eh_proj on concat(e, h) - the golden's mtp_x
    std::vector<float> q;        // (T, heads * head_dim): the attention queries
    std::vector<float> k, v;     // (T, head_dim): the attention keys / values (appended to the state)
    std::vector<float> iq;       // (T, indexer.heads * indexer.dim): the indexer queries
    std::vector<float> ik;       // (T, indexer.dim): the indexer keys (appended to the state)
    std::vector<float> iw;       // (T, indexer.heads): the indexer head weights
    std::vector<float> score;    // (T, n): the indexer scores (n = the state's rows after the append)
    std::vector<int32_t> picks;  // (T, indexer.topk): the picked positions, -1 past a row's count
    std::vector<float> margin;   // (T): the near-tie margin
    std::vector<float> kqv;      // (T, heads * head_dim): the attention output - the golden's kqv_out
    std::vector<float> mixer;    // (T, dim): the attn_output projection - the golden's mixer_out
    std::vector<float> resid;    // (T, dim): x + mixer
    std::vector<float> y;        // (T, dim): resid + the MoE - the golden's ffn_out
    std::vector<float> mh;       // (T, dim): the shared head norm - the golden's h_nextn / result_norm
    std::vector<float> logits;   // (T, vocab): the shared head
    moe::MoeResult moe;
};

// ---- the inline core (host and device alike): the attention over one row's picked positions
// One query head against the state's K / V over the row's picks.  picks holds the row's picked positions
// (-1 past its count); the softmax is in double the way ref.py's dsa() einsum runs (the dots and the
// exp / sum in f64, the output f32), the scores divided by sqrt_hd in f64 as ref.py divides.  oh is
// head_dim floats.
NEMOCHONK_HD inline void mtp_attn_head(const float* qh, const float* K, const float* V, const int32_t* picks,
                                       int64_t topk, int64_t head_dim, double sqrt_hd, float* oh) {
    double mx = -INFINITY;
    for (int64_t i = 0; i < topk; ++i) {
        const int64_t s = picks[i];
        if (s < 0) break;
        double dot = 0.0;
        for (int64_t d = 0; d < head_dim; ++d) dot += (double) qh[d] * (double) K[s * head_dim + d];
        const double sc = dot / sqrt_hd;
        if (sc > mx) mx = sc;
    }
    if (mx == -INFINITY) {   // no picks: the row attends to nothing
        for (int64_t d = 0; d < head_dim; ++d) oh[d] = 0.0f;
        return;
    }
    double z = 0.0;
    for (int64_t d = 0; d < head_dim; ++d) oh[d] = 0.0;
    for (int64_t i = 0; i < topk; ++i) {
        const int64_t s = picks[i];
        if (s < 0) break;
        double dot = 0.0;
        for (int64_t d = 0; d < head_dim; ++d) dot += (double) qh[d] * (double) K[s * head_dim + d];
        const double e = std::exp(dot / sqrt_hd - mx);
        z += e;
        for (int64_t d = 0; d < head_dim; ++d) oh[d] += e * (double) V[s * head_dim + d];
    }
    const double inv = 1.0 / z;
    for (int64_t d = 0; d < head_dim; ++d) oh[d] = (float) (oh[d] * inv);
}

// One rms norm row in ggml-cpu's order (moe.hpp's rms_norm): f64 sum of f32 squares, f32 mean and 1 / sqrt,
// f32 (x * inv) * w.  y may equal x.
NEMOCHONK_HD inline void mtp_rms_norm(const float* x, float* y, const float* w, int64_t n, float eps) {
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) s += (double) x[i] * (double) x[i];
    const float mean = (float) (s / (double) n), inv = 1.0f / std::sqrt(mean + eps);
    for (int64_t i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
}

// ---- the host side (mtp.cpp)
// One MTP step over T rows (ref.py's mtp()): entry t reads emb[t] (the next token's embedding row) and h[t]
// (the trunk row), runs e + h norms -> eh_proj -> the DSA layer (its projections, the indexer's scores and
// picks over the state, the attention over the picked rows) -> the MoE layer -> the shared head norm -> the
// head.  The state's rows are appended before the scores (the causal end is n0 + t + 1 per row, as in
// index_scores_f32); a batch step runs on an empty state (n0 = 0), the draft chain on a carried one.
// head_w / vocab score the full head into Result::logits; a null head_w leaves them empty (the draft head
// scores a subset instead).  stream is the backend's (null = the host backend's own).
void mtp_step(const Shapes& s, const Weights& w, const float* emb, const float* h, int64_t T, State& state,
              Result& R, void* stream = nullptr);

// The draft head over a likely-vocabulary subset (the QFN MtpDrafter's --mtp-draft-vocab precedent).
// `ids` is the subset (n_ids token ids); validate_draft_vocab checks it the way QFN's loader does - a whole
// number of int32s, every id inside [0, vocab), none repeated - and returns false (leaving `err` set) on a
// violation, the subset then skipped.  draft_head_logits scores mh (T, dim) against the subset's head rows
// into out (T, n_ids): the subset's rows are gathered and run through the shared head's own dense_mm, so the
// subset's logits are the full head's on those ids, bit for bit.
bool validate_draft_vocab(const int32_t* ids, int64_t n_ids, int64_t vocab, std::string& err);
void draft_head_logits(const Shapes& s, const Weights& w, const float* mh, const int32_t* ids, int64_t T,
                       int64_t n_ids, std::vector<float>& out, void* stream = nullptr);

// ---- the device side (mtp.cu): the layer's own kernels, over the same inline core as mtp.cpp
// The runtime's device pipeline (N1.1) runs the projections, the indexer and the MoE through their own
// libraries' device kernels (dsa.cu, moe_gpu.cu) and the runtime's GEMV (N0.9), and these between them: the
// attention over the picked rows, the rms norms and the entries' fused norms + concat (PLAN-nc-fuse-141
// item 2).  Pointers are the backend's (device memory under nvcc / hipcc); stream is the backend's (null =
// its default).  mtp_attn_launch runs mtp_attn_head over T * heads (row, head) pairs - one thread a pair,
// the correctness-first shape N0.11 tunes; the norms are one warp a row.  mtp.cpp never calls them, so a
// tree with no toolkit builds the family unchanged.
void mtp_attn_launch(const float* q, const float* K, const float* V, const int32_t* picks, int64_t T,
                     int64_t heads, int64_t head_dim, int64_t topk, float* kqv, void* stream = nullptr);
void mtp_rms_norm_launch(const float* x, float* y, const float* w, int64_t rows, int64_t n, float eps,
                         void* stream = nullptr);
// The entries' two norms and their concat in one launch: a block an entry, each warp running mtp_rms_norm's
// row order (mtp.cu's rms_norm_row_warp) - cat (rows, 2n) = the embedding row's norm then the trunk row's,
// the norms the separate launches' bits and the layout the caller's copy2d's bytes.
void mtp_entry_norms_launch(const float* emb, const float* hin, const float* ew, const float* hw, float eps,
                            float* cat, int64_t rows, int64_t n, void* stream = nullptr);

}  // namespace nemochonk::mtp