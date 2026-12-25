// models/glimmer/kernels/dflash2.hpp - Muse Glimmer 1.5 30B's DFlash-2 drafter (GL0.7).
//
// The drafter is ref/PLAN-glimmer.md's DFlash-2 block drafter for this geometry, generalised from
// QFN's Dflash2Drafter (engines/qfn's core/dflash2.cpp + kernels/cuda/dflash2.cu, the Flash-Next /
// Qwen4 packs) and held to llama.cpp 3cf03257's src/models/dflash.cpp (VARIANT_DFLASH2 - the
// selector_meta path: the grouped dynamic convolutions and the candidate selector), whose graph is
// the reference the parity test runs against.  The GGUF is the `dflash` architecture with the
// DFlash2 keys (block_size, conv_kernel_size, conv_group_size, selector_rank, selector_top_k,
// target_layers); the drafter has NO embedding or head of its own - it reads the target's (the
// plan's "the target's embedding and head are shared, including under TP"), so the entry takes the
// target's embedding (a raw row gather, df2_embed) and the head is GL0.5's head entry (the logit
// scale + softcap epilogue and the vocab TP shard included).
//
// THE GEOMETRY IS PARAMETERS (DESIGN-glimmer-shared.md's GL0.7 row - family-local now, written
// parameterised so promotion is a move): hidden 6656, FFN 19,968, 5 layers, 32 Q / 8 K/V heads of
// 128, block 16 (the anchor + 15 masks), non-causal block attention, SWA 2048, taps at the target
// layers [2, 14, 26, 38, 50] (fc 33,280 -> 6656), selector rank 256 / top-k 16, conv kernel 2 /
// group 16.  The tiny fixture (tools/glimmer/geometry.py) runs the same code at 128 / 256 / 2
// layers / 2:1 heads of 64 / rank 64 / top-k 10 / taps [1, 2].
//
// WEIGHTS.  The matrices (fc, the per-layer q/k/v/o/gate/up/down) are Q4_K as published - GGUF
// blocks in the caller's buffer, unmodified, read by GL0.4's gemv exactly as the trunk's are (the
// plan's "Q4_K matrices read from the GGUF (not DF2P)": QFN's tiled Q8_0 / Q4_0 planes have no
// counterpart here).  The conv projections, the conv bases, the norms and the selector (hidden
// projection + the predecessor / successor codebooks) are BF16 in the published file and are
// WIDENED AT LOAD (the plan's rule): df2_widen_bf16 to F32 - exact, the CPU backend's and the
// sm_60/61 card's form - or df2_widen_bf16_fp16 to FP16 with out-of-range values clamped (the
// sm_70+ card form; QFN's gemm.cu precedent).  The library's entries read the widened F32; which
// form sits in VRAM on the card is the runtime's (GL1) pick from these two.
//
// THE GRAPH (llama.cpp's dflash.cpp, the embd-batch and token-batch paths of graph<false>):
//
//   context  taps (n_taps x n_embd per committed row) -> fc -> enc norm -> per layer K (norm +
//            rope) and V -> the ring slot pos % (window + block); the block's own keys stay OUT
//            of the ring, so a rejected draft leaves nothing to roll back (QFN's rule)
//   block    block rows: embed(anchor), embed(mask) x (block - 1) - the target's embedding, raw
//            (df2_embed, no norm); per layer
//              rms -> dynamic conv (prepare) -> q, k, v -> q/k norm + rope -> attention over the
//              ring + the block's own keys (non-causal; the GGUF's attention.causal key selects
//              the mask) -> o -> conv (finish) + residual -> rms -> conv (prepare) -> gate/up ->
//              silu*up -> down -> conv (finish) + residual
//   head     the final norm's rows 1..block-1 through the target's head (GL0.5's entry: the GGUF's
//            logit scale + softcap - llama.cpp applies the target's output transforms to these
//            logits because the selector reads them), into the LogitsWindow's cell 0
//   select   top-k per row, then the selector's walk: the gate is selector_hidden . row, a
//            candidate's score is its logit plus the codebook dot succ[candidate] . (pred[prev] *
//            gate), the pick is the argmax (ties to the lower candidate), prev = the pick, and the
//            first position's predecessor is the block's anchor (llama.cpp's dflash.cpp walk, the
//            probability the pick's softmax over the row's k scores - QFN's df2_select's addition,
//            the codebooks in f32)
//
// NUMERICS follow the family's rule (linear.hpp's note): the CPU backend is the reference - a
// GEMV row accumulates f32 products in double and rounds once (GL0.4's gemv, the very entries the
// trunk runs), a norm is ggml-cpu's order, the attention and the walk's dots accumulate in double
// and round once (ref.py's convention, the one the goldens are held to).  The CUDA / HIP source
// (dflash2.cu) runs the same body (dflash2_body.inc) with the same op order; its launch shape is
// correctness-first (linear.cu's precedent) and its parity against the goldens on the card is the
// manager's check.
//
// STATE (the plan's "state parts", DRAFT-3): the drafter's K/V ring - per layer, K and V, head-
// major [kv_head][slot][head_dim], window + block slots (2048 + 16 at 30B) - and the position it
// has committed to.  The taps staging (5 x 6656 FP16 a pending position) is the runtime's: the
// entry takes the rows as f32.  ring_bytes() prices the ring in the library's f32 compute form;
// the runtime's FP16 ring is half of it (the plan's 42 MB at 30B).
//
// BACKENDS: one API, one implementation per build - dflash2_cpu.cpp (host, the backend every test
// in this job runs) or dflash2.cu (CUDA / HIP, the one source - nvcc sm_75+ and hipcc wave32).
// Pointer space follows the backend, as linear.hpp's: host pointers for the CPU backend, device
// pointers for the GPU's (the embedding gather runs on the HOST on both, as embd_norm's does).
#pragma once

#include "head.hpp"

#include "saguaro/kernels/glimmer_linear.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace glimmer::kernels {

// The linear rows the drafter's backends call unqualified live in the shared lane since gl0-4-shared
// (head.hpp brings the head's; these are the rest).
using maya::kernels::embd_norm;
using maya::kernels::gemv;
using maya::kernels::kF32;
using maya::kernels::rms_norm;
using maya::kernels::swiglu;

/// The drafter's geometry, read from the dflash GGUF's metadata (the 30B's numbers in the file
/// note).  The gate (dflash2_gate_ok) holds the shapes the entries run; Dflash2's constructor
/// throws on one that fails.
struct DFlash2Geometry {
    int64_t n_embd = 0;          ///< hidden (6656)
    int64_t n_ff = 0;            ///< the FFN's intermediate (19,968)
    int n_layer = 0;             ///< the drafter's transformer layers (5)
    int q_heads = 0;             ///< query heads (32)
    int kv_heads = 0;            ///< key/value heads (8)
    int head_dim = 0;            ///< the per-head dim (128); the rope rotates the whole head
    int block = 0;               ///< the block's rows: the anchor + the masks (16)
    int window = 0;              ///< the attention's sliding window (2048)
    int conv_kernel = 0;         ///< the convolution's taps (2)
    int conv_group = 0;          ///< the convolution's group size (16)
    int rank = 0;                ///< the candidate selector's rank (256)
    int top_k = 0;               ///< the selector's top-k (16)
    std::vector<int> taps;       ///< the target layers read, in order ([2, 14, 26, 38, 50])
    float rope_theta = 0.0f;     ///< dflash.rope.freq_base (500000)
    float eps = 0.0f;            ///< dflash.attention.layer_norm_rms_epsilon (1e-5)
    int64_t vocab = 0;           ///< the target's vocabulary (202,048)
    int64_t mask_token = 0;      ///< the block's mask token (the target's <mask>, 201818)
    bool causal = false;         ///< dflash.attention.causal: the block's own keys' mask (Glimmer: non-causal)
};

/// The convolution's dynamic-projection width: 2 sides x conv_kernel taps x (n_embd / conv_group)
/// groups.  0 when the group does not divide, so a caller that has not gated never divides by zero.
inline int64_t dflash2_conv_stride(const DFlash2Geometry& g) {
    return g.conv_group > 0 ? 2 * (int64_t) g.conv_kernel * (g.n_embd / g.conv_group) : 0;
}

/// The geometry against the entries' constraints - the GEMV's 32-wide minimum (GL0.4's gemv), the
/// convolution's group and taps, the selector's lattice (llama.cpp's n_embd >= top_k * (top_k + 1)
/// check), the GQA ratio and the ring - returning the first reason it is not supported.
bool dflash2_gate_ok(const DFlash2Geometry& g, std::string& why);

// ---- the load-time widening of the BF16 conv / selector weights (the plan's load rule)

/// BF16 -> F32, exact (the CPU backend's and the sm_60/61 card's form).
void df2_widen_bf16(const uint16_t* src, float* dst, int64_t n);
/// BF16 -> FP16, out-of-range values clamped to +/-65504 (the sm_70+ card's form; exact in range).
void df2_widen_bf16_fp16(const uint16_t* src, uint16_t* dst, int64_t n);

// ---- the drafter's kernels.  One API per entry, the CPU backend (df2_* in dflash2_cpu.cpp) or the
// CUDA / HIP single source (dflash2.cu) per build; both run the same body (dflash2_body.inc).
// All launches are asynchronous on the given stream (null: the backend's own synchronisation).

/// The grouped dynamic convolution over the block's rows, llama.cpp's build_dflash2_conv:
///
///   out[r][c] = sum_{o < kernel, r - o >= 0} (base[o][c] + dyn[r][o * groups + c / group]) * x[r - o][c]
///
/// (x is [rows][H]; the shift is WITHIN the block - row r - o of the same block, o past the block's
/// front contributing zero - and `dyn` is the dynamic projection's buffer head, strided per row:
/// row r's side-s slice at dyn + r * dyn_stride + s * kernel * groups, tap o at + o * groups.  `base` is this layer's
/// [kernel][H] base of the side, at base + s * H * kernel, tap o at + o * H.  `resid` (optional,
/// out may equal it) is the residual the finish convolution adds.)
void df2_conv(const float* x, const float* dyn, int64_t dyn_stride, const float* base,
              const float* resid, float* out, int64_t rows, int64_t H, int64_t group, int64_t kernel,
              void* stream);

/// table[r][0][i], table[r][1][i] = cos, sin of the position pos[r]'s angle for pair i < rope_dim /
/// 2, ref.py's rope in ggml_rope_cache_init's order: the theta chain runs in f32 from the position
/// (theta = pos, theta *= powf(freq_base, -2 / rope_dim) each pair) and each pair's cos / sin are
/// the f64 trig rounded once to f32.  table: [rows][2][rope_dim / 2].
void df2_rope_table(const int32_t* pos, int64_t rows, float theta, int64_t rope_dim, float* table,
                    void* stream);

/// The block's q and k per row: per (row, head) the RMS norm (ggml-cpu's order, GL0.4's) over
/// head_dim with `gq` / `gk`, then the rotation by the row's entry of `table` - llama.cpp's
/// LLM_ARCH_DFLASH rope type, NEOX: pair d < rope_dim / 2 rotates the elements d and d + rope_dim / 2
/// (out[d] = v0 * c - v1 * s, out[d + rope_dim / 2] = v0 * s + v1 * c), the theta chain and the table
/// as df2_rope_table's.  q is [rows][q_heads * head_dim], k [rows][kv_heads * head_dim]; qo / ko the
/// same shapes.
void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk,
                      const float* table, float* qo, float* ko, int64_t rows, int64_t q_heads,
                      int64_t k_heads, int64_t head_dim, float eps, void* stream);

/// The context update's ring write: K (norm + rope, the row's table entry) and V of `rows` rows
/// into the head-major rings at slot pos[r] % slots - kring / vring [heads][slots][head_dim].
void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos,
                 const float* table, float* kring, float* vring, int64_t slots, int64_t rows,
                 int64_t heads, int64_t head_dim, float eps, void* stream);

/// The block's attention: q ([rows][q_heads * head_dim], normed and rotated) over the context ring
/// (kring / vring, head-major [kv_heads][slots][head_dim]) and the block's own keys (kblk / vblk:
/// [rows][kv_heads * head_dim]).  Row i sits at position s + i and sees context position j when
/// s + i - j < window (j < s + i, slot j % slots); over the block's own keys `causal` keeps key
/// row j <= i (the GGUF's attention.causal), else every block key is visible (Glimmer's trained
/// mask).  The scores, the softmax and the weighted sum accumulate in double and round once to
/// f32 (ref.py's attention); out is [rows][q_heads * head_dim].  GQA: query head h reads KV head
/// h / (q_heads / kv_heads).
void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk,
                   const float* vblk, int64_t s, int64_t slots, int64_t window, int64_t rows,
                   int64_t q_heads, int64_t kv_heads, int64_t head_dim, bool causal, float* out,
                   void* stream);

/// Top-k per row of the logits (row r at logits + r * lstride, `n` values; lstride >= n):
/// value-descending, ties to the lower index (QFN's df2_topk's rule).  val [rows][top_k],
/// tok [rows][top_k] (the column indices).  top_k >= 1, n >= top_k.
void df2_topk(const float* logits, int64_t lstride, int64_t n, int64_t rows, int64_t top_k,
              float* val, int32_t* tok, void* stream);

/// The candidate selector's walk (QFN's df2_select's rule, the codebooks f32): for row i the
/// k candidates' scores are unary[i][j] + dot(succ[tok[i][j]], pred[prev] * hp[i]) over `rank`
/// values - the dot in double, rounded once, the logit added in f32 - the pick is the argmax
/// (strictly greater, ties to the lower candidate), prev = the pick, and out_prob[i] is the
/// pick's softmax probability over the row's k scores (the exp sum in double, rounded once).
/// `prev0` seeds the walk (the block's anchor).  hp [rows][rank], val / tok [rows][top_k],
/// pred_cb / succ_cb [vocab][rank] f32, out_tok / out_prob [rows].
void df2_select(const float* hp, const float* val, const int32_t* tok, const float* pred_cb,
                const float* succ_cb, int64_t rank, int64_t top_k, int64_t vocab, int64_t rows,
                int32_t prev0, int32_t* out_tok, float* out_prob, void* stream);

/// The target's embedding rows, raw - no norm (the drafter's block rows are the embedding itself;
/// the trunk's weightless embd norm is not the drafter's).  `w` is (vocab, n_embd) of `type`, GGUF
/// blocks unmodified; the row is dequantised on the HOST on every backend (linear.hpp's embd_norm
/// precedent - the plan's "Q4_K row dequant on the host"), out [n][n_embd].
void df2_embed(int type, const void* w, const std::int32_t* tokens, int64_t n_embd, int64_t n,
               float* out, void* stream);

// ---- the drafter

/// The round's head call: the target's output head (GL0.5's entry's contract, unsplit - a TP split
/// runs GL0.5's head() per member into the one window and merges, which the tests hold).  `win` is
/// the LogitsWindow's `rows` pointer; the round writes cell 0 of rows 0..block-2 (the block's mask
/// rows), row r's logits at win + (r * width) * vocab.  logit_scale / softcap are the target's
/// (the GGUF's keys; the drafter's logits carry the target's output transforms because the
/// selector reads them - llama.cpp's dflash.cpp).
struct DFlash2Head {
    int type = -1;               ///< the head weight's ggml type (Q4_K as published)
    const void* w = nullptr;     ///< (vocab, n_embd) row-major GGUF blocks
    int64_t vocab = 0;           ///< the target's vocabulary
    int64_t width = 0;           ///< the window's row width
    float logit_scale = 0.0f;
    float softcap = 0.0f;
    float* win = nullptr;
};

/// The drafter's weights: the caller's buffers (a loader - GL0.2's, or the test's - reads the GGUF
/// and widens the BF16 pieces at load; the library never reads a file).  Bind checks the per-layer
/// counts and the non-null weights (a mismatch throws, QFN's rule); the tensor shapes are the
/// loader's contract - the entries read the GGUF blocks at the geometry's shapes.
struct DFlash2Weights {
    int conv_type = kF32;        ///< attn_conv_proj / ffn_conv_proj / sel_hidden: F32, or BF16 as the file holds them
    int matrix_type = -1;        ///< the matrices' ggml type (Q4_K as published; the tiny fixture F32)
    const void* fc = nullptr;              ///< (n_embd, taps * n_embd)
    const float* enc_norm = nullptr;       ///< (n_embd) enc.output_norm.weight
    const float* out_norm = nullptr;       ///< (n_embd) output_norm.weight
    std::vector<const void*> q, k, v, o;   ///< per layer: (q_heads * head_dim, n_embd), (kv_heads * head_dim, n_embd) x2, (n_embd, q_heads * head_dim)
    std::vector<const void*> gate, up, down;  ///< per layer: (n_ff, n_embd) x2, (n_embd, n_ff)
    std::vector<const float*> attn_norm, ffn_norm;  ///< per layer: (n_embd)
    std::vector<const float*> q_norm, k_norm;       ///< per layer: (head_dim)
    std::vector<const void*> attn_conv_proj, ffn_conv_proj;  ///< per layer: (conv stride, n_embd) of conv_type
    std::vector<const float*> attn_conv_base, ffn_conv_base; ///< per layer: F32, [2][conv_kernel][n_embd] (side, tap, channel - channel fastest)
    const void* sel_hidden = nullptr;     ///< (rank, n_embd) of conv_type, selector_hidden.weight
    int cb_type = kF32;                   ///< the codebooks': F32, or the file's BF16 (the CUDA / HIP backend)
    const float* pred_cb = nullptr;       ///< (vocab, rank) of cb_type: selector_predecessor.weight
    const float* succ_cb = nullptr;       ///< (vocab, rank) F32 (widened) selector_successor.weight
};

constexpr int kDf2Chats = 8;   ///< the most conversations one pass drafts for

/// One conversation of a shared pass: its ring (ring_bytes(), the caller's), the anchor token and its position.
struct DFlash2Chat {
    float* ring = nullptr;
    int64_t pos = 0;
    int32_t anchor = 0;
};

/// The device bytes a Dflash2 of this geometry holds once reserve(chats) ran: the scratch (its own ring comes with the
/// first round without a caller's).
size_t dflash2_state_bytes(const DFlash2Geometry& g, int chats);

/// The DFlash-2 drafter: the geometry's gate at construction, the weights and the target's
/// embedding bound after, then context() / block() / select() (draft() is the block + select
/// composition - the unsplit round).  The class owns its ring and scratch (the backend's pointer
/// space); the taps rows and the head's window are the caller's.
class Dflash2 {
public:
    void* stream() const { return stream_; }   ///< what its rounds launch on (null: the default stream)
    explicit Dflash2(const DFlash2Geometry& geom);   ///< throws std::invalid_argument on a failing gate
    ~Dflash2();
    Dflash2(const Dflash2&) = delete;
    Dflash2& operator=(const Dflash2&) = delete;

    const DFlash2Geometry& geom() const { return g_; }

    /// Checks the weights against the geometry (shapes, per-layer counts, the codebooks' vocab) and
    /// takes them; throws std::runtime_error with the tensor's name on a mismatch.
    void bind_weights(const DFlash2Weights& w);
    /// The target's shared token embedding: (vocab, n_embd) of `embd_type`, GGUF blocks unmodified
    /// (df2_embed gathers its rows raw on the host).
    void bind_target(int embd_type, const void* embd);

    /// The ring's slots: the window + the block's rows (the slack a rejection's writes-ahead needs,
    /// QFN's kRing rule).
    int64_t ring_slots() const { return (int64_t) g_.window + g_.block; }
    /// The ring's bytes in the library's f32 compute form (the runtime's FP16 ring - the plan's
    /// 42 MB at 30B - is half; DRAFT-3 prices the parts, GL1.1 declares them).
    size_t ring_bytes() const {
        return (size_t) g_.n_layer * 2 * (size_t) g_.kv_heads * (size_t) ring_slots() *
               (size_t) g_.head_dim * sizeof(float);
    }
    /// The ring + the scratch's bytes (the whole state the class owns).
    size_t state_bytes() const { return (own_ring_ ? ring_bytes() : 0) + scratch_bytes_; }

    /// A new request: the ring is empty again and the positions restart.
    void reset();

    /// Points the class at a caller-owned ring - one conversation's drafter K/V state part (GL1.1:
    /// ring_bytes() bytes, the layout below, the backend's pointer space); null returns to the class's
    /// own ring.  context() and block() write and read at the positions they are given, so a ring that
    /// holds a conversation's positions [0, n) serves block() at any s <= n with n_new 0.
    void use_ring(float* ring);

    /// Context rows without a draft: `n` rows of taps ([n][taps * n_embd], f32 - the runtime stages
    /// them as 5 x 6656 FP16 a pending position and converts) for positions pos0 ... pos0 + n - 1
    /// into the ring.  Chunked internally (the scratch prices one chunk).
    void context(const float* taps, int64_t n, int64_t pos0);

    /// One round's front: the new context rows (n_new in 1.., taps at pos0 ...) then the block -
    /// the anchor's embedding and the mask's (block - 1) at positions pos0 + n_new ... + block - 1 -
    /// through the layers, the final norm's rows (block, n_embd) into `fn` (row 0 is the anchor's).
    /// The block's own keys stay out of the ring (a rejection rolls nothing back).
    /// `want` (0: all) is how many drafts select() will be asked for: rows past it may be left unset in fn.
    void block(const float* taps, int64_t n_new, int64_t pos0, int32_t anchor, float* fn, int64_t want = 0);

    /// One round's tail over the final norm's rows 1..block-1: the head into the window's cell 0
    /// (the unsplit head - vocab_off 0, vocab_len vocab), the top-k over the window's rows, the
    /// selector's gate and walk from `anchor`.  `drafts` / `probs` get block - 1 entries.  A TP
    /// split runs GL0.5's head() per member into the one window first, then df2_topk + df2_select
    /// over the merged rows (the tests hold the merged picks equal to the unsplit's).
    /// Only the first `want` drafts (0: all block - 1) are made; the walk runs forward, so they are the same.
    void select(const float* fn, int32_t anchor, const DFlash2Head& hd, int32_t* drafts,
                float* probs, int64_t want = 0);

    /// block() then select() - the unsplit round: block - 1 drafts and their probabilities.
    void draft(const float* taps, int64_t n_new, int64_t pos0, int32_t anchor,
               const DFlash2Head& hd, int32_t* drafts, float* probs);

    /// Scratch for `chats` conversations a pass (at most kDf2Chats; 1 from the start).  Call it at load: more
    /// conversations than this still draft, in passes of this many.
    void reserve(int chats);

    /// The first `want` drafts of `m` conversations in shared passes, each with its own ring and position; every
    /// ring holds its conversation's context up to pos.  Same drafts as one conversation at a time, up to rounding.
    /// fn: m x block x n_embd floats, hd.win: m x want x width x vocab; drafts / probs: [m][want].
    void draft_chats(const DFlash2Chat* chats, int64_t m, int64_t want, const DFlash2Head& hd, float* fn,
                     int32_t* drafts, float* probs);

    /// context() for `m` conversations: `n` rows of taps each, one conversation after the other, chat i's from chats[i].pos.
    void context_chats(const float* taps, const DFlash2Chat* chats, int64_t m, int64_t n);

private:
    DFlash2Geometry g_;
    DFlash2Weights w_;
    int embd_type_ = -1;
    const void* embd_ = nullptr;
    float* ring_ = nullptr;   ///< [n_layer][2][kv_heads][ring_slots()][head_dim]: K then V, head-major
    float* own_ring_ = nullptr;   ///< the class's own ring (ring_ points here unless use_ring())
    float* scr_ = nullptr;    ///< the scratch pool; the pointers below are offsets into it
    float *ctx_a_ = nullptr, *ctx_k_ = nullptr, *ctx_v_ = nullptr, *ctx_tab_ = nullptr;
    float *inpL_ = nullptr, *xn_ = nullptr, *xn2_ = nullptr, *dyn_ = nullptr, *q_ = nullptr;
    float *k_ = nullptr, *qn_ = nullptr, *kblk_ = nullptr, *v_ = nullptr, *ao_ = nullptr, *o_ = nullptr;
    float *gate_ = nullptr, *up_ = nullptr, *act_ = nullptr, *mlp_ = nullptr, *tab_ = nullptr;
    float *hp_ = nullptr;
    float* topval_ = nullptr;
    std::int32_t* toptok_ = nullptr;
    std::int32_t* pos_ = nullptr;    ///< the chunk's / the block's positions (the backend's space)
    size_t scratch_bytes_ = 0;
    void* stream_ = nullptr;         ///< the class's own stream (CUDA / HIP): a round's launches run on it, one sync an entry
    std::vector<float> mask_row_;    ///< the mask token's embedding, dequantised once (CUDA / HIP)
    int64_t have_ctx_ = 0;    ///< the positions the ring holds (the next context row's position)
    int chats_ = 1;                  ///< the conversations the scratch holds
    void alloc_scratch();
    void block_pass(const DFlash2Chat* chats, int64_t m, int64_t want, float* fn);
    void select_pass(const float* fn, int64_t fn_rows, const DFlash2Chat* chats, int64_t m, int64_t D,
                     const DFlash2Head& hd, int32_t* drafts, float* probs);
};

}  // namespace glimmer::kernels