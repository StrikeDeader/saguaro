// include/saguaro_qfn/core/dmtp.hpp - the DMTP drafter for Qwen4-35B-A3B on the GPU (CUDA and HIP).
//
// Piggy12/Qwen4-35B-A3B-dmtp (Apache-2.0; arXiv 2611.37561, github.com/Sylvan820/sglang-dmtp) is a DFlash2 block drafter that starts from the
// native MTP's first draft: the MTP proposes T1, and a 5-layer block over [A, T1, M+1 .. M+6] (A the last committed token, M the mask token,
// T1's embedding + W_up W_down RMSNorm(h_MTP) with h_MTP the MTP head's input) proposes the 6 tokens after T1 in one pass.  It is QFN's
// Dflash2Drafter (core/dflash2.hpp) with Qwen4's hyper-connections inside the drafter (4 streams, a gated read and write around each sublayer,
// a final mixer instead of a norm), head dim 256 with a 64-dim rotation, 2 K/V heads, a sigmoid attention output gate, four sliding-window
// layers (2048) and one full-attention layer.  The numpy reference is tools/qwen4_dmtp/dmtp_ref.py; the context taps are the target's
// attention mix inputs of layers 1, 11, 21, 31 and its final mixer output ("post_next_hc_mix", Verifier::set_taps_mix).
//
//   context    taps (5 x 2048 per committed row) -> fc -> hidden_norm -> per layer K (norm + rope) and V -> ring slot pos % slots(layer)
//   block      8 rows -> 4 streams; per layer: read (norm, gate, mix) -> conv -> q, k, v, gate -> attention (ring + block, bidirectional)
//              -> gate -> o -> conv -> write; the same around the MLP (clipped at +-1000) -> final mixer (rows 1..6) -> head -> top-16 -> walk
//
// The ring holds only COMMITTED rows (pushed after the verify decided), so a rejected draft leaves nothing to roll back.  One CUDA graph per
// context-row count n = 1..8 holds the context update and the block; the host stages positions and tokens and waits for the 6 drafts.
#pragma once

#include "saguaro_qfn/core/session.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

namespace strata::core {

class NativeHead;

class DmtpDrafter {
public:
    static constexpr int kRows = 8;           ///< block rows: A, T1, 6 masks
    static constexpr int kTail = 6;           ///< the drafter's own proposals (after T1)
    static constexpr int kMaxLayers = 8;

    DmtpDrafter() = default;
    ~DmtpDrafter();
    DmtpDrafter(const DmtpDrafter&) = delete;
    DmtpDrafter& operator=(const DmtpDrafter&) = delete;

    /// config.json + model.safetensors of `dir` (BF16) to the GPU `device`: the matrices as Q8_0 (made at load), the selector's codebooks as
    /// BF16, and the rings and buffers (about 0.7 GB).  `full_window`: the full-attention layer's context window (it keeps that many rows).
    bool load(const std::string& dir, int device, int full_window, std::string& err);
    /// The target's embedding and the head the candidates come from (a row subset when `vocab_dev` maps subset index -> token id; borrowed).
    using EmbedFn = std::function<void(const int32_t* tokens_dev, int n, float* out, cudaStream_t)>;
    bool bind(EmbedFn embed, const void* head_w, int head_type, int64_t head_rows, const int32_t* vocab_dev, std::string& err);
    bool bind(const WeightTable& wt, const void* head_w, int head_type, int64_t head_rows, const int32_t* vocab_dev, std::string& err);

    /// A new conversation: the ring is empty again.
    void reset() { ring_lo_ = ring_hi_ = -1; }
    /// Context rows without a draft: `n` rows of taps (device, [n][5 * 2048]) for positions pos0 ... pos0 + n - 1.
    bool context(const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    /// One round: the n_new committed rows (1..8; taps device [n_new][5 * 2048], positions pos0 ...), then the block for `anchor` at
    /// s = pos0 + n_new with T1 = `t1` (the MTP's draft) and h_mtp_dev (device, 2048 floats: the MTP head's input that picked T1).  `drafts` /
    /// `probs` get kTail entries (the selector's picks after T1 and their probabilities).  The taps pointer must stay the same (graphs).
    bool draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int32_t t1, const float* h_mtp_dev, int32_t* drafts, float* probs,
               std::string& err);
    /// Capture the eight round graphs now (so no round pays for a capture).
    bool prepare(const float* taps_dev, std::string& err);

    uint64_t vram_bytes() const { return vram_; }
    int n_embd() const { return N_; }
    int n_taps() const { return (int) taps_.size(); }
    const std::vector<int>& tap_layers() const { return taps_; }   ///< the target layers (zero-based) whose next mix input is a tap; the last = the final mixer
    int window_rows() const;                                         ///< the most context rows any layer reads (the prompt's tail to push)
    cudaStream_t stream() const { return cs_; }
    /// Diagnostics: the last block's final mixer rows (kTail x 2048), host copy.
    bool debug_rows(std::vector<float>& rows, std::string& err);

    double ms_draft = 0, ms_gpu = 0;
    int64_t rounds = 0;

private:
    struct Tensor { std::string name, kind; int64_t rows = 0, cols = 0; uint64_t off = 0, bytes = 0; };
    const Tensor& find(const std::string& name) const;
    const float* f32(const std::string& name) const;
    void gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols, cudaStream_t cs, const uint8_t* xq, const float* xd);
    bool record_context(const float* taps, int n, cudaStream_t cs, std::string& err);
    bool record_block(cudaStream_t cs, std::string& err);
    bool hc_read(const std::string& pre, cudaStream_t cs);
    bool capture(int n, const float* taps, std::string& err);
    bool alloc(std::string& err);
    int chunks(int l) const;

    int device_ = -1;
    cudaStream_t cs_ = nullptr;
    std::vector<Tensor> tensors_;
    uint8_t* blob_ = nullptr;
    uint64_t vram_ = 0;
    // shape (config.json)
    int N_ = 2048, L_ = 5, NH_ = 16, NKV_ = 2, HD_ = 256, I_ = 512, HC_ = 4, LR_ = 256, group_ = 16, rank_ = 256, mask_token_ = 248280;
    int score_start_ = 1, res_rank_ = 256;
    float theta_ = 1e7f, eps_ = 1e-6f, res_eps_ = 1e-6f, clip_mlp_ = 1000.0f, clip_attn_ = 0.0f;
    bool consecutive_ = true;
    std::vector<int> taps_;
    int window_[kMaxLayers] = {}, slots_[kMaxLayers] = {};
    int64_t vocab_ = 0;
    // target pieces
    EmbedFn embed_;
    const void* head_w_ = nullptr;
    int head_type_ = -1;
    int64_t n_dvocab_ = 0;
    const int32_t* dvocab_ = nullptr;
    bool bound_ = false;
    // device buffers
    int32_t* d_meta_ = nullptr;     ///< [0..7] context positions, [8..15] block positions, [16] s, [17] the ring's first position, [18] T1, [24..31] block tokens
    int32_t* h_meta_ = nullptr;     ///< host staging (mapped; m_meta_ its device alias)
    int32_t* m_meta_ = nullptr;
    int32_t* h_out_ = nullptr;      ///< pinned: 6 drafts then (at +16) 6 probabilities
    int32_t* out_tok_ = nullptr;
    float* out_prob_ = nullptr;
    float *kring_[kMaxLayers] = {}, *vring_[kMaxLayers] = {};
    float *rt_ctx_ = nullptr, *rt_blk_ = nullptr;
    uint8_t* xq_ = nullptr;         ///< the head's q8_1 activations
    uint8_t* xqp_ = nullptr;        ///< planar activations (df2_gemm), up to 8 x 10240
    float* xdp_ = nullptr;
    float *fcy_ = nullptr, *kc_ = nullptr, *vc_ = nullptr, *hmtp_ = nullptr, *rlo_ = nullptr, *res_ = nullptr, *e_ = nullptr, *x_ = nullptr, *xn_ = nullptr;
    float *lo_ = nullptr, *up_ = nullptr, *mixed_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *gate_ = nullptr, *qn_ = nullptr;
    float *kblk_ = nullptr, *ao_ = nullptr, *o_ = nullptr, *mg_ = nullptr, *mu_ = nullptr, *part_ = nullptr, *fn_ = nullptr;
    float *logits_ = nullptr, *topval_ = nullptr, *hsel_ = nullptr;
    int32_t* toptok_ = nullptr;
    uint32_t* topscratch_ = nullptr;
    int max_chunks_ = 0;
    cudaGraphExec_t exec_[kRows + 1] = {};
    const float* graph_taps_ = nullptr;
    int64_t ring_lo_ = -1, ring_hi_ = -1;   ///< the ring holds committed rows [ring_lo_, ring_hi_) (the windows read their tail)
    cudaEvent_t ev_a_ = nullptr, ev_b_ = nullptr;
    bool timing_ = false;
};

}  // namespace strata::core
