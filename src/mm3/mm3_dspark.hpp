// src/mm3/mm3_dspark.hpp - maya-mm3's DSpark draft (MiniMax-M3.1-Flash's dspark/: vLLM's MiniMaxM3DSparkForCausalLM).
//
// Context: the target's residual streams after layers 3, 17, 31, 45 and 59 of every token, concatenated, through fc
// and the hidden norm; each of the 5 draft layers keeps the K / V of that (its k / v projections, k normed and
// rotated at the token's position) for the last `window` positions, a ring.  A proposal: the block [anchor, mask x 6]
// at the positions after the context through the 5 layers (Gemma norms, per-head QK norm, partial RoPE, attention
// over the ring's window and the whole block - not causal -, a dense swigluoai MLP), the final norm, the target's
// head; then left to right each position's logits plus the Markov bias of the token before it (markov_w2 .
// markov_w1[prev], prev the anchor first), greedy, and its confidence sigmoid(proj . [hidden ; markov_w1[prev]] + b).
//
// The weights: the layers' MXFP8 matrices as stored (E4M3 + a UE8M0 scale every 32 - mx_rows reads them), fc / the
// Markov tables as stored (BF16; fc in FP16 on GPUs without BF16 tensor cores), the norms and the confidence head in
// F32, on one GPU with the target's head.
#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "mm3_exl3.hpp"
#include "mm3_kernels.cuh"
#include "mm3_pack.hpp"
#include "mm3_state_gate.hpp"

namespace mm3 {

/// one run of the draft's ring rows in a park image (bl4): `bytes` of the head GPU's VRAM at `src`
/// (a layer's kc / vc ring - a contiguous run of rows) to `dst` in the image; the park worker
/// copies it behind the job's gate (mm3_model.cu's park_capture), the runs in the image's order.
struct DsparkSeg {
    const uint8_t* src = nullptr;
    uint8_t* dst = nullptr;
    size_t bytes = 0;
};

struct DraftGeo {
    int dim = 0, n_layers = 0, n_head = 0, n_kv = 0, hd = 0, n_rot = 0, ff = 0, vocab = 0, rank = 0;
    int block = 7, window = 4096, mask_id = 0;
    std::vector<int> taps;   // the target layers whose output streams the context takes
    float eps = 1e-6f, alpha = 1.702f, limit = 7.0f, theta = 1e7f;
};

class Draft {
public:
    Draft();
    ~Draft();
    Draft(const Draft&) = delete;
    Draft& operator=(const Draft&) = delete;

    /// Loads the draft (the pack's dspark.* tensors) onto device dev, sharing the target's head (on dev) and its
    /// embeddings (emb: the mapped BF16 table).  max_rows: the most context rows one call takes.
    bool load(const Pack& pk, int dev, cudaStream_t s, cublasHandle_t blas, const maya::mm3::exl3::Mat* head,
              const uint16_t* emb, int max_rows, std::string& err);
    /// (before load) the target's token rows from f(id, dst: D BF16 values) instead of emb - a GGUF's table, in its
    /// block type: the mask row once, each proposal's anchor row
    void set_emb_rows(std::function<void(int, uint16_t*)> f);
    const DraftGeo& geo() const;
    /// The context of positions pos0 .. pos0 + T - 1 from the taps (device-readable, [taps][stride][dim] F32: tap j's
    /// rows `stride` rows after tap j - 1's; 0: T).
    bool context(const float* taps, int T, int pos0, std::string& err, size_t stride = 0);
    /// The same in steps, T <= max_rows: tap j's rows (device [T][dim] F32) into the context - the taps in order, 0
    /// first - then the rest; on the draft's stream (a forward's taps can go in as its layers pass them).
    bool context_tap(int j, const float* rows, int T, std::string& err);
    bool context_finish(int T, int pos0, std::string& err);
    /// Proposes n (<= block) tokens after `anchor` at position pos (the context holds pos - 1 and before): drafts
    /// and their confidences (host).  logits (if given): each position's biased logits [n][vocab] (host), the
    /// distribution the drafts were taken from.
    bool propose(int anchor, int pos, int n, std::vector<int>& drafts, std::vector<float>& conf, float* logits,
                 std::string& err);
    /// The same with each draft drawn from the draft's own distribution at its position - the biased logits through
    /// sa's temperature, top_k (<= k::kQMax), min_p and top_p, u[i] the draw (uniform in [0, 1)) - instead of its
    /// argmax; q[i]: that distribution ((id, probability) pairs, the most likely first), for the target's rejection
    /// sampling of the drafts.
    bool propose_sampled(int anchor, int pos, int n, const k::SampleArgs& sa, const std::vector<float>& u,
                         std::vector<int>& drafts, std::vector<float>& conf,
                         std::vector<std::vector<std::pair<int, float>>>& q, std::string& err);
    /// Device bytes the draft holds.
    size_t bytes() const;
    /// The device bytes load() will hold for this pack and max_rows (its allocations, from the pack's geometry - the
    /// placement's room for the draft before it loads; 0: the pack has no draft).
    static size_t plan_bytes(const Pack& pk, int max_rows);

    // ---- (bl4) the draft's per-conversation state: the ring rows of the last min(n, window) positions,
    // saved and read back as the .bin's trailing "dspark" section (mm3_state_gate.hpp's codec).  The
    // rows go in POSITION order (pos % ring only places them), so a file restores on a ring of another
    // size.  state_save / state_load / reset() keep the valid run propose() truncates its window to,
    // so a restored draft never reads a ring row that was never written.
    /// The section state_save(n) would write: the header + the rows (host-side arithmetic on the
    /// geometry and the valid run - no device work).  park_bytes() sizes its image with it.
    size_t state_bytes(int n) const;
    /// Append the section for a conversation of n positions to f: the header, then per draft layer
    /// K's rows in position order then V's.  Rows the valid run never wrote are left out (the
    /// header says how many went in); false + err on a device or write failure.
    bool state_save(int n, std::FILE* f, std::string& err);
    /// Read back a section state_save wrote (the file at the section's header): `file_rows` the
    /// file's target positions, `hdr` the header read back, `n` what the state reads back
    /// (n <= file_rows).  The rows for positions >= n are skipped, not placed (this request's tokens
    /// there are its own); the placed ones are marked the valid run.  A header this draft's geometry
    /// does not match: false + err.
    bool state_load(int n, int file_rows, const DsparkSection& hdr, std::FILE* f, std::string& err);
    /// A restore without a section: the window marked empty - every ring row counts as never
    /// written until context() feeds it again.  propose() then drafts with its window truncated to
    /// the valid rows it has (never reading one that was never written): the drafts are weak until
    /// `window` new positions were read - not wrong, the target verifies them.
    void reset();
    /// (bl4, the park) Plan a park image's section at `at` (state_bytes(n) bytes of room there): the
    /// header's bytes into `hdr`, the ring's runs - device to image, in the image's order - into
    /// `segs` (cleared first).  The worker stages `hdr` and copies the runs behind the job's gate.
    void park_state(int n, uint8_t* at, std::array<uint8_t, kDsparkHeaderBytes>& hdr, std::vector<DsparkSeg>& segs);

private:
    struct Impl;
    Impl* p;
};

}  // namespace mm3
