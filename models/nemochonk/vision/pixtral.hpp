// models/nemochonk/vision/pixtral.hpp - NemoChonk's Pixtral vision tower (job N1.6): a picture's pixels -> the rows
// its image tokens carry.
//
// WHAT IT IS.  Mistral 5 Nano's image encoder, read from the model's published mmproj GGUF (ggml-org's
// ...-GGUF repo carries one, ~1.9 GB): a 30-layer ViT of hidden 2048 with 16 heads of 128, a 14-pixel patch, a
// 2 x 2 spatial merger (factor 28), a SwiGLU FFN of 6144, 2-D rotary positions on the patch grid, a pre-mm-projector
// RMSNorm, the 2 x 2 channel-major patch merger, and a GELU-tanh vision-language adapter 2048 -> 3072 into the text
// model's embedding.  PLAN-nemochonk section 4's vision row and section 7's N1.6 row; the numbers are section 3's
// "Vision (Pixtral, 30 layers) 1.67 B, 3.34 GB BF16, separate mmproj GGUF".
//
// WHERE THE GRAPH COMES FROM.  llama.cpp's tools/mtmd and its CLIP graph (MIT) are the reference for the tower's
// shape and for the preprocessing (the plan's row names them); the tree's own four native towers (src/ds4, src/hy4,
// src/mm3, src/ling) are the house pattern this follows - a geometry struct, a weights view, one encode() that takes
// RGB888 and answers rows, and the resize policy owned by the tower.  The ops that are the same in more than one
// family's tower are NOT restated here: they are vision/vit_shared.hpp's, and the integration joins the two towers
// (N1.6 and gl1-5-vision) over that file.
//
// THE PICTURE ABI.  IMG1 (serve/img1.py, P8 item 2): int32 magic "IMG1", int32 count, then per picture int64 start
// (the position of the picture's first image token in the prompt's ids, -1 when the caller places the rows itself),
// int32 width, int32 height and height * width * 3 RGB888 bytes.  img1.hpp reads it; the tower answers rows, and the
// caller splices them at `start` (the server's half, serve/preprocess.py).  A tower that reads the blob itself and
// places the rows is the in-engine case; an external vision process (D-012) reads the same blob and answers an SVE1
// embeddings file plus the token count.  Both read the same bytes.
//
// BACKENDS.  pixtral.cpp is the host backend - the reference, and what the CPU tests run.  pixtral.cu is the CUDA /
// HIP single source carrying the same graph over the device (the family's rule: one source, the same op order, the
// pointer space following the backend).  Neither allocates a device at load: the tower is handed the mmproj's bytes
// and reads them where the backend runs.
//
// Library, not a runtime piece (the N0 rule the family's jobs follow): no runtime dependency, no env knobs (CFG-2),
// errors are std::runtime_error naming the key, the tensor or the side that failed.  The hand-off to the Model
// (N1.1, which does not exist at this base) is vision/model_handoff.hpp's stub interface.
#pragma once

#include "nemochonk/vision/vit_shared.hpp"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace nemochonk::vision {

// ---------------------------------------------------------------- the geometry

/// The tower's geometry, read from the mmproj's metadata (mmproj.hpp).  The defaults are the published file's
/// (PLAN-nemochonk section 3: 30 layers, patch 14, merge 2, max 1540 px, hidden 2048, 16 heads of 128, FFN 6144,
/// projection 3072); a file that says otherwise is read as it says, and `valid()` says what the tower can run.
struct Geo {
    int n_layer = 30;         // the ViT's blocks
    int n_embd = 2048;        // the ViT's hidden size
    int n_ff = 6144;          // its FFN's intermediate size
    int n_head = 16;          // its attention heads
    int d_head = 128;         // n_embd / n_head (recomputed at load, never trusted from the file)
    int patch = 14;           // the patch side, in pixels
    int merge = 2;            // the spatial merger's side (2 x 2)
    int n_channels = 3;       // RGB
    int max_side = 1540;      // the image processor's cap, a side in pixels
    int n_out = 3072;         // the text model's embedding size the adapter writes

    float rope_theta = 10000.0f;
    float eps = 1e-5f;
    bool pre_proj_norm = true;    // the file carries pre_mm_projector_norm.weight
    bool adapter_bias = false;    // the adapter's two matmuls carry biases
    bool gelu_tanh = true;        // the adapter's activation: tanh approximation, not erf

    float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    float stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};

    /// patch x merge: the side of one merged block, in pixels.
    int factor() const { return patch * merge; }
    /// the patch input's width: 3 * patch * patch.
    int64_t patch_in() const { return static_cast<int64_t>(n_channels) * patch * patch; }
    /// whether the geometry is one the tower can run (n_head divides n_embd, d_head a multiple of 4 for the 2-D
    /// rotary split, the patch / merge / channel / cap geometry sane).
    bool valid() const {
        return n_layer > 0 && n_embd > 0 && n_ff > 0 && n_head > 0 && n_embd % n_head == 0 && d_head == n_embd / n_head &&
               d_head % 4 == 0 && patch > 0 && merge > 0 && n_channels == 3 && max_side >= factor() && n_out > 0;
    }
    /// A picture's image tokens: its merged grid's cells.  0 for sides the tower does not read (not positive
    /// multiples of factor(), or a side past the cap - the caller resizes first, vision/tower's own target).
    int64_t rows(int width, int height) const {
        if (width <= 0 || height <= 0) return 0;
        if (width % factor() != 0 || height % factor() != 0) return 0;
        if (width > max_side || height > max_side) return 0;
        return (static_cast<int64_t>(height) / factor()) * (static_cast<int64_t>(width) / factor());
    }
};

// ---------------------------------------------------------------- the weights view

/// A matrix's storage.  `data` holds `out` rows of `in` elements, one row per output, the row's `in` contiguous -
/// the GGUF order (the file's first shape dim is the contraction, so it varies fastest).  Only the two types the
/// published mmproj carries are read: F32 as it is, BF16 widened on the fly (the high 16 bits of an f32).
enum class WType { F32, BF16 };

struct Mat {
    const void* data = nullptr;
    WType type = WType::F32;
    int64_t out = 0;
    int64_t in = 0;
    bool nil() const { return data == nullptr; }
    /// the row's bytes (`in` elements).
    int64_t row_bytes() const { return type == WType::BF16 ? in * 2 : in * 4; }
};

/// One ViT block.  The two norms are the file's BF16 / F32 vectors widened to f32 at load (2048 values a layer,
/// 30 layers - nothing against the 3.34 GB of matrices they sit beside); the matrices stay as the file stores them.
struct Layer {
    std::vector<float> attn_norm;   // [n_embd]
    std::vector<float> ffn_norm;    // [n_embd]
    Mat wq, wk, wv, wo;             // [n_embd, n_embd]
    Mat w1, w3;                     // [n_ff, n_embd]  (the SwiGLU gate and the up)
    Mat w2;                         // [n_embd, n_ff]  (the down)
};

/// Every weight the tower reads, as the file stores it.  Built by mmproj.hpp's read; the tower copies nothing.
struct Weights {
    Mat patch_conv;                 // [n_embd, 3 * patch * patch]
    std::vector<float> ln_pre;      // [n_embd]
    std::vector<float> pre_proj;    // [n_embd]; empty when the file has no pre-mm-projector norm
    Mat merger;                     // [n_embd, n_embd * merge * merge]; nil when merge == 1
    Mat adapter_in;                 // [n_out, n_embd]
    Mat adapter_out;                // [n_out, n_out]
    std::vector<float> adapter_b_in;    // [n_out]; empty when the file carries no bias
    std::vector<float> adapter_b_out;   // [n_out]
    std::vector<Layer> layers;
};

/// One ViT block, on the device: the same shapes as Layer, every array a device pointer into dev_upload's buffer.
struct DevLayer {
    const float* attn_norm = nullptr;   // [n_embd]
    const float* ffn_norm = nullptr;    // [n_embd]
    Mat wq, wk, wv, wo;                 // [n_embd, n_embd]
    Mat w1, w3;                         // [n_ff, n_embd]
    Mat w2;                             // [n_embd, n_ff]
};

/// The weights as the device reads them (pixtral.cu): dev_upload copies a Weights view - every matrix, every norm
/// and every bias - into one device buffer and fills this.  The Model (N1.1 / N1.3) owns the buffer's lifetime;
/// 3.34 GB at BF16 for the published file, dev_room says how much.
struct DevWeights {
    uint8_t* room = nullptr;        // the buffer everything lives in (the caller's)
    size_t room_bytes = 0;
    Mat patch_conv;
    const float* ln_pre = nullptr;
    const float* pre_proj = nullptr;    // null when the file carries no pre-mm-projector norm
    Mat merger;
    Mat adapter_in;
    Mat adapter_out;
    const float* adapter_b_in = nullptr;
    const float* adapter_b_out = nullptr;
    std::vector<DevLayer> layers;
};

/// The device buffer dev_upload needs (bytes): every matrix, norm and bias of `w`.
size_t dev_room(const Weights& w);

/// Copy a Weights view into `room` (dev_room bytes of device memory) and fill `dst`.  false + err on a short
/// buffer or a failed copy.
bool dev_upload(const Weights& src, DevWeights& dst, uint8_t* room, std::string& err);

/// The device scratch (bytes) an encode of a picture of these sides takes.  Pure arithmetic over the geometry
/// (host-pictures-141 step 2 moved it here from pixtral.cu so the CPU build - the seat adapter's loan figure -
/// reads the same one): the per-layer buffers of one encode, the rotary's cos and sin, the merger's unfold and
/// the adapter's middle; the attention kernel stages no scores region.  0 for sides the graph does not read.
inline size_t room_for(const Geo& geo, int width, int height) {
    if (!geo.valid()) return 0;   // (a degenerate hand-built geometry: patch or merge 0)
    const int64_t factor = geo.factor();
    if (width <= 0 || height <= 0 || width % factor != 0 || height % factor != 0) return 0;
    const int64_t ps = geo.patch;
    const int64_t ph = height / ps;
    const int64_t pw = width / ps;
    const int64_t n = ph * pw;
    const int64_t d = geo.n_embd;
    const int64_t hd = geo.d_head;
    const int64_t f = geo.n_ff;
    const int64_t merge = geo.merge;
    const int64_t nm = (ph / merge) * (pw / merge);
    auto fl = [](int64_t x) -> size_t { return static_cast<size_t>(x) * sizeof(float); };
    size_t n_bytes = 0;
    n_bytes += fl(n * geo.patch_in());                 // the patch matrix
    n_bytes += fl(n * d);                              // x
    n_bytes += fl(n * d);                              // h
    n_bytes += fl(n * d);                              // q
    n_bytes += fl(n * d);                              // k
    n_bytes += fl(n * d);                              // v
    n_bytes += fl(n * d);                              // attn
    n_bytes += fl(n * d);                              // proj
    n_bytes += fl(n * f);                              // gate
    n_bytes += fl(n * f);                              // up
    n_bytes += fl(n * (hd / 2) * 2);                   // the rotary's cos and sin (the bump's own size: hd / 2 a side)
    // no scores region: the attention kernel recomputes its dots per pass and stages nothing (attn_kernel)
    if (merge > 1) {
        n_bytes += fl(nm * d * merge * merge);         // the merger's unfold
        n_bytes += fl(nm * d);                         // the merger's output
    }
    n_bytes += fl(nm * geo.n_out);                     // the adapter's middle
    return n_bytes;
}

/// The same graph as Tower::encode_chw, over device pointers: `chw` is [3][height][width] of normalised f32 on the
/// device, `rows` receives nx * ny * n_out f32 on the device.  The scratch is this call's - allocated, used and
/// freed here - so an encode takes the room it needs and gives it back (the family's rule for a tower that must
/// not hold VRAM between pictures).  The sides must be positive multiples of factor() and at most max_side.
bool encode_device(const DevWeights& w, const Geo& geo, const float* d_chw, int width, int height, float* d_rows,
                   void* stream, std::string& err);

// ---------------------------------------------------------------- the answer

/// What one picture answers: the merged grid and the rows it carries.
struct Answer {
    int width = 0;      // the sides the tower actually read (after the resize)
    int height = 0;
    int nx = 0;         // merged columns  = width / factor
    int ny = 0;         // merged rows     = height / factor
    int n_out = 0;      // the text model's embedding size
    std::vector<float> embd;   // nx * ny rows of n_out floats, row-major
};

// ---------------------------------------------------------------- the tower

/// The Pixtral tower.  One instance per model; `load` takes the weights view (the mmproj file's bytes must outlive
/// it) and `encode` runs a picture.  No device is held between pictures.
class Tower {
public:
    explicit Tower(Geo geo);

    const Geo& geo() const { return geo_; }
    bool loaded() const { return !w_.layers.empty(); }
    const Weights& weights() const { return w_; }

    /// Take the weights (the mmproj file's bytes must outlive the tower).  Refuses a geometry the tower cannot
    /// run, a layer count that disagrees with the file, and a matrix whose shape disagrees with the geometry.
    bool load(const Weights& w, std::string& err);

    /// A picture's target sides under the tower's resize policy (the long side capped at max_side, aspect kept,
    /// then ceil'd to a multiple of factor).  {0, 0} for sides the tower cannot read.
    void target(int width, int height, int& out_w, int& out_h) const;

    /// A picture's rows after `target` (the image tokens it carries): (height / factor) * (width / factor).
    int64_t rows_of(int width, int height) const;

    /// Encode one picture: RGB888 in (any sides), rows out.  The resize and the normalisation are the tower's;
    /// the sides it read are in Answer's width / height.  false + err on anything it refuses.  Const: encoding
    /// reads the weights and owns nothing between pictures.
    // `abandon` (nullable): checked at entry and at every block; when set the encode returns false
    // ("pixtral: encode abandoned") instead of finishing the picture.
    // `threads` (0 = the host's lane count, hardware_concurrency() / 2): rows are split across threads,
    // each output element keeps its single accumulation order, so the answer is identical for any count.
    bool encode(const uint8_t* rgb, int width, int height, Answer& out, std::string& err,
                const std::atomic<bool>* abandon = nullptr, int threads = 0) const;

    /// The same, from already-normalised CHW pixels [3][height][width] - the seam the parity tests and the device
    /// path use, so the resize's rounding is not in the compared numbers.  The sides must be positive multiples
    /// of factor() and at most max_side.
    bool encode_chw(const float* chw, int width, int height, Answer& out, std::string& err,
                    const std::atomic<bool>* abandon = nullptr, int threads = 0) const;

private:
    Geo geo_;
    Weights w_;
    std::vector<double> freqs_;   // the 2-D rotary's frequencies, built once at load
};

}  // namespace nemochonk::vision