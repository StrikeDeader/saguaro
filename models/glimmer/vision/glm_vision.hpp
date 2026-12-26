// models/glimmer/vision/glm_vision.hpp - Glimmer's vision process side (GL1.5: vision + video).
//
// The plan's row (ref/PLAN-glimmer.md GL1.5; DECISIONS Q9 revised = a+c, Q10): the Glimmer tower from
// llama.cpp's mtmd (the pin setup.py names carries PROJECTOR_TYPE_MUSE_GLIMMER - read, ported, MIT), F32
// accumulation on T4 / P40, the tower's weights streamed from RAM per encode on every host, the CPU encode
// fallback chosen per encode from the free VRAM, no load-time reservation (the activation loan is counted,
// Q9 / D-031), IMG1, and the preprocessor's limits: 4,096 tokens a picture, video at 2 fps, at most 600
// frames, 256 tokens a frame.
//
// What is here is the family's HOST side of that: the numbers and the steps the vision process runs before
// and after the graph.  The graph itself is mtmd's (tools/mtmd/models/muse-glimmer.cpp at the pin), built
// and run inside the external process; nothing in this header links ggml or opens a device.
//
//   Limits        the family's picture facts, as the pin's mtmd sets them (clip.cpp's PROJECTOR_TYPE_MUSE_GLIMMER)
//   grid_for()    the picture's grid under the 4,096-token cap - mtmd-image.cpp's muse_glimmer_grid_size
//   sparse_for()  the graph's host inputs: the window permutation, the 1-indexed RoPE positions, the
//                 block-diagonal mask and the pixel-shuffle gather - clip.cpp's set_input block, ported
//   video_for()   the frame plan (2 fps, at most 600 frames, 256 tokens a frame)
//   accum_for()   F32 accumulation where the card has no BF16 tensor cores (GR5: #35195's FP16 overflow)
//   loan_for()    the encode's loan (Q9 / D-031): activations at the maximum input + the streaming buffer
//                 + the process's context; nothing is resident between encodes
//   choose_place()  R1's order: the free VRAM now, else the K/V park, else the CPU
//   Img1 / Sve1   the two files the picture path trades (serve/img1.py's formats, read and written here)
//   WeightSource / SyntheticTower
//                 the tower's weights, streamed per encode - and a tower over a synthetic source, so the
//                 whole path runs on the CPU with no mmproj and no card (the plan's "CPU tests on a
//                 synthetic tower")
#pragma once

#include "glimmer/vision/tower.hpp"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace glimmer::vision {

// ---- the family's picture facts (mtmd at the pin, clip.cpp's PROJECTOR_TYPE_MUSE_GLIMMER branch;
// ref/PLAN-glimmer.md section 3's "The tower: 50 layers, every 4th full attention, the rest windowed;
// patch 14, merge 2; ij position encoding" and its mmproj row's 1.55 GiB) ------------------------------------

struct Limits {
    static constexpr int patch = 14;                    // hparams.patch_size, pixels
    static constexpr int merge = 2;                     // hparams.n_merge: the pixel-shuffle downsample
    static constexpr int n_embd = 1536;                 // the ViT's width (the adapter's 6144 = 4 x 1536)
    static constexpr int n_layer = 50;                  // the ViT's layers
    static constexpr int pgrid = 32;                    // the sparse window's side (the mmproj's position embeddings)

    static constexpr int tokens_per_picture = 4096;     // mtmd: set_limit_image_tokens(1, 4096)
    static constexpr int video_tokens_per_frame = 256;  // the plan's video rule: a frame's span
    static constexpr double video_fps = 2.0;            // the plan's video rule (mtmd's default is 4.0)
    static constexpr int video_max_frames = 600;        // the plan's video rule

    // one side of the preprocessor's grid unit, in pixels: patch x merge
    static constexpr int patch_hw = patch * merge;

    // the ViT's tokens at the tower's maximum input: a picture's 4,096 tokens are 2 x 2 patches each, so
    // the graph runs 16,384 patch tokens through the 50 layers and pixel-shuffles them back to 4,096.
    static constexpr int vit_tokens() { return tokens_per_picture * merge * merge; }

    // the picture's pixel budget the token cap implies (mtmd: image_max_pixels = tokens x patch_area)
    static constexpr int max_pixels() { return tokens_per_picture * patch * patch * merge * merge; }
};

// ---- the accumulation's width (GR5; PLAN-glimmer section 5's vision row) ----------------------------------

enum class Accum { F16, F32 };

// T4 (sm_75) has FP16 tensor cores but no BF16; P100 / P40 (sm_60 / sm_61) and RDNA2 have neither, and
// #35195's overflow is what the plan guards with "F32 accumulation on T4 / P40 / RDNA2".  Everything from
// sm_80 up and RDNA3 / 4 has BF16, so the tower's sums run at their native width there.
// The pin already carries the same rule inside mtmd: clip.cpp's encoder attention sets
// ggml_prec_set_acc(cur, GGML_PREC_F32) on the flash-attention path (#35195, merged d01252fb5e - the
// commit the plan's "pin >= d01252fb5e" names).  This is the host's half of it: the width the plan and the
// loan assume, and what the reader process sets on the graph.
//   sm: the CUDA compute capability x 10 (75 = T4, 61 = P40, 60 = P100); rdna: the HIP arch number
//   (1030 = RDNA2, 1100 = RDNA3, 1201 = mortar).  0 for "not this backend".
constexpr Accum accum_for(int sm, int rdna) {
    if (sm == 60 || sm == 61 || sm == 70 || sm == 75) return Accum::F32;   // Volta / Turing: no BF16
    if (rdna >= 1000 && rdna < 1100) return Accum::F32;                    // RDNA2
    return Accum::F16;
}

constexpr size_t accum_bytes(Accum a) { return a == Accum::F32 ? 4 : 2; }

// ---- the picture's grid (mtmd-image.cpp's muse_glimmer_grid_size, ported) ----------------------------------

struct Grid {
    int rows = 0;      // the grid's rows in patch_hw units (mtmd's nph)
    int cols = 0;      // the grid's columns in patch_hw units (mtmd's npw)
    int width = 0;     // the resized picture's width, pixels  = cols x patch_hw
    int height = 0;    // the resized picture's height, pixels = rows x patch_hw

    // the picture's image tokens: what its span carries and what the tower writes back (the 2 x 2
    // pixel-shuffle turns the ViT's 4 patches per token back into one)
    int tokens() const { return rows * cols; }
};

// The picture's grid at the family's cap, aspect preserving (mtmd's rule, transcribed): the sides are
// whole multiples of patch_hw, their product is at most `max_tokens`, and of the four floor/ceil
// combinations the one whose aspect is closest to the picture's wins (a tie takes the larger).  A picture
// above the cap is scaled down to it; one below is scaled up to the nearest whole grid.
Grid grid_for(int width, int height, int max_tokens = Limits::tokens_per_picture);

// ---- the graph's host inputs (clip.cpp's PROJECTOR_TYPE_MUSE_GLIMMER set_input block, ported) --------------

struct Sparse {
    std::vector<int32_t> perm;        // sp_perm:  the patches in window-grouped order
    std::vector<int32_t> inv_perm;    // inv_perm: the inverse (back to grid order after the blocks)
    std::vector<int32_t> pos_w;       // the 1-indexed RoPE positions, width first
    std::vector<int32_t> pos_h;       // ... and height
    std::vector<float> mask;          // sp_mask: rows x cols block diagonal, -INFINITY off a block
    std::vector<int32_t> ds_perm;     // the pixel-shuffle gather (the 2 x 2 neighbours, grouped)
    int tokens = 0;                   // the ViT's tokens (grid rows x cols x merge x merge)
};

// The four inputs the muse-glimmer graph reads as named graph inputs, from a picture's grid.  The graph
// itself is mtmd's; these are the arrays its set_input fills, so the process can drive the tower without
// re-deriving them (and the test can check them against the figures the port states).  `with_mask` false
// leaves the mask empty - it is n_tok x n_tok F32 (1 GiB at the maximum input), and a caller that only
// needs the permutation and the gather (the synthetic tower, a plan) does not pay for it.
Sparse sparse_for(const Grid& g, bool with_mask = true);

// ---- the video's frames (the plan's rule: 2 fps, at most 600 frames, 256 tokens a frame) -------------------

struct Video {
    int frames = 0;           // the frames read (mtmd-helper's duration x fps, rounded)
    bool truncated = false;   // the video is longer than the frame cap: the tail is dropped
    int tokens = 0;           // frames x the frame's span - what the video's turns carry
    double seconds = 0.0;     // the duration the plan was made from
};

// A video's frame plan.  mtmd-helper reads `duration x fps` frames (rounded) at fps_target; the plan sets
// Glimmer's to 2.0 and caps the frames at 600, so a video longer than 300 s is read to its 600th frame
// and the rest is dropped (the count is reported, not refused - the server refuses a picture count above
// IMG1's, and a video's frames are pictures).  A frame's span is the family's video rule (256 tokens),
// a sixteenth of a picture's: the frames are scaled to a 16 x 16 grid before the tower sees them.
Video video_for(double seconds);

// ---- the loan (Q9 / D-031; PLAN-glimmer section 6) ---------------------------------------------------------

struct Loan {
    uint64_t activations = 0;   // the graph's live tensors at the tower's maximum input
    uint64_t stream = 0;        // the buffer the tower's weights pass through, per encode
    uint64_t context = 0;       // the vision process's own device context, when it is started for the encode

    uint64_t bytes() const { return activations + stream + context; }

    // The same encode on the CPU: the activations and the streaming buffer live in host RAM, and there
    // is no device context to pay for.  (R1's step 3.)
    uint64_t host_bytes() const { return activations + stream; }
};

// The plan's section 6 figures, as a formula so a card's measurement can replace one term without
// touching a caller.  The activations are the graph's own at the maximum input:
//   - the sparse-window mask, n_tok x n_tok F32 - the block-diagonal mask every sparse layer reads, and
//     by far the largest single tensor (1 GiB at the 16,384 ViT tokens of a 4,096-token picture);
//   - the residual stream and the layer's live tensors, `live` tensors of n_tok x n_embd at the
//     accumulation's width - F32 on T4 / P40 / RDNA2 (GR5), the native width elsewhere.
// The streaming buffer is the tower's weights passing through: one layer's share x the buffer's depth.
// The context is the process's own CUDA / HIP context, which only an encode that starts the process pays.
//
// ESTIMATE, as the plan's row says ("measured in GL1.5"): the card measurement is the manager's - see
// REPORT-gl1-5-vision.md.  The figures land in the plan's band (~1.0-1.5 GiB of activations, ~0.2 GiB of
// stream, ~0.3 GiB of context) at the numbers below.
struct LoanParts {
    static constexpr int live = 3;              // the residual stream, q/k/v and the attention's output
    static constexpr int stream_layers = 6;     // the streaming buffer's depth, in tower layers
    static constexpr uint64_t context_bytes = 322122547ull;   // 0.3 GiB, the plan's figure
    static constexpr uint64_t tower_bytes_estimate = 1664299827ull;   // 1.55 GiB, the plan's figure for the mmproj
};

Loan loan_for(Accum accum, bool started, uint64_t tower_bytes = 0);

// ---- the per-encode place (Q9 + R1) -------------------------------------------------------------------------

enum class Place {
    Gpu,          // the free VRAM covers the loan now
    GpuAfterPark, // it does not: park the K/V (the idle conversations' first, then this one's), encode, restore
    Cpu,          // the host RAM to hold the parked K/V is not there either
};

// R1's order on a tight card, in words: (1) free the VRAM now -> the GPU encode; (2) else park the
// idle conversations' K/V to host RAM (the existing park path), then the asking conversation's own K/V
// (it waits on the encode anyway), encode on the GPU and restore; (3) the CPU encode only when the host
// RAM to hold the parked K/V is not there either.  `parkable` is the K/V the park path can move now,
// `host_ram` the RAM that move needs; the loan compared against is the one this place would pay.
Place choose_place(uint64_t free_vram, const Loan& gpu_loan, uint64_t parkable, uint64_t host_ram);

// ---- the two files the picture path trades (serve/img1.py's formats) ----------------------------------------

struct Img1Picture {
    int64_t start = -1;    // the position of the picture's first image token, or -1
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;   // width x height x 3, row-major; empty when the headers were asked for alone
};

// An IMG1 blob's pictures, in prompt order (serve/img1.py's layout).  Raises nothing: a false and `err`
// say "not IMG1" - the vision process reports, it does not throw.  `with_pixels` false reads the headers
// and skips the pixels, which is what a plan (the loan, the spans) needs.
bool img1_read(const std::string& path, std::vector<Img1Picture>& out, bool with_pixels, std::string& err);
bool img1_headers(const std::string& path, std::vector<Img1Picture>& out, std::string& err);
bool img1_pixels(const std::string& path, int index, std::vector<uint8_t>& rgb, std::string& err);

// One SVE1 record: int32 {magic, n_tokens, nx, ny, n_embd} then n_tokens x n_embd float32 rows, row i at
// (x = i % nx, y = i / nx) - the shape serve/img1.py's sve1_headers reads and the server splices in.
struct Sve1Record {
    int32_t n_tokens = 0;
    int32_t nx = 0;
    int32_t ny = 0;
    int32_t n_embd = 0;
    std::vector<float> rows;
};

bool sve1_write(const std::string& path, const std::vector<Sve1Record>& records, std::string& err);
bool sve1_read(const std::string& path, std::vector<Sve1Record>& out, std::string& err);

// ---- the tower's weights, streamed (Q9: nothing resident, on every host) -----------------------------------

// Where a tower's weights come from: the mmproj file, read per encode.  `read_layer` fills one layer's
// share into `buf` (layer_bytes() long); the source keeps no copy and the tower keeps no copy between
// encodes - that is the whole of Q9's (a) half.
class WeightSource {
public:
    virtual ~WeightSource() = default;
    virtual size_t layer_bytes() const = 0;
    virtual bool read_layer(int layer, void* buf, size_t bytes) = 0;
};

// A source over bytes already in RAM: the tower's weights as the host holds them (the plan: "streamed
// from RAM per encode on every host" - the mmproj is read into RAM once and streamed from there, so a
// picture's encode costs no disk read and no second copy of the tower).
class MemoryWeights : public WeightSource {
public:
    MemoryWeights(const uint8_t* data, size_t bytes, size_t layers);

    size_t layer_bytes() const override { return n_bytes_ / n_layers_; }
    bool read_layer(int layer, void* buf, size_t bytes) override;

    size_t bytes_read() const { return bytes_read_; }
    int layers_read() const { return layers_read_; }
    size_t largest_read() const { return largest_read_; }   // the biggest one read_layer was asked for

private:
    const uint8_t* data_;
    size_t n_bytes_, n_layers_;
    size_t bytes_read_ = 0;
    int layers_read_ = 0;
    size_t largest_read_ = 0;
};

// ---- the tower over a synthetic source (the plan's "CPU tests on a synthetic tower") -----------------------

// The encode path with no mmproj and no card: the family's host-side preparation (the grid, the sparse
// inputs, the video plan), the weights streamed through one buffer, and one SVE1 record per picture
// written.  The rows are a deterministic fold of the picture's pixels and the layer's weights, so the
// answer changes when either does and the same input twice gives the same rows - which is what the test
// checks.  It is NOT the tower: the graph is mtmd's, and this is the seat's CPU stand-in.
class SyntheticTower : public saguaro::model::vision::Tower {
public:
    // `tower_bytes` is the tower's whole weight footprint (the loan's stream term is derived from it);
    // 0 takes the plan's figure for the mmproj.
    explicit SyntheticTower(uint64_t tower_bytes = 0, Accum accum = Accum::F32);

    uint64_t peak_bytes() const override { return loan_.bytes(); }
    int tokens_per_picture() const override { return Limits::tokens_per_picture; }
    bool encode(const std::string& blob, const std::string& out, std::string& err,
                const std::atomic<bool>* abandon = nullptr) override;
    bool on_gpu() const override { return on_gpu_; }

    const Loan& loan() const { return loan_; }
    Accum accum() const { return accum_; }

    // what the last encode did, for the test: the layers streamed, the buffer's high-water mark and
    // the place the encode ran at (set by set_free_vram / set_parkable before the call).
    int layers_streamed() const { return layers_streamed_; }
    size_t stream_high_water() const { return stream_high_water_; }
    Place place() const { return place_; }

    // the facts the place choice reads (the server passes them in; the test sets them)
    void set_free_vram(uint64_t v) { free_vram_ = v; }
    void set_parkable(uint64_t v) { parkable_ = v; }
    void set_host_ram(uint64_t v) { host_ram_ = v; }

private:
    Loan loan_;
    Accum accum_;
    bool on_gpu_ = false;
    uint64_t tower_bytes_;
    uint64_t free_vram_ = 0;
    uint64_t parkable_ = 0;
    uint64_t host_ram_ = 0;
    Place place_ = Place::Cpu;
    int layers_streamed_ = 0;
    size_t stream_high_water_ = 0;
    std::vector<uint8_t> weights_;   // the synthetic tower's own bytes to stream (not the tower)
};

}  // namespace glimmer::vision