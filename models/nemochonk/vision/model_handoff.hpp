// models/nemochonk/vision/model_handoff.hpp - N1.6's hand-off to the Model: the seam N1.1 meets the tower at.
//
// WHY A STUB.  N1.6 (this job) is the tower and its preprocessing; N1.1 is the family's Model on the runtime's
// interface (bind / prefill / decode, state parts, register).  N1.1 does not exist at this base - models/nemochonk
// has kernels/, loader/, moe/, mtp/, ref/ and tests/, no model/ - and the plan puts N1.6's hand-off here rather than
// inventing N1.1's shape from inside this job.  So this header is the seam, written once, that both sides can be
// built against: the Model implements `ModelVision`, the tower's adapter `TowerVision` satisfies it, and when N1.1
// lands it calls the adapter instead of restating the graph.
//
// WHAT THE MODEL OWNS, AND WHAT THE TOWER DOES NOT.  The tower reads one picture and answers its rows.  It does not
// know the prompt, the placeholder span, the tokenizer's image / break / end ids, the conversation's state, or where
// the rows go.  Those are the Model's (N1.1) and the server's (N1.5, families/mistral5.py; serve/preprocess.py):
//
//   - the server writes the template's markers and the picture's span, and hands the tower an IMG1 blob
//     (serve/img1.py) whose per-picture `start` is the position of that span's first image token;
//   - the Model splices the answer's rows into the prompt at `start` (an in-engine tower, D-012's other half) or
//     hands the blob to the external vision process, which answers an SVE1 embeddings file and the token count;
//   - the Model counts the picture's tokens for the conversation's budget: Geo::rows() after the resize, which is
//     (height / factor) * (width / factor) - no newline row, unlike the Hy4 / Qwen towers' (h / 32) * (w / 32 + 1).
//
// The three token ids (image, break, end) travel in Geo's neighbourhood, not in it: they are the template's, and
// N1.5 reads them from the file.  This header names where they would be read from so N1.1 does not have to guess.
#pragma once

#include "nemochonk/vision/pixtral.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace nemochonk::vision {

/// One picture as the Model hands it over: IMG1's per-picture record plus its pixels.
struct ModelPicture {
    int64_t start = -1;           // IMG1's record: the picture's first image token's position (-1: not placed)
    int width = 0;
    int height = 0;
    const uint8_t* rgb = nullptr; // height * width * 3, RGB888
};

/// What the tower answers for one picture.
struct ModelAnswer {
    int64_t start = -1;
    int width = 0;                // the sides the tower read, after its resize
    int height = 0;
    int nx = 0;                   // the merged grid
    int ny = 0;
    int64_t rows = 0;             // the image tokens the picture carries
    std::vector<float> embd;      // rows * n_out, f32, row-major
};

/// The seam.  The Model (N1.1) implements this; the tower's adapter below is the implementation N1.6 ships.
/// A picture the tower refuses is reported through `err` and the call returns false - the Model's choice then is
/// the server's refusal wording (CTX-8: report, never silently drop), not a crash.
class ModelVision {
public:
    virtual ~ModelVision() = default;

    /// The tower's geometry, for the Model's token budget and its spec's caps.
    virtual const Geo& geo() const = 0;

    /// How many tokens a picture of these sides carries, before the resize (0: sides the tower does not read).
    virtual int64_t rows_of(int width, int height) const = 0;

    /// Encode one picture.  `out` carries the rows and the sides the tower read.
    virtual bool encode(const ModelPicture& pic, ModelAnswer& out, std::string& err) = 0;

    /// Encode a blob's pictures in prompt order.  The default walks `encode`; a Model that batches pictures over
    /// one load overrides it (the card path's weight copy is per encode, so batching is a later optimisation, not
    /// a contract).
    virtual bool encode_all(const std::vector<ModelPicture>& pics, std::vector<ModelAnswer>& outs, std::string& err) {
        outs.clear();
        outs.reserve(pics.size());
        for (const ModelPicture& p : pics) {
            ModelAnswer a;
            if (!encode(p, a, err)) return false;
            outs.push_back(std::move(a));
        }
        return true;
    }
};

/// The tower behind the seam: owns nothing, reads the Model's pixels, answers rows.  Constructed over a loaded
/// Tower; the Tower must outlive it.
class TowerVision : public ModelVision {
public:
    explicit TowerVision(const Tower& tower) : tower_(tower) {}

    const Geo& geo() const override { return tower_.geo(); }
    int64_t rows_of(int width, int height) const override { return tower_.rows_of(width, height); }

    bool encode(const ModelPicture& pic, ModelAnswer& out, std::string& err) override {
        if (!pic.rgb) {
            err = "pixtral: a picture carries no pixels";
            return false;
        }
        Answer a;
        if (!tower_.encode(pic.rgb, pic.width, pic.height, a, err)) return false;
        out.start = pic.start;
        out.width = a.width;
        out.height = a.height;
        out.nx = a.nx;
        out.ny = a.ny;
        out.rows = static_cast<int64_t>(a.nx) * static_cast<int64_t>(a.ny);
        out.embd = std::move(a.embd);
        return true;
    }

private:
    const Tower& tower_;
};

}  // namespace nemochonk::vision