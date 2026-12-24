// models/glimmer/vision/tower.hpp - the vision process side's stub interface (GL1.5).
//
// ARCH 3's seat.  include/saguaro/model/model.hpp (the model-family plug-in interface, GL1.1 step 1) forward
// declares `namespace saguaro::model::vision { class Tower; }` and Model::tower() returns a Tower*; this
// header is that declaration's definition, written on the VISION PROCESS side only - the plan's rule for
// this job ("define it in the vision process side only"), so the Model side stays untouched here and
// GL1.1 (saguaro/q1-gl1-1-model) calls through it when its Model lands.
//
// Glimmer's tower is EXTERNAL (D-012; ref/ARCH-saguaro.md 9: external towers stay through 1.4 behind one
// picture interface and the loan of 5.8).  The process is llama.cpp's mtmd at the pin setup.py names
// (LLAMA_CPP_COMMIT, which carries PROJECTOR_TYPE_MUSE_GLIMMER and mtmd_image_preprocessor_muse_glimmer),
// so the seat is deliberately small and stable - a picture blob in, an embeddings file out - and everything
// Glimmer-specific (the limits, the loan, the per-encode place, the tower's own host-side preparation)
// lives beside it in glm_vision.hpp.  Nothing here allocates, opens a device or reads a file.
#pragma once

#include <cstdint>
#include <string>

namespace saguaro::model::vision {

// The tower a family's Model hands the runtime (ARCH 3's Model::tower()).  A family without pictures
// answers nullptr, as today's engines do; Glimmer's answers one whenever the pack carries an mmproj
// (GL1.1's glm_spec.hpp: `c.images = p.mmproj.present`).
class Tower {
public:
    virtual ~Tower() = default;

    // The peak the planner counts in must(d) (D-031, ref/ARCH-saguaro.md 5.8): this tower's activations at
    // its maximum input.  Between encodes no loan exists and the room is the expert cache's (5.8); during
    // one the broker lends these bytes and they are not reclaimable.  A tower that takes pictures never
    // answers 0 - the planner would count nothing and the loan would be unbacked.
    virtual uint64_t peak_bytes() const = 0;

    // The tokens one picture's span carries in the prompt (the family's rule; GL1.5: 4,096).  The server
    // scales every picture to the tower's maximum input before encoding, so this is also the worst case
    // the loan above is sized against.
    virtual int tokens_per_picture() const = 0;

    // One encode: the IMG1 blob's pictures (serve/img1.py - one magic for every tower) -> one SVE1
    // embeddings file, one record per picture in prompt order (int32 {magic, n_tokens, nx, ny, n_embd}
    // then n_tokens x n_embd float32 rows).  The server splices the rows into the prompt at each
    // picture's `start` and caches by the source's hash.
    // False + err: the blob is not IMG1, the tower refused a picture, or the encode failed.
    virtual bool encode(const std::string& blob, const std::string& out, std::string& err) = 0;

    // Where the LAST encode ran.  Q9: the choice is made per encode, from the free VRAM at that moment -
    // never reserved at load - so the answer is only meaningful after an encode() and is reported, not
    // planned.  (R1's order: free VRAM now; else the K/V park, then the encode; else the CPU.)
    virtual bool on_gpu() const = 0;
};

}  // namespace saguaro::model::vision