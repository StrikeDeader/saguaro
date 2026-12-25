// models/glimmer/vision/glm_tower.hpp - Glimmer's seat adapter over the external vision program
// (gl-pictures-141 step 1).
//
// The host's picture step (runtime/sched's HostLoop) encodes a request's IMG1 blob with the family's
// vision::Tower and splices the SVE1 answer's rows into every read (host-pictures-141 step 1).  This is
// Glimmer's adapter: the family's vision process - vision-glimmer (tools/glimmer/vision: llama.cpp's mtmd
// at the pin setup.py names, which carries PROJECTOR_TYPE_MUSE_GLIMMER) - behind the seat, so the host
// never names a family.  NemoChonk's tower is in the host (models/nemochonk/model/nc_vision.hpp); Glimmer's
// is external (D-012; ref/ARCH-saguaro.md 9), per the plan's row.
//
// QFN's reader's lifecycle over it (the reference RULES names - serve/qfn_engine.py's Vision / QFN's
// strata_vision.cpp protocol): the program starts at the first encode (Q9: nothing resident at load - the
// loan is counted in the plan, not reserved), the READY handshake checks the width against the model's,
// one ENC at a time (the host's picture step serialises them), QUIT at the end; a program that dies is
// said so by name and started again at the next encode (QFN's restart).  Invented here and named
// (ref/RULES.md): the model host has no child-process precedent - the server starts the readers in Python
// - so the process wrapper is glm_proc.hpp's, and the tower drives it from the host's own encode thread.
//
// Q9 (ref/DECISIONS-ken-glimmer.md): the activations alone are the loan, counted in the guarantee (D-031);
// the plan's figure is kVisionLoanEstimate (glm_place.hpp - the one glm_spec.hpp's vision fact counts).
// Where the encode runs (the GPU when it fits beside the model, else the K/V park, else the CPU - R1's
// order) is step 5's place; this step's program is the CPU one (on_gpu() false).
#pragma once

#include "glimmer/vision/glm_vision.hpp"

#include "saguaro/model/model.hpp"

#include <memory>
#include <mutex>
#include <string>

namespace glimmer::vision {

class VisionProc;

/// The family's seat adapter.  The constructor throws naming the program's or the mmproj's problem (a
/// missing file); nothing is started here (Q9: nothing resident at load).
class GlimmerTower : public saguaro::model::vision::Tower {
public:
    struct Config {
        std::string mmproj;   // the tower's mmproj file (cfg.mmproj - the catalog's pin, written by setup)
        std::string exe;      // the vision program's path (cfg.vision_exe - vision-glimmer)
        uint64_t n_embd = 0;  // the model's embedding width: the READY line is checked against it
        int threads = 0;      // 0: the program's own default
    };

    explicit GlimmerTower(const Config& cfg);
    ~GlimmerTower() override;
    GlimmerTower(const GlimmerTower&) = delete;
    GlimmerTower& operator=(const GlimmerTower&) = delete;

    // The activation loan at the tower's maximum input (Q9 / D-031): the plan's figure - kVisionLoanEstimate
    // (glm_place.hpp:663), the one the planner counts in must(d) through glm_spec.hpp's vision fact.  Between
    // encodes nothing is resident; the program's own use while it runs is the loan (the card measurement -
    // REPORT-gl1-5-vision's first owed item - replaces the figure term by term).
    uint64_t peak_bytes() const override;

    // The rows the largest picture the tower reads carries: the family's cap (Limits::tokens_per_picture).
    int tokens_per_picture() const override { return Limits::tokens_per_picture; }

    // One encode: the IMG1 blob's pictures in prompt order -> one SVE1 file, one record per picture (the
    // program writes it; the host's picture step reads it back and splices the rows at each `start`).
    // False + err: the program refused (its words), died, or its answer is not an OK line.
    bool encode(const std::string& blob, const std::string& out, std::string& err) override;

    // Where the last encode ran: the CPU program in this step (step 5's place decides the GPU).
    bool on_gpu() const override { return on_gpu_; }

private:
    bool ensure_running(std::string& err);   // the lazy start + the READY handshake (mu_ held)
    void stop_locked();                      // QUIT + reap (mu_ held)

    Config cfg_;
    mutable std::mutex mu_;   // encode (the encoder thread) vs ~GlimmerTower (the host's thread)
    std::unique_ptr<VisionProc> proc_;
    bool started_ = false;
    bool on_gpu_ = false;
};

}  // namespace glimmer::vision