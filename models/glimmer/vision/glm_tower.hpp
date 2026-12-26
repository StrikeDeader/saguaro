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
// (gl-pictures-141 step 5) R1's order is the tower's place() (glm_vision.hpp's choose_place, on the seat's
// loan): the loop gathers the facts at the moment a picture request is admitted, asks, parks the room the
// answer needs, tells the tower the backend (set_gpu), and starts the program at it - a program running at
// the other backend is started fresh at the next encode (QFN's restart; Q9's place is per encode).
#pragma once

#include "glimmer/vision/glm_vision.hpp"

#include "saguaro/model/model.hpp"

#include <atomic>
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
    bool encode(const std::string& blob, const std::string& out, std::string& err,
                const std::atomic<bool>* abandon = nullptr) override;

    // Where the last encode ran (the backend its program was started at; the place() of that encode).
    bool on_gpu() const override;

    // (gl-pictures-141 step 5) R1's order - glm_vision.hpp's choose_place's own - on the seat's loan:
    // free VRAM now, else the K/V park then the encode, else the CPU.  The need is the loan and the tower's
    // weights; none where the program already runs on the card - it holds both.
    // choose_place itself takes the family's Loan formula (loan_for()'s per-card figures, the card-side
    // reader's); the host's place uses the seat's figure (peak_bytes()), so the place agrees with what the
    // plan guaranteed - the two agree within the plan's band (kVisionLoanEstimate is that band's figure).
    saguaro::model::vision::PlacePlan place(const saguaro::model::vision::PlaceFacts& f) const override;

    // (gl-pictures-141 step 5) The backend the loop tells this tower's next encode to run at.  Recorded
    // here lock-free (the review's F1: pic_place calls this on the loop thread at every picture admission,
    // while the encoder thread's encode holds mu_ across its readline - a lock here would freeze the whole
    // host for the rest of an in-flight encode), so the sched thread never blocks here, and the restart is
    // the encoder thread's, at the next encode (ensure_running starts the program at the told backend when
    // the running one is at the other), so it never blocks on a program start either.  The per-encode
    // semantics hold: encode N read the flag at its start; encode N+1 reads what this encode's place set.
    void set_gpu(bool gpu) override;
    void set_device(int dev) override { dev_ = dev; }
    void release() override;   // the program ends: its weights, buffers and context go with it

private:
    bool ensure_running(std::string& err, const std::atomic<bool>* abandon);   // the lazy start + the READY handshake (mu_ held)
    void stop_locked(bool now = false);   // QUIT (now: killed) + reap (mu_ held)

    Config cfg_;
    // (the review's F1) mu_ guards the program's lifecycle - encode (the encoder thread) vs ~GlimmerTower
    // (the host's thread) - and nothing else: want_gpu_ is atomic, so set_gpu (the loop thread, at every
    // picture admission) stores it lock-free instead of waiting here for an in-flight encode to end.
    mutable std::mutex mu_;
    std::unique_ptr<VisionProc> proc_;
    bool started_ = false;
    bool on_gpu_ = false;
    std::atomic<bool> want_gpu_{false};   // (step 5) the backend the next encode's program starts at
    int dev_ = -1;                        // the card a program on the GPU sees alone (-1: every card this process sees)
    uint64_t weights_ = 0;                // the mmproj's bytes: on the card while the program runs there
    std::atomic<bool> running_gpu_{false};   // (step 5) the backend the running program has
};

}  // namespace glimmer::vision