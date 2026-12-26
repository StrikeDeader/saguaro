// models/glm/glm_runtime.hpp - the GLM-5.3-Flash family's Model (ref/ARCH-saguaro.md 3;
// PLAN-p7-glm-port-1 unit 1): today's engine (maya::core::Glm5Model) behind the plug-in interface.
// bind() loads the engine as it loads today - its own memory recorded through the Ledger route
// (src/core/glm_mem_route.hpp) - and prefill()/decode() call the engine's forward()/multi_rows()
// unchanged: today's GLM decode/prefill kernels, byte for byte (the plan's "with today's kernels called
// unchanged").
//
// What unit 1 does NOT do (the row's later units, per the plan's part 2 + the card gates): the
// planner-sized bind (no allocation inside - ARCH 3's bind contract), the claims and the Broker growth
// (conv-owned K/V - the engine still owns its sequence arenas via seq_bind), the HostArena / DeviceArena
// (the elastic K/V), the Residency + the mem loan (the expert tails), the ReadPipeline, the drafter's
// registration through Model::drafter() (the MTP / DFlash2 blocks), the runtime-owned logits window
// (ARCH 3.1: the engine samples inside its batched path today; the one sampler drives the window from
// P8), and the switch-over of the engine path: the old path (generate.cpp's loops, LegacyDriver for the
// other engines) stays the default until the later units and the card gates (G2 KL / G3 / G4 / GM / GS +
// the 65K read-beside A/B - the manager's). Nothing in the tree calls this class yet; it is registered
// (models/glm/register.cpp) and linked into the GLM engine binary (maya / saguaro-glm), and the engine
// path is untouched.
//
// The engine runs SEVERAL conversations at once (SAGUARO_GLM_SEQS; the plan removes its 8-sequence cap,
// so the bound is the runtime's admission's, not the engine's): prefill() binds the row's conversation
// (SeqView.conv) and reads its chunk; decode() takes a step of any number of rows (each row.conv a
// conversation), through the engine's batched rows when they are up (rows_ok) and the serial forward
// otherwise. width > 1 (a verify window) is refused until the drafter's registration lands.
#pragma once

#include "saguaro/model/model.hpp"

#include <memory>
#include <span>
#include <string>

namespace maya::core {
class Glm5Model;   // the engine (include/saguaro/core/glm_model.hpp); complete only in the .cpp
}

namespace saguaro::model::glm {

struct Geometry;   // models/glm/glm_spec.hpp

class GlmModel final : public saguaro::model::Model {
public:
    explicit GlmModel(const saguaro::model::ModelConfig& cfg);
    ~GlmModel() override;
    GlmModel(const GlmModel&) = delete;
    GlmModel& operator=(const GlmModel&) = delete;

    // ARCH 3's bind(): unit 1 loads the engine as it loads today (its own memory through the route); the
    // plan/exec facts are kept for the later units (nothing reads them yet). The planner-sized bind -
    // weights into buffers the planner allocated, no allocation inside - is the later unit's.
    saguaro::model::Status bind(const saguaro::model::Model::BindInput& in) override;

    // One read chunk for one conversation: the engine's forward() on the row's conversation. SeqView.conv
    // names the engine's sequence slot (the runtime's admission owns the mapping from unit 2); the chunk's
    // last position's logits go to ctx.logits when it is set and host-accessible (the engine's forward
    // writes its host logits buffer - a device window waits for the sampler's device backend, P8).
    saguaro::model::Status prefill(const saguaro::model::SeqView& row, std::span<const int32_t> chunk,
                                   saguaro::model::ReadCtx& ctx) override;

    // THE shared step (SCHED-1): the engine's batched rows when they are up (rows_ok), the serial forward
    // otherwise - one token into each row's conversation, at its position. width > 1 (verify windows) is
    // refused until the drafter's registration lands. The logits window is the runtime's (ARCH 3.1): the
    // engine samples inside its batched path today, so unit 1 leaves the step's answer default (the engine
    // keeps its logits where today's path keeps them; the one sampler drives the window from P8).
    saguaro::model::Status decode(const saguaro::model::Step& step, saguaro::model::StepOut& out) override;

    // The family's declaration (the geometry the pack gave; models/glm/glm_spec.hpp).
    const Geometry& geometry() const;
    const saguaro::model::ModelSpec& spec() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace saguaro::model::glm