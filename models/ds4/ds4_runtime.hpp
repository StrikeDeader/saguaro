// models/ds4/ds4_runtime.hpp - the DS4 family's Model (ref/ARCH-saguaro.md 3; PLAN-p7-ds4-port-1
// unit 1): today's engine behind the plug-in interface. bind() loads the engine as it loads today -
// its own memory recorded through the Ledger route (src/ds4/ds4_mem_route.hpp) - and prefill()/decode()
// call the engine's feed()/step_multi() unchanged: today's DS4 decode/prefill kernels, byte for byte
// (the plan's "with today's DS4 decode/prefill kernels called unchanged").
//
// What unit 1 does NOT do (units 2-3, per the plan): the planner-sized bind (no allocation inside -
// ARCH 3's bind contract), the claims and the Broker growth (conv-owned K/V), the Residency + loans
// (the expert tails), the ReadPipeline + the drafter's registration through Model::drafter(), and the
// switch-over of the engine path: the old path (ds4_main.cpp's loops) stays the default until units
// 2-3 and the card gates (G2/G3 at the DS4 1214 + xs2 row, GM, decode during a 32K read - the
// manager's). Nothing in the tree calls this class yet; it is registered (models/ds4/register.cpp) and
// linked into maya-ds4, and the engine path is untouched.
#pragma once

#include "saguaro/model/model.hpp"

#include <memory>
#include <span>
#include <string>

namespace maya::ds4 {
class Model;   // the engine's interface (src/ds4/ds4_model.hpp); complete only in the .cpp
}

namespace saguaro::model::ds4 {

struct Geometry;   // models/ds4/ds4_spec.hpp

class Ds4Model final : public saguaro::model::Model {
public:
    explicit Ds4Model(const saguaro::model::ModelConfig& cfg);
    ~Ds4Model() override;
    Ds4Model(const Ds4Model&) = delete;
    Ds4Model& operator=(const Ds4Model&) = delete;

    // ARCH 3's bind(): unit 1 loads the engine as it loads today (its own memory through the route);
    // the plan/exec facts are kept for units 2-3 (nothing reads them yet). The planner-sized bind -
    // weights into buffers the planner allocated, no allocation inside - is unit 2's.
    saguaro::model::Status bind(const saguaro::model::Model::BindInput& in) override;

    // One read chunk for one conversation: the engine's feed() on the row's conversation (bound for
    // the call). Unit 1's mapping: SeqView.conv is the engine's conversation index (the runtime's
    // admission owns the mapping from unit 2). The chunk's tokens land at the conversation's next
    // positions (the engine keeps its own depth until the conv-owned K/V lands - unit 2's remainder);
    // the last position's logits go into ctx.logits when it is set and host-writable (the engine's
    // logits(), copied into the runtime's window); a device-resident window is refused by name until
    // the ReadPipeline (unit 3) owns the device-side plumbing.
    saguaro::model::Status prefill(const saguaro::model::SeqView& row, std::span<const int32_t> chunk,
                                   saguaro::model::ReadCtx& ctx) override;

    // THE shared step (SCHED-1): the engine's step_multi() - one token into each of the step's rows,
    // each at its own conversation's next position. Width > 1 (verify windows) is refused until the
    // drafter's registration lands (units 2-3); the logits window stays the engine's until the
    // runtime's sampler drives it (P8) - StepOut is left default.
    saguaro::model::Status decode(const saguaro::model::Step& step, saguaro::model::StepOut& out) override;

    // The family's declaration (the geometry the pack gave; models/ds4/ds4_spec.hpp).
    const Geometry& geometry() const;
    const saguaro::model::ModelSpec& spec() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace saguaro::model::ds4