// models/qfn/qfn_model.hpp - the QFN family's Model (ref/ARCH-saguaro.md 3; PLAN-p4-qfn-model-1 part 1;
// the DS4 family's unit-1 shape - models/ds4/ds4_runtime.hpp): QFN's engine behind the plug-in interface.
//
// WHAT THIS LANDED (part 1, the seat): the family's declaration (qfn_spec.hpp - the eight state parts
// in the runtime's form, the caps, the compiled answer_reserve), the registration (register.cpp), and
// this class - the Model the host (app/model_host) builds for the "qfn" family. describe() is real
// today; bind() is the seat's: it reads the pack's geometry and then refuses by name, because the
// engine's load + run loop is still generate.cpp's main() (engines/qfn/src/program/generate.cpp,
// ~31K lines - ref/BLOCKED.md's premise) and there is no library entry point for a Model to drive yet.
// MU-6's routing unit (part 2) extracts it - the load (weights, session, the Verifier's graphs over
// CudaStep) and the run (prefill/decode over the runtime-owned SeqView/KvView) - and this class's
// bind()/prefill()/decode() fill in behind the same refusals' names.
//
// WHAT THE REFUSALS NAME (each a named missing piece, never a silent drop - ARCH 3):
//   bind():      the engine's host API (the load extractable from generate.cpp's main(): geometry ->
//                WeightTable::load -> the session carve -> the Verifier's init through CudaStep's
//                window_init) - until then the LegacyDriver path (serve/qfn_engine.py) serves QFN,
//                as the plan says until the card gates pass.
//   prefill/
//   decode():    "not bound" - and behind it, the conversations' runtime ownership: the Store's
//                PartViews (qfn_spec.hpp's eight parts) mapped onto the engine's SessionState (the
//                session's per-layer [rec|conv] carve over two declared fixed parts, the per-cell
//                runs over the Store's position-major regions - the store unit's layout call), the
//                ReadPipeline's logits window, and the drafter's registration (DRAFT-3).
//
// The class is pure host-side code (no engine, no device): it builds and runs on CPU, so the family
// declares, plans and registers on every build; only the refusal at bind keeps the serve off until
// part 2 and the card gates (G1 greedy-identical vs LegacyDriver, G4 save -> restart -> restore,
// G3 speed, GM, GS - the manager's, listed in REPORT-p4-qfn-model-1.md).
#pragma once

#include "saguaro/model/model.hpp"

#include <memory>
#include <span>
#include <string>

namespace saguaro::model::qfn {

struct Geometry;   // models/qfn/qfn_spec.hpp

// The registration (register.cpp; ARCH 3: register_family(name, describe, factory)): describe_config()
// (qfn_spec.hpp - the pack's geometry read, the spec declared) and the factory, in the registry under
// the family's name.  The host's entry (app/model_host/main.cpp) calls register_qfn() once per binary -
// the explicit call the NemoChonk / Glimmer families use (a static library's self-registering object
// is dropped by the linker unless something references it).
saguaro::model::ModelSpec describe_config(const saguaro::model::ModelConfig& cfg);
std::unique_ptr<saguaro::model::Model> make_model(const saguaro::model::ModelConfig& cfg);
void register_qfn();

class QfnModel final : public saguaro::model::Model {
public:
    explicit QfnModel(const saguaro::model::ModelConfig& cfg);
    ~QfnModel() override;
    QfnModel(const QfnModel&) = delete;
    QfnModel& operator=(const QfnModel&) = delete;

    // ARCH 3's bind(): reads the pack's geometry (as describe() does) and then refuses by name until
    // MU-6's routing unit gives the engine a library load (this class's header names what it needs).
    // The plan/exec facts are kept for that unit (nothing reads them yet - the DS4 pattern).
    saguaro::model::Status bind(const saguaro::model::Model::BindInput& in) override;

    // One read chunk for one conversation: refused "not bound" (bind() refuses - see above).
    saguaro::model::Status prefill(const saguaro::model::SeqView& row, std::span<const int32_t> chunk,
                                   saguaro::model::ReadCtx& ctx) override;

    // THE shared step (SCHED-1): refused "not bound" (bind() refuses - see above).
    saguaro::model::Status decode(const saguaro::model::Step& step, saguaro::model::StepOut& out) override;

    // The family's declaration (the geometry the pack gave; qfn_spec.hpp).
    const Geometry& geometry() const;
    const saguaro::model::ModelSpec& spec() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace saguaro::model::qfn
