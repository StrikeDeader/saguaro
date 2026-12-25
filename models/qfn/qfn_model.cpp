// models/qfn/qfn_model.cpp - the QFN family's Model over today's engine (PLAN-p4-qfn-model-1 part 1).
// The seat's shape (qfn_model.hpp's header): the declaration is real (qfn_spec.hpp), the geometry reads
// from the pack's GGUF here as in describe(), and bind()/prefill()/decode() refuse by name until MU-6's
// routing unit extracts the engine's load + run loop from generate.cpp's main() - the named missing
// pieces are this file's refusal strings, one per call, each naming what fills it.
#include "qfn_model.hpp"

#include "qfn/qfn_spec.hpp"

#include <utility>

namespace saguaro::model::qfn {

struct QfnModel::Impl {
    explicit Impl(const saguaro::model::ModelConfig& cfg) : cfg(cfg) {
        std::string err;
        try {
            geom_ok = read_geometry(cfg.pack, geometry, err);
        } catch (const std::exception& e) {
            geom_ok = false;
            err = std::string("reading ") + cfg.pack + ": " + e.what();
        }
        geom_err = std::move(err);
        spec = geom_ok ? describe(geometry) : empty_spec();
    }

    saguaro::model::ModelConfig cfg;
    Geometry geometry;
    bool geom_ok = false;
    std::string geom_err;   // the pack could not be read (bind() fails on it as describe() lands the empty spec)
    saguaro::model::ModelSpec spec;
    const saguaro::mem::PlanResult* plan = nullptr;   // kept for MU-6's routing unit (nothing reads them yet)
    const saguaro::exec::Plan* exec = nullptr;
};

QfnModel::QfnModel(const saguaro::model::ModelConfig& cfg) : p_(std::make_unique<Impl>(cfg)) {}

QfnModel::~QfnModel() = default;

saguaro::model::Status QfnModel::bind(const saguaro::model::Model::BindInput& in) {
    // the plan/exec facts are kept for MU-6's routing unit (nothing reads them yet - the DS4 pattern)
    p_->plan = in.plan;
    p_->exec = in.exec;
    if (!p_->geom_ok) return saguaro::model::Status::fail(p_->geom_err);
    return saguaro::model::Status::fail(
        "qfn: the model host's bind needs the engine's host API - the load extractable from "
        "engines/qfn/src/program/generate.cpp's main() (geometry -> WeightTable::load -> the session "
        "carve -> the Verifier's init through CudaStep's window_init) - which MU-6's routing unit "
        "(PLAN-p4-qfn-model-1 part 2) extracts; until then the LegacyDriver path (serve/qfn_engine.py) "
        "serves QFN, as the plan says until the card gates pass (G1/G4/G3/GM/GS - the manager's)");
}

saguaro::model::Status QfnModel::prefill(const saguaro::model::SeqView& row, std::span<const int32_t> chunk,
                                         saguaro::model::ReadCtx& ctx) {
    (void) row;
    (void) chunk;
    (void) ctx;
    return saguaro::model::Status::fail(
        "qfn: prefill needs the bound engine - and behind it the runtime-owned conversations (the "
        "Store's PartViews over qfn_spec.hpp's eight parts mapped onto the engine's SessionState), the "
        "ReadPipeline's logits window and the drafter's registration (DRAFT-3): MU-6's routing unit "
        "(PLAN-p4-qfn-model-1 part 2)");
}

saguaro::model::Status QfnModel::decode(const saguaro::model::Step& step, saguaro::model::StepOut& out) {
    (void) step;
    (void) out;
    return saguaro::model::Status::fail(
        "qfn: decode needs the bound engine - the shared step over the runtime-owned conversations "
        "(SCHED-1): MU-6's routing unit (PLAN-p4-qfn-model-1 part 2)");
}

const Geometry& QfnModel::geometry() const { return p_->geometry; }

const saguaro::model::ModelSpec& QfnModel::spec() const { return p_->spec; }

}  // namespace saguaro::model::qfn
