// models/qfn/register.cpp - the QFN family's registration (ARCH 3: "models/<family>/register.cpp";
// PLAN-p4-qfn-model-1 part 1): the family's describe() and factory in the registry, through the
// explicit register_qfn() call the host's entry makes (app/model_host/main.cpp - the NemoChonk /
// Glimmer pattern: a static library's self-registering object is dropped by the linker unless
// something references it).  Nothing in the engine path calls the registry: the LegacyDriver path
// (serve/qfn_engine.py over the saguaro-qfn binary) stays the default until MU-6's routing unit and
// the card gates (PLAN-p4-qfn-model-1; QfnModel's bind() refuses by name until then).
#include "saguaro/model/model.hpp"

#include "qfn/qfn_model.hpp"
#include "qfn/qfn_spec.hpp"

namespace saguaro::model::qfn {

void register_qfn() { saguaro::model::register_family(kFamily, &describe_config, &make_model); }

std::unique_ptr<saguaro::model::Model> make_model(const saguaro::model::ModelConfig& cfg) {
    return std::make_unique<QfnModel>(cfg);
}

}  // namespace saguaro::model::qfn
