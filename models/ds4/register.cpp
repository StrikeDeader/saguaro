// models/ds4/register.cpp - the DS4 family's registration (ARCH 3: "models/<family>/register.cpp";
// PLAN-p7-ds4-port-1 unit 1). The family registers with its describe() and factory; nothing in the
// engine path calls the registry yet - the old path (ds4_main.cpp's loops) stays the default until
// units 2-3 and the card gates (the plan's "behind the existing engine path").
#include "saguaro/model/model.hpp"

#include "ds4/ds4_runtime.hpp"
#include "ds4/ds4_spec.hpp"

namespace {

saguaro::model::ModelSpec describe_ds4(const saguaro::model::ModelConfig& cfg) {
    // The spec from the pack's text geometry (models/ds4/ds4_spec.hpp). The pack's sizing - the
    // experts' and the weights' bytes from the tensors, the rings' from the engine's layout - is unit
    // 2's --describe/--plan; until then the unsized fields carry 0 and describe() says so in the JSON.
    std::string err;
    saguaro::model::ds4::Geometry g = saguaro::model::ds4::geometry_from_ds4_txt(cfg.pack, err);
    if (!err.empty()) {
        // describe() is total (ARCH 3: pure, no failure path of its own): the empty geometry declares
        // the shape with zeros; the CLI (unit 2) names the err.
    }
    return saguaro::model::ds4::describe(g);
}

std::unique_ptr<saguaro::model::Model> factory_ds4(const saguaro::model::ModelConfig& cfg) {
    return std::make_unique<saguaro::model::ds4::Ds4Model>(cfg);
}

// The registrar runs at binary start (the object is linked into maya-ds4 by the root CMakeLists).
const struct Registrar {
    Registrar() { saguaro::model::register_family("ds4", &describe_ds4, &factory_ds4); }
} registrar;

}  // namespace