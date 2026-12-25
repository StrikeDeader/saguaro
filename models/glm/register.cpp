// models/glm/register.cpp - the GLM-5.3-Flash family's registration (ARCH 3: "models/<family>/
// register.cpp"; PLAN-p7-glm-port-1 unit 1). The family registers with its describe() and factory;
// nothing in the engine path calls the registry yet - the old path (generate.cpp's loops, LegacyDriver
// for the other engines) stays the default until the row's later units and the card gates (the plan's
// "behind the existing engine path").
#include "saguaro/model/model.hpp"

#include "glm/glm_runtime.hpp"
#include "glm/glm_spec.hpp"

namespace {

saguaro::model::ModelSpec describe_glm(const saguaro::model::ModelConfig& cfg) {
    // The spec from the pack's GGUF header geometry (models/glm/glm_spec.hpp). The pack's sizing - the
    // experts' and the weights' bytes from the tensors, the rings' from the engine's layout - is the later
    // unit's --describe/--plan; until then the unsized fields carry 0 and describe() says so in the JSON.
    std::string err;
    // describe() is total (ARCH 3: pure, no failure path of its own): a pack that will not read declares
    // the family's shape with zeros (the empty geometry); the err is the CLI's (the later unit) to name.
    saguaro::model::glm::Geometry g = saguaro::model::glm::geometry_from_gguf(cfg.pack, err);
    (void) err;
    return saguaro::model::glm::describe(g);
}

std::unique_ptr<saguaro::model::Model> factory_glm(const saguaro::model::ModelConfig& cfg) {
    return std::make_unique<saguaro::model::glm::GlmModel>(cfg);
}

// The registrar runs at binary start (the object is linked into the GLM engine binary, maya, by the root
// CMakeLists).
const struct Registrar {
    Registrar() { saguaro::model::register_family("glm", &describe_glm, &factory_glm); }
} registrar;

}  // namespace