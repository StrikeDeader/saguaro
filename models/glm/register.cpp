// models/glm/register.cpp - the GLM-5.3-Flash family in the registry.
#include "glm/glm_model.hpp"
#include "glm/glm_pack.hpp"

namespace saguaro::model::glm {

std::unique_ptr<Model> make_model(const ModelConfig& cfg) { return std::make_unique<GlmModel>(cfg); }

void register_glm() { register_family("glm", &describe_config, &make_model); }

}  // namespace saguaro::model::glm
