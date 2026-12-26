// models/mm3/register.cpp - the family in the host's registry (called by app/model_host/main.cpp).
#include "mm3/mm3_runtime.hpp"
#include "mm3/mm3_spec.hpp"

namespace saguaro::model::mm3 {

ModelSpec describe_family(const ModelConfig& cfg) { return describe_config(cfg); }
void register_mm3() { register_family(kFamily, &describe_family, &make_model); }

}  // namespace saguaro::model::mm3
