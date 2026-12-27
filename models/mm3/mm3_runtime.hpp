// models/mm3/mm3_runtime.hpp - MiniMax-M3.1-Flash on the model host: today's engine (src/mm3) as a Model whose
// conversations are the host's memory (Options::host_kv).  saguaro-mm3 stays the default until the card gates.
#pragma once

#include "saguaro/model/model.hpp"

#include <memory>

namespace saguaro::model::mm3 {

ModelSpec describe_family(const ModelConfig& cfg);
std::unique_ptr<Model> make_model(const ModelConfig& cfg);
void register_mm3();

}  // namespace saguaro::model::mm3
