// models/ds4/ds4_model_host.hpp - the DS4 family's entry for the model host (register.cpp).
#pragma once

#include "saguaro/model/model.hpp"

#include <memory>

namespace saguaro::model::ds4 {

std::unique_ptr<Model> make_model(const ModelConfig& cfg);
void register_ds4();

}  // namespace saguaro::model::ds4
