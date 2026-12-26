// models/ling/ling_host.hpp - the Ling family's registration and Model (ling_host.cu over ling::Model).
#pragma once

#include "saguaro/model/model.hpp"

#include <memory>

namespace saguaro::model::ling {

void register_ling();

// The engine behind the host's interface; a build without a GPU toolkit has none (bind() says so).
std::unique_ptr<Model> make_model(const ModelConfig& cfg);

}  // namespace saguaro::model::ling
