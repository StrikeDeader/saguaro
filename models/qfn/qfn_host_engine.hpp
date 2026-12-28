// models/qfn/qfn_host_engine.hpp - the engine behind HostEngine (GPU builds with SAGUARO_QFN_HOST=ON).
#pragma once

#include "qfn_host.hpp"

namespace saguaro::model::qfn {

std::unique_ptr<HostEngine> make_host_engine();

}  // namespace saguaro::model::qfn
