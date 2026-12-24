// include/saguaro/platform/saguaro_env.hpp - a setting by its short name: saguaro_env("DS4_READ_HELP") reads
// SAGUARO_DS4_READ_HELP, and only that (no bare DS4_* / HY4_* fallback). Header only.
#pragma once

#include <cstdlib>
#include <string>

namespace maya::platform {

inline const char* saguaro_env(const char* name) {
    return std::getenv((std::string("SAGUARO_") + name).c_str());
}

}  // namespace maya::platform
