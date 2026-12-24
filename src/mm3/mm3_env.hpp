// src/mm3/mm3_env.hpp - maya-mm3's environment settings: SAGUARO_<name> (every engine's prefix), the only name read.
#pragma once

#include <cstdlib>
#include <string>

namespace mm3 {

inline const char* env(const char* name) {
    return std::getenv((std::string("SAGUARO_") + name).c_str());
}

}  // namespace mm3
