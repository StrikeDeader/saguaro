// src/ds4/ds4_startup.hpp - the start-up defaults of the DS4 engine, for every program that loads it (ds4_main.cpp, the
// model host). In this order; a setting the user made always stays.
#pragma once

#include "ds4_model.hpp"

namespace maya::ds4 {

/// Before any CUDA call and any thread where the program can: module loading, the NUMA task policy (threads inherit
/// it), cuBLAS's workspace, Windows' timer.
void startup_env();
/// The pack's own expert profile, and the shipped one to read while the pack has none.
void startup_profile(Options& o, const char* argv0);
/// The per-architecture defaults (ds4_arch_defaults.hpp) of the visible cards; before Model::load reads a switch.
void startup_arch_defaults();
/// DS4_MODULE_WARM's room for kernels still loaded later, on top of o.reserve_mib.
void startup_reserve(Options& o);

}  // namespace maya::ds4
