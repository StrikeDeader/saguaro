// engines/qfn/src/program/load_helpers.hpp - the helpers QfnEngine::load() (models/qfn/qfn_engine.cpp) shares with
// generate.cpp's main(): a library file, so a program without generate.cpp can link the load.
#pragma once

#include "saguaro_qfn/config/options.hpp"
#include "saguaro_qfn/core/geometry.hpp"
#include "saguaro_qfn/core/load_plan.hpp"
#include "saguaro_qfn/core/recorded_facts.hpp"
#include "saguaro/platform/lock.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::program::load {
void usage();
bool under_wddm();
std::string vram_free_note();
const char* backend_mem_word();
std::string backend_device_name(int dev);
bool engine_lock_ops(saguaro::platform::LockOps& ops);
void mem_mark(const char* where);
void rss_probe(const char* where);
void drive_pool(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd, int64_t k,
                float* out);
#if !defined(SAGUARO_GPU_METAL)
std::vector<saguaro::mem::DeviceFact> probe_card_facts(const std::vector<int>& devices);
#endif
#if defined(__linux__)
uint64_t probe_ttm_pinned_limit();
#endif
void probe_host_facts(saguaro::mem::MachineFacts& facts);
#if defined(SAGUARO_GPU_METAL)
bool probe_metal_facts(saguaro::mem::MachineFacts& facts);
#endif
bool probe_recorded_facts(strata::core::RecordedFacts& rf, std::string& err);
saguaro::mem::PlanConfig plan_config_of(const strata::config::Options& o);
saguaro::mem::ModelDemand plan_demand(const strata::core::ModelGeometry& g, const strata::config::Options& o,
                                      uint64_t weights_must, uint64_t expert_bytes);
}  // namespace strata::program::load
