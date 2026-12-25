// include/saguaro_qfn/config/env.hpp - the map's M1 (config/): generate.cpp's anonymous-namespace read-once env helpers
// (the map's R05) moved verbatim out of engines/qfn/src/program/generate.cpp; src/config/env.cpp holds the
// definitions and the env reads - the map's C5: the reads ride the .cpp under src/, never this header.
//
// Each helper keeps its read-once static: the first call reads its env, and the call sites did not move, so every
// read happens at the same point as before the move (the report's M1 section carries the check).  One helper's
// branch is the backend's - elastic_slots_mode's SAGUARO_GPU_METAL arm - and the Metal build compiles the .cpp with
// SAGUARO_GPU_METAL=1 as it does every shared host source (metal/CMakeLists.txt's host list).
// CPU only: no model, no GPU - the getenv reads and the arithmetic are the whole of it.
#pragma once

#include <cstdint>   // int64_t / uint64_t (the signatures)

namespace strata::config {

bool host_vram_main_env();
int elastic_slots_mode();
bool elastic_give_env();
int64_t elastic_slots_env(const char* name, int64_t dflt);
bool elastic_idle_env();
double elastic_idle_seconds();
double elastic_idle_fast_seconds();
bool mtp_reserve_plan_env();
bool pipe_byield_nodrain_env();
bool ckpt_pool_env();
bool ckpt_threads_env();
int slot_grid_buckets_env();
uint64_t session_max_ckpt_count(int64_t prompt_cache, int64_t max_context);
bool slot_ckpt_move_env();
bool slot_copy_batchsync_env();

}  // namespace strata::config
