// models/qfn/qfn_split.hpp - the layer split's decode windows: the pool that serves every stage's verifier, the hand-offs
// between the cards and a later stage's verifier set-up.  Moved from generate.cpp, which uses it too.
#pragma once

#include "qfn_engine.hpp"

#include "saguaro_qfn/exec/stage_serve.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace saguaro::model::qfn {

/// Layer split: every verify stage shares one Drive (its counters, usage and failure flags); the GPU plan, the expert
/// cache and the PCIe share the pool uses for a layer are those of the stage that runs it.
struct SplitDrive {
    static constexpr int kMax = 8;
    Drive* base = nullptr;
    int n = 0;                                    ///< stages
    int64_t end[kMax] = {};                       ///< stage i runs the layers from end[i - 1] (0) below end[i]
    strata::core::GpuPlanSink* plan[kMax] = {};
    const uint8_t* cache_base[kMax] = {};
    const uint64_t* cache_slot_off[kMax] = {};
    int pcie_num[kMax] = {};
    Drive* own[kMax] = {};                        ///< SAGUARO_STAGE_SERVE: each stage's own Drive (null: the base, re-pointed)
};

void drive_pool_multi(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out, int64_t layer);
void drive_pool_split(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out, int64_t layer);
void drive_pool_stage(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out, int64_t layer);
void drive_fold(Drive& from, Drive& to);
void drive_sync(Drive& st, const Drive& base);

inline int pcie_num_of(double f) { return std::max(0, std::min(256, (int) (f * 256.0 + 0.5))); }

/// PLAN-bl36: can this card reach that one peer to peer (the DMTP split's tap copies need it)?
bool p2p_ok(int w, int r);
/// SAGUARO_P2P_HANDOFF: a hand-off buffer in the reader's VRAM, written over the peer link; null: the host path.
float* p2p_handoff(int w, int r, size_t bytes);

struct SplitHandoffs {
    std::vector<float*> hand;                     ///< per boundary, as the devices see it
    std::vector<uint32_t*> flag_h, flag_d;        ///< SAGUARO_SPLIT_OVERLAP: the ready words
};
/// One hand-off of `bytes` per boundary of `dev` (the stages' cards, in order).
bool split_handoffs(const std::vector<int>& dev, size_t bytes, bool p2p, bool overlap, SplitHandoffs& out);

/// Stage `st` (>= 1): its verifier's init (after set_stage) and its lines of `d`.
bool split_stage_init(int st, GpuStage& gs, const strata::core::ModelGeometry& g, const std::vector<int32_t>& host_res,
                      const uint8_t* blob, strata::core::RemoteExpertOpt* remote, bool batch, size_t graph_limit, int max_t,
                      SplitDrive& d, std::string& err);

/// SAGUARO_STAGE_SERVE: a thread a stage serves its windows' doorbells, on the cores of its card's node.
struct StageServing {
    strata::exec::StagePools<Drive> pools;
    std::vector<std::unique_ptr<strata::exec::StageServe<Drive>>> sv;   ///< one a stage; empty: off
};
struct StageServeInput {
    int n = 0;                 ///< stages
    int pars = 1;              ///< verifiers a stage (--pipeline-windows: 2)
    bool split_only = false;   ///< =split: a stage working alone keeps to its own pool too
    std::function<strata::core::Verifier&(int stage, int par)> ver;
    SplitDrive* split[2] = {};
};
/// Starts the threads and hands each stage's run() and pipelined windows to its own (Linux; elsewhere nothing).
void start_stage_serving(StageServing& s, const StageServeInput& in, const strata::config::Options& o, int64_t n_expert,
                         strata::kernels::cpu::ExpertPool& pool);

}  // namespace saguaro::model::qfn
