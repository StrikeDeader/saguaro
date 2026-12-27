// models/qfn/qfn_resident.hpp - the resident RAM mode's build after the load (the experts the GPU caches
// do not hold, copied into RAM; the rest read from the model files), moved word for word out of generate.cpp's main():
// saguaro-qfn and the model host build the same copy.
#pragma once

#include "qfn_engine.hpp"   // LoadState
#include "saguaro_qfn/mem/chunk_plan.hpp"

namespace saguaro::model::qfn {

class ResidentRam {
public:
    // The members are main()'s locals under their old names; `cp` holds the lend cap and the --prefill auto ceiling.
    ResidentRam(saguaro::model::qfn::LoadState& ls, strata::mem::ChunkPlanState& cp);
    int build();                 // nonzero: the engine cannot run (its line is printed), main()'s exit code
    std::function<void()> decide_split_ring;   // the split's streamed-ring override, once

private:
    strata::config::Options& o;
    const strata::core::ModelGeometry& g;
    strata::core::FileExpertSource& src;
    strata::core::ArenaExpertSource& arena_src;
    strata::core::ExpertSource* const& srcp;
    strata::core::ExpertCache& xcache;
    std::vector<std::unique_ptr<GpuStage>>& stages;
    const bool& multi_gpu;
    std::vector<int32_t>& host_res;
    int32_t* const& d_res;
    strata::core::PeerExperts& peer;
    std::unique_ptr<strata::core::RemoteExpertOpt>& remote_opt;
    std::array<strata::core::RemoteExperts, 3>& remote_experts;
    strata::core::SessionState& ss;
    std::vector<int64_t>& split_at;
    std::vector<std::pair<int32_t, int32_t>>& profile;
    std::vector<std::pair<int32_t, int32_t>>& profile_all;
    strata::kernels::PleTable& ple_table;
    const bool& pf_borrow;
    const uint64_t& kv_host_one_conv;
    std::string& err;
    strata::mem::ChunkPlanState& chunk_plan;
    int64_t& auto_ceiling;
    const int64_t& kAutoLendPct;
};

}  // namespace saguaro::model::qfn
