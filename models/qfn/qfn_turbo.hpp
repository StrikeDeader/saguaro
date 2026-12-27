// models/qfn/qfn_turbo.hpp - Turbo's tables on the cards: the RAM tier's mirror (skip=ssd), the skipped picks'
// usage, the per-request counters.  Moved word for word out of generate.cpp's main(); saguaro-qfn and the model host share it.
#pragma once

#include "qfn_engine.hpp"   // LoadState, GpuStage, Drive
#include "saguaro_qfn/core/verify.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <vector>

namespace saguaro::model::qfn {

class TurboState {
public:
    TurboState(LoadState& st, strata::core::Verifier& v);

    // Before init(): which experts are in RAM (null: no such fact, or all of them) and a count that moves with them.
    std::function<bool(int64_t layer, int64_t expert)> in_ram;
    std::function<int64_t()> ram_version;
    bool all_in_ram = false;
    bool ram_moves = false;   // the RAM set changes by itself (SAGUARO_RAM_ADAPT, a store that gives way)

    void init(strata::core::VerifyHits& vh);         // before the windows' init: `vh` and every stage get the tables
    cudaError_t ram_upload();                        // between windows: the mirror follows the RAM set
    void fold_skip_usage();                          // into the tier's usage
    void take(int bucket, unsigned long long* out);  // [picks, dropped, skipped] since the last take
    void set_skip(int slot, bool on);                // the slots that route with skip (fold_skip_usage reads the count)

private:
    static constexpr size_t kTurboStatsN = 16 * 3;
    strata::config::Options& o;
    const strata::core::ModelGeometry& g;
    strata::core::FileExpertSource& src;
    std::vector<std::unique_ptr<GpuStage>>& stages;
    std::vector<int32_t>& host_res;
    Drive& drive;
    strata::core::Verifier& ver;
    std::vector<int32_t> host_ram;
    int32_t* d_ram = nullptr;
    float* d_skip_usage = nullptr;
    unsigned long long* d_turbo_stats = nullptr;
    int64_t ram_ver = -1;
    bool ram_mirror_said = false;
    std::vector<char> skip_live;
};

}  // namespace saguaro::model::qfn
