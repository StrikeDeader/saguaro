// runtime/experts/src/cpu_lane.cpp - see saguaro/experts/cpu_lane.hpp.
#include "saguaro/experts/cpu_lane.hpp"

namespace saguaro::experts {

bool plan_layer(const int32_t* ids, int64_t n_tok, int64_t k, int64_t n_expert, const std::function<int32_t(int32_t)>& slot_of,
                const std::function<bool(int32_t)>& can_upload, const LaneShare& share, LayerPlan& out) {
    out = LayerPlan{};
    const int64_t n = n_tok * k;
    for (int64_t i = 0; i < n; ++i)
        if (ids[i] < 0 || ids[i] >= n_expert) return false;
    std::vector<RoutedExpert> seen;   // in routing order
    for (int64_t i = 0; i < n; ++i) {
        const int32_t* row = ids + i / k * k;
        if (std::find(row, ids + i, ids[i]) != ids + i) { out.zero.push_back((int32_t) i); continue; }
        auto it = std::find_if(seen.begin(), seen.end(), [&](const RoutedExpert& r) { return r.expert == ids[i]; });
        if (it == seen.end()) {
            seen.emplace_back();
            it = seen.end() - 1;
            it->expert = ids[i];
            it->slot = slot_of(ids[i]);
        }
        it->entries.push_back((int32_t) i);
    }
    int misses = 0;
    for (const RoutedExpert& r : seen) misses += r.slot < 0;
    const int fixed = misses * share.fixed_256 >> 8;
    const int m = std::min(share.model != nullptr ? share.model->pick(misses, fixed) : fixed, share.max_upload);
    // the last m misses in routing order go to the card, as in QFN
    int miss = 0;
    for (RoutedExpert& r : seen) {
        if (r.slot >= 0) out.hits.push_back(std::move(r));
        else if (miss++ >= misses - m && can_upload(r.expert)) out.upload.push_back(std::move(r));
        else out.cpu.push_back(std::move(r));
    }
    return true;
}

RowSplit::RowSplit(int jobs, int rows, int unit, std::vector<int> node_threads) : jobs_(std::max(jobs, 0)), unit_(std::max(unit, 1)) {
    node_threads.erase(std::remove_if(node_threads.begin(), node_threads.end(), [](int t) { return t <= 0; }), node_threads.end());
    if (node_threads.empty()) node_threads.push_back(1);
    const int64_t n = (int64_t) node_threads.size(), groups = (rows + unit_ - 1) / unit_;
    for (int64_t i = 0; i < n; ++i) {
        Part p;
        p.r0 = (int) std::min<int64_t>(rows, groups * i / n * unit_);
        p.r1 = (int) std::min<int64_t>(rows, groups * (i + 1) / n * unit_);
        const int64_t mine = (int64_t) ((p.r1 - p.r0 + unit_ - 1) / unit_) * jobs_;
        p.tasks = (int) std::min<int64_t>(3 * (int64_t) node_threads[(size_t) i], mine);
        part_.push_back(p);
    }
}

}  // namespace saguaro::experts
