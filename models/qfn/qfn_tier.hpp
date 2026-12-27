// models/qfn/qfn_tier.hpp - the adaptive expert tier: the VRAM cache follows the routing between
// windows, the PCIe share follows the CPU pool, the learned profile is saved.  Moved word for word out of generate.cpp's
// serve loop, so saguaro-qfn and the model host run one tier.
#pragma once

#include "qfn_engine.hpp"   // LoadState, GpuStage, Drive
#include "saguaro_qfn/core/on_device.hpp"
#include "saguaro_qfn/kernels/cpu/expert_layout.hpp"
#include "saguaro_qfn/platform/pcie_probe.hpp"   // PcieAuto

#include <atomic>
#include <cuda_runtime.h>

#include <functional>
#include <string>
#include <thread>

namespace saguaro::model::qfn {

bool pin_blobs_on();
cudaError_t adapt_copy_h2d(void* dst, const void* src, size_t bytes, cudaStream_t st);
int pin_blobs(std::vector<std::pair<uintptr_t, uintptr_t>> r, std::vector<void*>& live);
void unpin_blobs(std::vector<void*>& v);
int64_t res_check(const int32_t* d_res, const std::vector<int32_t>& host_res, std::vector<int32_t>& back, int64_t n_expert, int64_t window);
int64_t res_patch_pairs(const std::vector<int32_t>& idx, const std::vector<int32_t>& host_res, int32_t* pairs, size_t cap);
int32_t* res_pairs_alloc(size_t cap, const std::vector<int>& devs);

// The resident RAM mode and the adaptive tier.  A swap copies `in` (held in RAM) into the slot of `out` (held only
// by that slot).  Before the slot is overwritten, `out`'s bytes are copied back from it into an exchange buffer, so
// the CPU computes `out` from RAM while the swap is in flight; when the swap has landed, `commit_exchanges` moves
// them into `in`'s place in RAM.  The RAM copy then again holds exactly the experts no core slot does, and no swap
// reads the file.  Swaps that need no exchange (`out` in the lend region is held in RAM already; or `in` is not) go
// on as before; ones beyond the buffers' room wait for a later round.  Runs on the adaptive tier's thread while the
// GPU commits and drafts: the copies back are on its stream, and waited for before the refills are queued.
//
// With a layer split, `host_res` holds slot numbers of WHICHEVER cache owns the layer, so the copy back must read the
// owning card's cache on that card's stream: `locate(layer)` names them (cache, stream, device; -1 = CUDA0).  Reading
// a later stage's slot number out of CUDA0's cache copied another expert's bytes into RAM - the resident mode with a
// split then computed some experts from the wrong weights after the first adaptive swaps (garbage output).
struct SwapHome {
    strata::core::ExpertCache* cache;
    cudaStream_t stream;
    int dev;
};
template <class Swap, class Locate>
bool resident_stage_swaps(strata::core::FileExpertSource& src, const std::vector<int32_t>& host_res,
                          int64_t n_expert, std::vector<Swap>& swaps, Locate locate) {
    if (!src.complement_ready() || swaps.empty()) return true;
    struct Staged { int32_t layer, in, out; int64_t q; };
    std::vector<Staged> staged;
    std::vector<SwapHome> used;
    std::vector<Swap> kept;
    kept.reserve(swaps.size());
    for (const Swap& s : swaps) {
        if (!src.has_resident(s.layer, s.in) || src.has_resident(s.layer, s.out)) { kept.push_back(s); continue; }
        const int64_t q = (int64_t) staged.size();
        if (q >= src.exchange_capacity()) continue;
        const int32_t slot = host_res[(size_t) s.layer * (size_t) n_expert + (size_t) s.out];
        if (slot < 0) continue;
        const SwapHome home = locate(s.layer);
        const strata::core::OnDevice on(home.dev);
        if (const cudaError_t e = cudaMemcpyAsync(src.exchange_buffer(q, s.layer), home.cache->device_slot(slot),
                            (size_t) strata::kernels::cpu::expert_layout().blob_bytes(s.layer), cudaMemcpyDeviceToHost,
                            home.stream); e != cudaSuccess) {
            std::fprintf(stderr, "saguaro: copy back of layer %d slot %d (device %d) failed: %s\n", (int) s.layer,
                         (int) slot, home.dev, cudaGetErrorString(e));
            return false;
        }
        bool seen = false;
        for (const SwapHome& u : used) seen = seen || u.stream == home.stream;
        if (!seen) used.push_back(home);
        staged.push_back({s.layer, s.in, s.out, q});
        kept.push_back(s);
    }
    if (!staged.empty()) {
        for (const SwapHome& u : used) {
            const strata::core::OnDevice on(u.dev);
            if (const cudaError_t e = cudaStreamSynchronize(u.stream); e != cudaSuccess) {
                std::fprintf(stderr, "saguaro: copy back sync (device %d) failed: %s\n", u.dev, cudaGetErrorString(e));
                return false;
            }
        }
        for (const Staged& x : staged)
            if (!src.stage_exchange(x.layer, x.in, x.out, x.q)) {
                std::fprintf(stderr, "saguaro: stage_exchange refused layer %d in %d out %d\n", (int) x.layer,
                             (int) x.in, (int) x.out);
                return false;
            }
    }
    swaps.swap(kept);
    return true;
}

class AdaptTier {
public:
    // The members are main()'s locals under their old names; the ones by value are copied where main() copied them.
    AdaptTier(saguaro::model::qfn::LoadState& ls, strata::core::Verifier& v);
    ~AdaptTier();
    AdaptTier(const AdaptTier&) = delete;
    AdaptTier& operator=(const AdaptTier&) = delete;

    // What only the serve loop has (each may stay empty)
    std::function<void()> fold_skip_usage_fn;                       // Turbo skip: the picks left out count too
    std::function<void()> ram_upload_fn;                            // Turbo skip=ssd: the RAM tier's mirror follows
    std::function<bool(int64_t, int32_t)> helper_holds_fn;          // a helper GPU's cache holds the expert
    std::function<bool()> lent_landing;                             // slots lent to a prompt read are still being refilled
    std::function<void(int, int)> on_stage_share;                   // a split's stage takes a new PCIe share (of 256)
    std::function<void(std::vector<uint8_t>&)> async_resident;      // --adapt-async: experts of the round in flight
    std::function<void(int32_t layer, int32_t in, int32_t out)> swapped;   // a swap has landed: `out` is off the card
    std::function<void()> adapt_fence;                              // --pipeline-windows: windows are in flight

    bool init();                                  // the counts, the PCIe share, the refill stream, the overlap
    void init_evict_sync(bool serial_windows);    // the evictions before the next launch, SAGUARO_ADAPT_CHECKRES
    void pcie_auto_step(double& req_pcie_frac);
    cudaError_t res_upload();
    void apply_pending(bool wait);
    bool res_sync(bool check, std::string& e);
    bool adapt();
    void save_profile(const char* why);

    bool all_experts_resident = false;
    strata::platform::PcieAuto pcie_auto;
    std::vector<double> heat;
    Clock::time_point profile_saved_at;
    cudaStream_t adapt_stream = nullptr;
    // plan v0.3 P6: swaps in flight - (residency index, slot) admitted when adapt_ev has completed
    std::vector<std::pair<int32_t, int32_t>> pending;
    struct Move { int32_t layer, in, out; };
    std::vector<Move> moves;   // the pending swaps by expert, for `swapped`
    int pending_age = 0;   // the windows the pending swaps have waited (adapt_lag)
    std::vector<strata::core::reader_fence::AsyncHold> adapt_holds;   // the RAM copies the swaps in flight read
    std::vector<void*> pin_live;   // the swaps' locked arena pages (pin_blob), unlocked once they have landed
    cudaEvent_t adapt_ev = nullptr;
    strata::core::AdaptGate agate;
    bool aflipped = false;   // the pending swaps are in the tables and their copies may still be landing
    bool aov = false;
    int64_t aov_flips = 0;
    int64_t adapt_nswaps = 0;   // the blocking tier's swaps chosen, cumulative

private:
    cudaError_t res_put(int32_t* dst);
    void fold_skip_usage() { if (fold_skip_usage_fn) fold_skip_usage_fn(); }
    int ram_upload() { if (ram_upload_fn) ram_upload_fn(); return 0; }
    bool helper_holds(int64_t l, int32_t e) { return helper_holds_fn && helper_holds_fn(l, e); }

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
    strata::exec::SplitSearchState& split_search_state;
    Drive& drive;
    std::vector<std::pair<int32_t, int32_t>>& profile_loaded;
    const bool& grouped;
    strata::core::Verifier& ver;
    const int n_stages;
    static constexpr size_t kResPatchCap = 16384;
    bool res_checking = false;
    std::vector<int32_t> res_back;
    int64_t res_windows = 0, res_bad = 0, res_bad_windows = 0;
    int32_t* res_pairs = nullptr;
};

// The tier around the decode windows, in the serve loop's order: the last round's copies land (or with
// SAGUARO_ADAPT_OVERLAP are waited for a layer at a time inside the window), the window runs, the next round is chosen
// beside its commit.  One window at a time.
class TierLoop {
public:
    TierLoop(saguaro::model::qfn::LoadState& ls, strata::core::Verifier& v) : tier(ls, v), st_(ls) {}
    ~TierLoop() { (void) join(); }
    bool init();
    bool before_window(std::string& err);    // before a window: the tables are as it will read them
    void window_ran();                       // it has run
    void round();                            // no window is under way: a due round starts on its own thread
    std::string told();                      // the rounds and swaps since the last call
    bool join();                             // ... and has ended; false: a copy failed
    // Nothing of the tier moves on the cards any more: before a slot is given to something else.
    bool quiesce();
    void save_profile(const char* why);
    void profile_due();   // ... when --expert-profile-save-every minutes are over

    AdaptTier tier;

private:
    saguaro::model::qfn::LoadState& st_;
    std::thread thr_;
    bool ok_ = true;
    int64_t seen_ = 0, ran_ = 0;             // decode windows counted, and those since the last round()
    std::atomic<int64_t> rounds_{0}, swaps_{0};
    int64_t told_rounds_ = 0, told_swaps_ = 0;
    double pcie_frac_ = 0.0;
};

}  // namespace saguaro::model::qfn
