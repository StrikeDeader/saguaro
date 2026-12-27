// models/qfn/qfn_host_engine.cpp - HostEngine over the engine's own load and its verify window (CudaStep): one chat,
// one card or a layer split (qfn_split.hpp), no draft.  What the serve loop does around a window and this does not: the adaptive expert tier, the
// elastic K/V, the prompt pipe, drafting, the batch slots.
#include "qfn_host_engine.hpp"

#include "qfn_engine.hpp"
#include "qfn_tier.hpp"
#include "qfn_split.hpp"

#include "saguaro_qfn/core/capture_lock.hpp"
#include "saguaro_qfn/core/session.hpp"
#include "saguaro_qfn/core/step_cuda.hpp"
#include "saguaro_qfn/core/verify.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace saguaro::model::qfn {

namespace {

class Engine final : public HostEngine {
public:
    bool load(const std::vector<std::string>& args, std::string& err) override {
        args_ = args;   // the load may keep pointers into argv
        for (std::string& a : args_) argv_.push_back(a.data());
        argv_.push_back(nullptr);
        const int rc = engine_.load((int) args_.size(), argv_.data());
        LoadState& st = engine_.state();
        if (rc != 0 || !st.loaded) {
            err = "the engine's load stopped (code " + std::to_string(rc) + ")" + (st.err.empty() ? "" : ": " + st.err) +
                  "; its own line is above";
            return false;
        }
        if (st.thits->d_res == nullptr) return fail(err, "the load gave no device residency table (--expert-profile, --expert-cache)");
        // the window as main()'s --spec loop sets it up
        strata::core::VerifyHits vh;
        vh.d_res = st.thits->d_res;
        vh.h_res = st.host_res.empty() ? nullptr : st.host_res.data();
        vh.cache_base = st.thits->cache_base;
        vh.blob = st.thits->blob;
        vh.slot_off = st.xcache->slot_offsets();
        vh.n_slots = st.xcache->slots();
        if (!st.stages.empty() && !split_windows(err)) return false;
        strata::core::CudaStep::Bind b;
        b.ver = &ver_;
        b.wt = &*st.wt;
        b.g = &*st.g;
        b.hits = &vh;
        b.head = st.native_head->loaded() ? &*st.native_head : nullptr;
        b.pool = st.stages.empty() ? &drive_pool_multi : &drive_pool_split;
        b.pool_user = st.stages.empty() ? (void*) &*st.drive : (void*) &split_;
        step_.bind(b);
        const bool ok = step_.window_init(nullptr, *st.g, *st.ss, kHostWindow, st.options->max_context, &vocab_, err);
        b.hits = nullptr;   // (read by the init alone)
        step_.bind(b);
        if (!ok) return false;
        strata::kernels::SamplerParams greedy;
        greedy.greedy = true;
        ver_.set_sampling(greedy);
        const strata::config::Options& o = *st.options;
        for (size_t i = 0; i <= st.stages.size(); ++i) {
            strata::core::Verifier& v = stage_ver(i);
            v.set_split(o.spec_split);
            v.set_pcie_mode(o.pcie_mode == "dma" ? 0 : o.pcie_mode == "direct" ? 1 : 2);
            split_.plan[i] = v.plan_sink();
        }
        st.drive->d.plan = ver_.plan_sink();
        st.drive->d.pcie_num = std::clamp((int) (o.pcie_frac * 256.0 + 0.5), 0, 256);
        if (host_experts_on()) {
            if (st.host_res.empty()) return fail(err, "the adaptive expert tier needs the residency table (--expert-profile)");
            tier_ = std::make_unique<TierLoop>(st, ver_);
            if (!tier_->init()) return fail(err, "the adaptive expert tier could not start");
            std::fprintf(stderr, "[host] SAGUARO_QFN_HOST_EXPERTS=1: %lld of %lld experts on the card, the rest %s; every %d windows up "
                                 "to %d of them change places, the CPU lane computes what the link is too slow for (PCIe share %s)\n",
                         (long long) std::count_if(st.host_res.begin(), st.host_res.end(), [](int32_t s) { return s >= 0; }),
                         (long long) st.host_res.size(), st.srcp == &*st.arena_src ? "in RAM" : "in the model file",
                         o.adapt_every, o.adapt_swaps, o.pcie_frac_auto ? "automatic" : "fixed");
        }
        return reset(err);
    }

    int64_t vocab() const override { return vocab_; }
    int max_window() const override { return kHostWindow; }

    bool reset(std::string& err) override {
        LoadState& st = engine_.state();
        strata::core::session_zero(*st.ss, *st.g, nullptr, nullptr);
        bool ok = strata::core::device_sync() == cudaSuccess;
        for (auto& s : st.stages) {
            const strata::core::OnDevice on(s->dev);
            strata::core::session_zero(s->ss, *st.g, nullptr, nullptr);
            ok = strata::core::device_sync() == cudaSuccess && ok;
        }
        return ok || fail(err, "the session could not be cleared");
    }

    bool window(const int32_t* tokens, int n, int64_t pos0, std::string& err) override {
        strata::core::ExpertDispatch& d = engine_.state().drive->d;
        d.layers = 0;
        d.experts = 0;
        d.failed = false;
        int32_t picks[kHostWindow] = {};
        if (tier_ && !tier_->before_window(err)) return false;
        // (head false: the logits are in the window either way, the host samples)
        if (!step_.window_run(nullptr, n, tokens, pos0, false, picks, err)) return false;
        if (d.failed) return fail(err, d.fail != nullptr ? d.fail : "the expert pool failed");
        if (tier_) tier_->window_ran();
        if (ver_.nonfinite_row() >= 0) return fail(err, "non-finite logits (#879)");
        if (tier_) tier_->round();
        return step_.window_commit(nullptr, n, err);
    }

    bool logits(int t, float* dst, bool on_device, std::string& err) override {
        if (!on_device) return step_.window_copy_logits(nullptr, t, dst) || fail(err, "the logits could not be copied");
        const float* src = ver_.device_logits(t);
        return (src != nullptr && cudaMemcpy(dst, src, (size_t) vocab_ * sizeof(float), cudaMemcpyDeviceToDevice) == cudaSuccess &&
                cudaStreamSynchronize(nullptr) == cudaSuccess) ||   // (a card-to-card copy returns before it lands)
               fail(err, "the logits could not be copied on the card");
    }

    ~Engine() override {
        if (tier_) tier_->save_profile("exit");
    }

private:
    strata::core::Verifier& stage_ver(size_t i) { return i == 0 ? ver_ : engine_.state().stages[i - 1]->ver; }

    // The later stages' windows and the hand-offs, as main() sets them up; the first stage's init follows.
    bool split_windows(std::string& err) {
        LoadState& st = engine_.state();
        const int n = (int) st.stages.size() + 1;
        std::vector<int> dev(1, st.primary_device);
        for (const auto& s : st.stages) dev.push_back(s->dev);
        const char* p2p = std::getenv("SAGUARO_P2P_HANDOFF");
        const size_t bytes = (size_t) strata::kernels::kVerifyMaxT * (size_t) strata::core::Verifier::handoff_floats(*st.g) * sizeof(float);
        if (!split_handoffs(dev, bytes, p2p != nullptr && std::atoi(p2p) != 0, false, handoffs_))
            return fail(err, "the layer split's hand-off could not be allocated");
        split_.base = &*st.drive;
        split_.n = n;
        const std::vector<float*>& hand = handoffs_.hand;
        for (int i = 0; i < n; ++i) {
            const bool last = i + 1 == n;
            stage_ver(i).set_stage(i == 0 ? 0 : st.split_at[(size_t) i - 1], last ? -1 : st.split_at[(size_t) i],
                                   i == 0 ? nullptr : hand[(size_t) i - 1], last ? nullptr : hand[(size_t) i]);
            split_.end[i] = last ? st.g->n_layers : st.split_at[(size_t) i];
        }
        split_.cache_base[0] = st.drive->d.cache_base;
        split_.cache_slot_off[0] = st.drive->d.cache_slot_off;
        split_.pcie_num[0] = pcie_num_of(st.options->pcie_frac);
        for (int i = 1; i < n; ++i)
            if (!split_stage_init(i, *st.stages[(size_t) i - 1], *st.g, st.host_res, st.thits->blob, st.remote_opt.get(), false, 0,
                                  kHostWindow, split_, err))
                return false;
        for (int i = 0; i + 1 < n; ++i) stage_ver(i).set_next(&stage_ver(i + 1), &split_);
        return true;
    }

    static bool fail(std::string& err, const std::string& why) {
        err = why;
        return false;
    }

    std::vector<std::string> args_;
    std::vector<char*> argv_;
    QfnEngine engine_;               // before the window: torn down after it, as in main()
    strata::core::Verifier ver_;     // the first stage's; a later one's is GpuStage::ver
    SplitDrive split_;
    SplitHandoffs handoffs_;
    strata::core::CudaStep step_;
    std::unique_ptr<TierLoop> tier_;   // after the window it reads
    int64_t vocab_ = 0;
};

}  // namespace

std::unique_ptr<HostEngine> make_host_engine() { return std::make_unique<Engine>(); }

}  // namespace saguaro::model::qfn
