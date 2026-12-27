// models/qfn/qfn_host_engine.cpp - HostEngine over the engine's own load and its verify window (CudaStep): one chat,
// one card or a layer split (qfn_split.hpp), no draft.  What the serve loop does around a window and this does not: the adaptive expert tier, the
// elastic K/V, the prompt pipe, drafting, the batch slots.
#include "qfn_host_engine.hpp"

#include "qfn_engine.hpp"
#include "qfn_tier.hpp"
#include "qfn_split.hpp"
#include "qfn_read.hpp"
#include "qfn_resident.hpp"

#include "../../engines/qfn/src/conv/yarn.hpp"

#include "saguaro_qfn/core/capture_lock.hpp"
#include "saguaro_qfn/core/on_device.hpp"
#include "saguaro_qfn/core/session.hpp"
#include "saguaro_qfn/core/step_cuda.hpp"
#include "saguaro_qfn/core/verify.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>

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

    bool bind_state(std::span<const StatePart> parts, int seats, std::string& err) override {
        LoadState& st = engine_.state();
        std::vector<StateStage> stages;
        const int64_t first_end = st.stages.empty() ? st.g->n_layers : st.split_at[0];
        stages.push_back({st.primary_device, 0, first_end, &*st.ss});
        for (size_t i = 0; i < st.stages.size(); ++i)
            stages.push_back({st.stages[i]->dev, st.split_at[i], i + 1 < st.stages.size() ? st.split_at[i + 1] : st.g->n_layers,
                              &st.stages[i]->ss});
        if (!seats_.init(*st.g, stages, parts, seats, st.options->max_context, err)) return false;
        return read_init(err);
    }

    int64_t read_chunk() const override { return read_ ? read_->chunk() : 0; }
    bool reads_beside() const override { return read_ && read_->beside(); }
    Status read(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) override {
        return read_ ? read_->read(row, chunk, ctx) : Status::fail("qfn: prefill: not bound");
    }
    Status read_begin(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) override {
        if (!read_) return Status::fail("qfn: prefill: not bound");
        read_beside(true);
        const Status s = read_->begin(row, chunk, ctx);
        if (!s.ok) read_beside(false);
        return s;
    }
    bool read_landed() override { return !read_ || read_->landed(); }
    Status read_finish() override {
        if (!read_) return {};
        const Status s = read_->finish();
        read_beside(false);
        return s;
    }
    void set_stop_flag(const std::atomic<bool>* flag) override {
        stop_ = flag;
        if (read_) read_->stop = flag;
    }

    bool hold(const SeqView& row, int64_t end, int64_t total, RowState& out, std::string& err) override {
        if (!seats_.bind(row, out, err)) return false;
        LoadState& st = engine_.state();
        if (!st.yarn_rows) return true;
        // SAGUARO_YARN_ELASTIC: plain RoPE until the conversation is about to pass the trained context - a prompt that
        // long from its first token, a longer one or a reply that crosses it at where it stands
        const bool want = std::max(end, total) > st.yarn_thr;
        int32_t none = 0;
        int32_t& kv = row.mark != nullptr ? *row.mark : none;   // the level the stored cells are at
        if (row.pos == 0) {
            kv = want ? 1 : 0;
            seats_.set_level(out, kv);
        } else if (seats_.level(out) == 0 && kv == 1) {   // a restore point from before the move
            if (!seats_.turn_dead_key(out, strata::core::qsa_rope_yarn_spare_scale(), err)) return false;
            seats_.set_level(out, 1);
        } else if (seats_.level(out) == 0 && want && !seats_.pictures(out)) {
            const strata::conv::YarnState ys{*st.g, st.yarn_thr};
            const std::vector<strata::core::SessionState*> sx(out.stages.begin(), out.stages.end());
            const strata::core::QsaState* draft = draft_kv ? draft_kv(row, out) : nullptr;
            const std::string who = "conversation " + std::to_string(row.conv);
            if (!strata::conv::yarn_move(ys, sx, draft, row.pos, nullptr, who.c_str(), err)) return false;
            kv = 1;
            seats_.set_level(out, 1);
        }
        if (seats_.level(out) == 0) {
            if (long_rows_ && !seats_.any_long()) {
                strata::core::qsa_rope_yarn_trim();
                long_rows_ = false;
            }
            return true;
        }
        long_rows_ = true;
        const int64_t cells = std::min<int64_t>(st.options->max_context, std::max(end, row.pos) + 64);
        for (size_t k = 0; k < out.stages.size(); ++k) {
            const strata::core::SessionState& u = *out.stages[k];
            if (u.qsa_alloc <= 0) continue;
            const strata::core::OnDevice on(k == 0 ? st.primary_device : st.stages[k - 1]->dev);
            if (!strata::core::qsa_rope_yarn_fit(u.qsa_states[u.qsa_ord0], cells))
                return fail(err, "no VRAM for the YaRN RoPE rows (out of memory)");
        }
        return true;
    }

    void stand(const RowState& row, int64_t pos, std::span<const int32_t> tail) override { seats_.stand(row, pos, tail); }
    void busy(const RowState& row, bool on) override { seats_.busy(row, on); }

    // The drafter's K/V of a row (set by the drafter; it moves to YaRN with the conversation).
    std::function<const strata::core::QsaState*(const SeqView&, const RowState&)> draft_kv;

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

    // The prompt path (qfn_read.hpp), after the seats: its loans, its buffers, its hooks into the step and the tier.
    bool read_init(std::string& err) {
        LoadState& st = engine_.state();
        read_ = std::make_unique<ReadPath>(st);
        ResidentRam resident(st, read_->prompt.chunk_plan);
        resident.decide_split_ring = [this] { read_->prompt.decide_split_ring(); };
        if (const int rc = resident.build(); rc != 0)
            return fail(err, "the experts' copy in RAM could not be built (code " + std::to_string(rc) + ")" + (st.err.empty() ? "" : ": " + st.err));
        ReadPath& r = *read_;
        r.hold = [this](const SeqView& row, int64_t end, int64_t total, RowState& out, std::string& e) { return hold(row, end, total, out, e); };
        r.stand = [this](const RowState& row, int64_t pos, std::span<const int32_t> tail) { stand(row, pos, tail); };
        r.busy = [this](const RowState& row, bool on) { busy(row, on); };
        r.window = [this](const RowState& row, const int32_t* tokens, int n, int64_t pos, float* dst, bool on_device, std::string& e) {
            return row_window(row, tokens, n, pos, dst, on_device, e);
        };
        r.max_window = kHostWindow;
        r.land_steps = [this](std::string& e) { return land_steps(e); };
        r.quiet_experts = [this](std::string& e) { return !tier_ || tier_->quiesce() || fail(e, "an adaptive refill failed"); };
        r.res_upload = [this] {
            if (tier_) (void) tier_->tier.res_upload();
            else residency_upload();
        };
        if (tier_) tier_->tier.lent_landing = [this] { return read_ && read_->loan_out(); };
        r.stop = stop_;
        return r.init(err);
    }

    // The residency table as the host has it, to every card (AdaptTier::res_upload without the tier).
    void residency_upload() {
        LoadState& st = engine_.state();
        const size_t bytes = st.host_res.size() * sizeof(int32_t);
        (void) cudaMemcpy(st.d_res, st.host_res.data(), bytes, cudaMemcpyHostToDevice);
        (void) cudaStreamSynchronize(nullptr);
        for (auto& s : st.stages) {
            const strata::core::OnDevice on(s->dev);
            (void) cudaMemcpy(s->d_res, st.host_res.data(), bytes, cudaMemcpyHostToDevice);
            (void) cudaStreamSynchronize(nullptr);
        }
    }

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
    StateBinding seats_;
    bool long_rows_ = false;           // the YaRN rows hold memory
    std::unique_ptr<TierLoop> tier_;   // after the window it reads
    std::unique_ptr<ReadPath> read_;   // after what its hooks use
    const std::atomic<bool>* stop_ = nullptr;
    int64_t vocab_ = 0;
};

}  // namespace

std::unique_ptr<HostEngine> make_host_engine() { return std::make_unique<Engine>(); }

}  // namespace saguaro::model::qfn
