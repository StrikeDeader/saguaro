// models/qfn/qfn_host_engine.cpp - HostEngine over the engine's own load: the conversations' seats
// (qfn_state.hpp), the batch windows over one card or a layer split (qfn_step.hpp, qfn_split.hpp), the adaptive expert
// tier around them (qfn_tier.hpp).
#include "qfn_host_engine.hpp"
#include "card_room.hpp"

#include "qfn_engine.hpp"
#include "qfn_tier.hpp"
#include "qfn_split.hpp"
#include "qfn_draft.hpp"
#include "qfn_expert_host.hpp"
#include "qfn_turbo.hpp"
#include "qfn_step.hpp"
#include "qfn_read.hpp"
#include "qfn_resident.hpp"

#include "../../engines/qfn/src/conv/yarn.hpp"

#include "saguaro_qfn/core/capture_lock.hpp"
#include "saguaro_qfn/core/on_device.hpp"
#include "saguaro_qfn/core/async_log.hpp"
#include "saguaro_qfn/core/progress.hpp"
#include "saguaro_qfn/obs/batch_stall.hpp"
#include "saguaro_qfn/core/session.hpp"
#include "saguaro_qfn/core/verify.hpp"
#include "saguaro_qfn/core/vram_policy.hpp"
#include "saguaro_qfn/kernels/mrope.hpp"
#include "saguaro_qfn/exec/stage_serve.hpp"   // spin_pause
#include "saguaro_qfn/program/batch_read.hpp"
#include "saguaro_qfn/program/window_plan.hpp"
#include "saguaro_qfn/turbo/registry.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>

namespace saguaro::model::qfn {

namespace {

class Engine final : public HostEngine {
public:
    bool load(const std::vector<std::string>& args, int chats, std::string& err) override {
        const strata::core::OnDevice on_main(main_);
        args_ = args;   // the load may keep pointers into argv
        for (std::string& a : args_) argv_.push_back(a.data());
        argv_.push_back(nullptr);
        experts_ = std::make_unique<ExpertHost>(engine_.state());
        experts_->before_load(expert_plan_);
        engine_.state().host_seats = std::max(1, chats) + 1;   // (as bind_state's)
        const int rc = engine_.load((int) args_.size(), argv_.data());
        LoadState& st = engine_.state();
        if (rc == 0 && st.loaded) room_note("after the load");
        if (rc != 0 || !st.loaded) {
            err = "the engine's load stopped (code " + std::to_string(rc) + ")" + (st.err.empty() ? "" : ": " + st.err) +
                  "; its own line is above";
            return false;
        }
        if (st.thits->d_res == nullptr) return fail(err, "the load gave no device residency table (--expert-profile, --expert-cache)");
        if (st.options->vision) strata::kernels::slot_rope_enable(true);   // before any batch graph is captured
        // the window as main()'s --spec loop sets it up
        strata::core::VerifyHits vh;
        vh.d_res = st.thits->d_res;
        vh.h_res = st.host_res.empty() ? nullptr : st.host_res.data();
        vh.cache_base = st.thits->cache_base;
        vh.blob = st.thits->blob;
        vh.slot_off = st.xcache->slot_offsets();
        vh.n_slots = st.xcache->slots();
        turbo_ = std::make_unique<TurboState>(st, ver_);
        if (SharedExperts* sx = experts_->shared()) {
            turbo_->all_in_ram = sx->whole();
            if (!sx->whole()) {
                turbo_->in_ram = [sx](int64_t l, int64_t e) { return sx->store().tier(l, e) == experts::Tier::Ram; };
                turbo_->ram_version = [this] { return experts_->ram_moves(); };
                turbo_->ram_moves = true;
            }
        }
        turbo_->init(vh);   // (before the later stages' windows, which take its tables)
        chats_ = std::max(1, chats);
        st.options->batch = chats_;   // (answers may run beside a read)
        if (!st.stages.empty() && !split_windows(err)) return false;
        {
            const strata::core::OnDevice on(st.primary_device);
            ver_.set_batch_graph_limit(graph_layouts());
            if (!ver_.init(*st.wt, *st.g, *st.ss, vh, st.native_head->loaded() ? &*st.native_head : nullptr, kWindowRows, err)) return false;
        }
        vocab_ = ver_.vocab();
        strata::kernels::SamplerParams greedy;   // (the host samples)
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
            tier_->tier.fold_skip_usage_fn = [this] { turbo_->fold_skip_usage(); };
            tier_->tier.ram_upload_fn = [this] { (void) turbo_->ram_upload(); };
            tier_->tier.swapped = [this](int32_t layer, int32_t in, int32_t out) { experts_->swapped(layer, in, out); };
            if (!tier_->init()) return fail(err, "the adaptive expert tier could not start");
            std::fprintf(stderr, "[host] SAGUARO_QFN_HOST_EXPERTS=1: %lld of %lld experts on the card, the rest %s; every %d windows up "
                                 "to %d of them change places, the CPU lane computes what the link is too slow for (PCIe share %s)\n",
                         (long long) std::count_if(st.host_res.begin(), st.host_res.end(), [](int32_t s) { return s >= 0; }),
                         (long long) st.host_res.size(), st.srcp == &*st.arena_src || (experts_->shared() && experts_->shared()->whole()) ? "in RAM" : "in RAM or on the drive",
                         o.adapt_every, o.adapt_swaps, o.pcie_frac_auto ? "automatic" : "fixed");
        }
        stage_serve();
        return true;
    }

    bool bind_state(std::span<const StatePart> parts, int seats, std::string& err) override {
        const strata::core::OnDevice on_main(main_);
        LoadState& st = engine_.state();
        std::vector<StateStage> stages;
        const int64_t first_end = st.stages.empty() ? st.g->n_layers : st.split_at[0];
        stages.push_back({st.primary_device, 0, first_end, &*st.ss});
        for (size_t i = 0; i < st.stages.size(); ++i)
            stages.push_back({st.stages[i]->dev, st.split_at[i], i + 1 < st.stages.size() ? st.split_at[i + 1] : st.g->n_layers,
                              &st.stages[i]->ss});
        room_note("before the chats' seats");
        if (!seats_.init(*st.g, stages, parts, seats, st.options->max_context, err)) return false;
#if defined(SAGUARO_USE_HIP) || defined(SAGUARO_HIP_GFX906)
        seats_.grows = [this] { (void) pipe_.drain(); };   // (a map and its zero fill go behind the steps' commands on AMD)
#endif
        StepPipe::Setup s;
        for (size_t i = 0; i <= st.stages.size(); ++i) s.stages.push_back(&stage_ver(i));
        s.state = &seats_;
        s.hold = [this](const SeqView& row, int64_t end, RowState& out, std::string& e) { return hold(row, end, 0, out, e); };
        s.stand = [this](const RowState& row, int64_t pos, std::span<const int32_t> tail) { stand(row, pos, tail); };
        s.turbo = [this](const SeqView& v, RowState& at) {
            const strata::turbo::Turbo t{std::clamp(v.turbo_drop, 0, 9), v.turbo_skip};
            const int drop = strata::turbo::turbo_drop_of(t), skip = strata::turbo::turbo_skip_of(t);
            for (strata::core::SessionState* u : at.stages) u->turbo_drop = drop, u->turbo_skip = skip;
            turbo_->set_skip(at.seat, skip != 0);
            if (skip != 0) (void) turbo_->ram_upload();   // the slot's rows may route with skip=ssd: the mirror first
        };
        s.drive = &*st.drive;
        s.split = st.stages.empty() ? nullptr : &split_;
        s.serving = &serving_;
        s.vocab = vocab_;
        s.residual = (int64_t) st.g->hc * st.g->n_embd;
        s.handoff_rows = handoff_rows();
        s.chats = chats_;
        room_note("before the step's buffers");
        if (!pipe_.init(s, err)) return false;
        if (tier_) {   // (as the pump: a round is chosen while no window runs, not where the stages serve themselves)
            pipe_.quiet_launch = [this](std::string& e) { return tier_->before_window(e); };
            pipe_.ran = [this] { tier_->window_ran(); };
            if (serving_.sv.empty()) pipe_.quiet = [this] { tier_->round(); };
            pipe_.told_more = [this] { return tier_->told(); };
        }
        if (!draft_init(err) || !read_init(err)) return false;
        if (experts_ && st.host_vmm) {
            std::string keep;
            for (size_t k = 0; k <= st.stages.size(); ++k) keep += (k ? ", " : "") + std::to_string(keep_of(k) >> 20);
            room_note("with everything loaded");
            std::fprintf(stderr, "[host] QFN: the chats leave %s MiB free on the cards (less as window graphs are captured); past that the experts give way\n", keep.c_str());
        }
        pipe_.step_begins = [this](std::string& e) {
            read_->step_begins();
            if (!read_->step_due(e)) return false;
            vram_floor();
            return true;
        };
        // An allocation the card refused (a window graph, the drafter's records) asks the expert cache for its room.
        if (engine_.state().host_vmm) {
            strata::core::set_vram_relief([this](int dev, uint64_t bytes) -> uint64_t {
                if (std::this_thread::get_id() != host_thread_) return 0;
                if (!pipe_.pumping()) return give_way(dev, bytes);
                // (inside a launch: only what needs no wait for a window or a read)
                if (!pipe_.none_runs() || (read_ && read_->reading()) || (tier_ && !tier_->quiesce())) return 0;
                return experts_->give_way(dev, bytes);
            });
            relief_ = true;
        }
        return true;
    }

    int lanes() const override { return pipe_.lanes(); }
    bool reserve(const StepShape& largest, std::string& err) override {
        const strata::core::OnDevice on_main(main_);
        StepShape most = largest;   // (wider windows are a lone chat's: they fit where two chats' do)
        if (drafts_) most.width = std::min(most.width, 1 + drafts_->max_drafts_beside());
        return pipe_.reserve(most, err);
    }
    bool begin(int lane, const Step& step, StepOut& out, std::string& err) override { const strata::core::OnDevice on_main(main_); on_host(); return pipe_.begin(lane, step, out, err); }
    bool landed(int lane) override { const strata::core::OnDevice on_main(main_); return pipe_.landed(lane); }
    bool finish(int lane, std::string& err) override { const strata::core::OnDevice on_main(main_); return pipe_.finish(lane, err); }
    bool keep(int lane, std::span<const int> cells, std::string& err) override { const strata::core::OnDevice on_main(main_); return pipe_.keep(lane, cells, err); }
    bool settle(uint64_t conv, std::string& err) override {
        const strata::core::OnDevice on_main(main_);
        if (!pipe_.settle(conv, err) || (drafts_ && !drafts_->idle(conv, err))) return false;
        profile_due();
        return true;
    }
    void on_host() {
        host_thread_ = std::this_thread::get_id();   // the VRAM relief answers this thread
        strata::core::device_gate().store(true);
        strata::core::set_window_server();   // another thread's whole-device wait takes the gap between two windows
    }
    // Every window under way on every stage has landed; the lanes keep their results.  (A failed one is its step's to tell.)
    bool land_steps(std::string&) {
        (void) pipe_.drain();
        return true;
    }
    void read_beside(bool on) { pipe_.read_beside(on); }   // the doorbells are served while a read has this thread's place

    int64_t progress() const override { return (int64_t) strata::core::progress().beats.load(); }
    void stalled() override {
        const char* at = strata::core::blocking_call().load();
        std::fprintf(stderr, "saguaro qfn: the blocking device call under way: %s\n", at != nullptr ? at : "none of the gate's");
        if (read_) read_->print_stack();
        strata::obs::stall_report(stderr, strata::core::progress().ticks.load());
        strata::core::release_gpu_waits(stderr);   // #267: no spin kernel outlives the process
        std::fflush(stderr);
        strata::core::async_log_flush();
    }
    void side_thread() override { own_cpus(); }
    int64_t read_chunk() const override { return read_ ? read_->chunk() : 0; }
    int64_t lone_read() const override { return read_ ? read_->lone_read() : 0; }
    bool reads_beside() const override { return read_ && read_->beside(); }
    double read_turn_ms() const override { return read_ ? read_->turn_ms() : 0; }
    Status read(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) override {
        const strata::core::OnDevice on_main(main_);
        on_host();
        pipe_.clear_host_core();
        return read_ ? read_->read(row, chunk, ctx) : Status::fail("qfn: prefill: not bound");
    }
    Status read_begin(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) override {
        const strata::core::OnDevice on_main(main_);
        if (!read_) return Status::fail("qfn: prefill: not bound");
        on_host();
        read_beside(true);
        const Status s = read_->begin(row, chunk, ctx);
        if (!s.ok) read_beside(false);
        return s;
    }
    int reads_together() const override { return reads_beside() ? read_->together() : 1; }
    Status read_begin(std::span<Model::ReadPart> parts) override {
        const strata::core::OnDevice on_main(main_);
        if (!read_) return Status::fail("qfn: prefill: not bound");
        on_host();
        read_beside(true);
        const Status s = read_->begin(parts);
        if (!s.ok) read_beside(false);
        return s;
    }
    bool read_landed() override { const strata::core::OnDevice on_main(main_); return !read_ || read_->landed(); }
    int64_t short_read() const override { return read_ ? std::min<int64_t>(read_->short_most(), 96) : 0; }   // (a longer lane keeps the checkpoint)
    bool read_part_over(Model::ReadPart& part) override { return read_ && read_->part_over(part); }
    Status read_finish() override {
        const strata::core::OnDevice on_main(main_);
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
        const strata::core::OnDevice on_main(main_);
        if (!seats_.bind(row, out, err)) return false;
        LoadState& st = engine_.state();
        int dev = 0;
        const auto room = [this](int d, uint64_t more) { if (const uint64_t n = short_of(d, more); n > 0) (void) give_way(d, n); };
        if (!seats_.fit_window(out, std::max(end, row.pos), dev, room) &&
            ((free_graphs(dev), !seats_.fit_window(out, std::max(end, row.pos), dev))) &&
            ((give_way(dev, 256ull << 20), !seats_.fit_window(out, std::max(end, row.pos), dev))))
            return fail(err, "no VRAM is left on card " + std::to_string(dev) + " for the conversation's window (out of memory)");
        if (total > 0) seats_.drop_pictures(out, row.pos);
        place_seat(out);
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
            (void) pipe_.drain();
            if (!seats_.turn_dead_key(out, strata::core::qsa_rope_yarn_spare_scale(), err)) return !(out.lost = true);
            seats_.set_level(out, 1);
        } else if (seats_.level(out) == 0 && want) {
            const strata::conv::YarnState ys{*st.g, st.yarn_thr};
            const std::vector<strata::core::SessionState*> sx(out.stages.begin(), out.stages.end());
            const std::string who = "conversation " + std::to_string(row.conv);
            (void) pipe_.drain();   // (the move waits for the cards; a window may need this thread)
            const strata::core::QsaState* draft = drafts_ ? drafts_->kv(out.seat, row) : nullptr;   // (none: its drafter failed)
            std::vector<int32_t> thw;
            if (seats_.pictures(out) > 0) (void) seats_.positions(out, row.pos, thw);
            if (!strata::conv::yarn_move(ys, sx, draft, row.pos, nullptr, who.c_str(), err, thw.empty() ? nullptr : thw.data())) return !(out.lost = true);
            kv = 1;
            seats_.set_level(out, 1);
        }
        if (seats_.level(out) == 0) {
            if (long_rows_ && !seats_.any_long()) {
                (void) pipe_.drain();   // (as the move)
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

    bool pictures(const RowState& row, std::span<const PictureRows> pics, int64_t reach, const float* const*& rows, std::string& err) override {
        const strata::core::OnDevice on_main(main_);
        LoadState& st = engine_.state();
        rows = nullptr;
        if (reach <= 0) return table_to(table_reach_, nullptr, err);
        if (!pics.empty()) {
            if (st.d_mrope == nullptr) return fail(err, "the engine was loaded without pictures (no --mmproj)");
            if (!seats_.add_pictures(row, pics, err)) return false;
            place_seat(row);
            pic_rows_.assign((size_t) reach, nullptr);
            for (const PictureRows& p : pics) {
                if (p.n_embd != (int) st.g->n_embd)
                    return fail(err, "a picture's rows are " + std::to_string(p.n_embd) + " wide, the model's " + std::to_string(st.g->n_embd));
                for (int64_t j = 0; j < p.n && p.pos + j < reach; ++j) pic_rows_[(size_t) (p.pos + j)] = p.rows + j * p.n_embd;
            }
            rows = pic_rows_.data();
        }
        if (seats_.pictures(row) == 0) return table_to(table_reach_, nullptr, err);
        std::vector<int32_t> thw;
        (void) seats_.positions(row, reach, thw);
        if (table_reach_ > reach && !table_to(table_reach_, nullptr, err)) return false;
        return table_to(reach, thw.data(), err);
    }

    void stand(const RowState& row, int64_t pos, std::span<const int32_t> tail) override { seats_.stand(row, pos, tail); }
    void busy(const RowState& row, bool on) override { seats_.busy(row, on); }

    spec::ModelDrafter* drafter() override { return drafts_.get(); }

    void expert_plan(const ExpertPlan& p) override { expert_plan_ = p; }
    int least_reserve_mib() const override {
#if defined(SAGUARO_USE_HIP) && !defined(_WIN32)
        if (const char* v = std::getenv("SAGUARO_VRAM_RESERVE_FLOOR"); v != nullptr && std::string(v) == "0") return 0;
        size_t f = 0, n = 0;
        cudaDeviceProp p{};
        if (cudaMemGetInfo(&f, &n) == cudaSuccess && cudaGetDeviceProperties(&p, main_) == cudaSuccess)
            return strata::core::vram::hip_auto_reserve_mib(true, false, p.integrated != 0, n, 0);
        (void) cudaGetLastError();
#endif
        return 0;
    }
    // A chat's memory comes from the expert cache once the card is down to what it keeps free (saguaro-qfn: the slots'
    // budget is small, the cache gives the rest).  Beside a read, which a give stops, the floor alone counts.
    uint64_t short_of(int dev, uint64_t bytes) override {
        if (!experts_ || !engine_.state().host_vmm) return 0;
        for (size_t k = 0; k <= engine_.state().stages.size(); ++k)
            if (stage_dev(k) == dev) {
                const int64_t f = free_on(dev), least = read_ && read_->reading() ? floor_of(k) : keep_of(k);
                return f < 0 || least == 0 ? 0 : experts_give((uint64_t) f, bytes, (uint64_t) least);
            }
        return 0;
    }
    uint64_t give_way(int dev, uint64_t bytes) override { const strata::core::OnDevice on_main(main_); return experts_ && still() ? experts_->give_way(dev, bytes) : 0; }
    bool gives_chunks() const override {
        const char* v = std::getenv("SAGUARO_QFN_GIVE_WAY");
        return (v == nullptr || std::atoi(v) != 0) && strata::core::vmm_available(main_);
    }
    uint64_t take_back(int dev, uint64_t bytes) override { const strata::core::OnDevice on_main(main_); return experts_ && !(read_ && read_->reading()) && still() ? experts_->take_back(dev, std::min(bytes, above_floor(dev))) : 0; }
    uint64_t give_ram(uint64_t bytes) override { const strata::core::OnDevice on_main(main_); return experts_ && experts_->can_give_ram() && still() ? experts_->give_ram(bytes) : 0; }
    uint64_t expert_cache_held() const override { return experts_ ? experts_->cache_held() : 0; }
    int64_t expert_ram_held() const override { return experts_ ? experts_->ram_held() : -1; }
    void quiet() override {
        const strata::core::OnDevice on_main(main_);
        if (experts_) experts_->quiet();
        profile_due();
    }

    int64_t vocab() const override { return vocab_; }
    std::vector<int64_t> split() const override {
        const LoadState& st = const_cast<QfnEngine&>(engine_).state();
        return st.stages.empty() ? std::vector<int64_t>{} : std::vector<int64_t>(st.split_at.begin(), st.split_at.end());
    }

    ~Engine() override {
        if (relief_) strata::core::set_vram_relief(nullptr);
        (void) cudaSetDevice(main_);   // (the parts below go with it current)
        if (tier_) tier_->save_profile("exit");
    }

private:
    // Every --expert-profile-save-every minutes, between requests (a running read has slots on loan).
    void profile_due() {
        if (tier_ && !(read_ && read_->reading())) tier_->profile_due();
    }

    // The seat's own rotary positions for the batch windows and the drafter: its conversation's pictures, else none.
    void place_seat(const RowState& row) {
        if (!strata::kernels::slot_rope_enabled()) return;
        if (rope_key_.size() <= (size_t) row.seat) rope_key_.resize((size_t) row.seat + 1, 0);
        const uint64_t key = seats_.pictures_key(row);
        if (rope_key_[(size_t) row.seat] == key) return;
        std::shared_ptr<strata::kernels::SlotRope> r;
        if (key != 0) {
            r = std::make_shared<strata::kernels::SlotRope>();
            r->delta = seats_.positions(row, seats_.pictures_end(row), r->thw);
        }
        strata::kernels::slot_rope_set(row.seat, std::move(r));
        rope_key_[(size_t) row.seat] = key;
    }

    // The prompt path's position table on every card: its cells [0, n) at `thw`, null: at their own index.
    bool table_to(int64_t n, const int32_t* thw, std::string& err) {
        LoadState& st = engine_.state();
        if (n <= 0 || st.d_mrope == nullptr) return true;
        const int32_t* src = thw != nullptr ? thw : st.mrope_host.data();
        const size_t bytes = (size_t) n * 3 * sizeof(int32_t);
        (void) pipe_.drain();   // (the waits below are for the whole card, and a window may need this thread)
        bool ok = strata::core::device_sync() == cudaSuccess && cudaMemcpy(st.d_mrope, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
        for (auto& s : st.stages) {
            const strata::core::OnDevice on(s->dev);
            ok = strata::core::device_sync() == cudaSuccess && cudaMemcpy(s->mrope, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess && ok;
        }
        table_reach_ = thw != nullptr ? n : 0;
        return ok || fail(err, "the pictures' positions could not be written to the card");
    }

    // Before a read: what its launches need beside the buffers (one the card refuses ends the engine).
    bool card_room(std::string& err) {
        LoadState& st = engine_.state();
        for (size_t k = 0; k <= st.stages.size(); ++k) {
            const int dev = k == 0 ? st.primary_device : st.stages[k - 1]->dev;
            const strata::core::OnDevice on(dev);
            uint64_t had = 0, has = 0;
            const bool ok = make_card_room(dev, kCardRoom, [] { return (uint64_t) strata::core::device_free_bytes(); },
                                           [&] { free_graphs(dev); }, [&](uint64_t n) { (void) give_way(dev, n); }, had, has, err);
            if (has != had && has < kCardRoom)
                std::fprintf(stderr, "[host] QFN: CUDA%d had %zu MiB free, now %zu MiB\n", dev, (size_t) (had >> 20), (size_t) (has >> 20));
            if (!ok) return false;
        }
        return true;
    }
    static constexpr uint64_t kCardRoom = StepPipe::kCardRoom;
    void free_graphs(int dev) {
        for (size_t k = 0; k <= engine_.state().stages.size(); ++k) {
            strata::core::Verifier& v = stage_ver(k);
            if (v.device() != dev || v.batch_layouts() == 0) continue;
            (void) pipe_.drain();   // (a window under way may need this thread)
            const strata::core::OnDevice on(dev);
            int n = 0;
            std::string e;
            if (!v.free_graphs(kCardRoom, 0, {}, n, e)) std::fprintf(stderr, "[host] QFN: %s\n", e.c_str());
            if (n > 0) std::fprintf(stderr, "[host] QFN: CUDA%d was short of VRAM: %d window graphs freed\n", dev, n);
        }
    }

    // Nothing reads or moves an expert: the steps have landed, a read's part has ended, the tier's copies are in.  A read
    // under way ends at its next chunk: the answers stand meanwhile.
    bool land() override { const strata::core::OnDevice on_main(main_); return still(); }
    bool still() {
        std::string e;
        const bool cut = read_ && read_->reading();
        const auto t0 = std::chrono::steady_clock::now();
        if (cut) read_->cut_short();
        if (!land_steps(e)) return false;
        while (read_ && !read_->landed()) strata::exec::spin_pause();
        if (const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); cut && ms > 100)
            std::fprintf(stderr, "[host] QFN: an answer needed card memory: the read stopped at its next chunk, after %.0f ms\n", ms);
        return !tier_ || tier_->quiesce();
    }

    // SAGUARO_VRAM_FLOOR_MIB (160; 0: off), generate.cpp's: what a card keeps free for allocations outside the plan (window
    // graphs, the drafter's records, cuBLAS), plus the row layouts not captured yet (SAGUARO_BATCH_GRAPH_MIB a pair until
    // measured), at most SAGUARO_VRAM_FLOOR_MAX_MIB (1024).
    static int64_t env_mib(const char* k, int64_t dflt) {
        const char* v = std::getenv(k);
        return v != nullptr ? std::max(0ll, std::atoll(v)) : dflt;
    }
    int64_t floor_of(size_t k) {
        static const int64_t least = env_mib("SAGUARO_VRAM_FLOOR_MIB", 160), pair = env_mib("SAGUARO_BATCH_GRAPH_MIB", 16),
                             most = env_mib("SAGUARO_VRAM_FLOOR_MAX_MIB", 1024);
        if (least <= 0) return 0;
        const strata::core::Verifier& v = stage_ver(k);
        const size_t lim = v.batch_graph_limit(), held = v.batch_layouts();
        const int64_t one = v.batch_graph_bytes() > 0 ? (int64_t) v.batch_graph_bytes() : pair << 20;
        return std::min((least << 20) + (lim > held ? (int64_t) (lim - held) * one : 0), std::max(least, most) << 20);
    }
    // ... and with the config's reserve on top: what the chats and the cache's take-back leave free.
    int64_t keep_of(size_t k) {
        const strata::config::Options& o = *engine_.state().options;
        const int64_t mib = k > 0 && o.vram_reserve_later_mib > 0 ? o.vram_reserve_later_mib : o.vram_reserve_mib;
        const int64_t least = floor_of(k);
        return least == 0 ? 0 : least + std::max<int64_t>(0, (mib << 20) - (int64_t) expert_plan_.kept_bytes);
    }
    int64_t free_on(int dev) {
        const strata::core::OnDevice on(dev);
        size_t f = 0, n = 0;
        if (cudaMemGetInfo(&f, &n) == cudaSuccess) return (int64_t) f;
        (void) cudaGetLastError();
        return -1;
    }
    int stage_dev(size_t k) { return k == 0 ? engine_.state().primary_device : engine_.state().stages[k - 1]->dev; }
    uint64_t above_floor(int dev) {   // (what the cache takes back never goes below keep_of(): 64 MiB apart)
        for (size_t k = 0; k <= engine_.state().stages.size(); ++k)
            if (stage_dev(k) == dev) {
                const int64_t f = free_on(dev), least = keep_of(k);
                return f < 0 || least == 0 ? ~0ull : (uint64_t) std::max<int64_t>(0, f - least - (64ll << 20));
            }
        return ~0ull;
    }
    // Looked at once a second, at a step's start; beside a read only a card that has nearly nothing left waits for its part.
    void vram_floor() {
        LoadState& st = engine_.state();
        if (!experts_ || !st.host_vmm) return;
        const auto now = std::chrono::steady_clock::now();
        if (now - floor_seen_ < std::chrono::seconds(1)) return;
        floor_seen_ = now;
        for (size_t k = 0; k <= st.stages.size(); ++k) {
            const int dev = stage_dev(k);
            const int64_t f = free_on(dev), least = floor_of(k);
            if (f < 0 || f >= least || (read_ && read_->reading() && f >= (64ll << 20))) continue;
            const uint64_t got = give_way(dev, (uint64_t) (least - f));
            if (got > 0 || !floor_said_)
                std::fprintf(stderr, "[host] QFN: CUDA%d: %lld MiB free, below its floor of %lld MiB (SAGUARO_VRAM_FLOOR_MIB): the "
                                     "expert cache gave %llu MiB\n", dev, (long long) (f >> 20), (long long) (least >> 20),
                             (unsigned long long) (got >> 20));
            floor_said_ = true;
        }
    }

    strata::core::Verifier& stage_ver(size_t i) { return i == 0 ? ver_ : engine_.state().stages[i - 1]->ver; }

    // The MTP drafter of every seat (qfn_draft.hpp), fed by the steps and the reads.
    bool draft_init(std::string& err) {
        room_note("before the drafters");
        LoadState& st = engine_.state();
        if (!st.mtp || st.options->mtp.empty()) return true;
        drafts_ = std::make_unique<SeatDrafts>();
        if (!drafts_->init(st, seats_, stage_ver(st.stages.size()).final_R_all(),
                           [this](const SeqView& row, std::string& e) {
                               RowState at;
                               return hold(row, row.pos, 0, at, e) ? at.seat : -1;
                           }, err))
            return false;
        drafts_->reading = [this] { return read_ && read_->reading(); };
        drafts_->captures = [this] {
            uint64_t n = 0;
            for (size_t k = 0; k <= engine_.state().stages.size(); ++k) n += stage_ver(k).batch_captures();
            return n;
        };
        drafts_->meanwhile = [this] {
            const strata::core::OnDevice on_main(main_);
            (void) pipe_.turn();
        };
        pipe_.kept = [this](const SeqView& row, int seat, std::span<const int32_t> tokens) {
            drafts_->window_ran(seat, row, pipe_.residuals(seat), tokens, pipe_.copies());
        };
        ahead_init();
        return true;
    }

    // settings.spec_pipe: the first card runs a lone chat's next window while the second one ends the current one.
    void ahead_init() {
        LoadState& st = engine_.state();
        if (!st.options->settings.switches.spec_pipe) return;
        if (st.stages.size() != 1) {
            std::fprintf(stderr, "[host] qfn: spec_pipe is on but not taken - it needs the layers split over two cards\n");
            return;
        }
        for (size_t k = 0; k < 2; ++k) stage_ver(k).set_spec_pipe(true);   // (one chat's windows take both lanes' hand-off rows)
        pipe_.ahead = [this](int seat, const int32_t* tok, int S, int64_t pos, int32_t* out) { return drafts_->ahead(seat, tok, S, pos, out); };
        pipe_.ahead_fits = [this](const RowState& row, int64_t pos, int n) { return fits_as_it_is(row, pos, n); };
        pipe_.ahead_copied = [this] { return drafts_->ahead_copied(); };
        drafts_->set_ahead([this](uint64_t conv, int64_t pos, int32_t anchor, int room, int32_t* out) { return pipe_.ahead_drafts(conv, pos, anchor, room, out); });
        std::fprintf(stderr, "[host] qfn: spec_pipe: ACTIVE - a chat that decodes alone: the next window starts on the first card, from drafts or "
                             "copied text, while the second one ends the current window; a wrong guess is taken back\n");
    }

    // The row's memory holds `n` tokens from `pos` on with nothing made larger or moved: other work of the chat is under way.
    bool fits_as_it_is(const RowState& row, int64_t pos, int n) {
        const LoadState& st = engine_.state();
        const int64_t end = pos + n, limit = st.options->max_context;
        const int64_t need = strata::program::window_plan::slot_need(pos, n, stage_ver(0).max_t(), kWindowRows, INT64_MAX);
        if (need + 2 >= limit || (st.yarn_rows && end > st.yarn_thr && seats_.level(row) == 0)) return false;
        for (size_t k = 0; k < row.stages.size(); ++k) {
            const strata::core::SessionState& u = *row.stages[k];
            const int64_t backed = strata::core::session_host_backed_cells(u);
            if ((u.slot_cells >= 0 && need > u.slot_cells) || (backed >= 0 && need > backed)) return false;
        }
        return seats_.window_holds(row, end);
    }

    // The prompt path (qfn_read.hpp), after the seats: its loans, its buffers, its hooks into the step and the tier.
    bool read_init(std::string& err) {
        room_note("before the prompt path");
        LoadState& st = engine_.state();
        read_ = std::make_unique<ReadPath>(st);
        ResidentRam resident(st, read_->prompt.chunk_plan);
        resident.decide_split_ring = [this] { read_->prompt.decide_split_ring(); };
        if (const int rc = resident.build(); rc != 0)
            return fail(err, "the experts' copy in RAM could not be built (code " + std::to_string(rc) + ")" + (st.err.empty() ? "" : ": " + st.err));
        ReadPath& r = *read_;
        r.hold = [this](const SeqView& row, int64_t end, int64_t total, RowState& out, std::string& e) { return hold(row, end, total, out, e); };
        r.stand = [this](const RowState& row, int64_t pos, std::span<const int32_t> tail) { stand(row, pos, tail); };
        r.seq_at = [this](const RowState& row, int64_t pos, std::span<const int32_t> tail) { return seats_.seq_at(row, pos, tail); };
        r.busy = [this](const RowState& row, bool on) { busy(row, on); };
        r.rows_begin = [this](std::span<RowRun> runs, const std::atomic<bool>* stop, std::string& e) { return pipe_.rows_begin(runs, stop, e); };
        r.rows_landed = [this] { return pipe_.rows_landed(); };
        if (drafts_) {
            r.window_rows = [this](int seat) { return pipe_.residuals(seat); };
            r.on_rows = [this](const RowState& at, const SeqView& row, const float* rows, std::span<const int32_t> tokens, int64_t pos,
                               int32_t next, int64_t total, strata::prefill::Prefill* sp, std::string&) {
                drafts_->prompt_rows(at.seat, row, rows, tokens, pos, next, total, sp);
                return true;   // (a drafter that fails costs its chat the drafts, not the read)
            };
        }
        r.land_steps = [this](std::string& e) { return land_steps(e); };
        r.room = [this](std::string& e) { return card_room(e); };
        r.quiet_experts = [this](std::string& e) { return !tier_ || tier_->quiesce() || fail(e, "an adaptive refill failed"); };
        r.res_upload = [this] {
            if (tier_) (void) tier_->tier.res_upload();
            else residency_upload();
        };
        if (tier_) tier_->tier.lent_landing = [this] { return read_ && read_->loan_out(); };
        r.pictures = [this](const RowState& row, std::span<const PictureRows> pics, int64_t reach, const float* const*& rows, std::string& e) {
            return pictures(row, pics, reach, rows, e);
        };
        r.stop = stop_;
        if (!r.init(err)) return false;
        experts_->after_load([&r](size_t k) { return k < r.prompt.pf_parts.size() ? (int64_t) r.prompt.pf_parts[k].first : -1; },
                             [&r](const strata::core::ExpertCache* c) {   // (generate.cpp's guard_loans)
                                 int64_t lo = c->slots();
                                 for (const auto& p : r.prompt.pf_parts)
                                     if (p.cache == c && p.first_now >= 0) lo = std::min<int64_t>(lo, p.first_now);
                                 return lo;
                             });
        if (st.host_vmm) r.prompt.loan_floor = [this](const strata::core::ExpertCache* c) { return experts_->loan_floor(c); };
        return true;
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
        const size_t bytes = (size_t) handoff_rows() * (size_t) strata::core::Verifier::handoff_floats(*st.g) * sizeof(float);
        if (!split_handoffs(dev, bytes, p2p != nullptr && std::atoi(p2p) != 0, false, handoffs_))
            return fail(err, "the layer split's hand-off could not be allocated");
        split_.base = &*st.drive;
        split_.n = n;
        const std::vector<float*>& hand = handoffs_.hand;
        for (int i = 0; i < n; ++i) {
            const bool last = i + 1 == n;
            stage_ver(i).set_stage(i == 0 ? 0 : st.split_at[(size_t) i - 1], last ? -1 : st.split_at[(size_t) i],
                                   i == 0 ? nullptr : hand[(size_t) i - 1], last ? nullptr : hand[(size_t) i]);
            stage_ver(i).set_handoff_rows(handoff_rows());
            split_.end[i] = last ? st.g->n_layers : st.split_at[(size_t) i];
        }
        split_.cache_base[0] = st.drive->d.cache_base;
        split_.cache_slot_off[0] = st.drive->d.cache_slot_off;
        split_.pcie_num[0] = pcie_num_of(st.options->pcie_frac);
        for (int i = 1; i < n; ++i)
            if (!split_stage_init(i, *st.stages[(size_t) i - 1], *st.g, st.host_res, st.thits->blob, st.remote_opt.get(), true, graph_layouts(),
                                  kWindowRows, split_, err))
                return false;
        for (int i = 0; i + 1 < n; ++i) stage_ver(i).set_next(&stage_ver(i + 1), &split_);
        return true;
    }

    // Every window a lane can have under way has hand-off rows of its own, and the prompts' a stage.
    int handoff_rows() { return (int) (engine_.state().stages.size() + 1) * (chats_ + 1) * kWindowRows; }
    // SAGUARO_BATCH_GRAPH_LAYOUTS (default 24; 0: no bound): the row layouts whose graph pairs a stage keeps (LRU)
    static size_t graph_layouts() {
        const char* v = std::getenv("SAGUARO_BATCH_GRAPH_LAYOUTS");
        return v != nullptr ? (size_t) std::max(0, std::atoi(v)) : 24;
    }

    // SAGUARO_STAGE_SERVE, where main() turns it on: a thread a stage serves its windows' doorbells.
    void stage_serve() {
        LoadState& st = engine_.state();
        const strata::config::Options& o = *st.options;
        const char* env = std::getenv("SAGUARO_STAGE_SERVE");
        const bool split_only = env != nullptr && std::strcmp(env, "split") == 0;
        if (env == nullptr || st.stages.empty() || (!split_only && std::atoi(env) == 0)) return;
        Drive& drive = *st.drive;
        strata::program::ConcurrentReadSetup cs;   // the doorbells of several stages at once: a concurrent read's limits
        cs.fs_slots = drive.d.fs != nullptr;
        cs.pcie_dma = o.pcie_mode == "dma";
        cs.helper_caches = drive.d.remote_count > 0 || st.remote_opt != nullptr;
        cs.staged_source = st.srcp == &*st.src && st.src->stages_blobs();
        cs.other_source = !st.shared_experts && st.srcp != &*st.src && st.srcp != &*st.arena_src;
        const char* off = strata::program::concurrent_read_off(cs);
#if !defined(__linux__)
        off = "this OS (the NUMA placement reads Linux's sysfs)";
#endif
        if (off == nullptr && drive.d.lookahead != nullptr) off = "the routing-aware prefetch (SAGUARO_LOOKAHEAD=0)";
        if (off == nullptr && drive.d.peer != nullptr) off = "a peer device";
        if (off == nullptr && o.no_pool) off = "--no-pool";
        if (off != nullptr) {
            std::fprintf(stderr, "[host] SAGUARO_STAGE_SERVE is off beside %s\n", off);
            return;
        }
        StageServeInput si;
        si.n = (int) st.stages.size() + 1;
        si.split_only = split_only;
        si.ver = [this](int k, int) -> strata::core::Verifier& { return stage_ver((size_t) k); };
        si.split[0] = &split_;
        start_stage_serving(serving_, si, o, st.g->n_expert, *st.pool);
    }

    // Each card's free memory, one line (the load's steps that take some).
    void room_note(const char* when) {
        std::string s;
        for (size_t i = 0; i <= engine_.state().stages.size(); ++i) {
            const strata::core::OnDevice on(i == 0 ? main_ : engine_.state().stages[i - 1]->dev);
            size_t f = 0, n = 0;
            (void) cudaMemGetInfo(&f, &n);
            s += (i ? ", " : "") + std::to_string(f >> 20);
        }
        std::fprintf(stderr, "[host] QFN: free on the cards %s: %s MiB\n", when, s.c_str());
    }

    static bool fail(std::string& err, const std::string& why) {
        err = why;
        return false;
    }

    std::vector<std::string> args_;
    std::vector<char*> argv_;
    ExpertPlan expert_plan_;
    std::unique_ptr<ExpertHost> experts_;   // the experts' source: after everything that reads it
    QfnEngine engine_;               // before the window: torn down after it, as in main()
    strata::core::Verifier ver_;     // the first stage's; a later one's is GpuStage::ver
    SplitDrive split_;
    SplitHandoffs handoffs_;
    StateBinding seats_;
    bool long_rows_ = false;           // the YaRN rows hold memory
    std::vector<uint64_t> rope_key_;   // a seat: the pictures its slot's positions were set from
    std::vector<const float*> pic_rows_;
    std::thread::id host_thread_;      // the one the steps are called from
    bool relief_ = false, floor_said_ = false;
    std::chrono::steady_clock::time_point floor_seen_{};
    int64_t table_reach_ = 0;          // the prompt path's table differs from plain text below it
    std::unique_ptr<TurboState> turbo_;
    std::unique_ptr<TierLoop> tier_;   // after the window it reads
    StageServing serving_;             // its threads end before what they serve goes
    StepPipe pipe_;
    int chats_ = 1;
    std::unique_ptr<SeatDrafts> drafts_;   // before the seats it reads go
    std::unique_ptr<ReadPath> read_;   // after what its hooks use
    const std::atomic<bool>* stop_ = nullptr;
    int main_ = 0;                     // the engine's first card: current in every call, whatever the host left
    int64_t vocab_ = 0;
};

}  // namespace

std::unique_ptr<HostEngine> make_host_engine() { return std::make_unique<Engine>(); }

}  // namespace saguaro::model::qfn
