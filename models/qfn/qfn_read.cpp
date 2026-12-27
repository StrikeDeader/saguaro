// models/qfn/qfn_read.cpp - see qfn_read.hpp.
#include "qfn_read.hpp"

#include "saguaro_qfn/core/capture_lock.hpp"   // device_sync
#include "saguaro_qfn//core/on_device.hpp"
#include "saguaro_qfn/core/progress.hpp"
#include "saguaro_qfn/platform/aux_cpus.hpp"
#include "saguaro_qfn/program/batch_read.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>

namespace saguaro::model::qfn {

using strata::core::OnDevice;
using strata::core::SessionState;

ReadPath::ReadPath(LoadState& st) : prompt(st), st_(st) {}

ReadPath::~ReadPath() {
    if (thr_.joinable()) thr_.join();
    if (ple_scratch_ != nullptr) (void) cudaFree(ple_scratch_);
    if (ple_emb_ != nullptr) (void) cudaFree(ple_emb_);
}

bool ReadPath::init(std::string& err) {
    const strata::config::Options& o = *st_.options;
    if (st_.pipe_auto_stateful) prompt.load_pipe();
    if (const int rc = prompt.setup(); rc != 0) {
        err = "the prompt path could not be set up (code " + std::to_string(rc) + ")" + (st_.err.empty() ? "" : ": " + st_.err);
        return false;
    }
    prompt.res_upload = res_upload;
    // whether a read may run beside the windows: generate.cpp's adm_serial
    strata::program::ConcurrentReadSetup cs;
    auto env_on = [](const char* k) {
        const char* x = std::getenv(k);
        return x != nullptr && std::atoi(x) != 0;
    };
    cs.prefill_help = env_on("SAGUARO_PREFILL_HELP");
    cs.split_mtp_batch = env_on("SAGUARO_SPLIT_MTP_BATCH");
    cs.fs_slots = env_on("SAGUARO_FS_SLOTS");
    cs.pcie_dma = o.pcie_mode == "dma";
    cs.helper_caches = prompt.prefill_src != st_.srcp;
    for (int r = 0; r < 3; ++r) cs.helper_caches |= o.expert_cache_remote[(size_t) r] > 0;
    cs.staged_source = st_.srcp == &*st_.src && st_.src->stages_blobs();
    cs.other_source = !st_.shared_experts && st_.srcp != &*st_.src && st_.srcp != &*st_.arena_src;
    strata::program::SlotReadSetup rs;
    rs.conc_off = strata::program::concurrent_read_off(cs);
    if (st_.ss->ple.ready() && (cudaMalloc((void**) &ple_scratch_, strata::core::ple_run_scratch_bytes()) != cudaSuccess ||
                                cudaMalloc((void**) &ple_emb_, (size_t) strata::kernels::NG_N_EMBD * 4) != cudaSuccess)) {
        (void) cudaGetLastError();
        if (ple_scratch_ != nullptr) (void) cudaFree(ple_scratch_);
        ple_scratch_ = ple_emb_ = nullptr;
        rs.ple_scratch = false;
    }
    serial_ = strata::program::slot_read_serial(rs);
    const char* gp = std::getenv("SAGUARO_PLE_GATHER_PIECE");
    strata::kernels::PleTable::set_gather_piece(gp != nullptr ? (size_t) std::max(0, std::atoi(gp)) : 512);
    if (!prompt.sp.reserve_uploads(prompt.sp.chunk()))
        std::fprintf(stderr, "[host] QFN: the prompt path's pinned upload slots could not be reserved (they grow at first use)\n");
    std::fprintf(stderr, "[host] QFN: prompts are read in chunks of up to %lld tokens%s%s\n", (long long) prompt.sp.chunk(),
                 serial_ != nullptr ? ", the answers waiting for each read: " : ", beside the answers", serial_ != nullptr ? serial_ : "");
    return true;
}

// A layer split overlaps the chunks of one run over its stages: several at once (SAGUARO_BATCH_YIELD_CHUNKS' 8).
int64_t ReadPath::chunk() const { return prompt.sp.chunk() * 8; }

void ReadPath::step_begins() {
    step_ns_.store(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count(), std::memory_order_relaxed);
}

// A loan is kept from one chunk of a read to its next; when none came for a while its read is gone.
bool ReadPath::step_due(std::string& err) {
    if (!lent_ || busy_) return true;
    if (std::chrono::duration<double, std::milli>(Clock::now() - loan_at_).count() < 500.0 + 2.0 * chunk_ms_) return true;
    return give_back(err);
}

bool ReadPath::give_back(std::string& err) {
    if (!lent_) return true;
    if (land_steps && !land_steps(err)) return false;
    lent_ = false;
    return prompt.refill(err);
}

// The slots the read's chunks need, for its whole rest, so that the loan changes once a read.
bool ReadPath::lend(std::string& err) {
    if (prompt.pf_parts.empty()) return true;
    const int64_t tokens = pipe_n_ + ahead_, reach = row_.pos + tokens;
    const std::vector<const SessionState*> rses(seat_.stages.begin(), seat_.stages.end());
    const int64_t want = prompt.lend_want(tokens);
    bool covers = lent_;
    for (size_t k = 0; covers && k < prompt.pf_parts.size(); ++k) {
        const PromptPath::PfPart& p = prompt.pf_parts[k];
        covers = p.first < 0 || (want <= p.lent_chunk && prompt.stage_covers(p, reach, rses[k]));
    }
    if (covers) return true;
    // the loan changes only with no window in flight and no swap of the tier still landing
    if (land_steps && !land_steps(err)) return false;
    if (quiet_experts && !quiet_experts(err)) return false;
    lent_ = true;   // (a lend that failed half-way: what it took goes back)
    return prompt.lend(tokens, err, 0, reach, &rses);
}

bool ReadPath::start(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx, bool beside, std::string& err) {
    const strata::config::Options& o = *st_.options;
    row_ = row;
    chunk_ = chunk;
    ctx_ = &ctx;
    read_n_ = 0;
    pipe_n_ = 0;
    share_ = beside ? ctx.decode_share : -1.0;
    if (chunk.empty()) return err = "an empty chunk", false;
    if (!ctx.pictures.empty() && !pictures) return err = "pictures are not served on the model host yet", false;
    const int64_t n = (int64_t) chunk.size();
    ahead_ = std::max<int64_t>(0, ctx.total - (row.pos + n));
    if (!hold(row, row.pos + n, std::max(ctx.total, row.pos + n), seat_, err)) return false;
    // the fast lane: a short part goes through the decode windows; so does a prompt's last token, for its logits
    pipe_n_ = ctx.logits != nullptr ? n - 1 : n;
    if (ctx.pictures.empty() && n + ahead_ <= std::max<int64_t>(1, o.short_read)) pipe_n_ = 0;
    if (pipe_n_ == 0) return true;

    if (!lend(err)) return false;
    const float* const* embd = nullptr;
    if (pictures && !pictures(seat_, ctx.pictures, row.pos + n + ahead_, embd, err)) return false;
    prompt.sp.embd_rows = embd;
    for (size_t k = 0; k < seat_.stages.size(); ++k) stage_prefill(k).set_session(*seat_.stages[k]);
    SessionState& s0 = *seat_.stages[0];
    if (st_.ss->ple.ready()) {
        s0.ple = st_.ss->ple;
        s0.ple.hist = s0.ple_hist;
        s0.ple.prev = s0.ple_prev;
        s0.ple.token = &s0.ple_token;
        if (ple_scratch_ != nullptr) {
            s0.ple.scratch = ple_scratch_;
            s0.ple.emb_dev = ple_emb_;
        }
    }
    // SAGUARO_SHORT_READS: the CPU pool is the read's while no chat decodes (read_share_set)
    if (prompt.rt_share)
        for (size_t k = 0; k < seat_.stages.size(); ++k)
            stage_prefill(k).set_cpu_pool(beside ? nullptr : strata::sched::prompt_pool_of(prompt.prompt_pool_state, (int) k));
    if (busy) busy(seat_, true);
    return true;
}

bool ReadPath::run(std::string& err) {
    if (pipe_n_ == 0) return true;
    strata::prefill::Prefill& sp = prompt.sp;
    const size_t n_st = seat_.stages.size();
    const int64_t at = row_.pos, n = pipe_n_, end = at + (int64_t) chunk_.size() + ahead_;
    std::vector<int64_t> ids(chunk_.begin(), chunk_.begin() + n);
    // --prefill-pipe on a split: the chunk is planned once, on the whole read, and every part of it takes that one
    if (plan_conv_ != row_.conv || plan_end_ != end || at < plan_from_ || plan_chunk_ <= 0) {
        plan_conv_ = row_.conv;
        plan_end_ = end;
        plan_from_ = at;
        plan_chunk_ = sp.plan_chunk(end - at, at);
        if (plan_chunk_ > 0 && plan_chunk_ < std::min(end - at, sp.chunk()))
            strata::prefill::Prefill::log_plan(end - at, plan_chunk_, sp.stage_count());
    }
    if (plan_chunk_ > 0)
        sp.force_chunk(std::min(plan_chunk_, sp.chunk()), end - plan_from_ <= plan_chunk_, plan_chunk_ < std::min(end - plan_from_, sp.chunk()));
    chunk_at_.assign(n_st, Clock::now());
    for (size_t k = 0; k < n_st; ++k)
        stage_prefill(k).on_stage_chunk = [this, k](int64_t, std::string&) {
            strata::core::progress_beat();
            const auto now = Clock::now();
            const double ms = std::chrono::duration<double, std::milli>(now - chunk_at_[k]).count();
            // the answers' share of the card (SAGUARO_BATCH_DECODE_SHARE): nothing of this stage's read runs meanwhile
            const int64_t t = std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
            if (share_ > 0 && t - step_ns_.load(std::memory_order_relaxed) < 250'000'000 && !(stop != nullptr && stop->load()))
                std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(std::min(share_ * ms, 1000.0)));
            chunk_at_[k] = Clock::now();
            return true;
        };
    stage_prefill(n_st - 1).on_chunk = [this, end, n_st](const float* rows, int64_t T, int64_t p0, std::string& e) {
        strata::core::progress_at("reading a prompt, done up to token", p0 + T);
        if (!on_rows) return true;
        const int64_t i = p0 - row_.pos;
        const int32_t next = i + T < (int64_t) chunk_.size() ? chunk_[(size_t) (i + T)] : -1;
        return on_rows(seat_, row_, rows, chunk_.subspan((size_t) i, (size_t) T), p0, next, end, &stage_prefill(n_st - 1), e);
    };
    sp.should_stop = nullptr;
    // a cancel, or another request that waits
    sp.stop_at_chunk = [this] {
        return (stop != nullptr && stop->load(std::memory_order_acquire)) || (ctx_->yield != nullptr && ctx_->yield->load(std::memory_order_acquire));
    };
    strata::prefill::Prefill::set_pipe_request(-1.0);
    const auto t0 = Clock::now();
    const bool ok = sp.run(ids.data(), n, at, err);
    for (size_t k = 0; k < n_st; ++k) stage_prefill(k).on_stage_chunk = nullptr;
    stage_prefill(n_st - 1).on_chunk = nullptr;
    sp.stop_at_chunk = nullptr;
    sp.embd_rows = nullptr;
    if (!ok) return false;
    read_n_ = sp.stopped_at() >= 0 ? std::min(sp.stopped_at(), n) : n;
    chunk_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return sync(err);   // (the host copies the state next: a checkpoint, a shared opening)
}

bool ReadPath::sync(std::string& err) {
    for (size_t k = 0; k < seat_.stages.size(); ++k) {
        const OnDevice on(k == 0 ? st_.primary_device : st_.stages[k - 1]->dev);
        if (strata::core::device_sync() != cudaSuccess) return err = "a device sync after the read failed", false;
    }
    return true;
}

// On the caller's thread: the state's new end, the rest through the windows, the loan back after the read's last part.
Status ReadPath::end(bool ok, std::string err) {
    const int64_t n = (int64_t) chunk_.size();
    if (pipe_n_ > 0) {
        if (busy) busy(seat_, false);
        if (pictures) {
            const float* const* none = nullptr;
            std::string e;
            if (!pictures(seat_, {}, 0, none, e) && ok) ok = false, err = e;
        }
        if (ok) stand(seat_, row_.pos + read_n_, chunk_.first((size_t) read_n_));
        loan_at_ = Clock::now();
    }
    const bool cut = ok && read_n_ < pipe_n_, gone = cut && stop != nullptr && stop->load();   // (one that gave way keeps its loan)
    std::string e;
    if ((!ok || gone || (!cut && ahead_ == 0)) && !give_back(e)) {   // (the windows below see the whole expert cache again)
        if (ok) err = e;
        ok = false;
    }
    int64_t at = read_n_;
    while (ok && !cut && at < n) {
        if (at > read_n_ && stop != nullptr && stop->load()) break;
        const int w = (int) std::min<int64_t>(max_window, n - at);
        const bool last = at + w == n && ctx_->logits != nullptr;
        float* dst = last ? const_cast<float*>(ctx_->logits->rows) : nullptr;
        ok = window(seat_, chunk_.data() + at, w, row_.pos + at, dst, last && ctx_->logits->where != sample::Where::kHost, err);
        if (ok && on_rows && window_rows) {
            const int32_t next = at + w < n ? chunk_[(size_t) (at + w)] : -1;
            ok = on_rows(seat_, row_, window_rows(seat_.seat), chunk_.subspan((size_t) at, (size_t) w), row_.pos + at, next, row_.pos + n + ahead_, nullptr, err);
        }
        if (!ok) break;
        stand(seat_, row_.pos + at + w, chunk_.subspan((size_t) at, (size_t) w));
        at += w;
    }
    busy_ = false;
    if (!ok) {
        plan_conv_ = 0;
        return Status::fail("qfn: " + err);
    }
    Status s;
    if (at < n) {
        s.stopped = true;
        s.done = at;
    }
    return s;
}

Status ReadPath::refuse(std::string err) {
    std::string e;
    if (!give_back(e)) err += "; " + e;
    return Status::fail("qfn: " + err);
}

Status ReadPath::read(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) {
    if (busy_) return Status::fail("qfn: a read is under way");
    std::string err;
    if (!start(row, chunk, ctx, false, err)) return refuse(err);
    // (no window runs beside this one: a read that cannot, or a host that asked for it alone)
    const bool ok = (pipe_n_ == 0 || !land_steps || land_steps(err)) && run(err);
    return end(ok, err);
}

Status ReadPath::begin(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) {
    if (busy_) return Status::fail("qfn: a read is under way");
    std::string err;
    if (!start(row, chunk, ctx, true, err)) return refuse(err);
    busy_ = true;
    done_.store(false);
    thr_err_.clear();
    if (pipe_n_ == 0) {   // the fast lane: finish() runs its windows between the steps
        ok_ = true;
        done_.store(true);
        return {};
    }
    thr_ = std::thread([this] {
        strata::aux_cpus::pin_current_thread();
        try {
            const OnDevice on(st_.primary_device);
            ok_ = run(thr_err_);
        } catch (const std::exception& x) {
            ok_ = false;
            thr_err_ = std::string("the prompt read failed: ") + x.what();
        }
        done_.store(true, std::memory_order_release);
    });
    return {};
}

Status ReadPath::finish() {
    if (!busy_) return {};
    if (thr_.joinable()) thr_.join();
    return end(ok_, thr_err_);
}

}  // namespace saguaro::model::qfn
