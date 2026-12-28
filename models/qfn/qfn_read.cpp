// models/qfn/qfn_read.cpp - see qfn_read.hpp.
#include "qfn_read.hpp"
#include "card_room.hpp"

#include "saguaro/platform/fatal_trace.hpp"
#include "saguaro_qfn/core/capture_lock.hpp"
#include "saguaro_qfn/core/on_device.hpp"
#include "saguaro_qfn/core/progress.hpp"
#include "saguaro_qfn/platform/aux_cpus.hpp"
#include "../../engines/qfn/src/sched/read_run.hpp"
#include "saguaro_qfn/program/batch_read.hpp"
#include "saguaro_qfn/program/read_turns.hpp"
#include "saguaro_qfn/serve/read_beat.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#if defined(__linux__)
#include <sched.h>
#endif

namespace saguaro::model::qfn {

using strata::core::OnDevice;
using strata::core::SessionState;

ReadPath::ReadPath(LoadState& st) : prompt(st), st_(st) {}

void ReadPath::print_stack() {
#if defined(__linux__)
    if (thr_.joinable()) maya::platform::print_stack_of(thr_.native_handle(), "saguaro: the read's thread's stack:\n");
#endif
}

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
    // (the shared store too, while the RAM does not hold every expert: windows beside such a read wait for the drive)
    cs.staged_source = st_.shared_experts ? st_.srcp->warms() : st_.srcp == &*st_.src && st_.src->stages_blobs();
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
    namespace rt = strata::program::read_turns;
    if (serial_ != nullptr && rt::on(std::getenv("SAGUARO_READ_TURNS"), strata::program::serial_by_file_only(cs, rs))) {
        turn_ms_ = rt::kPauseMs;
        std::fprintf(stderr, "[host] QFN: a long read and the answers take turns (SAGUARO_READ_TURNS=0: off)\n");
    }
    const char* gp = std::getenv("SAGUARO_PLE_GATHER_PIECE");
    strata::kernels::PleTable::set_gather_piece(gp != nullptr ? (size_t) std::max(0, std::atoi(gp)) : 512);
    if (!prompt.sp.reserve_uploads(prompt.sp.chunk()))
        std::fprintf(stderr, "[host] QFN: the prompt path's pinned upload slots could not be reserved (they grow at first use)\n");
    auto num = [](const char* k, int64_t d) { const char* v = std::getenv(k); return v != nullptr ? std::max(0ll, std::atoll(v)) : d; };
    loan_chunk_ = num("SAGUARO_SLOT_ADMIT_CHUNK", 0);
    const char* fl = std::getenv("SAGUARO_FAST_LANE");   // (generate.cpp's: on by default with one card)
    lane_max_ = (fl != nullptr ? std::atoi(fl) != 0 : st_.stages.empty()) ? num("SAGUARO_FAST_LANE_MAX", 96) : 0;
    if (lane_max_ > 0) std::fprintf(stderr, "[host] QFN: SAGUARO_FAST_LANE: a read of at most %lld tokens goes through the decode windows\n", (long long) lane_max_);
    decode_turns_ = strata::sched::br_dec_windows() > 0;   // (as saguaro-qfn: with SAGUARO_BATCH_READS and its _MULTI alone)
    yield_chunk_ = num("SAGUARO_READ_YIELD", 0) != 0 ? num("SAGUARO_READ_YIELD_CHUNK", 2048) : 0;
    std::fprintf(stderr, "[host] QFN: prompts are read in chunks of up to %lld tokens%s%s\n", (long long) prompt.sp.chunk(),
                 serial_ != nullptr ? ", the answers waiting for each read: " : ", beside the answers", serial_ != nullptr ? serial_ : "");
    return true;
}

// generate.cpp's piece: SAGUARO_READ_YIELD_CHUNK at most, beside answers beside_chunk's (512 tokens, about a second).
int64_t ReadPath::turn_chunk() const {
    if (lone_) return prompt.sp.chunk();
    const int64_t whole = loan_chunk_ > 0 ? std::min(prompt.sp.chunk(), loan_chunk_) : prompt.sp.chunk();
    if (yield_chunk_ <= 0 || (turn_ms_ > 0 && share_ >= 0)) return whole;   // (a turn is one chunk: each is a pass over the streamed experts)
    const int64_t c = std::min(whole, yield_chunk_);
    return share_ >= 0 ? strata::program::beside_chunk(c, 0.0) : c;
}

// A layer split overlaps the chunks of one run over its stages: several at once (SAGUARO_BATCH_YIELD_CHUNKS' 8).
int64_t ReadPath::chunk() const { return prompt.sp.chunk() * 8; }

// Every call runs the stages dry once: a lone read goes on for 256K, then the host has its turn (a restore point).
int64_t ReadPath::lone_read() const { return st_.stages.empty() ? 0 : std::max<int64_t>(chunk(), 262144); }

void ReadPath::step_begins() {
    step_ns_.store(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count(), std::memory_order_relaxed);
}

// A loan is kept from one chunk of a read to its next; when none came for a while its read is gone
// (two chunks' time only where the answers wait for the reads: a call beside them can hold a whole prompt).
bool ReadPath::step_due(std::string& err) {
    if (!lent_ || busy_) return true;
    if (std::chrono::duration<double, std::milli>(Clock::now() - loan_at_).count() < 500.0 + (serial_ != nullptr ? 2.0 * chunk_ms_ : 0.0)) return true;
    return give_back(err);
}

bool ReadPath::give_back(std::string& err) {
    if (!lent_) return true;
    if (land_steps && !land_steps(err)) return false;
    lent_ = lone_loan_ = false;
    return prompt.refill(err);
}

// The slots the read's chunks need, for its whole rest, so that the loan changes once a read.
bool ReadPath::lend(int64_t tokens, int64_t reach, const RowState& seat, std::string& err) {
    if (prompt.pf_parts.empty()) return true;
    if (lone_loan_ && !lone_ && !give_back(err)) return false;   // (answers came: they get their experts back)
    if (loan_chunk_ > 0 && !lone_) tokens = std::min(tokens, loan_chunk_);
    const std::vector<const SessionState*> rses(seat.stages.begin(), seat.stages.end());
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
    lone_loan_ = lone_;
    return prompt.lend(tokens, err, 0, reach, &rses);
}

bool ReadPath::start(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx, bool beside, std::string& err) {
    row_ = row;
    chunk_ = chunk;
    ctx_ = &ctx;
    read_n_ = 0;
    pipe_n_ = 0;
    share_ = beside ? ctx.decode_share : -1.0;
    lone_ = ctx.lone;
    if (chunk.empty()) return err = "an empty chunk", false;
    if (!ctx.pictures.empty() && !pictures) return err = "pictures are not served on the model host yet", false;
    const int64_t n = (int64_t) chunk.size();
    ahead_ = std::max<int64_t>(0, ctx.total - (row.pos + n));
    if (!hold(row, row.pos + n, std::max(ctx.total, row.pos + n), seat_, err)) return false;
    // the fast lane: a short part goes through the decode windows; so does a prompt's last token, for its logits
    pipe_n_ = ctx.logits != nullptr ? n - 1 : n;
    if (ctx.pictures.empty() && short_left(n + ahead_)) pipe_n_ = 0;
    if (room && !room(err)) return false;
    if (pipe_n_ == 0) return true;

    if (!lend(pipe_n_ + ahead_, row_.pos + pipe_n_ + ahead_, seat_, err)) return false;
    const float* const* embd = nullptr;
    if (pictures && !pictures(seat_, ctx.pictures, row.pos + n + ahead_, embd, err)) return false;
    prompt.sp.embd_rows = embd;
    for (size_t k = 0; k < seat_.stages.size(); ++k) stage_prefill(k).set_session(*seat_.stages[k]);
    take_seat(seat_, beside);
    return true;
}

// The seat's sessions are the read's: the first layer's tables with the reads' own scratch, the CPU pool, the tier's hold.
void ReadPath::take_seat(const RowState& seat, bool beside) {
    SessionState& s0 = *seat.stages[0];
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
        for (size_t k = 0; k < seat.stages.size(); ++k)
            stage_prefill(k).set_cpu_pool(beside ? nullptr : strata::sched::prompt_pool_of(prompt.prompt_pool_state, (int) k));
    if (busy) busy(seat, true);
}

// The answers' share of the card (SAGUARO_BATCH_READS_DECODE_SHARE, 0.3; none without shared reads or with
// SAGUARO_BATCH_READS_DECODE_WINDOWS=0: the windows then run beside the read alone, as saguaro-qfn's):
// nothing of this stage's read runs meanwhile.
void ReadPath::stand_back(size_t, double ms) {
    const int64_t t = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
    if (decode_turns_ && share_ > 0 && t - step_ns_.load(std::memory_order_relaxed) < 250'000'000 && !halted())
        std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(std::min(ms * strata::serve::br_dec_share / (1.0 - strata::serve::br_dec_share), 1000.0)));
}

bool ReadPath::run(std::string& err) {
    if (pipe_n_ == 0) return true;
    strata::prefill::Prefill& sp = prompt.sp;
    const size_t n_st = seat_.stages.size();
    const int64_t at = row_.pos, n = pipe_n_, end = at + (int64_t) chunk_.size() + ahead_;
    std::vector<int64_t> ids(chunk_.begin(), chunk_.begin() + n);
    // --prefill-pipe on a split: the chunk is planned once, on the whole read, and every part of it takes that one
    const int64_t cap = turn_chunk();
    if (cap != plan_cap_ || plan_conv_ != row_.conv || plan_end_ != end || at < plan_from_ || plan_chunk_ <= 0) {
        plan_conv_ = row_.conv;
        plan_end_ = end;
        plan_from_ = at;
        plan_cap_ = cap;
        plan_chunk_ = sp.plan_chunk(end - at, at);
        if (cap < sp.chunk()) plan_chunk_ = plan_chunk_ > 0 ? std::min(plan_chunk_, cap) : cap;
        if (plan_chunk_ > 0 && plan_chunk_ < std::min(end - at, sp.chunk()))
            strata::prefill::Prefill::log_plan(end - at, plan_chunk_, sp.stage_count());
    }
    if (plan_chunk_ > 0)
        sp.force_chunk(std::min(plan_chunk_, sp.chunk()), end - plan_from_ <= plan_chunk_, plan_chunk_ < std::min(end - plan_from_, sp.chunk()));
    chunk_at_.assign(n_st, Clock::now());
    for (size_t k = 0; k < n_st; ++k)
        stage_prefill(k).on_stage_chunk = [this, k, n_st](int64_t to, std::string&) {
            strata::core::progress_beat();
            if (const int64_t done = to - row_.pos; ctx_->card_at && done >= 2) {
                ctx_->card_at(k == 0 ? st_.primary_device : st_.stages[k - 1]->dev, done, {});
                if (k + 1 == n_st) {
                    const SeqState q = seq_at(seat_, to, chunk_.first((size_t) done));
                    ctx_->card_at(-1, done, {(const uint8_t*) &q, sizeof q});
                }
            }
            stand_back(k, std::chrono::duration<double, std::milli>(Clock::now() - chunk_at_[k]).count());
            chunk_at_[k] = Clock::now();
            return true;
        };
    stage_prefill(n_st - 1).on_chunk = [this, end, n_st](const float* rows, int64_t T, int64_t p0, std::string& e) {
        strata::core::progress_at("reading a prompt, done up to token", p0 + T);
        const int64_t i = p0 - row_.pos;
        const int32_t next = i + T < (int64_t) chunk_.size() ? chunk_[(size_t) (i + T)] : -1;
        if (on_rows && !on_rows(seat_, row_, rows, chunk_.subspan((size_t) i, (size_t) T), p0, next, end, &stage_prefill(n_st - 1), e)) return false;
        if (ctx_->read_to) ctx_->read_to(i + T);
        return true;
    };
    sp.should_stop = nullptr;
    sp.stop_at_chunk = [this] { return ends_here(*ctx_); };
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

// On the caller's thread: the state's new end, the loan back after the read's last part, the rest given to the windows.
void ReadPath::settle(bool ok, std::string err) {
    tails_ = true;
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
    runs_.clear();
    settled_ = {};
    if (!ok) settled_ = Status::fail("qfn: " + err);
    else if (cut) settled_.stopped = true, settled_.done = read_n_;
    else if (read_n_ < n) {
        add_run(seat_, row_, chunk_, *ctx_, read_n_, ahead_);
        if (busy) busy(seat_, true);
    }
    run_rows();
}

Status ReadPath::end() {
    while (!rows_landed(runs_)) strata::exec::spin_pause();
    tails_ = busy_ = false;
    if (!runs_.empty()) {
        settled_ = ran(runs_[0], read_n_);
        if (busy) busy(seat_, false);
    }
    if (!settled_.ok) plan_conv_ = 0;
    runs_.clear();
    return settled_;
}

// The steps go on while a read's last tokens run through the windows.
bool ReadPath::landed() {
    if (!busy_) return true;
    if (open_.on) return open_landed();
    if (!lane_ && !tails_) {
        if (!done_.load(std::memory_order_acquire)) return false;
        settle_done();
    }
    return rows_landed(runs_);
}

void ReadPath::settle_done() {
    if (thr_.joinable()) thr_.join();
    if (shared_.empty()) settle(ok_, thr_err_);
    else settle_shared();
}

void ReadPath::fill_run(RowRun& r, const RowState& seat, const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx, int64_t from, int64_t ahead) {
    r.row = seat;
    r.conv = row.conv;
    r.tokens = chunk.data() + from;
    r.n = (int64_t) chunk.size() - from;
    r.pos = row.pos + from;
    if (ctx.logits != nullptr) r.dst = const_cast<float*>(ctx.logits->rows), r.on_device = ctx.logits->where != sample::Where::kHost;
    r.landed = [this, seat, row, chunk, from, ahead](int64_t i, int w, std::string& err) {
        const int64_t at = from + i, n = (int64_t) chunk.size();
        const std::span<const int32_t> part = chunk.subspan((size_t) at, (size_t) w);
        if (on_rows && window_rows &&
            !on_rows(seat, row, window_rows(seat.seat), part, row.pos + at, at + w < n ? chunk[(size_t) (at + w)] : -1, row.pos + n + ahead, nullptr, err))
            return false;
        stand(seat, row.pos + at + w, part);
        return true;
    };
}

void ReadPath::run_rows() {
    std::string err;
    if (runs_.empty()) return;
    if (!rows_begin(runs_, nullptr, err))
        for (RowRun& r : runs_) r.err = err;
}

Status ReadPath::ran(const RowRun& r, int64_t from) {
    if (!r.err.empty()) return Status::fail("qfn: " + r.err);
    if (!r.held.empty() && from + r.done == 0) return Status::wait("qfn: " + r.held);   // (nothing of the read ran)
    Status s;
    if (r.done < r.n) s.stopped = true, s.done = from + r.done;
    return s;
}

Status ReadPath::refuse(std::string err) {
    std::string e;
    if (!give_back(e)) err += "; " + e;
    return no_memory(err) ? Status::wait("qfn: " + err) : Status::fail("qfn: " + err);   // (nothing of the read ran)
}

// The read's thread starts on the host thread's one core and leaves it (generate.cpp's adm_thread_cpus).
void own_cpus() {
    strata::aux_cpus::pin_current_thread();
#if !defined(_WIN32)
    if (!strata::aux_cpus::enabled()) (void) strata::aux_cpus::place_off_host();
#endif
}

// A lone read runs on the host's thread, which is pinned to one core: the helpers it starts for every chunk (the n-gram
// rows, the expert plan) would inherit that core.  Meanwhile it runs where the read's own thread does.
struct OffHostCore {
#if defined(__linux__)
    OffHostCore() { held = sched_getaffinity(0, sizeof was, &was) == 0; own_cpus(); }
    ~OffHostCore() { if (held) (void) sched_setaffinity(0, sizeof was, &was); }
    cpu_set_t was;
    bool held = false;
#endif
};

Status ReadPath::read(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) {
    if (busy_) return Status::fail("qfn: a read is under way");
    std::string err;
    if (!start(row, chunk, ctx, false, err)) return refuse(err);
    cut_.store(false);
    // (no window runs beside this one: a read that cannot, or a host that asked for it alone)
    const bool ok = pipe_n_ == 0 || ((!land_steps || land_steps(err)) && [&] { const OffHostCore off; return run(err); }());
    settle(ok, err);
    return end();
}

Status ReadPath::begin(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) {
    if (busy_) return Status::fail("qfn: a read is under way");
    std::string err;
    if (ctx.pictures.empty() && short_left(std::max(ctx.total - row.pos, (int64_t) chunk.size()))) {
        one_ = Model::ReadPart{row, chunk, &ctx, {}};
        const Status s = begin(std::span<Model::ReadPart>(&one_, 1));
        if (!s.ok) one_ = {};
        return s;
    }
    if (!start(row, chunk, ctx, true, err)) return refuse(err);
    cut_.store(false);
    busy_ = true;
    done_.store(false);
    thr_err_.clear();
    thr_ = std::thread([this] {
        own_cpus();
        const strata::core::ReadMark reading;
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

int ReadPath::together() const { return std::max(1, strata::prefill::Prefill::batch_reads_max()); }

Status ReadPath::begin(std::span<Model::ReadPart> parts) {
    if (busy_) return Status::fail("qfn: a read is under way");
    if (parts[0].ctx->decode_share >= 0 && together() > 1) return begin_open(parts);
    // short ones at once through the windows, the others in the next call
    auto is_short = [&](const Model::ReadPart& p) { return short_left(std::max(p.ctx->total - p.row.pos, (int64_t) p.chunk.size())); };
    bool few = false;
    for (const Model::ReadPart& p : parts) few = few || is_short(p);
    lane_ = few;
    runs_.clear();
    shared_.clear();
    share_ = parts[0].ctx->decode_share;
    lone_ = false;
    // A part that is refused (memory, pictures) leaves the read, the others go on.
    std::vector<Prepared> in;
    Status refused;
    auto out = [&](Model::ReadPart& p, const std::string& err) {
        p.st = no_memory(err) ? Status::wait("qfn: " + err) : Status::fail("qfn: " + err);
        refused = p.st;
    };
    for (Model::ReadPart& p : parts) {
        p.st = {};
        const int64_t n = (int64_t) p.chunk.size();
        if (lane_ && !is_short(p)) {
            p.st.stopped = true;   // (the next call's)
            continue;
        }
        Prepared x;
        x.part = &p;
        x.ahead = std::max<int64_t>(0, p.ctx->total - (p.row.pos + n));
        x.pipe_n = lane_ ? 0 : p.ctx->logits != nullptr ? n - 1 : n;
        std::string err = p.ctx->pictures.empty() ? "" : "a shared read takes text only";
        if (err.empty() && hold(p.row, p.row.pos + n, std::max(p.ctx->total, p.row.pos + n), x.seat, err)) in.push_back(std::move(x));
        else out(p, err);
    }
    std::string err;
    if (!in.empty() && room && !room(err)) {
        for (Prepared& x : in) out(*x.part, err);
        in.clear();
    }
    // the loan: a shared chunk's slots, the K/V staging of the row that reaches furthest first
    if (!lane_) lend_together(in, out);
    if (in.empty()) {
        std::string e;
        if (!give_back(e)) return Status::fail("qfn: " + refused.message + "; " + e);
        return refused;
    }
    for (Prepared& x : in) {
        Shared& s = shared_.emplace_back();
        s.part = x.part, s.seat = std::move(x.seat), s.ahead = x.ahead, s.pipe_n = x.pipe_n;
    }
    cut_.store(false);
    if (lane_) {
        for (Shared& s : shared_) add_run(s.seat, s.part->row, s.part->chunk, *s.part->ctx, 0, s.ahead), busy(s.seat, true);
        busy_ = true;
        if (!rows_begin(runs_, stop, err))
            for (RowRun& r : runs_) r.err = err;
        return {};
    }
    std::vector<Shared*> by_reach;
    for (Shared& s : shared_)
        if (s.pipe_n > 0) by_reach.push_back(&s);
    for (Shared* s : by_reach) take_seat(s->seat, share_ >= 0);
    busy_ = true;
    done_.store(by_reach.empty());
    if (!by_reach.empty())
        thr_ = std::thread([this] {
            own_cpus();
            const strata::core::ReadMark reading;
            const OnDevice on(st_.primary_device);
            try {
                run_shared();
            } catch (const std::exception& x) {
                for (Shared& s : shared_)
                    if (!s.failed.exchange(true)) s.err = std::string("the prompt read failed: ") + x.what();
            }
            done_.store(true, std::memory_order_release);
        });
    return {};
}

void ReadPath::lend_together(std::vector<Prepared>& in, const std::function<void(Model::ReadPart&, const std::string&)>& out) {
    auto reach = [](const Prepared& x) { return x.part->row.pos + x.pipe_n + x.ahead; };
    for (;;) {
        int64_t tokens = 0;
        std::vector<Prepared*> by;
        for (Prepared& x : in)
            if (x.pipe_n > 0) tokens += x.pipe_n + x.ahead, by.push_back(&x);
        std::sort(by.begin(), by.end(), [&](const Prepared* a, const Prepared* b) { return reach(*a) > reach(*b); });
        std::string err;
        const auto no = std::find_if(by.begin(), by.end(), [&](const Prepared* x) { return !lend(tokens, reach(*x), x->seat, err); });
        if (no == by.end()) return;
        out(*(*no)->part, err);
        in.erase(in.begin() + (*no - in.data()));
        std::string e;
        if (give_back(e)) continue;   // (a new loan, for the rest)
        for (Prepared& x : in) out(*x.part, e);
        return in.clear();
    }
}

// A piece of every row's part with none waiting before the first card, until one of them has all of its own fed.
void ReadPath::run_shared() {
    strata::prefill::Prefill& sp = prompt.sp;
    const size_t n_st = shared_.front().seat.stages.size();
    int rows = 0;
    for (const Shared& s : shared_) rows += s.pipe_n > 0 ? 1 : 0;
    const strata::prefill::Prefill::BatchFast bf = strata::prefill::Prefill::batch_fast();
    const int64_t fast = bf.tokens;
    auto urgent = [&](const Shared& s) { return fast > 0 && s.pipe_n > 0 && s.pipe_n + s.ahead <= fast; };
    const bool any_urgent = std::any_of(shared_.begin(), shared_.end(), urgent);
    const int64_t piece = std::min(std::max<int64_t>(256, sp.batch_budget() / std::max(1, rows)), turn_chunk());
    auto halt = [&] { return ends_here(*shared_.front().part->ctx); };
    for (size_t k = 0; k < n_st; ++k) stage_prefill(k).between_chunks = [this, k](double ms) { stand_back(k, ms); };
    const auto t0 = Clock::now();
    bool last = false;   // (a row has all of its part queued, or one failed)
    while (!last && !halt()) {
        std::vector<std::shared_ptr<strata::prefill::PromptJob>> jobs;
        for (Shared& s : shared_) {
            last = last || s.failed.load();
            if (s.fed >= s.pipe_n || sp.jobs_queued_for(s.seat.stages[0]) > 0) continue;
            const int64_t a = s.fed, z = std::min(s.pipe_n, a + (any_urgent && !urgent(s) ? std::min(piece, std::max<int64_t>(1, bf.share)) : piece));
            auto j = std::make_shared<strata::prefill::PromptJob>();
            j->tokens.assign(s.part->chunk.begin() + a, s.part->chunk.begin() + z);
            j->pos0 = s.part->row.pos + a;
            j->urgent = urgent(s);
            j->sessions.assign(s.seat.stages.begin(), s.seat.stages.end());
            j->should_stop = [&s] { return s.failed.load(); };
            j->on_chunk = [this, &s, n_st](const float* R, int64_t T, int64_t p0, std::string& e) {
                const std::span<const int32_t> c = s.part->chunk;
                const int64_t i = p0 - s.part->row.pos;
                strata::core::progress_at("reading several prompts, one done up to token", p0 + T);
                strata::core::progress_beat();
                if (on_rows && !on_rows(s.seat, s.part->row, R, c.subspan((size_t) i, (size_t) T), p0,
                                        i + T < (int64_t) c.size() ? c[(size_t) (i + T)] : -1,
                                        s.part->row.pos + (int64_t) c.size() + s.ahead, &stage_prefill(n_st - 1), e))
                    return false;
                s.done.store(i + T, std::memory_order_release);
                return true;
            };
            j->on_done = [&s](bool ok, const std::string& e) {
                if (!ok) {
                    std::lock_guard lk(s.mu);
                    if (!s.failed.exchange(true)) s.err = e;
                }
                s.inflight.fetch_sub(1);
            };
            s.inflight.fetch_add(1);
            s.fed = z;
            last = last || z == s.pipe_n;
            jobs.push_back(std::move(j));
        }
        if (!jobs.empty()) sp.enqueue(std::move(jobs));
        else if (!last) std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    while (sp.jobs_pending() > 0 && !halt()) std::this_thread::sleep_for(std::chrono::microseconds(200));
    if (halt())   // (what the first card has not begun is read in the next call)
        for (Shared& s : shared_)
            s.inflight.fetch_sub((int) sp.withdraw([&](const strata::prefill::PromptJob& j) { return j.sessions[0] == s.seat.stages[0]; }).size());
    sp.drain_jobs();
    for (Shared& s : shared_)
        while (s.inflight.load() > 0) std::this_thread::sleep_for(std::chrono::microseconds(100));
    for (size_t k = 0; k < n_st; ++k) stage_prefill(k).between_chunks = nullptr;
    chunk_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    std::string e;
    seat_ = shared_.front().seat;
    if (!sync(e))
        for (Shared& s : shared_)
            if (!s.failed.exchange(true)) s.err = e;
}

bool ReadPath::part_over(Model::ReadPart& part) {
    if (busy_ && open_.on) {
        for (const std::shared_ptr<Shared>& s : open_.parts)
            if (s->part == &part) return open_over(*s);
        return false;
    }
    if (!busy_ || !lane_ || runs_.size() != shared_.size()) return false;
    for (size_t i = 0; i < shared_.size(); ++i) {
        Shared& s = shared_[i];
        if (s.part != &part) continue;
        if (s.over) return true;
        const RowRun& r = runs_[i];
        if (!r.err.empty() || !r.held.empty() || r.done < r.n) return false;   // (one that failed ends with the call)
        part.st = {};
        busy(s.seat, false);
        return s.over = true;
    }
    return false;
}

Status ReadPath::end_shared() {
    if (lane_) {
        while (!rows_landed(runs_)) strata::exec::spin_pause();
        size_t i = 0;
        for (Shared& s : shared_) {
            const RowRun& r = runs_[i++];
            if (s.over) continue;
            busy(s.seat, false);
            s.part->st = ran(r, 0);
        }
        const Status one = one_.ctx != nullptr ? one_.st : Status{};
        one_ = {};
        runs_.clear();
        shared_.clear();
        lane_ = busy_ = false;
        return one;
    }
    while (!rows_landed(runs_)) strata::exec::spin_pause();
    size_t i = 0;
    for (Shared& s : shared_)
        if (s.skip) {
            s.part->st = ran(runs_[i++], s.done.load());
            if (busy) busy(s.seat, false);
        }
    runs_.clear();
    shared_.clear();
    tails_ = busy_ = false;
    plan_conv_ = 0;
    return {};
}

void ReadPath::settle_shared() {
    tails_ = true;
    bool more = false;
    runs_.clear();
    for (Shared& s : shared_) {
        const int64_t got = s.done.load();
        if (s.pipe_n > 0) {
            if (busy) busy(s.seat, false);
            if (!s.failed) stand(s.seat, s.part->row.pos + got, s.part->chunk.first((size_t) got));
        }
        more = more || (!s.failed && (got < s.pipe_n || s.ahead > 0));
    }
    loan_at_ = Clock::now();
    std::string e;
    const bool back = (more && !halted()) || give_back(e);
    for (Shared& s : shared_) {
        const int64_t got = s.done.load();
        Status& st = s.part->st = {};
        if (s.failed || !back) st = Status::fail("qfn: " + (s.failed ? s.err : e));
        else if (got < s.pipe_n) st.stopped = true, st.done = got;
        else if (got < (int64_t) s.part->chunk.size()) {
            add_run(s.seat, s.part->row, s.part->chunk, *s.part->ctx, got, s.ahead);
            s.skip = true;
            if (busy) busy(s.seat, true);
        }
    }
    run_rows();
}

Status ReadPath::finish() {
    if (!busy_) return {};
    if (open_.on) return end_open();
    if (!lane_ && !tails_) settle_done();
    return shared_.empty() ? end() : end_shared();
}

// ---- a call others join

// The loan as it stands does for a read of `tokens` more that reaches `reach` (its chunks are pieces: 1K of buffers will do).
bool ReadPath::covers(int64_t tokens, int64_t reach, const RowState& seat) {
    const int64_t want = std::min<int64_t>(prompt.lend_want(tokens), 1024);
    for (size_t k = 0; k < prompt.pf_parts.size(); ++k) {
        const PromptPath::PfPart& p = prompt.pf_parts[k];
        if (p.first >= 0 && (!lent_ || want > p.lent_chunk || !prompt.stage_covers(p, reach, seat.stages[k]))) return false;
    }
    return true;
}

Status ReadPath::begin_open(std::span<Model::ReadPart> parts) {
    share_ = parts[0].ctx->decode_share;
    lone_ = false;
    std::vector<Prepared> in;
    Status refused;
    auto out = [&](Model::ReadPart& p, const std::string& err) {
        p.st = no_memory(err) ? Status::wait("qfn: " + err) : Status::fail("qfn: " + err);
        refused = p.st;
    };
    for (Model::ReadPart& p : parts) {
        p.st = {};
        const int64_t n = (int64_t) p.chunk.size(), total = std::max(p.ctx->total, p.row.pos + n);
        Prepared x;
        x.part = &p;
        x.ahead = total - (p.row.pos + n);
        x.pipe_n = short_left(total - p.row.pos) ? 0 : p.ctx->logits != nullptr ? n - 1 : n;
        std::string err = p.ctx->pictures.empty() ? "" : "a shared read takes text only";
        if (err.empty() && hold(p.row, p.row.pos + n, total, x.seat, err)) in.push_back(std::move(x));
        else out(p, err);
    }
    std::string err;
    if (!in.empty() && room && !room(err)) {
        for (Prepared& x : in) out(*x.part, err);
        in.clear();
    }
    lend_together(in, out);
    if (in.empty()) {
        std::string e;
        if (!give_back(e)) return Status::fail("qfn: " + refused.message + "; " + e);
        return refused;
    }
    cut_.store(false);
    open_.on = busy_ = true;
    open_.more = false;
    open_.yield = parts[0].ctx->yield;
    bool any = false;
    for (Prepared& x : in) {
        auto s = std::make_shared<Shared>();
        s->part = x.part, s->seat = std::move(x.seat), s->ahead = x.ahead, s->pipe_n = x.pipe_n;
        if (s->pipe_n > 0) take_seat(s->seat, true), any = true;
        else open_tail(*s, 0);
        open_.parts.push_back(std::move(s));
    }
    open_.closed = !any;
    done_.store(!any);
    if (any)
        thr_ = std::thread([this] {
            own_cpus();
            const strata::core::ReadMark reading;
            const OnDevice on(st_.primary_device);
            try {
                run_open();
            } catch (const std::exception& x) {
                std::lock_guard lk(open_.mu);
                open_.closed = true;
                for (const std::shared_ptr<Shared>& s : open_.parts)
                    if (s->pipe_n > 0 && !s->over && !s->failed.exchange(true)) s->err = std::string("the prompt read failed: ") + x.what();
            }
            done_.store(true, std::memory_order_release);
        });
    return {};
}

bool ReadPath::join(Model::ReadPart& part) {
    if (!busy_ || !open_.on || halted() || cut_.load() || !part.ctx->pictures.empty()) return false;
    const int64_t n = (int64_t) part.chunk.size(), total = std::max(part.ctx->total, part.row.pos + n);
    auto s = std::make_shared<Shared>();
    s->part = &part;
    s->ahead = total - (part.row.pos + n);
    s->pipe_n = short_left(total - part.row.pos) ? 0 : part.ctx->logits != nullptr ? n - 1 : n;
    {
        std::lock_guard lk(open_.mu);
        std::erase_if(open_.parts, [](const std::shared_ptr<Shared>& x) { return x->over; });
        if ((int) open_.parts.size() >= together() || (s->pipe_n > 0 && open_.closed)) return false;
    }
    std::string err;
    if (!hold(part.row, part.row.pos + n, total, s->seat, err) || (room && !room(err))) return false;
    part.st = {};
    if (s->pipe_n == 0) {
        open_tail(*s, 0);
        std::lock_guard lk(open_.mu);
        open_.parts.push_back(std::move(s));
        return true;
    }
    if (!covers(s->pipe_n + s->ahead, total, s->seat)) return false;
    std::lock_guard lk(open_.mu);
    if (open_.closed) return false;
    take_seat(s->seat, true);
    open_.parts.push_back(std::move(s));
    return true;
}

std::shared_ptr<strata::prefill::PromptJob> ReadPath::job_of(std::shared_ptr<Shared> s, int64_t a, int64_t z, bool urgent) {
    auto j = std::make_shared<strata::prefill::PromptJob>();
    j->tokens.assign(s->part->chunk.begin() + a, s->part->chunk.begin() + z);
    j->pos0 = s->part->row.pos + a;
    j->urgent = urgent;
    j->sessions.assign(s->seat.stages.begin(), s->seat.stages.end());
    j->should_stop = [s] { return s->failed.load(); };
    j->on_chunk = [this, s](const float* R, int64_t T, int64_t p0, std::string& e) {
        const std::span<const int32_t> c = s->part->chunk;
        const int64_t i = p0 - s->part->row.pos;
        strata::core::progress_at("reading several prompts, one done up to token", p0 + T);
        strata::core::progress_beat();
        if (on_rows && !on_rows(s->seat, s->part->row, R, c.subspan((size_t) i, (size_t) T), p0, i + T < (int64_t) c.size() ? c[(size_t) (i + T)] : -1,
                                s->part->row.pos + (int64_t) c.size() + s->ahead, &stage_prefill(s->seat.stages.size() - 1), e))
            return false;
        if (s->part->ctx->read_to) s->part->ctx->read_to(i + T);
        s->done.store(i + T, std::memory_order_release);
        return true;
    };
    j->on_done = [s](bool ok, const std::string& e) {
        if (!ok) {
            std::lock_guard lk(s->mu);
            if (!s->failed.exchange(true)) s->err = e;
        }
        s->inflight.fetch_sub(1);
    };
    return j;
}

// A piece of every part with none waiting before the first card, until all of them are read (or one failed, or the call is to end).
void ReadPath::run_open() {
    strata::prefill::Prefill& sp = prompt.sp;
    const size_t n_st = st_.stages.size() + 1;
    const strata::prefill::Prefill::BatchFast bf = strata::prefill::Prefill::batch_fast();
    auto urgent = [&](const Shared& s) { return bf.tokens > 0 && s.pipe_n + s.ahead <= bf.tokens; };
    auto halt = [&] { return halted() || cut_.load(std::memory_order_acquire) || (open_.yield != nullptr && open_.yield->load(std::memory_order_acquire)); };
    auto to_feed = [](const Shared& s) { return !s.over && s.fed < s.pipe_n; };
    for (size_t k = 0; k < n_st; ++k) stage_prefill(k).between_chunks = [this, k](double ms) { stand_back(k, ms); };
    const auto t0 = Clock::now();
    std::vector<std::shared_ptr<Shared>> mine;   // those the thread has fed
    for (bool ends = false; !ends;) {
        std::vector<std::shared_ptr<strata::prefill::PromptJob>> jobs;
        {
            std::lock_guard lk(open_.mu);
            int rows = 0;
            bool live = false, any_urgent = false;
            ends = halt();
            for (const std::shared_ptr<Shared>& s : open_.parts) {
                ends = ends || s->failed.load();
                live = live || to_feed(*s) || s->inflight.load() > 0;
                if (to_feed(*s)) ++rows, any_urgent = any_urgent || urgent(*s);
            }
            ends = ends || !live;
            if (ends) open_.closed = true;
            const int64_t t = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
            const bool steps = t - step_ns_.load(std::memory_order_relaxed) < 1'000'000'000;   // (nobody decodes any more: larger pieces)
            const int64_t piece = std::min(std::max<int64_t>(256, sp.batch_budget() / std::max(1, rows)), steps ? turn_chunk() : std::min<int64_t>(sp.chunk(), 2048));
            for (const std::shared_ptr<Shared>& s : open_.parts) {
                if (ends || !to_feed(*s) || sp.jobs_queued_for(s->seat.stages[0]) > 0) continue;
                const int64_t a = s->fed;
                const int64_t z = std::min(s->pipe_n, a + (any_urgent && !urgent(*s) ? std::min(piece, std::max<int64_t>(1, bf.share)) : piece));
                if (a == 0) mine.push_back(s);
                s->inflight.fetch_add(1);
                s->fed = z;
                jobs.push_back(job_of(s, a, z, urgent(*s)));
            }
        }
        if (!jobs.empty()) sp.enqueue(std::move(jobs));
        else if (!ends) std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    // what the first card has not begun is read in the next call (by job: a chat may have come back with its next part)
    for (const std::shared_ptr<strata::prefill::PromptJob>& j : sp.withdraw([](const strata::prefill::PromptJob&) { return true; })) j->on_done(true, {});
    sp.drain_jobs();
    for (const std::shared_ptr<Shared>& s : mine)
        while (s->inflight.load() > 0) std::this_thread::sleep_for(std::chrono::microseconds(100));
    for (size_t k = 0; k < n_st; ++k) stage_prefill(k).between_chunks = nullptr;
    chunk_ms_ = std::min(2000.0, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
}

void ReadPath::open_tail(Shared& s, int64_t from) {
    fill_run(s.run.emplace_back(), s.seat, s.part->row, s.part->chunk, *s.part->ctx, from, s.ahead);
    if (busy) busy(s.seat, true);
    std::string err;
    if (!rows_begin(s.run, stop, err)) s.run[0].err = err;
}

// On the host's thread: a part whose pieces are all read goes on through the windows; true: it is through.
bool ReadPath::open_over(Shared& s) {
    if (s.over) return true;
    const int64_t n = (int64_t) s.part->chunk.size();
    if (s.run.empty()) {
        {
            std::lock_guard lk(open_.mu);
            if (s.fed < s.pipe_n) return false;
        }
        if (s.inflight.load() > 0 || s.failed.load() || s.done.load() < s.pipe_n) return false;
        if (busy) busy(s.seat, false);
        stand(s.seat, s.part->row.pos + s.pipe_n, s.part->chunk.first((size_t) s.pipe_n));
        loan_at_ = Clock::now();
        if (s.pipe_n < n) return open_tail(s, s.pipe_n), false;
    } else {
        const RowRun& r = s.run[0];
        if (!r.err.empty() || !r.held.empty() || !rows_landed(s.run) || r.done < r.n || !r.err.empty()) return false;   // (one that failed ends with the call)
        if (busy) busy(s.seat, false);
    }
    s.part->st = {};
    open_.more = open_.more || s.ahead > 0;
    std::lock_guard lk(open_.mu);
    return s.over = true;
}

bool ReadPath::open_landed() {
    bool all = done_.load(std::memory_order_acquire);
    for (const std::shared_ptr<Shared>& s : open_.parts) {
        if (open_over(*s)) continue;
        if (!s->run.empty()) {
            if (!rows_landed(s->run)) all = false;
            else if (const RowRun& r = s->run[0]; !r.err.empty() || !r.held.empty()) cut_.store(true);
            else if (r.done >= r.n) all = false;   // (through since: open_over() says so next time)
        } else if (!s->failed.load() && s->done.load() >= s->pipe_n) all = false;
    }
    return all;
}

Status ReadPath::end_open() {
    if (!done_.load()) cut_.store(true);
    if (thr_.joinable()) thr_.join();
    while (!open_landed()) strata::exec::spin_pause();
    tails_ = false;
    std::string e, lost;
    if (!sync(e)) lost = e;
    bool more = open_.more;
    for (const std::shared_ptr<Shared>& s : open_.parts) {
        if (s->over) continue;
        if (busy) busy(s->seat, false);
        const int64_t got = s->done.load();
        if (s->run.empty() && !s->failed) stand(s->seat, s->part->row.pos + got, s->part->chunk.first((size_t) got));
        more = more || !s->failed;
    }
    loan_at_ = Clock::now();
    const bool back = (more && !halted()) || give_back(e);
    for (const std::shared_ptr<Shared>& s : open_.parts) {
        if (s->over) continue;
        Status& st = s->part->st = {};
        if (s->failed || !back || !lost.empty()) st = Status::fail("qfn: " + (s->failed ? s->err : e));
        else if (!s->run.empty()) st = ran(s->run[0], s->pipe_n);
        else st.stopped = true, st.done = s->done.load();
    }
    open_.parts.clear();
    open_.on = busy_ = false;
    plan_conv_ = 0;
    const Status one = one_.ctx != nullptr ? one_.st : Status{};
    one_ = {};
    return one;
}

}  // namespace saguaro::model::qfn
