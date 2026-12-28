// models/qfn/qfn_step.cpp - see qfn_step.hpp.  pump(), the commits and the doorbell thread are generate.cpp's (pump,
// pm_verdict, adm_run's Bells).
#include "saguaro/mem/gpu_queues.hpp"
#include "saguaro_qfn/core/mem_route.hpp"
#include "qfn_faults.hpp"
#include "qfn_step.hpp"

#include "saguaro_qfn/core/on_device.hpp"
#include "saguaro_qfn/core/verify.hpp"
#include "saguaro_qfn/platform/aux_cpus.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>

namespace saguaro::model::qfn {

using strata::core::OnDevice;

StepPipe::~StepPipe() {
    if (s_.stages.empty()) return;
    timing_line();
    if (aheads_ > 0)
        std::fprintf(stderr, "[host] qfn: spec_pipe: %lld windows ahead, %lld kept\n", (long long) aheads_, (long long) aheads_kept_);
    read_beside(false);
    const OnDevice on(s_.stages.back()->device());
    if (copy_ != nullptr && copy_mine_) (void) cudaStreamDestroy(copy_);
    if (res_ != nullptr) (void) strata::mem_route::routed_cudaFree(res_);
}

bool StepPipe::init(const Setup& s, std::string& err) {
    s_ = s;
    const int n = (int) s_.stages.size(), seats = s_.state->seats();
    pool_ = s_.split != nullptr ? &drive_pool_split : &drive_pool_multi;
    pool_user_ = s_.split != nullptr ? (void*) s_.split : (void*) s_.drive;
    on_.assign((size_t) n, nullptr);
    lanes_.resize((size_t) n);
    for (int k = 0; k < n; ++k) base_.push_back(k);
    seats_.resize((size_t) seats);
    for (int k = 0; k < n; ++k) {
        std::vector<strata::core::SessionState*> ses;
        for (int i = 0; i < seats; ++i) ses.push_back(&s_.state->session((size_t) k, i));
        if (!stage(k).init_slots(ses, err)) return false;
        stage(k).set_graph_room(kCardRoom);   // (a launch on a full card ends the engine)
    }
    const OnDevice on(stage(n - 1).device());
    const size_t bytes = (size_t) seats * (size_t) kRows * (size_t) s_.residual * sizeof(float);
    if ((copy_ = saguaro::mem::host_wait_stream(stage(n - 1).device(), copy_mine_)) == nullptr ||
        strata::mem_route::routed_cudaMalloc((void**) &res_, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "no VRAM for the last layer's rows of " + std::to_string(seats) + " chats";
        return false;
    }
    if (s_.serving != nullptr && !s_.serving->sv.empty())   // the stages' threads serve the windows
        for (int k = 0; k < n; ++k) {
            stage(k).set_external_serve(true);
            s_.serving->sv[(size_t) k]->serving.store(true, std::memory_order_release);
        }
    else
        s_.serving = nullptr;
    return true;
}

bool StepPipe::reserve(const StepShape& largest, std::string& err) {
    if (largest.width > kRows) {
        err = "a window holds " + std::to_string(kRows) + " tokens of a chat, the step asks for " + std::to_string(largest.width);
        return false;
    }
    const int per = per_window(largest.width);
    lane_windows_ = (largest.rows + per - 1) / per;
    if (lanes() > 1 && (lanes() * lane_windows_ + lanes()) * kRows > s_.handoff_rows) {   // (a window a stage more: the prompts')
        err = "the hand-off holds " + std::to_string(s_.handoff_rows) + " rows, the steps need " +
              std::to_string((lanes() * lane_windows_ + lanes()) * kRows);
        return false;
    }
    if (largest.width > 1)   // a drafted window's commit inputs, while the next windows run
        for (strata::core::Verifier* v : s_.stages)
            if (!v->reserve_deferred((s_.chats + per - 1) / per + lanes(), err)) return false;
    return true;
}

void step_mark(const char* what, int lane) {
    struct Marks {
        const char* file = std::getenv("SAGUARO_QFN_STEP_TRACE");
        struct Mark { int64_t us; const char* what; int lane; };
        std::vector<Mark> at;
        ~Marks() {
            FILE* const f = file != nullptr ? std::fopen(file, "w") : nullptr;
            if (f == nullptr) return;
            for (const Mark& m : at) std::fprintf(f, "%lld %s %d\n", (long long) m.us, m.what, m.lane);
            std::fclose(f);
        }
    };
    static Marks marks;
    if (marks.file == nullptr || marks.at.size() >= 400000) return;
    marks.at.push_back({std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(), what, lane});
}

void StepPipe::timing_line() {
    const strata::core::ExpertDispatch& d = s_.drive->d;
    const double n = (double) told_.windows, vram = (double) (d.cache_hits - told_.vram), pcie = (double) (d.offload_entries - told_.pcie),
                 cpu = (double) (d.multi_entries - told_.cpu), all = std::max(vram + pcie + cpu, 1.0);
    const std::string more = (aheads_ > 0 ? "; ahead " + std::to_string(aheads_) + (ahead_copied ? " (" + std::to_string(ahead_copied()) + " copied)" : "") + ", kept " + std::to_string(aheads_kept_) : std::string()) +
                             (told_more ? told_more() : std::string());
    if (told_.windows >= 8)
        std::fprintf(stderr, "[host] qfn: %lld windows of %.2f rows, %.1f ms launch to picks; routed entries: VRAM %.1f%%, PCIe %.1f%%, CPU %.1f%%%s\n",
                     (long long) told_.windows, (double) told_.rows / n, told_.ms / n, 100 * vram / all, 100 * pcie / all, 100 * cpu / all,
                     more.c_str());
    told_ = {0, 0, (int64_t) d.cache_hits, (int64_t) d.offload_entries, (int64_t) d.multi_entries, 0, told_.last};
}

bool StepPipe::begin(int lane, const Step& step, StepOut& out, std::string& err) {
    step_mark("begin", lane);
    Lane& l = lanes_[(size_t) lane];
    if (l.left > 0) {
        err = "the lane is still at work";
        return false;
    }
    if (l.open) {   // (its caller never settled the step before: every chat keeps the token it was sent)
        const std::vector<int> one(l.rows.size(), 1);
        if (!keep(lane, one, err)) return false;
    }
    const int R = (int) step.rows.size(), W = step.shape.width, per = per_window(W);
    if (R < 1 || W < 1 || W > kRows || (R + per - 1) / per > lane_windows_ || step.tokens.size() != (size_t) R * (size_t) W) {
        err = "a step of " + std::to_string(R) + " x " + std::to_string(W) + " was not reserved";
        return false;
    }
    if (out.logits.rows == nullptr || out.logits.vocab != s_.vocab) {
        err = "the logits window holds " + std::to_string(out.logits.vocab) + " tokens a row, the model has " + std::to_string(s_.vocab);
        return false;
    }
    if (told_.windows >= 1000 || (windows_.empty() && told_.windows > 0 && std::chrono::steady_clock::now() - told_.last > std::chrono::milliseconds(700))) timing_line();
    if (step_begins && !step_begins(err)) return false;
    // the window ahead is this step's, or it was a wrong guess
    const auto is_ahead = [&] {
        if (!ahead_.w || !ahead_.kept || R != 1 || W != ahead_.w->S) return false;
        const SeqView& v = step.rows[0];
        for (size_t k = 0; k < lanes_.size(); ++k)
            if (lanes_[k].open) return false;
        return v.conv == ahead_.conv && v.pos == ahead_.w->pos[0] && std::equal(step.tokens.begin(), step.tokens.end(), ahead_.w->tok);
    };
    bool take = is_ahead();
    if (!take && !drop_ahead(err)) return false;
    verdict_ = -1;
    l.rows.assign((size_t) R, {});
    l.hbases.clear();
    l.err.clear();
    l.width = W;
    l.out = &out;
    out.bad.clear();
    for (int r = 0; r < R; ++r) {
        LaneRow& x = l.rows[(size_t) r];
        const SeqView& v = step.rows[(size_t) r];
        bool settled = take || settle(v.conv, err);   // (taken: its last commit is waited for at the launch)
        bool held = settled && s_.hold(v, v.pos + W, x.state, err);
        if (take && (!held || !ahead_.w || seats_[(size_t) x.state.seat].version != x.state.version)) {   // (its memory moved)
            take = false;
            std::string e;
            settled = drop_ahead(held ? err : e) && settle(v.conv, held ? err : e);
        }
        if (!settled || !held) {
            out.lost = !settled || x.state.lost;
            for (int q = 0; q < r; ++q) s_.state->busy(l.rows[(size_t) q].state, false);
            l.rows.clear();
            out.refused = r;
            return false;
        }
        s_.state->busy(x.state, true);
        if (s_.turbo) s_.turbo(v, x.state);
        x.view = v;
        x.pos = v.pos;
        x.tok = step.tokens.data() + (size_t) r * (size_t) W;
        graphs_of(x.state, v.conv);
    }
    if (take) {
        stage(0).spec_accept(ahead_.hbase);
        ++aheads_kept_;
        Window& w = *ahead_.w;
        w.lane = lane;
        for (int c = 0; c < W; ++c) w.cell[c] = (size_t) c;
        if (hbase_of(lane, 0) != w.hbase) std::swap(base_[0], base_[1]);   // (it ran on the other lane's hand-off rows)
        l.rows[0].hbase = w.hbase;
        l.hbases.push_back(w.hbase);
        l.left = 1;
        windows_.push_back(std::move(ahead_.w));
        ahead_ = {};
        l.open = true;
        (void) pump(false);
        return true;
    }
    // by seat: the same chats make the same windows, whatever order the host names them in
    std::vector<int> order((size_t) R);
    for (int r = 0; r < R; ++r) order[(size_t) r] = r;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return l.rows[(size_t) a].state.seat < l.rows[(size_t) b].state.seat; });
    for (int at = 0; at < R; at += per) {
        auto w = std::make_unique<Window>();
        w->lane = lane;
        w->hbase = hbase_of(lane, at / per);
        w->drafts = W > 1;
        for (int i = at; i < std::min(R, at + per); ++i) {
            LaneRow& x = l.rows[(size_t) order[(size_t) i]];
            x.hbase = w->hbase;
            for (int c = 0; c < W; ++c, ++w->S) {
                w->rows[w->S] = x.state.seat;
                w->tok[w->S] = x.tok[c];
                w->pos[w->S] = x.pos + c;
                w->cell[w->S] = (size_t) order[(size_t) i] * (size_t) W + (size_t) c;
            }
        }
        l.hbases.push_back(w->hbase);
        windows_.push_back(std::move(w));
        ++l.left;
    }
    l.open = true;
    (void) pump(false);   // (a failure is the lane's, told at finish())
    return true;
}

void StepPipe::graphs_of(const RowState& row, uint64_t conv) {
    Seat& seat = seats_[(size_t) row.seat];
    if (seat.version != row.version) {   // they were captured over other addresses
        for (strata::core::Verifier* v : s_.stages) v->slot_moved(row.seat);
        seat.version = row.version;
    }
    seat.conv = conv;
    seat.hbase = -1;
}

bool StepPipe::rows_begin(std::span<RowRun> runs, const std::atomic<bool>* stop, std::string& err) {
    if (!runs_.empty()) return err = "prompt rows are under way", false;
    if (!drop_ahead(err)) return false;
    for (RowRun& r : runs) {
        if (!settle(r.conv, err)) return false;
        graphs_of(r.row, 0);
        for (strata::core::SessionState* u : r.row.stages) u->turbo_drop = u->turbo_skip = 0;   // (a read is exact)
    }
    runs_ = runs;
    runs_stop_ = stop;
    runs_on_ = 0;
    (void) pump(false);
    return true;
}

bool StepPipe::rows_landed() {
    if (runs_.empty()) return true;
    (void) pump(false);
    if (runs_on_ > 0) return false;
    const bool stopped = runs_stop_ != nullptr && runs_stop_->load(std::memory_order_acquire);
    for (const RowRun& r : runs_)
        if (r.err.empty() && r.held.empty() && r.fed < r.n && !stopped) return false;
    runs_ = {};
    rest();
    return true;
}

void StepPipe::rest() {
    if (!idle() || told_quiet_) return;
    told_quiet_ = true;
    if (quiet) quiet();
}

// The next windows of the runs: what is left in one when it fits, else a run after the other.
void StepPipe::feed_runs() {
    const auto open = [](const RowRun& r) { return r.err.empty() && r.held.empty(); };
    while (!runs_.empty() && runs_on_ < lanes() && !(runs_stop_ != nullptr && runs_stop_->load(std::memory_order_acquire))) {
        int64_t left = 0;
        for (const RowRun& r : runs_) left += open(r) ? r.n - r.fed : 0;
        if (left <= 0) return;
        auto w = std::make_unique<Window>();
        w->lane = -1;
        const int turn = runs_seq_++ % lanes();
        w->hbase = (lanes() * lane_windows_ + turn) * kRows;
        // each hand-off buffer has runs of its own while they last: a window's graph is captured for seat and buffer
        bool own = false;
        for (size_t i = (size_t) turn; i < runs_.size(); i += (size_t) lanes()) own = own || (open(runs_[i]) && runs_[i].fed < runs_[i].n);
        for (size_t i = 0; i < runs_.size(); ++i) {
            RowRun& r = runs_[i];
            if (!open(r) || (own && left > kRows && (int) i % lanes() != turn)) continue;
            for (; r.fed < r.n && w->S < kRows; ++r.fed, ++w->S) {
                w->rows[w->S] = r.row.seat;
                w->tok[w->S] = r.tokens[r.fed];
                w->pos[w->S] = r.pos + r.fed;
                w->cell[w->S] = (size_t) r.fed;
                w->run[w->S] = (int) i;
            }
            if (w->S > 0 && left > kRows) break;
        }
        windows_.push_back(std::move(w));
        ++runs_on_;
    }
}

bool StepPipe::logits_down(int t, float* host) {
    strata::core::Verifier& v = stage(lanes() - 1);
#if defined(SAGUARO_GPU_METAL)
    return v.copy_logits(t, host);
#else
    return cudaMemcpyAsync(host, v.device_logits(t), (size_t) s_.vocab * sizeof(float), cudaMemcpyDeviceToHost, copy_) == cudaSuccess;
#endif
}

bool StepPipe::land_runs(Window& w, std::string& err) {
    strata::core::Verifier& v = stage(lanes() - 1);
    const OnDevice on(v.device());
    const size_t row = (size_t) s_.vocab, res = (size_t) s_.residual;
    const float* const R = v.final_R_all();
    bool ok = true;
    for (int t = 0, c = 0; t < w.S && ok; ++t) {
        c = t > 0 && w.run[t] == w.run[t - 1] ? c + 1 : 0;
        RowRun& r = runs_[(size_t) w.run[t]];
        if (v.nonfinite_in(t) && r.err.empty()) r.err = "non-finite logits (#879) at position " + std::to_string(w.pos[t]);
        if (r.dst != nullptr && (int64_t) w.cell[t] + 1 == r.n)
            ok = r.on_device ? cudaMemcpyAsync(r.dst, v.device_logits(t), row * sizeof(float), cudaMemcpyDeviceToDevice, copy_) == cudaSuccess
                             : logits_down(t, r.dst);
        if (ok && R != nullptr)
            ok = cudaMemcpyAsync(const_cast<float*>(residuals(w.rows[t])) + (size_t) c * res, R + (size_t) t * res, res * sizeof(float),
                                 cudaMemcpyDeviceToDevice, copy_) == cudaSuccess;
    }
    if (!ok || cudaStreamSynchronize(copy_) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "the logits could not be copied";
        return false;
    }
    for (int t = 0; t < w.S;) {
        RowRun& r = runs_[(size_t) w.run[t]];
        int n = 1;
        while (t + n < w.S && w.run[t + n] == w.run[t]) ++n;
        if (r.err.empty()) r.done = (int64_t) w.cell[t] + n;
        if (r.err.empty() && r.landed && !r.landed((int64_t) w.cell[t], n, r.err) && r.err.empty()) r.err = "the drafter's rows failed";
        t += n;
    }
    return true;
}

bool StepPipe::commit_ran(int hbase) {
    for (strata::core::Verifier* v : s_.stages)
        if (!v->batch_launch_ready(hbase)) return false;
    return true;
}

bool StepPipe::launch(Window& w) {
    strata::core::Verifier& v = stage(w.stage);
    if (!v.batch_launch_ready(w.hbase)) return true;   // (its last commit still reads the rows this launch writes)
    std::string err;
    if (std::all_of(windows_.begin(), windows_.end(), [](const auto& x) { return !x->on && x->stage == 0; })) {   // none under way
        s_.drive->d.failed = false;
        if (quiet_launch && !quiet_launch(err)) {
            wreck(err);
            return false;
        }
    }
    if (!v.batch_launch_rows(w.rows, w.S, w.hbase, w.tok, w.pos, w.drafts, err)) {
        if (refused_for_memory(err)) {
            refuse(w, err);
            return true;
        }
        wreck(err);
        return false;
    }
    started(w);
    return true;
}

// The window runs on its stage now.
void StepPipe::started(Window& w) {
    if (w.stage == 0) w.t0 = std::chrono::steady_clock::now();
    w.on = true;
    on_[(size_t) w.stage] = &w;
    step_mark(w.stage == 0 ? "launch0" : "launch1", w.lane);
    told_quiet_ = false;
    if (s_.serving != nullptr) s_.serving->sv[(size_t) w.stage]->wake();
    if (bell_on_.load(std::memory_order_acquire)) {   // the doorbell thread may be waiting between windows
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (bell_waiting_.load(std::memory_order_relaxed)) {
            std::lock_guard<std::mutex> lk(bell_mu_);
            bell_cv_.notify_one();
        }
    }
}

int StepPipe::ahead_drafts(uint64_t conv, int64_t pos, int32_t anchor, int room, int32_t* out) const {
    if (!ahead_.w || !ahead_.kept || ahead_.conv != conv || ahead_.w->pos[0] != pos || ahead_.w->tok[0] != anchor || ahead_.w->S - 1 > room) return 0;
    std::copy(ahead_.w->tok + 1, ahead_.w->tok + ahead_.w->S, out);
    return ahead_.w->S - 1;
}

// generate.cpp's launch ahead: the window on the last stage is a lone chat's, and the first stage has nothing to do.  The
// state of the first stage goes on as if all of that window were kept (Verifier::spec_commit), then runs the guesses.
bool StepPipe::run_ahead() {
    if (!ahead || lanes() != 2 || ahead_.w || dead_ || on_[0] != nullptr || windows_.size() != 1 || !runs_.empty() ||
        bell_on_.load(std::memory_order_acquire))
        return true;
    Window& w = *windows_.front();
    if (!w.on || w.stage != 1 || w.lane < 0 || w.asked) return true;
    const Lane& l = lanes_[(size_t) w.lane];
    if (l.rows.size() != 1 || lanes_[(size_t) (1 - w.lane)].open) return true;
    strata::core::Verifier& v = stage(0);
    if (!v.batch_launch_ready(w.hbase)) return true;
    int32_t out[kRows] = {};
    const int n = ahead(w.rows[0], w.tok, w.S, w.pos[0], out);
    if (n < 0) return true;   // (its drafts are under way)
    w.asked = true;
    const auto now = std::chrono::steady_clock::now();
    if (n < 2 || n > kRows || now < ahead_from_ || (w.drafts && !v.spec_live(w.hbase)) || !ahead_fits(l.rows[0].state, w.pos[0] + w.S, n)) return true;
    std::string err;
    if (!(w.drafts ? v.spec_commit(w.hbase, err) : v.spec_mark(w.rows[0], err))) {
        if (err.find("no room") != std::string::npos) {   // (nothing changed yet)
            std::fprintf(stderr, "[host] qfn: spec_pipe is off: %s\n", err.c_str());
            ahead = nullptr;
            return true;
        }
        wreck(err);
        return false;
    }
    auto g = std::make_unique<Window>();
    g->lane = w.lane;
    g->hbase = hbase_of(1 - w.lane, 0);
    g->S = n;
    g->drafts = true;
    for (int j = 0; j < n; ++j) g->rows[j] = w.rows[0], g->tok[j] = out[j], g->pos[j] = w.pos[0] + w.S + j;
    if (!v.batch_launch_rows(g->rows, n, g->hbase, g->tok, g->pos, true, err)) {
        if (!refused_for_memory(err)) {
            wreck(err);
            return false;
        }
        std::string e;
        ahead_from_ = now + std::chrono::seconds(30);
        if (w.drafts && !v.spec_rollback(w.hbase, g->hbase, -1, e)) {   // (a window of one token: nothing was written)
            wreck(e);
            return false;
        }
        return true;
    }
    ++aheads_;
    started(*g);
    ahead_ = Ahead{std::move(g), w.lane, w.rows[0], w.hbase, w.S, l.rows[0].view.conv, false};
    return true;
}

// A wrong guess, or work the window ahead must not be beside: the first stage's state is again the one before the window
// it followed, plus that window's kept tokens when they are known.
bool StepPipe::drop_ahead(std::string& err) {
    if (!ahead_.w) return true;
    Ahead a = std::move(ahead_);
    ahead_ = {};
    strata::core::Verifier& v = stage(0);
    const bool one = a.S == 1;
    if (a.w->on) dead_ = std::move(a.w), dead_conv_ = a.conv;
    const int hbase = dead_ ? dead_->hbase : a.w->hbase;
    if (!v.spec_rollback(a.hbase, hbase, one ? a.seat : -1, err)) return false;
    if (!a.kept || one) return true;
    std::vector<int> all(seats_.size(), 1);
    all[(size_t) a.seat] = a.S;
    return v.commit_deferred(a.hbase, all.data(), err);
}

// One turn: serve every running stage, hand finished windows on, start what can start.
bool StepPipe::pump(bool wait) {
    struct In {
        bool& b;
        const bool was;
        explicit In(bool& x) : b(x), was(x) { x = true; }
        ~In() { b = was; }
    } in(pumping_);
    const int n = lanes();
    const bool stay = wait && n == 1 && s_.serving == nullptr && !bell_on_.load(std::memory_order_acquire);
    for (int k = 0; k < n; ++k) {
        Window* const w = on_[(size_t) k];
        if (w == nullptr) continue;
        std::string err;
        const int r = stage(k).batch_poll(pool_, pool_user_, err, stay);
        if (r == 0) continue;
        if (r < 0) {
            wreck(err);
            return false;
        }
        if (s_.serving != nullptr) drive_fold(*s_.serving->sv[(size_t) k]->drives[0], *s_.drive);   // (its Drive is idle)
        on_[(size_t) k] = nullptr;
        w->on = false;
        step_mark(k == 0 ? "landed0" : "landed1", w->lane);
        if (s_.drive->d.failed) {
            wreck(s_.drive->d.fail != nullptr ? s_.drive->d.fail : "the expert pool failed");
            return false;
        }
        if (w == dead_.get()) {
            dead_.reset();
            rest();
            continue;
        }
        if (k + 1 < n) {
            w->stage = k + 1;   // (the window ahead waits for its step)
            continue;
        }
        if (ran) ran();
        told_.last = std::chrono::steady_clock::now();
        told_.ms += std::chrono::duration<double, std::milli>(told_.last - w->t0).count();
        ++told_.windows;
        told_.rows += w->S;
        if (!(w->lane < 0 ? land_runs(*w, err) : land(*w, err))) {
            wreck(err);
            return false;
        }
        if (--(w->lane < 0 ? runs_on_ : lanes_[(size_t) w->lane].left) == 0 && w->lane >= 0 && n > 1 &&
            lanes_[(size_t) w->lane].width > 1)   // (a step of one token a chat has neither: the card goes on at once)
            verdict_ = w->lane, verdict_at_ = std::chrono::steady_clock::now();
        std::erase_if(windows_, [&](const auto& x) { return x.get() == w; });
    }
    feed_runs();
    for (int k = n - 1; k >= 0; --k) {   // a free stage takes the window that waits longest for it
        if (on_[(size_t) k] != nullptr) continue;
        if (k == n - 1 && verdict_ >= 0) {
            if (std::chrono::steady_clock::now() - verdict_at_ < std::chrono::milliseconds(3)) continue;
            verdict_ = -1;
        }
        const auto w = std::find_if(windows_.begin(), windows_.end(), [&](const auto& x) { return !x->on && x->stage == k; });
        if (w != windows_.end() && !launch(**w)) return false;
    }
    return run_ahead();
}

// The last stage has run: every row's logits into the step's window, the last layer's rows beside them.
bool StepPipe::land(Window& w, std::string& err) {
    strata::core::Verifier& v = stage(lanes() - 1);
    Lane& l = lanes_[(size_t) w.lane];
    const auto& to = l.out->logits;
    float* const dst = const_cast<float*>(to.rows);
    const OnDevice on(v.device());
    const size_t row = (size_t) s_.vocab, res = (size_t) s_.residual;
    const float* const R = v.final_R_all();
    bool ok = true;
    for (int t = 0, c = 0; t < w.S && ok; ++t) {
        c = t > 0 && w.rows[t] == w.rows[t - 1] ? c + 1 : 0;
        if (v.nonfinite_in(t)) {   // (its chat ends, the others go on: BDONE nonfinite)
            const int r = (int) (w.cell[t] / (size_t) l.width);
            if (std::find(l.out->bad.begin(), l.out->bad.end(), r) == l.out->bad.end()) {
                l.out->bad.push_back(r);
                std::fprintf(stderr, "[host] qfn: non-finite logits (#879) in conversation %llu at position %lld: it ends\n",
                             (unsigned long long) l.rows[(size_t) r].view.conv, (long long) w.pos[t]);
            }
        }
        ok = to.where != sample::Where::kHost
                 ? cudaMemcpyAsync(dst + w.cell[t] * row, v.device_logits(t), row * sizeof(float), cudaMemcpyDeviceToDevice, copy_) == cudaSuccess
                 : logits_down(t, dst + w.cell[t] * row);
        if (ok && R != nullptr)
            ok = cudaMemcpyAsync(const_cast<float*>(residuals(w.rows[t])) + (size_t) c * res, R + (size_t) t * res, res * sizeof(float),
                                 cudaMemcpyDeviceToDevice, copy_) == cudaSuccess;
    }
    ok = ok && cudaStreamSynchronize(copy_) == cudaSuccess;   // (before the next window writes over both)
    if (!ok) {
        (void) cudaGetLastError();
        err = "the step's logits could not be copied";
    }
    return ok;
}

// No memory for this window on its stage (nothing of it launched there): its step (finish() gives the stages before it
// their commits) or its prompts end with the reason, the others go on.
void StepPipe::refuse(Window& w, const std::string& why) {
    std::fprintf(stderr, "[host] qfn: %s; the %s, the others go on\n", why.c_str(),
                 w.lane >= 0 ? "step that needed it ends" : w.stage == 0 ? "prompt that needed it stands" : "prompt that needed it ends");
    if (w.lane < 0) {
        // (on the first stage nothing of it ran, nor of what follows it: these prompts wait or go on later)
        std::vector<Window*> next;
        if (w.stage == 0)
            for (const auto& x : windows_)
                if (x->lane < 0 && !x->on && x->stage == 0 && x.get() != &w) next.push_back(x.get());
        refuse_runs(std::span<RowRun>(runs_), w.run, w.cell, w.S, w.stage == 0, why);
        --runs_on_;
        for (Window* x : next) {
            refuse_runs(std::span<RowRun>(runs_), x->run, x->cell, x->S, true, why);
            --runs_on_;
            std::erase_if(windows_, [&](const auto& y) { return y.get() == x; });
        }
    } else {
        Lane& l = lanes_[(size_t) w.lane];
        if (l.err.empty()) l.err = why;
        --l.left;
    }
    std::erase_if(windows_, [&](const auto& x) { return x.get() == &w; });
}

// A window failed: every step under way ends with the reason, and nothing of them stays pending on a stage.
void StepPipe::wreck(const std::string& why) {
    std::fprintf(stderr, "[host] qfn: %s; the steps under way end\n", why.c_str());
    std::string e;
    for (int k = 0; k < lanes(); ++k)
        while (stage(k).batch_busy() && stage(k).batch_poll(pool_, pool_user_, e) == 0) strata::exec::spin_pause();
    if (ahead_.w) {
        ahead_.w->on = false;
        (void) drop_ahead(e);
    }
    dead_.reset();
    const std::vector<int> one(seats_.size(), 1);
    for (const auto& w : windows_)
        if (w->drafts)
            for (strata::core::Verifier* v : s_.stages) (void) v->commit_deferred(w->hbase, one.data(), e);
    windows_.clear();
    std::fill(on_.begin(), on_.end(), nullptr);
    for (Lane& l : lanes_)
        if (l.left > 0) l.left = 0, l.err = why;
    for (RowRun& r : runs_)
        if (r.err.empty() && r.done < r.n) r.err = why;
    runs_on_ = 0;
    s_.drive->d.failed = false;
}

bool StepPipe::landed(int lane) {
    (void) pump(false);
    return lanes_[(size_t) lane].left == 0;
}

bool StepPipe::finish(int lane, std::string& err) {
    Lane& l = lanes_[(size_t) lane];
    while (l.left > 0) {
        (void) pump(true);
        if (l.left > 0) strata::exec::spin_pause();
    }
    step_mark("finished", lane);
    if (l.err.empty()) return true;
    err = l.err;
    std::string e;
    std::vector<uint64_t> convs;
    for (const LaneRow& x : l.rows) convs.push_back(seats_[(size_t) x.state.seat].conv);
    const std::vector<int> one(l.rows.size(), 1);
    (void) keep(lane, one, e);   // (its chats leave the store: what the step wrote ends first)
    for (const uint64_t c : convs) (void) settle(c, e);
    return false;
}

bool StepPipe::keep(int lane, std::span<const int> cells, std::string& err) {
    step_mark("keep", lane);
    Lane& l = lanes_[(size_t) lane];
    if (!l.open || cells.size() != l.rows.size()) {
        err = "keep() without its step";
        return false;
    }
    bool ok = true;
    size_t first = 0;
    if (ahead_.w && ahead_.lane == lane) {   // all of it kept: the first stage stands there already; else it goes back
        if (std::clamp(cells[0], 1, l.width) == ahead_.S) ahead_.kept = true, first = 1;
        else ok = drop_ahead(err);
    }
    if (l.width > 1) {
        std::vector<int> kept(seats_.size(), 1);
        for (size_t r = 0; r < cells.size(); ++r) kept[(size_t) l.rows[r].state.seat] = std::clamp(cells[r], 1, l.width);
        for (const int h : l.hbases)
            for (size_t k = first; k < s_.stages.size(); ++k) ok = ok && s_.stages[k]->commit_deferred(h, kept.data(), err);
    }
    for (size_t r = 0; r < cells.size(); ++r) {
        LaneRow& x = l.rows[r];
        const int n = std::clamp(cells[r], 1, l.width);
        s_.stand(x.state, x.pos + n, std::span<const int32_t>(x.tok, (size_t) n));
        if (l.width > 1) seats_[(size_t) x.state.seat].hbase = x.hbase;
        if (kept) kept(x.view, x.state.seat, std::span<const int32_t>(x.tok, (size_t) n));
        s_.state->busy(x.state, false);
    }
    l.open = false;
    l.rows.clear();
    rest();
    step_mark("kept", lane);
    return ok;
}

bool StepPipe::settle(uint64_t conv, std::string& err) {
    const bool guessed = ahead_.w && ahead_.conv == conv;
    if (guessed && !drop_ahead(err)) return false;
    if (guessed || (dead_ && dead_conv_ == conv)) {   // (it writes past the chat's end, and the state goes back behind it)
        while (dead_) {
            if (!pump(false)) return err = "a step failed", false;
            strata::exec::spin_pause();
        }
        if (!stage(0).spec_settled(err)) return false;
    }
    for (Seat& s : seats_) {
        if (s.conv != conv || s.hbase < 0) continue;
        while (!commit_ran(s.hbase)) {   // (a window ahead of the commit may need this thread)
            if (!pump(false)) {
                err = "a step failed";
                return false;
            }
            strata::exec::spin_pause();
        }
        s.hbase = -1;
    }
    return true;
}

bool StepPipe::drain() {
    std::string e;
    bool ok = drop_ahead(e);
    while (!windows_.empty() || dead_) {
        ok = pump(true) && ok;
        strata::exec::spin_pause();
    }
    return ok;
}

void StepPipe::clear_host_core() {
    if (!strata::aux_cpus::enabled())
        if (const int moved = strata::aux_cpus::release_host_inheritors(); moved > 0)
            std::fprintf(stderr, "[host] QFN: %d threads that ran on the host thread's core moved off it, for the reads\n", moved);
}

void StepPipe::read_beside(bool on) {
    if (on) clear_host_core();
    if (s_.serving != nullptr || on == bell_.joinable()) return;
    if (!on) {
        bell_on_.store(false, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(bell_mu_);
            bell_cv_.notify_one();
        }
        bell_.join();
        for (strata::core::Verifier* v : s_.stages) v->set_external_serve(false);
        return;
    }
    for (strata::core::Verifier* v : s_.stages) v->set_external_serve(true);
    bell_on_.store(true, std::memory_order_release);
    bell_ = std::thread([this] {
        strata::aux_cpus::pin_current_thread();
#if !defined(_WIN32)
        if (!strata::aux_cpus::enabled()) (void) strata::aux_cpus::place_off_host();
#endif
        const auto any_busy = [&] {
            return std::any_of(s_.stages.begin(), s_.stages.end(), [](const strata::core::Verifier* v) { return v->batch_busy(); });
        };
        while (bell_on_.load(std::memory_order_acquire)) {
            bool busy = false;
            for (strata::core::Verifier* v : s_.stages)
                if (v->batch_busy()) {
                    busy = true;
                    (void) v->batch_serve(pool_, pool_user_);
                }
            if (busy) continue;
            std::unique_lock<std::mutex> lk(bell_mu_);
            bell_waiting_.store(true, std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            bell_cv_.wait_for(lk, std::chrono::milliseconds(2), [&] { return !bell_on_.load(std::memory_order_acquire) || any_busy(); });
            bell_waiting_.store(false, std::memory_order_relaxed);
        }
    });
}

}  // namespace saguaro::model::qfn
