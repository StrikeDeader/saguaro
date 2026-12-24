// runtime/sched/src/host_loop.cpp - the model host's step loop (host_loop.hpp has the design).
#include "saguaro/sched/host_loop.hpp"

#include <algorithm>
#include <cstdio>

namespace saguaro::sched {

namespace {
double ms_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// The engine's done line for one request - QFN's per-answer completion line's counterpart here
// (engines/qfn/src/program/generate.cpp's bdone_say: one line where the slot's BDONE goes out, the BDONE
// frame itself unchanged - the server reads it positionally).  The acceptance per position is llama.cpp's
// n_acc_tokens_per_pos instrumentation (common/speculative.cpp:195, the report at :3798-3804): position
// i's rate is the rounds that accepted at least i + 1 drafts over the rounds a draft was offered, and the
// mean accepted length is 1 + accepted / rounds.  No drafts were offered: no drafting figures.
std::string done_line(int slot, const char* why, int64_t produced, int64_t accepted, int64_t offered,
                      const std::vector<int64_t>& acc_pos, int64_t rounds) {
    char buf[1024];
    if (offered <= 0) {
        std::snprintf(buf, sizeof buf, "[host] slot %d done (%s): %lld tokens", slot, why, (long long) produced);
        return buf;
    }
    std::string rates;
    for (size_t i = 0; i < acc_pos.size(); ++i) {
        if (i) rates += ", ";
        char one[32];
        std::snprintf(one, sizeof one, "%.3f", (double) acc_pos[i] / (double) rounds);
        rates += one;
    }
    std::snprintf(buf, sizeof buf,
                  "[host] slot %d done (%s): %lld tokens, drafts accepted %lld of %lld, acc/pos (%s), "
                  "mean acc len %.3f",
                  slot, why, (long long) produced, (long long) accepted, (long long) offered, rates.c_str(),
                  1.0 + (double) accepted / (double) rounds);
    return buf;
}
}  // namespace

HostLoop::HostLoop(model::Model& m, const model::ModelSpec& spec, conv::Store& store, mem::PartMemory& memory,
                   HostConfig cfg, Events& ev)
    : m_(m), spec_(spec), store_(store), mem_(memory), cfg_(cfg), ev_(ev) {
    vocab_ = (int) spec_.info.vocab;
    cfg_.rows = std::max(1, cfg_.rows);
    cfg_.chunk = std::max(1, cfg_.chunk);
    drafter_ = cfg_.max_draft > 0 ? m_.drafter() : nullptr;
    if (drafter_) cfg_.max_draft = std::min(cfg_.max_draft, drafter_->max_drafts());
    else cfg_.max_draft = 0;
    max_width_ = 1 + cfg_.max_draft;
    rows_.resize((size_t) cfg_.rows);
    for (Row& r : rows_) {   // the per-position draft counters (nc-gl-draft-measure), one slot per draft width
        r.pos_ok.assign((size_t) cfg_.max_draft, 0);
        r.pos_tested.assign((size_t) cfg_.max_draft, 0);
    }
    // the logits window: rows x (1 + max draft) x vocab, on the head's device (ARCH 3.1's planned owner "logits")
    window_floats_ = (size_t) cfg_.rows * (size_t) max_width_ * (size_t) std::max(1, vocab_);
    window_ = static_cast<float*>(mem_.alloc(cfg_.head_dev, window_floats_ * sizeof(float)));
    window_host_.resize(window_floats_);
}

HostLoop::~HostLoop() {
    if (window_) mem_.release(window_, cfg_.head_dev);
}

// ---- the io-in side

void HostLoop::submit(Submit s) {
    {
        std::lock_guard lk(mu_);
        s.seq = ++seq_;
        in_submit_.push_back(std::move(s));
    }
    cv_.notify_one();
}

void HostLoop::cancel(int slot) {
    {
        std::lock_guard lk(mu_);
        in_cancel_.emplace_back(slot, ++seq_);
    }
    cv_.notify_one();
}

void HostLoop::quit() {
    {
        std::lock_guard lk(mu_);
        quit_ = true;
    }
    cv_.notify_one();
}

bool HostLoop::idle() const {
    std::lock_guard lk(mu_);
    if (!in_submit_.empty() || !in_cancel_.empty() || !queue_.empty()) return false;
    for (const Row& r : rows_)
        if (r.used) return false;
    return true;
}

void HostLoop::run() {
    bool quiet_due = false;   // work ran since the family's last quiet point
    for (;;) {
        const bool worked = step();
        quiet_due = quiet_due || worked;
        std::unique_lock lk(mu_);
        if (quit_) {
            bool any = !queue_.empty();
            for (const Row& r : rows_) any = any || r.used;
            if (!any && in_submit_.empty()) break;
        }
        if (!worked && in_submit_.empty() && in_cancel_.empty() && !quit_) {
            // nothing to do: the turn saves that are due (QFN persists each turn; here only while idle, so a
            // save never stalls a running row), then a wait until the next is due or work comes
            lk.unlock();
            if (quiet_due) {   // the loop went idle: the family's quiet point (Model::quiet - a cache settles)
                quiet_due = false;
                if (cfg_.on_quiet) cfg_.on_quiet();
                m_.quiet();
            }
            const double due = save_idle();
            lk.lock();
            if (due == 0) continue;
            auto ready = [&] { return !in_submit_.empty() || !in_cancel_.empty() || quit_; };
            if (due > 0) cv_.wait_for(lk, std::chrono::duration<double>(due), ready);
            else cv_.wait(lk, ready);
        }
    }
}

// ---- the loop's turn (ARCH 2.2)

bool HostLoop::step() {
    if (!window_) return false;   // (not ready: the load failed - host_main says so and ends)
    const auto t0 = Clock::now();
    drain();
    admit();
    bool worked = false;
    double model_ms = 0;
    // reads beside decode: each reading row one chunk a turn (a long read yields to the decode step at every
    // chunk boundary - QFN's slot reads between windows; LIFE-5's chunk boundary)
    for (Row& r : rows_) {
        if (!r.used || r.phase != Phase::reading || r.cancel) continue;
        const auto a = Clock::now();
        worked |= read_one(r);
        model_ms += ms_between(a, Clock::now());
    }
    {
        const auto a = Clock::now();
        worked |= decode_all();
        model_ms += ms_between(a, Clock::now());
    }
    for (Row& r : rows_)
        if (r.used && r.cancel) finish(r, "cancel"), worked = true;
    stats_.host_us += std::max(0.0, ms_between(t0, Clock::now()) - model_ms) * 1000.0;
    return worked;
}

void HostLoop::drain() {
    std::vector<Submit> subs;
    std::vector<std::pair<int, uint64_t>> cancels;
    bool quitting;
    {
        std::lock_guard lk(mu_);
        subs.swap(in_submit_);
        cancels.swap(in_cancel_);
        quitting = quit_;
    }
    for (Submit& s : subs) {
        // the placement answer at intake (LIFE-I6): the continuation match as it stands now
        const conv::Match mt = store_.match(s.prompt, s.hint);
        ev_.placed(s.slot, mt.mode, mt.rec ? conv::tier_name(mt.rec->tier) : "none", s.hint);
        queue_.push_back(Pending{std::move(s), Clock::now()});
    }
    // a bstop ends the slot's request that arrived BEFORE it: a late bstop for a finished request must not end the
    // next request the same handle carries (the wire reuses a handle once its bdone is out)
    for (auto [slot, seq] : cancels) {
        bool hit = false;
        for (Row& r : rows_)
            if (r.used && r.req.slot == slot && r.req.seq < seq) r.cancel = hit = true;
        for (auto it = queue_.begin(); it != queue_.end(); ++it)
            if (it->req.slot == slot && it->req.seq < seq) {
                ev_.done(slot, 0, "cancel", 0.0, 0, 0);
                ++stats_.cancelled;
                queue_.erase(it);
                hit = true;
                break;
            }
        (void) hit;   // a cancel of a slot already done is late, not wrong
    }
    if (quitting) {
        for (const Pending& p : queue_) ev_.done(p.req.slot, 0, "cancel", 0.0, 0, 0);
        queue_.clear();
        for (Row& r : rows_)
            if (r.used) r.cancel = true;
    }
}

int HostLoop::effective_rank(const Pending& p, Clock::time_point now) const {
    // ARCH 7: min(9, base + 3, base + floor(wait / age_step_s)); rank 0 never ages (D-018)
    if (p.req.rank <= 0) return 0;
    const double wait = std::chrono::duration<double>(now - p.t).count();
    const int lift = std::min(3, (int) (wait / std::max(1.0, cfg_.age_step_s)));
    return std::min(9, p.req.rank + lift);
}

void HostLoop::admit() {
    const auto now = Clock::now();
    for (;;) {
        Row* free_row = nullptr;
        for (Row& r : rows_)
            if (!r.used) {
                free_row = &r;
                break;
            }
        if (!free_row || queue_.empty()) break;
        // highest effective rank first, FIFO inside a rank (ARCH 7; SCHED-4/5)
        auto best = queue_.begin();
        for (auto it = queue_.begin(); it != queue_.end(); ++it)
            if (effective_rank(*it, now) > effective_rank(*best, now)) best = it;
        Pending p = std::move(*best);
        queue_.erase(best);
        Row& r = *free_row;
        r = Row{};
        r.pos_ok.assign((size_t) cfg_.max_draft, 0);   // the row is fresh: its per-position draft counters
        r.pos_tested.assign((size_t) cfg_.max_draft, 0);   // (nc-gl-draft-measure) start empty with it
        r.req = std::move(p.req);
        r.t_submit = p.t;
        r.t_admit = now;
        const int slot = r.req.slot;
        if ((int64_t) r.req.prompt.size() == 0) {
            ev_.failed(slot, "the request has no prompt tokens");
            ev_.done(slot, 0, "error", 0.0, 0, 0);
            continue;
        }
        bool bad = false;
        for (int32_t t : r.req.prompt) bad |= t < 0 || t >= vocab_;
        if (bad || (int64_t) r.req.prompt.size() + 1 > store_.config().max_cells) {
            ev_.failed(slot, bad ? "a prompt token is outside the model's vocabulary (" + std::to_string(vocab_) + ")"
                                 : "the prompt (" + std::to_string(r.req.prompt.size()) +
                                       " tokens) does not fit the context (" +
                                       std::to_string(store_.config().max_cells) + ")");
            ev_.done(slot, 0, "error", 0.0, 0, 0);
            continue;
        }
        std::string err;
        conv::Match mt = store_.match(r.req.prompt, r.req.hint);
        conv::Record* rec = mt.rec;
        if (rec && rec->tier != conv::Tier::device) {
            rec->busy = true;      // (settle never moves a busy record)
            store_.settle();       // room first: an idle conversation past the resident count parks
            rec->busy = false;
            if (!store_.make_resident(*rec, err)) {
                std::fprintf(stderr, "[host] slot %d: the conversation could not come back (%s) - read anew\n",
                             slot, err.c_str());
                rec = nullptr;     // (a shortage left it on its tier; a bad file dropped it)
                mt = conv::Match{};
            }
        }
        if (rec && mt.from_ckpt && !store_.restore_checkpoint(*rec, err)) {
            std::fprintf(stderr, "[host] slot %d: %s - read anew\n", slot, err.c_str());
            mt.reuse = 0;
        }
        // a reuse that rolled back below the K/V window's slide: the window comes back over the next write
        if (rec && mt.reuse > 0 && !store_.unslide(*rec, (int64_t) rec->fed.size(), err)) {
            std::fprintf(stderr, "[host] slot %d: %s - read anew\n", slot, err.c_str());
            mt.reuse = 0;
        }
        if (!rec) {
            store_.settle();   // room first: an idle conversation past the resident count parks
            rec = store_.create(r.req.hint, err);
            if (!rec) {
                ev_.failed(slot, err);
                ev_.done(slot, 0, "error", 0.0, 0, 0);
                continue;
            }
        }
        rec->busy = true;
        rec->hint = r.req.hint ? r.req.hint : rec->hint;
        store_.touch(*rec);
        // pos 0: the model starts over (model.hpp's SeqView contract); the read from 0 rewrites the cells the
        // checkpoint stood on (it goes), and a slid window comes back over cell 0 (G4: after a failed restore or
        // unslide the record kept its split, and the write at 0 fell below it)
        if (mt.reuse == 0) store_.restart(*rec);
        r.used = true;
        r.rec = rec;
        r.reused = (int64_t) rec->fed.size();
        r.phase = Phase::reading;
        // the reply-start checkpoint: before the prompt's last turn start (QFN's held_prefix,
        // conv_identity.hpp:189-202 - the next turn re-renders the history up to there, but not the reply's
        // header or the reply), else one token before the end (a regenerate, the same prompt again, reuses all
        // but its last token); none when the state already serves past it or holds that checkpoint
        {
            const auto& pr = r.req.prompt;
            const int64_t total = (int64_t) pr.size();
            int64_t k = -1;
            if (cfg_.turn_token >= 0)
                for (int64_t i = total - 1; i >= 1; --i)
                    if (pr[(size_t) i] == cfg_.turn_token) {
                        k = i;
                        break;
                    }
            if (k < r.reused) k = total - 1;
            const bool held = (int64_t) rec->ckpt_tokens.size() == k &&
                              std::equal(rec->ckpt_tokens.begin(), rec->ckpt_tokens.end(), pr.begin());
            r.ckpt_at = k >= 1 && k >= r.reused && !held ? k : -1;
        }
        if (r.req.params.seed == 0 && !sample::greedy_request(r.req.params))
            r.req.params.seed = 0x9E3779B97F4A7C15ull ^ (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
        ++stats_.admitted;
        ev_.queued(slot, true);
    }
    for (Pending& p : queue_)   // the rest wait for a row (SCHED-3): told once (bq 0 + bwait)
        if (!p.told) ev_.queued(p.req.slot, false), p.told = true;
}

bool HostLoop::read_one(Row& r) {
    const int64_t total = (int64_t) r.req.prompt.size();
    const int64_t pos = (int64_t) r.rec->fed.size();
    std::string err;
    if (pos == r.ckpt_at) {   // the read stands at its checkpoint: the fixed parts' bytes now
        if (!store_.checkpoint(*r.rec, std::span<const int32_t>(r.req.prompt.data(), (size_t) pos), err))
            std::fprintf(stderr, "[host] slot %d: %s (no reply-start checkpoint this turn)\n", r.req.slot, err.c_str());
        r.ckpt_at = -1;
    }
    int64_t n = std::min<int64_t>(cfg_.chunk, total - pos);
    if (r.ckpt_at > pos) n = std::min(n, r.ckpt_at - pos);   // (a chunk ends at the checkpoint)
    if (n <= 0) return false;
    // (the decode's room past the prompt, clamped to the context: admission let the prompt in, so its read fits)
    if (!store_.ensure_cells(*r.rec, std::min(pos + n + max_width_, store_.config().max_cells), err)) {
        fail(r, err, false);
        return true;
    }
    const bool last = pos + n == total;
    model::SeqView sv;
    sv.conv = r.rec->id;
    sv.pos = pos;
    sv.kv = store_.kv(*r.rec);
    sample::LogitsWindow lw;
    lw.rows = window_;
    lw.n_rows = 1;
    lw.width = 1;
    lw.vocab = vocab_;
    lw.where = mem_.device_backed() ? sample::Where::kDevice : sample::Where::kHost;
    model::ReadCtx ctx;
    ctx.logits = last ? &lw : nullptr;
    const model::Status st = m_.prefill(sv, std::span<const int32_t>(r.req.prompt.data() + pos, (size_t) n), ctx);
    ++stats_.prefill_calls;
    stats_.prefill_tokens += (uint64_t) n;
    if (!st.ok) {
        fail(r, "prefill: " + st.message, true);
        if (device_lost()) end_lost("prefill: " + st.message);
        return true;
    }
    r.rec->fed.insert(r.rec->fed.end(), r.req.prompt.begin() + pos, r.req.prompt.begin() + pos + n);
    const auto now = Clock::now();
    ev_.read_progress(r.req.slot, pos + n, total, ms_between(r.t_admit, now), pos + n - r.reused);
    if (!last) return true;
    // the read's end: the first token from the read's last logits
    ev_.read_done(r.req.slot, total, r.reused, ms_between(r.t_admit, now), ms_between(r.t_submit, r.t_admit));
    const float* host = window_host(1, 1);
    sample::LogitsWindow hw;
    hw.rows = host;
    hw.n_rows = 1;
    hw.width = 1;
    hw.vocab = vocab_;
    hw.where = sample::Where::kHost;
    const sample::Params& p = r.req.params;
    const int h = p.penalty_last_n;
    int32_t tok = 0;
    if (h > 0) {
        hist_.resize((size_t) h);
        sample::penalty_rows(r.rec->fed.data(), (int64_t) r.rec->fed.size() - 1, &r.rec->fed.back(), 1, h, hist_.data());
    }
    sample::Params pc = p;
    pc.counter = 0;
    sampler_.verify(hw, nullptr, 0, std::span<const int32_t>(), pc, h > 0 ? hist_.data() : nullptr, h, &tok);
    r.phase = Phase::decoding;
    r.t_first = Clock::now();
    if (!emit(r, tok)) r.pending = tok;
    return true;
}

float* HostLoop::window_host(int rows, int width) {
    const size_t n = (size_t) rows * (size_t) width * (size_t) vocab_;
    mem_.copy(window_host_.data(), -1, window_, cfg_.head_dev, n * sizeof(float));
    return window_host_.data();
}

bool HostLoop::emit(Row& r, int32_t tok) {
    ++r.produced;
    ++stats_.tokens;
    ev_.token(r.req.slot, tok);
    const bool stop = std::find(r.req.stop.begin(), r.req.stop.end(), tok) != r.req.stop.end();
    if (stop || r.produced >= r.req.max_new || (int64_t) r.rec->fed.size() + 1 >= store_.config().max_cells) {
        finish(r, stop ? "stop" : "length");
        return true;
    }
    return false;
}

bool HostLoop::decode_all() {
    std::vector<Row*> live;
    for (Row& r : rows_)
        if (r.used && r.phase == Phase::decoding && !r.cancel) live.push_back(&r);
    if (live.empty()) return false;
    const int R = (int) live.size();
    std::string err;
    // the drafts (DRAFT-1: every row's proposals, then ONE verify step over all rows - SCHED-1)
    std::vector<int> nd((size_t) R, 0), want((size_t) R, 0);
    std::vector<int32_t> dtok((size_t) R * (size_t) std::max(1, cfg_.max_draft), 0);
    // the step's width fits every row's room to the context (one W for all rows): near one row's end the step
    // drafts less, and that row ends with "length" (emit), never an error. KNOWN COST: one row near its end
    // trims (or turns off) drafting for EVERY row of that step; a per-row width is the follow-up if it matters
    const int64_t max_cells = store_.config().max_cells;
    int64_t room = max_cells;
    for (Row* r : live) room = std::min(room, max_cells - (int64_t) r->rec->fed.size());
    if (drafter_) {
        std::vector<model::spec::DraftReq> reqs;
        std::vector<int> idx;
        for (int i = 0; i < R; ++i) {
            Row& r = *live[(size_t) i];
            const int left = (int) std::min<int64_t>({(int64_t) cfg_.max_draft, r.req.max_new - r.produced - 1, room - 1});
            if (left <= 0) continue;
            if (!store_.ensure_cells(*r.rec, std::min((int64_t) r.rec->fed.size() + max_width_ + 1, max_cells), err))
                continue;
            model::spec::DraftReq q;
            q.row.conv = r.rec->id;
            q.row.pos = (int64_t) r.rec->fed.size();
            q.row.kv = store_.kv(*r.rec);
            q.anchor = r.pending;
            q.max_drafts = left;
            reqs.push_back(q);
            idx.push_back(i);
            want[(size_t) i] = left;
        }
        if (!reqs.empty()) {
            const int stride = cfg_.max_draft;
            std::vector<int32_t> t(reqs.size() * (size_t) stride, 0);
            std::vector<float> q(reqs.size() * (size_t) stride, 1.0f);
            std::vector<int> n(reqs.size(), 0);
            model::spec::DraftOut out{t, q, n, stride, nullptr};
            // The draft step's time (nc-gl-draft-measure): booked to the row when it ran alone on this step -
            // a step shared with other rows is not split, so those rows see 0 and say so through solo_steps.
            const auto td = Clock::now();
            const model::Status st = drafter_->propose(reqs, out);
            const double draft_ms = ms_between(td, Clock::now());
            if (live.size() == 1) live[0]->draft_us += (int64_t) (draft_ms * 1000.0);
            if (st.ok) {
                for (size_t k = 0; k < reqs.size(); ++k) {
                    const int i = idx[k];
                    nd[(size_t) i] = std::clamp(n[k], 0, want[(size_t) i]);
                    for (int c = 0; c < nd[(size_t) i]; ++c)
                        dtok[(size_t) i * (size_t) stride + (size_t) c] = t[k * (size_t) stride + (size_t) c];
                }
            } else {
                std::fprintf(stderr, "[host] the drafter refused this step (%s) - decoding without drafts\n",
                             st.message.c_str());
            }
        }
    }
    int W = 1;
    for (int i = 0; i < R; ++i) W = std::max(W, 1 + nd[(size_t) i]);
    // the step: R rows x W cells; a row with fewer drafts repeats its last cell (its extra cells are past what it
    // can accept, so the next call's pos overwrites them - model.hpp's SeqView contract)
    std::vector<model::SeqView> views((size_t) R);
    std::vector<int32_t> tokens((size_t) R * (size_t) W);
    for (int i = 0; i < R; ++i) {
        Row& r = *live[(size_t) i];
        if (!store_.ensure_cells(*r.rec, std::min((int64_t) r.rec->fed.size() + W + 1, max_cells), err)) {
            fail(r, err, false);
            return true;   // the rest step at the next turn
        }
        views[(size_t) i].conv = r.rec->id;
        views[(size_t) i].pos = (int64_t) r.rec->fed.size();
        views[(size_t) i].kv = store_.kv(*r.rec);
        int32_t* row = tokens.data() + (size_t) i * (size_t) W;
        row[0] = r.pending;
        for (int c = 1; c < W; ++c)
            row[c] = c <= nd[(size_t) i] ? dtok[(size_t) i * (size_t) std::max(1, cfg_.max_draft) + (size_t) (c - 1)]
                                         : row[c - 1];
    }
    model::HandleSet hs;
    model::Step s{views, tokens, model::StepShape{R, W}, model::ScratchView{}, hs};
    model::StepOut so;
    so.logits.rows = window_;
    so.logits.n_rows = R;
    so.logits.width = W;
    so.logits.vocab = vocab_;
    so.logits.where = mem_.device_backed() ? sample::Where::kDevice : sample::Where::kHost;
    // The verify step's time (nc-gl-draft-measure): the decode call over the R rows x W cells, booked to the
    // row when it ran alone on this step (the drafter's time above, the same rule).
    const auto tm = Clock::now();
    const model::Status st = m_.decode(s, so);
    const double decode_ms = ms_between(tm, Clock::now());
    ++stats_.steps;
    for (Row* r : live) ++r->steps;
    if (live.size() == 1) {
        live[0]->decode_us += (int64_t) (decode_ms * 1000.0);
        ++live[0]->solo_steps;
    }
    stats_.step_rows += (uint64_t) R;
    stats_.max_rows_seen = std::max(stats_.max_rows_seen, R);
    if (!st.ok) {
        // D-054: the step's requests end with the reason; the engine and every other request go on. Their
        // conversations' state is unknown past this step, so they leave the Store.
        for (Row* r : live) fail(*r, "decode: " + st.message, true);
        if (device_lost()) end_lost("decode: " + st.message);
        return true;
    }
    const float* host = window_host(R, W);
    std::vector<int32_t> out((size_t) W);
    for (int i = 0; i < R; ++i) {
        Row& r = *live[(size_t) i];
        const int n = nd[(size_t) i];
        const int32_t* cells = tokens.data() + (size_t) i * (size_t) W;
        sample::LogitsWindow lw;   // the row's cells 0..n as a verify window (row-major: contiguous)
        lw.rows = host + (size_t) i * (size_t) W * (size_t) vocab_;
        lw.n_rows = n + 1;
        lw.width = 1;
        lw.vocab = vocab_;
        lw.where = sample::Where::kHost;
        sample::Params p = r.req.params;
        p.counter = (uint64_t) r.produced;   // the draw keyed by the reply's position: drafting changes no pick
        const int h = p.penalty_last_n;
        if (h > 0) {
            hist_.resize((size_t) (n + 1) * (size_t) h);
            sample::penalty_rows(r.rec->fed.data(), (int64_t) r.rec->fed.size(), cells, n + 1, h, hist_.data());
        }
        const int a = sampler_.verify(lw, nullptr, 0, std::span<const int32_t>(cells + 1, (size_t) n), p,
                                      h > 0 ? hist_.data() : nullptr, h, out.data());
        r.offered += n;
        r.accepted += a;
        for (int d = 0; d < n; ++d) {   // the acceptance by draft position (nc-gl-draft-measure): position d is
            ++r.pos_tested[(size_t) d];   // tested when a draft at it was offered, ok when it was accepted
            r.pos_ok[(size_t) d] += (d < a) ? 1 : 0;
        }
        stats_.drafts_offered += (uint64_t) n;
        stats_.drafts_accepted += (uint64_t) a;
        // the acceptance per position (llama.cpp's n_acc_tokens_per_pos, speculative.cpp:195,2739-2775:
        // a round that accepted a drafts credits position i for every i < a; the rounds a draft was
        // offered are the rate's denominator, n_call_accept's role) - the row's and the engine's
        if (n > 0) {
            ++r.rounds;
            ++stats_.draft_rounds;
            if ((size_t) a > r.acc_pos.size()) r.acc_pos.resize((size_t) a, 0);
            if ((size_t) a > stats_.drafts_acc_per_pos.size()) stats_.drafts_acc_per_pos.resize((size_t) a, 0);
            for (int i = 0; i < a; ++i) {
                ++r.acc_pos[(size_t) i];
                ++stats_.drafts_acc_per_pos[(size_t) i];
            }
        }
        // cells 0..t are in the state once out[t] is emitted; the reply may end at any of them
        bool ended = false;
        for (int t = 0; t <= a && !ended; ++t) {
            r.rec->fed.push_back(cells[t]);
            ended = emit(r, out[(size_t) t]);
        }
        if (!ended) r.pending = out[(size_t) a];
    }
    return true;
}

bool HostLoop::device_lost() {
    // a sticky device error (an illegal address) fails every later call: one small copy from the logits window
    // tells it from a step the family refused (D-054: those requests end, the engine goes on)
    return !window_ || !mem_.copy(window_host_.data(), -1, window_, cfg_.head_dev, sizeof(float));
}

void HostLoop::end_lost(const std::string& msg) {
    std::fprintf(stderr, "[host] the device does not answer after a failed step (%s) - the session ends\n", msg.c_str());
    ev_.lost("the device failed: " + msg);
    for (Row& r : rows_)
        if (r.used) fail(r, "the device failed: " + msg, false);
    for (Pending& p : queue_) {
        ev_.failed(p.req.slot, "the device failed: " + msg);
        ev_.done(p.req.slot, 0, "error", 0.0, 0, 0);
    }
    queue_.clear();
    quit();
}

// KNOWN COST: the save is synchronous on the sched thread - a request that arrives during a large one waits for
// it. QFN writes in the background; a session writer thread (over parked bytes) is the follow-up.
double HostLoop::save_idle() {
    if (store_.config().dir.empty() || cfg_.save_delay_s < 0) return -1;
    const auto now = Clock::now();
    double next = -1;
    for (conv::Record* rec : store_.records()) {
        if (rec->busy || !rec->dirty || rec->tier == conv::Tier::file || rec->fed.empty()) continue;
        const double left = cfg_.save_delay_s - std::chrono::duration<double>(now - rec->idle_at).count();
        if (left <= 0) {
            std::string err;
            if (!store_.save(*rec, err)) {
                std::fprintf(stderr, "[host] turn save: %s\n", err.c_str());
                rec->idle_at = now;   // (tried again after another delay; the exit save tries too)
            }
            return 0;
        }
        next = next < 0 ? left : std::min(next, left);
    }
    return next;
}

void HostLoop::finish(Row& r, const char* why) {
    if (!r.used) return;
    const double ms = r.t_first.time_since_epoch().count() ? ms_between(r.t_first, Clock::now()) : 0.0;
    if (r.rec) {
        r.rec->busy = false;
        r.rec->dirty = true;
        r.rec->idle_at = Clock::now();
        store_.touch(*r.rec);
    }
    r.used = false;
    ++stats_.finished;
    if (std::string(why) == "cancel") ++stats_.cancelled;
    // The per-request draft line (nc-gl-draft-measure), always on and cheap - one line per finished request,
    // the engine's own figures for the card measurement tool (tools/card_tests/draft_measure.py reads them
    // out of this log): the request's tokens and decode wall time, its verify steps, the drafts offered and
    // accepted with the acceptance by draft position, and the drafter's / verify step's time per step - the
    // latter two only over the steps this row ran alone on (solo_steps; a shared step's time is never split).
    std::string pos;
    for (size_t d = 0; d < r.pos_tested.size(); ++d) {
        if (!r.pos_tested[d]) continue;
        if (!pos.empty()) pos += " ";
        pos += std::to_string(d + 1) + ":" + std::to_string(r.pos_ok[d]) + "/" + std::to_string(r.pos_tested[d]);
    }
    if (pos.empty()) pos = "none";
    std::fprintf(stderr,
                 "[host] slot %d done (%s): %lld tokens in %.1f ms, %lld steps; drafts %lld of %lld accepted "
                 "(%.2f per step); accepted by position %s; %lld solo steps: verify %.2f ms/step, draft %.2f ms/step\n",
                 r.req.slot, why, (long long) r.produced, ms, (long long) r.steps,
                 (long long) r.accepted, (long long) r.offered,
                 r.steps > 0 ? (double) r.accepted / (double) r.steps : 0.0, pos.c_str(),
                 (long long) r.solo_steps,
                 r.solo_steps > 0 ? r.decode_us / 1000.0 / (double) r.solo_steps : 0.0,
                 r.solo_steps > 0 ? r.draft_us / 1000.0 / (double) r.solo_steps : 0.0);
    ev_.done(r.req.slot, r.produced, why, ms, r.accepted, r.offered);
    store_.settle();
}

void HostLoop::fail(Row& r, const std::string& msg, bool drop_conv) {
    if (!r.used) return;
    ev_.failed(r.req.slot, msg);
    conv::Record* rec = r.rec;
    r.rec = nullptr;
    if (rec) {
        rec->busy = false;
        rec->dirty = true;
        rec->idle_at = Clock::now();
        if (drop_conv) store_.drop(*rec);
    }
    r.used = false;
    if (r.produced > 0 || r.offered > 0)
        std::fprintf(stderr, "%s\n",
                     done_line(r.req.slot, "error", r.produced, r.accepted, r.offered, r.acc_pos, r.rounds)
                         .c_str());
    ev_.done(r.req.slot, r.produced, "error", 0.0, r.accepted, r.offered);
}

}  // namespace saguaro::sched
