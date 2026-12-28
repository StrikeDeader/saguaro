// models/qfn/qfn_draft.cpp - the seats' MTP drafters (qfn_draft.hpp).
#include "qfn_draft.hpp"
#include "qfn_faults.hpp"
#include "qfn_lookup.hpp"
#include "qfn_step.hpp"

#include "qfn_engine.hpp"
#include "qfn_state.hpp"

#include "saguaro_qfn/core/on_device.hpp"
#include "saguaro_qfn//core/mtp.hpp"
#include "saguaro_qfn/core/native_head.hpp"
#include "saguaro_qfn/core/on_device.hpp"
#include "saguaro_qfn/prefill/prefill.hpp"
#include "saguaro_qfn/program/batch_groups.hpp"
#include "saguaro_qfn/program/draft_kv_plan.hpp"

#include <algorithm>
#include <chrono>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <utility>

#include "saguaro_qfn/core/guarded_waits.hpp"   // last: from here on a whole-device wait is checked

namespace saguaro::model::qfn {

using strata::core::MtpDrafter;
using strata::core::OnDevice;

struct SeatDrafts::Impl {
    struct Seat {
        std::unique_ptr<MtpDrafter> d;
        float* rows = nullptr;            // the last window's last-layer rows, on the drafter's card
        cudaEvent_t copied = nullptr;
        std::atomic<uint64_t> conv{0};    // whose cells the drafter's card-side state holds
        int64_t pos = 0;                  // the cell of rows[0]
        std::vector<int32_t> tokens;      // the window's tokens; empty: nothing waits (a proposal or a catch-up took it)
        uint64_t turn = 0, turn_before = 0;   // its last two windows (who decodes beside whom)
        int64_t total = -1;               // the prompt under way
        const void* at = nullptr;         // the K/V bound
        DraftFault fault;                 // it failed: this chat goes on without drafts
        // the window ahead: the round under way or over, and what of it its window took
        bool alone = false, copy_asked = false;
        int32_t got[strata::kernels::kVerifyMaxT + 1] = {};
        int have = 0, offered = 0;
        int32_t anchor = 0;
        int64_t next = 0;                 // the anchor's cell
        float taken = 0.75f;              // of its drafts, a running mean
    };
    LoadState& st;
    MtpDrafter& owner;
    std::function<int(const SeqView&, std::string&)> hold;
    std::vector<Seat> seats;
    int64_t stride = 0;                   // one row's floats
    int alone = 0, beside = 0, most = 0;
    float min_p = 0;
    uint64_t turn = 0;
    bool batched = false;
    struct AheadSet { bool on = false; int rows = 0, chain = 0, copy_rows = 0, copy = 0, rows_lo = 0; float gate = 0, adapt = 0, gate_lo = 0; } ahead;
    std::function<int(uint64_t, int64_t, int32_t, int, int32_t*)> guessed;
    int64_t copied = 0;
    std::unique_ptr<TextDrafts> text;     // --suffix-draft: for a chat that decodes alone
    int text_seat = -1;                   // whose window its last pick is
    int text_kept = 0;
    uint64_t text_captures = 0;
    std::chrono::steady_clock::time_point text_from{};
    std::atomic<bool> said{false};
    std::atomic<int> faults{0};

    explicit Impl(LoadState& s) : st(s), owner(*s.mtp) {}

    ~Impl() {
        const OnDevice on(owner.device());
        for (Seat& s : seats) {
            std::string e;
            if (s.d) (void) s.d->idle(e);
            if (s.copied != nullptr) (void) cudaEventDestroy(s.copied);
            s.d.reset();
            if (s.rows != nullptr) (void) cudaFree(s.rows);
        }
    }

    // A round that goes on beside the windows ends here: its drafts were for the window ahead.
    static bool quiet(Seat& s, std::string& err) {
        s.alone = false;
        if (!s.d->draft_live()) return true;
        s.d->draft_cancel();
        return s.d->idle(err);
    }

    bool low(const Seat& s) const { return ahead.adapt > 0 && s.taken < ahead.adapt; }

    // The seat's drafter over the row's own K/V; the cells of an older conversation leave its window on the card.
    bool point(Seat& s, const SeqView& row, int64_t upto, std::string& err) {
        if (!quiet(s, err)) return false;
        const size_t n = row.kv.parts.size();
        if (n < 2) return err = "conversation " + std::to_string(row.conv) + " came without its drafter parts", false;
        const PartView &kv = row.kv.parts[n - 2], &scale = row.kv.parts[n - 1];
        const bool host = s.d->kv_streamed();
        const PartRegion &k = host ? kv.host : kv.vram, &c = host ? scale.host : scale.vram;
        if (k.base != s.at && !s.d->idle(err)) return false;
        if (!s.d->bind_kv(k.base, c.base, std::min(k.cells, c.cells), k.stride(), c.stride(), host, err)) return false;
        if (s.conv != row.conv || s.at != k.base) {
            if (s.conv != row.conv) s.tokens.clear(), s.fault.other_chat(), s.taken = 0.75f;
            s.conv = row.conv;
            s.d->kv_restore(upto);
        }
        s.at = k.base;
        return true;
    }

    // The seat's drafter failed: its chat goes on, without drafts until its next prompt.
    void failed(Seat& s, const std::string& why) {
        std::string e;
        s.d->draft_cancel();
        (void) s.d->idle(e);
        s.tokens.clear();
        s.fault.set();
        if (const int n = ++faults; n <= 20)
            std::fprintf(stderr, "[host] qfn: the drafter of conversation %llu failed: %s; the chat goes on without drafts until its next message%s\n",
                         (unsigned long long) s.conv.load(), why.c_str(), n == 20 ? " (further ones are not told)" : "");
    }

    // The cells the drafter has not taken yet, now that `next` follows cell upto - 1 (a proposal was skipped, or the
    // prompt goes on).  Rows of another line of the conversation are dropped, and the window goes back with them.
    bool catch_up(Seat& s, int64_t upto, int32_t next, std::string& err) {
        if (s.tokens.empty()) return true;
        const int64_t kept = upto - s.pos;
        std::vector<int32_t> t = std::move(s.tokens);
        s.tokens.clear();
        if (kept < 1 || kept > (int64_t) t.size()) {
            s.d->kv_restore(upto);
            return true;
        }
        t.erase(t.begin());
        t.resize((size_t) kept - 1);
        t.push_back(next);
        return s.d->prefill(s.rows, t.data(), kept, s.pos, err);
    }

    bool keep(Seat& s, const float* rows, std::span<const int32_t> tokens, int64_t pos, cudaStream_t after, std::string& err) {
        const size_t bytes = tokens.size() * (size_t) stride * sizeof(float);
        const auto t0 = std::chrono::steady_clock::now();
        if (!s.d->idle(err)) return false;
        idle_ms += ms_from(t0);
        if (cudaMemcpyAsync(s.rows, rows, bytes, cudaMemcpyDeviceToDevice, s.d->stream()) != cudaSuccess ||
            cudaEventRecord(s.copied, s.d->stream()) != cudaSuccess ||
            (after != nullptr ? cudaStreamWaitEvent(after, s.copied, 0) : cudaEventSynchronize(s.copied)) != cudaSuccess) {
            (void) cudaGetLastError();
            return err = "the drafter's copy of the window's rows failed", false;
        }
        s.tokens.assign(tokens.begin(), tokens.end());
        s.pos = pos;
        return true;
    }

    // SAGUARO_QFN_STEP_TRACE (set): where a round's time goes, by the chats that decode and the chats in the step
    static constexpr int kTold = 9;
    struct Told { int64_t rounds = 0; double bind = 0, launch = 0, first = 0, all = 0, pump = 0, pump_max = 0, keep = 0, idle = 0; } told[kTold][kTold];
    double keep_ms = 0, idle_ms = 0;   // since the last round
    const bool trace = [] { const char* v = std::getenv("SAGUARO_QFN_STEP_TRACE"); return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0; }();
    static double ms_from(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }

    // The conversations that decode now: `s` and those with a window since the one before its last.
    int decoding(const Seat& s) const {
        int n = 1;
        for (const Seat& x : seats) n += &x != &s && x.turn > s.turn_before;
        return n;
    }
};

SeatDrafts::SeatDrafts() = default;
SeatDrafts::~SeatDrafts() {
    if (p_ && p_->text && p_->text->windows() > 0)
        std::fprintf(stderr, "[host] qfn drafts: %lld windows copied earlier text, %lld of %lld drafts accepted\n", (long long) p_->text->windows(),
                     (long long) p_->text->taken(), (long long) p_->text->offered());
    if (p_ == nullptr || !p_->trace) return;
    for (int n = 1; n < Impl::kTold; ++n)
        for (int r = 1; r < Impl::kTold; ++r)
            if (const Impl::Told& t = p_->told[n][r]; t.rounds > 0)
                std::fprintf(stderr, "[host] qfn drafts: %d chats decode, %d in the step: %lld rounds; ms: bind %.2f, launch %.2f, first in %.2f, all in %.2f "
                                     "(of it the windows' turns %.2f, longest %.2f); a window's rows taken over %.2f (waiting for the round before %.2f)\n",
                             n, r, (long long) t.rounds, t.bind / t.rounds, t.launch / t.rounds, t.first / t.rounds, t.all / t.rounds, t.pump / t.rounds,
                             t.pump_max, t.keep / t.rounds, t.idle / t.rounds);
}

bool SeatDrafts::init(LoadState& st, StateBinding& state, const float* rows,
                      std::function<int(const SeqView&, std::string&)> hold, std::string& err) {
    if (!st.mtp || st.options->mtp.empty() || st.draft_geometry == nullptr) return err = "the load has no draft layer (--mtp)", false;
    auto m = std::make_unique<Impl>(st);
    const strata::config::Options& o = *st.options;
    const strata::core::ModelGeometry& g = *st.g;
    const size_t last = st.stages.size();
    m->hold = std::move(hold);
    m->stride = g.hc * g.n_embd;
    m->min_p = (float) o.spec_min_p;
    // the solo window's width; beside others SAGUARO_PIPED_MTP_DRAFTS, with at most SAGUARO_PIPED_MTP_MAX of them
    const int narrow = (int) strata::kernels::kVerifyMaxT;
    m->alone = std::min(o.mtp_max_t > 0 ? std::min(o.mtp_max_t, o.spec) : o.spec, narrow) - 1;
    const char* d = std::getenv("SAGUARO_PIPED_MTP_DRAFTS");
    m->beside = std::clamp(d != nullptr && d[0] != '\0' ? std::atoi(d) : last > 0 ? o.spec - 1 : 1, 1, std::max(o.spec - 1, 1));
    const char* x = std::getenv("SAGUARO_PIPED_MTP_MAX");
    m->most = x != nullptr && x[0] != '\0' ? std::max(1, std::atoi(x)) : 2;
    m->batched = strata::program::draft_kv::split_env_on(std::getenv("SAGUARO_SPLIT_MTP_BATCH"));

    // (two cards only, as saguaro-qfn: the first runs ahead of the second)
    m->ahead = {st.options->settings.switches.spec_pipe && last == 1, st.spec_rows, st.spec_chain, st.spec_copy_rows, st.spec_copy,
                st.spec_rows_lo, st.spec_gate, st.spec_adapt, st.spec_gate_lo};

    const OnDevice on(m->owner.device());
    const strata::core::WeightTable& wt = last > 0 ? st.stages[last - 1]->wt : *st.wt;
    const strata::core::NativeHead* head = last > 0 ? &st.stages[last - 1]->head : &*st.native_head;
    if (!m->owner.bind(wt, head, rows, err)) return false;
    const int max_t = strata::program::batch_groups::slot_drafter_rows(m->ahead.on ? narrow : std::max(o.spec, 2), narrow);
    m->seats = std::vector<Impl::Seat>((size_t) state.seats());
    for (size_t i = 0; i < m->seats.size(); ++i) {
        Impl::Seat& s = m->seats[i];
        s.d = std::make_unique<MtpDrafter>();
        s.d->set_external_kv(true);
        const std::string who = "the drafter of seat " + std::to_string(i) + ": ";
        if (!s.d->load(o.mtp, *st.draft_geometry, state.session(last, (int) i), max_t, err, o.mtp_window, &m->owner))
            return err = who + err, false;
        s.d->set_max_drafts(std::max({m->alone, m->beside, m->ahead.on ? m->ahead.chain : 0}));
        s.d->set_ple_session(&state.session(0, (int) i));
        if (cudaMalloc((void**) &s.rows, (size_t) narrow * (size_t) m->stride * sizeof(float)) != cudaSuccess ||
            cudaEventCreateWithFlags(&s.copied, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return err = who + "its rows do not fit on the card", false;
        }
        s.d->set_rope_slot((int) i);
        // (a whole chunk's records now: a buffer freed beside a running window waits for it with the driver's lock held)
        if (!s.d->bind(wt, head, s.rows, err, &m->owner) || !s.d->reserve_prefill(std::max<int64_t>(narrow, o.prefill_chunk), err)) return err = who + err, false;
    }
    if (o.suffix_draft > 0) m->text = std::make_unique<TextDrafts>((int) m->seats.size(), o.suffix_draft, std::clamp(o.spec, 2, narrow));
    p_ = std::move(m);
    std::fprintf(stderr, "[host] MTP drafts: %d alone (chain probability at least %.2f), %d beside other chats while at most %d "
                         "decode; %zu drafters on card %d, %.0f MiB\n",
                 p_->alone, (double) p_->min_p, p_->beside, p_->most, p_->seats.size(), p_->owner.device(), (double) bytes() / 1048576.0);
    return true;
}

uint64_t SeatDrafts::bytes() const {
    uint64_t b = 0;
    if (p_)
        for (const Impl::Seat& s : p_->seats) b += s.d->vram_bytes() + (uint64_t) strata::kernels::kVerifyMaxT * (uint64_t) p_->stride * 4;
    return b;
}

int SeatDrafts::max_drafts() const {
    if (!p_) return 0;
    const Impl::AheadSet& a = p_->ahead;
    return std::max({p_->alone, p_->beside, p_->text ? p_->text->most() : 0, a.on ? std::max({a.rows, a.rows_lo, a.copy_rows}) - 1 : 0});
}
int SeatDrafts::max_drafts_beside() const { return p_ ? std::max(p_->alone, p_->beside) : 0; }

bool SeatDrafts::sizes_alone() const { return p_ && (p_->text != nullptr || p_->ahead.on); }

bool SeatDrafts::idle(uint64_t conv, std::string& err) {
    for (Impl::Seat& s : p_->seats)
        if (s.conv == conv && !Impl::quiet(s, err)) return false;
    return idle_seat_of(p_->seats, conv, err);
}

void SeatDrafts::set_ahead(std::function<int(uint64_t, int64_t, int32_t, int, int32_t*)> guessed) { p_->guessed = std::move(guessed); }

// generate.cpp's choice for the window ahead: text that was copied so far, or the drafts past the ones the window took.
int SeatDrafts::ahead(int seat, const int32_t* tok, int S, int64_t pos, int32_t* out) {
    Impl& m = *p_;
    Impl::Seat& s = m.seats[(size_t) seat];
    if (!m.ahead.on || !s.alone || s.anchor != tok[0] || s.next != pos || (reading && reading())) return 0;
    const auto ends = [&](int32_t t) {
        const auto& e = m.st.options->eos_ids;
        return std::find(e.begin(), e.end(), (int64_t) t) != e.end();
    };
    if (std::any_of(tok + 1, tok + S, ends)) return 0;
    if (s.d->draft_live()) {
        std::string err;
        int n = 0;
        const int r = s.d->draft_poll(s.got, &n, err);
        if (r < 0) return m.failed(s, err), 0;
        s.have = r == 0 ? s.d->draft_have() : n;
    }
    int n = 0;
    if (m.text && m.ahead.copy > 0 && !s.copy_asked) {
        s.copy_asked = true;
        int match = 0;
        const int c = m.text->after(seat, {tok + 1, (size_t) (S - 1)}, m.ahead.copy_rows, out, match);
        if (c >= 2 && match >= m.ahead.copy) n = std::min(c, match >= 2 * m.ahead.copy ? m.ahead.copy_rows : 4);   // (a longer match is trusted for more)
    }
    const bool copy = n > 0;
    if (!copy) {
        for (int j = 0; j + 1 < S && j < s.have; ++j)
            if (s.got[j] != tok[j + 1]) return 0;
        const int rows = m.low(s) ? m.ahead.rows_lo : m.ahead.rows;
        const float gate = m.low(s) ? m.ahead.gate_lo : m.ahead.gate;
        if (s.d->draft_live() && s.have < S - 1 + rows) return -1;
        if (s.have > S)
            for (; n < rows && S - 1 + n < s.have && (n == 1 || s.d->draft_prob(S - 1 + n) >= gate); ++n) out[n] = s.got[S - 1 + n];
    }
    if (n < 2 || ends(out[0])) return 0;
    m.copied += copy;
    return n;
}

int64_t SeatDrafts::ahead_copied() const { return p_ ? p_->copied : 0; }

const strata::core::QsaState* SeatDrafts::kv(int seat, const SeqView& row) {
    std::string err;
    Impl::Seat& s = p_->seats[(size_t) seat];
    const OnDevice on(p_->owner.device());
    if (p_->point(s, row, row.pos, err) && s.d->idle(err)) return &s.d->kv_state();
    p_->failed(s, err);
    return nullptr;
}

void SeatDrafts::prompt_rows(int seat, const SeqView& row, const float* rows, std::span<const int32_t> tokens, int64_t pos,
                             int32_t next, int64_t total, strata::prefill::Prefill* sp) {
    Impl::Seat& s = p_->seats[(size_t) seat];
    if (s.conv == row.conv && s.fault.stands(total)) return;
    const OnDevice on(p_->owner.device());
    std::string err;
    if (!take_prompt(seat, row, rows, tokens, pos, next, total, sp, err)) p_->failed(s, err), (void) s.fault.stands(total), s.fault.set();
}

bool SeatDrafts::take_prompt(int seat, const SeqView& row, const float* rows, std::span<const int32_t> tokens, int64_t pos,
                             int32_t next, int64_t total, strata::prefill::Prefill* sp, std::string& err) {
    Impl& m = *p_;
    Impl::Seat& s = m.seats[(size_t) seat];
    const int64_t T = (int64_t) tokens.size();
    if (T < 1) return true;
    if (!m.point(s, row, pos, err) || !m.catch_up(s, pos, tokens[0], err)) return false;
    if (s.total != total) s.d->set_prompt_len(s.total = total);
    std::vector<int32_t> after(tokens.begin() + 1, tokens.end());
    if (next >= 0) after.push_back(next);
    const int64_t n = (int64_t) after.size();   // (T - 1: the last cell waits for its next token)
    if (n > 0) {
        bool done = false;
        const bool split = !m.st.stages.empty();
        const strata::program::draft_kv::Plan plan =
            strata::program::draft_kv::plan(sp != nullptr, split, m.batched, strata::core::native_embed() != nullptr);
        const char* why = plan.why;
        if (plan.try_batched) done = sp->draft_kv(*s.d, rows, after.data(), n, pos, err, &why);
        if (!err.empty()) return false;
        if (split && (done || why != nullptr) && !m.said.exchange(true))
            std::fprintf(stderr, "[host] SAGUARO_SPLIT_MTP_BATCH: %s\n", done ? "the draft layer's prompt K/V in batches" : why);
        if (!done && !s.d->prefill(rows, after.data(), n, pos, err)) return false;
    }
    return n == T || m.keep(s, rows + (T - 1) * m.stride, tokens.last(1), pos + T - 1, nullptr, err);
}

void SeatDrafts::window_ran(int seat, const SeqView& row, const float* rows, std::span<const int32_t> tokens, cudaStream_t after) {
    Impl& m = *p_;
    Impl::Seat& s = m.seats[(size_t) seat];
    const OnDevice on(m.owner.device());
    if (s.alone && s.offered > 0) s.taken = 0.9f * s.taken + 0.1f * (float) std::min((int) tokens.size() - 1, s.offered) / (float) s.offered;
    s.turn_before = s.turn;
    s.turn = ++m.turn;
    if (seat == m.text_seat) m.text_kept = (int) tokens.size();
    if (s.conv == row.conv && s.fault.on()) return;
    std::string err = "a window it cannot keep";
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = !tokens.empty() && tokens.size() <= (size_t) strata::kernels::kVerifyMaxT && m.point(s, row, row.pos, err) && m.catch_up(s, row.pos, tokens[0], err) && m.keep(s, rows, tokens, row.pos, after, err);
    m.keep_ms += Impl::ms_from(t0);
    if (!ok) m.failed(s, err);
}

Status SeatDrafts::propose(std::span<const spec::DraftReq> reqs, spec::DraftOut& out) {
    step_mark("propose", (int) reqs.size());
    Impl& m = *p_;
    const OnDevice on(m.owner.device());
    std::string err;
    std::vector<Impl::Seat*> live(reqs.size(), nullptr);
    const auto stop = [&](const std::string& why) {
        std::string e;
        for (Impl::Seat* s : live)
            if (s != nullptr) s->d->draft_cancel(), (void) s->d->idle(e);
        return Status::fail("qfn drafts: " + why);
    };
    std::fill(out.n.begin(), out.n.end(), 0);
    const auto t0 = std::chrono::steady_clock::now();
    Impl::Told at;
    int beside = 1;
    const int text_last = std::exchange(m.text_seat, -1);   // (a round without a pick: that window teaches nothing)
    for (size_t i = 0; i < reqs.size(); ++i) {
        const spec::DraftReq& q = reqs[i];
        const auto tb = std::chrono::steady_clock::now();
        const int seat = m.hold(q.row, err);
        if (seat < 0) return stop(err);
        Impl::Seat& s = m.seats[(size_t) seat];
        if (!m.point(s, q.row, q.row.pos, err)) {
            m.failed(s, err);
            continue;
        }
        const int64_t a = q.row.pos - s.pos - 1;
        if (s.tokens.empty() || a < 0 || a >= (int64_t) s.tokens.size()) {   // (nothing to draft from: a restored chat's first step)
            s.tokens.clear();
            continue;
        }
        const int n = beside = m.decoding(s);
        at.bind += Impl::ms_from(tb);
        const int k = std::min({q.max_drafts, n > 1 ? m.beside : m.alone, out.stride});
        if (k <= 0 || n > m.most) continue;   // (its rows wait for the next window's catch-up)
        std::vector<int32_t> t(s.tokens.begin() + 1, s.tokens.end());
        t.push_back(0);
        t[(size_t) a] = q.anchor;
        s.tokens.clear();
        // alone the chain stops at --spec-min-p; beside others the drafts come all at once
        const auto tl = std::chrono::steady_clock::now();
        // (the window ahead: a longer chain, which goes on beside the window)
        const bool ahead = m.ahead.on && n == 1 && reqs.size() == 1 && !(reading && reading());
        const int64_t from = s.pos;
        s.d->draft_need(m.min_p, m.alone, ahead && m.low(s) ? m.ahead.rows_lo - 1 : 0);
        if (!s.d->draft_launch((int) a + 1, t.data(), from, (int) a, ahead ? m.ahead.chain : k,
                               n > 1 ? 0.0f : !ahead ? m.min_p : m.low(s) ? m.ahead.gate_lo : m.ahead.gate, err)) {
            m.failed(s, err);
            continue;
        }
        at.launch += Impl::ms_from(tl);
        if (ahead) {
            s.alone = true, s.copy_asked = false, s.have = s.offered = 0, s.anchor = q.anchor, s.next = q.row.pos;
            if (m.text) m.text->follow(seat, q.text, q.anchor, q.request);
            int32_t* const to = &out.tokens[i * (size_t) out.stride];
            if (const int g = m.guessed ? m.guessed(q.row.conv, q.row.pos, q.anchor, std::min(q.max_drafts, out.stride), to) : 0; g > 0) {
                out.n[i] = s.offered = g;   // (that window runs already)
                if (!out.q.empty()) std::fill_n(&out.q[i * (size_t) out.stride], g, 1.0f);
                if (m.text) m.text->forget();
                continue;
            }
        }
        live[i] = &s;
    }
    step_mark("drafting", (int) reqs.size());
    // a drafter's tokens come over several polls: each its own buffer
    constexpr size_t kGot = (size_t) strata::kernels::kVerifyMaxT + 1;
    std::vector<int32_t> all(live.size() * kGot);
    for (auto left = std::count_if(live.begin(), live.end(), [](auto* s) { return s != nullptr; }); left > 0;) {
        const auto tp = std::chrono::steady_clock::now();
        if (meanwhile) meanwhile();
        const double turn = Impl::ms_from(tp);
        at.pump += turn, at.pump_max = std::max(at.pump_max, turn);
        for (size_t i = 0; i < live.size(); ++i) {
            if (live[i] == nullptr) continue;
            int n = 0;
            Impl::Seat& s = *live[i];
            const bool ahead = s.alone;
            int32_t* const got = ahead ? s.got : all.data() + i * kGot;
            int r = s.d->draft_poll(got, &n, err);
            if (r < 0) {
                m.failed(*live[i], err);
                live[i] = nullptr;
                --left;
                continue;
            }
            int sure = 0;
            if (ahead && r >= 0) {   // the window takes the drafts that clear --spec-min-p; the round may go on
                if (r == 0) n = s.d->draft_have();
                s.have = n;
                while (sure < n && sure < m.alone && s.d->draft_prob(sure) >= m.min_p) ++sure;
                if (sure < n || sure >= m.alone) r = 1;
            }
            if (r == 0) continue;
            n = std::min({n, reqs[i].max_drafts, out.stride});
            const bool lone = beside == 1 && reqs.size() == 1;
            if (lone) n = std::min(n, m.alone);
            for (int j = 0; j < n; ++j) {
                out.tokens[i * (size_t) out.stride + (size_t) j] = got[j];
                if (!out.q.empty()) out.q[i * (size_t) out.stride + (size_t) j] = live[i]->d->draft_prob(j);
            }
            out.n[i] = n;
            if (lone) {   // alone only the drafts that clear --spec-min-p, or a copy of earlier text
                sure = std::min(n, ahead ? sure : s.d->sure_drafts());
                const int seat = (int) (live[i] - m.seats.data());
                out.n[i] = sure;
                if (m.text) {
                    const bool read = reading && reading();
                    const uint64_t graphs = captures ? captures() : 0;
                    if (!ahead && seat == text_last && m.text_kept > 0 && !read && graphs == m.text_captures) m.text->learn(m.text_kept, Impl::ms_from(m.text_from));
                    else m.text->forget();
                    float* const q = out.q.empty() ? nullptr : &out.q[i * (size_t) out.stride];
                    out.n[i] = m.text->pick(seat, reqs[i].text, reqs[i].anchor, reqs[i].request, std::min(reqs[i].max_drafts, out.stride),
                                            &out.tokens[i * (size_t) out.stride], q, n, sure);
                    m.text_seat = read ? -1 : seat, m.text_kept = 0, m.text_captures = graphs, m.text_from = std::chrono::steady_clock::now();
                }
                s.offered = out.n[i];
            }
            live[i] = nullptr;
            --left;
            if (at.first == 0) at.first = Impl::ms_from(t0);
        }
    }
    step_mark("drafted", (int) reqs.size());
    if (m.trace && !reqs.empty()) {
        Impl::Told& t = m.told[std::min(beside, Impl::kTold - 1)][std::min((int) reqs.size(), Impl::kTold - 1)];
        ++t.rounds, t.bind += at.bind, t.launch += at.launch, t.first += at.first, t.all += Impl::ms_from(t0), t.pump += at.pump;
        t.pump_max = std::max(t.pump_max, at.pump_max), t.keep += m.keep_ms, t.idle += m.idle_ms;
        m.keep_ms = m.idle_ms = 0;
    }
    return {};
}

}  // namespace saguaro::model::qfn
