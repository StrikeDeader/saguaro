// include/saguaro/program/read_layers.hpp - live read beats WITHIN a prompt chunk for the non-QFN engines (int-134
// card smoke: pa10's beats came only at chunk ends, so a 4K-8K chunk on T4s moved the server's read rate once per
// 5-24 s).  QFN's design, ported: its ReadProgress (engines/qfn/include/saguaro_qfn/program/read_progress.hpp, copied as
// is below) counts a read's tokens as tokens x (layers done / all layers) from host points between the layer passes,
// over every card of a split.  The engines' prompt layer loops call tick() at those host points; the engine's
// serve code installs a Scope around a read that turns the ticks into ReadBeat lines (read_beat.hpp).  No Scope
// installed: tick() is a load and a return (decode, tests, every read without a server).
//
// One read at a time is the engines' shape (a beside read runs alone, a --parallel engine reads one request's
// chunk at a time): the newest Scope takes the ticks; reads may end in any order, and a read's end waits for the
// ticks still running its handler (they run on the engines' worker threads).
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "read_beat.hpp"

namespace maya::program {

class ReadProgress {
  public:
    /// The read covers prompt tokens [from, upto); every card together spans `total_layers` layers.
    void reset(int64_t from, int64_t upto, int64_t total_layers) {
        std::lock_guard<std::mutex> lk(mu_);
        from_ = from;
        upto_ = upto;
        total_ = total_layers;
        best_ = 0;
        full_ = 0;
        card_.clear();
        // (no end sentinel on purpose: a chunk end no report revealed stays unknown, so a card alone at the head
        //  of the pipeline gets no part-credit for the chunk it is in - exactly the figure it printed before U5b)
        bounds_.clear();
    }

    /// A host point between the layer passes: card `lb` has finished `pass` of its `passes` layers while working
    /// on the chunk that starts at the absolute position `pos0` (every token below it that card has read).
    /// `chunk` (> 0): that chunk's tokens - its end is then a known boundary, so the card at the head of the
    /// pipeline (or a single card) counts its passed layers of the chunk too and the figure moves layer by layer
    /// (f8: a one-chunk read on a split otherwise printed done=0 until the chunk ended).  0: as before.
    void report(int64_t lb, int64_t pos0, int64_t pass, int64_t passes, int64_t chunk = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        if (upto_ <= from_ || total_ <= 0 || passes <= 0) return;
        Card c;
        c.p0 = clamp_(pos0);
        c.pass = std::max<int64_t>(0, std::min(pass, passes));
        c.passes = passes;
        card_[lb] = c;
        mark_bound_(c.p0);   // a position any card reaches is a real chunk boundary (same chunk sequence for all)
        if (chunk > 0) mark_bound_(clamp_(pos0 + chunk));
        refresh_();
    }

    /// Tokens below `pos` have passed every card (the last stage finished a chunk there): full credit.
    void report_full(int64_t pos) {
        std::lock_guard<std::mutex> lk(mu_);
        if (upto_ <= from_ || total_ <= 0) return;
        full_ = std::max(full_, clamp_(pos));
        mark_bound_(full_);
        refresh_();
    }

    /// The tokens of this read whose reading is complete: never decreasing, within [0, new].
    int64_t done() const {
        std::lock_guard<std::mutex> lk(mu_);
        return best_;
    }

  private:
    struct Card {
        int64_t p0 = 0, pass = 0, passes = 0;   // p0 relative to `from_`
    };

    int64_t clamp_(int64_t pos) const { return std::max<int64_t>(0, std::min(pos - from_, upto_ - from_)); }

    /// Keep `pos` (relative) as a known chunk boundary, ascending and free of duplicates.  A position a card
    /// reaches, or the last stage's chunk end, is on the chunk sequence every card follows, so it stays a true
    /// boundary even after the card that reported it moves on - that is what bounds a lagging card's part-credit
    /// to the chunk it is really in.
    void mark_bound_(int64_t pos) {
        const auto it = std::lower_bound(bounds_.begin(), bounds_.end(), pos);
        if (it != bounds_.end() && *it == pos) return;
        bounds_.insert(it, pos);
    }

    /// The sum over the cards of the layers each gives every token: `passes` for each token below the card's
    /// position (it has read them) and `pass` for each token of the part of its current chunk that runs to the
    /// next boundary another report revealed (no such boundary: the card is alone at the head and counts no part
    /// of its own chunk - what a single card printed before).  Divided over all layers; `full_` floors it.
    void refresh_() {
        double sum = 0.0;
        for (const auto& [lb, c] : card_) {
            const auto it = std::upper_bound(bounds_.begin(), bounds_.end(), c.p0);
            const int64_t b = it == bounds_.end() ? c.p0 : *it;   // its current chunk's end, if some report gave it
            sum += (double) c.p0 * (double) c.passes + (double) (b - c.p0) * (double) c.pass;
        }
        double v = std::max<double>((double) full_, sum / (double) total_);
        const int64_t newn = upto_ - from_;
        int64_t now = (int64_t) (v + 0.5);
        now = std::max<int64_t>(0, std::min(now, newn));
        if (now > best_) best_ = now;
    }

    mutable std::mutex mu_;
    int64_t from_ = 0, upto_ = 0, total_ = 0;   // the read's range and its total layers
    int64_t best_ = 0, full_ = 0;               // relative to from_
    std::map<int64_t, Card> card_;              // card -> its latest host point
    std::vector<int64_t> bounds_;               // chunk boundaries reported so far (relative, ascending)
};


namespace read_layers {

/// The installed read's handler: (stage's first layer, chunk's first position, layers passed, the stage's layers,
/// the chunk's tokens).  Called from the engine's prompt threads.
using Fn = std::function<void(int64_t lb, int64_t pos0, int64_t pass, int64_t passes, int64_t chunk)>;

// One installed read: its handler and the ticks running it right now (a Scope's end waits them out - the handler
// captures the Beats it belongs to, which dies with the Scope)
struct Entry {
    Fn fn;
    std::mutex mu;
    std::condition_variable cv;
    int calls = 0;
};

struct Hook {
    std::mutex mu;
    std::vector<std::shared_ptr<Entry>> live;   // installed reads, the newest last (the one ticks go to)
    std::atomic<bool> on{false};
};
inline Hook& hook() {
    static Hook h;
    return h;
}

/// A host point between a prompt chunk's layer passes: the stage whose first layer is `lb` has passed `pass` of
/// its `passes` layers of the chunk [pos0, pos0 + chunk).  Called from the engines' prompt threads (a split's
/// parts, DeepSeek's device threads, Ling's stages): the read's handler runs outside the hook's lock, counted, so
/// the read's end waits for it.
inline void tick(int64_t lb, int64_t pos0, int64_t pass, int64_t passes, int64_t chunk) {
    Hook& h = hook();
    if (!h.on.load(std::memory_order_relaxed)) return;
    std::shared_ptr<Entry> e;
    {
        std::lock_guard<std::mutex> lk(h.mu);
        if (h.live.empty()) return;
        e = h.live.back();
        std::lock_guard<std::mutex> ek(e->mu);
        ++e->calls;
    }
    if (e->fn) e->fn(lb, pos0, pass, passes, chunk);
    {
        std::lock_guard<std::mutex> ek(e->mu);
        --e->calls;
    }
    e->cv.notify_all();
}

/// The read's handler for its lifetime.  Reads end in any order (the newest installed is the one ticks go to);
/// the end removes this read's handler and waits for the ticks still running it, so nothing it captures is used
/// after it.
class Scope {
public:
    explicit Scope(Fn fn) : e_(std::make_shared<Entry>()) {
        e_->fn = std::move(fn);
        Hook& h = hook();
        std::lock_guard<std::mutex> lk(h.mu);
        h.live.push_back(e_);
        h.on.store(true, std::memory_order_relaxed);
    }
    ~Scope() {
        Hook& h = hook();
        {
            std::lock_guard<std::mutex> lk(h.mu);
            for (auto it = h.live.begin(); it != h.live.end(); ++it)
                if (*it == e_) {
                    h.live.erase(it);
                    break;
                }
            h.on.store(!h.live.empty(), std::memory_order_relaxed);
        }
        std::unique_lock<std::mutex> ek(e_->mu);   // (no new tick reaches it now: wait out the ones running)
        e_->cv.wait(ek, [this] { return e_->calls == 0; });
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    std::shared_ptr<Entry> e_;
};

/// The usual install: a read of prompt tokens [reused, upto) through `layers` layers in all, beaten as RHB lines of
/// `rid` on `beat` with the read's running time from `ms()`.  chunk_end(pos) gives a finished chunk full credit
/// (the engine's own per-chunk progress point); the figure never walks back (ReadProgress, then ReadBeat's belt).
class Beats {
public:
    Beats(ReadBeat& beat, long long rid, int64_t reused, int64_t upto, int64_t layers, std::function<double()> ms)
        : beat_(beat), rid_(rid), reused_(reused), upto_(upto), total_(std::max<int64_t>(1, layers)),
          floor_(reused), ms_(std::move(ms)),
          scope_([this](int64_t lb, int64_t pos0, int64_t pass, int64_t passes, int64_t chunk) {
              {
                  std::lock_guard<std::mutex> lk(mu_);
                  Card& c = cards_[lb];
                  c.p0 = pos0, c.pass = pass, c.passes = std::max<int64_t>(1, passes), c.chunk = chunk;
                  if (chunk > 0) chunk_ = chunk;
              }
              emit_();
          }) {}
    // a chunk every card has passed ends at `pos` (the engine's own progress point), or a piece starts there
    void chunk_end(int64_t pos) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            floor_ = std::max(floor_, std::min(pos, upto_));
        }
        emit_();
    }
    int64_t done() {
        std::lock_guard<std::mutex> lk(mu_);
        return figure_();
    }

private:
    struct Card {
        int64_t p0 = 0, pass = 0, passes = 1, chunk = 0;
    };
    // The tokens every layer has read, weighted over the layers (QFN's ReadProgress idea, int-134 card round 6): each
    // card that reported counts its layers at the position it has passed (its chunk start, plus its passes' share of
    // the chunk); the layers of the cards that have not reported yet - a fresh read's other stages, a piece's
    // first beats - count at the floor (the last full chunk end, or the piece's start), never at 0: a figure that
    // dropped the unreported stages to 0 sat below the floor for every chunk after the first (only chunk 1 moved).
    int64_t figure_() {
        int64_t known = 0;
        double sum = 0.0;
        for (const auto& [lb, c] : cards_) {
            (void) lb;
            const double at = (double) c.p0 + (c.chunk > 0 ? (double) c.chunk * (double) c.pass / (double) c.passes : 0.0);
            sum += (double) c.passes * std::max<double>((double) floor_, std::min<double>(at, (double) upto_));
            known += c.passes;
        }
        const int64_t total = std::max(total_, known);
        sum += (double) (total - known) * (double) floor_;
        const int64_t now = std::max<int64_t>(floor_, (int64_t) (sum / (double) total)) - reused_;
        best_ = std::max(best_, std::min<int64_t>(now, upto_ - reused_));
        return best_;
    }
    // (the line names the chunk size (chunk=) with pos0=-1: the server's restart gate reads the unit's size from it
    //  - a chunk-end PP line a little below the beats' cross-card figure is the engine running behind its own share,
    //  not a restarted read (int-134 card: GLM's chunk-end spikes) - while pos0=-1 adds no share of its own, the
    //  figure already holds it)
    void emit_() {
        int64_t d, ch;
        {
            std::lock_guard<std::mutex> lk(mu_);
            d = figure_();
            ch = chunk_;
        }
        if (d > 0)
            beat_.beat(rid_, (long long) d, (long long) (upto_ - reused_), (long long) reused_, ms_(), 0.0, -1LL,
                       (long long) ch);
    }
    ReadBeat& beat_;
    long long rid_;
    int64_t reused_, upto_, total_, floor_, best_ = 0, chunk_ = 0;
    std::function<double()> ms_;
    std::mutex mu_;
    std::map<int64_t, Card> cards_;   // stage (its first layer) -> its latest host point
    Scope scope_;   // (last: installed once the rest is built, removed first)
};

}  // namespace read_layers

}  // namespace maya::program
