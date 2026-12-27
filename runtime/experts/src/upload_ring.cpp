// runtime/experts/src/upload_ring.cpp - see saguaro/experts/upload_ring.hpp.
#include "saguaro/experts/upload_ring.hpp"

#include <algorithm>

namespace saguaro::experts {

UploadRing::UploadRing(const Geometry& geo, const UploadOptions& o)
    : geo_(geo), o_(o), slot_((size_t) std::max(o.slots, 0)), where_((size_t) geo.n(), kNone),
      misses_((size_t) geo.n(), 0), missed_at_((size_t) geo.n(), 0) {}

bool UploadRing::landed(Slot& s, const CopyDone& done) {
    if (s.state == Slot::flying && done(s.token)) {
        s.state = Slot::ready;
        s.src.release();
    }
    return s.state == Slot::ready;
}

int UploadRing::request(int64_t layer, int64_t expert, bool guess, const CopyDone& done) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!in_range(layer, expert) || geo_.bytes(layer) > o_.slot_bytes) return -1;
    const size_t k = (size_t) (layer * geo_.n_expert + expert);
    if (where_[k] != kNone) return -1;
    if (o_.admit > 1 && !guess) {
        if (steps_ > missed_at_[k] + 4) misses_[k] = 0;
        missed_at_[k] = steps_;
        if (misses_[k] < 255) ++misses_[k];
        if (misses_[k] < o_.admit) return -1;
    }
    if (started_ >= o_.budget) { ++st_.over_budget; return -1; }
    // a free slot, else the one named longest ago that no step can still read
    int v = -1;
    for (size_t i = 0; i < slot_.size(); ++i) {
        Slot& s = slot_[i];
        if (s.state == Slot::idle) { v = (int) i; break; }
        if (s.state == Slot::booked || s.last + (uint64_t) o_.depth > steps_) continue;
        if (!landed(s, done)) continue;
        if (v < 0 || s.last < slot_[(size_t) v].last) v = (int) i;
    }
    if (v < 0) { ++st_.full; return -1; }
    Slot& s = slot_[(size_t) v];
    if (s.key >= 0) {
        where_[(size_t) s.key] = kNone;
        if (!s.used) ++st_.wasted;
    }
    s.key = (int64_t) k;
    s.state = Slot::booked;
    s.guess = guess;
    s.used = false;
    s.last = steps_;
    s.token = 0;
    where_[k] = v;
    ++started_;
    ++st_.copies;
    st_.guesses += guess;
    return v;
}

void UploadRing::issued(int slot, Batch&& src, CopyToken token) {
    std::lock_guard<std::mutex> lk(mu_);
    Slot& s = slot_[(size_t) slot];
    s.src = std::move(src);
    s.token = token;
    s.state = Slot::flying;
}

void UploadRing::failed(int slot) {
    std::lock_guard<std::mutex> lk(mu_);
    Slot& s = slot_[(size_t) slot];
    if (s.key >= 0) where_[(size_t) s.key] = kNone;
    s.key = -1;
    s.state = Slot::idle;
    s.src.release();
    ++st_.failed;
}

int UploadRing::take(int64_t layer, int64_t expert, const CopyDone& done) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!in_range(layer, expert)) return -1;
    const int32_t w = where_[(size_t) (layer * geo_.n_expert + expert)];
    if (w < 0) return -1;
    Slot& s = slot_[(size_t) w];
    if (!landed(s, done)) { ++st_.late; return -1; }
    s.last = steps_;
    s.used = true;
    ++st_.hits;
    st_.guess_hits += s.guess;
    return w;
}

void UploadRing::step_done() {
    std::lock_guard<std::mutex> lk(mu_);
    ++steps_;
    started_ = 0;
}

void UploadRing::settle(const CopyDone& done) {
    std::lock_guard<std::mutex> lk(mu_);
    for (Slot& s : slot_) (void) landed(s, done);
}

void UploadRing::hold(int64_t layer, int64_t expert) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!in_range(layer, expert)) return;
    int32_t& w = where_[(size_t) (layer * geo_.n_expert + expert)];
    if (w >= 0) slot_[(size_t) w].key = -1;   // its state stays: a copy or a step may still be in it
    w = kHeld;
}

void UploadRing::unhold(int64_t layer, int64_t expert) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!in_range(layer, expert)) return;
    int32_t& w = where_[(size_t) (layer * geo_.n_expert + expert)];
    if (w == kHeld) w = kNone;
}

UploadStats UploadRing::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return st_;
}

uint32_t StreamRing::start(int jobs) {
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_ || jobs < 0 || jobs > WorkQueue::kMaxJobs || issued_ < (int) full_.size()) return 0;
    full_.assign((size_t) jobs, 0);
    issued_ = 0;
    return queue_.open(jobs);
}

bool StreamRing::wait_buffer(int job, CopyToken& before) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return stop_ || issued_ > job - buffers(); });
    before = token_[(size_t) buffer(job)];
    return !stop_;
}

void StreamRing::filled(int job) {
    { std::lock_guard<std::mutex> lk(mu_); full_[(size_t) job] = 1; }
    cv_.notify_all();
}

bool StreamRing::wait_filled(int job) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return stop_ || full_[(size_t) job]; });
    return !stop_;
}

void StreamRing::issued(int job, CopyToken token) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        token_[(size_t) buffer(job)] = token;
        issued_ = job + 1;
    }
    cv_.notify_all();
}

void StreamRing::stop() {
    { std::lock_guard<std::mutex> lk(mu_); stop_ = true; }
    cv_.notify_all();
}

}  // namespace saguaro::experts
