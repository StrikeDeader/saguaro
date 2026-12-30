// src/spec/suffix_drafter.cpp - see include/saguaro_qfn/spec/suffix_drafter.hpp.
#include "saguaro_qfn/spec/suffix_drafter.hpp"

#include <algorithm>

namespace strata::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
}  // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match, max_match)) {
    size_t cap = 1024;
    while (cap < capacity_tokens * 2) cap <<= 1;          // load factor <= 0.5 (append grows it)
    table_.assign(cap, Slot{});
    mask_ = cap - 1;
    hist_.reserve(capacity_tokens);
}

void SuffixDrafter::reset() {
    hist_.clear();
    std::fill(table_.begin(), table_.end(), Slot{});
    last_match_ = 0;
    cursor_ = -1;
    gap_ = 0;
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;   // never 0
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table_[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            return &s;
        }
    }
    return nullptr;
}

void SuffixDrafter::reserve(size_t tokens) {
    size_t cap = table_.size();
    while (cap < tokens * 2) cap <<= 1;
    if (cap == table_.size()) return;
    std::vector<Slot> old(cap, Slot{});
    old.swap(table_);
    mask_ = cap - 1;
    for (const Slot& s : old)
        if (s.key != 0) *find_slot(s.key, true) = s;
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    reserve(hist_.size() + n);
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        if (end < 2) continue;
        Slot* s = find_slot(key_at(end), true);
        if (s == nullptr) continue;
        for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
        s->pos[0] = (uint32_t) end;
        if (s->n < WAYS) ++s->n;
    }
}

int SuffixDrafter::match_at(size_t p, size_t cur) const {
    int len = 0;
    while (len < max_match_ && len <= (int) p && hist_[p - len] == hist_[cur - len]) ++len;
    return len;
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    const Slot* s = find_slot(key_at(cur), false);
    if (s == nullptr) return 0;
    size_t best_end = 0;
    int best_len = 0;
    int best_score = 0;
    // burst-a: while the switch is on and the streak gate is up, a candidate the forward cursor can re-lock
    // onto - the unchanged text past an edit, its end just past the last locked position and within
    // kRelockWindow tokens of it - scores the bonus.  Only real matches (len >= min_match) are lifted, so a
    // hash collision or a bigram can never win on the bonus alone; ties keep the newer (most-recent-first).
    const bool relock = burst_edit_ && burst_active_;
    for (int w = 0; w < s->n; ++w) {
        const size_t p = s->pos[w];
        if (p >= cur) continue;                             // the current suffix itself
        const int len = match_at(p, cur);
        int score = len;
        if (relock && len >= min_match_ && cursor_ >= 0 && (long long) p > cursor_
            && (long long) p - cursor_ <= kRelockWindow)
            score += kRelockBonus;
        if (score > best_score) { best_score = score; best_len = len; best_end = p; }
    }
    if (hold_ && gap_ > 0 && gap_ <= cur)
        if (const int len = match_at(cur - gap_, cur); len >= best_len) best_len = len, best_end = cur - gap_;
    if (best_len < min_match_) return 0;
    if (hold_ && best_len >= 2 * min_match_) gap_ = cur - best_end;   // (a short match is no passage yet)
    if (burst_edit_) cursor_ = (long long) best_end;        // the cursor follows the lock while the switch is on
    last_match_ = best_len;
    int k = 0;
    // The continuation may run into the current suffix (periodic text); reading history up to `cur` is valid.
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) {
    if (n_extra <= 0) return propose(max_k, out);
    // the index holds the history's trigrams only: appended without indexing, the extra tokens just form the suffix
    const size_t n0 = hist_.size();
    hist_.insert(hist_.end(), extra, extra + n_extra);
    const int k = propose(max_k, out);
    hist_.resize(n0);
    return k;
}

}  // namespace strata::spec
