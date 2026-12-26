// runtime/experts/src/source.cpp - see saguaro/experts/source.hpp and tiered_source.hpp.
#include "saguaro/experts/tiered_source.hpp"

#include <algorithm>

namespace saguaro::experts {

uint64_t ExpertLayout::part_at(int64_t layer, size_t part) const {
    const std::vector<ExpertPart>& ps = layers[(size_t) layer];
    const uint64_t a = std::max<uint64_t>(align, 1);
    uint64_t at = 0;
    for (size_t i = 0; i < part; ++i) at = (at + ps[i].bytes + a - 1) / a * a;
    return at;
}

uint64_t ExpertLayout::max_blob() const {
    uint64_t m = 0;
    for (int64_t l = 0; l < n_layers(); ++l) m = std::max(m, blob_bytes(l));
    return m;
}

uint64_t ExpertLayout::total_bytes() const {
    uint64_t t = 0;
    for (int64_t l = 0; l < n_layers(); ++l) t += blob_bytes(l) * (uint64_t) n_expert;
    return t;
}

Geometry ExpertLayout::geometry() const {
    Geometry g;
    g.n_layers = n_layers();
    g.n_expert = n_expert;
    for (int64_t l = 0; l < n_layers(); ++l) g.layer_bytes.push_back(blob_bytes(l));
    return g;
}

bool ExpertLayout::check(const std::vector<uint64_t>& file_bytes, std::string& err) const {
    if (layers.empty() || n_expert <= 0) { err = "the expert layout is empty"; return false; }
    if (file_bytes.size() != files.size()) { err = "the expert layout's files were not all measured"; return false; }
    for (size_t l = 0; l < layers.size(); ++l) {
        if (layers[l].empty()) { err = "layer " + std::to_string(l) + " has no expert parts"; return false; }
        for (const ExpertPart& p : layers[l]) {
            const std::string where = "layer " + std::to_string(l) + "'s experts";
            if (p.file < 0 || (size_t) p.file >= files.size()) { err = where + " name a file that is not listed"; return false; }
            if (p.bytes == 0 || (n_expert > 1 && p.stride < p.bytes)) { err = where + " overlap or are empty"; return false; }
            const uint64_t size = file_bytes[(size_t) p.file], last = (uint64_t) (n_expert - 1);
            if (p.bytes > size || p.offset > size - p.bytes || (last > 0 && p.stride > (size - p.bytes - p.offset) / last)) {
                err = where + " run past the end of " + files[(size_t) p.file];
                return false;
            }
        }
    }
    return true;
}

Batch& Batch::operator=(Batch&& o) noexcept {
    if (this != &o) {
        release();
        blobs = std::move(o.blobs);
        slot_ = std::move(o.slot_);
        key_ = std::move(o.key_);
        hold_ = std::move(o.hold_);
        src_ = o.src_;
        o.src_ = nullptr;
        o.blobs.clear();
        o.slot_.clear();
        o.key_.clear();
    }
    return *this;
}

void Batch::release() {
    if (src_ != nullptr) src_->drop(*this);
    src_ = nullptr;
    blobs.clear();
    slot_.clear();
    key_.clear();
    hold_ = reader_fence::AsyncHold();
}

bool ExpertSource::acquire(int64_t layer, const int32_t* experts, int64_t n, Batch& out, std::string& err) {
    if (!begin(layer, experts, n, out, err)) return false;
    std::vector<int32_t> landed;
    do {
        if (!wait_some(out, landed, err)) {
            out.release();
            return false;
        }
    } while (!landed.empty());
    return true;
}

bool TieredSource::open(const std::vector<RamStore::Pair>& ranked, const FileOptions& f, const RamOptions& r,
                        std::string& err) {
    if (!files_.open(f, err)) return false;
    if (ranked.empty() || r.budget == 0) return true;
    const bool ok = ram_.load(ranked, r, [this](const int32_t* l, const int32_t* e, uint8_t* const* dst, size_t n,
                                                std::string& why) { return files_.read(l, e, dst, n, why); }, stop_, err);
    if (!ok) files_.close();
    return ok;
}

bool TieredSource::begin(int64_t layer, const int32_t* experts, int64_t n, Batch& out, std::string& err) {
    out.release();
    if (stop_.load(std::memory_order_acquire)) { err = "stopped"; return false; }
    for (int64_t i = 0; i < n; ++i)
        if (!layout_.holds(layer, experts[i])) {
            err = "there is no expert " + std::to_string(experts[i]) + " in layer " + std::to_string(layer);
            return false;
        }
    out.src_ = this;
    out.hold_ = ram_.fence().hold_async();   // before the first pointer is taken: a give-way from here on waits for it
    out.blobs.resize((size_t) n);
    out.slot_.assign((size_t) n, -1);
    out.key_.resize((size_t) n);
    std::vector<int32_t> cold;
    uint64_t hits = 0;
    for (int64_t i = 0; i < n; ++i) {
        Blob& b = out.blobs[(size_t) i];
        out.key_[(size_t) i] = layer * layout_.n_expert + experts[i];
        b.bytes = layout_.blob_bytes(layer);
        b.p = ram_.find(layer, experts[i], &b.pinned);
        if (b.p != nullptr) { b.from = Tier::Ram; ++hits; }
        else if (std::find(cold.begin(), cold.end(), experts[i]) == cold.end()) cold.push_back(experts[i]);
    }
    ram_hits_.fetch_add(hits, std::memory_order_relaxed);
    if ((int64_t) cold.size() > files_.slots()) {
        err = "layer " + std::to_string(layer) + " needs " + std::to_string(cold.size()) + " experts from the drive at once, "
              "its cache holds " + std::to_string(files_.slots());
        out.release();
        return false;
    }
    for (int64_t i = 0; i < n; ++i) {
        Blob& b = out.blobs[(size_t) i];
        if (b.p != nullptr) continue;
        const int32_t s = files_.use(layer, experts[i], err);
        if (s < 0) { out.release(); return false; }
        out.slot_[(size_t) i] = s;
        b.pinned = files_.pinned();
        if (files_.state(s) == FileTier::State::ready) b.p = files_.data(s);
    }
    return true;
}

bool TieredSource::wait_some(Batch& b, std::vector<int32_t>& landed, std::string& err) {
    landed.clear();
    for (;;) {
        std::vector<int32_t> open(b.blobs.size(), -1);
        bool any = false;
        for (size_t i = 0; i < b.blobs.size(); ++i) {
            if (b.blobs[i].p != nullptr) continue;
            const int32_t s = b.slot_[i];
            const FileTier::State st = files_.state(s);
            if (st == FileTier::State::failed) { err = files_.why(s); return false; }
            if (st == FileTier::State::ready) {
                b.blobs[i].p = files_.data(s);
                landed.push_back((int32_t) i);
            } else {
                open[i] = s;
                any = true;
            }
        }
        if (!landed.empty() || !any) return true;
        if (!files_.wait_any(open)) { err = "stopped"; return false; }
    }
}

void TieredSource::prefetch(int64_t layer, const int32_t* experts, int64_t n) {
    for (int64_t i = 0; i < n; ++i)
        if (layout_.holds(layer, experts[i]) && ram_.find(layer, experts[i]) == nullptr) files_.ahead(layer, experts[i]);
}

bool TieredSource::copy_many(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n,
                             std::string& err) {
    if (stop_.load(std::memory_order_acquire)) { err = "stopped"; return false; }
    const reader_fence::AsyncHold hold = ram_.fence().hold_async();
    std::vector<int32_t> l, e;
    std::vector<uint8_t*> d;
    for (size_t i = 0; i < n; ++i) {
        if (!layout_.holds(layers[i], experts[i])) { err = "an expert that is not in the model"; return false; }
        if (const uint8_t* p = ram_.find(layers[i], experts[i])) {
            std::copy(p, p + layout_.blob_bytes(layers[i]), dst[i]);
            ram_hits_.fetch_add(1, std::memory_order_relaxed);
        } else {
            l.push_back(layers[i]);
            e.push_back(experts[i]);
            d.push_back(dst[i]);
        }
    }
    return l.empty() || files_.read(l.data(), e.data(), d.data(), l.size(), err);
}

Tier TieredSource::tier(int64_t layer, int64_t expert) const {
    return ram_.find(layer, expert) != nullptr ? Tier::Ram : Tier::File;
}

void TieredSource::stop() {
    stop_.store(true, std::memory_order_release);
    files_.stop();
}

SourceStats TieredSource::stats() const {
    SourceStats s;
    files_.add_stats(s);
    s.ram_hits = ram_hits_.load(std::memory_order_relaxed);
    return s;
}

void TieredSource::drop(Batch& b) {
    for (int32_t s : b.slot_)
        if (s >= 0) files_.unuse(s);
}

}  // namespace saguaro::experts
