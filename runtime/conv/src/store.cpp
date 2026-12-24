// runtime/conv/src/store.cpp - conv::Store (store.hpp has the design).
#include "saguaro/conv/store.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace saguaro::conv {

namespace fs = std::filesystem;

const char* tier_name(Tier t) {
    switch (t) {
        case Tier::device: return "slot";
        case Tier::host: return "ram";
        default: return "file";
    }
}

namespace {

constexpr char kMagic[8] = {'S', 'G', 'C', 'V', '0', '0', '0', '1'};

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

bool per_cell(const model::StatePart& p) { return p.bytes_per_cell > 0; }

// The region a part's bytes live in: a host-only part's host region, else its vram region.
const model::PartRegion& primary(const model::StatePart& p, const model::PartView& v) {
    return p.tiers == model::Tier::host ? v.host : v.vram;
}
model::PartRegion& primary(const model::StatePart& p, model::PartView& v) {
    return p.tiers == model::Tier::host ? v.host : v.vram;
}

int64_t runs(const model::StatePart& p) { return std::max(1, p.blocks); }
size_t run_bytes(const model::StatePart& p) { return (size_t) (p.bytes_per_cell / (uint64_t) runs(p)); }

// Cells [src_off, src_off + n) of every run of `src` to cells [dst_off, ...) of `dst` (each region's runs at its
// own cells' stride - a region grown or a window slid keeps the family's run layout).
bool copy_cells(mem::PartMemory& m, const model::StatePart& p, const model::PartRegion& dst, int64_t dst_off,
                const model::PartRegion& src, int64_t src_off, int64_t n) {
    if (n <= 0) return true;
    const size_t rb = run_bytes(p);
    for (int64_t b = 0; b < runs(p); ++b) {
        char* d = static_cast<char*>(dst.base) + (size_t) (b * dst.cells + dst_off) * rb;
        const char* x = static_cast<const char*>(src.base) + (size_t) (b * src.cells + src_off) * rb;
        if (!m.copy(d, dst.dev, x, src.dev, (size_t) n * rb)) return false;
    }
    return true;
}

void put_u64(std::ostream& o, uint64_t v) { o.write(reinterpret_cast<const char*>(&v), 8); }
bool get_u64(std::ifstream& in, uint64_t& v) { return (bool) in.read(reinterpret_cast<char*>(&v), 8); }

}  // namespace

// A file's content sample (QFN's session_model_fingerprint, engines/qfn/src/core/conversation_file.cpp:1146):
// its size, its first and its last MiB - a pack re-quantized or downloaded again under the same name differs.
static std::string file_sample(const fs::path& f) {
    std::error_code ec;
    const uint64_t size = fs::file_size(f, ec);
    if (ec) return "absent";
    std::ifstream in(f, std::ios::binary);
    std::vector<char> buf(1u << 20);
    const uint64_t head = std::min<uint64_t>(size, buf.size());
    uint64_t h = fnv(&size, 8);
    if (!in.read(buf.data(), (std::streamsize) head)) return "unreadable";
    h = fnv(buf.data(), (size_t) head, h);
    if (size > buf.size()) {
        const uint64_t tail = std::min<uint64_t>(size - head, buf.size());
        in.seekg((std::streamoff) (size - tail));
        if (!in.read(buf.data(), (std::streamsize) tail)) return "unreadable";
        h = fnv(buf.data(), (size_t) tail, h);
    }
    char out[40];
    std::snprintf(out, sizeof out, "%llu:%016llx", (unsigned long long) size, (unsigned long long) h);
    return out;
}

std::string spec_identity(const model::ModelSpec& spec, const std::string& pack) {
    std::string s = spec.info.family + "|" + fs::path(pack).filename().string() + "|" + spec.info.name;
    // the pack by content: the file, or a folder's files (name order)
    std::error_code ec;
    if (fs::is_directory(pack, ec)) {
        std::vector<fs::path> files;
        for (const auto& e : fs::directory_iterator(pack, ec))
            if (e.is_regular_file(ec)) files.push_back(e.path());
        std::sort(files.begin(), files.end());
        for (const fs::path& f : files) s += "|" + f.filename().string() + "=" + file_sample(f);
    } else {
        s += "|=" + file_sample(pack);
    }
    for (const model::StatePart& p : spec.state)
        s += "|" + p.name + ":" + std::to_string(p.bytes_per_cell) + ":" + std::to_string(p.fixed_bytes) + ":" +
             std::to_string((int) p.tiers) + (p.blocks > 1 ? ":b" + std::to_string(p.blocks) : "");
    return s;
}

Store::Store(const model::ModelSpec& spec, mem::PartMemory& memory, StoreConfig cfg)
    : spec_(spec), mem_(memory), cfg_(std::move(cfg)) {
    if (cfg_.max_cells <= 0) cfg_.max_cells = cfg_.initial_cells;
    cfg_.initial_cells = std::min(cfg_.initial_cells, cfg_.max_cells);
    cfg_.part_dev.resize(spec_.state.size(), 0);
    for (size_t i = 0; i < spec_.state.size(); ++i)
        if (spec_.state[i].tiers == model::Tier::host) cfg_.part_dev[i] = -1;
}

Store::~Store() {
    for (Record* r : recs_) {
        free_views(*r);
        delete r;
    }
}

std::vector<Record*> Store::records() { return recs_; }

size_t Store::part_bytes(size_t i, int64_t used) const {
    const model::StatePart& p = spec_.state[i];
    return per_cell(p) ? (size_t) std::max<int64_t>(0, used) * p.bytes_per_cell : (size_t) p.fixed_bytes;
}

uint64_t Store::device_bytes(const Record& r) const {
    uint64_t n = 0;
    for (size_t i = 0; i < r.views.size(); ++i)
        if (primary(spec_.state[i], r.views[i]).dev >= 0) n += primary(spec_.state[i], r.views[i]).bytes;
    return n;
}

uint64_t Store::card_bytes(int dev) const {
    uint64_t n = 0;
    for (const Record* r : recs_) {
        if (r->tier != Tier::device) continue;
        for (size_t i = 0; i < r->views.size(); ++i) {
            if (!per_cell(spec_.state[i])) continue;
            const model::PartRegion& g = primary(spec_.state[i], r->views[i]);
            if (g.dev == dev) n += g.bytes;
        }
    }
    return n;
}

Match Store::match(std::span<const int32_t> prompt, int64_t hint) const {
    Match best;
    bool best_hint = false;
    uint64_t best_stamp = 0;
    auto starts = [&](const std::vector<int32_t>& h) {
        return !h.empty() && h.size() < prompt.size() && std::equal(h.begin(), h.end(), prompt.begin());
    };
    for (Record* r : recs_) {
        if (r->busy) continue;
        int64_t len = 0;
        bool ck = false;
        if (starts(r->fed)) len = (int64_t) r->fed.size();
        else if (starts(r->ckpt_tokens)) len = (int64_t) r->ckpt_tokens.size(), ck = true;
        if (len == 0) continue;
        const bool hm = hint != 0 && r->hint == hint;
        if (!best.rec || len > best.reuse || (len == best.reuse && hm && !best_hint) ||
            (len == best.reuse && hm == best_hint && r->stamp > best_stamp)) {
            best.rec = r;
            best.reuse = len;
            best.from_ckpt = ck;
            best.mode = "continue";
            best_hint = hm;
            best_stamp = r->stamp;
        }
    }
    return best;
}

// A card allocation within the host's budget (F5, book as used): past it the idle device conversations park, least
// recently used first (never `self`, the one allocating) - --resident may keep more of them on the cards than the
// plan's rows - and what is still short the host's make_room gives (the family's expert cache). A card that refuses
// anyway gets make_room once more, then the same parking, retried after each.
Record* Store::lru_idle_device(const Record* self) const {
    Record* v = nullptr;
    for (Record* x : recs_)
        if (x != self && !x->busy && x->tier == Tier::device && (!v || x->stamp < v->stamp)) v = x;
    return v;
}

bool Store::park_for_room(const Record* self) {
    Record* v = lru_idle_device(self);
    if (!v) return false;
    std::string err;
    if (!park(*v, err)) drop(*v);
    ++stats_.short_parks;
    return true;
}

void* Store::dev_alloc(int dev, size_t bytes, const Record* self) {
    if (dev < 0) return mem_.alloc(dev, bytes);
    if (cfg_.shortfall)
        while (cfg_.shortfall(dev, bytes) > 0 && park_for_room(self)) {
        }
    if (cfg_.make_room) cfg_.make_room(dev, bytes, false);
    if (void* b = mem_.alloc(dev, bytes)) return b;
    if (cfg_.make_room) {
        cfg_.make_room(dev, bytes, true);
        if (void* b = mem_.alloc(dev, bytes)) return b;
    }
    while (park_for_room(self))
        if (void* b = mem_.alloc(dev, bytes)) return b;
    return nullptr;
}

bool Store::alloc_views(Record& r, int64_t cells, std::string& err) {
    r.views.assign(spec_.state.size(), model::PartView{});
    for (size_t i = 0; i < spec_.state.size(); ++i) {
        const model::StatePart& p = spec_.state[i];
        const int dev = p.tiers == model::Tier::host ? -1 : cfg_.part_dev[i];
        const int64_t pc = windowed(i) ? std::min(cells, cfg_.window_cells) : cells;   // (the window's cap)
        const size_t bytes = per_cell(p) ? (size_t) pc * p.bytes_per_cell : (size_t) p.fixed_bytes;
        void* b = dev_alloc(dev, bytes, &r);
        if (!b) {
            err = "conv: no memory for part " + p.name + " (" + std::to_string(bytes) + " bytes on " +
                  (dev < 0 ? std::string("the host") : "device " + std::to_string(dev)) + ")";
            free_views(r);
            return false;
        }
        model::PartView& v = r.views[i];
        model::PartRegion& reg = primary(p, v);
        reg.base = b;
        reg.bytes = bytes;
        reg.cells = per_cell(p) ? pc : 0;
        reg.dev = dev;
        if (per_cell(p) && p.tiers == model::Tier::host) v.split = cells;   // a host-only part: all of it below split
    }
    r.tier = Tier::device;
    recount(r);
    return true;
}

void Store::free_views(Record& r) {
    for (size_t i = 0; i < r.views.size(); ++i) {
        model::PartRegion& reg = primary(spec_.state[i], r.views[i]);
        if (reg.base) mem_.release(reg.base, reg.dev);
        reg = model::PartRegion{};
        model::PartRegion& h = r.views[i].host;   // a windowed part's host region
        if (windowed(i) && h.base) mem_.release_pinned(h.base);
        if (windowed(i)) h = model::PartRegion{}, r.views[i].split = 0;
    }
    r.views.clear();
    r.cells = 0;
}

bool Store::windowed(size_t i) const {
    const model::StatePart& p = spec_.state[i];
    return per_cell(p) && p.tiers == model::Tier::both && cfg_.window_cells > 0 && cfg_.window_cells < cfg_.max_cells;
}

// The positions every per-cell part holds: the least of each one's (split + its VRAM cells).
void Store::recount(Record& r) {
    int64_t c = -1;
    for (size_t i = 0; i < spec_.state.size(); ++i) {
        const model::StatePart& p = spec_.state[i];
        if (!per_cell(p)) continue;
        const int64_t h = r.views[i].split + r.views[i].vram.cells;   // (a host-only part: split = its cells)
        c = c < 0 ? h : std::min(c, h);
    }
    r.cells = c < 0 ? cfg_.max_cells : c;
}

// A windowed part's host region able to hold `cells` positions: host_step_cells, doubling, capped at the context
// (kv_host_growth.hpp's start + steps); the runs re-strided into the larger region.
bool Store::host_reserve(Record& r, size_t i, int64_t cells, std::string& err) {
    model::PartRegion& h = r.views[i].host;
    if (cells <= h.cells) return true;
    const model::StatePart& p = spec_.state[i];
    int64_t nc = std::max<int64_t>(h.cells, std::max<int64_t>(1, cfg_.host_step_cells));
    while (nc < cells) nc *= 2;
    nc = std::min(nc, cfg_.max_cells);
    const size_t bytes = (size_t) nc * p.bytes_per_cell;
    void* b = mem_.alloc_pinned(bytes);
    model::PartRegion fresh{b, bytes, nc, -1};
    if (!b || !copy_cells(mem_, p, fresh, 0, h, 0, r.views[i].split)) {
        if (b) mem_.release_pinned(b);
        err = "conv: no host memory for part " + p.name + "'s host tier (" + std::to_string(bytes) + " bytes)";
        return false;
    }
    if (h.base) mem_.release_pinned(h.base);
    h = fresh;
    return true;
}

// Before a call that ends at `need`: every windowed part whose window ends below it slides - its oldest cells
// to the host region, so [need - window / 2, need) sits on the card (nc_state.cpp's PartArena::ensure).
bool Store::slide(Record& r, int64_t need, std::string& err) {
    for (size_t i = 0; i < spec_.state.size(); ++i) {
        if (!windowed(i)) continue;
        const model::StatePart& p = spec_.state[i];
        model::PartView& v = r.views[i];
        const int64_t c = v.vram.cells;
        if (need <= v.split + c) continue;
        const int64_t ns = need - c / 2, mv = ns - v.split;
        if (!host_reserve(r, i, ns, err)) return false;
        if (!copy_cells(mem_, p, v.host, v.split, v.vram, 0, std::min(mv, c))) {
            err = "conv: the slide of part " + p.name + " to the host failed";
            return false;
        }
        // the window's rest moves down in place, in pieces no longer than the shift (a device copy may not overlap
        // itself; a piece's source starts past its destination's end) - no second window held (a slide has
        // mv > c / 2, so it is one piece)
        for (int64_t off = 0; off < c - mv; off += mv)
            if (!copy_cells(mem_, p, v.vram, off, v.vram, off + mv, std::min(mv, c - mv - off))) {
                err = "conv: the slide of part " + p.name + "'s window failed";
                return false;
            }
        v.split = ns;
    }
    return true;
}

Record* Store::create(int64_t hint, std::string& err) {
    auto* r = new Record;
    r->id = next_id_++;
    r->hint = hint;
    if (!alloc_views(*r, cfg_.initial_cells, err)) {
        delete r;
        return nullptr;
    }
    touch(*r);
    recs_.push_back(r);
    return r;
}

bool Store::ensure_cells(Record& r, int64_t need, std::string& err) {
    if (need <= r.cells) return true;
    if (need > cfg_.max_cells) {
        err = "conv: the conversation needs " + std::to_string(need) + " positions, the context is " +
              std::to_string(cfg_.max_cells);
        return false;
    }
    int64_t cells = std::max<int64_t>(1, cfg_.initial_cells);
    while (cells < need) cells *= 2;
    cells = std::min(cells, cfg_.max_cells);
    // every per-cell part grows to the same capacity (a family binds a slot's parts at their common cells); a
    // windowed part's VRAM region to at most the window, then it slides.  One part at a time (a new region, the
    // copy, the old freed): the transient is one part's old region, not the whole state's (the plan counts it);
    // a part that cannot grow leaves the ones before it grown - harmless, the record holds the least of them
    bool grew = false;
    for (size_t i = 0; i < spec_.state.size(); ++i) {
        const model::StatePart& p = spec_.state[i];
        if (!per_cell(p)) continue;
        model::PartRegion& reg = primary(p, r.views[i]);
        const int64_t want = windowed(i) ? std::min(cells, cfg_.window_cells) : cells;
        if (want <= reg.cells) continue;
        const size_t bytes = (size_t) want * p.bytes_per_cell;
        void* b = dev_alloc(reg.dev, bytes, &r);
        const model::PartRegion fresh{b, bytes, want, reg.dev};
        if (!b || !copy_cells(mem_, p, fresh, 0, reg, 0, reg.cells)) {
            if (b) mem_.release(b, reg.dev);
            recount(r);
            err = "conv: no memory to grow part " + p.name + " to " + std::to_string(want) + " positions";
            return false;
        }
        mem_.release(reg.base, reg.dev);
        reg = fresh;
        if (p.tiers == model::Tier::host) r.views[i].split = reg.cells;
        grew = true;
    }
    if (!slide(r, need, err)) {
        recount(r);
        return false;
    }
    recount(r);
    if (grew) ++stats_.grows;
    return true;
}

bool Store::part_to_host(const Record& r, size_t i, int64_t from, std::vector<uint8_t>& out, std::string& err) const {
    const model::StatePart& p = spec_.state[i];
    const model::PartView& v = r.views[i];
    const model::PartRegion& reg = primary(p, v);
    const int64_t used = (int64_t) r.fed.size();
    bool ok = true;
    if (per_cell(p) && p.tiers != model::Tier::host) {
        // [from, used) run by run: the host tier's cells below split, the VRAM region's from split
        const int64_t u = std::min<int64_t>(used, v.split + reg.cells), h = std::min(v.split, u);
        const int64_t f = std::min(std::max<int64_t>(0, from), u), hf = std::min(f, h);
        out.resize((size_t) (u - f) * p.bytes_per_cell);
        const model::PartRegion dst{out.data(), out.size(), u - f, -1};
        ok = copy_cells(mem_, p, dst, 0, v.host, hf, h - hf) &&
             copy_cells(mem_, p, dst, h - hf, reg, std::max<int64_t>(0, f - h), u - std::max(f, h));
    } else {
        const size_t n = std::min<size_t>(part_bytes(i, used), reg.bytes);
        out.resize(n);
        ok = !n || mem_.copy(out.data(), -1, reg.base, reg.dev, n);
    }
    if (!ok) err = "conv: the copy of part " + p.name + " to the host failed";
    return ok;
}

std::vector<std::vector<uint8_t>> Store::bytes_of(const Record& r, std::string& err) const {
    std::vector<std::vector<uint8_t>> out(spec_.state.size());
    for (size_t i = 0; i < spec_.state.size(); ++i)
        if (!part_to_host(r, i, 0, out[i], err)) {
            out.clear();
            return out;
        }
    return out;
}

// The file's parts (u64 size + bytes each, run-major over the conversation's cells) written from where they lie: a
// device record's host tier and VRAM region, a parked one's kept host tier and parked bytes - through a bounded
// staging buffer for device memory, never a whole part's copy (F8: a 1M conversation's host tier is tens of GB).
bool Store::write_parts(std::ostream& o, const Record& r, std::string& err) const {
    const int64_t used = (int64_t) r.fed.size();
    std::vector<uint8_t> stage;
    auto put = [&](const void* src, int dev, size_t n) {
        if (dev < 0) {
            o.write(static_cast<const char*>(src), (std::streamsize) n);
            return true;
        }
        for (size_t at = 0; at < n;) {
            const size_t k = std::min<size_t>(n - at, 16u << 20);
            stage.resize(k);
            if (!mem_.copy(stage.data(), -1, static_cast<const uint8_t*>(src) + at, dev, k)) return false;
            o.write(reinterpret_cast<const char*>(stage.data()), (std::streamsize) k);
            at += k;
        }
        return true;
    };
    put_u64(o, spec_.state.size());
    for (size_t i = 0; i < spec_.state.size(); ++i) {
        const model::StatePart& p = spec_.state[i];
        const bool kept = r.tier == Tier::host && i < r.kept.size() && r.kept[i].base;
        if (r.tier == Tier::host && !kept) {
            put_u64(o, r.parked[i].size());
            o.write(reinterpret_cast<const char*>(r.parked[i].data()), (std::streamsize) r.parked[i].size());
            continue;
        }
        if (r.tier != Tier::device && !kept) continue;
        bool ok = true;
        if (per_cell(p) && p.tiers != model::Tier::host) {
            // host cells [0, h) then the rest, run by run (copy_cells' layout: run k at k x a region's cells)
            const model::PartRegion& hr = kept ? r.kept[i] : r.views[i].host;
            const int64_t split = kept ? r.kept_split[i] : r.views[i].split;
            const int64_t tail_cells = kept ? (int64_t) (r.parked[i].size() / std::max<uint64_t>(1, p.bytes_per_cell))
                                            : std::min<int64_t>(used, split + r.views[i].vram.cells) - std::min(split, used);
            const int64_t h = kept ? split : std::min(split, used), u = h + std::max<int64_t>(0, tail_cells);
            const size_t rb = run_bytes(p);
            put_u64(o, (uint64_t) u * p.bytes_per_cell);
            for (int64_t k = 0; k < runs(p) && ok; ++k) {
                if (h) ok = put(static_cast<const uint8_t*>(hr.base) + (size_t) (k * hr.cells) * rb, -1, (size_t) h * rb);
                if (!ok || u == h) continue;
                if (kept)
                    ok = put(r.parked[i].data() + (size_t) (k * (u - h)) * rb, -1, (size_t) (u - h) * rb);
                else {
                    const model::PartRegion& vr = r.views[i].vram;
                    ok = put(static_cast<const uint8_t*>(vr.base) + (size_t) (k * vr.cells) * rb, vr.dev,
                             (size_t) (u - h) * rb);
                }
            }
        } else {
            const model::PartRegion& reg = primary(p, r.views[i]);
            const size_t n = std::min<size_t>(part_bytes(i, used), reg.bytes);
            put_u64(o, n);
            ok = !n || put(reg.base, reg.dev, n);
        }
        if (!ok) {
            err = "conv: the copy of part " + p.name + " to the file failed";
            return false;
        }
    }
    return true;
}

uint64_t Store::host_held(const Record& r) const {
    uint64_t n = 0;
    for (const auto& b : r.parked) n += b.size();
    for (const auto& k : r.kept) n += k.base ? k.bytes : 0;
    for (const auto& v : r.views) n += v.host.base ? v.host.bytes : 0;
    return n;
}

void Store::release_kept(Record& r) {
    for (auto& k : r.kept)
        if (k.base) mem_.release_pinned(k.base), k = model::PartRegion{};
    r.kept.clear();
    r.kept_split.clear();
}

bool Store::fill_views(Record& r, const std::vector<std::vector<uint8_t>>& bytes, std::string& err) {
    if (bytes.size() != spec_.state.size()) {
        err = "conv: the saved conversation carries " + std::to_string(bytes.size()) + " parts, the model declares " +
              std::to_string(spec_.state.size());
        return false;
    }
    // a windowed conversation longer than its window comes back slid: its oldest cells in the host tier (a parked
    // one's kept host tier back in place, F8 - its bytes are the cells past that split)
    const int64_t used = (int64_t) r.fed.size();
    std::vector<char> kept(bytes.size(), 0);
    for (size_t i = 0; i < bytes.size() && i < r.kept.size(); ++i)
        if (r.kept[i].base) {
            r.views[i].host = r.kept[i];
            r.views[i].split = r.kept_split[i];
            r.kept[i] = model::PartRegion{};
            kept[i] = 1;
        }
    for (size_t i = 0; i < bytes.size(); ++i)
        if (!kept[i] && windowed(i) && used + 1 > r.views[i].vram.cells) {
            const int64_t ns = std::max<int64_t>(0, used + 1 - r.views[i].vram.cells / 2);
            if (!host_reserve(r, i, ns, err)) return false;
            r.views[i].split = ns;
        }
    recount(r);
    for (size_t i = 0; i < bytes.size(); ++i) {
        const model::StatePart& p = spec_.state[i];
        const model::PartView& v = r.views[i];
        const model::PartRegion& reg = primary(p, v);
        bool ok = true;
        if (per_cell(p) && p.tiers != model::Tier::host) {
            const int64_t n = (int64_t) (bytes[i].size() / std::max<uint64_t>(1, p.bytes_per_cell));
            const int64_t u = kept[i] ? v.split + n : n;
            if ((uint64_t) n * p.bytes_per_cell != bytes[i].size() || u > v.split + reg.cells) {
                err = "conv: part " + p.name + " is larger than its region";
                return false;
            }
            if (kept[i]) {   // (the host tier is in place: the bytes are the VRAM region's)
                const model::PartRegion src{const_cast<uint8_t*>(bytes[i].data()), bytes[i].size(), n, -1};
                if (!copy_cells(mem_, p, reg, 0, src, 0, n)) {
                    err = "conv: the copy of part " + p.name + " to its region failed";
                    return false;
                }
                continue;
            }
            const int64_t h = std::min(v.split, u);
            const model::PartRegion src{const_cast<uint8_t*>(bytes[i].data()), bytes[i].size(), u, -1};
            ok = copy_cells(mem_, p, v.host, 0, src, 0, h) && copy_cells(mem_, p, reg, 0, src, h, u - h);
        } else {
            if (bytes[i].size() > reg.bytes) {
                err = "conv: part " + p.name + " is larger than its region";
                return false;
            }
            ok = bytes[i].empty() || mem_.copy(reg.base, reg.dev, bytes[i].data(), -1, bytes[i].size());
        }
        if (!ok) {
            err = "conv: the copy of part " + p.name + " to its region failed";
            return false;
        }
    }
    return true;
}

bool Store::checkpoint(Record& r, std::span<const int32_t> prompt, std::string& err) {
    r.ckpt_fixed.assign(spec_.state.size(), {});
    for (size_t i = 0; i < spec_.state.size(); ++i) {
        if (per_cell(spec_.state[i])) continue;
        const model::PartRegion& reg = primary(spec_.state[i], r.views[i]);
        r.ckpt_fixed[i].resize(reg.bytes);
        if (reg.bytes && !mem_.copy(r.ckpt_fixed[i].data(), -1, reg.base, reg.dev, reg.bytes)) {
            err = "conv: the checkpoint copy of part " + spec_.state[i].name + " failed";
            r.ckpt_fixed.clear();
            r.ckpt_tokens.clear();
            return false;
        }
    }
    r.ckpt_tokens.assign(prompt.begin(), prompt.end());
    return true;
}

bool Store::restore_checkpoint(Record& r, std::string& err) {
    if (r.ckpt_tokens.empty() || r.ckpt_fixed.size() != spec_.state.size()) {
        err = "conv: no checkpoint";
        return false;
    }
    for (size_t i = 0; i < spec_.state.size(); ++i) {
        if (per_cell(spec_.state[i])) continue;
        const model::PartRegion& reg = primary(spec_.state[i], r.views[i]);
        if (!mem_.copy(reg.base, reg.dev, r.ckpt_fixed[i].data(), -1, std::min<size_t>(reg.bytes, r.ckpt_fixed[i].size()))) {
            err = "conv: the checkpoint restore of part " + spec_.state[i].name + " failed";
            return false;
        }
    }
    r.fed = r.ckpt_tokens;
    return true;
}

bool Store::unslide(Record& r, int64_t pos, std::string& err) {
    bool moved = false;
    for (size_t i = 0; i < spec_.state.size(); ++i) {
        if (!windowed(i)) continue;
        model::PartView& v = r.views[i];
        if (v.split <= pos) continue;
        const model::StatePart& p = spec_.state[i];
        const int64_t ns = std::max<int64_t>(0, pos - v.vram.cells / 2);
        if (pos > ns && !copy_cells(mem_, p, v.vram, 0, v.host, ns, pos - ns)) {
            err = "conv: the window of part " + p.name + " could not come back from the host tier";
            return false;
        }
        v.split = ns;
        moved = true;
    }
    if (moved) recount(r), ++stats_.unslides;
    return true;
}

void Store::restart(Record& r) {
    r.fed.clear();
    r.ckpt_tokens.clear();
    r.ckpt_fixed.clear();
    if (r.tier != Tier::device) return;
    bool moved = false;
    for (size_t i = 0; i < r.views.size(); ++i)
        if (windowed(i) && r.views[i].split > 0) r.views[i].split = 0, moved = true;
    if (moved) recount(r), ++stats_.unslides;
}

bool Store::park(Record& r, std::string& err) {
    if (r.tier != Tier::device) return true;
    const auto t0 = std::chrono::steady_clock::now();
    // a windowed part's host tier stays where it is (F8: already in RAM - a 1M conversation's is tens of GB): only
    // its VRAM region's cells come over; every other part as before
    std::vector<std::vector<uint8_t>> b(spec_.state.size());
    std::vector<model::PartRegion> kept(spec_.state.size());
    std::vector<int64_t> kept_split(spec_.state.size(), 0);
    bool any = false;
    for (size_t i = 0; i < spec_.state.size(); ++i) {
        const model::PartView& v = r.views[i];
        const bool keep = windowed(i) && v.host.base && v.split > 0 && v.split <= (int64_t) r.fed.size();
        if (!part_to_host(r, i, keep ? v.split : 0, b[i], err)) return false;
        if (keep) kept[i] = v.host, kept_split[i] = v.split, any = true;
    }
    uint64_t n = 0;
    for (const auto& x : b) n += x.size();
    for (size_t i = 0; i < spec_.state.size(); ++i)
        if (kept[i].base) r.views[i].host = model::PartRegion{}, r.views[i].split = 0;   // (not freed with the views)
    free_views(r);
    r.parked = std::move(b);
    if (any) {
        r.kept = std::move(kept);
        r.kept_split = std::move(kept_split);
    }
    r.tier = Tier::host;
    ++stats_.parks;
    stats_.park_bytes += n;
    stats_.park_ms += ms_since(t0);
    return true;
}

bool Store::make_resident(Record& r, std::string& err) {
    if (r.tier == Tier::device) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const Tier was = r.tier;
    std::vector<std::vector<uint8_t>> bytes;
    Record tmp;
    if (was == Tier::file && !read_file(r.file, tmp, false, &bytes, err)) {
        drop(r);   // a file that does not read is gone for good (D-013)
        return false;
    }
    const std::vector<std::vector<uint8_t>>& src = was == Tier::file ? bytes : r.parked;
    int64_t cells = cfg_.initial_cells;
    while (cells < (int64_t) r.fed.size() + 1 && cells < cfg_.max_cells) cells = std::min(cells * 2, cfg_.max_cells);
    // the memory first: a shortage leaves the record on its tier (its file or its parked bytes kept) - the request
    // reads anew, and the conversation is still there for the next one
    if (!alloc_views(r, cells, err)) return false;
    if (!fill_views(r, src, err)) {
        if (was == Tier::host)   // (a kept host tier stays the parked record's)
            for (size_t i = 0; i < r.views.size() && i < r.kept.size(); ++i)
                if (r.kept_split[i] && !r.kept[i].base && r.views[i].host.base)
                    r.kept[i] = r.views[i].host, r.views[i].host = model::PartRegion{}, r.views[i].split = 0;
        free_views(r);
        r.tier = was;
        return false;
    }
    r.kept.clear();
    r.kept_split.clear();
    uint64_t n = 0;
    for (const auto& x : src) n += x.size();
    if (was == Tier::file) {
        ++stats_.loads;
        r.ckpt_tokens = std::move(tmp.ckpt_tokens);   // the file's checkpoint comes back with it
        r.ckpt_fixed = std::move(tmp.ckpt_fixed);
        r.dirty = false;   // (the file stays until a save replaces it: a crash before then keeps this turn's start)
    }
    r.parked.clear();
    ++stats_.restores;
    stats_.restore_bytes += n;
    stats_.restore_ms += ms_since(t0);
    return true;
}

bool Store::save(Record& r, std::string& err) {
    if (cfg_.dir.empty()) {
        err = "conv: no session dir";
        return false;
    }
    if (r.tier == Tier::file) return true;
    std::error_code ec;
    if (!r.dirty && !r.file.empty() && fs::exists(r.file, ec)) return true;   // (its file is current)
    fs::create_directories(cfg_.dir, ec);
    char name[64];
    std::snprintf(name, sizeof name, "conv-%016llx.sgcv",
                  (unsigned long long) fnv(r.fed.data(), r.fed.size() * 4, fnv(&r.id, 8, (uint64_t) r.stamp)));
    const std::string path = (fs::path(cfg_.dir) / name).string();
    const std::string tmp = path + ".part";
    {
        std::ofstream o(tmp, std::ios::binary | std::ios::trunc);
        o.write(kMagic, 8);
        put_u64(o, cfg_.identity.size());
        o.write(cfg_.identity.data(), (std::streamsize) cfg_.identity.size());
        put_u64(o, (uint64_t) r.hint);
        put_u64(o, r.fed.size());
        o.write(reinterpret_cast<const char*>(r.fed.data()), (std::streamsize) (r.fed.size() * 4));
        put_u64(o, r.ckpt_tokens.size());
        o.write(reinterpret_cast<const char*>(r.ckpt_tokens.data()), (std::streamsize) (r.ckpt_tokens.size() * 4));
        if (!write_parts(o, r, err)) {
            o.close();
            fs::remove(tmp, ec);
            return false;
        }
        put_u64(o, r.ckpt_fixed.size());
        for (const auto& b : r.ckpt_fixed) {
            put_u64(o, b.size());
            o.write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
        }
        o.close();   // (the final flush's failure counts too)
        if (!o) {
            err = "conv: writing " + tmp + " failed";
            fs::remove(tmp, ec);
            return false;
        }
    }
    fs::rename(tmp, path, ec);
    if (ec) {
        err = "conv: " + ec.message();
        fs::remove(tmp, ec);
        return false;
    }
    if (!r.file.empty() && r.file != path) fs::remove(r.file, ec);
    r.file = path;
    r.dirty = false;
    ++stats_.saves;
    return true;
}

bool Store::read_file(const std::string& path, Record& r, bool header_only, std::vector<std::vector<uint8_t>>* bytes,
                      std::string& err) const {
    std::error_code ec;
    const uint64_t size = fs::file_size(path, ec);
    std::ifstream in(path, std::ios::binary);
    char magic[8];
    uint64_t n = 0;
    if (ec || !in.read(magic, 8) || std::memcmp(magic, kMagic, 8) != 0 || !get_u64(in, n) || n > (1u << 20)) {
        err = "conv: " + path + " is not a saved conversation of this version";
        return false;
    }
    // every length the file names is bounded by what is left of it: a corrupt length fails here, never as an
    // allocation of its size
    auto left = [&] { return size - std::min<uint64_t>(size, (uint64_t) in.tellg()); };
    if (n > left()) {
        err = "conv: " + path + " is truncated";
        return false;
    }
    std::string ident(n, '\0');
    in.read(ident.data(), (std::streamsize) n);
    if (ident != cfg_.identity) {
        err = "conv: " + path + " was saved by another model or layout";
        return false;
    }
    uint64_t hint = 0;
    get_u64(in, hint);
    r.hint = (int64_t) hint;
    auto ints = [&](std::vector<int32_t>& v) {
        uint64_t k = 0;
        if (!get_u64(in, k) || k > left() / 4) return false;
        v.resize(k);
        return (bool) in.read(reinterpret_cast<char*>(v.data()), (std::streamsize) (k * 4));
    };
    if (!ints(r.fed) || !ints(r.ckpt_tokens)) {
        err = "conv: " + path + " is truncated or corrupt";
        return false;
    }
    if (header_only) return true;
    // the parts' blobs: as many as the spec declares, each the size the spec makes it (a per-cell part's
    // used positions, a fixed part's bytes); the checkpoint's: none, or one per part (per-cell ones empty)
    const size_t np = spec_.state.size();
    auto blobs = [&](std::vector<std::vector<uint8_t>>& v, bool ckpt) {
        uint64_t k = 0;
        if (!get_u64(in, k) || (k != np && !(ckpt && k == 0))) return false;
        v.resize(k);
        for (size_t i = 0; i < k; ++i) {
            const model::StatePart& p = spec_.state[i];
            const uint64_t want = ckpt ? (per_cell(p) ? 0 : (uint64_t) p.fixed_bytes) : part_bytes(i, (int64_t) r.fed.size());
            uint64_t m = 0;
            if (!get_u64(in, m) || m != want || m > left()) return false;
            v[i].resize(m);
            if (m && !in.read(reinterpret_cast<char*>(v[i].data()), (std::streamsize) m)) return false;
        }
        return true;
    };
    if (!blobs(*bytes, false) || !blobs(r.ckpt_fixed, true)) {
        err = "conv: " + path + " is truncated or does not match the model's state parts";
        r.ckpt_fixed.clear();
        return false;
    }
    return true;
}

int Store::load_dir() {
    if (cfg_.dir.empty()) return 0;
    std::error_code ec;
    if (!fs::is_directory(cfg_.dir, ec)) return 0;
    int n = 0, longer = 0;
    std::vector<fs::path> stale;
    for (const auto& e : fs::directory_iterator(cfg_.dir, ec)) {
        if (e.path().extension() == ".part" && e.path().stem().extension() == ".sgcv") stale.push_back(e.path());
        if (e.path().extension() != ".sgcv") continue;
        auto* r = new Record;
        std::string err;
        if (!read_file(e.path().string(), *r, true, nullptr, err)) {
            std::fprintf(stderr, "[host] %s - dropped (D-013)\n", err.c_str());
            fs::remove(e.path(), ec);
            delete r;
            continue;
        }
        if ((int64_t) r->fed.size() + 1 > cfg_.max_cells) {   // saved under a larger context: kept, not indexed
            ++longer;                                          // (a restart at that context finds it again)
            delete r;
            continue;
        }
        r->id = next_id_++;
        r->tier = Tier::file;
        r->file = e.path().string();
        touch(*r);
        recs_.push_back(r);
        ++n;
    }
    for (const fs::path& f : stale) fs::remove(f, ec);   // a save that never finished
    if (longer)
        std::fprintf(stderr, "[host] %d saved conversations in %s are longer than this context (%lld): kept, not "
                     "served\n", longer, cfg_.dir.c_str(), (long long) cfg_.max_cells);
    return n;
}

void Store::forget(Record& r) {
    recs_.erase(std::remove(recs_.begin(), recs_.end(), &r), recs_.end());
    free_views(r);
    release_kept(r);
    delete &r;
}

void Store::drop(Record& r) {
    if (!r.file.empty()) {
        std::error_code ec;
        fs::remove(r.file, ec);
    }
    ++stats_.drops;
    forget(r);
}

void Store::settle() {
    auto lru_idle = [&](Tier t) -> Record* {
        Record* v = nullptr;
        for (Record* r : recs_)
            if (!r->busy && r->tier == t && (!v || r->stamp < v->stamp)) v = r;
        return v;
    };
    for (;;) {
        int dev = 0;
        for (Record* r : recs_) dev += r->tier == Tier::device;
        if (dev <= cfg_.resident) break;
        Record* v = lru_idle(Tier::device);
        if (!v) break;
        std::string err;
        if (!park(*v, err)) {
            std::fprintf(stderr, "[host] park: %s - the conversation is dropped\n", err.c_str());
            drop(*v);
        }
    }
    // the conversations in memory (device + host) past `keep`: the LRU idle one goes to its file, or leaves
    for (;;) {
        int held = 0;
        uint64_t bytes = 0;
        Record* v = nullptr;
        for (Record* r : recs_) {
            if (r->tier == Tier::file) continue;
            ++held;
            bytes += host_held(*r);
            if (!r->busy && (!v || r->stamp < v->stamp)) v = r;
        }
        if ((held <= cfg_.keep && (!cfg_.keep_bytes || bytes <= cfg_.keep_bytes)) || !v) break;
        std::string err;
        if (!cfg_.dir.empty() && save(*v, err)) {
            free_views(*v);
            release_kept(*v);
            v->parked.clear();
            v->tier = Tier::file;
        } else {
            drop(*v);
        }
    }
    // the files past four times `keep`: the oldest leave (the cross-model LRU of ARCH 10 is the follow-up)
    for (;;) {
        int files = 0;
        Record* v = nullptr;
        for (Record* r : recs_) {
            if (r->tier != Tier::file) continue;
            ++files;
            if (!v || r->stamp < v->stamp) v = r;
        }
        if (files <= 4 * cfg_.keep || !v) break;
        drop(*v);
    }
}

void Store::save_all() {
    if (cfg_.dir.empty()) return;
    for (Record* r : recs_) {
        if (r->fed.empty() || r->tier == Tier::file) continue;
        std::string err;
        if (!save(*r, err)) std::fprintf(stderr, "[host] save: %s\n", err.c_str());
    }
}

}  // namespace saguaro::conv
