// models/nemochonk/model/nc_state.cpp - the state parts' layout, a call's view of them, and the stand-in
// runtime's arena (nc_state.hpp).  Memory and copies only (nc_dev.hpp): the gpu::fake state test compiles it.
#include "nemochonk/model/nc_state.hpp"

#include <algorithm>
#include <climits>
#include <cstring>
#include <stdexcept>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace nemochonk::model {

namespace {
// The tiered host regions' reserve / commit / release (N1.4's host tier; the house pattern - maya's
// include/saguaro/core/granule_arena.hpp and qfn's address_range.hpp, the same four calls).  A
// reserved range costs nothing - address space only (VirtualAlloc MEM_RESERVE, the MAP_NORESERVE mmap's Windows
// arm) - and the rows a spill is about to write are committed before it writes them (MEM_COMMIT: zeroed pages,
// as a fresh anonymous mapping's - a position not yet written reads as zero on either arm); MEM_RELEASE ends the
// reservation.  The Linux path is unchanged: the same mmap / munmap calls, the commit a no-op (the copy faults
// the pages in).
void* reserve_host(size_t bytes) {
#if defined(_WIN32)
    return ::VirtualAlloc(nullptr, (SIZE_T) bytes, MEM_RESERVE, PAGE_READWRITE);
#else
    void* m = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return m == MAP_FAILED ? nullptr : m;
#endif
}
void release_host(void* p, size_t bytes) {
#if defined(_WIN32)
    (void) bytes;
    ::VirtualFree(p, 0, MEM_RELEASE);
#else
    ::munmap(p, bytes);
#endif
}
bool commit_host(void* p, size_t bytes) {
#if defined(_WIN32)
    return ::VirtualAlloc(p, (SIZE_T) bytes, MEM_COMMIT, PAGE_READWRITE) != nullptr;
#else
    (void) p, (void) bytes;
    return true;
#endif
}
}  // namespace

StateLayout make_layout(const loader::Geometry& g, bool f32_kv, bool f32_keys, bool mtp, bool windows,
                        int max_window, int tp) {
    StateLayout L;
    L.f32_kv = f32_kv;
    L.f32_keys = f32_keys;
    L.mtp = mtp && g.has_mtp;
    L.windows = windows;
    L.max_window = max_window < 1 ? 1 : max_window;
    L.tp = tp > 1 ? tp : 1;
    L.kv_dim = (int) g.head_dim;
    L.key_dim = (int) g.idx_dim;
    L.gdp_elems = g.gdp_qk_dim * g.gdp_qk_heads * g.gdp_v_dim;
    L.conv_elems = (g.conv_kernel - 1) * g.gdp_channels();
    // PLAN-nc-speed-ep: one member's state / conv share (the member's h / tp heads: the state's (d, hl, v)
    // slice, the conv's local qkv channels); the whole at tp 1
    {
        const int64_t hl = g.gdp_qk_heads / L.tp;
        const int64_t Cl = hl * g.gdp_qk_dim + g.num_householder * hl * (g.gdp_qk_dim + g.gdp_v_dim);
        L.gdp_elems_m = g.gdp_qk_dim * hl * g.gdp_v_dim;
        L.conv_elems_m = (g.conv_kernel - 1) * Cl;
    }
    L.h_dim = g.dim;
    for (const loader::Block& b : g.blocks) {
        if (b.mtp) continue;
        if (b.mixer == 'd') L.attn_blocks.push_back(b.index);
        else L.gdp_blocks.push_back(b.index);
    }
    if (L.mtp)
        for (const loader::Block& b : g.blocks)
            if (b.mtp) L.attn_blocks.push_back(b.index);
    L.n_attn = (int) L.attn_blocks.size();
    L.n_gdp = (int) L.gdp_blocks.size();

    auto add = [&](std::string name, PartKind k, int block, int slot, int member, uint64_t per_cell, uint64_t fixed,
                   sm::Tier t) {
        PartDesc d;
        d.name = std::move(name);
        d.kind = k;
        d.block = block;
        d.slot = slot;
        d.member = member;
        d.per_cell = per_cell;
        d.fixed = fixed;
        d.tier = t;
        L.parts.push_back(std::move(d));
    };
    // the flat slot order: a trunk attention block's slot a carries tp copies (the group's replicated K/V /
    // indexer parts, one per member's card) at a * tp + member; the MTP block's parts the last stage's rank
    // 0's alone at n_attn_trunk * tp.  A GDP block's slot gi carries tp parts (each member's state / conv
    // share) at gi * tp + member.
    const int n_at = L.n_attn - (L.mtp ? 1 : 0);
    for (int a = 0; a < L.n_attn; ++a) {
        const int b = L.attn_blocks[(size_t) a];
        const bool is_mtp = L.mtp && a == L.n_attn - 1;
        const int ncopy = is_mtp ? 1 : L.tp;
        for (int r = 0; r < ncopy; ++r) {
            const int slot = is_mtp ? n_at * L.tp : a * L.tp + r;
            const std::string s = is_mtp || L.tp == 1 ? std::to_string(b)
                                                      : std::to_string(b) + ".m" + std::to_string(r);
            // (the f32 reference K/V has no host tier - bind_view refuses a split on it: both its parts VRAM only, so
            // the host's window leaves them whole)
            add("kv." + s, PartKind::kv, b, slot, r, L.kv_row(), 0, f32_kv ? sm::Tier::vram : sm::Tier::both);
            if (f32_kv) add("kv_v." + s, PartKind::kv_v, b, slot, r, L.kv_row(), 0, sm::Tier::vram);
            add("index_keys." + s, PartKind::index_keys, b, slot, r, L.key_row(), 0, sm::Tier::vram);
            if (!f32_keys) add("index_scales." + s, PartKind::index_scales, b, slot, r, 4, 0, sm::Tier::vram);
        }
    }
    for (int i = 0; i < L.n_gdp; ++i) {
        const int b = L.gdp_blocks[(size_t) i];
        for (int r = 0; r < L.tp; ++r) {
            const int slot = i * L.tp + r;
            const std::string s = L.tp == 1 ? std::to_string(b) : std::to_string(b) + ".m" + std::to_string(r);
            const uint64_t fixed = L.tp == 1 ? L.gdp_slot_bytes() : (uint64_t) L.gdp_slot_bytes_m();
            add("gdp." + s, PartKind::gdp, b, slot, r, 0, fixed, sm::Tier::both);
            if (windows)
                add("gdp_window." + s, PartKind::gdp_window, b, slot, r, 0,
                    (uint64_t) (L.max_window + 1) * (L.tp == 1 ? L.gdp_slot_bytes() : (uint64_t) L.gdp_slot_bytes_m()),
                    sm::Tier::vram);
        }
    }
    if (L.mtp)
        add("mtp_h", PartKind::mtp_h, -1, -1, 0, 0, (uint64_t) (L.max_window + 2) * (uint64_t) L.h_dim * 4,
            sm::Tier::vram);
    add("nc_meta", PartKind::meta, -1, -1, 0, 0, sizeof(Meta), sm::Tier::host);
    return L;
}

sm::Status bind_view(const StateLayout& L, const sm::KvView& kv, ConvView& out, const std::vector<int>* devs) {
    if (kv.parts.size() != L.parts.size())
        return sm::Status::fail("nemochonk: the call carries " + std::to_string(kv.parts.size()) +
                                " state parts, the model declares " + std::to_string(L.parts.size()));
    out.attn.assign((size_t) L.n_attn_slots(), AttnSlot{});
    out.gdp.assign((size_t) L.n_gdp_slots(), GdpSlot{});
    out.mtp_h = nullptr;
    out.meta = nullptr;
    for (int a = 0; a < L.n_attn_slots(); ++a) out.attn[(size_t) a].cells = INT64_MAX;
    for (size_t i = 0; i < L.parts.size(); ++i) {
        const PartDesc& d = L.parts[i];
        const sm::PartView& v = kv.parts[i];
        if (devs && dev::on_device() && i < devs->size() && d.tier != sm::Tier::host) {
            const sm::PartRegion& rv = v.vram;
            if (rv.base && rv.dev != (*devs)[i])
                return sm::Status::fail("nemochonk: part " + d.name + " is on card " + std::to_string(rv.dev) +
                                        ", its block runs on card " + std::to_string((*devs)[i]));
        }
        if (d.per_cell) {
            // N1.4: only the int8 kv rows take the host tier (Ken Q7: the index keys stay in VRAM)
            if ((v.split != 0 || v.host.cells != 0) && (d.kind != PartKind::kv || L.f32_kv))
                return sm::Status::fail("nemochonk: part " + d.name +
                                        " has rows in the host tier - only the int8 kv rows stream from the host");
            if (v.split < 0 || v.host.cells < v.split || (v.split > 0 && (!v.host.base || v.host.dev >= 0)) ||
                v.host.bytes < (uint64_t) v.split * d.per_cell)
                return sm::Status::fail("nemochonk: part " + d.name + "'s host tier is missing or smaller than its split");
            if (!v.vram.base || v.vram.cells <= 0 || v.vram.bytes < (uint64_t) v.vram.cells * d.per_cell)
                return sm::Status::fail("nemochonk: part " + d.name + " is missing or smaller than its cells");
            AttnSlot& s = out.attn[(size_t) d.slot];
            s.cells = std::min<int64_t>(s.cells, v.split + v.vram.cells);
            if (d.kind == PartKind::kv) s.kv = v.vram.base, s.kv_host = v.host.base, s.split = v.split;
            else if (d.kind == PartKind::kv_v) s.kv_v = v.vram.base;
            else if (d.kind == PartKind::index_keys) s.keys = v.vram.base;
            else s.scales = static_cast<float*>(v.vram.base);
            continue;
        }
        const sm::PartRegion& r = d.tier == sm::Tier::host ? v.host : v.vram;
        if (!r.base || r.bytes < d.fixed)
            return sm::Status::fail("nemochonk: part " + d.name + " is missing or smaller than " +
                                    std::to_string(d.fixed) + " bytes");
        switch (d.kind) {
        case PartKind::gdp:
            out.gdp[(size_t) d.slot].state = static_cast<float*>(r.base);
            out.gdp[(size_t) d.slot].conv =
                static_cast<float*>(r.base) + (L.tp > 1 ? L.gdp_elems_m : L.gdp_elems);
            break;
        case PartKind::gdp_window: out.gdp[(size_t) d.slot].win = static_cast<float*>(r.base); break;
        case PartKind::mtp_h: out.mtp_h = static_cast<float*>(r.base); break;
        case PartKind::meta:
            if (r.dev >= 0) return sm::Status::fail("nemochonk: nc_meta must be host memory");
            out.meta = static_cast<Meta*>(r.base);
            break;
        default: break;
        }
    }
    Meta& m = *out.meta;
    if (m.magic != kMetaMagic) {
        m = Meta{};
        m.magic = kMetaMagic;
        m.format = L.format();
    } else if (m.format != L.format()) {
        return sm::Status::fail("nemochonk: the conversation's parts were written in the other store format");
    }
    return {};
}

void PartArena::alloc(const StateLayout& L, int64_t cells, const std::vector<int>& devs) {
    for (Map& m : maps_)
        if (m.p) release_host(m.p, m.n);
    maps_.clear();
    tiered_ = false;
    views_.assign(L.parts.size(), sm::PartView{});
    dev_.clear();
    host_.clear();
    dev_.resize(L.parts.size());
    host_.resize(L.parts.size());
    for (size_t i = 0; i < L.parts.size(); ++i) {
        const PartDesc& d = L.parts[i];
        const uint64_t bytes = d.per_cell ? d.per_cell * (uint64_t) cells : d.fixed;
        sm::PartRegion r;
        r.bytes = bytes;
        r.cells = d.per_cell ? cells : 0;
        if (d.tier == sm::Tier::host) {
            host_[i].assign(bytes, 0);
            r.base = host_[i].data();
            r.dev = -1;
            views_[i].host = r;
        } else {
            const int dv = i < devs.size() ? devs[i] : -1;
            dev::OnDevice on(dev::on_device() ? dv : -1);
            dev_[i] = dev::Buf(bytes);
            r.base = dev_[i].get();
            r.dev = dev::on_device() ? dev::current_device() : -1;
            views_[i].vram = r;
        }
    }
}

std::vector<std::vector<uint8_t>> PartArena::save() const {
    std::vector<std::vector<uint8_t>> out(views_.size());
    for (size_t i = 0; i < views_.size(); ++i) {
        if (!host_[i].empty()) {
            out[i] = host_[i];
        } else {
            out[i].resize(views_[i].vram.bytes);
            if (!out[i].empty()) dev::d2h(out[i].data(), views_[i].vram.base, out[i].size());
        }
    }
    return out;
}

void PartArena::load(const std::vector<std::vector<uint8_t>>& bytes) {
    if (bytes.size() != views_.size()) throw std::runtime_error("PartArena::load: part count differs");
    for (size_t i = 0; i < views_.size(); ++i) {
        if (!host_[i].empty()) {
            if (bytes[i].size() != host_[i].size()) throw std::runtime_error("PartArena::load: a part's size differs");
            host_[i] = bytes[i];
            views_[i].host.base = host_[i].data();
        } else {
            if (bytes[i].size() != views_[i].vram.bytes)
                throw std::runtime_error("PartArena::load: a part's size differs");
            if (!bytes[i].empty()) dev::h2d(views_[i].vram.base, bytes[i].data(), bytes[i].size());
        }
    }
}

size_t PartArena::device_bytes() const {
    size_t n = 0;
    for (const auto& b : dev_) n += b.size();
    return n;
}

PartArena::~PartArena() {
    for (Map& m : maps_)
        if (m.p) release_host(m.p, m.n);
}

namespace {
bool windowed(const StateLayout& L, const PartDesc& d) { return d.per_cell && d.kind == PartKind::kv && !L.f32_kv; }
}  // namespace

void PartArena::alloc_tiered(const StateLayout& L, int64_t window, int64_t max_cells, int64_t key_step,
                             const std::vector<int>& devs) {
    if (window < 2 || max_cells < window || key_step < 1)
        throw std::runtime_error("PartArena::alloc_tiered: window >= 2, max_cells >= window, key_step >= 1");
    alloc(L, std::min(window, max_cells), devs);
    tiered_ = true;
    window_ = window, max_cells_ = max_cells, key_step_ = key_step;
    devs_ = devs;
    maps_.assign(L.parts.size(), Map{});
    for (size_t i = 0; i < L.parts.size(); ++i) {
        const PartDesc& d = L.parts[i];
        if (!windowed(L, d)) continue;
        Map& m = maps_[i];
        m.n = (size_t) d.per_cell * (size_t) max_cells;
        m.p = reserve_host(m.n);
        if (m.p == nullptr) {
            m.p = nullptr;
            throw std::runtime_error("PartArena::alloc_tiered: the host region's reserve failed");
        }
        sm::PartRegion h;
        h.base = m.p;
        h.bytes = m.n;
        h.cells = 0;
        h.dev = -1;
        views_[i].host = h;
        views_[i].split = 0;
    }
}

void PartArena::ensure(const StateLayout& L, int64_t need) {
    if (!tiered_) return;
    if (need > max_cells_) throw std::runtime_error("PartArena: past the conversation's reserved context");
    for (size_t i = 0; i < L.parts.size(); ++i) {
        const PartDesc& d = L.parts[i];
        if (!d.per_cell || d.tier == sm::Tier::host) continue;
        sm::PartView& v = views_[i];
        if (windowed(L, d)) {   // spill the oldest rows: [need - window / 2, need) stays in VRAM
            const int64_t c = v.vram.cells;
            if (need <= v.split + c) continue;
            const int64_t ns = need - c / 2, mv = ns - v.split, keep = c - mv;
            char* vb = static_cast<char*>(v.vram.base);
            dev::OnDevice on(dev::on_device() ? v.vram.dev : -1);
            // the host rows the spill is about to write exist before it writes them (Windows: committed here,
            // zeroed; elsewhere nothing to do - the copy faults the pages in)
            if (!commit_host(v.host.base, (size_t) ns * d.per_cell))
                throw std::runtime_error("PartArena::ensure: the host region's commit failed");
            if (mv >= c) {   // a jump past the window (a restore): no rows of the window survive
                dev::d2h(static_cast<char*>(v.host.base) + (size_t) v.split * d.per_cell, vb, (size_t) c * d.per_cell);
            } else {
                dev::d2h(static_cast<char*>(v.host.base) + (size_t) v.split * d.per_cell, vb, (size_t) mv * d.per_cell);
                dev::Buf tmp((size_t) keep * d.per_cell);
                dev::d2d(tmp.get(), vb + (size_t) mv * d.per_cell, (size_t) keep * d.per_cell);
                dev::d2d(vb, tmp.get(), (size_t) keep * d.per_cell);
            }
            v.split = ns;
            v.host.cells = ns;
            continue;
        }
        // the VRAM-only per-cell parts (the index keys and scales): grown by key_step
        if (need <= v.vram.cells) continue;
        const int64_t nc = std::min(max_cells_, (need + key_step_ - 1) / key_step_ * key_step_);
        dev::OnDevice on(dev::on_device() ? v.vram.dev : -1);
        dev::Buf nb((size_t) nc * d.per_cell);
        dev::d2d(nb.get(), v.vram.base, (size_t) v.vram.cells * d.per_cell);
        dev_[i] = std::move(nb);
        v.vram.base = dev_[i].get();
        v.vram.bytes = (uint64_t) nc * d.per_cell;
        v.vram.cells = nc;
    }
}

std::vector<std::vector<uint8_t>> PartArena::park(const StateLayout& L, int64_t used) const {
    std::vector<std::vector<uint8_t>> out(views_.size());
    for (size_t i = 0; i < views_.size(); ++i) {
        const PartDesc& d = L.parts[i];
        const sm::PartView& v = views_[i];
        if (!d.per_cell) {
            const sm::PartRegion& r = d.tier == sm::Tier::host ? v.host : v.vram;
            out[i].resize(r.bytes);
            if (d.tier == sm::Tier::host) std::memcpy(out[i].data(), r.base, r.bytes);
            else if (r.bytes) dev::d2h(out[i].data(), r.base, r.bytes);
            continue;
        }
        out[i].resize((size_t) used * d.per_cell);
        const int64_t h = std::min(v.split, used);
        if (h > 0) std::memcpy(out[i].data(), v.host.base, (size_t) h * d.per_cell);
        if (used > h) dev::d2h(out[i].data() + (size_t) h * d.per_cell, v.vram.base, (size_t) (used - h) * d.per_cell);
    }
    return out;
}

void PartArena::restore(const StateLayout& L, const std::vector<std::vector<uint8_t>>& bytes, int64_t used) {
    if (bytes.size() != views_.size()) throw std::runtime_error("PartArena::restore: part count differs");
    ensure(L, used);
    for (size_t i = 0; i < views_.size(); ++i) {
        const PartDesc& d = L.parts[i];
        sm::PartView& v = views_[i];
        if (!d.per_cell) {
            sm::PartRegion& r = d.tier == sm::Tier::host ? v.host : v.vram;
            if (bytes[i].size() != r.bytes) throw std::runtime_error("PartArena::restore: a part's size differs");
            if (d.tier == sm::Tier::host) std::memcpy(r.base, bytes[i].data(), r.bytes);
            else if (r.bytes) dev::h2d(r.base, bytes[i].data(), r.bytes);
            continue;
        }
        if (bytes[i].size() != (size_t) used * d.per_cell || used > v.split + v.vram.cells)
            throw std::runtime_error("PartArena::restore: " + d.name + " does not fit the conversation");
        const int64_t h = std::min(v.split, used);
        if (h > 0) std::memcpy(v.host.base, bytes[i].data(), (size_t) h * d.per_cell);
        if (used > h) dev::h2d(v.vram.base, bytes[i].data() + (size_t) h * d.per_cell, (size_t) (used - h) * d.per_cell);
    }
}

size_t PartArena::host_bytes_touched() const {
#if defined(_WIN32)
    // Windows has no mincore: the honest figure is what the region has COMMITTED - the rows a spill has written,
    // to the commit's granularity - read off the OS's own region states (VirtualQuery), the bytes the reserve /
    // commit owns.  Physical residency (the working set) is the OS's to move; the Linux figure below is the
    // kernel's own view of the same rows.
    size_t n = 0;
    for (const Map& m : maps_) {
        if (!m.p) continue;
        MEMORY_BASIC_INFORMATION mbi{};
        const uintptr_t lo = (uintptr_t) m.p, hi = lo + m.n;
        for (uintptr_t at = lo; at < hi && ::VirtualQuery((void*) at, &mbi, sizeof mbi) != 0;) {
            const uintptr_t rlo = (uintptr_t) mbi.BaseAddress, rhi = rlo + mbi.RegionSize;
            if (mbi.State == MEM_COMMIT) n += (size_t) (std::min(rhi, hi) - std::max(at, rlo));
            at = rhi;
        }
    }
    return n;
#else
    const size_t pg = (size_t) ::sysconf(_SC_PAGESIZE);
    size_t n = 0;
    for (const Map& m : maps_) {
        if (!m.p) continue;
#if defined(__APPLE__)
        std::vector<char> vec((m.n + pg - 1) / pg);
#else
        std::vector<unsigned char> vec((m.n + pg - 1) / pg);
#endif
        if (::mincore(m.p, m.n, vec.data()) != 0) continue;
        for (unsigned char c : vec) n += (c & 1) ? pg : 0;
    }
    return n;
#endif
}

std::vector<uint64_t> state_balance(const loader::Geometry& g, int64_t ctx, int rows, int64_t window, int max_window) {
    const StateLayout L = make_layout(g, false, false, g.has_mtp, true, max_window);
    const int nt = g.n_trunk();
    std::vector<uint64_t> b((size_t) nt + 1, 0);
    const uint64_t R = (uint64_t) std::max(1, rows);
    for (const PartDesc& pd : L.parts) {
        if (pd.tier == sm::Tier::host || pd.block < 0) continue;
        const size_t i = pd.block < nt ? (size_t) pd.block : (size_t) nt;
        const int64_t cells = pd.tier == sm::Tier::both && window > 0 ? std::min(ctx, window) : ctx;
        b[i] += R * (pd.fixed + pd.per_cell * (uint64_t) std::max<int64_t>(0, cells));
    }
    return b;
}

}  // namespace nemochonk::model
