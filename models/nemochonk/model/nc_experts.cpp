// models/nemochonk/model/nc_experts.cpp - N1.3's expert residency (nc_experts.hpp).
#include "nemochonk/model/nc_experts.hpp"

#include "nemochonk/model/nc_ep.hpp"
#include "nemochonk/model/nc_place.hpp"   // (kExpertChunk)
#include "saguaro/experts/tier_need.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <fcntl.h>   // O_RDONLY (the CRT's own; MSVC's fcntl.h carries it)
#include <io.h>      // _open / _get_osfhandle / _close
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace nemochonk::model {

namespace mem = saguaro::mem;
namespace experts = saguaro::experts;

namespace {
constexpr int kChunk = kExpertChunk;

#if defined(_WIN32)
// Windows: the CRT's descriptor, read at an offset of its own (OVERLAPPED), so several threads can read at once.
bool pread_all(int fd, uint8_t* dst, size_t n, uint64_t off) {   // QFN's pread_full
    const HANDLE h = (HANDLE) _get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) return false;
    while (n) {
        OVERLAPPED o{};
        o.Offset = (DWORD) off, o.OffsetHigh = (DWORD) (off >> 32);
        DWORD r = 0;
        if (!ReadFile(h, dst, (DWORD) std::min<size_t>(n, (size_t) 1 << 30), &r, &o) || !r) return false;
        dst += r, n -= r, off += r;
    }
    return true;
}
// a handle is not inherited by a child unless told so: no O_CLOEXEC's job here
int open_expert_file(const std::string& path) { return _open(path.c_str(), O_RDONLY | O_BINARY); }
void close_expert_file(int fd) { _close(fd); }
#else
bool pread_all(int fd, uint8_t* dst, size_t n, uint64_t off) {   // QFN's pread_full
    while (n) {
        const ssize_t r = ::pread(fd, dst, n, (off_t) off);
        if (r <= 0) return false;
        dst += r, n -= (size_t) r, off += (uint64_t) r;
    }
    return true;
}
int open_expert_file(const std::string& path) { return ::open(path.c_str(), O_RDONLY | O_CLOEXEC); }
void close_expert_file(int fd) { ::close(fd); }
#endif
}  // namespace

struct NcExperts::Pool {
    int dev = 0;
    size_t slot_bytes = 0;
    std::vector<dev::Buf> chunks;
    std::vector<std::pair<int, int>> owner;   // slot -> (layer, expert), (-1, -1) free
    std::vector<int> free;
    int64_t cap = 0;   // the build's slots (the chunks past a give-way regrow to it)
    // chunk c's bytes: kChunk slots, the last one only its cap's (a cap of 16 allocates 16 slots, not 32)
    size_t chunk_bytes(size_t c) const {
        return (size_t) std::min<int64_t>(kChunk, cap - (int64_t) c * kChunk) * slot_bytes;
    }
    char* at(int s) const { return chunks[(size_t) s / kChunk].as<char>() + (size_t) (s % kChunk) * slot_bytes; }
};

struct NcExperts::Gw {
    struct Ram final : mem::Evictable {
        NcExperts* x;
        explicit Ram(NcExperts* p) : x(p) {}
        mem::Owner owner() const override { return mem::Owner::experts; }
        mem::GiveRank rank() const override { return 5; }   // expert_ram_tier, coldest first
        size_t releasable(mem::Where w, int) const override { return w == mem::Where::host_pageable ? x->ram_bytes() : 0; }
        double cost_per_byte() const override { return 1.0; }
        size_t release(mem::Where w, int, size_t want, mem::QuietPoint) override {
            return w == mem::Where::host_pageable ? x->give_ram(want) : 0;
        }
    };
    struct Vram final : mem::Evictable {
        NcExperts* x;
        explicit Vram(NcExperts* p) : x(p) {}
        mem::Owner owner() const override { return mem::Owner::experts; }
        mem::GiveRank rank() const override { return 7; }   // expert_vram_cache, coldest first
        size_t releasable(mem::Where w, int dev) const override {
            return w == mem::Where::device ? x->vram_bytes(dev) : 0;
        }
        double cost_per_byte() const override { return 1.0; }
        size_t release(mem::Where w, int dev, size_t want, mem::QuietPoint) override {
            return w == mem::Where::device ? x->give_vram(dev, want) : 0;
        }
    };
    Ram ram;
    Vram vram;
    explicit Gw(NcExperts* p) : ram(p), vram(p) {}
};

NcExperts::NcExperts() : gw_(std::make_unique<Gw>(this)) {}
NcExperts::~NcExperts() {
    if (fd_ >= 0) close_expert_file(fd_);
}

std::vector<mem::Evictable*> NcExperts::evictables() { return {&gw_->ram, &gw_->vram}; }

int NcExperts::add_layer(const Layer& L) {
    L_.push_back(L);
    L_.back().ep_dev = L.far_dev;
    return (int) L_.size() - 1;
}

NcExperts::Pool& NcExperts::pool(int dev) {
    for (auto& p : pools_)
        if (p->dev == dev) return *p;
    throw std::runtime_error("nemochonk experts: no cache on card " + std::to_string(dev));
}

const uint8_t* const* NcExperts::far_up_tab(int li) const { return tab_fd_[(size_t) li].as<const uint8_t* const>(); }
const uint8_t* const* NcExperts::far_down_tab(int li) const {
    return tab_fd_[(size_t) li].as<const uint8_t* const>() + L_[(size_t) li].n;
}

const uint8_t* const* NcExperts::far_up_on_owner(int li) const {
    return tab_fo_[(size_t) li].as<const uint8_t* const>();
}

const uint8_t* const* NcExperts::up_tab(int li) const { return tab_d_[(size_t) li].as<const uint8_t* const>(); }
const uint8_t* const* NcExperts::down_tab(int li) const {
    return tab_d_[(size_t) li].as<const uint8_t* const>() + L_[(size_t) li].n;
}

void NcExperts::publish(int li) {
    const Layer& L = L_[(size_t) li];
    std::vector<const uint8_t*>& h = tab_h_[(size_t) li];
    h.assign(2 * L.n, nullptr);
    std::vector<const uint8_t*> hf(L.far_dev >= 0 ? 2 * L.n : 0, nullptr);
    if (!slot_of_[(size_t) li].empty()) {
        for (size_t e = 0; e < L.n; ++e) {
            const int s = slot_of_[(size_t) li][e];
            if (s < 0) continue;
            const int d = dev_of(li, (int) e);
            std::vector<const uint8_t*>& t = d == L.dev ? h : hf;
            t[e] = reinterpret_cast<const uint8_t*>(pool(d).at(s));
            t[L.n + e] = t[e] + L.up_e;
        }
    }
    {
        dev::OnDevice on(L.dev);
        if (tab_d_[(size_t) li].size() < h.size() * sizeof(void*)) tab_d_[(size_t) li] = dev::Buf(h.size() * sizeof(void*));
        dev::h2d(tab_d_[(size_t) li].get(), h.data(), h.size() * sizeof(void*));
    }
    if (L.far_dev >= 0) {
        dev::OnDevice on(L.far_dev);
        if (tab_fd_[(size_t) li].size() < hf.size() * sizeof(void*)) tab_fd_[(size_t) li] = dev::Buf(hf.size() * sizeof(void*));
        dev::h2d(tab_fd_[(size_t) li].get(), hf.data(), hf.size() * sizeof(void*));
        // (the far table's up half again on the owner: the merge keeps the owner's slot where neither card has the row)
        dev::OnDevice ono(L.dev);
        if (tab_fo_[(size_t) li].size() < L.n * sizeof(void*)) tab_fo_[(size_t) li] = dev::Buf(L.n * sizeof(void*));
        dev::h2d(tab_fo_[(size_t) li].get(), hf.data(), L.n * sizeof(void*));
    }
    dirty_[(size_t) li] = 0;
}

void NcExperts::put(int li, int e, int s) {
    const Layer& L = L_[(size_t) li];
    Pool& P = pool(dev_of(li, e));
    const auto& r = ram_[(size_t) li][(size_t) e];
    const uint8_t* up = r.empty() ? L.map_up + (size_t) e * L.up_e : r.data();
    const uint8_t* dn = r.empty() ? L.map_down + (size_t) e * L.down_e : r.data() + L.up_e;
    experts::Batch from;
    if (tier_) {
        const int32_t id = e;
        std::string err;
        if (tier_->acquire(li, &id, 1, from, err)) {
            up = from.blobs[0].p;
            dn = up + tier_->layout().part_at(li, 1);
        }   // (else the mapping: the same bytes)
    }
    dev::OnDevice on(P.dev);
    dev::h2d(P.at(s), up, L.up_e);
    dev::h2d(P.at(s) + L.up_e, dn, L.down_e);
    P.owner[(size_t) s] = {li, e};
    slot_of_[(size_t) li][(size_t) e] = s;
    dirty_[(size_t) li] = 1;
    ++st_.uploads;
}

void NcExperts::evict(int li, int e) {
    const int s = slot_of_[(size_t) li][(size_t) e];
    if (s < 0) return;
    Pool& P = pool(dev_of(li, e));
    P.owner[(size_t) s] = {-1, -1};
    P.free.push_back(s);
    slot_of_[(size_t) li][(size_t) e] = -1;
    dirty_[(size_t) li] = 1;
    ++st_.evictions;
}

namespace {

// One layer's experts over the pair, by number: the partner's share of the bytes (256 B aligned).  Not by use as
// DS4's pool: every expert is in VRAM on one of the two cards, and the hottest half would be one card's work.
void ep_assign_layer(const NcExperts::Layer& L, double share, std::vector<char>& out) {
    out.assign(L.n, 0);
    if (L.n == 0) return;
    std::vector<EpCand> c(L.n);
    for (size_t e = 0; e < L.n; ++e) {
        c[e].layer = 0;
        c[e].e = (int) e;
        c[e].bytes = L.up_e + L.down_e;
    }
    const size_t cap = (size_t) (share * (double) (L.n * (L.up_e + L.down_e))) & ~(size_t) 255;
    for (const EpCand& x : ep_select_pool(std::move(c), cap)) out[(size_t) x.e] = 1;
}

}  // namespace

// DS4_EP's share, read once at the first use (build()'s assign_far and ep_on()'s re-derivation both run
// it before the pool pick): a malformed NEMOCHONK_EP_SHARE refuses here - a configuration that never runs
// EP never reads it (the review's nit)
void NcExperts::read_ep_share() {
    if (ep_share_read_) return;
    ep_share_read_ = true;
    if (const char* sv = std::getenv("NEMOCHONK_EP_SHARE")) {
        if (!ep_share_ok(sv))
            throw std::runtime_error(std::string("NEMOCHONK_EP_SHARE=") + sv + ": 0.05 .. 0.95");
        ep_share_ = nemochonk::model::ep_share(sv);
        ep_share_set_ = true;
    }
}

void NcExperts::build(const ResidencyOpts& o, const std::string& path) {
    o_ = o;
    path_ = path;
    // SAGUARO_NC_EP_PER_LAYER (ELASTIC-HOST-PLAN §4, step 5): off/on per layer instead of per pair - a chunk
    // given for one layer's room no longer turns EP off for every layer on both cards. OFF until measured.
    ep_per_layer_ = [&] {
        const char* e = std::getenv("SAGUARO_NC_EP_PER_LAYER");
        return e && std::atoi(e) != 0;
    }();
    if (ep_per_layer_)
        std::fprintf(stderr, "[nemochonk] SAGUARO_NC_EP_PER_LAYER=1: expert parallel turns off per layer\n");
    const size_t nl = L_.size();
    ram_refill_.reset();
    tier_.reset();
    slot_of_.assign(nl, {});
    ram_.assign(nl, {});
    use_.assign(nl, {});
    tab_h_.assign(nl, {});
    tab_d_.clear();
    tab_d_.resize(nl);
    tab_fd_.clear();
    tab_fd_.resize(nl);
    tab_fo_.clear();
    tab_fo_.resize(nl);
    dirty_.assign(nl, 1);
    for (size_t li = 0; li < nl; ++li) {
        slot_of_[li].assign(L_[li].n, -1);
        ram_[li].resize(L_[li].n);
        use_[li].assign(L_[li].n, 0.0);
    }
    if (!o.profile.empty()) load_profile(o.profile);
    // DS4_EP's share (SAGUARO_DS4_EP_SHARE's figure, ds4_model.cu:18530-18536): the partner's pool for the
    // owner's experts takes this share of the expert room - NEMOCHONK_EP_SHARE, 0.05 .. 0.95, default 0.5.
    // The env is read lazily, at the first layer that actually runs EP (read_ep_share's callers): a
    // malformed value must not throw for a single / no-EP configuration that would never touch the share
    // (the review's nit); the refusal shape is ds4_model.cu:18531-18534's
    ep_share_ = 0.5;
    // expert parallel (DS4_EP's scheme, nc_ep.hpp): each EP layer's experts into the far card's pool by number,
    // up to the share's cap (ep_assign_layer) - both cards compute
    // their picks at once and the owner's slots take the far's rows where its own table has none
    // (ops::ep_merge, 845044096): the partial added exactly once (ep_swappable's rule)
    auto assign_far = [&] {
        far_.assign(nl, {});
        for (size_t li = 0; li < nl; ++li) {
            if (L_[li].far_dev < 0 || !L_[li].cache) {
                L_[li].far_dev = -1;
                continue;
            }
            read_ep_share();
            ep_assign_layer(L_[li], ep_part_of(L_[li]), far_[li]);
        }
    };
    assign_far();
    auto dev_total = [&](int d, size_t* slot_bytes) {
        int64_t total = 0;
        for (size_t li = 0; li < nl; ++li) {
            const Layer& L = L_[li];
            if (!L.cache || (L.dev != d && L.far_dev != d)) continue;
            int64_t c = 0;
            for (size_t e = 0; e < L.n; ++e) c += dev_of((int) li, (int) e) == d;
            if (c && slot_bytes) *slot_bytes = std::max(*slot_bytes, L.up_e + L.down_e);
            total += c;
        }
        return total;
    };
    // the cards' pools
    pools_.clear();
    std::vector<int> devs;
    for (const Layer& L : L_)
        for (int d : {L.dev, L.far_dev})
            if (d >= 0 && std::find(devs.begin(), devs.end(), d) == devs.end()) devs.push_back(d);
    {   // EP only with every expert in VRAM (a miss's lane would not reach the far card's experts)
        std::vector<int> shorts;   // the pairs that hold all keep EP, a short card's pair alone loses it
        for (int d : devs) {   // (the card's cap: the host's per-card cache size, else the one for all)
            int64_t want = o.vram_experts;
            for (const auto& [card, n] : o.vram_per_card)
                if (card == d) want = n;
            if (want >= 0 && want < dev_total(d, nullptr)) shorts.push_back(d);
        }
        if (!shorts.empty()) {
            auto is_short = [&](int d) { return std::find(shorts.begin(), shorts.end(), d) != shorts.end(); };
            std::vector<int> drop;   // (both cards of a short card's pair)
            for (const Layer& L : L_)
                if (L.far_dev >= 0 && (is_short(L.dev) || is_short(L.far_dev))) drop.push_back(L.dev), drop.push_back(L.far_dev);
            for (Layer& L : L_)
                if (std::find(drop.begin(), drop.end(), L.dev) != drop.end()) L.far_dev = -1;
            assign_far();
        }
    }
    all_resident_ = true;
    for (int d : devs) {
        auto P = std::make_unique<Pool>();
        P->dev = d;
        const int64_t total = dev_total(d, &P->slot_bytes);
        P->slot_bytes = (P->slot_bytes + 255) & ~(size_t) 255;
        int64_t want = o.vram_experts;
        for (const auto& [card, n] : o.vram_per_card)
            if (card == d) want = n;
        const int64_t cap = want < 0 ? total : std::min<int64_t>(want, total);
        if (cap < total) all_resident_ = false;
        if (P->slot_bytes == 0) {   // only lane layers on this card
            pools_.push_back(std::move(P));
            continue;
        }
        dev::OnDevice on(d);
        P->cap = cap;
        for (int64_t s = 0; s < cap; s += kChunk) P->chunks.emplace_back(P->chunk_bytes((size_t) (s / kChunk)));
        P->owner.assign(P->chunks.size() * kChunk, {-1, -1});
        for (int64_t s = (int64_t) P->owner.size() - 1; s >= 0; --s)
            if (s >= cap) P->owner[(size_t) s] = {-2, -2};   // past the cap: not a slot
            else P->free.push_back((int) s);
        pools_.push_back(std::move(P));
    }
    // the first fill: hottest first; with no profile one expert of every block in turn (expert order)
    struct C {
        double h;
        int e, li;
    };
    auto order = [&](std::vector<C>& v) {
        std::sort(v.begin(), v.end(), [](const C& a, const C& b) {
            if (a.h != b.h) return a.h > b.h;
            if (a.e != b.e) return a.e < b.e;
            return a.li < b.li;
        });
    };
    for (auto& P : pools_) {
        std::vector<C> v;
        for (size_t li = 0; li < nl; ++li)
            if (L_[li].cache)
                for (size_t e = 0; e < L_[li].n; ++e)
                    if (dev_of((int) li, (int) e) == P->dev) v.push_back({use_[li][e], (int) e, (int) li});
        order(v);
        for (const C& c : v) {
            if (P->free.empty()) break;
            const int s = P->free.back();
            P->free.pop_back();
            put(c.li, c.e, s);
        }
    }
    // the RAM tier: the hottest of the rest
    std::vector<C> rest;
    for (size_t li = 0; li < nl; ++li)
        for (size_t e = 0; e < L_[li].n; ++e)
            if (slot_of_[li][e] < 0) rest.push_back({use_[li][e], (int) e, (int) li});
    order(rest);
    const size_t keep = o.ram_experts < 0 ? rest.size() : std::min<size_t>((size_t) o.ram_experts, rest.size());
    const bool tier = expert_tier_on() && nl > 0 && !path.empty();   // (no file to read: experts made in memory, a test's)
    if (tier) {
        std::vector<experts::RamStore::Pair> ranked;
        for (size_t i = 0; i < keep; ++i) ranked.emplace_back(rest[i].li, rest[i].e);
        open_tier(ranked);
    }
    for (size_t i = 0; i < keep && !tier; ++i) {
        const Layer& L = L_[(size_t) rest[i].li];
        auto& r = ram_[(size_t) rest[i].li][(size_t) rest[i].e];
        r.resize(L.up_e + L.down_e);
        std::memcpy(r.data(), L.map_up + (size_t) rest[i].e * L.up_e, L.up_e);
        std::memcpy(r.data() + L.up_e, L.map_down + (size_t) rest[i].e * L.down_e, L.down_e);
    }
    if (!tier && o_.ram_bytes >= 0 && ram_bytes() > (uint64_t) o_.ram_bytes)   // (SAGUARO_NC_EXPERT_TIER keeps to it)
        std::fprintf(stderr, "[nemochonk] the experts' RAM copies take %zu MiB, the plan has %llu MiB for them\n",
                     ram_bytes() >> 20, (unsigned long long) o_.ram_bytes >> 20);
    if (fd_ >= 0) close_expert_file(fd_);
    fd_ = path.empty() ? -1 : open_expert_file(path);
    for (size_t li = 0; li < nl; ++li) publish((int) li);
}

// The shared tiers over the pack: an expert is its up rows and its down rows.
void NcExperts::open_tier(const std::vector<experts::RamStore::Pair>& ranked) {
    experts::ExpertLayout x;
    x.files = {path_};
    x.n_expert = (int64_t) L_[0].n;
    x.align = kExpertAlign;
    experts::RamOptions r;
    for (const Layer& L : L_) {
        if (L.n != L_[0].n) throw std::runtime_error("nemochonk experts: SAGUARO_NC_EXPERT_TIER needs as many experts in every block");
        x.layers.push_back({{0, L.off_up, L.up_e, L.up_e}, {0, L.off_down, L.down_e, L.down_e}});
        r.layer_node.push_back(L.node);
    }
    r.budget = o_.ram_bytes < 0 ? x.total_bytes() + (uint64_t) (x.n_layers() * x.n_expert) * experts::kPage : (uint64_t) o_.ram_bytes;
    experts::FileOptions f;
    f.cache_bytes = (uint64_t) expert_file_slots() * experts::file_slot_bytes(x);
    f.wait_ms = kExpertSlotWaitMs;
    const mem::HostBook* host = o_.host;
    if (host) {
        // the plan's grant is of the machine's RAM; other programs may have taken some of it since
        const uint64_t grant = r.budget, room = host->expert_room();
        if (host->free && host->free() < f.cache_bytes) {
            std::fprintf(stderr, "[nemochonk] SAGUARO_NC_EXPERT_TIER=1: no free RAM for the read cache (%llu MiB): no store, "
                         "the experts no card holds are read from the pack\n", (unsigned long long) f.cache_bytes >> 20);
            return;
        }
        r.budget = std::min(r.budget, x.total_bytes() + (uint64_t) (x.n_layers() * x.n_expert) * experts::kPage);
        r.budget = experts::expert_ram_budget(r.budget, room, 0, 0, experts::tier_need(x, f, r, {}, 0));
        uint64_t all = 0;
        for (const experts::RamStore::Pair& p : ranked) all += (x.blob_bytes(p.first) + experts::kPage - 1) / experts::kPage * experts::kPage;
        if (r.budget < std::min(grant, all))
            std::fprintf(stderr, "[nemochonk] the experts' RAM store was granted %llu MiB, %llu MiB of RAM are free for it now: the "
                         "coldest experts stay on the drive\n", (unsigned long long) grant >> 20, (unsigned long long) r.budget >> 20);
    }
    tier_mem_ = std::make_unique<experts::OsHostMem>(nullptr, host ? host->ledger : nullptr,
                                                     host ? host->free : std::function<uint64_t()>{});
    auto t = std::make_unique<experts::TieredSource>(std::move(x), *tier_mem_);
    std::string err;
    if (!t->open(ranked, f, r, err)) throw std::runtime_error("nemochonk experts: " + err);
    std::fprintf(stderr, "[nemochonk] SAGUARO_NC_EXPERT_TIER=1: %lld experts (%llu MiB) in the RAM store, read cache %llu MiB%s%s\n",
                 (long long) t->ram().count(), (unsigned long long) t->ram().bytes() >> 20,
                 (unsigned long long) t->files().bytes() >> 20, t->ram().note().empty() ? "" : "; ", t->ram().note().c_str());
    tier_ = std::move(t);
    ram_refill_ = std::make_unique<experts::RamRefill>(*tier_, tier_->ram().bytes(), o_.ram_pace, [](uint64_t got, const std::string& why) {
        std::fprintf(stderr, "[nemochonk] the experts' RAM store took %llu MiB back%s%s\n", (unsigned long long) got >> 20,
                     why.empty() ? "" : ", then: ", why.c_str());
    });
}

bool NcExperts::take_ram() {
    return ram_refill_ && ram_refill_->quiet(tier_->ram().bytes(), o_.host ? o_.host->expert_room() : ~uint64_t{0});
}

void NcExperts::host_rows(int li, int e, std::vector<uint8_t>& stage, const uint8_t** up, const uint8_t** down,
                          experts::Batch* hold) {
    const Layer& L = L_[(size_t) li];
    if (tier_) {
        experts::Batch own;
        experts::Batch& b = hold ? *hold : own;
        b.release();   // (the last expert's place, before another is asked for)
        const int32_t id = e;
        std::string err;
        if (tier_->acquire(li, &id, 1, b, err)) {
            const uint8_t* p = b.blobs[0].p;
            {
                std::lock_guard<std::mutex> g(mu_);
                ++(b.blobs[0].from == experts::Tier::Ram ? st_.lane_ram : st_.lane_file);
            }
            if (!hold) {
                stage.assign(p, p + b.blobs[0].bytes);
                p = stage.data();
            }
            *up = p;
            *down = p + tier_->layout().part_at(li, 1);
            return;
        }
        std::fprintf(stderr, "[nemochonk] block %d expert %d: %s - read from the mapping\n", L.block, e, err.c_str());
    }
    {   // the lock for the lookup alone: the lane's threads read the file side by side
        std::lock_guard<std::mutex> g(mu_);
        const auto& r = ram_[(size_t) li][(size_t) e];
        if (!r.empty()) {
            *up = r.data();
            *down = r.data() + L.up_e;
            ++st_.lane_ram;
            return;
        }
        ++st_.lane_file;
    }
    stage.resize(L.up_e + L.down_e);
    if (fd_ >= 0 && pread_all(fd_, stage.data(), L.up_e, L.off_up + (uint64_t) e * L.up_e) &&
        pread_all(fd_, stage.data() + L.up_e, L.down_e, L.off_down + (uint64_t) e * L.down_e)) {
        *up = stage.data();
        *down = stage.data() + L.up_e;
        return;
    }
    std::memcpy(stage.data(), L.map_up + (size_t) e * L.up_e, L.up_e);   // no fd: the mapping (same bytes)
    std::memcpy(stage.data() + L.up_e, L.map_down + (size_t) e * L.down_e, L.down_e);
    *up = stage.data();
    *down = stage.data() + L.up_e;
}

void NcExperts::note_use(int li, const int32_t* ids, size_t n) {
    std::lock_guard<std::mutex> g(mu_);
    auto& u = use_[(size_t) li];
    if (in_step && step_use_.empty())
        for (const auto& v : use_) step_use_.emplace_back(v.size(), 0.0);
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] < 0 || (size_t) ids[i] >= u.size()) continue;
        u[(size_t) ids[i]] += 1.0;
        if (in_step) step_use_[(size_t) li][(size_t) ids[i]] += 1.0;
        if (slot_of_[(size_t) li][(size_t) ids[i]] >= 0) ++st_.vram_hits;
    }
}

int NcExperts::refill() {
    std::lock_guard<std::mutex> g(mu_);
    int swaps = 0;
    for (auto& P : pools_) {
        struct C {
            double h;
            int li, e;
        };
        std::vector<C> miss, res;
        for (size_t li = 0; li < L_.size(); ++li) {
            if (L_[li].dev != P->dev || !L_[li].cache || L_[li].far_dev >= 0) continue;   // EP layers: all resident
            for (size_t e = 0; e < L_[li].n; ++e) {
                const double h = use_[li][e];
                if (slot_of_[li][e] >= 0) res.push_back({h, (int) li, (int) e});
                else if (h > 0) miss.push_back({h, (int) li, (int) e});
            }
        }
        std::sort(miss.begin(), miss.end(), [](const C& a, const C& b) { return a.h > b.h; });
        std::sort(res.begin(), res.end(), [](const C& a, const C& b) { return a.h < b.h; });
        size_t ri = 0;
        for (const C& m : miss) {
            if (swaps >= o_.refill_swaps) break;
            if (P->free.empty()) {
                if (ri >= res.size() || res[ri].h >= m.h) break;   // the coldest resident is not colder
                evict(res[ri].li, res[ri].e);
                ++ri;
            }
            const int s = P->free.back();
            P->free.pop_back();
            put(m.li, m.e, s);
            ++st_.refills;
            ++swaps;
        }
    }
    for (size_t li = 0; li < L_.size(); ++li)
        if (dirty_[li]) publish((int) li);
    return swaps;
}

size_t NcExperts::vram_bytes(int dev) const {
    for (const auto& P : pools_)
        if (P->dev == dev) {
            size_t n = 0;
            for (const auto& c : P->chunks) n += c.size();
            return n;
        }
    return 0;
}

size_t NcExperts::ram_bytes() const {
    if (tier_) return (size_t) tier_->ram().bytes();
    size_t n = 0;
    for (const auto& l : ram_)
        for (const auto& r : l) n += r.size();
    return n;
}

size_t NcExperts::give_vram(int dev, size_t want) {
    std::lock_guard<std::mutex> g(mu_);
    size_t got = 0;
    // per-layer EP: the layers the chunk evictions actually touch go off below, after the evictions (so a
    // chunk of only free slots, or a chunk on one layer's experts, touches no other layer's EP)
    std::vector<int> touched;
    if (!ep_per_layer_ && want) {
        bool any = false;
        for (const auto& P : pools_)
            if (P->dev == dev)
                for (const auto& c : P->chunks) any |= c.get() != nullptr;
        if (any) ep_off(dev);   // (an EP pool short of a chunk: the far card's misses would never run - H1)
    }
    for (auto& P : pools_) {
        if (P->dev != dev) continue;
        while (got < want && !P->chunks.empty()) {
            // the coldest chunk: the least summed heat over its experts
            size_t best = 0;
            double bh = 1e300;
            for (size_t c = 0; c < P->chunks.size(); ++c) {
                if (!P->chunks[c].get()) continue;
                double h = 0;
                for (int s = 0; s < kChunk; ++s) {
                    const auto& ow = P->owner[c * kChunk + (size_t) s];
                    if (ow.first >= 0) h += use_[(size_t) ow.first][(size_t) ow.second];
                }
                if (h < bh) bh = h, best = c;
            }
            if (bh == 1e300) break;
            for (int s = 0; s < kChunk; ++s) {
                const int slot = (int) (best * kChunk + (size_t) s);
                auto ow = P->owner[(size_t) slot];
                if (ow.first >= 0) {
                    if (ep_per_layer_ && std::find(touched.begin(), touched.end(), ow.first) == touched.end())
                        touched.push_back(ow.first);
                    evict(ow.first, ow.second);
                }
                P->owner[(size_t) slot] = {-2, -2};
            }
            P->free.erase(std::remove_if(P->free.begin(), P->free.end(),
                                         [&](int s) { return (size_t) s / kChunk == best; }),
                          P->free.end());
            got += P->chunks[best].size();
            P->chunks[best] = dev::Buf();
        }
        // the freed chunks stay as empty entries (slot numbers keep their chunk; take_vram regrows them)
    }
    if (ep_per_layer_)
        for (int li : touched)
            if (L_[(size_t) li].far_dev >= 0) ep_off_layer(li);   // only the layers that lost an expert here
    st_.gave_vram += got;
    all_resident_ = false;
    for (size_t li = 0; li < L_.size(); ++li)
        if (dirty_[li]) publish((int) li);
    return got;
}

int64_t NcExperts::cacheable(int dev) const {   // (with EP: the experts its pool serves, the partner's share too)
    std::lock_guard<std::mutex> g(mu_);
    int64_t n = 0;
    for (size_t li = 0; li < L_.size(); ++li)
        if (L_[li].cache)
            for (size_t e = 0; e < L_[li].n; ++e) n += dev_of((int) li, (int) e) == dev;
    return n;
}

int64_t NcExperts::live_slots(int dev) const {
    std::lock_guard<std::mutex> g(mu_);
    int64_t n = 0;
    for (const auto& P : pools_)
        if (P->dev == dev && P->slot_bytes)
            for (const auto& c : P->chunks) n += (int64_t) (c.size() / P->slot_bytes);
    return n;
}

size_t NcExperts::slot_bytes(int dev) const {
    for (const auto& P : pools_)
        if (P->dev == dev) return P->slot_bytes;
    return 0;
}

size_t NcExperts::take_vram(int dev, size_t want) {
    std::lock_guard<std::mutex> g(mu_);
    size_t got = 0;
    for (auto& P : pools_) {
        if (P->dev != dev || !P->slot_bytes) continue;
        dev::OnDevice on(dev);
        for (size_t c = 0; c < P->chunks.size(); ++c) {
            const size_t cb = P->chunk_bytes(c);
            if (P->chunks[c].get() || got + cb > want) continue;
            try {
                P->chunks[c] = dev::Buf(cb);
            } catch (const std::exception&) {
                break;   // (the card had less than it said: the rest stays given)
            }
            for (int s = 0; s < kChunk; ++s) {
                const int slot = (int) (c * kChunk + (size_t) s);
                if ((int64_t) slot >= P->cap) continue;
                P->owner[(size_t) slot] = {-1, -1};
                P->free.push_back(slot);
            }
            got += cb;
        }
    }
    st_.took_vram += got;
    if (got && ep_on(dev))
        for (size_t li = 0; li < L_.size(); ++li)
            if (dirty_[li]) publish((int) li);
    return got;
}

void NcExperts::fill_free(Pool& P) {
    struct C {
        double h;
        int li, e;
    };
    std::vector<C> miss;
    for (size_t li = 0; li < L_.size(); ++li) {
        if (!L_[li].cache) continue;
        for (size_t e = 0; e < L_[li].n; ++e)
            if (slot_of_[li][e] < 0 && dev_of((int) li, (int) e) == P.dev) miss.push_back({use_[li][e], (int) li, (int) e});
    }
    std::stable_sort(miss.begin(), miss.end(), [](const C& a, const C& b) { return a.h > b.h; });
    for (const C& m : miss) {
        if (P.free.empty()) break;
        const int s = P.free.back();
        P.free.pop_back();
        put(m.li, m.e, s);
    }
}

void NcExperts::ep_off_layer(int li) {
    Layer& L = L_[(size_t) li];
    if (L.far_dev < 0) return;
    for (size_t e = 0; e < L.n; ++e)   // (the far card's experts leave it; their owner's pool takes them below)
        if (dev_of((int) li, (int) e) != L.dev) evict((int) li, (int) e);
    L.far_dev = -1;
    if ((size_t) li < far_.size()) far_[(size_t) li].assign(far_[(size_t) li].size(), 0);
    dirty_[(size_t) li] = 1;
}

void NcExperts::ep_off(int dev) {
    std::vector<int> pair;
    for (const Layer& L : L_)
        if (L.far_dev >= 0 && (L.dev == dev || L.far_dev == dev))
            for (int d : {L.dev, L.far_dev})
                if (std::find(pair.begin(), pair.end(), d) == pair.end()) pair.push_back(d);
    if (pair.empty()) return;
    auto in = [&](int d) { return std::find(pair.begin(), pair.end(), d) != pair.end(); };
    for (size_t li = 0; li < L_.size(); ++li)
        if (L_[(size_t) li].far_dev >= 0 && in(L_[(size_t) li].dev)) ep_off_layer((int) li);
    // no uploads here (a conversation's allocation is waiting): the lane serves the misses, quiet()'s refill fills
}

bool NcExperts::ep_on_per_layer(int dev) {
    // The layers `dev`'s pair lost, re-derived by number (speed2's split) and checked against the final
    // assignment - not one layer at a time: bringing a single layer back while its neighbours stay off
    // would overload its owner (every off layer holds all its experts there), so the set fits or waits,
    // as a set.  The difference from the legacy ep_on is only the capacity test: need against the slots
    // allocated now, not "every chunk back" - a layer comes back as soon as its split fits what is
    // allocated, and layers of other pairs are never touched.
    std::vector<size_t> cand;
    for (size_t li = 0; li < L_.size(); ++li) {
        const Layer& L = L_[(size_t) li];
        if (L.ep_dev >= 0 && L.far_dev < 0 && L.cache && (L.dev == dev || L.ep_dev == dev)) cand.push_back(li);
    }
    if (cand.empty()) return false;
    {   // the partner's own layers too (the legacy ep_on's expansion): a pair's layers come back as one set,
        // whatever card the take-back came from
        std::vector<int> pair;
        for (size_t li : cand)
            for (int d : {L_[(size_t) li].dev, L_[(size_t) li].ep_dev})
                if (std::find(pair.begin(), pair.end(), d) == pair.end()) pair.push_back(d);
        auto in = [&](int d) { return std::find(pair.begin(), pair.end(), d) != pair.end(); };
        for (size_t li = 0; li < L_.size(); ++li)
            if (L_[(size_t) li].ep_dev >= 0 && L_[(size_t) li].far_dev < 0 && L_[(size_t) li].cache && in(L_[(size_t) li].dev) &&
                std::find(cand.begin(), cand.end(), li) == cand.end())
                cand.push_back(li);
    }
    read_ep_share();
    std::vector<std::vector<char>> nf(L_.size());
    for (size_t li : cand) ep_assign_layer(L_[(size_t) li], ep_part_of(L_[(size_t) li]), nf[li]);
    auto target = [&](size_t li, size_t e) {
        return !nf[li].empty() ? (nf[li][e] ? L_[(size_t) li].ep_dev : L_[(size_t) li].dev) : dev_of((int) li, (int) e);
    };
    std::vector<int> pair;
    for (size_t li : cand)
        for (int d : {L_[(size_t) li].dev, L_[(size_t) li].ep_dev})
            if (std::find(pair.begin(), pair.end(), d) == pair.end()) pair.push_back(d);
    for (int d : pair) {
        int64_t need = 0, have = 0;
        for (size_t li = 0; li < L_.size(); ++li)
            if (L_[(size_t) li].cache)
                for (size_t e = 0; e < L_[(size_t) li].n; ++e) need += target(li, e) == d;
        for (const auto& P : pools_)
            if (P->dev == d && P->slot_bytes)
                for (size_t c = 0; c < P->chunks.size(); ++c) {
                    if (!P->chunks[c].get() || (int64_t) c * kChunk >= P->cap) continue;
                    have += std::min<int64_t>(kChunk, P->cap - (int64_t) c * kChunk);   // past-cap tail slots are not slots
                }
        if (need > have) return false;
    }
    for (size_t li : cand)   // the experts that change card leave their old pool first (evict reads dev_of)
        for (size_t e = 0; e < L_[(size_t) li].n; ++e)
            if (slot_of_[(size_t) li][(size_t) e] >= 0 && target(li, e) != dev_of((int) li, (int) e))
                evict((int) li, (int) e);
    if (far_.size() < L_.size()) far_.resize(L_.size());
    for (size_t li : cand) {
        far_[(size_t) li] = nf[li];
        L_[(size_t) li].far_dev = L_[(size_t) li].ep_dev;
        dirty_[(size_t) li] = 1;
    }
    for (int d : pair) fill_free(pool(d));
    for (size_t li : cand)
        if (!layer_resident((int) li)) {   // the fit check should bar this; never keep a half-resident EP layer
            ep_off_layer((int) li);
            for (int d : pair) fill_free(pool(d));
        }
    bool all = true;
    for (size_t li = 0; li < L_.size(); ++li)
        if (L_[(size_t) li].cache)
            for (int sl : slot_of_[(size_t) li]) all &= sl >= 0;
    all_resident_ = all;
    return true;
}

bool NcExperts::ep_on(int dev) {
    if (ep_per_layer_) return ep_on_per_layer(dev);
    std::vector<size_t> cand;
    for (size_t li = 0; li < L_.size(); ++li) {
        const Layer& L = L_[li];
        if (L.ep_dev >= 0 && L.far_dev < 0 && L.cache && (L.dev == dev || L.ep_dev == dev)) cand.push_back(li);
    }
    if (cand.empty()) return false;
    std::vector<int> pair;
    for (size_t li : cand)
        for (int d : {L_[li].dev, L_[li].ep_dev})
            if (std::find(pair.begin(), pair.end(), d) == pair.end()) pair.push_back(d);
    auto in = [&](int d) { return std::find(pair.begin(), pair.end(), d) != pair.end(); };
    for (size_t li = 0; li < L_.size(); ++li)   // (the partner's own layers too: the pair goes back as a whole)
        if (L_[li].ep_dev >= 0 && L_[li].far_dev < 0 && L_[li].cache && in(L_[li].dev) &&
            std::find(cand.begin(), cand.end(), li) == cand.end())
            cand.push_back(li);
    // the assignment build() made: the share-capped pool pick (ep_assign_layer)
    read_ep_share();
    std::vector<std::vector<char>> nf(L_.size());
    for (size_t li : cand) ep_assign_layer(L_[li], ep_part_of(L_[li]), nf[li]);
    auto target = [&](size_t li, size_t e) {
        return !nf[li].empty() ? (nf[li][e] ? L_[li].ep_dev : L_[li].dev) : dev_of((int) li, (int) e);
    };
    for (int d : pair) {   // every card's experts under the assignment against its allocated slots
        int64_t need = 0, have = 0;
        for (size_t li = 0; li < L_.size(); ++li)
            if (L_[li].cache)
                for (size_t e = 0; e < L_[li].n; ++e) need += target(li, e) == d;
        bool whole = false;
        for (const auto& P : pools_)
            if (P->dev == d && P->slot_bytes) {
                whole = true;
                for (size_t c = 0; c < P->chunks.size(); ++c) {
                    if (!P->chunks[c].get()) whole = false;
                    else have += (int64_t) (P->chunks[c].size() / P->slot_bytes);
                }
            }
        if (!whole || need > have) return false;
    }
    for (size_t li : cand)   // the experts that change card leave their old pool first (evict reads dev_of)
        for (size_t e = 0; e < L_[li].n; ++e)
            if (slot_of_[li][e] >= 0 && target(li, e) != dev_of((int) li, (int) e)) evict((int) li, (int) e);
    if (far_.size() < L_.size()) far_.resize(L_.size());
    for (size_t li : cand) {
        far_[li] = nf[li];
        L_[li].far_dev = L_[li].ep_dev;
        dirty_[li] = 1;
    }
    for (auto& P : pools_)
        if (in(P->dev)) fill_free(*P);
    bool all = true;
    for (size_t li = 0; li < L_.size(); ++li)
        if (L_[li].cache)
            for (int sl : slot_of_[li]) all &= sl >= 0;
    all_resident_ = all;
    return true;
}

size_t NcExperts::give_ram(size_t want) {
    if (tier_) {   // (without the lock: a reader the store waits for may need it)
        ram_refill_->giving();
        const size_t got = (size_t) tier_->give_way(want);
        std::lock_guard<std::mutex> g(mu_);
        st_.gave_ram += got;
        return got;
    }
    std::lock_guard<std::mutex> g(mu_);
    struct C {
        double h;
        int li, e;
    };
    std::vector<C> v;
    for (size_t li = 0; li < L_.size(); ++li)
        for (size_t e = 0; e < L_[li].n; ++e)
            if (!ram_[li][e].empty()) v.push_back({use_[li][e], (int) li, (int) e});
    std::sort(v.begin(), v.end(), [](const C& a, const C& b) { return a.h < b.h; });
    size_t got = 0;
    for (const C& c : v) {
        if (got >= want) break;
        auto& r = ram_[(size_t) c.li][(size_t) c.e];
        got += r.size();
        std::vector<uint8_t>().swap(r);
    }
    st_.gave_ram += got;
    return got;
}

int64_t NcExperts::resident(int dev) const {
    int64_t n = 0;
    for (size_t li = 0; li < L_.size(); ++li)
        for (size_t e = 0; e < L_[li].n; ++e) n += slot_of_[li][e] >= 0 && dev_of((int) li, (int) e) == dev;
    return n;
}

int64_t NcExperts::in_ram() const {
    if (tier_) return tier_->ram().count();
    int64_t n = 0;
    for (const auto& l : ram_)
        for (const auto& r : l) n += !r.empty();
    return n;
}

bool NcExperts::save_profile(const std::string& path, int part) const {
    std::ofstream f(path);
    if (!f) return false;
    f << "nemochonk-expert-profile 1\n";
    for (size_t li = 0; li < L_.size(); ++li)
        for (size_t e = 0; e < L_[li].n; ++e) {
            const double all = use_[li][e], s = step_use_.empty() ? 0.0 : step_use_[li][e];
            const double n = part == 0 ? all : part == 1 ? s : all - s;
            if (n > 0) f << L_[li].block << ' ' << e << ' ' << n << '\n';
        }
    return (bool) f;
}

bool NcExperts::load_profile(const std::string& path) {
    std::ifstream f(path);
    std::string head;
    if (!f || !std::getline(f, head) || head != "nemochonk-expert-profile 1") return false;
    int b;
    size_t e;
    double c;
    while (f >> b >> e >> c)
        for (size_t li = 0; li < L_.size(); ++li)
            if (L_[li].block == b && e < L_[li].n) use_[li][e] = c;
    return true;
}

std::string NcExperts::summary() const {
    std::ostringstream s;
    for (const auto& P : pools_)
        s << "card " << P->dev << ": " << resident(P->dev) << " experts in VRAM (" << (vram_bytes(P->dev) >> 20)
          << " MiB); ";
    s << in_ram() << " in the RAM tier (" << (ram_bytes() >> 20) << " MiB), the rest the file tier";
    return s.str();
}

}  // namespace nemochonk::model
