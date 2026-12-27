// models/qfn/qfn_expert_host.cpp - see qfn_expert_host.hpp.
#include "qfn_expert_host.hpp"

#include "../../engines/qfn/src/program/evict_experts.hpp"
#include "saguaro_qfn/core/numa_place.hpp"
#include "saguaro_qfn/core/capture_lock.hpp"   // device_sync
#include "saguaro_qfn/core/on_device.hpp"
#include "saguaro_qfn/core/vmm.hpp"
#include "saguaro_qfn/kernels/cpu/expert_layout.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace saguaro::model::qfn {

using strata::core::OnDevice;

namespace {

bool off(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && std::strcmp(e, "0") == 0;
}

}  // namespace

// One card's cache and what it may give (generate.cpp's Give): slots [lo, top) hold no expert.
struct ExpertHost::Card {
    strata::core::ExpertCache* cache = nullptr;
    int dev = 0;
    int64_t lb = 0, le = 0;
    int32_t* dres = nullptr;
    std::vector<std::pair<int32_t, int32_t>> prof;   // its layers' share of the profile, hottest first
    int64_t top = 0, lo = 0;
    int64_t taken = 0;                               // chunks the running take-back got
    std::unique_ptr<strata::program::ExpertVramEvictable> ev;
};

ExpertHost::ExpertHost(LoadState& st) : st_(st) {}
ExpertHost::~ExpertHost() = default;

void ExpertHost::before_load(const ExpertPlan& plan) {
    plan_ = plan;
    st_.host_vmm = !off("SAGUARO_QFN_GIVE_WAY");
    if (!off("SAGUARO_QFN_SHARED_EXPERTS"))
        st_.shared_experts = [this](const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err) { return open(ranked, err); };
}

strata::core::ExpertSource* ExpertHost::open(const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err) {
    const strata::config::Options& o = *st_.options;
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    experts::ExpertLayout x;
    if (!shared_layout(lay, o.native_preset, x, err)) return nullptr;
    const int64_t L = lay.n_layers, E = lay.n_expert;
    std::vector<int> card_of((size_t) L, st_.primary_device);
    for (size_t i = 0; i < st_.stages.size(); ++i)
        for (int64_t l = st_.stages[i]->lb; l < st_.stages[i]->le; ++l) card_of[(size_t) l] = st_.stages[i]->dev;

    // The RAM takes first what no card will hold.  The caches are not filled yet: the plan's count of them, else 60 %
    // of what is free now (a hot expert may be in both; one in neither is read from the drive).
    std::vector<int64_t> on_card((size_t) (1 + st_.stages.size()), 0);
    for (size_t k = 0; k < on_card.size(); ++k) {
        const int dev = k == 0 ? st_.primary_device : st_.stages[k - 1]->dev;
        if (k < plan_.cache_slots.size()) {
            on_card[k] = plan_.cache_slots[k] < 0 ? L * E : plan_.cache_slots[k];
            continue;
        }
        const OnDevice on(dev);
        on_card[k] = (int64_t) (strata::core::device_free_bytes() / 10 * 6 / std::max<uint64_t>(1, (uint64_t) lay.max_blob));
    }
    std::vector<char> seen((size_t) (L * E), 0);
    std::vector<SharedExperts::Pair> order, held;
    for (const auto& pr : ranked) {
        if (pr.first < 0 || pr.first >= L || pr.second < 0 || pr.second >= E || seen[(size_t) (pr.first * E + pr.second)]) continue;
        seen[(size_t) (pr.first * E + pr.second)] = 1;
        size_t k = 0;
        for (size_t i = 0; i < st_.stages.size(); ++i)
            if (st_.stages[i]->dev == card_of[(size_t) pr.first] && pr.first >= st_.stages[i]->lb && pr.first < st_.stages[i]->le) k = i + 1;
        if (on_card[k] > 0) --on_card[k], held.push_back(pr);
        else order.push_back(pr);
    }
    for (int64_t l = 0; l < L; ++l)
        for (int64_t e = 0; e < E; ++e)
            if (!seen[(size_t) (l * E + e)]) order.emplace_back((int32_t) l, (int32_t) e);
    // ... then what a card gives up first: its coldest (QFN keeps the lend region's copies the same way)
    const size_t out = order.size() + held.size() * 15 / 100;   // (the prompt path's loan at most: kAutoLendPct's 85)
    order.insert(order.end(), held.rbegin(), held.rend());

    SharedExpertOptions so;
    so.book = plan_.book;
    if (plan_.ram_bytes >= 0) so.ram_bytes = (uint64_t) plan_.ram_bytes + (64ull << 20), so.granted = true;   // (the store rounds to pages)
    // A registered page cannot be given to a growing conversation: beside a store that does not hold every expert only what
    // the RAM has past the conversations at the whole context (with one of them copied once more) and the reserve is
    // registered, and never a copy of what stays on the card (host_grow::tier_register_cap; expert_room has both out).
    if (plan_.book != nullptr) {
        const uint64_t room = plan_.book->expert_room(), more = plan_.book->promised ? plan_.book->promised() / (uint64_t) std::max(1, plan_.chats) : 0;
        so.pin_bytes = std::min<uint64_t>(room == ~uint64_t{0} ? 0 : room > more ? room - more : 0, (uint64_t) out * (uint64_t) lay.max_blob);
    }
    if (st_.shared_ram_budget > 0) so.ram_bytes = std::min(so.ram_bytes, st_.shared_ram_budget);
    if (o.ssd_expert_cache_mib > 0) so.file_bytes = (uint64_t) o.ssd_expert_cache_mib << 20;
    if (o.ssd_expert_cache_headroom_mib > 0) so.headroom = std::max(so.headroom, (uint64_t) o.ssd_expert_cache_headroom_mib << 20);
    if (!st_.numa_layer_nodes.empty()) so.layer_node = st_.numa_layer_nodes;
    else if (!st_.stages.empty()) {
        for (int64_t l = 0; l < L; ++l) so.layer_node.push_back(strata::core::device_numa_node(card_of[(size_t) l]));
        if (std::find(so.layer_node.begin(), so.layer_node.end(), -1) != so.layer_node.end()) so.layer_node.clear();
    }
    shared_ = std::make_unique<SharedExperts>();
    if (!shared_->open(std::move(x), order, so, err)) return nullptr;
    std::fprintf(stderr, "[host] QFN's experts come from the shared store: %s\n", shared_->note().c_str());
    return shared_.get();
}

void ExpertHost::after_load(const std::function<int64_t(size_t)>& loan_first, std::function<int64_t(const strata::core::ExpertCache*)> loan_now) {
    cards_.clear();
    if (!st_.host_vmm) return trim_ram();
    const size_t n = 1 + st_.stages.size();
    const char* why = st_.d_res == nullptr || st_.host_res.empty() ? "there is no residency table" : nullptr;
    for (size_t k = 0; why == nullptr && k < n; ++k) {
        strata::core::ExpertCache& xc = k == 0 ? *st_.xcache : st_.stages[k - 1]->cache;
        if (xc.vmm_range() == nullptr || xc.segmented()) why = "an expert cache is not in VMM";
    }
    if (why != nullptr) {
        std::fprintf(stderr, "[host] QFN's expert caches do not give way: %s\n", why);
        return trim_ram();
    }
    for (size_t k = 0; k < n; ++k) {
        GpuStage* gs = k == 0 ? nullptr : st_.stages[k - 1].get();
        auto c = std::make_unique<Card>();
        c->cache = gs ? &gs->cache : &*st_.xcache;
        c->dev = gs ? gs->dev : st_.primary_device;
        c->lb = gs ? gs->lb : 0;
        c->le = gs ? gs->le : st_.stages.empty() ? st_.g->n_layers : st_.split_at[0];
        c->dres = gs ? gs->d_res : st_.d_res;
        if (gs) c->prof = gs->profile;
        else
            for (const auto& pr : st_.profile)
                if (pr.first >= c->lb && pr.first < c->le) c->prof.push_back(pr);
        c->top = c->cache->slots();
        if (const int64_t first = loan_first ? loan_first(k) : -1; first >= 0) c->top = std::min(c->top, first);
        c->lo = c->top;
        Card* p = c.get();
        strata::program::VramPlumbing pl;
        pl.chunk_give = [](int, strata::core::VmmChunk h) { strata::core::vmm_chunk_free(h); };   // (to the driver: the host allocates there)
        pl.chunk_take = [p](int dev, int64_t want) {
            std::vector<strata::core::VmmChunk> got;
            for (int64_t i = 0; i < want; ++i) {
                const strata::core::VmmChunk h = strata::core::vmm_chunk_new(dev);
                if (h == 0) break;
                got.push_back(h);
            }
            p->taken = (int64_t) got.size();
            return got;
        };
        pl.evicted = [this](int64_t l, int64_t e) { st_.srcp->prefetch(l, e); };
        pl.blob_stable = [this](int64_t l, int64_t e) { return st_.srcp->blob_stable(l, e); };
        pl.mark_reads = [this] { return st_.srcp->mark_reads_async(); };
        pl.residency_uploaded = [this, p] { return upload(*p); };
        pl.synced = [] { return strata::core::device_sync() == cudaSuccess; };
        pl.blob_bytes = [](int64_t l) { return (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(l); };
        pl.loan_lo = [p, loan_now] { return loan_now ? loan_now(p->cache) : p->top; };   // (a hotter expert never moves into a loan)
        c->ev = std::make_unique<strata::program::ExpertVramEvictable>(*c->cache, c->dev, 0, st_.g->n_expert, c->lb, c->le, &st_.host_res,
                                                                       &st_.drive->d.usage, &c->prof, std::move(pl), &c->lo, &c->top,
                                                                       "host CUDA" + std::to_string(c->dev));
        std::fprintf(stderr, "[host] QFN's expert cache on CUDA%d (%lld slots) gives the conversations its room below slot %lld when they need it\n",
                     c->dev, (long long) c->cache->slots(), (long long) c->top);
        cards_.push_back(std::move(c));
    }
    trim_ram();
}

// The RAM of a store that does not hold every expert: what no card holds and what the prompt path borrows, as
// saguaro-qfn's complement; the copies of what stays on the cards go back.
void ExpertHost::trim_ram() {
    if (!shared_) return;
    if (!shared_->whole()) {
        const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
        int64_t need = lay.n_layers * lay.n_expert;
        for (size_t k = 0; k <= st_.stages.size(); ++k) {
            const strata::core::ExpertCache& xc = k == 0 ? *st_.xcache : st_.stages[k - 1]->cache;
            need -= std::min(xc.resident(), k < cards_.size() ? cards_[k]->top : xc.resident());
        }
        const uint64_t held = shared_->resident_ram_bytes(), keep = (uint64_t) std::max<int64_t>(0, need) * (uint64_t) lay.max_blob;
        if (held > keep && shared_->relieve_ram(held - keep) > 0)
            std::fprintf(stderr, "[host] QFN's experts in RAM: %.2f GiB, those no card holds and those the prompt path borrows (%.2f GiB registered)\n",
                         (double) shared_->resident_ram_bytes() / 1073741824.0, (double) shared_->store().ram().pinned_bytes() / 1073741824.0);
    }
    refill_ = std::make_unique<experts::RamRefill>(shared_->store(), shared_->resident_ram_bytes(), experts::RefillPace{}, [this](uint64_t got, const std::string& why) {
        ram_moves_ += got > 0;
        std::fprintf(stderr, "[host] QFN's expert RAM tier took %.2f GiB back%s%s\n", (double) got / 1073741824.0, why.empty() ? "" : ", then: ", why.c_str());
    });
}

ExpertHost::Card* ExpertHost::card(int dev) {
    for (auto& c : cards_)
        if (c->dev == dev) return c.get();
    return nullptr;
}

int64_t ExpertHost::loan_floor(const strata::core::ExpertCache* xc) const {
    for (const auto& c : cards_)
        if (c->cache == xc) return c->top;
    return 0;
}

// The residency rows of a card's layers to its own table (generate.cpp's give_upload).
bool ExpertHost::upload(const Card& c) {
    const size_t a = (size_t) c.lb * (size_t) st_.g->n_expert, n = (size_t) (c.le - c.lb) * (size_t) st_.g->n_expert;
    if (cudaMemcpy(c.dres + a, st_.host_res.data() + a, n * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaStreamSynchronize(nullptr) == cudaSuccess)
        return true;
    std::fprintf(stderr, "[host] QFN: the residency table's upload failed on CUDA%d: %s\n", c.dev, cudaGetErrorString(cudaGetLastError()));
    return false;
}

uint64_t ExpertHost::give_way(int dev, uint64_t bytes) {
    Card* c = card(dev);
    if (c == nullptr || bytes == 0) return 0;
    const OnDevice on(c->dev);
    const uint64_t G = c->cache->vmm_range()->granularity();
    return G == 0 ? 0 : (uint64_t) std::max<int64_t>(0, c->ev->give_chunks((int64_t) ((bytes + G - 1) / G), nullptr, 0)) * G;
}

uint64_t ExpertHost::take_back(int dev, uint64_t bytes) {
    Card* c = card(dev);
    if (c == nullptr || c->lo >= c->top) return 0;
    const OnDevice on(c->dev);
    const uint64_t G = c->cache->vmm_range()->granularity();
    if (G == 0 || bytes < G) return 0;
    c->taken = 0;
    (void) c->ev->take_back_chunks((int64_t) (bytes / G));
    return (uint64_t) c->taken * G;
}

uint64_t ExpertHost::give_ram(uint64_t bytes) {
    if (!shared_) return 0;
    if (refill_) refill_->giving();
    const uint64_t got = shared_->relieve_ram(bytes);
    ram_moves_ += got > 0;
    if (got > 0)
        std::fprintf(stderr, "[host] QFN's expert RAM tier gave %.2f GiB back for the conversations, %.2f GiB left\n", (double) got / 1073741824.0,
                     (double) shared_->resident_ram_bytes() / 1073741824.0);
    return got;
}

void ExpertHost::quiet() {
    if (!refill_ || plan_.book == nullptr) return;
    const uint64_t have = plan_.book->expert_room(), keep = 4ull << 30;
    if (have != ~uint64_t{0} && have > keep) (void) refill_->quiet(shared_->resident_ram_bytes(), have - keep);
}

int64_t ExpertHost::ram_held() const { return shared_ ? (int64_t) shared_->resident_ram_bytes() : -1; }

void ExpertHost::swapped(int32_t layer, int32_t in, int32_t out) {
    if (!shared_ || shared_->whole()) return;
    shared_->swapped(layer, in, out);
    ++ram_moves_;
}

}  // namespace saguaro::model::qfn
