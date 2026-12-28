// models/qfn/qfn_shared_experts.cpp - see qfn_shared_experts.hpp.
#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/core/pin_budget.hpp"
#include "qfn_faults.hpp"
#include "qfn_shared_experts.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <map>

namespace saguaro::model::qfn {

bool shared_layout(const strata::kernels::cpu::ExpertLayout& lay, const std::string& gguf, experts::ExpertLayout& out,
                   std::string& err) {
    out = {};
    if (!lay.native || gguf.empty() || lay.gguf_off.size() != (size_t) (3 * lay.n_layers) ||
        lay.fmt.size() != (size_t) lay.n_layers) {
        err = "the pack does not say where its experts are in the GGUF files";
        return false;
    }
    const size_t cut = gguf.find_last_of("/\\");
    const std::string dir = cut == std::string::npos ? std::string() : gguf.substr(0, cut + 1);
    std::map<std::string, int> index;
    out.n_expert = lay.n_expert;
    for (int64_t l = 0; l < lay.n_layers; ++l) {
        const auto& fm = lay.fmt[(size_t) l];
        // the blob: the gate's rows, the up's at up_off, the down's at down_off (FileExpertSource's `per`)
        const uint64_t up = (uint64_t) fm.up_off, down = (uint64_t) fm.down_off;
        if (down != 2 * up || lay.bytes[(size_t) l] <= down) {
            err = "layer " + std::to_string(l) + "'s experts have room between their tensors";
            return false;
        }
        const uint64_t per[3] = {up, up, lay.bytes[(size_t) l] - down};
        std::vector<experts::ExpertPart> parts;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * l + r);
            const std::string path = lay.gguf_file.size() > i && !lay.gguf_file[i].empty() ? dir + lay.gguf_file[i] : gguf;
            const auto [it, fresh] = index.try_emplace(path, (int) out.files.size());
            if (fresh) out.files.push_back(path);
            parts.push_back({it->second, lay.gguf_off[i], per[r], per[r]});
        }
        out.layers.push_back(std::move(parts));
    }
    return true;
}

class SharedExperts::Pins final : public mem::Backend {
public:
    mem::BackendError register_host(void* p, size_t bytes) override {
        if (strata::core::pin_register(p, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
            (void) cudaGetLastError();
            return mem::BackendError::unsupported;
        }
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            d = nullptr;
        }
        at_[(const uint8_t*) p] = {bytes, (const uint8_t*) d};
        return mem::BackendError::ok;
    }
    mem::BackendError unregister_host(void* p) override {
        at_.erase((const uint8_t*) p);
        return strata::mem_route::routed_cudaHostUnregister(p) == cudaSuccess ? mem::BackendError::ok : mem::BackendError::unsupported;
    }
    mem::BackendError alloc_device(int, size_t, void**) override { return mem::BackendError::unsupported; }
    mem::BackendError free_device(void*) override { return mem::BackendError::unsupported; }
    mem::BackendError alloc_host(size_t, bool, void**) override { return mem::BackendError::unsupported; }
    mem::BackendError free_host(void*) override { return mem::BackendError::unsupported; }
    mem::BackendError mem_get_info(int, size_t*, size_t*) override { return mem::BackendError::unsupported; }
    const char* name() const override { return "qfn-pins"; }

    // The cards' address of pinned bytes (the pins do not move after open()).
    const uint8_t* device(const uint8_t* p, uint64_t bytes) const {
        auto it = at_.upper_bound(p);
        if (it == at_.begin()) return nullptr;
        --it;
        const uint64_t off = (uint64_t) (p - it->first);
        return it->second.second != nullptr && off + bytes <= it->second.first ? it->second.second + off : nullptr;
    }

private:
    std::map<const uint8_t*, std::pair<uint64_t, const uint8_t*>> at_;
};

SharedExperts::SharedExperts() = default;

SharedExperts::~SharedExperts() {
    if (src_ != nullptr)
        for (const int32_t s : held_) src_->files().unuse(s);
}

bool SharedExperts::open(experts::ExpertLayout layout, const std::vector<Pair>& ranked, const SharedExpertOptions& o,
                         std::string& err) {
    const mem::HostBook* book = o.book;
    auto available = [book, granted = o.granted]() -> uint64_t {
        if (book != nullptr && book->free) return granted ? book->free() : book->expert_room();
        strata::core::detail::HostMemory hm;
        return strata::core::detail::host_available_memory(hm) ? std::min(hm.available, hm.commit) : ~uint64_t{0};
    };
    pins_ = std::make_unique<Pins>();
    mem_ = std::make_unique<experts::OsHostMem>(pins_.get(), nullptr, available);   // (the host books what Model::expert_ram_held says)
    src_ = std::make_unique<experts::TieredSource>(std::move(layout), *mem_);
    const experts::ExpertLayout& x = src_->layout();
    uint64_t all = 0;
    for (int64_t l = 0; l < x.n_layers(); ++l)
        all += (x.blob_bytes(l) + experts::kPage - 1) / experts::kPage * experts::kPage * (uint64_t) x.n_expert;
    const uint64_t have = available(), room = have > o.headroom ? have - o.headroom : 0;
    experts::RamOptions ro;
    ro.budget = std::min({all, o.ram_bytes, room});
    ro.layer_node = o.layer_node;
    ro.threads = 6;   // (the arena's)
    const bool all_fit = ro.budget >= all;
    experts::FileOptions fo;
    fo.cache_bytes = drive_cache_bytes(o.file_bytes, experts::file_slot_bytes(x), all_fit);
    if (!all_fit) ro.budget = ro.budget > fo.cache_bytes ? ro.budget - fo.cache_bytes : 0;
    fo.pin = !all_fit;
    // as saguaro-qfn: what the store leaves on the drive is read through the page cache while the machine's free RAM holds it
    // (the reserve with it: the system takes those pages back whenever it needs them)
    strata::core::detail::HostMemory now;
    const uint64_t rest = all - ro.budget, take = ro.budget + fo.cache_bytes,
                   left = strata::core::detail::host_available_memory(now) && now.available > take ? now.available - take : 0;
    const char* pages = std::getenv("SAGUARO_HOST_EXPERT_PAGES");
    fo.keep_pages = (pages == nullptr || *pages == 0 || std::atoi(pages) != 0) && !all_fit && rest <= left;
    if (fo.keep_pages) fo.threads = 8;
    ro.pin_bytes = all_fit ? ro.budget : std::min(o.pin_bytes, ro.budget);
    if (!src_->open(ranked, fo, ro, err)) return false;
    whole_ = src_->ram().count() == x.n_layers() * x.n_expert;
    hold_ = (size_t) src_->files().slots() / 2;
    pcie_.assign((size_t) x.n_layers(), 0);
    for (int64_t l = 0; l < x.n_layers(); ++l)
        for (int64_t e = 0; e < x.n_expert && pcie_[(size_t) l] == 0; ++e) pcie_[(size_t) l] = device_alias(l, e) != nullptr;
    char line[256];
    std::snprintf(line, sizeof line, "%lld of %lld experts in RAM (%.2f GiB, %.2f GiB of it read by the card directly), ",
                  (long long) src_->ram().count(), (long long) (x.n_layers() * x.n_expert), src_->ram().bytes() / 1073741824.0,
                  src_->ram().pinned_bytes() / 1073741824.0);
    note_ = line;
    note_ += whole_ ? "none on the drive"
                    : "the rest on the drive behind a cache of " + std::to_string(src_->files().bytes() >> 20) + " MiB" + (fo.keep_pages ? " and the page cache (SAGUARO_HOST_EXPERT_PAGES=0: off)" : "");
    if (!src_->ram().note().empty()) note_ += "; " + src_->ram().note();
    return true;
}

void SharedExperts::swapped(int32_t layer, int32_t in, int32_t out) {
    if (whole_) return;
    if (src_->tier(layer, in) != experts::Tier::Ram || src_->tier(layer, out) == experts::Tier::Ram) return;
    std::string err;
    (void) src_->ram().replace({layer, in}, {layer, out}, nullptr, err);   // (refused: both stay readable, from the drive)
}

const uint8_t* SharedExperts::blob(int64_t layer, int64_t expert) {
    if (!src_->layout().holds(layer, expert)) return nullptr;
    reads_.fetch_add(1, std::memory_order_relaxed);
    if (const uint8_t* p = src_->ram().find(layer, expert)) return p;
    experts::FileTier& f = src_->files();
    std::string err;
    int32_t slot;
    {
        std::lock_guard<std::mutex> lk(mu_);
        slot = f.use(layer, expert, err);
        if (slot >= 0) {
            held_.push_back(slot);
            while (held_.size() > std::max<size_t>(hold_, 1)) {
                f.unuse(held_.front());
                held_.pop_front();
            }
        }
    }
    if (slot < 0 || !f.wait_any({slot}) || f.state(slot) != experts::FileTier::State::ready) {
        std::fprintf(stderr, "[host] expert %lld of layer %lld could not be read: %s\n", (long long) expert, (long long) layer,
                     (slot >= 0 ? f.why(slot) : err).c_str());
        return nullptr;
    }
    return f.data(slot);
}

bool SharedExperts::pinned(int64_t layer, int64_t expert) const {
    bool pin = false;
    return src_->layout().holds(layer, expert) && src_->ram().find(layer, expert, &pin) != nullptr && pin;
}

const uint8_t* SharedExperts::device_alias(int64_t layer, int64_t expert) const {
    bool pin = false;
    const uint8_t* p = src_->layout().holds(layer, expert) ? src_->ram().find(layer, expert, &pin) : nullptr;
    return p != nullptr && pin ? pins_->device(p, src_->layout().blob_bytes(layer)) : nullptr;
}

void SharedExperts::prefetch(int64_t layer, int64_t expert) { prefetch(layer, &expert, 1); }

void SharedExperts::prefetch(int64_t layer, const int64_t* experts, int64_t n) {
    if (whole_ && src_->can_give() == 0) return;
    std::vector<int32_t> e(experts, experts + n);
    src_->prefetch(layer, e.data(), n);
}

bool SharedExperts::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    const int32_t l = (int32_t) layer, e = (int32_t) expert;
    return copy_blobs(&l, &e, &dst, 1);
}

bool SharedExperts::copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) {
    std::string err;
    if (src_->copy_many(layers, experts, dst, n, err)) return true;
    std::fprintf(stderr, "[host] experts could not be read: %s\n", err.c_str());
    return false;
}

}  // namespace saguaro::model::qfn
