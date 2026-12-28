// models/ik2/ik2_experts.cpp - see ik2_experts.hpp.
#include "ik2/ik2_experts.hpp"


#include <algorithm>
#include <cstdio>
#include <map>

namespace saguaro::model::ik2 {

bool expert_layout(const std::string& pack, const Geometry& g, experts::ExpertLayout& out, std::string& err) {
    auto src = artifact::GgufSource::create(pack, err);
    if (!src) return false;
    std::map<std::string, artifact::TensorRef> by;
    for (const artifact::TensorRef& t : src->tensors()) by[t.name] = t;
    out = {};
    out.n_expert = g.c.E;
    std::map<std::string, int> files;
    for (int l = 0; l < g.c.n_layer; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".ffn_";
        const bool fused = by.count(b + "gate_up_exps.weight") != 0;
        std::vector<experts::ExpertPart> parts;
        for (const char* role : fused ? std::vector<const char*>{"gate_up", "down"} : std::vector<const char*>{"gate", "up", "down"}) {
            const auto it = by.find(b + role + "_exps.weight");
            if (it == by.end()) {
                err = "no " + b + role + "_exps.weight";
                return false;
            }
            const artifact::TensorRef& t = it->second;
            const uint64_t bytes = tensor_bytes(t);
            if (!bytes || bytes % (uint64_t) g.c.E) {
                err = t.name + ": not a whole number of bytes an expert";
                return false;
            }
            const auto f = files.emplace(t.file, (int) out.files.size());
            if (f.second) out.files.push_back(t.file);
            const uint64_t one = bytes / (uint64_t) g.c.E;
            parts.push_back({f.first->second, t.offset, one, one});
        }
        out.layers.push_back(parts);
    }
    return true;
}

static uint64_t whole_pages(uint64_t b) { return (b + experts::kPage - 1) / experts::kPage * experts::kPage; }

static uint64_t ram_free() { return maya::platform::host_ram_to_size_from().bytes; }

static uint64_t ram_need(const experts::ExpertLayout& x) {
    uint64_t all = 0;
    for (int64_t l = 0; l < x.n_layers(); ++l) all += whole_pages(x.blob_bytes(l)) * (uint64_t) x.n_expert;
    return all;
}

bool HostExperts::fits(const experts::ExpertLayout& x, std::string& err, const std::function<uint64_t()>& available,
                       const maya::platform::RamProbePaths& paths) {
    maya::platform::HostRamFigure ram{0, true};
    if (available) ram.bytes = available();
    else ram = maya::platform::host_ram_to_size_from(paths);
    const uint64_t all = ram_need(x), have = ram.bytes;
    if (have >= all + kRamHeadroom) return true;
    char m[280];
    std::snprintf(m, sizeof m, "the experts need %.1f GiB of RAM and %.1f GiB for the system, %.1f GiB are %s (experts on "
                  "the drive: a later unit)", all / 1073741824.0, kRamHeadroom / 1073741824.0, have / 1073741824.0,
                  ram.known ? "free" : "assumed: this system's free RAM is unknown");
    err = m;
    return false;
}

bool HostExperts::open(const std::string& pack, const Geometry& g, std::string& err, std::function<uint64_t()> available,
                       mem::Ledger* ledger) {
    layers_.clear();
    src_.reset();
    mem_.reset();
    experts::ExpertLayout x;
    if (!expert_layout(pack, g, x, err) || !fits(x, err, available)) return false;
    if (take(std::move(x), err, std::move(available), ledger)) return true;
    layers_.clear();
    src_.reset();
    mem_.reset();
    return false;
}

bool HostExperts::take(experts::ExpertLayout x, std::string& err, std::function<uint64_t()> available, mem::Ledger* ledger) {
    std::vector<experts::RamStore::Pair> order;   // (layer by layer: the engine finds an expert by its layer's stride)
    for (int32_t l = 0; l < (int32_t) x.n_layers(); ++l)
        for (int32_t e = 0; e < (int32_t) x.n_expert; ++e) order.push_back({l, e});
    if (!available) available = ram_free;
    mem_ = std::make_unique<experts::OsHostMem>(nullptr, ledger, std::move(available));
    src_ = std::make_unique<experts::TieredSource>(std::move(x), *mem_);
    experts::RamOptions ro;
    ro.budget = ram_need(src_->layout());
    experts::FileOptions fo;
    fo.cache_bytes = experts::file_slot_bytes(src_->layout());   // (the least it takes: nothing is read through it here)
    if (!src_->open(order, fo, ro, err)) return false;
    const experts::ExpertLayout& y = src_->layout();
    if (src_->ram().count() != (int64_t) order.size()) {
        err = "the experts in RAM: " + src_->ram().note();
        return false;
    }
    for (int64_t l = 0; l < y.n_layers(); ++l) {
        ::ik2::host::HostLayer h;
        h.base = src_->ram().find(l, 0);
        h.stride = (size_t) whole_pages(y.blob_bytes(l));
        h.bytes = (size_t) y.blob_bytes(l);
        for (int64_t e = 0; e < y.n_expert; ++e)
            if (src_->ram().find(l, e) != h.base + (size_t) e * h.stride) {
                err = "the experts in RAM are not one after another in layer " + std::to_string(l);
                return false;
            }
        layers_.push_back(h);
    }
    return true;
}

}  // namespace saguaro::model::ik2
