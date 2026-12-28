// models/ik2/ik2_experts.hpp - the routed experts in host memory for a card that does not hold them all: runtime/experts'
// RAM store with the layout the engine's GPU fetch reads (a layer's experts one after another at one stride). No device:
// the engine registers the layers with the driver itself.
#pragma once

#include "saguaro/experts/tiered_source.hpp"
#include "saguaro/model/model.hpp"
#include "saguaro/platform/host_ram.hpp"
#include "src/ik2/ik2_host.hpp"

#include "ik2_spec.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace saguaro::model::ik2 {

// Every layer's experts by file, offset and stride, in the slot's order: gate, up, down (gate_up is one tensor, an
// expert's gate rows then its up rows).
bool expert_layout(const std::string& pack, const Geometry& g, experts::ExpertLayout& out, std::string& err);

class HostExperts {
public:
    // Whether they fit in the RAM there is, before anything is read or allocated; false + err with both figures.
    // `available` null: the machine's own reading (`paths`: a test's files), and where that is unknown kUnknownHostRam.
    static bool fits(const experts::ExpertLayout& x, std::string& err, const std::function<uint64_t()>& available,
                     const maya::platform::RamProbePaths& paths = {});
    // All of them read into RAM, or false + err (not enough free RAM: said with both figures).
    // A failure leaves nothing held.
    // `available`: the RAM that may still be taken, bytes (null: the machine's own reading). `ledger`: the host's (may be null).
    bool open(const std::string& pack, const Geometry& g, std::string& err, std::function<uint64_t()> available = nullptr,
              mem::Ledger* ledger = nullptr);
    const std::vector<::ik2::host::HostLayer>& layers() const { return layers_; }
    const experts::ExpertLayout& layout() const { return src_->layout(); }

private:
    bool take(experts::ExpertLayout x, std::string& err, std::function<uint64_t()> available, mem::Ledger* ledger);
    std::unique_ptr<experts::OsHostMem> mem_;   // before src_: the store gives its memory back through it
    std::unique_ptr<experts::TieredSource> src_;
    std::vector<::ik2::host::HostLayer> layers_;
};

}  // namespace saguaro::model::ik2
