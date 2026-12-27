// models/ds4/ds4_runtime.hpp - the DS4 family's Model on the model host: today's engine (src/ds4, its kernels, its
// experts between VRAM, RAM and the CPU lane) with the conversations' state in the host's regions
// (maya::ds4::Options::host_state). Every call attaches its rows' regions to an engine conversation, so the engine
// keeps nothing of a conversation between calls. Served so far: one card, one token a row a step, no drafter, no
// pictures; everything else is refused by name (docs/design/DS4-ON-HOST.md has the units left).
#pragma once

#include "saguaro/model/model.hpp"

#include <memory>
#include <span>

namespace saguaro::model::ds4 {

class Ds4Model final : public Model {
public:
    explicit Ds4Model(const ModelConfig& cfg);
    ~Ds4Model() override;
    Ds4Model(const Ds4Model&) = delete;
    Ds4Model& operator=(const Ds4Model&) = delete;

    Status bind(const BindInput& in) override;
    Status prefill(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) override;
    Status decode(const Step& step, StepOut& out) override;
    int read_chunk() const override;
    uint64_t give_way(int dev, uint64_t bytes) override;
    uint64_t take_back(int dev, uint64_t bytes) override;
    int64_t expert_ram_held() const override;   // (what the load copied: none when they did not all fit)
    void set_stop_flag(const std::atomic<bool>* flag) override;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace saguaro::model::ds4
