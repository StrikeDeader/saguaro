// models/hy4/hy4_family.hpp - Hy4-Flash behind the model host's interface, over today's engine (src/hy4): the host's
// Store owns the conversations, every call points the engine at one (hy4::Model::bind_state).
#pragma once

#include "saguaro/model/model.hpp"

#include <memory>
#include <span>

namespace saguaro::model::hy4fam {

void register_hy4();
ModelSpec describe_config(const ModelConfig& cfg);

class Hy4Family final : public Model {
public:
    explicit Hy4Family(const ModelConfig& cfg);
    ~Hy4Family() override;

    Status bind(const BindInput& in) override;
    Status prefill(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) override;
    Status decode(const Step& step, StepOut& out) override;
    int read_chunk() const override;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace saguaro::model::hy4fam
