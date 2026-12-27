// models/glm/glm_model.hpp - the GLM-5.3-Flash family's Model on the shared host: today's engine
// (maya::core::Glm5Model) with the conversations' state in the host's memory (src/core/glm_host.cu). Served: a text
// read, a step of one token a row (all rows together, a lane a card: the next group starts while later cards still work
// on the one before), the expert pool giving way. Refused by name: verify windows, pictures, EXL3 packs. docs/design/GLM-ON-HOST.md has the rest, in order.
#pragma once

#include "saguaro/model/model.hpp"

#include <memory>
#include <span>

namespace saguaro::model::glm {

class GlmModel final : public Model {
public:
    explicit GlmModel(const ModelConfig& cfg);
    ~GlmModel() override;
    Status bind(const BindInput& in) override;
    Status prefill(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) override;
    Status decode(const Step& step, StepOut& out) override;
    int lanes() const override;
    Status begin(int lane, const Step& step, StepOut& out) override;
    bool landed(int lane) override;
    Status finish(int lane) override;
    int64_t expert_ram_held() const override;
    uint64_t give_way(int dev, uint64_t bytes) override;
    uint64_t take_back(int dev, uint64_t bytes) override;
    int read_chunk() const override;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

std::unique_ptr<Model> make_model(const ModelConfig& cfg);
// the registry entry, called once by the binary that serves it (app/model_host/main.cpp)
void register_glm();

}  // namespace saguaro::model::glm
