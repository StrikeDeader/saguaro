// models/ling/register.cpp - the Ling family in the registry.
#include "ling/ling_model.hpp"
#include "ling/ling_spec.hpp"

namespace saguaro::model::ling {

#if !defined(LING_HOST_ENGINE)
namespace {
class NoEngine final : public Model {
public:
    Status bind(const BindInput&) override { return refuse(); }
    Status prefill(const SeqView&, std::span<const int32_t>, ReadCtx&) override { return refuse(); }
    Status decode(const Step&, StepOut&) override { return refuse(); }

private:
    static Status refuse() { return Status::fail("ling: this build has no Ling engine (it needs an NVIDIA or AMD build)"); }
};
}  // namespace

std::unique_ptr<Model> make_model(const ModelConfig&) { return std::make_unique<NoEngine>(); }
#endif

void register_ling() { register_family(kFamily, &describe_config, &make_model); }

}  // namespace saguaro::model::ling
