// models/ds4/register.cpp - the DS4 family's registration: register_ds4(), the explicit call the model host's entry
// makes (app/model_host/main.cpp, as for the other families). describe_host() needs no engine, so every build plans;
// a build without the engine's objects (SAGUARO_HOST_DS4 unset) refuses to bind by name. maya-ds4 compiles the engine
// form too, so the seat is built wherever the engine is; its own path never calls it.
#include "ds4/ds4_model_host.hpp"
#include "ds4/ds4_pack.hpp"

#if defined(SAGUARO_HOST_DS4)
#include "ds4/ds4_runtime.hpp"
#endif

namespace saguaro::model::ds4 {

#if !defined(SAGUARO_HOST_DS4)
namespace {
class Refusing final : public Model {
public:
    Status bind(const BindInput&) override { return Status::fail(kWhy); }
    Status prefill(const SeqView&, std::span<const int32_t>, ReadCtx&) override { return Status::fail(kWhy); }
    Status decode(const Step&, StepOut&) override { return Status::fail(kWhy); }

private:
    static constexpr const char* kWhy =
        "ds4: this saguaro-model is built without the DeepSeek-V4.1 engine (cmake -DSAGUARO_HOST_DS4=ON); "
        "saguaro-ds4 serves it";
};
}  // namespace
#endif

std::unique_ptr<Model> make_model(const ModelConfig& cfg) {
#if defined(SAGUARO_HOST_DS4)
    return std::make_unique<Ds4Model>(cfg);
#else
    (void) cfg;
    return std::make_unique<Refusing>();
#endif
}

void register_ds4() { register_family("ds4", &describe_host, &make_model); }

}  // namespace saguaro::model::ds4
