// models/qfn/qfn_model.hpp - the QFN family's Model (ref/ARCH-saguaro.md 3; PLAN-p4-qfn-model-1 part 1;
// the DS4 family's unit-1 shape - models/ds4/ds4_runtime.hpp): QFN's engine behind the plug-in interface.
//
// bind() is behind SAGUARO_QFN_HOST=1 (off by default): then it loads the engine (qfn_host.hpp) and the class serves
// one greedy chat on one card.  Off, bind() refuses by name and the LegacyDriver path (serve/qfn_engine.py) serves QFN
// until the card gates pass (G1 greedy-identical, G4 save -> restart -> restore, G3 speed).
// The class is host-side code (the engine is behind an interface): it builds and is tested on CPU.
#pragma once

#include "saguaro/model/model.hpp"

#include <memory>
#include <span>
#include <string>

namespace saguaro::model::qfn {

struct Geometry;   // models/qfn/qfn_spec.hpp

// The registration (register.cpp; ARCH 3: register_family(name, describe, factory)): describe_config()
// (qfn_spec.hpp - the pack's geometry read, the spec declared) and the factory, in the registry under
// the family's name.  The host's entry (app/model_host/main.cpp) calls register_qfn() once per binary -
// the explicit call the NemoChonk / Glimmer families use (a static library's self-registering object
// is dropped by the linker unless something references it).
saguaro::model::ModelSpec describe_config(const saguaro::model::ModelConfig& cfg);
std::unique_ptr<saguaro::model::Model> make_model(const saguaro::model::ModelConfig& cfg);
void register_qfn();

class QfnModel final : public saguaro::model::Model {
public:
    explicit QfnModel(const saguaro::model::ModelConfig& cfg);
    ~QfnModel() override;
    QfnModel(const QfnModel&) = delete;
    QfnModel& operator=(const QfnModel&) = delete;

    saguaro::model::Status bind(const saguaro::model::Model::BindInput& in) override;
    saguaro::model::Status prefill(const saguaro::model::SeqView& row, std::span<const int32_t> chunk,
                                   saguaro::model::ReadCtx& ctx) override;
    // A read through QFN's prompt path (qfn_read.hpp), beside the steps where the load allows it.
    int read_chunk() const override;
    int64_t lone_read() const override;
    bool backs_whole_read() const override { return true; }
    bool reads_yield() const override { return true; }
    void side_thread() const override;
    bool reads_beside() const override;
    double read_turn_ms() const override;
    saguaro::model::Status read_begin(const saguaro::model::SeqView& row, std::span<const int32_t> chunk,
                                      saguaro::model::ReadCtx& ctx) override;
    bool read_landed() override;
    int reads_together() const override;
    int64_t short_read() const override;
    saguaro::model::Status read_begin(std::span<ReadPart> parts) override;
    bool read_part_over(ReadPart& part) override;
    bool reads_join() const override;
    bool read_join(ReadPart& part) override;
    saguaro::model::Status read_finish() override;
    // The batched step (qfn_step.hpp): begin() to keep(), a lane a stage; decode() is all of it for a step without drafts.
    saguaro::model::Status decode(const saguaro::model::Step& step, saguaro::model::StepOut& out) override;
    std::string bound_layout() const override;
    int lanes() const override;
    bool lanes_keep_chats() const override { return true; }
    saguaro::model::Status reserve(const saguaro::model::StepShape& largest) override;
    saguaro::model::Status begin(int lane, const saguaro::model::Step& step, saguaro::model::StepOut& out) override;
    bool landed(int lane) override;
    saguaro::model::Status finish(int lane) override;
    saguaro::model::Status keep(int lane, std::span<const int> cells) override;
    void settle(uint64_t conv) override;
    bool land() override;
    saguaro::model::spec::ModelDrafter* drafter() override;
    void set_stop_flag(const std::atomic<bool>* flag) override;
    saguaro::model::vision::Tower* tower() override;
    // The expert caches' room for the conversations, and the experts' copies in RAM (qfn_expert_host.hpp).
    uint64_t short_of(int dev, uint64_t bytes) override;
    uint64_t give_way(int dev, uint64_t bytes) override;
    uint64_t take_back(int dev, uint64_t bytes) override;
    uint64_t give_ram(uint64_t bytes) override;
    int64_t expert_ram_held() const override;
    uint64_t expert_cache_held() const override;
    void quiet() override;
    int64_t progress() const override;
    void stalled() override;

    // The family's declaration (the geometry the pack gave; qfn_spec.hpp).
    const Geometry& geometry() const;
    const saguaro::model::ModelSpec& spec() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace saguaro::model::qfn
