// models/glimmer/glm_model.hpp - the Muse Glimmer family's Model (ref/ARCH-saguaro.md 3; PLAN-glimmer
// GL1.1): bind / prefill / decode over the GL0 kernel libraries, the state parts the declaration names
// (glm_spec.hpp), and drafter() for the DFlash-2 drafter (GL0.7's library).
//
// The contract (include/saguaro/model/model.hpp):
//   * bind() loads the pack (GL0.2's loader: the model, the drafter beside it, the mmproj's size check),
//     uploads the weights the kernels read into the backend's pointer space (device memory on CUDA / HIP,
//     the mapping itself on the CPU backend; the embedding stays in host RAM, dequantised per token) and
//     binds the drafter.  GL1.2: the placement (glm_place.hpp - one card, layer split, TP, TP x stages,
//     the CPU slice) decides which card holds which share; with the planner's verdict the workspace and
//     the TP slots are sized at bind for the planned rows (no growth on the decode path), and a step's
//     ScratchView, when it is large enough, is the one-card workspace.
//   * The model holds NO conversation state.  Every call reads and writes the conversation's parts
//     through SeqView::kv - kv_global, kv_local and (with a drafter) drafter_kv, at the layouts
//     glm_spec.hpp names - and every position is the call's (SeqView::pos), so the runtime saves, parks
//     and restores a conversation by copying the parts' bytes.
//   * prefill() reads a chunk in sub-batches of at most 16 positions (the ring's slack: a sub-batch's
//     appends never overwrite a position its own rows still read) as rows of the same shared step decode
//     runs, so a read and a decode are one code path; the chunk's last position's logits land in
//     ReadCtx::logits.  GL0.3b's prefill tiles replace the sub-batches for long reads.
//   * decode() is THE shared step (SCHED-1): N rows x (1 + d) cells, every cell one slot of one layer
//     walk, cell c of row r at rows[r].pos + c; the head writes every cell into StepOut::logits.
//   * drafter(): the DFlash-2 drafter when the pack carries one and the config wants it.  The trunk's
//     calls hand every position's taps (the residual entering each target layer) to the drafter's ring
//     in the same call, so propose() reads only the conversation's drafter_kv part.
//   * The activation path follows the weights, as ref.py's mm() does: an F32 pack runs the f32 path with
//     F32 K/V (the tiny goldens' pure-math path), a quantised pack the q8_1 path (Q4 step 1) with the
//     FP16 rings and the trained INT4-g32 global K/V (Q3).
#pragma once

#include "saguaro/model/model.hpp"

#include "glm_spec.hpp"

#include <atomic>
#include <memory>
#include <span>
#include <vector>

namespace saguaro::model::glimmer {

class GlimmerModel final : public saguaro::model::Model {
public:
    // kv: a K/V format setting over the activation path's default (glm_spec.hpp's KvOverride; the
    // registry's factory takes the default until ModelConfig carries the family's settings).
    // placement (GL1.2): the family's placement (glm_place.hpp) - the cards, the TP cuts, the CPU slice.
    // Null: bind() places from BindInput::exec (exec::choose's plan) when given, else one card
    // (cfg.devices[0], or 0).
    explicit GlimmerModel(const saguaro::model::ModelConfig& cfg, const KvOverride& kv = {},
                          const GlmPlacement* placement = nullptr);
    ~GlimmerModel() override;
    GlimmerModel(const GlimmerModel&) = delete;
    GlimmerModel& operator=(const GlimmerModel&) = delete;

    saguaro::model::Status bind(const saguaro::model::Model::BindInput& in) override;
    saguaro::model::Status prefill(const saguaro::model::SeqView& row, std::span<const int32_t> chunk,
                                   saguaro::model::ReadCtx& ctx) override;
    // The wide read beside the stage route's steps: it stands back between two layers while a step is in the same stage.
    bool reads_beside() const override;
    saguaro::model::Status read_begin(const saguaro::model::SeqView& row, std::span<const int32_t> chunk,
                                      saguaro::model::ReadCtx& ctx) override;
    bool read_landed() override;
    int64_t progress() const override;
    saguaro::model::Status read_finish() override;
    saguaro::model::Status decode(const saguaro::model::Step& step, saguaro::model::StepOut& out) override;
    // A lane a stage (the stage route): begin() enqueues the step on every stage's cards, finish() waits for its head.
    int lanes() const override;
    void warm(std::span<const saguaro::model::StepShape> shapes) override;
    saguaro::model::Status reserve(const saguaro::model::StepShape& largest) override;
    saguaro::model::Status begin(int lane, const saguaro::model::Step& step, saguaro::model::StepOut& out) override;
    bool landed(int lane) override;
    saguaro::model::Status finish(int lane) override;
    saguaro::model::spec::ModelDrafter* drafter() override;
    int read_chunk() const override;
    void set_stop_flag(const std::atomic<bool>* flag) override;
    uint64_t give_way(int dev, uint64_t bytes) override;
    uint64_t take_back(int dev, uint64_t bytes) override;
    /// The steps of this process whose recorded route failed, so that the direct walk ran them: right answers, slowly.
    static int64_t fallen_steps();
    // The family's vision tower (gl-pictures-141 step 1): GlimmerTower over the external vision program
    // (glm_tower.hpp), loaded at bind when the config names an mmproj; null otherwise (the vision fact off).
    vision::Tower* tower() override;

    // The family's declaration over the bound pack and placement (the empty spec before a successful bind):
    // the parts per member (describe_placed), the scratch the model carves from a step's ScratchView.
    const saguaro::model::ModelSpec& spec() const;
    // The bound placement (GL1.2) and the bytes each member's card holds (weights + comm slots + the
    // owned workspace), for the planner's per-card lines and the tests.
    const GlmPlacement& placement() const;
    std::vector<uint64_t> member_bytes() const;
    // The CPU slice's last call (GL0.8's stats: the planner reads ms to pick the share).
    double cpu_slice_ms() const;

private:
    friend std::vector<GlmMemberBytes> bind_bytes(const saguaro::model::ModelConfig&, ::glimmer::loader::Pack,
                                                  const GlmPlacement&, int*);
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// register.cpp: the family's describe() over a config (total), its factory, and the registration
// ("glimmer" in saguaro::model's family registry) - called once by the binary that serves the family.
saguaro::model::ModelSpec describe_config(const saguaro::model::ModelConfig& cfg);
std::unique_ptr<saguaro::model::Model> make_model(const saguaro::model::ModelConfig& cfg);
void register_glimmer();

}  // namespace saguaro::model::glimmer
