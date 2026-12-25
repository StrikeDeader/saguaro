// models/ds4/ds4_runtime.cpp - the DS4 family's Model over today's engine (PLAN-p7-ds4-port-1 unit 1).
// The engine's feed()/step_multi() run unchanged - today's DS4 decode/prefill kernels; the engine's own
// memory is recorded through the Ledger route (src/ds4/ds4_mem_route.hpp) as it loads.
#include "ds4_runtime.hpp"

#include "ds4/ds4_spec.hpp"
#include "ds4_model.hpp"

#include <cstring>
#include <utility>
#include <vector>

namespace saguaro::model::ds4 {

struct Ds4Model::Impl {
    explicit Impl(const saguaro::model::ModelConfig& cfg) : cfg(cfg) {
        std::string err;
        geometry = geometry_from_ds4_txt(cfg.pack, err);
        geometry_err = std::move(err);
        spec = describe(geometry);
        engine = std::make_unique<maya::ds4::Model>();
    }

    saguaro::model::ModelConfig cfg;
    Geometry geometry;
    std::string geometry_err;   // the pack's ds4.txt could not be read (bind() fails on it as the engine does)
    saguaro::model::ModelSpec spec;
    std::unique_ptr<maya::ds4::Model> engine;
    const saguaro::mem::PlanResult* plan = nullptr;   // kept for units 2-3 (nothing reads them yet)
    const saguaro::exec::Plan* exec = nullptr;
};

Ds4Model::Ds4Model(const saguaro::model::ModelConfig& cfg) : p_(std::make_unique<Impl>(cfg)) {}

Ds4Model::~Ds4Model() = default;

saguaro::model::Status Ds4Model::bind(const saguaro::model::Model::BindInput& in) {
    if (!p_->geometry_err.empty()) return saguaro::model::Status::fail(p_->geometry_err);
    maya::ds4::Options o;
    o.pack = p_->cfg.pack;
    if (p_->cfg.max_context > 0)
        o.max_context = p_->cfg.max_context;
    else if (p_->geometry.trained_context > 0)
        o.max_context = p_->geometry.trained_context;   // 0: the engine's own default (32768)
    o.gpus = p_->cfg.devices;
    o.tp = p_->cfg.tp;
    o.seqs = p_->cfg.parallel;
    o.dspark = p_->cfg.drafter;
    o.lookup = p_->cfg.lookup;
    o.vision = p_->cfg.vision;
    std::string err;
    if (!p_->engine->load(o, err)) return saguaro::model::Status::fail(err);
    p_->plan = in.plan;
    p_->exec = in.exec;
    return {};
}

saguaro::model::Status Ds4Model::prefill(const saguaro::model::SeqView& row, std::span<const int32_t> chunk,
                                         saguaro::model::ReadCtx& ctx) {
    if (p_->engine == nullptr) return saguaro::model::Status::fail("ds4: not bound");
    if (chunk.empty()) return saguaro::model::Status::fail("ds4: an empty prefill chunk");
    const int seq = (int) row.conv;
    if (seq < 0 || seq >= p_->engine->seq_count())
        return saguaro::model::Status::fail("ds4: conversation " + std::to_string(row.conv) +
                                            " is not one of the engine's " +
                                            std::to_string(p_->engine->seq_count()));
    p_->engine->seq_bind(seq);
    std::string err;
    // ARCH 3's ReadCtx: the chunk's LAST position's logits into ctx.logits when it is set. The engine
    // leaves them on the head device (feed's logits_rows); logits() copies them to the host. A
    // host-writable window (kHost / kUnified) takes them by copy; a device-resident window needs the
    // device-side plumbing the ReadPipeline (unit 3) owns - refused by name until then, never silently
    // dropped. logits_rows 0 otherwise: the sampling is the runtime's (one sampler, P8).
    const bool want_logits = ctx.logits != nullptr;
    if (want_logits && ctx.logits->where == sample::Where::kDevice)
        return saguaro::model::Status::fail(
            "ds4: a device-resident logits window arrives with the ReadPipeline (unit 3)");
    if (!p_->engine->feed(chunk.data(), (int) chunk.size(), want_logits ? 1 : 0, err))
        return saguaro::model::Status::fail(err);
    if (want_logits) {
        std::vector<float> logits;
        if (!p_->engine->logits(logits))
            return saguaro::model::Status::fail("ds4: the engine's last-position logits could not be read back");
        // The window must be able to hold the copy: a non-null rows pointer with at least one row of at
        // least one cell (cell_at(0, 0) dereferences rows; a malformed window would null-dereference).
        // Latent today - the family is registered but never called and the window is runtime-owned - but
        // unit 3's ReadPipeline drives this path, so the guard lands before it does.
        if (ctx.logits->rows == nullptr || ctx.logits->n_rows < 1 || ctx.logits->width < 1)
            return saguaro::model::Status::fail("ds4: the logits window has no rows to write the last position's logits into");
        const int64_t vocab = ctx.logits->vocab;
        if (vocab <= 0 || logits.size() < (size_t) vocab)
            return saguaro::model::Status::fail("ds4: the engine's logits do not match the window's vocabulary");
        // the window's rows pointer is the runtime's buffer: const in the sampler's type, written by
        // the model (ARCH 3.1). Row 0, cell 0: the chunk's last position.
        std::memcpy(const_cast<float*>(ctx.logits->cell_at(0, 0)), logits.data(), (size_t) vocab * sizeof(float));
    }
    return {};
}

saguaro::model::Status Ds4Model::decode(const saguaro::model::Step& step, saguaro::model::StepOut& out) {
    if (p_->engine == nullptr) return saguaro::model::Status::fail("ds4: not bound");
    if (step.shape.width != 1)
        return saguaro::model::Status::fail(
            "ds4: a verify window (width > 1) arrives with the drafter's registration (units 2-3)");
    const size_t n = step.rows.size();
    if (n == 0 || n > 16)
        return saguaro::model::Status::fail("ds4: a step takes 1 to 16 rows");
    if (step.tokens.size() < n)
        return saguaro::model::Status::fail("ds4: the step's tokens are fewer than its rows");
    std::vector<int> seqs(n);
    for (size_t i = 0; i < n; ++i) {
        const int seq = (int) step.rows[i].conv;
        if (seq < 0 || seq >= p_->engine->seq_count())
            return saguaro::model::Status::fail("ds4: conversation " + std::to_string(step.rows[i].conv) +
                                                " is not one of the engine's " +
                                                std::to_string(p_->engine->seq_count()));
        seqs[i] = seq;
    }
    std::string err;
    if (!p_->engine->step_multi(seqs.data(), step.tokens.data(), (int) n, err))
        return saguaro::model::Status::fail(err);
    // The logits window is the runtime's once the sampler drives it (P8; ARCH 3.1): unit 1 leaves the
    // step's answer default - the engine keeps its logits where today's path keeps them.
    out = saguaro::model::StepOut{};
    return {};
}

const Geometry& Ds4Model::geometry() const { return p_->geometry; }

const saguaro::model::ModelSpec& Ds4Model::spec() const { return p_->spec; }

}  // namespace saguaro::model::ds4