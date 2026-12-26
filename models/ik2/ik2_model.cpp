// models/ik2/ik2_model.cpp - see ik2_model.hpp. A build without the engine (no CUDA or HIP) declares and plans; bind()
// refuses there.
#include "ik2/ik2_model.hpp"

#include <algorithm>

namespace saguaro::model::ik2 {

Ik2Model::Ik2Model(const ModelConfig& cfg) : cfg_(cfg) {
    try {
        if (read_geometry(cfg.pack, geo_, why_)) why_ = layout_of(cfg, geo_, tp_), ctx_ = context_of(cfg, geo_);
    } catch (const std::exception& e) {
        why_ = std::string("reading ") + cfg.pack + ": " + e.what();
    }
}

Status Ik2Model::bind(const BindInput&) {
    if (!why_.empty()) return Status::fail("ik2: " + why_);
    if (bound_) return {};
    if (cfg_.parallel > 1) return Status::fail("ik2: one chat at a time on the host path so far - start with --parallel 1");
#ifdef IK2_MODEL_ENGINE
    ::ik2::host::Config c;
    c.model = cfg_.pack, c.ctx = (int) ctx_, c.chunk = kChunk, c.tp = tp_;
    std::string err;
    const ModelSpec s = describe(geo_, cfg_);
    c.keep = (size_t) host_keep(s, 0, ctx_);
    if (tp_ == 1) {
        if (!cfg_.cache_slots.empty() && cfg_.cache_slots[0] >= 0 && s.placement && !s.placement->devices.empty())
            c.cache_gb = (double) cfg_.cache_slots[0] * (double) s.placement->devices[0].cache_slot_bytes / 1073741824.0;
        c.experts = [this](std::vector<::ik2::host::HostLayer>& out, std::string& why) {
            if (!experts_.open(cfg_.pack, geo_, why)) return false;
            out = experts_.layers();
            return true;
        };
    }
    if (!::ik2::host::load(c, err)) return Status::fail("ik2: " + err);
    bound_ = true;
    return {};
#else
    return Status::fail("ik2: this build has no Inkling 2 kernels (it needs CUDA or HIP; the Metal engine is a later unit)");
#endif
}

Status Ik2Model::run(const SeqView& row, std::span<const int32_t> tokens, sample::LogitsWindow* w,
                     const std::atomic<bool>* stop) {
    if (!bound_) return Status::fail("ik2: not bound");
    if (tokens.empty() || row.pos < 0) return Status::fail("ik2: a call without tokens or at a negative position");
    for (int32_t t : tokens)
        if (t < 0 || t >= geo_.c.n_vocab) return Status::fail("ik2: token " + std::to_string(t) + " is outside the vocabulary");
    if (w && (!w->rows || w->n_rows < 1 || w->vocab != geo_.c.n_vocab)) return Status::fail("ik2: the logits window does not fit the vocabulary");
    std::string err;
    const auto st = visit_states(geo_, tp_, ctx_, row.kv, row.pos + (int64_t) tokens.size(), err);
    if (st.empty()) return Status::fail(err);
    Status s;
#ifdef IK2_MODEL_ENGINE
    float* to = w ? const_cast<float*>(w->cell_at(0, 0)) : nullptr;
    const int dev = w && w->where == sample::Where::kDevice ? 0 : -1;
    if (!::ik2::host::forward(st, tokens.data(), (int) tokens.size(), row.pos, to, dev, stop, s.done, err))
        return Status::fail("ik2: " + err);
    s.stopped = s.done < (int64_t) tokens.size();
#else
    (void) stop;
#endif
    return s;
}

Status Ik2Model::prefill(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) {
    if (!ctx.pictures.empty()) return Status::fail("ik2: pictures are not on the host path yet");
    return run(row, chunk, ctx.logits, stop_);
}

Status Ik2Model::decode(const Step& step, StepOut& out) {
    if (step.shape.rows != 1 || step.rows.size() != 1) return Status::fail("ik2: a step of several chats is not on the host path yet");
    if (step.shape.width != 1) return Status::fail("ik2: a verify window (drafting) is not on the host path yet");
    return run(step.rows[0], step.tokens.first(std::min<size_t>(1, step.tokens.size())), &out.logits, nullptr);
}

std::unique_ptr<Model> make_model(const ModelConfig& cfg) { return std::make_unique<Ik2Model>(cfg); }
void register_ik2() { register_family(kFamily, &describe_config, &make_model); }

}  // namespace saguaro::model::ik2
