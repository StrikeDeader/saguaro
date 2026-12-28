// models/ik2/ik2_model.cpp - see ik2_model.hpp. A build without the engine (no CUDA or HIP) declares and plans; bind()
// refuses there.
#include "ik2/ik2_model.hpp"

#include "saguaro/mem/host_book.hpp"

#include <algorithm>

namespace saguaro::model::ik2 {

Ik2Model::Ik2Model(const ModelConfig& cfg) : cfg_(cfg) {
    try {
        if (read_geometry(cfg.pack, geo_, why_)) why_ = layout_of(cfg, geo_, tp_), ctx_ = context_of(cfg, geo_);
    } catch (const std::exception& e) {
        why_ = std::string("reading ") + cfg.pack + ": " + e.what();
    }
}

Status Ik2Model::bind([[maybe_unused]] const BindInput& in) {
    if (!why_.empty()) return Status::fail("ik2: " + why_);
    if (bound_) return {};
#ifdef IK2_MODEL_ENGINE
    ::ik2::host::Config c;
    c.model = cfg_.pack, c.ctx = (int) ctx_, c.chunk = kChunk, c.tp = tp_;
    std::string err;
    const ModelSpec s = describe(geo_, cfg_);
    c.keep = (size_t) host_keep(s, 0, ctx_, cfg_.parallel);
    if (!ram_for_experts(cfg_, geo_, s, err)) return Status::fail("ik2: " + err);   // (before the card takes any weights)
    if (tp_ == 1) {
        if (!cfg_.cache_slots.empty() && cfg_.cache_slots[0] >= 0 && s.placement && !s.placement->devices.empty())
            c.cache_gb = (double) cfg_.cache_slots[0] * (double) s.placement->devices[0].cache_slot_bytes / 1073741824.0;
        const uint64_t need = s.placement ? s.placement->expert_ram_bytes : 0;
        c.experts = [this, need, ledger = in.ram ? in.ram->ledger : nullptr](std::vector<::ik2::host::HostLayer>& out, std::string& why) {
            if (cfg_.expert_ram_bytes >= 0 && (uint64_t) cfg_.expert_ram_bytes < need) {   // (nothing here reads the drive)
                why = "the experts past the card need " + std::to_string(need >> 20) + " MiB of RAM, the plan has " +
                      std::to_string(cfg_.expert_ram_bytes >> 20) + " MiB for them";
                return false;
            }
            if (!experts_.open(cfg_.pack, geo_, why, nullptr, ledger)) return false;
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

Status Ik2Model::run(std::span<const SeqView> rows, std::span<const int32_t> tokens, sample::LogitsWindow* w,
                     const std::atomic<bool>* stop) {
    if (!bound_) return Status::fail("ik2: not bound");
    if (rows.empty() || tokens.empty() || tokens.size() % rows.size()) return Status::fail("ik2: a call without tokens for its rows");
    for (int32_t t : tokens)
        if (t < 0 || t >= geo_.c.n_vocab) return Status::fail("ik2: token " + std::to_string(t) + " is outside the vocabulary");
    if (w && (!w->rows || w->n_rows < (int) rows.size() || (rows.size() > 1 && w->width != 1) || w->vocab != geo_.c.n_vocab))
        return Status::fail("ik2: the logits window does not fit the step");
    const size_t n = tokens.size() / rows.size();
    std::vector<std::vector<::ik2::host::VisitState>> st;
    std::string err;
    for (const SeqView& r : rows) {
        if (r.pos < 0) return Status::fail("ik2: a negative position");
        st.push_back(visit_states(geo_, tp_, ctx_, r.kv, r.pos + (int64_t) n, err));
        if (st.back().empty()) return Status::fail(err);
    }
    Status s;
#ifdef IK2_MODEL_ENGINE
    std::vector<::ik2::host::Row> hr;
    for (size_t r = 0; r < rows.size(); ++r) hr.push_back({&st[r], tokens.data() + r * n, (int) n, rows[r].pos});
    const int dev = w && w->where == sample::Where::kDevice ? 0 : -1;
    for (size_t at = 0; at < hr.size(); at += ::ik2::host::kMaxRows) {
        const size_t k = std::min<size_t>(::ik2::host::kMaxRows, hr.size() - at);
        int64_t done = 0;
        if (!::ik2::host::forward({hr.data() + at, k}, w ? const_cast<float*>(w->cell_at((int) at, 0)) : nullptr, dev, stop, done, err))
            return Status::fail("ik2: " + err);
        s.done += done;
        if (done < (int64_t) (k * n)) break;
    }
    s.stopped = s.done < (int64_t) tokens.size();
#else
    (void) stop;
#endif
    return s;
}

Status Ik2Model::prefill(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) {
    if (!ctx.pictures.empty()) return Status::fail("ik2: pictures are not on the host path yet");
    return run({&row, 1}, chunk, ctx.logits, stop_);
}

Status Ik2Model::decode(const Step& step, StepOut& out) {
    if (step.shape.width != 1) return Status::fail("ik2: a verify window (drafting) is not on the host path yet");
    if (step.rows.empty() || step.tokens.size() < step.rows.size()) return Status::fail("ik2: a step without a token a row");
    // (no stop flag: the host samples every row of a step that returns ok, so a step is whole or fails)
    return run(step.rows, step.tokens.first(step.rows.size()), &out.logits, nullptr);
}

std::unique_ptr<Model> make_model(const ModelConfig& cfg) { return std::make_unique<Ik2Model>(cfg); }
void register_ik2() { register_family(kFamily, &describe_config, &make_model); }

bool ram_for_experts(const ModelConfig& cfg, const Geometry& g, const ModelSpec& s, std::string& err,
                     const std::function<uint64_t()>& available) {
    if (cfg.cache_slots.empty() || cfg.cache_slots[0] < 0 || !s.placement || s.placement->devices.size() != 1) return true;
    if (cfg.cache_slots[0] >= s.placement->devices[0].cache_slots) return true;
    if (cfg.expert_ram_bytes >= 0 && (uint64_t) cfg.expert_ram_bytes < s.placement->expert_ram_bytes) {
        err = "the experts past the card need " + std::to_string(s.placement->expert_ram_bytes >> 20) + " MiB of RAM, the plan has " +
              std::to_string(cfg.expert_ram_bytes >> 20) + " MiB for them";
        return false;
    }
    experts::ExpertLayout x;
    return expert_layout(cfg.pack, g, x, err) && HostExperts::fits(x, err, available);
}

}  // namespace saguaro::model::ik2
