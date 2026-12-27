// models/hy4/hy4_family.cpp - see hy4_family.hpp.  Built without the engine (HY4_FAMILY_ENGINE) the family declares and
// plans; bind() refuses.
#include "hy4/hy4_family.hpp"

#include "hy4/hy4_spec.hpp"

#if defined(HY4_FAMILY_ENGINE)
#include "hy4_model.hpp"
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace saguaro::model::hy4fam {

struct Hy4Family::Impl {
    ModelConfig cfg;
    Geometry geo;
    bool ok = false;
    std::string err;
    ::hy4::StateShape shape;
#if defined(HY4_FAMILY_ENGINE)
    std::unique_ptr<::hy4::Model> engine;   // (null: not bound)

    // tokens of one conversation at pos, the last one's logits into `logits` (null: nobody samples them)
    Status run(const SeqView& row, std::span<const int32_t> ids, float* logits);
#endif
};

ModelSpec describe_config(const ModelConfig& cfg) {
    Geometry geo;
    std::string err;
    if (!read_geometry(cfg.pack, geo, err)) {
        std::fprintf(stderr, "hy4: %s\n", err.c_str());
        return empty_spec();
    }
    return describe(geo, cfg);
}

static std::unique_ptr<Model> make_model(const ModelConfig& cfg) { return std::make_unique<Hy4Family>(cfg); }

void register_hy4() { register_family(kFamily, &describe_config, &make_model); }

Hy4Family::Hy4Family(const ModelConfig& cfg) : p_(std::make_unique<Impl>()) {
    p_->cfg = cfg;
    p_->ok = read_geometry(cfg.pack, p_->geo, p_->err);
    if (p_->ok) p_->shape = state_shape(p_->geo.pack.g, cfg.max_context);
}

Hy4Family::~Hy4Family() = default;

int Hy4Family::read_chunk() const { return kChunk; }

Status Hy4Family::bind(const BindInput&) {
    Impl& x = *p_;
    if (!x.ok) return Status::fail("hy4: " + x.err);
    const char* on = std::getenv("SAGUARO_HY4_HOST");
    if (!on || std::strcmp(on, "1") != 0)
        return Status::fail("hy4: serving Hy4-Flash from the model host is not measured on a card yet and is off: "
                            "SAGUARO_HY4_HOST=1 turns it on, saguaro-hy4 serves it today");
    if (!x.geo.folder)
        return Status::fail("hy4: " + x.cfg.pack + " is the GGUF: serving needs its packed folder "
                            "(tools/hy4/pack_gguf.py --model <folder>), named with --family hy4");
    if (x.cfg.devices.size() != 1)
        return Status::fail("hy4: one card on this path, " + std::to_string(x.cfg.devices.size()) + " named");
    if (x.cfg.draft > 0) return Status::fail("hy4: no drafter on this path yet (unit 6): --draft 0");
    if (!x.cfg.mmproj.empty()) return Status::fail("hy4: no pictures on this path yet (unit 7): leave --mmproj out");
#if !defined(HY4_FAMILY_ENGINE)
    return Status::fail("hy4: this build has no GPU engine for Hy4-Flash (a CUDA or HIP build with "
                        "-DSAGUARO_HOST_HY4=ON)");
#else
    ::hy4::Options o;
    o.pack = x.cfg.pack;
    o.gpus = x.cfg.devices;
    const ::hy4::Geo& g = x.geo.pack.g;
    const int64_t ctx = x.cfg.max_context > 0 ? std::min<int64_t>(x.cfg.max_context, g.context) : g.context;
    o.max_ctx = ctx;
    o.ring_slack = kChunk;
    o.prefill_chunk = kChunk;
    o.tp = 0;
    o.kv = 0;
    o.kv_streaming = 0;
    o.kv_spill = 0;
    o.vision = false;
    o.gpu_fetch = "off";
    o.external_state = true;
    o.copies_ram_bytes = std::max<int64_t>(x.cfg.expert_ram_bytes, 0);   // (none asked: none booked, none made)
    // the host's slots as the engine's share of every layer's experts
    const Weights w = weights(x.geo.pack);
    if (!x.cfg.cache_slots.empty() && x.cfg.cache_slots[0] >= 0 && w.slots > 0)
        o.vram_experts = std::min(1.0, (double) x.cfg.cache_slots[0] / (double) w.slots);
    // the engine fills the card's free VRAM: what the conversations will take is kept out of it (each part grows by a
    // new region beside the old one, so half the largest once more)
    double state = 0, largest = 0;
    for (const StatePart& p : state_parts(g, x.shape, x.cfg.devices[0])) {
        if (p.tiers == Tier::host) continue;
        const double b = (double) p.fixed_bytes + (double) p.bytes_per_cell * (double) ctx;
        state += b * std::max(1, x.cfg.parallel);
        largest = std::max(largest, b);
    }
    o.reserve_gb += (state + largest / 2) / 1e9;
    o.reserve_given = true;
    auto e = std::make_unique<::hy4::Model>();
    std::string err;
    if (!e->load(o, err)) return Status::fail("hy4: " + err);
    const ::hy4::StateShape s = e->state_shape();
    if (s.row_b != x.shape.row_b || s.pool_b != x.shape.pool_b || s.ring != x.shape.ring || s.swa != x.shape.swa ||
        s.ix_dim != x.shape.ix_dim || s.kpool != x.shape.kpool)
        return Status::fail("hy4: the engine's rings hold " + std::to_string(s.ring) + " positions, the declared parts " +
                            std::to_string(x.shape.ring) + " (is SAGUARO_HY4_RING_SLACK set?)");
    x.engine = std::move(e);
    std::fprintf(stderr, "hy4: on the model host (SAGUARO_HY4_HOST=1): one card, chats' memory with the host, %.0f%% of "
                 "the experts asked for on the card, %.2f GB kept for the chats, chunk %d\n", o.vram_experts * 100,
                 (state + largest / 2) / 1e9, kChunk);
    for (const std::string& l : x.engine->info_lines()) std::fprintf(stderr, "hy4: %s\n", l.c_str());
    return {};
#endif
}

#if defined(HY4_FAMILY_ENGINE)
Status Hy4Family::Impl::run(const SeqView& row, std::span<const int32_t> ids, float* logits) {
    if (row.kv.parts.size() != (size_t) kParts) return Status::fail("hy4: the call names no conversation memory");
    const PartRegion &lat = row.kv.parts[kLatent].vram, &pool = row.kv.parts[kPool].vram;
    const PartRegion &rings = row.kv.parts[kRings].vram, &tail = row.kv.parts[kTail].host;
    const int64_t end = row.pos + (int64_t) ids.size();
    if (lat.cells != pool.cells || end > lat.cells || rings.bytes < shape.rings_bytes() || tail.base == nullptr ||
        tail.bytes < ::hy4::kStateTail * sizeof(int32_t))
        return Status::fail("hy4: positions up to " + std::to_string(end) + " do not fit the conversation's memory (" +
                            std::to_string(lat.cells) + " positions)");
    int32_t* const t = (int32_t*) tail.base;
    ::hy4::StateView v;
    v.latent = (uint8_t*) lat.base;
    v.pool = (uint8_t*) pool.base;
    v.rings = (uint8_t*) rings.base;
    v.tail = t;
    v.cells = lat.cells;
    std::string e;
    if (!engine->bind_state(v, row.pos, e)) return Status::fail("hy4: " + e);
    const bool ran = engine->forward(ids.data(), (int) ids.size(), row.pos, logits ? 1 : 0, logits, e);
    std::string se;   // (also after a failure: the host may free the memory)
    const bool settled = engine->settle(se);
    if (!ran || !settled) return Status::fail("hy4: " + (ran ? se : e));
    for (size_t i = ids.size() > (size_t) ::hy4::kStateTail ? ids.size() - ::hy4::kStateTail : 0; i < ids.size(); ++i)
        t[(row.pos + (int64_t) i) % ::hy4::kStateTail] = ids[i];
    return {};
}

static Status host_window(const sample::LogitsWindow& w, int rows, int64_t vocab) {
    if (w.where == sample::Where::kDevice) return Status::fail("hy4: a logits window on the card is unit 2: host memory");
    if (w.rows == nullptr || w.n_rows < rows || w.width < 1 || w.vocab != vocab)
        return Status::fail("hy4: the logits window does not hold " + std::to_string(rows) + " rows of " +
                            std::to_string(vocab) + " values");
    return {};
}
#endif

Status Hy4Family::prefill(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) {
#if defined(HY4_FAMILY_ENGINE)
    if (!p_->engine) return Status::fail("hy4: not bound");
    if (chunk.empty()) return Status::fail("hy4: an empty chunk");
    if (!ctx.pictures.empty()) return Status::fail("hy4: no pictures on this path yet (unit 7)");
    float* out = nullptr;
    if (ctx.logits) {
        const Status s = host_window(*ctx.logits, 1, p_->geo.pack.g.n_vocab);
        if (!s.ok) return s;
        out = const_cast<float*>(ctx.logits->cell_at(0, 0));
    }
    return p_->run(row, chunk, out);
#else
    (void) row, (void) chunk, (void) ctx;
    return Status::fail("hy4: not bound");
#endif
}

Status Hy4Family::decode(const Step& step, StepOut& out) {
#if defined(HY4_FAMILY_ENGINE)
    if (!p_->engine) return Status::fail("hy4: not bound");
    if (step.shape.width != 1) return Status::fail("hy4: no drafts on this path yet (unit 6): one token a row");
    if (step.rows.empty() || step.tokens.size() < step.rows.size()) return Status::fail("hy4: a step without tokens");
    const Status s = host_window(out.logits, (int) step.rows.size(), p_->geo.pack.g.n_vocab);
    if (!s.ok) return s;
    // (the rows one after the other: the same answers as alone, no gain from the company - unit 3)
    for (size_t r = 0; r < step.rows.size(); ++r) {
        const Status rs = p_->run(step.rows[r], step.tokens.subspan(r, 1), const_cast<float*>(out.logits.cell_at((int) r, 0)));
        if (!rs.ok) return rs;
    }
    return {};
#else
    (void) step, (void) out;
    return Status::fail("hy4: not bound");
#endif
}

}  // namespace saguaro::model::hy4fam
