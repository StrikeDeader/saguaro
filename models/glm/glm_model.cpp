// models/glm/glm_model.cpp - see glm_model.hpp. SAGUARO_GLM_ENGINE: the build has the engine (CUDA / HIP); without it
// the family declares and plans, and bind() refuses.
#include "glm/glm_model.hpp"

#include "glm/glm_pack.hpp"

#if defined(SAGUARO_GLM_ENGINE)
#include "saguaro/core/glm_model.hpp"
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace saguaro::model::glm {

#if !defined(SAGUARO_GLM_ENGINE)

struct GlmModel::Impl {};
GlmModel::GlmModel(const ModelConfig&) {}
GlmModel::~GlmModel() = default;
Status GlmModel::bind(const BindInput&) {
    return Status::fail("glm: this build has no GLM engine (it needs CUDA or HIP); the family only plans here");
}
Status GlmModel::prefill(const SeqView&, std::span<const int32_t>, ReadCtx&) { return Status::fail("glm: not bound"); }
Status GlmModel::decode(const Step&, StepOut&) { return Status::fail("glm: not bound"); }
int GlmModel::lanes() const { return 1; }
Status GlmModel::begin(int, const Step&, StepOut&) { return Status::fail("glm: not bound"); }
bool GlmModel::landed(int) { return true; }
Status GlmModel::finish(int) { return {}; }
int64_t GlmModel::expert_ram_held() const { return -1; }
uint64_t GlmModel::give_way(int, uint64_t) { return 0; }
uint64_t GlmModel::take_back(int, uint64_t) { return 0; }
int GlmModel::read_chunk() const { return 0; }

#else

struct GlmModel::Impl {
    ModelConfig cfg;
    Pack pack;
    std::vector<Card> cards;
    ModelSpec spec;
    std::unique_ptr<maya::core::Glm5Model> engine;   // null: not bound

    // The row's regions on every card.
    Status regions(const SeqView& row, std::vector<maya::core::Glm5Model::HostState>& parts) const {
        const std::span<const PartView> v = row.kv.parts;
        if (v.size() != spec.state.size())
            return Status::fail("glm: the call carries " + std::to_string(v.size()) + " state parts, the model has " +
                                std::to_string(spec.state.size()));
        parts.clear();
        for (const Card& c : cards) {
            maya::core::Glm5Model::HostState s;
            const PartRegion& f = v[(size_t) c.part_rings].vram;
            s.fixed = f.base;
            s.fixed_bytes = f.bytes;
            if (c.part_kv >= 0) {
                const PartRegion &k = v[(size_t) c.part_kv].vram, &x = v[(size_t) c.part_index].vram;
                if (k.cells != x.cells)
                    return Status::fail("glm: card " + std::to_string(c.dev) + "'s two caches hold " +
                                        std::to_string(k.cells) + " and " + std::to_string(x.cells) + " positions");
                s.lat = k.base;
                s.pool = x.base;
                s.cells = k.cells;
            }
            parts.push_back(s);
        }
        return {};
    }
    Status enter(const SeqView& row) {
        std::vector<maya::core::Glm5Model::HostState> parts;
        if (Status st = regions(row, parts); !st.ok) return st;
        std::string err;
        return engine->host_bind(parts, row.pos, err) ? Status{} : Status::fail(err);
    }
    Status leave(Status st) {
        std::string err;
        const bool ok = engine->host_unbind(st.ok, err);
        return st.ok && !ok ? Status::fail(err) : st;
    }
    // One forward; its last position's logits to `dst` (null: nowhere).
    Status run(const std::vector<int32_t>& tokens, float* dst, sample::Where where) {
        std::vector<float> logits;
        std::string err;
        if (!engine->forward(tokens, logits, err)) return Status::fail("glm: " + err);
        if (dst == nullptr) return {};
        if (where == sample::Where::kDevice) return engine->host_logits(dst, true, err) ? Status{} : Status::fail(err);
        if (logits.size() < (size_t) pack.geometry.vocab) return Status::fail("glm: the step gave no logits");
        std::memcpy(dst, logits.data(), (size_t) pack.geometry.vocab * sizeof(float));
        return {};
    }
    // A chunk through the prompt path; what that path does not take (a few tokens) through the step.
    Status read(const std::vector<int32_t>& tokens, int32_t next) {
        std::string err;
        if (engine->prefill(tokens, err, next)) return {};
        if (!err.empty()) return Status::fail("glm: " + err);
        return run(tokens, nullptr, sample::Where::kHost);
    }
};

GlmModel::GlmModel(const ModelConfig& cfg) : p_(std::make_unique<Impl>()) { p_->cfg = cfg; }
GlmModel::~GlmModel() = default;

Status GlmModel::bind(const BindInput& in) {
    Impl& m = *p_;
    std::string err;
    if (!read_pack(m.cfg.pack, m.pack, err)) return Status::fail(err);
    if (err = place(m.cfg, m.pack, m.cards); !err.empty()) return Status::fail("glm: " + err);
    if (const std::string no = refused_switch(); !no.empty()) return Status::fail("glm: " + no);
#if defined(_WIN32)
    _putenv_s("SAGUARO_GLM_NO_MTP", "1");
#else
    setenv("SAGUARO_GLM_NO_MTP", "1", 1);   // (the draft block comes with the drafter's unit)
#endif
    const int64_t ctx = context_of(m.pack.geometry, m.cfg.max_context);
    if (ctx % m.pack.geometry.idx_kpool != 0)
        return Status::fail("glm: a context of " + std::to_string(ctx) + " tokens is not a multiple of the indexer's group (" +
                            std::to_string(m.pack.geometry.idx_kpool) + ")");
    std::vector<uint64_t> pool, full;
    std::vector<int> bounds, devs;
    for (size_t i = 0; i < m.cards.size(); ++i) {
        const Card& c = m.cards[i];
        const PoolBytes b = pool_bytes(m.cfg, m.pack.geometry, c, i, in.plan);
        pool.push_back(b.load);
        full.push_back(b.full);
        devs.push_back(c.dev);
        if (i > 0) bounds.push_back(c.l0);
    }
    auto engine = std::make_unique<maya::core::Glm5Model>();
    // the RAM tier the plan granted (SAGUARO_GLM_RAM_GB is in what was asked for), shared out over the cards; no plan: what
    // the machine has free (unknown: host_ram_to_size_from's careful size)
    std::vector<uint64_t> ram;
    const maya::platform::HostRamFigure free_now = maya::platform::host_ram_to_size_from();
    const uint64_t free_ram = free_now.bytes;
    book_prompt_ram(m.pack.geometry, m.cards, free_ram);
    if (m.cfg.expert_ram_bytes >= 0 || free_ram > 0 || std::getenv("SAGUARO_GLM_RAM_GB") != nullptr) {
        share_ram_tier(m.pack, m.cards, m.cfg.expert_ram_bytes >= 0 ? (uint64_t) m.cfg.expert_ram_bytes
                                                                    : ram_tier_bytes(m.pack, m.cards, ctx, free_ram), m.cfg.cache_slots);
        for (const Card& c : m.cards) ram.push_back(c.ram);
    }
    m.spec = describe_placed(m.pack, m.cards);
    if (!free_now.known) m.spec.placement->notes.push_back(kRamUnknownNote);
    engine->host_mode(pool, full, ram, m.cfg.parallel);
    const bool ok = devs.size() == 1 ? engine->load_pack(m.pack.dir, ctx, err, devs[0])
                                     : engine->load_pack_split(m.pack.dir, ctx, bounds, devs, err);
    if (!ok) return Status::fail("glm: " + err);
    // the declaration against the engine's own layout: a difference would write past a region
    const auto parts = engine->host_parts();
    bool same = parts.size() == m.cards.size();
    for (size_t i = 0; same && i < parts.size(); ++i) {
        const Card& c = m.cards[i];
        same = parts[i].dev == c.dev && parts[i].l0 == c.l0 && parts[i].l1 == c.l1 && parts[i].runs == c.dsa &&
               parts[i].fixed_bytes == c.fixed &&
               (c.dsa == 0 || (parts[i].lat_row == kv_row_bytes(m.pack.geometry) &&
                               parts[i].pool_row == pool_row_bytes(m.pack.geometry)));
    }
    if (!same) return Status::fail("glm: the engine's state layout is not the one the family declares");
    m.engine = std::move(engine);
    std::fprintf(stderr, "glm host: %zu card(s), %lld tokens a conversation at most, drafts off, reads of %d tokens, %d step(s) under way at once\n",
                 m.cards.size(), (long long) ctx, m.engine->prefill_chunk(), m.engine->host_lanes());
    return {};
}

Status GlmModel::prefill(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) {
    Impl& m = *p_;
    if (m.engine == nullptr) return Status::fail("glm: not bound");
    if (chunk.empty()) return Status::fail("glm: an empty chunk");
    if (!ctx.pictures.empty()) return Status::fail("glm: pictures are not served on the model host yet");
    float* dst = nullptr;
    if (ctx.logits != nullptr && ctx.logits->rows != nullptr) {
        if (ctx.logits->vocab != m.pack.geometry.vocab || ctx.logits->n_rows < 1)
            return Status::fail("glm: the read's logits window does not hold a row of " +
                                std::to_string(m.pack.geometry.vocab));
        dst = const_cast<float*>(ctx.logits->rows);
    }
    if (Status st = m.enter(row); !st.ok) return st;
    std::vector<int32_t> tokens(chunk.begin(), chunk.end());
    Status st;
    if (dst == nullptr) {
        st = m.read(tokens, -1);
    } else {   // the last token through the step: the prompt path leaves no logits
        const int32_t last = tokens.back();
        tokens.pop_back();
        if (!tokens.empty()) st = m.read(tokens, last);
        if (st.ok) st = m.run({last}, dst, ctx.logits->where);
    }
    return m.leave(std::move(st));
}

int GlmModel::lanes() const { return p_->engine ? p_->engine->host_lanes() : 1; }

Status GlmModel::begin(int lane, const Step& step, StepOut& out) {
    Impl& m = *p_;
    if (m.engine == nullptr) return Status::fail("glm: not bound");
    const size_t n = step.rows.size();
    if (step.shape.width != 1) return Status::fail("glm: verify windows are not served on the model host yet");
    if (n == 0 || step.tokens.size() < n) return Status::fail("glm: a step without a token for each row");
    const size_t V = (size_t) m.pack.geometry.vocab;
    if (out.logits.rows == nullptr || out.logits.vocab != (int) V || out.logits.width != 1 || out.logits.n_rows < (int) n)
        return Status::fail("glm: the step's logits window does not hold " + std::to_string(n) + " rows of " +
                            std::to_string(V));
    std::vector<maya::core::Glm5Model::HostRow> rows(n);
    for (size_t i = 0; i < n; ++i) {
        if (Status st = m.regions(step.rows[i], rows[i].parts); !st.ok) return st;
        rows[i].pos = step.rows[i].pos;
        rows[i].token = step.tokens[i];
        rows[i].logits = const_cast<float*>(out.logits.rows) + i * V;
    }
    std::string err;
    return m.engine->host_begin(lane, rows, out.logits.where == sample::Where::kDevice, err) ? Status{} : Status::fail(err);
}

bool GlmModel::landed(int lane) { return p_->engine == nullptr || p_->engine->host_landed(lane); }

Status GlmModel::finish(int lane) {
    std::string err;
    return p_->engine == nullptr || p_->engine->host_finish(lane, err) ? Status{} : Status::fail(err);
}

Status GlmModel::decode(const Step& step, StepOut& out) {
    Status st = begin(0, step, out);
    return st.ok ? finish(0) : st;
}

int64_t GlmModel::expert_ram_held() const {   // (the RAM tier's size, set at the load)
    return p_->engine ? (int64_t) (p_->engine->fast_stats().ram_gb * 1073741824.0) : -1;
}
uint64_t GlmModel::give_way(int dev, uint64_t bytes) { return p_->engine ? p_->engine->host_give(dev, bytes) : 0; }
uint64_t GlmModel::take_back(int dev, uint64_t bytes) { return p_->engine ? p_->engine->host_take(dev, bytes) : 0; }
int GlmModel::read_chunk() const { return p_->engine ? p_->engine->prefill_chunk() : 0; }

#endif

}  // namespace saguaro::model::glm
