// models/glm/glm_runtime.cpp - the GLM-5.3-Flash family's Model over today's engine (PLAN-p7-glm-port-1
// unit 1). The engine's forward()/multi_rows() run unchanged - today's GLM decode/prefill kernels, byte
// for byte; the engine's own memory is the engine's (the Ledger route, src/core/glm_mem_route.hpp, is in
// place for it; GLM's central arenas are wired through it in a later unit - the engine has no single
// central allocator the way Hy4's Gpu::alloc did - and the direct sites stay raw until then).
#include "glm_runtime.hpp"

#include "glm/glm_spec.hpp"
#include "saguaro/core/glm_model.hpp"

#include <cstring>
#include <utility>
#include <vector>

namespace saguaro::model::glm {

namespace {

// The engine's context when the config names none. The GGUF carries no context key (the engine's context
// is the request's / --max-context's), so this is the family's named default - the serve menu's
// DEFAULT_CONTEXT (families/glm.py:30).
constexpr int64_t kDefaultContext = 32768;

// The engine's own env-setting (generate.cpp:660's set_env, the same _putenv_s / setenv pair).
void set_env(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

// The engine's host logits buffer (the last position's n_vocab floats, forward()'s logits_out) into the
// runtime's window's row 0, cell 0 (ARCH 3.1: the window's rows pointer is the runtime's buffer, written
// by the model). False + why when the window is set but cannot take it (a device window waits for the
// sampler's device backend, P8; a vocab mismatch is the caller's error).
bool copy_logits(const std::vector<float>& logits, const saguaro::sample::LogitsWindow* w, int vocab,
                 std::string& why) {
    if (w == nullptr || w->rows == nullptr) return true;   // (nothing to answer into)
    if (w->n_rows < 1 || w->width < 1) { why = "the logits window holds no row"; return false; }
    if (w->vocab != vocab) {
        why = "the logits window's vocab is " + std::to_string(w->vocab) + ", the model's " +
              std::to_string(vocab);
        return false;
    }
    if (w->where == saguaro::sample::Where::kDevice) { why = "the logits window is on the device"; return false; }
    std::memcpy(const_cast<float*>(w->rows), logits.data(), (size_t) vocab * sizeof(float));
    return true;
}

}  // namespace

struct GlmModel::Impl {
    explicit Impl(const saguaro::model::ModelConfig& cfg) : cfg(cfg) {
        std::string err;
        geometry = geometry_from_gguf(cfg.pack, err);
        geometry_err = std::move(err);
        spec = describe(geometry);
        engine = std::make_unique<maya::core::Glm5Model>();
    }

    saguaro::model::ModelConfig cfg;
    Geometry geometry;
    std::string geometry_err;   // the pack's GGUF could not be read (bind() fails on it, as the engine does)
    saguaro::model::ModelSpec spec;
    std::unique_ptr<maya::core::Glm5Model> engine;
    const saguaro::mem::PlanResult* plan = nullptr;   // kept for the later units (nothing reads them yet)
    const saguaro::exec::Plan* exec = nullptr;
};

GlmModel::GlmModel(const saguaro::model::ModelConfig& cfg) : p_(std::make_unique<Impl>(cfg)) {}

GlmModel::~GlmModel() = default;

saguaro::model::Status GlmModel::bind(const saguaro::model::Model::BindInput& in) {
    if (!p_->geometry_err.empty()) return saguaro::model::Status::fail(p_->geometry_err);
    // The engine loads the way it loads today: the env for the devices and the sequence states, max_ctx +
    // the layer split as arguments (generate.cpp:1152's load_pack_env). The config maps onto the env the
    // engine reads - cfg.parallel -> SAGUARO_GLM_SEQS (generate.cpp:5977's --parallel), cfg.devices ->
    // SAGUARO_GLM_DEVS (glm_model.cu:2321's device set) - and cfg.layout onto the layer split.
    if (p_->cfg.parallel > 1) set_env("SAGUARO_GLM_SEQS", std::to_string(p_->cfg.parallel).c_str());
    if (!p_->cfg.devices.empty()) {
        std::string devs;
        for (size_t i = 0; i < p_->cfg.devices.size(); ++i) {
            if (i != 0) devs += ',';
            devs += std::to_string(p_->cfg.devices[i]);
        }
        set_env("SAGUARO_GLM_DEVS", devs.c_str());
    }
    const int64_t max_ctx = p_->cfg.max_context > 0 ? p_->cfg.max_context : kDefaultContext;
    const std::string layer_split =
        (!p_->cfg.layout.empty() && p_->cfg.layout != "exec") ? p_->cfg.layout : std::string();
    std::string err;
    if (!p_->engine->load_pack_env(p_->cfg.pack, max_ctx, err, layer_split))
        return saguaro::model::Status::fail(err);
    p_->plan = in.plan;
    p_->exec = in.exec;
    return {};
}

saguaro::model::Status GlmModel::prefill(const saguaro::model::SeqView& row, std::span<const int32_t> chunk,
                                         saguaro::model::ReadCtx& ctx) {
    if (p_->engine == nullptr) return saguaro::model::Status::fail("glm: not bound");
    if (chunk.empty()) return saguaro::model::Status::fail("glm: an empty prefill chunk");
    // (the engine keeps its sequence arenas; SeqView.conv names the engine's sequence slot - the runtime's
    // admission owns the mapping from unit 2's claims. row.pos is the engine's bound position's start, which
    // forward() checks against max_ctx; the engine's pos_ is the conversation's own, so a prefill resumes
    // where the conversation left off.)
    const int conv = (int) row.conv;
    if (conv < 0 || conv >= p_->engine->seq_count())
        return saguaro::model::Status::fail("glm: conversation " + std::to_string(row.conv) +
                                            " is not one of the engine's " +
                                            std::to_string(p_->engine->seq_count()));
    p_->engine->seq_bind_all(conv);
    std::vector<int32_t> tokens(chunk.begin(), chunk.end());
    std::vector<float> logits;
    std::string err;
    if (!p_->engine->forward(tokens, logits, err)) return saguaro::model::Status::fail(err);
    // forward() writes the chunk's last position's logits into its own host buffer; route them into the
    // runtime's window when it is set and host-accessible (ARCH 3.1). A device window waits for the
    // sampler's device backend (P8).
    if (ctx.logits != nullptr) {
        std::string why;
        if (!copy_logits(logits, ctx.logits, (int) p_->geometry.vocab, why))
            return saguaro::model::Status::fail("glm: prefill: " + why);
    }
    return {};
}

saguaro::model::Status GlmModel::decode(const saguaro::model::Step& step, saguaro::model::StepOut& out) {
    if (p_->engine == nullptr) return saguaro::model::Status::fail("glm: not bound");
    if (step.shape.width != 1)
        return saguaro::model::Status::fail(
            "glm: a verify window (width > 1) arrives with the drafter's registration (the row's later units)");
    const size_t n = step.rows.size();
    if (n == 0) return saguaro::model::Status::fail("glm: a step takes at least one row");
    if (step.tokens.size() < n)
        return saguaro::model::Status::fail("glm: the step's tokens are fewer than its rows");
    std::vector<int> seqs(n);
    std::vector<int32_t> tokens(n);
    for (size_t i = 0; i < n; ++i) {
        const int conv = (int) step.rows[i].conv;
        if (conv < 0 || conv >= p_->engine->seq_count())
            return saguaro::model::Status::fail("glm: conversation " + std::to_string(step.rows[i].conv) +
                                                " is not one of the engine's " +
                                                std::to_string(p_->engine->seq_count()));
        seqs[i] = conv;
        tokens[i] = step.tokens[i];   // (width 1: row i's cell 0 is tokens[i * 1 + 0])
    }
    std::string err;
    if (p_->engine->rows_ok()) {
        // The batched rows path: one step through every row's conversation (the engine's multi-GPU-single-
        // part fast path). It samples inside (tokens_out); unit 1 leaves the step's answer default (below).
        maya::kernels::SamplerParams sp;
        sp.greedy = true;
        std::vector<int> tokens_out(n, 0);
        if (!p_->engine->multi_rows(seqs.data(), tokens.data(), &sp, (int) n, tokens_out.data(), err))
            return saguaro::model::Status::fail(err);
    } else {
        // The serial path: bind each row's conversation and forward its one token (forward() is the
        // engine's general entry - it walks the split and the bound sequence's state, single- and
        // multi-sequence alike). The batched per-sequence path (multi_issue / multi_take) is a later
        // unit's refinement; this is correct for every mode, one conversation at a time through the step.
        std::vector<float> logits;
        for (size_t i = 0; i < n; ++i) {
            p_->engine->seq_bind_all(seqs[i]);
            const std::vector<int32_t> one{tokens[i]};
            if (!p_->engine->forward(one, logits, err)) return saguaro::model::Status::fail(err);
        }
    }
    // Unit 1 leaves the step's answer default: the engine samples inside its batched path today, and the
    // runtime's one sampler drives the window from P8 (ARCH 3.1) - the engine keeps its logits where
    // today's path keeps them (the DS4 port's unit-1 seat). Reconciling the engine's internal sampling
    // with the runtime-owned window is a later unit's.
    out = saguaro::model::StepOut{};
    return {};
}

const Geometry& GlmModel::geometry() const { return p_->geometry; }

const saguaro::model::ModelSpec& GlmModel::spec() const { return p_->spec; }

}  // namespace saguaro::model::glm