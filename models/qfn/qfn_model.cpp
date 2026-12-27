// models/qfn/qfn_model.cpp - the QFN family's Model.  With SAGUARO_QFN_HOST=1 (off by default) bind() loads the engine
// behind HostEngine (qfn_host.hpp) and serves the host's chats on one card or a layer split; without it every call refuses
// by name and serve/qfn_engine.py's path serves QFN.  A conversation lives in the host's state parts (qfn_state.hpp).
#include "qfn_model.hpp"

#include "qfn/qfn_host.hpp"
#include "qfn/qfn_spec.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <utility>

namespace saguaro::model::qfn {

using saguaro::model::Status;

struct QfnModel::Impl {
    explicit Impl(const saguaro::model::ModelConfig& cfg) : cfg(cfg) {
        std::string err;
        try {
            geom_ok = read_geometry(cfg.pack, geometry, err);
        } catch (const std::exception& e) {
            geom_ok = false;
            err = std::string("reading ") + cfg.pack + ": " + e.what();
        }
        geom_err = std::move(err);
        spec = geom_ok ? describe_config(cfg) : empty_spec();
    }

    // Tokens through the windows alone: the pieces a prompt path does not take.
    Status run(const saguaro::model::SeqView& row, std::span<const int32_t> tokens, saguaro::model::ReadCtx& ctx) {
        std::string err;
        RowState state;
        const int64_t total = std::max<int64_t>(ctx.total, row.pos + (int64_t) tokens.size());
        if (!engine->hold(row, row.pos + (int64_t) tokens.size(), total, state, err)) return Status::fail("qfn: " + err);
        const size_t w = (size_t) std::max(1, engine->max_window());
        for (size_t at = 0; at < tokens.size();) {
            const size_t n = std::min(w, tokens.size() - at);
            const bool last = at + n == tokens.size();
            float* const dst = last && ctx.logits != nullptr ? const_cast<float*>(ctx.logits->rows) : nullptr;
            const bool on_device = dst != nullptr && ctx.logits->where != saguaro::sample::Where::kHost;
            if (!engine->row_window(state, tokens.data() + at, (int) n, row.pos + (int64_t) at, dst, on_device, err))
                return Status::fail("qfn: " + err);
            at += n;
            engine->stand(state, row.pos + (int64_t) at, tokens.subspan(at - n, n));
            if (!last && stop != nullptr && stop->load()) {
                Status s;
                s.stopped = true;
                s.done = (int64_t) at;
                return s;
            }
        }
        return {};
    }

    saguaro::model::ModelConfig cfg;
    Geometry geometry;
    bool geom_ok = false;
    std::string geom_err;   // the pack could not be read (bind() fails on it as describe() lands the empty spec)
    saguaro::model::ModelSpec spec;
    const std::atomic<bool>* stop = nullptr;
    std::unique_ptr<HostEngine> engine;   // set: bound
};

QfnModel::QfnModel(const saguaro::model::ModelConfig& cfg) : p_(std::make_unique<Impl>(cfg)) {}

QfnModel::~QfnModel() = default;

Status QfnModel::bind(const saguaro::model::Model::BindInput& in) {
    (void) in;   // (the engine sizes its own memory: the plan's per-card shares need a placement, Unit 5)
    Impl& m = *p_;
    if (!m.geom_ok) return Status::fail(m.geom_err);
    if (!host_switch_on())
        return Status::fail("qfn: the model host does not serve this family yet (serve/qfn_engine.py does); "
                            "SAGUARO_QFN_HOST=1 turns it on");
    if (host_engine() == nullptr)
        return Status::fail("qfn: SAGUARO_QFN_HOST=1, but this build carries no QFN engine (a GPU build with "
                            "-DSAGUARO_QFN=ON -DSAGUARO_QFN_HOST=ON)");
    for (size_t i = 0; i < m.cfg.devices.size(); ++i)
        if (m.cfg.devices[i] != (int) i)
            return Status::fail("qfn: SAGUARO_QFN_HOST=1 serves on cards 0, 1, ... in this order (others: CUDA_VISIBLE_DEVICES)");
    std::vector<int64_t> cuts;
    if (std::string why; !split_cuts(m.cfg, m.geometry.g.n_layers, cuts, why)) return Status::fail("qfn: " + why);
    const int chats = std::max(1, m.cfg.parallel);
    const char* path = std::getenv("SAGUARO_QFN_HOST_CONFIG");
    std::ifstream f(path != nullptr ? path : "");
    if (!f) return Status::fail("qfn: SAGUARO_QFN_HOST_CONFIG must name the model's config (its args hold the pack folder and "
                                "the expert profile)");
    std::stringstream text;
    text << f.rdbuf();
    const int64_t ctx = m.cfg.max_context > 0 ? m.cfg.max_context : m.spec.info.trained_context;
    // Kept out of the expert cache on every card: the host's parts as the chats start - each opens at 32K cells and grows,
    // the cache giving way - and the step's own: the graphs of the row layouts, the seats, the last layer's rows.
    std::vector<uint64_t> part(cuts.size() + 1, 0);
    for (const saguaro::model::StatePart& p : m.spec.state) {
        if (p.tiers == saguaro::model::Tier::host) continue;
        const uint64_t one = p.fixed_bytes + p.bytes_per_cell * (uint64_t) (chats == 1 ? ctx : std::min<int64_t>(ctx, 32768));
        part[p.dev > 0 ? (size_t) p.dev : 0] += one * (uint64_t) chats;
    }
    const uint64_t step_bytes = (uint64_t) (160 + 16 * std::min(24, 4 * chats)) << 20;   // (SAGUARO_VRAM_FLOOR_MIB, _BATCH_GRAPH_MIB)
    const uint64_t state = *std::max_element(part.begin(), part.end()) + step_bytes;
    std::vector<std::string> args;
    std::string err;
    if (!host_args(text.str(), m.cfg.pack, ctx, state, cuts, args, err)) return Status::fail("qfn: " + err);
    std::unique_ptr<HostEngine> e = host_engine()();
    if (!e->load(args, chats, err)) return Status::fail("qfn: " + err);
    if (e->vocab() != m.spec.info.vocab)
        return Status::fail("qfn: the engine's vocabulary is " + std::to_string(e->vocab()) + ", the pack's " +
                            std::to_string(m.spec.info.vocab));
    if (!e->bind_state(m.spec.state, chats + 1, err)) return Status::fail("qfn: " + err);
    uint64_t must = 0, experts = 0;
    for (const auto& w : m.spec.must) must += w.bytes;
    for (const auto& x : m.spec.experts) experts += (uint64_t) x.n * x.bytes_per_expert;
    std::fprintf(stderr, "[host] SAGUARO_QFN_HOST=1: QFN on the model host, %d chat(s) on %zu card(s), context %lld "
                         "(dense weights %.2f GiB, experts %.2f GiB)\n",
                 chats, cuts.size() + 1, (long long) ctx, (double) must / 1073741824.0, (double) experts / 1073741824.0);
    m.engine = std::move(e);
    return {};
}

// A short prompt through the decode windows; the prompt pipe is Unit 2.
Status QfnModel::prefill(const saguaro::model::SeqView& row, std::span<const int32_t> chunk, saguaro::model::ReadCtx& ctx) {
    Impl& m = *p_;
    if (!m.engine) return Status::fail("qfn: prefill: not bound");
    if (!ctx.pictures.empty()) return Status::fail("qfn: pictures are not served on the model host yet");
    if (chunk.empty()) return Status::fail("qfn: prefill: an empty chunk");
    if (ctx.logits != nullptr && (ctx.logits->rows == nullptr || ctx.logits->vocab != m.engine->vocab()))
        return Status::fail("qfn: the logits window holds " + std::to_string(ctx.logits->vocab) + " tokens a row, the model has " +
                            std::to_string(m.engine->vocab()));
    return m.run(row, chunk, ctx);
}

// The whole step at once: its rows keep every cell when it carries no drafts, else the caller's keep() decides.
Status QfnModel::decode(const saguaro::model::Step& step, saguaro::model::StepOut& out) {
    if (Status s = begin(0, step, out); !s.ok) return s;
    if (Status s = finish(0); !s.ok || step.shape.width > 1) return s;
    return keep(0, std::vector<int>(step.rows.size(), 1));
}

int QfnModel::lanes() const { return p_->engine ? p_->engine->lanes() : 1; }

Status QfnModel::reserve(const saguaro::model::StepShape& largest) {
    std::string err;
    if (!p_->engine) return Status::fail("qfn: reserve: not bound");
    return p_->engine->reserve(largest, err) ? Status{} : Status::fail("qfn: " + err);
}

Status QfnModel::begin(int lane, const saguaro::model::Step& step, saguaro::model::StepOut& out) {
    std::string err;
    if (!p_->engine) return Status::fail("qfn: decode: not bound");
    return p_->engine->begin(lane, step, out, err) ? Status{} : Status::fail("qfn: " + err);
}

bool QfnModel::landed(int lane) { return p_->engine->landed(lane); }

Status QfnModel::finish(int lane) {
    std::string err;
    return p_->engine->finish(lane, err) ? Status{} : Status::fail("qfn: " + err);
}

Status QfnModel::keep(int lane, std::span<const int> cells) {
    std::string err;
    return p_->engine->keep(lane, cells, err) ? Status{} : Status::fail("qfn: " + err);
}

void QfnModel::settle(uint64_t conv) {
    std::string err;
    if (p_->engine && !p_->engine->settle(conv, err)) std::fprintf(stderr, "[host] qfn: conversation %llu: %s\n", (unsigned long long) conv, err.c_str());
}

void QfnModel::set_stop_flag(const std::atomic<bool>* flag) { p_->stop = flag; }

const Geometry& QfnModel::geometry() const { return p_->geometry; }

const saguaro::model::ModelSpec& QfnModel::spec() const { return p_->spec; }

}  // namespace saguaro::model::qfn
