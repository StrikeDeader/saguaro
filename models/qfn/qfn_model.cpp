// models/qfn/qfn_model.cpp - the QFN family's Model.  With SAGUARO_QFN_HOST=1 (off by default) bind() loads the engine
// behind HostEngine (qfn_host.hpp) and serves one greedy chat on one card or a layer split; without it every call refuses by name and
// serve/qfn_engine.py's path serves QFN.  The conversation lives in the engine's own session: the host's state parts
// are not written yet, so a conversation goes on only from where that session stands (hold()).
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

    // The session made ready for `row`'s next token: a conversation starts at 0 or goes on where the session stands.
    Status hold(const saguaro::model::SeqView& row) {
        if (row.pos == 0) {
            pos = -1;
            std::string err;
            if (!engine->reset(err)) return Status::fail("qfn: " + err);
            conv = row.conv;
            pos = 0;
            return {};
        }
        if (row.conv == conv && row.pos == pos) return {};
        return Status::fail("qfn: conversation " + std::to_string(row.conv) + " asks for position " + std::to_string(row.pos) +
                            ", the engine's session holds " +
                            (pos < 0 ? std::string("none") : "conversation " + std::to_string(conv) + " at " + std::to_string(pos)) +
                            ": parked, restored and checkpointed states need the state parts' binding (gate G4)");
    }

    Status run(const int32_t* tokens, int n) {
        const int64_t at = std::exchange(pos, -1);   // (a window that failed leaves no state to go on from)
        std::string err;
        if (!engine->window(tokens, n, at, err)) return Status::fail("qfn: " + err);
        pos = at + n;
        return {};
    }

    Status write_logits(int t, const saguaro::sample::LogitsWindow& w) {
        std::string err;
        if (w.rows == nullptr || w.vocab != engine->vocab())
            return Status::fail("qfn: the logits window holds " + std::to_string(w.vocab) + " tokens a row, the model has " +
                                std::to_string(engine->vocab()));
        if (!engine->logits(t, const_cast<float*>(w.rows), w.where != saguaro::sample::Where::kHost, err))
            return Status::fail("qfn: " + err);
        return {};
    }

    saguaro::model::ModelConfig cfg;
    Geometry geometry;
    bool geom_ok = false;
    std::string geom_err;   // the pack could not be read (bind() fails on it as describe() lands the empty spec)
    saguaro::model::ModelSpec spec;
    const std::atomic<bool>* stop = nullptr;
    std::unique_ptr<HostEngine> engine;   // set: bound
    uint64_t conv = 0;                    // the conversation the engine's session holds ...
    int64_t pos = -1;                     // ... and its length (-1: none)
};

QfnModel::QfnModel(const saguaro::model::ModelConfig& cfg) : p_(std::make_unique<Impl>(cfg)) {}

QfnModel::~QfnModel() = default;

Status QfnModel::bind(const saguaro::model::Model::BindInput& in) {
    (void) in;   // (the engine sizes its own memory: the plan's per-card shares need a placement, Unit 5)
    Impl& m = *p_;
    if (!m.geom_ok) return Status::fail(m.geom_err);
    if (!host_switch_on())
        return Status::fail("qfn: the model host does not serve this family yet (serve/qfn_engine.py does); "
                            "SAGUARO_QFN_HOST=1 turns on one greedy chat");
    if (host_engine() == nullptr)
        return Status::fail("qfn: SAGUARO_QFN_HOST=1, but this build carries no QFN engine (a GPU build with "
                            "-DSAGUARO_QFN=ON -DSAGUARO_QFN_HOST=ON)");
    for (size_t i = 0; i < m.cfg.devices.size(); ++i)
        if (m.cfg.devices[i] != (int) i)
            return Status::fail("qfn: SAGUARO_QFN_HOST=1 serves on cards 0, 1, ... in this order (others: CUDA_VISIBLE_DEVICES)");
    std::vector<int64_t> cuts;
    if (std::string why; !split_cuts(m.cfg, m.geometry.g.n_layers, cuts, why)) return Status::fail("qfn: " + why);
    if (m.cfg.parallel > 1) return Status::fail("qfn: SAGUARO_QFN_HOST=1 serves one chat (--parallel 1)");
    const char* path = std::getenv("SAGUARO_QFN_HOST_CONFIG");
    std::ifstream f(path != nullptr ? path : "");
    if (!f) return Status::fail("qfn: SAGUARO_QFN_HOST_CONFIG must name the model's config (its args hold the pack folder and "
                                "the expert profile)");
    std::stringstream text;
    text << f.rdbuf();
    const int64_t ctx = m.cfg.max_context > 0 ? m.cfg.max_context : m.spec.info.trained_context;
    // the host's parts, allocated beside the engine's session: the card with the most of them
    std::vector<uint64_t> part(cuts.size() + 1, 0);
    for (const saguaro::model::StatePart& p : m.spec.state)
        part[p.dev > 0 ? (size_t) p.dev : 0] += p.fixed_bytes + p.bytes_per_cell * (uint64_t) ctx;
    const uint64_t state = *std::max_element(part.begin(), part.end());
    std::vector<std::string> args;
    std::string err;
    if (!host_args(text.str(), m.cfg.pack, ctx, state, cuts, args, err)) return Status::fail("qfn: " + err);
    std::unique_ptr<HostEngine> e = host_engine()();
    if (!e->load(args, err)) return Status::fail("qfn: " + err);
    if (e->vocab() != m.spec.info.vocab)
        return Status::fail("qfn: the engine's vocabulary is " + std::to_string(e->vocab()) + ", the pack's " +
                            std::to_string(m.spec.info.vocab));
    uint64_t must = 0, experts = 0;
    for (const auto& w : m.spec.must) must += w.bytes;
    for (const auto& x : m.spec.experts) experts += (uint64_t) x.n * x.bytes_per_expert;
    std::fprintf(stderr, "[host] SAGUARO_QFN_HOST=1: QFN on the model host, one greedy chat on %zu card(s), context %lld "
                         "(dense weights %.2f GiB, experts %.2f GiB; prompts read %d tokens a window; no draft, no saved "
                         "conversations)\n",
                 cuts.size() + 1, (long long) ctx, (double) must / 1073741824.0, (double) experts / 1073741824.0, e->max_window());
    m.engine = std::move(e);
    m.pos = -1;
    return {};
}

// A short prompt through the decode windows; the prompt pipe is Unit 2.
Status QfnModel::prefill(const saguaro::model::SeqView& row, std::span<const int32_t> chunk, saguaro::model::ReadCtx& ctx) {
    Impl& m = *p_;
    if (!m.engine) return Status::fail("qfn: prefill: not bound");
    if (!ctx.pictures.empty()) return Status::fail("qfn: pictures are not served on the model host yet");
    if (chunk.empty()) return Status::fail("qfn: prefill: an empty chunk");
    if (Status s = m.hold(row); !s.ok) return s;
    const size_t w = (size_t) std::max(1, m.engine->max_window());
    size_t n = 0;
    for (size_t at = 0; at < chunk.size(); at += n) {
        if (at > 0 && m.stop != nullptr && m.stop->load()) {
            Status s;
            s.stopped = true;
            s.done = (int64_t) at;
            return s;
        }
        n = std::min(w, chunk.size() - at);
        if (Status s = m.run(chunk.data() + at, (int) n); !s.ok) return s;
    }
    return ctx.logits != nullptr ? m.write_logits((int) n - 1, *ctx.logits) : Status{};
}

Status QfnModel::decode(const saguaro::model::Step& step, saguaro::model::StepOut& out) {
    Impl& m = *p_;
    if (!m.engine) return Status::fail("qfn: decode: not bound");
    if (step.rows.size() != 1 || step.shape.width != 1 || step.tokens.size() != 1)
        return Status::fail("qfn: decode: one chat and one token a step for now, asked for " + std::to_string(step.rows.size()) +
                            " x " + std::to_string(step.shape.width));
    if (Status s = m.hold(step.rows[0]); !s.ok) return s;
    if (Status s = m.run(step.tokens.data(), 1); !s.ok) return s;
    return m.write_logits(0, out.logits);
}

void QfnModel::set_stop_flag(const std::atomic<bool>* flag) { p_->stop = flag; }

const Geometry& QfnModel::geometry() const { return p_->geometry; }

const saguaro::model::ModelSpec& QfnModel::spec() const { return p_->spec; }

}  // namespace saguaro::model::qfn
