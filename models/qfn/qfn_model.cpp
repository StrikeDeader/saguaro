// models/qfn/qfn_model.cpp - the QFN family's Model.  With SAGUARO_QFN_HOST=1 (off by default) bind() loads the engine
// behind HostEngine (qfn_host.hpp) and serves the host's chats on one card or a layer split; without it every call refuses
// by name and serve/qfn_engine.py's path serves QFN.  A conversation lives in the host's state parts (qfn_state.hpp).
#include "qfn_model.hpp"

#include "qfn/card_room.hpp"
#include "qfn/qfn_host.hpp"
#include "qfn/qfn_spec.hpp"
#include "qfn/qfn_tower.hpp"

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

    saguaro::model::ModelConfig cfg;
    Geometry geometry;
    bool geom_ok = false;
    std::string geom_err;   // the pack could not be read (bind() fails on it as describe() lands the empty spec)
    saguaro::model::ModelSpec spec;
    std::string layout;     // the split the load searched (empty: the config gave it)
    const std::atomic<bool>* stop = nullptr;
    std::unique_ptr<HostEngine> engine;   // set: bound
    std::unique_ptr<QfnTower> tower;      // the picture reader (cfg.mmproj)
};

QfnModel::QfnModel(const saguaro::model::ModelConfig& cfg) : p_(std::make_unique<Impl>(cfg)) {}

QfnModel::~QfnModel() = default;

Status QfnModel::bind(const saguaro::model::Model::BindInput& in) {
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
    // Kept out of the expert cache on every card: the host's parts as the chats start - each opens at 4K cells and grows,
    // the cache giving way (32K and a whole window when it cannot) - and the step's own: the graphs of the row layouts, the seats, the last layer's rows.
    std::unique_ptr<HostEngine> e = host_engine()();
    const bool gives = host_experts_on();
    std::vector<uint64_t> part(cuts.size() + 1, 0);
    for (const saguaro::model::StatePart& p : m.spec.state) {
        if (p.tiers == saguaro::model::Tier::host) continue;
        const uint64_t one = p.fixed_bytes + p.bytes_per_cell * (uint64_t) std::min<int64_t>(ctx, gives ? 4096 : 32768);
        // (two chats' room where the caches give the rest in chunks, as saguaro-qfn's SAGUARO_ELASTIC_IDLE budget)
        part[p.dev > 0 ? (size_t) p.dev : 0] += one * (uint64_t) (gives && e->gives_chunks() ? std::min<int64_t>(chats, 2) : (int64_t) chats);
    }
    for (size_t i = 0; i < part.size(); ++i)
        part[i] += seat_window_bytes(m.cfg, m.geometry, i ? cuts[i - 1] : 0, i < cuts.size() ? cuts[i] : m.geometry.g.n_layers, !gives);
    const uint64_t step_bytes = (uint64_t) (160 + 16 * std::min(24, 4 * chats)) << 20;   // (SAGUARO_VRAM_FLOOR_MIB, _BATCH_GRAPH_MIB)
    const bool search = split_open(m.cfg);
    // (a searched split may give a card more layers than the estimate these parts are laid out by: a quarter more)
    const uint64_t parts = *std::max_element(part.begin(), part.end());
    const uint64_t state = parts + (search ? parts / 4 : 0) + step_bytes;
    std::vector<std::string> args;
    std::string err;
    if (!m.cfg.mmproj.empty()) {   // (nothing starts here: the reader starts at the first picture)
        HostVision v;
        if (!host_vision(text.str(), v, err)) return Status::fail("qfn: " + err);
        QfnTower::Config c;
        c.exe = m.cfg.vision_exe;
        c.mmproj = m.cfg.mmproj;
        c.model = m.cfg.pack;
        c.n_embd = m.geometry.g.n_embd;
        c.gpu = v.gpu;
        c.max_tokens = v.max_tokens;
        c.min_tokens = v.min_tokens;
        c.threads = v.threads;
        c.no_pad = v.no_pad;
        c.idle_s = v.idle_s;
        c.loan = (uint64_t) std::max(0, v.loan_mib) << 20;
        try {
            m.tower = std::make_unique<QfnTower>(c);
        } catch (const std::exception& e) {
            return Status::fail(std::string("qfn: ") + e.what());
        }
    }
    if (!host_args(text.str(), m.cfg.pack, ctx, state, cuts, args, err, std::max(1, m.cfg.parallel), m.cfg.kv_window, m.cfg.drafter,
                   !m.cfg.mmproj.empty(), search, host_reserve_mib(0, e->least_reserve_mib(), (int64_t) (step_bytes >> 20))))
        return Status::fail("qfn: " + err);
    ExpertPlan plan;
    plan.book = in.ram;
    plan.ram_bytes = m.cfg.expert_ram_bytes;
    plan.cache_slots = m.cfg.cache_slots;
    plan.kept_bytes = state;
    plan.chats = std::max(1, m.cfg.parallel);
    e->expert_plan(plan);
    if (!e->load(args, chats, err)) return Status::fail("qfn: " + err);
    if (e->vocab() != m.spec.info.vocab)
        return Status::fail("qfn: the engine's vocabulary is " + std::to_string(e->vocab()) + ", the pack's " +
                            std::to_string(m.spec.info.vocab));
    if (search) {
        const std::vector<int64_t> at = e->split();
        if (at.size() != cuts.size())
            return Status::fail("qfn: the layer split's search placed " + std::to_string(at.size() + 1) + " of " +
                                std::to_string(cuts.size() + 1) + " cards; give the split with --layout");
        std::string text;
        for (const int64_t k : at) text += (text.empty() ? "" : ",") + std::to_string(k);
        m.cfg.layout = m.layout = text;
        m.spec = describe_config(m.cfg);
    }
    if (!e->bind_state(m.spec.state, chats + 1, err)) return Status::fail("qfn: " + err);
    uint64_t must = 0, experts = 0;
    for (const auto& w : m.spec.must) must += w.bytes;
    for (const auto& x : m.spec.experts) experts += (uint64_t) x.n * x.bytes_per_expert;
    std::fprintf(stderr, "[host] SAGUARO_QFN_HOST=1: QFN on the model host, %d chat(s) on %zu card(s), context %lld "
                         "(dense weights %.2f GiB, experts %.2f GiB)\n",
                 chats, cuts.size() + 1, (long long) ctx, (double) must / 1073741824.0, (double) experts / 1073741824.0);
    e->set_stop_flag(m.stop);
    m.engine = std::move(e);
    return {};
}

Status QfnModel::prefill(const saguaro::model::SeqView& row, std::span<const int32_t> chunk, saguaro::model::ReadCtx& ctx) {
    return p_->engine ? p_->engine->read(row, chunk, ctx) : Status::fail("qfn: prefill: not bound");
}

std::string QfnModel::bound_layout() const { return p_->layout; }

int QfnModel::read_chunk() const { return p_->engine ? (int) p_->engine->read_chunk() : 0; }
int64_t QfnModel::lone_read() const { return p_->engine ? p_->engine->lone_read() : 0; }
double QfnModel::read_turn_ms() const { return p_->engine ? p_->engine->read_turn_ms() : 0; }

bool QfnModel::reads_beside() const { return p_->engine && p_->engine->reads_beside(); }

Status QfnModel::read_begin(const saguaro::model::SeqView& row, std::span<const int32_t> chunk, saguaro::model::ReadCtx& ctx) {
    return p_->engine ? p_->engine->read_begin(row, chunk, ctx) : Status::fail("qfn: prefill: not bound");
}

bool QfnModel::read_landed() { return !p_->engine || p_->engine->read_landed(); }
int QfnModel::reads_together() const { return p_->engine ? p_->engine->reads_together() : 1; }
Status QfnModel::read_begin(std::span<ReadPart> parts) { return p_->engine ? p_->engine->read_begin(parts) : Status::fail("qfn: prefill: not bound"); }
int64_t QfnModel::short_read() const { return p_->engine ? p_->engine->short_read() : 0; }
bool QfnModel::read_part_over(ReadPart& part) { return p_->engine && p_->engine->read_part_over(part); }
bool QfnModel::reads_join() const { return p_->engine && p_->engine->reads_join(); }
bool QfnModel::read_join(ReadPart& part) { return p_->engine && p_->engine->read_join(part); }
Status QfnModel::read_finish() { return p_->engine ? p_->engine->read_finish() : Status{}; }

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
    if (p_->engine->begin(lane, step, out, err)) return {};
    return out.refused >= 0 && no_memory(err) ? Status::wait("qfn: " + err) : Status::fail("qfn: " + err);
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

bool QfnModel::land() { return !p_->engine || p_->engine->land(); }

void QfnModel::set_stop_flag(const std::atomic<bool>* flag) {
    p_->stop = flag;
    if (p_->engine) p_->engine->set_stop_flag(flag);
}

saguaro::model::spec::ModelDrafter* QfnModel::drafter() { return p_->engine ? p_->engine->drafter() : nullptr; }
uint64_t QfnModel::short_of(int dev, uint64_t bytes) { return p_->engine ? p_->engine->short_of(dev, bytes) : 0; }
uint64_t QfnModel::give_way(int dev, uint64_t bytes) { return p_->engine ? p_->engine->give_way(dev, bytes) : 0; }
uint64_t QfnModel::take_back(int dev, uint64_t bytes) { return p_->engine ? p_->engine->take_back(dev, bytes) : 0; }
uint64_t QfnModel::give_ram(uint64_t bytes) { return p_->engine ? p_->engine->give_ram(bytes) : 0; }
uint64_t QfnModel::expert_cache_held() const { return p_->engine ? p_->engine->expert_cache_held() : 0; }
int64_t QfnModel::expert_ram_held() const { return p_->engine ? p_->engine->expert_ram_held() : -1; }
void QfnModel::side_thread() const {
    if (p_->engine) p_->engine->side_thread();
}
void QfnModel::quiet() {
    if (p_->engine) p_->engine->quiet();
}
int64_t QfnModel::progress() const { return p_->engine ? p_->engine->progress() : -1; }
void QfnModel::stalled() {
    if (p_->engine) p_->engine->stalled();
}
vision::Tower* QfnModel::tower() { return p_->tower.get(); }

const Geometry& QfnModel::geometry() const { return p_->geometry; }

const saguaro::model::ModelSpec& QfnModel::spec() const { return p_->spec; }

}  // namespace saguaro::model::qfn
