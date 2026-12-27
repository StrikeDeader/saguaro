// models/ds4/ds4_runtime.cpp - the DS4 family's Model over today's engine (ds4_runtime.hpp).
#include "ds4_runtime.hpp"

#include "ds4/ds4_pack.hpp"
#include "ds4/ds4_room.hpp"
#include "ds4_model.hpp"
#include "ds4_startup.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <string>
#include <vector>

namespace saguaro::model::ds4 {

struct Ds4Model::Impl {
    ModelConfig cfg;
    Pack pack;
    StateLayout lay;
    std::string why;   // the pack does not read, or its shape is not served
    ModelSpec spec;
    maya::ds4::Model engine;
    bool bound = false;
    const std::atomic<bool>* stop = nullptr;
    CacheRoom room;    // of the plan's experts, what the engine left free for the conversations

    int engine_dev() const { return cfg.devices.empty() ? 0 : cfg.devices[0]; }

    // One card's regions of a conversation, in host_state()'s order.
    Status regions(const SeqView& row, int64_t end, maya::ds4::HostState& h, int32_t*& tail) const {
        const auto parts = row.kv.parts;
        if (parts.size() != spec.state.size())
            return Status::fail("ds4: a row of " + std::to_string(parts.size()) + " state parts, the model has " +
                                std::to_string(spec.state.size()));
        if (row.pos < 0 || end > engine.max_context())
            return Status::fail("ds4: positions " + std::to_string(row.pos) + " .. " + std::to_string(end) +
                                " are past the context of " + std::to_string(engine.max_context()));
        for (size_t i = 0; i < parts.size(); ++i) {
            const StatePart& p = spec.state[i];
            const PartRegion& r = p.tiers == Tier::host ? parts[i].host : parts[i].vram;
            if (r.base == nullptr || (p.fixed_bytes ? r.bytes < p.fixed_bytes : r.cells < end))
                return Status::fail("ds4: conversation " + std::to_string(row.conv) + "'s part " + p.name +
                                    " does not reach position " + std::to_string(end));
        }
        size_t at = 0;
        auto* rings = (uint8_t*) parts[at++].vram.base;
        for (size_t i = 0; i < lay.win_at.size(); ++i) {
            h.win.push_back(rings + lay.win_at[i]);
            h.c_kv.push_back(lay.comp_bytes[i] ? (float*) (rings + lay.kv_at[i]) : nullptr);
            h.c_score.push_back(lay.comp_bytes[i] ? (float*) (rings + lay.score_at[i]) : nullptr);
        }
        for (size_t j = 0; j < lay.sources.size(); ++j) h.ckv.push_back((uint8_t*) parts[at++].vram.base);
        for (const auto& s : lay.sources) h.ik.push_back(s.ik ? (uint8_t*) parts[at++].vram.base : nullptr);
        tail = lay.tail > 0 ? (int32_t*) parts[at].host.base : nullptr;
        return {};
    }
    Status attach(int slot, const SeqView& row, int64_t end, int32_t*& tail) {
        maya::ds4::HostState h;
        if (Status s = regions(row, end, h, tail); !s.ok) return s;
        std::string err;
        const int n = (int) std::min<int64_t>(lay.tail, row.pos);
        if (!engine.seq_attach(slot, h, row.pos, tail, n, err)) return Status::fail("ds4: " + err);
        return {};
    }
    Status window(const sample::LogitsWindow& w, int rows) const {
        if (w.rows == nullptr || w.n_rows < rows || w.width < 1 || w.vocab != spec.info.vocab)
            return Status::fail("ds4: the logits window (" + std::to_string(w.n_rows) + " rows of " +
                                std::to_string(w.vocab) + ") is not this step's");
        return {};
    }
};

Ds4Model::Ds4Model(const ModelConfig& cfg) : p_(std::make_unique<Impl>()) {
    Impl& p = *p_;
    p.cfg = cfg;
    p.spec = describe_host(cfg);
    if (p.spec.placement && p.spec.placement->devices.empty())
        p.why = p.spec.placement->notes.empty() ? "ds4: no placement" : p.spec.placement->notes.front();
    else if (!read_pack(cfg.pack, p.pack, p.why) || !state_layout(p.pack, p.lay, p.why))
        p.why = "ds4: " + p.why;
}

Ds4Model::~Ds4Model() = default;

Status Ds4Model::bind(const BindInput& in) {
    Impl& p = *p_;
    if (!p.why.empty()) return Status::fail(p.why);
    if (p.cfg.tp > 1) return Status::fail("ds4: tensor parallelism is not on the model host yet");
    // saguaro-ds4's own start-up, at this call: the host's CUDA start is before it, so a CUDA_MODULE_LOADING set here
    // comes too late (only DS4_MODULE_WARM and DS4_READ_HELP want one, both off)
    maya::ds4::startup_env();
    maya::ds4::Options o;
    o.pack = p.cfg.pack;
    o.max_context = p.cfg.max_context > 0 ? p.cfg.max_context : p.pack.g.trained_context;
    o.gpus = p.cfg.devices.empty() ? std::vector<int>{0} : p.cfg.devices;
    o.seqs = std::max(1, p.cfg.parallel);
    o.dspark = false, o.lookup = false, o.vision = false;
    maya::ds4::startup_profile(o, nullptr);
    o.profile_readonly = true;
    maya::ds4::startup_arch_defaults();
    maya::ds4::startup_reserve(o);
    // what the host allocates on the card after this load stays free of experts: every row's fixed parts, the per-cell
    // parts at the context (the plan's figure where there is one) with the largest one's copy while it grows, and
    // the logits window (the rows and a read's own cell)
    uint64_t fixed = 0, cell = 0, widest = 0;
    for (const StatePart& s : p.spec.state) {
        if (s.tiers == Tier::host) continue;
        fixed += s.fixed_bytes, cell += s.bytes_per_cell, widest = std::max(widest, s.bytes_per_cell);
    }
    uint64_t cells = cell * (uint64_t) o.max_context;
    if (in.plan != nullptr && !in.plan->devices.empty()) cells = std::max(cells, in.plan->devices[0].guarantee);
    o.host_state = true;
    o.host_ram_bytes = p.cfg.expert_ram_bytes;
    o.host_state_bytes = (int64_t) (fixed * (uint64_t) o.seqs + cells + widest * (uint64_t) o.max_context / 2 +
                                    (uint64_t) (o.seqs + 1) * (uint64_t) p.spec.info.vocab * 4 + (128ull << 20));
    const Work w = work_of(p.pack, p.lay, o.max_context, vram_of(p.cfg), p.cfg.parallel);
    o.host_chunk = (int) w.rows;
    if (!p.cfg.cache_slots.empty() && p.cfg.cache_slots[0] >= 0)
        o.host_cache_bytes = p.cfg.cache_slots[0] * (int64_t) p.pack.expert_max;
    std::string err;
    if (!p.engine.load(o, err)) return Status::fail("ds4: " + err);
    // the state the host was told about is the state the engine reads
    const maya::ds4::HostLayout h = p.engine.host_layout();
    bool same = h.win_bytes == p.lay.win_bytes && h.ckv_row == p.lay.ckv_row && h.ik_row == p.lay.ik_row &&
                h.tail == p.lay.tail && h.sources.size() == p.lay.sources.size() &&
                std::equal(h.comp_bytes.begin(), h.comp_bytes.end(), p.lay.comp_bytes.begin(), p.lay.comp_bytes.end());
    for (size_t j = 0; same && j < h.sources.size(); ++j)
        same = h.sources[j].layer == p.lay.sources[j].layer && h.sources[j].ratio == p.lay.sources[j].ratio &&
               h.sources[j].ik == p.lay.sources[j].ik;
    if (!same) return Status::fail("ds4: the engine's conversation state is not laid out as the host was told");
    p.engine.set_yield([this] { return p_->stop != nullptr && p_->stop->load(std::memory_order_relaxed); });
    // the plan's figures against the load's own (the ring's size is the measured link's: its most is what is planned)
    if (p.spec.placement && !p.spec.placement->devices.empty()) {
        const DevicePlace& d = p.spec.placement->devices[0];
        const maya::ds4::Model::HostUse u = p.engine.host_use();
        const uint64_t used = u.buffers + u.caches;
        const double mib = 1048576.0;
        std::fprintf(stderr, "[ds4] planned / loaded: weights %.1f / %.1f MiB, buffers %.1f / %.1f MiB (the ring %.1f of "
                             "them)%s; experts %.1f GiB on the card, %.1f GiB copied into RAM\n",
                     (double) d.weight_bytes / mib, (double) u.weights / mib, (double) d.work_bytes / mib, (double) used / mib,
                     (double) u.ring / mib, used > d.work_bytes + (16u << 20) ? " - MORE than planned (src/ds4/ds4_work_mem.hpp)" : "",
                     (double) u.experts / mib / 1024, (double) u.ram_experts / mib / 1024);
        if (o.host_cache_bytes >= 0) {
            const uint64_t planned = (uint64_t) std::min(p.cfg.cache_slots[0], p.pack.experts) * p.pack.expert_max;
            p.room.init(p.pack.expert_max, planned, u.experts);
            std::fprintf(stderr, "[ds4] the plan's experts at the load %.1f GiB: %.1f GiB of it stays free for the growing "
                                 "conversations; prompt chunks of at most %d tokens, their buffers %s\n",
                         (double) planned / mib / 1024, (double) p.room.left / mib / 1024, o.host_chunk,
                         w.lends ? "in expert slots" : "booked as the engine's own");
        }
    }
    p.bound = true;
    std::fprintf(stderr, "[ds4] on the model host: one card, %d rows, %lld tokens of context, %.1f MiB kept for the "
                         "conversations and the logits; no drafter, no pictures yet\n",
                 o.seqs, (long long) o.max_context, (double) o.host_state_bytes / (1 << 20));
    return {};
}

Status Ds4Model::prefill(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) {
    Impl& p = *p_;
    if (!p.bound) return Status::fail("ds4: not bound");
    if (chunk.empty()) return Status::fail("ds4: an empty prefill chunk");
    if (!ctx.pictures.empty()) return Status::fail("ds4: pictures are not on the model host yet");
    if (ctx.logits != nullptr)
        if (Status s = p.window(*ctx.logits, 1); !s.ok) return s;
    int32_t* tail = nullptr;
    if (Status s = p.attach(0, row, row.pos + (int64_t) chunk.size(), tail); !s.ok) return s;
    p.engine.seq_bind(0);
    std::string err;
    if (!p.engine.feed(chunk.data(), (int) chunk.size(), ctx.logits != nullptr ? 1 : 0, err) ||
        !p.engine.host_settle(true, err))
        return Status::fail("ds4: " + err);
    if (tail != nullptr) p.engine.seq_tail(0, tail, p.lay.tail);
    Status s;
    s.done = p.engine.fed();
    s.stopped = s.done < (int64_t) chunk.size();
    if (s.stopped || ctx.logits == nullptr) return s;
    if (!p.engine.logits_row(0, const_cast<float*>(ctx.logits->cell_at(0, 0)),
                             ctx.logits->where == sample::Where::kDevice, err))
        return Status::fail("ds4: " + err);
    return s;
}

Status Ds4Model::decode(const Step& step, StepOut& out) {
    Impl& p = *p_;
    if (!p.bound) return Status::fail("ds4: not bound");
    if (step.shape.width != 1) return Status::fail("ds4: drafts are not on the model host yet (a step of one token a row)");
    const int n = (int) step.rows.size();
    if (n < 1 || n > p.engine.seq_count() || step.tokens.size() < (size_t) n)
        return Status::fail("ds4: a step of " + std::to_string(n) + " rows, 1 to " +
                            std::to_string(p.engine.seq_count()) + " are served");
    if (Status s = p.window(out.logits, n); !s.ok) return s;
    std::vector<int> seqs((size_t) n);
    std::vector<int32_t*> tails((size_t) n, nullptr);
    for (int i = 0; i < n; ++i) {
        const SeqView& row = step.rows[(size_t) i];
        seqs[(size_t) i] = i;
        if (Status s = p.attach(i, row, row.pos + 1, tails[(size_t) i]); !s.ok) return s;
    }
    std::string err;
    bool ok;
    if (n == 1) {   // (a lone chat: the engine's own one-token step, as saguaro-ds4 takes it)
        p.engine.seq_bind(0);
        ok = p.engine.step(step.tokens[0], true, err);
    } else {
        ok = p.engine.step_multi(seqs.data(), step.tokens.data(), n, err);
    }
    if (!ok || !p.engine.host_settle(false, err)) return Status::fail("ds4: " + err);
    for (int i = 0; i < n; ++i) {
        if (tails[(size_t) i] != nullptr) p.engine.seq_tail(i, tails[(size_t) i], p.lay.tail);
        if (!p.engine.logits_row(i, const_cast<float*>(out.logits.cell_at(i, 0)),
                                 out.logits.where == sample::Where::kDevice, err))
            return Status::fail("ds4: " + err);
    }
    return {};
}

int Ds4Model::read_chunk() const { return p_->bound ? p_->engine.prompt_chunk() : 0; }

uint64_t Ds4Model::give_way(int dev, uint64_t bytes) { return dev == p_->engine_dev() ? p_->room.give(bytes) : 0; }

uint64_t Ds4Model::take_back(int dev, uint64_t bytes) { return dev == p_->engine_dev() ? p_->room.take(bytes) : 0; }

int64_t Ds4Model::expert_ram_held() const { return p_->bound ? (int64_t) p_->engine.host_use().ram_experts : -1; }
void Ds4Model::set_stop_flag(const std::atomic<bool>* flag) { p_->stop = flag; }

}  // namespace saguaro::model::ds4
