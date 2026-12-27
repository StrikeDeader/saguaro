// models/mm3/mm3_runtime.cpp - the family's Model over src/mm3's engine (mm3_runtime.hpp).  Without the engine (a
// CPU-only build, or cards below sm_70 alone) bind() refuses by name.
#include "mm3/mm3_runtime.hpp"

#include "mm3/mm3_spec.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <vector>

namespace saguaro::model::mm3 {

#if !defined(SAGUARO_MM3_ENGINE)

namespace {
class NoEngine final : public Model {
    static Status no() {
        return Status::fail("mm3: this build has no MiniMax-M3.1 engine (it needs CUDA for sm_70 or newer, or HIP)");
    }
public:
    Status bind(const BindInput&) override { return no(); }
    Status prefill(const SeqView&, std::span<const int32_t>, ReadCtx&) override { return no(); }
    Status decode(const Step&, StepOut&) override { return no(); }
};
}  // namespace

std::unique_ptr<Model> make_model(const ModelConfig&) { return std::make_unique<NoEngine>(); }

#else

namespace {

class Mm3Model final : public Model {
public:
    explicit Mm3Model(const ModelConfig& cfg) : cfg_(cfg) {}

    Status bind(const BindInput& in) override {
        std::string err;
        const auto shape = read_shape(cfg_.pack, err);
        if (!shape) return Status::fail("mm3: " + err);
        spec_ = describe(*shape, cfg_);
        if (!spec_.placement || spec_.placement->devices.empty())
            return Status::fail(spec_.placement && !spec_.placement->notes.empty() ? spec_.placement->notes.front() : "mm3: no placement");
        ctx_ = cfg_.max_context > 0 ? cfg_.max_context : shape->trained;
        ::mm3::Options o;
        o.pack = cfg_.pack;
        o.host_kv = true;
        o.max_ctx = (int) ctx_;
        o.seqs = std::max(1, cfg_.parallel);
        o.chunk = chunk_tokens();
        o.chunk_given = true;   // (the plan booked this chunk's buffers)
        o.staging = staging_slots();
        o.vision = false;
        o.kv_k = o.kv_v = kKvFmt;
        o.kv_rot = true;
        if (const char* f = ::mm3::env("MM3_PROFILE")) o.profile = f;
        const bool windowed = in.plan == nullptr || in.plan->kv_pinned > 0;   // (this family pins K/V for a window alone)
        for (const DevicePlace& d : spec_.placement->devices) {
            if (!o.gpus.empty()) o.layer_split.push_back(d.layers.begin);
            o.gpus.push_back(d.dev);
            int64_t n = -1;
            for (size_t i = 0; i < cfg_.cache_slots.size() && i < cfg_.devices.size(); ++i)
                if (cfg_.devices[i] == d.dev) n = cfg_.cache_slots[i];
            o.host_slots.push_back(load_slots(n, d.cache_slots, d.cache_slot_bytes, d.read_bytes, windowed));
        }
        o.host_gather = windowed ? gather_blocks(cfg_, ctx_, shape->g.blk) : 0;
        if (in.plan != nullptr) {
            uint64_t cell = 0;
            for (const StatePart& p : spec_.state) cell += p.bytes_per_cell;
            o.host_pool_gb = (double) pool_bytes(in.plan->expert_ram, in.plan->host_capacity, in.plan->kv_pinned,
                                                 cell * (uint64_t) ctx_ * (uint64_t) o.seqs) /
                             (double) (1u << 30);
        }
        auto e = std::make_unique<::mm3::Model>();
        if (!e->load(o, err)) return Status::fail("mm3: " + err);
        for (const std::string& l : e->info_lines()) std::fprintf(stderr, "[mm3] %s\n", l.c_str());
        if (e->vocab() != (int) spec_.info.vocab || e->seqs() != o.seqs) return Status::fail("mm3: the engine loaded another shape than declared");
        engine_ = std::move(e);
        return {};
    }

    uint64_t expert_ram() const override { return engine_ ? (uint64_t) (engine_->stats().pinned_gb * (double) (1u << 30)) : 0; }
    int read_chunk() const override { return engine_ ? engine_->chunk() : 0; }
    void set_stop_flag(const std::atomic<bool>* flag) override { stop_ = flag; }

    Status prefill(const SeqView& row, std::span<const int32_t> ids, ReadCtx& ctx) override {
        if (!engine_) return Status::fail("mm3: not bound");
        if (ids.empty()) return Status::fail("mm3: an empty prompt chunk");
        if (!ctx.pictures.empty()) return Status::fail("mm3: pictures are not on the model host yet");
        if (Status s = seat(0, row, (int64_t) ids.size()); !s.ok) return s;
        float* out = nullptr;
        if (ctx.logits != nullptr)
            if (Status s = window(*ctx.logits, 1, out); !s.ok) return s;
        engine_->bind(0);
        std::string err;
        const size_t n = ids.size(), step = (size_t) std::max(1, engine_->chunk());
        for (size_t a = 0; a < n; a += step) {
            if (a > 0 && stop_ != nullptr && stop_->load()) {
                Status s;
                s.stopped = true;
                s.done = (int64_t) a;
                return s;
            }
            const size_t m = std::min(step, n - a);
            const bool last = a + m == n && out != nullptr;
            if (!engine_->forward(ids.data() + a, (int) m, (int) (row.pos + (int64_t) a), last ? 1 : 0, last ? out : nullptr, err))
                return Status::fail("mm3: " + err);
        }
        return {};
    }

    Status decode(const Step& step, StepOut& out) override {
        if (!engine_) return Status::fail("mm3: not bound");
        const size_t n = step.rows.size();
        if (step.shape.width != 1) return Status::fail("mm3: drafts are not on the model host yet (a step of width 1)");
        if (n == 0 || n > (size_t) engine_->seqs() || step.tokens.size() < n)
            return Status::fail("mm3: a step of " + std::to_string(n) + " rows (at most " + std::to_string(engine_->seqs()) + ")");
        float* lg = nullptr;
        if (Status s = window(out.logits, (int) n, lg); !s.ok) return s;
        int seq[kMaxRows], pos[kMaxRows];
        for (size_t r = 0; r < n; ++r) {
            if (Status s = seat((int) r, step.rows[r], 1); !s.ok) return s;
            seq[r] = (int) r;
            pos[r] = (int) step.rows[r].pos;
        }
        std::string err;
        if (!engine_->forward_rows(step.tokens.data(), seq, pos, (int) n, lg, err)) return Status::fail("mm3: " + err);
        return {};
    }

    uint64_t give_way(int dev, uint64_t bytes) override { return engine_ ? engine_->give_way(dev, (size_t) bytes) : 0; }
    uint64_t take_back(int dev, uint64_t bytes) override { return engine_ ? engine_->take_back(dev, (size_t) bytes) : 0; }

private:
    // the row's state as the engine's sequence s, room for n tokens at its position
    Status seat(int s, const SeqView& row, int64_t n) {
        if (row.pos < 0 || row.pos + n > ctx_) return Status::fail("mm3: the context is full (" + std::to_string(ctx_) + ")");
        std::string err;
        if (!layer_caches(spec_, row.kv, row.pos, row.pos + n, caches_, err)) return Status::fail(err);
        if (!engine_->set_host_kv(s, caches_.data(), err)) return Status::fail("mm3: " + err);
        return {};
    }
    // the host's logits window: host memory (the placement's logits_dev -1), rows x 1 x vocab
    Status window(const sample::LogitsWindow& w, int rows, float*& out) const {
        if (w.where == sample::Where::kDevice) return Status::fail("mm3: the logits window is host memory, not a card's");
        if (w.rows == nullptr || w.n_rows < rows || w.width != 1 || w.vocab != (int) spec_.info.vocab)
            return Status::fail("mm3: the logits window does not hold " + std::to_string(rows) + " rows of the vocabulary");
        out = const_cast<float*>(w.cell_at(0, 0));   // (the runtime's buffer, written by the model: ARCH 3.1)
        return {};
    }

    ModelConfig cfg_;
    ModelSpec spec_;
    int64_t ctx_ = 0;
    std::unique_ptr<::mm3::Model> engine_;
    std::vector<::mm3::HostKv> caches_;
    const std::atomic<bool>* stop_ = nullptr;
};

}  // namespace

std::unique_ptr<Model> make_model(const ModelConfig& cfg) { return std::make_unique<Mm3Model>(cfg); }

#endif

}  // namespace saguaro::model::mm3
