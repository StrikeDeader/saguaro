// models/ling/ling_host.cu - Ling behind the model host's interface: ling::Model (src/ling) with the conversations'
// state in the host's regions.  A step runs its rows one after another, as saguaro-ling --parallel does.
#include "ling/ling_host.hpp"

#include "ling/ling_spec.hpp"
#include "ling_model.hpp"

#include <atomic>
#include <cstdio>
#include <exception>
#include <utility>

namespace saguaro::model::ling {
namespace {

class LingModel final : public Model {
public:
    explicit LingModel(ModelConfig cfg) : cfg_(std::move(cfg)) {}

    Status bind(const BindInput&) override {
        try {
            Facts f = read_facts(cfg_.pack);
            if (const std::string why = make_shape(f, cfg_, &shape_); !why.empty()) return Status::fail(why);
            state_parts(f.c, shape_.split, shape_.devices, shape_.q8, shape_.ctx, &index_);
            ::ling::Options o;
            o.host_state = true;
            o.host_rows = std::max(1, cfg_.parallel);
            o.ctx = (int) shape_.ctx;
            o.kv_q8 = shape_.q8;
            if (cfg_.expert_ram_bytes >= 0) o.ram_cap_gib = (double) cfg_.expert_ram_bytes / (double) (1ull << 30);
            o.prefill_chunk = shape_.chunk;
            o.gpus = shape_.devices;
            o.auto_sort_gpus = false;   // (the plan's cards, in its order)
            for (const LayerRange& r : shape_.split) o.layer_split.push_back(r.end - r.begin);
            for (size_t i = 0; i < shape_.devices.size(); ++i) {
                const int64_t slots = i < cfg_.cache_slots.size() ? cfg_.cache_slots[i] : -1;
                o.host_pool_bytes.push_back(slots < 0 ? -1.0 : (double) slots * (double) f.max_blob);
            }
            engine_ = std::make_unique<::ling::Model>(cfg_.pack, o);
            engine_->host_stop(stop_);
            const Placement pl = placement_of(f, shape_, cfg_);
            for (size_t i = 0; i < pl.devices.size(); ++i) {
                const DevicePlace& d = pl.devices[i];
                const int64_t slots = i < cfg_.cache_slots.size() && cfg_.cache_slots[i] >= 0
                                          ? std::min(cfg_.cache_slots[i], d.cache_slots) : d.cache_slots;
                std::fprintf(stderr, "[ling] card %d: the engine allocated %.2f GiB, the plan booked %.2f GiB\n", d.dev,
                             (double) engine_->host_dev_bytes((int) i) / (double) (1ull << 30),
                             (double) (d.weight_bytes + d.work_bytes + (uint64_t) slots * d.cache_slot_bytes) / (double) (1ull << 30));
                std::fprintf(stderr, "[ling] card %d: %.1f MiB of pinned RAM for its buffers, the plan booked %.1f MiB\n", d.dev,
                             (double) engine_->host_pinned_bytes((int) i) / (double) (1ull << 20), (double) d.host_bytes / (double) (1ull << 20));
            }
            std::fprintf(stderr, "[ling] the experts' copies in RAM take %.2f GiB", (double) engine_->host_ram_bytes() / (double) (1ull << 30));
            if (cfg_.expert_ram_bytes >= 0) std::fprintf(stderr, ", the plan booked %.2f GiB", (double) cfg_.expert_ram_bytes / (double) (1ull << 30));
            std::fprintf(stderr, "\n[ling] %s\n", engine_->info().c_str());
            vocab_ = engine_->cfg().vocab;
            return {};
        } catch (const std::exception& e) {
            engine_.reset();
            return Status::fail(std::string("ling: ") + e.what());
        }
    }

    Status prefill(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) override {
        if (chunk.empty()) return {};
        if (!ctx.pictures.empty()) return Status::fail("ling: pictures are not on the model host yet");
        return run(row, (int64_t) chunk.size(), [&]() -> int64_t {
            const float* lg = engine_->prefill(chunk.data(), (int) chunk.size(), (int) row.pos);
            const int64_t done = engine_->host_read();
            if (ctx.logits && done == (int64_t) chunk.size()) copy_logits(lg, *ctx.logits, 0);
            return done;
        });
    }

    Status decode(const Step& step, StepOut& out) override {
        if (step.shape.width != 1) return Status::fail("ling: a step of more than one token a row is not on the model host yet");
        if (step.rows.size() > step.tokens.size()) return Status::fail("ling: a step with fewer tokens than rows");
        for (size_t r = 0; r < step.rows.size(); ++r) {
            const SeqView& row = step.rows[r];
            const Status s = run(row, 1, [&]() -> int64_t {
                copy_logits(engine_->step(step.tokens[r], (int) row.pos), out.logits, (int) r);
                return 1;
            });
            if (!s.ok) return s;
        }
        return {};
    }

    // Two or more cards take turns on a chunk's blocks: enough of them that the later cards are not idle.
    int read_chunk() const override { return shape_.devices.size() > 1 ? shape_.chunk * 2 * (int) shape_.devices.size() : shape_.chunk; }

    int64_t expert_ram_held() const override { return engine_ ? (int64_t) engine_->host_ram_bytes() : -1; }
    uint64_t give_way(int dev, uint64_t bytes) override {
        try {
            return engine_ ? engine_->host_give_way(dev, (size_t) bytes) : 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[ling] card %d: the expert pool could not give way: %s\n", dev, e.what());
            return 0;
        }
    }

    uint64_t take_back(int dev, uint64_t bytes) override {
        try {
            return engine_ ? engine_->host_take_back(dev, (size_t) bytes) : 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[ling] card %d: the expert pool could not grow back: %s\n", dev, e.what());
            return 0;
        }
    }

    // (a stop ends a read of several cards between blocks; a client's cancel is seen between read calls, by the host)
    void set_stop_flag(const std::atomic<bool>* flag) override {
        stop_ = flag;
        if (engine_) engine_->host_stop(flag);
    }

private:
    // One call on one conversation: its state bound, its position checked, `fn` (the tokens it did), then the position
    // moved on by those: fewer than `n` is a call the host stopped, whose tokens stand.  A call
    // that failed half way leaves the recurrent state unusable: only a call at 0 is taken after it.
    template <class Fn>
    Status run(const SeqView& row, int64_t n, Fn&& fn) {
        if (!engine_) return Status::fail("ling: not bound");
        if (row.pos < 0 || row.pos + n > shape_.ctx)
            return Status::fail("ling: positions " + std::to_string(row.pos) + ".." + std::to_string(row.pos + n) + " are past the context");
        std::vector<LayerState> ls;
        if (const std::string why = layer_states(engine_->cfg(), shape_.split, index_, row.kv, row.pos + n, &ls); !why.empty())
            return Status::fail(why);
        const PartRegion& mr = row.kv.parts[(size_t) index_.meta].host;
        if (!mr.base || mr.bytes < sizeof(StateMeta)) return Status::fail("ling: no room for the state's position");
        StateMeta& meta = *(StateMeta*) mr.base;
        if (row.pos != 0 && row.pos != meta.len)
            return Status::fail("ling: conversation " + std::to_string(row.conv) + " stands at " + std::to_string(meta.len) +
                                " positions; a call at " + std::to_string(row.pos) + " is neither its next position nor 0");
        const int64_t end = row.pos + n;
        const RowLevel level = row_level(index_, row.kv, row.pos);
        if (level == kMixed)
            return Status::fail("ling: conversation " + std::to_string(row.conv) +
                                " failed while its rows moved to another rope level: only a call at 0 is taken");
        try {
            ::ling::Model::HostState h;
            for (const LayerState& l : ls) {
                h.lat.push_back(l.lat);
                h.k_pe.push_back((uint16_t*) l.k_pe);
                h.state.push_back((float*) l.state);
                h.conv.push_back((float*) l.conv);
            }
            meta.len = -1;
            const bool turns = engine_->host_turns_rows(row.pos, end, level);
            if (turns) set_row_level(index_, row.kv, 0, row.pos, kMixed);
            engine_->host_bind(h, row.pos, end, level);
            if (row.pos == 0) engine_->reset();
            const int64_t done = fn();
            engine_->host_sync();
            set_row_level(index_, row.kv, turns ? 0 : row.pos, row.pos + done, engine_->rope_level() ? kYarn : kPlain);
            meta.len = row.pos + done;
            if (done < n) return Status{true, "", true, done};
            return {};
        } catch (const std::exception& e) {
            return Status::fail(std::string("ling: ") + e.what());
        }
    }

    // The engine's logits row into the host's window, complete on return.
    void copy_logits(const float* lg, const sample::LogitsWindow& w, int row) {
        if (!lg || !w.rows || row >= w.n_rows || w.vocab < vocab_) throw std::runtime_error("no logits row for the step");
        const cudaStream_t s = engine_->output_stream();
        cudaSetDevice(engine_->output_dev());
        cudaError_t e = cudaMemcpyAsync((void*) w.cell_at(row, 0), lg, (size_t) vocab_ * sizeof(float), cudaMemcpyDefault, s);
        if (e == cudaSuccess) e = cudaStreamSynchronize(s);
        if (e != cudaSuccess) throw std::runtime_error(std::string("copying the logits: ") + cudaGetErrorString(e));
    }

    ModelConfig cfg_;
    Shape shape_;
    PartIndex index_;
    int vocab_ = 0;
    const std::atomic<bool>* stop_ = nullptr;
    std::unique_ptr<::ling::Model> engine_;
};

}  // namespace

std::unique_ptr<Model> make_model(const ModelConfig& cfg) { return std::make_unique<LingModel>(cfg); }

}  // namespace saguaro::model::ling
