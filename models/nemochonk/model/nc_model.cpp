// models/nemochonk/model/nc_model.cpp - the NemoChonk family's Model (nc_model.hpp): the weights bound from the
// GGUF (either name scheme - N0.2's loader maps both, Q8; the release's two-file layout: the MTP block's tensors
// from the second file, cfg_.mtp_pack, when the pack carries none), the forward pass over a batch of rows, the
// GDP layer (projections, conv, the recurrence by token steps or the chunked WY scan, the gated norm), the DSA
// layer (the indexer's scores and picks over the row's own store, the sparse MQA), the MoE / dense FFNs, the
// head, the MTP head's entries behind the trunk and its draft chain.  Every op is an N0 library's (nc_ops.hpp
// says which).
#include "nemochonk/model/nc_model.hpp"

#include "nemochonk/kernels/gdp_chunk.hpp"
#include "nemochonk/kernels/hc.hpp"
#include "nemochonk/kernels/mm.hpp"
#include "nemochonk/kernels/nc_fuse.hpp"
#include "nemochonk/kernels/scratch_moves.hpp"
#include "nemochonk/kernels/step_tab.hpp"
#include "nemochonk/model/nc_lanes.hpp"
#include "nemochonk/model/nc_spec.hpp"
#include "nemochonk/model/nc_split.hpp"
#include "nemochonk/moe/moe.hpp"
#include "nemochonk/moe/moe_cpu_lane.hpp"
#include "nemochonk/moe/moe_lane_pool.hpp"
#include "nemochonk/moe/moe_lane_split.hpp"
#include "nemochonk/mtp/mtp.hpp"

#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <set>
#include <thread>
#include <utility>
#include <atomic>
#include <mutex>
#include <exception>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace nemochonk::model {

namespace k = nemochonk::kernels;

// ---------------------------------------------------------------------------------------------- the weights
struct NcModel::Weights {
    // One group member's view of a block's tensors (PLAN-nc-speed-ep's runtime walk): the replicated tensors
    // whole on the member's card, the group's plan's cut tensors (nc_tp_comm.hpp's nc_tp_plan) as the
    // member's share.  Blk::mem holds one per the block's stage's member (1 for single / layer_split); the
    // MTP block's mem[0] is the last stage's rank 0's, whole.  hl / Cl / f_n are the member's local geometry
    // (the whole geometry when the block does not run split).
    struct MW {
        const float *attn_read = nullptr, *attn_write = nullptr, *attn_mix = nullptr;
        const float *ffn_read = nullptr, *ffn_write = nullptr, *ffn_mix = nullptr, *moe_read = nullptr;
        const float *attn_norm = nullptr, *ffn_norm = nullptr, *pre_exp_norm = nullptr;
        const float *qn_w = nullptr, *qn_b = nullptr, *kn_w = nullptr, *kn_b = nullptr;
        ops::Mat iq, ik, iw;   // the DSA indexer (replicated: both members run it on the replicated residual)
        // the mixer's / dense FFN's projections: the member's cut under a TP group, whole otherwise
        ops::Mat q, kk, v, o, gate, alpha, beta, up, down;
        const float *conv_w = nullptr, *ssm_a = nullptr, *dt_bias = nullptr, *ssm_norm = nullptr;
        int64_t hl = 0;   // the member's heads (h / tp; h when the block does not run split)
        int64_t Cl = 0;   // the member's local qkv channels (GDP; 0 when the block does not run split)
        int64_t f_n = 0;  // the dense FFN's local rows (0: no dense FFN on the block)
    };
    struct Blk {
        int index = -1;
        char mixer = 'g', ffn = 'n';
        bool mtp = false;
        int slot = -1;   // the GDP or attention slot (logical for the trunk; the MTP block's is its flat slot)
        std::vector<MW> mem;
        ops::MoeLayerPtr moe;
        int expert_li = -1;                       // the residency's layer (N1.3), -1 = the experts on the card
        // the pair split (nc_split.hpp): the projections' rows over this stage's card and its P2P partner; set,
        // the Mats above keep the full shapes and no rows (w null).  The layer split's pair mechanism - not
        // under a TP group (PLAN-nc-speed-ep's walk runs the block's members together, not across stages).
        std::unique_ptr<NcSplit> sp_in, sp_o, sp_up, sp_down;
        ops::Mat eh;                              // MTP
        const float *enorm = nullptr, *hnorm = nullptr, *shn = nullptr;
    };
    std::vector<Blk> blk;
    int mtp_blk = -1;
    ops::Mat head;
    ops::Mat draft_head{};   // the draft vocabulary's head rows on the drafter's card (w null: none)
    // the head's vocab rows split over the stages' cards (a layer split: each card reads a quarter of the 0.86 GB
    // a token instead of the last card all of it); empty: the head on head_dev alone
    struct HeadPart {
        int dev = 0;
        int64_t row0 = 0;
        ops::Mat m;
        dev::Buf h, lg;   // the broadcast h tile and the part's logits tile (kHeadTile rows)
        dev::Buf back[16];   // on the calling stage's card (index): the part's logits tile back
        void* ev = nullptr;  // on dev: the part's tile is back
    };
    void* head_ev[16] = {};  // on each calling card: its h tile is ready
    std::vector<HeadPart> head_parts;
    const float *head_read = nullptr, *out_norm = nullptr;
    const uint8_t* emb = nullptr;
    uint32_t emb_type = 0;
    size_t emb_row = 0;
    std::deque<std::vector<float>> host;   // the decoded small tensors (host copies; moe reads two of them)
    std::deque<dev::Buf> bufs;             // the backend's copies
};

struct NcModel::MoeJob {
    std::vector<int32_t> ids;
    std::vector<float> latent, slots;
    std::thread lane;
    std::thread stream;   // the copy thread (stream_in); j.lane is the lane's work thread
    // one error slot per work thread: a partial layer runs the lane and the stream concurrently,
    // so they must not both write one slot; moe_finish joins both, then rethrows
    std::exception_ptr lane_err, stream_err;
    bool any_lane = false;
    std::vector<char> streamed;   // partial streaming: the layer's experts this chunk streamed (else empty)
    const uint8_t* const* stream_tab = nullptr;   // the read's streamed tables (up | down) on the card, else null
    bool on_card = false;   // a decode step over a fully resident layer: the picks never leave the card
};

// A prompt read's non-resident experts streamed to the layer's card instead of the CPU lane (QFN's prefill
// schedule: engines/qfn/src/prefill/prefill.cpp's routed-expert upload through a pinned ring on a copy stream,
// the layer split's path there - its CPU share is a one-card option).  Per card: two stage buffers in turn (a
// layer's experts may still be reading one while the next layer fills the other), their pointer tables, the copy
// stream and a pinned ring.
struct NcStreamStage {
    dev::Buf stage[2], tab[2];
    int turn = 0;
    void* stream = nullptr;
    void* pin = nullptr;
    size_t pin_bytes = 0;
    ~NcStreamStage() {
        dev::stream_free(stream);
        dev::free_pinned(pin);
    }
};

namespace {

int64_t numel(const maya::TensorInfo& t) { return (int64_t) t.elements(); }

}  // namespace

// --------------------------------------------------------------------------------------------- the drafter
namespace {
class NcDrafter final : public sm::spec::ModelDrafter {
public:
    explicit NcDrafter(NcModel& m) : m_(m) {}
    sm::DraftKind kind() const override { return sm::DraftKind::mtp; }
    int max_drafts() const override { return std::max(1, m_.layout().max_window - 1); }
    bool width_by_cost() const override { return true; }
    sm::Status propose(std::span<const sm::spec::DraftReq> reqs, sm::spec::DraftOut& out) override {
        return m_.draft_rows(reqs, max_drafts(), out.stride, out.tokens, out.q, out.n);
    }

private:
    NcModel& m_;
};
}  // namespace

// ------------------------------------------------------------------------------------------------- set up
namespace {
std::atomic<int>& live_models() {
    static std::atomic<int> n{0};
    return n;
}
}  // namespace

NcModel::NcModel(sm::ModelConfig cfg, NcOptions opt, const NcPlacement* placement)
    : cfg_(std::move(cfg)), opt_(opt), stream_w_(opt.res.stream_per_card) {
    ++live_models();
    if (placement) {
        place_ = *placement;
        have_place_ = true;
    }
}
NcModel::~NcModel() {   // the ops' scratch, the MoE arenas and the pair split's staging, with the last model
    for (auto& ring : emb_slot_)
        for (EmbSlot& s : ring) {
            try {
                if (s.used) dev::event_host_wait(s.ev);
            } catch (...) {   // (a failed card: the engine ends for it already)
            }
            dev::event_free(s.ev);
            dev::free_pinned(s.pin);
        }
    for (void* e : pass_ev_) dev::event_free(e);
    if (const char* p = std::getenv("NEMOCHONK_SAVE_PROFILE"); p && *p && experts_) {
        experts_->save_profile(p);
        if (dev::switches().count_use) {
            experts_->save_profile(std::string(p) + ".steps", 1);
            experts_->save_profile(std::string(p) + ".reads", 2);
        }
    }
    if (--live_models() > 0) return;
    for (const auto& st : stages_) {
        dev::OnDevice on(st.dev);
        ops::scratch_release();
    }
    NcSplit::release();
    ops::release_scratch();
}

float* NcModel::f(int slot, size_t n) { return static_cast<float*>(raw(slot, n * sizeof(float))); }
// The planned carve (nc_scratch.hpp): a slot past its plan is a shape the bind did not plan - refused by name,
// never grown on the step's path.
void* NcModel::raw(int slot, size_t bytes) {
    StageRt& st = stages_[(size_t) cur_];
    if (bytes > st.plan.cap[(size_t) slot])
        throw std::runtime_error("nemochonk: scratch slot " + std::to_string(slot) + " asks " + std::to_string(bytes) +
                                 " B, the plan holds " + std::to_string(st.plan.cap[(size_t) slot]) +
                                 " (a shape past max_chunk / max_rows x max_width / max_context)");
    return st.base + st.plan.off[(size_t) slot];
}

void NcModel::to_stage(int s) { to_member(stage_first(s)); }

void NcModel::to_member(int m) {
    cur_ = m;
    dev::set_device(stages_[(size_t) m].dev);
}

void NcModel::stage_scratch(const sm::ScratchView* sv) {
    for (StageRt& st : stages_) {
        st.base = st.own.as<char>();
        if (sv && sv->ptr && sv->bytes >= st.plan.total && (!dev::on_device() || sv->dev == st.dev))
            st.base = static_cast<char*>(sv->ptr);
    }
}

std::vector<uint64_t> NcModel::stage_weight_bytes() const {
    std::vector<uint64_t> v;
    for (const StageRt& st : stages_) v.push_back(st.weights);
    return v;
}

size_t NcModel::handoff_bytes() const {
    size_t n = 0;
    for (const auto& hs : handoffs_)
        for (const auto& h : hs) n += h ? h->moved() : 0;
    return n;
}

sm::spec::ModelDrafter* NcModel::drafter() { return mtp_on_ ? drafter_.get() : nullptr; }

size_t NcModel::weight_device_bytes() const {
    if (!w_ || !dev::on_device()) return 0;
    size_t n = 0;
    for (const StageRt& st : stages_) n += st.weights;
    return n;
}

sm::Status NcModel::bind(const BindInput& in) {
    try {
        loaded_ = std::make_unique<loader::Loaded>(loader::load(cfg_.pack, "", "", ""));
        // The release's two-file layout: the pack carries no MTP tensors and mtp_pack names the MTP block's own
        // GGUF. The block is appended to the geometry (the block walk and the state layout see it as the last
        // attention slot); its tensors resolve from the second file below. A pack that carries the MTP block
        // keeps it and ignores mtp_pack.
        if (!loaded_->geo.has_mtp && !cfg_.mtp_pack.empty()) {
            mtp_loaded_ = std::make_unique<loader::MtpLoaded>(loader::load_mtp(cfg_.mtp_pack, loaded_->geo));
            loaded_->geo = loader::with_mtp_block(loaded_->geo);
        }
        const loader::Geometry& g = loaded_->geo;
        costs_ = price(*loaded_, mtp_loaded_.get());
        costs_.head_split = head_split_on(costs_.head_type, costs_.head_in);
        if (cfg_.drafter && g.has_mtp) costs_.head += draft_vocab_bytes(costs_.head_type, costs_.head_in, costs_.head_rows);
        costs_.pair_split = pair_split_on();
        costs_.ep = ep_on();
        if (!have_place_) {
            // exec's plan when the runtime handed one (its cards in stage order, the cut priced by bytes), else
            // the config's device set as describe() placed it (place_config: one card for one device)
            std::string why;
            if (in.exec && !in.exec->stages.empty()) {
                ex::TopologyFacts topo;
                for (const ex::StagePlan& st : in.exec->stages)
                    for (int d : st.devs) topo.devices.push_back(ex::DeviceFact{d, "", 0, -1, 0, 0});
                why = place(costs_, *in.exec, topo, NcPlaceOpts{}, &place_);
            } else {
                why = place_config(cfg_, costs_, g, &place_, serving_balance(cfg_, g));
            }
            if (!why.empty()) return sm::Status::fail("nemochonk bind: " + why);
        }
        if (place_.n_trunk != g.n_trunk() || place_.stages.empty() || place_.stages.back().b1 != g.n_trunk())
            return sm::Status::fail("nemochonk bind: the placement does not cover the pack's " +
                                    std::to_string(g.n_trunk()) + " trunk blocks");
        if (dev::on_device())
            for (const NcStage& st : place_.stages)
                if (st.dev < 0 || st.dev >= dev::device_count())
                    return sm::Status::fail("nemochonk bind: the placement names card " + std::to_string(st.dev) + " of " +
                                            std::to_string(dev::device_count()));
        // PLAN-nc-speed-ep's TP walk: the placement's groups are one width (tp / tp-stages book alike).
        // The layer split's NcSplit pair split is the layer split's - a TP group's members run the block
        // together, not across stages - so the booking prices it off.  The expert parallel IS wired within
        // the group's pair (the MoE build's far assignment below: the group's rank 1 holds the pool pick's
        // share of each MoE layer's routed experts, both compute their picks at once, one in-pair combine),
        // so it stays priced on.
        tp_w_ = 1;
        for (const NcStage& st : place_.stages)
            if (st.n_members() > 1) {
                if (tp_w_ > 1 && st.tp != tp_w_)
                    return sm::Status::fail("nemochonk bind: the placement's TP groups are not one width (" +
                                            std::to_string(tp_w_) + " and " + std::to_string(st.tp) + ")");
                tp_w_ = st.tp;
            }
        if (tp_w_ > 1) costs_.pair_split = false;
        if (g.n_kv_heads != 1) return sm::Status::fail("nemochonk: the sparse attention is MQA (one K/V head)");
        geo_.E = g.dim;
        geo_.S = g.n_stream;
        geo_.V = g.vocab_size;
        geo_.H = g.hidden_dim;
        geo_.eps = (float) g.norm_eps;
        geo_.dsa_eps = (float) g.idx_norm_eps;
        geo_.gs.d = g.gdp_qk_dim;
        geo_.gs.h = g.gdp_qk_heads;
        geo_.gs.v = g.gdp_v_dim;
        geo_.gs.r = g.num_householder;
        geo_.gs.conv = g.conv_kernel;
        geo_.C = k::gdp_channels(geo_.gs);
        geo_.decay_floor = g.has_decay_min && g.decay_min < 0;
        geo_.decay_lo = g.decay_min;
        geo_.clamp = (float) g.relu2_clamp_scale;
        geo_.nh = (int) g.n_heads;
        geo_.hd = (int) g.head_dim;
        geo_.ih = (int) g.idx_heads;
        geo_.idim = (int) g.idx_dim;
        geo_.topk = (int) g.idx_topk;
        geo_.blocks = g.blocks;
        geo_.n_trunk = g.n_trunk();
        geo_.has_mtp = g.has_mtp;
        if (geo_.C != g.gdp_channels()) return sm::Status::fail("nemochonk: the GDP channel count disagrees");
        // host-pictures-141 step 2: the family's vision tower, by name (cfg_.mmproj - the catalog's pin,
        // written into the host's config by setup).  Absent: the family serves no pictures and the spec's
        // vision fact is off (describe() asks the same question).  A file that is there but not a readable
        // mmproj refuses the bind by name.
        if (!cfg_.mmproj.empty()) {
            std::error_code ec;
            if (!std::filesystem::is_regular_file(cfg_.mmproj, ec))
                return sm::Status::fail("nemochonk: the mmproj " + cfg_.mmproj + " is not a file");
            try {
                vision_ = std::make_unique<NcTower>(cfg_.mmproj);
            } catch (const std::exception& e) {
                return sm::Status::fail(std::string("nemochonk: the mmproj cannot be read - ") + e.what());
            }
            if (vision_->geo().n_out != geo_.E)
                return sm::Status::fail("nemochonk: the mmproj's adapter writes " +
                                        std::to_string(vision_->geo().n_out) + "-wide rows, the model's embedding is " +
                                        std::to_string(geo_.E) + "-wide");
        }
        mtp_on_ = cfg_.drafter && g.has_mtp;
        layout_ = make_layout(g, opt_.kv_f32_ref, opt_.kv_f32_ref || opt_.keys_f32_ref, mtp_on_, opt_.windows,
                              opt_.max_width, tp_w_);
        part_devs_ = part_devices(layout_, place_);
        // the flattened member runtimes: one per card a stage names (PLAN-nc-speed-ep's walk drives a
        // stage's members through their own scratch and cards; single / layer_split: one a stage)
        stages_.clear();
        stage_first_.assign(place_.stages.size(), 0);
        int nrt = 0;
        {
            int at = 0;
            for (size_t si = 0; si < place_.stages.size(); ++si) {
                stage_first_[si] = at;
                at += place_.stages[si].n_members();
            }
            nrt = at;
        }
        stages_.resize((size_t) nrt);
        handoffs_.resize(place_.stages.size());
        tp_flags_.assign(place_.stages.size(), {});
        tp_peers_.assign(place_.stages.size(), {});
        const int64_t ctx = opt_.max_context > 0 ? opt_.max_context : cfg_.max_context > 0 ? cfg_.max_context : g.context;
        std::vector<size_t> mem0;
        auto took = [&](const char* what) {   // (the first call only looks)
            if (!dev::mem_log()) return;
            std::string line;
            size_t i = 0;
            for (const NcStage& st : place_.stages)
                for (int r = 0; r < st.n_members(); ++r, ++i) {
                    size_t fr = 0, tot = 0;
                    dev::mem_info(st.member_dev(r), &fr, &tot);
                    if (mem0.size() <= i) mem0.push_back(fr);
                    line += " " + std::to_string(((int64_t) mem0[i] - (int64_t) fr) >> 20);
                    mem0[i] = fr;
                }
            if (what) std::fprintf(stderr, "[nemochonk] took %-22s%s MiB\n", what, line.c_str());
        };
        took(nullptr);
        for (size_t si = 0; si < place_.stages.size(); ++si) {
            const NcStage& ps = place_.stages[si];
            const ScratchShape sh = stage_shape(g, ps.b0, ps.b1, si + 1 == place_.stages.size(),
                                                std::max(opt_.max_chunk, opt_.max_rows * opt_.max_width), opt_.max_rows,
                                                ctx, opt_.score_budget);
            for (int r = 0; r < ps.n_members(); ++r) {
                StageRt& rt = stages_[(size_t) stage_first_[si] + r];
                rt.dev = ps.member_dev(r);
                rt.stage = (int) si;
                rt.rank = r;
                rt.plan = plan_scratch(g, sh);
                dev::OnDevice on(rt.dev);
                rt.own = dev::Buf(rt.plan.total);
                rt.base = rt.own.as<char>();
            }
            if (si + 1 < place_.stages.size()) {
                const NcStage& nx = place_.stages[si + 1];
                std::vector<std::unique_ptr<NcHandoff>>& hv = handoffs_[si];
                for (int r = 0; r < nx.n_members(); ++r)   // the hand-off reaches every member of the next stage
                    hv.push_back(std::make_unique<NcHandoff>(ps.handoff, ps.dev, nx.member_dev(r)));
            }
        }
        took("walk scratch");
        int up_rt = stage_first_.empty() ? 0 : stage_first_.back();   // the member runtime the uploads count to

        w_ = std::make_unique<Weights>();
        Weights& W = *w_;
        const maya::GgufFile& file = *loaded_->file;
        // A tensor resolves from the main pack, or from the MTP file when the two-file layout put it there; the
        // pair carries the owning file so tensor_data reads the right mapping (the MoE rows point into them).
        auto resolve = [&](const std::string& n) -> const std::pair<const maya::GgufFile*, const maya::TensorInfo*> {
            auto it = loaded_->tensors.find(n);
            if (it != loaded_->tensors.end() && it->second) return {loaded_->file.get(), it->second};
            if (mtp_loaded_) {
                auto j = mtp_loaded_->tensors.find(n);
                if (j != mtp_loaded_->tensors.end() && j->second) return {mtp_loaded_->file.get(), j->second};
            }
            return {nullptr, nullptr};
        };
        auto info = [&](const std::string& n) -> const maya::TensorInfo& {
            auto r = resolve(n);
            if (!r.second) throw std::runtime_error("no tensor " + n);
            return *r.second;
        };
        auto has = [&](const std::string& n) { return resolve(n).second != nullptr; };
        auto tdata = [&](const std::string& n) -> const uint8_t* {
            auto r = resolve(n);
            return r.first->tensor_data(*r.second);
        };
        auto hostvec = [&](const std::string& n) -> const float* {
            const maya::TensorInfo& t = info(n);
            std::vector<float>& h = W.host.emplace_back((size_t) numel(t));
            if (!moe::type_supported(t.type) && t.type != moe::kTypeF16)
                throw std::runtime_error(n + ": no decode for ggml type " + std::to_string(t.type));
            moe::decode_row(t.type, tdata(n), h.size(), h.data());
            return h.data();
        };
        auto put = [&](const std::vector<float>& h) -> const float* {
            W.bufs.push_back(dev::upload(h.data(), h.size() * sizeof(float)));
            if (dev::on_device()) stages_[(size_t) up_rt].weights += W.bufs.back().size();
            return W.bufs.back().as<const float>();
        };
        auto vec = [&](const std::string& n) -> const float* {
            hostvec(n);
            return put(W.host.back());
        };
        // a decoded f32 vector's slice / gathered rows uploaded (the per-head vectors and the conv's channel
        // gather under a TP group: ssm_a / ssm_dt.bias's head slice, ssm_conv1d's local channels)
        auto vec_slice = [&](const std::string& n, int64_t i0, int64_t n_i) -> const float* {
            hostvec(n);
            const std::vector<float>& h = W.host.back();
            return put(std::vector<float>(h.begin() + i0, h.begin() + i0 + n_i));
        };
        auto vec_gather = [&](const std::string& n, const std::vector<std::pair<int64_t, int64_t>>& segs,
                              int64_t row_floats) -> const float* {
            hostvec(n);
            const std::vector<float>& h = W.host.back();
            int64_t nr = 0;
            for (const auto& s : segs) nr += s.second;
            std::vector<float> out((size_t) nr * (size_t) row_floats);
            size_t at = 0;
            for (const auto& [r0, cnt] : segs) {
                std::memcpy(out.data() + at, h.data() + (size_t) r0 * (size_t) row_floats,
                            (size_t) cnt * (size_t) row_floats * sizeof(float));
                at += (size_t) cnt * (size_t) row_floats;
            }
            return put(out);
        };
        auto mm_shape = [&](int st, const ops::Mat& m, bool out = true) {
            ops::KernelScratchShape& k = stages_[(size_t) st].ks;
            k.mm_in = std::max(k.mm_in, m.in);
            if (out) k.mm_out = std::max(k.mm_out, m.out);
        };
        auto mat = [&](const std::string& n) -> ops::Mat {
            const maya::TensorInfo& t = info(n);
            ops::Mat m;
            m.type = t.type;
            m.in = (int64_t) t.shape.at(0);
            m.out = numel(t) / m.in;
            if (!ops::mat_supported(t.type))
                throw std::runtime_error(n + ": ggml type " + std::to_string(t.type) +
                                         " has no dense matmul on this backend");
            W.bufs.push_back(dev::upload(tdata(n), moe::row_bytes(t.type, (size_t) m.in) * (size_t) m.out));
            if (dev::on_device()) stages_[(size_t) up_rt].weights += W.bufs.back().size();
            m.w = W.bufs.back().get();
            mm_shape(up_rt, m, n != "output.weight");   // (the whole head: no strided staging)
            return m;
        };
        // one member's cut of a tensor, gathered on the host and uploaded to the member's card (PLAN-nc-speed-
        // ep's walk): the row cut takes the rows' segments whole; the column cut takes each row's
        // block-aligned column slice (the cut widths are whole at the published shapes' block sizes)
        auto cut_rows = [&](const std::string& n, const std::vector<std::pair<int64_t, int64_t>>& segs,
                            int rt) -> ops::Mat {
            const maya::TensorInfo& t = info(n);
            if (!ops::mat_supported(t.type))
                throw std::runtime_error(n + ": ggml type " + std::to_string(t.type) +
                                         " has no dense matmul on this backend");
            const int64_t in = (int64_t) t.shape.at(0);
            // the row cut's same question (moe::rows_cut_ok, PLAN-nc-tp-col-cut): the rows go whole, so
            // the type must have rows and the row's width a whole number of its blocks for the stride
            // (row_bytes) to be exact - every type the dense path reads answers yes at the published
            // shapes; the throw stays as the last guard
            if (!moe::rows_cut_ok(t.type, in))
                throw std::runtime_error(n + ": the row cut has no host gather for ggml type " +
                                         std::to_string(t.type) + " at " + std::to_string(in) + " columns");
            const size_t rb = moe::row_bytes(t.type, (size_t) in);
            int64_t out = 0;
            for (const auto& s : segs) out += s.second;
            std::vector<uint8_t> h(rb * (size_t) out);
            const uint8_t* const src = tdata(n);
            size_t at = 0;
            for (const auto& [r0, cnt] : segs) {
                std::memcpy(h.data() + at, src + (size_t) r0 * rb, rb * (size_t) cnt);
                at += rb * (size_t) cnt;
            }
            ops::Mat m;
            m.type = t.type;
            m.in = in;
            m.out = out;
            W.bufs.push_back(dev::upload(h.data(), h.size()));
            if (dev::on_device()) stages_[(size_t) rt].weights += W.bufs.back().size();
            m.w = W.bufs.back().get();
            mm_shape(rt, m);
            return m;
        };
        auto cut_cols = [&](const std::string& n, int64_t col0, int64_t ncols, int rt) -> ops::Mat {
            const maya::TensorInfo& t = info(n);
            if (!ops::mat_supported(t.type))
                throw std::runtime_error(n + ": ggml type " + std::to_string(t.type) +
                                         " has no dense matmul on this backend");
            const int64_t in = (int64_t) t.shape.at(0);
            const int64_t out = numel(t) / in;
            // the block size and the bytes from the shared type table (moe::row_bytes / the k-quant block
            // constants), not a literal per type (PLAN-nc-tp-col-cut): qk values a block carries (1 for the
            // element-wise types), bb bytes a block takes (row_bytes at one block - an element-wise type's
            // element), src_row bytes a source row takes.  Every type the dense path reads gathers whole
            // blocks; the K-quants' blocks are 256 wide
            const size_t qk = moe::block_width(t.type);
            if (qk == 0)
                throw std::runtime_error(n + ": the TP column cut has no host gather for ggml type " +
                                         std::to_string(t.type));
            // the same question the planner asked before it chose the pair (moe::col_cut_ok, place_tp's
            // check): the throw stays as the last guard - a placement forced past the planner is refused
            // here by name, never cut silently
            if (!moe::col_cut_ok(t.type, in, col0, ncols))
                throw std::runtime_error(n + ": the TP column cut [" + std::to_string(col0) + ", +" +
                                         std::to_string(ncols) + ") is not block-aligned");
            const size_t bb = moe::row_bytes(t.type, qk);
            const size_t src_row = moe::row_bytes(t.type, (size_t) in);
            const int64_t b0 = col0 / (int64_t) qk, nb = ncols / (int64_t) qk;
            const size_t rowb = (size_t) nb * bb;
            std::vector<uint8_t> h(rowb * (size_t) out);
            const uint8_t* const src = tdata(n);
            for (int64_t r = 0; r < out; ++r)
                std::memcpy(h.data() + (size_t) r * rowb,
                            src + (size_t) r * src_row + (size_t) b0 * bb, rowb);
            ops::Mat m;
            m.type = t.type;
            m.in = ncols;
            m.out = out;
            W.bufs.push_back(dev::upload(h.data(), h.size()));
            if (dev::on_device()) stages_[(size_t) rt].weights += W.bufs.back().size();
            m.w = W.bufs.back().get();
            mm_shape(rt, m);
            return m;
        };

        // rows [r0, r1) of a matrix onto the current card (rt: the member runtime the rows count to)
        auto mat_rows = [&](const std::string& n, int64_t r0, int64_t r1, int rt) -> ops::Mat {
            const maya::TensorInfo& t = info(n);
            ops::Mat m;
            m.type = t.type;
            m.in = (int64_t) t.shape.at(0);
            m.out = r1 - r0;
            const size_t rb = moe::row_bytes(t.type, (size_t) m.in);
            W.bufs.push_back(dev::upload(static_cast<const uint8_t*>(file.tensor_data(t)) + (size_t) r0 * rb,
                                         rb * (size_t) m.out));
            stages_[(size_t) rt].weights += W.bufs.back().size();
            m.w = W.bufs.back().get();
            mm_shape(rt, m);
            return m;
        };
        // the pair partner of a stage: the other card of its P2P pair when that card is a stage too
        // (the layer split's pairing - costs_.pair_split is off under a TP group)
        auto far_stage = [&](int si) -> int { return costs_.pair_split ? pair_partner(place_, si) : -1; };
        const size_t split_T = (size_t) std::max(opt_.max_chunk, opt_.max_rows * opt_.max_width);
        // a group of weights over one input split by rows between the stage's card and its partner
        auto split = [&](const std::vector<std::string>& names, int stage, int fs) -> std::unique_ptr<NcSplit> {
            std::vector<ops::Mat> own, far_rows;
            int64_t in = 0;
            for (const std::string& n : names)   // the grouped GEMV's type (others: the stage's card alone)
                if (info(n).type != moe::kTypeQ8_0) return nullptr;
            for (const std::string& n : names) {
                const maya::TensorInfo& t = info(n);
                in = (int64_t) t.shape.at(0);
                const int64_t out = numel(t) / in, cut = out / 2;
                own.push_back(mat_rows(n, 0, cut, stage_first_[(size_t) stage]));
                dev::OnDevice onf(place_.stages[(size_t) fs].dev);
                far_rows.push_back(mat_rows(n, cut, out, stage_first_[(size_t) fs]));
            }
            auto sp = std::make_unique<NcSplit>();
            sp->init(place_.stages[(size_t) stage].dev, place_.stages[(size_t) fs].dev, std::move(own), std::move(far_rows),
                     in, (int64_t) split_T);
            return sp;
        };
        auto shape_only = [&](const std::string& n) -> ops::Mat {
            const maya::TensorInfo& t = info(n);
            ops::Mat m;
            m.type = t.type;
            m.in = (int64_t) t.shape.at(0);
            m.out = numel(t) / m.in;
            return m;
        };
        if (dev::on_device()) {
            for (size_t a = 0; a + 1 < place_.stages.size(); a += 2)
                if (far_stage((int) a) >= 0) {
                    dev::peer_access(place_.stages[a].dev, place_.stages[a + 1].dev);
                    dev::peer_access(place_.stages[a + 1].dev, place_.stages[a].dev);
                }
            // PLAN-nc-speed-ep: the TP groups' members peer (the group's all-reduce copies peer to peer)
            for (const NcStage& st : place_.stages)
                for (int a = 0; a < st.n_members(); ++a)
                    for (int b = a + 1; b < st.n_members(); ++b) {
                        dev::peer_access(st.member_dev(a), st.member_dev(b));
                        dev::peer_access(st.member_dev(b), st.member_dev(a));
                    }
        }

        {
            const maya::TensorInfo& e = info("token_embd.weight");
            W.emb = tdata("token_embd.weight");
            W.emb_type = e.type;
            W.emb_row = moe::row_bytes(e.type, (size_t) geo_.E);
            if (!moe::type_supported(e.type) && e.type != moe::kTypeF16)
                throw std::runtime_error("token_embd.weight: no decode for its ggml type");
        }
        {
            dev::OnDevice on(place_.head_dev());
            up_rt = stage_first_.back();   // the head's whole weights count to the last stage's rank 0
            const maya::TensorInfo& ht = info("output.weight");
            const int64_t hin = (int64_t) ht.shape.at(0), hout = numel(ht) / hin;
            const int ns = (int) place_.stages.size();
            // (the vocab-row split is the layer split's; under a TP group the head stays whole on the last
            // stage's rank 0 - the group's vocab split is glm_tp_vocab_rows' shape, a later step)
            if (ns > 1 && head_split_on(ht.type, hin) && tp_w_ == 1) {
                const size_t rb = moe::row_bytes(ht.type, (size_t) hin);
                for (int si = head_first(ns); si < ns; ++si) {
                    Weights::HeadPart hp;
                    hp.dev = place_.stages[(size_t) si].dev;
                    hp.row0 = head_row(hout, si, ns);
                    const int64_t r1 = head_row(hout, si + 1, ns);
                    dev::OnDevice ond(hp.dev);
                    hp.m.type = ht.type;
                    hp.m.in = hin;
                    hp.m.out = r1 - hp.row0;
                    W.bufs.push_back(dev::upload(static_cast<const uint8_t*>(file.tensor_data(ht)) + (size_t) hp.row0 * rb,
                                                 rb * (size_t) hp.m.out));
                    hp.m.w = W.bufs.back().get();
                    hp.h = dev::Buf((size_t) kHeadTile * (size_t) hin * 4);
                    hp.lg = dev::Buf((size_t) kHeadTile * (size_t) hp.m.out * 4);
                    stages_[(size_t) stage_first_[(size_t) si]].weights +=
                        W.bufs.back().size() + hp.h.size() + hp.lg.size();
                    W.head_parts.push_back(std::move(hp));
                }
                // the parts' logits tiles back on the head's caller (the last stage, the drafter's too), reserved
                // now as describe() books them (head_tiles)
                const int hd = place_.head_dev();
                for (Weights::HeadPart& hp : W.head_parts)
                    if (hp.dev != hd && hd >= 0 && hd < 16) {
                        dev::OnDevice onh(hd);
                        hp.back[hd] = dev::Buf((size_t) kHeadTile * (size_t) hp.m.out * 4);
                        stages_[(size_t) stage_first_.back()].weights += hp.back[hd].size();
                    }
                W.head.type = ht.type;
                W.head.in = hin;
                W.head.out = hout;
            } else {
                W.head = mat("output.weight");
            }
            if (const std::vector<int32_t>& dv = draft_vocab(hout); mtp_on_ && !dv.empty()) {
                const size_t rb = moe::row_bytes(ht.type, (size_t) hin);
                std::vector<uint8_t> rows(dv.size() * rb);
                for (size_t i = 0; i < dv.size(); ++i)
                    std::memcpy(&rows[i * rb], static_cast<const uint8_t*>(file.tensor_data(ht)) + (size_t) dv[i] * rb, rb);
                W.bufs.push_back(dev::upload(rows.data(), rows.size()));
                W.draft_head = {W.bufs.back().as<const uint8_t>(), ht.type, hin, (int64_t) dv.size()};
                stages_[(size_t) stage_first_.back()].weights += W.bufs.back().size();
            }
            W.head_read = vec("hc_head_read.weight");
            W.out_norm = vec("output_norm.weight");
        }
        for (size_t rt = 0; rt < stages_.size(); ++rt) {   // the embedding's stream write, on every member's card
            dev::OnDevice on(stages_[rt].dev);
            up_rt = (int) rt;
            stages_[rt].zero_mix = put(W.host.emplace_back((size_t) (geo_.S * geo_.S), 0.0f));   // kept: the CPU build borrows
            stages_[rt].ones = put(W.host.emplace_back((size_t) geo_.S, 1.0f));
        }

        {   // the speed switches: named by the environment, else by what the cards are
            std::vector<int> devs;
            for (const NcStage& st : place_.stages)
                for (int r = 0; r < st.n_members(); ++r) devs.push_back(st.member_dev(r));
            dev::settle(devs);
            ops::moe_picks_install();
            const dev::Switches& s = dev::switches();
            if (dev::on_device())
                std::fprintf(stderr, "[nemochonk] speed paths (NEMOCHONK_*): STEP %s, PICKS %d, MOE_READ %d, GDP_SCAN %d, READ_TC %d, "
                             "MMVQ %d, EP %d, FUSE_QUANT %d, FUSE_NORM %d\n", s.step <= 0 ? "0" : s.step == 1 ? "eager" : "recorded",
                             s.picks, s.moe_read, s.gdp_scan, s.read_tc, s.mmvq, (int) ep_on(),
                             (int) k::fuse_quant_on(), (int) k::fuse_norm_on());
        }
        const size_t max_T = (size_t) std::max(opt_.max_chunk, opt_.max_rows * opt_.max_width);
        int n_gdp = 0, n_attn = 0;
        W.blk.resize(g.blocks.size());
        experts_.reset(opt_.residency ? new NcExperts() : nullptr);
        for (const loader::Block& b : g.blocks) {
            Weights::Blk& B = W.blk[(size_t) b.index];
            const std::string p = "blk." + std::to_string(b.index) + ".";
            const int sb = place_.stage_of_block(b.index);
            const NcStage& ps = place_.stages[(size_t) sb];
            const int tpw = ps.n_members();
            const bool tpr = tpw > 1 && !b.mtp;   // the block runs split over the group (PLAN-nc-speed-ep)
            up_rt = stage_first_[(size_t) sb];
            dev::OnDevice on_blk(ps.dev);
            B.index = b.index;
            B.mixer = b.mixer;
            {
                // the kernels' scratch shapes of the block, full geometry (every member's upper bound)
                for (int r = 0; r < tpw; ++r) {
                    ops::KernelScratchShape& ks = stages_[(size_t) stage_first_[(size_t) sb] + r].ks;
                    if (b.mixer == 'g' && opt_.gdp_chunk) {
                        ks.gdp_rh = std::max<int64_t>(ks.gdp_rh, geo_.gs.h);
                        ks.gdp_tier = opt_.gdp_tier >= 0 ? opt_.gdp_tier : (int) k::gdp_chunk_path();
                    }
                    if (b.mixer == 'd')
                        ks.mqa_heads = geo_.nh, ks.mqa_dim = geo_.hd, ks.mqa_topk = geo_.topk;
                }
            }
            B.ffn = b.ffn;
            B.mtp = b.mtp;
            // the group's cut of this block (nc_tp_comm.hpp's nc_tp_plan), per member - the geometry per
            // block kind: the GDP mixer's heads / householder copies, the DSA layer's query heads (its MQA
            // K/V head whole and replicated, r = 0), the dense FFN's width
            NcTpGeom tg;
            tg.E = geo_.E;
            tg.ff = b.ffn == 'd' ? numel(info(p + "ffn_up.weight")) / (int64_t) info(p + "ffn_up.weight").shape.at(0) : 0;
            if (b.mixer == 'g') {
                tg.h = geo_.gs.h;
                tg.r = geo_.gs.r;
                tg.d = geo_.gs.d;
                tg.v = geo_.gs.v;
            } else {
                tg.h = geo_.nh;
                tg.r = 0;
                tg.d = geo_.hd;
                tg.v = geo_.hd;
            }
            NcTpPlan tplan[kNcTpMax] = {};
            for (int r = 0; r < tpw; ++r)
                if (tpr && !nc_tp_plan(tg, tpw, r, &tplan[r]))
                    return sm::Status::fail("nemochonk bind: block " + std::to_string(b.index) + " does not cut "
                                            "whole over TP" + std::to_string(tpw) + " (heads " + std::to_string(tg.h) +
                                            (tg.ff > 0 ? ", ffn " + std::to_string(tg.ff) : "") + ")");
            // a weight split between the pair (sp set: the Mat keeps the shape, no rows) or whole on the stage's
            // card - the layer split's pair mechanism, built on the block's stage's card as the original ran it
            // (fs is -1 under a TP group: the walk's members run the block together, not across stages)
            const int fs = b.mtp ? -1 : far_stage(sb);
            if (fs >= 0) {
                if (b.mixer == 'g')
                    B.sp_in = split({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight",
                                     p + "ssm_beta.weight", p + "ssm_alpha.weight", p + "attn_gate.weight"},
                                    sb, fs);
                else
                    B.sp_in = split({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight",
                                     p + "indexer.attn_k.weight", p + "indexer.proj.weight"},
                                    sb, fs);
                B.sp_o = split({p + "attn_output.weight"}, sb, fs);
                if (b.ffn == 'd') {
                    B.sp_up = split({p + "ffn_up.weight"}, sb, fs);
                    B.sp_down = split({p + "ffn_down.weight"}, sb, fs);
                }
            }
            const bool si = B.sp_in != nullptr;
            const int nmem = b.mtp ? 1 : tpw;   // the MTP block runs on the last stage's rank 0 alone, whole
            B.mem.resize((size_t) nmem);
            if (b.mtp) {
                W.mtp_blk = b.index;
                if (!mtp_on_) continue;
                B.slot = (layout_.n_attn - 1) * tp_w_;   // the MTP block's flat attention slot
                B.eh = mat(p + "nextn.eh_proj.weight");
                B.enorm = vec(p + "nextn.enorm.weight");
                B.hnorm = vec(p + "nextn.hnorm.weight");
                B.shn = vec(p + "nextn.shared_head_norm.weight");
            } else {
                B.slot = b.mixer == 'g' ? n_gdp++ : n_attn++;
            }
            for (int r = 0; r < nmem; ++r) {
                const int rt = stage_first_[(size_t) sb] + r;
                dev::OnDevice on_mem(ps.member_dev(r));
                up_rt = rt;
                Weights::MW& M = B.mem[(size_t) r];
                const NcTpPlan* tp = tpr ? &tplan[r] : nullptr;
                M.hl = tp ? tp->heads_local : (b.mixer == 'g' ? geo_.gs.h : geo_.nh);
                if (b.mixer == 'g') {
                    const int64_t d = geo_.gs.d, v = geo_.gs.v, rr = geo_.gs.r;
                    M.Cl = tp ? tp->heads_local * d + rr * tp->heads_local * (d + v) : geo_.C;
                }
                if (!b.mtp) {
                    M.attn_read = vec(p + "hc_attn_read.weight");
                    M.attn_write = vec(p + "hc_attn_write.weight");
                    M.attn_mix = vec(p + "hc_attn_mix.weight");
                }
                M.attn_norm = vec(p + "attn_norm.weight");
                // a weight split between the pair (sp set: the Mat keeps the shape, no rows) or whole
                auto mat_or = [&](const std::string& n, bool sp) { return sp ? shape_only(n) : mat(n); };
                if (b.mixer == 'g') {
                    if (tp) {
                        // the member's cut: q / gate / alpha's head rows, k / v / beta's r whole segments
                        // (one per householder copy), o's input columns, the conv's local channels, the
                        // per-head vectors' head slice
                        const int64_t d = geo_.gs.d, v = geo_.gs.v, rr = geo_.gs.r, h0 = tp->h0, hl = tp->heads_local;
                        std::vector<std::pair<int64_t, int64_t>> ksegs, vsegs, bsegs, csegs;
                        csegs.push_back({h0 * d, hl * d});   // the conv's channels in the local qkv order:
                        for (int64_t c = 0; c < rr; ++c) {   // [q | k (copy major) | v (copy major)]
                            ksegs.push_back({(c * geo_.gs.h + h0) * d, hl * d});
                            bsegs.push_back({c * geo_.gs.h + h0, hl});
                        }
                        for (int64_t c = 0; c < rr; ++c)
                            csegs.push_back({geo_.gs.h * d + (c * geo_.gs.h + h0) * d, hl * d});
                        for (int64_t c = 0; c < rr; ++c)
                            vsegs.push_back({(c * geo_.gs.h + h0) * v, hl * v});
                        for (int64_t c = 0; c < rr; ++c)
                            csegs.push_back({geo_.gs.h * d + rr * geo_.gs.h * d + (c * geo_.gs.h + h0) * v, hl * v});
                        M.q = cut_rows(p + "attn_q.weight", {{h0 * d, hl * d}}, rt);
                        M.kk = cut_rows(p + "attn_k.weight", ksegs, rt);
                        M.v = cut_rows(p + "attn_v.weight", vsegs, rt);
                        M.beta = cut_rows(p + "ssm_beta.weight", bsegs, rt);
                        M.alpha = cut_rows(p + "ssm_alpha.weight", {{h0, hl}}, rt);
                        M.gate = cut_rows(p + "attn_gate.weight", {{h0 * v, hl * v}}, rt);
                        M.conv_w = vec_gather(p + "ssm_conv1d.weight", csegs, geo_.gs.conv);
                        M.ssm_a = vec_slice(p + "ssm_a.weight", h0, hl);
                        M.dt_bias = vec_slice(p + "ssm_dt.bias", h0, hl);
                        // ssm_norm: the loader's flat per-head form ({h * v_per_head} - gdp_out_norm reads a
                        // head's v row at hh * v): the member's heads' rows
                        M.ssm_norm = vec_slice(p + "ssm_norm.weight", h0 * geo_.gs.v, hl * geo_.gs.v);
                        M.o = cut_cols(p + "attn_output.weight", tp->o_col0, tp->o_cols, rt);
                    } else {
                        M.q = mat_or(p + "attn_q.weight", si);
                        M.kk = mat_or(p + "attn_k.weight", si);
                        M.v = mat_or(p + "attn_v.weight", si);
                        M.gate = mat_or(p + "attn_gate.weight", si);
                        M.alpha = mat_or(p + "ssm_alpha.weight", si);
                        M.beta = mat_or(p + "ssm_beta.weight", si);
                        M.conv_w = vec(p + "ssm_conv1d.weight");
                        M.ssm_a = vec(p + "ssm_a.weight");
                        M.dt_bias = vec(p + "ssm_dt.bias");
                        M.ssm_norm = vec(p + "ssm_norm.weight");
                        M.o = mat_or(p + "attn_output.weight", B.sp_o != nullptr);
                    }
                } else {
                    // the DSA layer: q's head rows cut (the member's query heads); the MQA K/V head and the
                    // indexer replicated whole on every member (the pair split's group, where set, is the
                    // layer split's own mechanism)
                    if (tp) {
                        M.q = cut_rows(p + "attn_q.weight", {{tp->h0 * geo_.hd, tp->heads_local * geo_.hd}}, rt);
                        M.o = cut_cols(p + "attn_output.weight", tp->o_col0, tp->o_cols, rt);
                        M.kk = mat(p + "attn_k.weight");
                        M.v = mat(p + "attn_v.weight");
                    } else {
                        M.q = mat_or(p + "attn_q.weight", si);
                        M.o = mat_or(p + "attn_output.weight", B.sp_o != nullptr);
                        M.kk = mat_or(p + "attn_k.weight", si);
                        M.v = mat_or(p + "attn_v.weight", si);
                    }
                    M.iq = mat(p + "indexer.attn_q_b.weight");
                    M.ik = mat_or(p + "indexer.attn_k.weight", si);
                    M.iw = mat_or(p + "indexer.proj.weight", si);
                    M.qn_w = vec(p + "indexer.q_norm.weight");
                    M.qn_b = vec(p + "indexer.q_norm.bias");
                    M.kn_w = vec(p + "indexer.k_norm.weight");
                    M.kn_b = vec(p + "indexer.k_norm.bias");
                }
                if (b.ffn == 'n') continue;
                M.ffn_norm = vec(p + "ffn_norm.weight");
                if (!b.mtp) {
                    M.ffn_read = vec(p + "hc_ffn_read.weight");
                    M.ffn_write = vec(p + "hc_ffn_write.weight");
                    M.ffn_mix = vec(p + "hc_ffn_mix.weight");
                }
                if (b.ffn == 'd') {
                    if (tp) {
                        M.up = cut_rows(p + "ffn_up.weight", {{tp->f0, tp->f_n}}, rt);
                        M.down = cut_cols(p + "ffn_down.weight", tp->f0, tp->f_n, rt);
                        M.f_n = tp->f_n;
                    } else {
                        M.up = mat_or(p + "ffn_up.weight", B.sp_up != nullptr);
                        M.down = mat_or(p + "ffn_down.weight", B.sp_down != nullptr);
                    }
                    continue;
                }
                // the MoE block's shortcut read: the pass's 'm' branch runs the block's MoE on the group's
                // rank 0 (it reads mem[0]'s moe_read / pre_exp_norm; the far member needs no shortcut - it
                // runs the expert rows the owner's front picked for it), so under a group the members past
                // rank 0 skip the upload (the review's nit: wasted bytes per MoE block per member); at
                // tp 1 the one member is rank 0, and the MTP block's pre_exp_norm (its own walk reads
                // mem[0]'s) rides r == 0 as before
                if (!b.mtp && r == 0) M.moe_read = vec(p + "hc_moe_read.weight");
                if (r == 0 && has(p + "ffn_pre_exp_norm.weight")) M.pre_exp_norm = vec(p + "ffn_pre_exp_norm.weight");
            }
            if (b.ffn != 'm') continue;   // (the member loop's 'd' continue only exits the loop: the MoE
                                          // build is the 'm' blocks' alone)
            up_rt = stage_first_[(size_t) sb];   // the MoE layer builds on the block's stage's rank 0
            dev::OnDevice on_moe(ps.dev);
            moe::Layer Lm;
            moe::LayerParams& mp = Lm.p;
            mp.dim = (uint32_t) g.dim;
            mp.latent = (uint32_t) g.latent;
            mp.experts = (uint32_t) g.n_experts;
            mp.top_k = (uint32_t) g.topk;
            mp.ffn = (uint32_t) info(p + "ffn_up_exps.weight").shape.at(1);
            mp.routed_scale = (float) g.routed_scale;
            mp.renorm = g.renorm_normalized;
            mp.clamp = (float) g.relu2_clamp_scale;
            mp.eps = (float) g.norm_eps;
            mp.bias_in_score_space = g.router_bias_space == "score";
            auto raw2 = [&](const std::string& n, uint32_t& t, const uint8_t*& ptr) {
                const maya::TensorInfo& ti = info(p + n);
                t = ti.type;
                if (!moe::type_supported(t))
                    throw std::runtime_error(p + n + ": the MoE library has no rows for ggml type " + std::to_string(t));
                ptr = tdata(p + n);
            };
            raw2("ffn_gate_inp.weight", Lm.t_gate, Lm.gate);
            raw2("ffn_latent_down.weight", Lm.t_lat_down, Lm.lat_down);
            raw2("ffn_latent_up.weight", Lm.t_lat_up, Lm.lat_up);
            raw2("ffn_up_shexp.weight", Lm.t_sh_up, Lm.sh_up);
            raw2("ffn_down_shexp.weight", Lm.t_sh_down, Lm.sh_down);
            raw2("ffn_up_exps.weight", Lm.t_up, Lm.up);
            raw2("ffn_down_exps.weight", Lm.t_down, Lm.down);
            Lm.bias = hostvec(p + "exp_probs_b.bias");
            Lm.routed_norm = hostvec(p + "ffn_routed_norm.weight");
            // the MTP block keeps its experts on its card; experts the card has no rows for (the f32 fixture's
            // F32 experts on a card build) run on the lane from the RAM tier
            const bool card_ok = ops::moe_experts_on_card_ok(Lm.t_up, Lm.t_down);
            const bool res = (opt_.residency && !b.mtp) || !card_ok;
            if (res && !experts_) experts_ = std::make_unique<NcExperts>();
            B.moe = ops::moe_make(Lm, max_T, !res);
            {
                ops::KernelScratchShape mk;
                mk.moe_in = std::max<int64_t>(geo_.E, (int64_t) mp.latent);
                mk.moe_items = (int64_t) max_T * (int64_t) mp.top_k * (int64_t) mp.ffn;
                stages_[(size_t) up_rt].ks.merge(mk);
                const int fsm = far_stage(sb);   // EP: the partner computes picks of this layer too
                if (fsm >= 0) stages_[(size_t) stage_first_[(size_t) fsm]].ks.merge(mk);
                else if (costs_.ep && tpw == 2 && !b.mtp)
                    // (the group's rank 1: under EP within a group its card runs the far experts, so its
                    // kernels' scratch carries the layer's moe shapes too - reserved at bind, not grown
                    // on the step's path)
                    stages_[(size_t) stage_first_[(size_t) sb] + 1].ks.merge(mk);
            }
            stages_[(size_t) up_rt].weights += ops::moe_device_bytes(*B.moe);
            if (res) {
                const maya::TensorInfo& tu = info(p + "ffn_up_exps.weight");
                const maya::TensorInfo& td = info(p + "ffn_down_exps.weight");
                NcExperts::Layer el;
                el.block = b.index;
                el.dev = ps.dev;
                el.t_up = Lm.t_up;
                el.t_down = Lm.t_down;
                el.n = mp.experts;
                el.up_e = moe::row_bytes(Lm.t_up, mp.latent) * mp.ffn;
                el.down_e = moe::row_bytes(Lm.t_down, mp.ffn) * mp.latent;
                el.off_up = file.data_start() + tu.offset;
                el.off_down = file.data_start() + td.offset;
                el.map_up = Lm.up;
                el.map_down = Lm.down;
                el.cache = card_ok;
                {
                    // EP's far card: under a TP group the group's rank 1 - the within-a-group split
                    // (PLAN-nc-speed-ep: "half the routed experts on each card of the pair, both compute
                    // their picks at once", the pool pick nc_ep.hpp's; a wider group keeps the experts
                    // whole on rank 0 - the combine is the pair's).  Under the layer split the pair
                    // partner's stage (H1's pairing).  The MTP block keeps its experts whole on the last
                    // stage's rank 0 - it runs whole there.
                    int far_card = -1;
                    if (costs_.ep && !b.mtp) {
                        if (tpw > 1) {
                            if (tpw == 2) far_card = ps.member_dev(1);
                        } else {
                            const int fsm = pair_partner(place_, sb);
                            if (fsm >= 0) {
                                far_card = place_.stages[(size_t) fsm].dev;
                                // (the count the placement booked; the half keeps the byte cap from losing one)
                                el.far_part = (ep_far_count(place_, costs_, sb, (int) el.n) + 0.5) / (double) el.n;
                            }
                        }
                    }
                    if (far_card >= 0) el.far_dev = far_card;
                }
                B.expert_li = experts_->add_layer(el);
            }
        }
        if (n_gdp != layout_.n_gdp || n_attn + (mtp_on_ ? 1 : 0) != layout_.n_attn)
            return sm::Status::fail("nemochonk: the block walk and the state layout disagree");
        took("dense weights");
        if (experts_) {
            experts_->build(opt_.res, cfg_.pack);
            took("experts");
            for (size_t si = 0; si < stages_.size(); ++si) stages_[si].weights += experts_->vram_bytes(stages_[si].dev);
            // EP's work buffers for every pair EP was planned on (on or not after build: a take_back may turn it on),
            // reserved now as describe() books them (stage_ep_bytes)
            for (const Weights::Blk& B : w_->blk)
                if (B.moe && B.expert_li >= 0 && experts_->layer(B.expert_li).ep_dev >= 0) {
                    const NcExperts::Layer& el = experts_->layer(B.expert_li);
                    dev::OnDevice on(el.dev);
                    ops::moe_ep_reserve(*B.moe, el.dev, el.ep_dev);
                }
            took("expert parallel");
            for (const Weights::Blk& B : w_->blk)   // the reads' grouped experts, on every layer's card and its partner
                if (dev::switches().moe_read && B.moe && B.expert_li >= 0 && experts_->layer(B.expert_li).cache) {
                    dev::OnDevice on(experts_->layer(B.expert_li).dev);
                    ops::moe_read_reserve(*B.moe, experts_->layer(B.expert_li).ep_dev);
                }
        }
        took("grouped reads");
        // the int8 MQA's workspace, reserved now on every card holding an attention block (nc_place.hpp
        // stage_buffers books it): a first long read allocates nothing past the plan.  Under a TP group every
        // member runs the mixer's attention, so every member's card reserves it (the MTP head's attention
        // runs on the last stage's rank 0)
        for (size_t si = 0; si < place_.stages.size(); ++si) {
            bool attn = false;
            for (const loader::Block& b : g.blocks)
                attn |= b.mixer != 'g' && place_.stage_of_block(b.index) == (int) si;
            attn |= mtp_on_ && si + 1 == place_.stages.size();
            if (!attn) continue;
            for (int r = 0; r < place_.stages[si].n_members(); ++r) {
                dev::OnDevice on(place_.stages[si].member_dev(r));
                ops::mqa_reserve(geo_.nh, geo_.hd, geo_.topk, opt_.mqa_splits, max_T);
            }
        }
        // PLAN-nc-speed-ep's TP groups' Comms (nc_tp_comm.hpp): one per member, the two-phase all-reduce's
        // slots and flags - the receive slots on each member's card, the flags one host-visible array a
        // stage (the stamps and the polls are the host's; the payload's ordering is the stream sync's)
        for (size_t si = 0; si < place_.stages.size(); ++si) {
            const NcStage& ps = place_.stages[si];
            if (ps.n_members() < 2) continue;
            const int n = ps.n_members();
            const int64_t max_bytes = (int64_t) max_T * geo_.E * 4;   // the widest reduce: a pass's T x E partials
            std::vector<int> devs;
            tp_flags_[si].assign((size_t) n * 2, 0);
            tp_peers_[si].assign((size_t) n, nullptr);
            for (int r = 0; r < n; ++r) {
                StageRt& rt = stages_[(size_t) stage_first_[si] + r];
                dev::OnDevice on(rt.dev);
                rt.tp_recv = dev::Buf((size_t) 2 * (size_t) n * (size_t) max_bytes);
                tp_peers_[si][(size_t) r] = rt.tp_recv.get();
                devs.push_back(rt.dev);
            }
            for (int r = 0; r < n; ++r) {
                StageRt& rt = stages_[(size_t) stage_first_[si] + r];
                NcTpCommConfig c;
                c.rank = r;
                c.size = n;
                c.devs = devs;
                c.links.assign((size_t) n, ps.within);
                c.devices = &nc_device_api();
                c.recv = rt.tp_recv.get();
                c.peers_recv = tp_peers_[si].data();
                c.flags = tp_flags_[si].data();
                c.max_bytes = max_bytes;
                c.slots = 2;
                c.stall_polls = 1 << 20;   // the host drives the group's phases in order; the budget is a backstop
                rt.comm = std::make_unique<NcTpComm>(c);
                if (!rt.comm->valid())
                    throw std::runtime_error("nemochonk bind: the TP group's Comm on card " +
                                             std::to_string(rt.dev) + " is invalid");
            }
        }
        took("attention workspace");
        if (mtp_on_) drafter_ = std::make_unique<NcDrafter>(*this);
        for (size_t si = 0; si < stages_.size(); ++si) {   // the kernels' scratch, fixed from here on
            StageRt& st = stages_[si];
            st.ks.rows = (int64_t) max_T;
            st.ks.native = costs_.native_rows;
            st.kscratch = ops::nc_kernel_scratch_bytes(st.dev, st.ks);
        }
        reserve_kernel_scratch();
        took("kernel scratch");
        bound_ = true;
        return {};
    } catch (const std::exception& e) {
        bound_ = false;
        return sm::Status::fail(std::string("nemochonk bind: ") + e.what());
    }
}

// ------------------------------------------------------------------------------------------------- helpers
NcModel::EmbSlot& NcModel::pin_slot(size_t bytes) {
    const int d = dev::current_device();
    if (d < 0 || d >= 16) throw std::runtime_error("nemochonk: card index past the pinned slots");
    EmbSlot& sl = emb_slot_[d][(emb_next_[d]++ & 0x7fffffff) % kEmbSlots];
    if (sl.used) dev::event_host_wait(sl.ev);
    sl.used = false;
    if (sl.bytes < bytes) {
        dev::free_pinned(sl.pin);
        sl.pin = nullptr, sl.bytes = 0;
        sl.pin = dev::host_pinned(bytes);
        sl.bytes = bytes;
    }
    if (!sl.ev) sl.ev = dev::event_new(d);
    return sl;
}
void NcModel::pin_send(EmbSlot& s, void* dst, size_t bytes) {
    dev::h2d_async(dst, s.pin, bytes, nullptr);
    dev::event_record(s.ev);
    s.used = true;
}

void NcModel::embed(const int32_t* tokens, int64_t n, float* out) {
    const int64_t E = geo_.E;
    const size_t bytes = (size_t) (n * E) * sizeof(float);
    EmbSlot& sl = pin_slot(bytes);
    float* const h = static_cast<float*>(sl.pin);
    for (int64_t t = 0; t < n; ++t) {
        const int32_t id = tokens[t];
        if (id < 0 || id >= geo_.V) throw std::runtime_error("nemochonk: token id " + std::to_string(id) + " outside the vocabulary");
        moe::decode_row(w_->emb_type, w_->emb + (size_t) id * w_->emb_row, (size_t) E, h + t * E);
    }
    pin_send(sl, out, bytes);
}

// Bind one row and bring its recurrent parts to `pos` (nc_model.hpp's contract).
sm::Status NcModel::begin(Row& r, const sm::SeqView& sv, int n) {
    sm::Status st = bind_view(layout_, sv.kv, r.v, &part_devs_);
    if (!st.ok) return st;
    Meta& m = *r.v.meta;
    const StateLayout& L = layout_;
    // PLAN-nc-speed-ep: the GDP slots are flat (block slot x tp + member) under a TP placement - each the
    // member's own state / conv share on the member's card
    const size_t slot = L.gdp_slot_bytes_m(), ge = (size_t) L.gdp_elems_m * 4, ce = (size_t) L.conv_elems_m * 4;
    auto gdp_dev = [&](size_t s) {
        const int gi = (int) (s / (size_t) L.tp), rk = (int) (s % (size_t) L.tp);
        return place_.stages[(size_t) place_.stage_of_block(L.gdp_blocks[(size_t) gi])].member_dev(rk);
    };
    if (sv.pos < 0) return sm::Status::fail("nemochonk: a negative position");
    if (sv.pos == 0) {
        for (size_t i = 0; i < r.v.gdp.size(); ++i) {
            GdpSlot& g = r.v.gdp[i];
            dev::OnDevice on(gdp_dev(i));
            dev::zero(g.state, ge);
            dev::zero(g.conv, ce);
        }
        m.len = 0;
        m.has_pend = 0;
    } else if (sv.pos != m.len) {
        const bool in_win = m.win_n > 0 && sv.pos >= m.win_base && sv.pos < m.win_base + m.win_n &&
                            m.win_base + m.win_n == m.len;
        if (!in_win)
            return sm::Status::fail("nemochonk: conversation " + std::to_string(sv.conv) + " holds " +
                                    std::to_string(m.len) + " positions; a call at " + std::to_string(sv.pos) +
                                    " is neither its next position, 0, nor inside its last step's window");
        const int64_t j = sv.pos - m.win_base;
        // N2: the window's slots hold what its mode wrote - a window read under the other mode would misread
        // (a snapshot's state as staged inputs, or staged inputs as a snapshot), so it is refused by name
        const bool replay = replay_on();
        if (m.rollback != (replay ? 1 : 0))
            return sm::Status::fail("nemochonk: the conversation's window was written by the " +
                                    std::string(m.rollback != 0 ? "replay" : "snapshot") +
                                    " rollback mode; this build rolls back by " + (replay ? "replay" : "snapshot") +
                                    "; restore the conversation under the mode that wrote it");
        k::GdpShapes gs = geo_.gs;
        gs.h /= L.tp;   // a slot is one member's under a TP group: its heads' share of the staged inputs and the state
        const int64_t hd = gs.h * gs.d, rhd = gs.r * hd, rhv = gs.r * gs.h * gs.v;
        for (size_t i = 0; i < r.v.gdp.size(); ++i) {
            GdpSlot& g = r.v.gdp[i];
            const int gdev = gdp_dev(i);
            dev::OnDevice on(gdev);
            const char* w = reinterpret_cast<const char*>(g.win) + (size_t) j * slot;
            if (!replay) {
                dev::d2d(g.state, w, ge);
                dev::d2d(g.conv, w + ge, ce);
                continue;
            }
            // the replay arm: the boundary's conv is the window's own per-position copy; the state is rebuilt
            // by replaying the scan over the positions' staged inputs from the window's base state - the same
            // gdp_step the pass ran, over the same inputs bit for bit, so the rebuilt state is the pass's own
            // state at the boundary (gdp_replay_test pins the identity).  The readout is discarded: a rewind
            // keeps no o, and gdp_step writes it unconditionally
            const float* const base = g.win;
            dev::d2d(g.state, base, ge);
            dev::d2d(g.conv, w + ge, ce);
            float* const o = replay_o(gdev);
            for (int64_t p = 0; p < j; ++p) {
                const float* const st = base + slot / 4 + (size_t) p * (slot / 4);
                k::gdp_step(g.state, st, st + hd, st + hd + rhd, st + hd + rhd + rhv, st + hd + rhd + rhv + gs.h,
                            o, gs, 1, nullptr, 0, nullptr);
            }
        }
        if (L.mtp) {
            const int64_t E = L.h_dim;
            dev::OnDevice on(place_.head_dev());
            dev::d2d(r.v.mtp_h, r.v.mtp_h + (1 + j) * E, (size_t) E * 4);
            m.has_pend = j == 0 ? m.has_pend_win0 : 1;
        }
        m.len = sv.pos;
    }
    m.win_base = -1;
    m.win_n = 0;
    r.pos = sv.pos;
    r.n = n;
    for (int a = 0; a < L.n_attn_slots(); ++a) {
        const bool mtp_slot = L.mtp && a == L.n_attn_slots() - 1;
        const int64_t need = mtp_slot ? sv.pos + n - 1 : sv.pos + n;
        if (need > r.v.attn[(size_t) a].cells)
            return sm::Status::fail("nemochonk: conversation " + std::to_string(sv.conv) + "'s parts hold " +
                                    std::to_string(r.v.attn[(size_t) a].cells) + " cells, the call needs " +
                                    std::to_string(need));
    }
    return {};
}

// --------------------------------------------------------------------------------------------- the GDP layer
// R2's one switch (the family's idiom, pair_split_on's arm below): the fused decode chain off unless
// NEMOCHONK_GDP_FUSED=1 (rc2: the rc1 path is the plain chain and the fused chain ships off until the card
// window measures it); =0 keeps it off (the arm's veto, as before).  Read once per process.
// NcOptions::gdp_fused is the programmatic arm (the tests and the harness), off by default like the rest.
namespace {
bool gdp_fused_env_on() {
    static const bool on = [] {
        const char* e = std::getenv("NEMOCHONK_GDP_FUSED");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}
bool gdp_fused_env_off() {
    static const bool off = [] {
        const char* e = std::getenv("NEMOCHONK_GDP_FUSED");
        return e != nullptr && e[0] == '0';
    }();
    return off;
}
}  // namespace

// kernels/gdp_scan.cu's recurrence for the reads and the steps (NEMOCHONK_GDP_SCAN=0: the chunked scan / the step loop)
static bool gdp_scan_on() { return dev::on_device() && dev::switches().gdp_scan != 0; }

// R2's fused decode chain's effective answer (gdp_layer's `fused`, and speed-int-141's graph key): the option's
// arm or the env's, vetoed by the env's off - one place, so the key and the step cannot drift
bool NcModel::gdp_fused_active() const {
    return (opt_.gdp_fused || gdp_fused_env_on()) && !gdp_fused_env_off();
}

// cur (T, E) in the pass's row-major order; y (T, E) - the member's partial under a TP group (the pass's
// in-pair all-reduce sums them).  Rows x w tokens: a read is one row; a decode step's rows all have the
// step's width.  The layer runs position-major (position j's rows adjacent) so the conv and the recurrence
// step every row's state at once.  Under a TP group (PLAN-nc-speed-ep) the member runs its heads' share:
// its projections' cut, its conv's local channels, its own (d, hl, v) state - the recurrence is per head,
// so the members' shares are the single card's per-head work, and only o_proj's output is a partial sum.
void NcModel::gdp_layer(int blk, int rank, const float* cur, float* y, std::vector<Row>& rows, int T, bool window) {
    const Weights::Blk& B = w_->blk[(size_t) blk];
    const Weights::MW& M = B.mem[(size_t) rank];
    const StateLayout& L = layout_;
    const int tpw = (int) B.mem.size();
    k::GdpShapes s = geo_.gs;
    const int64_t E = geo_.E, C = M.Cl, h = M.hl, d = s.d, v = s.v, r = s.r, K = s.conv;
    s.h = h;   // the member's heads: the recurrence's / the out-norm's row strides are the member's, not the
               // whole group's (the kernels' heads come from the shapes alone)
    const int64_t hd = h * d, rhd = r * h * d, rhv = r * h * v, hv = h * v;
    const int R = (int) rows.size(), w = T / R;
    const bool perm = R > 1 && w > 1;
    const size_t ge = (size_t) L.gdp_elems_m, ce = (size_t) L.conv_elems_m, slot = ge + ce;
    // N2: the replay arm stages the window's scan inputs instead of snapshotting the state per position
    const bool replay = window && replay_on();
    const int gi = B.slot * (tpw > 1 ? L.tp : 1) + (tpw > 1 ? rank : 0);   // the member's flat GDP slot

    const float* in = cur;
    if (perm) {   // row-major -> position-major: one strided copy a row (N1.2's fusion; was R x w copies)
        float* p = f(S_PIN, (size_t) T * E);
        for (int ri = 0; ri < R; ++ri)
            dev::copy2d(p + (size_t) ri * E, (size_t) R * E * 4, cur + (size_t) ri * w * E, (size_t) E * 4,
                        (size_t) E * 4, (size_t) w);
        in = p;
    }
    float* qkv = f(G_QKV, (size_t) T * C);
    float* mix = f(G_MIX, (size_t) T * C);
    float* beta = f(G_BETA, (size_t) T * r * h);
    float* alpha = f(G_ALPHA, (size_t) T * h);
    float* gate = f(G_GATE, (size_t) T * hv);
    {   // the six projections of `in` in one grouped matmul, q / k / v straight into the conv's qkv rows
        if (B.sp_in) {
            float* const ys[6] = {qkv, qkv + hd, qkv + hd + rhd, beta, alpha, gate};
            const int64_t ld[6] = {C, C, C, 0, 0, 0};
            B.sp_in->run(in, ys, ld, T);
        } else {
            const ops::MatOut outs[6] = {{&M.q, qkv, C},     {&M.kk, qkv + hd, C}, {&M.v, qkv + hd + rhd, C},
                                         {&M.beta, beta, 0}, {&M.alpha, alpha, 0}, {&M.gate, gate, 0}};
            ops::matmul_multi(outs, 6, in, T);
        }
    }

    // the rows' states, batched (one row: in place)
    float *bstate, *bconv;
    if (R == 1) {
        bstate = rows[0].v.gdp[(size_t) gi].state;
        bconv = rows[0].v.gdp[(size_t) gi].conv;
    } else {
        bstate = f(G_BSTATE, (size_t) R * ge);
        bconv = f(G_BCONV, (size_t) R * ce);
        for (int ri = 0; ri < R; ++ri) {
            dev::d2d(bstate + ri * ge, rows[(size_t) ri].v.gdp[(size_t) gi].state, ge * 4);
            dev::d2d(bconv + ri * ce, rows[(size_t) ri].v.gdp[(size_t) gi].conv, ce * 4);
        }
    }
    if (window)
        for (int ri = 0; ri < R; ++ri) {
            float* wn = rows[(size_t) ri].v.gdp[(size_t) gi].win;
            dev::d2d(wn, bstate + ri * ge, ge * 4);
            dev::d2d(wn + ge, bconv + ri * ce, ce * 4);
        }
    // R2's fused decode chain (kernels/gdp.hpp's fused section): the prep's one launch replaces the
    // conv loop / silu / split copies / the two l2 / beta / decay launches, and the step's one launch
    // replaces the per-position step loop - the state rides in registers across the positions and the
    // window's conv / state slots are written from inside (the per-position dev::d2d copies replaced).
    // The switch: the plain chain below runs unless NEMOCHONK_GDP_FUSED=1 (the rc2 default - the rc1 path,
    // =0 and unset keep it off) or the programmatic arm NcOptions::gdp_fused (the tests and the harness)
    // turns it on (bit-identical either way - tests/gdp_fused_test.cpp).  The fused prep takes the decode step
    // (w == 1, any rows) and the verify window (rows == 1, whose slots are one row's); a read's
    // w > 1 keeps the plain chain (its conv is seq_conv's or the loop's, and the fused prep would
    // serialise the chunk into one block).  The fused step takes every step-loop shape but a window
    // over several rows (its window slots are one row's), which keeps the plain loop's per-position
    // copies.  Both entries decline what they do not cover, and a decline falls to the plain path.
    const bool fused = gdp_fused_active();
    float* q = f(G_Q, (size_t) T * hd);
    float* kk = f(G_K, (size_t) T * rhd);
    float* vv = f(G_V, (size_t) T * rhv);
    float* gg = f(G_GG, (size_t) T * h);
    float* o = f(G_O, (size_t) T * hv);
    bool prep_done = false;
    // the replay arm's window stages the scan inputs into the state slots (below), so a replay window keeps
    // the plain chain here - the fused prep's window conv slots are the plain path's own per-position copies
    if (fused && !replay && (w == 1 || (window && R == 1)))
        prep_done = k::gdp_prep_fused(bconv, qkv, M.conv_w, q, kk, vv, beta, alpha, M.dt_bias, M.ssm_a,
                                      gg, s, R, w, 1e-6, geo_.decay_lo, geo_.decay_floor,
                                      (window && R == 1) ? rows[(size_t) 0].v.gdp[(size_t) gi].win
                                                         : nullptr,
                                      (int64_t) slot, nullptr);
    if (!prep_done) {
        if (R == 1 && !window && w > 1 && opt_.seq_conv) {
            // a read's conv in one launch (N1.2's fusion; the step kernel's per-channel op order, bit for bit):
            // [the conv history | the chunk's qkv rows], every output from its K taps, the last K - 1 rows the new history
            float* seq = f(G_SEQ, (size_t) (w + K - 1) * C);
            dev::d2d(seq, bconv, ce * 4);
            dev::d2d(seq + ce, qkv, (size_t) w * C * 4);
            ops::gdp_conv_seq(seq, M.conv_w, mix, w, C, K);
            dev::d2d(bconv, seq + (size_t) w * C, ce * 4);
        } else {
            for (int j = 0; j < w; ++j) {
                k::gdp_conv_step(bconv, qkv + (size_t) j * R * C, M.conv_w, mix + (size_t) j * R * C, R, C, K, nullptr);
                if (window)
                    for (int ri = 0; ri < R; ++ri)
                        dev::d2d(rows[(size_t) ri].v.gdp[(size_t) gi].win + (size_t) (j + 1) * slot + ge, bconv + ri * ce,
                                 ce * 4);
            }
        }
        k::gdp_silu_inplace(mix, (int64_t) T * C, nullptr);
        dev::copy2d(q, hd * 4, mix, C * 4, hd * 4, T);
        dev::copy2d(kk, rhd * 4, mix + hd, C * 4, rhd * 4, T);
        dev::copy2d(vv, rhv * 4, mix + hd + rhd, C * 4, rhv * 4, T);
        k::gdp_l2_norm(q, (int64_t) T * h, d, 1e-6, nullptr);
        k::gdp_l2_norm(kk, (int64_t) T * r * h, d, 1e-6, nullptr);
        k::gdp_beta_gate(beta, (int64_t) T * r * h, nullptr);
        k::gdp_decay_prep(gg, alpha, M.dt_bias, M.ssm_a, T, h, geo_.decay_lo, geo_.decay_floor, nullptr);
    }

    if (replay) {   // the window's positions' scan inputs, staged into the window's state slots (dead there in
                    // this arm): one strided copy a tensor a row - the rewind replays the scan over them, so the
                    // per-position state snapshots' D2D traffic below does not run (N2; bit-identical either way)
        for (int ri = 0; ri < R; ++ri) {
            char* const w0 = reinterpret_cast<char*>(rows[(size_t) ri].v.gdp[(size_t) gi].win) + slot * 4;
            const float* srcs[5] = {q + (size_t) ri * hd,          kk + (size_t) ri * rhd,
                                    vv + (size_t) ri * rhv,        gg + (size_t) ri * h,
                                    beta + (size_t) ri * r * h};
            const size_t widths[5] = {(size_t) hd * 4, (size_t) rhd * 4, (size_t) rhv * 4, (size_t) h * 4,
                                      (size_t) r * h * 4};
            size_t off = 0;
            for (int t = 0; t < 5; ++t) {
                dev::copy2d(w0 + off, slot * 4, srcs[t], (size_t) R * widths[t], widths[t], (size_t) w);
                off += widths[t];
            }
        }
    }

    const bool chunk_shape = d == k::kGdpChunkD && v == k::kGdpChunkV && r == k::kGdpChunkR;
    // the chunked scan when it runs; it declines (shape, tier, no workspace) without writing o or the state.
    // (a TP member runs the token steps for now - the chunk scan's workspace is booked at the whole head
    // count; the per-head recurrence makes the members' shares exact either way)
    const bool scan = gdp_scan_on() && (!window || replay || R == 1);   // (kernels/gdp_scan.cu: a warp a state column)
    const bool chunked = !scan && tpw == 1 && !window && R == 1 && T > 1 && opt_.gdp_chunk && chunk_shape &&
                         k::gdp_chunk_prefill(bstate, q, kk, vv, gg, beta, o, s, 1, T,
                                              opt_.gdp_tier >= 0 ? (k::GdpChunkTier) opt_.gdp_tier
                                                                 : k::gdp_chunk_path(),
                                              nullptr);
    if (!chunked) {
        bool step_done = scan && k::gdp_scan(bstate, q, kk, vv, gg, beta, o, s, R, w,
                                             window && !replay ? rows[0].v.gdp[(size_t) gi].win : nullptr, (int64_t) slot);
        // the replay arm's window keeps the plain step loop below (the fused step's window state slots are
        // the staged scan inputs' home - the fused step would overwrite them)
        if (!step_done && fused && !replay && (!window || R == 1))
            step_done = k::gdp_step_fused(bstate, q, kk, vv, gg, beta, o, s, R, w, nullptr, 0,
                                          (window && R == 1) ? rows[(size_t) 0].v.gdp[(size_t) gi].win
                                                             : nullptr,
                                          (int64_t) slot, nullptr);
        if (!step_done) {
            for (int j = 0; j < w; ++j) {
                const size_t b0 = (size_t) j * R;
                k::gdp_step(bstate, q + b0 * hd, kk + b0 * rhd, vv + b0 * rhv, gg + b0 * h, beta + b0 * r * h,
                            o + b0 * hv, s, R, nullptr, 0, nullptr);
                // the replay arm snapshots no state here: the window's state slots hold the staged scan inputs,
                // and the rewind rebuilds the state by replaying the scan over them (N2)
                if (window && !replay)
                    for (int ri = 0; ri < R; ++ri)
                        dev::d2d(rows[(size_t) ri].v.gdp[(size_t) gi].win + (size_t) (j + 1) * slot, bstate + ri * ge,
                                 ge * 4);
            }
        }
    }
    if (R > 1)
        for (int ri = 0; ri < R; ++ri) {
            dev::d2d(rows[(size_t) ri].v.gdp[(size_t) gi].state, bstate + ri * ge, ge * 4);
            dev::d2d(rows[(size_t) ri].v.gdp[(size_t) gi].conv, bconv + ri * ce, ce * 4);
        }
    float* normed = f(G_NORMED, (size_t) T * hv);
    if (fused && !replay)
        k::gdp_out_norm_silu(o, gate, M.ssm_norm, normed, T, s, geo_.eps, nullptr);
    else {
        k::gdp_silu_inplace(gate, (int64_t) T * hv, nullptr);
        k::gdp_out_norm(o, gate, M.ssm_norm, normed, T, s, geo_.eps, nullptr);
    }
    auto o_proj = [&](float* dst) {
        if (B.sp_o) {
            float* const ys[1] = {dst};
            const int64_t ld[1] = {0};
            B.sp_o->run(normed, ys, ld, T);
        } else {
            ops::matmul(M.o, normed, dst, T);   // (the member's input columns: the partial the group reduces)
        }
    };
    if (!perm) {
        o_proj(y);
        return;
    }
    float* po = f(S_POUT, (size_t) T * E);
    o_proj(po);
    for (int ri = 0; ri < R; ++ri)
        dev::copy2d(y + (size_t) ri * w * E, (size_t) E * 4, po + (size_t) ri * E, (size_t) R * E * 4, (size_t) E * 4,
                    (size_t) w);
}

// --------------------------------------------------------------------------------------------- the DSA layer
// rows[i] covers tokens [off, off + n) of cur at store cells [pos, pos + n) of attention slot a.
// y null: the tokens' keys and K/V go into the stores, nothing else.
void NcModel::attn_layer(int blk, int rank, const float* cur, float* y, const std::vector<Row>& rows, int T,
                         bool mtp_cells) {
    const Weights::Blk& B = w_->blk[(size_t) blk];
    const Weights::MW& M = B.mem[(size_t) rank];
    // the member's query heads under a TP group (PLAN-nc-speed-ep); the MQA K/V head and the indexer are
    // replicated - every member writes its own copy of the store and picks over it, identically
    const int nh = (int) M.hl, hd = geo_.hd, ih = geo_.ih, idim = geo_.idim, topk = geo_.topk;
    const int64_t E = geo_.E;
    const StateLayout& L = layout_;
    const int aslot = B.mtp ? B.slot : B.slot * L.tp + rank;   // the member's flat attention slot
    float* q = f(A_Q, (size_t) T * nh * hd);
    float* kk = f(A_K, (size_t) T * hd);
    float* vv = f(A_V, (size_t) T * hd);
    float* ik0 = f(A_IK0, (size_t) T * idim);
    float* ik = f(A_IK, (size_t) T * idim);
    float* xq = f(A_XQ, (size_t) T * E);
    float* iq = f(A_IQ, (size_t) T * ih * idim);
    float* iw = f(A_IW, (size_t) T * ih);
    float* o = f(A_O, (size_t) T * nh * hd);
    int* picks = static_cast<int*>(raw(A_PICKS, (size_t) T * topk * sizeof(int)));
    float* margin = f(A_MARGIN, (size_t) T);
    const bool store_only = !y;
    if (store_only && !B.sp_in) {
        const ops::MatOut outs[3] = {{&M.kk, kk, 0}, {&M.v, vv, 0}, {&M.ik, ik0, 0}};
        ops::matmul_multi(outs, 3, cur, T);
    } else {
        if (B.sp_in) {
            float* const ys[5] = {q, kk, vv, ik0, iw};
            const int64_t ld[5] = {0, 0, 0, 0, 0};
            B.sp_in->run(cur, ys, ld, T);
        } else {
            const ops::MatOut outs[5] = {{&M.q, q, 0}, {&M.kk, kk, 0}, {&M.v, vv, 0}, {&M.ik, ik0, 0}, {&M.iw, iw, 0}};
            ops::matmul_multi(outs, 5, cur, T);
        }
    }
    // the k norm inside the key store below (the f32 store reads the norm's own output)
    const bool kn_fused = k::fuse_norm_on() && !L.f32_keys;
    if (!kn_fused) ops::layer_norm_rows(ik0, M.kn_w, M.kn_b, ik, T, idim, geo_.dsa_eps);
    if (!store_only) {
        ops::layer_norm_rows(cur, M.qn_w, M.qn_b, xq, T, E, geo_.dsa_eps);
        ops::matmul(M.iq, xq, iq, T);
        ops::scale(iw, (float) (1.0 / std::sqrt((double) idim * (double) ih)), (int64_t) T * ih);
    }

    mqa::Config mc;
    mc.heads = nh;
    mc.dim = hd;
    mc.scale = (float) (1.0 / std::sqrt((double) hd));
    mc.topk = topk;
    const size_t kv_row = L.kv_row();
    for (const Row& r : rows) {
        if (r.n <= 0) continue;
        const AttnSlot& st = r.v.attn[(size_t) aslot];
        const int n0 = (int) r.pos, n = r.n, off = r.off;
        char* kvb = static_cast<char*>(st.kv);   // under the host tier: position st.split's row
        if (n0 < st.split)
            throw std::runtime_error("nemochonk: a write at position " + std::to_string(n0) +
                                     " is in the host tier (split " + std::to_string(st.split) + ")");
        if (L.f32_kv) {
            dev::d2d(static_cast<float*>(st.kv) + (size_t) n0 * hd, kk + (size_t) off * hd, (size_t) n * hd * 4);
            dev::d2d(static_cast<float*>(st.kv_v) + (size_t) n0 * hd, vv + (size_t) off * hd, (size_t) n * hd * 4);
        } else {
            const size_t w0 = (size_t) (n0 - st.split);
            ops::kv_store(reinterpret_cast<std::int8_t*>(kvb + w0 * kv_row), (long long) kv_row,
                          reinterpret_cast<float*>(kvb + w0 * kv_row + 2 * (size_t) hd),
                          (long long) (kv_row / 4), kk + (size_t) off * hd, vv + (size_t) off * hd, n, hd);
        }
        if (L.f32_keys)
            dev::d2d(static_cast<float*>(st.keys) + (size_t) n0 * idim, ik + (size_t) off * idim,
                     (size_t) n * idim * 4);
        else if (kn_fused)
            ops::key_store_ln(static_cast<std::int8_t*>(st.keys) + (size_t) n0 * idim, st.scales + n0,
                              ik0 + (size_t) off * idim, M.kn_w, M.kn_b, geo_.dsa_eps, n, idim);
        else
            ops::key_store(static_cast<std::int8_t*>(st.keys) + (size_t) n0 * idim, st.scales + n0,
                           ik + (size_t) off * idim, n, idim);
        if (store_only) continue;
        const int64_t total = (int64_t) n0 + n;
        const int tile = (int) std::max<int64_t>(1, std::min<int64_t>(n, opt_.score_budget / std::max<int64_t>(1, total)));
        for (int t0 = 0; t0 < n; t0 += tile) {
            const int tt = std::min(tile, n - t0), nc = n0 + t0 + tt;
            float* score = f(A_SCORE, (size_t) tt * nc);
            const float* iqr = iq + (size_t) (off + t0) * ih * idim;
            const float* iwr = iw + (size_t) (off + t0) * ih;
            if (L.f32_keys)
                ops::index_scores_f32(iqr, iwr, static_cast<const float*>(st.keys), n0 + t0, tt, nc, ih, idim, score);
            else
                ops::index_scores_i8(iqr, iwr, static_cast<const std::int8_t*>(st.keys), st.scales, n0 + t0, tt, nc,
                                     ih, idim, score);
            ops::index_picks(score, nc, n0 + t0, tt, topk, picks + (size_t) (off + t0) * topk, margin + off + t0);
            if (tap_ && rows.size() == 1 && n0 == 0 && t0 == 0 && tt == n)
                tap_((mtp_cells ? "mtp.indexer_score-" : "indexer_score-") + std::to_string(blk), score, (size_t) tt * nc);
        }
        if (tap_ && rows.size() == 1 && n0 == 0) {   // the picks as floats (the goldens' indexer_top_k seam)
            std::vector<int> ph((size_t) n * topk);
            dev::d2h(ph.data(), picks + (size_t) off * topk, ph.size() * sizeof(int));
            std::vector<float> pf(ph.begin(), ph.end());
            dev::Buf b(pf.size() * 4);
            dev::h2d(b.get(), pf.data(), pf.size() * 4);
            tap_((mtp_cells ? "mtp.indexer_top_k-" : "indexer_top_k-") + std::to_string(blk), b.as<float>(), pf.size());
        }
        if (L.f32_kv)
            ops::attn_f32(q + (size_t) off * nh * hd, static_cast<const float*>(st.kv),
                          static_cast<const float*>(st.kv_v), picks + (size_t) off * topk, n, nh, hd, topk,
                          o + (size_t) off * nh * hd);
        else if (st.split == 0)
            ops::mqa_i8(q + (size_t) off * nh * hd, reinterpret_cast<const std::int8_t*>(kvb), (long long) kv_row,
                        reinterpret_cast<const float*>(kvb + 2 * (size_t) hd), (long long) (kv_row / 4),
                        picks + (size_t) off * topk, n0, n, mc, opt_.mqa_splits, o + (size_t) off * nh * hd);
        else
            host_tier_attn(st, q + (size_t) off * nh * hd, picks + (size_t) off * topk, n0, n, mc,
                           o + (size_t) off * nh * hd);
    }
    if (store_only) return;
    if (B.sp_o) {
        float* const ys[1] = {y};
        const int64_t ld[1] = {0};
        B.sp_o->run(o, ys, ld, T);
    } else {
        ops::matmul(M.o, o, y, T);   // (the member's input columns: the partial the group reduces)
    }
}

// N1.4: the picks' rows of a tiered kv part gathered into one compact buffer a tile of tokens, each row once however
// many of the tile's tokens picked it - the host tier's rows staged from host memory at the front, the VRAM window's
// gathered on the card at the back - the picks renumbered into it, and the same attention over it: the same rows in
// the same pick order, so the same bits as the all-VRAM part.  A tile ends where the buffer is full.
void NcModel::host_tier_attn(const AttnSlot& st, const float* q, const int* picks, int n0, int n, const mqa::Config& mc,
                             float* o) {
    const size_t kv_row = layout_.kv_row();
    const int topk = mc.topk, hd = geo_.hd, nh = mc.heads;   // (the member's query heads under a TP group)
    const ScratchPlan& sp = stages_[(size_t) cur_].plan;
    const int cap = (int) (sp.cap[A_HROWS] / kv_row), tmax = (int) (sp.cap[A_HMAP] / (sizeof(int) * (size_t) topk));
    char* rows = static_cast<char*>(raw(A_HROWS, (size_t) cap * kv_row));
    int* map_d = static_cast<int*>(raw(A_HMAP, (size_t) tmax * topk * sizeof(int)));
    int* pairs_d = static_cast<int*>(raw(A_HSTAGE, (size_t) cap * 2 * sizeof(int)));
    std::vector<int>&pk = ht_picks_, &map = ht_map_, &pairs = ht_pairs_, &slot = ht_slot_, &seen = ht_seen_;
    std::vector<char>& stage = ht_stage_;
    const char* host = static_cast<const char*>(st.kv_host);
    pk.resize((size_t) n * topk);
    dev::d2h(pk.data(), picks, pk.size() * sizeof(int));
    if (slot.size() < (size_t) (n0 + n)) slot.resize((size_t) (n0 + n), -1);   // position -> its compact row, -1 none
    stage.resize((size_t) cap * kv_row);
    for (int t0 = 0; t0 < n;) {
        map.assign((size_t) std::min(tmax, n - t0) * topk, 0);
        pairs.clear();
        seen.clear();
        int tt = 0, nhost = 0, nwin = 0;
        for (; tt < tmax && t0 + tt < n; ++tt) {
            const int np = std::min(n0 + t0 + tt + 1, topk);
            const size_t before = seen.size();
            const int* const p = pk.data() + (size_t) (t0 + tt) * topk;
            int i = 0;
            for (; i < np; ++i) {
                int& s = slot[(size_t) p[i]];
                if (s < 0) {
                    if (nhost + nwin == cap) break;
                    s = p[i] < st.split ? nhost++ : cap - 1 - nwin++;
                    seen.push_back(p[i]);
                }
                map[(size_t) tt * topk + i] = s;
            }
            if (i == np) continue;
            for (size_t u = before; u < seen.size(); ++u) {   // the next tile's token: its new rows out again
                (seen[u] < st.split ? nhost : nwin)--;
                slot[(size_t) seen[u]] = -1;
            }
            seen.resize(before);
            break;
        }
        for (int p : seen) {
            int& s = slot[(size_t) p];
            if (p < st.split) std::memcpy(stage.data() + (size_t) s * kv_row, host + (size_t) p * kv_row, kv_row);
            else pairs.push_back(s), pairs.push_back((int) (p - st.split));
            s = -1;
        }
        if (nhost) dev::h2d(rows, stage.data(), (size_t) nhost * kv_row);
        if (nwin) {
            dev::h2d(pairs_d, pairs.data(), pairs.size() * sizeof(int));
            ops::gather_rows(rows, st.kv, kv_row, pairs_d, nwin);
        }
        dev::h2d(map_d, map.data(), (size_t) tt * topk * sizeof(int));
        ops::mqa_i8(q + (size_t) t0 * nh * hd, reinterpret_cast<const std::int8_t*>(rows), (long long) kv_row,
                    reinterpret_cast<const float*>(rows + 2 * (size_t) hd), (long long) (kv_row / 4), map_d, n0 + t0,
                    tt, mc, opt_.mqa_splits, o + (size_t) t0 * nh * hd, n);
        t0 += tt;
    }
}

// -------------------------------------------------------------------------------------------- the MTP head
// M entries: emb (M, E) the entries' token rows, hin (M, E) their trunk h rows; rows[i] covers entries
// [off, off + n) at the head's store cells [pos, pos + n).  mh (M, E) = the shared head norm's rows; null: the entries
// only enter the head's stores.
void NcModel::mtp_block(const float* emb, const float* hin, const std::vector<Row>& rows, int M, float* mh) {
    const Weights::Blk& B = w_->blk[(size_t) w_->mtp_blk];
    const Weights::MW& M0 = B.mem[(size_t) 0];   // the MTP block runs whole on the last stage's rank 0
    const int64_t E = geo_.E;
    const float eps = geo_.eps;
    float* e = f(MT_E, (size_t) M * E);
    float* hh = f(MT_HH, (size_t) M * E);
    float* cat = f(MT_CAT, (size_t) M * 2 * E);
    float* x = f(MT_X, (size_t) M * E);
    float* cur = f(MT_CUR, (size_t) M * E);
    float* att = f(MT_ATT, (size_t) M * E);
    float* res = f(MT_RES, (size_t) M * E);
    float* cur2 = f(MT_CUR2, (size_t) M * E);
    float* rout = f(MT_ROUT, (size_t) M * E);
    float* mo = f(MT_MOE, (size_t) M * E);
    float* yv = f(MT_Y, (size_t) M * E);
    if (k::fuse_norm_on())
        ops::mtp_entry_norms(emb, hin, B.enorm, B.hnorm, eps, cat, M, E);
    else {
        ops::rms_norm_rows(emb, B.enorm, e, M, E, eps);
        ops::rms_norm_rows(hin, B.hnorm, hh, M, E, eps);
        dev::copy2d(cat, 2 * E * 4, e, E * 4, E * 4, M);
        dev::copy2d(cat + E, 2 * E * 4, hh, E * 4, E * 4, M);
    }
    ops::matmul(B.eh, cat, x, M);
    ops::rms_norm_rows(x, M0.attn_norm, cur, M, E, eps);
    attn_layer(B.index, 0, cur, mh ? att : nullptr, rows, M, true);
    if (!mh) return;
    ops::add(res, x, att, M * E);
    ops::rms_norm_rows(res, M0.ffn_norm, cur2, M, E, eps);
    const float* routed = cur2;
    if (M0.pre_exp_norm) {
        ops::rms_norm_rows(x, M0.pre_exp_norm, rout, M, E, eps);
        routed = rout;
    }
    if (B.expert_li >= 0) {   // the lane's experts (the card has no rows for the type)
        MoeJob job;
        moe_start(B.index, routed, M, job);
        moe_finish(B.index, cur2, M, mo, job);
    } else {
        ops::moe_run(*B.moe, cur2, routed, (size_t) M, mo);
    }
    ops::add(yv, res, mo, M * E);
    ops::rms_norm_rows(yv, B.shn, mh, M, E, eps);
}

// The head's entries behind a trunk pass: the token at position p >= 1 with h[p - 1] (the pending row for the
// row's first token, this pass's rows after it), at cell p - 1.  Then the pending row (and its window) moves on.
void NcModel::mtp_entries(std::vector<Row>& rows, const int32_t* tokens, const float* h, int T, bool window,
                          float* mtp_logits) {
    (void) T;
    const int64_t E = geo_.E;
    std::vector<int32_t> etok;
    std::vector<Row> mrows;
    struct Src { const float* p; };
    std::vector<Src> src;
    for (Row& r : rows) {
        Row m = r;
        m.off = (int) etok.size();
        m.n = 0;
        const bool pend = r.v.meta->has_pend && r.pos >= 1;
        int64_t first = -1;
        for (int j = 0; j < r.n; ++j) {
            const int64_t p = r.pos + j;
            if (p < 1) continue;
            const float* hp = j == 0 ? (pend ? r.v.mtp_h : nullptr) : h + (size_t) (r.off + j - 1) * E;
            if (!hp) continue;
            if (first < 0) first = p - 1;
            etok.push_back(tokens[r.off + j]);
            src.push_back({hp});
            ++m.n;
        }
        m.pos = first < 0 ? 0 : first;
        mrows.push_back(m);
    }
    const int M = (int) etok.size();
    if (M > 0) {
        float* emb = f(MT_EMB, (size_t) M * E);
        float* hin = f(MT_HIN, (size_t) M * E);
        embed(etok.data(), M, emb);
        for (int i = 0, n = 1; i < M; i += n, n = 1) {   // runs of neighbouring rows in one copy
            while (i + n < M && src[(size_t) (i + n)].p == src[(size_t) i].p + (size_t) n * E) ++n;
            dev::d2d(hin + (size_t) i * E, src[(size_t) i].p, (size_t) n * E * 4);
        }
        float* mh = mtp_logits ? f(MT_MH, (size_t) M * E) : nullptr;
        mtp_block(emb, hin, mrows, M, mh);
        if (mtp_logits) {   // tiles of the planned logits rows (a 262K-wide row is 1 MB)
            const int lt = (int) stages_[(size_t) cur_].plan.cap[MT_LOG] / (int) (geo_.V * 4);
            float* lg = f(MT_LOG, (size_t) lt * geo_.V);
            for (int i0 = 0; i0 < M; i0 += lt) {
                const int n = std::min(lt, M - i0);
                head_mm(mh + (size_t) i0 * E, lg, n);
                dev::d2h(mtp_logits + (size_t) i0 * geo_.V, lg, (size_t) n * geo_.V * 4);
            }
        }
    }
    for (Row& r : rows) {
        if (r.n <= 0) continue;
        Meta& m = *r.v.meta;
        if (window) {
            dev::d2d(r.v.mtp_h + E, r.v.mtp_h, (size_t) E * 4);
            dev::d2d(r.v.mtp_h + (size_t) 2 * E, h + (size_t) r.off * E, (size_t) r.n * E * 4);
            m.has_pend_win0 = m.has_pend;
        }
        dev::d2d(r.v.mtp_h, h + (size_t) (r.off + r.n - 1) * E, (size_t) E * 4);
        m.has_pend = 1;
    }
}

// ----------------------------------------------------------------------------------------- the forward pass
// tokens (T, host) in row-major order; on return S_H holds the T trunk h rows.
// ---- N1.3: one MoE block's split run under the residency.  moe_start (before the mixer: the router reads the
// shortcut, which the block computes first): the front, then the lane - the picks the card's cache does not
// hold, from the RAM tier or the file tier - on a thread beside the mixer.  moe_finish: the lane joined, its
// slots in, the card's experts from the tables, the back.  The slot order and the sums are moe_run's.

namespace {
bool lane_rows(uint32_t t) { return t == moe::kTypeMXFP4 || moe::act_q8_K(t); }

// a read this wide streams its non-resident experts to the card (invented threshold: QFN streams every routed
// expert on a layer split; a decode step's few picks stay on the lane)
constexpr int kStreamMinRows = 64;
constexpr int kPinSlots = kStreamPinSlots;   // the pinned ring's experts (two halves of 4: one filling while one copies)

NcStreamStage& stream_stage(int dev) {
    static std::mutex mu;
    static std::unique_ptr<NcStreamStage> st[16];
    std::lock_guard<std::mutex> g(mu);
    if (dev < 0 || dev >= 16) throw std::runtime_error("nemochonk: card index past the stream stages");
    if (!st[dev]) st[dev] = std::make_unique<NcStreamStage>();
    return *st[dev];
}

// the lane's worker threads: half the host's (the other half is the mixer's and the rest of the box's);
// NEMOCHONK_LANE_THREADS (test / A-B knob, read once) names the count directly
int lane_threads() {
    static const int n = [] {
        if (const char* e = std::getenv("NEMOCHONK_LANE_THREADS")) {
            const int v = std::atoi(e);
            if (v >= 1) return v;
        }
        return std::max(1, (int) std::thread::hardware_concurrency() / 2);
    }();
    return n;
}

// NEMOCHONK_LANE_SPLIT (nc-ram-experts-142 step 3): the lane claims row-chunks of an expert (up, barrier,
// down) instead of whole experts - QFN's run_split (engines/qfn/include/saguaro_qfn/kernels/cpu/pool.hpp:252-256).
// Rows are independent and each row accumulates in block order, so the numbers are bit-identical to the
// whole-expert arm; only the work-stealing changes.  Off until a card measures it (ref/RULES.md).
// call_once (not a plain `if (g < 0)`): concurrent first use by two models' step threads
// must read the env and log once, not race on the write.
bool lane_split_on() {
    static std::once_flag once;
    static int value = 0;
    std::call_once(once, [] {
        const char* e = std::getenv("NEMOCHONK_LANE_SPLIT");
        value = e ? std::atoi(e) : 0;
        if (value) std::fprintf(stderr, "nemochonk: NEMOCHONK_LANE_SPLIT on: the CPU lane splits experts' rows over its workers\n");
    });
    return value != 0;
}

// NEMOCHONK_STREAM_PARTIAL (nc-read-ram-142 step 3): a read layer past its stream cap streams the
// cap's first distinct misses instead of falling to the lane for all of them; the lane runs the
// rest.  QFN's CPU share (engines/qfn/src/prefill/prefill.cpp:238-267) splits streamed from
// CPU experts the other way; here the cap's stage booking bounds the streamed part.  Off until a
// card measures it (ref/RULES.md).
int g_stream_partial = -1;
bool stream_partial_on() {
    if (g_stream_partial < 0) {
        const char* e = std::getenv("NEMOCHONK_STREAM_PARTIAL");
        g_stream_partial = e ? std::atoi(e) : 0;
        if (g_stream_partial) std::fprintf(stderr, "nemochonk: NEMOCHONK_STREAM_PARTIAL on: a read layer past its stream cap streams the cap and lanes the rest\n");
    }
    return g_stream_partial != 0;
}

// NEMOCHONK_LANE_POOL (job 141, PLAN-speed-single-card-141 step 3): the lane's workers persist between the
// step's MoE layers (moe/moe_lane_pool.hpp; QFN's kernels/cpu/pool.hpp the idea source) instead of a spawn
// and a join per layer - on a single-card step the per-layer spawn ramp is a measurable share of the lane's
// wall time.  Off until a card measures it (ref/RULES.md): 0 spawns them per layer as before, 1 dispatches
// to the model's pool.  Read once per process (moe_gpu.cu's g_gv_stage's pattern), on the step's thread.
bool lane_pool_on() {
    static std::once_flag once;
    static int value = 0;
    std::call_once(once, [] {
        const char* e = std::getenv("NEMOCHONK_LANE_POOL");
        value = e ? std::atoi(e) : 0;
        if (value) std::fprintf(stderr, "nemochonk: NEMOCHONK_LANE_POOL on: the CPU lane keeps its workers\n");
    });
    return value != 0;
}

// one pick on the lane: the up with its relu^2 clamp, the down into the slot (moe_cpu_lane's rows - bit for bit
// the core's - for its types, the core's own rows for Q8_0)
void lane_pick(const moe::Layer& L, const uint8_t* up, const uint8_t* dn, const float* x, float* slot) {
    const size_t lat = L.p.latent, fexp = L.p.ffn;
    if (!lane_rows(L.t_up) || !lane_rows(L.t_down)) {
        std::vector<float> a(fexp);
        moe::expert_up(L.t_up, up, lat, fexp, x, a.data(), L.p.clamp);
        moe::expert_down(L.t_down, dn, fexp, lat, a.data(), slot);
        return;
    }
    std::vector<int8_t> ac(std::max(lat, fexp));
    std::vector<float> ad(std::max(moe::act_blocks(L.t_up, lat), moe::act_blocks(L.t_down, fexp)) + 1), a(fexp);
    const int8_t* ap[1] = {ac.data()};
    const float* dp[1] = {ad.data()};
    moe::act_quant(L.t_up, x, lat, ac.data(), ad.data());
    float* yp[1] = {a.data()};
    moe::lane::up(L.t_up, up, lat, fexp, ap, dp, 1, yp, L.p.clamp, 0, (int) fexp);
    moe::act_quant(L.t_down, a.data(), fexp, ac.data(), ad.data());
    float* sp[1] = {slot};
    moe::lane::down(L.t_down, dn, fexp, lat, ap, dp, 1, sp, 0, (int) lat);
}
}  // namespace

void NcModel::moe_start(int blk, const float* sh, int T, MoeJob& j) {
    const Weights::Blk& B = w_->blk[(size_t) blk];
    const moe::Layer& L = ops::moe_layer(*B.moe);
    const size_t k = L.p.top_k, lat = L.p.latent;
    j.stream_tab = nullptr;
    j.streamed.clear();
    j.on_card = false;
    j.lane_err = j.stream_err = nullptr;
    // QFN's step: routing on the card, no host round trip, when every expert of the layer is in VRAM (any T)
    if (dev::on_device() && ops::moe_routes_on_card() && !tap_ && !dev::switches().count_use && experts_->layer(B.expert_li).cache &&
        experts_->layer_resident(B.expert_li)) {
        if (ops::moe_read_ready(*B.moe, (size_t) T)) ops::moe_read_front(*B.moe, sh, (size_t) T);
        else ops::moe_front(*B.moe, sh, (size_t) T, nullptr, nullptr);
        j.on_card = true;
        j.any_lane = false;
        return;
    }
    j.ids.resize((size_t) T * k);
    j.latent.resize((size_t) T * lat);
    j.slots.assign((size_t) T * k * lat, 0.0f);
    ops::moe_front(*B.moe, sh, (size_t) T, j.ids.data(), j.latent.data());
    if (tap_) {   // the picks as floats (the goldens' ffn_moe_topk seam)
        std::vector<float> pf(j.ids.begin(), j.ids.end());
        dev::Buf b(pf.size() * 4);
        dev::h2d(b.get(), pf.data(), pf.size() * 4);
        tap_((B.mtp ? "mtp.ffn_moe_topk-" : "ffn_moe_topk-") + std::to_string(blk), b.as<float>(), pf.size());
    }
    const int li = B.expert_li;
    experts_->note_use(li, j.ids.data(), j.ids.size());
    j.any_lane = false;
    for (int32_t e : j.ids) j.any_lane |= !experts_->in_vram(li, e);
    if (!j.any_lane) return;
    // partial streaming is the moe_experts path only: moe_read_finish (the grouped read) takes a
    // full table, so a partial layer keeps the lane-only decision there (stream_in returns false)
    if (T >= kStreamMinRows && dev::on_device() && experts_->layer(li).cache &&
        stream_in(li, T, j, stream_partial_on() && !ops::moe_read_ready(*B.moe, (size_t) T)))
        if (!j.any_lane) return;   // fully streamed; a partial layer falls through to the lane below
    const bool pooled = lane_pool_on();
    // the pool is made here, on the step's thread, at the first lane dispatch (moe_start runs one layer at a
    // time per model - moe_finish joins the lane before the next moe_start); the mutex makes even a
    // concurrent first dispatch on this model create it once
    {
        static std::mutex pool_mu;
        std::lock_guard<std::mutex> g(pool_mu);
        if (pooled && !lane_pool_) lane_pool_ = std::make_unique<moe::LanePool>(lane_threads());
    }
    auto work = [this, li, &L, &j, k, lat, T, pooled] {
        try {
            // the lane's picks grouped by expert: each expert's rows read once, its picks up to kMaxN a call, the
            // experts spread over worker threads (every pick writes its own slot - the same numbers as one by one)
            std::vector<std::vector<int>> by_e(L.p.experts);
            std::vector<int> order;
            for (size_t i = 0; i < (size_t) T * k; ++i) {
                const int e = j.ids[i];
                if (experts_->in_vram(li, e)) continue;
                if (!j.streamed.empty() && j.streamed[(size_t) e]) continue;   // partial streaming: on the card
                if (by_e[(size_t) e].empty()) order.push_back(e);
                by_e[(size_t) e].push_back((int) i);
            }
            std::atomic<size_t> next{0};
            std::mutex emu;
            std::exception_ptr werr;
            const bool rows = lane_rows(L.t_up) && lane_rows(L.t_down);
            const size_t fexp = L.p.ffn;
            if (lane_split_on() && rows) {   // QFN's run_split: row-chunks, up then down, bit-identical rows
                struct Chunk { int e, g0, nt, r0, r1; };
                std::vector<Chunk> upc, dnc;
                auto add_chunks = [&](std::vector<Chunk>& v, size_t out) {
                    for (int e : order) {
                        const std::vector<int>& its = by_e[(size_t) e];
                        for (size_t g0 = 0; g0 < its.size(); g0 += moe::lane::kMaxN) {
                            const int nt = (int) std::min<size_t>(moe::lane::kMaxN, its.size() - g0);
                            for (int r0 = 0; r0 < (int) out; r0 += 256)
                                v.push_back({e, (int) g0, nt, r0, (int) std::min<size_t>(out, (size_t) r0 + 256)});
                        }
                    }
                };
                add_chunks(upc, fexp);
                add_chunks(dnc, lat);
                // the up outputs, by pick index: the down phase reads the whole row a chunk writes
                // (booked here, freed when work() returns - no card buffer; T * top_k * fexp floats,
                // 8 MiB a 64-row step at top_k 8, 4096 wide, 10 MiB at top_k 10)
                std::vector<float> upbuf((size_t) T * k * fexp);
                const int nw = lane_threads();
                const size_t nb = std::max(moe::act_blocks(L.t_up, lat), moe::act_blocks(L.t_down, fexp)) + 1;
                std::atomic<size_t> next_up{0}, next_dn{0};
                // moe_lane_split.hpp: the per-worker buffers are allocated inside the try and
                // the barrier is arrived at on every path, so a worker that fails before it
                // records werr instead of hanging the pool / terminating a spawned thread
                moe::split_dispatch(
                    nw, pooled ? lane_pool_.get() : nullptr, emu, werr,
                    (size_t) moe::lane::kMaxN * std::max(lat, fexp), (size_t) moe::lane::kMaxN * nb,
                    [&](moe::SplitWorkerState& st, std::vector<int8_t>& ac, std::vector<float>& ad) {
                        for (size_t ci; (ci = next_up.fetch_add(1)) < upc.size();) {
                            const Chunk& c = upc[ci];
                            if (c.e != st.cached_e) {
                                experts_->host_rows(li, c.e, st.stage, &st.up, &st.dn);
                                st.cached_e = c.e;
                            }
                            const int8_t* ap[moe::lane::kMaxN];
                            const float* dp[moe::lane::kMaxN];
                            float* yp[moe::lane::kMaxN];
                            const std::vector<int>& its = by_e[(size_t) c.e];
                            for (int q = 0; q < c.nt; ++q) {
                                const int i = its[(size_t) c.g0 + q];
                                int8_t* cc = ac.data() + (size_t) q * std::max(lat, fexp);
                                float* dd = ad.data() + (size_t) q * nb;
                                moe::act_quant(L.t_up, j.latent.data() + (size_t) (i / k) * lat, lat, cc, dd);
                                ap[q] = cc, dp[q] = dd, yp[q] = upbuf.data() + (size_t) i * fexp + c.r0;
                            }
                            moe::lane::up(L.t_up, st.up, lat, fexp, ap, dp, c.nt, yp, L.p.clamp, c.r0, c.r1);
                        }
                    },
                    [&](moe::SplitWorkerState& st, std::vector<int8_t>& ac, std::vector<float>& ad) {
                        for (size_t ci; (ci = next_dn.fetch_add(1)) < dnc.size();) {
                            const Chunk& c = dnc[ci];
                            if (c.e != st.cached_e) {
                                experts_->host_rows(li, c.e, st.stage, &st.up, &st.dn);
                                st.cached_e = c.e;
                            }
                            const int8_t* ap[moe::lane::kMaxN];
                            const float* dp[moe::lane::kMaxN];
                            float* yp[moe::lane::kMaxN];
                            const std::vector<int>& its = by_e[(size_t) c.e];
                            for (int q = 0; q < c.nt; ++q) {
                                const int i = its[(size_t) c.g0 + q];
                                int8_t* cc = ac.data() + (size_t) q * std::max(lat, fexp);
                                float* dd = ad.data() + (size_t) q * nb;
                                moe::act_quant(L.t_down, upbuf.data() + (size_t) i * fexp, fexp, cc, dd);
                                ap[q] = cc, dp[q] = dd, yp[q] = j.slots.data() + (size_t) i * lat + c.r0;
                            }
                            moe::lane::down(L.t_down, st.dn, fexp, lat, ap, dp, c.nt, yp, c.r0, c.r1);
                        }
                    });
                if (werr) std::rethrow_exception(werr);
                return;
            }
            auto worker = [&] {
                try {
                    std::vector<uint8_t> stage;
                    const size_t nb = std::max(moe::act_blocks(L.t_up, lat), moe::act_blocks(L.t_down, fexp)) + 1;
                    std::vector<int8_t> ac((size_t) moe::lane::kMaxN * std::max(lat, fexp));
                    std::vector<float> ad((size_t) moe::lane::kMaxN * nb), a((size_t) moe::lane::kMaxN * fexp);
                    for (size_t oi; (oi = next.fetch_add(1)) < order.size();) {
                        const int e = order[oi];
                        const uint8_t *up = nullptr, *dn = nullptr;
                        experts_->host_rows(li, e, stage, &up, &dn);
                        const std::vector<int>& its = by_e[(size_t) e];
                        if (!rows) {
                            for (int i : its)
                                lane_pick(L, up, dn, j.latent.data() + (i / k) * lat, j.slots.data() + (size_t) i * lat);
                            continue;
                        }
                        for (size_t g0 = 0; g0 < its.size(); g0 += moe::lane::kMaxN) {
                            const int nt = (int) std::min<size_t>(moe::lane::kMaxN, its.size() - g0);
                            const int8_t* ap[moe::lane::kMaxN];
                            const float* dp[moe::lane::kMaxN];
                            float* yp[moe::lane::kMaxN];
                            for (int q = 0; q < nt; ++q) {
                                const int i = its[g0 + (size_t) q];
                                int8_t* c = ac.data() + (size_t) q * std::max(lat, fexp);
                                float* d = ad.data() + (size_t) q * nb;
                                moe::act_quant(L.t_up, j.latent.data() + (size_t) (i / k) * lat, lat, c, d);
                                ap[q] = c, dp[q] = d, yp[q] = a.data() + (size_t) q * fexp;
                            }
                            moe::lane::up(L.t_up, up, lat, fexp, ap, dp, nt, yp, L.p.clamp, 0, (int) fexp);
                            for (int q = 0; q < nt; ++q) {
                                moe::act_quant(L.t_down, yp[q], fexp, const_cast<int8_t*>(ap[q]),
                                               const_cast<float*>(dp[q]));
                                yp[q] = j.slots.data() + (size_t) its[g0 + (size_t) q] * lat;
                            }
                            moe::lane::down(L.t_down, dn, fexp, lat, ap, dp, nt, yp, 0, (int) lat);
                        }
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> g(emu);
                    if (!werr) werr = std::current_exception();
                }
            };
            if (pooled) {
                // the pool's workers run the same claim loop; dispatch returns when every one of them is back
                lane_pool_->dispatch(worker);
            } else {
                const int nw = (int) std::min<size_t>(order.size(), (size_t) lane_threads());
                std::vector<std::thread> pool;
                for (int w = 1; w < nw; ++w) pool.emplace_back(worker);
                worker();
                for (auto& t : pool) t.join();
            }
            if (werr) std::rethrow_exception(werr);
        } catch (...) {
            j.lane_err = std::current_exception();
        }
    };
    if (opt_.overlap) j.lane = std::thread(work);
    else work();
}

bool NcModel::stream_in(int li, int T, MoeJob& j, bool partial_ok) {
    const NcExperts::Layer& EL = experts_->layer(li);
    std::vector<int> order;
    {
        std::vector<char> seen(EL.n, 0);
        for (int32_t e : j.ids)
            if (!experts_->in_vram(li, e) && !seen[(size_t) e]) {
                seen[(size_t) e] = 1;
                order.push_back(e);
            }
    }
    const int64_t cap = stream_cap(EL.dev);
    // partial: past the cap, stream the first cap distinct misses (first-seen order) and let the
    // lane run the rest - the stage booking bounds the streamed part, so the cap stays
    const bool partial = partial_ok && cap >= 1 && (int64_t) order.size() > cap;
    if (cap >= 0 && (int64_t) order.size() > cap && !partial) return false;   // (the booked stage; past it the CPU lane)
    const size_t n_stream = partial ? (size_t) cap : order.size();
    const size_t ee = EL.up_e + EL.down_e;
    NcStreamStage& ss = stream_stage(EL.dev);
    const int b = ss.turn;
    try {   // the buffers on the layer's card, grown here (a refused allocation keeps the CPU lane)
        dev::OnDevice on(EL.dev);
        if (!ss.stream) ss.stream = dev::stream_new();
        if (ss.stage[b].size() < n_stream * ee) ss.stage[b] = dev::Buf(n_stream * ee);
        if (ss.tab[b].size() < 2 * EL.n * sizeof(void*)) ss.tab[b] = dev::Buf(2 * EL.n * sizeof(void*));
        if (ss.pin_bytes < kPinSlots * ee) {
            dev::free_pinned(ss.pin);
            ss.pin = nullptr;
            ss.pin_bytes = 0;
            ss.pin = dev::host_pinned(kPinSlots * ee);
            ss.pin_bytes = kPinSlots * ee;
        }
    } catch (const std::exception&) {
        return false;
    }
    ss.turn ^= 1;
    if (partial) {   // the streamed part's ids; the rest stay null in the table and the lane runs them
        j.streamed.assign(EL.n, 0);
        for (size_t q = 0; q < n_stream; ++q) j.streamed[(size_t) order[q]] = 1;
    } else {
        j.any_lane = false;   // every pick on the card
    }
    uint8_t* stage = ss.stage[b].as<uint8_t>();
    uint8_t* tabd = ss.tab[b].as<uint8_t>();
    j.stream_tab = reinterpret_cast<const uint8_t* const*>(tabd);
    (void) T;
    // the copies on a thread beside the mixer: host bytes -> the pinned ring (half by half) -> the stage
    std::exception_ptr* err = &j.stream_err;
    experts_->note_stream(n_stream, partial);
    j.stream = std::thread([this, li, &EL, &ss, order = std::move(order), n_stream, stage, tabd, ee, err] {
        try {
            dev::OnDevice on(EL.dev);
            std::vector<const uint8_t*> tab = experts_->host_tab(li);
            std::vector<uint8_t> fstage;
            uint8_t* pin = static_cast<uint8_t*>(ss.pin);
            const int half = kPinSlots / 2;
            for (size_t q0 = 0, h = 0; q0 < n_stream; q0 += (size_t) half, h ^= 1) {
                if (q0 >= 2 * (size_t) half) dev::stream_sync(ss.stream);   // this half's last copies landed
                const size_t nq = std::min<size_t>((size_t) half, n_stream - q0);
                for (size_t q = 0; q < nq; ++q) {
                    const int e = order[q0 + q];
                    const uint8_t *up = nullptr, *dn = nullptr;
                    experts_->host_rows(li, e, fstage, &up, &dn);
                    uint8_t* slot = pin + (h * (size_t) half + q) * ee;
                    std::memcpy(slot, up, EL.up_e);
                    std::memcpy(slot + EL.up_e, dn, EL.down_e);
                    uint8_t* dst = stage + (q0 + q) * ee;
                    dev::h2d_async(dst, slot, ee, ss.stream);
                    tab[(size_t) e] = dst;
                    tab[EL.n + (size_t) e] = dst + EL.up_e;
                }
            }
            dev::stream_sync(ss.stream);
            dev::h2d(tabd, tab.data(), tab.size() * sizeof(void*));
        } catch (...) {
            *err = std::current_exception();   // moe_finish rethrows
        }
    });
    return true;
}

void NcModel::moe_finish(int blk, const float* fin, int T, float* y, MoeJob& j) {
    const Weights::Blk& B = w_->blk[(size_t) blk];
    if (j.lane.joinable()) j.lane.join();
    if (j.stream.joinable()) j.stream.join();
    if (j.lane_err) std::rethrow_exception(j.lane_err);
    if (j.stream_err) std::rethrow_exception(j.stream_err);
    const int li = B.expert_li;
    auto experts = [&] {
        dev::mark("experts");
        if (experts_->ep(li))
            ops::moe_experts_ep(*B.moe, (size_t) T, experts_->up_tab(li), experts_->down_tab(li),
                                experts_->layer(li).dev, experts_->layer(li).far_dev, experts_->far_up_tab(li),
                                experts_->far_down_tab(li), experts_->far_up_on_owner(li));
        else
            ops::moe_experts(*B.moe, (size_t) T, experts_->up_tab(li), experts_->down_tab(li));
    };
    if ((j.on_card || j.stream_tab) && ops::moe_read_ready(*B.moe, (size_t) T)) {
        const NcExperts::Layer& EL = experts_->layer(li);
        if (j.stream_tab)
            ops::moe_read_finish(*B.moe, fin, (size_t) T, y, j.stream_tab, j.stream_tab + EL.n, -1, nullptr, nullptr);
        else if (experts_->ep(li))
            ops::moe_read_finish(*B.moe, fin, (size_t) T, y, experts_->up_tab(li), experts_->down_tab(li), EL.far_dev,
                                 experts_->far_up_tab(li), experts_->far_down_tab(li));
        else
            ops::moe_read_finish(*B.moe, fin, (size_t) T, y, experts_->up_tab(li), experts_->down_tab(li), -1, nullptr,
                                 nullptr);
        return;
    }
    if (j.on_card) {
        experts();
        dev::mark("shared expert + sum");
        ops::moe_back(*B.moe, fin, (size_t) T, y);
        return;
    }
    if (j.stream_tab && j.any_lane) {   // partial streaming: the lane's picks are in j.slots, the
        // streamed and resident picks go through the read's tables (null entries are skipped by
        // moe_experts, so each pick is written by exactly one side, as in the lane-only path)
        ops::moe_put_slots(*B.moe, (size_t) T, j.slots.data());
        const size_t n = experts_->layer(B.expert_li).n;
        ops::moe_experts(*B.moe, (size_t) T, j.stream_tab, j.stream_tab + n);
        ops::moe_back(*B.moe, fin, (size_t) T, y);
        return;
    }
    if (j.stream_tab) {   // a streamed read: every pick on the card through the read's tables
        const size_t n = experts_->layer(B.expert_li).n;
        ops::moe_experts(*B.moe, (size_t) T, j.stream_tab, j.stream_tab + n);
        ops::moe_back(*B.moe, fin, (size_t) T, y);
        return;
    }
    if (j.any_lane) ops::moe_put_slots(*B.moe, (size_t) T, j.slots.data());
    if (experts_->layer(B.expert_li).cache)   // a lane-only layer (no card rows for its type) has none here
        experts();
    ops::moe_back(*B.moe, fin, (size_t) T, y);
}

namespace {
std::atomic<uint64_t> g_kscratch_gen{0};
thread_local uint64_t t_kscratch_gen = ~0ull;   // the bind this thread last reserved for
}  // namespace

void NcModel::reserve_kernel_scratch() {
    if (!dev::on_device()) return;
    if (!kscratch_gen_) kscratch_gen_ = ++g_kscratch_gen;
    if (t_kscratch_gen == kscratch_gen_) return;
    for (const StageRt& st : stages_)
        if (!ops::kernel_scratch_reserve(st.dev, st.ks))
            throw std::runtime_error("nemochonk: the kernels' scratch (" + std::to_string(st.kscratch >> 20) +
                                     " MiB) does not fit on card " + std::to_string(st.dev));
    t_kscratch_gen = kscratch_gen_;
}

void NcModel::pass(std::vector<Row>& rows, const int32_t* tokens, int T, bool window, float*, bool,
                   float* mtp_logits) {
    reserve_kernel_scratch();
    const int64_t E = geo_.E, S = geo_.S;
    const double eps = geo_.eps;
    const Weights& W = *w_;
    // PLAN-nc-speed-ep's runtime walk: the working buffers of the current stage's members (a stage's scratch
    // is per member runtime).  The group's members hold identical streams - the per-sub-layer reduces land
    // the same bits on every member (the Comm's member-order sum, the replicated norms' one body) - so the
    // stage hand-off reads rank 0's and the replicated parts run per member on the replicated residual.
    int mx = 1;
    for (const NcStage& st : place_.stages) mx = std::max(mx, st.n_members());
    std::vector<float*> streams((size_t) mx), mid((size_t) mx), cur((size_t) mx), sh((size_t) mx),
        fin((size_t) mx), y((size_t) mx);
    auto rework = [&](int sb) {
        const NcStage& ps = place_.stages[(size_t) sb];
        for (int r = 0; r < ps.n_members(); ++r) {
            to_member(stage_first(sb) + r);
            streams[(size_t) r] = f(S_STREAMS, (size_t) T * S * E);
            mid[(size_t) r] = f(S_MID, (size_t) T * S * E);
            cur[(size_t) r] = f(S_CUR, (size_t) T * E);
            sh[(size_t) r] = f(S_SHORT, (size_t) T * E);
            fin[(size_t) r] = f(S_FIN, (size_t) T * E);
            y[(size_t) r] = f(S_Y, (size_t) T * E);
        }
    };
    // the group's all-reduce of the members' row-parallel partials: every member pushes, then every member
    // completes (the two phases gl-speed-tp's walk runs; one host thread drives the group - the pushes'
    // stream syncs and the flags' stamps order the payload, nc_tp_comm.hpp)
    auto tp_reduce = [&](int m0, int tpw, std::vector<float*>& yy, size_t bytes) {
        for (int r = 0; r < tpw; ++r) {
            to_member(m0 + r);
            if (!stages_[(size_t) cur_].comm->push_reduce(nullptr, yy[(size_t) r], bytes,
                                                          saguaro::exec::DType::Float32))
                throw std::runtime_error("nemochonk: the TP all-reduce's push refused on card " +
                                         std::to_string(stages_[(size_t) cur_].dev));
        }
        for (int r = 0; r < tpw; ++r) {
            to_member(m0 + r);
            if (!stages_[(size_t) cur_].comm->complete_reduce(nullptr, yy[(size_t) r]))
                throw std::runtime_error("nemochonk: the TP all-reduce refused on card " +
                                         std::to_string(stages_[(size_t) cur_].dev));
        }
    };
    int cur_sb = 0;
    rework(0);
    for (int r = 0; r < place_.stages[0].n_members(); ++r) {   // the embedding on every stream, every member
        to_member(stage_first(0) + r);
        float* x0 = f(S_EMB, (size_t) T * E);
        embed(tokens, T, x0);
        // host-pictures-141 step 2: a read's picture rows replace the pad tokens' embeddings at their
        // positions (ReadCtx::pictures, set by prefill; absolute positions, intersected with this chunk).
        // The embed's figure stands everywhere else; a picture the chunk does not cover is left alone.
        if (!pics_.empty() && !rows.empty()) {
            const int64_t base = rows[0].pos;
            for (const sm::PictureRows& p : pics_) {
                if (p.n_embd != E)
                    throw std::runtime_error("nemochonk: the picture rows are " + std::to_string(p.n_embd) +
                                             "-wide, the model's embedding is " + std::to_string(E) + "-wide");
                const int64_t lo = std::max<int64_t>(p.pos, base);
                const int64_t hi = std::min<int64_t>(p.pos + p.n, base + (int64_t) T);
                if (lo >= hi) continue;
                const float* src = p.rows + (size_t)(lo - p.pos) * (size_t) p.n_embd;
                dev::h2d(x0 + (size_t)(lo - base) * (size_t) E, src, (size_t)(hi - lo) * (size_t) E * 4);
            }
        }
        dev::zero(mid[(size_t) r], (size_t) T * S * E * 4);
        k::hc_write(mid[(size_t) r], stages_[(size_t) cur_].zero_mix, stages_[(size_t) cur_].ones, x0,
                    streams[(size_t) r], T, S, E, nullptr);
    }
    if (tap_) {
        to_member(stage_first(0));
        tap_("embd", f(S_EMB, (size_t) T * E), (size_t) T * E);
        tap_("streams0", streams[0], (size_t) T * S * E);
    }
    for (const Weights::Blk& B : W.blk) {
        if (B.mtp) continue;
        const int sb = place_.stage_of_block(B.index);
        const NcStage& ps = place_.stages[(size_t) sb];
        const int tpw = ps.n_members();
        const int m0 = stage_first(sb);
        if (sb != cur_sb) {   // the stage hand-off: the three streams to every member of the next stage
            if (sb != cur_sb + 1) throw std::runtime_error("nemochonk: the placement's stages are not in block order");
            const float* src = streams[0];   // rank 0's (the members' are identical after the reduces)
            for (int r = 0; r < tpw; ++r) {
                to_member(m0 + r);
                handoffs_[(size_t) cur_sb][(size_t) r]->move(f(S_STREAMS, (size_t) T * S * E), src,
                                                             (size_t) T * S * E * 4);
            }
            cur_sb = sb;
            rework(sb);
        }
        for (int r = 0; r < tpw; ++r) {   // the block's pre-norms, replicated: every member norms its streams
            to_member(m0 + r);
            const Weights::MW& M = B.mem[(size_t) r];
            k::hc_read_norm(streams[(size_t) r], M.attn_read, M.attn_norm, cur[(size_t) r], T, S, E, eps,
                            k::MmAct::None, nullptr);
            if (B.ffn == 'm' && r == 0)   // (the MoE block's shortcut: the block's MoE runs on rank 0)
                k::hc_read_norm(streams[0], M.moe_read, M.pre_exp_norm, sh[0], T, S, E, eps, k::MmAct::None, nullptr);
        }
        if (tap_) tap_("pre_attn_norm-" + std::to_string(B.index), cur[0], (size_t) T * E);
        MoeJob job;
        if (B.expert_li >= 0) {
            to_member(m0);
            moe_start(B.index, sh[0], T, job);
        }
        struct Join {   // a throw in the mixer still joins the lane and the stream
            MoeJob& j;
            ~Join() {
                if (j.lane.joinable()) j.lane.join();
                if (j.stream.joinable()) j.stream.join();
            }
        } join{job};
        if (B.mixer == 'g') {
            for (int r = 0; r < tpw; ++r) {
                to_member(m0 + r);
                gdp_layer(B.index, r, cur[(size_t) r], y[(size_t) r], rows, T, window);
            }
        } else {
            for (int r = 0; r < tpw; ++r) {
                to_member(m0 + r);
                attn_layer(B.index, r, cur[(size_t) r], y[(size_t) r], rows, T, false);
            }
        }
        if (tpw > 1) tp_reduce(m0, tpw, y, (size_t) T * E * 4);   // one in-pair reduce per sub-layer
        if (tap_) {
            tap_("attn_norm-" + std::to_string(B.index), cur[0], (size_t) T * E);
            tap_("mixer_out-" + std::to_string(B.index), y[0], (size_t) T * E);
        }
        for (int r = 0; r < tpw; ++r) {
            to_member(m0 + r);
            const Weights::MW& M = B.mem[(size_t) r];
            k::hc_write(streams[(size_t) r], M.attn_mix, M.attn_write, y[(size_t) r], mid[(size_t) r], T, S, E,
                        nullptr);
        }
        if (B.ffn == 'n') {
            if (tap_) tap_("l_out-" + std::to_string(B.index), mid[0], (size_t) T * S * E);
            for (int r = 0; r < tpw; ++r) std::swap(streams[(size_t) r], mid[(size_t) r]);
            continue;
        }
        if (B.ffn == 'm') {
            // the MoE block: the router / latent / shared expert are replicated - the block's MoE runs on
            // the group's rank 0 (under the residency its routed experts are split across the group's pair
            // by nc_ep.hpp's pool pick - the far card is the group's rank 1, both compute their picks at
            // once and the one in-pair combine lands the owner's slots), its output goes to the group's
            // other members
            to_member(m0);
            k::hc_read_norm(mid[0], B.mem[0].ffn_read, B.mem[0].ffn_norm, fin[0], T, S, E, eps, k::MmAct::None,
                            nullptr);
            if (tap_) {
                tap_("ffn_inp-" + std::to_string(B.index), fin[0], (size_t) T * E);
                tap_("shortcut-" + std::to_string(B.index), sh[0], (size_t) T * E);
            }
            if (B.expert_li >= 0) moe_finish(B.index, fin[0], T, y[0], job);
            else ops::moe_run(*B.moe, fin[0], sh[0], (size_t) T, y[0]);
            for (int r = 1; r < tpw; ++r)
                dev::d2d_peer(y[(size_t) r], stages_[(size_t) m0 + r].dev, y[0], stages_[(size_t) m0].dev,
                              (size_t) T * E * 4);
        } else {
            for (int r = 0; r < tpw; ++r) {   // the dense FFN: the group's plan's cut (column-parallel up,
                to_member(m0 + r);            // row-parallel down, one in-pair reduce)
                const Weights::MW& M = B.mem[(size_t) r];
                k::hc_read_norm(mid[(size_t) r], M.ffn_read, M.ffn_norm, fin[(size_t) r], T, S, E, eps,
                                k::MmAct::None, nullptr);
            }
            if (tap_) tap_("ffn_inp-" + std::to_string(B.index), fin[0], (size_t) T * E);
            for (int r = 0; r < tpw; ++r) {
                to_member(m0 + r);
                const Weights::MW& M = B.mem[(size_t) r];
                float* up = f(S_UP, (size_t) T * M.up.out);
                const int64_t ld0[1] = {0};
                if (B.sp_up) {
                    float* const ys[1] = {up};
                    B.sp_up->run(fin[(size_t) r], ys, ld0, T);
                } else {
                    ops::matmul(M.up, fin[(size_t) r], up, T);
                }
                k::ffn_relu2_clamp(up, (size_t) T * M.up.out, geo_.clamp, nullptr);
                if (B.sp_down) {
                    float* const ys[1] = {y[(size_t) r]};
                    B.sp_down->run(up, ys, ld0, T);
                } else {
                    ops::matmul(M.down, up, y[(size_t) r], T);
                }
            }
            if (tpw > 1) tp_reduce(m0, tpw, y, (size_t) T * E * 4);
        }
        for (int r = 0; r < tpw; ++r) {
            to_member(m0 + r);
            const Weights::MW& M = B.mem[(size_t) r];
            k::hc_write(mid[(size_t) r], M.ffn_mix, M.ffn_write, y[(size_t) r], streams[(size_t) r], T, S, E,
                        nullptr);
        }
        if (tap_) {
            tap_("ffn_out-" + std::to_string(B.index), y[0], (size_t) T * E);
            tap_("l_out-" + std::to_string(B.index), streams[0], (size_t) T * S * E);
        }
    }
    // the last stage: the output norm on the head's card (rank 0), the MTP entries behind it
    const int last = (int) place_.stages.size() - 1;
    to_member(stage_first(last));
    float* h = f(S_H, (size_t) T * E);
    k::hc_read_norm(streams[0], W.head_read, W.out_norm, h, T, S, E, eps, k::MmAct::None, nullptr);
    if (tap_) tap_("result_norm", h, (size_t) T * E);
    if (mtp_on_) mtp_entries(rows, tokens, h, T, window, mtp_logits);
    for (Row& r : rows) {
        Meta& m = *r.v.meta;
        m.len = r.pos + r.n;
        if (window) {
            m.win_base = r.pos;
            m.win_n = r.n;
            m.rollback = replay_on() ? 1 : 0;   // N2: the window's slots hold this mode's record
        }
    }
}

bool NcModel::pair_split_on() {
    const char* e = std::getenv("NEMOCHONK_PAIR_SPLIT");
    return dev::on_device() && !(e && e[0] == '0');
}

bool NcModel::ep_on() {
    const char* e = std::getenv("NEMOCHONK_EP");
    return pair_split_on() && !(e && e[0] == '0');
}

// N2's rollback mode (the plan's switch): the option's arm and the env's arm - NEMOCHONK_GDP_ROLLBACK=replay
// (or the programmatic arm NcOptions::gdp_replay, the tests' and the harness's) runs the replay arm; unset or
// =snapshot keeps the old per-position snapshot path for every model - the rc1 path and the A/B's arm
// (rc2: the replay arm ships off until the card window measures it; the family's idiom, pair_split_on's arm,
// read once per process) - and the geometry's fit: the replay arm stages one position's scan inputs
// (q | k | v | decay | beta, the gdp_step's own inputs) in a window slot's state half, so a geometry whose
// state (d, h, v) is narrower than the inputs cannot stage and keeps the snapshot path.  The geometry
// decides, so describe() and bind() - and every model over one geometry - agree on the mode without talking
// to each other
bool NcModel::replay_on() const {
    static const int env_arm = [] {
        const char* e = std::getenv("NEMOCHONK_GDP_ROLLBACK");
        if (e != nullptr && std::strcmp(e, "replay") == 0) return 1;
        return 0;   // unset, =snapshot or anything else: the snapshot path (the rc1 path)
    }();
    if (!opt_.gdp_replay && !env_arm) return false;
    static const bool snap_env = [] {
        const char* e = std::getenv("NEMOCHONK_GDP_ROLLBACK");
        return e != nullptr && std::strcmp(e, "snapshot") == 0;
    }();
    if (snap_env) return false;
    const kernels::GdpShapes& s = geo_.gs;
    if (s.d <= 0 || s.h <= 0 || s.v <= 0 || s.r <= 0) return false;
    const int64_t stage = s.h * (s.d * (1 + s.r) + s.r * s.v + 1 + s.r);   // q | k | v | decay | beta
    return stage <= s.d * s.h * s.v;
}

float* NcModel::replay_o(int dev) {
    const size_t seat = dev >= 0 && dev < 16 ? (size_t) dev : 0;
    if (gdp_o_.empty()) gdp_o_.resize(16);
    const int64_t hv = geo_.gs.h * geo_.gs.v;
    if (!gdp_o_[seat].get()) gdp_o_[seat] = dev::Buf((size_t) hv * 4);
    return gdp_o_[seat].as<float>();
}

const std::vector<int32_t>& NcModel::draft_vocab(int64_t vocab) {
    static const std::vector<int32_t> ids = [&] {
        std::vector<int32_t> v;
        const char* p = std::getenv("NEMOCHONK_DRAFT_VOCAB");
        if (!p || !*p) return v;
        std::ifstream in(p, std::ios::binary);
        const std::string raw((std::istreambuf_iterator<char>(in)), {});
        std::string err;
        v.resize(raw.size() / 4);
        std::memcpy(v.data(), raw.data(), v.size() * 4);
        if (raw.empty() || raw.size() % 4) err = "not a file of int32 ids";
        else mtp::validate_draft_vocab(v.data(), (int64_t) v.size(), vocab, err);
        if (!err.empty()) v.clear(), std::fprintf(stderr, "[nemochonk] draft vocabulary %s: %s; drafts use the whole head\n", p, err.c_str());
        else std::fprintf(stderr, "[nemochonk] drafts are picked from %zu tokens (%s)\n", v.size(), p);
        return v;
    }();
    return ids;
}
uint64_t NcModel::draft_vocab_bytes(uint32_t head_type, int64_t head_in, int64_t vocab) {
    return (uint64_t) draft_vocab(vocab).size() * moe::row_bytes(head_type, (size_t) head_in);
}
bool NcModel::head_split_on(uint32_t head_type, int64_t head_in) {
    // the split head's rows are gathered whole by row_bytes (the head_parts upload): the same question as
    // the row cut's (moe::rows_cut_ok, PLAN-nc-tp-col-cut) - the type has rows and the row's width a whole
    // number of its blocks (the K-quants' 256; the published heads' dim is) - so the booking (head_on from
    // costs_.head_split) and the bind's split agree for every type either answers yes for
    return dev::on_device() && ops::mat_supported(head_type) && moe::rows_cut_ok(head_type, head_in) &&
           !std::getenv("NEMOCHONK_HEAD_ONE");
}

// the head over n rows of h (on the current stage's card) into lg (any card or the host): the split parts each
// take h's tile over the link and write their vocab columns of lg
void NcModel::head_mm(const float* h, float* lg, int n) {
    Weights& W = *w_;
    if (W.head_parts.empty()) {
        ops::matmul(W.head, h, lg, n);
        return;
    }
    const int64_t E = geo_.E, V = geo_.V;
    const int sd = stages_[(size_t) cur_].dev;
    if (sd < 0 || sd >= 16) throw std::runtime_error("nemochonk: head card past 16");
    // event-ordered over the cards' null streams (no host wait): each part reads the h tile over P2P / the
    // driver's bounce, computes its vocab rows, sends them back; the calling card scatters them into lg
    if (!W.head_ev[sd]) W.head_ev[sd] = dev::event_new(sd);
    for (Weights::HeadPart& p : W.head_parts) {
        if (p.dev != sd && !p.ev) p.ev = dev::event_new(p.dev);
        if (p.dev != sd && !p.back[sd].get()) {
            dev::OnDevice on(sd);
            p.back[sd] = dev::Buf((size_t) kHeadTile * (size_t) p.m.out * 4);
        }
    }
    for (int i0 = 0; i0 < n; i0 += kHeadTile) {
        const int nn = std::min(kHeadTile, n - i0);
        const float* src = h + (size_t) i0 * E;
        dev::event_record(W.head_ev[sd]);
        for (Weights::HeadPart& p : W.head_parts) {
            if (p.dev == sd) continue;
            dev::OnDevice on(p.dev);
            dev::stream_wait_event(W.head_ev[sd]);
            dev::peer_async(p.h.get(), p.dev, src, sd, (size_t) nn * E * 4);
            ops::matmul(p.m, p.h.as<const float>(), p.lg.as<float>(), nn);
            dev::peer_async(p.back[sd].get(), sd, p.lg.get(), p.dev, (size_t) nn * p.m.out * 4);
            dev::event_record(p.ev);
        }
        for (Weights::HeadPart& p : W.head_parts) {
            if (p.dev != sd) continue;
            ops::matmul(p.m, src, p.lg.as<float>(), nn);
            const ops::ScatterSeg sg{lg + (size_t) i0 * V + p.row0, V, p.m.out};
            ops::scatter_segs(p.lg.as<const float>(), &sg, 1, nn);
        }
        for (Weights::HeadPart& p : W.head_parts) {
            if (p.dev == sd) continue;
            dev::stream_wait_event(p.ev);
            const ops::ScatterSeg sg{lg + (size_t) i0 * V + p.row0, V, p.m.out};
            ops::scatter_segs(p.back[sd].as<const float>(), &sg, 1, nn);
        }
    }
}

void NcModel::head_into(const float* h, float* out, int n) {
    if (n <= 0) return;
    const int od = dev::ptr_device(out), sd = stages_[(size_t) cur_].dev;
    if (od < 0 || od == sd) {   // (the split head's parts scatter on this card: a window elsewhere goes the copy way)
        head_mm(h, out, n);
        if (od < 0 && dev::on_device()) dev::sync();   // a host window (tests, the run tool): the rows are read next
        return;
    }
    // the window is on another card (a layer split ends on the last stage's): the head on this card would write
    // through a pointer it cannot reach - the illegal access the 4-card read hit
    const int64_t V = geo_.V;
    const int lt = (int) (stages_[(size_t) cur_].plan.cap[S_LOG] / (size_t) (V * 4));
    if (lt < 1) throw std::runtime_error("nemochonk: the last stage has no logits rows planned");
    float* lg = f(S_LOG, (size_t) lt * V);
    for (int i0 = 0; i0 < n; i0 += lt) {
        const int nn = std::min(lt, n - i0);
        head_mm(h + (size_t) i0 * geo_.E, lg, nn);
        dev::d2d_peer(out + (size_t) i0 * V, od, lg, sd, (size_t) nn * V * 4);
    }
}

// ----------------------------------------------------------------------------------------------- the calls
int NcModel::read_pass() const {
    const int step = std::max(1, opt_.max_chunk);
    if (step <= (int) moe::kPickRows) return step;
    if (dev::switches().count_use) return (int) moe::kPickRows;
    for (const Weights::Blk& B : w_->blk)   // the per-pick path's buffers hold kPickRows
        if (B.moe && !(B.expert_li >= 0 && experts_->layer(B.expert_li).cache && experts_->layer_resident(B.expert_li) &&
                       ops::moe_read_ready(*B.moe, (size_t) step)))
            return (int) moe::kPickRows;
    return step;
}
sm::Status NcModel::prefill(const sm::SeqView& row, std::span<const int32_t> chunk, sm::ReadCtx& ctx) {
    if (!bound_) return sm::Status::fail("nemochonk: prefill before bind");
    if (chunk.empty()) return {};
    try {
        step_tails();
        stage_scratch(&ctx.scratch);
        // host-pictures-141 step 2: the read's picture rows (absolute positions) for the pass's splice;
        // cleared when the read ends, so a decode or a draft never sees them
        pics_ = ctx.pictures;
        struct ClearPics {
            std::span<const sm::PictureRows>* pics;
            ~ClearPics() { *pics = {}; }
        } clear_pics{&pics_};
        const int step = read_pass();
        for (size_t done = 0; done < chunk.size(); done += (size_t) step) {
            const int n = (int) std::min(chunk.size() - done, (size_t) step);
            std::vector<Row> rows(1);
            sm::SeqView sv = row;
            sv.pos = row.pos + (int64_t) done;
            sm::Status st = begin(rows[0], sv, n);
            if (!st.ok) return st;
            rows[0].off = 0;
            void*& pe = pass_ev_[passes_ % kReadPasses];
            if (pe) dev::event_host_wait(pe);
            pass(rows, chunk.data() + done, n, false, nullptr, false, nullptr);
            if (!pe) pe = dev::event_new(dev::current_device());
            dev::event_record(pe);   // (pass() ends on the head's card)
            ++passes_;
            if (done + (size_t) n == chunk.size() && ctx.logits && ctx.logits->rows)
                head_into(f(S_H, 0) + (size_t) (n - 1) * geo_.E, const_cast<float*>(ctx.logits->rows), 1);
            if (stop_flag_ && stop_flag_->load() && done + (size_t) n < chunk.size())
                return sm::Status{true, "", true, (int64_t) (done + (size_t) n)};   // (quit between passes: the passes done stand)
        }
        // beside chats that decode the host sizes the next chunk by this call's time: the passes end within it
        if (std::exchange(stepped_, false)) dev::event_host_wait(pass_ev_[(passes_ - 1) % kReadPasses]);
        return {};
    } catch (const std::exception& e) {
        return sm::Status::fail(std::string("nemochonk prefill: ") + e.what());
    }
}

sm::Status NcModel::prefill_logits(const sm::SeqView& row, std::span<const int32_t> chunk,
                                   std::vector<float>& logits, std::vector<float>* mtp_logits,
                                   const std::vector<int64_t>* keep) {
    if (!bound_) return sm::Status::fail("nemochonk: prefill before bind");
    logits.clear();
    if (mtp_logits) mtp_logits->clear();
    try {
        stage_scratch(nullptr);
        const int step = read_pass();
        const int64_t V = geo_.V;
        for (size_t done = 0; done < chunk.size(); done += (size_t) step) {
            const int n = (int) std::min(chunk.size() - done, (size_t) step);
            std::vector<Row> rows(1);
            sm::SeqView sv = row;
            sv.pos = row.pos + (int64_t) done;
            sm::Status st = begin(rows[0], sv, n);
            if (!st.ok) return st;
            std::vector<float> ml;
            if (mtp_logits && mtp_on_) ml.resize((size_t) n * V);
            pass(rows, chunk.data() + done, n, false, nullptr, false, ml.empty() ? nullptr : ml.data());
            const int lt = (int) stages_[(size_t) cur_].plan.cap[S_LOG] / (int) (V * 4);
            float* lg = f(S_LOG, (size_t) lt * V);
            const float* h = f(S_H, 0);
            if (!keep) {
                const size_t at = logits.size();
                logits.resize(at + (size_t) n * V);
                for (int i0 = 0; i0 < n; i0 += lt) {   // tiles of the planned logits rows
                    const int nn = std::min(lt, n - i0);
                    head_mm(h + (size_t) i0 * geo_.E, lg, nn);
                    dev::d2h(logits.data() + at + (size_t) i0 * V, lg, (size_t) nn * V * 4);
                }
            } else {   // the kept rows of this pass: runs of consecutive positions, tiled like the full dump
                const int64_t p0 = sv.pos;
                auto it = std::lower_bound(keep->begin(), keep->end(), p0);
                while (it != keep->end() && *it < p0 + n) {
                    const int i0 = (int) (*it - p0);
                    int nn = 1;
                    while (nn < lt && it + nn != keep->end() && *(it + nn) == *it + nn && i0 + nn < n) ++nn;
                    const size_t at = logits.size();
                    logits.resize(at + (size_t) nn * V);
                    head_mm(h + (size_t) i0 * geo_.E, lg, nn);
                    dev::d2h(logits.data() + at, lg, (size_t) nn * V * 4);
                    it += nn;
                }
            }
            if (!ml.empty()) {
                // the entries this pass made: n, or n - 1 at the conversation's first position
                const size_t made = (size_t) (sv.pos == 0 ? n - 1 : n);
                mtp_logits->insert(mtp_logits->end(), ml.begin(), ml.begin() + (ptrdiff_t) (made * V));
            }
        }
        return {};
    } catch (const std::exception& e) {
        return sm::Status::fail(std::string("nemochonk prefill: ") + e.what());
    }
}

// Whether a decode step of this shape is captured as one graph and replayed (PLAN-nc-speed-graphs R1).  The
// conditions a captured step needs are checked here; the one that is not yet met is named.  Until it is, the step
// runs eagerly (decode()'s body lambda) - a graph is only an optimization, never a second arithmetic.
bool NcModel::can_capture(int T, int width) const {
    if (T <= 0 || width <= 0) return false;
    if (!graph_cache_.supported()) return false;   // the CPU build / gpu::fake, or an sm_61 card (the P40)
    if (!dev::on_device()) return false;
    if (tap_) return false;   // a tap copies a seam to the host mid-step (nc_model.cpp's tap_ calls)
    // The DSA layer's n0 / position is still a host launch parameter: attn_layer passes n0 to index_scores_i8,
    // index_picks and mqa_i8 (nc_model.cpp:940-963), and mqa_i8 plans its split geometry sp from n0 + T
    // (nc_ops_gpu.cu:497-503), so a captured graph would bake the first step's n0 and replay it stale as the
    // context grows; the A_SCORE tile's width (nc) grows with the context too.  Capture is taken once n0 /
    // positions move to device memory and the launch shapes are fixed at their maximum (the per-thread default
    // stream makes the kernels' null-stream launches capturable; REPORT-nc-speed-graphs.md names the work and what
    // the card A/B then measures).  Until then the step runs eagerly.
    return false;
}

#include "nemochonk/model/nc_step.inc"

sm::Status NcModel::decode(const sm::Step& step, sm::StepOut& out) {
    if (!bound_) return sm::Status::fail("nemochonk: decode before bind");
    const int R = step.shape.rows, w = step.shape.width;
    if (R <= 0 || w <= 0) return sm::Status::fail("nemochonk: an empty step shape");
    if ((int) step.rows.size() != R || step.tokens.size() != (size_t) R * w)
        return sm::Status::fail("nemochonk: the step's rows / tokens do not match its shape");
    stepped_ = true;
    struct InStep {   // the picks from here on are a step's
        bool* p;
        ~InStep() {
            if (p) *p = false;
        }
    } in{experts_ ? &experts_->in_step : nullptr};
    if (in.p) *in.p = true;
    const bool window = layout_.windows && w > 1;
    if (window && w > layout_.max_window)
        return sm::Status::fail("nemochonk: a step " + std::to_string(w) + " tokens wide; the verify window holds " +
                                std::to_string(layout_.max_window));
    saguaro::sample::LogitsWindow& lw = out.logits;
    if (!lw.rows || lw.n_rows < R || lw.width < w || lw.vocab != geo_.V)
        return sm::Status::fail("nemochonk: the logits window does not cover the step");
    try {
        stage_scratch(&step.scratch);
        std::set<uint64_t> seen;
        for (const sm::SeqView& r : step.rows)
            if (!seen.insert(r.conv).second) return sm::Status::fail("nemochonk: one conversation twice in a step");
        seen.clear();
        std::vector<Row> srows((size_t) R);
        step_tails();
        if (lw.width == w && step_begin(step, srows)) {
            step_head(0, srows, step.tokens.data(), R, w, const_cast<float*>(lw.rows));
            step_tails();
            return finish(0);
        }
        std::vector<Row> rows((size_t) R);
        for (int r = 0; r < R; ++r) {
            if (!seen.insert(step.rows[(size_t) r].conv).second)
                return sm::Status::fail("nemochonk: one conversation twice in a step");
            sm::Status st = begin(rows[(size_t) r], step.rows[(size_t) r], w);
            if (!st.ok) return st;
            rows[(size_t) r].off = r * w;
        }
        const int T = R * w;
        // The step's body: the layer walk and the head into the caller's window.  One lambda so the captured path
        // and the eager path run the same code (PLAN-nc-speed-graphs R1: a graph is only an optimization over the
        // eager step, never a second arithmetic).
        auto body = [&] {
            pass(rows, step.tokens.data(), T, window, nullptr, false, nullptr);
            const float* h = f(S_H, 0);
            if (lw.width == w) {
                head_into(h, const_cast<float*>(lw.rows), T);
            } else {
                for (int r = 0; r < R; ++r)
                    head_into(h + (size_t) r * w * geo_.E, const_cast<float*>(lw.cell_at(r, 0)), w);
            }
        };
        // CUDA / HIP graph capture: the decode step as one graph per StepKey, replayed; re-captured
        // on a key change; invalidated when the placement moves an expert (give_way / take_back, quiet's refill).
        // can_capture() gates it - false today, the DSA layer's n0 / position is a host launch parameter (its
        // comment) - so the eager path below is what runs until that moves to device memory.  A failed capture
        // falls through to the eager path; the eager path is always correct.
        if (can_capture(T, w)) {
            const graph::StepKey key{T, w, ep_on(), pair_split_on(), gdp_fused_active(), gdp_replay_active()};
            std::string err;
            if (graph_cache_.run(key, nullptr, body, err)) return {};
        }
        body();
        return {};
    } catch (const std::exception& e) {
        return sm::Status::fail(std::string("nemochonk decode: ") + e.what());
    }
}

sm::Status NcModel::draft(const sm::SeqView& row, int32_t anchor, int depth, std::vector<int32_t>& tokens,
                          std::vector<float>* q, std::vector<float>* logits) {
    tokens.clear();
    if (q) q->clear();
    if (logits) logits->clear();
    if (!bound_ || !mtp_on_) return sm::Status::fail("nemochonk: no MTP head bound");
    try {
        stage_scratch(nullptr);
        to_stage((int) place_.stages.size() - 1);   // the drafter's card: the last stage's rank 0
        Row r;
        sm::Status st = bind_view(layout_, row.kv, r.v, &part_devs_);
        if (!st.ok) return st;
        const Meta& m = *r.v.meta;
        // the pending row h[pos - 1]: the conversation's own at its depth, or the window's after a verify step
        // whose drafts were rejected (the next decode rolls the state back to pos; the drafter reads only)
        const float* pend = nullptr;
        if (row.pos >= 1 && row.pos == m.len && m.has_pend) pend = r.v.mtp_h;
        else if (row.pos >= 1 && m.win_n > 0 && row.pos >= m.win_base && row.pos < m.win_base + m.win_n &&
                 m.win_base + m.win_n == m.len && (row.pos > m.win_base || m.has_pend_win0))
            pend = r.v.mtp_h + (size_t) (1 + row.pos - m.win_base) * geo_.E;
        if (!pend) return {};   // nothing to draft from
        const AttnSlot& ms = r.v.attn[(size_t) w_->blk[(size_t) w_->mtp_blk].slot];   // the MTP block's flat slot
        depth = (int) std::min<int64_t>(depth, ms.cells - (row.pos - 1));
        const int64_t E = geo_.E, V = geo_.V;
        float* hin = f(MT_HIN, (size_t) E);
        float* emb = f(MT_EMB, (size_t) E);
        float* mh = f(MT_MH, (size_t) E);
        float* lg = f(MT_LOG, (size_t) V);
        dev::d2d(hin, pend, (size_t) E * 4);
        std::vector<float> lh((size_t) V);
        int32_t tok = anchor;
        for (int kd = 0; kd < depth; ++kd) {
            embed(&tok, 1, emb);
            std::vector<Row> rows(1, r);
            rows[0].pos = row.pos - 1 + kd;
            rows[0].off = 0;
            rows[0].n = 1;
            mtp_block(emb, hin, rows, 1, mh);
            head_mm(mh, lg, 1);
            int best = 0;
            if (q || logits || !dev::on_device()) {
                dev::d2h(lh.data(), lg, (size_t) V * 4);
                for (int i = 1; i < V; ++i)
                    if (lh[(size_t) i] > lh[(size_t) best]) best = i;
            } else {   // the pick on the card: 4 bytes back, not the 1 MB row
                if (!argmax_d_.get()) argmax_d_ = dev::Buf(256);   // on the drafter's card (the last stage's)
                ops::argmax_rows(lg, V, 1, argmax_d_.as<int32_t>());
                int32_t b = 0;
                dev::d2h(&b, argmax_d_.get(), 4);
                best = b;
            }
            tokens.push_back(best);
            if (q) {   // the draft's probability only when asked (262K exps on the host: ~2.6 ms a token)
                double z = 0;
                for (int i = 0; i < V; ++i) z += std::exp((double) lh[(size_t) i] - (double) lh[(size_t) best]);
                q->push_back((float) (1.0 / z));
            }
            if (logits) logits->insert(logits->end(), lh.begin(), lh.end());
            dev::d2d(hin, mh, (size_t) E * 4);
            tok = best;
        }
        return {};
    } catch (const std::exception& e) {
        return sm::Status::fail(std::string("nemochonk draft: ") + e.what());
    }
}

sm::Status NcModel::draft_rows(std::span<const sm::spec::DraftReq> reqs, int max_depth, int stride,
                               std::span<int32_t> tokens, std::span<float> q, std::span<int> n) {
    if (!bound_ || !mtp_on_) return sm::Status::fail("nemochonk: no MTP head bound");
    if (n.size() < reqs.size() || tokens.size() < reqs.size() * (size_t) stride ||
        (!q.empty() && q.size() < reqs.size() * (size_t) stride))
        return sm::Status::fail("nemochonk: the draft output's buffers are smaller than the requests");
    try {
        stage_scratch(nullptr);
        to_stage((int) place_.stages.size() - 1);
        const int64_t E = geo_.E, V = geo_.V;
        const ops::Mat& dh = w_->draft_head;
        struct Chain {
            Row row;
            const float* h = nullptr;
            int32_t tok = 0;
            int depth = 0;
            size_t req = 0;
        };
        std::vector<Chain> live;
        for (size_t i = 0; i < reqs.size(); ++i) {
            n[i] = 0;
            const sm::SeqView& sv = reqs[i].row;
            Chain c;
            const sm::Status st = bind_view(layout_, sv.kv, c.row.v, &part_devs_);
            if (!st.ok) return st;
            const Meta& m = *c.row.v.meta;   // (the pending row: see draft())
            if (sv.pos < 1) continue;
            if (sv.pos == m.len && m.has_pend) c.h = c.row.v.mtp_h;
            else if (m.win_n > 0 && sv.pos >= m.win_base && sv.pos < m.win_base + m.win_n && m.win_base + m.win_n == m.len &&
                     (sv.pos > m.win_base || m.has_pend_win0))
                c.h = c.row.v.mtp_h + (size_t) (1 + sv.pos - m.win_base) * E;
            if (!c.h) continue;
            const AttnSlot& ms = c.row.v.attn[(size_t) w_->blk[(size_t) w_->mtp_blk].slot];
            c.depth = (int) std::min<int64_t>({(int64_t) reqs[i].max_drafts, (int64_t) max_depth, (int64_t) stride,
                                               ms.cells - (sv.pos - 1)});
            c.tok = reqs[i].anchor, c.req = i, c.row.pos = sv.pos - 1, c.row.n = 1;
            if (c.depth > 0) live.push_back(std::move(c));
        }
        const int lt = std::max(1, (int) (stages_[(size_t) cur_].plan.cap[MT_LOG] / (size_t) (V * 4)));
        for (int d = 0; !live.empty(); ++d) {
            const int M = (int) live.size();
            float *hin = f(MT_HIN, (size_t) (M * E)), *emb = f(MT_EMB, (size_t) (M * E)), *mh = f(MT_MH, (size_t) (M * E));
            std::vector<int32_t> tk((size_t) M);
            std::vector<Row> rows((size_t) M);
            for (int i = 0; i < M; ++i) {   // (a chain's place only moves down: its own row of mh is read before the pass)
                Chain& c = live[(size_t) i];
                dev::d2d(hin + (size_t) i * E, c.h, (size_t) E * 4);
                tk[(size_t) i] = c.tok;
                rows[(size_t) i] = c.row;
                rows[(size_t) i].off = i;
                rows[(size_t) i].pos += d;
            }
            embed(tk.data(), M, emb);
            mtp_block(emb, hin, rows, M, mh);
            const size_t cap = (size_t) std::max(M, opt_.max_rows);
            if (draft_out_.size() < cap * 8) draft_out_ = dev::Buf(cap * 8);
            int32_t* idx = draft_out_.as<int32_t>();
            float* pr = draft_out_.as<float>() + cap;
            for (int i0 = 0; i0 < M; i0 += lt) {
                const int nn = std::min(lt, M - i0);
                float* lg = f(MT_LOG, (size_t) nn * V);
                if (dh.w) ops::matmul(dh, mh + (size_t) i0 * E, lg, nn);
                else head_mm(mh + (size_t) i0 * E, lg, nn);
                ops::argmax_prob_rows(lg, dh.w ? dh.out : V, nn, idx + i0, pr + i0);
            }
            std::vector<int32_t> back(2 * cap);
            dev::d2h(back.data(), draft_out_.get(), cap * 8);
            std::vector<Chain> next;
            for (int i = 0; i < M; ++i) {
                Chain& c = live[(size_t) i];
                const size_t at = c.req * (size_t) stride + (size_t) d;
                float p = 0;
                std::memcpy(&p, &back[cap + (size_t) i], 4);
                tokens[at] = c.tok = dh.w ? draft_vocab(V)[(size_t) back[(size_t) i]] : back[(size_t) i];
                if (!q.empty()) q[at] = p;
                n[c.req] = d + 1;
                c.h = mh + (size_t) i * E;
                if (d + 1 < c.depth) next.push_back(std::move(c));
            }
            live = std::move(next);
        }
        return {};
    } catch (const std::exception& e) {
        return sm::Status::fail(std::string("nemochonk draft: ") + e.what());
    }
}

// ------------------------------------------------------------------------------------------- the registry
sm::ModelSpec describe_config(const sm::ModelConfig& cfg) { return describe(cfg); }
// The host's sized expert cache (ModelConfig::cache_slots, one entry per cfg.devices entry; -1 every slot): a
// card short of its experts turns the residency on with that card's slots, the read's streamed experts capped at
// the stage the placement booked (nc_place.hpp kStreamCap).
NcOptions options_of(const sm::ModelConfig& cfg) {
    NcOptions o;
    bool partial = false;
    for (size_t i = 0; i < cfg.cache_slots.size() && i < cfg.devices.size(); ++i)
        if (cfg.cache_slots[i] >= 0) {
            partial = true;
            // (the pool's last chunk holds only the cap's slots: any count)
            o.res.vram_per_card.emplace_back(cfg.devices[i], cfg.cache_slots[i]);
        }
    // (on a card always, with every expert there too: expert parallel, the grouped reads and the prepared steps
    // take the experts through its tables)
    if (partial || dev::on_device() || (cfg.devices.size() > 1 && NcModel::ep_on()) || dev::switches().count_use) {
        o.residency = true;
        o.res.stream_cap = kStreamCap;
        for (size_t i = 0; i < cfg.stream_width.size() && i < cfg.devices.size(); ++i)
            if (cfg.stream_width[i] >= 0) o.res.stream_per_card.emplace_back(cfg.devices[i], cfg.stream_width[i]);
    }
    return o;
}

std::vector<uint64_t> serving_balance(const sm::ModelConfig& cfg, const loader::Geometry& g) {
    if (cfg.devices.size() <= 1) return {};
    const int64_t ctx = cfg.max_context > 0 ? cfg.max_context : g.context;
    return state_balance(g, ctx, std::max(1, cfg.parallel), 32768, 1 + 3);   // (32768: host_main's kAutoWindow; 3: kMaxDraftDepth)
}

std::unique_ptr<sm::Model> make_model(const sm::ModelConfig& cfg) {
    return std::make_unique<NcModel>(cfg, options_of(cfg));
}

void NcModel::quiet() {
    step_tails();
    // the residency's quiet point: the hottest misses into the coldest slots.  A refill that swapped changes which
    // experts are resident, so a layer may move between the on-card and the lane path - the captured graphs (when
    // capture is on) are stale and re-capture on the next step (PLAN-nc-speed-graphs step 3).
    if (experts_ && experts_->refill() > 0) graph_cache_.invalidate();
}

// book as used: the expert cache gives way to a conversation's growth (whole 32-slot chunks, coldest first:
// NcExperts::give_vram, the rank-7 give-way QFN's planner orders after the RAM tier) and takes the room back at a
// quiet point (take_vram, then refill() fills the regrown slots hottest first)
// (in the plan's units: a slot as describe() booked it, its bytes + its share of a chunk's rounding - nc_spec.hpp's
// cache_slot_bytes - so the host's budget moves by what it booked for the slots)
// The stream stage the host sized to the card's shortfall widens with it (the most misses one layer can have, at
// most kStreamCap): a give-way that leaves the card shorter than its stage gives the widening too, and returns
// the rest (the stage itself grows in stream_in, on the next read that streams that many).
int64_t NcModel::stream_cap(int dev) const {
    for (const auto& [d, w] : stream_w_)
        if (d == dev) return w;
    return opt_.res.stream_cap;
}

uint64_t NcModel::give_way(int dev, uint64_t bytes) {
    step_tails();
    const size_t sb = experts_ ? experts_->slot_bytes(dev) : 0;
    if (!sb) return 0;
    const uint64_t booked = slot_booked(sb);
    std::pair<int, int64_t>* sw = nullptr;
    for (auto& x : stream_w_)
        if (x.first == dev) sw = &x;
    const int64_t short_now = experts_->cacheable(dev) - experts_->live_slots(dev);
    // (one more chunk short widens the stage by up to its slots; two turns of a slot per width, their rounding)
    const int64_t w_next = sw ? std::min<int64_t>(kStreamCap, std::max<int64_t>(sw->second, short_now + kExpertChunk)) : 0;
    const uint64_t widen = sw && w_next > sw->second ? (uint64_t) (w_next - sw->second) * 2 * sb + 2 * (2ull << 20) : 0;
    const size_t got = experts_->give_vram(dev, (size_t) ((bytes + widen + booked - 1) / booked * sb));
    // give_vram turns EP off (NcExperts::ep_off, or per layer under SAGUARO_NC_EP_PER_LAYER) and moves
    // experts: the captured graphs are stale and re-capture on the next step (PLAN-nc-speed-graphs step 3).
    // The drop is whole-cache even when only one layer moved - safe, never a stale replay; keeping an
    // untouched layer's graph is step 6's scoped invalidation, not this step's.
    if (got) graph_cache_.invalidate();
    const uint64_t gave = got / sb * booked;
    if (!sw || !got) return gave;
    const int64_t w = std::min<int64_t>(kStreamCap, std::max<int64_t>(sw->second, experts_->cacheable(dev) -
                                                                                     experts_->live_slots(dev)));
    const uint64_t used = (uint64_t) (w - sw->second) * 2 * sb;
    sw->second = w;
    return gave > used ? gave - used : 0;
}

// the given chunks back (take_vram; quiet()'s refill fills them, a bounded number a call), and the stage narrows
// again to what the card is still short (its buffers released, regrown on the next read that streams)
uint64_t NcModel::take_back(int dev, uint64_t bytes) {
    step_tails();
    const size_t sb = experts_ ? experts_->slot_bytes(dev) : 0;
    if (!sb) return 0;
    const uint64_t booked = slot_booked(sb);
    std::pair<int, int64_t>* sw = nullptr;
    int64_t base = -1;
    for (auto& x : stream_w_)
        if (x.first == dev) sw = &x;
    for (const auto& x : opt_.res.stream_per_card)
        if (x.first == dev) base = x.second;
    const uint64_t widened = sw && sw->second > base ? (uint64_t) (sw->second - base) * 2 * sb : 0;
    const size_t got = experts_->take_vram(dev, (size_t) ((bytes + widened) / booked * sb));
    // take_vram turns EP back on (NcExperts::ep_on; per layer under SAGUARO_NC_EP_PER_LAYER, a layer as
    // soon as its own split fits) and moves experts: the captured graphs are stale and re-capture on the
    // next step (PLAN-nc-speed-graphs step 3; the drop is whole-cache, as in give_way above)
    if (got) graph_cache_.invalidate();
    uint64_t took = got / sb * booked;
    if (sw && got) {
        const int64_t w = std::min<int64_t>(sw->second, std::max<int64_t>(base, experts_->cacheable(dev) -
                                                                                   experts_->live_slots(dev)));
        if (w < sw->second) {
            const uint64_t freed = (uint64_t) (sw->second - w) * 2 * sb;
            sw->second = w;
            dev::OnDevice on(dev);
            dev::sync();
            NcStreamStage& ss = stream_stage(dev);
            ss.stage[0] = dev::Buf();
            ss.stage[1] = dev::Buf();
            took = took > freed ? took - freed : 0;
        }
    }
    return took;
}

// the give-way table's rank 5 (expert_ram_tier): the RAM tier's copies leave, coldest first (NcExperts::give_ram;
// the experts fall to the file tier, a read re-stages them).  The RAM tier is global - no card.  step_tails() first:
// a step's lane reads the RAM tier's copies outside NcExperts' lock (host_rows), so none may be under way.
uint64_t NcModel::give_ram(uint64_t bytes) {
    step_tails();
    return experts_ ? experts_->give_ram((size_t) bytes) : 0;
}

}  // namespace nemochonk::model
