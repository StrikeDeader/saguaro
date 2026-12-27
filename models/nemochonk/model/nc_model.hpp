// models/nemochonk/model/nc_model.hpp - the NemoChonk family's Model (PLAN-nemochonk N1.1; ref/ARCH-saguaro.md 3):
// bind / prefill / decode over N rows x (1 + d) tokens, the conversation's state parts (nc_state.hpp), the MTP
// draft path, built from N0's libraries - the wide residual (kernels/hc), the dense matmuls (kernels/mm, moe.hpp's
// dense_mm for the other published types on the CPU), the GDP step and its chunked WY prefill (kernels/gdp,
// kernels/gdp_chunk), the DSA indexer + its top-k (kernels/dsa), the sparse MQA (kernels/mqa), the MoE layer
// (moe/: every offered expert format), the MTP head's norms and attention (mtp/).  The composite ops whose host
// and device entries differ sit behind nc_ops.hpp; memory behind nc_dev.hpp.
//
// The calls' contract (ARCH 3 as include/saguaro/model/model.hpp states it):
//   - The model holds no conversation state: every call binds the row's parts (SeqView::kv, nc_state.hpp's
//     layout) and writes them.  `pos` is the row's first token's position; the K/V cells at and past it are
//     the call's to overwrite.  The recurrent parts hold one depth (nc_meta's len): pos == len continues,
//     pos 0 starts over, a pos inside the last decode step's window rolls the GDP state, the conv history and
//     the MTP head's pending row back to that token boundary (by token: r = 3 rank-1 updates each, the
//     checkpoint at the boundary - never a count of steps); anything else is refused by name.
//   - decode(): rows x width tokens, row r's cells at rows[r].pos + c; a step wider than one token keeps the
//     verify window (when the layout has windows).  Logits land in the caller's window (host memory on the
//     CPU build, device memory under a GPU backend), (rows x width) x vocab.
//   - prefill(): a chunk of any length, read in passes of at most max_chunk tokens; the last position's
//     logits into ctx.logits when it is set; no window.
//   - drafter(): the MTP head's greedy chain from the anchor (the last sampled token, at row.pos) over the
//     pending h row: entry 1 is (anchor, h[pos - 1]), entry k + 1 (draft k, the head's own output row mh_k) -
//     the depth chain's h is the head's normed output (the assumption the report names; Mistral's depth-1
//     training makes entry 1 the trained case).  Its K/V writes land at cells the verify overwrites.
//
// The MTP head runs behind every forward when the drafter is on: each new token at position p (p >= 1) is the
// head's entry at cell p - 1 with the trunk's h row of position p - 1 - llama.cpp #35052's batch, the tiny
// goldens' mtp.* records.
#pragma once

#include "nemochonk/kernels/gdp.hpp"
#include "nemochonk/kernels/mqa.hpp"
#include "nemochonk/loader/gguf_loader.hpp"
#include "nemochonk/model/nc_dev.hpp"
#include "nemochonk/model/nc_comm.hpp"
#include "nemochonk/model/nc_experts.hpp"
#include "nemochonk/model/nc_graph.hpp"
#include "nemochonk/model/nc_ops.hpp"
#include "nemochonk/model/nc_place.hpp"
#include "nemochonk/model/nc_scratch.hpp"
#include "nemochonk/model/nc_state.hpp"
#include "nemochonk/model/nc_tp_comm.hpp"
#include "nemochonk/model/nc_vision.hpp"
#include "saguaro/model/model.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace nemochonk::moe {
class LanePool;   // moe/moe_lane_pool.hpp: the lane's persistent workers (NEMOCHONK_LANE_POOL, job 141)
}

namespace nemochonk::model {

namespace sm = saguaro::model;

// The family's own options (not ModelConfig's: these are the Model's construction facts the tests and the card
// harness pick; the factory takes the defaults).
inline int read_pass_env() {   // NEMOCHONK_READ_PASS: 512 to 2048
    const char* e = std::getenv("NEMOCHONK_READ_PASS");
    const int n = e ? std::atoi(e) : 0;
    return n >= 512 && n <= 2048 ? n / 512 * 512 : 512;
}
struct NcOptions {
    bool kv_f32_ref = false;   // the f32 reference K/V + keys (the tiny goldens' f32 bar; never a serving format, Q5)
    bool keys_f32_ref = false; // the f32 reference indexer keys only (int8 K/V: separates the K/V's error from pick flips)
    int max_chunk = read_pass_env();   // prompt tokens a forward pass
    int max_rows = 8;          // decode rows a step (the scratch's plan)
    int max_width = 1 + 3;     // 1 + the MTP depth
    int mqa_splits = 4;        // the decode attention's split-K
    int score_budget = 1 << 22;   // indexer score floats a tile (the long read's scores are walked in tiles)
    // the chunked scan's tier (kernels::GdpChunkTier): Fma by default - the tensor-core tiers (Wmma, Sm75) miss the
    // token-step recurrence on a T4 past the first 16-token chunk (G1, 12-20: Sm75 rel 0.33, Wmma 2.4e-3, Fma 1.4e-5)
    // until their own card parity passes; -1: the card's best (gdp_chunk_path)
    int gdp_tier = 0;
    bool gdp_chunk = true;     // a read's GDP recurrence through the chunked WY scan (kernels/gdp_chunk), else token steps
    bool gdp_fused = false;    // R2's fused decode chain (kernels/gdp.hpp's fused section): the decode step's
                               // conv / silu / split / l2 / beta / decay chain and the per-position step loop in
                               // one prep + one step launch, the state in registers and the window's snapshots
                               // from inside.  Off by default - the rc1 path is the plain chain, and rc2 keeps
                               // the fused chain off until the card window measures it; NEMOCHONK_GDP_FUSED=1
                               // or this option turns it on, NEMOCHONK_GDP_FUSED=0 keeps it off.  Bit-identical
                               // either way, tests/gdp_fused_test.cpp
    bool windows = true;       // steps wider than one token keep the verify window (gdp_window.* parts)
    // N2: the verify rollback rewinds the GDP state by replaying the scan over the window's staged scan inputs
    // (ExLlamaV3 gated_delta_net.py's "no per-token snapshots ... replaying the scan"), not by per-position D2D
    // state snapshots.  The two are bit-identical (gdp_replay_test).  Off by default - the rc1 path is the old
    // per-position snapshots, and rc2 keeps the replay arm off until the card window measures it;
    // NEMOCHONK_GDP_ROLLBACK=replay or this option turns it on, NEMOCHONK_GDP_ROLLBACK=snapshot (or unset)
    // keeps the old path everywhere (the A/B's arm), and a geometry whose state slot cannot hold the staged
    // inputs keeps the snapshot path too (the geometry decides, so describe() and bind() agree)
    bool gdp_replay = false;
    int64_t max_context = 0;   // the context the indexer's score tile is planned for (0: cfg.max_context, else trained)
    bool seq_conv = true;      // a read's GDP conv in one launch over the chunk (N1.2's fusion), else token steps
    bool residency = false;    // N1.3: the trunk's routed experts through nc_experts (VRAM cache / RAM / file + lane)
    ResidencyOpts res;
    bool overlap = true;       // the lane's experts beside the mixer (the shortcut read routes before it)
};

// Each state part's card under a placement (nc_place.hpp): a block's parts on its block's stage's card - under a
// TP placement (PLAN-nc-speed-ep) the part's own group member's card (a GDP part is one member's head share, a
// DSA block's K/V / indexer parts the group's replicated copies) -, the MTP head's and mtp_h on the last
// stage's rank 0, nc_meta host (-1).
inline std::vector<int> part_devices(const StateLayout& L, const NcPlacement& p) {
    std::vector<int> d;
    for (const PartDesc& pd : L.parts) {
        if (pd.tier == sm::Tier::host) {
            d.push_back(-1);
            continue;
        }
        if (pd.block < 0) {
            d.push_back(p.head_dev());
            continue;
        }
        d.push_back(p.stages[(size_t) p.stage_of_block(pd.block)].member_dev(pd.member));
    }
    return d;
}

struct Geo {
    int64_t E = 0, S = 0, V = 0, H = 0;
    float eps = 1e-5f, dsa_eps = 1e-6f;
    kernels::GdpShapes gs;
    int64_t C = 0;
    bool decay_floor = false;
    double decay_lo = 0;
    int nh = 0, hd = 0, ih = 0, idim = 0, topk = 0;
    // the squared ReLU's tanh clamp (squared_relu_tanh_clamp_scale): the file's own figure, read at bind -
    // the loader's validate_geometry refuses any other, so every shipped file lands 16 (the MoE library's
    // LayerParams::clamp reads the same key); the dense FFN's clamp is this, not a literal
    float clamp = 16.0f;
    std::vector<loader::Block> blocks;
    int n_trunk = 0;
    bool has_mtp = false;
};

class NcModel final : public sm::Model {
public:
    // placement (N1.2): the cards and the cut (nc_place.hpp).  Null: bind() places from BindInput::exec when given
    // (its cards in stage order, the cut by priced bytes), else one card (cfg.devices[0], or 0).
    explicit NcModel(sm::ModelConfig cfg, NcOptions opt = {}, const NcPlacement* placement = nullptr);
    ~NcModel() override;

    sm::Status bind(const BindInput& in) override;
    sm::Status prefill(const sm::SeqView& row, std::span<const int32_t> chunk, sm::ReadCtx& ctx) override;
    sm::Status decode(const sm::Step& step, sm::StepOut& out) override;
    // nc_step.inc: a step a socket's pair of cards at a time, so two groups of chats are under way on four cards
    int lanes() const override;
    sm::Status begin(int lane, const sm::Step& step, sm::StepOut& out) override;
    bool landed(int lane) override;
    sm::Status finish(int lane) override;
    sm::spec::ModelDrafter* drafter() override;
    // the family's vision tower (host-pictures-141 step 2): the Pixtral tower behind the runtime's seat,
    // loaded at bind from cfg.mmproj when the file is there; nullptr when the family has no mmproj
    sm::vision::Tower* tower() override { return vision_.get(); }

    // ---- the family's own entries
    // a read with every position's logits (n x vocab, host) - G2's entry: the KL run reads every prompt
    // position - and, with mtp_logits, the MTP head's logits of the entries the read made (host)
    // keep (ascending absolute positions): only those rows' logits, in that order - the head runs on them alone
    sm::Status prefill_logits(const sm::SeqView& row, std::span<const int32_t> chunk, std::vector<float>& logits,
                              std::vector<float>* mtp_logits = nullptr, const std::vector<int64_t>* keep = nullptr);
    // the drafter's chain for one row, greedy (the ModelDrafter's propose() runs this per request); logits,
    // when given, gets depth x vocab (host)
    sm::Status draft(const sm::SeqView& row, int32_t anchor, int depth, std::vector<int32_t>& tokens,
                     std::vector<float>* q = nullptr, std::vector<float>* logits = nullptr);
    // the same for several conversations at once, a pass a depth over all of them: tokens and their probabilities,
    // stride apart a request; n[i] drafts for request i (0: nothing to draft from)
    sm::Status draft_rows(std::span<const sm::spec::DraftReq> reqs, int max_depth, int stride, std::span<int32_t> tokens,
                          std::span<float> q, std::span<int> n);
    const Geo& geo() const { return geo_; }
    const StateLayout& layout() const { return layout_; }
    const NcOptions& options() const { return opt_; }
    // N2: the rollback mode this model's verify windows run under (the test's assertion that the arm engaged,
    // and the manager's A/B read): replay_on()'s answer
    bool gdp_replay_active() const { return replay_on(); }
    // R2's fused decode chain's effective answer, named so gdp_layer's `fused` and the graph key read one value
    // (speed-int-141's graph-key audit): the option's arm or the env's, vetoed by the env's off
    bool gdp_fused_active() const;
    size_t weight_device_bytes() const;
    // the bound placement, each state part's card, and the bytes each member runtime's card holds (weights +
    // scratch; the flattened stages_ order - one per card a stage names, PLAN-nc-speed-ep)
    const NcPlacement& placement() const { return place_; }
    const std::vector<int>& part_devs() const { return part_devs_; }
    std::vector<uint64_t> stage_weight_bytes() const;
    uint64_t stage_scratch_bytes(int s) const { return stages_.at((size_t) s).plan.total; }
    // the kernels' fixed scratch a stage's card holds (reserved at bind; grows nothing during a step)
    size_t kernel_scratch_bytes(int s) const { return stages_.at((size_t) s).kscratch; }
    const NcCosts& costs() const { return costs_; }
    // the hand-offs' bytes so far (the layer split's traffic)
    size_t handoff_bytes() const;
    // N1.3's residency (null without NcOptions::residency); refill() at a quiet point (the runtime's step end)
    NcExperts* experts() { return experts_.get(); }
    int refill_experts() { return experts_ ? experts_->refill() : 0; }
    bool can_capture(int T, int width) const;
    // the whole-cache drops give_way / take_back / a refill made (the cache is empty while capture is gated off;
    // the count pins that a move still drops it, switch on or off)
    uint64_t graph_invalidations() const { return graph_cache_.invalidations(); }
    void quiet() override;
    // several passes a call: the pairs of cards work on neighbouring passes at once
    int read_chunk() const override { return opt_.max_chunk * 4; }
    int64_t progress() const override { return passes_.load(); }
    void set_stop_flag(const std::atomic<bool>* flag) override { stop_flag_ = flag; }
    uint64_t give_way(int dev, uint64_t bytes) override;
    uint64_t take_back(int dev, uint64_t bytes) override;
    int64_t expert_ram_held() const override;   // (without SAGUARO_NC_EXPERT_TIER: its store fills as it is used)
    uint64_t give_ram(uint64_t bytes) override;   // the table's rank 5: the expert RAM tier, coldest first
    int64_t stream_cap(int dev) const;   // a layer's streamed misses a step at most on `dev` (-1: any)
    // the seams of a pass, named as the goldens name them (attn_norm-<b>, mixer_out-<b>, ffn_out-<b>, l_out-<b>,
    // result_norm): the debugging entry G2's bisection uses; pointers are the backend's, n floats
    using Tap = std::function<void(const std::string& name, const float* p, size_t n)>;
    void set_tap(Tap t) { tap_ = std::move(t); }

    struct Weights;   // nc_model.cpp
    struct Row {      // one row of a forward pass: its view, its tokens' offset and count in the pass
        ConvView v;
        int64_t pos = 0;
        int off = 0, n = 0;
        int back = -1;   // a prepared step: the last window's slot it starts from (-1: the state as it is)
    };

    static constexpr int kHeadTile = 32;
    // the card build splits output.weight by vocab rows over every stage when its type has the card's mat
    // path and its rows gather whole (moe::rows_cut_ok - the K-quants' 256-block; PLAN-nc-tp-col-cut)
    // (NEMOCHONK_HEAD_ONE=1: on the last card); price()'s callers set NcCosts::head_split from it
    static bool head_split_on(uint32_t head_type, int64_t head_in);
    // NEMOCHONK_DRAFT_VOCAB=<file of int32 ids> (off unset): drafts are picked from those tokens' head rows, copied to
    // the drafter's card.  Their ids; empty: off, or the file fails validate_draft_vocab (said once)
    static const std::vector<int32_t>& draft_vocab(int64_t vocab);
    static uint64_t draft_vocab_bytes(uint32_t head_type, int64_t head_in, int64_t vocab);
    // the card build's pair split of each P2P pair's projections (NEMOCHONK_PAIR_SPLIT=0: off) and expert
    // parallel over the pair (NEMOCHONK_EP=0: off; the layer split's pair partner's stage, or - under a
    // TP group - the group's own rank 1, the within-a-group split); NcCosts::pair_split / ep
    static bool pair_split_on();
    static bool ep_on();

private:
    sm::Status begin(Row& r, const sm::SeqView& sv, int n);
    // N2's rollback mode's effective answer: the option's arm, the env's arm (read once per process) and the
    // geometry's fit of one position's staged scan inputs (q | k | v | decay | beta) into a window state slot
    bool replay_on() const;
    // the replay's discard readout seat: gdp_step always writes o and a rewind keeps no readout - one small
    // buffer per card (host memory in the CPU build), grown on first use
    float* replay_o(int dev);
    void pass(std::vector<Row>& rows, const int32_t* tokens, int T, bool window, float* logits,
              bool all_logits, float* mtp_logits);
    void gdp_layer(int blk, int rank, const float* cur, float* y, std::vector<Row>& rows, int T, bool window);
    void attn_layer(int blk, int rank, const float* cur, float* y, const std::vector<Row>& rows, int T,
                    bool mtp_cells);
    void mtp_entries(std::vector<Row>& rows, const int32_t* tokens, const float* h, int T, bool window,
                     float* mtp_logits);
    void mtp_block(const float* emb, const float* hin, const std::vector<Row>& rows, int M, float* mh);
    void embed(const int32_t* tokens, int64_t n, float* out);
    struct EmbSlot;
    EmbSlot& pin_slot(size_t bytes);         // a pinned buffer whose last upload to the current card is done
    void pin_send(EmbSlot& s, void* dst, size_t bytes);
    int read_pass() const;   // the tokens of a read's next pass
    // the head over n rows of h into the caller's logits: in place when they live on this stage's card or the
    // host, else through the stage's S_LOG tiles and a copy to the window's card (a layer split's window)
    void head_into(const float* h, float* out, int n);
    void head_mm(const float* h, float* lg, int n);
    void host_tier_attn(const AttnSlot& st, const float* q, const int* picks, int n0, int n, const mqa::Config& mc,
                        float* o);
    std::vector<int> ht_picks_, ht_map_, ht_pairs_, ht_slot_, ht_seen_;   // the host tier's tile staging (the step's own thread)
    std::vector<char> ht_stage_;
    struct MoeJob;   // nc_model.cpp: one MoE block's split run (residency)
    void moe_start(int blk, const float* sh, int T, MoeJob& j);
    void moe_finish(int blk, const float* fin, int T, float* y, MoeJob& j);
    bool stream_in(int li, int T, MoeJob& j, bool partial_ok = false);   // a read's lane experts streamed
        // to the card; false: the lane.  partial_ok (NEMOCHONK_STREAM_PARTIAL, off by default, and only
        // where moe_read_ready is false): stream the cap's first distinct misses and let the lane run
        // the rest - j.any_lane stays true and j.streamed names the streamed experts
    float* f(int slot, size_t n);
    void* raw(int slot, size_t bytes);
    void to_stage(int s);       // the pass's current stage (its rank 0's card and scratch)
    void to_member(int m);      // the pass's current member runtime (a TP stage's member r's card and scratch)
    void stage_scratch(const sm::ScratchView* sv);   // a step's ScratchView carved where it fits
    struct StageRt {
        int dev = 0;
        int stage = 0;   // the placement stage this member runtime belongs to
        int rank = 0;    // the member's rank in the stage's group (0 for a one-card stage)
        ScratchPlan plan;
        dev::Buf own;
        char* base = nullptr;
        uint64_t weights = 0;
        const float *zero_mix = nullptr, *ones = nullptr;
        ops::KernelScratchShape ks;   // the kernels' scratch shapes of the card's layers (reserved at bind)
        size_t kscratch = 0;
        // PLAN-nc-speed-ep's TP group: this member's Comm and its receive slots (the flags and the peers'
        // slot arrays are the stage's, shared by its members - nc_tp_comm.hpp's protocol)
        std::unique_ptr<NcTpComm> comm;
        dev::Buf tp_recv;
    };
    void reserve_kernel_scratch();   // this host thread's kernel scratch on every stage card (cheap when held)
    uint64_t kscratch_gen_ = 0;
    int stage_first(int s) const { return stage_first_[(size_t) s]; }
    // ---- the prepared step (nc_step.inc): a step whose addresses and positions come from tables in device memory,
    // its launches recorded once a shape, one recording a pair of cards
    struct StepRt;
    std::unique_ptr<StepRt> step_;
    bool step_off_said_ = false, step_long_said_ = false;
    dev::Buf draft_out_;   // the drafter's picks and their probabilities, on its card
    bool step_begin(const sm::Step& step, std::vector<Row>& rows);   // false: this step takes the general walk
    void step_head(int lane, std::vector<Row>& rows, const int32_t* tokens, int R, int w, float* logits);
    void step_launch(int lane, int group);
    void step_tails();
    void step_group(int g, int R, int w, float* logits);
    void step_gdp(int blk, const float* cur, float* y, int R, int w);
    void step_attn(int blk, const float* cur, float* y, int R, int w);
    void step_mtp(const float* h, int R, int w);
    uint64_t step_places() const;   // what a recording holds besides its shape: the scratch's and the experts' places
    // whether a decode step of this shape is captured as one CUDA / HIP graph and replayed (PLAN-nc-speed-graphs
    // R1); false today - the DSA layer's n0 / position is still a host launch parameter, so a captured graph would
    // bake the first step's n0 and replay it stale (nc_graph.hpp's header and REPORT-nc-speed-graphs.md name the
    // work that unblocks it).  The cache, the key and the invalidation are real and tested (tests/graph_fake_test.cpp).

    sm::ModelConfig cfg_;
    NcOptions opt_;
    std::vector<std::pair<int, int64_t>> stream_w_;   // the stream stage's width per card (opt_.res.stream_per_card)
    Geo geo_;
    StateLayout layout_;
    std::unique_ptr<loader::Loaded> loaded_;
    std::unique_ptr<loader::MtpLoaded> mtp_loaded_;   // the second file of the two-file layout (the MoE rows point into it)
    std::unique_ptr<Weights> w_;
    std::unique_ptr<sm::spec::ModelDrafter> drafter_;
    NcPlacement place_;
    bool have_place_ = false;
    NcCosts costs_;
    std::vector<int> part_devs_;
    // PLAN-nc-speed-ep: the placement's TP width (1: single / layer_split - one runtime a stage; > 1: every
    // stage's group has that many member runtimes, stage_first_[s] the first).  stages_ is the flattened
    // member runtimes (one per card a stage names), cur_ indexes them.
    int tp_w_ = 1;
    std::vector<int> stage_first_;
    std::vector<StageRt> stages_;
    std::vector<std::vector<std::unique_ptr<NcHandoff>>> handoffs_;   // [stage][the next stage's member]
    std::vector<std::vector<uint64_t>> tp_flags_;   // [TP stage] the group's delivery flags (host-visible)
    std::vector<std::vector<void*>> tp_peers_;      // [TP stage] every member's receive slots
    int cur_ = 0;
    // the embedding rows on their way to a card: pinned, so an upload waits for nothing
    struct EmbSlot {
        void* pin = nullptr;
        size_t bytes = 0;
        void* ev = nullptr;
        bool used = false;
    };
    static constexpr int kEmbSlots = 4;
    EmbSlot emb_slot_[16][kEmbSlots];
    int emb_next_[16] = {};
    // a read's passes under way (the next one starts on the first cards while the last cards finish the one before)
    static constexpr int kReadPasses = 2;
    void* pass_ev_[kReadPasses] = {};
    bool stepped_ = false;   // a step ran since the last read
    std::atomic<int64_t> passes_{0};
    dev::Buf argmax_d_;   // the drafter's pick on its card
    std::vector<dev::Buf> gdp_o_;   // N2's replay readout seats, one per card (replay_o)
    std::unique_ptr<NcExperts> experts_;
    // job 141: the lane's persistent workers (moe/moe_lane_pool.hpp), made at the first lane dispatch under
    // NEMOCHONK_LANE_POOL (off until a card measures it), destroyed with the model between steps
    std::unique_ptr<moe::LanePool> lane_pool_;
    graph::GraphCache graph_cache_;   // the decode step's captured graphs (PLAN-nc-speed-graphs R1), keyed by shape
    std::vector<int32_t> host_tokens_;
    // host-pictures-141 step 2: the family's tower (bind loads it from cfg.mmproj when the file is there)
    // and the read's picture rows (prefill sets them from ReadCtx::pictures for the pass's splice; the
    // positions are absolute in the row's state, and a pass intersects them with its chunk)
    std::unique_ptr<NcTower> vision_;
    std::span<const sm::PictureRows> pics_;
    bool bound_ = false;
    bool mtp_on_ = false;
    const std::atomic<bool>* stop_flag_ = nullptr;   // the host's stop flag (quit): checked between read passes
    Tap tap_;
};

// The family's registry entries (register.cpp): describe() and the factory over the default options.
sm::ModelSpec describe_config(const sm::ModelConfig& cfg);
NcOptions options_of(const sm::ModelConfig& cfg);
// The layer split's balance at the config's serving shape (state_balance: cfg.parallel rows at the context, the
// host's auto K/V window of 32768 cells, the drafter's width); describe() and bind() cut with the same one
std::vector<uint64_t> serving_balance(const sm::ModelConfig& cfg, const loader::Geometry& g);
std::unique_ptr<sm::Model> make_model(const sm::ModelConfig& cfg);
void register_nemochonk();

}  // namespace nemochonk::model
