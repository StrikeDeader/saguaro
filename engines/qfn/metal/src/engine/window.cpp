// metal/src/engine/window.cpp - the decode window on Metal: Verifier::init/run/commit's Metal side (the one backend
// hook, src/core/verify.cpp under SAGUARO_GPU_METAL).  Everything above it - the decode loop, MTP control, the serve
// protocol, the PLE table reads, the file tier - is the shared host code.
//
// The window is mac-kern's chain (metal/kernels, tests/token_chain.cpp) on the model GGUF itself: shard 1 is mmapped
// and wrapped no-copy as one MTLBuffer, every weight is read where it lies (unified memory: no upload, no expert
// cache), and one window is encoded as a dependency graph in one command buffer.  Its own state lives here (the GDN
// recurrence and conv history, the int8 K/V and the indexer per QSA layer, the PLE history): the engine's
// SessionState buffers are not used by it, except the PLE token window (ss.ple_prev) and table.
//
// The head's pick here is greedy (sample.metal's argmax); a sampled, penalised or biased request's rows are picked again
// on the host from lm_ (logits_row; src/core/verify.cpp's metal_sample / metal_sample_rows, host_sampler.hpp).
//
// First version (MAC-PLAN Phase 3 start): windows of one token (no MTP drafts yet: --mtp-max-t 1), greedy.  The PLE
// block's projections run on the GPU; its norms, gate and conv (10240 values) on the CPU between two command buffers
// (layer 0 | layers 1..47 + head).
#include "model_file.hpp"
#include "chain_load.hpp"   // the loading rules shared with the timing tools (PLAN-mac-chain-tools); prompt_chain.inc's pc_unit_of moved there as chain_dq_unit
#include "mtl_rt.h"
#include "resource_path.h"
#include "ref_quant.h"
#include "platform/mac_facts.hpp"   // MU-5: the arena-budget rule, moved here from engine/arena_budget.h (runtime/mem/platform/)
#include "ctx_check.h"   // metal-ctx-check-1311: the load-time context check's pure arithmetic
#include "stream.h"
#include "qsa_tail.hpp"
#include "kv_grow.hpp"   // PERF-9 on the Mac: the K/V growth on the mem thread, its pure half
#include "saguaro/mem/mem_worker.hpp"   // (the mem thread: MemWorker)
#include "../../tests/coop_probe.h"

#include "saguaro_qfn/core/compiled_geo.hpp"
#include "saguaro_qfn/core/layer.hpp"
#include "saguaro_qfn/core/conversation_cache.hpp"
#include "saguaro_qfn/core/idle_host_ram.hpp"   // (kv_pregrow: the RAM given back before the arena's)
#include "saguaro_qfn/core/mem_route.hpp"   // MU-1: the process Ledger the mtl_rt route records into
#include "saguaro/mem/reconcile.hpp"   // MU-1 (the P3 exit): the footprint reconcile the engine reports
#include "saguaro_qfn/core/session.hpp"
#include "saguaro_qfn/kernels/ngram.hpp"
#include "saguaro_qfn/kernels/mrope.hpp"
#include "saguaro_qfn/kernels/cpu/hadamard.hpp"
#include "saguaro_qfn/kernels/cpu/expert_layout.hpp"
#include "platform/mac/mac_memory.hpp"   // MU-5: the macOS samplers' one copy (the window's copies deleted)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <filesystem>
#include <functional>
#include <signal.h>
#include <unistd.h>
#include <map>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <mach/mach.h>
#include "saguaro_qfn/platform/protocol_out.hpp"
#include <thread>
#include <vector>
#include <mutex>
#include <condition_variable>
#include <atomic>

namespace strata::gpu { uint64_t purge_device_allocations(size_t min_bytes, std::vector<void*>* purged = nullptr); }   // metal/src/gpu/runtime.cpp

namespace strata::metal_engine {

namespace {

namespace geo = strata::geo;
// the model's shape (compiled_geo.hpp), chosen at load: Flash-Next's 2560 / 48 layers / 512 x 10, or Qwen4-35B-A3B's
constexpr int64_t kKvFirst = 32768, kKvStep = 65536;   // the K/V's first capacity and growth step (cells)
constexpr int HC = geo::kHC, MAXT = 8, NVOCAB_MAX = geo::kVocab;
int &N = geo::kN, &LR = geo::kLR, &NFF = geo::kFF, &TOPK = geo::kTopK, &NEXP = geo::kNE;
int &NL = geo::kLayers, &NGDN = geo::kGdnLayers, &HV = geo::kVHeads, &ZV = geo::kZV, &CCH = geo::kC, &HCD = geo::kHCD,
    &QG = geo::kQG, &QW = geo::kQW, &NQH = geo::kNHead;
constexpr int TOPK_CAP = geo::kMaxTopK, NEXP_CAP = geo::kMaxNE, NL_CAP = geo::kMaxLayers, N_CAP = geo::kMaxN;
int qprep() { return NQH + 2 * geo::kNKV + 4 + 1; }   // qsa_prep's grid: the head rows (q, k, v, 4 indexer q) + the key group
// the kernels' sizes: nothing for Flash-Next (the .metal sources as they are), Qwen4-35B-A3B's as defines
std::string geo_msl() {
    if (!geo::kQwen4) return "";
    return "#define QH " + std::to_string(NQH) + "\n#define MOE_NE " + std::to_string(NEXP) + "\n#define MOE_K " +
           std::to_string(TOPK) + "\n#define GEO_N " + std::to_string(N) + "\n#define GEO_LR " + std::to_string(LR) + "\n";
}
constexpr int P_MAXE = 128, P_GEXP = 16, P_GSTART = P_GEXP + P_MAXE, P_ETOK = P_GSTART + P_MAXE + 4,
              P_EW = P_ETOK + P_MAXE, P_TOKENT = P_EW + P_MAXE, P_INTS = P_TOKENT + P_MAXE, P_IGU = 4, P_IDN = 8;
struct GemvArgs { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };
struct GrArgs { uint32_t n_embd, hc, hc_lr, n_tok, apply; float eps; };
struct MoeArgs {
    uint64_t gate_off, up_off, down_off, gu_stride, d_stride;
    uint32_t gu_row, d_row, n_embd, n_ff, n_tok, topk, n_expert, gx_gu, gx_dn, pad;
};
struct GdnArgs { uint32_t h_k, h_v, channels, commit; float eps; uint32_t plane; };
// row0: qsa_merge's first row; mrope0: the cell of the M-RoPE table's first row; hold: qsa_prep keeps the rows' raw
// indexer keys beside the tail until the verdict (tail_commit)
struct QsaArgs { uint32_t pos0, pos_base, max_cells, n_tok; float eps; uint32_t row0, mrope0, hold; };
struct GlueArgs { uint32_t n, n_tok, n_embd, topk; };
struct ArgArgs { uint32_t n_vocab, parts; };
// the routed gate/up's i-quant grids from constant memory (QUANT_CTAB, function constant 23 of quant.metal): bitwise
// the threadgroup copy's values, 3-7% faster on the M5 Max; SAGUARO_METAL_CTAB=0 turns it off
bool metal_ctab() {
    static const bool on = [] {
        const char* e = std::getenv("SAGUARO_METAL_CTAB");
        return !(e && std::string(e) == "0");
    }();
    return on;
}

int xkind(int t) {
    switch (t) {
        case ref::Q2_0: return 1;
        case ref::Q4_K: case ref::Q5_K: return 2;
        case ref::Q6_K: case ref::Q3_K: return 3;
        default: return 0;
    }
}

// a prepared activation: 4 planes of MAXT rows of n, then the per-16 sums
struct Act {
    mtl::Buffer b;
    int n = 0;
    size_t plane_bytes() const { return (size_t) 4 * MAXT * n; }
};

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

}  // namespace

// the prompt chain's state (prompt_chain.inc): kernel libraries, the variant, buffers for chunks of C rows
struct PromptBufs {
    int lib = -1, lgdn = -1, lqsa = -1;
    bool k4 = false;
    bool v3e = false;            // the M5's expert kernels (v3): not for the trellis types, which have only v2
    int C = 0, maxrows = 0;
    double gpu_ms = 0, host_ms = 0, mtp_ms = 0;
    int gu3[4] = {}, dn3[4] = {};
    mtl::Buffer R, bo, inj[2], xn, xnh, V, loh, mixed, mixh, qkv, z, al, be, yg, ygh, gqn, gkn, gvc, ggb, gkq, go, qfull,
        kcur, vcur, iqr, ikr, qcur, qcurh, qidx, scores, qids, part, XQ, xqh, logits, ids, wts, bcnt, boff, eoff, tiles, meta,
        stok, sw, pos, XS, HS, YE, yr, gsh, ush, hh, ys, sgv, WD, WU, Wqkv, Wz, Wal, Wbe, Wout, Wq, Wk, Wv, Wiq, Wik, Wr,
        Wsg, Wshg, Wshu, Wshd, pemb, pembh, pkey, pval, keyn, qn, gated, normW, Wpk, Wpv, mixr;
};

// The vision path (--vision, GENI requests), from the shared host code: the image rows of the prompt being read
// (host rows by absolute position, null = embed the token; set by prompt_run for its duration) and the M-RoPE table
// (int32 [cells][3] (t, h, w); mrope_table_set: the host view of the device table the server fills per request).
const float* const* g_embd_rows = nullptr;
const int32_t* g_mrope_host = nullptr;
const int32_t* g_mrope_dev = nullptr;

class Window {
    struct Slot;
public:
    bool init(const strata::core::ModelGeometry& g, strata::core::SessionState& ss, const std::string& shard1, int max_t,
              int64_t max_cells, std::string& err);
    bool run(int T, const int32_t* tokens, int64_t pos0, bool head, int32_t* out, std::string& err);
    bool commit(int n_keep, std::string& err);
    // --batch: a window of rows from several slots (`slot[t]`: row t's batch slot, a slot's rows consecutive, one row
    // a slot: each keeps its row), and the commit of their rows (the PLE history, the n-gram's last tokens)
    bool run_rows(const int* slot, int S, const int32_t* tokens, const int64_t* pos, int32_t* out, std::string& err);
    bool commit_rows(const int* keep, std::string& err);
    bool finish(int Tn, const int32_t* tokens, int64_t pos0, bool head, int32_t* out, double t0);
    bool copy_logits(int t, float* host) const;
    // row t of the last window's head logits (a batch window's rows too), in place - the host sampler reads them
    // (unified memory); null past the window's rows or when it ran without the head.  Valid until the next window.
    const float* logits_row(int t) const {
        return t >= 0 && t < head_rows_ ? lm_.as<float>() + (size_t) t * (size_t) n_vocab_ : nullptr;
    }
    int64_t vocab() const { return n_vocab_; }
    bool ready() const { return cx_ != nullptr; }
    bool streaming() const { return stream_; }
    // --serve's conversation checkpoints: the window's running state (the GDN recurrences and conv histories, the
    // PLE history, each QSA layer's indexer tail and tail-block key); the KV and pooled keys are positional
    bool checkpoint_save(strata::core::ConversationCheckpoint& c, std::string& err);
    bool checkpoint_restore(const strata::core::ConversationCheckpoint& c, std::string& err);
    bool checkpoint_check(const strata::core::ConversationCheckpoint& c, std::string& err) const;
    std::array<uint64_t, 5> checkpoint_sizes() const;   // the checkpoint arrays' byte counts (checkpoint_save)
    // (MU-1: the Monitor's "What fills the GPU" parts are the process Ledger's owner rows now - Window::vram_parts
    // and the window_vram_parts seam are gone; the figures live in generate.cpp's metal_vram_parts)
    // the K/V of the session's QSA state `st` (its ordinal in s_->ss->qsa_states): [kq, vq, ksc, vsc, pooled]
    bool kv_pools(const strata::core::QsaState* st, std::array<void*, 5>& p) const {
        const int m = mtp_slot_of(st);
        if (m >= 0 && mtp_on_) {   // a drafter's (the same int8 layout as a QSA layer's): its own slot's set
            p = {mkq_[(size_t) m].ptr, mvq_[(size_t) m].ptr, mksc_[(size_t) m].ptr, mvsc_[(size_t) m].ptr,
                 mpooled_[(size_t) m].ptr};
            return true;
        }
        const Slot* x = slot_of_kv(st);
        if (x == nullptr) return false;
        const std::ptrdiff_t j = st - x->ss->qsa_states;
        p = {x->kq[(size_t) j].ptr, x->vq[(size_t) j].ptr, x->ksc[(size_t) j].ptr, x->vsc[(size_t) j].ptr, x->pooled[(size_t) j].ptr};
        return true;
    }
    // the slot whose drafter registered `st` (-1: none): the MTP K/V sets are the slots', one each
    int mtp_slot_of(const strata::core::QsaState* st) const {
        if (st == nullptr) return -1;
        for (size_t i = 0; i < mtp_kv_of_.size(); ++i)
            if (mtp_kv_of_[i] == st) return (int) i;
        return -1;
    }
    void reset();   // a new sequence (session_zero): the running state zeroed
    // the slot holding a session's state (nullptr: none), the slot of a QSA state (one of its session's qsa_states)
    Slot* slot_of(const strata::core::SessionState* ss) const {
        for (const auto& x : slots_)
            if (x->ss == ss) return x.get();
        return nullptr;
    }
    Slot* slot_of_kv(const strata::core::QsaState* st) const {
        if (st == nullptr) return nullptr;
        for (const auto& x : slots_) {
            if (x->ss == nullptr || x->ss->qsa_states == nullptr) continue;
            const std::ptrdiff_t j = st - x->ss->qsa_states;
            if (j >= 0 && (size_t) j < x->kq.size()) return x.get();
        }
        return nullptr;
    }
    // the next calls (run, commit, prompt, checkpoints, the K/V) act on `ss`'s slot; false: no slot holds it
    bool select(const strata::core::SessionState* ss) {
        Slot* x = slot_of(ss);
        if (x != nullptr) s_ = x;
        return x != nullptr;
    }
    bool add_slots(const std::vector<strata::core::SessionState*>& ss, std::string& err);
    // a call on `ss`'s slot (slot 0 when ss is null), the slot before it back after
    class Use {
    public:
        Use(Window& w, const strata::core::SessionState* ss) : w_(w), prev_(w.s_) {
            if (ss == nullptr) w.s_ = w.slots_[0].get();
            else ok_ = w.select(ss);
        }
        ~Use() { w_.s_ = prev_; }
        bool ok() const { return ok_; }
    private:
        Window& w_;
        Slot* prev_;
        bool ok_ = true;
    };
    // the elastic K/V (QFN's kvg_ensure / kvg_trim): how far a request may grow it now; a much shorter one gives the
    // rest back at its first window - Qwen4-35B-A3B to 1M on a 32 GB Mac
    bool kv_room(int64_t want, int64_t* room, std::string& why);
    std::string footprint_parts(double foot) const;   // what the engine's footprint is made of, for kv_room's lines
    // 1.3.11: an idle conversation's K/V gives way (mac_facts.hpp: kv_idle_give, kv_take_cap; the host's vram_reclaim
    // picks the conversation, saves it, and calls kv_give on its slot)
    bool kv_short(int64_t want, std::string& why);   // this slot's K/V grown to `want` cells: should an idle one give way?
    uint64_t kv_taken() const { return kv_taken_.load(std::memory_order_relaxed); }
    std::atomic<uint64_t> kv_taken_{0};   // the slots' K/V shrunk to the conversation that took them (kv_fit)
    bool kv_holds() const { return s_->cap > std::min<int64_t>(max_cells_, kKvFirst); }   // more than the first capacity
    uint64_t kv_give();            // this slot's K/V back to its first capacity, no cell kept (the bytes freed)
    void kv_take(int64_t cells);   // this slot takes another conversation of `cells` cells: its K/V trimmed to it
    saguaro::mem::ArenaMem kv_mem() const;
    // metal-ctx-check-1311 (PLAN-metal-ctx-check-1311): the load-time context check's and the HMEM/KMEM
    // gauges' figures, off the window - the unified-memory numbers the CUDA/HIP builds' pinned-host copies
    // have no counterpart for (window_ctx_figures, the seam generate.cpp prints from)
    void ctx_figures(CtxFigures& f) const;
    void arena_regrow(const char* when, bool trimmed);
    // MU-2 (PLAN-mu-2-mac-drain): the pressure thread's unified asks act on the arena through these (the
    // serve loop's drain - generate.cpp's foreign_unified_tick - replaces the stopgap pressure_tick the
    // beta.8 restore carried: the monitor decides, the drain gates, the arena only acts). Between
    // windows like the stopgap ran: the drain runs at park_tick's pace on the serve thread, never
    // inside a step (give_way unmaps slots the GPU may read).
    uint64_t arena_give(uint64_t want);   // the arena gives back (give_way by_size); the bytes freed
    uint64_t arena_grow(uint64_t room);   // the arena grows back within room (pressure_regrow_fits bounds it)
    uint64_t arena_used() const { return st_ ? st_->arena_used_bytes() : 0; }
    uint64_t unified_free() const;   // the room under the footprint cap (the unified Broker's free bytes, D-046)
    uint64_t arena_given() const { return st_ ? st_->given_bytes() : 0; }   // MU-2: what the arena has given back
    uint64_t regrow_room() const;    // MU-2: what a regrow may take now (the cap less the footprint and the n-gram reserve)
    // the K/V's capacity (and the RoPE / M-RoPE tables, the scores) made to hold `cells`; step: 0 decode, 1 prefill,
    // -1 not a step (the /metrics facts: a step that waits on the growth is a grow stall).  from: the first cell the
    // caller writes next - a growth copying meanwhile, or posted here, copies again from it when it lands
    void kv_fit(int64_t from, int64_t cells, bool trim = true, int step = 0);
    double gpu_at_ms_ = -1e9;   // when the last window or prompt chunk ended (kv_pregrow: a pause before a read)
    void kv_pregrow(int64_t cells, int cls);   // PERF-9 on the Mac: a prompt's K/V sized before its first chunk (cls: its class)
    void set_max_t(int t) { max_t_ = std::min(t, MAXT); }
    // ---- the MTP draft layer (mtp.hpp's math on mac-kern's kernels; the MTP GGUF from tools/mtp_pack.py)
    bool mtp_load(const std::string& gguf, int max_t, std::string& err);
    // `kv`: the drafter whose round this is (MtpDrafter::kv_state) - the slot its K/V and its rows belong to
    bool mtp_prefill(const strata::core::QsaState* kv, const int32_t* next_tokens, int64_t n, int64_t cell0,
                     std::string& err);
    bool mtp_draft(const strata::core::QsaState* kv, int T, const int32_t* tokens, int64_t p, int a, int max_steps,
                   int32_t* drafts, float* probs, float min_p, int* n_drafts, std::string& err);
    bool mtp_loaded() const { return mtp_on_; }
    // the host drafter's K/V state (MtpDrafter::kv_state) per slot: mtp_kv_of_[i] is the state the drafter of
    // slots_[i] registered (nullptr: that slot drafts nothing).  The MTP K/V sets below are the slots', one each, so
    // a batch slot's drafts read and write their own K/V beside the others'
    std::vector<const strata::core::QsaState*> mtp_kv_of_;
    // the registered (K/V state, owning session) pairs, as the drafters handed them (mtp_kv_register): the window
    // resolves each owner to the slot that holds its session.  The state is MtpDrafter::st_, a value member no
    // qsa_states array holds, so slot_of_kv cannot see it - the owning session is the link to the slot
    std::vector<std::pair<const strata::core::QsaState*, const strata::core::SessionState*>> mtp_kv_reg_;
    // (mtp_load_pending and add_slots, once the drafters have registered and the slots exist: each registered K/V
    // state to the slot whose session owns it.  A state whose session no slot holds is dropped - its conversation left)
    void mtp_kv_bind(const std::vector<std::pair<const strata::core::QsaState*, const strata::core::SessionState*>>& reg) {
        mtp_kv_reg_ = reg;
        mtp_kv_of_.assign((size_t) kMaxSlots, nullptr);
        for (const auto& so : mtp_kv_reg_) {
            const int i = slot_ix_of(slot_of(so.second));
            if (i >= 0 && i < kMaxSlots) mtp_kv_of_[(size_t) i] = so.first;
        }
    }
    // the prompt through mac-kern's prompt kernels (prompt_chain.inc)
    bool prompt(const int64_t* tokens, int64_t n, int64_t pos0,
                const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk, std::string& err);

private:
    const ModelTensor& T(const std::string& name) const {
        const ModelTensor* t = f_.find(name);
        if (!t) { std::fprintf(stderr, "strata metal: the model has no tensor %s\n", name.c_str()); std::exit(2); }
        return *t;
    }
    // every kernel library through the build's size defines (geo_msl: none for Flash-Next)
    int kcompile(const std::vector<std::string>& files, const std::string& prelude = "") {
        return cx_->compile(files, geo_msl() + prelude);
    }
    const mtl::Pipeline* P(int lib, const std::string& fn, const mtl::Constants& c, const std::string& key) {
        auto it = pcache_.find(key);
        if (it == pcache_.end()) {
            it = pcache_.emplace(key, cx_->pipeline(lib, fn, c)).first;
            pkey_of_[&it->second] = key;
        }
        return &it->second;
    }
    void push(std::vector<mtl::Dispatch>& ds, mtl::Dispatch d) {
        d.barrier = !nb_;
        nb_ = false;
        // timing only (WRONG answers): SAGUARO_METAL_SKIP=a,b,... runs the dispatches whose pipeline name contains one
        // of the words as empty grids (the marginal cost of a kernel class by leaving it out)
        static const std::vector<std::string> skip = [] {
            std::vector<std::string> v;
            if (const char* e = std::getenv("SAGUARO_METAL_SKIP")) {
                std::string s = e, w;
                for (char c : s + ",") { if (c == ',') { if (!w.empty()) v.push_back(w); w.clear(); } else w += c; }
            }
            return v;
        }();
        if (!skip.empty()) {
            const std::string& k = pkey_of_[d.p];
            for (const auto& w : skip)
                if (k.find(w) != std::string::npos) { d.indirect = nullptr; d.grid[0] = 0; break; }
        }
        mtl::require_fit(d, "engine dispatch (graph build)");   // a kernel Metal would skip silently: stop at the build, not at the first wrong answer
        ds.push_back(std::move(d));
    }
    std::map<const mtl::Pipeline*, std::string> pkey_of_;
    void gemv(std::vector<mtl::Dispatch>& ds, const ModelTensor& t, const Act& x, const mtl::Buffer& y, size_t y_stride,
              int ntok, size_t y_off = 0, const mtl::Buffer* wb = nullptr);
    void xprep(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& x, const Act& out, int n);
    void gr_read(std::vector<mtl::Dispatch>& ds, const std::string& pre, bool apply, const Act& out, bool final_, int ntok);
    void layer(std::vector<mtl::Dispatch>& ds, int l, int ntok, int64_t pos0);
    // a window's rows of one slot (a batch window has one or more per conversation, consecutive rows; alone: one at
    // row 0).  bix: the slot's index in bslot_ (the host's keep[] is indexed by it; -1 alone)
    struct Grp { Slot* s; int row0, n; int64_t pos0; int bix = -1; };
    void layer_g(std::vector<mtl::Dispatch>& ds, int l, int ntok, const std::vector<Grp>& gs);
    void encode(std::vector<mtl::Dispatch>& ds, int Tn, bool head, const std::vector<Grp>& gs, int fold_n);
    std::vector<int>* recg_ = nullptr;   // (a batch window's QSA records: the group each belongs to)
    void ple_cpu(int T);
    // the MTP layer: the input branches + attention HC read + K/V append for `n` rows (srcR rows, host tokens) at
    // cells cell0..; with `full` (n == 1) the rest of the layer too and the draft head into mlm_/tokout_.  The
    // embedding rows go to memb_ rows erow..; tokens == nullptr: memb_ row erow already holds the embedding (put
    // there by mtp_embed on the GPU).  `step`: the dense attention's cell list (one per draft step of a round).
    // `kvslot`: whose K/V and indexer state this appends to - the slot the round drafts for (mtp_load gave every
    // slot a set, so a batch slot's drafts stay beside the others').
    void mtp_encode(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& srcR, size_t src_off, int n, const int32_t* tokens,
                    int64_t cell0, bool full, int erow = 0, int step = 0, int kvslot = 0);
    // a draft round's step j on the GPU: the pick and its probability (dout_/dprob_ [j]), and with `embed` the picked
    // token's embedding into memb_ row 0 (the next step's input)
    void mtp_pick(std::vector<mtl::Dispatch>& ds, int j, bool embed);
    void gr_read_m(std::vector<mtl::Dispatch>& ds, const std::string& pre, mtl::Buffer& Rb, const mtl::Buffer& bo,
                   const mtl::Buffer& inj_in, const mtl::Buffer& inj_out, bool apply, const Act& out, bool final_, int ntok);
    const ModelTensor& TM(const std::string& name) const {
        auto it = mtt_.find(name);
        const ModelTensor* x = it != mtt_.end() ? &it->second : fm_.find(name);
        if (!x) { std::fprintf(stderr, "strata metal: the MTP model has no tensor %s\n", name.c_str()); std::exit(2); }
        return *x;
    }
    size_t NM(const std::string& name) const {   // the folded (1 + w) copy of an F32 norm of the MTP model
        auto it = mnorm_off_.find(name);
        if (it == mnorm_off_.end()) { std::fprintf(stderr, "strata metal: no MTP norm %s\n", name.c_str()); std::exit(2); }
        return it->second;
    }

    // a conversation's running state: slot 0 is the session the window was made for (prompts, solo decode); --batch
    // adds one per batch slot (Qwen4-35B-A3B, two conversations at once on a Mac); s_ is the one the next call runs on
    struct Slot {
        strata::core::SessionState* ss = nullptr;
        std::vector<mtl::Buffer> gst, ghist[2], kq, vq, ksc, vsc, tail, dead, pooled;
        mtl::Buffer pleHist;
        int hp = 0;              // which of the two history buffers holds the committed conv history (all layers)
        int pend_fold = 0;       // commit(n)'s GDN fold, run at the start of the slot's next window
        int pend_fold_hp = -1;   // the history parity pend_fold reads (-1: commit()'s, 1 - hp; run_rows' own, hp)
        int64_t fold_row0 = 0;   // where pend_fold's rows start in qkvL_ / alL_ / beL_ / zL_ (a batch group's row0)
        int64_t mtp_row0 = 0;    // where this slot's rows start in R_ (its last batch window's group; 0 alone)
        int64_t cap = 0, used = 0, shrink_to = -1;
        bool taken = false;   // shrink_to is kv_take's (another conversation takes the slot), not kv_room's
    };
    std::vector<std::unique_ptr<Slot>> slots_;
    Slot* s_ = nullptr;
    Slot* slot_alloc(strata::core::SessionState* ss);
    static constexpr int kMaxSlots = 4;
    int slot_ix() const {
        for (size_t i = 0; i < slots_.size(); ++i)
            if (slots_[i].get() == s_) return (int) i;
        return 0;
    }
    int slot_ix_of(const Slot* x) const {
        for (size_t i = 0; i < slots_.size(); ++i)
            if (slots_[i].get() == x) return (int) i;
        return -1;
    }
    ModelFile f_;
    std::unique_ptr<mtl::Context> cx_;
    mtl::Buffer W_;
    // a model wrapped in chunks (mtl::Context::wrap): the routed experts are bound at the layer's first expert tensor,
    // their offsets made relative to it; returns that binding offset (0 when W_ is one buffer or the experts stream)
    size_t moe_rebase(uint64_t& g, uint64_t& u, uint64_t& d) const {
        if (stream_ || !W_.chunks) return 0;
        const uint64_t b = std::min({g, u, d});
        g -= b; u -= b; d -= b;
        return (size_t) b;
    }
    int lib_ = -1, lgdn_ = -1, lqsa_ = -1, lsmp_ = -1, lple_ = -1;
    std::map<std::string, mtl::Pipeline> pcache_;
    bool nb_ = false;
    int max_t_ = 1;
    int64_t max_cells_ = 0;
    int64_t shared_cap_ = 0;   // the RoPE / M-RoPE tables' and the scores' capacity: the largest slot's
    // the K/V is allocated for a slot's cap (a step past what the conversation reached), grown and shrunk by copying:
    // Metal wires a buffer's every page while a command buffer runs, so a lazily backed 1M K/V took 14 GB at once
    void kv_resize(int64_t cap);
    size_t kv_cell_bytes() const;
    int64_t n_vocab_ = 0;
    double rope_base_ = 1e7;
    void rope_fill(int64_t from, int64_t to);
    float eps_ = 1e-6f;
    // buffers
    mtl::Buffer R_, bo_, inj_[2], xn_, lo_, qkv_, z_, al_, be_, yg_, logits_, ids_, wts_, plan_, h_, ye_, gsh_, ush_,
        ysh_, sg_, qfull_, kcur_, vcur_, iqr_, ikr_, qcur_, qidx_, scores_, qids_, part_, cs_, lm_, apv_, api_, tokout_,
        emb_, pkey_, pval_, qkvL_, alL_, beL_, zL_, ydump_, keyn_, qn_, gated_, normW_;
    Act XA_, XF_, XY_, XQ_, XH_, XE_;
    int cur_inj_ = 0;
    // state
    // commit(n) of a window of several tokens: the GDN fold of the kept prefix waits for the next window and runs at
    // the start of its command buffer (one submit and wait less a round).  Nothing else reads the GDN state between
    // the two (the drafter reads the window's rows and its own caches).  SAGUARO_METAL_LAZY_FOLD=0: at commit.
    // gdn_step's partial commit (mac-kern 56526aed, commit = 0x100 | k): a verify window of T > 1 commits its first
    // row in place (it is always kept), so commit(1) needs no fold and commit(n) folds rows 1..n-1 only; a window
    // without the head (the prompt) commits all its rows in the step.  Opt-in (SAGUARO_METAL_PARTIAL=1): at --spec 2
    // it measured 0.3-0.8% slower on the M5 Max (the in-place state write costs every window, the fold it saves
    // only the rounds with no accepted draft).  Off: the window commits nothing and commit(n) folds n rows.
    bool partial_ = std::getenv("SAGUARO_METAL_PARTIAL") && std::string(std::getenv("SAGUARO_METAL_PARTIAL")) == "1";
    bool win_head_ = true;      // the window being encoded has the head
    bool last_head_ = true;     // the last window had it
    // token_chain's --fuse (mac-kern): the GDN step writes the prepared y planes itself (no xprep), and a window whose
    // context is within the selection budget skips the QSA score and top-k (the cell list is the identity: qids_
    // holds it from init, restored after a window that selected).  SAGUARO_METAL_FUSE=0: off.
    bool fuse_ = !(std::getenv("SAGUARO_METAL_FUSE") && std::string(std::getenv("SAGUARO_METAL_FUSE")) == "0");
    bool qdirty_ = false;
    // mac-kern's router_route (3f9ca996): the BF16 router GEMV and moe_route in one dispatch, beside the shared
    // expert's GEMVs (bitwise).  Opt-in (SAGUARO_METAL_ROUTE=1): in this window, where the router GEMV already runs
    // beside the shared GEMVs, it measured no faster (T2 GPU 13.035 vs 13.027 ms; the fused kernel alone 0.615 ms vs
    // 0.566 for the two) and 0.3-0.5% slower end to end on the M5 Max.
    bool routef_ = std::getenv("SAGUARO_METAL_ROUTE") && std::string(std::getenv("SAGUARO_METAL_ROUTE")) == "1";
    mtl::Buffer rcounter_;
    // SAGUARO_METAL_KPROF=T (test tooling): once, after the 20th cached window of T tokens with the head, the GPU time
    // of each kernel class alone (the window's own dispatches of that pipeline + weight role, run by themselves)
    void kprof(const std::vector<mtl::Dispatch>& ds, int Tn);
    void fold(std::vector<mtl::Dispatch>& ds, int n_keep, int hp, int64_t row0 = 0);
    // the encoded window per (slot, T, head, hp): built once, then only the positions are patched (the host's encode cost)
    struct Cached {
        std::vector<mtl::Dispatch> ds;
        std::vector<int> cuts;                  // SSD streaming: the segment ends (one per layer, before its experts)
        std::vector<std::pair<int, int>> qsa;   // (dispatch, kind): 0 QsaArgs n_tok = T, 1 the merge (MAXT), 2 the scores
        std::vector<int> qsa_grp;               // a batch window's: the row group of each QSA record
    };
    std::map<int, Cached> wcache_;
    std::map<std::string, Cached> bcache_;      // batch windows by their groups' (slot, rows, hp, selection)
    std::vector<Slot*> bslot_;                  // --batch slot b's state (add_slots)
    std::vector<Grp> last_groups_;              // the last batch window's groups (commit_rows)
    void flush_fold(Slot* x);                   // a slot's pending GDN fold run now (before a batch window or a save)
    // Every slot's pending fold run now: its rows sit in qkvL_ / alL_ / beL_ / zL_, which the slots share and the next
    // window overwrites, whoever's it is.  own_too false: a solo window folds its own slot's last commit() itself.
    void settle_folds(bool own_too) {
        for (const auto& x : slots_)
            if (own_too || x.get() != s_ || x->pend_fold_hp >= 0) flush_fold(x.get());
    }
    std::vector<std::pair<int, int>>* rec_ = nullptr;
    // ---- SSD streaming (stream.h): the dense weights in W_, the routed experts in the arena
    std::unique_ptr<ExpertStream> st_;
    bool stream_ = false, st_pred_ = false;
    std::vector<int>* cuts_ = nullptr;
    mtl::Buffer predL_, predL2_;     // NL x MAXT x NEXP: layer l + 1's (l + 2's) router logits from layer l's FFN input
    int seg_T_ = 0;
    bool stream_arena(std::string& err);
    double run_ds(Cached& c);
    // prompts on the matrix units (prompt_chunk below)
    struct PromptGemm;
    PromptGemm* pg_ = nullptr;
    const int32_t* cut_ids_ = nullptr;    // the routed ids the handshake reads (a prompt chunk's; else ids_)
    const mtl::Buffer* mtp_src_ = nullptr;   // the rows the draft layer's prompt K/V read (a prompt chunk's; else R_)
    double pg_ms_ = 0;
    int64_t pg_tok_ = 0;
public:
    bool prompt_gemm_on(int64_t n) const;
    bool prompt_gemm_init(std::string& err);
    int prompt_chunk_planned() const;
    bool prompt_chunk(const int32_t* tokens, int Tn, int64_t pos0, std::string& err);
    int prompt_chunk_rows() const;
    void prompt_region(bool hold) { if (stream_ && st_ && st_->ready()) st_->hold_region(hold); }
    void stream_report(FILE* f) const {
        if (!st_) return;
        st_->report(f);
        st_->save_profile("at exit");
        for (int t = 1; t <= MAXT; ++t)
            if (win_n_[t])
                std::fprintf(f, "stream windows T=%d     %d (%s): %.2f ms each (GPU incl. the host's turns %.2f ms)\n", t, win_n_[t],
                             t == 8 ? "prompt rows" : "decode", win_ms_[t] / win_n_[t], win_gpu_[t] / win_n_[t]);
    }
    int win_n_[MAXT + 1] = {};
    double win_ms_[MAXT + 1] = {}, win_gpu_[MAXT + 1] = {};
    void at_cut(int s) {
        st_->at_layer(s, seg_T_, TOPK, cut_ids_ ? cut_ids_ : ids_.as<int32_t>(), st_pred_ && !cut_ids_ ? predL_.as<float>() + (size_t) s * MAXT * NEXP : nullptr,
                      predL2_.ptr && !cut_ids_ ? predL2_.as<float>() + (size_t) s * MAXT * NEXP : nullptr);
    }
private:
    std::vector<float> ple_hist_;    // NG_HIST x hc_dim normalized rows, row-fastest
    bool ple_on_ = false;
    int last_T_ = 0;
    int64_t last_pos0_ = 0;   // (the window's first cell: commit's tail_commit)
    int head_rows_ = 0;              // the rows of lm_ the last window's head wrote (logits_row)
    double last_gpu_ms_ = 0;
    int last_n_disp_ = 0;
    int32_t last_tokens_[MAXT] = {};
    std::vector<float> last_norm_;   // the window's normalized PLE rows (T x hc_dim), for commit
    // SAGUARO_METAL_LOGPOS=<path> (test tooling, every head window's rows): per position the log-probability of the
    // token that came next (the next window's input: with --spec-follow, the forced text) and the top 64, in the
    // KL harness's row format (phaseA-tests cuda_p0/cuda_kl.py load_lp): pos, target, lp, argmax, 4 x 0, id:lp ...
    std::FILE* logpos_ = nullptr;
    struct LpRow { int64_t pos = 0; int32_t next = -1, am = 0; double lse = 0.0; std::vector<float> row; std::vector<std::pair<float, int32_t>> top; };
    std::vector<LpRow> lp_rows_;     // the last head window's rows, written once the token after each is known
    int64_t lp_first_ = -1;
    void logpos(int Tn, const int32_t* tokens, int64_t pos0, bool head);
    // SAGUARO_METAL_PROFILE=1: where a window's time goes, per window size (printed when the window goes away)
    struct Prof { int64_t n = 0; double pre = 0, rg = 0, gpu = 0, fin = 0, all = 0; };
    std::map<int, Prof> prof_;
    Prof cprof_, dprof_;   // commit (folds), the draft rounds
    double tp_pre_ = 0, tp_rg_ = 0;
public:
    ~Window();
    void prof_add(bool draft, double ms) { Prof& x = draft ? dprof_ : cprof_; ++x.n; x.all += ms; }
private:
    // the Q8_0 copies of a BF16 file's hyper-connection matrices (the default; SAGUARO_HC_Q8=0: the BF16 originals)
    // Gyro (agentionai's Hadamard-folded trellis experts, native_experts.txt v5 + hadamard.txt): the gate/up input is
    // H (s * x) and the down input H h, per block of 128; XR_ holds the rotated rows, hsx_/hsh_ the +/-1 signs
    bool had_on_ = false;
    int had_block_ = 128;
    bool gyro_dense_ = false;   // a trellis-expert file: its dense K-quants get their own GEMV tiles (gemv() below)
    bool had_gu(int l) const { return had_on_ && strata::kernels::cpu::hadamard_spec().gu(l); }
    bool had_dn(int l) const { return had_on_ && strata::kernels::cpu::hadamard_spec().down(l); }
    mtl::Buffer XR_, hsx_, hsh_;
    // one rotation dispatch: rows of `width` values (a multiple of 128) in place or from x to y; f16 = half rows
    void had_rows(std::vector<mtl::Dispatch>& ds, int lib, const std::string& pfx, const mtl::Buffer& x, size_t x_off,
                  const mtl::Buffer& y, size_t y_off, int rows, int width, const mtl::Buffer* signs, bool f16);
    // the prompt's h rows (half, padded rows of the expert tiles, their count in meta[8]): rotated in place, one
    // threadgroup a row through the indirect grid
    void had_rows_ind(std::vector<mtl::Dispatch>& ds, int lib, const std::string& pfx, const mtl::Buffer& h, const mtl::Buffer& meta);
    bool hc_q8_ = false;
    mtl::Buffer Q8_;
    std::map<std::string, size_t> q8off_;
    // MTP
    bool mtp_on_ = false;
    int lmtp_ = -1;
    ModelFile fm_;
    mtl::Buffer Wm_, Wme_, mnorm_, mR_, memb_, men_, me2_, mhn_, mh2_, midx_, mbo_, minj_[2], mqids_, mlm_;
    std::map<std::string, size_t> mnorm_off_;
    // a GGUF's NextN block (Qwen4-35B-A3B's blk.40: the model file's own, or an MTP GGUF) as the draft layer, its
    // tensors under the drafter's names; llama.cpp's qwen4exp MTP graph: norms as stored, the hidden norm per stream
    bool mtp_nextn_ = false;
    std::map<std::string, ModelTensor> mtt_;
    bool mtp_nextn_tensors(const ModelFile& F, std::string& err);
    // the draft layer's K/V and indexer state, one set per slot (kMaxSlots entries, mtp_load allocates them all): a
    // batch slot's drafts read and write their own beside the others'.  The context-sized ones (mkq_ / mvq_ / mksc_ /
    // mvsc_ / mpooled_) are lazily backed and kv_resize takes each to its own slot's capacity as its conversation
    // grows; mtail_ / mdead_ are the draft layer's indexer tail and dead keys, small and positional
    std::vector<mtl::Buffer> mkq_, mvq_, mksc_, mvsc_, mtail_, mdead_, mpooled_;
    // the draft head over a token subset (data/draft_vocab.bin, as the CUDA drafter): its rows gathered from the head
    mtl::Buffer mhead_;
    ModelTensor mhead_t_;
    std::vector<int32_t> dvocab_;
    // the draft layer's BF16 matrices in Q8_0 (half the bytes a draft step reads; drafts only: the verify window
    // decides every token).  SAGUARO_METAL_MTP_Q8=0 keeps BF16.
    mtl::Buffer mq8_;
    std::map<std::string, ModelTensor> mq8t_;
    const mtl::Buffer& MB(const std::string& name) const { return mq8t_.count(name) ? mq8_ : Wm_; }
    const ModelTensor& TQ(const std::string& name) const {
        auto it = mq8t_.find(name);
        return it != mq8t_.end() ? it->second : TM(name);
    }
    Act XEn_, XHn_;
    PromptBufs pb_;
    mtl::Buffer mpemb_;                    // the drafter's prompt embedding rows (mtp_prefill, one command buffer)
    size_t mpemb_rows_ = 0;
    const mtl::Buffer* membp_ = nullptr;   // mtp_encode's embedding rows (nullptr: memb_)
    const mtl::Buffer* mpsrc_ = nullptr;   // the drafter's prompt rows (nullptr: R_)
    bool coop_k4();
    // the vision path: the embedding row of an absolute position (an image row, or null), the M-RoPE table rows a
    // window reads copied into mrope_ (qsa_prep's buffer 20, function constant 24)
    const float* img_row(int64_t pos) const { return g_embd_rows ? g_embd_rows[pos] : nullptr; }
    mtl::Buffer mrope_;
    // the PLE conv kernel as F16 (ple_conv_add reads half): the file's own F16 tensor, or an F32 one (Unsloth's)
    // narrowed with round-to-nearest-even as the host loader does
    mtl::Buffer plekw_;
    bool plekw_own_ = false;
    mtl::Arg kw_arg() { return plekw_own_ ? mtl::Arg::B(plekw_) : mtl::Arg::B(W_, T("blk.1.ple_conv1d.weight").offset); }
    const uint16_t* kw_host() {
        return plekw_own_ ? plekw_.as<uint16_t>()
                          : (const uint16_t*) ((const uint8_t*) W_.ptr + T("blk.1.ple_conv1d.weight").offset);
    }
    bool mrope_on() const { return g_mrope_host != nullptr; }
    // the rows of cells c0 .. c0 + n - 1 and of c0's block start (a pooled key turns at its block's first cell).  bix: the
    // batch slot whose conversation they are (its own positions, SlotRope); -1: the table the server fills per request
    void mrope_fill(int32_t* dst, int64_t c0, int64_t n, int bix) const {
        const int64_t a = c0 & ~(int64_t) 3, b = std::min<int64_t>(max_cells_, c0 + n);
        if (bix < 0 || !strata::kernels::slot_rope_enabled()) {
            if (b > a) std::memcpy(dst, g_mrope_host + a * 3, (size_t) (b - a) * 12);
            return;
        }
        const auto rr = strata::kernels::slot_rope_get(bix);
        for (int64_t c = a; c < b; ++c, dst += 3) {
            if (rr) rr->at(c, dst);
            else dst[0] = dst[1] = dst[2] = (int32_t) c;
        }
    }
    void mrope_sync(int64_t c0, int64_t n, int bix = -1) {
        if (mrope_on()) mrope_fill(mrope_.as<int32_t>() + (c0 & ~(int64_t) 3) * 3, c0, n, bix);
    }
    // a batch window's rows: two slots may hold the same cells at different positions, so each group has its own
    // stretch (at its row0), whose first row is the group's block start (QsaArgs.mrope0)
    mtl::Buffer mropeb_;
    static constexpr size_t kMropebRow = 12 * (MAXT + 3);
    int bix_of(const Slot* x) const {
        for (size_t i = 0; i < bslot_.size(); ++i)
            if (bslot_[i] == x) return (int) i;
        return -1;
    }
    mtl::Constants qsa_c() const { return mrope_on() ? mtl::Constants().b(24, true) : mtl::Constants(); }
    std::string qsa_k() const { return mrope_on() ? "qsa_prep#mrope" : "qsa_prep"; }
    int m5_layout_ = -1;   // the M5's matmul2d layout (coop_k4), asked once: the M4's tiles differ
    bool m5_layout() { if (m5_layout_ < 0) m5_layout_ = coop_k4() ? 1 : 0; return m5_layout_ == 1; }
    bool pc_setup(int C);
    bool pc_chunk(const int64_t* tokens, int nT, int64_t pos0, std::string& err);
    // the draft round in one command buffer (msl/mtp_chain.metal): SAGUARO_METAL_MTP_CHAIN=0 runs a command buffer
    // per step with the host's pick and embedding (as before)
    int lchain_ = -1;
    bool chain_ = false;
    mtl::Buffer dout_, dprob_, posv_, dmap_;
    // PERF-9 on the Mac (metal-unify Q7 (a)): a decoding slot's K/V growth posted to the mem thread (kv_grow.hpp).
    // One at a time; it lands between windows (kv_fit) or is waited for by a step that needs it (a grow stall).
    struct KvGrowJob;
    std::unique_ptr<KvGrowJob> kvjob_;
    double kv_copy_ms_per_gb_ = kKvCopyMsPerGbStart;
    void kv_job_post(int64_t from);        // the low-water check of the current slot (kv_fit, a decode step writing from `from`)
    void kv_job_work(KvGrowJob& j);        // ON THE MEM THREAD: map the new buffers, copy the held cells
    bool kv_job_land(bool wait);           // between windows: the delta, the swap, the old buffers freed
    void kv_job_drop();                    // a give / trim of the slot: the growth's buffers freed unused
    void kv_job_wrote(const void* slot, int64_t from);   // a write below the copy's start (a rewind, a restore)
    // (last: destroyed first - it drains a posted job while cx_ still stands)
    std::unique_ptr<saguaro::mem::MemWorker> kvworker_;
};

namespace {
// A repack (metal_repack.py: <file>.repack.lock) or setup's model preparation (.preparing.lock) beside the GPU's file holds a lock
// with its pid.  The repack and the pack move 100+ GB through the disk and one holds up to 20 GB of memory: an engine of 70-90 GB
// beside them is what froze the 128 GB M5 Max twice (watchdog panics, 2026-10-13).  Returns the pid of a live one, else 0.
// SAGUARO_METAL_IGNORE_REPACK=1 starts anyway (your choice).
long repack_pid_running(const std::string& model_file) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path dir = fs::path(model_file).parent_path().empty() ? fs::path(".") : fs::path(model_file).parent_path();
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        const std::string n = e.path().filename().string();
        const bool lock = n == ".preparing.lock" || (n.size() > 12 && n.compare(n.size() - 12, 12, ".repack.lock") == 0);
        if (!lock) continue;
        std::FILE* f = std::fopen(e.path().string().c_str(), "r");
        long pid = 0;
        if (f) { if (std::fscanf(f, "%ld", &pid) != 1) pid = 0; std::fclose(f); }
        if (pid > 0 && pid != (long) getpid() && (kill((pid_t) pid, 0) == 0 || errno == EPERM)) return pid;
    }
    return 0;
}
}  // namespace

namespace {
// Qwen4's merged tensors as row views of the GGUF (WeightTable::add_merged_views' rules): attn_qkv_gate = qkv | gate,
// ssm_beta_alpha = beta | alpha, hc_*_down_inject = down | inject.  A file without them is left as it is.
bool add_merged_views(ModelFile& f, std::string& err) {
    struct Rule { const char* merged; const char* first; const char* second; };
    static const Rule rules[] = {{".attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight"},
                                 {".ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight"},
                                 {".hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight"},
                                 {".hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight"}};
    std::vector<std::pair<std::string, const Rule*>> found;
    for (const auto& [name, t] : f.tensors)
        if (name.rfind("blk.", 0) == 0)
            for (const Rule& r : rules)
                if (name.size() > std::strlen(r.merged) && name.compare(name.size() - std::strlen(r.merged), std::string::npos, r.merged) == 0)
                    found.emplace_back(name, &r);
    for (const auto& [name, rule] : found) {
        const ModelTensor p = f.tensors.at(name);
        const std::string pre = name.substr(0, name.size() - std::strlen(rule->merged) + 1);   // "blk.N."
        const uint64_t ne1 = p.shape.size() == 2 ? p.shape[1] : 0;
        uint64_t rows0 = 0;
        if (std::strcmp(rule->first, "attn_qkv.weight") == 0) {
            const ModelTensor* c = f.find(pre + "ssm_conv1d.weight");
            rows0 = c && c->shape.size() == 2 ? c->shape[1] : 0;
        } else if (std::strcmp(rule->first, "ssm_beta.weight") == 0) {
            rows0 = ne1 % 2 == 0 ? ne1 / 2 : 0;
        } else {
            const ModelTensor* u = f.find(pre + (std::strstr(rule->merged, "hc_attn_") ? "hc_attn_up.weight" : "hc_ffn_up.weight"));
            rows0 = u ? u->shape[0] : 0;
        }
        if (ne1 == 0 || rows0 == 0 || rows0 >= ne1 || p.bytes % ne1 != 0) {
            err = "metal window: cannot split the merged tensor " + name;
            return false;
        }
        const uint64_t row = p.bytes / ne1;
        for (int half = 0; half < 2; ++half) {
            ModelTensor v = p;
            v.name = pre + (half ? rule->second : rule->first);
            const uint64_t r0 = half ? rows0 : 0, n = half ? ne1 - rows0 : rows0;
            v.shape = {p.shape[0], n};
            v.offset = p.offset + r0 * row;
            v.bytes = n * row;
            if (f.tensors.count(v.name)) { err = "metal window: " + v.name + " and " + name + " are both in the file"; return false; }
            f.tensors[v.name] = v;
        }
    }
    return true;
}
}  // namespace

// a slot's state at the K/V's first capacity: the GDN states and conv histories, the QSA layers' K/V (lazily
// backed: a conversation's memory follows its length), indexer tails, the PLE history
Window::Slot* Window::slot_alloc(strata::core::SessionState* ss) {
    auto x = std::make_unique<Slot>();
    x->ss = ss;
    x->cap = std::min<int64_t>(max_cells_, kKvFirst);
    const int MAXC = (int) x->cap, MB = MAXC / 4 + 2;
    // MU-1: the K/V and the indexer's tail/dead rows are the conversation's state (Owner::kv, as vram_parts
    // always counted them); the GDN states and the PLE history stay the route's default (Owner::other)
    auto A = [&](size_t bytes, saguaro::mem::Owner owner = saguaro::mem::Owner::other) { return cx_->alloc(bytes, owner); };
    x->pleHist = A(4 * 9 * HCD);
    for (int l = 0; l < NL; ++l) {
        if (l % 4 != 3) {
            x->gst.push_back(A(4 * 128 * HV * 128));
            x->ghist[0].push_back(A(4 * CCH * 3));
            x->ghist[1].push_back(A(4 * CCH * 3));
        } else {
            // the context-sized K/V, scales and pooled index rows: lazily backed (alloc_lazy), so a conversation's
            // memory follows its length rather than --max-context - every cell is written (qsa_prep) before the
            // attention or the indexer reads it, and a restore writes the cells it brings back
            x->kq.push_back(cx_->alloc_lazy((size_t) MAXC * 2 * 256, saguaro::mem::Owner::kv));
            x->vq.push_back(cx_->alloc_lazy((size_t) MAXC * 2 * 256, saguaro::mem::Owner::kv));
            x->ksc.push_back(cx_->alloc_lazy(2 * (size_t) MAXC * 2 * 4, saguaro::mem::Owner::kv));
            x->vsc.push_back(cx_->alloc_lazy(2 * (size_t) MAXC * 2 * 4, saguaro::mem::Owner::kv));
            x->tail.push_back(A(tail_bytes(MAXT), saguaro::mem::Owner::kv));
            x->dead.push_back(A(4 * 128, saguaro::mem::Owner::kv));
            x->pooled.push_back(cx_->alloc_lazy(4 * (size_t) MB * 128, saguaro::mem::Owner::kv));   // (kv_resize keeps these four at the capacity)
        }
    }
    slots_.push_back(std::move(x));
    return slots_.back().get();
}

bool Window::init(const strata::core::ModelGeometry& g, strata::core::SessionState& ss, const std::string& shard1,
                  int max_t, int64_t max_cells, std::string& err) {
    max_t_ = std::min(max_t, MAXT);
    max_cells_ = max_cells;
    if (g.n_embd != N || g.hc != HC || g.hc_lr != LR || g.n_ff != NFF || g.n_expert != NEXP || g.n_layers != NL) {
        err = geo::kQwen4 ? "metal window: the geometry differs from Qwen4-35B-A3B's (this build's shape)"
                          : "metal window: the geometry differs from Qwen3.8-Flash-Next's";
        return false;
    }
    eps_ = 1e-6f;
    const double t0 = now_ms();
    if (const long rp = repack_pid_running(shard1); rp > 0 && !(std::getenv("SAGUARO_METAL_IGNORE_REPACK") && std::string(std::getenv("SAGUARO_METAL_IGNORE_REPACK")) == "1")) {
        err = "metal window: a model repack or setup's preparation is running here (pid " + std::to_string(rp) + "): the engine is not started "
              "beside it (it froze a 128 GB Mac twice); wait for it to finish, or set SAGUARO_METAL_IGNORE_REPACK=1";
        return false;
    }
    if (!f_.open(shard1, err) || !add_merged_views(f_, err)) return false;
    // MU-1: every buffer the window and its arena make from here on is recorded in the process Ledger under
    // its owner (src/mtl_ledger.hpp) - the one Ledger, not a second one
    mtl::ledger_route::use(&strata::mem_route::ledger());
    cx_ = std::make_unique<mtl::Context>();
    stream_ = ExpertStream::wanted(f_, *cx_);
    if (stream_) {
        // the model does not fit: the dense weights are read into memory below, the experts stream from the SSD
        st_ = std::make_unique<ExpertStream>();
        if (!st_->open(f_, err)) return false;
    } else {
        {   // read ahead the weights, not the n-gram table: in a Gyro file it is 28.8 GB in the middle of the one file, read by the host from
            // the SSD a few rows at a time (src/ngram/ple_reader.cpp), and must not fill the page cache
            const ModelTensor* ple = f_.find("per_layer_token_embd.weight");
            if (ple == nullptr) {
                madvise(f_.map, f_.map_bytes, MADV_WILLNEED);
            } else {
                const size_t page = 16384;
                const size_t lo = (size_t) ple->offset / page * page, hi = ((size_t) (ple->offset + ple->bytes) + page - 1) / page * page;
                if (lo > 0) madvise(f_.map, lo, MADV_WILLNEED);
                if (hi < f_.map_bytes) madvise((uint8_t*) f_.map + hi, f_.map_bytes - hi, MADV_WILLNEED);
            }
        }
        // the chunks of a model bigger than one Metal buffer overlap by the largest range bound at one offset: a tensor,
        // or a layer's routed experts (gate, up and down, bound together at the first of them: moe_rebase)
        size_t span = 0;
        // (not the n-gram table: the host reads it from the SSD, the GPU never binds it - in a Gyro file it is 28.8 GB of the one file)
        for (const auto& kv : f_.tensors)
            if (kv.first != "per_layer_token_embd.weight") span = std::max<size_t>(span, kv.second.bytes);
        for (int l = 0; l <= NL; ++l) {   // (blk.<NL>: an in-file MTP block's experts, bound as one range by the drafter)
            const std::string b = "blk." + std::to_string(l) + ".";
            const ModelTensor *g = f_.find(b + "ffn_gate_exps.weight"), *u = f_.find(b + "ffn_up_exps.weight"),
                               *d = f_.find(b + "ffn_down_exps.weight");
            if (!g || !u || !d) continue;
            const uint64_t lo = std::min({g->offset, u->offset, d->offset});
            const uint64_t hi = std::max({g->offset + g->bytes, u->offset + u->bytes, d->offset + d->bytes});
            span = std::max<size_t>(span, hi - lo);
        }
        W_ = cx_->wrap(f_.map, f_.map_bytes, span, saguaro::mem::Owner::weights);
        if (W_.handle == nullptr) { err = "metal window: cannot wrap " + shard1 + " as a Metal buffer"; return false; }
    }
    n_vocab_ = (int64_t) T("output.weight").shape[1];
    if (const ModelTensor* e0 = f_.find("blk.0.ffn_gate_exps.weight")) gyro_dense_ = e0->type >= 144;
    lib_ = kcompile({"quant.metal", "units.metal", "moe.metal", "gemv.metal", "router.metal", "gr.metal", "gr2.metal",
                         "glue.metal"});
    rcounter_ = cx_->alloc(16);
    lgdn_ = kcompile({"gdn.metal"}, "#define NO_GGML_COMMON 1\n");
    lqsa_ = kcompile({"qsa.metal", "qsa2.metal"}, "#define NO_GGML_COMMON 1\n");
    lsmp_ = kcompile({"sample.metal"}, "#define NO_GGML_COMMON 1\n");
    lple_ = kcompile({strata_metal::resource("SAGUARO_METAL_ENGINE_KERNELS", "engine-msl", SAGUARO_METAL_ENGINE_KERNELS_DEFAULT) + "/ple.metal"}, "#define NO_GGML_COMMON 1\n");

    const int MAXC_ = (int) std::max<int64_t>(4096, (max_cells + 64) / 4 * 4 + 64);
    max_cells_ = MAXC_;
    shared_cap_ = std::min<int64_t>(MAXC_, kKvFirst);
    const int MAXC = (int) shared_cap_, MB = MAXC / 4 + 2;   // (the buffers below: the first capacity)
    auto A = [&](size_t bytes) { return cx_->alloc(bytes); };
    R_ = A(4 * MAXT * HC * N); bo_ = A(4 * MAXT * N); inj_[0] = A(4 * MAXT * HC); inj_[1] = A(4 * MAXT * HC);
    xn_ = A(4 * MAXT * HC * N); lo_ = A(4 * MAXT * LR); qkv_ = A(4 * MAXT * CCH); z_ = A(4 * MAXT * ZV);
    al_ = A(4 * MAXT * HV); be_ = A(4 * MAXT * HV); yg_ = A(4 * MAXT * ZV); logits_ = A(4 * MAXT * NEXP);
    ids_ = A(4 * MAXT * TOPK); wts_ = A(4 * MAXT * TOPK); plan_ = A(4 * P_INTS); h_ = A(4 * MAXT * TOPK * NFF);
    ye_ = A(4 * MAXT * TOPK * N); gsh_ = A(4 * MAXT * NFF); ush_ = A(4 * MAXT * NFF); ysh_ = A(4 * MAXT * N);
    sg_ = A(4 * MAXT * 4); qfull_ = A(4 * MAXT * QG); kcur_ = A(4 * MAXT * 512); vcur_ = A(4 * MAXT * 512);
    iqr_ = A(4 * MAXT * 512); ikr_ = A(4 * MAXT * 128); qcur_ = A(4 * MAXT * QW); qidx_ = A(4 * MAXT * 4 * 128);
    scores_ = cx_->alloc_lazy(4 * (size_t) MAXT * MB); qids_ = A(4 * MAXT * 2051); part_ = A(4 * (size_t) MAXT * 65 * NQH * 258);
    cs_ = cx_->alloc_lazy(8 * (size_t) (MAXC + 16) * 32); lm_ = A(4 * (size_t) MAXT * n_vocab_); apv_ = A(4 * MAXT * 120);
    api_ = A(4 * MAXT * 120); tokout_ = A(4 * MAXT); emb_ = A(4 * MAXT * N); pkey_ = A(4 * MAXT * HCD);
    pval_ = A(4 * MAXT * N);
    // the GDN layers' window inputs, kept per layer so commit() can fold the accepted prefix into the state
    qkvL_ = A(4 * (size_t) NGDN * MAXT * CCH); alL_ = A(4 * (size_t) NGDN * MAXT * HV); beL_ = A(4 * (size_t) NGDN * MAXT * HV);
    zL_ = A(4 * (size_t) NGDN * MAXT * ZV); ydump_ = A(4 * MAXT * ZV);
    keyn_ = A(4 * MAXT * HCD); qn_ = A(4 * MAXT * HCD); gated_ = A(4 * MAXT * HCD); normW_ = A(4 * MAXT * HCD);
    mrope_ = cx_->alloc_lazy(12 * (size_t) (MAXC + 16));
    mropeb_ = A(kMropebRow * MAXT);
    auto act = [&](int n) { Act a; a.n = n; a.b = A(4 * ((size_t) 4 * MAXT * n + (size_t) MAXT * n / 16)); return a; };
    XA_ = act(N); XF_ = act(N); XY_ = act(ZV); XQ_ = act(QW); XH_ = act(NFF); XE_ = act(N);
    {   // Gyro (native_experts.txt v5 + hadamard.txt): the rotation's signs and the rotated gate/up input
        const auto& hs = strata::kernels::cpu::hadamard_spec();
        had_on_ = hs.any();
        if (had_on_) {
            had_block_ = hs.block;
            if (had_block_ != 128) {
                err = "metal window: the pack's Hadamard block is " + std::to_string(had_block_) + "; the Metal rotation takes 128";
                return false;
            }
            XR_ = A(4 * MAXT * N);
            auto upload = [&](int w, mtl::Buffer& b) {
                if (const float* sg = strata::kernels::cpu::hadamard_signs(w)) {
                    b = A(4 * (size_t) w);
                    std::memcpy(b.ptr, sg, 4 * (size_t) w);
                }
            };
            upload(N, hsx_);
            upload(NFF, hsh_);
            std::fprintf(stderr, "strata metal: Hadamard-folded experts (block %d): the gate/up and down inputs are rotated on the GPU\n",
                         had_block_);
        }
    }
    // RoPE: cos/sin [pos][32] for the first 64 dims, NEOX pairs (i, i + 32), in double as build_rope_table
    rope_base_ = f_.meta_num.count("qwen4exp.rope.freq_base") ? f_.meta_num["qwen4exp.rope.freq_base"] : 1e7;
    rope_fill(0, MAXC + 16);
    for (int t = 0; t < MAXT; ++t)
        for (int c = 0; c < 2051; ++c) qids_.as<int>()[t * 2051 + c] = c;
    slots_.clear();
    s_ = slot_alloc(&ss);
    // ---- the HC read in Q8_0 (the owner's default on Metal, as SAGUARO_HC_Q8 on gfx12): a file's BF16 down / up / inject
    // matrices (Qwen3.8-Flash-Next's) quantized once at load (ggml's q8_0 rule); Qwen4-35B-A3B's are Q8_0 in the file, read as they are
    {
        const char* e = std::getenv("SAGUARO_HC_Q8");
        hc_q8_ = !(e && std::string(e) == "0");
    }
    {
        const double tq = now_ms();
        size_t tot = 0;
        std::vector<std::string> names;
        for (const auto& kv : f_.tensors) {
            const ModelTensor& x = kv.second;
            // BF16 (when the Q8_0 read is on) and, whatever the setting, the Gyro file's Q6_K / IQ4_NL ones: the decode window's
            // hyper-connection kernels read BF16 or Q8_0 only
            const bool conv = (x.type == ref::BF16 && hc_q8_) || x.type == ref::Q6_K || x.type == ref::IQ4_NL;
            if (!conv || x.name.find("hc_") == std::string::npos || x.name.find("_norm") != std::string::npos) continue;
            uint64_t ne = 1;
            for (uint64_t d : x.shape) ne *= d;
            q8off_[x.name] = tot;
            names.push_back(x.name);
            tot += ne / 32 * 34;
        }
        Q8_ = cx_->alloc((tot + 4095) / 4096 * 4096 + 4096, saguaro::mem::Owner::weights);   // + a page: a file with Q8_0 HC already has no copies
        std::vector<std::thread> th;
        const unsigned nth = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        for (unsigned k = 0; k < nth; ++k)
            th.emplace_back([&, k] {
                std::vector<float> tmp;
                std::vector<uint8_t> raw;
                for (size_t i = k; i < names.size(); i += nth) {
                    const ModelTensor& x = *f_.find(names[i]);
                    uint64_t ne = 1;
                    for (uint64_t d : x.shape) ne *= d;
                    tmp.resize(ne);
                    const uint8_t* src = (const uint8_t*) f_.map + x.offset;
                    if (stream_) {   // F_NOCACHE reads: the page cache is kept for the arena
                        raw.resize(x.bytes);
                        if (!st_->read(raw.data(), x.bytes, x.offset)) { std::fprintf(stderr, "strata metal: read failed\n"); std::exit(6); }
                        src = raw.data();
                    }
                    ref::dequant(x.type, src, tmp.data(), ne);
                    // a Q6_K / IQ4_NL matrix (Gyro) goes through BF16 first: the form the pack gives the CUDA engine
                    // (tools/iq_pack.py --compat-bf16), so the Q8_0 copy below is made from the same numbers
                    if (x.type != ref::BF16)
                        for (uint64_t i = 0; i < ne; ++i) tmp[i] = ref::bf16_to_f32(ref::f32_to_bf16(tmp[i]));
                    ref::quantize_q8_0(tmp.data(), ne, Q8_.as<uint8_t>() + q8off_[names[i]]);
                }
            });
        for (auto& x : th) x.join();
        std::fprintf(stderr, "strata metal: HC read in Q8_0 (SAGUARO_HC_Q8=0: BF16): %zu matrices, %.0f MB, made in %.0f ms\n",
                     names.size(), tot / 1e6, now_ms() - tq);
    }
    if (stream_) {
        std::vector<std::string> skip;   // the BF16 originals of the Q8_0 HC copies are not read again
        if (hc_q8_)
            for (const auto& kv : q8off_) skip.push_back(kv.first);
        if (!st_->load_dense(f_, *cx_, skip, W_, err)) return false;
        const char* e = std::getenv("SAGUARO_METAL_PREFETCH");
        st_pred_ = !(e && std::atoi(e) <= 0);
        if (st_pred_) predL_ = A(4 * (size_t) NL * MAXT * NEXP);
        if (st_pred_ && st_->ahead2() > 0) predL2_ = A(4 * (size_t) NL * MAXT * NEXP);
    }
    ple_on_ = ss.ple.ready() && f_.find("blk.1.ple_key.weight") != nullptr;
    if (ple_on_ && T("blk.1.ple_conv1d.weight").type == ref::F32) {
        const ModelTensor& k = T("blk.1.ple_conv1d.weight");
        const size_t ne = k.bytes / 4;
        plekw_ = cx_->alloc((ne * 2 + 4095) / 4096 * 4096, saguaro::mem::Owner::weights);
        const float* src = (const float*) ((const uint8_t*) W_.ptr + k.offset);
        uint16_t* dst = plekw_.as<uint16_t>();
        for (size_t i = 0; i < ne; ++i) dst[i] = ref::f32_to_f16(src[i]);
        plekw_own_ = true;
    }
    ple_hist_.assign((size_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM, 0.0f);
    last_norm_.assign((size_t) MAXT * strata::kernels::NG_HC_DIM, 0.0f);
    std::fprintf(stderr, "strata metal: decode window on %s: %s %s (%.1f GB), %d cells, PLE %s, ready in %.0f ms\n",
                 cx_->device_name().c_str(), shard1.c_str(), stream_ ? "streamed from the SSD (experts)" : "wrapped",
                 f_.file_bytes / 1e9, MAXC, ple_on_ ? "on" : "OFF", now_ms() - t0);
    return true;
}

void Window::gemv(std::vector<mtl::Dispatch>& ds, const ModelTensor& t, const Act& x, const mtl::Buffer& y,
                  size_t y_stride, int ntok, size_t y_off, const mtl::Buffer* wb) {
    const int n_in = (int) t.shape[0], n_out = t.shape.size() > 1 ? (int) t.shape[1] : 1;
    const int ty = t.type;
    int L = 16, Rr = 1, S = 4, K = 1;
    if (n_in >= ZV) { L = 32; Rr = 1; S = 8; K = 2; }
    else if (n_in == NFF) { L = 8; Rr = 1; S = 4; K = 1; }
    else if (n_out <= NFF || ty == ref::Q2_0 || ty == ref::BF16) { L = 32; Rr = 1; S = 4; K = 1; }
    static const bool gyro_tiles = !(std::getenv("SAGUARO_METAL_GYRO_TILES") && std::string(std::getenv("SAGUARO_METAL_GYRO_TILES")) == "0");   // off: the A/B arm
    if (gyro_dense_ && gyro_tiles && ntok >= 2) {
        // Gyro's dense weights are Q5_K / Q6_K / Q8_0 (3.6 GB a token).  gemv_parity --one on the M4, 2 tokens: Q5_K 2560->10240
        // 261 us with 16,1,4,1 against 210 with 2,1,4,1 (-20%), 2560->6144 158 -> 129, 6144->2560 162 -> 139, 2560->12288
        // 313 -> 247, and the shared down Q8_0 640->2560 36 -> 19 us with 4,2,4,1.  (The tile changes the order of the lane sums.)
        if (ty == ref::Q5_K && n_in == 2560 && n_out >= 6144) { L = 2; Rr = 1; S = 4; K = 1; }
        else if (ty == ref::Q5_K && n_in == 6144) { L = 2; Rr = 1; S = 4; K = 1; }
        else if (ty == ref::Q8_0 && n_in == 640) { L = 4; Rr = 2; S = 4; K = 1; }
    }
    {
        // windows of several tokens: NR rows a lane share each x load (the window's cost is its x traffic).  The sums
        // run in the same order for any NR, so the answers do not change.  SAGUARO_METAL_GEMV_NR (1, 2): the tile.
        static const int nr_env = [] { const char* e = std::getenv("SAGUARO_METAL_GEMV_NR"); return e ? std::atoi(e) : 1; }();
        if (ntok > 1 && nr_env == 2 && n_out >= 2048) {
            if (S == 8 && K == 2) { S = 4; K = 2; }
            if (S == 8 && K == 1) S = 4;
            if (K == 1 || (L == 32 && K == 2)) Rr = 2;
        }
    }
    const std::string fn = "gemv_" + std::to_string(ty) + "_" + std::to_string(L) + "_" + std::to_string(Rr) + "_" +
                           std::to_string(S) + "_" + std::to_string(K);
    const mtl::Pipeline* p = P(lib_, fn, mtl::Constants().i(0, ntok), fn + "#" + std::to_string(ntok));
    GemvArgs a{(uint32_t) n_in, (uint32_t) n_out, (uint32_t) ntok, (uint32_t) ref::row_bytes(t.type, n_in), (uint32_t) n_in,
               (uint32_t) y_stride};
    mtl::Dispatch d;
    d.p = p;
    d.args = {mtl::Arg::B(wb ? *wb : W_, t.offset), mtl::Arg::B(x.b, x.plane_bytes() * xkind(ty)),
              mtl::Arg::B(x.b, x.plane_bytes() * 4), mtl::Arg::B(y, y_off), mtl::Arg::V(a)};
    const int rpt = (S / K) * (32 / L) * Rr;
    d.grid[0] = (n_out + rpt - 1) / rpt;
    d.tg[0] = S * 32;
    push(ds, d);
}

void Window::xprep(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& x, const Act& out, int n) {
    mtl::Dispatch d;
    d.p = P(lib_, "xprep", {}, "xprep");
    const uint32_t nn = n, nt = MAXT;
    d.args = {mtl::Arg::B(x), mtl::Arg::B(out.b), mtl::Arg::V(nn), mtl::Arg::V(nt)};
    d.tg[0] = 256;
    d.grid[0] = (n / 16 * MAXT + 255) / 256;
    push(ds, d);
}

// the hyper-connection read (gr.metal, 3 dispatches): the previous sublayer's write folded in when `apply`
void Window::gr_read(std::vector<mtl::Dispatch>& ds, const std::string& pre, bool apply, const Act& out, bool final_,
                     int ntok) {
    const ModelTensor& tn = T(pre + "_norm.weight");
    const ModelTensor& tdn = T(pre + "_down.weight");
    const ModelTensor& tup = T(pre + "_up.weight");
    const ModelTensor& tin = final_ ? tdn : T(pre + "_inject.weight");
    GrArgs a{N, HC, LR, (uint32_t) ntok, apply ? 1u : 0u, eps_};
    mtl::Dispatch d1;
    d1.p = P(lib_, "gr_norm", {}, "gr_norm");
    d1.args = {mtl::Arg::B(R_), mtl::Arg::B(bo_), mtl::Arg::B(inj_[cur_inj_]), mtl::Arg::B(W_, tn.offset), mtl::Arg::B(xn_),
               mtl::Arg::V(a)};
    d1.grid[0] = HC;
    d1.grid[1] = ntok;
    d1.tg[0] = 256;
    push(ds, d1);
    // each matrix: its load-time Q8_0 copy (q8off_), else the file's own tensor (Unsloth's are Q8_0 already, their
    // inject rows F32)
    auto src = [&](const ModelTensor& t) -> std::pair<const mtl::Buffer*, size_t> {
        auto it = q8off_.find(t.name);
        return it != q8off_.end() ? std::make_pair(&Q8_, it->second) : std::make_pair(&W_, (size_t) t.offset);
    };
    auto is_q8 = [&](const ModelTensor& t) { return q8off_.count(t.name) || t.type == ref::Q8_0; };
    const auto [bd, od] = src(tdn);
    const auto [bi, oi] = src(tin);
    const auto [bu, ou] = src(tup);
    const bool q8 = is_q8(tdn) && is_q8(tup);
    const bool injf = q8 && !final_ && !q8off_.count(tin.name) && tin.type == ref::F32;
    mtl::Dispatch d2;
    const char* dn = injf ? "gr_down_q8f_8_8" : q8 ? "gr_down_q8_8_8" : "gr_down_8_8";
    d2.p = P(lib_, dn, mtl::Constants().i(1, ntok), std::string(dn) + "#" + std::to_string(ntok));
    d2.args = {mtl::Arg::B(*bd, od), mtl::Arg::B(*bi, oi), mtl::Arg::B(xn_), mtl::Arg::B(lo_),
               mtl::Arg::B(inj_[1 - cur_inj_]), mtl::Arg::V(a)};
    d2.grid[0] = LR + HC;
    d2.tg[0] = 256;
    push(ds, d2);
    mtl::Dispatch d3;
    const char* up = q8 ? "gr_up_q8" : "gr_up";
    d3.p = P(lib_, up, mtl::Constants().i(1, ntok), std::string(up) + "#" + std::to_string(ntok));
    GrArgs au = a;
    au.n_tok = MAXT;   // the plane stride of the prepared activation
    d3.args = {mtl::Arg::B(*bu, ou), mtl::Arg::B(lo_), mtl::Arg::B(xn_), mtl::Arg::B(out.b), mtl::Arg::V(au)};
    d3.grid[0] = N / 16;
    d3.tg[0] = 256;
    push(ds, d3);
    cur_inj_ = 1 - cur_inj_;
}

namespace {
struct HadArgs { uint32_t width, x_stride, y_stride; float scale; uint32_t has_signs, pad; };   // quant.metal
}
// y = H (s * x) per block of 128 values of `rows` rows of `width` (x_off / y_off: byte offsets; f16: half rows, no signs)
void Window::had_rows(std::vector<mtl::Dispatch>& ds, int lib, const std::string& pfx, const mtl::Buffer& x, size_t x_off,
                      const mtl::Buffer& y, size_t y_off, int rows, int width, const mtl::Buffer* signs, bool f16) {
    HadArgs a{(uint32_t) width, (uint32_t) width, (uint32_t) width, 1.0f / std::sqrt((float) had_block_), signs ? 1u : 0u, 0u};
    const char* fn = f16 ? "had128_f16" : "had128_f32";
    mtl::Dispatch d;
    d.p = P(lib, fn, {}, pfx + fn);
    d.args = {mtl::Arg::B(x, x_off), mtl::Arg::B(y, y_off), mtl::Arg::B(signs ? *signs : x), mtl::Arg::V(a)};
    d.grid[0] = width / 128;
    d.grid[1] = rows;
    d.tg[0] = 128;
    push(ds, d);
}

void Window::had_rows_ind(std::vector<mtl::Dispatch>& ds, int lib, const std::string& pfx, const mtl::Buffer& h,
                          const mtl::Buffer& meta) {
    HadArgs a{(uint32_t) NFF, (uint32_t) NFF, (uint32_t) NFF, 1.0f / std::sqrt((float) had_block_), hsh_.handle ? 1u : 0u, 0u};
    mtl::Dispatch d;
    d.p = P(lib, "had128_f16_rows", {}, pfx + "had128_f16_rows");
    d.args = {mtl::Arg::B(h), mtl::Arg::B(h), mtl::Arg::B(hsh_.handle ? hsh_ : h), mtl::Arg::V(a)};
    d.tg[0] = 128;
    d.indirect = &meta;
    d.ind_off = 8 * 4;   // (rows, 1, 1): the padded rows of the tiles
    push(ds, d);
}

void Window::layer(std::vector<mtl::Dispatch>& ds, int l, int ntok, int64_t pos0) {
    layer_g(ds, l, ntok, {Grp{s_, 0, ntok, pos0}});
}

void Window::layer_g(std::vector<mtl::Dispatch>& ds, int l, int ntok, const std::vector<Grp>& gs) {
    const std::string b = "blk." + std::to_string(l) + ".";
    // the fused GDN output (prepared planes) and the merge's planes take rows from 0: a batch window's groups write
    // plain rows at their offsets and one xprep prepares them all
    const bool one = gs.size() == 1 && gs[0].row0 == 0;
    // ---- the mixer: layer 1's read after the PLE is not applied again (its pending write was applied before it)
    gr_read(ds, b + "hc_attn", l > 0 && !(l == 1 && ple_on_), XA_, false, ntok);
    if (l % 4 != 3) {
        const int gi = l - l / 4;
        // a one-token window commits in the step; a longer one leaves the state and commit() folds the kept prefix
        // from the inputs kept per layer (qkvL_ ...)
        const bool self_commit = ntok == 1;
        const uint32_t cm = self_commit ? 1u : !partial_ ? 0u : win_head_ ? (0x100u | 1u) : 1u;
        const size_t o_qkv = (size_t) gi * MAXT * CCH * 4, o_ab = (size_t) gi * MAXT * HV * 4, o_z = (size_t) gi * MAXT * ZV * 4;
        gemv(ds, T(b + "attn_qkv.weight"), XA_, qkvL_, CCH, ntok, o_qkv);
        nb_ = true;
        gemv(ds, T(b + "attn_gate.weight"), XA_, zL_, ZV, ntok, o_z);
        nb_ = true;
        gemv(ds, T(b + "ssm_alpha.weight"), XA_, alL_, HV, ntok, o_ab);
        nb_ = true;
        gemv(ds, T(b + "ssm_beta.weight"), XA_, beL_, HV, ntok, o_ab);
        const bool fz = fuse_ && one;
        for (size_t k = 0; k < gs.size(); ++k) {
            const Grp& G = gs[k];
            const uint32_t cmk = gs.size() == 1 ? cm : G.n == 1 ? 1u : !partial_ ? 0u : win_head_ ? (0x100u | 1u) : 1u;
            GdnArgs a{geo::kHK, HV, CCH, cmk, eps_, fz ? (uint32_t) (MAXT * ZV) : 0u};
            mtl::Dispatch d;
            d.p = P(lgdn_, "gdn_step", mtl::Constants().i(2, G.n), "gdn_step#" + std::to_string(G.n));
            const int hp = G.s->hp;
            const size_t r = (size_t) G.row0;
            d.args = {mtl::Arg::B(G.s->gst[(size_t) gi]), mtl::Arg::B(G.s->ghist[hp][(size_t) gi]), mtl::Arg::B(qkvL_, o_qkv + r * CCH * 4),
                      mtl::Arg::B(alL_, o_ab + r * HV * 4), mtl::Arg::B(beL_, o_ab + r * HV * 4), mtl::Arg::B(zL_, o_z + r * ZV * 4),
                      mtl::Arg::B(W_, T(b + "ssm_conv1d.weight").offset),
                      mtl::Arg::B(W_, T(b + "ssm_dt.bias").offset), mtl::Arg::B(W_, T(b + "ssm_a").offset),
                      mtl::Arg::B(W_, T(b + "ssm_norm.weight").offset), fz ? mtl::Arg::B(XY_.b) : mtl::Arg::B(yg_, r * ZV * 4),
                      mtl::Arg::V(a), mtl::Arg::B(G.s->ghist[1 - hp][(size_t) gi])};
            d.grid[0] = HV;
            d.tg[0] = 512;
            if (k > 0) nb_ = true;   // (the groups' slots and rows are their own: beside each other)
            push(ds, d);
        }
        (void) self_commit;   // the history ping-pong turns after the window (run) or at commit
        if (!fz) xprep(ds, yg_, XY_, ZV);
        gemv(ds, T(b + "ssm_out.weight"), XY_, bo_, N, ntok);
    } else {
        const int qi = l / 4;
        gemv(ds, T(b + "attn_q.weight"), XA_, qfull_, QG, ntok);
        nb_ = true;
        gemv(ds, T(b + "attn_k.weight"), XA_, kcur_, 512, ntok);
        nb_ = true;
        gemv(ds, T(b + "attn_v.weight"), XA_, vcur_, 512, ntok);
        nb_ = true;
        gemv(ds, T(b + "indexer.q_proj.weight"), XA_, iqr_, 512, ntok);
        nb_ = true;
        gemv(ds, T(b + "indexer.k_proj.weight"), XA_, ikr_, 128, ntok);
        const size_t SB = (size_t) shared_cap_ / 4 + 2;   // (a group's score rows: its own stretch of the scratch)
        for (size_t k = 0; k < gs.size(); ++k) {
        const Grp& G = gs[k];
        const size_t r = (size_t) G.row0;
        const int64_t pos0 = G.pos0;
        const int gn = G.n;
        auto rec = [&](int kind) {
            if (rec_) rec_->push_back({(int) ds.size() - 1, kind});
            if (recg_) recg_->push_back((int) k);
        };
        const bool own = G.bix >= 0;   // (a batch window's group: its own positions)
        QsaArgs a{(uint32_t) pos0, 0, (uint32_t) G.s->cap, (uint32_t) gn, eps_, 0, own ? (uint32_t) pos0 & ~3u : 0u, gn > 1 ? 1u : 0u};
        mtl::Dispatch d;
        d.p = P(lqsa_, "qsa_prep", qsa_c(), qsa_k());
        d.args = {mtl::Arg::B(qfull_, r * QG * 4), mtl::Arg::B(kcur_, r * 512 * 4), mtl::Arg::B(vcur_, r * 512 * 4),
                  mtl::Arg::B(iqr_, r * 512 * 4), mtl::Arg::B(ikr_, r * 128 * 4),
                  mtl::Arg::B(W_, T(b + "attn_q_norm.weight").offset), mtl::Arg::B(W_, T(b + "attn_k_norm.weight").offset),
                  mtl::Arg::B(W_, T(b + "indexer.q_norm.weight").offset), mtl::Arg::B(W_, T(b + "indexer.k_norm.weight").offset),
                  mtl::Arg::B(cs_), mtl::Arg::B(qcur_, r * QW * 4), mtl::Arg::B(qidx_, r * 512 * 4), mtl::Arg::B(G.s->kq[(size_t) qi]),
                  mtl::Arg::B(G.s->vq[(size_t) qi]), mtl::Arg::B(G.s->ksc[(size_t) qi]), mtl::Arg::B(G.s->vsc[(size_t) qi]),
                  mtl::Arg::B(G.s->tail[(size_t) qi]), mtl::Arg::B(G.s->dead[(size_t) qi]), mtl::Arg::B(G.s->pooled[(size_t) qi]),
                  mtl::Arg::V(a), own ? mtl::Arg::B(mropeb_, r * kMropebRow) : mtl::Arg::B(mrope_)};
        d.grid[0] = qprep();
        d.grid[1] = gn;
        d.tg[0] = 256;
        if (k > 0) nb_ = true;   // (beside the other groups' chains: their own slots and rows)
        push(ds, d);
        rec(0);
        mtl::Dispatch sc;
        sc.p = P(lqsa_, "qsa_score", {}, "qsa_score");
        sc.args = {mtl::Arg::B(qidx_, r * 512 * 4), mtl::Arg::B(G.s->pooled[(size_t) qi]), mtl::Arg::B(G.s->dead[(size_t) qi]),
                   mtl::Arg::B(scores_, r * SB * 4), mtl::Arg::V(a)};
        sc.grid[0] = (uint32_t) (((pos0 + gn) / 4 + 1 + 7) / 8);
        sc.grid[1] = gn;
        sc.tg[0] = 256;
        const bool sel = !(fuse_ && pos0 + gn <= 2051);
        if (sel) {
            push(ds, sc);
            rec(2);
        }
        mtl::Dispatch tk;
        tk.p = P(lqsa_, "qsa_topk2", {}, "qsa_topk");
        tk.args = {mtl::Arg::B(scores_, r * SB * 4), mtl::Arg::B(qids_, r * 2051 * 4), mtl::Arg::V(a)};
        tk.grid[0] = gn;
        tk.tg[0] = 1024;
        if (sel) {
            push(ds, tk);
            rec(0);
        }
        mtl::Dispatch at;
        at.p = P(lqsa_, "qsa_attn", {}, "qsa_attn");
        const size_t pr = (size_t) 65 * NQH * 258 * 4;   // (a row's attention partials: part_'s row stride)
        at.args = {mtl::Arg::B(qcur_, r * QW * 4), mtl::Arg::B(G.s->kq[(size_t) qi]), mtl::Arg::B(G.s->vq[(size_t) qi]),
                   mtl::Arg::B(G.s->ksc[(size_t) qi]), mtl::Arg::B(G.s->vsc[(size_t) qi]), mtl::Arg::B(qids_, r * 2051 * 4),
                   mtl::Arg::B(part_, r * pr), mtl::Arg::V(a)};
        at.grid[0] = 33;
        at.grid[1] = 2;
        at.grid[2] = gn;
        at.tg[0] = 256;
        push(ds, at);
        rec(0);
        mtl::Dispatch m;
        m.p = P(lqsa_, "qsa_merge", {}, "qsa_merge");
        QsaArgs am = a;
        am.n_tok = MAXT;   // the plane stride
        am.row0 = (uint32_t) r;
        m.args = {mtl::Arg::B(part_, r * pr), mtl::Arg::B(qfull_, r * QG * 4), mtl::Arg::B(XQ_.b), mtl::Arg::V(am)};
        m.grid[0] = NQH;
        m.grid[1] = gn;
        m.tg[0] = 256;
        push(ds, m);
        rec(1);
        }
        nb_ = false;
        gemv(ds, T(b + "attn_output.weight"), XQ_, bo_, N, ntok);
    }
    // ---- the MoE
    gr_read(ds, b + "hc_ffn", true, XF_, false, ntok);
    const ModelTensor& trt = T(b + "ffn_gate_inp.weight");
    const bool rf = routef_ && (trt.type == ref::BF16 || trt.type == ref::F32);
    if (!rf) {
        gemv(ds, trt, XF_, logits_, NEXP, ntok);
        nb_ = true;
    }
    if (stream_ && st_pred_ && l + 1 < NL) {   // the next layer's routing guessed from this layer's FFN input
        nb_ = !rf;   // beside the router GEMV; with router_route it is the first reader of XF_ here: a barrier
        gemv(ds, T("blk." + std::to_string(l + 1) + ".ffn_gate_inp.weight"), XF_, predL_, NEXP, ntok,
             (size_t) l * MAXT * NEXP * 4);
        if (predL2_.ptr && l + 2 < NL) {
            nb_ = true;
            gemv(ds, T("blk." + std::to_string(l + 2) + ".ffn_gate_inp.weight"), XF_, predL2_, NEXP, ntok,
                 (size_t) l * MAXT * NEXP * 4);
        }
        nb_ = true;
    }
    gemv(ds, T(b + "ffn_gate_shexp.weight"), XF_, gsh_, NFF, ntok);
    nb_ = true;
    gemv(ds, T(b + "ffn_up_shexp.weight"), XF_, ush_, NFF, ntok);
    nb_ = true;
    gemv(ds, T(b + "ffn_gate_inp_shexp.weight"), XF_, sg_, 1, ntok);
    {
        MoeArgs a{};
        const ModelTensor &tg_ = T(b + "ffn_gate_exps.weight"), &tu = T(b + "ffn_up_exps.weight"),
                           &td = T(b + "ffn_down_exps.weight");
        a.gate_off = tg_.offset;
        a.up_off = tu.offset;
        a.down_off = td.offset;
        if (stream_) {   // offsets inside the expert's arena slot
            a.gate_off = 0;
            a.up_off = st_->up_in_slot(l);
            a.down_off = st_->down_in_slot(l);
        }
        const size_t ebase = moe_rebase(a.gate_off, a.up_off, a.down_off);
        a.gu_row = (uint32_t) ref::row_bytes(tg_.type, N);
        a.d_row = (uint32_t) ref::row_bytes(td.type, NFF);
        a.gu_stride = (uint64_t) a.gu_row * NFF;
        a.d_stride = (uint64_t) a.d_row * N;
        a.n_embd = N;
        a.n_ff = NFF;
        a.n_tok = ntok;
        a.topk = TOPK;
        a.n_expert = NEXP;
        const bool dq2 = td.type == ref::Q2_0;
        // the trellis gate/up: 16 lanes a row, 2 rows a lane (expert_parity --bench --sweep, M4, TQK6, 10 experts: 166.6 us a layer
        // against 174.5 for 32,2,4 and 196.8 for 32,1,4; also the fastest at 2 and 3 tokens)
        const bool tq_ = tg_.type >= 144;
        const int gl = tq_ ? 16 : 32, gr = tq_ ? 2 : 1, gs = 4, ds_ = 4;
        // the down tile: Q2_0 8,1; else 4,2 - but on the M4 (no M5 layout) Q5_1 4,1 and Q8_0 8,1 (4,2 spills there:
        // 24-36 GB/s, mac-kern 513fc615)
        const bool m4 = !m5_layout();
        const int dl = dq2 || (m4 && td.type == ref::Q8_0) ? 8 : 4,
                  dr = dq2 || (m4 && (td.type == ref::Q8_0 || td.type == ref::Q5_1)) ? 1 : 2;
        a.gx_gu = NFF / (gs * (32 / gl) * gr);
        a.gx_dn = N / (ds_ * (32 / dl) * dr);
        mtl::Dispatch r;
        if (rf) {
            // the router GEMV + moe_route (bitwise both), beside the shared expert's GEMVs
            r.p = P(lib_, "router_route_" + std::to_string(trt.type), mtl::Constants().i(0, ntok), "router_route_" + std::to_string(trt.type) + "#" + std::to_string(ntok));
            GemvArgs ga{(uint32_t) N, NEXP, (uint32_t) ntok, (uint32_t) ref::row_bytes(trt.type, N), (uint32_t) N, NEXP};
            r.args = {mtl::Arg::B(W_, trt.offset), mtl::Arg::B(XF_.b, 0), mtl::Arg::B(XF_.b, XF_.plane_bytes() * 4),
                      mtl::Arg::B(logits_), mtl::Arg::V(ga), mtl::Arg::B(ids_), mtl::Arg::B(wts_), mtl::Arg::B(plan_),
                      mtl::Arg::V(a), mtl::Arg::B(rcounter_)};
            r.grid[0] = 32;       // 32 groups of NEXP / 32 rows, a simdgroup a row
            r.tg[0] = NEXP;
            nb_ = true;
        } else {
            r.p = P(lib_, "moe_route", {}, "moe_route");
            r.args = {mtl::Arg::B(logits_), mtl::Arg::B(ids_), mtl::Arg::B(wts_), mtl::Arg::B(plan_), mtl::Arg::V(a)};
            r.tg[0] = NEXP;
        }
        push(ds, r);
        {
            GlueArgs ga{NFF, MAXT, N, TOPK};
            mtl::Dispatch d;
            d.p = P(lib_, "swiglu_prep", {}, "swiglu_prep");
            d.args = {mtl::Arg::B(gsh_), mtl::Arg::B(ush_), mtl::Arg::B(XH_.b), mtl::Arg::V(ga)};
            d.grid[0] = NFF / 16;
            d.grid[1] = ntok;
            d.tg[0] = 16;
            nb_ = !rf;   // with router_route the shared GEMVs are not behind a barrier yet: this one waits for them
            push(ds, d);
        }
        const std::string gun = "moe_gu_" + std::to_string(tg_.type) + "_" + std::to_string(gl) + "_" + std::to_string(gr) +
                                "_" + std::to_string(gs);
        const std::string dnn = "moe_down_" + std::to_string(dq2 ? 142 : td.type) + "_" + std::to_string(dl) + "_" +
                                std::to_string(dr) + "_" + std::to_string(ds_);
        mtl::Dispatch g;
        const mtl::Buffer& EW = stream_ ? st_->chunk(0) : W_;
        // function constant 23 (QUANT_CTAB): the i-quant grids from constant memory, no threadgroup copy (same values)
        const bool ct = metal_ctab();
        mtl::Constants ac = stream_ ? mtl::Constants().b(20, true) : mtl::Constants();
        ac.b(23, ct);
        const std::string ak = std::string(stream_ ? "#arena" : "") + (ct ? "#ct" : "");
        g.p = P(lib_, gun, ac, gun + ak);
        const bool hg = had_gu(l), hd = had_dn(l);
        if (hg) had_rows(ds, lib_, "d:", XF_.b, 0, XR_, 0, ntok, N, hsx_.handle ? &hsx_ : nullptr, false);   // before the host's turn
        g.args = {mtl::Arg::B(EW, ebase), hg ? mtl::Arg::B(XR_) : mtl::Arg::B(XF_.b, XF_.plane_bytes() * xkind(tg_.type)), mtl::Arg::B(h_),
                  mtl::Arg::B(plan_), mtl::Arg::V(a), mtl::Arg::B(XF_.b, XF_.plane_bytes() * 4)};
        if (stream_)
            for (int c = -1; c < 3; ++c)
                g.args.push_back(c < 0 ? mtl::Arg::B(st_->smap(), (size_t) l * NEXP * 4) : mtl::Arg::B(st_->chunk(c + 1)));
        g.tg[0] = 32 * gs;
        g.indirect = &plan_;
        g.ind_off = P_IGU * 4;
        if (cuts_) cuts_->push_back((int) ds.size());   // the host's turn: this layer's experts put in place
        push(ds, g);
        nb_ = true;
        gemv(ds, T(b + "ffn_down_shexp.weight"), XH_, ysh_, N, ntok);
        if (hd) had_rows(ds, lib_, "d:", h_, 0, h_, 0, ntok * TOPK, NFF, hsh_.handle ? &hsh_ : nullptr, false);   // H h, in place
        mtl::Dispatch dd;
        dd.p = P(lib_, dnn, ac, dnn + ak);
        dd.args = {mtl::Arg::B(EW, ebase), mtl::Arg::B(h_), mtl::Arg::B(ye_), mtl::Arg::B(plan_), mtl::Arg::V(a), mtl::Arg::B(h_)};
        if (stream_)
            for (int c = -1; c < 3; ++c)
                dd.args.push_back(c < 0 ? mtl::Arg::B(st_->smap(), (size_t) l * NEXP * 4) : mtl::Arg::B(st_->chunk(c + 1)));
        dd.tg[0] = 32 * ds_;
        dd.indirect = &plan_;
        dd.ind_off = P_IDN * 4;
        push(ds, dd);
    }
    {
        GlueArgs a{N, (uint32_t) ntok, N, TOPK};
        mtl::Dispatch d;
        d.p = P(lib_, "moe_combine_sh", {}, "moe_combine_sh");
        d.args = {mtl::Arg::B(ye_), mtl::Arg::B(plan_), mtl::Arg::B(ysh_), mtl::Arg::B(sg_), mtl::Arg::B(bo_), mtl::Arg::V(a)};
        d.grid[0] = (ntok * N + 255) / 256;
        d.tg[0] = 256;
        push(ds, d);
    }
}

namespace {
float bf16f(uint16_t h) { uint32_t i = (uint32_t) h << 16; float f; std::memcpy(&f, &i, 4); return f; }
// ple.cu's gnorm_kernel: per stream, the squares rounded in f32, summed in double
void gnorm(const float* x, const float* w, float* y, int n_embd, int hc, float eps) {
    for (int c = 0; c < hc; ++c) {
        const float* xc = x + (size_t) c * n_embd;
        double acc = 0.0;
        for (int d = 0; d < n_embd; ++d) { const float sq = xc[d] * xc[d]; acc += (double) sq; }
        const float mean = (float) (acc / (double) n_embd);
        const float scale = 1.0f / std::sqrt(mean + eps);
        for (int d = 0; d < n_embd; ++d) y[(size_t) c * n_embd + d] = xc[d] * scale * w[(size_t) c * n_embd + d];
    }
}
}  // namespace

// The PLE block (ple.hpp) for the window's T rows on the CPU, after layer 0 (its pending write applied to R): R +=
// gated + silu(conv); the normalized rows go to last_norm_ (the history advances at commit).
void Window::ple_cpu(int Tn) {
    using namespace strata::kernels;
    const int hc_dim = NG_HC_DIM;
    const float* nkey = (const float*) ((const uint8_t*) W_.ptr + T("blk.1.ple_norm_key.weight").offset);
    const float* nqry = (const float*) ((const uint8_t*) W_.ptr + T("blk.1.ple_norm_query.weight").offset);
    const float* nconv = (const float*) ((const uint8_t*) W_.ptr + T("blk.1.ple_norm_conv.weight").offset);
    const uint16_t* kw = kw_host();
    std::vector<float> key(hc_dim), query(hc_dim), gated(hc_dim), norm(hc_dim), hist = ple_hist_;
    for (int t = 0; t < Tn; ++t) {
        float* hidden = R_.as<float>() + (size_t) t * HC * N;
        gnorm(pkey_.as<float>() + (size_t) t * hc_dim, nkey, key.data(), N, HC, NG_RMS_EPS);
        gnorm(hidden, nqry, query.data(), N, HC, NG_RMS_EPS);
        const float* value = pval_.as<float>() + (size_t) t * N;
        float gate[HC];
        const float inv_sqrt_n = 1.0f / std::sqrt((float) N);
        for (int c = 0; c < HC; ++c) {
            double acc = 0.0;
            for (int d = 0; d < N; ++d) acc += (double) (key[(size_t) c * N + d] * query[(size_t) c * N + d]);
            const float s = (float) acc * inv_sqrt_n;
            const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
            const float sgn = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
            gate[c] = 1.0f / (1.0f + std::exp(-(sgn * mag)));
        }
        for (int i = 0; i < hc_dim; ++i) gated[(size_t) i] = value[i % N] * gate[i / N];
        gnorm(gated.data(), nconv, norm.data(), N, HC, NG_RMS_EPS);
        for (int c = 0; c < hc_dim; ++c) {
            float acc = 0.0f;
            for (int k = 0; k < PLE_CONV_KERNEL; ++k) {
                const int row = NG_HIST - (PLE_CONV_KERNEL - 1 - k) * NGRAM_SIZE;
                const float v = row == NG_HIST ? norm[(size_t) c] : hist[(size_t) row + (size_t) NG_HIST * c];
                acc += ref::f16_to_f32(kw[k + PLE_CONV_KERNEL * c]) * v;
            }
            const float conv = acc / (1.0f + std::exp(-acc));
            hidden[c] = hidden[c] + gated[(size_t) c] + conv;
        }
        std::memcpy(last_norm_.data() + (size_t) t * hc_dim, norm.data(), (size_t) hc_dim * 4);
        // the next row of this window sees this one in its history
        for (int c = 0; c < hc_dim; ++c) {
            float* col = hist.data() + (size_t) c * NG_HIST;
            for (int r = 0; r + 1 < NG_HIST; ++r) col[r] = col[r + 1];
            col[NG_HIST - 1] = norm[(size_t) c];
        }
    }
}

// a window's dispatches: the last commit's fold, the PLE rows, the layers over the groups' rows, the head
void Window::encode(std::vector<mtl::Dispatch>& ds, int Tn, bool head, const std::vector<Grp>& gs, int fold_n) {
    nb_ = false;
    if (fold_n > 0) fold(ds, fold_n, 1 - s_->hp, partial_ ? 1 : 0);   // the last window's commit (hp already turned)
    if (ple_on_) {
        xprep(ds, emb_, XE_, N);
        gemv(ds, T("blk.1.ple_key.weight"), XE_, pkey_, HCD, Tn);
        nb_ = true;
        gemv(ds, T("blk.1.ple_value.weight"), XE_, pval_, N, Tn);
    }
    cur_inj_ = 0;
    layer_g(ds, 0, Tn, gs);
    if (ple_on_) {
        // layer 0's FFN write applied to R (gr_norm with apply writes R back; its xn is not used)
        const ModelTensor& tn = T("blk.1.hc_attn_norm.weight");
        GrArgs a{N, HC, LR, (uint32_t) Tn, 1u, eps_};
        mtl::Dispatch d1;
        d1.p = P(lib_, "gr_norm", {}, "gr_norm");
        d1.args = {mtl::Arg::B(R_), mtl::Arg::B(bo_), mtl::Arg::B(inj_[cur_inj_]), mtl::Arg::B(W_, tn.offset), mtl::Arg::B(xn_),
                   mtl::Arg::V(a)};
        d1.grid[0] = HC;
        d1.grid[1] = Tn;
        d1.tg[0] = 256;
        push(ds, d1);
        // the PLE block on the GPU (msl/ple.metal): norms, gate, conv, the residual update
        struct PleArgs { uint32_t n_embd, hc; float eps; } pa{N, HC, strata::kernels::NG_RMS_EPS};
        auto off = [&](const char* n) { return T(n).offset; };
        mtl::Dispatch g1, g2, g3, g4;
        g1.p = P(lple_, "ple_gnorm", {}, "ple_gnorm");
        g1.args = {mtl::Arg::B(pkey_), mtl::Arg::B(W_, off("blk.1.ple_norm_key.weight")), mtl::Arg::B(keyn_), mtl::Arg::V(pa)};
        g1.grid[0] = HC; g1.grid[1] = Tn; g1.tg[0] = 256;
        push(ds, g1);
        g2.p = g1.p;
        g2.args = {mtl::Arg::B(R_), mtl::Arg::B(W_, off("blk.1.ple_norm_query.weight")), mtl::Arg::B(qn_), mtl::Arg::V(pa)};
        g2.grid[0] = HC; g2.grid[1] = Tn; g2.tg[0] = 256;
        nb_ = true;   // beside the key norm
        push(ds, g2);
        g3.p = P(lple_, "ple_gate_norm", {}, "ple_gate_norm");
        g3.args = {mtl::Arg::B(keyn_), mtl::Arg::B(qn_), mtl::Arg::B(pval_), mtl::Arg::B(W_, off("blk.1.ple_norm_conv.weight")),
                   mtl::Arg::B(gated_), mtl::Arg::B(normW_), mtl::Arg::V(pa)};
        g3.grid[0] = HC; g3.grid[1] = Tn; g3.tg[0] = 256;
        push(ds, g3);
        g4.p = P(lple_, "ple_conv_add", {}, "ple_conv_add");
        for (size_t k = 0; k < gs.size(); ++k) {   // (the conv reads its slot's history: per group)
            const size_t r = (size_t) gs[k].row0;
            g4.args = {mtl::Arg::B(gs[k].s->pleHist), mtl::Arg::B(normW_, r * HCD * 4), kw_arg(),
                       mtl::Arg::B(gated_, r * HCD * 4), mtl::Arg::B(R_, r * HC * N * 4), mtl::Arg::V(pa)};
            g4.grid[0] = HC * N / 256; g4.grid[1] = gs[k].n; g4.tg[0] = 256;
            if (k > 0) nb_ = true;
            push(ds, g4);
        }
    }
    for (int l = 1; l < NL; ++l) layer_g(ds, l, Tn, gs);
    // ---- the final mixer and the head
    gr_read(ds, "output_hc", true, XA_, true, Tn);
    if (head) gemv(ds, T("output.weight"), XA_, lm_, (size_t) n_vocab_, Tn);
    if (head) {
        ArgArgs a{(uint32_t) n_vocab_, 120};
        mtl::Dispatch d1, d2;
        d1.p = P(lsmp_, "argmax_part", {}, "argmax_part");
        d1.args = {mtl::Arg::B(lm_), mtl::Arg::B(apv_), mtl::Arg::B(api_), mtl::Arg::V(a)};
        d1.grid[0] = 120;
        d1.grid[1] = Tn;
        d1.tg[0] = 256;
        push(ds, d1);
        d2.p = P(lsmp_, "argmax_final", {}, "argmax_final");
        d2.args = {mtl::Arg::B(apv_), mtl::Arg::B(api_), mtl::Arg::B(tokout_), mtl::Arg::V(a)};
        d2.grid[0] = Tn;
        d2.tg[0] = 256;
        push(ds, d2);
    }
}

bool Window::run(int Tn, const int32_t* tokens, int64_t pos0, bool head, int32_t* out, std::string& err) {
    mtp_src_ = nullptr;
    s_->mtp_row0 = 0;   // (alone, the drafter reads the window's rows from 0)
    if (Tn < 1 || Tn > MAXT || (head && Tn > max_t_)) { err = "metal window: window size out of range"; return false; }
    if (pos0 + Tn + 1 >= max_cells_) { err = "metal window: the window runs past the context"; return false; }
    kv_fit(pos0, pos0 + Tn + 1);
    settle_folds(false);
    const double t0 = now_ms();
    // ---- the embeddings (CPU dequant of the token rows straight into the shared buffer), broadcast to the streams
    const ModelTensor& te = T("token_embd.weight");
    const size_t rb = ref::row_bytes(te.type, N);
    for (int t = 0; t < Tn; ++t) {
        if (tokens[t] < 0 || tokens[t] >= n_vocab_) { err = "metal window: token " + std::to_string(tokens[t]) + " out of range"; return false; }
        float* r = R_.as<float>() + (size_t) t * HC * N;
        if (const float* img = img_row(pos0 + t)) std::memcpy(r, img, (size_t) N * 4);
        else ref::dequant(te.type, (const uint8_t*) W_.ptr + te.offset + (size_t) tokens[t] * rb, r, N);
        for (int c = 1; c < HC; ++c) std::memcpy(r + (size_t) c * N, r, (size_t) N * 4);
    }
    // ---- the PLE rows (the table read is the shared host code's), projected on the GPU
    if (ple_on_) {
        strata::core::SessionState& ss = *s_->ss;
        uint32_t rows[MAXT * strata::kernels::PLE_N_HEADS];
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < Tn; ++t) {
            strata::kernels::ngram_rows(&tokens[t], prev, 1, ss.ple.consts, rows + t * strata::kernels::PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
        }
        if (!ss.ple.table->gather_batch(rows, (size_t) Tn, emb_.as<float>(), err)) return false;
    }
    tp_pre_ = now_ms();
    const bool sel = !(fuse_ && pos0 + Tn <= 2051);
    if (sel) qdirty_ = true;
    else if (qdirty_) {
        for (int t = 0; t < MAXT; ++t)
            for (int c = 0; c < 2051; ++c) qids_.as<int>()[t * 2051 + c] = c;
        qdirty_ = false;
    }
    const int key = ((((((Tn * 2 + (head ? 1 : 0)) * 2 + s_->hp) * (MAXT + 1)) + s_->pend_fold) * 2 + (sel ? 1 : 0)) * 2 +
                     (mrope_on() ? 1 : 0)) * kMaxSlots + slot_ix();   // (a window binds its slot's state buffers)
    mrope_sync(pos0, Tn);
    const int fold_n = s_->pend_fold;
    s_->pend_fold = 0;
    win_head_ = head;
    auto hit = wcache_.find(key);
    if (hit != wcache_.end()) {
        // the same window shape: only the positions change (QSA's cells, the score grid)
        Cached& c = hit->second;
        for (const auto& [i, kind] : c.qsa) {
            mtl::Dispatch& d = c.ds[(size_t) i];
            QsaArgs a{(uint32_t) pos0, 0, (uint32_t) s_->cap, (uint32_t) (kind == 1 ? MAXT : Tn), eps_, 0, 0,
                      Tn > 1 ? 1u : 0u};
            // the QsaArgs: the dispatch's last inline argument (qsa_prep has the M-RoPE table bound after it)
            mtl::Arg* qa = nullptr;
            for (auto& g : d.args)
                if (!g.bytes.empty()) qa = &g;
            std::memcpy(qa->bytes.data(), &a, sizeof a);
            if (kind == 2) d.grid[0] = (uint32_t) (((pos0 + Tn) / 4 + 1 + 7) / 8);
        }
        seg_T_ = Tn;
        const double r0 = now_ms();
        last_gpu_ms_ = 1000.0 * run_ds(c);
        {
            static const int kt = std::getenv("SAGUARO_METAL_KPROF") ? std::atoi(std::getenv("SAGUARO_METAL_KPROF")) : 0;
            static int seen = 0;
            if (kt == Tn && head && ++seen == 20 && !stream_) kprof(c.ds, Tn);
        }
        tp_rg_ = now_ms() - r0;
        last_n_disp_ = (int) c.ds.size();
        return finish(Tn, tokens, pos0, head, out, t0);
    }
    if (stream_ && !st_->ready() && !stream_arena(err)) return false;
    Cached& cw = wcache_[key];
    rec_ = &cw.qsa;
    cuts_ = stream_ ? &cw.cuts : nullptr;
    std::vector<mtl::Dispatch>& ds = cw.ds;
    encode(ds, Tn, head, {Grp{s_, 0, Tn, pos0}}, fold_n);
    rec_ = nullptr;
    cuts_ = nullptr;
    seg_T_ = Tn;
    const double r0 = now_ms();
    last_gpu_ms_ = 1000.0 * run_ds(cw);
    tp_rg_ = now_ms() - r0;
    last_n_disp_ = (int) ds.size();
    return finish(Tn, tokens, pos0, head, out, t0);
}

double Window::run_ds(Cached& c) {
    if (!stream_) return cx_->run_graph(c.ds);
    return cx_->run_graph_seg(c.ds, c.cuts, [](void* u, int s) { ((Window*) u)->at_cut(s); }, this);
}

namespace {
Window* g_stream_window = nullptr;
// What the process holds now, all of it (mac_memory.hpp's mac_task_memory, task_info TASK_VM_INFO): phys_footprint
// is its anonymous + wired + compressed memory (not the clean file pages it only maps), resident_size is the RSS (those
// pages too).  Bytes; 0 when the call fails.
struct ProcMem {
    double footprint = 0, rss = 0;
};
ProcMem proc_mem() {
    saguaro::mem::MacProcessMemory m;
    ProcMem r;
    if (saguaro::mem::mac_task_memory(m)) {
        r.footprint = (double) m.footprint;
        r.rss = (double) m.resident;
    }
    return r;
}
void stream_atexit() {
    if (g_stream_window) g_stream_window->stream_report(stderr);
}
}  // namespace

// The arena, once the rest is allocated (the MTP layer loads after init): what the GPU working set and the RAM leave
// with SAGUARO_METAL_KEEP_FREE_GB kept for macOS (default: 7 GB, or 15% of the RAM when that is more - the M5 Max
// froze with an 89 GB arena and 7 GB left beside a 50 GB n-gram table read through the file cache; mac_facts.hpp);
// SAGUARO_METAL_ARENA_GB sets it.
bool Window::stream_arena(std::string& err) {
    const uint64_t phys = saguaro::mem::mac_phys_bytes();
    const double gb = 1e9;
    if (!(std::getenv("SAGUARO_METAL_KEEP_HOST_WEIGHTS") && std::string(std::getenv("SAGUARO_METAL_KEEP_HOST_WEIGHTS")) == "1")) {
        std::vector<void*> purged;
        const uint64_t g = strata::gpu::purge_device_allocations(32u << 20, &purged);
        // MU-1 (the P3 exit): a purged allocation holds no memory - its Ledger record goes (a later free of it is a
        // no-op in the route: a pointer it no longer knows)
        for (void* p : purged) strata::mem_route::track_free(p);
        std::fprintf(stderr, "strata metal stream: %.2f GB of the host code's device weight copies given back (unused by the "
                             "Metal window)\n", g / 1e9);
    }
    const double used = (double) cx_->allocated();
    // what macOS gives now without paging anything out (arena_avail: free, purgeable, the clean file cache; not other
    // programs' inactive memory, freed only by compressing or swapping it) - mac_memory.hpp's page counts, the one sampler
    auto avail_now = [&]() -> double {
        saguaro::mem::MacVmPages vp;
        if (saguaro::mem::mac_vm_pages(vp)) {
            const double pg = (double) vp.page;
            return saguaro::mem::arena_avail((double) vp.free * pg, (double) vp.purgeable * pg, (double) vp.inactive * pg,
                                             (double) vp.speculative * pg, (double) vp.file_backed * pg);
        }
        return (double) phys - (double) cx_->allocated();
    };
    saguaro::mem::ArenaMem am;   // mac_facts.hpp: the rule, testable
    am.phys = (double) phys;
    am.working_set = (double) cx_->recommended_working_set();
    am.allocated = used;
    am.gpu_allocated = (double) cx_->device_allocated();
    {   // MU-1 (the P3 exit): the ledger against the footprint before the arena exists - a line for the reconcile's reader
        (void) mtl::ledger_route::settle();
        auto& L = strata::mem_route::ledger();
        uint64_t heap = 0, other = 0;
        (void) saguaro::mem::mac_host_footprint(&heap, &other);
        L.set_overhead(saguaro::mem::Where::unified, 0, "host_heap", heap);
        L.set_overhead(saguaro::mem::Where::unified, 0, "host_other", other);
        uint64_t booked = 0;
        for (const auto& v : L.table().views) booked += v.backed + v.overheads;
        std::fprintf(stderr, "strata metal stream: the ledger books %.2f GB before the arena (host heap %.2f GB, other host "
                             "regions %.2f GB), the footprint is %.2f GB\n", booked / 1e9, heap / 1e9, other / 1e9,
                     proc_mem().footprint / 1e9);
    }
    const ProcMem pm0 = proc_mem();   // everything the process holds, not only the Metal buffers (the old 67% rule missed it)
    am.proc_footprint = pm0.footprint;
    am.filecache_min = (double) saguaro::mem::mac_filecache_min_bytes();   // the file cache macOS keeps before it compresses
    am.available = avail_now();
    if (s_->ss && s_->ss->ple.table && s_->ss->ple.table->mode() == strata::kernels::PleIo::Mmap)
        am.ple_mapped = (double) s_->ss->ple.table->rows() * (double) s_->ss->ple.table->row_bytes();   // the table's real bytes (192/row counted UD-Q4's 10.7 GB as 30.7)
    if (const char* e = std::getenv("SAGUARO_METAL_KEEP_FREE_GB")) am.keep_gb = std::atof(e);
    if (const char* e = std::getenv("SAGUARO_METAL_ARENA_GB")) am.arena_gb = std::atof(e);
    if (const char* e = std::getenv("SAGUARO_METAL_LEAVE_SHARE")) am.leave_share = std::atof(e);   // for measuring; the default is kLeaveShare
    const double keep = saguaro::mem::arena_keep(am);
    const double avail = am.available;
    double budget = saguaro::mem::arena_budget(am);
    if (am.arena_gb * gb > budget + 1e6)
        std::fprintf(stderr, "strata metal stream: the expert arena is %.2f GB, not the %.2f GB SAGUARO_METAL_ARENA_GB asks for: the GPU "
                             "working set is %.1f GB, %.1f GB is allocated before the arena and %.1f GB after it, and macOS needs "
                             "%.1f GB of room to keep it all wired (closer to it, answers can run many times slower)\n",
                     budget / gb, am.arena_gb, am.working_set / gb, am.gpu_allocated / gb, saguaro::mem::kGpuAfterArena / gb,
                     saguaro::mem::kGpuRoom / gb);
    if (budget < 2 * gb) {
        std::fprintf(stderr, "strata metal stream: only %.1f GB left for the expert arena (the GPU working set %.1f GB, RAM %.1f GB, "
                             "%.1f GB allocated): expect a low hit rate\n", budget / gb, cx_->recommended_working_set() / gb,
                     phys / gb, used / gb);
        budget = std::max(budget, 1.0 * gb);
    }
    std::string prof;
    if (const char* e = std::getenv("SAGUARO_METAL_EXPERT_PROFILE")) prof = e;
    else prof = strata_metal::resource(nullptr, "data", SAGUARO_METAL_DATA_DEFAULT) + "/expert-profile.bin";
    std::fprintf(stderr, "strata metal stream: %.2f GB allocated before the arena (the process holds %.2f GB, %.2f GB resident); "
                         "RAM %.1f GB (%.1f GB available, %.1f GB kept for macOS), GPU working set %.1f GB\n", used / gb,
                 pm0.footprint / gb, pm0.rss / gb, phys / gb, avail / gb, keep / gb, cx_->recommended_working_set() / gb);
    {   // the planned total: arena + the Metal buffers (or the process's own count when it is more) + the n-gram table's
        // reserve, against the cap (mac_facts.hpp: footprint_cap)
        const saguaro::mem::FootprintPlan fp = saguaro::mem::footprint_plan(am, budget);
        std::fprintf(stderr, "strata metal stream: planned resident footprint %.1f GB = arena %.1f + %.1f held before it + %.1f "
                             "reserved for the n-gram table; cap %.1f GB = the lesser of the GPU working set %.1f GB and the RAM "
                             "%.1f GB less %.1f GB left to macOS and its file cache%s\n",
                     fp.total / gb, fp.arena / gb, fp.base / gb, fp.ple / gb, fp.cap / gb, cx_->recommended_working_set() / gb,
                     phys / gb, (am.phys - fp.cap) / gb,
                     am.arena_gb >= 0 && fp.over() ? " - SAGUARO_METAL_ARENA_GB is above the cap: kept as set (your choice), but "
                                                     "a Mac that runs short of memory can freeze (watchdog panics seen at 90+ GB "
                                                     "resident of 128)" : "");
    }
    const char* epg = std::getenv("SAGUARO_METAL_PROMPT_GEMM");
    const bool pg_on = !(epg && std::string(epg) == "0");
    bool minimal = false;   // the arena's least layout (the min slots) is not shrunk further: it goes ahead, filled in steps
    for (int tries = 0;; ++tries) {
        const double planned = budget;
        std::function<uint64_t()> recheck = [&]() -> uint64_t { return (uint64_t) saguaro::mem::arena_shrink(am, planned, avail_now()); };
        if (st_->make_arena(*cx_, (uint64_t) budget, prof, pg_on ? NEXP + 64 : 64, err, minimal ? std::function<uint64_t()>() : recheck,
                            [&](uint64_t step) { return saguaro::mem::arena_grow(am, avail_now(), (double) step); }))
            break;
        if (st_->shrink_to() == 0 || tries == 4) return false;
        if ((double) st_->shrink_to() + 64.0 * (1 << 20) >= budget) minimal = true;   // no smaller layout than this one
        std::fprintf(stderr, "strata metal stream: less memory is free than when the arena was planned: %.1f -> %.1f GB\n",
                     budget / gb, st_->shrink_to() / gb);
        budget = (double) st_->shrink_to();
    }
    err.clear();   // (a retry that took a smaller arena: the try before's message is not this load's error)
    if (pg_on && !prompt_gemm_init(err)) return false;
    {   // what the process really holds now, against the plan and the cap (a number that disagrees is a bug in the count)
        const ProcMem pm1 = proc_mem();
        const double cap = saguaro::mem::footprint_cap(am);
        std::fprintf(stderr, "strata metal stream: resident footprint after the fill: the process holds %.1f GB (%.1f GB resident), "
                             "planned %.1f GB, cap %.1f GB%s\n", pm1.footprint / gb, pm1.rss / gb,
                     saguaro::mem::footprint_plan(am, (double) st_->arena_used_bytes()).total / gb, cap / gb,
                     pm1.footprint > cap ? " - OVER THE CAP" : "");
    }
    g_stream_window = this;
    std::atexit(stream_atexit);
    return true;
}

void Window::logpos(int Tn, const int32_t* tokens, int64_t pos0, bool head) {
    static const char* path = std::getenv("SAGUARO_METAL_LOGPOS");
    if (path == nullptr || !head) return;
    if (logpos_ == nullptr) logpos_ = std::fopen(path, "ab");
    if (logpos_ == nullptr) return;
    // the last window's rows before this window's start, each with the token that followed it (a verify window's
    // rows too: a row is kept only where the next input is known)
    for (const LpRow& r : lp_rows_) {
        if (r.pos >= pos0) continue;
        const int32_t tgt = r.pos + 1 == pos0 ? tokens[0] : r.next;
        if (tgt < 0) continue;
        std::fprintf(logpos_, "%lld\t%d\t%.6f\t%d\t0\t0\t0\t0", (long long) (r.pos - lp_first_), tgt,
                     (double) r.row[(size_t) tgt] - r.lse, r.am);
        for (const auto& [v, id] : r.top) std::fprintf(logpos_, "\t%d:%.6f", id, (double) v - r.lse);
        std::fputc('\n', logpos_);
    }
    std::fflush(logpos_);
    lp_rows_.clear();
    if (lp_first_ < 0) lp_first_ = pos0;
    for (int t = 0; t < Tn; ++t) {
        const float* lg = lm_.as<float>() + (size_t) t * n_vocab_;
        LpRow r;
        r.pos = pos0 + t;
        r.next = t + 1 < Tn ? tokens[t + 1] : -1;
        r.row.assign(lg, lg + n_vocab_);
        float mx = lg[0];
        for (int64_t i = 1; i < n_vocab_; ++i) if (lg[i] > mx) { mx = lg[i]; r.am = (int32_t) i; }
        double sum = 0.0;
        for (int64_t i = 0; i < n_vocab_; ++i) sum += std::exp((double) (lg[i] - mx));
        r.lse = (double) mx + std::log(sum);
        for (int64_t i = 0; i < n_vocab_; ++i) r.top.push_back({lg[i], (int32_t) i});
        std::partial_sort(r.top.begin(), r.top.begin() + 64, r.top.end(),
                          [](const auto& x, const auto& y) { return x.first > y.first || (x.first == y.first && x.second < y.second); });
        r.top.resize(64);
        lp_rows_.push_back(std::move(r));
    }
}

void Window::kprof(const std::vector<mtl::Dispatch>& ds, int Tn) {
    std::map<const mtl::Pipeline*, std::string> pname;
    for (const auto& [k, v] : pcache_) pname[&v] = k.substr(0, k.find('#'));
    std::map<uint64_t, std::string> tname;
    for (const auto& [k, v] : f_.tensors) {
        std::string n = k;
        if (n.rfind("blk.", 0) == 0) n = n.substr(n.find('.', 4) + 1);
        tname[v.offset] = n;
    }
    std::map<size_t, std::string> q8name;
    for (const auto& [k, v] : q8off_) {
        std::string n = k;
        if (n.rfind("blk.", 0) == 0) n = n.substr(n.find('.', 4) + 1);
        q8name[v] = n;
    }
    std::map<std::string, std::vector<mtl::Dispatch>> by;
    for (const auto& d : ds) {
        std::string c = pname.count(d.p) ? pname[d.p] : "?";
        if (!d.args.empty() && d.args[0].buf == &W_ && tname.count(d.args[0].off) && c.rfind("moe_", 0) != 0)
            c += " " + tname[d.args[0].off];
        else if (!d.args.empty() && d.args[0].buf == &Q8_) c += " " + (q8name.count(d.args[0].off) ? q8name[d.args[0].off] : std::string("Q8"));
        mtl::Dispatch x = d;
        x.barrier = true;
        by[c].push_back(x);
    }
    auto med = [&](const std::vector<mtl::Dispatch>& v) {
        std::vector<double> t;
        for (int i = 0; i < 7; ++i) t.push_back(1000.0 * cx_->run_graph(v));
        std::sort(t.begin(), t.end());
        return t[3];
    };
    const double all = med(ds);
    std::vector<std::pair<double, std::string>> rows;
    double sum = 0;
    for (const auto& [c, v] : by) {
        const double m = med(v);
        sum += m;
        rows.push_back({m, c + " x" + std::to_string(v.size())});
    }
    std::sort(rows.rbegin(), rows.rend());
    std::fprintf(stderr, "strata metal kprof: window T%d, %zu dispatches, GPU %.3f ms; classes alone (serialized) sum %.3f ms:\n",
                 Tn, ds.size(), all, sum);
    for (const auto& [m, c] : rows) std::fprintf(stderr, "strata metal kprof: %8.3f ms %5.1f%%  %s\n", m, 100.0 * m / sum, c.c_str());
}

Window::~Window() {
    if (logpos_) std::fclose(logpos_);
    if (std::getenv("SAGUARO_METAL_PROFILE") == nullptr) return;
    auto line = [](const char* what, const Prof& x) {
        if (x.n == 0) return;
        std::fprintf(stderr, "strata metal profile: %-10s %6lld x  %.3f ms: host before %.3f, run_graph %.3f (GPU %.3f, so "
                             "encode/submit/wait %.3f), patch+finish %.3f\n", what, (long long) x.n, x.all / x.n, x.pre / x.n,
                     x.rg / x.n, x.gpu / x.n, (x.rg - x.gpu) / x.n, x.fin / x.n);
    };
    for (const auto& [k, x] : prof_) {
        const std::string w = "window T" + std::to_string(k / 2) + (k % 2 ? "" : " nohead");
        line(w.c_str(), x);
    }
    line("commit", cprof_);
    line("draft", dprof_);
}

bool Window::finish(int Tn, const int32_t* tokens, int64_t pos0, bool head, int32_t* out, double t0) {
    ++win_n_[Tn];
    win_ms_[Tn] += now_ms() - t0;
    gpu_at_ms_ = now_ms();
    win_gpu_[Tn] += last_gpu_ms_;
    static const bool prof = std::getenv("SAGUARO_METAL_PROFILE") != nullptr;
    if (prof) {
        Prof& x = prof_[Tn * 2 + (head ? 1 : 0)];
        const double t1 = now_ms();
        ++x.n; x.pre += tp_pre_ - t0; x.rg += tp_rg_; x.gpu += last_gpu_ms_; x.fin += t1 - tp_pre_ - tp_rg_;
        x.all += t1 - t0;
    }
    logpos(Tn, tokens, pos0, head);
    if (Tn == 1 || partial_) s_->hp = 1 - s_->hp;   // the window committed its first row (or all of them) in the step
    last_head_ = head;
    for (int t = 0; t < Tn; ++t) out[t] = head ? tokout_.as<int32_t>()[t] : -1;
    last_T_ = Tn;
    last_pos0_ = pos0;
    head_rows_ = head ? Tn : 0;
    for (int t = 0; t < Tn; ++t) last_tokens_[t] = tokens[t];
    static const bool trace = std::getenv("SAGUARO_METAL_TRACE") != nullptr;
    if (trace && head) {
        // the pick and its margin over the runner-up (a near tie says a backend difference may flip it)
        const float* lg = lm_.as<float>();
        int i1 = -1, i2 = -1;
        for (int i = 0; i < n_vocab_; ++i) {
            if (i1 < 0 || lg[i] > lg[i1]) { i2 = i1; i1 = i; }
            else if (i2 < 0 || lg[i] > lg[i2]) i2 = i;
        }
        std::fprintf(stderr, "strata metal: window pos %lld token %d -> %d (top %d %.4f, 2nd %d %.4f, margin %.4f) %.2f ms (GPU %.2f ms, %d dispatches)\n",
                     (long long) pos0, tokens[0], out[0], i1, lg[i1], i2, lg[i2], lg[i1] - lg[i2], now_ms() - t0, last_gpu_ms_, last_n_disp_);
    }
    return true;
}

void Window::fold(std::vector<mtl::Dispatch>& ds, int n_keep, int hp, int64_t row0) {
    const size_t off = (size_t) row0;   // the first row to fold: a batch window's group starts at its own row0
    for (int l = 0; l < NL; ++l) {
        if (l % 4 == 3) continue;
        const int gi = l - l / 4;
        const std::string b = "blk." + std::to_string(l) + ".";
        const size_t o_qkv = ((size_t) gi * MAXT + off) * CCH * 4, o_ab = ((size_t) gi * MAXT + off) * HV * 4,
                     o_z = ((size_t) gi * MAXT + off) * ZV * 4;
        GdnArgs a{geo::kHK, HV, CCH, 1u, eps_, 0};
        mtl::Dispatch d;
        d.p = P(lgdn_, "gdn_step", mtl::Constants().i(2, n_keep), "gdn_step#" + std::to_string(n_keep));
        d.args = {mtl::Arg::B(s_->gst[(size_t) gi]), mtl::Arg::B(s_->ghist[hp][(size_t) gi]), mtl::Arg::B(qkvL_, o_qkv),
                  mtl::Arg::B(alL_, o_ab), mtl::Arg::B(beL_, o_ab), mtl::Arg::B(zL_, o_z),
                  mtl::Arg::B(W_, T(b + "ssm_conv1d.weight").offset), mtl::Arg::B(W_, T(b + "ssm_dt.bias").offset),
                  mtl::Arg::B(W_, T(b + "ssm_a").offset), mtl::Arg::B(W_, T(b + "ssm_norm.weight").offset),
                  mtl::Arg::B(ydump_), mtl::Arg::V(a), mtl::Arg::B(s_->ghist[1 - hp][(size_t) gi])};
        d.grid[0] = HV;
        d.tg[0] = 512;
        nb_ = true;   // the layers' folds are independent of each other
        push(ds, d);
    }
    nb_ = false;   // what follows reads the folded state: a barrier
}

bool Window::checkpoint_save(strata::core::ConversationCheckpoint& c, std::string& err) {
    (void) err;
    if (s_->pend_fold > 0) flush_fold(s_);   // the last fold first: the checkpoint is the state after it
    const size_t gs = 4 * 128 * HV * 128, hs = 4 * CCH * 3, ts = 4 * 4 * 128, dsz = 4 * 128;
    c.gdn.resize(s_->gst.size() * (gs + hs));
    for (size_t i = 0; i < s_->gst.size(); ++i) {
        std::memcpy(c.gdn.data() + i * (gs + hs), s_->gst[i].ptr, gs);
        std::memcpy(c.gdn.data() + i * (gs + hs) + gs, s_->ghist[s_->hp][i].ptr, hs);
    }
    c.ple.assign((const uint8_t*) s_->pleHist.ptr, (const uint8_t*) s_->pleHist.ptr + 4 * 9 * HCD);
    c.tails.resize(s_->tail.size() * ts);
    c.dead.resize(s_->dead.size() * dsz);
    for (size_t j = 0; j < s_->tail.size(); ++j) {
        std::memcpy(c.tails.data() + j * ts, s_->tail[j].ptr, ts);
        std::memcpy(c.dead.data() + j * dsz, s_->dead[j].ptr, dsz);
    }
    c.block_pos.clear();
    return true;
}

void Window::reset() {
    s_->pend_fold = 0;
    s_->pend_fold_hp = -1;
    s_->fold_row0 = 0;
    last_T_ = 0;
    auto zero = [](const mtl::Buffer& b, size_t n) { std::memset(b.ptr, 0, n); };
    for (size_t i = 0; i < s_->gst.size(); ++i) {
        zero(s_->gst[i], 4 * 128 * HV * 128);
        zero(s_->ghist[0][i], 4 * CCH * 3);
        zero(s_->ghist[1][i], 4 * CCH * 3);
    }
    zero(s_->pleHist, 4 * 9 * HCD);
    for (size_t j = 0; j < s_->tail.size(); ++j) {
        zero(s_->tail[j], tail_bytes(MAXT));
        zero(s_->dead[j], 4 * 128);
    }
    {   // the draft layer's indexer tail and dead keys: this slot's own set (mtp_load gave every slot one)
        const int mi = slot_ix();
        if (mi >= 0 && mi < (int) mtail_.size()) {
            zero(mtail_[(size_t) mi], 4 * 4 * 128);
            zero(mdead_[(size_t) mi], 4 * 128);
        }
    }
}

std::array<uint64_t, 5> Window::checkpoint_sizes() const {
    const size_t gs = 4 * 128 * HV * 128, hs = 4 * CCH * 3, ts = 4 * 4 * 128, dsz = 4 * 128;
    return {s_->gst.size() * (gs + hs), (uint64_t) 4 * 9 * HCD, s_->tail.size() * ts, s_->dead.size() * dsz, 0};
}

bool Window::checkpoint_check(const strata::core::ConversationCheckpoint& c, std::string& err) const {
    const std::array<uint64_t, 5> z = checkpoint_sizes();
    if (c.gdn.size() != z[0] || c.ple.size() != z[1] || c.tails.size() != z[2] || c.dead.size() != z[3] ||
        c.block_pos.size() != z[4]) {
        err = "metal window: the checkpoint is not this engine's (sizes differ)";
        return false;
    }
    return true;
}

bool Window::checkpoint_restore(const strata::core::ConversationCheckpoint& c, std::string& err) {
    const size_t gs = 4 * 128 * HV * 128, hs = 4 * CCH * 3, ts = 4 * 4 * 128, dsz = 4 * 128;
    if (!checkpoint_check(c, err)) return false;
    s_->pend_fold = 0;   // the restored state replaces whatever was pending
    s_->pend_fold_hp = -1;
    s_->fold_row0 = 0;
    last_T_ = 0;
    for (size_t i = 0; i < s_->gst.size(); ++i) {
        std::memcpy(s_->gst[i].ptr, c.gdn.data() + i * (gs + hs), gs);
        std::memcpy(s_->ghist[s_->hp][i].ptr, c.gdn.data() + i * (gs + hs) + gs, hs);
    }
    std::memcpy(s_->pleHist.ptr, c.ple.data(), c.ple.size());
    for (size_t j = 0; j < s_->tail.size(); ++j) {
        std::memcpy(s_->tail[j].ptr, c.tails.data() + j * ts, ts);
        std::memcpy(s_->dead[j].ptr, c.dead.data() + j * dsz, dsz);
    }
    return true;
}

// --batch: the slots of the server's batch sessions, after slot 0 (the main conversation); their K/V starts at the
// first capacity and grows with each conversation as slot 0's does
bool Window::add_slots(const std::vector<strata::core::SessionState*>& ss, std::string& err) {
    bslot_.clear();
    for (strata::core::SessionState* x : ss) {
        Slot* y = slot_of(x);
        if (y == nullptr) {
            if ((int) slots_.size() >= kMaxSlots) {
                err = "metal window: at most " + std::to_string(kMaxSlots - 1) + " batch slots";
                return false;
            }
            y = slot_alloc(x);
        }
        bslot_.push_back(y);
    }
    std::fprintf(stderr, "strata metal: batch windows of up to %zu conversations beside the main one\n", bslot_.size());
    mtp_kv_bind(mtp_kv_reg_);   // (the batch slots now exist: bind the drafters that registered before them)
    // Every slot's K/V at --max-context, decided here and not at a request (kv_room never refuses): the buffers must map
    // (kv_resize makes them anew at the grown size beside the old ones, so twice the largest slot's), and past the
    // engine's own footprint cap the K/V grows anyway - macOS compresses and swaps for it, slower, not stopped.
    const double gb = 1e9, per = (double) kv_cell_bytes(), slot = (double) max_cells_ * per;
    const double all = slot * (double) slots_.size(), fcap = saguaro::mem::footprint_cap(kv_mem());
    const size_t probe = (size_t) (all + slot);
    void* p = mmap(nullptr, probe, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (p == MAP_FAILED) {
        char b[384];
        std::snprintf(b, sizeof b, "metal window: the K/V of %zu slots at the configured context (%lld cells each, %.1f GB in "
                                   "all) does not map: macOS refused %.1f GB of address space (%s) - lower --max-context or "
                                   "--parallel", slots_.size(), (long long) max_cells_, all / gb, probe / gb, std::strerror(errno));
        err = b;
        return false;
    }
    munmap(p, probe);
    std::fprintf(stderr, "strata metal: the K/V at the configured context: %zu slots x %lld cells = %.1f GB (%.1f each), beside "
                         "the engine's %.1f GB footprint cap (RAM %.1f GB)%s\n", slots_.size(), (long long) max_cells_, all / gb,
                 slot / gb, fcap / gb, kv_mem().phys / gb,
                 all > fcap ? ": when every slot holds that much the K/V grows past the cap - macOS compresses and swaps "
                              "for it (slower, never refused)" : "");
    return true;
}

void Window::flush_fold(Slot* x) {
    if (x->pend_fold <= 0) return;
    Slot* was = s_;
    s_ = x;
    std::vector<mtl::Dispatch> ds;
    nb_ = false;
    // the slot's own rows of its last batch window (run_rows set fold_row0): the step committed nothing for them
    // (gdn_step's commit = 0, a verify window), so ghist[hp] still holds the history before them and the fold reads
    // it and writes ghist[1 - hp] - hp turns after, as commit()'s does.  commit()'s own fold (pend_fold_hp < 0)
    // already turned hp, so it reads 1 - hp and turns nothing here
    const int hp = x->pend_fold_hp >= 0 ? x->pend_fold_hp : 1 - x->hp;
    fold(ds, x->pend_fold, hp, x->fold_row0);
    cx_->run_graph(ds);
    if (x->pend_fold_hp >= 0) x->hp = 1 - x->hp;
    x->pend_fold = 0;
    x->pend_fold_hp = -1;
    s_ = was;
}

bool Window::run_rows(const int* slot, int S, const int32_t* tokens, const int64_t* pos, int32_t* out, std::string& err) {
    mtp_src_ = nullptr;
    if (S < 1 || S > MAXT) { err = "metal window: batch window size out of range"; return false; }
    settle_folds(true);   // (the slots outside this window too: it overwrites their rows)
    std::vector<Grp> gs;
    for (int t = 0; t < S;) {
        const int b = slot[t];
        if (b < 0 || (size_t) b >= bslot_.size()) { err = "metal window: no such batch slot"; return false; }
        int n = 1;
        while (t + n < S && slot[t + n] == b) ++n;
        // (a slot's rows: one a slot commits in the step (gdn_step's commit = 1); more leave the state and the conv
        // history for the fold of the slot's next window - its own, beside the others'.  SAGUARO_METAL_PARTIAL
        // commits the first row in the step and folds the rest, which a batch window's groups do not: refused there)
        if (n != 1 && partial_) {
            err = "metal window: a batch slot's rows are folded per slot, and SAGUARO_METAL_PARTIAL commits the first "
                  "row in the step - not together";
            return false;
        }
        for (const Grp& g : gs)
            if (g.s == bslot_[(size_t) b]) { err = "metal window: a batch slot's rows must be consecutive"; return false; }
        gs.push_back(Grp{bslot_[(size_t) b], t, n, pos[t], b});
        t += n;
    }
    for (const Grp& g : gs) {
        if (g.pos0 < 0 || g.pos0 + g.n + 1 >= max_cells_) { err = "metal window: the window runs past the context"; return false; }
        g.s->mtp_row0 = g.row0;   // (the slot's drafter reads its rows from here: a batch window's group)
        Slot* was = s_;
        s_ = g.s;
        kv_fit(g.pos0, g.pos0 + g.n + 1);
        s_ = was;
        if (mrope_on()) mrope_fill(mropeb_.as<int32_t>() + (size_t) g.row0 * kMropebRow / 4, g.pos0, g.n, g.bix);
    }
    const double t0 = now_ms();
    const ModelTensor& te = T("token_embd.weight");
    const size_t rb = ref::row_bytes(te.type, N);
    for (int t = 0; t < S; ++t) {
        if (tokens[t] < 0 || tokens[t] >= n_vocab_) { err = "metal window: token " + std::to_string(tokens[t]) + " out of range"; return false; }
        float* r = R_.as<float>() + (size_t) t * HC * N;
        ref::dequant(te.type, (const uint8_t*) W_.ptr + te.offset + (size_t) tokens[t] * rb, r, N);
        for (int c = 1; c < HC; ++c) std::memcpy(r + (size_t) c * N, r, (size_t) N * 4);
    }
    if (ple_on_) {   // each row's n-gram from its own conversation's last tokens (the constants: the main session's, as CUDA's)
        uint32_t rows[MAXT * strata::kernels::PLE_N_HEADS];
        for (const Grp& g : gs) {
            strata::core::SessionState& ss = *g.s->ss;
            int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
            for (int t = g.row0; t < g.row0 + g.n; ++t) {
                strata::kernels::ngram_rows(&tokens[t], prev, 1, slots_[0]->ss->ple.consts, rows + t * strata::kernels::PLE_N_HEADS);
                prev[0] = prev[1];
                prev[1] = tokens[t];
            }
        }
        if (!slots_[0]->ss->ple.table->gather_batch(rows, (size_t) S, emb_.as<float>(), err)) return false;
    }
    tp_pre_ = now_ms();
    // the selection: a group within the budget reads the identity cell list in its rows, one past it writes its own
    bool any_sel = false, any_id = false;
    std::string key = "S" + std::to_string(S);
    for (const Grp& g : gs) {
        const bool sel = !(fuse_ && g.pos0 + g.n <= 2051);
        any_sel = any_sel || sel;
        any_id = any_id || !sel;
        int ix = 0;
        for (size_t i = 0; i < slots_.size(); ++i)
            if (slots_[i].get() == g.s) ix = (int) i;
        key += "|" + std::to_string(ix) + ":" + std::to_string(g.n) + ":" + std::to_string(g.s->hp) + ":" + (sel ? "s" : "i");
    }
    if (any_id && qdirty_) {
        for (int t = 0; t < MAXT; ++t)
            for (int c = 0; c < 2051; ++c) qids_.as<int>()[t * 2051 + c] = c;
        qdirty_ = false;
    }
    if (any_sel) qdirty_ = true;
    win_head_ = true;
    auto hit = bcache_.find(key);
    Cached* cw = nullptr;
    if (hit != bcache_.end()) {
        cw = &hit->second;
        for (size_t q = 0; q < cw->qsa.size(); ++q) {
            const auto [i, kind] = cw->qsa[q];
            const Grp& g = gs[(size_t) cw->qsa_grp[q]];
            mtl::Dispatch& d = cw->ds[(size_t) i];
            QsaArgs a{(uint32_t) g.pos0, 0, (uint32_t) g.s->cap, (uint32_t) (kind == 1 ? MAXT : g.n), eps_,
                      kind == 1 ? (uint32_t) g.row0 : 0u, (uint32_t) g.pos0 & ~3u, g.n > 1 ? 1u : 0u};
            mtl::Arg* qa = nullptr;
            for (auto& x : d.args)
                if (!x.bytes.empty()) qa = &x;
            std::memcpy(qa->bytes.data(), &a, sizeof a);
            if (kind == 2) d.grid[0] = (uint32_t) (((g.pos0 + g.n) / 4 + 1 + 7) / 8);
        }
    } else {
        if (stream_ && !st_->ready() && !stream_arena(err)) return false;
        cw = &bcache_[key];
        rec_ = &cw->qsa;
        recg_ = &cw->qsa_grp;
        cuts_ = stream_ ? &cw->cuts : nullptr;
        cur_inj_ = 0;
        encode(cw->ds, S, true, gs, 0);
        rec_ = nullptr;
        recg_ = nullptr;
        cuts_ = nullptr;
    }
    seg_T_ = S;
    const double r0 = now_ms();
    last_gpu_ms_ = 1000.0 * run_ds(*cw);
    tp_rg_ = now_ms() - r0;
    last_n_disp_ = (int) cw->ds.size();
    ++win_n_[S];
    win_ms_[S] += now_ms() - t0;
    gpu_at_ms_ = now_ms();
    win_gpu_[S] += last_gpu_ms_;
    // each group's rows: one a slot commits in the step (gdn_step's commit = 1), so its history turns here; more
    // leave the state and the conv history for the fold, whose length is the accepted prefix - commit_rows sets it
    // once the verdict is in.  The step committed nothing for them, so ghist[hp] still holds the history before
    for (const Grp& g : gs) {
        if (g.n == 1) { g.s->hp = 1 - g.s->hp; continue; }
        g.s->fold_row0 = g.row0;
        g.s->pend_fold_hp = g.s->hp;
    }
    for (int t = 0; t < S; ++t) {
        out[t] = tokout_.as<int32_t>()[t];
        last_tokens_[t] = tokens[t];
    }
    last_T_ = 0;   // (no solo commit follows a batch window)
    head_rows_ = S;   // (its head's rows stay readable: the host sampler's)
    last_groups_ = gs;
    return true;
}

bool Window::commit_rows(const int* keep, std::string& err) {
    if (last_groups_.empty()) { err = "metal window: commit_rows without a batch window"; return false; }
    using namespace strata::kernels;
    for (const Grp& g : last_groups_) {
        // the accepted prefix: every row with no verdict (keep == nullptr, a window that drafts nothing), the slot's
        // own count with one.  The rejected draft rows enter neither the PLE history nor the GDN fold
        int n = g.n;
        if (keep != nullptr) {
            // keep is the host's accepted prefix per batch slot, one entry a slot: g.bix is the slot's index in
            // bslot_, so that is the bound (MAXT is the window's row count, not the slot count)
            if (g.bix < 0 || g.bix >= (int) bslot_.size()) { err = "metal window: commit_rows: no such batch slot"; return false; }
            n = keep[g.bix];
            if (n < 1 || n > g.n) {
                err = "metal window: commit_rows: the accepted prefix is outside its slot's rows";
                return false;
            }
        }
        strata::core::SessionState& ss = *g.s->ss;
        for (int t = g.row0; t < g.row0 + n; ++t) {
            if (ple_on_) {
                const float* norm = normW_.as<float>() + (size_t) t * NG_HC_DIM;
                for (int c = 0; c < NG_HC_DIM; ++c) {
                    float* col = g.s->pleHist.as<float>() + (size_t) c * NG_HIST;
                    for (int r = 0; r + 1 < NG_HIST; ++r) col[r] = col[r + 1];
                    col[NG_HIST - 1] = norm[c];
                }
            }
            ss.ple_prev[0] = ss.ple_prev[1];
            ss.ple_prev[1] = last_tokens_[t];
        }
        // the GDN fold of the accepted prefix, run at the start of the slot's next window (flush_fold): the step
        // committed nothing for a group of more than one row (gdn_step's commit = 0, a verify window), so ghist[hp]
        // still holds the history before them and the fold reads it and writes ghist[1 - hp]
        if (g.n > 1) {
            g.s->pend_fold = n;
            g.s->fold_row0 = g.row0;
            g.s->pend_fold_hp = g.s->hp;
            for (mtl::Buffer& b : g.s->tail) tail_commit(b.as<float>(), g.pos0, n);
        }
    }
    last_groups_.clear();
    return true;
}

bool Window::commit(int n_keep, std::string& err) {
    if (n_keep < 1 || n_keep > last_T_) { err = "metal window: commit count out of range"; return false; }
    using namespace strata::kernels;
    if (last_T_ > 1) {
        // the GDN layers: the kept prefix folded into the state (gdn_step over n_keep tokens from the window's own
        // inputs, with commit; bitwise the window's trajectory).  K/V and pooled cells past the prefix are rewritten
        // when those positions run again, before anything reads them; the kept rows' raw keys enter the indexer tail here.
        for (mtl::Buffer& b : s_->tail) tail_commit(b.as<float>(), last_pos0_, n_keep);
        static const bool lazy = !(std::getenv("SAGUARO_METAL_LAZY_FOLD") && std::string(std::getenv("SAGUARO_METAL_LAZY_FOLD")) == "0");
        int nf = n_keep;
        if (partial_) {
            if (!last_head_) {   // the prompt's window committed every row in its step
                if (n_keep != last_T_) { err = "metal window: a prompt window commits all its rows"; return false; }
                nf = 0;
            } else {
                nf = n_keep - 1;   // row 0 is in
            }
        }
        if (nf > 0) {
            if (lazy) {
                s_->pend_fold = nf;   // folded at the start of the next window (from the history parity before the turn)
                s_->pend_fold_hp = -1;   // (commit()'s own: flush_fold reads 1 - hp, hp already turned here)
                s_->fold_row0 = partial_ ? 1 : 0;   // (row 0 is in when the window committed it in the step)
            } else {
                std::vector<mtl::Dispatch> ds;
                nb_ = false;
                fold(ds, nf, s_->hp, partial_ ? 1 : 0);
                cx_->run_graph(ds);
            }
            s_->hp = 1 - s_->hp;
        }
    }
    strata::core::SessionState& ss = *s_->ss;
    for (int t = 0; t < n_keep; ++t) {
        if (ple_on_) {
            const float* norm = normW_.as<float>() + (size_t) t * NG_HC_DIM;
            for (int c = 0; c < NG_HC_DIM; ++c) {
                float* col = s_->pleHist.as<float>() + (size_t) c * NG_HIST;
                for (int r = 0; r + 1 < NG_HIST; ++r) col[r] = col[r + 1];
                col[NG_HIST - 1] = norm[c];
            }
        }
        ss.ple_prev[0] = ss.ple_prev[1];
        ss.ple_prev[1] = last_tokens_[t];
    }
    return true;
}


// ================================================================================================ the MTP draft layer
// The NextN block's tensors under the drafter's names (tools/mtp_from_gguf.py's map): the norms copied as stored, the
// hyper-connection matrices as Q8_0 copies (the gr kernels' format), eh_proj split by input into its embedding and
// hidden halves (byte copies: a half row is whole blocks).  The indexer is not loaded: the draft attention is dense.
bool Window::mtp_nextn_tensors(const ModelFile& F, std::string& err) {
    const std::string b = "blk." + std::to_string(NL) + ".", L = "mtp.layers.0.";
    const std::pair<std::string, std::string> names[] = {
        {"mtp.pre_fc_norm_embedding.weight", "nextn.enorm.weight"}, {"mtp.pre_fc_norm_hidden.weight", "nextn.hnorm.weight"},
        {"mtp.hyper_connection_mixer.hc_norm.weight", "nextn.hc_head_norm.weight"},
        {"mtp.hyper_connection_mixer.input_mix_weight_down.weight", "nextn.hc_head_down.weight"},
        {"mtp.hyper_connection_mixer.input_mix_weight_up.weight", "nextn.hc_head_up.weight"},
        {L + "attn_hyper_connection.hc_norm.weight", "hc_attn_norm.weight"},
        {L + "attn_hyper_connection.input_mix_weight_down.weight", "hc_attn_down.weight"},
        {L + "attn_hyper_connection.input_mix_weight_up.weight", "hc_attn_up.weight"},
        {L + "attn_hyper_connection.block_inject_weight.weight", "hc_attn_inject.weight"},
        {L + "mlp_hyper_connection.hc_norm.weight", "hc_ffn_norm.weight"},
        {L + "mlp_hyper_connection.input_mix_weight_down.weight", "hc_ffn_down.weight"},
        {L + "mlp_hyper_connection.input_mix_weight_up.weight", "hc_ffn_up.weight"},
        {L + "mlp_hyper_connection.block_inject_weight.weight", "hc_ffn_inject.weight"},
        {L + "self_attn.q_proj.weight", "attn_q.weight"}, {L + "self_attn.k_proj.weight", "attn_k.weight"},
        {L + "self_attn.v_proj.weight", "attn_v.weight"}, {L + "self_attn.o_proj.weight", "attn_output.weight"},
        {L + "self_attn.q_norm.weight", "attn_q_norm.weight"}, {L + "self_attn.k_norm.weight", "attn_k_norm.weight"},
        {L + "self_attn.indexer.q_layernorm.weight", "indexer.q_norm.weight"},
        {L + "self_attn.indexer.k_layernorm.weight", "indexer.k_norm.weight"},
        {L + "mlp.gate.weight", "ffn_gate_inp.weight"}, {L + "mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight"},
        {L + "mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight"},
        {L + "mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight"},
        {L + "mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight"},
        {L + "mlp.experts.gate_up_proj", "ffn_gate_exps.weight"}, {L + "mlp.experts.up_proj", "ffn_up_exps.weight"},
        {L + "mlp.experts.down_proj", "ffn_down_exps.weight"}, {"mtp.eh_proj", "nextn.eh_proj.weight"}};
    for (const auto& [to, from] : names) {
        const ModelTensor* x = F.find(b + from);
        if (x == nullptr) { err = "metal mtp: " + F.path + " has no " + b + from; return false; }
        mtt_[to] = *x;
    }
    // the norms (F32, as stored: the GGUF's converter applied any + 1), every one in mnorm_
    size_t tot = 0;
    for (const auto& [name, x] : mtt_)
        if (name.find("norm") != std::string::npos) {
            if (x.type != ref::F32) { err = "metal mtp: " + x.name + " is not F32"; return false; }
            mnorm_off_[name] = tot;
            tot += (x.bytes + 255) / 256 * 256;
        }
    mnorm_ = cx_->alloc(tot + 256, saguaro::mem::Owner::weights);
    for (const auto& [name, off] : mnorm_off_) {
        const ModelTensor& x = mtt_.at(name);
        std::memcpy(mnorm_.as<uint8_t>() + off, (const uint8_t*) Wm_.ptr + x.offset, x.bytes);
    }
    // the copies in mq8_: the hyper-connection matrices in Q8_0, the two halves of eh_proj in its own type
    const ModelTensor eh = mtt_.at("mtp.eh_proj");
    const size_t ehr = ref::row_bytes(eh.type, 2 * N), ehh = ref::row_bytes(eh.type, N);
    if (eh.shape.size() != 2 || eh.shape[0] != (uint64_t) 2 * N || eh.shape[1] != (uint64_t) N || ehr != 2 * ehh) {
        err = "metal mtp: " + eh.name + " is not [embedding | hidden] -> hidden";
        return false;
    }
    std::vector<std::string> hcm;
    for (const auto& [name, x] : mtt_)
        if (name.find("input_mix_weight") != std::string::npos || name.find("block_inject") != std::string::npos) hcm.push_back(name);
    tot = 0;
    for (const std::string& name : hcm) {
        ModelTensor q = mtt_.at(name);
        uint64_t ne = 1;
        for (uint64_t d : q.shape) ne *= d;
        if (q.shape[0] % 32 != 0) { err = "metal mtp: " + q.name + " rows are not whole Q8_0 blocks"; return false; }
        q.type = ref::Q8_0;
        q.offset = tot;
        q.bytes = ne / 32 * 34;
        mq8t_[name] = q;
        tot += (q.bytes + 255) / 256 * 256;
    }
    for (int half = 0; half < 2; ++half) {
        ModelTensor h = eh;
        h.name = half ? "mtp.fc_hidden.weight" : "mtp.fc_embedding.weight";
        h.shape = {(uint64_t) N, (uint64_t) N};
        h.offset = tot;
        h.bytes = (uint64_t) N * ehh;
        mq8t_[h.name] = h;
        tot += (h.bytes + 255) / 256 * 256;
    }
    mq8_ = cx_->alloc(tot + 4096, saguaro::mem::Owner::weights);
    std::vector<float> tmp;
    for (const std::string& name : hcm) {
        const ModelTensor& x = mtt_.at(name);
        const uint64_t ne = mq8t_[name].bytes / 34 * 32;
        tmp.resize(ne);
        ref::dequant(x.type, (const uint8_t*) Wm_.ptr + x.offset, tmp.data(), ne);
        ref::quantize_q8_0(tmp.data(), ne, mq8_.as<uint8_t>() + mq8t_[name].offset);
    }
    for (int half = 0; half < 2; ++half) {
        uint8_t* dst = mq8_.as<uint8_t>() + mq8t_[half ? "mtp.fc_hidden.weight" : "mtp.fc_embedding.weight"].offset;
        const uint8_t* src = (const uint8_t*) Wm_.ptr + eh.offset + (half ? ehh : 0);
        for (int r = 0; r < N; ++r) std::memcpy(dst + (size_t) r * ehh, src + (size_t) r * ehr, ehh);
    }
    return true;
}

bool Window::mtp_load(const std::string& gguf_path, int max_t, std::string& err) {
    (void) max_t;
    // the model file itself (its blk.<layers> NextN block, read where the window maps it) or a GGUF of its own
    std::error_code ec;
    const bool own = std::filesystem::equivalent(gguf_path, f_.path, ec);
    if (own) {
        Wm_ = W_;   // (streaming: the dense buffer, blk.<NL>'s dense tensors included; its experts are copied below)
        mtp_nextn_ = true;
    } else {
        if (!fm_.open(gguf_path, err)) return false;
        madvise(fm_.map, fm_.map_bytes, MADV_WILLNEED);
        mtp_nextn_ = fm_.find("blk." + std::to_string(NL) + ".nextn.eh_proj.weight") != nullptr;
        if (mtp_nextn_ && !add_merged_views(fm_, err)) return false;
        size_t span = 0;
        for (const auto& kv : fm_.tensors) span = std::max<size_t>(span, kv.second.bytes);
        Wm_ = cx_->wrap(fm_.map, fm_.map_bytes, span, saguaro::mem::Owner::weights);
        if (Wm_.handle == nullptr) { err = "metal mtp: cannot wrap " + gguf_path; return false; }
    }
    if (mtp_nextn_ && !mtp_nextn_tensors(own ? f_ : fm_, err)) return false;
    if (own && stream_) {   // Qwen4-35B-A3B streamed: blk.40's experts read once into their own resident buffer (0.4-0.5 GiB)
        const char* ex[] = {"mlp.experts.gate_up_proj", "mlp.experts.up_proj", "mlp.experts.down_proj"};
        uint64_t tot = 0;
        for (const char* n : ex) tot += (mtt_.at(std::string("mtp.layers.0.") + n).bytes + 255) / 256 * 256;
        Wme_ = cx_->alloc((tot + 16383) / 16384 * 16384, saguaro::mem::Owner::weights);
        uint64_t o = 0;
        for (const char* n : ex) {
            ModelTensor& x = mtt_.at(std::string("mtp.layers.0.") + n);
            if (!st_->read(Wme_.as<uint8_t>() + o, x.bytes, x.offset)) { err = "metal mtp: reading the MTP block's experts failed"; return false; }
            x.offset = o;
            o += (x.bytes + 255) / 256 * 256;
        }
        std::fprintf(stderr, "strata metal stream: the model file's MTP block (blk.%d) keeps its experts in memory (%.2f GB)\n", NL, tot / 1e9);
    }
    if (!mtp_nextn_) {
    // vLLM's GemmaRMSNorm scales by (1 + w): the F32 norms folded once (tools/mtp_rt.py does the same for CUDA)
    size_t tot = 0;
    for (const auto& kv : fm_.tensors)
        if (kv.second.type == 0) { mnorm_off_[kv.first] = tot; tot += (kv.second.bytes + 255) / 256 * 256; }
    mnorm_ = cx_->alloc(tot + 256, saguaro::mem::Owner::weights);
    for (const auto& kv : mnorm_off_) {
        const ModelTensor& x = fm_.tensors.at(kv.first);
        const float* src = (const float*) ((const uint8_t*) fm_.map + x.offset);
        float* dst = (float*) (mnorm_.as<uint8_t>() + kv.second);
        for (uint64_t i = 0; i < x.bytes / 4; ++i) dst[i] = src[i] + 1.0f;
    }
    {
        const char* e = std::getenv("SAGUARO_METAL_MTP_Q8");
        if (!(e && std::string(e) == "0")) {
            size_t tot = 0;
            std::vector<std::string> names;
            for (const auto& kv : fm_.tensors) {
                const ModelTensor& x = kv.second;
                uint64_t ne = 1;
                for (uint64_t d : x.shape) ne *= d;
                if (x.type != ref::BF16 || x.shape.size() < 2 || x.shape[0] % 32 != 0) continue;
                ModelTensor q = x;
                q.type = ref::Q8_0;
                q.offset = tot;
                q.bytes = ne / 32 * 34;
                mq8t_[x.name] = q;
                names.push_back(x.name);
                tot += (q.bytes + 255) / 256 * 256;
            }
            mq8_ = cx_->alloc(tot + 4096, saguaro::mem::Owner::weights);
            std::vector<std::thread> th;
            const unsigned nth = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
            for (unsigned k = 0; k < nth; ++k)
                th.emplace_back([&, k] {
                    std::vector<float> tmp;
                    for (size_t i = k; i < names.size(); i += nth) {
                        const ModelTensor& x = fm_.tensors.at(names[i]);
                        const uint64_t ne = x.bytes / 2;
                        tmp.resize(ne);
                        ref::dequant(ref::BF16, (const uint8_t*) fm_.map + x.offset, tmp.data(), ne);
                        ref::quantize_q8_0(tmp.data(), ne, mq8_.as<uint8_t>() + mq8t_[names[i]].offset);
                    }
                });
            for (auto& x : th) x.join();
        }
    }
    }   // (the mtp_pack GGUF)
    lmtp_ = kcompile({strata_metal::resource("SAGUARO_METAL_ENGINE_KERNELS", "engine-msl", SAGUARO_METAL_ENGINE_KERNELS_DEFAULT) + "/mtp.metal"}, "#define NO_GGML_COMMON 1\n");
    // MU-1: the drafter's own state (its K/V and the indexer's tail/dead rows) is Owner::drafter; the window's
    // MTP scratch stays the route's default (Owner::other)
    auto A = [&](size_t bytes, saguaro::mem::Owner owner = saguaro::mem::Owner::other) { return cx_->alloc(bytes, owner); };
    // every slot's set starts at the main one's capacity: kv_resize takes each to its own as its conversation grows
    const int MAXC = (int) slots_[0]->cap, MB = MAXC / 4 + 2;
    mR_ = A(4 * MAXT * HC * N); memb_ = A(4 * MAXT * N); men_ = A(4 * MAXT * N); me2_ = A(4 * MAXT * N);
    mhn_ = A(4 * MAXT * HC * N); mh2_ = A(4 * HC * MAXT * N); midx_ = A(4 * MAXT * 640); mbo_ = A(4 * MAXT * N);
    minj_[0] = A(4 * MAXT * HC); minj_[1] = A(4 * MAXT * HC); mqids_ = A(4 * MAXT * 2051); mlm_ = A(4 * (size_t) n_vocab_);
    if (mtp_nextn_) std::memset(midx_.ptr, 0, 4 * MAXT * 640);   // (the indexer rows qsa_prep reads: none computed)
    auto act = [&](int n) { Act x; x.n = n; x.b = A(4 * ((size_t) 4 * MAXT * n + (size_t) MAXT * n / 16)); return x; };
    XEn_ = act(N); XHn_ = act(N);
    for (int i = 0; i < kMaxSlots; ++i) {   // (one set per slot: a batch slot drafts beside the others, its own K/V)
        mkq_.push_back(cx_->alloc_lazy((size_t) MAXC * 2 * 256, saguaro::mem::Owner::drafter));
        mvq_.push_back(cx_->alloc_lazy((size_t) MAXC * 2 * 256, saguaro::mem::Owner::drafter));
        mksc_.push_back(cx_->alloc_lazy(2 * (size_t) MAXC * 2 * 4, saguaro::mem::Owner::drafter));
        mvsc_.push_back(cx_->alloc_lazy(2 * (size_t) MAXC * 2 * 4, saguaro::mem::Owner::drafter));
        mtail_.push_back(A(4 * 4 * 128, saguaro::mem::Owner::drafter));
        mdead_.push_back(A(4 * 128, saguaro::mem::Owner::drafter));
        mpooled_.push_back(cx_->alloc_lazy(4 * (size_t) MB * 128, saguaro::mem::Owner::drafter));
    }
    {
        std::string vp;
        // the subset setup put beside the draft layer (--draft-vocab: <mtp>/rt/draft_vocab.bin, as CUDA reads it),
        // else the repository's default
        const std::string beside = gguf_path.substr(0, gguf_path.find_last_of('/') + 1) + "rt/draft_vocab.bin";
        if (const char* e = std::getenv("SAGUARO_METAL_DRAFT_VOCAB")) vp = e;
        else if (FILE* t = std::fopen(beside.c_str(), "rb")) { std::fclose(t); vp = beside; }
        else vp = strata_metal::resource(nullptr, "data", SAGUARO_METAL_DATA_DEFAULT) + "/draft_vocab.bin";
        FILE* f = vp == "full" ? nullptr : std::fopen(vp.c_str(), "rb");
        if (f) {
            int32_t id;
            while (std::fread(&id, 4, 1, f) == 1) if (id >= 0 && id < n_vocab_) dvocab_.push_back(id);
            std::fclose(f);
        }
        if (!dvocab_.empty()) {
            const ModelTensor& h = T("output.weight");
            const size_t rb = ref::row_bytes(h.type, N);
            mhead_ = A(dvocab_.size() * rb + 4096);
            for (size_t i = 0; i < dvocab_.size(); ++i)
                std::memcpy(mhead_.as<uint8_t>() + i * rb, (const uint8_t*) W_.ptr + h.offset + (size_t) dvocab_[i] * rb, rb);
            mhead_t_ = h;
            mhead_t_.offset = 0;
            mhead_t_.shape = {(uint64_t) N, (uint64_t) dvocab_.size()};
            mhead_t_.bytes = dvocab_.size() * rb;
        }
    }
    mtp_on_ = true;
    {
        const int ty = T("token_embd.weight").type;
        const int ok_types[] = {30, 8, 2, 6, 20, 23, 42, 21, 11, 12, 13, 14, 18};
        const char* e = std::getenv("SAGUARO_METAL_MTP_CHAIN");
        chain_ = !(e && std::string(e) == "0") && std::find(std::begin(ok_types), std::end(ok_types), ty) != std::end(ok_types);
        if (chain_) {
            lchain_ = kcompile({"quant.metal", "units.metal", strata_metal::resource("SAGUARO_METAL_ENGINE_KERNELS", "engine-msl", SAGUARO_METAL_ENGINE_KERNELS_DEFAULT) + "/mtp_chain.metal"});
            dout_ = A(4 * MAXT); dprob_ = A(4 * MAXT); posv_ = A(4 * N);
            for (int i = 0; i < N; ++i) posv_.as<float>()[i] = (float) i;
            dmap_ = A(4 * std::max<size_t>(1, dvocab_.size()));
            if (!dvocab_.empty()) std::memcpy(dmap_.as<int32_t>(), dvocab_.data(), 4 * dvocab_.size());
            // parity: a few tokens' embeddings, GPU vs the host's dequant (the per-step path's)
            const ModelTensor& te = T("token_embd.weight");
            const size_t rb = ref::row_bytes(te.type, N);
            const int32_t probe[MAXT] = {0, 1, 271, 760, 6511, 11751, 100000, (int32_t) n_vocab_ - 1};
            double worst = 0.0;
            std::vector<float> ref_row(N);
            for (int k = 0; k < MAXT; ++k) {
                dout_.as<int32_t>()[0] = probe[k];
                std::vector<mtl::Dispatch> ds;
                nb_ = false;
                mtl::Dispatch d;
                d.p = P(lchain_, "mtp_embed_" + std::to_string(ty), {}, "mtp_embed_" + std::to_string(ty));
                struct EmbArgs { uint32_t n, row_bytes, j; } ea{(uint32_t) N, (uint32_t) rb, 0};
                d.args = {mtl::Arg::B(W_, te.offset), mtl::Arg::B(dout_), mtl::Arg::B(posv_), mtl::Arg::B(memb_), mtl::Arg::V(ea)};
                d.tg[0] = 256;
                push(ds, d);
                cx_->run_graph(ds);
                ref::dequant(te.type, (const uint8_t*) W_.ptr + te.offset + (size_t) probe[k] * rb, ref_row.data(), N);
                for (int i = 0; i < N; ++i) worst = std::max(worst, (double) std::fabs(ref_row[i] - memb_.as<float>()[i]));
            }
            std::fprintf(stderr, "strata metal: MTP draft round in one command buffer (embedding type %d on the GPU: max "
                                 "|GPU - host| %.3g over %d rows)\n", ty, worst, MAXT);
            if (worst > 1e-6) {
                std::fprintf(stderr, "strata metal: the GPU embedding differs from the host's: a command buffer per step\n");
                chain_ = false;
            }
        }
    }
    if (mtp_nextn_)
        std::fprintf(stderr, "strata metal: MTP draft layer from %sblk.%d of %s (the NextN block: %zu norms as stored, the "
                             "hidden norm per stream), draft head over %s tokens\n", own ? "the model file's " : "",
                     NL, gguf_path.c_str(), mnorm_off_.size(), dvocab_.empty() ? "all" : std::to_string(dvocab_.size()).c_str());
    else
        std::fprintf(stderr, "strata metal: MTP draft layer from %s (%.2f GB, %zu norms folded), draft head over %s tokens\n",
                     gguf_path.c_str(), fm_.file_bytes / 1e9, mnorm_off_.size(),
                     dvocab_.empty() ? "all" : std::to_string(dvocab_.size()).c_str());
    return true;
}

void Window::gr_read_m(std::vector<mtl::Dispatch>& ds, const std::string& pre, mtl::Buffer& Rb, const mtl::Buffer& bo,
                       const mtl::Buffer& inj_in, const mtl::Buffer& inj_out, bool apply, const Act& out, bool final_,
                       int ntok) {
    const ModelTensor& tdn = TQ(pre + ".input_mix_weight_down.weight");
    const ModelTensor& tup = TQ(pre + ".input_mix_weight_up.weight");
    const ModelTensor& tin = final_ ? tdn : TQ(pre + ".block_inject_weight.weight");
    const bool q8 = tdn.type == ref::Q8_0 && tup.type == ref::Q8_0 && tin.type == ref::Q8_0;
    const mtl::Buffer& WB = q8 ? mq8_ : Wm_;
    GrArgs a{N, HC, LR, (uint32_t) ntok, apply ? 1u : 0u, eps_};
    mtl::Dispatch d1;
    d1.p = P(lib_, "gr_norm", {}, "gr_norm");
    d1.args = {mtl::Arg::B(Rb), mtl::Arg::B(bo), mtl::Arg::B(inj_in), mtl::Arg::B(mnorm_, NM(pre + ".hc_norm.weight")),
               mtl::Arg::B(xn_), mtl::Arg::V(a)};
    d1.grid[0] = HC; d1.grid[1] = ntok; d1.tg[0] = 256;
    push(ds, d1);
    mtl::Dispatch d2;
    const char* dn = q8 ? "gr_down_q8_8_8" : "gr_down_8_8";
    d2.p = P(lib_, dn, mtl::Constants().i(1, ntok), std::string(dn) + "#" + std::to_string(ntok));
    d2.args = {mtl::Arg::B(WB, tdn.offset), mtl::Arg::B(WB, tin.offset), mtl::Arg::B(xn_), mtl::Arg::B(lo_),
               mtl::Arg::B(inj_out), mtl::Arg::V(a)};
    d2.grid[0] = LR + HC; d2.tg[0] = 256;
    push(ds, d2);
    mtl::Dispatch d3;
    const char* up = q8 ? "gr_up_q8" : "gr_up";
    d3.p = P(lib_, up, mtl::Constants().i(1, ntok), std::string(up) + "#" + std::to_string(ntok));
    GrArgs au = a;
    au.n_tok = MAXT;
    d3.args = {mtl::Arg::B(WB, tup.offset), mtl::Arg::B(lo_), mtl::Arg::B(xn_), mtl::Arg::B(out.b), mtl::Arg::V(au)};
    d3.grid[0] = N / 16; d3.tg[0] = 256;
    push(ds, d3);
}

void Window::mtp_encode(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& srcR, size_t src_off, int n, const int32_t* tokens,
                        int64_t cell0, bool full, int erow, int step, int kvslot) {
    struct RmsArgs { uint32_t n; float eps; uint32_t wrows; };
    struct XpArgs { uint32_t n, n_tok, plane_tok, stride; };
    struct CombArgs { uint32_t n, hc, n_tok, h_stride; };
    // (a round's steps and the slots' K/V sets are both bounded: mqids_ has MAXT rows, mtp_load one set per slot)
    if (step < 0 || step >= MAXT) step = 0;
    if (kvslot < 0 || kvslot >= (int) mkq_.size()) kvslot = 0;
    // ---- the embedding rows (host tokens: dequantized on the CPU into the shared buffer)
    const ModelTensor& te = T("token_embd.weight");
    const size_t rb = ref::row_bytes(te.type, N);
    if (tokens)
        for (int i = 0; i < n; ++i)
            ref::dequant(te.type, (const uint8_t*) W_.ptr + te.offset + (size_t) tokens[i] * rb,
                         (membp_ ? *membp_ : memb_).as<float>() + (size_t) (erow + i) * N, N);
    const std::string L = "mtp.layers.0.";
    // wrows: the weight's rows (row r scales by row r % wrows: one per hyper-connection stream, else 1)
    auto rms = [&](const mtl::Buffer& x, size_t xo, const std::string& w, mtl::Buffer& y, int width, int rows, int wrows = 1) {
        mtl::Dispatch d;
        d.p = P(lmtp_, "mtp_rms", {}, "mtp_rms");
        RmsArgs a{(uint32_t) width, eps_, (uint32_t) wrows};
        d.args = {mtl::Arg::B(x, xo), mtl::Arg::B(mnorm_, NM(w)), mtl::Arg::B(y), mtl::Arg::V(a)};
        d.grid[0] = rows; d.tg[0] = 256;
        push(ds, d);
    };
    auto xp = [&](const mtl::Buffer& x, size_t xo, const Act& out, int width, int rows, int stride) {
        mtl::Dispatch d;
        d.p = P(lmtp_, "mtp_xprep", {}, "mtp_xprep");
        XpArgs a{(uint32_t) width, (uint32_t) rows, MAXT, (uint32_t) stride};
        d.args = {mtl::Arg::B(x, xo), mtl::Arg::B(out.b), mtl::Arg::V(a)};
        d.grid[0] = (width / 16 * rows + 255) / 256; d.tg[0] = 256;
        push(ds, d);
    };
    auto gm = [&](const std::string& name, const Act& x, const mtl::Buffer& y, size_t y_stride, int rows, size_t y_off = 0) {
        // a GEMV on the MTP model's tensor (the window's gemv() reads the main model's buffer)
        const ModelTensor& tt = TQ(name);
        if (mtp_nextn_) { gemv(ds, tt, x, y, y_stride, rows, y_off, &MB(name)); return; }   // (the trunk's tiles for its types)
        const int n_in = (int) tt.shape[0], n_out = tt.shape.size() > 1 ? (int) tt.shape[1] : 1, ty = tt.type;
        int Lq = 16, Rr = 1, S = 4, K = 1;
        if (n_in >= ZV) { Lq = 32; Rr = 1; S = 8; K = 2; }
        else if (n_in == NFF) { Lq = 8; Rr = 1; S = 4; K = 1; }
        else if (n_out <= NFF || ty == ref::Q2_0 || ty == ref::BF16) { Lq = 32; Rr = 1; S = 4; K = 1; }
        const std::string fn = "gemv_" + std::to_string(ty) + "_" + std::to_string(Lq) + "_" + std::to_string(Rr) + "_" +
                               std::to_string(S) + "_" + std::to_string(K);
        GemvArgs a{(uint32_t) n_in, (uint32_t) n_out, (uint32_t) rows, (uint32_t) ref::row_bytes(ty, n_in), (uint32_t) n_in,
                   (uint32_t) y_stride};
        mtl::Dispatch d;
        d.p = P(lib_, fn, mtl::Constants().i(0, rows), fn + "#" + std::to_string(rows));
        d.args = {mtl::Arg::B(MB(name), tt.offset), mtl::Arg::B(x.b, x.plane_bytes() * xkind(ty)),
                  mtl::Arg::B(x.b, x.plane_bytes() * 4), mtl::Arg::B(y, y_off), mtl::Arg::V(a)};
        const int rpt = (S / K) * (32 / Lq) * Rr;
        d.grid[0] = (n_out + rpt - 1) / rpt; d.tg[0] = S * 32;
        push(ds, d);
    };
    // ---- e = fc_embedding(rms(embed(tok)) * (1 + w)),  h = fc_hidden per stream (rms_10240(R) * (1 + w)),  R = h + e
    rms(membp_ ? *membp_ : memb_, (size_t) erow * N * 4, "mtp.pre_fc_norm_embedding.weight", men_, N, n);
    xp(men_, 0, XEn_, N, n, N);
    gm("mtp.fc_embedding.weight", XEn_, me2_, N, n);
    // the hidden norm: one RMS over the streams (Qwen3.8-Flash-Next's drafter), or one per stream (llama.cpp's qwen4exp)
    if (mtp_nextn_) rms(srcR, src_off, "mtp.pre_fc_norm_hidden.weight", mhn_, N, n * HC, HC);
    else rms(srcR, src_off, "mtp.pre_fc_norm_hidden.weight", mhn_, HC * N, n);
    for (int c = 0; c < HC; ++c) {
        xp(mhn_, (size_t) c * N * 4, XHn_, N, n, HC * N);
        gm("mtp.fc_hidden.weight", XHn_, mh2_, N, n, (size_t) c * MAXT * N * 4);
    }
    {
        mtl::Dispatch d;
        d.p = P(lmtp_, "mtp_combine", {}, "mtp_combine");
        CombArgs a{N, HC, (uint32_t) n, (uint32_t) (MAXT * N)};
        d.args = {mtl::Arg::B(mh2_), mtl::Arg::B(me2_), mtl::Arg::B(mR_), mtl::Arg::V(a)};
        d.grid[0] = (n * HC * N + 255) / 256; d.tg[0] = 256;
        push(ds, d);
    }
    // ---- the attention hyper-connection, K/V (and the indexer keys) into the layer's own cache
    gr_read_m(ds, L + "attn_hyper_connection", mR_, mbo_, minj_[1], minj_[0], false, XA_, false, n);
    // the projections run beside each other (nb_ = true right before each one that is pushed); qsa_prep below reads
    // kcur_ / vcur_ (and qfull_), so it must stay behind a barrier.  mac-mtp-stable: with the NextN block (no indexer
    // projection) and full == false (the catch-up rows, mtp_prefill) the `nb_ = true` after v_proj used to be left
    // set, and qsa_prep ran beside the K and V GEMVs - the drafter's K/V cells took whatever kcur_ / vcur_ held at
    // that moment, the drafts changed from start to start, and so did the window shapes and the greedy answer
    gm(L + "self_attn.k_proj.weight", XA_, kcur_, 512, n);
    nb_ = true;
    gm(L + "self_attn.v_proj.weight", XA_, vcur_, 512, n);
    if (!mtp_nextn_) {
        nb_ = true;
        gm(L + "self_attn.indexer.index_qk_proj.weight", XA_, midx_, 640, n);   // (no reader: dense attention)
    }
    if (full) {
        nb_ = true;
        gm(L + "self_attn.q_proj.weight", XA_, qfull_, QG, n);
    }
    nb_ = false;   // (push leaves it false already; said here because qsa_prep's barrier is what this block is about)
    QsaArgs qa{(uint32_t) cell0, 0, (uint32_t) s_->cap, (uint32_t) n, eps_};
    {
        mtl::Dispatch d;
        d.p = P(lqsa_, "qsa_prep", qsa_c(), qsa_k());
        d.args = {mtl::Arg::B(qfull_), mtl::Arg::B(kcur_), mtl::Arg::B(vcur_), mtl::Arg::B(midx_), mtl::Arg::B(midx_, 512 * 4),
                  mtl::Arg::B(mnorm_, NM(L + "self_attn.q_norm.weight")), mtl::Arg::B(mnorm_, NM(L + "self_attn.k_norm.weight")),
                  mtl::Arg::B(mnorm_, NM(L + "self_attn.indexer.q_layernorm.weight")),
                  mtl::Arg::B(mnorm_, NM(L + "self_attn.indexer.k_layernorm.weight")),
                  mtl::Arg::B(cs_), mtl::Arg::B(qcur_), mtl::Arg::B(qidx_), mtl::Arg::B(mkq_[(size_t) kvslot]),
                  mtl::Arg::B(mvq_[(size_t) kvslot]), mtl::Arg::B(mksc_[(size_t) kvslot]),
                  mtl::Arg::B(mvsc_[(size_t) kvslot]), mtl::Arg::B(mtail_[(size_t) kvslot]),
                  mtl::Arg::B(mdead_[(size_t) kvslot]), mtl::Arg::B(mpooled_[(size_t) kvslot]),
                  mtl::Arg::V(qa), mtl::Arg::B(mrope_)};
        d.grid[0] = qprep(); d.grid[1] = n; d.tg[0] = 256;
        push(ds, d);
    }
    if (!full) return;
    // ---- dense attention over the window of cells up to this one (the draft layer's rule), the output gate, o_proj
    {
        int* ids = mqids_.as<int>() + (size_t) step * 2051;
        const int64_t first = std::max<int64_t>(0, cell0 - 2050);
        for (int64_t c = first; c <= cell0; ++c) ids[c - first] = (int) c;
        mtl::Dispatch at;
        at.p = P(lqsa_, "qsa_attn", {}, "qsa_attn");
        at.args = {mtl::Arg::B(qcur_), mtl::Arg::B(mkq_[(size_t) kvslot]), mtl::Arg::B(mvq_[(size_t) kvslot]),
                   mtl::Arg::B(mksc_[(size_t) kvslot]), mtl::Arg::B(mvsc_[(size_t) kvslot]),
                   mtl::Arg::B(mqids_, (size_t) step * 2051 * 4), mtl::Arg::B(part_), mtl::Arg::V(qa)};
        at.grid[0] = 33; at.grid[1] = 2; at.grid[2] = 1; at.tg[0] = 256;
        push(ds, at);
        mtl::Dispatch m;
        m.p = P(lqsa_, "qsa_merge", {}, "qsa_merge");
        QsaArgs am = qa;
        am.n_tok = MAXT;
        m.args = {mtl::Arg::B(part_), mtl::Arg::B(qfull_), mtl::Arg::B(XQ_.b), mtl::Arg::V(am)};
        m.grid[0] = NQH; m.grid[1] = 1; m.tg[0] = 256;
        push(ds, m);
        gm(L + "self_attn.o_proj.weight", XQ_, mbo_, N, 1);
    }
    // ---- the MLP hyper-connection (the attention write folded in), the MoE, the write + final mixer, the head
    gr_read_m(ds, L + "mlp_hyper_connection", mR_, mbo_, minj_[0], minj_[1], true, XF_, false, 1);
    gm(L + "mlp.gate.weight", XF_, logits_, NEXP, 1);
    nb_ = true;
    gm(L + "mlp.shared_expert.gate_proj.weight", XF_, gsh_, NFF, 1);
    nb_ = true;
    gm(L + "mlp.shared_expert.up_proj.weight", XF_, ush_, NFF, 1);
    nb_ = true;
    gm(L + "mlp.shared_expert_gate.weight", XF_, sg_, 1, 1);
    {
        MoeArgs a{};
        const ModelTensor &tgu = TM(L + "mlp.experts.gate_up_proj"), &td = TM(L + "mlp.experts.down_proj");
        a.gu_row = (uint32_t) ref::row_bytes(tgu.type, N);
        a.d_row = (uint32_t) ref::row_bytes(td.type, NFF);
        a.gate_off = tgu.offset;
        a.up_off = tgu.offset + (uint64_t) NFF * a.gu_row;   // [gate rows | up rows] per expert
        a.down_off = td.offset;
        a.gu_stride = (uint64_t) a.gu_row * 2 * NFF;
        a.d_stride = (uint64_t) a.d_row * N;
        size_t ebase = 0;
        if (mtp_nextn_) {   // the GGUF's own layout: gate and up apart; bound at the first of the three (a chunked file)
            const ModelTensor& tu = TM(L + "mlp.experts.up_proj");
            if (tu.type != tgu.type) { std::fprintf(stderr, "strata metal: the MTP block's gate and up types differ\n"); std::exit(2); }
            a.up_off = tu.offset;
            a.gu_stride = (uint64_t) a.gu_row * NFF;
            if (Wm_.chunks && !Wme_.handle) {
                ebase = (size_t) std::min({a.gate_off, a.up_off, a.down_off});
                a.gate_off -= ebase; a.up_off -= ebase; a.down_off -= ebase;
            }
        }
        a.n_embd = N; a.n_ff = NFF; a.n_tok = 1; a.topk = TOPK; a.n_expert = NEXP;
        const bool dq2 = td.type == ref::Q2_0;
        const int gl = 32, gr = 1, gs = 4, ds_ = 4;
        // the down tile: Q2_0 8,1; else 4,2 - but on the M4 (no M5 layout) Q5_1 4,1 and Q8_0 8,1 (4,2 spills there:
        // 24-36 GB/s, mac-kern 513fc615)
        const bool m4 = !m5_layout();
        const int dl = dq2 || (m4 && td.type == ref::Q8_0) ? 8 : 4,
                  dr = dq2 || (m4 && (td.type == ref::Q8_0 || td.type == ref::Q5_1)) ? 1 : 2;
        a.gx_gu = NFF / (gs * (32 / gl) * gr);
        a.gx_dn = N / (ds_ * (32 / dl) * dr);
        mtl::Dispatch r;
        r.p = P(lib_, "moe_route", {}, "moe_route");
        r.args = {mtl::Arg::B(logits_), mtl::Arg::B(ids_), mtl::Arg::B(wts_), mtl::Arg::B(plan_), mtl::Arg::V(a)};
        r.tg[0] = NEXP;
        push(ds, r);
        {
            GlueArgs ga{NFF, MAXT, N, TOPK};
            mtl::Dispatch d;
            d.p = P(lib_, "swiglu_prep", {}, "swiglu_prep");
            d.args = {mtl::Arg::B(gsh_), mtl::Arg::B(ush_), mtl::Arg::B(XH_.b), mtl::Arg::V(ga)};
            d.grid[0] = NFF / 16; d.grid[1] = 1; d.tg[0] = 16;
            nb_ = true;
            push(ds, d);
        }
        const std::string gun = "moe_gu_" + std::to_string(tgu.type) + "_" + std::to_string(gl) + "_" + std::to_string(gr) +
                                "_" + std::to_string(gs);
        const std::string dnn = "moe_down_" + std::to_string(dq2 ? 142 : td.type) + "_" + std::to_string(dl) + "_" +
                                std::to_string(dr) + "_" + std::to_string(ds_);
        mtl::Dispatch g;
        g.p = P(lib_, gun, mtl::Constants().b(23, metal_ctab()), gun + (metal_ctab() ? "#ct" : ""));
        const mtl::Buffer& EWm = Wme_.handle ? Wme_ : Wm_;   // (streaming: the MTP block's experts in their own buffer)
        g.args = {mtl::Arg::B(EWm, ebase), mtl::Arg::B(XF_.b, XF_.plane_bytes() * xkind(tgu.type)), mtl::Arg::B(h_), mtl::Arg::B(plan_),
                  mtl::Arg::V(a), mtl::Arg::B(XF_.b, XF_.plane_bytes() * 4)};
        g.tg[0] = 32 * gs;
        g.indirect = &plan_;
        g.ind_off = P_IGU * 4;
        push(ds, g);
        nb_ = true;
        gm(L + "mlp.shared_expert.down_proj.weight", XH_, ysh_, N, 1);
        mtl::Dispatch dd;
        dd.p = P(lib_, dnn, {}, dnn);
        dd.args = {mtl::Arg::B(EWm, ebase), mtl::Arg::B(h_), mtl::Arg::B(ye_), mtl::Arg::B(plan_), mtl::Arg::V(a), mtl::Arg::B(h_)};
        dd.tg[0] = 32 * ds_;
        dd.indirect = &plan_;
        dd.ind_off = P_IDN * 4;
        push(ds, dd);
        GlueArgs ca{N, 1, N, TOPK};
        mtl::Dispatch cb;
        cb.p = P(lib_, "moe_combine_sh", {}, "moe_combine_sh");
        cb.args = {mtl::Arg::B(ye_), mtl::Arg::B(plan_), mtl::Arg::B(ysh_), mtl::Arg::B(sg_), mtl::Arg::B(mbo_), mtl::Arg::V(ca)};
        cb.grid[0] = (N + 255) / 256; cb.tg[0] = 256;
        push(ds, cb);
    }
    // the layer's write (R updated in place: the next draft step's input residual) and the final mixer
    gr_read_m(ds, "mtp.hyper_connection_mixer", mR_, mbo_, minj_[1], minj_[0], true, XA_, true, 1);
    const int64_t nv = dvocab_.empty() ? n_vocab_ : (int64_t) dvocab_.size();
    if (dvocab_.empty()) gemv(ds, T("output.weight"), XA_, mlm_, (size_t) n_vocab_, 1);
    else gemv(ds, mhead_t_, XA_, mlm_, (size_t) nv, 1, 0, &mhead_);
    {
        ArgArgs a{(uint32_t) nv, 120};
        mtl::Dispatch d1, d2;
        d1.p = P(lsmp_, "argmax_part", {}, "argmax_part");
        d1.args = {mtl::Arg::B(mlm_), mtl::Arg::B(apv_), mtl::Arg::B(api_), mtl::Arg::V(a)};
        d1.grid[0] = 120; d1.grid[1] = 1; d1.tg[0] = 256;
        push(ds, d1);
        d2.p = P(lsmp_, "argmax_final", {}, "argmax_final");
        d2.args = {mtl::Arg::B(apv_), mtl::Arg::B(api_), mtl::Arg::B(tokout_), mtl::Arg::V(a)};
        d2.grid[0] = 1; d2.tg[0] = 256;
        push(ds, d2);
    }
}

// the prompt's K/V: cell cell0 + i pairs the main window's final residual row i with the token at cell0 + i + 1
bool Window::mtp_prefill(const strata::core::QsaState* kv, const int32_t* next_tokens, int64_t n, int64_t cell0,
                         std::string& err) {
    if (!mtp_on_) { err = "metal mtp: not loaded"; return false; }
    // the slot whose drafter this is: its own K/V, its own capacity (a batch slot's conversation grows beside the
    // main one's).  kv == nullptr or unregistered: the window's current slot, as before
    const int mi = mtp_slot_of(kv);
    Slot* was = s_;
    if (mi >= 0) s_ = slots_[(size_t) mi].get();
    kv_fit(cell0, std::min<int64_t>(max_cells_, cell0 + n + 1));
    // the shared table, not the slot's own positions: this runs while the prompt is being read, and the host sets the
    // slot's SlotRope only when that read ends - bix_of(s_) here would be the slot's previous conversation
    mrope_sync(cell0, n);
    // every group of MAXT rows in one command buffer: the embedding rows of all of them in mpemb_ (row c + i)
    if ((int64_t) mpemb_rows_ < n) {
        if (mpemb_rows_ > 0) cx_->free(mpemb_);
        mpemb_rows_ = (size_t) std::max<int64_t>(n, 64);
        mpemb_ = cx_->alloc(4 * mpemb_rows_ * N, saguaro::mem::Owner::scratch);
    }
    membp_ = &mpemb_;
    std::vector<mtl::Dispatch> ds;
    nb_ = false;
    for (int64_t c = 0; c < n; c += MAXT) {
        const int k = (int) std::min<int64_t>(MAXT, n - c);
        mtp_encode(ds, mpsrc_ ? *mpsrc_ : mtp_src_ ? *mtp_src_ : R_, (size_t) c * HC * N * 4, k, next_tokens + c,
                   cell0 + c, false, (int) c, 0, mi < 0 ? 0 : mi);
    }
    membp_ = nullptr;
    cx_->run_graph(ds);
    s_ = was;
    return true;
}

void Window::mtp_pick(std::vector<mtl::Dispatch>& ds, int j, bool embed) {
    struct PickArgs { uint32_t nv, j, use_map; };
    const int64_t nv = dvocab_.empty() ? n_vocab_ : (int64_t) dvocab_.size();
    mtl::Dispatch d;
    d.p = P(lchain_, "mtp_pick", {}, "mtp_pick");
    PickArgs pa{(uint32_t) nv, (uint32_t) j, dvocab_.empty() ? 0u : 1u};
    d.args = {mtl::Arg::B(mlm_), mtl::Arg::B(tokout_), mtl::Arg::B(dmap_), mtl::Arg::B(dout_), mtl::Arg::B(dprob_),
              mtl::Arg::V(pa)};
    d.tg[0] = 1024;
    push(ds, d);
    if (!embed) return;
    const ModelTensor& te = T("token_embd.weight");
    struct EmbArgs { uint32_t n, row_bytes, j; } ea{(uint32_t) N, (uint32_t) ref::row_bytes(te.type, N), (uint32_t) j};
    mtl::Dispatch e;
    const std::string fn = "mtp_embed_" + std::to_string(te.type);
    e.p = P(lchain_, fn, {}, fn);
    e.args = {mtl::Arg::B(W_, te.offset), mtl::Arg::B(dout_), mtl::Arg::B(posv_), mtl::Arg::B(memb_), mtl::Arg::V(ea)};
    e.tg[0] = 256;
    push(ds, e);
}

// One round (mtp.hpp's draft()): the window's rows 0..a-1 caught up (K/V), then the full layer on row a (draft 0) and
// on its own output for the next drafts.  By default the whole round is one command buffer (the pick, its
// probability and the next step's embedding on the GPU); SAGUARO_METAL_MTP_CHAIN=0: a command buffer per step, the
// host picking and dequantizing.  The embedding rows: the catch-up's at memb_ rows 0..a-1, draft 0's at row a.
bool Window::mtp_draft(const strata::core::QsaState* kv, int Tn, const int32_t* tokens, int64_t p, int a, int max_steps,
                       int32_t* drafts, float* probs, float min_p, int* n_drafts, std::string& err) {
    if (!mtp_on_) { err = "metal mtp: not loaded"; return false; }
    (void) Tn;
    // the slot whose drafter this is: its own K/V, its own capacity, and its own rows in R_ (a batch window's group
    // starts at mtp_row0; alone, at 0).  kv == nullptr or unregistered: the window's current slot, as before
    const int mi = mtp_slot_of(kv);
    Slot* was = s_;
    if (mi >= 0) s_ = slots_[(size_t) mi].get();
    const int64_t row0 = s_->mtp_row0;
    const size_t r0 = (size_t) row0 * HC * N * 4;
    kv_fit(p, std::min<int64_t>(max_cells_, p + a + max_steps + 2));
    mrope_sync(p, a + max_steps + 1, bix_of(s_));
    int n = 0;
    int32_t tok = tokens[a];
    if (chain_ && max_steps > 0) {
        std::vector<mtl::Dispatch> ds;
        nb_ = false;
        if (a > 0) mtp_encode(ds, R_, r0, a, tokens, p, false, 0, 0, mi < 0 ? 0 : mi);
        mtp_encode(ds, R_, r0 + (size_t) a * HC * N * 4, 1, &tok, p + a, true, a, 0, mi < 0 ? 0 : mi);
        mtp_pick(ds, 0, max_steps > 1);
        for (int j = 1; j < max_steps; ++j) {
            mtp_encode(ds, mR_, 0, 1, nullptr, p + a + j, true, 0, j, mi < 0 ? 0 : mi);
            mtp_pick(ds, j, j + 1 < max_steps);
        }
        cx_->run_graph(ds);
        for (int j = 0; j < max_steps; ++j) {
            const float pj = dprob_.as<float>()[j];
            drafts[j] = dout_.as<int32_t>()[j];
            if (probs) probs[j] = pj;
            ++n;
            if (min_p > 0.0f && pj < min_p) break;
        }
        if (n_drafts) *n_drafts = n;
        s_ = was;
        return true;
    }
    for (int j = 0; j < max_steps; ++j) {
        std::vector<mtl::Dispatch> ds;
        nb_ = false;
        if (j == 0) {
            if (a > 0) mtp_encode(ds, R_, r0, a, tokens, p, false, 0, 0, mi < 0 ? 0 : mi);
            mtp_encode(ds, R_, r0 + (size_t) a * HC * N * 4, 1, &tok, p + a, true, a, 0, mi < 0 ? 0 : mi);
        } else {
            mtp_encode(ds, mR_, 0, 1, &tok, p + a + j, true, 0, j, mi < 0 ? 0 : mi);
        }
        cx_->run_graph(ds);
        const int32_t di = tokout_.as<int32_t>()[0];
        const int32_t d = dvocab_.empty() ? di : dvocab_[(size_t) di];
        // the draft's probability: softmax of the draft head's logits at the pick
        const float* lg = mlm_.as<float>();
        const float mx = lg[di];
        const int64_t nv = dvocab_.empty() ? n_vocab_ : (int64_t) dvocab_.size();
        double s = 0.0;
        for (int64_t i = 0; i < nv; ++i) s += std::exp((double) (lg[i] - mx));
        const float pj = (float) (1.0 / s);
        drafts[j] = d;
        if (probs) probs[j] = pj;
        tok = d;
        ++n;
        if (min_p > 0.0f && pj < min_p) break;
    }
    if (n_drafts) *n_drafts = n;
    s_ = was;
    return true;
}

bool Window::copy_logits(int t, float* host) const {
    if (t < 0 || t >= last_T_) return false;
    std::memcpy(host, lm_.as<float>() + (size_t) t * n_vocab_, (size_t) n_vocab_ * 4);
    return true;
}


// ================================================================================== prompts through the matrix units
// A prompt chunk of T rows (mac-kern's tests/prompt_chain.cpp, on the engine's state): every dense matrix dequantized
// to fp16 once a chunk and multiplied on the matrix units (MPP), the GDN scan, QSA over the chunk, the routed experts
// as grouped GEMMs (v2 on the M4, v3 on the M5).  The GDN state, the conv history, the K/V and indexer cells and the
// PLE history are the decode window's own, so decoding goes on from them.  With SSD streaming the experts of a layer
// are put in place at the layer's handshake (the arena's misses) and the next layer's are streamed in behind it.
// SAGUARO_METAL_PROMPT_GEMM=0: prompts through the decode window (8 rows at a time).  Its numerics differ from the
// window's (fp16 operands): SAGUARO_METAL_PROMPT_GEMM_MIN (default 64) keeps shorter prompts on the window path.
namespace {
struct PgDq { uint32_t n_in, n_out, row_bytes, perm; };
struct PgGemm { int M, N, K, pad; };
struct PgEpi { uint32_t n_tok, n_embd, hc, hc_lr; };
struct PgGdnP { uint32_t n_tok, h_k, h_v, channels; float eps; uint32_t f32; };
struct PgPlan { uint32_t n_ent, topk, n_expert, tm, n_blocks; };
struct PgMm { uint64_t gate_off, up_off, down_off, gu_stride, d_stride; uint32_t gu_row, d_row, n_embd, n_ff; };
int pg_unit(int t) { return t == ref::Q2_0 || t == ref::IQ3_S || t == ref::BF16 || t == ref::F32 ? 16 : 32; }
// (gu2_tn, gu2_tile, dn2_tile: chain_load.hpp)
}  // namespace

struct Window::PromptGemm {
    int MT = 0, QS = 256, TM = 16, maxrows = 0, nblk_max = 0;
    int lib = -1, lgdn = -1, lqsa = -1;
    bool k4 = false, gu_v3 = false, dn_v3 = false, flash = false;
    mtl::Buffer R, bo, inj[2], xnh, V, loh, mixed, mixh, qkv, z, al, be, ygh, gqn, gkn, gvc, ggb, gkq, go, yg, qfull, kcur, vcur,
        iqr, ikr, qcur, qcurh, qidx, scores, qids, part, XQ, xqh, logits, ids, wts, bcnt, boff, eoff, tiles, meta, stok, sw, pos,
        XS, HS, YE, yr, gsh, ush, hh, ys, sgv, emb, embh, pkey, pval, keyn, qn, gated, normW;
    mtl::Buffer WD, WU, Wqkv, Wz, Wal, Wbe, Wout, Wq, Wk, Wv, Wiq, Wik, Wr, Wsg, Wshg, Wshu, Wshd, Wpk, Wpv;
    mtl::Buffer mixr;   // Gyro: the rotated gate/up input rows [MT][N]
};

int Window::prompt_chunk_rows() const { return pg_ ? pg_->MT : 0; }

bool Window::prompt_gemm_on(int64_t n) const {
    static const bool on = [] {
        const char* e = std::getenv("SAGUARO_METAL_PROMPT_GEMM");
        return e ? std::string(e) != "0" : true;
    }();
    static const int64_t mn = [] {
        const char* e = std::getenv("SAGUARO_METAL_PROMPT_GEMM_MIN");
        return e ? (int64_t) std::atoll(e) : (int64_t) 64;
    }();
    return on && n >= mn && pg_ != nullptr;
}

// The rows of a prompt chunk (the GEMM path's buffers, made later by prompt_gemm_init; the serve loop's prompt pieces
// are cut to it - Prefill::init on Metal).
int Window::prompt_chunk_planned() const {
    const char* ec = std::getenv("SAGUARO_METAL_PROMPT_CHUNK");
    // Streaming: every chunk makes one pass over the layer's experts that are not in the arena, so a longer chunk
    // streams each expert fewer times. M5 Max, UD-Q5, warm: 1024 -> 700 tok/s at 4K, 2048 -> 920, 4096 -> 1,100 (32K the
    // same). The longer chunk's buffers (4.3 GB) come out of the arena only while a prompt runs, so it is the default on a
    // big Mac; a small one keeps 1024 (the buffers would cost it cache) - but Qwen4-35B-A3B's are half Flash-Next's:
    // 2048 (2.2 GB) on an M2 Max 32 GB, UD-Q4_K_XL: a 7.3K read 13.5 s against 22.8, 16K beside a decode 42 against 49
    const uint64_t phys = saguaro::mem::mac_phys_bytes();
    const int stream_chunk = phys >= (96ull << 30) ? 4096 : (geo::kQwen4 ? 2048 : 1024);
    return std::max(64, ec ? std::atoi(ec) : (stream_ ? stream_chunk : 2048)) / 64 * 64;
}

bool Window::prompt_gemm_init(std::string& err) {
    if (pg_) return true;
    if (stream_ && !st_->ready()) return stream_arena(err);   // it makes the prompt buffers after the arena
    const int C = prompt_chunk_planned();
    auto pg = std::make_unique<PromptGemm>();
    PromptGemm& p = *pg;
    p.MT = C;
    p.QS = std::min(C, 256);
    p.lib = kcompile({"quant.metal", "units.metal", "mma.metal", "dense_mm.metal", "moe_mm.metal", "gr.metal", "gemv.metal",
                          "prompt.metal"});
    p.lgdn = kcompile({"gdn.metal", "gdn_prompt.metal"}, "#define NO_GGML_COMMON 1\n");
    p.lqsa = kcompile({"qsa.metal", "qsa_prompt.metal"}, "#define NO_GGML_COMMON 1\n");
    p.k4 = ::coop_k4(*cx_);
    const char* eg = std::getenv("SAGUARO_METAL_PROMPT_EXPERTS");   // v2 | v3 (default: v3 with the M5's layout)
    p.gu_v3 = p.dn_v3 = eg ? std::string(eg) == "v3" : p.k4;
    if (T("blk.0.ffn_gate_exps.weight").type >= 144) p.gu_v3 = p.dn_v3 = false;   // the trellis experts have the v2 kernels only
    const char* eq = std::getenv("SAGUARO_METAL_PROMPT_QSA");       // v1 | flash (default: flash with the M5's layout)
    p.flash = eq ? std::string(eq) == "flash" : p.k4;
    const size_t MT = (size_t) C;
    p.maxrows = C * TOPK + NEXP * p.TM;
    p.nblk_max = (C * TOPK + 1023) / 1024;
    const int MB = (int) shared_cap_ / 4 + 2;
    // the buffers: measured first, then placed - on a streaming Mac inside the expert arena (a region of its slots
    // reserved only while a prompt runs: the prompt's scratch costs no decode memory), else allocated
    uint64_t need = 0;
    uint8_t* region = nullptr;
    bool measure = true;
    auto AB = [&](size_t bytes) -> mtl::Buffer {
        const size_t b = (bytes + 16383) / 16384 * 16384;
        if (measure) { need += b; return mtl::Buffer{}; }
        // MU-1: the prompt's buffers are Owner::scratch - except inside the expert arena's chunks, where they
        // are a second view over memory the Ledger already counts as experts (wrap_view records nothing)
        if (region == nullptr) return cx_->alloc(bytes, saguaro::mem::Owner::scratch);
        mtl::Buffer r = st_ && st_->region_in_arena() ? cx_->wrap_view(region, b)   // (a view: recorded nowhere)
                                                      : cx_->wrap(region, b, saguaro::mem::Owner::scratch);
        region += b;
        return r;
    };
    auto F32 = [&](size_t n) { return AB(4 * n); };
    auto F16 = [&](size_t n) { return AB(2 * n); };
    auto make = [&] {
        const size_t mr = (size_t) p.maxrows;
        p.R = F32(MT * HC * N); p.bo = F32(MT * N); p.inj[0] = F32(MT * HC); p.inj[1] = F32(MT * HC); p.xnh = F16(MT * HC * N);
        p.V = F32(MT * (LR + HC)); p.loh = F16(MT * LR); p.mixed = F32(MT * N); p.mixh = F16(MT * N);
        p.qkv = F32(MT * CCH); p.z = F32(MT * ZV); p.al = F32(MT * HV); p.be = F32(MT * HV); p.yg = F32(MT * ZV);
        p.ygh = F16(MT * ZV); p.gqn = F32(MT * 16 * 128); p.gkn = F32(MT * 16 * 128); p.gvc = F32(MT * ZV);
        p.ggb = F32(MT * 2 * HV); p.gkq = F32(MT * 16); p.go = F32(MT * ZV);
        p.qfull = F32(MT * QG); p.kcur = F32(MT * 512); p.vcur = F32(MT * 512); p.iqr = F32(MT * 512); p.ikr = F32(MT * 128);
        p.qcur = F32(MT * QW); p.qcurh = F16(MT * QW); p.qidx = F32(MT * 4 * 128);
        if (!measure) p.scores = cx_->alloc_lazy(4 * MT * (size_t) MB, saguaro::mem::Owner::scratch);   // (outside the arena's region: kv_resize regrows it)
        p.qids = AB(4 * MT * 2051);
        p.part = p.flash ? F32(16) : F32((size_t) p.QS * 33 * NQH * 258);
        p.XQ = F32(4 * MT * QW + 3 * (size_t) p.QS * QW + MT * (QW / 16)); p.xqh = F16(MT * QW);
        p.logits = F32(MT * NEXP); p.ids = AB(4 * MT * TOPK); p.wts = F32(MT * TOPK);
        p.bcnt = AB(4 * (size_t) p.nblk_max * NEXP); p.boff = AB(4 * (size_t) p.nblk_max * NEXP);
        p.eoff = AB(4 * NEXP); p.tiles = AB(8 * (mr / p.TM + 1)); p.meta = AB(64);
        p.stok = AB(4 * mr); p.sw = F32(mr); p.pos = AB(4 * MT * TOPK); p.XS = F16(mr * N); p.HS = F16(mr * NFF);
        p.YE = F32(mr * N); p.yr = F32(MT * N); p.gsh = F32(MT * NFF); p.ush = F32(MT * NFF); p.hh = F16(MT * NFF);
        p.ys = F32(MT * N); p.sgv = F32(MT);
        if (had_on_) p.mixr = F32(MT * N);
        p.WD = F16((size_t) (LR + HC) * HC * N); p.WU = F16((size_t) HC * N * LR); p.Wqkv = F16((size_t) CCH * N);
        p.Wz = F16((size_t) ZV * N); p.Wal = F16((size_t) HV * N); p.Wbe = F16((size_t) HV * N); p.Wout = F16((size_t) N * std::max(ZV, QW));
        p.Wq = F16((size_t) QG * N); p.Wk = F16((size_t) 512 * N); p.Wv = F16((size_t) 512 * N); p.Wiq = F16((size_t) 512 * N);
        p.Wik = F16((size_t) 128 * N); p.Wr = F16((size_t) NEXP * N); p.Wsg = F16((size_t) N); p.Wshg = F16((size_t) NFF * N);
        p.Wshu = F16((size_t) NFF * N); p.Wshd = F16((size_t) N * NFF);
        if (ple_on_) {
            p.emb = F32(MT * N); p.embh = F16(MT * N); p.pkey = F32(MT * HCD); p.pval = F32(MT * N); p.keyn = F32(MT * HCD);
            p.qn = F32(MT * HCD); p.gated = F32(MT * HCD); p.normW = F32(MT * HCD);
            p.Wpk = F16((size_t) HCD * N); p.Wpv = F16((size_t) N * N);
        }
    };
    make();
    measure = false;
    if (stream_) {
        region = st_->region(need);
        if (region == nullptr) { err = "metal prompt: no arena region for the prompt buffers"; return false; }
    }
    make();
    pg_ = pg.release();
    std::fprintf(stderr, "strata metal: prompts on the matrix units in chunks of %d (experts %s, QSA %s, matmul2d layout %s; "
                         "%.2f GB of buffers%s)\n", C, p.gu_v3 ? "v3" : "v2", p.flash ? "flash" : "v1", p.k4 ? "K4" : "other",
                 need / 1e9, stream_ ? ", in the expert arena while a prompt runs" : "");
    (void) err;
    return true;
}

bool Window::prompt_chunk(const int32_t* tokens, int Tn, int64_t pos0, std::string& err) {
    PromptGemm& p = *pg_;
    p.meta.as<uint32_t>()[2] = p.gu_v3 ? NFF / (32 * 4) : NFF / 64;
    p.meta.as<uint32_t>()[11] = NFF / 16;   // (the v2 K-quant gate/up tile: 16 rows, its own indirect grid)
    p.meta.as<uint32_t>()[5] = p.dn_v3 ? N / (64 * 2) : N / 64;
    auto TN = [this](const std::string& n) -> const ModelTensor& { return this->T(n); };
    if (Tn < 1 || Tn > p.MT) { err = "metal prompt: chunk size out of range"; return false; }
    if (pos0 + Tn + 1 >= max_cells_) { err = "metal prompt: the chunk runs past the context"; return false; }
    kv_fit(pos0, pos0 + Tn + 1, true, 1);   // (a prompt chunk: the prefill class)
    if (stream_ && !st_->ready() && !stream_arena(err)) return false;
    settle_folds(true);   // the last decode window's commit, still pending
    const int T = Tn;
    // ---- the embeddings into every stream, the PLE rows
    {
        const ModelTensor& te = TN("token_embd.weight");
        const size_t rb = ref::row_bytes(te.type, N);
        mrope_sync(pos0, T);
        for (int t = 0; t < T; ++t) {
            float* r = p.R.as<float>() + (size_t) t * HC * N;
            if (const float* img = img_row(pos0 + t)) std::memcpy(r, img, (size_t) N * 4);
            else ref::dequant(te.type, (const uint8_t*) W_.ptr + te.offset + (size_t) tokens[t] * rb, r, N);
            for (int c = 1; c < HC; ++c) std::memcpy(r + (size_t) c * N, r, (size_t) N * 4);
        }
    }
    strata::core::SessionState& ss = *s_->ss;
    if (ple_on_) {
        std::vector<uint32_t> rows((size_t) T * strata::kernels::PLE_N_HEADS);
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            strata::kernels::ngram_rows(&tokens[t], prev, 1, ss.ple.consts, rows.data() + (size_t) t * strata::kernels::PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
        }
        if (!ss.ple.table->gather_batch(rows.data(), (size_t) T, p.emb.as<float>(), err)) return false;
    }
    std::vector<mtl::Dispatch> ds;
    std::vector<int> cuts;
    nb_ = false;
    auto D = [&](const mtl::Pipeline* pp, std::vector<mtl::Arg> a, uint32_t gx, uint32_t gy, uint32_t tg, uint32_t gz = 1) {
        mtl::Dispatch d;
        d.p = pp;
        d.args = std::move(a);
        d.grid[0] = gx; d.grid[1] = gy; d.grid[2] = gz;
        d.tg[0] = tg;
        push(ds, d);
    };
    auto PP = [&](int lib, const std::string& fn, const mtl::Constants& c = {}, const std::string& key = "") {
        return P(lib, fn, c, "pg:" + (key.empty() ? fn : key));
    };
    auto gemm = [&](const mtl::Buffer& A, const mtl::Buffer& B, const mtl::Buffer& Y, int M, int Nn, int K) {
        const int tm = 64, tn = Nn <= 64 ? 32 : 64;
        const std::string fn = "gemm_f16_" + std::to_string(tm) + "_" + std::to_string(tn) + "_4";
        PgGemm g{M, Nn, K, 0};
        D(PP(p.lib, fn), {mtl::Arg::B(A), mtl::Arg::B(B), mtl::Arg::B(Y), mtl::Arg::V(g)}, (Nn + tn - 1) / tn, (M + tm - 1) / tm, 128);
    };
    auto dqb = [&](const mtl::Buffer& src, size_t off, int type, int n_in, int n_out, const mtl::Buffer& out, size_t out_off = 0,
                   uint32_t perm = 0) {
        PgDq a{(uint32_t) n_in, (uint32_t) n_out, (uint32_t) ref::row_bytes(type, n_in), perm};
        D(PP(p.lib, "dq_f16_" + std::to_string(type)), {mtl::Arg::B(src, off), mtl::Arg::B(out, out_off), mtl::Arg::V(a)},
          (n_in / pg_unit(type) + 63) / 64, n_out, 64);
    };
    auto dq = [&](const ModelTensor& t, const mtl::Buffer& out, size_t out_off = 0, uint32_t perm = 0) {
        const int n_in = (int) t.shape[0], n_out = t.shape.size() > 1 ? (int) t.shape[1] : 1;
        if (hc_q8_ && q8off_.count(t.name)) dqb(Q8_, q8off_.at(t.name), ref::Q8_0, n_in, n_out, out, out_off, perm);
        else dqb(W_, t.offset, t.type, n_in, n_out, out, out_off, perm);
    };
    auto act16 = [&](const mtl::Buffer& x, const mtl::Buffer& xh, size_t n) {
        const uint32_t nn = (uint32_t) n;
        D(PP(p.lib, "act_f16"), {mtl::Arg::B(x), mtl::Arg::B(xh), mtl::Arg::V(nn)}, (nn + 255) / 256, 1, 256);
    };
    int ci = 0;
    auto hc_read = [&](const std::string& pre, bool apply) {
        const ModelTensor &tn = TN(pre + "_norm.weight"), &tdn = TN(pre + "_down.weight"), &tin = TN(pre + "_inject.weight"),
                           &tup = TN(pre + "_up.weight");
        dq(tdn, p.WD);
        dq(tin, p.WD, (size_t) 2 * LR * HC * N);
        dq(tup, p.WU, 0, HC);
        GrArgs a{N, HC, LR, (uint32_t) T, apply ? 1u : 0u, eps_};
        PgEpi ea{(uint32_t) T, N, HC, LR};
        D(PP(p.lib, "gr_norm_h"), {mtl::Arg::B(p.R), mtl::Arg::B(p.bo), mtl::Arg::B(p.inj[ci]), mtl::Arg::B(W_, tn.offset),
                                   mtl::Arg::B(p.xnh), mtl::Arg::V(a)}, HC, T, 256);
        gemm(p.xnh, p.WD, p.V, T, LR + HC, HC * N);
        D(PP(p.lib, "gr_epi_down"), {mtl::Arg::B(p.V), mtl::Arg::B(p.loh), mtl::Arg::B(p.inj[1 - ci]), mtl::Arg::V(ea)},
          (T * (LR + HC) + 255) / 256, 1, 256);
        PgGemm g{T, HC * N, LR, 0};
        D(PP(p.lib, "gemm_hc_up_64_64_4"), {mtl::Arg::B(p.loh), mtl::Arg::B(p.WU), mtl::Arg::B(p.xnh), mtl::Arg::B(p.mixed),
                                            mtl::Arg::B(p.mixh), mtl::Arg::V(g), mtl::Arg::V(ea)}, HC * N / 64, (T + 63) / 64, 128);
        ci = 1 - ci;
    };
    // the PLE projections (the window's gemv pair as GEMMs)
    if (ple_on_) {
        act16(p.emb, p.embh, (size_t) T * N);
        dq(TN("blk.1.ple_key.weight"), p.Wpk);
        dq(TN("blk.1.ple_value.weight"), p.Wpv);
        gemm(p.embh, p.Wpk, p.pkey, T, HCD, N);
        gemm(p.embh, p.Wpv, p.pval, T, N, N);
    }
    const int MB = (int) s_->cap / 4 + 2;
    (void) MB;
    for (int l = 0; l < NL; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        hc_read(b + "hc_attn", l > 0 && !(l == 1 && ple_on_));
        if (l % 4 != 3) {
            const int gi = l - l / 4;
            dq(TN(b + "attn_qkv.weight"), p.Wqkv);
            dq(TN(b + "attn_gate.weight"), p.Wz);
            dq(TN(b + "ssm_alpha.weight"), p.Wal);
            dq(TN(b + "ssm_beta.weight"), p.Wbe);
            dq(TN(b + "ssm_out.weight"), p.Wout);
            gemm(p.mixh, p.Wqkv, p.qkv, T, CCH, N);
            gemm(p.mixh, p.Wz, p.z, T, ZV, N);
            gemm(p.mixh, p.Wal, p.al, T, HV, N);
            gemm(p.mixh, p.Wbe, p.be, T, HV, N);
            PgGdnP ga{(uint32_t) T, geo::kHK, HV, CCH, eps_, 0};
            D(PP(p.lgdn, "gdn_pre"),
              {mtl::Arg::B(p.qkv), mtl::Arg::B(s_->ghist[s_->hp][(size_t) gi]), mtl::Arg::B(W_, TN(b + "ssm_conv1d.weight").offset),
               mtl::Arg::B(p.al), mtl::Arg::B(p.be), mtl::Arg::B(W_, TN(b + "ssm_dt.bias").offset), mtl::Arg::B(W_, TN(b + "ssm_a").offset),
               mtl::Arg::B(p.gqn), mtl::Arg::B(p.gkn), mtl::Arg::B(p.gvc), mtl::Arg::B(p.ggb), mtl::Arg::B(p.gkq),
               mtl::Arg::B(s_->ghist[1 - s_->hp][(size_t) gi]), mtl::Arg::V(ga)}, geo::kHK + HV / 2, T, 256);
            D(PP(p.lgdn, "gdn_scanr_4", mtl::Constants().i(6, 0), "gdn_scanr_4"),
              {mtl::Arg::B(s_->gst[(size_t) gi]), mtl::Arg::B(p.gqn), mtl::Arg::B(p.gkn), mtl::Arg::B(p.gvc), mtl::Arg::B(p.ggb),
               mtl::Arg::B(p.gkq), mtl::Arg::B(p.go), mtl::Arg::V(ga)}, HV * 4, 1, 32 * 4);
            D(PP(p.lgdn, "gdn_post"), {mtl::Arg::B(p.go), mtl::Arg::B(p.z), mtl::Arg::B(W_, TN(b + "ssm_norm.weight").offset),
                                       mtl::Arg::B(p.ygh), mtl::Arg::B(p.yg), mtl::Arg::V(ga)}, HV, T, 128);
            gemm(p.ygh, p.Wout, p.bo, T, N, ZV);
        } else {
            const int qi = l / 4;
            dq(TN(b + "attn_q.weight"), p.Wq);
            dq(TN(b + "attn_k.weight"), p.Wk);
            dq(TN(b + "attn_v.weight"), p.Wv);
            dq(TN(b + "indexer.q_proj.weight"), p.Wiq);
            dq(TN(b + "indexer.k_proj.weight"), p.Wik);
            dq(TN(b + "attn_output.weight"), p.Wout);
            gemm(p.mixh, p.Wq, p.qfull, T, QG, N);
            gemm(p.mixh, p.Wk, p.kcur, T, 512, N);
            gemm(p.mixh, p.Wv, p.vcur, T, 512, N);
            gemm(p.mixh, p.Wiq, p.iqr, T, 512, N);
            gemm(p.mixh, p.Wik, p.ikr, T, 128, N);
            QsaArgs a{(uint32_t) pos0, 0, (uint32_t) s_->cap, (uint32_t) T, eps_};
            D(PP(p.lqsa, "qsa_prep", qsa_c(), qsa_k()),
              {mtl::Arg::B(p.qfull), mtl::Arg::B(p.kcur), mtl::Arg::B(p.vcur), mtl::Arg::B(p.iqr), mtl::Arg::B(p.ikr),
               mtl::Arg::B(W_, TN(b + "attn_q_norm.weight").offset), mtl::Arg::B(W_, TN(b + "attn_k_norm.weight").offset),
               mtl::Arg::B(W_, TN(b + "indexer.q_norm.weight").offset), mtl::Arg::B(W_, TN(b + "indexer.k_norm.weight").offset),
               mtl::Arg::B(cs_), mtl::Arg::B(p.qcur), mtl::Arg::B(p.qidx), mtl::Arg::B(s_->kq[(size_t) qi]), mtl::Arg::B(s_->vq[(size_t) qi]),
               mtl::Arg::B(s_->ksc[(size_t) qi]), mtl::Arg::B(s_->vsc[(size_t) qi]), mtl::Arg::B(s_->tail[(size_t) qi]),
               mtl::Arg::B(s_->dead[(size_t) qi]), mtl::Arg::B(s_->pooled[(size_t) qi]), mtl::Arg::V(a), mtl::Arg::B(mrope_)}, qprep(), T, 256);
            if (pos0 + T > 2051)
                D(PP(p.lqsa, "qsa_score_mm"), {mtl::Arg::B(p.qidx), mtl::Arg::B(s_->pooled[(size_t) qi]), mtl::Arg::B(s_->dead[(size_t) qi]),
                                               mtl::Arg::B(p.scores), mtl::Arg::V(a)},
                  (uint32_t) (((pos0 + T) / 4 + 1 + 63) / 64), (T + 15) / 16, 128);
            D(PP(p.lqsa, "qsa_topk"), {mtl::Arg::B(p.scores), mtl::Arg::B(p.qids), mtl::Arg::V(a)}, T, 1, 1024);
            if (p.flash) {
                const uint32_t nq = (uint32_t) T * QW;
                D(PP(p.lqsa, "qsa_q_f16"), {mtl::Arg::B(p.qcur), mtl::Arg::B(p.qcurh), mtl::Arg::V(nq)}, (nq + 255) / 256, 1, 256);
                D(PP(p.lqsa, "qsa_flash", mtl::Constants().b(7, p.k4), "qsa_flash"),
                  {mtl::Arg::B(p.qcurh), mtl::Arg::B(s_->kq[(size_t) qi]), mtl::Arg::B(s_->vq[(size_t) qi]), mtl::Arg::B(s_->ksc[(size_t) qi]),
                   mtl::Arg::B(s_->vsc[(size_t) qi]), mtl::Arg::B(p.qids), mtl::Arg::B(p.qfull), mtl::Arg::B(p.xqh), mtl::Arg::V(a)},
                  2, T, 128);
            } else {
                // v1 attention + merge in slices of QS rows (the partials of a slice only)
                for (int t0 = 0; t0 < T; t0 += p.QS) {
                    const int ns = std::min(p.QS, T - t0);
                    QsaArgs as{(uint32_t) (pos0 + t0), 0, (uint32_t) s_->cap, (uint32_t) ns, eps_};
                    D(PP(p.lqsa, "qsa_attn"), {mtl::Arg::B(p.qcur, (size_t) t0 * QW * 4), mtl::Arg::B(s_->kq[(size_t) qi]),
                                               mtl::Arg::B(s_->vq[(size_t) qi]), mtl::Arg::B(s_->ksc[(size_t) qi]), mtl::Arg::B(s_->vsc[(size_t) qi]),
                                               mtl::Arg::B(p.qids, (size_t) t0 * 2051 * 4), mtl::Arg::B(p.part), mtl::Arg::V(as)},
                      33, 2, 256, (uint32_t) ns);
                    D(PP(p.lqsa, "qsa_merge"), {mtl::Arg::B(p.part), mtl::Arg::B(p.qfull, (size_t) t0 * QG * 4),
                                                mtl::Arg::B(p.XQ, (size_t) t0 * QW * 4), mtl::Arg::V(as)}, NQH, ns, 256);
                }
                act16(p.XQ, p.xqh, (size_t) T * QW);
            }
            gemm(p.xqh, p.Wout, p.bo, T, N, QW);
        }
        if (l == 0 && ple_on_) {
            // layer 0's attention write applied to R happens in the FFN read below; the PLE block comes after the FFN
        }
        // ---- the MoE
        hc_read(b + "hc_ffn", true);
        const ModelTensor &tr = TN(b + "ffn_gate_inp.weight"), &tsg = TN(b + "ffn_gate_inp_shexp.weight"),
                           &tg_ = TN(b + "ffn_gate_shexp.weight"), &tu_ = TN(b + "ffn_up_shexp.weight"),
                           &td_ = TN(b + "ffn_down_shexp.weight"), &eg = TN(b + "ffn_gate_exps.weight"),
                           &ed = TN(b + "ffn_down_exps.weight");
        dq(tr, p.Wr);
        dq(tsg, p.Wsg);
        dq(tg_, p.Wshg);
        dq(tu_, p.Wshu);
        dq(td_, p.Wshd);
        gemm(p.mixh, p.Wr, p.logits, T, NEXP, N);
        const uint32_t nt = (uint32_t) T;
        D(PP(p.lib, "route_topk"), {mtl::Arg::B(p.logits), mtl::Arg::B(p.ids), mtl::Arg::B(p.wts), mtl::Arg::V(nt)}, (T + 7) / 8, 1, 256);
        const int nent = T * TOPK, nblk = (nent + 1023) / 1024;
        PgPlan pa{(uint32_t) nent, TOPK, NEXP, (uint32_t) p.TM, (uint32_t) nblk};
        const uint32_t nclr = (uint32_t) p.maxrows;
        D(PP(p.lib, "mm_clear"), {mtl::Arg::B(p.stok), mtl::Arg::V(nclr)}, (p.maxrows + 255) / 256, 1, 256);
        D(PP(p.lib, "mm_hist"), {mtl::Arg::B(p.ids), mtl::Arg::B(p.bcnt), mtl::Arg::V(pa)}, nblk, 1, 1024);
        D(PP(p.lib, "mm_scan"), {mtl::Arg::B(p.bcnt), mtl::Arg::B(p.boff), mtl::Arg::B(p.eoff), mtl::Arg::B(p.tiles),
                                 mtl::Arg::B(p.meta), mtl::Arg::V(pa)}, 1, 1, NEXP);
        D(PP(p.lib, "mm_place"), {mtl::Arg::B(p.ids), mtl::Arg::B(p.wts), mtl::Arg::B(p.boff), mtl::Arg::B(p.eoff),
                                  mtl::Arg::B(p.stok), mtl::Arg::B(p.sw), mtl::Arg::B(p.pos), mtl::Arg::V(pa)}, nblk, 1, 1024);
        PgMm ma{eg.offset, TN(b + "ffn_up_exps.weight").offset, ed.offset, 0, 0, (uint32_t) ref::row_bytes(eg.type, N),
                (uint32_t) ref::row_bytes(ed.type, NFF), N, NFF};
        ma.gu_stride = (uint64_t) ma.gu_row * NFF;
        ma.d_stride = (uint64_t) ma.d_row * N;
        if (stream_) { ma.gate_off = 0; ma.up_off = st_->up_in_slot(l); ma.down_off = st_->down_in_slot(l); }
        const size_t ebase = moe_rebase(ma.gate_off, ma.up_off, ma.down_off);
        const uint32_t ne_ = N;
        const bool hg = had_gu(l), hd = had_dn(l);
        if (hg) had_rows(ds, p.lib, "pg:", p.mixed, 0, p.mixr, 0, T, N, hsx_.handle ? &hsx_ : nullptr, false);
        {
            mtl::Dispatch g;
            g.p = PP(p.lib, "mm_gather");
            g.args = {mtl::Arg::B(hg ? p.mixr : p.mixed), mtl::Arg::B(p.stok), mtl::Arg::B(p.XS), mtl::Arg::V(ne_)};
            g.tg[0] = 256;
            g.indirect = &p.meta;
            g.ind_off = 8 * 4;
            push(ds, g);
        }
        const mtl::Buffer& EW = stream_ ? st_->chunk(0) : W_;
        auto arena_args = [&](mtl::Dispatch& d) {
            if (!stream_) return;
            d.args.push_back(mtl::Arg::B(st_->smap(), (size_t) l * NEXP * 4));
            for (int c = 1; c < 4; ++c) d.args.push_back(mtl::Arg::B(st_->chunk(c)));
        };
        const std::string ak = stream_ ? "#arena" : "";
        mtl::Dispatch gu;
        if (p.gu_v3) {
            const std::string fn = "mm_gu3_" + std::to_string(eg.type) + "_16_32_32_4";
            mtl::Constants c = mtl::Constants().b(7, p.k4);
            if (stream_) c.b(20, true);
            gu.p = PP(p.lib, fn, c, fn + ak);
            gu.tg[0] = 32 * 4;
        } else {
            const std::string fn = "mm_gu2_" + std::to_string(eg.type) + gu2_tile(eg.type);
            mtl::Constants c = mtl::Constants().i(5, 0);
            if (stream_) c.b(20, true);
            gu.p = PP(p.lib, fn, c, fn + ak);
            gu.tg[0] = 64;
        }
        gu.args = {mtl::Arg::B(EW, ebase), mtl::Arg::B(p.XS), mtl::Arg::B(p.HS), mtl::Arg::B(p.tiles), mtl::Arg::V(ma)};
        arena_args(gu);
        gu.indirect = &p.meta;
        gu.ind_off = (!p.gu_v3 && gu2_tn(eg.type) == 16 ? 11 : 2) * 4;
        if (stream_) cuts.push_back((int) ds.size());   // the host's turn: this layer's experts put in place
        push(ds, gu);
        if (hd) had_rows_ind(ds, p.lib, "pg:", p.HS, p.meta);
        mtl::Dispatch dn;
        if (p.dn_v3) {
            const std::string fn = "mm_down3_" + std::to_string(ed.type) + "_16_64_32_2";
            mtl::Constants c = mtl::Constants().b(7, p.k4);
            if (stream_) c.b(20, true);
            dn.p = PP(p.lib, fn, c, fn + ak);
            dn.tg[0] = 32 * 2;
        } else {
            const std::string fn = "mm_down2_" + std::to_string(ed.type) + dn2_tile(ed.type);
            mtl::Constants c;
            if (stream_) c.b(20, true);
            dn.p = PP(p.lib, fn, c, fn + ak);
            dn.tg[0] = 64;
        }
        dn.args = {mtl::Arg::B(EW, ebase), mtl::Arg::B(p.HS), mtl::Arg::B(p.YE), mtl::Arg::B(p.tiles), mtl::Arg::V(ma)};
        arena_args(dn);
        dn.indirect = &p.meta;
        dn.ind_off = 5 * 4;
        push(ds, dn);
        const uint32_t ca[4] = {(uint32_t) T, N, TOPK, 0};
        D(PP(p.lib, "mm_combine"), {mtl::Arg::B(p.YE), mtl::Arg::B(p.pos), mtl::Arg::B(p.sw), mtl::Arg::B(p.yr), mtl::Arg::V(ca)},
          (T * N + 255) / 256, 1, 256);
        gemm(p.mixh, p.Wshg, p.gsh, T, NFF, N);
        gemm(p.mixh, p.Wshu, p.ush, T, NFF, N);
        const uint32_t nh = (uint32_t) T * NFF;
        D(PP(p.lib, "swiglu_h"), {mtl::Arg::B(p.gsh), mtl::Arg::B(p.ush), mtl::Arg::B(p.hh), mtl::Arg::V(nh)}, (nh + 255) / 256, 1, 256);
        gemm(p.hh, p.Wshd, p.ys, T, N, NFF);
        gemm(p.mixh, p.Wsg, p.sgv, T, 1, N);
        const uint32_t oa[2] = {(uint32_t) T, N};
        D(PP(p.lib, "moe_out"), {mtl::Arg::B(p.yr), mtl::Arg::B(p.ys), mtl::Arg::B(p.sgv), mtl::Arg::B(p.bo), mtl::Arg::V(oa)},
          (T * N + 255) / 256, 1, 256);
        if (l == 0 && ple_on_) {
            // layer 0's FFN write applied to R, then the PLE block (as the window, for T rows)
            const ModelTensor& tn = TN("blk.1.hc_attn_norm.weight");
            GrArgs a{N, HC, LR, (uint32_t) T, 1u, eps_};
            D(P(lib_, "gr_norm", {}, "gr_norm"), {mtl::Arg::B(p.R), mtl::Arg::B(p.bo), mtl::Arg::B(p.inj[ci]), mtl::Arg::B(W_, tn.offset),
                                                  mtl::Arg::B(p.YE), mtl::Arg::V(a)}, HC, T, 256);
            struct PleArgs { uint32_t n_embd, hc; float eps; } pl{N, HC, strata::kernels::NG_RMS_EPS};
            auto off = [&](const char* n) { return TN(n).offset; };
            D(P(lple_, "ple_gnorm", {}, "ple_gnorm"), {mtl::Arg::B(p.pkey), mtl::Arg::B(W_, off("blk.1.ple_norm_key.weight")),
                                                      mtl::Arg::B(p.keyn), mtl::Arg::V(pl)}, HC, T, 256);
            nb_ = true;
            D(P(lple_, "ple_gnorm", {}, "ple_gnorm"), {mtl::Arg::B(p.R), mtl::Arg::B(W_, off("blk.1.ple_norm_query.weight")),
                                                      mtl::Arg::B(p.qn), mtl::Arg::V(pl)}, HC, T, 256);
            D(P(lple_, "ple_gate_norm", {}, "ple_gate_norm"),
              {mtl::Arg::B(p.keyn), mtl::Arg::B(p.qn), mtl::Arg::B(p.pval), mtl::Arg::B(W_, off("blk.1.ple_norm_conv.weight")),
               mtl::Arg::B(p.gated), mtl::Arg::B(p.normW), mtl::Arg::V(pl)}, HC, T, 256);
            D(P(lple_, "ple_conv_add", {}, "ple_conv_add"),
              {mtl::Arg::B(s_->pleHist), mtl::Arg::B(p.normW), kw_arg(), mtl::Arg::B(p.gated),
               mtl::Arg::B(p.R), mtl::Arg::V(pl)}, HC * N / 256, T, 256);
        }
    }
    // the last layer's write applied to R (the draft layer's K/V read the final residual rows)
    {
        const ModelTensor& tn = TN("output_hc_norm.weight");
        GrArgs a{N, HC, LR, (uint32_t) T, 1u, eps_};
        D(P(lib_, "gr_norm", {}, "gr_norm"), {mtl::Arg::B(p.R), mtl::Arg::B(p.bo), mtl::Arg::B(p.inj[ci]), mtl::Arg::B(W_, tn.offset),
                                              mtl::Arg::B(p.YE), mtl::Arg::V(a)}, HC, T, 256);
    }
    const double t0 = now_ms();
    if (stream_) {
        seg_T_ = T;
        cut_ids_ = p.ids.as<int32_t>();
        cx_->run_graph_seg(ds, cuts, [](void* u, int s) { ((Window*) u)->at_cut(s); }, this);
        cut_ids_ = nullptr;
    } else {
        cx_->run_graph(ds);
    }
    pg_ms_ += now_ms() - t0;
    gpu_at_ms_ = now_ms();
    pg_tok_ += T;
    static const bool trace = std::getenv("SAGUARO_METAL_TRACE") != nullptr;
    if (trace) std::fprintf(stderr, "strata metal: prompt chunk pos %lld, %d rows: %.0f ms\n", (long long) pos0, T, now_ms() - t0);
    // the window's state after the chunk: the conv history turned, the PLE history and token window advanced
    s_->hp = 1 - s_->hp;
    if (ple_on_) {
        using namespace strata::kernels;
        float* hist = s_->pleHist.as<float>();
        const float* nw = p.normW.as<float>();
        for (int c = 0; c < NG_HC_DIM; ++c) {
            float col[NG_HIST];
            for (int r = 0; r < NG_HIST; ++r) {
                const int src = T - NG_HIST + r;   // row r of the new history: chunk row src, or the old history
                col[r] = src >= 0 ? nw[(size_t) src * NG_HC_DIM + c] : hist[(size_t) c * NG_HIST + (size_t) (r + T)];
            }
            std::memcpy(hist + (size_t) c * NG_HIST, col, sizeof col);
        }
    }
    if (T >= 2) { ss.ple_prev[0] = tokens[T - 2]; ss.ple_prev[1] = tokens[T - 1]; }
    else { ss.ple_prev[0] = ss.ple_prev[1]; ss.ple_prev[1] = tokens[0]; }
    mtp_src_ = &p.R;   // the draft layer's prompt K/V read this chunk's final rows
    return true;
}


// ---------------------------------------------------------------------------------------------- the elastic K/V
namespace {
// what macOS gives now without paging anything out: mac_memory.hpp's page counts (the one sampler) under
// mac_facts.hpp's arena_avail.  The window's own host_statistics64 copy is deleted (MU-5).
double mac_avail_now() {
    saguaro::mem::MacVmPages vp;
    if (!saguaro::mem::mac_vm_pages(vp)) return 0;
    const double pg = (double) vp.page;
    return saguaro::mem::arena_avail((double) vp.free * pg, (double) vp.purgeable * pg, (double) vp.inactive * pg,
                                     (double) vp.speculative * pg, (double) vp.file_backed * pg);
}
// macOS's memory-pressure level (kern.memorystatus_vm_pressure_level: 1 normal, 2 warn, 4 critical) and its share of the
// RAM available (kern.memorystatus_level, %; -1 unknown): mac_memory.hpp's mac_pressure_state (the one sampler; its
// raw level mapped to 0/1/2), read at most every 0.5 s; SAGUARO_METAL_PRESSURE=0: never.  The arena's give-back moved
// to PressureMonitor (MU-3, item 19); kv_short still reads the level (1.3.11: a critical gives an idle K/V back).
struct MemPressure { int level = 0; double pct = -1; };
MemPressure mem_pressure() {
    static double t = -1e9;
    static MemPressure mp;
    static const bool off = [] { const char* e = std::getenv("SAGUARO_METAL_PRESSURE"); return e && std::atoi(e) == 0; }();
    if (off) return MemPressure{};
    const double n = now_ms();
    if (n - t < 500) return mp;
    t = n;
    const saguaro::mem::MacPressureState s = saguaro::mem::mac_pressure_state();
    mp.level = s.level >= 4 ? 2 : s.level >= 2 ? 1 : 0;
    mp.pct = s.pct >= 0 ? (double) s.pct : -1;
    return mp;
}
}  // namespace

// MU-2 (PLAN-mu-2-mac-drain): the stopgap pressure_tick (q1-mac-pressure-tick-restore, the beta.8 line) is
// DELETED here - this is the real wiring that replaces it. PressureMonitor's Mac sampler (MU-3) decides
// (mac_pressure.hpp's table: a warn gives 1.5 GB, a critical half the pool in use, the 10 s hold and the
// hysteresis regrow), the serve loop's drain (generate.cpp's foreign_unified_tick, through
// UnifiedGiveDrain's two gates: skip while the available share is high, stop after a give that freed
// nothing) carries the ask, and the arena acts through arena_give / arena_grow below - the same
// give_way / grow_back the stopgap called, at the same quiet point, with the same footprint-cap bound
// (pressure_regrow_fits, mac_facts.hpp - the n-gram table's reserve included).

// One give ask's action: the arena gives back (by_size - stream.h:75-77's rule: an idle arena macOS
// compressed is mostly not resident, and counting only resident bytes gave all of it back - the M2 Max,
// 1653 slots for 0.00 GB) and says so (the gave-back line the Mac's acceptance reads).
uint64_t Window::arena_give(uint64_t want) {
    if (!stream_ || want == 0) return 0;
    int n = 0;
    const uint64_t freed = st_->give_way(want, &n, true);
    if (n > 0)
        std::fprintf(stderr, "strata metal stream: macOS's memory pressure - the expert arena gave back %d slots "
                             "(%.2f GB of RAM); the arena is %.2f GB now\n",
                     n, freed / 1e9, st_->arena_used_bytes() / 1e9);
    return freed;
}

// One CLEAR's action: the arena grows back within `room` (the regrow's room the monitor's hysteresis
// allowed), while the engine's whole footprint stays under the cap it planned the arena by
// (pressure_regrow_fits: the give-back by macOS's keep rule was never taken back and the arena only
// shrank - window.cpp:3341-3343's measurement).
uint64_t Window::arena_grow(uint64_t room) {
    if (!stream_ || room == 0 || st_->given_bytes() == 0) return 0;
    const saguaro::mem::ArenaMem am = kv_mem();
    const double foot = proc_mem().footprint;
    int n = 0;
    const uint64_t back = st_->grow_back(
        [&](uint64_t b) { return saguaro::mem::pressure_regrow_fits(am, foot, (double) b, (double) room); }, &n);
    if (back > 0)
        std::fprintf(stderr, "strata metal stream: the expert arena grew back %.2f GB (%d slots) - macOS's memory "
                             "pressure is normal; the arena is %.2f GB now%s\n",
                     back / 1e9, n, st_->arena_used_bytes() / 1e9,
                     st_->given_bytes() ? " (the rest when macOS has the memory)" : "");
    return back;
}

// The room the engine may still take under its footprint cap: the unified Broker's free bytes - regrow's
// room is judged against the cap, not macOS's available-now (D-046: the arena fills to the footprint cap).
uint64_t Window::unified_free() const {
    const saguaro::mem::ArenaMem am = kv_mem();
    const double room = saguaro::mem::footprint_cap(am) - proc_mem().footprint;
    return room > 0.0 ? (uint64_t) room : 0;
}

// MU-2 (the P3 exit): the room the armed regrow judges - pressure_regrow_fits' own bound (the footprint plus the
// n-gram table's reserve under the cap), so the drain's plan and the arena's fits lambda agree on the figure.
uint64_t Window::regrow_room() const {
    const saguaro::mem::ArenaMem am = kv_mem();
    const double room = saguaro::mem::footprint_cap(am) - proc_mem().footprint - saguaro::mem::arena_ple_reserve(am);
    return room > 0.0 ? (uint64_t) room : 0;
}

void Window::rope_fill(int64_t from, int64_t to) {
    // cos/sin [pos][32] for the first 64 dims, NEOX pairs (i, i + 32), in double as build_rope_table
    for (int64_t p = from; p < to; ++p)
        for (int i = 0; i < 32; ++i) {
            const double th = (double) p * std::pow(rope_base_, -2.0 * i / 64.0);
            cs_.as<float>()[(p * 32 + i) * 2] = (float) std::cos(th);
            cs_.as<float>()[(p * 32 + i) * 2 + 1] = (float) std::sin(th);
        }
}

size_t Window::kv_cell_bytes() const {
    // 10 attention layers' int8 K and V (512 + 512), their scales (16 + 16), pooled keys (128) on Qwen4-35B-A3B, the
    // drafters' the same (one set per slot that drafts), the RoPE row (256), the M-RoPE row (12) and the scores'
    // columns (a byte a row)
    size_t mtp = 0;
    for (const strata::core::QsaState* x : mtp_kv_of_)
        if (x != nullptr) ++mtp;
    return (s_->kq.size() + mtp) * (512 + 512 + 16 + 16 + 128) + 256 + 12 + MAXT + pb_.C + (pg_ ? pg_->MT : 0);
}

// ---- PERF-9 on the Mac: the K/V growth on the mem thread (kv_grow.hpp has the shape and the numbers) -------------
struct Window::KvGrowJob {
    struct Part {
        mtl::Buffer* dst = nullptr;   // the slot's buffer the growth replaces (the serve thread's; read here, never moved)
        const void* src = nullptr;    // its memory when the job was posted (the copy's source)
        size_t src_bytes = 0, bytes = 0, copy = 0, unit = 0;
        int div = 1;
        saguaro::mem::Owner owner = saguaro::mem::Owner::kv;
        mtl::Buffer made;             // the new buffer (made on the mem thread)
    };
    Slot* s = nullptr;
    int64_t cap = 0, k0 = 0, lo = 0;   // the new capacity; the cells copied ([0, k0)); the lowest cell written since, or by the step that posted it
    std::vector<Part> parts;
    bool shared = false;               // the RoPE table grows too (the job's capacity is the slots' largest)
    int64_t want = 0, was = 0;
    Part cs;
    double rope_base = 0.0;
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    double copy_ms = 0.0;
    uint64_t copied = 0;
};

void Window::kv_job_post(int64_t from) {
    if (kvjob_ || s_ == nullptr) return;
    const int64_t lw = kv_low_water(s_->used, (double) kv_cell_bytes(), kv_copy_ms_per_gb_, MAXT);
    const int64_t to = kv_grow_target(s_->used, s_->cap, max_cells_, lw, kKvStep);
    if (to <= s_->cap) return;
    if (!kvworker_)
        kvworker_ = std::make_unique<saguaro::mem::MemWorker>([this](const saguaro::mem::Job& jb) {
            saguaro::mem::Completion c;
            c.kind = jb.kind;
            c.seq = jb.seq;
            kv_job_work(*static_cast<KvGrowJob*>(jb.ptr));
            c.ok = true;
            return c;
        }, 4);
    auto j = std::make_unique<KvGrowJob>();
    j->s = s_;
    j->cap = to;
    j->k0 = std::min(s_->used, s_->cap);
    j->lo = kv_copy_again_from(from, j->k0);
    const size_t MB = (size_t) to / 4 + 2, kb = (size_t) j->k0 / 4 + 2;
    auto part = [&](mtl::Buffer& b, size_t bytes, size_t copy, size_t unit, int div) {
        KvGrowJob::Part x;
        x.dst = &b;
        x.src = b.ptr;
        x.src_bytes = b.bytes;
        x.bytes = bytes;
        x.copy = std::min(copy, std::min(bytes, b.bytes));
        x.unit = unit;
        x.div = div;
        x.owner = b.owner;
        j->parts.push_back(x);
    };
    // (kv_resize's buffers, in its order: the slot's K/V, its scales, its pooled keys, its drafter's set)
    for (auto* g : {&s_->kq, &s_->vq})
        for (mtl::Buffer& b : *g) part(b, (size_t) to * 512, (size_t) j->k0 * 512, 512, 1);
    for (auto* g : {&s_->ksc, &s_->vsc})
        for (mtl::Buffer& b : *g) part(b, (size_t) to * 16, (size_t) j->k0 * 16, 16, 1);
    for (mtl::Buffer& b : s_->pooled) part(b, MB * 512, kb * 512, 512, 4);
    const int mi = slot_ix();
    if (mi >= 0 && mi < (int) mkq_.size()) {
        part(mkq_[(size_t) mi], (size_t) to * 512, (size_t) j->k0 * 512, 512, 1);
        part(mvq_[(size_t) mi], (size_t) to * 512, (size_t) j->k0 * 512, 512, 1);
        part(mksc_[(size_t) mi], (size_t) to * 16, (size_t) j->k0 * 16, 16, 1);
        part(mvsc_[(size_t) mi], (size_t) to * 16, (size_t) j->k0 * 16, 16, 1);
        part(mpooled_[(size_t) mi], MB * 512, kb * 512, 512, 4);
    }
    if (to > shared_cap_) {   // the RoPE rows: copied and the new ones computed there too (read-only to the kernels)
        j->shared = true;
        j->want = to;
        j->was = shared_cap_;
        j->rope_base = rope_base_;
        j->cs.dst = &cs_;
        j->cs.src = cs_.ptr;
        j->cs.src_bytes = cs_.bytes;
        j->cs.bytes = 8 * (size_t) (to + 16) * 32;
        j->cs.copy = std::min(j->cs.bytes, std::min(cs_.bytes, 8 * (size_t) (shared_cap_ + 16) * 32));
        j->cs.owner = cs_.owner;
    }
    saguaro::mem::Job jb;
    jb.kind = saguaro::mem::JobKind::back;
    jb.cells = to;
    jb.ptr = j.get();
    if (!kvworker_->post(jb)) return;   // (the queue refused: the step grows when it must - a stall, counted)
    std::fprintf(stderr, "strata metal: the K/V%s grows to %lld cells on the mem thread (%lld cells free, the low-water mark "
                         "%lld at %.0f ms/GB)\n", slots_.size() > 1 ? (mi == 0 ? " (slot 0)" : " (a batch slot)") : "",
                 (long long) to, (long long) (s_->cap - s_->used), (long long) lw, kv_copy_ms_per_gb_);
    kvjob_ = std::move(j);
}

void Window::kv_job_work(KvGrowJob& j) {   // ON THE MEM THREAD
    const double t0 = now_ms();
    for (KvGrowJob::Part& x : j.parts) {
        x.made = cx_->alloc_lazy(x.bytes, x.owner);   // (mapping new memory: no quiet point - ARCH 2.3)
        if (x.copy) std::memcpy(x.made.ptr, x.src, x.copy);
        j.copied += x.copy;
    }
    if (j.shared) {
        j.cs.made = cx_->alloc_lazy(j.cs.bytes, j.cs.owner);
        if (j.cs.copy) std::memcpy(j.cs.made.ptr, j.cs.src, j.cs.copy);
        float* f = j.cs.made.as<float>();
        for (int64_t p = j.was + 16; p < j.want + 16; ++p)   // (rope_fill's rows, into the new table)
            for (int i = 0; i < 32; ++i) {
                const double th = (double) p * std::pow(j.rope_base, -2.0 * i / 64.0);
                f[(p * 32 + i) * 2] = (float) std::cos(th);
                f[(p * 32 + i) * 2 + 1] = (float) std::sin(th);
            }
    }
    j.copy_ms = now_ms() - t0;
    {
        std::lock_guard<std::mutex> lk(j.mu);
        j.done = true;
    }
    j.cv.notify_all();
}

void Window::kv_job_wrote(const void* slot, int64_t from) {
    if (kvjob_ && kvjob_->s == slot && from < kvjob_->lo) kvjob_->lo = std::max<int64_t>(from, 0);
}

bool Window::kv_job_land(bool wait) {
    if (!kvjob_) return false;
    KvGrowJob& j = *kvjob_;
    {
        std::unique_lock<std::mutex> lk(j.mu);
        if (!j.done) {
            if (!wait) return false;
            j.cv.wait(lk, [&] { return j.done; });
        }
    }
    const double t0 = now_ms();
    Slot* was = s_;
    s_ = j.s;
    // the delta: every cell written since the copy's snapshot - from the lowest such cell (or the snapshot's end) to
    // what the slot holds now; the cells past `used` are a window's draft rows, written again before they are read
    const int64_t from = std::min(j.lo, j.k0), upto = std::min(s_->used, j.cap);
    uint64_t delta = 0;
    for (KvGrowJob::Part& x : j.parts) {
        const KvSpan d = kv_delta_bytes(from, upto, x.unit, x.div, x.dst->bytes, x.made.bytes);
        if (d.end > d.begin) {
            std::memcpy(x.made.as<uint8_t>() + d.begin, x.dst->as<uint8_t>() + d.begin, d.end - d.begin);
            delta += d.end - d.begin;
        }
        cx_->free_lazy(*x.dst);
        *x.dst = x.made;
    }
    s_->cap = j.cap;
    if (j.shared && j.want > shared_cap_) {   // the shared tables at the new largest capacity (kv_resize's tail)
        cx_->free_lazy(cs_);
        cs_ = j.cs.made;
        j.cs.made = mtl::Buffer{};
        auto re = [&](mtl::Buffer& b, size_t bytes, size_t copy) {
            mtl::Buffer n = cx_->alloc_lazy(bytes, b.owner);
            if (copy) std::memcpy(n.ptr, b.ptr, std::min(copy, std::min(bytes, b.bytes)));
            cx_->free_lazy(b);
            b = n;
        };
        const size_t SB = (size_t) j.want / 4 + 2;
        re(mrope_, 12 * (size_t) (j.want + 16), 12 * (size_t) (std::min(shared_cap_, j.want) + 16));   // (3 MB at 262K)
        re(scores_, 4 * (size_t) MAXT * SB, 0);   // (scratch: mapped, nothing touched)
        if (pb_.C > 0) re(pb_.scores, 4 * (size_t) pb_.C * SB, 0);
        if (pg_) re(pg_->scores, 4 * (size_t) pg_->MT * SB, 0);
        shared_cap_ = j.want;
        bcache_.clear();
    } else if (j.cs.made.handle != nullptr) {
        cx_->free_lazy(j.cs.made);   // (a synchronous growth of another slot took the tables past it meanwhile)
    }
    kv_copy_ms_per_gb_ = kv_copy_cost_update(kv_copy_ms_per_gb_, j.copy_ms, (double) j.copied / 1e9);
    const int mi = slot_ix();
    std::fprintf(stderr, "strata metal: the K/V%s grew to %lld cells (%.2f GB with the tables) on the mem thread: copied "
                         "%.2f GB in %.0f ms there, landed in %.1f ms (%.1f MB written meanwhile)%s\n",
                 slots_.size() > 1 ? (mi == 0 ? " (slot 0)" : " (a batch slot)") : "", (long long) j.cap,
                 (double) j.cap * kv_cell_bytes() / 1e9, (double) j.copied / 1e9, j.copy_ms, now_ms() - t0, delta / 1e6,
                 wait ? " - the step waited for it" : "");
    s_ = was;
    kvjob_.reset();
    return true;
}

void Window::kv_job_drop() {
    if (!kvjob_) return;
    KvGrowJob& j = *kvjob_;
    {
        std::unique_lock<std::mutex> lk(j.mu);
        j.cv.wait(lk, [&] { return j.done; });
    }
    for (KvGrowJob::Part& x : j.parts)
        if (x.made.handle != nullptr) cx_->free_lazy(x.made);
    if (j.cs.made.handle != nullptr) cx_->free_lazy(j.cs.made);
    kvjob_.reset();
}

void Window::kv_resize(int64_t cap) {
    // a synchronous resize after a posted growth: the slot's own shrink or give drops it unused; anything else (a
    // growth past it, another slot's resize - the shared tables) lands it first, so the two never interleave
    if (kvjob_) {
        if (kvjob_->s == s_ && cap < kvjob_->cap) kv_job_drop();
        else (void) kv_job_land(true);
    }
    const double t0 = now_ms();
    const int64_t old = s_->cap, keep = std::min<int64_t>(s_->used, std::min(old, cap));
    auto re = [&](mtl::Buffer& b, size_t bytes, size_t copy) {
        mtl::Buffer n = cx_->alloc_lazy(bytes, b.owner);   // (MU-1: the new buffer keeps the old one's owner)
        if (copy) std::memcpy(n.ptr, b.ptr, std::min(copy, std::min(bytes, b.bytes)));
        cx_->free_lazy(b);
        b = n;
    };
    const size_t MB = (size_t) cap / 4 + 2, kb = (size_t) keep / 4 + 2;
    // the drafter's K/V follows the session it drafts for: this slot's own set (mtp_load gave every slot one)
    const int mi = slot_ix();
    for (auto* g : {&s_->kq, &s_->vq})
        for (mtl::Buffer& b : *g) re(b, (size_t) cap * 512, (size_t) keep * 512);
    for (auto* g : {&s_->ksc, &s_->vsc})
        for (mtl::Buffer& b : *g) re(b, (size_t) cap * 16, (size_t) keep * 16);
    for (auto* g : {&s_->pooled})
        for (mtl::Buffer& b : *g) re(b, MB * 512, kb * 512);
    if (mi >= 0 && mi < (int) mkq_.size()) {
        re(mkq_[(size_t) mi], (size_t) cap * 512, (size_t) keep * 512);
        re(mvq_[(size_t) mi], (size_t) cap * 512, (size_t) keep * 512);
        re(mksc_[(size_t) mi], (size_t) cap * 16, (size_t) keep * 16);
        re(mvsc_[(size_t) mi], (size_t) cap * 16, (size_t) keep * 16);
        re(mpooled_[(size_t) mi], MB * 512, kb * 512);
    }
    s_->cap = cap;
    s_->used = keep;
    // the RoPE / M-RoPE tables and the scores: positional or scratch, shared by the slots at the largest one's capacity
    int64_t want = 0;
    for (const auto& x : slots_) want = std::max(want, x->cap);
    if (want != shared_cap_) {
        const int64_t was = shared_cap_;
        const size_t SB = (size_t) want / 4 + 2;
        re(cs_, 8 * (size_t) (want + 16) * 32, 8 * (size_t) (std::min(was, want) + 16) * 32);
        if (want > was) rope_fill(was + 16, want + 16);
        re(mrope_, 12 * (size_t) (want + 16), 12 * (size_t) (std::min(was, want) + 16));
        re(scores_, 4 * (size_t) MAXT * SB, 0);   // (the scores: scratch, row stride cap / 4 + 2 - QsaArgs.max_cells)
        if (pb_.C > 0) re(pb_.scores, 4 * (size_t) pb_.C * SB, 0);
        if (pg_) re(pg_->scores, 4 * (size_t) pg_->MT * SB, 0);
        shared_cap_ = want;
        bcache_.clear();   // (a batch window binds its groups' score rows at offsets of the old stride)
    }
    std::fprintf(stderr, "strata metal: the K/V%s %s to %lld cells (%.2f GB with the tables) in %.0f ms\n",
                 slots_.size() > 1 ? (mi == 0 ? " (slot 0)" : " (a batch slot)") : "", cap > old ? "grew" : "gave back its cells past",
                 (long long) cap, (double) cap * kv_cell_bytes() / 1e9, now_ms() - t0);
}

// The Metal engine's step facts (the P3 exit: /metrics' saguaro_step_host_seconds_decode / _prefill and
// saguaro_grow_stall_total were absent on the Mac).  The runtime's own host work at a Metal step is kv_fit - the
// growth check, the K/V's growth when the step outruns its capacity (kv_resize: new lazy buffers, the copy, the
// arena giving way), the trim and the arena's regrow - bracketed here per class (ARCH 2.4: the model's time stays
// out); a step that had to grow its K/V waited for it - nothing pre-grows on the Mac - and counts as a grow stall.
namespace {
std::atomic<uint64_t> g_step_ns[2] = {{0}, {0}};
std::atomic<uint64_t> g_grow_stalls{0};
}  // namespace

// PERF-9 on the Mac (the P3 exit's g3-metrics: "growth is backed ahead of need, off the step"): a prompt's K/V is
// sized for the whole prompt before its first chunk (prompt_run_rows - the admission, before any step of the read),
// so no chunk grows.  A decoding slot's growth is counted honestly: a step that waits on its K/V's growth is a grow
// stall (kv_fit), whatever thread or point the wait sits at.  `used` stays (what the K/V holds, not what it may).
void Window::kv_pregrow(int64_t cells, int cls) {
    cells = std::min<int64_t>(max_cells_, cells);
    if (cells <= s_->cap) return;
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t to = std::min<int64_t>(max_cells_, (cells + kKvStep - 1) / kKvStep * kKvStep);
    // room for it first, from the expert arena: a batch slot's read has no kv_room before it, and macOS's own ask is
    // answered only once the read is over.  The quiet point is kv_resize's (it swaps the tables all the slots share);
    // the prompt's own buffers lie in the arena.  The cells past `used` are not backed yet: they count as new.
    if (stream_) {
        const double grow = (double) (to - std::min(s_->cap, s_->used)) * (double) kv_cell_bytes(), avail = mac_avail_now();
        const saguaro::mem::ArenaMem am = kv_mem();
        const double idle = now_ms() - gpu_at_ms_, ask = saguaro::mem::kv_read_give(am, avail, grow, idle);
        int n = 0;
        // the copies kept only to save a later park go first, then the park pool's idle blocks; the arena gives the rest
        size_t held = 0;
        if (ask >= 1.0) {
            const size_t want = (size_t) ask;
            held = strata::core::drop_landed_captures(want);
            const size_t pooled = strata::core::parked_block_pool_held();
            if (held < want && pooled > 0) held += strata::core::parked_block_pool_trim(pooled - std::min(pooled, want - held));
        }
        const uint64_t freed = ask > (double) held ? st_->give_way((uint64_t) (ask - (double) held), &n, true) : 0;
        std::fprintf(stderr, "strata metal stream: room for a %lld-token read (%.2f GB of K/V, macOS has %.2f GB; by %s): kept copies gave %.2f GB, the expert "
                             "arena gave %d slots (%.2f GB of RAM); the arena is %.2f GB now\n",
                     (long long) cells, grow / 1e9, avail / 1e9,
                     saguaro::mem::kv_read_after_pause(am, idle) ? "the pause before it" : "what macOS has", held / 1e9, n, freed / 1e9, st_->arena_used_bytes() / 1e9);
    }
    kv_resize(to);
    g_step_ns[cls == 1 ? 1 : 0].fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               std::chrono::steady_clock::now() - t0).count(), std::memory_order_relaxed);
}

void Window::kv_fit(int64_t from, int64_t cells, bool trim, int step) {
    const auto t_fit = std::chrono::steady_clock::now();
    struct Bracket {
        int step;
        std::chrono::steady_clock::time_point t0;
        ~Bracket() {
            if (step < 0 || step > 1) return;
            g_step_ns[step].fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now() - t0).count(), std::memory_order_relaxed);
        }
    } bracket{step, t_fit};
    kv_job_wrote(s_, from);
    if (kvjob_) {   // a posted growth: landed now if it finished (between windows - no wait), waited for if this step needs it
        const KvStepGrow g = kvjob_->s == s_ ? kv_step_grow(cells, s_->cap, kvjob_->cap, [&] {
            std::lock_guard<std::mutex> lk(kvjob_->mu);
            return kvjob_->done;
        }()) : KvStepGrow::fits;
        if (g == KvStepGrow::wait_landing && step >= 0) g_grow_stalls.fetch_add(1, std::memory_order_relaxed);
        (void) kv_job_land(g == KvStepGrow::wait_landing);
    }
    if (step >= 0 && cells > s_->cap) g_grow_stalls.fetch_add(1, std::memory_order_relaxed);   // (grows itself: a stall)
    bool shrank = false;
    if (trim && s_->shrink_to >= 0) {   // kv_room's trim, now that the host has parked the conversation it replaced
        const int64_t to = kv_trim_cap(s_->shrink_to, cells, std::min<int64_t>(max_cells_, kKvFirst), kKvStep, max_cells_);
        const bool taken = s_->taken;
        s_->shrink_to = -1;
        s_->taken = false;
        if (to < s_->cap) {
            if (taken) s_->used = std::min(s_->used, from);   // (this step writes from `from` on: only the cells below it are the conversation's)
            kv_resize(to);
            // a batch slot's: the unified drain regrows the arena, in its steps - arena_regrow would refill a set
            // SAGUARO_METAL_ARENA_GB whole, also while macOS warns
            if (taken) kv_taken_.fetch_add(1, std::memory_order_relaxed);
            else shrank = true;
        }
    }
    if (cells > s_->cap) kv_resize(std::min<int64_t>(max_cells_, (cells + kKvStep - 1) / kKvStep * kKvStep));
    s_->used = std::max(s_->used, cells);
    if (shrank) arena_regrow("the K/V shrank", true);
    if (step == 0) kv_job_post(from);   // a decoding slot under its low-water mark: its growth goes to the mem thread
}

// 1.3.11 (Ken 12-13: "the engine should give way for KV when needed, speeds can reduce from more offloading to ram or
// ssd, but things shouldn't stop working when resources get scarce").  Through 1.3.10 a batch slot's K/V on the Mac only
// grew: kv_room's trim (shrink_to) is the solo request's (window_kv_room, slot 0), and the host's give-way of an idle
// conversation (generate.cpp's vram_reclaim: save it, then give its slot's memory back) never ran here - its callers are
// the CUDA slot budget's failed fits, and its pick looks at the CUDA ring (slot_cells, -1 on Metal).  The 1.3.10 long-ctx
// step: an idle slot still held an earlier 204K-token conversation's 262144 cells (4.0 GB) while the conversation being
// answered grew past the engine's footprint cap; a batch slot that took a 259-token conversation kept its 262144 cells.
// Now the host asks kv_short at a request's start and on its idle tick, and an idle conversation's slot gives back.
bool Window::kv_short(int64_t want, std::string& why) {
    const saguaro::mem::ArenaMem am = kv_mem();
    const int64_t to = want > s_->cap ? std::min<int64_t>(max_cells_, (want + kKvStep - 1) / kKvStep * kKvStep) : s_->cap;
    const double gb = 1e9, grow = (double) (to - s_->cap) * (double) kv_cell_bytes(), foot = proc_mem().footprint;
    const MemPressure mp = mem_pressure();
    if (!saguaro::mem::kv_idle_give(am, foot, grow, mp.level)) return false;
    char b[160];
    if (foot + grow > footprint_cap(am))
        std::snprintf(b, sizeof b, "the engine holds %.1f GB of the %.1f GB it plans by%s", foot / gb, footprint_cap(am) / gb,
                      grow > 0 ? (", " + std::to_string((int) (grow / 1e6)) + " MB more for a K/V").c_str() : "");
    else
        std::snprintf(b, sizeof b, "macOS's memory pressure is critical, %.0f%% of the RAM available", mp.pct);
    why = std::string(b) + " - " + footprint_parts(foot);
    return true;
}

uint64_t Window::kv_give() {
    if (!kv_holds()) return 0;
    const double f0 = proc_mem().footprint;
    s_->used = 0;   // (nothing kept: the host saved the conversation and zeroes the session next)
    s_->shrink_to = -1;
    s_->taken = false;
    kv_resize(std::min<int64_t>(max_cells_, kKvFirst));
    return (uint64_t) std::max(0.0, f0 - proc_mem().footprint);
}

void Window::kv_take(int64_t cells) {
    // noted only: a window may be in flight here, and the resize swaps tables all the slots share.  The slot's next step
    // does it (kv_fit), where a growth would
    const int64_t to = saguaro::mem::kv_take_cap(s_->cap, cells, std::min<int64_t>(max_cells_, kKvFirst), kKvStep, max_cells_,
                                                 stream_ && st_->given_bytes() > 0);
    s_->taken = to < s_->cap;
    s_->shrink_to = s_->taken ? to : -1;
}

// what the arena gave a longer K/V, back: after a trim by the fill's own rule (a set SAGUARO_METAL_ARENA_GB, as the
// stock Qwen4 configs have, is its size whatever macOS keeps); at a request that fits only above macOS's keep
void Window::arena_regrow(const char* when, bool trimmed) {
    if (!stream_ || st_->given_bytes() == 0) return;
    saguaro::mem::ArenaMem am = kv_mem();
    if (const char* e = std::getenv("SAGUARO_METAL_ARENA_GB"); e && trimmed) am.arena_gb = std::atof(e);
    int n = 0;
    const uint64_t back = st_->grow_back([&](uint64_t b) { return saguaro::mem::arena_grow(am, mac_avail_now(), (double) b); }, &n);
    if (back > 0)
        std::fprintf(stderr, "strata metal stream: the expert arena grew back %.2f GB (%d slots) - %s; the arena is %.2f GB now%s\n",
                     back / 1e9, n, when, st_->arena_used_bytes() / 1e9,
                     st_->given_bytes() ? " (the rest when macOS has the memory)" : "");
}

// kv_room's and the arena's give-way rule: the RAM, SAGUARO_METAL_KEEP_FREE_GB (mac_facts.hpp: arena_keep)
saguaro::mem::ArenaMem Window::kv_mem() const {
    const uint64_t phys = saguaro::mem::mac_phys_bytes();
    saguaro::mem::ArenaMem am;
    am.phys = (double) phys;
    am.working_set = (double) cx_->recommended_working_set();
    am.filecache_min = (double) saguaro::mem::mac_filecache_min_bytes();   // (footprint_cap's file-cache floor, as stream_arena reads it)
    if (const char* e = std::getenv("SAGUARO_METAL_KEEP_FREE_GB")) am.keep_gb = std::atof(e);
    if (const char* e = std::getenv("SAGUARO_METAL_LEAVE_SHARE")) am.leave_share = std::atof(e);
    return am;
}

// kv_room's lines: the footprint by part - every slot's K/V (its capacity, the cells past `used` counted though
// alloc_lazy backs them only once touched), the expert arena, the host K/V copies, and the rest (the dense weights, the
// Metal buffers, the host's conversation cache and checkpoints)
std::string Window::footprint_parts(double foot) const {
    size_t mtp = 0;
    for (const strata::core::QsaState* x : mtp_kv_of_)
        if (x != nullptr) ++mtp;
    const double gb = 1e9, per = (double) ((s_->kq.size() + mtp) * (512 + 512 + 16 + 16 + 128));
    std::string slots;
    double kv = 0;
    for (size_t i = 0; i < slots_.size(); ++i) {
        const double b = (double) slots_[i]->cap * per;
        kv += b;
        char t[96];
        std::snprintf(t, sizeof t, "%s%s %lld cells %.1f", slots.empty() ? "" : ", ", i == 0 ? "slot 0" : "batch slot",
                      (long long) slots_[i]->cap, b / gb);
        slots += t;
    }
    const double arena = stream_ ? (double) st_->arena_used_bytes() : 0.0, host = (double) strata::core::qsa_kv_host_bytes();
    char b[384];
    std::snprintf(b, sizeof b, "K/V %.1f GB: %s; expert arena %.1f; host K/V copies %.1f; the rest %.1f", kv / gb, slots.c_str(),
                  arena / gb, host / gb, (foot - kv - arena - host) / gb);
    return b;
}

// metal-ctx-check-1311 (PLAN-metal-ctx-check-1311): the load-time context check's and the HMEM/KMEM gauges'
// figures.  The K/V at the configured context is the window's own load line's figure (add_slots: slots x
// max_cells x kv_cell_bytes); `held`/`per_slot` are the K/V buffer bytes the window holds now - the same buffers
// the Ledger's kv and drafter rows count, per slot, the drafting slots' drafter sets attributed to the slot that
// drafts - and `available`/`keep`
// are the memory guard's own: mac_avail_now (mac_facts.hpp's arena_avail) less its floor (arena_keep +
// arena_ple_reserve, kv_room's rule).  known: the reading succeeded (mac_avail_now's 0 is its failure).
void Window::ctx_figures(CtxFigures& f) const {
    f.cells = (uint64_t) std::max<int64_t>(max_cells_, 0);
    f.slots = slots_.size();
    f.per_cell = kv_cell_bytes();
    f.held = 0;
    f.per_slot.assign(slots_.size(), 0);
    for (size_t i = 0; i < slots_.size(); ++i) {
        const Slot* x = slots_[i].get();
        uint64_t n = 0;
        for (const auto* v : {&x->kq, &x->vq, &x->ksc, &x->vsc, &x->tail, &x->dead, &x->pooled})
            for (const mtl::Buffer& b : *v) n += b.bytes;
        if (i < mtp_kv_of_.size() && i < mkq_.size() && mtp_kv_of_[i] != nullptr)
            for (const mtl::Buffer* b : {&mkq_[i], &mvq_[i], &mksc_[i], &mvsc_[i], &mtail_[i], &mdead_[i], &mpooled_[i]})
                n += b->bytes;
        f.per_slot[i] = n;
        f.held += n;
    }
    const saguaro::mem::ArenaMem am = kv_mem();
    f.available = mac_avail_now();
    f.keep = arena_keep(am) + arena_ple_reserve(am);
    f.known = f.available > 0;
}

bool Window::kv_room(int64_t want, int64_t* room, std::string& why) {
    const int64_t cap = max_cells_ - 64;
    want = std::min(want, cap);
    const double per = (double) kv_cell_bytes(), gb = 1e9;
    // far fewer cells than the K/V holds: the rest goes back at the request's first window (QFN's kvg_trim)
    s_->shrink_to = s_->cap > want + 2 * kKvStep && s_->cap > kKvFirst ? want : -1;
    s_->taken = false;
    if (want <= s_->cap) {
        *room = want;
        arena_regrow("a request that fits the K/V", false);
        return true;
    }
    // the memory the K/V may still take: what macOS gives now less what it keeps (mac_facts.hpp's rule)
    const saguaro::mem::ArenaMem am = kv_mem();
    const double keep = saguaro::mem::arena_keep(am) + saguaro::mem::arena_ple_reserve(am);
    double avail = mac_avail_now(), spare = std::max(0.0, avail - keep);
    if (s_->cap + (int64_t) (spare / per) < want) {   // the pooled park blocks first: freed RAM nobody counts
        const size_t t = strata::core::parked_block_pool_trim(0);
        if (t > 0) {
            avail = mac_avail_now();
            spare = std::max(0.0, avail - keep);
            std::fprintf(stderr, "strata metal: %.2f GB of pooled park blocks given back for the K/V\n", t / gb);
        }
    }
    *room = std::min<int64_t>(cap, s_->cap + (int64_t) (spare / per));
    // Ken 12-13: "the engine should give way for KV when needed, speeds can reduce from more offloading to ram or ssd, but
    // things shouldn't stop working when resources get scarce."  What is short of macOS's keep once the engine gave way
    // was taken by other programs: the K/V grows anyway while the engine's own anonymous memory stays under the cap it
    // planned itself by (mac_facts.hpp: footprint_cap - the lesser of the GPU working set and the RAM less macOS's keep),
    // and macOS finds the bytes by paging other programs out and dropping the mapped model's clean pages (re-read from the
    // SSD: slower, not stopped).  Only a K/V that does not fit beside the engine's own buffers under that cap is refused.
    // The cells past `used` are lazily backed (alloc_lazy), not yet in the footprint: they are counted as new.
    const double fcap = saguaro::mem::footprint_cap(am);
    auto hard_room = [&](double foot) {
        return std::min<int64_t>(cap, std::min(s_->cap, s_->used) + (int64_t) (std::max(0.0, fcap - foot) / per));
    };
    bool least = false;
    if (*room < want && stream_) {   // Ken 12-05 (F1 option c): the expert arena gives way, macOS's keep stays whole
        const int64_t target = std::min<int64_t>(max_cells_, (want + kKvStep - 1) / kKvStep * kKvStep);
        uint64_t gave = 0;
        int n = 0;
        // in rounds, measured again after each: arena pages macOS had already swapped out free swap, not RAM
        bool held = false;   // giving freed no RAM: what macOS lacks is held elsewhere (a park, other programs' swap)
        for (int round = 0; round < 8 && *room < want && !least && !held; ++round) {
            const double need = (double) (target - s_->cap) * per - (avail - keep) + 64.0 * (1 << 20);
            int k = 0;
            const double before = avail;
            // the first round 1 GB: does unmapping the arena free RAM now, or only swap macOS had moved it to
            const double ask = round == 0 ? std::min(need, 1e9) : need;
            const uint64_t g = st_->give_way((uint64_t) std::max(0.0, ask), &k);
            least = (double) g < ask;
            gave += g;
            n += k;
            // macOS counts unmapped pages as free about a second later (measured on the M2 Max): wait up to 2 s
            avail = mac_avail_now();
            for (int w = 0; w < 20 && g > 0 && avail - before < 0.5 * (double) g; ++w) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                avail = mac_avail_now();
            }
            held = g > 0 && avail - before < 0.5 * (double) g;
            spare = std::max(0.0, avail - keep);
            *room = std::min<int64_t>(cap, s_->cap + (int64_t) (spare / per));
        }
        if (gave > 0 && *room >= want)
            std::fprintf(stderr, "strata metal stream: the expert arena gave way: %.2f GB of RAM (%d slots) to the K/V of a %lld-token "
                                 "conversation; the arena is %.2f GB now (decode reads more experts from the SSD)\n",
                         gave / gb, n, (long long) want, st_->arena_used_bytes() / gb);
        else if (gave > 0 && hard_room(proc_mem().footprint + (double) gave) >= want) {
            // not enough even so, and the K/V fits the cap with the arena whole: the arena takes all of it back rather than
            // stay small for nothing (past the cap it stays given: the K/V grows there anyway, below)
            int b = 0;
            st_->grow_back([](uint64_t) { return true; }, &b);
            std::fprintf(stderr, "strata metal stream: the expert arena gave %.2f GB and it was not enough for a %lld-token "
                                 "conversation%s: taken back (the arena is %.2f GB)\n",
                         gave / gb, (long long) want, held ? " (macOS's free memory did not rise: it is held elsewhere)" : "",
                         st_->arena_used_bytes() / gb);
            least = least && !held;
        }
    }
    const double foot = proc_mem().footprint;
    if (*room < want) {
        // Nothing refuses a K/V within --max-context for memory (Ken 12-13, above).  Under the engine's own cap macOS pages
        // other programs and the mapped model out for it.  Past the cap - what else the engine holds already gave what it
        // gives: the pooled park blocks, the arena to its least - the K/V grows anyway and macOS compresses and swaps
        // (slower, not stopped).  The 1.3.10-rc1 Mac gate's long-ctx step was refused here at 133365 tokens for 0.04 GB
        // more K/V with the engine at 29.1 GB of its 26.8 GB cap; measured again (M2 Max 32 GB): 28.7 GB = K/V 8.1 (the
        // solo window's 131072 cells, the batch slot answering, an idle batch slot still holding the earlier 204K-token
        // conversation's 262144) + the arena at its least 3.1 + 17.6 else - the Metal buffers and dense weights, and the
        // host's session carves for the whole --max-context (malloc, mostly swapped out: vmmap's Malloc Large 11.7 GB).
        // A machine that cannot hold the configured context is refused at load (add_slots), never here.
        if (hard_room(foot) >= want)
            std::fprintf(stderr, "strata metal: macOS is short of memory (%.1f GB available beside the %.1f GB it keeps): the K/V "
                                 "of a %lld-token conversation grows anyway - the engine holds %.1f GB of its %.1f GB cap; macOS "
                                 "pages other programs and the mapped model out for it (slower, the model re-read from the SSD)\n",
                         avail / gb, keep / gb, (long long) want, foot / gb, fcap / gb);
        else
            std::fprintf(stderr, "strata metal: the K/V of a %lld-token conversation grows past the engine's own cap - it holds "
                                 "%.1f GB of the %.1f GB it plans by (%s)%s, %.1f GB available beside macOS's %.1f GB: macOS "
                                 "compresses and swaps for it (slower, not stopped)\n",
                         (long long) want, foot / gb, fcap / gb, footprint_parts(foot).c_str(),
                         least ? ", the expert arena at its least" : "", avail / gb, keep / gb);
        *room = want;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------- the hook's entry points
namespace {
std::string g_shard1;
}
void window_register(void* w);
bool mtp_load_pending(Window* w, std::string& err);
void set_model_shard(const char* shard1) { g_shard1 = shard1 ? shard1 : ""; }
// --ple-io auto (generate.cpp): the RAM the decode window takes after that choice - a streamed pack's arena (arena_budget,
// the stream plan's own rule) or a resident pack's mapped weights - so the PLE table is never locked over it. 0: unknown.
uint64_t ple_auto_window_bytes() {
    ModelFile f;
    std::string err;
    if (g_shard1.empty() || !f.open(g_shard1, err) || !add_merged_views(f, err)) return 0;
    mtl::Context cx;
    if (!ExpertStream::wanted(f, cx)) {
        uint64_t all = 0;
        for (const auto& kv : f.tensors)
            if (kv.first != "per_layer_token_embd.weight") all += kv.second.bytes;
        return all;
    }
    const uint64_t phys = saguaro::mem::mac_phys_bytes();
    saguaro::mem::ArenaMem am;
    am.phys = (double) phys;
    am.working_set = (double) cx.recommended_working_set();
    am.proc_footprint = proc_mem().footprint;
    am.available = mac_avail_now();
    if (const char* e = std::getenv("SAGUARO_METAL_KEEP_FREE_GB")) am.keep_gb = std::atof(e);
    if (const char* e = std::getenv("SAGUARO_METAL_ARENA_GB")) am.arena_gb = std::atof(e);
    if (const char* e = std::getenv("SAGUARO_METAL_LEAVE_SHARE")) am.leave_share = std::atof(e);
    return am.available > 0 ? (uint64_t) saguaro::mem::arena_budget(am) : 0;
}
// the serve loop's QUIT ends with _Exit (no atexit): a streamed arena's report and learned profile first
void stream_exit() {
    if (g_stream_window) g_stream_window->stream_report(stderr);
    g_stream_window = nullptr;
}

// One decode window per process: the prompt path (Prefill::init) may bring it up before the Verifier does.
namespace {
Window* g_the_window = nullptr;
}
void* window_create() {
    if (g_the_window == nullptr) g_the_window = new Window();
    return g_the_window;
}
void window_destroy(void* w) {
    if (w != nullptr && w == g_the_window) {
        if (g_stream_window == g_the_window) {
            g_the_window->stream_report(stderr);
            g_stream_window = nullptr;
        }
        delete g_the_window;
        g_the_window = nullptr;
        window_register(nullptr);
    }
}
bool window_init(void* w, const strata::core::ModelGeometry& g, strata::core::SessionState& ss, int max_t, int64_t max_cells,
                 int64_t* n_vocab, std::string& err) {
    Window* x = (Window*) w;
    if (!x->ready()) {
        if (g_shard1.empty()) { err = "metal window: the model shard is not set (--native SHARD1)"; return false; }
        if (!x->init(g, ss, g_shard1, MAXT, max_cells, err)) return false;
        window_register(w);
        if (!mtp_load_pending(x, err)) return false;
    }
    x->set_max_t(max_t);
    *n_vocab = x->vocab();
    return true;
}
bool window_ensure(const strata::core::ModelGeometry& g, strata::core::SessionState& ss, int64_t max_cells, std::string& err) {
    int64_t nv = 0;
    return window_init(window_create(), g, ss, MAXT, max_cells, &nv, err);
}
int prompt_chunk_planned() { return g_the_window != nullptr ? g_the_window->prompt_chunk_planned() : 0; }
bool window_run(void* w, int T, const int32_t* tokens, int64_t pos0, bool head, int32_t* out, std::string& err) {
    // SAGUARO_LOGPOS (the quant yardstick, the KL harness): every window's head logits are read, also the prompt's
    // windows that sample nothing (head_sampling off)
    static const bool logpos = std::getenv("SAGUARO_LOGPOS") != nullptr;
    Window::Use u(*(Window*) w, nullptr);   // (the solo window: slot 0's conversation)
    return ((Window*) w)->run(T, tokens, pos0, head || logpos, out, err);
}
void window_reset(const strata::core::SessionState* ss) {   // (a session no slot holds: nothing of the window's)
    if (g_the_window == nullptr || !g_the_window->ready()) return;
    Window::Use u(*g_the_window, ss);
    if (u.ok()) g_the_window->reset();
}
bool window_checkpoint_save(strata::core::ConversationCheckpoint& c, const strata::core::SessionState* ss, std::string& err) {
    if (g_the_window == nullptr || !g_the_window->ready()) { err = "metal window: not up"; return false; }
    Window::Use u(*g_the_window, ss);
    if (!u.ok()) { err = "metal window: no slot holds this session"; return false; }
    return g_the_window->checkpoint_save(c, err);
}
bool window_kv_pools(const strata::core::QsaState* st, std::array<void*, 5>& p) {
    if (g_the_window == nullptr || !g_the_window->ready()) return false;
    return g_the_window->kv_pools(st, p);
}
bool window_kv_room(int64_t want, int64_t* room, std::string& why) {   // (a solo request: slot 0)
    if (g_the_window == nullptr || !g_the_window->ready()) return false;
    Window::Use u(*g_the_window, nullptr);
    return g_the_window->kv_room(want, room, why);
}
// metal-ctx-check-1311 (PLAN-metal-ctx-check-1311): the load-time context check's and the HMEM/KMEM gauges'
// figures, off the window (Window::ctx_figures).  false: the window is not up - there is nothing to judge yet
// (the caller prints nothing, as the CUDA/HIP builds' guarantee prints nothing without its facts).
bool window_ctx_figures(CtxFigures& f) {
    if (g_the_window == nullptr || !g_the_window->ready()) return false;
    g_the_window->ctx_figures(f);
    return true;
}
// (a snapshot restore writes `cells` cells straight into the K/V of the slot `st` belongs to)
void window_kv_reserve(const strata::core::QsaState* st, int64_t cells) {
    if (g_the_window == nullptr || !g_the_window->ready()) return;
    const auto* x = g_the_window->slot_of_kv(st);
    if (x == nullptr) return;
    Window::Use u(*g_the_window, x->ss);
    g_the_window->kv_fit(0, cells, false, -1);   // (from 0: a restore writes every cell; no trim: a save checks it too; not a step)
}
// 1.3.11: an idle conversation's K/V gives way (generate.cpp's vram_reclaim on Metal); `ss` null: the solo session's slot
bool window_kv_short(const strata::core::SessionState* ss, int64_t want, std::string& why) {
    if (g_the_window == nullptr || !g_the_window->ready()) return false;
    Window::Use u(*g_the_window, ss);
    return u.ok() && g_the_window->kv_short(want, why);
}
bool window_kv_holds(const strata::core::SessionState* ss) {
    if (g_the_window == nullptr || !g_the_window->ready()) return false;
    Window::Use u(*g_the_window, ss);
    return u.ok() && g_the_window->kv_holds();
}
uint64_t window_kv_give(const strata::core::SessionState* ss) {
    if (g_the_window == nullptr || !g_the_window->ready()) return 0;
    Window::Use u(*g_the_window, ss);
    return u.ok() ? g_the_window->kv_give() : 0;
}
void window_kv_take(const strata::core::SessionState* ss, int64_t cells) {
    if (g_the_window == nullptr || !g_the_window->ready()) return;
    Window::Use u(*g_the_window, ss);
    if (u.ok()) g_the_window->kv_take(cells);
}
// how often a slot's K/V shrank to the conversation that took it, so far (the unified drain's kv_gave)
uint64_t window_kv_taken() {
    return g_the_window == nullptr || !g_the_window->ready() ? 0 : g_the_window->kv_taken();
}
// MU-2 (PLAN-mu-2-mac-drain): the seams generate.cpp's unified drain acts through (the monitor decides -
// MU-3's Mac sampler, the drain gates - UnifiedGiveDrain's two gates -, the arena only acts). Not up: the
// figures answer 0 and a give frees nothing (the drain's gate 2 then holds it off until the clear).
uint64_t window_arena_give(uint64_t want) {
    if (g_the_window == nullptr || !g_the_window->ready()) return 0;
    return g_the_window->arena_give(want);
}
uint64_t window_arena_grow(uint64_t room) {
    if (g_the_window == nullptr || !g_the_window->ready()) return 0;
    return g_the_window->arena_grow(room);
}
uint64_t window_unified_used() {
    if (g_the_window == nullptr || !g_the_window->ready()) return 0;
    return g_the_window->arena_used();
}
uint64_t window_unified_free() {
    if (g_the_window == nullptr || !g_the_window->ready()) return 0;
    return g_the_window->unified_free();
}
// The P3 exit's /metrics facts: the step classes' host seconds and the grow stalls (kv_fit's bracket)
void window_step_facts(double* decode_s, double* prefill_s, uint64_t* stalls) {
    if (decode_s) *decode_s = (double) g_step_ns[0].load(std::memory_order_relaxed) / 1e9;
    if (prefill_s) *prefill_s = (double) g_step_ns[1].load(std::memory_order_relaxed) / 1e9;
    if (stalls) *stalls = g_grow_stalls.load(std::memory_order_relaxed);
}
// MU-1 (the P3 exit): the ledger reconciled against phys_footprint - on the reporter thread, never the serve thread.
// The first cut ran it at the park tick: the resident records' mincore (the weights map and the arena, ~35 GB) and
// the heap's region walk cost the serve loop ~20 ms a decode window (31.6 tok/s against the base's 46 - the live
// acceptance of c0cdd93fd).  The reporter refreshes every 2 s on its own thread (settle re-measures the resident
// records - it CAN probe a range being munmap'd between its snapshot and its probe, safe: mincore never faults and
// the identity re-check discards the stale move, test_settle_race pins it; the walk and the records' copy are gated
// against the arena moving through them, ledger-report-race-141, at mem_report_once below); the park tick prints
// the newest.  `mem`: the INFO mem= value (owner@unified:bytes, the overheads beside the owners), `gap`: the
// footprint less the ledger, `line`: the Reconciler's log line when the gap is past its bound (empty otherwise).
namespace {
struct MemReport {
    std::mutex mu;
    std::string mem, line;
    int64_t gap = 0;
    bool have = false;
    double ms = 0.0;
    uint64_t seq = 0;   // the reports made so far (the park tick prints each new one)
};
MemReport& mem_report_slot() {
    static MemReport* r = new MemReport;   // (leaked: the detached reporter may outlive every static's destructor)
    return *r;
}
// MU-1 round 3: the region self-check - the kernel's untagged regions (the arena, the lazy K/V and the drafter's, the
// prompt region) against the resident records in each, on the reporter thread after the settle.  A region the two
// disagree on by over 64 MiB is logged, named by its biggest record; the walk is ~450 regions and re-probes only the
// records a region boundary cuts.  The summary line comes at most every 30 s, and at once when the mismatches change.
// The lines are collected into `say` (ledger-report-race-141: the report's gate prints them only when the take was
// quiet - a retried take must not print a report that was never published); host_untagged is booked either way.
void region_self_check(uint64_t footprint, std::vector<std::string>& say) {
    static std::vector<saguaro::mem::MacRegion> walk;
    static std::vector<mtl::ledger_route::Region> regions;
    static std::chrono::steady_clock::time_point said{};
    static std::string last;
    saguaro::mem::MacRegionTotals tot;
    if (!saguaro::mem::mac_untagged_regions(&walk, &tot)) return;
    regions.clear();
    uint64_t charged = 0;
    for (const auto& w : walk) {
        regions.push_back(mtl::ledger_route::Region{w.lo, w.hi, w.charged, w.resident});
        charged += w.charged;
    }
    uint64_t unrecorded = 0;
    const auto bad = mtl::ledger_route::check_regions(regions, 64ull << 20, &saguaro::mem::owner_name, &unrecorded);
    strata::mem_route::ledger().set_overhead(saguaro::mem::Where::unified, 0, "host_untagged", unrecorded);
    std::string key;
    for (const auto& m : bad) key += m.biggest + ";";
    const auto now = std::chrono::steady_clock::now();
    if (key == last && now - said < std::chrono::seconds(30)) return;
    said = now;
    last = key;
    uint64_t res = 0, com = 0;
    mtl::ledger_route::booked_split(&res, &com);
    const double Mi = 1048576.0;
    {
        char b[512];
        std::snprintf(b, sizeof b,
                      "mem.region_check{untagged_regions=%zu,charged_mib=%.0f,mismatches=%zu,kernel_untagged_mib=%.0f,"
                      "kernel_malloc_mib=%.0f,kernel_gpu_mapped_mib=%.0f,kernel_other_mib=%.0f,footprint_mib=%.0f,"
                      "booked_resident_mib=%.0f,booked_committed_mib=%.0f}\n",
                      regions.size(), charged / Mi, bad.size(), tot.untagged / Mi, tot.malloc / Mi, tot.gpu / Mi, tot.other / Mi,
                      footprint / Mi, res / Mi, com / Mi);
        say.emplace_back(b);
    }
    int n = 0;
    for (const auto& m : bad) {
        if (++n > 8) break;
        char b[320];
        std::snprintf(b, sizeof b,
                      "mem.region_mismatch{range=0x%lx-0x%lx,charged_mib=%.0f,resident_mib=%.0f,booked_mib=%.0f,"
                      "records=%d,biggest=%s}\n",
                      (unsigned long) m.region.lo, (unsigned long) m.region.hi, m.region.charged / 1048576.0,
                      m.region.resident / 1048576.0, m.booked / 1048576.0, m.records, m.biggest.c_str());
        say.emplace_back(b);
    }
}

// ledger-report-race-141: the take under the gate.  The report composes the kernel's region walk and the
// records' copy at two instants (the walk alone is hundreds of ms over a big process); an arena move between
// them - a region mapped after the copy, or a record taken away before the walk - makes the two disagree, and
// the 12-23 run's report was 2039 MiB over the real footprint that way (20 untagged regions with records=0).
// The change counter (mtl_ledger.hpp) is read around the whole take: a move during it re-takes (bounded), and
// a take that never saw the arena stand still publishes nothing - the last good report stands and the skip is
// said.  No lock is held over the walk: an answer must never wait for a report.
void mem_report_once() {
    static saguaro::mem::ReportStill still;   // (the reporter thread's alone)
    const auto t0 = std::chrono::steady_clock::now();
    (void) mtl::ledger_route::settle();   // (the report's own re-measure: its moves are the report's - the gate opens after it)
    auto& L = strata::mem_route::ledger();
    struct Take {
        std::string mem, line;
        int64_t gap = 0;
        uint64_t before = 0, after = 0;   // the footprint at the take's start and end (0: unknown)
        bool checked = false;
        std::vector<std::string> say;   // the lines this report would print, held until the gate answers
    };
    Take t;
    const bool quiet = mtl::ledger_route::take_if_quiet([&t, &L] {
        t.say.clear();
        saguaro::mem::MacProcessMemory m0;
        t.before = saguaro::mem::mac_task_memory(m0) ? m0.footprint : 0;
        uint64_t heap = 0, other = 0;
        (void) saguaro::mem::mac_host_footprint(&heap, &other);
        L.set_overhead(saguaro::mem::Where::unified, 0, "host_heap", heap);
        L.set_overhead(saguaro::mem::Where::unified, 0, "host_other", other);
        {
            saguaro::mem::MacProcessMemory pm;
            region_self_check(saguaro::mem::mac_task_memory(pm) ? pm.footprint : 0, t.say);   // (sets host_untagged)
        }
        std::map<std::string, uint64_t> rows;
        for (const auto& v : L.table().views) {
            for (const auto& o : v.owners)
                if (o.conv == saguaro::mem::kNoConv) rows[saguaro::mem::owner_name(o.owner)] += o.current;
            for (const auto& [name, bytes] : v.overhead_rows) rows[name] += bytes;
        }
        std::string mem;
        for (const auto& [name, bytes] : rows) {
            if (!mem.empty()) mem += ",";
            mem += name + "@unified:" + std::to_string(bytes);
        }
        t.mem = std::move(mem);
        saguaro::mem::ProcessUse use;
        saguaro::mem::MacProcessMemory m;
        if (saguaro::mem::mac_task_memory(m)) {
            use.footprint = m.footprint;
            use.footprint_valid = true;
        }
        t.after = use.footprint;
        const saguaro::mem::Reconciler rec(L);
        const saguaro::mem::ReconcileResult r = rec.reconcile(use);
        t.gap = r.footprint_gap;
        t.line = r.footprint_over_bound ? r.log_line : std::string();
        t.checked = r.footprint_checked;
        return true;
    });
    if (!quiet) {
        // the arena moved through every take: the last good report stands (window_mem_report keeps serving it,
        // /metrics and the park tick with it) and the skip is said - at most every 30 s, the churn's own pace.
        static std::chrono::steady_clock::time_point skip_said{};
        static bool skip_init = false;
        const auto now = std::chrono::steady_clock::now();
        if (!skip_init || now - skip_said >= std::chrono::seconds(30)) {
            skip_init = true;
            skip_said = now;
            std::fprintf(stderr,
                         "mem.report_skipped{takes=%d,the arena moved through the report} - the last good report "
                         "stands, INFO mem= is not refreshed\n",
                         mtl::ledger_route::kReportTries);
        }
        return;
    }
    // (the gate sees the arena only; the K/V or a turn save moves memory too: such a take gives no verdict)
    if (t.checked && t.before && !still.judge(t.before, t.after)) t.checked = false, t.line.clear();
    MemReport& out = mem_report_slot();
    {
        std::lock_guard<std::mutex> lk(out.mu);
        out.mem = t.mem;
        if (t.checked) out.gap = t.gap;
        out.line = t.line;
        out.have = out.have || t.checked;
        out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++out.seq;
    }
    for (const std::string& s : t.say) std::fputs(s.c_str(), stderr);
    // the report goes out from here, not at the serve loop's park tick: a 100K prompt read has no park tick for
    // minutes, and /metrics' gap then stood still at its pre-read value (round 3's live run: 35 samples, one figure).
    // An INFO after READY is the engine's fact whatever the thread (protocol_write: one write, the line whole).
    if (t.checked)
        strata::platform::protocol_printf("INFO mem=%s saguaro_reconcile_footprint_gap_bytes=%lld\n", t.mem.c_str(),
                                          (long long) t.gap);
    else
        strata::platform::protocol_printf("INFO mem=%s\n", t.mem.c_str());
}
}  // namespace
bool window_mem_report(std::string& mem, int64_t* gap, std::string& line, uint64_t* seq) {
    if (g_the_window == nullptr || !g_the_window->ready()) return false;
    static std::once_flag started;
    std::call_once(started, [] {
        std::thread([] {
            for (;;) {
                mem_report_once();
                std::this_thread::sleep_for(std::chrono::seconds(2));
            }
        }).detach();
    });
    MemReport& r = mem_report_slot();
    std::lock_guard<std::mutex> lk(r.mu);
    if (!r.have) return false;
    mem = r.mem;
    if (gap) *gap = r.gap;
    if (seq) *seq = r.seq;
    line = r.line;
    if (!line.empty()) {
        char b[64];
        std::snprintf(b, sizeof b, " (the report took %.0f ms)", r.ms);
        line += b;
    }
    return true;
}
// MU-2 (the P3 exit): the armed regrow's figures - the arena's given bytes and the room a regrow may take now
uint64_t window_arena_given() {
    if (g_the_window == nullptr || !g_the_window->ready()) return 0;
    return g_the_window->arena_given();
}
uint64_t window_arena_regrow_room() {
    if (g_the_window == nullptr || !g_the_window->ready()) return 0;
    return g_the_window->regrow_room();
}
bool window_checkpoint_sizes(std::array<uint64_t, 5>& sizes) {
    if (g_the_window == nullptr || !g_the_window->ready()) return false;
    sizes = g_the_window->checkpoint_sizes();
    return true;
}
bool window_checkpoint_check(const strata::core::ConversationCheckpoint& c, std::string& err) {
    if (g_the_window == nullptr || !g_the_window->ready()) { err = "metal window: not up"; return false; }
    return g_the_window->checkpoint_check(c, err);
}
bool window_checkpoint_restore(const strata::core::ConversationCheckpoint& c, const strata::core::SessionState* ss,
                               std::string& err) {
    if (g_the_window == nullptr || !g_the_window->ready()) { err = "metal window: not up"; return false; }
    Window::Use u(*g_the_window, ss);
    if (!u.ok()) { err = "metal window: no slot holds this session"; return false; }
    return g_the_window->checkpoint_restore(c, err);
}
bool window_commit(void* w, int n_keep, std::string& err) {
    Window::Use u(*(Window*) w, nullptr);
    const double t0 = now_ms();
    const bool ok = ((Window*) w)->commit(n_keep, err);
    ((Window*) w)->prof_add(false, now_ms() - t0);
    return ok;
}
bool window_copy_logits(void* w, int t, float* host) { return ((Window*) w)->copy_logits(t, host); }
// the host sampler's view of the last window's head logits (solo or batch rows), no copy
const float* window_logits_row(void* w, int t) { return ((Window*) w)->logits_row(t); }
// --batch (Verifier::init_slots / run_slot_rows / commit_slot_prefixes on Metal): a slot per batch session
bool window_init_slots(void* w, const std::vector<strata::core::SessionState*>& ss, std::string& err) {
    return ((Window*) w)->add_slots(ss, err);
}
bool window_run_rows(void* w, const int* slot, int S, const int32_t* tokens, const int64_t* pos, int32_t* out,
                     std::string& err) {
    return ((Window*) w)->run_rows(slot, S, tokens, pos, out, err);
}
// `keep`: the accepted rows per batch slot (the host's verdict), nullptr when the window drafts nothing and every
// row is kept
bool window_commit_rows(void* w, const int* keep, std::string& err) { return ((Window*) w)->commit_rows(keep, err); }

// the MTP hook (src/core/mtp.cpp under SAGUARO_GPU_METAL): the drafter lives beside the decode window it reads
namespace {
Window* g_window = nullptr;
}
void window_register(void* w) { g_window = (Window*) w; }
// the engine loads the drafter before the decode window exists: the path is kept and the window loads it at its init
std::string g_mtp_path;
int g_mtp_max_t = 0;
bool mtp_load(const std::string& rt_dir, int max_t, std::string& err) {
    (void) err;
    // the MTP model in GGUF form (tools/mtp_pack.py) beside the rt directory: SAGUARO_METAL_MTP_GGUF, else
    // <rt>/../mtp-q2_0.gguf
    std::string path;
    std::error_code ec;
    if (const char* e = std::getenv("SAGUARO_METAL_MTP_GGUF")) path = e;
    else if (std::filesystem::is_regular_file(rt_dir, ec)) path = rt_dir;   // --mtp <GGUF>: its NextN block (Qwen4-35B-A3B)
    else {
        std::string d = rt_dir;
        while (!d.empty() && d.back() == '/') d.pop_back();
        const size_t s = d.rfind('/');
        path = (s == std::string::npos ? std::string(".") : d.substr(0, s)) + "/mtp-q2_0.gguf";
    }
    g_mtp_path = path;
    g_mtp_max_t = max_t;
    return true;
}
// the drafters that registered their K/V state (MtpDrafter::load: the main one and each batch slot's, as they are
// made), each with the session that owns it.  The window binds them to slots at its init (mtp_load_pending ->
// mtp_kv_bind) and again when the batch slots are added (add_slots)
std::vector<std::pair<const strata::core::QsaState*, const strata::core::SessionState*>> g_mtp_kv;
void mtp_kv_register(const strata::core::QsaState* st, const strata::core::SessionState* owner) {
    if (st == nullptr) return;
    for (const auto& x : g_mtp_kv)
        if (x.first == st) return;
    g_mtp_kv.emplace_back(st, owner);
    // (the window may already be up - a drafter made after it binds now; the ones registered before it are bound by
    // mtp_load_pending, and the batch slots' by add_slots once those slots exist)
    if (g_window != nullptr) g_window->mtp_kv_bind(g_mtp_kv);
}
bool mtp_load_pending(Window* w, std::string& err) {
    w->mtp_kv_bind(g_mtp_kv);
    return g_mtp_path.empty() || w->mtp_load(g_mtp_path, g_mtp_max_t, err);
}
// Prefill::run's Metal side: the prompt read through the window, MAXT rows at a time (no head), each window
// committed; on_chunk (the MTP's K/V) after each, with the window's final residual rows in place.
bool prompt_run_rows(const int64_t* tokens, int64_t n, int64_t pos0,
                     const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk, std::string& err);
bool prompt_run(const strata::core::SessionState* ss, const int64_t* tokens, int64_t n, int64_t pos0,
                const float* const* embd_rows,
                const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk, std::string& err) {
    if (g_window == nullptr) { err = "metal prompt: the decode window is not up yet"; return false; }
    Window::Use u(*g_window, ss);   // (a batch admission reads into the slot it names)
    if (!u.ok()) { err = "metal prompt: no slot holds this session"; return false; }
    struct Rows {
        explicit Rows(const float* const* r) { g_embd_rows = r; }
        ~Rows() { g_embd_rows = nullptr; }
    } rows(embd_rows);
    return prompt_run_rows(tokens, n, pos0, on_chunk, err);
}
bool prompt_run_rows(const int64_t* tokens, int64_t n, int64_t pos0,
                     const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk, std::string& err) {
    if (g_window == nullptr) { err = "metal prompt: the decode window is not up yet"; return false; }
    g_window->kv_pregrow(pos0 + n + 1, 1);   // PERF-9: the whole prompt's K/V before its first chunk (no chunk grows)
    static const bool windows = std::getenv("SAGUARO_METAL_PROMPT") && std::string(std::getenv("SAGUARO_METAL_PROMPT")) == "window";
    static const int64_t min_rows = std::getenv("SAGUARO_METAL_PROMPT_MIN") ? std::atoll(std::getenv("SAGUARO_METAL_PROMPT_MIN")) : 32;
    if (!windows && !g_window->streaming() && n >= min_rows) return g_window->prompt(tokens, n, pos0, on_chunk, err);
    if (!windows && g_window->streaming()) {
        const char* e = std::getenv("SAGUARO_METAL_PROMPT_GEMM");
        const char* em = std::getenv("SAGUARO_METAL_PROMPT_GEMM_MIN");
        const int64_t mn = em ? std::atoll(em) : 64;
        if (!(e && std::string(e) == "0") && n >= mn) {
            if (!g_window->prompt_gemm_init(err)) return false;
            const int C = g_window->prompt_chunk_rows();
            std::vector<int32_t> tk32((size_t) C);
            g_window->prompt_region(true);
            bool ok = true;
            for (int64_t c = 0; c < n && ok; c += C) {
                const int k = (int) std::min<int64_t>(C, n - c);
                for (int i = 0; i < k; ++i) tk32[(size_t) i] = (int32_t) tokens[c + i];
                ok = g_window->prompt_chunk(tk32.data(), k, pos0 + c, err) && (!on_chunk || on_chunk(nullptr, k, pos0 + c, err));
            }
            g_window->prompt_region(false);
            return ok;
        }
    }
    int32_t tk[MAXT], out[MAXT];
    for (int64_t c = 0; c < n; c += MAXT) {
        const int k = (int) std::min<int64_t>(MAXT, n - c);
        for (int i = 0; i < k; ++i) tk[i] = (int32_t) tokens[c + i];
        if (!g_window->run(k, tk, pos0 + c, false, out, err) || !g_window->commit(k, err)) return false;
        if (on_chunk && !on_chunk(nullptr, k, pos0 + c, err)) return false;
    }
    return true;
}
bool mtp_prefill(const strata::core::QsaState* kv, const int32_t* next_tokens, int64_t n, int64_t cell0,
                 std::string& err) {
    if (g_window == nullptr) { err = "metal mtp: no decode window"; return false; }
    Window::Use u(*g_window, nullptr);
    return g_window->mtp_prefill(kv, next_tokens, n, cell0, err);
}
bool mtp_draft(const strata::core::QsaState* kv, int T, const int32_t* tokens, int64_t p, int a, int max_steps,
               int32_t* drafts, float* probs, float min_p, int* n_drafts, std::string& err) {
    if (g_window == nullptr) { err = "metal mtp: no decode window"; return false; }
    Window::Use u(*g_window, nullptr);
    const double t0 = now_ms();
    const bool ok = g_window->mtp_draft(kv, T, tokens, p, a, max_steps, drafts, probs, min_p, n_drafts, err);
    g_window->prof_add(true, now_ms() - t0);
    return ok;
}

#include "prompt_chain.inc"

}  // namespace strata::metal_engine
namespace strata::gpu { void* host_view(const void* device_pointer); }
namespace strata::kernels {
void mrope_table_set(const int32_t* device_table) {
    strata::metal_engine::g_mrope_dev = device_table;
    strata::metal_engine::g_mrope_host =
        device_table ? (const int32_t*) strata::gpu::host_view(device_table) : nullptr;
}
const int32_t* mrope_table() { return strata::metal_engine::g_mrope_dev; }
// --vision with --batch: each slot's own positions (native_rope.cu's, for the Metal window and its slot drafters)
namespace {
std::mutex slot_rope_mu;
std::vector<std::shared_ptr<const SlotRope>> slot_ropes;
std::atomic<bool> slot_rope_on{false};
}  // namespace
void slot_rope_enable(bool on) { slot_rope_on.store(on, std::memory_order_relaxed); }
bool slot_rope_enabled() { return slot_rope_on.load(std::memory_order_relaxed); }
void slot_rope_set(int slot, std::shared_ptr<const SlotRope> r) {
    if (slot < 0) return;
    std::lock_guard<std::mutex> lk(slot_rope_mu);
    if ((size_t) slot >= slot_ropes.size()) slot_ropes.resize((size_t) slot + 1);
    slot_ropes[(size_t) slot] = std::move(r);
}
std::shared_ptr<const SlotRope> slot_rope_get(int slot) {
    std::lock_guard<std::mutex> lk(slot_rope_mu);
    return slot >= 0 && (size_t) slot < slot_ropes.size() ? slot_ropes[(size_t) slot] : nullptr;
}
}  // namespace strata::kernels
namespace strata::metal_engine {

}  // namespace strata::metal_engine
